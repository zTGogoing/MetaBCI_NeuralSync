# -*- coding: utf-8 -*-
"""Headless EEG controller for trigger-gated MI/SSVEP control.

This file owns only EEG decoding and sends staged EEG commands to
hybrid_command_router.py. The final EMG/EEG arbitration is still done by the
router.

Realtime EEG rule
-----------------
1. Read continuous RDA EEG.
2. Wait for a trigger label from the RDA trigger column.
3. After that label, fill a fresh 1-second post-label ring buffer.
4. Decode SSVEP first: label 5/6 is a direct control command, and label 7
   opens the MI stage using the same post-label EEG window.

The preprocessing/model shape follows the simple realtime wrappers already used
in mycode/online_decoders.py. The SSVEP/MI algorithm hooks are intentionally
isolated in StagedWindowDecoder so you can replace them with the exact
Offline_ssvep_final_self.py and Offline_mi_final_self.py network loaders later.
"""

import argparse
import csv
import datetime
import importlib
import json
import queue
import random
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
from scipy import signal


THIS_DIR = Path(__file__).resolve().parent


def find_metabci_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / "metabci").is_dir():
            return parent
    raise RuntimeError("Could not find MetaBCI package root containing 'metabci'.")


PACKAGE_ROOT = find_metabci_root()
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from metabci.brainflow.amplifiers import BrainProductsRDA, RingBuffer  # noqa: E402
from bci_experiment_config import (  # noqa: E402
    DECODE_STEP_SEC,
    DECODE_WINDOW_SAMPLES,
    DECODE_WINDOW_SEC,
    FORMAL_EEG_CHANNELS_CSV,
    FORMAL_EEG_SRATE,
)
from online_decoders import build_online_decoder  # noqa: E402


class StreamingSOSFilter:
    """Small causal SOS filter bank for realtime EEG packets."""

    def __init__(self, srate, n_channels, bandpass=None, notch=None):
        self.srate = float(srate)
        self.n_channels = int(n_channels)
        self.stages = []
        self._add_notch(notch)
        self._add_bandpass(bandpass)

    def _add_notch(self, notch):
        if notch in (None, "", "None"):
            return
        try:
            notch_hz = float(notch)
        except (TypeError, ValueError):
            return
        if notch_hz <= 0 or self.srate <= 2.0 * notch_hz:
            return
        b, a = signal.iirnotch(w0=notch_hz, Q=30.0, fs=self.srate)
        sos = signal.tf2sos(b, a)
        self._add_sos(sos)

    def _add_bandpass(self, bandpass):
        if bandpass is None:
            return
        low, high = bandpass
        low = float(low)
        high = float(high)
        if low <= 0 or high <= low or high >= self.srate / 2.0:
            return
        sos = signal.butter(4, [low, high], btype="bandpass", fs=self.srate, output="sos")
        self._add_sos(sos)

    def _add_sos(self, sos):
        zi = signal.sosfilt_zi(sos)
        zi = np.repeat(zi[:, :, np.newaxis], self.n_channels, axis=2)
        self.stages.append([sos, zi])

    def process(self, sample):
        x = np.asarray(sample, dtype=np.float64).reshape(1, self.n_channels)
        for stage in self.stages:
            sos, zi = stage
            x, stage[1] = signal.sosfilt(sos, x, axis=0, zi=zi)
        return x.reshape(self.n_channels)


def parse_channels(value):
    if value is None or str(value).strip() == "":
        return []
    return [item.strip() for item in str(value).split(",") if item.strip()]


def parse_int_list(value):
    if value is None or str(value).strip() == "":
        return []
    return [int(item.strip()) for item in str(value).split(",") if item.strip()]


def parse_mock_labels(value):
    text = str(value or "").strip()
    if not text:
        return False, []
    lower = text.lower()
    if lower.startswith("random:"):
        return True, parse_int_list(text.split(":", 1)[1])
    if lower.startswith("rand:"):
        return True, parse_int_list(text.split(":", 1)[1])
    return False, parse_int_list(text)


def parse_optional_float_pair(value):
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in ("none", "off", "false"):
        return None
    parts = [float(item.strip()) for item in text.split(",") if item.strip()]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("expected two comma-separated numbers")
    low, high = parts
    if low <= 0 or high <= low:
        raise argparse.ArgumentTypeError("expected 0 < low < high")
    return (low, high)


def parse_label_map(value):
    mapping = {}
    text = str(value or "").strip()
    if not text:
        return mapping
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        left, right = item.split(":", 1)
        mapping[int(left.strip())] = int(right.strip())
    return mapping


def resolve_channel_indices(requested, channel_names, total_channels):
    if not requested:
        return list(range(total_channels))
    if all(item.lstrip("-").isdigit() for item in requested):
        indices = [int(item) for item in requested]
    else:
        name_to_index = {name.upper(): i for i, name in enumerate(channel_names)}
        indices = []
        for name in requested:
            key = name.upper()
            if key not in name_to_index:
                raise ValueError(
                    "channel '{}' not found. Available preview: {}".format(
                        name,
                        channel_names[:20],
                    )
                )
            indices.append(name_to_index[key])
    bad = [index for index in indices if index < 0 or index >= total_channels]
    if bad:
        raise ValueError("channel index out of range: {}".format(bad))
    return indices


def prediction_to_dict(prediction):
    if hasattr(prediction, "to_dict"):
        return prediction.to_dict()
    if isinstance(prediction, dict):
        return prediction
    return {"label": prediction}


class RDAReader(threading.Thread):
    def __init__(self, amp, out_queue, stop_event):
        super().__init__(daemon=True)
        self.amp = amp
        self.out_queue = out_queue
        self.stop_event = stop_event
        self.error = None

    def run(self):
        while not self.stop_event.is_set():
            try:
                packet = np.asarray(self.amp.recv(), dtype=np.float64)
            except Exception as exc:
                self.error = exc
                self.stop_event.set()
                break
            if packet.ndim == 2 and packet.shape[1] >= 2 and packet.shape[0] > 0:
                try:
                    self.out_queue.put(packet, timeout=0.1)
                except queue.Full:
                    pass


class StagedWindowDecoder:
    """One staged decoder.

    Supported modes:
    1) mock labels, for system debugging;
    2) old offline joblib package with keys: model / decoder_script / predict_function / meta;
    3) new safe-save MetaNet artifact meta with keys such as:
       selected_params_path / params_path / final_params_path / best_params_path.
    """

    def __init__(
        self,
        name,
        srate,
        channel_names,
        model_path="",
        mock_sequence="",
        label_map="",
        bandpass=(8.0, 30.0),
        notch=None,
        input_scale=1.0,
    ):
        self.name = name
        self.srate = float(srate)
        self.channel_names = list(channel_names or [])
        self.mock_random, self.mock_labels = parse_mock_labels(mock_sequence)
        self.mock_index = 0
        self.label_map = parse_label_map(label_map)
        self.input_scale = float(input_scale)

        # Old offline-package mode.
        self.decoder = None
        self.final_model = None
        self.final_predict = None
        self.final_meta = {}

        # New safe-save MetaNet artifact mode.
        self.metanet_model = None
        self.metanet_meta = {}
        self.metanet_params_path = None
        self.metanet_bandpass = bandpass
        self.metanet_notch = notch

        self.model_path = str(model_path or "")
        if self.model_path and not self.mock_labels:
            self.load_model_package(
                srate=srate,
                channel_names=channel_names,
                bandpass=bandpass,
                notch=notch,
            )

    def enabled(self):
        return bool(
            self.mock_labels
            or self.decoder is not None
            or self.final_model is not None
            or self.metanet_model is not None
        )

    def _is_new_metanet_meta(self, package):
        if not isinstance(package, dict):
            return False
        required = {"model_name", "n_channels", "n_samples", "channels"}
        has_params = any(
            key in package
            for key in ("selected_params_path", "params_path", "final_params_path", "best_params_path")
        )
        return required.issubset(set(package.keys())) and has_params

    def _resolve_params_path(self, package):
        path_text = (
            package.get("selected_params_path")
            or package.get("params_path")
            or package.get("best_params_path")
            or package.get("final_params_path")
        )
        if not path_text:
            raise RuntimeError("{} MetaNet meta has no params path.".format(self.name))

        params_path = Path(path_text)
        model_meta_path = Path(self.model_path)
        if not params_path.is_absolute():
            params_path = model_meta_path.parent / params_path
        if not params_path.exists():
            raise FileNotFoundError("{} params file not found: {}".format(self.name, params_path))
        return params_path

    def _load_new_metanet_artifact(self, package, params_path):
        from metaNet import MetaNet

        n_channels = int(package["n_channels"])
        n_samples = int(package["n_samples"])
        n_classes = int(package["n_classes"])

        meta_channels = [str(item).strip().upper() for item in package.get("channels", [])]
        online_channels = [str(item).strip().upper() for item in self.channel_names]
        if meta_channels and online_channels and meta_channels != online_channels:
            raise RuntimeError(
                "{} channel order mismatch between model meta and realtime RDA selection:\n"
                "  model channels  = {}\n"
                "  online channels = {}".format(self.name, meta_channels, online_channels)
            )

        model = MetaNet(n_channels, n_samples, n_classes)
        model.initialize()
        model.load_params(f_params=str(params_path))
        model.module_.eval()

        self.metanet_model = model
        self.metanet_meta = dict(package)
        self.final_meta = dict(package)
        self.metanet_params_path = Path(params_path)
        self.metanet_input_dtype = self._metanet_numpy_dtype()

        # Prefer the offline-training preprocessing parameters stored in the meta file.
        low = package.get("bandpass_low", None)
        high = package.get("bandpass_high", None)
        if low is not None and high is not None:
            self.metanet_bandpass = (float(low), float(high))

        # The offline file stores notch_hz as a scalar, while the old realtime
        # parser uses a band-stop pair. Keep it as scalar here and handle it below.
        self.metanet_notch = package.get("notch_hz", None)

        print(
            "{} decoder loaded NEW MetaNet artifact: meta={} params={} choice={} "
                "channels={} n_samples={} target_srate={} bandpass={} dtype={}".format(
                self.name,
                self.model_path,
                self.metanet_params_path,
                package.get("selected_weight_choice", "<unknown>"),
                n_channels,
                n_samples,
                package.get("target_srate", "<unknown>"),
                self.metanet_bandpass,
                self.metanet_input_dtype,
            ),
            flush=True,
        )

    def _metanet_numpy_dtype(self):
        try:
            param = next(self.metanet_model.module_.parameters())
            if str(param.dtype).endswith("float64"):
                return np.float64
        except Exception:
            pass
        return np.float32

    def load_model_package(self, srate, channel_names, bandpass, notch):
        import joblib

        package = joblib.load(self.model_path)

        # New safe-save MetaNet meta.joblib / runtime_meta.joblib.
        if self._is_new_metanet_meta(package):
            params_path = self._resolve_params_path(package)
            self._load_new_metanet_artifact(package, params_path)
            return

        # Old full-model joblib package.
        if isinstance(package, dict) and "model" in package and "decoder_script" in package:
            script_name = str(package["decoder_script"])
            predict_name = str(package.get("predict_function", "model_predict"))
            module = importlib.import_module(script_name)
            self.final_model = package["model"]
            self.final_predict = getattr(module, predict_name)
            self.final_meta = dict(package.get("meta") or {})
            print(
                "{} decoder loaded OLD offline package: {} using {}.{} paradigm={} algorithm={} "
                "target_srate={} channels={}".format(
                    self.name,
                    self.model_path,
                    script_name,
                    predict_name,
                    self.final_meta.get("paradigm", "<unknown>"),
                    self.final_meta.get("algorithm", "<unknown>"),
                    self.final_meta.get("target_srate", self.final_meta.get("srate", "<unknown>")),
                    len(self.final_meta.get("channels", [])),
                ),
                flush=True,
            )
            return

        raise RuntimeError(
            "{} model must be either an old offline joblib package or a new safe-save "
            "MetaNet *_meta.joblib / *_runtime_meta.joblib, got {}".format(self.name, self.model_path)
        )

    def _notch_filter_scalar(self, x, notch_hz, srate):
        try:
            notch_hz = float(notch_hz)
        except (TypeError, ValueError):
            return x
        if notch_hz <= 0 or srate <= 2.0 * notch_hz:
            return x

        # If a later band-pass low-pass is already below the notch frequency,
        # notch contributes little and can be safely skipped.
        if self.metanet_bandpass is not None:
            try:
                _low, high = self.metanet_bandpass
                if float(high) < notch_hz:
                    return x
            except Exception:
                pass

        b, a = signal.iirnotch(w0=notch_hz, Q=30.0, fs=srate)
        try:
            return signal.filtfilt(b, a, x, axis=-1)
        except ValueError:
            return signal.lfilter(b, a, x, axis=-1)

    def _bandstop_filter_pair(self, x, pair, srate):
        if pair is None:
            return x
        low, high = pair
        low = float(low)
        high = float(high)
        if low <= 0 or high <= low or high >= srate / 2.0:
            return x
        sos = signal.butter(4, [low, high], btype="bandstop", fs=srate, output="sos")
        try:
            return signal.sosfiltfilt(sos, x, axis=-1)
        except ValueError:
            return signal.sosfilt(sos, x, axis=-1)

    def _bandpass_filter_pair(self, x, pair, srate):
        if pair is None:
            return x
        low, high = pair
        low = float(low)
        high = float(high)
        if low <= 0 or high <= low or high >= srate / 2.0:
            return x
        sos = signal.butter(4, [low, high], btype="bandpass", fs=srate, output="sos")
        try:
            return signal.sosfiltfilt(sos, x, axis=-1)
        except ValueError:
            return signal.sosfilt(sos, x, axis=-1)

    def preprocess_for_metanet(self, window, already_filtered=False):
        """Preprocess one realtime window to match the offline MetaNet input shape.

        Offline training used:
            raw notch -> raw bandpass -> resample -> epoch windows -> model

        This online approximation applies filtering to the post-trigger window,
        then resamples it to the exact n_samples stored in the model meta.
        """
        x = np.asarray(window, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError("{} window must be channels x samples, got {}".format(self.name, x.shape))

        expected_channels = int(self.metanet_meta["n_channels"])
        if x.shape[0] != expected_channels:
            raise RuntimeError(
                "{} input channel count mismatch: expected {}, got {}".format(
                    self.name,
                    expected_channels,
                    x.shape[0],
                )
            )

        # Do not z-score or per-window standardize here, because the offline
        # training script did not save/apply a training-set scaler.
        srate = float(self.srate)

        if not already_filtered:
            # Scalar notch from offline meta, or band-stop pair from CLI.
            if self.metanet_notch not in (None, "", "None"):
                if isinstance(self.metanet_notch, (tuple, list)) and len(self.metanet_notch) == 2:
                    x = self._bandstop_filter_pair(x, self.metanet_notch, srate)
                else:
                    x = self._notch_filter_scalar(x, self.metanet_notch, srate)

            if self.metanet_bandpass is not None:
                x = self._bandpass_filter_pair(x, self.metanet_bandpass, srate)

        target_srate = float(self.metanet_meta.get("target_srate", self.srate))
        target_samples = int(self.metanet_meta["n_samples"])

        if x.shape[-1] != target_samples:
            x = signal.resample(x, target_samples, axis=-1)
        if self.input_scale != 1.0:
            x = x * self.input_scale

        # Shape expected by skorch: batch x channels x samples.
        return x[np.newaxis, :, :], target_srate

    def predict_metanet_artifact(self, window, already_filtered=False):
        x, target_srate = self.preprocess_for_metanet(window, already_filtered=already_filtered)
        input_std = float(np.std(x))
        x = np.ascontiguousarray(x, dtype=getattr(self, "metanet_input_dtype", np.float32))
        labels = self.metanet_model.predict(x)
        label = int(np.asarray(labels).ravel()[0])
        return {
            "label": label,
            "score": None,
            "meta": {
                "decoder": self.name,
                "mode": "new_metanet_artifact",
                "model_path": self.model_path,
                "params_path": str(self.metanet_params_path),
                "target_srate": target_srate,
                "already_filtered": bool(already_filtered),
                "input_std": input_std,
                "input_scale": self.input_scale,
                "model_meta": {
                    "selected_weight_choice": self.metanet_meta.get("selected_weight_choice"),
                    "n_channels": self.metanet_meta.get("n_channels"),
                    "n_samples": self.metanet_meta.get("n_samples"),
                    "channels": self.metanet_meta.get("channels"),
                },
            },
        }

    def predict_final_model(self, window):
        x = np.asarray(window, dtype=np.float64)
        if x.ndim == 2:
            x = x[np.newaxis, :, :]
        x, target_srate = self.resample_for_final_model(x)
        x = x.astype(np.float32, copy=False)
        try:
            labels = self.final_predict(x, srate=target_srate, model=self.final_model)
        except TypeError:
            labels = self.final_predict(x, model=self.final_model)
        label = int(np.asarray(labels).ravel()[0])
        return {
            "label": label,
            "score": None,
            "meta": {
                "decoder": self.name,
                "mode": "old_final_script",
                "model_path": self.model_path,
                "model_meta": self.final_meta,
            },
        }

    def predict(self, window, already_filtered=False):
        if self.mock_labels:
            if self.mock_random:
                label = random.choice(self.mock_labels)
            else:
                label = self.mock_labels[self.mock_index % len(self.mock_labels)]
            self.mock_index += 1
            return {
                "label": int(label),
                "score": 1.0,
                "meta": {
                    "decoder": self.name,
                    "mode": "mock_random" if self.mock_random else "mock",
                },
            }

        if self.metanet_model is not None:
            prediction = self.predict_metanet_artifact(window, already_filtered=already_filtered)
        elif self.decoder is None:
            if self.final_model is None:
                return {"label": None, "score": None, "meta": {"decoder": self.name, "mode": "disabled"}}
            prediction = self.predict_final_model(window)
        else:
            prediction = prediction_to_dict(self.decoder.predict(window))

        label = prediction.get("label")
        if label is not None:
            prediction["label"] = int(self.label_map.get(int(label), int(label)))
        return prediction

    def resample_for_final_model(self, x):
        target_srate = self.final_meta.get("target_srate", self.final_meta.get("srate", self.srate))
        try:
            target_srate = float(target_srate)
        except (TypeError, ValueError):
            target_srate = self.srate
        if target_srate <= 0 or abs(target_srate - self.srate) < 1e-6:
            return x, self.srate
        target_samples = max(1, int(round(x.shape[-1] * target_srate / self.srate)))
        return signal.resample(x, target_samples, axis=-1), target_srate



class HybridEEGController:
    def __init__(self, args):
        self.args = args
        self.packet_queue = queue.Queue(maxsize=200)
        self.stop_event = threading.Event()
        self.amp = BrainProductsRDA(
            device_address=(args.host, args.port),
            timeout=args.timeout,
        )
        self.reader = None
        self.srate = None
        self.channel_names = []
        self.ssvep_indices = []
        self.mi_indices = []
        self.ssvep_names = []
        self.mi_names = []
        self.ring = None
        self.active_epochs = []
        self.samples_seen = 0
        self.next_emit = None
        self.window_samples = None
        self.step_samples = None
        self.ssvep_decoder = None
        self.mi_decoder = None
        self.mi_stream_filter = None
        self.direct_mi_events = set()
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.log_file = None
        self.writer = None
        self.windows = []
        self.window_rows = []

    def setup_log(self):
        if not self.args.log_dir:
            return
        log_dir = Path(self.args.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path = log_dir / "hybrid_eeg_{}.csv".format(stamp)
        self.npz_path = log_dir / "hybrid_eeg_{}_windows.npz".format(stamp)
        self.meta_path = log_dir / "hybrid_eeg_{}.json".format(stamp)
        self.log_file = self.csv_path.open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(
            self.log_file,
            fieldnames=[
                "sample",
                "time_sec",
                "trigger_sample",
                "trigger_label",
                "stage",
                "label",
                "score",
                "prediction_json",
            ],
        )
        self.writer.writeheader()
        metadata = vars(self.args).copy()
        metadata.update(
            {
                "srate": self.srate,
                "ssvep_channels": self.ssvep_names,
                "mi_channels": self.mi_names,
                "decode_mode": self.args.decode_mode,
                "trigger_events": self.args.trigger_events,
                "direct_mi_events": self.args.direct_mi_events,
            }
        )
        self.meta_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        print("Hybrid EEG log CSV: {}".format(self.csv_path), flush=True)

    def connect(self):
        print("Connecting RDA for hybrid EEG {}:{} ...".format(self.args.host, self.args.port), flush=True)
        self.amp.connect_tcp()
        first = np.asarray(self.amp.recv(), dtype=np.float64)
        if first.ndim != 2 or first.shape[1] < 2:
            raise RuntimeError("invalid first RDA packet shape: {}".format(first.shape))

        self.srate = float(self.amp.srate or self.args.fallback_srate)
        total_channels = first.shape[1] - 1
        self.channel_names = self.amp.channel_names or [
            "CH{}".format(index + 1) for index in range(total_channels)
        ]
        self.ssvep_indices = resolve_channel_indices(
            parse_channels(self.args.ssvep_channels),
            self.channel_names,
            total_channels,
        )
        self.mi_indices = resolve_channel_indices(
            parse_channels(self.args.mi_channels),
            self.channel_names,
            total_channels,
        )
        self.ssvep_names = [self.channel_names[index] for index in self.ssvep_indices]
        self.mi_names = [self.channel_names[index] for index in self.mi_indices]

        self.window_samples = max(1, int(round(self.args.window_sec * self.srate)))
        self.step_samples = max(1, int(round(self.args.step_sec * self.srate)))
        if self.args.expected_srate > 0 and abs(self.srate - self.args.expected_srate) > 1e-6:
            print(
                "RDA sampling rate is {:.3f} Hz; models will receive software-resampled windows near {:.3f} Hz.".format(
                    self.srate,
                    self.args.expected_srate,
                ),
                flush=True,
            )
        if self.args.expected_window_samples > 0:
            expected_raw_samples = max(1, int(round(self.args.window_sec * self.srate)))
            if self.window_samples != expected_raw_samples:
                raise RuntimeError(
                    "Decode window mismatch: expected raw 1s window {} samples, got {} samples.".format(
                        expected_raw_samples,
                        self.window_samples,
                    )
                )

        self.ring = RingBuffer(size=self.window_samples)
        self.next_emit = self.window_samples
        self.trigger_events = set(parse_int_list(self.args.trigger_events))
        self.direct_mi_events = set(parse_int_list(self.args.direct_mi_events))

        needs_ssvep = self.args.decode_mode == "continuous"
        if self.args.decode_mode == "trigger":
            if not self.trigger_events:
                needs_ssvep = True
            else:
                needs_ssvep = bool(self.trigger_events - self.direct_mi_events)
        needs_mi = bool(self.direct_mi_events or needs_ssvep)
        if self.args.decode_mode == "trigger" and not self.trigger_events:
            needs_mi = True

        self.ssvep_decoder = StagedWindowDecoder(
            name="ssvep",
            srate=self.srate,
            channel_names=self.ssvep_names,
            model_path=self.args.ssvep_model_path if needs_ssvep else "",
            mock_sequence=self.args.mock_ssvep_sequence if needs_ssvep else "",
            label_map=self.args.ssvep_label_map,
            bandpass=self.args.ssvep_bandpass,
            notch=self.args.ssvep_notch,
            input_scale=1.0,
        )
        self.mi_decoder = StagedWindowDecoder(
            name="mi",
            srate=self.srate,
            channel_names=self.mi_names,
            model_path=self.args.mi_model_path,
            mock_sequence=self.args.mock_mi_sequence,
            label_map=self.args.mi_label_map,
            bandpass=self.args.mi_bandpass,
            notch=self.args.mi_notch,
            input_scale=self.args.mi_input_scale,
        )
        if getattr(self.mi_decoder, "metanet_model", None) is not None:
            self.mi_stream_filter = StreamingSOSFilter(
                srate=self.srate,
                n_channels=len(self.mi_indices),
                bandpass=getattr(self.mi_decoder, "metanet_bandpass", self.args.mi_bandpass),
                notch=getattr(self.mi_decoder, "metanet_notch", self.args.mi_notch),
            )
            print(
                "MI MetaNet realtime stream filter enabled: bandpass={} notch={}".format(
                    getattr(self.mi_decoder, "metanet_bandpass", self.args.mi_bandpass),
                    getattr(self.mi_decoder, "metanet_notch", self.args.mi_notch),
                ),
                flush=True,
            )

        if needs_ssvep and not self.ssvep_decoder.enabled():
            raise RuntimeError("SSVEP decoder is disabled; set --ssvep-model-path or --mock-ssvep-sequence")
        if needs_mi and not self.mi_decoder.enabled():
            raise RuntimeError("MI decoder is disabled; set --mi-model-path or --mock-mi-sequence")
        if not needs_ssvep and not self.ssvep_decoder.enabled():
            print("SSVEP decoder disabled; direct MI trigger labels will still run.", flush=True)
        if not self.mi_decoder.enabled():
            print("Warning: MI decoder disabled; SSVEP label 7 will not produce MI output.", flush=True)

        self.setup_log()
        self.append_packet(first)
        self.reader = RDAReader(self.amp, self.packet_queue, self.stop_event)
        self.reader.start()
        print(
            "Hybrid EEG ready: mode={} srate={:.3f}Hz window={:.3f}s/{} samples step={:.3f}s/{} samples ssvep_ch_count={} mi_ch_count={} direct_mi_events={}".format(
                self.args.decode_mode,
                self.srate,
                self.args.window_sec,
                self.window_samples,
                self.args.step_sec,
                self.step_samples,
                len(self.ssvep_names),
                len(self.mi_names),
                sorted(self.direct_mi_events),
            ),
            flush=True,
        )
        print("SSVEP channels: {}".format(self.ssvep_names), flush=True)
        print("MI channels: {}".format(self.mi_names), flush=True)

    def start_epoch(self, trigger_label, trigger_sample):
        trigger_label = int(trigger_label)
        if self.trigger_events and trigger_label not in self.trigger_events:
            return
        self.active_epochs.append(
            {
                "trigger_label": trigger_label,
                "trigger_sample": int(trigger_sample),
                "samples": 0,
                "ring": RingBuffer(size=self.window_samples),
                "mi_filtered_ring": RingBuffer(size=self.window_samples) if self.mi_stream_filter is not None else None,
            }
        )
        print(
            "EEG_EPOCH_START trigger_label={} trigger_sample={} time={:.3f}s".format(
                trigger_label,
                trigger_sample,
                trigger_sample / self.srate,
            ),
            flush=True,
        )

    def send_stage(self, stage, prediction, sample, window, trigger_label=0, trigger_sample=0):
        label = prediction.get("label") if isinstance(prediction, dict) else prediction
        score = prediction.get("score") if isinstance(prediction, dict) else None
        if label is None:
            return
        label = int(label)
        payload = {
            "source": "eeg",
            "stage": stage,
            "command": label,
            "predicted_label": label,
            "score": score,
            "sample": int(sample),
            "time_sec": float(sample / self.srate),
            "trigger_label": int(trigger_label),
            "target_label": int(trigger_label),
            "trigger_sample": int(trigger_sample),
        }
        self.udp.sendto(
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            (self.args.eeg_host, self.args.eeg_port),
        )
        if self.args.status_port > 0:
            self.udp.sendto(
                json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                (self.args.status_host, self.args.status_port),
            )
        print(
            "HYBRID_EEG stage={} trigger_label={} sample={} time={:.3f}s label={} score={}".format(
                stage,
                trigger_label,
                sample,
                sample / self.srate,
                label,
                score,
            ),
            flush=True,
        )
        if self.writer is not None:
            self.writer.writerow(
                {
                    "sample": int(sample),
                    "time_sec": "{:.6f}".format(sample / self.srate),
                    "trigger_sample": int(trigger_sample),
                    "trigger_label": int(trigger_label),
                    "stage": stage,
                    "label": label,
                    "score": "" if score is None else "{:.6f}".format(float(score)),
                    "prediction_json": json.dumps(prediction, ensure_ascii=False, default=str),
                }
            )
            self.log_file.flush()
        if self.args.save_windows:
            self.windows.append(np.asarray(window, dtype=np.float64))
            self.window_rows.append(
                {
                    "sample": int(sample),
                    "time": float(sample / self.srate),
                    "trigger_sample": int(trigger_sample),
                    "trigger_label": int(trigger_label),
                    "stage": stage,
                    "label": label,
                    "score": np.nan if score is None else float(score),
                }
            )

    def decode_window(
        self,
        sample_index,
        window_source=None,
        trigger_label=0,
        trigger_sample=0,
        mi_window_override=None,
        mi_already_filtered=False,
    ):
        if window_source is None:
            all_window = np.asarray(self.ring.get_all(), dtype=np.float64).T
        else:
            all_window = np.asarray(window_source, dtype=np.float64).T
        ssvep_window = all_window[self.ssvep_indices, :]
        mi_window = (
            np.asarray(mi_window_override, dtype=np.float64)
            if mi_window_override is not None
            else all_window[self.mi_indices, :]
        )

        if int(trigger_label) in self.direct_mi_events:
            if not self.mi_decoder.enabled():
                print(
                    "IGNORE trigger_label={} reason=direct_mi_decoder_disabled".format(trigger_label),
                    flush=True,
                )
                return
            mi_prediction = self.mi_decoder.predict(mi_window, already_filtered=mi_already_filtered)
            self.send_stage(
                "mi",
                mi_prediction,
                sample_index,
                mi_window,
                trigger_label=trigger_label,
                trigger_sample=trigger_sample,
            )
            return

        if not self.ssvep_decoder.enabled():
            print(
                "IGNORE trigger_label={} reason=ssvep_decoder_disabled".format(trigger_label),
                flush=True,
            )
            return

        ssvep_prediction = self.ssvep_decoder.predict(ssvep_window)
        ssvep_label = ssvep_prediction.get("label")
        self.send_stage(
            "ssvep",
            ssvep_prediction,
            sample_index,
            ssvep_window,
            trigger_label=trigger_label,
            trigger_sample=trigger_sample,
        )

        if ssvep_label == self.args.mi_gate_label and self.mi_decoder.enabled():
            mi_prediction = self.mi_decoder.predict(mi_window, already_filtered=mi_already_filtered)
            self.send_stage(
                "mi",
                mi_prediction,
                sample_index,
                mi_window,
                trigger_label=trigger_label,
                trigger_sample=trigger_sample,
            )

    def append_packet(self, packet):
        eeg = np.asarray(packet[:, :-1], dtype=np.float64)
        triggers = np.asarray(np.rint(packet[:, -1]), dtype=np.int32)
        for sample, trigger in zip(eeg, triggers):
            self.samples_seen += 1
            mi_filtered_sample = None
            if self.mi_stream_filter is not None:
                mi_filtered_sample = self.mi_stream_filter.process(sample[self.mi_indices])

            if self.args.decode_mode == "continuous":
                self.ring.append(sample)
                if self.samples_seen >= self.next_emit and self.ring.isfull():
                    self.decode_window(self.samples_seen)
                    self.next_emit += self.step_samples
            else:
                still_active = []
                for epoch in self.active_epochs:
                    epoch["ring"].append(sample)
                    if epoch.get("mi_filtered_ring") is not None and mi_filtered_sample is not None:
                        epoch["mi_filtered_ring"].append(mi_filtered_sample)
                    epoch["samples"] += 1
                    if epoch["samples"] >= self.window_samples and epoch["ring"].isfull():
                        window = np.asarray(epoch["ring"].get_all(), dtype=np.float64)
                        mi_window = None
                        mi_filtered = False
                        if epoch.get("mi_filtered_ring") is not None and epoch["mi_filtered_ring"].isfull():
                            mi_window = np.asarray(epoch["mi_filtered_ring"].get_all(), dtype=np.float64).T
                            mi_filtered = True
                        self.decode_window(
                            self.samples_seen,
                            window_source=window,
                            trigger_label=epoch["trigger_label"],
                            trigger_sample=epoch["trigger_sample"],
                            mi_window_override=mi_window,
                            mi_already_filtered=mi_filtered,
                        )
                    else:
                        still_active.append(epoch)
                self.active_epochs = still_active

                if trigger != 0:
                    # The marker sample itself is not included. The new epoch starts
                    # collecting from the next EEG sample, i.e. post-label EEG.
                    self.start_epoch(trigger, self.samples_seen)

    def run(self):
        self.connect()
        started_at = time.perf_counter()
        try:
            while not self.stop_event.is_set():
                if self.args.duration > 0 and time.perf_counter() - started_at >= self.args.duration:
                    break
                try:
                    packet = self.packet_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                self.append_packet(packet)
        except KeyboardInterrupt:
            print("Stopping hybrid EEG controller ...", flush=True)
        finally:
            self.close()

    def save_windows_npz(self):
        if not self.args.save_windows or not self.windows or not self.args.log_dir:
            return
        try:
            windows = np.stack(self.windows).astype(np.float64)
        except ValueError:
            windows = np.empty(len(self.windows), dtype=object)
            windows[:] = [np.asarray(window, dtype=np.float64) for window in self.windows]
        np.savez_compressed(
            self.npz_path,
            windows=windows,
            srate=np.asarray([self.srate], dtype=np.float64),
            samples=np.asarray([row["sample"] for row in self.window_rows], dtype=np.int64),
            times=np.asarray([row["time"] for row in self.window_rows], dtype=np.float64),
            trigger_samples=np.asarray(
                [row["trigger_sample"] for row in self.window_rows],
                dtype=np.int64,
            ),
            trigger_labels=np.asarray(
                [row["trigger_label"] for row in self.window_rows],
                dtype=np.int32,
            ),
            stages=np.asarray([row["stage"] for row in self.window_rows]),
            labels=np.asarray([row["label"] for row in self.window_rows], dtype=np.int32),
            scores=np.asarray([row["score"] for row in self.window_rows], dtype=np.float64),
        )
        print("Saved hybrid EEG windows: {}".format(self.npz_path), flush=True)

    def close(self):
        self.stop_event.set()
        if self.reader is not None and self.reader.error is not None:
            print("Hybrid EEG reader stopped with error: {}".format(self.reader.error), flush=True)
        self.save_windows_npz()
        if self.log_file is not None:
            self.log_file.close()
            print("Saved hybrid EEG log: {}".format(self.csv_path), flush=True)
        self.udp.close()
        try:
            self.amp.close_connection()
        except Exception:
            pass


def make_parser():
    parser = argparse.ArgumentParser(description="Realtime staged SSVEP->MI EEG controller.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=51245)
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--fallback-srate", type=float, default=FORMAL_EEG_SRATE)
    parser.add_argument("--expected-srate", type=float, default=FORMAL_EEG_SRATE)
    parser.add_argument("--expected-window-samples", type=int, default=DECODE_WINDOW_SAMPLES)
    parser.add_argument("--allow-srate-mismatch", action="store_true")
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--eeg-host", default="127.0.0.1")
    parser.add_argument("--eeg-port", type=int, default=53002)
    parser.add_argument("--status-host", default="127.0.0.1")
    parser.add_argument("--status-port", type=int, default=0)

    parser.add_argument("--ssvep-model-path", default="")
    parser.add_argument("--ssvep-channels", default=FORMAL_EEG_CHANNELS_CSV)
    parser.add_argument("--ssvep-bandpass", type=parse_optional_float_pair, default=(7.0, 55.0))
    parser.add_argument("--ssvep-notch", type=parse_optional_float_pair, default=None)
    parser.add_argument("--ssvep-label-map", default="0:5,1:6,2:7,5:5,6:6,7:7")
    parser.add_argument("--mock-ssvep-sequence", default="")

    parser.add_argument("--mi-model-path", default="")
    parser.add_argument("--mi-channels", default=FORMAL_EEG_CHANNELS_CSV)
    parser.add_argument("--mi-bandpass", type=parse_optional_float_pair, default=(8.0, 30.0))
    parser.add_argument("--mi-notch", type=parse_optional_float_pair, default=None)
    parser.add_argument("--mi-label-map", default="0:1,1:2,2:3,3:4")
    parser.add_argument("--mi-input-scale", type=float, default=1.0)
    parser.add_argument("--mock-mi-sequence", default="")

    parser.add_argument("--window-sec", type=float, default=DECODE_WINDOW_SEC)
    parser.add_argument("--step-sec", type=float, default=DECODE_STEP_SEC)
    parser.add_argument("--decode-mode", choices=["trigger", "continuous"], default="trigger")
    parser.add_argument(
        "--trigger-events",
        default="1,2,3,4,5,6,7",
        help="RDA trigger labels that start a post-label EEG window",
    )
    parser.add_argument(
        "--direct-mi-events",
        default="",
        help="optional trigger labels decoded directly by MI with no SSVEP gate; empty keeps SSVEP-first logic",
    )
    parser.add_argument("--mi-gate-label", type=int, default=7)
    parser.add_argument("--log-dir", default="")
    parser.add_argument("--save-windows", action="store_true")
    return parser


if __name__ == "__main__":
    HybridEEGController(make_parser().parse_args()).run()

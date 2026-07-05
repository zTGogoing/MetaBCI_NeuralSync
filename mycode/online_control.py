# -*- coding: utf-8 -*-
"""
Minimal motor-imagery demo for local BrainVision RDA data.

What it does
------------
1. Reads realtime EEG from BrainVision Recorder RDA, default 127.0.0.1:51244.
2. Shows a simple left-hand / right-hand cue.
3. Locally marks left hand as 1 and right hand as 2 at cue onset.
4. Shows the labels as vertical lines on the realtime waveform.
5. Sends continuous or trigger-gated windows to metabci.brainda.online for EEG decoding.
6. Saves online control logs/windows if --control-log-dir is set.
7. Does not save full raw EEG; use bp_rda_recorder.py as the raw recording process.

Run
---
python MetaBCI/mycode/my_mi_demo.py

Pick channels by name:
python MetaBCI/mycode/my_mi_demo.py --channels c3,cz,c4

Send labels to a serial trigger device as well:
python MetaBCI/mycode/my_mi_demo.py --serial-port COM8

Note
----
RDA is a data-output protocol. The local labels are aligned and displayed in this
demo, but they are not written back into BrainVision Recorder unless you also
send them through a real marker channel, for example serial/parallel/trigger box.
"""

import argparse
import csv
import datetime
import json
import queue
import random
import socket
import sys
import threading
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def find_metabci_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / "metabci").is_dir():
            return parent
    raise RuntimeError("Could not find MetaBCI package root containing 'metabci'.")


PACKAGE_ROOT = find_metabci_root()
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from metabci.brainflow.amplifiers import BrainProductsRDA, RingBuffer  # noqa: E402
from online_decoders import build_online_decoder  # noqa: E402


LABELS = {
    1: {"name": "Left Hand", "short": "L", "color": "#2563eb"},
    2: {"name": "Right Hand", "short": "R", "color": "#dc2626"},
}


def parse_channels(value):
    if value is None or value.strip() == "":
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_int_list(value):
    if value is None or value.strip() == "":
        return []
    return [int(item.strip()) for item in value.split(",") if item.strip()]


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


def resolve_channel_indices(channel_args, channel_names, total_channels, max_channels):
    if not channel_args:
        return list(range(min(max_channels, total_channels)))

    if all(item.lstrip("-").isdigit() for item in channel_args):
        indices = [int(item) for item in channel_args]
    else:
        name_to_index = {name.upper(): i for i, name in enumerate(channel_names)}
        indices = []
        for name in channel_args:
            key = name.upper()
            if key not in name_to_index:
                raise ValueError(
                    "channel '{}' not found. Available preview: {}".format(
                        name, channel_names[:20]
                    )
                )
            indices.append(name_to_index[key])

    bad = [index for index in indices if index < 0 or index >= total_channels]
    if bad:
        raise ValueError("channel index out of range: {}".format(bad))
    return indices


def append_to_stream_buffer(buffer, values, filled_points):
    values = np.asarray(values)
    if values.ndim == 1:
        values = values.reshape(-1, 1)

    existing = buffer[:filled_points]
    combined = np.vstack((existing, values))
    if combined.shape[0] > buffer.shape[0]:
        combined = combined[-buffer.shape[0]:]

    buffer[:] = np.nan
    buffer[: combined.shape[0]] = combined
    return combined.shape[0]


def make_time_axis(filled_points, total_points, srate):
    if filled_points <= 0:
        return np.asarray([])
    start_time = max(0.0, (total_points - filled_points) / srate)
    return start_time + np.arange(filled_points) / srate


def robust_spacing(buffer, fallback):
    valid = buffer[np.isfinite(buffer)]
    if valid.size == 0:
        return fallback
    centered = valid - np.nanmedian(valid)
    level = np.nanpercentile(np.abs(centered), 95)
    if not np.isfinite(level) or level <= 0:
        return fallback
    return max(fallback, level * 4)


class SerialMarker:
    def __init__(self, port, baudrate, pulse_ms):
        self.port_name = port
        self.baudrate = baudrate
        self.pulse_ms = pulse_ms
        self.serial = None
        if port:
            import serial

            self.serial = serial.Serial(port=port, baudrate=baudrate)
            self.write(0)

    def write(self, label):
        if self.serial is not None:
            self.serial.write(bytes([int(label)]))

    def pulse(self, label):
        if self.serial is None:
            return
        self.write(label)
        threading.Timer(self.pulse_ms / 1000.0, self.write, args=(0,)).start()

    def close(self):
        if self.serial is not None:
            self.write(0)
            self.serial.close()
            self.serial = None


class UDPCommandSender:
    """Send EEG decoded commands to hybrid_command_router.py."""

    def __init__(self, host, port):
        self.host = host
        self.port = int(port) if port else 0
        self.sock = None
        self.enabled = bool(host and self.port > 0)
        if self.enabled:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            print("EEG command UDP output: {}:{}".format(self.host, self.port))

    def send_prediction(self, command, result, score):
        if not self.enabled or command is None:
            return
        payload = {
            "source": "eeg",
            "command": int(command),
            "predicted_label": int(command),
            "score": None if score is None else float(score),
            "time_sec": float(result["time"]),
            "sample": int(result["sample"]),
            "trigger_label": int(result["label"]),
            "window_source": result["source"],
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.sock.sendto(data, (self.host, self.port))

    def close(self):
        if self.sock is not None:
            self.sock.close()
            self.sock = None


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


class ControlLogger:
    """Save online decoding/control results without replacing raw EEG recording."""

    def __init__(self, log_dir, session_name, args, srate, channel_names):
        self.log_dir = Path(log_dir) if log_dir else None
        self.session_name = session_name or "online_control"
        self.args = args
        self.srate = float(srate)
        self.channel_names = list(channel_names)
        self.csv_file = None
        self.writer = None
        self.windows = []
        self.window_rows = []
        self.last_saved_window_count = 0

        if self.log_dir is None:
            self.enabled = False
            return

        self.enabled = True
        self.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.base_path = self.log_dir / "{}_{}".format(self.session_name, stamp)
        self.csv_path = self.base_path.with_suffix(".csv")
        self.meta_path = self.base_path.with_suffix(".json")
        self.windows_path = self.base_path.with_name("{}_windows.npz".format(self.base_path.name))

        self.csv_file = self.csv_path.open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(
            self.csv_file,
            fieldnames=[
                "time_sec",
                "sample",
                "epoch_start_sample",
                "source",
                "trigger_label",
                "predicted_label",
                "score",
                "window_offset_start_sec",
                "window_offset_stop_sec",
                "prediction_json",
            ],
        )
        self.writer.writeheader()

        metadata = {
            "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "srate": self.srate,
            "channels": self.channel_names,
            "host": args.host,
            "port": args.port,
            "classifier_events": args.classifier_events,
            "classifier_window": args.classifier_window,
            "classifier_step": args.classifier_step,
            "classifier_epoch": args.classifier_epoch,
            "classifier_trigger_source": args.classifier_trigger_source,
            "decoder_kind": args.decoder_kind,
            "decoder_bandpass": args.decoder_bandpass,
            "decoder_notch": args.decoder_notch,
            "model_path": args.model_path,
            "eeg_command_udp_host": args.eeg_command_udp_host,
            "eeg_command_udp_port": args.eeg_command_udp_port,
            "save_control_windows": bool(args.save_control_windows),
            "control_window_save_every": int(args.control_window_save_every),
            "csv_path": str(self.csv_path),
            "windows_path": str(self.windows_path) if args.save_control_windows else None,
        }
        self.meta_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )

        print("Control log CSV: {}".format(self.csv_path))
        print("Control log metadata: {}".format(self.meta_path))
        if args.save_control_windows:
            print("Control windows will be saved on exit: {}".format(self.windows_path))

    def write_result(self, result, predicted_label, score):
        if not self.enabled:
            return

        prediction = result.get("prediction")
        if not isinstance(prediction, dict):
            prediction = {"label": prediction}
        offset_start, offset_stop = result["window_offset"]
        row = {
            "time_sec": "{:.6f}".format(float(result["time"])),
            "sample": int(result["sample"]),
            "epoch_start_sample": int(result["epoch_start_sample"]),
            "source": result["source"],
            "trigger_label": int(result["label"]),
            "predicted_label": "" if predicted_label is None else int(predicted_label),
            "score": "" if score is None else "{:.6f}".format(float(score)),
            "window_offset_start_sec": "{:.6f}".format(float(offset_start)),
            "window_offset_stop_sec": "{:.6f}".format(float(offset_stop)),
            "prediction_json": json.dumps(prediction, ensure_ascii=False, default=str),
        }
        self.writer.writerow(row)
        self.csv_file.flush()

        if self.args.save_control_windows:
            self.windows.append(np.asarray(result["window"], dtype=np.float64))
            self.window_rows.append(
                {
                    "time": float(result["time"]),
                    "sample": int(result["sample"]),
                    "epoch_start_sample": int(result["epoch_start_sample"]),
                    "source": str(result["source"]),
                    "trigger_label": int(result["label"]),
                    "predicted_label": None if predicted_label is None else int(predicted_label),
                    "score": None if score is None else float(score),
                    "window_offset": (float(offset_start), float(offset_stop)),
                }
            )
            if (
                self.args.control_window_save_every > 0
                and len(self.windows) % int(self.args.control_window_save_every) == 0
            ):
                self.save_windows_npz()

    def save_windows_npz(self):
        if not self.args.save_control_windows or not self.windows:
            return
        if len(self.windows) == self.last_saved_window_count:
            return

        tmp_path = self.windows_path.with_suffix(".tmp.npz")
        try:
            predicted_labels = [
                -1 if row["predicted_label"] is None else int(row["predicted_label"])
                for row in self.window_rows
            ]
            scores = [
                np.nan if row["score"] is None else float(row["score"])
                for row in self.window_rows
            ]
            np.savez_compressed(
                tmp_path,
                windows=np.asarray(self.windows, dtype=np.float64),
                srate=np.asarray([self.srate], dtype=np.float64),
                channel_names=np.asarray(self.channel_names),
                samples=np.asarray([row["sample"] for row in self.window_rows], dtype=np.int64),
                times=np.asarray([row["time"] for row in self.window_rows], dtype=np.float64),
                epoch_start_samples=np.asarray(
                    [row["epoch_start_sample"] for row in self.window_rows],
                    dtype=np.int64,
                ),
                trigger_labels=np.asarray(
                    [row["trigger_label"] for row in self.window_rows],
                    dtype=np.int32,
                ),
                predicted_labels=np.asarray(predicted_labels, dtype=np.int32),
                scores=np.asarray(scores, dtype=np.float64),
                window_offsets=np.asarray(
                    [row["window_offset"] for row in self.window_rows],
                    dtype=np.float64,
                ),
                sources=np.asarray([row["source"] for row in self.window_rows]),
            )
            tmp_path.replace(self.windows_path)
            self.last_saved_window_count = len(self.windows)
            print("Saved control windows: {} ({} windows)".format(self.windows_path, len(self.windows)))
        except Exception as exc:
            print("Could not save control windows yet: {}".format(exc))

    def close(self):
        if not self.enabled:
            return

        if self.args.save_control_windows and self.windows:
            self.save_windows_npz()

        if self.csv_file is not None:
            self.csv_file.close()
            self.csv_file = None
            print("Saved control log: {}".format(self.csv_path))


class OnlineWindowClassifier:
    """Online EEG window processor.

    ``trigger_source="continuous"`` decodes every step_sec once one full window
    has been collected. The other modes keep the older trigger-gated behavior:
    a short decoding epoch starts after an accepted marker label appears.
    """

    def __init__(
        self,
        srate,
        indices,
        labels,
        window_sec=1.0,
        step_sec=1.0,
        epoch_sec=4.0,
        events=None,
        trigger_source="software",
        decoder_kind="bandpower_mi",
        decoder_bandpass=(8.0, 30.0),
        decoder_notch=None,
        model_path=None,
    ):
        self.srate = float(srate)
        self.indices = list(indices)
        self.labels = list(labels)
        self.window_samples = max(1, int(round(window_sec * self.srate)))
        self.step_samples = max(1, int(round(step_sec * self.srate)))
        self.epoch_samples = max(self.window_samples, int(round(epoch_sec * self.srate)))
        self.events = set(int(item) for item in (events or []))
        self.trigger_source = trigger_source
        self.samples_seen = 0
        self.active_epochs = []
        self.continuous_ring = RingBuffer(size=self.window_samples)
        self.continuous_next_emit = self.window_samples
        self.decoder = build_online_decoder(
            kind=decoder_kind,
            srate=self.srate,
            channel_names=self.labels,
            model_path=model_path,
            bandpass=decoder_bandpass,
            notch=decoder_notch,
        )

    def start_epoch(self, label, sample_index, source):
        label = int(label)
        if self.events and label not in self.events:
            return

        self.active_epochs.append(
            {
                "label": label,
                "source": source,
                "start_sample": int(sample_index),
                "samples_seen": 0,
                "next_emit": self.window_samples,
                "ring": RingBuffer(size=self.window_samples),
            }
        )
        print(
            "start online epoch label={} source={} sample={} time={:.3f}s".format(
                label,
                source,
                int(sample_index),
                int(sample_index) / self.srate,
            )
        )

    def append_packet(self, packet, chunk_start):
        outputs = []
        selected = np.asarray(packet[:, self.indices], dtype=np.float64)
        triggers = np.asarray(np.rint(packet[:, -1]), dtype=np.int32)

        for local_i, sample in enumerate(selected):
            global_sample = int(chunk_start + local_i)
            self.samples_seen += 1

            if self.trigger_source == "continuous":
                self.continuous_ring.append(sample)
                if (
                    self.samples_seen >= self.continuous_next_emit
                    and self.continuous_ring.isfull()
                ):
                    window = np.asarray(self.continuous_ring.get_all(), dtype=np.float64).T
                    prediction = self.predict_window(window)
                    stop_sample = global_sample + 1
                    start_sample = max(0, stop_sample - self.window_samples)
                    outputs.append(
                        {
                            "sample": stop_sample,
                            "time": stop_sample / self.srate,
                            "epoch_start_sample": start_sample,
                            "label": 0,
                            "source": "continuous",
                            "window_offset": (start_sample / self.srate, stop_sample / self.srate),
                            "window": window,
                            "prediction": prediction,
                        }
                    )
                    self.continuous_next_emit += self.step_samples
                continue

            if self.trigger_source in ("rda", "both") and triggers[local_i] != 0:
                self.start_epoch(triggers[local_i], global_sample, source="rda")

            still_active = []
            for epoch in self.active_epochs:
                epoch["ring"].append(sample)
                epoch["samples_seen"] += 1

                if (
                    epoch["samples_seen"] >= epoch["next_emit"]
                    and epoch["ring"].isfull()
                ):
                    window = np.asarray(epoch["ring"].get_all(), dtype=np.float64).T
                    prediction = self.predict_window(window)
                    offset_stop = epoch["next_emit"] / self.srate
                    offset_start = offset_stop - self.window_samples / self.srate
                    outputs.append(
                        {
                            "sample": global_sample + 1,
                            "time": (global_sample + 1) / self.srate,
                            "epoch_start_sample": epoch["start_sample"],
                            "label": epoch["label"],
                            "source": epoch["source"],
                            "window_offset": (offset_start, offset_stop),
                            "window": window,
                            "prediction": prediction,
                        }
                    )
                    epoch["next_emit"] += self.step_samples

                if epoch["samples_seen"] < self.epoch_samples:
                    still_active.append(epoch)
                else:
                    print(
                        "finish online epoch label={} source={} start_sample={}".format(
                            epoch["label"],
                            epoch["source"],
                            epoch["start_sample"],
                        )
                    )
            self.active_epochs = still_active
        return outputs

    def predict_window(self, window):
        """Decode one EEG window shaped as channels x samples."""

        prediction = self.decoder.predict(window)
        if hasattr(prediction, "to_dict"):
            return prediction.to_dict()
        if isinstance(prediction, dict):
            return prediction
        return {"label": prediction}


class MIDemo:
    def __init__(self, args):
        self.args = args
        if self.args.passive and self.args.classifier_trigger_source == "software":
            self.args.classifier_trigger_source = "rda"
            print("Passive mode uses RDA triggers for window classification.")
        self.packet_queue = queue.Queue(maxsize=200)
        self.stop_event = threading.Event()
        self.amp = BrainProductsRDA(
            device_address=(args.host, args.port),
            timeout=args.timeout,
        )
        self.marker_output = SerialMarker(
            port=args.serial_port,
            baudrate=args.serial_baudrate,
            pulse_ms=args.marker_pulse_ms,
        )
        self.eeg_command_sender = UDPCommandSender(
            host=args.eeg_command_udp_host,
            port=args.eeg_command_udp_port,
        )

        self.reader = None
        self.srate = None
        self.channel_names = None
        self.indices = None
        self.labels = None

        self.buffer = None
        self.trigger_buffer = None
        self.window_classifier = None
        self.control_logger = None
        self.last_window_result = None
        self.filled_points = 0
        self.total_points = 0
        self.local_markers = []
        self.marker_artists = []

        self.protocol = self.make_protocol()
        self.trial_index = 0
        self.phase = "passive" if self.args.passive else "prepare"
        self.phase_start = time.perf_counter()
        self.current_label = None

        self.fig = None
        self.ax_cue = None
        self.ax_wave = None
        self.cue_text = None
        self.status_text = None
        self.lines = []
        self.spacing = args.spacing

    def make_protocol(self):
        if self.args.passive:
            return []
        labels = [1, 2] * ((self.args.trials + 1) // 2)
        labels = labels[: self.args.trials]
        if self.args.shuffle:
            random.shuffle(labels)
        return labels

    def connect(self):
        print("Connecting BrainVision RDA {}:{} ...".format(self.args.host, self.args.port))
        self.amp.connect_tcp()
        print("Waiting for first EEG packet...")
        first = np.asarray(self.amp.recv(), dtype=np.float64)
        if first.ndim != 2 or first.shape[1] < 2:
            raise RuntimeError("invalid first packet shape: {}".format(first.shape))

        self.srate = self.amp.srate or self.args.fallback_srate
        total_channels = first.shape[1] - 1
        self.channel_names = self.amp.channel_names or [
            "CH{}".format(index) for index in range(total_channels)
        ]
        self.indices = resolve_channel_indices(
            parse_channels(self.args.channels),
            self.channel_names,
            total_channels,
            self.args.max_channels,
        )
        self.labels = [self.channel_names[index] for index in self.indices]

        buffer_points = max(2, int(self.args.window * self.srate))
        self.buffer = np.full((buffer_points, len(self.indices)), np.nan)
        self.trigger_buffer = np.full((buffer_points, 1), np.nan)

        if self.args.enable_window_classifier:
            self.window_classifier = OnlineWindowClassifier(
                srate=self.srate,
                indices=self.indices,
                labels=self.labels,
                window_sec=self.args.classifier_window,
                step_sec=self.args.classifier_step,
                epoch_sec=self.args.classifier_epoch,
                events=parse_int_list(self.args.classifier_events),
                trigger_source=self.args.classifier_trigger_source,
                decoder_kind=self.args.decoder_kind,
                decoder_bandpass=self.args.decoder_bandpass,
                decoder_notch=self.args.decoder_notch,
                model_path=self.args.model_path,
            )
            print(
                "Online window classifier enabled: window={:.3f}s step={:.3f}s epoch={:.3f}s source={} events={} decoder={} channels={}".format(
                    self.args.classifier_window,
                    self.args.classifier_step,
                    self.args.classifier_epoch,
                    self.args.classifier_trigger_source,
                    self.args.classifier_events,
                    self.args.decoder_kind,
                    self.labels,
                )
            )

        if self.args.control_log_dir:
            self.control_logger = ControlLogger(
                log_dir=self.args.control_log_dir,
                session_name=self.args.control_log_name,
                args=self.args,
                srate=self.srate,
                channel_names=self.labels,
            )

        self.append_packet(first)

        print("Connected: {} channels, {:.3f} Hz".format(total_channels, self.srate))
        print("Showing channels: {}".format(self.labels))
        if self.args.passive:
            if self.args.classifier_trigger_source == "continuous":
                print("Passive mode: continuous decoding; RDA markers are only displayed/logged.")
            else:
                print("Passive mode: no local MI cue; RDA markers drive online windows.")
        else:
            print("Protocol: {}".format([LABELS[label]["name"] for label in self.protocol]))

    def start_reader(self):
        self.reader = RDAReader(self.amp, self.packet_queue, self.stop_event)
        self.reader.start()

    def append_packet(self, packet):
        packet = np.asarray(packet, dtype=np.float64)
        chunk_start = self.total_points

        if self.window_classifier is not None:
            for result in self.window_classifier.append_packet(packet, chunk_start):
                self.last_window_result = result
                prediction = result["prediction"]
                predicted_label = prediction.get("label") if isinstance(prediction, dict) else prediction
                score = prediction.get("score") if isinstance(prediction, dict) else None
                print(
                    "online window source={} trigger_label={} window={:.1f}-{:.1f}s @ {:.3f}s sample={} prediction={}".format(
                        result["source"],
                        result["label"],
                        result["window_offset"][0],
                        result["window_offset"][1],
                        result["time"],
                        result["sample"],
                        result["prediction"],
                    )
                )
                print(
                    "CONTROL_RESULT time={:.3f}s sample={} trigger_label={} predicted_label={} score={}".format(
                        result["time"],
                        result["sample"],
                        result["label"],
                        predicted_label,
                        score,
                    )
                )
                if self.control_logger is not None:
                    self.control_logger.write_result(result, predicted_label, score)
                self.eeg_command_sender.send_prediction(predicted_label, result, score)

        old_filled = self.filled_points
        self.filled_points = append_to_stream_buffer(
            self.buffer,
            packet[:, self.indices],
            old_filled,
        )
        append_to_stream_buffer(self.trigger_buffer, packet[:, -1], old_filled)
        self.total_points += packet.shape[0]

    def drain_packets(self):
        while True:
            try:
                packet = self.packet_queue.get_nowait()
            except queue.Empty:
                break
            self.append_packet(packet)

    def current_sample_index(self):
        return self.total_points

    def add_local_marker(self, label):
        sample_index = self.current_sample_index()
        self.local_markers.append((sample_index, label))
        self.marker_output.pulse(label)
        if (
            self.window_classifier is not None
            and self.window_classifier.trigger_source in ("software", "both")
        ):
            self.window_classifier.start_epoch(label, sample_index, source="software")
        print(
            "marker label={} ({}) at {:.3f}s".format(
                label,
                LABELS[label]["name"],
                sample_index / self.srate,
            )
        )

    def setup_figure(self):
        plt.ion()
        self.fig = plt.figure(figsize=(13, 8))
        self.fig.canvas.manager.set_window_title("MetaBCI MI demo")
        grid = self.fig.add_gridspec(2, 1, height_ratios=[1, 3])
        self.ax_cue = self.fig.add_subplot(grid[0, 0])
        self.ax_wave = self.fig.add_subplot(grid[1, 0])

        self.ax_cue.set_axis_off()
        self.cue_text = self.ax_cue.text(
            0.5,
            0.55,
            "",
            ha="center",
            va="center",
            fontsize=42,
            fontweight="bold",
            transform=self.ax_cue.transAxes,
        )
        self.status_text = self.ax_cue.text(
            0.5,
            0.12,
            "",
            ha="center",
            va="center",
            fontsize=15,
            transform=self.ax_cue.transAxes,
        )

        x = make_time_axis(self.filled_points, self.total_points, self.srate)
        visible = self.buffer[: self.filled_points]
        centered = visible - np.nanmedian(visible, axis=0, keepdims=True)
        offsets = np.arange(len(self.indices))[::-1] * self.spacing

        for channel_i, label in enumerate(self.labels):
            line, = self.ax_wave.plot(
                x,
                centered[:, channel_i] + offsets[channel_i],
                lw=0.9,
                label=label,
            )
            self.lines.append(line)

        self.ax_wave.set_xlim(0, self.args.window)
        self.ax_wave.set_ylim(-self.spacing, offsets[0] + self.spacing)
        self.ax_wave.set_yticks(offsets)
        self.ax_wave.set_yticklabels(self.labels)
        self.ax_wave.set_xlabel("Elapsed time (s)")
        title = (
            "Realtime EEG | RDA markers drive online decoding"
            if self.args.passive
            else "Realtime EEG | local MI labels: left=1, right=2"
        )
        self.ax_wave.set_title(title)
        self.ax_wave.grid(True, axis="x", alpha=0.25)

        if self.args.passive:
            self.set_passive_text()
        else:
            self.set_prepare_text()
        plt.show(block=False)

    def set_passive_text(self):
        self.cue_text.set_text("RDA Monitor")
        self.cue_text.set_color("#111827")
        self.status_text.set_text("Waiting for RDA markers from brainstim/BP")

    def set_prepare_text(self):
        self.cue_text.set_text("+")
        self.cue_text.set_color("#111827")
        self.status_text.set_text(
            "Trial {}/{} | Prepare".format(self.trial_index + 1, len(self.protocol))
        )

    def set_rest_text(self):
        self.cue_text.set_text("Rest")
        self.cue_text.set_color("#111827")
        self.status_text.set_text(
            "Trial {}/{} | Rest".format(self.trial_index + 1, len(self.protocol))
        )

    def set_cue_text(self, label):
        info = LABELS[label]
        arrow = "<--" if label == 1 else "-->"
        self.cue_text.set_text("{}\n{}".format(info["name"], arrow))
        self.cue_text.set_color(info["color"])
        self.status_text.set_text(
            "Trial {}/{} | label {}".format(
                self.trial_index + 1,
                len(self.protocol),
                label,
            )
        )

    def update_protocol(self):
        now = time.perf_counter()
        elapsed = now - self.phase_start

        if self.phase == "prepare" and elapsed >= self.args.prepare_time:
            label = self.protocol[self.trial_index]
            self.current_label = label
            self.phase = "cue"
            self.phase_start = now
            self.set_cue_text(label)
            self.add_local_marker(label)
            return

        if self.phase == "cue" and elapsed >= self.args.cue_time:
            self.phase = "rest"
            self.phase_start = now
            self.set_rest_text()
            return

        if self.phase == "rest" and elapsed >= self.args.rest_time:
            self.trial_index += 1
            if self.trial_index >= len(self.protocol):
                self.phase = "done"
                self.cue_text.set_text("完成")
                self.cue_text.set_color("#111827")
                self.status_text.set_text("Finished. Close window to exit.")
            else:
                self.phase = "prepare"
                self.phase_start = now
                self.set_prepare_text()

    def update_waveform(self):
        if self.filled_points <= 0:
            return

        visible = self.buffer[: self.filled_points]
        x = make_time_axis(self.filled_points, self.total_points, self.srate)

        if self.args.auto_spacing:
            self.spacing = robust_spacing(visible, self.args.spacing)
        offsets = np.arange(len(self.indices))[::-1] * self.spacing

        centered = visible - np.nanmedian(visible, axis=0, keepdims=True)
        for channel_i, line in enumerate(self.lines):
            line.set_data(x, centered[:, channel_i] + offsets[channel_i])

        elapsed_time = self.total_points / self.srate
        if elapsed_time <= self.args.window:
            xmin, xmax = 0, self.args.window
        else:
            xmin, xmax = elapsed_time - self.args.window, elapsed_time
        self.ax_wave.set_xlim(xmin, xmax)
        self.ax_wave.set_ylim(-self.spacing, offsets[0] + self.spacing)
        self.ax_wave.set_yticks(offsets)
        self.ax_wave.set_yticklabels(self.labels)

        self.draw_markers(xmin, xmax)

    def draw_markers(self, xmin, xmax):
        for artist in self.marker_artists:
            artist.remove()
        self.marker_artists = []

        ymax = self.ax_wave.get_ylim()[1]
        trigger_values = self.trigger_buffer[: self.filled_points, 0]
        trigger_times = make_time_axis(self.filled_points, self.total_points, self.srate)
        for marker_time, label in zip(trigger_times, np.rint(trigger_values).astype(np.int32)):
            if label == 0 or marker_time < xmin or marker_time > xmax:
                continue
            info = LABELS.get(int(label), {"name": "RDA", "color": "#059669"})
            line = self.ax_wave.axvline(
                marker_time,
                color=info["color"],
                lw=1.1,
                alpha=0.85,
                linestyle="--",
            )
            text = self.ax_wave.text(
                marker_time,
                ymax,
                "RDA:{}".format(int(label)),
                color=info["color"],
                fontsize=9,
                va="top",
                ha="right",
                rotation=90,
            )
            self.marker_artists.extend([line, text])

        for sample_index, label in self.local_markers:
            marker_time = sample_index / self.srate
            if marker_time < xmin or marker_time > xmax:
                continue
            info = LABELS[label]
            line = self.ax_wave.axvline(
                marker_time,
                color=info["color"],
                lw=1.4,
                alpha=0.95,
            )
            text = self.ax_wave.text(
                marker_time,
                ymax,
                "{}:{}".format(label, info["name"]),
                color=info["color"],
                fontsize=10,
                va="top",
                ha="left",
                rotation=90,
            )
            self.marker_artists.extend([line, text])

    def run(self):
        self.connect()
        self.setup_figure()
        self.start_reader()

        try:
            while plt.fignum_exists(self.fig.number) and not self.stop_event.is_set():
                self.drain_packets()
                if not self.args.passive and self.phase != "done":
                    self.update_protocol()
                self.update_waveform()
                self.fig.canvas.draw_idle()
                plt.pause(self.args.refresh)

            if self.reader and self.reader.error:
                raise self.reader.error
        finally:
            self.stop_event.set()
            try:
                self.drain_packets()
            except Exception:
                pass
            self.marker_output.close()
            if self.control_logger is not None:
                self.control_logger.close()
            self.eeg_command_sender.close()
            self.amp.close_connection()
            print("MI demo closed.")


def make_parser():
    parser = argparse.ArgumentParser(description="Minimal MI cue and marker demo.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=51244)
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--channels", default="c3,cz,c4")
    parser.add_argument("--max-channels", type=int, default=8)
    parser.add_argument("--window", type=float, default=8.0)
    parser.add_argument(
        "--passive",
        action="store_true",
        help="do not run local MI cue; only monitor RDA stream and decode RDA markers",
    )
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--prepare-time", type=float, default=1.0)
    parser.add_argument("--cue-time", type=float, default=4.0)
    parser.add_argument("--rest-time", type=float, default=2.0)
    parser.add_argument(
        "--no-shuffle",
        action="store_false",
        dest="shuffle",
        help="present labels as 1,2,1,2... instead of random order",
    )
    parser.set_defaults(shuffle=True)
    parser.add_argument("--spacing", type=float, default=50.0)
    parser.add_argument(
        "--fixed-spacing",
        action="store_false",
        dest="auto_spacing",
        help="disable automatic vertical spacing",
    )
    parser.add_argument("--refresh", type=float, default=0.02)
    parser.add_argument("--fallback-srate", type=float, default=1000.0)
    parser.add_argument("--serial-port", default=None)
    parser.add_argument("--serial-baudrate", type=int, default=115200)
    parser.add_argument("--marker-pulse-ms", type=float, default=50.0)
    parser.add_argument(
        "--enable-window-classifier",
        action="store_true",
        help="enable 1-second online sliding-window processing",
    )
    parser.add_argument("--classifier-window", type=float, default=1.0)
    parser.add_argument("--classifier-step", type=float, default=1.0)
    parser.add_argument(
        "--classifier-epoch",
        type=float,
        default=4.0,
        help="seconds to decode after each accepted trigger label",
    )
    parser.add_argument(
        "--classifier-events",
        default="1,2",
        help="comma-separated labels that start online decoding",
    )
    parser.add_argument(
        "--classifier-trigger-source",
        choices=["software", "rda", "both", "continuous"],
        default="software",
        help="continuous ignores cue/markers and decodes every step; software uses local cue labels; rda uses BP/RDA trigger column",
    )
    parser.add_argument(
        "--decoder-kind",
        choices=["bandpower_mi", "csp_lda", "joblib"],
        default="bandpower_mi",
        help="EEG decoder implemented under metabci.brainda.online",
    )
    parser.add_argument(
        "--decoder-bandpass",
        type=parse_optional_float_pair,
        default=(8.0, 30.0),
        help='bandpass range for decoder preprocessing, for example "8,30"; use "none" to disable',
    )
    parser.add_argument(
        "--decoder-notch",
        type=parse_optional_float_pair,
        default=None,
        help='optional bandstop range, for example "48,52"; use "none" to disable',
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="joblib model path, required when --decoder-kind joblib",
    )
    parser.add_argument(
        "--eeg-command-udp-host",
        default=None,
        help="send decoded EEG commands to this UDP host; disabled when empty",
    )
    parser.add_argument("--eeg-command-udp-port", type=int, default=0)
    parser.add_argument(
        "--control-log-dir",
        default=None,
        help="directory for online control CSV/metadata logs; disabled when empty",
    )
    parser.add_argument("--control-log-name", default="online_control")
    parser.add_argument(
        "--save-control-windows",
        action="store_true",
        help="also save each decoded EEG window to a compressed .npz on exit",
    )
    parser.add_argument(
        "--control-window-save-every",
        type=int,
        default=1,
        help="flush control windows .npz every N decoded windows; 1 means every result",
    )
    return parser


if __name__ == "__main__":
    MIDemo(make_parser().parse_args()).run()

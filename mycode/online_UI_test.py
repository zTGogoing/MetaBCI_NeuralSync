# -*- coding: utf-8 -*-
"""Online rehabilitation UI with answer-gated realtime commands.

Flow
----
1. 30 s baseline rest with a central fixation cross.
2. Four online-control steps: forward -> left -> backward -> right.
3. Each step sends the current target label at the first frame.
4. SSVEP is checked first. SSVEP 5/6 can be used as direct commands, and
   SSVEP 7 opens the MI gate.
5. The 1-second post-label MI result is accepted only when it matches the
   current target label.
6. Mismatched MI results produce no command; the same trial is retried.

The decoder is optional for now. Without --model-path the UI and COM marker
logic can still be tested; press 1/2/3/4 or arrow keys to simulate decoded
labels when --mock-keyboard is enabled.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import queue
import socket
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
from psychopy import core, event, monitors, visual


def find_metabci_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / "metabci").is_dir():
            return parent
    raise RuntimeError("Could not find MetaBCI package root containing 'metabci'.")


PACKAGE_ROOT = find_metabci_root()
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from metabci.brainflow.amplifiers import BrainProductsRDA, RingBuffer  # noqa: E402
from metabci.brainstim.framework import Experiment  # noqa: E402
from metabci.brainstim.utils import NeuroScanPort, NeuraclePort  # noqa: E402
from online_decoders import build_online_decoder  # noqa: E402


# ==================== User Config ====================

CONFIG_HOST = "127.0.0.1"
CONFIG_PORT = 51245
CONFIG_CHANNELS = "C3,CZ,C4"
CONFIG_MODEL_PATH = ""
CONFIG_SSVEP_MODEL_PATH = ""
CONFIG_SSVEP_CHANNELS = "C3,CZ,C4"

CONFIG_MARKER_PORT = "COM6"
CONFIG_COMMAND_PORT = ""  # empty means UI command output is disabled
CONFIG_DEVICE_TYPE = "BrainProducts"
CONFIG_BAUDRATE = 115200
CONFIG_PULSE_MS = 50.0
CONFIG_ALLOW_MISSING_PORTS = True

CONFIG_REST_STATE_TIME = 10.0
CONFIG_TASK_TIME = 1.0
CONFIG_REST_TIME = 1.0

CONFIG_STANDARD_SEQUENCE = "forward,left,backward,right"
CONFIG_START_RECOGNITION_LABEL = 100
CONFIG_MARKER_LABEL_SOURCE = "expected"  # expected or start
CONFIG_MARKER_RESET = 0
CONFIG_RETRY_UNTIL_MATCH = True
CONFIG_REQUIRE_SSVEP_GATE_FOR_MI = True

CONFIG_CLASSIFIER_WINDOW = 1.0
CONFIG_CLASSIFIER_STEP = 1.0

CONFIG_DECODER_BANDPASS = "8,30"
CONFIG_DECODER_NOTCH = None
CONFIG_SSVEP_LEFT_FREQ = 12.0
CONFIG_SSVEP_RIGHT_FREQ = 15.0
CONFIG_PRIORITY_COMMAND_COOLDOWN = 0.5
CONFIG_AUTO_DEMO = False
CONFIG_AUTO_DEMO_DELAY = 0.5
CONFIG_FULLSCREEN = True
CONFIG_WIN_WIDTH = 1920
CONFIG_WIN_HEIGHT = 1080
CONFIG_FORMAL_STATUS_HOST = "127.0.0.1"
CONFIG_FORMAL_STATUS_PORT = 53004
CONFIG_HIDE_SSVEP = False
CONFIG_AUTO_PATH_CONTROL = False
CONFIG_AUTO_START_COMMAND = 5
CONFIG_AUTO_END_COMMAND = 6
CONFIG_CONTROL_UDP_HOST = "127.0.0.1"
CONFIG_CONTROL_UDP_PORT = 53002


TASKS = {
    "forward": {"label": 1, "target": "up"},
    "backward": {"label": 2, "target": "down"},
    "left": {"label": 3, "target": "left"},
    "right": {"label": 4, "target": "right"},
}

KEY_TO_LABEL = {
    "1": 1,
    "up": 1,
    "2": 2,
    "down": 2,
    "3": 3,
    "left": 3,
    "4": 4,
    "right": 4,
    "5": 5,
    "6": 6,
    "7": 7,
}


class BrainProductsPort:
    """Serial byte marker port for Brain Products trigger input."""

    def __init__(self, port_addr, baudrate=115200):
        import serial

        self.port = serial.Serial(port=port_addr, baudrate=baudrate)
        self.setData(0)

    def setData(self, label):
        self.port.write(bytes([int(label)]))

    def close(self):
        self.setData(0)
        self.port.close()


class SerialPulsePort:
    """Small wrapper that can send a byte marker and reset it after a pulse."""

    def __init__(self, port_obj, pulse_ms=50.0):
        self.port_obj = port_obj
        self.pulse_ms = float(pulse_ms)

    def setData(self, label):
        if self.port_obj is not None:
            self.port_obj.setData(int(label))

    def pulse(self, label):
        if self.port_obj is None:
            return
        self.setData(label)
        threading.Timer(self.pulse_ms / 1000.0, self.setData, args=(0,)).start()

    def close(self):
        if self.port_obj is not None and hasattr(self.port_obj, "close"):
            self.port_obj.close()


class FormalDecoderStatusBridge:
    """Receive staged SSVEP/MI results from hybrid_eeg_controller.py."""

    def __init__(self, host="127.0.0.1", port=53004, enabled=True):
        self.host = host
        self.port = int(port)
        self.enabled = bool(enabled and self.port > 0)
        self.queue = queue.Queue(maxsize=500)
        self.stop_event = threading.Event()
        self.thread = None
        self.sock = None

    def connect(self):
        if not self.enabled or self.thread is not None:
            return
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((self.host, self.port))
        self.sock.settimeout(0.2)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        print(
            "Formal decoder status listening on {}:{}.".format(self.host, self.port),
            flush=True,
        )

    def _run(self):
        while not self.stop_event.is_set():
            try:
                data, _addr = self.sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                message = json.loads(data.decode("utf-8"))
            except Exception as exc:
                print("Warning: ignored bad formal decoder status: {}".format(exc), flush=True)
                continue
            try:
                self.queue.put_nowait(message)
            except queue.Full:
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    pass
                self.queue.put_nowait(message)

    def drain(self):
        messages = []
        if not self.enabled:
            return messages
        while True:
            try:
                messages.append(self.queue.get_nowait())
            except queue.Empty:
                break
        return messages

    def close(self):
        self.stop_event.set()
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass


def make_marker_port(
    port_addr,
    device_type,
    baudrate=115200,
    pulse_ms=50.0,
    allow_missing=True,
):
    if os.environ.get("METABCI_VISUAL_ONLY_MARKERS") == "1":
        print("METABCI_VISUAL_ONLY_MARKERS=1, marker port disabled.")
        return SerialPulsePort(None, pulse_ms=pulse_ms)
    if not port_addr or str(port_addr).strip().lower() in (
        "none",
        "off",
        "false",
        "disabled",
        "visual",
        "visual_only",
    ):
        return SerialPulsePort(None, pulse_ms=pulse_ms)
    try:
        if device_type in ("BrainProducts", "BP"):
            return SerialPulsePort(BrainProductsPort(port_addr, baudrate=baudrate), pulse_ms=pulse_ms)
        if device_type == "NeuroScan":
            return SerialPulsePort(
                NeuroScanPort(port_addr, use_serial=True, baudrate=baudrate),
                pulse_ms=pulse_ms,
            )
        if device_type == "Neuracle":
            return SerialPulsePort(NeuraclePort(port_addr, baudrate=baudrate), pulse_ms=pulse_ms)
        raise KeyError("Unknown device type: {}".format(device_type))
    except Exception as exc:
        if not allow_missing:
            raise
        print("Warning: could not open marker port {}: {}".format(port_addr, exc))
        print("Marker/command output is disabled for this port.")
        return SerialPulsePort(None, pulse_ms=pulse_ms)


def parse_channels(value):
    if value is None or str(value).strip() == "":
        return None
    return [item.strip() for item in str(value).split(",") if item.strip()]


def parse_frequency_pair(value):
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


def parse_sequence(value):
    names = [item.strip().lower() for item in str(value).split(",") if item.strip()]
    if not names:
        raise ValueError("standard sequence cannot be empty")
    unknown = [name for name in names if name not in TASKS]
    if unknown:
        raise ValueError("unknown standard answer(s): {}".format(unknown))
    return names


def resolve_channel_indices(channel_args, channel_names, total_channels):
    if not channel_args:
        return list(range(total_channels))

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
                        name,
                        channel_names[:20],
                    )
                )
            indices.append(name_to_index[key])

    bad = [index for index in indices if index < 0 or index >= total_channels]
    if bad:
        raise ValueError("channel index out of range: {}".format(bad))
    return indices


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


class RealtimeModelBridge:
    """RDA sliding-window decoder used by the UI gate."""

    def __init__(
        self,
        args,
        name="MI",
        model_path=None,
        channels=None,
        bandpass=None,
        notch=None,
    ):
        self.args = args
        self.name = name
        self.model_path = model_path if model_path is not None else args.model_path
        self.channel_arg = channels if channels is not None else args.channels
        self.bandpass = bandpass if bandpass is not None else args.decoder_bandpass
        self.notch = notch if notch is not None else args.decoder_notch
        self.enabled = bool(self.model_path)
        self.packet_queue = queue.Queue(maxsize=200)
        self.stop_event = threading.Event()
        self.amp = None
        self.reader = None
        self.decoder = None
        self.srate = None
        self.channel_names = []
        self.indices = []
        self.labels = []
        self.ring = None
        self.samples_seen = 0
        self.next_emit = None
        self.active = False

    def connect(self):
        if not self.enabled:
            print("{} decoder disabled: model path is empty.".format(self.name))
            return

        self.amp = BrainProductsRDA(
            device_address=(self.args.host, self.args.port),
            timeout=self.args.timeout,
        )
        print(
            "Connecting RDA for {} decoder {}:{} ...".format(
                self.name,
                self.args.host,
                self.args.port,
            )
        )
        self.amp.connect_tcp()
        first = np.asarray(self.amp.recv(), dtype=np.float64)
        if first.ndim != 2 or first.shape[1] < 2:
            raise RuntimeError("invalid first RDA packet shape: {}".format(first.shape))

        self.srate = float(self.amp.srate or self.args.fallback_srate)
        total_channels = first.shape[1] - 1
        self.channel_names = self.amp.channel_names or [
            "CH{}".format(index + 1) for index in range(total_channels)
        ]
        self.indices = resolve_channel_indices(
            parse_channels(self.channel_arg),
            self.channel_names,
            total_channels,
        )
        self.labels = [self.channel_names[index] for index in self.indices]

        window_samples = max(1, int(round(self.args.classifier_window * self.srate)))
        step_samples = max(1, int(round(self.args.classifier_step * self.srate)))
        self.ring = RingBuffer(size=window_samples)
        self.next_emit = window_samples
        self.step_samples = step_samples

        self.decoder = build_online_decoder(
            kind="joblib",
            srate=self.srate,
            channel_names=self.labels,
            model_path=self.model_path,
            bandpass=self.bandpass,
            notch=self.notch,
        )
        self.append_packet(first)
        self.reader = RDAReader(self.amp, self.packet_queue, self.stop_event)
        self.reader.start()
        print(
            "{} decoder ready: channels={} window={:.3f}s step={:.3f}s model={}".format(
                self.name,
                self.labels,
                self.args.classifier_window,
                self.args.classifier_step,
                self.model_path,
            )
        )

    def start_trial(self):
        self.active = True
        if self.next_emit is not None:
            self.next_emit = self.samples_seen + max(1, int(round(self.args.classifier_window * self.srate)))

    def stop_trial(self):
        self.active = False

    def drain_predictions(self):
        predictions = []
        if not self.enabled:
            return predictions
        while True:
            try:
                packet = self.packet_queue.get_nowait()
            except queue.Empty:
                break
            predictions.extend(self.append_packet(packet))
        return predictions

    def append_packet(self, packet):
        outputs = []
        selected = np.asarray(packet[:, self.indices], dtype=np.float64)
        for sample in selected:
            self.samples_seen += 1
            self.ring.append(sample)
            if not self.active or not self.ring.isfull():
                continue
            if self.samples_seen < self.next_emit:
                continue

            window = np.asarray(self.ring.get_all(), dtype=np.float64).T
            raw = self.decoder.predict(window)
            prediction = raw.to_dict() if hasattr(raw, "to_dict") else raw
            outputs.append(
                {
                    "sample": self.samples_seen,
                    "time": self.samples_seen / self.srate,
                    "prediction": prediction,
                }
            )
            self.next_emit += self.step_samples
        return outputs

    def close(self):
        self.stop_event.set()
        if self.reader is not None and self.reader.error:
            print("{} RDA reader stopped with error: {}".format(self.name, self.reader.error))
        if self.amp is not None:
            try:
                self.amp.close_connection()
            except Exception:
                pass


def prediction_label(prediction):
    if prediction is None:
        return None
    if isinstance(prediction, dict):
        value = prediction.get("label")
    else:
        value = prediction
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def draw_target_guides(win):
    width, height = [float(item) for item in win.size]
    scale = max(0.55, min(width / 1920.0, height / 1080.0))
    box_outer = 86 * scale
    box_inner = 74 * scale
    x_offset = min(560 * scale, width / 2.0 - 170 * scale)
    y_offset = min(330 * scale, height / 2.0 - 170 * scale)
    target_positions = {
        "up": (0, y_offset),
        "down": (0, -y_offset),
        "left": (-x_offset, 0),
        "right": (x_offset, 0),
    }
    outlines = {
        name: visual.Rect(
            win,
            width=box_outer,
            height=box_outer,
            pos=pos,
            lineColor=[0.45, 0.45, 0.45],
            fillColor=None,
            lineWidth=3,
            units="pix",
        )
        for name, pos in target_positions.items()
    }
    fills = {
        name: visual.Rect(
            win,
            width=box_inner,
            height=box_inner,
            pos=pos,
            lineColor=[1, 1, 1],
            fillColor=[1, 1, 1],
            lineWidth=1,
            units="pix",
        )
        for name, pos in target_positions.items()
    }
    return outlines, fills


def online_rehab_paradigm(
    win,
    args,
    standard_sequence,
    marker_port,
    command_port,
    decoder_bridge,
    ssvep_bridge,
    formal_status_bridge,
):
    fps = int(np.rint(win.getActualFrameRate(nIdentical=20, nWarmUpFrames=20) or 60))
    width, height = [float(item) for item in win.size]
    scale = max(0.55, min(width / 1920.0, height / 1080.0))
    top_y = height / 2.0 - 82 * scale
    status_y = -height / 2.0 + 112 * scale
    progress_y = -height / 2.0 + 62 * scale

    fixation = visual.TextStim(
        win,
        text="+",
        pos=(0, 35 * scale),
        height=192 * scale,
        color=[1, 1, 1],
        bold=True,
    )
    control_text = visual.TextStim(
        win,
        text="请开始控制",
        pos=(0, 0),
        height=88 * scale,
        color=[1, 1, 1],
        bold=True,
    )
    standard_text = visual.TextStim(
        win,
        text="",
        pos=(0, top_y),
        height=34 * scale,
        color=[0.55, 0.55, 0.55],
    )
    rest_text = visual.TextStim(
        win,
        text="REST",
        pos=(0, 0),
        height=96 * scale,
        color=[1, 1, 1],
        bold=True,
    )
    progress_text = visual.TextStim(
        win,
        text="",
        pos=(0, progress_y),
        height=30 * scale,
        color=[0.35, 0.35, 0.35],
    )
    status_text = visual.TextStim(
        win,
        text="",
        pos=(0, status_y),
        height=28 * scale,
        color=[0.5, 0.5, 0.5],
    )
    end_text = visual.TextStim(
        win,
        text="Finished",
        pos=(0, 0),
        height=72 * scale,
        color=[1, 1, 1],
        bold=True,
    )
    ssvep_margin = 95 * scale
    ssvep_x = max(0, float(win.size[0]) / 2.0 - ssvep_margin)
    ssvep_size = 110 * scale
    ssvep_left = visual.Rect(
        win,
        width=ssvep_size,
        height=ssvep_size,
        pos=(-ssvep_x, 0),
        lineColor=[1, 1, 1],
        fillColor=[1, 1, 1],
        lineWidth=2,
        units="pix",
    )
    ssvep_right = visual.Rect(
        win,
        width=ssvep_size,
        height=ssvep_size,
        pos=(ssvep_x, 0),
        lineColor=[1, 1, 1],
        fillColor=[1, 1, 1],
        lineWidth=2,
        units="pix",
    )
    ssvep_left_text = visual.TextStim(
        win,
        text="夹取",
        pos=(-ssvep_x, -105 * scale),
        height=32 * scale,
        color=[0.7, 0.7, 0.7],
    )
    ssvep_right_text = visual.TextStim(
        win,
        text="松开",
        pos=(ssvep_x, -105 * scale),
        height=32 * scale,
        color=[0.7, 0.7, 0.7],
    )
    current_ssvep_label = 0
    last_priority_label = None
    last_priority_time = 0.0
    latest_formal_status = None
    control_udp = None
    if args.control_udp_port > 0:
        control_udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def draw_ssvep(frame_i):
        if args.hide_ssvep:
            return
        if np.sin(2 * np.pi * args.ssvep_left_freq * frame_i / fps) >= 0:
            ssvep_left.draw()
        if np.sin(2 * np.pi * args.ssvep_right_freq * frame_i / fps) >= 0:
            ssvep_right.draw()
        ssvep_left_text.draw()
        ssvep_right_text.draw()

    def send_auto_control(label, reason):
        if not args.auto_path_control or control_udp is None:
            return
        label = int(label)
        if label <= 0:
            return
        payload = {
            "source": "ui_path_auto",
            "stage": "ssvep",
            "command": label,
            "predicted_label": label,
            "score": 1.0,
            "sample": 0,
            "time_sec": time.perf_counter(),
            "trigger_label": label,
            "target_label": label,
            "trigger_sample": 0,
            "reason": reason,
        }
        control_udp.sendto(
            str(label).encode("utf-8"),
            (args.control_udp_host, int(args.control_udp_port)),
        )
        print(
            "AUTO_PATH_CONTROL command={} reason={} -> {}:{}".format(
                label,
                reason,
                args.control_udp_host,
                args.control_udp_port,
            ),
            flush=True,
        )

    def maybe_send_priority(label, source):
        nonlocal last_priority_label, last_priority_time
        if label not in (5, 6):
            return False
        now = time.perf_counter()
        if (
            label == last_priority_label
            and now - last_priority_time < args.priority_command_cooldown
        ):
            return True
        command_port.pulse(label)
        last_priority_label = label
        last_priority_time = now
        print("PRIORITY_COMMAND_SENT label={} source={}".format(label, source))
        return True

    def drain_ssvep_predictions():
        nonlocal current_ssvep_label
        for result in ssvep_bridge.drain_predictions():
            label = prediction_label(result["prediction"])
            if label in (5, 6, 7):
                current_ssvep_label = label
                print(
                    "SSVEP_PRED sample={} time={:.3f}s label={} prediction={}".format(
                        result["sample"],
                        result["time"],
                        label,
                        result["prediction"],
                    )
                )
                maybe_send_priority(label, "ssvep_model")
        return current_ssvep_label

    def check_exit():
        if event.getKeys(["q", "escape"]):
            marker_port.setData(args.marker_reset)
            command_port.setData(args.marker_reset)
            decoder_bridge.close()
            ssvep_bridge.close()
            formal_status_bridge.close()
            if control_udp is not None:
                control_udp.close()
            core.quit()

    def poll_mock_prediction():
        if not args.mock_keyboard:
            return None
        keys = event.getKeys(list(KEY_TO_LABEL))
        if not keys:
            return None
        return KEY_TO_LABEL[keys[-1]]

    def mi_result_matches_target(label, expected_label):
        if label is None:
            return False
        if int(label) != int(expected_label):
            return False
        if args.require_ssvep_gate_for_mi and current_ssvep_label != 7:
            return False
        return True

    def drain_formal_status(expected_label=None):
        nonlocal current_ssvep_label, latest_formal_status
        accepted = False
        accepted_label = None
        for message in formal_status_bridge.drain():
            stage = str(message.get("stage", "")).lower()
            label = prediction_label(message.get("command", message.get("predicted_label")))
            trigger_label = prediction_label(message.get("trigger_label"))
            latest_formal_status = message
            if label is None:
                continue
            if stage == "ssvep" and label in (5, 6, 7):
                current_ssvep_label = int(label)
            print(
                "FORMAL_DECODER stage={} label={} trigger_label={} sample={} score={}".format(
                    stage,
                    label,
                    trigger_label,
                    message.get("sample", ""),
                    message.get("score", ""),
                ),
                flush=True,
            )
            if expected_label is None:
                continue
            if trigger_label is not None and int(trigger_label) != int(expected_label):
                continue
            if stage == "mi" and mi_result_matches_target(label, expected_label):
                accepted = True
                accepted_label = int(label)
            elif stage == "ssvep" and int(label) in (5, 6) and int(label) == int(expected_label):
                accepted = True
                accepted_label = int(label)
        return accepted, accepted_label

    def formal_status_text():
        if not latest_formal_status:
            return "formal decoder: waiting"
        stage = str(latest_formal_status.get("stage", "")).upper()
        label = latest_formal_status.get("command", latest_formal_status.get("predicted_label", ""))
        target = latest_formal_status.get("target_label", latest_formal_status.get("trigger_label", ""))
        time_sec = latest_formal_status.get("time_sec", 0.0)
        try:
            time_text = "{:.3f}s".format(float(time_sec))
        except (TypeError, ValueError):
            time_text = str(time_sec)
        return "formal {} label={} target={} t={}".format(stage, label, target, time_text)

    decoder_bridge.connect()
    ssvep_bridge.connect()
    formal_status_bridge.connect()
    decoder_bridge.start_trial()
    ssvep_bridge.start_trial()

    for frame_i in range(int(round(args.rest_state_time * fps))):
        check_exit()
        fixation.draw()
        progress_text.text = "Rest state"
        progress_text.draw()
        if frame_i == 0:
            win.callOnFlip(marker_port.setData, args.marker_reset)
            win.callOnFlip(command_port.setData, args.marker_reset)
        decoder_bridge.drain_predictions()
        drain_ssvep_predictions()
        drain_formal_status()
        win.flip()

    total_trials = len(standard_sequence)
    send_auto_control(args.auto_start_command, "path_start")
    trial_i = 0
    while trial_i < total_trials:
        answer = standard_sequence[trial_i]
        expected_label = TASKS[answer]["label"]
        sent_this_trial = False
        last_prediction = None
        attempt_i = 1

        while True:
            decoder_bridge.start_trial()
            event.clearEvents(eventType="keyboard")

            for frame_i in range(int(round(args.task_time * fps))):
                check_exit()
                drain_ssvep_predictions()
                formal_accepted, formal_label = drain_formal_status(expected_label)
                standard_text.text = "standard answer: {}".format(answer)
                progress_text.text = "Step {}/{} | attempt {}".format(
                    trial_i + 1,
                    total_trials,
                    attempt_i,
                )
                status_text.text = (
                    "last decoded label: {}".format(last_prediction)
                    if last_prediction is not None
                    else formal_status_text()
                )
                if args.require_ssvep_gate_for_mi:
                    status_text.text += " | SSVEP gate: {}".format(current_ssvep_label)

                draw_ssvep(frame_i)
                standard_text.draw()
                control_text.draw()
                progress_text.draw()
                status_text.draw()

                if frame_i == 0:
                    marker_label = (
                        expected_label
                        if args.marker_label_source == "expected"
                        else args.start_recognition_label
                    )
                    win.callOnFlip(marker_port.pulse, marker_label)
                    print(
                        "TRIAL_START step={} attempt={} answer={} expected_label={} marker=S{}".format(
                            trial_i + 1,
                            attempt_i,
                            answer,
                            expected_label,
                            marker_label,
                        )
                    )

                if formal_accepted and (not sent_this_trial or not args.send_once_per_trial):
                    last_prediction = formal_label
                    sent_this_trial = True
                    print(
                        "FORMAL_COMMAND_ACCEPTED answer={} label={} matched=True".format(
                            answer,
                            expected_label,
                        ),
                        flush=True,
                    )

                for result in decoder_bridge.drain_predictions():
                    last_prediction = prediction_label(result["prediction"])
                    print(
                        "ONLINE_UI_PRED sample={} time={:.3f}s prediction={}".format(
                            result["sample"],
                            result["time"],
                            result["prediction"],
                        )
                    )
                    if mi_result_matches_target(last_prediction, expected_label) and (
                        not sent_this_trial or not args.send_once_per_trial
                    ):
                        command_port.pulse(expected_label)
                        sent_this_trial = True
                        print(
                            "COMMAND_SENT answer={} label={} matched=True".format(
                                answer,
                                expected_label,
                            )
                        )
                    elif last_prediction is not None:
                        print(
                            "COMMAND_REJECTED answer={} decoded_label={} expected_label={} matched=False".format(
                                answer,
                                last_prediction,
                                expected_label,
                            )
                        )

                mock_label = poll_mock_prediction()
                if (
                    mock_label is None
                    and args.auto_demo
                    and not sent_this_trial
                    and frame_i >= int(round(args.auto_demo_delay * fps))
                ):
                    mock_label = expected_label
                    if args.require_ssvep_gate_for_mi:
                        current_ssvep_label = 7
                    print(
                        "AUTO_DEMO_DECODED label={} expected_label={}".format(
                            mock_label,
                            expected_label,
                        )
                    )
                if mock_label is not None:
                    last_prediction = mock_label
                    print("MOCK_DECODED label={}".format(mock_label))
                    if mock_label in (5, 6, 7):
                        current_ssvep_label = mock_label
                        maybe_send_priority(mock_label, "keyboard")
                    if mi_result_matches_target(mock_label, expected_label) and (
                        not sent_this_trial or not args.send_once_per_trial
                    ):
                        command_port.pulse(expected_label)
                        sent_this_trial = True
                        print(
                            "COMMAND_SENT answer={} label={} matched=True source=keyboard".format(
                                answer,
                                expected_label,
                            )
                        )
                    elif mock_label not in (5, 6, 7):
                        print(
                            "COMMAND_REJECTED answer={} decoded_label={} expected_label={} matched=False source=keyboard".format(
                                answer,
                                mock_label,
                                expected_label,
                            )
                        )

                win.flip()

            for frame_i in range(int(round(args.rest_time * fps))):
                check_exit()
                formal_accepted, formal_label = drain_formal_status(expected_label)
                if formal_accepted and (not sent_this_trial or not args.send_once_per_trial):
                    last_prediction = formal_label
                    sent_this_trial = True
                    print(
                        "FORMAL_COMMAND_ACCEPTED answer={} label={} matched=True during_rest".format(
                            answer,
                            expected_label,
                        ),
                        flush=True,
                    )
                rest_text.draw()
                if sent_this_trial:
                    progress_text.text = "Step {}/{} finished".format(trial_i + 1, total_trials)
                elif args.retry_until_match:
                    progress_text.text = "Step {}/{} retry after rest".format(trial_i + 1, total_trials)
                else:
                    progress_text.text = "Step {}/{} no action, next trial".format(trial_i + 1, total_trials)
                progress_text.draw()
                if frame_i == 0:
                    win.callOnFlip(marker_port.setData, args.marker_reset)
                    win.callOnFlip(command_port.setData, args.marker_reset)
                decoder_bridge.drain_predictions()
                drain_ssvep_predictions()
                win.flip()

            if not sent_this_trial:
                attempt_i += 1
            if sent_this_trial or not args.retry_until_match:
                break

        trial_i += 1

    marker_port.setData(args.marker_reset)
    command_port.setData(args.marker_reset)
    send_auto_control(args.auto_end_command, "path_end")
    decoder_bridge.close()
    ssvep_bridge.close()
    formal_status_bridge.close()
    if control_udp is not None:
        control_udp.close()

    for _ in range(int(round(2 * fps))):
        check_exit()
        end_text.draw()
        win.flip()


def make_parser():
    parser = argparse.ArgumentParser(description="Online rehabilitation UI test.")
    parser.add_argument("--host", default=CONFIG_HOST)
    parser.add_argument("--port", type=int, default=CONFIG_PORT)
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--fallback-srate", type=float, default=1000.0)
    parser.add_argument("--channels", default=CONFIG_CHANNELS)
    parser.add_argument("--model-path", default=CONFIG_MODEL_PATH)
    parser.add_argument("--ssvep-model-path", default=CONFIG_SSVEP_MODEL_PATH)
    parser.add_argument("--ssvep-channels", default=CONFIG_SSVEP_CHANNELS)
    parser.add_argument("--classifier-window", type=float, default=CONFIG_CLASSIFIER_WINDOW)
    parser.add_argument("--classifier-step", type=float, default=CONFIG_CLASSIFIER_STEP)
    parser.add_argument(
        "--decoder-bandpass",
        type=parse_frequency_pair,
        default=parse_frequency_pair(CONFIG_DECODER_BANDPASS),
    )
    parser.add_argument(
        "--decoder-notch",
        type=parse_frequency_pair,
        default=parse_frequency_pair(CONFIG_DECODER_NOTCH),
    )

    parser.add_argument("--marker-port", default=CONFIG_MARKER_PORT)
    parser.add_argument("--command-port", default=CONFIG_COMMAND_PORT)
    parser.add_argument("--device-type", default=CONFIG_DEVICE_TYPE)
    parser.add_argument("--baudrate", type=int, default=CONFIG_BAUDRATE)
    parser.add_argument("--pulse-ms", type=float, default=CONFIG_PULSE_MS)
    parser.add_argument(
        "--allow-missing-ports",
        action="store_true",
        default=CONFIG_ALLOW_MISSING_PORTS,
        help="keep running the UI when a configured COM port cannot be opened",
    )
    parser.add_argument(
        "--strict-ports",
        action="store_false",
        dest="allow_missing_ports",
        help="fail immediately if marker/command COM ports cannot be opened",
    )

    parser.add_argument("--rest-state-time", type=float, default=CONFIG_REST_STATE_TIME)
    parser.add_argument("--task-time", type=float, default=CONFIG_TASK_TIME)
    parser.add_argument("--rest-time", type=float, default=CONFIG_REST_TIME)
    parser.add_argument("--standard-sequence", default=CONFIG_STANDARD_SEQUENCE)
    parser.add_argument("--start-recognition-label", type=int, default=CONFIG_START_RECOGNITION_LABEL)
    parser.add_argument(
        "--marker-label-source",
        choices=["expected", "start"],
        default=CONFIG_MARKER_LABEL_SOURCE,
        help="expected sends the current target label as RDA trigger; start keeps the old fixed S100 marker",
    )
    parser.add_argument("--marker-reset", type=int, default=CONFIG_MARKER_RESET)
    parser.add_argument("--retry-until-match", action="store_true", default=CONFIG_RETRY_UNTIL_MATCH)
    parser.add_argument("--no-retry-until-match", action="store_false", dest="retry_until_match")
    parser.add_argument(
        "--require-ssvep-gate-for-mi",
        action="store_true",
        default=CONFIG_REQUIRE_SSVEP_GATE_FOR_MI,
        help="require SSVEP label 7 before an MI label can finish the trial",
    )
    parser.add_argument(
        "--no-require-ssvep-gate-for-mi",
        action="store_false",
        dest="require_ssvep_gate_for_mi",
    )
    parser.add_argument("--ssvep-left-freq", type=float, default=CONFIG_SSVEP_LEFT_FREQ)
    parser.add_argument("--ssvep-right-freq", type=float, default=CONFIG_SSVEP_RIGHT_FREQ)
    parser.add_argument(
        "--priority-command-cooldown",
        type=float,
        default=CONFIG_PRIORITY_COMMAND_COOLDOWN,
        help="minimum seconds between repeated priority commands with label 5 or 6",
    )
    parser.add_argument("--send-once-per-trial", action="store_true", default=True)
    parser.add_argument("--send-repeated", action="store_false", dest="send_once_per_trial")
    parser.add_argument("--mock-keyboard", action="store_true", default=True)
    parser.add_argument("--no-mock-keyboard", action="store_false", dest="mock_keyboard")
    parser.add_argument("--auto-demo", action="store_true", default=CONFIG_AUTO_DEMO)
    parser.add_argument("--auto-demo-delay", type=float, default=CONFIG_AUTO_DEMO_DELAY)

    parser.add_argument("--fullscreen", action="store_true", default=CONFIG_FULLSCREEN)
    parser.add_argument("--windowed", action="store_false", dest="fullscreen")
    parser.add_argument(
        "--no-gui-frame",
        action="store_true",
        help="hide the normal window frame; default keeps a normal taskbar window for debugging",
    )
    parser.add_argument(
        "--startup-menu",
        action="store_true",
        default=False,
        help="show the MetaBCI paradigm selection screen first; press Enter to start",
    )
    parser.add_argument(
        "--direct-start",
        action="store_false",
        dest="startup_menu",
        help="skip the MetaBCI startup menu and enter the UI directly",
    )
    parser.add_argument("--screen-id", type=int, default=0)
    parser.add_argument("--win-width", type=int, default=CONFIG_WIN_WIDTH)
    parser.add_argument("--win-height", type=int, default=CONFIG_WIN_HEIGHT)
    parser.add_argument("--formal-status-host", default=CONFIG_FORMAL_STATUS_HOST)
    parser.add_argument("--formal-status-port", type=int, default=CONFIG_FORMAL_STATUS_PORT)
    parser.add_argument(
        "--no-formal-status",
        action="store_true",
        help="do not listen for staged decoder status from hybrid_eeg_controller.py",
    )
    parser.add_argument("--hide-ssvep", action="store_true", default=CONFIG_HIDE_SSVEP)
    parser.add_argument("--auto-path-control", action="store_true", default=CONFIG_AUTO_PATH_CONTROL)
    parser.add_argument("--auto-start-command", type=int, default=CONFIG_AUTO_START_COMMAND)
    parser.add_argument("--auto-end-command", type=int, default=CONFIG_AUTO_END_COMMAND)
    parser.add_argument("--control-udp-host", default=CONFIG_CONTROL_UDP_HOST)
    parser.add_argument("--control-udp-port", type=int, default=CONFIG_CONTROL_UDP_PORT)
    return parser


def main():
    args = make_parser().parse_args()
    standard_sequence = parse_sequence(args.standard_sequence)

    marker_port = make_marker_port(
        args.marker_port,
        args.device_type,
        baudrate=args.baudrate,
        pulse_ms=args.pulse_ms,
        allow_missing=args.allow_missing_ports,
    )
    command_port = SerialPulsePort(None, pulse_ms=args.pulse_ms)
    if args.command_port:
        command_port_name = args.command_port
        if command_port_name == args.marker_port:
            print(
                "Warning: command port equals marker port; accepted commands will create extra markers.",
                flush=True,
            )
            command_port = marker_port
        else:
            command_port = make_marker_port(
                command_port_name,
                args.device_type,
                baudrate=args.baudrate,
                pulse_ms=args.pulse_ms,
                allow_missing=args.allow_missing_ports,
            )

    win_size = np.array([args.win_width, args.win_height])
    mon = monitors.Monitor(
        name="primary_monitor",
        width=59.6,
        distance=60,
        verbose=False,
    )
    mon.setSizePix(win_size)
    mon.save()

    ex = Experiment(
        monitor=mon,
        bg_color_warm=np.array([-1, -1, -1]),
        screen_id=args.screen_id,
        win_size=win_size,
        is_fullscr=bool(args.fullscreen),
        record_frames=False,
        disable_gc=False,
        process_priority="normal",
        use_fbo=False,
    )

    decoder_bridge = RealtimeModelBridge(args, name="MI")
    ssvep_bridge = RealtimeModelBridge(
        args,
        name="SSVEP",
        model_path=args.ssvep_model_path,
        channels=args.ssvep_channels,
    )
    formal_status_bridge = FormalDecoderStatusBridge(
        host=args.formal_status_host,
        port=args.formal_status_port,
        enabled=not args.no_formal_status,
    )
    try:
        if args.startup_menu:
            print("Opening MetaBCI startup menu window...", flush=True)
            ex.register_paradigm(
                "online rehabilitation UI test",
                online_rehab_paradigm,
                args=args,
                standard_sequence=standard_sequence,
                marker_port=marker_port,
                command_port=command_port,
                decoder_bridge=decoder_bridge,
                ssvep_bridge=ssvep_bridge,
                formal_status_bridge=formal_status_bridge,
            )
            ex.run()
        else:
            print("Opening online rehabilitation UI window directly...", flush=True)
            win = visual.Window(
                winType="pyglet",
                units="pix",
                allowGUI=not args.no_gui_frame,
                waitBlanking=False,
                useFBO=False,
                checkTiming=True,
                numSamples=2,
                size=win_size,
                screen=args.screen_id,
                monitor=mon,
                fullscr=bool(args.fullscreen),
                color=np.array([-1, -1, -1]),
            )
            win.setMouseVisible(False)
            win.flip()
            print("Window created. Starting UI paradigm...", flush=True)
            online_rehab_paradigm(
                win=win,
                args=args,
                standard_sequence=standard_sequence,
                marker_port=marker_port,
                command_port=command_port,
                decoder_bridge=decoder_bridge,
                ssvep_bridge=ssvep_bridge,
                formal_status_bridge=formal_status_bridge,
            )
            win.close()
    finally:
        if ex.current_win is not None:
            ex.current_win.close()
        marker_port.close()
        if command_port is not marker_port:
            command_port.close()
        decoder_bridge.close()
        ssvep_bridge.close()
        formal_status_bridge.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log_dir = Path(__file__).resolve().parent / "data" / "ui_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        log_path = log_dir / "online_UI_test_error_{}.txt".format(stamp)
        text = traceback.format_exc()
        log_path.write_text(text, encoding="utf-8")
        print(text, flush=True)
        print("Saved UI error log: {}".format(log_path), flush=True)
        raise

# -*- coding: utf-8 -*-
"""
Minimal motor-imagery demo for local BrainVision RDA data.

What it does
------------
1. Reads realtime EEG from BrainVision Recorder RDA, default 127.0.0.1:51244.
2. Shows a simple left-hand / right-hand cue.
3. Locally marks left hand as 1 and right hand as 2 at cue onset.
4. Shows the labels as vertical lines on the realtime waveform.
5. Sends trigger-gated windows to metabci.brainda.online for EEG decoding.
6. Does not save EEG; use bp_rda_recorder.py as the single recording process.

Run
---
python demos/brainflow_demos/my_mi_demo.py

Pick channels by name:
python demos/brainflow_demos/my_mi_demo.py --channels c3,cz,c4

Send labels to a serial trigger device as well:
python demos/brainflow_demos/my_mi_demo.py --serial-port COM8

Note
----
RDA is a data-output protocol. The local labels are aligned and displayed in this
demo, but they are not written back into BrainVision Recorder unless you also
send them through a real marker channel, for example serial/parallel/trigger box.
"""

import argparse
import queue
import random
import sys
import threading
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from metabci.brainflow.amplifiers import BrainProductsRDA, RingBuffer  # noqa: E402
from metabci.brainda.online import build_online_decoder  # noqa: E402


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


class OnlineWindowClassifier:
    """Trigger-gated online EEG window processor.

    The full EEG stream is still saved by MIDemo. This class only starts a
    short decoding epoch after a marker label appears. Inside the epoch, it
    emits one window every ``step_sec`` seconds.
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

        self.reader = None
        self.srate = None
        self.channel_names = None
        self.indices = None
        self.labels = None

        self.buffer = None
        self.trigger_buffer = None
        self.window_classifier = None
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

        self.append_packet(first)

        print("Connected: {} channels, {:.3f} Hz".format(total_channels, self.srate))
        print("Showing channels: {}".format(self.labels))
        if self.args.passive:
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
                print(
                    "online window label={} offset={:.1f}-{:.1f}s @ {:.3f}s sample={} prediction={}".format(
                        result["label"],
                        result["window_offset"][0],
                        result["window_offset"][1],
                        result["time"],
                        result["sample"],
                        result["prediction"],
                    )
                )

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
        choices=["software", "rda", "both"],
        default="software",
        help="software uses local cue labels; rda uses BP/RDA trigger column",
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
    return parser


if __name__ == "__main__":
    MIDemo(make_parser().parse_args()).run()

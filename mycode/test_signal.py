# -*- coding: utf-8 -*-
"""Continuous simulated BrainVision RDA EEG stream.

This file is only a fake EEG data source. It does not save data, train models,
or print classification accuracy.

Use it like a local BrainVision Recorder RDA output:

Terminal 1:
    python MetaBCI/mycode/test_signal.py --port 51244

Terminal 2:
    python MetaBCI/mycode/bp_rda_recorder.py --port 51244 --packet-debug

Or connect the online demo to it:
    python MetaBCI/mycode/my_mi_demo.py --port 51244 --enable-window-classifier --classifier-trigger-source rda
"""

import argparse
import socket
import struct
import time

import numpy as np

from bci_experiment_config import FORMAL_EEG_CHANNELS_CSV, FORMAL_EEG_SRATE


RDA_GUID = bytes.fromhex("8e45584396c9864caf4a98bbf6c91450")
RDA_START = 1
RDA_DATA_FLOAT32 = 4
RDA_STOP = 3

DEFAULT_CHANNELS = FORMAL_EEG_CHANNELS_CSV


def parse_channels(value):
    return [item.strip() for item in str(value).split(",") if item.strip()]


def parse_int_list(value):
    if value is None or str(value).strip() == "":
        return []
    return [int(item.strip()) for item in str(value).split(",") if item.strip()]


def pack_rda_message(msg_type, payload=b""):
    msg_size = 24 + len(payload)
    header = RDA_GUID + struct.pack("<II", msg_size, int(msg_type))
    return header + payload


def pack_null_strings(items):
    return b"".join(str(item).encode("utf-8") + b"\x00" for item in items)


def pack_start_message(channel_names, srate):
    num_chans = len(channel_names)
    sampling_interval_us = 1e6 / float(srate)
    resolutions = [1.0] * num_chans
    payload = struct.pack("<Id", num_chans, sampling_interval_us)
    payload += struct.pack("<{}d".format(num_chans), *resolutions)
    payload += pack_null_strings(channel_names)
    return pack_rda_message(RDA_START, payload)


def pack_marker(position, label):
    marker_type = "Stimulus"
    marker_desc = "S {}".format(int(label))
    marker_text = pack_null_strings([marker_type, marker_desc])
    marker_size = 16 + len(marker_text)
    marker_points = 1
    marker_channel = -1
    return struct.pack(
        "<IIIi",
        marker_size,
        int(position),
        marker_points,
        marker_channel,
    ) + marker_text


def pack_data_message(block_index, eeg, markers):
    eeg = np.asarray(eeg, dtype=np.float32)
    points = int(eeg.shape[0])
    marker_payload = b"".join(pack_marker(position, label) for position, label in markers)
    payload = struct.pack("<III", int(block_index), points, len(markers))
    payload += eeg.tobytes(order="C")
    payload += marker_payload
    return pack_rda_message(RDA_DATA_FLOAT32, payload)


class ContinuousEEGGenerator:
    """Generate continuous EEG-like samples in microvolts."""

    def __init__(self, args, channel_names):
        self.args = args
        self.channel_names = list(channel_names)
        self.srate = float(args.srate)
        self.rng = np.random.default_rng(args.seed)
        self.sample_cursor = 0
        self.alpha_phase = self.rng.uniform(0.0, 2.0 * np.pi, len(channel_names))
        self.beta_phase = self.rng.uniform(0.0, 2.0 * np.pi, len(channel_names))
        self.drift_phase = self.rng.uniform(0.0, 2.0 * np.pi, len(channel_names))
        self.line_phase = self.rng.uniform(0.0, 2.0 * np.pi, len(channel_names))
        self.alpha_amp = self.rng.uniform(0.5, 1.2, len(channel_names)) * args.alpha_amp
        self.beta_amp = self.rng.uniform(0.5, 1.2, len(channel_names)) * args.beta_amp
        self.drift_amp = self.rng.uniform(0.5, 1.5, len(channel_names)) * args.drift_amp
        self.events = parse_int_list(args.events)
        self.event_index = 0
        self.next_event_sample = int(round(args.event_start_sec * self.srate))
        self.event_interval_samples = max(1, int(round(args.event_interval_sec * self.srate)))
        self.no_events = args.no_events or not self.events
        self.active_effects = []
        self.name_to_index = {name.upper(): index for index, name in enumerate(channel_names)}

    def next_block(self, block_samples):
        start = self.sample_cursor
        stop = start + int(block_samples)
        indices = np.arange(start, stop, dtype=np.float64)
        t = indices / self.srate

        eeg = self.rng.normal(
            loc=0.0,
            scale=float(self.args.noise_std),
            size=(int(block_samples), len(self.channel_names)),
        )
        eeg += self.alpha_amp.reshape(1, -1) * np.sin(
            2.0 * np.pi * self.args.alpha_freq * t.reshape(-1, 1)
            + self.alpha_phase.reshape(1, -1)
        )
        eeg += self.beta_amp.reshape(1, -1) * np.sin(
            2.0 * np.pi * self.args.beta_freq * t.reshape(-1, 1)
            + self.beta_phase.reshape(1, -1)
        )
        eeg += self.drift_amp.reshape(1, -1) * np.sin(
            2.0 * np.pi * self.args.drift_freq * t.reshape(-1, 1)
            + self.drift_phase.reshape(1, -1)
        )
        if self.args.line_noise_amp > 0:
            eeg += self.args.line_noise_amp * np.sin(
                2.0 * np.pi * self.args.line_freq * t.reshape(-1, 1)
                + self.line_phase.reshape(1, -1)
            )

        markers = self._markers_in_block(start, stop)
        self._apply_optional_class_effect(eeg, start, stop)
        self.sample_cursor = stop
        return eeg, markers

    def _markers_in_block(self, start, stop):
        markers = []
        if self.no_events:
            return markers

        while self.next_event_sample < stop:
            if self.next_event_sample >= start:
                label = self.events[self.event_index % len(self.events)]
                position = self.next_event_sample - start
                markers.append((position, label))
                self._start_optional_effect(self.next_event_sample, label)
                self.event_index += 1
            self.next_event_sample += self.event_interval_samples
        return markers

    def _start_optional_effect(self, event_sample, label):
        if self.args.effect_size <= 0:
            return
        effect_samples = int(round(self.args.effect_duration_sec * self.srate))
        self.active_effects.append(
            {
                "start": int(event_sample),
                "stop": int(event_sample + effect_samples),
                "label": int(label),
            }
        )

    def _apply_optional_class_effect(self, eeg, block_start, block_stop):
        if self.args.effect_size <= 0:
            return
        c3 = self.name_to_index.get("C3")
        c4 = self.name_to_index.get("C4")
        if c3 is None or c4 is None:
            return

        still_active = []
        for effect in self.active_effects:
            overlap_start = max(block_start, effect["start"])
            overlap_stop = min(block_stop, effect["stop"])
            if overlap_start < overlap_stop:
                local_start = overlap_start - block_start
                local_stop = overlap_stop - block_start
                t = np.arange(overlap_start, overlap_stop, dtype=np.float64) / self.srate
                carrier = np.sin(2.0 * np.pi * 12.0 * t)
                if effect["label"] == 1:
                    eeg[local_start:local_stop, c3] += self.args.effect_size * carrier
                elif effect["label"] == 2:
                    eeg[local_start:local_stop, c4] += self.args.effect_size * carrier
            if effect["stop"] > block_stop:
                still_active.append(effect)
        self.active_effects = still_active


def stream_to_client(conn, addr, args, channel_names):
    generator = ContinuousEEGGenerator(args, channel_names)
    block_samples = int(args.block_samples)
    block_sec = block_samples / float(args.srate)
    block_index = 0
    started_at = time.perf_counter()
    next_send = started_at
    last_status = started_at

    conn.sendall(pack_start_message(channel_names, args.srate))
    print("Client connected: {}:{}".format(addr[0], addr[1]))
    print(
        "Streaming {} channels at {:.3f} Hz, block_samples={}, block_duration={:.3f} ms".format(
            len(channel_names),
            float(args.srate),
            block_samples,
            block_sec * 1000.0,
        )
    )

    while True:
        if args.duration > 0 and time.perf_counter() - started_at >= args.duration:
            conn.sendall(pack_rda_message(RDA_STOP))
            break

        eeg, markers = generator.next_block(block_samples)
        conn.sendall(pack_data_message(block_index, eeg, markers))
        block_index += 1

        now = time.perf_counter()
        if now - last_status >= args.status_interval:
            elapsed = generator.sample_cursor / float(args.srate)
            marker_text = markers[-1][1] if markers else "-"
            print(
                "sent_blocks={} sent_samples={} stream_time={:.1f}s last_marker={}".format(
                    block_index,
                    generator.sample_cursor,
                    elapsed,
                    marker_text,
                )
            )
            last_status = now

        next_send += block_sec
        sleep_sec = next_send - time.perf_counter()
        if sleep_sec > 0:
            time.sleep(sleep_sec)


def run_server(args):
    channel_names = parse_channels(args.channels)
    if not channel_names:
        raise ValueError("at least one channel is required")

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((args.host, int(args.port)))
    server.listen(1)
    print("Simulated BrainVision RDA server listening on {}:{} ...".format(args.host, args.port))
    print("Press Ctrl+C to stop.")

    try:
        while True:
            conn, addr = server.accept()
            with conn:
                try:
                    stream_to_client(conn, addr, args, channel_names)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    print("Client disconnected.")
    except KeyboardInterrupt:
        print("Stopping simulated RDA server.")
    finally:
        server.close()


def make_parser():
    parser = argparse.ArgumentParser(
        description="Continuously stream simulated EEG as a BrainVision RDA server."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=51244)
    parser.add_argument("--srate", type=float, default=FORMAL_EEG_SRATE)
    parser.add_argument("--block-samples", type=int, default=25)
    parser.add_argument("--duration", type=float, default=0.0, help="0 means stream forever")
    parser.add_argument("--channels", default=DEFAULT_CHANNELS)
    parser.add_argument("--seed", type=int, default=20260701)

    parser.add_argument("--noise-std", type=float, default=8.0)
    parser.add_argument("--alpha-freq", type=float, default=10.0)
    parser.add_argument("--alpha-amp", type=float, default=4.0)
    parser.add_argument("--beta-freq", type=float, default=20.0)
    parser.add_argument("--beta-amp", type=float, default=1.5)
    parser.add_argument("--drift-freq", type=float, default=0.2)
    parser.add_argument("--drift-amp", type=float, default=5.0)
    parser.add_argument("--line-freq", type=float, default=50.0)
    parser.add_argument("--line-noise-amp", type=float, default=0.8)

    parser.add_argument("--events", default="1,2", help="marker labels to cycle through")
    parser.add_argument("--event-start-sec", type=float, default=2.0)
    parser.add_argument("--event-interval-sec", type=float, default=6.0)
    parser.add_argument("--no-events", action="store_true", help="disable simulated RDA markers")
    parser.add_argument(
        "--effect-size",
        type=float,
        default=0.0,
        help="0 means no real class information; larger values inject a fake C3/C4 class effect",
    )
    parser.add_argument("--effect-duration-sec", type=float, default=4.0)
    parser.add_argument("--status-interval", type=float, default=2.0)
    return parser


if __name__ == "__main__":
    run_server(make_parser().parse_args())

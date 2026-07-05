# -*- coding: utf-8 -*-
"""Record Brain Products RDA data for MetaBCI brainflow workflows.

This script does not present any stimulus and does not run signal processing.
Use it together with a brainstim paradigm such as:

    MetaBCI/mycode/offline_port.py

Expected hardware flow:

    brainstim paradigm -> serial/trigger box -> BrainVision Recorder marker
    BrainVision Recorder -> RDA 127.0.0.1:51244 -> this recorder

The saved files are a MetaBCI-side mirror of the stream. For formal data,
also press Record in BrainVision Recorder so BP saves .vhdr/.eeg/.vmrk.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np


def find_metabci_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / "metabci").is_dir():
            return parent
    raise RuntimeError("Could not find MetaBCI package root containing 'metabci'.")


PACKAGE_ROOT = find_metabci_root()
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from metabci.brainflow.amplifiers import BrainProductsRDA  # noqa: E402


def nonzero_trigger_events(trigger):
    trigger = np.asarray(np.rint(trigger), dtype=np.int32)
    samples = np.flatnonzero(trigger)
    if samples.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    return np.column_stack((samples, trigger[samples])).astype(np.int64)


def unique_recording_stem(save_dir, base_stem, save_fif=False):
    suffixes = [".npz", "_markers.csv"]
    if save_fif:
        suffixes.append("_raw.fif")

    for index in range(10000):
        stem = base_stem if index == 0 else "{}_{:03d}".format(base_stem, index)
        final_paths = [save_dir / "{}{}".format(stem, suffix) for suffix in suffixes]
        tmp_path = save_dir / ".{}.tmp.npz".format(stem)
        if tmp_path.exists():
            continue
        if not any(path.exists() for path in final_paths):
            return stem
    raise RuntimeError("Could not create a unique recording name under {}".format(save_dir))


class BPRDARecorder:
    def __init__(self, args):
        self.args = args
        self.amp = BrainProductsRDA(
            device_address=(args.host, args.port),
            timeout=args.timeout,
        )
        self.packets = []
        self.srate = None
        self.channel_names = []
        self.total_samples = 0
        self.started_at = None
        self.last_status = 0.0
        self.packet_count = 0
        self.last_packet_samples = 0
        self.last_packet_duration_ms = 0.0
        self.last_packet_interval_ms = None
        self.last_packet_wall_time = None
        self.debug_packets_printed = 0

    def connect(self):
        print("Connecting BrainVision RDA {}:{} ...".format(
            self.args.host,
            self.args.port,
        ))
        self.amp.connect_tcp()

        print("Waiting for first data packet ...")
        first = np.asarray(self.amp.recv(), dtype=np.float64)
        while first.size == 0:
            first = np.asarray(self.amp.recv(), dtype=np.float64)
        if first.ndim != 2 or first.shape[1] < 2:
            raise RuntimeError("invalid first packet shape: {}".format(first.shape))

        self.srate = float(self.amp.srate or self.args.fallback_srate)
        total_channels = first.shape[1] - 1
        self.channel_names = self.amp.channel_names or [
            "CH{}".format(index + 1) for index in range(total_channels)
        ]
        self.append(first)

        print("Connected: {} EEG channels, {:.3f} Hz".format(
            total_channels,
            self.srate,
        ))
        print("Channel preview: {}".format(self.channel_names[:12]))

    def append(self, packet):
        packet = np.asarray(packet, dtype=np.float64)
        if packet.ndim != 2 or packet.shape[0] == 0:
            return
        self.packets.append(packet.copy())
        self.total_samples += packet.shape[0]
        self.packet_count += 1
        self.last_packet_samples = int(packet.shape[0])
        self.last_packet_duration_ms = (
            self.last_packet_samples / float(self.srate) * 1000.0
            if self.srate
            else 0.0
        )

        now = time.perf_counter()
        if self.last_packet_wall_time is not None:
            self.last_packet_interval_ms = (now - self.last_packet_wall_time) * 1000.0
        self.last_packet_wall_time = now

        if self.args.packet_debug:
            limit = int(self.args.packet_debug_limit)
            if limit <= 0 or self.debug_packets_printed < limit:
                interval_text = (
                    "{:.3f} ms".format(self.last_packet_interval_ms)
                    if self.last_packet_interval_ms is not None
                    else "n/a"
                )
                print(
                    "packet #{:06d}: samples={} duration={:.3f} ms recv_interval={}".format(
                        self.packet_count,
                        self.last_packet_samples,
                        self.last_packet_duration_ms,
                        interval_text,
                    )
                )
                self.debug_packets_printed += 1

    def run(self):
        self.connect()
        self.started_at = time.perf_counter()
        self.last_status = self.started_at
        print("Recording RDA stream. Press Ctrl+C to stop.")

        try:
            while True:
                if self.args.duration > 0:
                    elapsed = time.perf_counter() - self.started_at
                    if elapsed >= self.args.duration:
                        break
                packet = np.asarray(self.amp.recv(), dtype=np.float64)
                self.append(packet)
                self.print_status()
        except KeyboardInterrupt:
            print("Stopping by Ctrl+C.")
        except (TimeoutError, socket.timeout, ConnectionError, OSError) as exc:
            print(
                "RDA stream stopped or timed out: {}: {}. Saving received data ...".format(
                    type(exc).__name__,
                    exc,
                )
            )
        finally:
            self.close()
            self.save()

    def print_status(self):
        now = time.perf_counter()
        if now - self.last_status < self.args.status_interval:
            return
        self.last_status = now
        elapsed = self.total_samples / self.srate if self.srate else 0.0
        trigger_count = 0
        trigger_labels = []
        if self.packets:
            trigger = np.concatenate([p[:, -1] for p in self.packets])
            events = nonzero_trigger_events(trigger)
            trigger_count = events.shape[0]
            if trigger_count:
                trigger_labels = sorted(set(events[:, 1].astype(int).tolist()))
        print(
            "samples={} elapsed={:.1f}s packets={} last_packet={} samples/{:.3f} ms recv_interval={} triggers={} labels={}".format(
                self.total_samples,
                elapsed,
                self.packet_count,
                self.last_packet_samples,
                self.last_packet_duration_ms,
                (
                    "{:.3f} ms".format(self.last_packet_interval_ms)
                    if self.last_packet_interval_ms is not None
                    else "n/a"
                ),
                trigger_count,
                trigger_labels,
            )
        )

    def close(self):
        try:
            self.amp.close_connection()
        except Exception:
            pass

    def save(self):
        if self.args.no_save:
            print("Saving disabled by --no-save.")
            return
        if not self.packets:
            print("No data to save.")
            return

        save_dir = Path(self.args.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        base_stem = "{}_sub{:02d}_run{:02d}_{}".format(
            self.args.session_name,
            self.args.subject,
            self.args.run,
            stamp,
        )
        stem = unique_recording_stem(save_dir, base_stem, save_fif=self.args.save_fif)

        raw_packets = np.vstack(self.packets)
        eeg = raw_packets[:, :-1]
        trigger = np.asarray(np.rint(raw_packets[:, -1]), dtype=np.int32)
        events = nonzero_trigger_events(trigger)

        npz_path = save_dir / "{}.npz".format(stem)
        tmp_npz_path = save_dir / ".{}.tmp.npz".format(stem)
        save_npz = np.savez_compressed if self.args.compressed else np.savez
        try:
            with tmp_npz_path.open("wb") as f:
                save_npz(
                    f,
                    eeg=eeg,
                    trigger=trigger,
                    events=events,
                    srate=np.asarray([self.srate], dtype=np.float64),
                    channel_names=np.asarray(self.channel_names, dtype=object),
                    args_json=np.asarray(
                        [json.dumps(vars(self.args), ensure_ascii=False, default=str)],
                        dtype=object,
                    ),
                )
            if npz_path.exists():
                raise FileExistsError("Refusing to overwrite existing NPZ: {}".format(npz_path))
            tmp_npz_path.replace(npz_path)
        finally:
            if tmp_npz_path.exists():
                try:
                    tmp_npz_path.unlink()
                except OSError:
                    pass

        csv_path = save_dir / "{}_markers.csv".format(stem)
        self.save_marker_csv(csv_path, events)

        saved_paths = [npz_path, csv_path]
        if self.args.save_fif:
            fif_path = save_dir / "{}_raw.fif".format(stem)
            try:
                self.save_fif(fif_path, eeg, trigger, events)
                saved_paths.append(fif_path)
            except Exception as exc:
                print("FIF save skipped: {}".format(exc))

        print("Saved RDA recording:")
        for path in saved_paths:
            print("  {}".format(path))

        if events.shape[0] == 0:
            print(
                "Warning: no non-zero trigger was found. Check COM/TriggerBox "
                "and BrainVision Recorder marker settings."
            )

    def save_marker_csv(self, csv_path, events):
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["sample", "time_sec", "label"])
            for sample, label in events:
                writer.writerow([int(sample), float(sample) / self.srate, int(label)])

    def save_fif(self, fif_path, eeg, trigger, events):
        import mne

        channel_names = list(self.channel_names)
        if len(channel_names) != eeg.shape[1]:
            channel_names = ["CH{}".format(index + 1) for index in range(eeg.shape[1])]

        info = mne.create_info(
            ch_names=channel_names + ["STI 014"],
            sfreq=float(self.srate),
            ch_types=["eeg"] * eeg.shape[1] + ["stim"],
        )
        raw_data = np.vstack((
            eeg.T * self.args.fif_scale,
            trigger.reshape(1, -1).astype(np.float64),
        ))
        raw = mne.io.RawArray(raw_data, info, verbose=False)

        if events.shape[0] > 0:
            mne_events = np.column_stack((
                events[:, 0].astype(np.int64),
                np.zeros(events.shape[0], dtype=np.int32),
                events[:, 1].astype(np.int32),
            ))
            raw.set_annotations(
                mne.annotations_from_events(mne_events, sfreq=float(self.srate))
            )

        raw.save(str(fif_path), overwrite=False, verbose=False)


def make_parser():
    parser = argparse.ArgumentParser(
        description="Record Brain Products Recorder RDA stream without processing."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=51244)
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="recording duration in seconds; 0 means stop with Ctrl+C",
    )
    parser.add_argument("--fallback-srate", type=float, default=1000.0)
    parser.add_argument("--status-interval", type=float, default=2.0)
    parser.add_argument(
        "--packet-debug",
        action="store_true",
        help="print packet sample count, packet duration, and receive interval",
    )
    parser.add_argument(
        "--packet-debug-limit",
        type=int,
        default=20,
        help="number of packet-debug lines to print; use 0 to print every packet",
    )
    parser.add_argument(
        "--save-dir",
        default=str(Path(__file__).resolve().parent / "data" / "bp_rda"),
    )
    parser.add_argument("--session-name", default="bp_rda")
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument(
        "--compressed",
        action="store_true",
        help="save compressed .npz; smaller but slower and easier to interrupt",
    )
    parser.add_argument(
        "--no-save-fif",
        action="store_false",
        dest="save_fif",
        help="disable exporting an MNE FIF file",
    )
    parser.set_defaults(save_fif=True)
    parser.add_argument(
        "--fif-scale",
        type=float,
        default=1e-6,
        help="scale EEG values when writing FIF; RDA floats are usually microvolts",
    )
    return parser


if __name__ == "__main__":
    BPRDARecorder(make_parser().parse_args()).run()

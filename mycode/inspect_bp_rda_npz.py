# -*- coding: utf-8 -*-
"""Inspect and plot a BP RDA recording saved by bp_rda_recorder.py."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal


# ==================== User Config ====================
#
# Directly set the .npz file you want to inspect here.
# Leave NPZ_FILE empty only when you want to use the newest file in LATEST_DIR.
NPZ_FILE = r"D:\WorkingFolder\ZhutaoLi\BCICompetition\MetaBCI\mycode\data\control_recordings\control_20260703_210359_637703_sub01_run01_20260703_210555_744809.npz"
LATEST_DIR = str(Path(__file__).resolve().parent / "data" / "bp_rda")

# Default display settings.
# Empty means draw all channels that exist in the file. Use a comma-separated
# list such as "C3,CZ,C4" when you only want selected channels.
DISPLAY_CHANNELS = ""
DISPLAY_START = 0.0
DISPLAY_DURATION = 800.0
FILTER_BANDPASS = "1,40"
FILTER_NOTCH = 50.0


def parse_channels(value):
    if value is None or value.strip() == "":
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def resolve_channels(requested, channel_names, max_channels):
    if not requested:
        return list(range(len(channel_names)))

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

    bad = [index for index in indices if index < 0 or index >= len(channel_names)]
    if bad:
        raise ValueError("channel index out of range: {}".format(bad))
    return indices


def robust_spacing(data, fallback):
    valid = data[np.isfinite(data)]
    if valid.size == 0:
        return fallback
    centered = valid - np.nanmedian(valid)
    level = np.nanpercentile(np.abs(centered), 95)
    if not np.isfinite(level) or level <= 0:
        return fallback
    return max(fallback, level * 4)


def parse_frequency_pair(value):
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in ("none", "off", "false"):
        return None
    parts = [float(item.strip()) for item in text.split(",") if item.strip()]
    if len(parts) != 2:
        raise ValueError("frequency pair must contain two comma-separated numbers")
    low, high = parts
    if low <= 0 or high <= low:
        raise ValueError("frequency pair must satisfy 0 < low < high")
    return low, high


def filter_visible_eeg(data, srate, args):
    """Filter data shaped as samples x channels for plotting only."""

    filtered = np.asarray(data, dtype=np.float64).copy()
    if not args.apply_filter:
        return filtered

    bandpass = parse_frequency_pair(args.bandpass)
    nyquist = float(srate) / 2.0

    if bandpass is not None:
        low, high = bandpass
        if high >= nyquist:
            raise ValueError(
                "bandpass high cutoff {:.3f} must be lower than Nyquist {:.3f}".format(
                    high,
                    nyquist,
                )
            )
        sos = signal.butter(
            int(args.filter_order),
            [low, high],
            btype="bandpass",
            fs=float(srate),
            output="sos",
        )
        try:
            filtered = signal.sosfiltfilt(sos, filtered, axis=0)
        except ValueError:
            filtered = signal.sosfilt(sos, filtered, axis=0)

    notch = None if args.notch is None else float(args.notch)
    if notch and notch > 0 and notch < nyquist:
        b, a = signal.iirnotch(
            w0=notch,
            Q=float(args.notch_q),
            fs=float(srate),
        )
        try:
            filtered = signal.filtfilt(b, a, filtered, axis=0)
        except ValueError:
            filtered = signal.lfilter(b, a, filtered, axis=0)

    return filtered


def load_recording(path):
    data = np.load(path, allow_pickle=True)
    eeg = np.asarray(data["eeg"], dtype=np.float64)
    trigger = np.asarray(data["trigger"], dtype=np.int32)
    srate = float(np.ravel(data["srate"])[0])
    channel_names = [str(item) for item in data["channel_names"].tolist()]
    if "events" in data:
        events = np.asarray(data["events"], dtype=np.int64)
    else:
        event_samples = np.flatnonzero(trigger)
        events = np.column_stack((event_samples, trigger[event_samples]))
    return eeg, trigger, events, srate, channel_names, list(data.files)


def print_summary(path, eeg, trigger, events, srate, channel_names, keys):
    duration = eeg.shape[0] / srate
    labels = sorted(set(events[:, 1].astype(int).tolist())) if events.size else []

    print("File: {}".format(path))
    print("Keys: {}".format(keys))
    print("EEG shape: samples={} channels={}".format(eeg.shape[0], eeg.shape[1]))
    print("Sampling rate: {:.3f} Hz".format(srate))
    print("Duration: {:.2f} s".format(duration))
    print("Channel preview: {}".format(channel_names[:20]))
    print("Trigger events: {}".format(events.shape[0]))
    print("Trigger labels: {}".format(labels))

    if events.size:
        print("Label counts:")
        for label in labels:
            count = int(np.sum(events[:, 1] == label))
            print("  {}: {}".format(label, count))
        print("First events:")
        for sample, label in events[:10]:
            print("  sample={} time={:.3f}s label={}".format(
                int(sample),
                int(sample) / srate,
                int(label),
            ))
    else:
        print("No non-zero trigger found.")


def plot_recording(path, eeg, trigger, events, srate, channel_names, args):
    if eeg.shape[0] == 0:
        print("No EEG samples to plot.")
        return

    start_sample = max(0, int(round(args.start * srate)))
    if args.duration > 0:
        stop_sample = min(eeg.shape[0], start_sample + int(round(args.duration * srate)))
    else:
        stop_sample = eeg.shape[0]
    if stop_sample <= start_sample:
        raise ValueError("empty plot interval")

    requested = parse_channels(args.channels)
    indices = resolve_channels(requested, channel_names, args.max_channels)
    visible = eeg[start_sample:stop_sample, indices]
    visible = filter_visible_eeg(visible, srate, args)
    x = np.arange(start_sample, stop_sample) / srate
    spacing = robust_spacing(visible, args.spacing) if args.auto_spacing else args.spacing
    offsets = np.arange(len(indices))[::-1] * spacing

    centered = visible - np.nanmedian(visible, axis=0, keepdims=True)

    fig, ax = plt.subplots(figsize=(14, 7.5))
    for i, ch_index in enumerate(indices):
        ax.plot(x, centered[:, i] + offsets[i], lw=0.8, label=channel_names[ch_index])

    ymin, ymax = -spacing, offsets[0] + spacing
    ax.set_ylim(ymin, ymax)
    ax.set_yticks(offsets)
    ax.set_yticklabels([channel_names[index] for index in indices])
    ax.set_xlabel("Time (s)")
    if args.apply_filter:
        filter_text = "filtered {} Hz + notch {} Hz".format(args.bandpass, args.notch)
    else:
        filter_text = "raw"
    ax.set_title("{} | EEG + trigger markers | {}".format(Path(path).name, filter_text))
    ax.grid(True, axis="x", alpha=0.25)

    event_mask = (events[:, 0] >= start_sample) & (events[:, 0] < stop_sample)
    visible_events = events[event_mask]
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for sample, label in visible_events:
        t = int(sample) / srate
        color = colors[int(label) % len(colors)]
        ax.axvline(t, color=color, lw=1.2, alpha=0.9)
        ax.text(
            t,
            ymax,
            str(int(label)),
            color=color,
            fontsize=9,
            va="top",
            ha="left",
            rotation=90,
        )

    if args.save_fig:
        fig_path = Path(args.save_fig)
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_path, dpi=160, bbox_inches="tight")
        print("Saved figure: {}".format(fig_path))

    if not args.no_show:
        plt.show()


def latest_npz_in_dir(directory):
    directory = Path(directory)
    files = sorted(
        directory.glob("*.npz"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not files:
        raise FileNotFoundError("no .npz file found in {}".format(directory))
    return files[0]


def resolve_npz_path(args):
    if args.npz_file:
        return args.npz_file
    if args.latest_dir:
        return str(latest_npz_in_dir(args.latest_dir))
    raise ValueError("please pass NPZ_FILE, --npz-file, or --latest-dir")


def make_parser():
    parser = argparse.ArgumentParser(
        description="Inspect a .npz file saved by bp_rda_recorder.py."
    )
    parser.add_argument(
        "npz_file_positional",
        nargs="?",
        help="path to the .npz file saved by bp_rda_recorder.py",
    )
    parser.add_argument(
        "--npz-file",
        dest="npz_file_named",
        default=None,
        help="path to the .npz file saved by bp_rda_recorder.py",
    )
    parser.add_argument(
        "--latest-dir",
        default=None,
        help="load the newest .npz file from this directory",
    )
    parser.add_argument("--channels", default=DISPLAY_CHANNELS)
    parser.add_argument("--max-channels", type=int, default=8)
    parser.add_argument("--start", type=float, default=DISPLAY_START)
    parser.add_argument(
        "--duration",
        type=float,
        default=DISPLAY_DURATION,
        help="seconds to plot; 0 means plot the whole recording",
    )
    parser.add_argument("--spacing", type=float, default=50.0)
    parser.add_argument(
        "--fixed-spacing",
        action="store_false",
        dest="auto_spacing",
        help="disable automatic vertical spacing",
    )
    parser.set_defaults(auto_spacing=True)
    parser.add_argument(
        "--no-filter",
        action="store_false",
        dest="apply_filter",
        help="plot raw EEG without the default bandpass/notch filters",
    )
    parser.set_defaults(apply_filter=True)
    parser.add_argument(
        "--bandpass",
        default=FILTER_BANDPASS,
        help='bandpass for plotting, default "1,40"; use "none" to disable',
    )
    parser.add_argument(
        "--notch",
        type=float,
        default=FILTER_NOTCH,
        help="notch frequency for plotting, default 50 Hz; use 0 to disable",
    )
    parser.add_argument("--notch-q", type=float, default=30.0)
    parser.add_argument("--filter-order", type=int, default=4)
    parser.add_argument("--save-fig", default=None)
    parser.add_argument("--no-show", action="store_true")
    return parser


def main():
    args = make_parser().parse_args()
    args.npz_file = args.npz_file_named or args.npz_file_positional or NPZ_FILE
    if not args.latest_dir and not args.npz_file:
        args.latest_dir = LATEST_DIR
    npz_file = resolve_npz_path(args)
    print("Using NPZ file: {}".format(npz_file))
    try:
        eeg, trigger, events, srate, channel_names, keys = load_recording(npz_file)
    except Exception as exc:
        print("Failed to read NPZ file: {}".format(exc))
        print(
            "This usually means the .npz was interrupted or corrupted while saving. "
            "Use another recording file or collect the data again."
        )
        raise SystemExit(1)
    print_summary(npz_file, eeg, trigger, events, srate, channel_names, keys)
    plot_recording(npz_file, eeg, trigger, events, srate, channel_names, args)


if __name__ == "__main__":
    main()

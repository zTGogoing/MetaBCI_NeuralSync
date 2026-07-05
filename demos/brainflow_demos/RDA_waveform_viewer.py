# -*- coding: utf-8 -*-
"""
Realtime waveform viewer for Brain Products / BrainVision Recorder RDA streams.

Example
-------
python demos/brainflow_demos/RDA_waveform_viewer.py --host 127.0.0.1 --port 51244

Select channels by index:
python demos/brainflow_demos/RDA_waveform_viewer.py --channels 0,1,2,3,4,5,6,7

Select channels by name:
python demos/brainflow_demos/RDA_waveform_viewer.py --channels Fz,Cz,Pz,Oz
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from metabci.brainflow.amplifiers import BrainProductsRDA  # noqa: E402


def parse_channels(value):
    if value is None or value.strip() == "":
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def resolve_channel_indices(channel_args, channel_names, total_channels, max_channels):
    if not channel_args:
        return list(range(min(max_channels, total_channels)))

    if all(item.isdigit() for item in channel_args):
        indices = [int(item) for item in channel_args]
    else:
        upper_names = {name.upper(): i for i, name in enumerate(channel_names)}
        indices = []
        for name in channel_args:
            key = name.upper()
            if key not in upper_names:
                raise ValueError(
                    "channel name '{}' not found. Available preview: {}".format(
                        name, channel_names[:20]
                    )
                )
            indices.append(upper_names[key])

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


def run(args):
    amp = BrainProductsRDA(device_address=(args.host, args.port), timeout=args.timeout)
    print("Connecting BrainVision RDA {}:{} ...".format(args.host, args.port))
    amp.connect_tcp()

    print("Waiting for first data packet...")
    first = np.asarray(amp.recv(), dtype=np.float64)
    if first.ndim != 2 or first.shape[1] < 2:
        raise RuntimeError("invalid first packet shape: {}".format(first.shape))

    total_channels = first.shape[1] - 1
    channel_names = amp.channel_names or [
        "CH{}".format(index) for index in range(total_channels)
    ]
    indices = resolve_channel_indices(
        parse_channels(args.channels),
        channel_names,
        total_channels,
        args.max_channels,
    )
    labels = [channel_names[index] for index in indices]

    srate = amp.srate or args.fallback_srate
    buffer_points = max(2, int(args.window * srate))
    buffer = np.full((buffer_points, len(indices)), np.nan)
    trigger_buffer = np.full((buffer_points, 1), np.nan)

    filled_points = 0
    total_points = 0
    filled_points = append_to_stream_buffer(buffer, first[:, indices], filled_points)
    append_to_stream_buffer(trigger_buffer, first[:, -1], total_points)
    total_points += first.shape[0]
    x = make_time_axis(filled_points, total_points, srate)

    plt.ion()
    fig, ax = plt.subplots(figsize=(12, 7))
    fig.canvas.manager.set_window_title("MetaBCI RDA waveform")

    spacing = args.spacing
    offsets = np.arange(len(indices))[::-1] * spacing
    centered = buffer[:filled_points] - np.nanmedian(
        buffer[:filled_points], axis=0, keepdims=True
    )
    lines = []
    for channel_i, label in enumerate(labels):
        line, = ax.plot(
            x,
            centered[:, channel_i] + offsets[channel_i],
            lw=0.9,
            label=label,
        )
        lines.append(line)

    trigger_text = ax.text(
        0.01,
        0.98,
        "",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=10,
    )
    ax.set_xlim(0, args.window)
    ax.set_xlabel("Elapsed time (s)")
    ax.set_yticks(offsets)
    ax.set_yticklabels(labels)
    ax.set_title(
        "RDA {}:{} | {:.3f} Hz | {} channel(s)".format(
            args.host, args.port, srate, len(indices)
        )
    )
    ax.grid(True, axis="x", alpha=0.25)
    plt.show(block=False)

    print("Showing channels: {}".format(labels))
    print("Close the plot window or press Ctrl+C to stop.")

    try:
        while plt.fignum_exists(fig.number):
            packet = np.asarray(amp.recv(), dtype=np.float64)
            if packet.ndim != 2 or packet.shape[1] < 2:
                continue

            old_filled_points = filled_points
            filled_points = append_to_stream_buffer(
                buffer, packet[:, indices], old_filled_points
            )
            append_to_stream_buffer(trigger_buffer, packet[:, -1], old_filled_points)
            total_points += packet.shape[0]
            x = make_time_axis(filled_points, total_points, srate)

            if args.auto_spacing:
                spacing = robust_spacing(buffer[:filled_points], args.spacing)
                offsets = np.arange(len(indices))[::-1] * spacing
                ax.set_yticks(offsets)
                ax.set_yticklabels(labels)

            centered = buffer[:filled_points] - np.nanmedian(
                buffer[:filled_points], axis=0, keepdims=True
            )
            for channel_i, line in enumerate(lines):
                line.set_data(x, centered[:, channel_i] + offsets[channel_i])

            elapsed_time = total_points / srate
            if elapsed_time <= args.window:
                ax.set_xlim(0, args.window)
            else:
                ax.set_xlim(elapsed_time - args.window, elapsed_time)
            ax.set_ylim(-spacing, offsets[0] + spacing)
            valid_trigger = trigger_buffer[:filled_points, 0]
            triggers = valid_trigger[np.isfinite(valid_trigger) & (valid_trigger != 0)]
            if triggers.size:
                trigger_text.set_text("trigger: {}".format(int(triggers[-1])))
            else:
                trigger_text.set_text("trigger: none")

            fig.canvas.draw_idle()
            plt.pause(args.refresh)

    except KeyboardInterrupt:
        pass
    finally:
        amp.close_connection()
        print("Viewer closed.")


def make_parser():
    parser = argparse.ArgumentParser(description="Realtime RDA waveform viewer.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=51244)
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--window", type=float, default=5.0)
    parser.add_argument("--channels", default=None)
    parser.add_argument("--max-channels", type=int, default=8)
    parser.add_argument("--spacing", type=float, default=50.0)
    parser.add_argument(
        "--fixed-spacing",
        action="store_false",
        dest="auto_spacing",
        help="disable automatic vertical spacing",
    )
    parser.add_argument("--refresh", type=float, default=0.02)
    parser.add_argument("--fallback-srate", type=float, default=1000.0)
    return parser


if __name__ == "__main__":
    run(make_parser().parse_args())

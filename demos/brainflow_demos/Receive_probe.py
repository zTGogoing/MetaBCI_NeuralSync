# -*- coding: utf-8 -*-
"""
Probe whether MetaBCI can receive online EEG data.

Known-device examples
---------------------
NeuroScan:
    python demos/brainflow_demos/Receive_probe.py --device neuroscan ^
        --host 127.0.0.1 --port 4000 --srate 1000 --num-chans 68

Neuracle:
    python demos/brainflow_demos/Receive_probe.py --device neuracle ^
        --host 127.0.0.1 --port 8712 --srate 1000 --num-chans 9

Raw TCP port check:
    python demos/brainflow_demos/Receive_probe.py --device raw ^
        --host 127.0.0.1 --port 51234

Brain Products / BrainVision Recorder RDA:
    python demos/brainflow_demos/Receive_probe.py --device rda ^
        --host 127.0.0.1 --port 51244
"""

import argparse
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from metabci.brainflow.amplifiers import (  # noqa: E402
    Curry8,
    HTOnlineSystem,
    Neuracle,
    NeuroScan,
)


RDA_GUID = bytes.fromhex("8e45584396c9864caf4a98bbf6c91450")


def recv_exact(sock, size):
    chunks = []
    total = 0
    while total < size:
        chunk = sock.recv(size - total)
        if not chunk:
            raise ConnectionError("socket closed while reading {} bytes".format(size))
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks)


def print_samples(samples, index):
    if samples is None:
        print("packet {}: no samples".format(index))
        return

    arr = np.asarray(samples)
    print("packet {}: shape={}".format(index, arr.shape))
    if arr.size == 0:
        return

    if arr.ndim == 1:
        preview = arr[: min(10, arr.shape[0])]
        print("  preview={}".format(preview))
        return

    eeg = arr[:, :-1]
    trigger = arr[:, -1]
    nonzero_trigger = trigger[trigger != 0]
    print(
        "  eeg_min={:.6g}, eeg_max={:.6g}, trigger_nonzero={}".format(
            float(np.nanmin(eeg)),
            float(np.nanmax(eeg)),
            nonzero_trigger[:10].astype(int).tolist(),
        )
    )


def build_amp(args):
    address = (args.host, args.port)
    if args.device == "neuroscan":
        return NeuroScan(address, srate=args.srate, num_chans=args.num_chans)
    if args.device == "curry8":
        return Curry8(address, srate=args.srate, num_chans=args.num_chans)
    if args.device == "neuracle":
        return Neuracle(address, srate=args.srate, num_chans=args.num_chans)
    if args.device == "ht":
        return HTOnlineSystem(
            address,
            srate=args.srate,
            packet_samples=args.packet_samples,
            num_chans=args.num_chans,
        )
    raise ValueError("unsupported device: {}".format(args.device))


def start_known_device_stream(amp, args):
    amp.connect_tcp()

    if args.device == "neuroscan":
        amp.start_acq()
        amp.send(amp._COMMANDS["start_trans"])
        time.sleep(0.1)
        return

    if args.device == "curry8":
        amp.start_acq()
        amp.send(amp.command_code("RequestStreamingStart"))
        time.sleep(0.1)
        return

    if args.device == "ht":
        amp.send(amp._COMMANDS["start_acq"])
        time.sleep(0.1)
        return

    if args.device == "neuracle":
        time.sleep(0.1)
        return


def stop_known_device_stream(amp, args):
    if amp is None:
        return
    try:
        if args.device == "neuroscan":
            amp.send(amp._COMMANDS["stop_trans"])
            amp.stop_acq()
        elif args.device == "curry8":
            amp.send(amp.command_code("RequestStreamingStop"))
            amp.stop_acq()
        elif args.device == "ht":
            amp.send(amp._COMMANDS["stop_acq"])
    except Exception as exc:
        print("stop warning: {}".format(exc))
    try:
        amp.close_connection()
    except Exception as exc:
        print("close warning: {}".format(exc))


def probe_known_device(args):
    amp = None
    try:
        amp = build_amp(args)
        print("connecting {}:{} as {} ...".format(args.host, args.port, args.device))
        start_known_device_stream(amp, args)
        print("connected; reading {} packet(s)...".format(args.packets))

        for index in range(1, args.packets + 1):
            samples = amp.recv()
            print_samples(samples, index)
    finally:
        stop_known_device_stream(amp, args)


def probe_raw_tcp(args):
    print("connecting raw tcp {}:{} ...".format(args.host, args.port))
    with socket.create_connection((args.host, args.port), timeout=args.timeout) as sock:
        sock.settimeout(args.timeout)
        print("connected; waiting for up to {} seconds...".format(args.timeout))
        try:
            data = sock.recv(args.raw_bytes)
        except socket.timeout:
            print("connected, but no bytes arrived before timeout.")
            return

    print("received {} byte(s).".format(len(data)))
    if data:
        print("first bytes hex: {}".format(data[: min(64, len(data))].hex(" ")))


def parse_rda_header(header):
    guid = header[:16]
    if guid != RDA_GUID:
        raise ValueError("not a BrainVision RDA packet; guid={}".format(guid.hex(" ")))
    msg_size, msg_type = struct.unpack("<II", header[16:24])
    return msg_size, msg_type


def parse_zero_terminated_names(raw):
    names = raw.decode("utf-8", errors="replace").split("\x00")
    return [name for name in names if name]


def parse_rda_markers(raw, marker_count):
    markers = []
    offset = 0
    for _ in range(marker_count):
        if offset + 16 > len(raw):
            break
        marker_size, position, points, channel = struct.unpack(
            "<IIIi", raw[offset: offset + 16]
        )
        text = raw[offset + 16: offset + marker_size]
        fields = parse_zero_terminated_names(text)
        markers.append(
            {
                "position": position,
                "points": points,
                "channel": channel,
                "type": fields[0] if len(fields) > 0 else "",
                "description": fields[1] if len(fields) > 1 else "",
            }
        )
        offset += marker_size
    return markers


def probe_rda(args):
    print("connecting BrainVision RDA {}:{} ...".format(args.host, args.port))
    with socket.create_connection((args.host, args.port), timeout=args.timeout) as sock:
        sock.settimeout(args.timeout)

        channel_count = None
        srate = None
        resolutions = None
        channel_names = None
        data_dtype = None

        received_data_packets = 0
        while received_data_packets < args.packets:
            header = recv_exact(sock, 24)
            msg_size, msg_type = parse_rda_header(header)
            payload = recv_exact(sock, msg_size - 24)

            if msg_type == 1:
                channel_count = struct.unpack("<I", payload[:4])[0]
                sampling_interval_us = struct.unpack("<d", payload[4:12])[0]
                srate = 1e6 / sampling_interval_us
                res_end = 12 + 8 * channel_count
                resolutions = np.asarray(
                    struct.unpack("<{}d".format(channel_count), payload[12:res_end])
                )
                channel_names = parse_zero_terminated_names(payload[res_end:])

                print("RDA start packet received.")
                print("  channels={}".format(channel_count))
                print("  sampling_interval_us={:.6g}".format(sampling_interval_us))
                print("  srate={:.3f} Hz".format(srate))
                print(
                    "  channel_names_preview={}".format(
                        channel_names[: min(10, len(channel_names))]
                    )
                )
                print(
                    "  resolution_preview={}".format(
                        resolutions[: min(5, len(resolutions))].tolist()
                    )
                )
                continue

            if msg_type in (2, 4):
                if channel_count is None:
                    print("data packet arrived before start packet; skip")
                    continue

                block, points, marker_count = struct.unpack("<III", payload[:12])
                if msg_type == 2:
                    data_dtype = np.int16
                    data_bytes = channel_count * points * 2
                else:
                    data_dtype = np.float32
                    data_bytes = channel_count * points * 4

                data_start = 12
                data_end = data_start + data_bytes
                eeg = np.frombuffer(payload[data_start:data_end], dtype=data_dtype)
                eeg = eeg.reshape(points, channel_count)
                if msg_type == 2 and resolutions is not None:
                    eeg = eeg * resolutions.reshape(1, -1)

                markers = parse_rda_markers(payload[data_end:], marker_count)
                received_data_packets += 1
                print(
                    "RDA data packet {}: block={}, shape={}, dtype={}, markers={}".format(
                        received_data_packets,
                        block,
                        eeg.shape,
                        data_dtype.__name__,
                        markers[:5],
                    )
                )
                print(
                    "  eeg_min={:.6g}, eeg_max={:.6g}".format(
                        float(np.nanmin(eeg)),
                        float(np.nanmax(eeg)),
                    )
                )
                continue

            if msg_type == 3:
                print("RDA stop packet received.")
                break

            print("RDA message type {} received, size={}.".format(msg_type, msg_size))


def make_parser():
    parser = argparse.ArgumentParser(description="MetaBCI online data receive probe.")
    parser.add_argument(
        "--device",
        choices=["neuroscan", "curry8", "neuracle", "ht", "raw", "rda"],
        default="rda",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=51244)
    parser.add_argument("--srate", type=float, default=1000)
    parser.add_argument("--num-chans", type=int, default=68)
    parser.add_argument("--packet-samples", type=int, default=100)
    parser.add_argument("--packets", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("--raw-bytes", type=int, default=4096)
    return parser


if __name__ == "__main__":
    options = make_parser().parse_args()
    if options.device == "raw":
        probe_raw_tcp(options)
    elif options.device == "rda":
        probe_rda(options)
    else:
        probe_known_device(options)

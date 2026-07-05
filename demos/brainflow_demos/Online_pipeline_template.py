# -*- coding: utf-8 -*-
"""
Generic online pipeline template for connecting an EEG device to MetaBCI.

Examples
--------
NeuroScan:
    python demos/brainflow_demos/Online_pipeline_template.py ^
        --device neuroscan --host 192.168.1.30 --port 4000 ^
        --srate 1000 --num-chans 68 --events 1,2 --window 0.14,0.68

Neuracle:
    python demos/brainflow_demos/Online_pipeline_template.py ^
        --device neuracle --host 127.0.0.1 --port 8712 ^
        --srate 1000 --num-chans 9 --events 1,2 --window 0,4

LSL:
    python demos/brainflow_demos/Online_pipeline_template.py ^
        --device lsl --srate 1000 --events 1,2 --window 0.14,0.68

Brain Products / BrainVision Recorder RDA:
    python demos/brainflow_demos/Online_pipeline_template.py ^
        --device rda --host 127.0.0.1 --port 51244 ^
        --events 1,2 --window 0.14,0.68
"""

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
from pylsl import StreamInfo, StreamOutlet


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from metabci.brainflow.amplifiers import (  # noqa: E402
    Curry8,
    BrainProductsRDA,
    HTOnlineSystem,
    LSLapps,
    Marker,
    Neuracle,
    NeuroScan,
)
from metabci.brainflow.workers import ProcessWorker  # noqa: E402


DEFAULT_WORKER_NAME = "feedback_worker"


def parse_int_list(value: str) -> List[int]:
    if not value:
        return []
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_float_pair(value: str) -> List[float]:
    items = [float(item.strip()) for item in value.split(",") if item.strip()]
    if len(items) != 2:
        raise argparse.ArgumentTypeError("expected two floats, for example 0.14,0.68")
    return items


class OnlineWorker(ProcessWorker):
    """Minimal online worker.

    Replace `predict()` with your trained model logic. The input `eeg` is shaped
    as (n_channels, n_samples).
    """

    def __init__(
        self,
        srate: float,
        pick_indices: Optional[Sequence[int]],
        feedback_source_id: Optional[str],
        wait_feedback_consumer: bool,
        mock_result: int,
        timeout: float,
        worker_name: str,
    ):
        self.srate = srate
        self.pick_indices = list(pick_indices) if pick_indices else None
        self.feedback_source_id = feedback_source_id
        self.wait_feedback_consumer = wait_feedback_consumer
        self.mock_result = mock_result
        self.outlet = None
        super().__init__(timeout=timeout, name=worker_name)

    def pre(self):
        if self.feedback_source_id:
            info = StreamInfo(
                name="meta_feedback",
                type="Markers",
                channel_count=1,
                nominal_srate=0,
                channel_format="int32",
                source_id=self.feedback_source_id,
            )
            self.outlet = StreamOutlet(info)
            print("Feedback LSL outlet is ready: {}".format(self.feedback_source_id))

            if self.wait_feedback_consumer:
                print("Waiting for stimulus program to connect feedback outlet...")
                while not self._exit.is_set():
                    if self.outlet.wait_for_consumers(1e-3):
                        break
                print("Feedback outlet connected.")

        print("Online worker is ready.")

    def consume(self, data):
        epoch = np.asarray(data, dtype=np.float64)
        if epoch.ndim != 2 or epoch.shape[1] < 2:
            print("Skip invalid epoch shape: {}".format(epoch.shape))
            return

        eeg = epoch[:, :-1].T
        triggers = epoch[:, -1]

        if self.pick_indices is not None:
            eeg = eeg[self.pick_indices]

        predict_label = int(self.predict(eeg=eeg, triggers=triggers))
        print(
            "epoch={}, eeg={}, trigger={}, predict={}".format(
                epoch.shape,
                eeg.shape,
                int(np.max(triggers)),
                predict_label,
            )
        )

        if self.outlet is not None and self.outlet.have_consumers():
            self.outlet.push_sample([predict_label])

    def predict(self, eeg: np.ndarray, triggers: np.ndarray) -> int:
        # TODO: Replace this with your trained model.
        return self.mock_result

    def post(self):
        print("Online worker stopped.")


def build_amplifier(args):
    if args.device == "neuroscan":
        return NeuroScan(
            device_address=(args.host, args.port),
            srate=args.srate,
            num_chans=args.num_chans,
        )
    if args.device == "curry8":
        return Curry8(
            device_address=(args.host, args.port),
            srate=args.srate,
            num_chans=args.num_chans,
        )
    if args.device == "neuracle":
        return Neuracle(
            device_address=(args.host, args.port),
            srate=args.srate,
            num_chans=args.num_chans,
        )
    if args.device == "ht":
        return HTOnlineSystem(
            device_address=(args.host, args.port),
            srate=args.srate,
            packet_samples=args.packet_samples,
            num_chans=args.num_chans,
        )
    if args.device == "lsl":
        return LSLapps()
    if args.device == "rda":
        return BrainProductsRDA(device_address=(args.host, args.port))
    raise ValueError("Unsupported device: {}".format(args.device))


def connect_and_prepare(amplifier, args):
    if args.device == "lsl":
        return

    print("Connecting to {}:{} ...".format(args.host, args.port))
    amplifier.connect_tcp()
    print("TCP connected.")

    if args.device in ("neuroscan", "curry8"):
        print("Starting acquisition...")
        amplifier.start_acq()


def start_stream(amplifier, args):
    if args.device == "ht":
        print("Starting HT acquisition and data loop...")
        amplifier.start_acq()
        return

    print("Starting data transport loop...")
    amplifier.start_trans()


def stop_stream(amplifier, args):
    if amplifier is None:
        return

    try:
        if args.device == "ht":
            amplifier.stop_acq()
        else:
            amplifier.stop_trans()
    except Exception as exc:
        print("Stop stream warning: {}".format(exc))

    try:
        if args.device in ("neuroscan", "curry8"):
            amplifier.stop_acq()
    except Exception as exc:
        print("Stop acquisition warning: {}".format(exc))

    try:
        amplifier.close_connection()
    except Exception as exc:
        print("Close connection warning: {}".format(exc))


def run(args):
    amplifier = None
    try:
        worker = OnlineWorker(
            srate=args.srate,
            pick_indices=args.pick_indices,
            feedback_source_id=None if args.no_feedback_lsl else args.feedback_source_id,
            wait_feedback_consumer=args.wait_feedback_consumer,
            mock_result=args.mock_result,
            timeout=args.worker_timeout,
            worker_name=args.worker_name,
        )
        marker = Marker(interval=args.window, srate=args.srate, events=args.events)

        amplifier = build_amplifier(args)
        connect_and_prepare(amplifier, args)

        amplifier.register_worker(args.worker_name, worker, marker)
        amplifier.up_worker(args.worker_name)
        time.sleep(args.warmup)

        start_stream(amplifier, args)

        if args.duration is None:
            input("Pipeline is running. Press Enter to stop.\n")
        else:
            print("Pipeline is running for {} seconds.".format(args.duration))
            time.sleep(args.duration)

    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        stop_stream(amplifier, args)
        print("Pipeline closed.")


def make_parser():
    parser = argparse.ArgumentParser(
        description="Generic MetaBCI online acquisition and decoding pipeline."
    )
    parser.add_argument(
        "--device",
        choices=["neuroscan", "curry8", "neuracle", "ht", "lsl", "rda"],
        default="neuroscan",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=4000)
    parser.add_argument("--srate", type=float, default=1000)
    parser.add_argument("--num-chans", type=int, default=68)
    parser.add_argument("--packet-samples", type=int, default=100)
    parser.add_argument("--events", type=parse_int_list, default=[1])
    parser.add_argument("--window", type=parse_float_pair, default=[0.0, 1.0])
    parser.add_argument("--pick-indices", type=parse_int_list, default=[])
    parser.add_argument("--worker-name", default=DEFAULT_WORKER_NAME)
    parser.add_argument("--worker-timeout", type=float, default=5e-2)
    parser.add_argument("--warmup", type=float, default=0.5)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--feedback-source-id", default="meta_online_worker")
    parser.add_argument("--no-feedback-lsl", action="store_true")
    parser.add_argument("--wait-feedback-consumer", action="store_true")
    parser.add_argument("--mock-result", type=int, default=1)
    return parser


if __name__ == "__main__":
    run(make_parser().parse_args())

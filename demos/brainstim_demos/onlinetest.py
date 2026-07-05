import queue
import threading
import time

import numpy as np
from pylsl import StreamInlet, resolve_byprop

try:
    from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
    from brainflow.data_filter import DataFilter, FilterTypes
except ImportError as exc:
    raise ImportError(
        "第三方 brainflow 还没有安装。请先运行：pip install brainflow，"
        "或重新安装当前项目的 brainflow 依赖。"
    ) from exc


# ==================== Device And Marker Config ====================


# 默认用 BrainFlow 合成板卡测试脚本流程；连接真实设备时改成对应 board id。
# 例如：BOARD_ID = BoardIds.SYNTHETIC_BOARD.value
BOARD_ID = BoardIds.SYNTHETIC_BOARD.value
SERIAL_PORT = ""
IP_ADDRESS = ""
IP_PORT = 0
MAC_ADDRESS = ""
OTHER_INFO = ""

LSL_MARKER_STREAM_NAME = "LSLMarkerStream"
MI_LABELS = {
    1: "forward",
    2: "backward",
    3: "left",
    4: "right",
}
BASELINE_MARKER = 100


# ==================== Online Processing Config ====================


BANDPASS_LOW = 8.0
BANDPASS_HIGH = 30.0
NOTCH_LOW = 48.0
NOTCH_HIGH = 52.0
FILTER_ORDER = 4

EPOCH_TIME = 4.0
WINDOW_TIME = 1.0
WINDOW_STEP = 1.0
POLL_INTERVAL = 0.05
BUFFER_TIME = 12.0


# ==================== Marker Bridge ====================


def marker_bridge(board, marker_queue, stop_event):
    """Receive offline.py LSL markers and insert them into BrainFlow data."""

    print("Waiting for LSL marker stream: {}".format(LSL_MARKER_STREAM_NAME))
    streams = resolve_byprop("name", LSL_MARKER_STREAM_NAME, timeout=10)
    if not streams:
        print("No LSL marker stream found. Data will still be read without markers.")
        return

    inlet = StreamInlet(streams[0])
    print("LSL marker stream connected.")
    while not stop_event.is_set():
        sample, _ = inlet.pull_sample(timeout=0.1)
        if not sample:
            continue
        marker = int(sample[0])
        marker_queue.put(marker)
        board.insert_marker(marker)


# ==================== Online Window Processor ====================


class OnlineMIProcessor:
    def __init__(self, board_id):
        self.board_id = board_id
        self.srate = BoardShim.get_sampling_rate(board_id)
        self.eeg_channels = BoardShim.get_eeg_channels(board_id)
        self.marker_channel = BoardShim.get_marker_channel(board_id)
        self.epoch_samples = int(round(EPOCH_TIME * self.srate))
        self.window_samples = int(round(WINDOW_TIME * self.srate))
        self.step_samples = int(round(WINDOW_STEP * self.srate))
        self.max_buffer_samples = int(round(BUFFER_TIME * self.srate))

        self.history = np.empty((0, 0))
        self.history_start = 0
        self.total_samples = 0
        self.active_epochs = []

    def append(self, data):
        if data.size == 0:
            return

        chunk_start = self.total_samples
        self.total_samples += data.shape[1]
        self._register_markers(data, chunk_start)
        self._append_history(data)
        self._process_epochs()

    def _register_markers(self, data, chunk_start):
        markers = data[self.marker_channel].astype(int)
        marker_points = np.where(markers != 0)[0]
        for local_sample in marker_points:
            label = int(markers[local_sample])
            if label not in MI_LABELS:
                if label == BASELINE_MARKER:
                    print("Baseline marker received at sample {}".format(chunk_start + local_sample))
                continue

            self.active_epochs.append(
                {
                    "label": label,
                    "start": chunk_start + local_sample,
                    "next_window": 0,
                }
            )
            print(
                "MI marker {} ({}) received at sample {}".format(
                    label,
                    MI_LABELS[label],
                    chunk_start + local_sample,
                )
            )

    def _append_history(self, data):
        if self.history.size == 0:
            self.history = data
        else:
            self.history = np.concatenate([self.history, data], axis=1)

        overflow = self.history.shape[1] - self.max_buffer_samples
        if overflow > 0:
            self.history = self.history[:, overflow:]
            self.history_start += overflow

    def _process_epochs(self):
        still_active = []
        for epoch in self.active_epochs:
            epoch_start = epoch["start"]
            available = self.total_samples - epoch_start
            if epoch_start < self.history_start:
                print("Drop expired epoch label {}".format(epoch["label"]))
                continue

            while (
                epoch["next_window"] + self.window_samples <= available
                and epoch["next_window"] + self.window_samples <= self.epoch_samples
            ):
                start = epoch_start + epoch["next_window"] - self.history_start
                stop = start + self.window_samples
                window = self.history[self.eeg_channels, start:stop].copy()
                window = self._filter_window(window)
                self.consume_window(window, epoch["label"], epoch["next_window"])
                epoch["next_window"] += self.step_samples

            if available < self.epoch_samples:
                still_active.append(epoch)
            else:
                print("Epoch label {} finished.".format(epoch["label"]))

        self.active_epochs = still_active

    def _filter_window(self, window):
        for ch_i in range(window.shape[0]):
            DataFilter.perform_bandpass(
                window[ch_i],
                self.srate,
                BANDPASS_LOW,
                BANDPASS_HIGH,
                FILTER_ORDER,
                FilterTypes.BUTTERWORTH_ZERO_PHASE.value,
                0,
            )
            DataFilter.perform_bandstop(
                window[ch_i],
                self.srate,
                NOTCH_LOW,
                NOTCH_HIGH,
                FILTER_ORDER,
                FilterTypes.BUTTERWORTH_ZERO_PHASE.value,
                0,
            )
        return window

    def consume_window(self, window, label, window_offset):
        """Replace this with CSP/FBCSP/model inference."""

        start_sec = window_offset / self.srate
        stop_sec = start_sec + WINDOW_TIME
        band_power = np.mean(window * window, axis=1)
        print(
            "label={} {:>8s} window={:.1f}-{:.1f}s shape={} mean_power={:.3f}".format(
                label,
                MI_LABELS[label],
                start_sec,
                stop_sec,
                window.shape,
                float(np.mean(band_power)),
            )
        )


# ==================== Main ====================


if __name__ == "__main__":
    BoardShim.enable_dev_board_logger()

    params = BrainFlowInputParams()
    params.serial_port = SERIAL_PORT
    params.ip_address = IP_ADDRESS
    params.ip_port = IP_PORT
    params.mac_address = MAC_ADDRESS
    params.other_info = OTHER_INFO

    board = BoardShim(BOARD_ID, params)
    processor = OnlineMIProcessor(BOARD_ID)
    marker_queue = queue.Queue()
    stop_event = threading.Event()
    marker_thread = threading.Thread(
        target=marker_bridge,
        args=(board, marker_queue, stop_event),
        daemon=True,
    )

    try:
        board.prepare_session()
        board.start_stream(45000)
        marker_thread.start()
        print("BrainFlow stream started.")
        print("Run offline.py and choose offline MI. Press Ctrl+C to stop.")

        while True:
            data = board.get_board_data()
            processor.append(data)
            while not marker_queue.empty():
                marker_queue.get_nowait()
            time.sleep(POLL_INTERVAL)

    except KeyboardInterrupt:
        print("Stopping online test...")
    finally:
        stop_event.set()
        if board.is_prepared():
            board.stop_stream()
            board.release_session()
        print("bye")

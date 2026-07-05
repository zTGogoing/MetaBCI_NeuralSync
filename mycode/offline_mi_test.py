# -*- coding: utf-8 -*-
from __future__ import annotations

"""
offline_mi_vhdr_19ch_fixed_split_save_weights.py

功能：
1) fixed-split 模式：
   你可以手动指定多个 session 作为训练集，多个 session 作为测试集。
   例如：train_sessions = 0,1；test_sessions = 2,3。

2) cross-session 模式：
   多个 .vhdr 文件中，每次留出 1 个 session 做测试，其余 session 做训练。

3) train 模式：
   所有 .vhdr session 全部用于训练最终模型，并保存模型权重和元信息。

重要修改：
- 不再 joblib.dump 整个 skorch / PyTorch 模型对象。
- MetaNet 保存为：
    1) final epoch 权重：*_final_epoch_params.pt
    2) best valid_loss epoch 权重：*_best_valid_loss_params.pt
    3) 元信息：*_meta.joblib
- 这样可以避免：
    _pickle.PicklingError: Can't pickle <class 'metaNet.MetaNet'>

当前设置：
- 输入文件：BrainVision .vhdr
- 通道：19 个运动区相关通道
- 滤波：50 Hz notch + 4–40 Hz bandpass
- 重采样：250 Hz
- Epoch：marker 后 0–4 s
- 窗口：1 s，步长 1 s
"""

import argparse
import copy
import re
import sys
import warnings
from pathlib import Path

import joblib
import mne
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from skorch.callbacks import Callback

# ==================== 本地路径设置 ====================
# 当前脚本所在文件夹，也就是 mycode 文件夹
THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parent

# 把 mycode 文件夹加入 Python 搜索路径
# 这样可以直接导入同文件夹下的 metaNet.py、base.py 等文件
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 你的 metaNet.py 和本脚本放在同一文件夹时，用这个导入
from metaNet import MetaNet  # noqa: E402
from metabci.brainda.datasets import SelfMI  # noqa: E402

warnings.filterwarnings("ignore")


def get_self_mi_subject_vhdr_files(subject=1):
    """Return default .vhdr files from the repository SelfMI dataset."""

    dataset = SelfMI(
        data_dir=PROJECT_ROOT / "metabci" / "brainda" / "datasets" / "Self_Dataset",
        preload=False,
    )
    return [Path(run_files[0]).resolve() for run_files in dataset.data_path(subject) if run_files]


# ==================== User Config ====================
# 三个模式：
#   "fixed-split"   ：手动指定多个训练 session 和多个测试 session
#   "cross-session" ：留一个 session 测试，其余 session 训练
#   "train"         ：所有 session 全部训练，并保存最终模型
CONFIG_MODE = "fixed-split"

# 模型：
#   "metanet"：你的深度学习模型
#   "svm"    ：简单 SVM 备选模型
CONFIG_MODEL = "metanet"

# ==================== 1. 配置多个 .vhdr session 文件 ====================
# 每一个 .vhdr 文件会被当作一个 session。
# session_id 从 0 开始：
#   第 1 个文件 = session 0
#   第 2 个文件 = session 1
#   第 3 个文件 = session 2
#   第 4 个文件 = session 3
DEFAULT_VHDR_FILES = [
    str(path) for path in get_self_mi_subject_vhdr_files(subject=1)
]

# ==================== 1.1 手动指定训练 / 测试 session ====================
# 这里使用 0-based session_id。
# 例如你有 4 个 session，并且想用前两个训练、后两个测试：
#   DEFAULT_TRAIN_SESSIONS = [0, 1]
#   DEFAULT_TEST_SESSIONS  = [2, 3]
#
# 注意：如果你当前只有 3 个 .vhdr 文件，默认先用 session 0,1 训练，session 2 测试。
DEFAULT_TRAIN_SESSIONS = [0,1]
DEFAULT_TEST_SESSIONS = [2]

# ==================== 2. 配置你要使用的 19 个通道 ====================
# 注意：
# 1. 这里是按照“通道名称”选择，不是默认读取前 19 个通道。
# 2. 最终模型输入的通道顺序就是下面这个顺序。
# 3. 代码会自动把 Cz 转成 CZ，所以写 Cz 或 CZ 都可以。
DEFAULT_CHANNELS = [
    "FC5", "FC3", "FC1", "FC2", "FC4", "FC6",
    "C5", "C3", "C1", "CZ", "C2", "C4", "C6",
    "CP5", "CP3", "CP1", "CP2", "CP4", "CP6",
]

# ==================== 3. Marker 和类别映射 ====================
# BrainVision marker:
#   S 1 -> class 0
#   S 2 -> class 1
#   S 3 -> class 2
#   S 4 -> class 3
DEFAULT_MARKER_LABELS = [1, 2, 3, 4]
DEFAULT_CLASS_LABELS = [0, 1, 2, 3]

# ==================== 4. 预处理参数 ====================
DEFAULT_TARGET_SRATE = 250.0
DEFAULT_NOTCH_HZ = 50.0
DEFAULT_BANDPASS_LOW = 4.0
DEFAULT_BANDPASS_HIGH = 40.0

# ==================== 5. Epoch 和窗口参数 ====================
DEFAULT_EPOCH_START_SEC = 0.0
DEFAULT_EPOCH_SEC = 4.0
DEFAULT_WINDOW_SEC = 1.0
DEFAULT_STEP_SEC = 1.0

# ==================== 6. 训练参数 ====================
# None 表示使用 MetaNet / Skorch 包装器里原本的默认参数
DEFAULT_MAX_EPOCHS = None
DEFAULT_LR = None
DEFAULT_BATCH_SIZE = None
DEFAULT_SEED = 38

# ==================== 7. 模型保存路径 ====================
FINAL_MODEL_DIR = THIS_DIR / "data" / "models" / "mi_final"
FINAL_MODEL_PATH = FINAL_MODEL_DIR / "mi_metanet_19ch_vhdr_fixed_split.joblib"


# ==================== Skorch最佳模型回调 ====================
class BestValidLossState(Callback):
    """
    在 skorch 训练过程中保存 valid_loss 最低时的模型权重。

    为什么需要这个？
    - 训练结束后，model.module_ 是 final epoch 的权重。
    - 如果想保存“中间最佳 epoch”的权重，必须在训练过程中抓住它。
    - 这个 callback 会在每个 epoch 结束时检查 valid_loss。
    - 如果 valid_loss 更低，就深拷贝当前 module_.state_dict()。

    重要：
    - 必须继承 skorch.callbacks.Callback。
    - 否则 skorch 会调用 on_train_begin/on_epoch_end 等生命周期函数时失败。
    """

    def __init__(self, monitor="valid_loss", lower_is_better=True):
        # 监控的指标名。你的 MetaNet/skorch 默认一般会有 valid_loss。
        self.monitor = monitor

        # 对 loss 来说，越小越好；如果以后监控 accuracy，可以改成 False。
        self.lower_is_better = bool(lower_is_better)

        # 下面三个变量会在 initialize() 里重新清空。
        self.best_score_ = None
        self.best_epoch_ = None
        self.best_state_dict_ = None

    def initialize(self):
        """每次 fit 开始前，skorch 会调用这个函数。"""
        self.best_score_ = None
        self.best_epoch_ = None
        self.best_state_dict_ = None
        return self

    def _is_better(self, current):
        """判断当前分数是否优于历史最佳分数。"""
        if self.best_score_ is None:
            return True

        if self.lower_is_better:
            return current < self.best_score_

        return current > self.best_score_

    def on_epoch_end(self, net, **kwargs):
        """
        每个 epoch 结束后由 skorch 自动调用。
        如果当前 valid_loss 更低，就复制当前网络权重。
        """
        try:
            current = net.history[-1, self.monitor]
        except Exception:
            # 如果没有 valid_loss，例如 train_split=None，则这里不会保存最佳状态。
            return

        if current is None:
            return

        try:
            current = float(current)
        except Exception:
            return

        if not np.isfinite(current):
            return

        if self._is_better(current):
            self.best_score_ = current
            self.best_epoch_ = len(net.history)
            self.best_state_dict_ = copy.deepcopy(net.module_.state_dict())


def add_best_valid_loss_callback(model):
    """
    给 skorch 模型追加 BestValidLossState 回调。

    返回：
        callback 对象。

    注意：
    - 只对 MetaNet / skorch 模型有意义。
    - SVM 不使用这个 callback。
    """

    callback_name = "best_valid_loss_state"
    callback = BestValidLossState(monitor="valid_loss", lower_is_better=True)

    old_callbacks = list(getattr(model, "callbacks", []) or [])

    # 避免重复添加同名 callback。
    new_callbacks = []
    for item in old_callbacks:
        if isinstance(item, (tuple, list)) and len(item) >= 1 and item[0] == callback_name:
            continue
        new_callbacks.append(item)

    new_callbacks.append((callback_name, callback))
    model.set_params(callbacks=new_callbacks)
    return callback


def get_best_valid_loss_callback(model):
    """训练结束后，从 skorch 的 callbacks_ 里取出 BestValidLossState。"""

    for item in getattr(model, "callbacks_", []) or []:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            continue
        name, callback = item
        if name == "best_valid_loss_state":
            return callback

    # 某些 skorch 版本可能保存在 callbacks，而不是 callbacks_。
    for item in getattr(model, "callbacks", []) or []:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            continue
        name, callback = item
        if name == "best_valid_loss_state":
            return callback

    return None


# ==================== 基础工具函数 ====================
def parse_int_list(value):
    """把 '1,2,3' 或 [1,2,3] 转成 int list。"""

    if value is None:
        return []

    if isinstance(value, (list, tuple, np.ndarray)):
        return [int(item) for item in value]

    return [int(item.strip()) for item in str(value).split(",") if item.strip()]


def parse_text_list(value):
    """把 'C3,CZ,C4' 或 ['C3','CZ','C4'] 转成 str list。"""

    if value is None:
        return []

    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]

    return [item.strip() for item in str(value).split(",") if item.strip()]


def channel_key(name):
    """把通道名统一成大写，避免 Cz/CZ/cz 不一致。"""

    return str(name).strip().upper()


def marker_label(name):
    """
    从 BrainVision annotation 名称中提取 marker 数字。

    例子：
        'Stimulus/S  1' -> 1
        'S 2'          -> 2
    """

    match = re.search(r"S\s*(\d+)", str(name), flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def set_random_seeds(seed=38):
    """固定随机种子，让训练结果尽量稳定。"""

    import random

    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def validate_session_selection(train_sessions, test_sessions, available_sessions):
    """检查手动指定的训练/测试 session 是否合法。"""

    train_sessions = [int(item) for item in train_sessions]
    test_sessions = [int(item) for item in test_sessions]
    available_sessions = [int(item) for item in available_sessions]

    if not train_sessions:
        raise ValueError("train_sessions is empty. Please specify at least one training session.")

    if not test_sessions:
        raise ValueError("test_sessions is empty. Please specify at least one test session.")

    invalid_train = [item for item in train_sessions if item not in available_sessions]
    invalid_test = [item for item in test_sessions if item not in available_sessions]

    if invalid_train:
        raise ValueError(
            "Invalid train session ids: {}. Available session ids: {}".format(
                invalid_train,
                available_sessions,
            )
        )

    if invalid_test:
        raise ValueError(
            "Invalid test session ids: {}. Available session ids: {}".format(
                invalid_test,
                available_sessions,
            )
        )

    overlap = sorted(set(train_sessions).intersection(set(test_sessions)))
    if overlap:
        raise ValueError(
            "Train sessions and test sessions overlap: {}. "
            "A session cannot be both train and test.".format(overlap)
        )

    return train_sessions, test_sessions


# ==================== 通道选择与数据读取 ====================
def upper_ch_names(raw):
    """把 raw 里的所有通道名统一成大写。"""

    raw.rename_channels({name: channel_key(name) for name in raw.ch_names}, verbose=False)
    return raw


def resolve_channels(raw, channels):
    """
    按通道名称查找通道，并按照 channels 给定的顺序返回 picks。

    重点：
    这里不是选择前 N 个通道，而是按照名字找：
        FC5, FC3, FC1, ...
    """

    wanted = [channel_key(name) for name in channels]
    available = {channel_key(name): name for name in raw.ch_names}

    missing = [name for name in wanted if name not in available]
    if missing:
        raise RuntimeError(
            "Missing channels: {}. Available channels are: {}".format(
                missing,
                raw.ch_names,
            )
        )

    picks = mne.pick_channels(raw.ch_names, wanted, ordered=True)
    return picks


def resolve_vhdr_files(vhdr_files_text):
    """解析命令行或配置里的 .vhdr 文件路径。"""

    files = [Path(path).resolve() for path in parse_text_list(vhdr_files_text)]

    if not files:
        raise FileNotFoundError("No .vhdr files were provided.")

    missing = [str(path) for path in files if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing .vhdr files: {}".format(missing))

    return files


def load_brainvision_epochs(
    vhdr_files,
    channels,
    class_labels,
    marker_labels,
    epoch_start_sec=0.0,
    epoch_sec=4.0,
    target_srate=250.0,
    notch_hz=50.0,
    bandpass_low=4.0,
    bandpass_high=40.0,
):
    """
    读取多个 BrainVision .vhdr 文件，并提取 epoch。

    每个 session 的处理流程：
    1. 读取 .vhdr
    2. 通道名统一大写
    3. 按 DEFAULT_CHANNELS 选择 19 个通道
    4. 50 Hz notch 滤波
    5. 4–40 Hz bandpass 滤波
    6. 重采样到 250 Hz
    7. 根据 marker 提取 epoch
    8. 单位从 V 转成 μV
    """

    class_labels = parse_int_list(class_labels)
    marker_labels = parse_int_list(marker_labels)

    if len(marker_labels) != len(class_labels):
        raise ValueError("marker_labels and class_labels must have the same length")

    if class_labels != list(range(len(class_labels))):
        raise ValueError("class_labels must be zero-based class ids, e.g. 0,1,2,3")

    marker_to_class = {
        int(marker): int(class_id)
        for marker, class_id in zip(marker_labels, class_labels)
    }

    Xs = []
    ys = []
    session_ids = []
    rows = []
    selected_channel_names = None

    for session_id, vhdr_file in enumerate(vhdr_files):
        vhdr_file = Path(vhdr_file)

        print("")
        print("=" * 80)
        print("Loading session {}: {}".format(session_id, vhdr_file))
        print("=" * 80)

        # 1. 读取原始 BrainVision 数据
        raw = mne.io.read_raw_brainvision(vhdr_file, preload=True, verbose=False)

        # 2. 通道名统一大写
        raw = upper_ch_names(raw)

        # 3. 按名字选择指定的 19 个通道
        picks = resolve_channels(raw, channels)
        raw.pick(picks, verbose=False)
        selected_channel_names = list(raw.ch_names)

        print("Selected channels: {} channels".format(len(selected_channel_names)))
        print("Channel order:", selected_channel_names)
        print("Original/working sfreq: {} Hz".format(float(raw.info["sfreq"])))

        # 4. 50 Hz notch 滤波
        if notch_hz is not None and float(notch_hz) > 0:
            if float(raw.info["sfreq"]) > 2 * float(notch_hz):
                print("Notch filter: {} Hz".format(float(notch_hz)))
                raw.notch_filter(freqs=float(notch_hz), phase="zero-double", verbose=False)
            else:
                print("Notch filter skipped: sfreq <= 2 * notch_hz")

        # 5. 4–40 Hz bandpass 滤波
        low = None if bandpass_low is None or float(bandpass_low) <= 0 else float(bandpass_low)
        high = None if bandpass_high is None or float(bandpass_high) <= 0 else float(bandpass_high)

        if low is not None or high is not None:
            print("Bandpass filter: {} - {} Hz".format(low, high))
            raw.filter(l_freq=low, h_freq=high, phase="zero-double", verbose=False)
        else:
            print("Bandpass filter disabled.")

        # 6. 重采样到目标采样率
        if abs(float(raw.info["sfreq"]) - float(target_srate)) > 1e-6:
            print("Resample: {} Hz -> {} Hz".format(float(raw.info["sfreq"]), float(target_srate)))
            raw.resample(float(target_srate), npad="auto", verbose=False)
        else:
            print("Resample skipped: already {} Hz".format(float(raw.info["sfreq"])))

        # 7. 从 annotation 中读取事件
        events, event_id_map = mne.events_from_annotations(raw, verbose=False)

        event_id = {
            name: code
            for name, code in event_id_map.items()
            if marker_label(name) in marker_to_class
        }

        if not event_id:
            print(
                "Warning: no requested markers {} found in {}; available={}".format(
                    marker_labels,
                    vhdr_file,
                    sorted(event_id_map.keys()),
                )
            )
            continue

        print("Used event ids:", event_id)

        # 8. 提取 epoch
        tmin = float(epoch_start_sec)
        tmax = tmin + float(epoch_sec) - 1.0 / float(raw.info["sfreq"])

        epochs = mne.Epochs(
            raw,
            events,
            event_id=event_id,
            tmin=tmin,
            tmax=tmax,
            baseline=None,
            preload=True,
            verbose=False,
        )

        code_to_marker = {
            code: marker_label(name)
            for name, code in event_id.items()
        }

        # MNE 返回单位是 V，乘 1e6 变成 μV
        X = epochs.get_data().astype(np.float64) * 1e6

        y = np.asarray(
            [
                marker_to_class[code_to_marker[int(code)]]
                for code in epochs.events[:, 2]
            ],
            dtype=np.int64,
        )

        for sample, _, code in epochs.events:
            marker = code_to_marker[int(code)]
            rows.append(
                {
                    "file": str(vhdr_file),
                    "session_id": int(session_id),
                    "sample": int(sample),
                    "marker": int(marker),
                    "label": int(marker_to_class[marker]),
                }
            )

        print("Loaded epochs from this session: X={} y={}".format(X.shape, y.shape))
        print(
            "Class counts in this session:",
            {
                int(class_id): int(np.sum(y == class_id))
                for class_id in class_labels
            },
        )

        Xs.append(X)
        ys.append(y)
        session_ids.append(np.full(len(y), fill_value=session_id, dtype=np.int64))

    if not Xs:
        raise RuntimeError("No epochs loaded from requested BrainVision files.")

    return (
        np.concatenate(Xs, axis=0),
        np.concatenate(ys, axis=0),
        np.concatenate(session_ids, axis=0),
        selected_channel_names,
        rows,
    )


# ==================== Epoch 切窗口 ====================
def make_windows(X, y, srate, window_sec=1.0, step_sec=1.0, trial_indices=None):
    """
    把每个 trial/epoch 切成短窗口。

    默认：
        epoch_sec = 4 s
        window_sec = 1 s
        step_sec = 1 s

    所以 1 个 trial 会变成 4 个窗口：
        0-1 s
        1-2 s
        2-3 s
        3-4 s
    """

    window_samples = int(round(float(srate) * float(window_sec)))
    step_samples = int(round(float(srate) * float(step_sec)))

    if window_samples <= 0 or step_samples <= 0:
        raise ValueError("window_sec and step_sec must be positive")

    X_windows = []
    y_windows = []
    window_trial_ids = []

    if trial_indices is None:
        trial_indices = np.arange(len(X), dtype=np.int64)

    for local_i, trial_id in enumerate(trial_indices):
        n_samples = X[local_i].shape[-1]
        n_windows = (n_samples - window_samples) // step_samples + 1

        if n_windows <= 0:
            raise ValueError("Window length is larger than trial length")

        for win_i in range(n_windows):
            start = win_i * step_samples
            stop = start + window_samples

            X_windows.append(X[local_i, :, start:stop])
            y_windows.append(y[local_i])
            window_trial_ids.append(trial_id)

    return (
        np.asarray(X_windows, dtype=np.float64),
        np.asarray(y_windows, dtype=np.int64),
        np.asarray(window_trial_ids, dtype=np.int64),
    )


# ==================== SVM 备选基线模型 ====================
class SVMWindowClassifier:
    """简单 band-power + SVM 备选模型。"""

    def __init__(self, srate=250.0, kernel="rbf", c=1.0):
        self.srate = float(srate)
        self.bands = ((4, 8), (8, 12), (13, 30), (30, 40))
        self.pipeline = make_pipeline(
            StandardScaler(),
            SVC(kernel=kernel, C=float(c), class_weight="balanced"),
        )

    def _features(self, X):
        X = np.asarray(X, dtype=np.float64)

        n_samples = X.shape[-1]
        freq_axis = np.fft.rfftfreq(n_samples, d=1.0 / self.srate)
        power = np.abs(np.fft.rfft(X, axis=-1)) ** 2

        features = []

        for low, high in self.bands:
            mask = (freq_axis >= low) & (freq_axis <= high)
            if np.any(mask):
                features.append(np.log1p(np.mean(power[..., mask], axis=-1)))

        features.append(np.log(np.var(X, axis=-1) + 1e-8))

        return np.concatenate(features, axis=1)

    def fit(self, X, y):
        self.pipeline.fit(self._features(X), np.asarray(y, dtype=np.int64))
        return self

    def predict(self, X):
        return self.pipeline.predict(self._features(X))


# ==================== 构建模型 ====================
def build_model(
    model_name,
    n_channels,
    n_samples,
    n_classes,
    srate,
    max_epochs=None,
    lr=None,
    batch_size=None,
):
    """构建 MetaNet 或 SVM 模型。"""

    model_name = str(model_name).strip().lower()

    if model_name == "metanet":
        model = MetaNet(n_channels, n_samples, n_classes)

    elif model_name == "svm":
        return SVMWindowClassifier(srate=srate)

    else:
        raise ValueError("Unknown model '{}'. Use metanet or svm.".format(model_name))

    model_params = {}

    if max_epochs is not None:
        max_epochs = int(max_epochs)
        if max_epochs <= 0:
            raise ValueError("--max-epochs must be a positive integer.")
        model_params["max_epochs"] = max_epochs

    if lr is not None:
        lr = float(lr)
        if lr <= 0:
            raise ValueError("--lr must be a positive number.")
        model_params["lr"] = lr

    if batch_size is not None:
        batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError("--batch-size must be a positive integer.")
        model_params["batch_size"] = batch_size

    if model_params:
        model.set_params(**model_params)

    if max_epochs is not None:
        sync_lr_scheduler_t_max(model, max_epochs)

    return model


def sync_lr_scheduler_t_max(model, max_epochs):
    """如果 MetaNet/Skorch 使用 CosineAnnealingLR，则同步 T_max。"""

    t_max = max(1, int(max_epochs) - 1)

    for callback_item in getattr(model, "callbacks", []) or []:
        if not isinstance(callback_item, (tuple, list)) or len(callback_item) != 2:
            continue

        callback_name, callback = callback_item

        if callback_name != "lr_scheduler":
            continue

        if hasattr(callback, "kwargs") and isinstance(callback.kwargs, dict):
            callback.kwargs["T_max"] = t_max

        if hasattr(callback, "T_max"):
            callback.T_max = t_max





def majority_vote_by_trial(y_true, y_pred, trial_ids, n_classes):
    """
    把窗口级预测转成 trial 级预测。

    一个 trial 有多个 1s 窗口。
    trial 预测 = 多个窗口预测的多数投票结果。
    """

    trial_true = []
    trial_pred = []

    for trial_id in np.unique(trial_ids):
        mask = trial_ids == trial_id

        true_class = int(y_true[mask][0])
        pred_class = int(np.bincount(y_pred[mask], minlength=n_classes).argmax())

        trial_true.append(true_class)
        trial_pred.append(pred_class)

    return np.asarray(trial_true, dtype=np.int64), np.asarray(trial_pred, dtype=np.int64)


def compute_metrics(y_true, y_pred, trial_ids, n_classes):
    """同时计算 window-level 和 trial-level 准确率。"""

    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    window_acc = float(np.mean(y_pred == y_true))

    trial_true, trial_pred = majority_vote_by_trial(
        y_true,
        y_pred,
        trial_ids,
        n_classes=n_classes,
    )

    trial_acc = float(np.mean(trial_pred == trial_true))

    return {
        "window_true": y_true,
        "window_pred": y_pred,
        "trial_true": trial_true,
        "trial_pred": trial_pred,
        "window_acc": window_acc,
        "trial_acc": trial_acc,
    }


def summarize_results(name, results, class_labels):
    """汇总 cross-session 结果。"""

    window_true = np.concatenate([result["window_true"] for result in results])
    window_pred = np.concatenate([result["window_pred"] for result in results])

    trial_true = np.concatenate([result["trial_true"] for result in results])
    trial_pred = np.concatenate([result["trial_pred"] for result in results])

    window_accs = [result["window_acc"] for result in results]
    trial_accs = [result["trial_acc"] for result in results]

    print("")
    print("=" * 80)
    print("{} summary".format(name))
    print("=" * 80)
    print("window_acc mean={:.4f} std={:.4f}".format(float(np.mean(window_accs)), float(np.std(window_accs))))
    print("trial_acc  mean={:.4f} std={:.4f}".format(float(np.mean(trial_accs)), float(np.std(trial_accs))))

    
# ==================== 安全保存模型 ====================
def get_model_artifact_paths(model_path, model_name):
    """
    根据 args.model_path 生成实际保存路径。

    如果 args.model_path 是：
        mi_metanet_19ch_vhdr_fixed_split.joblib

    MetaNet 会保存成：
        mi_metanet_19ch_vhdr_fixed_split_final_epoch_params.pt
        mi_metanet_19ch_vhdr_fixed_split_best_valid_loss_params.pt
        mi_metanet_19ch_vhdr_fixed_split_meta.joblib
    """

    base_path = Path(model_path)
    base_path.parent.mkdir(parents=True, exist_ok=True)

    if str(model_name).lower() == "metanet":
        final_params_path = base_path.with_name(base_path.stem + "_final_epoch_params.pt")
        best_params_path = base_path.with_name(base_path.stem + "_best_valid_loss_params.pt")
        meta_path = base_path.with_name(base_path.stem + "_meta.joblib")
    else:
        final_params_path = base_path.with_name(base_path.stem + "_final_model.joblib")
        best_params_path = None
        meta_path = base_path.with_name(base_path.stem + "_meta.joblib")

    return final_params_path, best_params_path, meta_path


def save_model_artifacts(
    model,
    model_name,
    model_path,
    selected_channels,
    class_labels,
    marker_labels,
    args,
    vhdr_files,
    session_ids,
    train_sessions=None,
    test_sessions=None,
    train_metrics_final=None,
    test_metrics_final=None,
    train_metrics_best=None,
    test_metrics_best=None,
):
    """
    安全保存模型。

    关键：
    - MetaNet 不保存完整 model 对象。
    - 只保存 state_dict 权重 + 普通元信息字典。
    - 这样不会触发 joblib/pickle 对 metaNet.MetaNet 类的序列化错误。
    """

    model_name = str(model_name).lower()
    final_params_path, best_params_path, meta_path = get_model_artifact_paths(model_path, model_name)

    marker_to_class = {
        int(marker): int(class_id)
        for marker, class_id in zip(marker_labels, class_labels)
    }

    class_to_marker = {
        int(class_id): int(marker)
        for marker, class_id in zip(marker_labels, class_labels)
    }

    best_callback = None
    best_epoch = None
    best_valid_loss = None
    best_saved = False

    if model_name == "metanet":
        # 1. 保存 final epoch 权重。
        model.save_params(f_params=str(final_params_path))

        # 2. 保存 best valid_loss epoch 权重。
        best_callback = get_best_valid_loss_callback(model)
        if best_callback is not None and best_callback.best_state_dict_ is not None:
            import torch

            torch.save(best_callback.best_state_dict_, str(best_params_path))
            best_epoch = best_callback.best_epoch_
            best_valid_loss = best_callback.best_score_
            best_saved = True
        else:
            # 如果没有 valid_loss，例如 train_split 被关掉，则用 final epoch 代替 best。
            print(
                "Warning: best valid_loss state was not found. "
                "The best-epoch params will be copied from final epoch params."
            )
            model.save_params(f_params=str(best_params_path))
            best_saved = False

    elif model_name == "svm":
        # SVM 是 sklearn 模型，可以直接 joblib 保存。
        joblib.dump(model, final_params_path)

    else:
        raise ValueError("Unsupported model_name: {}".format(model_name))

    model_meta = {
        # 文件路径
        "final_params_path": str(final_params_path),
        "best_params_path": None if best_params_path is None else str(best_params_path),
        "meta_path": str(meta_path),

        # best epoch 信息
        "best_saved_from_valid_loss": bool(best_saved),
        "best_epoch": None if best_epoch is None else int(best_epoch),
        "best_valid_loss": None if best_valid_loss is None else float(best_valid_loss),

        # 模型结构信息
        "model_name": model_name,
        "n_channels": int(len(selected_channels)),
        "n_samples": int(round(float(args.target_srate) * float(args.window_sec))),
        "n_classes": int(len(class_labels)),

        # 通道和预处理信息：实时系统必须和这些保持一致
        "channels": list(selected_channels),
        "target_srate": float(args.target_srate),
        "notch_hz": None if args.notch_hz is None else float(args.notch_hz),
        "bandpass_low": None if args.bandpass_low is None else float(args.bandpass_low),
        "bandpass_high": None if args.bandpass_high is None else float(args.bandpass_high),

        # Epoch/window 信息
        "epoch_start_sec": float(args.epoch_start_sec),
        "epoch_sec": float(args.epoch_sec),
        "window_sec": float(args.window_sec),
        "step_sec": float(args.step_sec),

        # 标签映射信息
        "class_labels": [int(item) for item in class_labels],
        "marker_labels": [int(item) for item in marker_labels],
        "marker_to_class": marker_to_class,
        "class_to_marker": class_to_marker,

        # 数据来源
        "vhdr_files": [str(path) for path in vhdr_files],
        "train_sessions": None if train_sessions is None else [int(item) for item in train_sessions],
        "test_sessions": None if test_sessions is None else [int(item) for item in test_sessions],
        "train_vhdr_files": None if train_sessions is None else [str(vhdr_files[int(item)]) for item in train_sessions],
        "test_vhdr_files": None if test_sessions is None else [str(vhdr_files[int(item)]) for item in test_sessions],
        "session_counts": {
            str(int(session)): int(np.sum(session_ids == session))
            for session in np.unique(session_ids)
        },

        # 训练/测试表现
        "train_metrics_final": train_metrics_final,
        "test_metrics_final": test_metrics_final,
        "train_metrics_best": train_metrics_best,
        "test_metrics_best": test_metrics_best,
    }

    # 这里只保存普通字典，不保存完整 model 对象。
    joblib.dump(model_meta, meta_path)

    # print("")
    # print("=" * 80)
    # print("Saved model artifacts successfully:")
    # print("=" * 80)


def predict_with_best_state(model, X):
    """
    使用 best valid_loss epoch 权重进行预测。

    操作逻辑：
    1. 暂存 final epoch 权重。
    2. 把模型临时切换到 best epoch 权重。
    3. predict。
    4. 再切回 final epoch 权重。
    """

    best_callback = get_best_valid_loss_callback(model)
    if best_callback is None or best_callback.best_state_dict_ is None:
        return None

    final_state = copy.deepcopy(model.module_.state_dict())
    model.module_.load_state_dict(best_callback.best_state_dict_)
    pred = np.asarray(model.predict(X), dtype=np.int64)
    model.module_.load_state_dict(final_state)
    return pred


# ==================== 模式 0：fixed split ====================
def run_fixed_split(
    X,
    y,
    session_ids,
    selected_channels,
    class_labels,
    marker_labels,
    args,
    vhdr_files,
):
    """
    手动指定多个训练 session 和多个测试 session。

    例如：
        --train-sessions 0,1
        --test-sessions 2,3
    """

    available_sessions = sorted(np.unique(session_ids).astype(int).tolist())
    train_sessions = parse_int_list(args.train_sessions)
    test_sessions = parse_int_list(args.test_sessions)

    train_sessions, test_sessions = validate_session_selection(
        train_sessions=train_sessions,
        test_sessions=test_sessions,
        available_sessions=available_sessions,
    )

    train_trials = np.flatnonzero(np.isin(session_ids, train_sessions))
    test_trials = np.flatnonzero(np.isin(session_ids, test_sessions))

    train_X, train_y, train_trial_ids = make_windows(
        X[train_trials],
        y[train_trials],
        srate=args.target_srate,
        window_sec=args.window_sec,
        step_sec=args.step_sec,
        trial_indices=train_trials,
    )

    test_X, test_y, test_trial_ids = make_windows(
        X[test_trials],
        y[test_trials],
        srate=args.target_srate,
        window_sec=args.window_sec,
        step_sec=args.step_sec,
        trial_indices=test_trials,
    )

    print("")
    print("=" * 80)
    print("Fixed split mode")
    print("=" * 80)
    print("train_sessions:", train_sessions)
    print("test_sessions :", test_sessions)
    print("train_files   :", [Path(str(vhdr_files[int(s)])).name for s in train_sessions])
    print("test_files    :", [Path(str(vhdr_files[int(s)])).name for s in test_sessions])
    print("train_trials  :", len(train_trials))
    print("test_trials   :", len(test_trials))
    print("train_windows :", train_X.shape)
    print("test_windows  :", test_X.shape)

    model = build_model(
        args.model,
        n_channels=train_X.shape[1],
        n_samples=train_X.shape[2],
        n_classes=len(class_labels),
        srate=args.target_srate,
        max_epochs=args.max_epochs,
        lr=args.lr,
        batch_size=args.batch_size,
    )

    if args.model == "metanet":
        add_best_valid_loss_callback(model)

    # 训练模型。
    # MetaNet/Skorch 内部可能会从 train_X 中再划分内部 validation。
    model.fit(train_X, train_y)

    # ==================== final epoch 模型表现 ====================
    final_train_pred = np.asarray(model.predict(train_X), dtype=np.int64)
    final_test_pred = np.asarray(model.predict(test_X), dtype=np.int64)

    train_result_final = compute_metrics(
        train_y,
        final_train_pred,
        train_trial_ids,
        n_classes=len(class_labels),
    )
    test_result_final = compute_metrics(
        test_y,
        final_test_pred,
        test_trial_ids,
        n_classes=len(class_labels),
    )

    # print("")
    # print("=" * 80)
    # print("Final epoch model performance")
    # print("=" * 80)
    # print("train_window_acc = {:.4f}".format(train_result_final["window_acc"]))
    # print("train_trial_acc  = {:.4f}".format(train_result_final["trial_acc"]))
    # print("test_window_acc  = {:.4f}".format(test_result_final["window_acc"]))
    # print("test_trial_acc   = {:.4f}".format(test_result_final["trial_acc"]))


    # ==================== best valid_loss epoch 模型表现 ====================
    train_result_best = None
    test_result_best = None

    if args.model == "metanet":
        best_train_pred = predict_with_best_state(model, train_X)
        best_test_pred = predict_with_best_state(model, test_X)

        if best_train_pred is not None and best_test_pred is not None:
            train_result_best = compute_metrics(
                train_y,
                best_train_pred,
                train_trial_ids,
                n_classes=len(class_labels),
            )
            test_result_best = compute_metrics(
                test_y,
                best_test_pred,
                test_trial_ids,
                n_classes=len(class_labels),
            )

            best_callback = get_best_valid_loss_callback(model)

            print("")
            print("=" * 80)
            print("Best valid_loss epoch model performance")
            print("=" * 80)
            # print("best_epoch      = {}".format(best_callback.best_epoch_))
            # print("best_valid_loss = {:.6f}".format(float(best_callback.best_score_)))
            # print("train_window_acc = {:.4f}".format(train_result_best["window_acc"]))
            # print("train_trial_acc  = {:.4f}".format(train_result_best["trial_acc"]))
            print("test_window_acc  = {:.4f}".format(test_result_best["window_acc"]))
            print("test_trial_acc   = {:.4f}".format(test_result_best["trial_acc"]))
        else:
            print("Warning: best valid_loss model was not available; only final epoch metrics are reported.")

    # ==================== 保存模型权重和元信息 ====================
    # 注意：这里不保存完整 model 对象，只保存权重 + 普通字典。
    save_model_artifacts(
        model=model,
        model_name=args.model,
        model_path=args.model_path,
        selected_channels=selected_channels,
        class_labels=class_labels,
        marker_labels=marker_labels,
        args=args,
        vhdr_files=vhdr_files,
        session_ids=session_ids,
        train_sessions=train_sessions,
        test_sessions=test_sessions,
        train_metrics_final={
            "window_acc": train_result_final["window_acc"],
            "trial_acc": train_result_final["trial_acc"],
        },
        test_metrics_final={
            "window_acc": test_result_final["window_acc"],
            "trial_acc": test_result_final["trial_acc"],
        },
        train_metrics_best=None if train_result_best is None else {
            "window_acc": train_result_best["window_acc"],
            "trial_acc": train_result_best["trial_acc"],
        },
        test_metrics_best=None if test_result_best is None else {
            "window_acc": test_result_best["window_acc"],
            "trial_acc": test_result_best["trial_acc"],
        },
    )

    return {
        "train_final": train_result_final,
        "test_final": test_result_final,
        "train_best": train_result_best,
        "test_best": test_result_best,
    }


# ==================== 模式 1：cross-session ====================
def evaluate_one_split(
    X,
    y,
    train_trials,
    test_trials,
    class_labels,
    args,
    title,
):
    """用 train_trials 训练，用 test_trials 测试。"""

    train_X, train_y, _ = make_windows(
        X[train_trials],
        y[train_trials],
        srate=args.target_srate,
        window_sec=args.window_sec,
        step_sec=args.step_sec,
        trial_indices=train_trials,
    )

    test_X, test_y, test_trial_ids = make_windows(
        X[test_trials],
        y[test_trials],
        srate=args.target_srate,
        window_sec=args.window_sec,
        step_sec=args.step_sec,
        trial_indices=test_trials,
    )

    print("")
    print("-" * 80)
    print(title)
    print("-" * 80)
    print("train_trials :", len(train_trials))
    print("test_trials  :", len(test_trials))
    print("train_windows:", train_X.shape)
    print("test_windows :", test_X.shape)

    model = build_model(
        args.model,
        n_channels=train_X.shape[1],
        n_samples=train_X.shape[2],
        n_classes=len(class_labels),
        srate=args.target_srate,
        max_epochs=args.max_epochs,
        lr=args.lr,
        batch_size=args.batch_size,
    )

    model.fit(train_X, train_y)

    pred_y = np.asarray(model.predict(test_X), dtype=np.int64)

    result = compute_metrics(
        test_y,
        pred_y,
        test_trial_ids,
        n_classes=len(class_labels),
    )

    print("window_acc = {:.4f}".format(result["window_acc"]))
    print("trial_acc  = {:.4f}".format(result["trial_acc"]))

    return result


def run_cross_session(X, y, session_ids, class_labels, args, session_names):
    """
    Leave-one-session-out cross-session validation.

    每一轮：
        train = 除当前 session 外的所有 session
        test  = 当前 session
    """

    unique_sessions = np.unique(session_ids)

    if len(unique_sessions) < 2:
        raise RuntimeError("cross-session mode needs at least 2 .vhdr session files.")

    results = []

    for session_id in unique_sessions:
        train_trials = np.flatnonzero(session_ids != session_id)
        test_trials = np.flatnonzero(session_ids == session_id)

        session_name = session_names[int(session_id)]
        title = "Leave-session-out test = {}".format(Path(session_name).name)

        result = evaluate_one_split(
            X=X,
            y=y,
            train_trials=train_trials,
            test_trials=test_trials,
            class_labels=class_labels,
            args=args,
            title=title,
        )

        results.append(result)

    summarize_results("Cross-session validation model={}".format(args.model), results, class_labels)

    return results


# ==================== 模式 2：train all sessions ====================
def run_train_all(
    X,
    y,
    session_ids,
    selected_channels,
    class_labels,
    marker_labels,
    args,
    vhdr_files,
):
    """
    用所有 session 训练最终模型，并保存模型。

    这个模式用于实时部署。
    注意：这个模式没有外部测试集，打印的是训练集准确率。
    """

    trial_indices = np.arange(len(y), dtype=np.int64)

    train_X, train_y, train_trial_ids = make_windows(
        X,
        y,
        srate=args.target_srate,
        window_sec=args.window_sec,
        step_sec=args.step_sec,
        trial_indices=trial_indices,
    )

    print("")
    print("=" * 80)
    print("Final train mode: using all sessions for training")
    print("=" * 80)
    print("total_sessions :", len(np.unique(session_ids)))
    print("total_trials   :", len(trial_indices))
    print("train_windows  :", train_X.shape)

    model = build_model(
        args.model,
        n_channels=train_X.shape[1],
        n_samples=train_X.shape[2],
        n_classes=len(class_labels),
        srate=args.target_srate,
        max_epochs=args.max_epochs,
        lr=args.lr,
        batch_size=args.batch_size,
    )

    if args.model == "metanet":
        add_best_valid_loss_callback(model)

    # MetaNet/Skorch 内部可能会从 train_X 中再划分内部 validation
    model.fit(train_X, train_y)

    # final epoch 训练集表现
    final_pred_y = np.asarray(model.predict(train_X), dtype=np.int64)
    train_result_final = compute_metrics(
        train_y,
        final_pred_y,
        train_trial_ids,
        n_classes=len(class_labels),
    )

    print("")
    print("=" * 80)
    print("Final epoch train-all performance")
    print("=" * 80)
    print("train_window_acc = {:.4f}".format(train_result_final["window_acc"]))
    print("train_trial_acc  = {:.4f}".format(train_result_final["trial_acc"]))

    # best epoch 训练集表现
    train_result_best = None
    if args.model == "metanet":
        best_pred_y = predict_with_best_state(model, train_X)
        if best_pred_y is not None:
            train_result_best = compute_metrics(
                train_y,
                best_pred_y,
                train_trial_ids,
                n_classes=len(class_labels),
            )

            best_callback = get_best_valid_loss_callback(model)

            print("")
            print("=" * 80)
            print("Best valid_loss epoch train-all performance")
            print("=" * 80)
            print("best_epoch      = {}".format(best_callback.best_epoch_))
            print("best_valid_loss = {:.6f}".format(float(best_callback.best_score_)))
            print("train_window_acc = {:.4f}".format(train_result_best["window_acc"]))
            print("train_trial_acc  = {:.4f}".format(train_result_best["trial_acc"]))

    save_model_artifacts(
        model=model,
        model_name=args.model,
        model_path=args.model_path,
        selected_channels=selected_channels,
        class_labels=class_labels,
        marker_labels=marker_labels,
        args=args,
        vhdr_files=vhdr_files,
        session_ids=session_ids,
        train_sessions=sorted(np.unique(session_ids).astype(int).tolist()),
        test_sessions=None,
        train_metrics_final={
            "window_acc": train_result_final["window_acc"],
            "trial_acc": train_result_final["trial_acc"],
        },
        test_metrics_final=None,
        train_metrics_best=None if train_result_best is None else {
            "window_acc": train_result_best["window_acc"],
            "trial_acc": train_result_best["trial_acc"],
        },
        test_metrics_best=None,
    )

    return [{
        "window_true": train_result_final["window_true"],
        "window_pred": train_result_final["window_pred"],
        "trial_true": train_result_final["trial_true"],
        "trial_pred": train_result_final["trial_pred"],
        "window_acc": train_result_final["window_acc"],
        "trial_acc": train_result_final["trial_acc"],
    }]


# ==================== 命令行参数 ====================
def make_arg_parser():
    parser = argparse.ArgumentParser(
        description="VHDR MI decoding with 19 motor-area channels: fixed split, cross-session, or final train."
    )

    parser.add_argument(
        "--mode",
        choices=["fixed-split", "cross-session", "train"],
        default=CONFIG_MODE,
        help="fixed-split = manually specify train/test sessions; cross-session = leave one session out; train = train final model using all sessions.",
    )

    parser.add_argument(
        "--model",
        choices=["metanet", "svm"],
        default=CONFIG_MODEL,
    )

    parser.add_argument(
        "--vhdr-files",
        default=",".join(str(path) for path in DEFAULT_VHDR_FILES),
        help="Comma-separated BrainVision .vhdr files. Each .vhdr is treated as one session.",
    )

    parser.add_argument(
        "--train-sessions",
        default=",".join(map(str, DEFAULT_TRAIN_SESSIONS)),
        help="Comma-separated 0-based session ids used for training, e.g. 0,1.",
    )

    parser.add_argument(
        "--test-sessions",
        default=",".join(map(str, DEFAULT_TEST_SESSIONS)),
        help="Comma-separated 0-based session ids used for testing, e.g. 2,3.",
    )

    parser.add_argument(
        "--channels",
        default=",".join(DEFAULT_CHANNELS),
        help="Comma-separated EEG channels. This order is the model input channel order.",
    )

    parser.add_argument(
        "--marker-labels",
        default=",".join(map(str, DEFAULT_MARKER_LABELS)),
        help="BrainVision marker labels, e.g. 1,2,3,4.",
    )

    parser.add_argument(
        "--class-labels",
        default=",".join(map(str, DEFAULT_CLASS_LABELS)),
        help="Zero-based model labels, e.g. 0,1,2,3.",
    )

    parser.add_argument("--target-srate", type=float, default=DEFAULT_TARGET_SRATE)
    parser.add_argument("--notch-hz", type=float, default=DEFAULT_NOTCH_HZ)
    parser.add_argument("--bandpass-low", type=float, default=DEFAULT_BANDPASS_LOW)
    parser.add_argument("--bandpass-high", type=float, default=DEFAULT_BANDPASS_HIGH)

    parser.add_argument("--epoch-start-sec", type=float, default=DEFAULT_EPOCH_START_SEC)
    parser.add_argument("--epoch-sec", type=float, default=DEFAULT_EPOCH_SEC)
    parser.add_argument("--window-sec", type=float, default=DEFAULT_WINDOW_SEC)
    parser.add_argument("--step-sec", type=float, default=DEFAULT_STEP_SEC)

    parser.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    parser.add_argument(
        "--model-path",
        default=str(FINAL_MODEL_PATH),
        help="Base output path. The script will create *_final_epoch_params.pt, *_best_valid_loss_params.pt, and *_meta.joblib.",
    )

    parser.add_argument("--show-config", action="store_true")

    return parser


def print_config(args, vhdr_files=None):
    """打印当前实际配置。"""

    files = vhdr_files if vhdr_files is not None else resolve_vhdr_files(args.vhdr_files)

    print("")
    print("=" * 80)
    print("VHDR MI decoding config")
    print("=" * 80)
    print("mode             :", args.mode)
    print("model            :", args.model)
    print("vhdr_files       :", [str(path) for path in files])
    print("session_id map   :", {int(i): Path(str(path)).name for i, path in enumerate(files)})
    print("train_sessions   :", parse_int_list(args.train_sessions))
    print("test_sessions    :", parse_int_list(args.test_sessions))
    print("marker_labels    :", parse_int_list(args.marker_labels))
    print("class_labels     :", parse_int_list(args.class_labels))
    print("channels         :", parse_text_list(args.channels))
    print("n_channels       :", len(parse_text_list(args.channels)))
    print("target_srate     :", args.target_srate)
    print("notch_hz         :", args.notch_hz)
    print("bandpass         :", "{} - {} Hz".format(args.bandpass_low, args.bandpass_high))
    print("epoch_start_sec  :", args.epoch_start_sec)
    print("epoch_sec        :", args.epoch_sec)
    print("window_sec       :", args.window_sec)
    print("step_sec         :", args.step_sec)
    print("max_epochs       :", args.max_epochs if args.max_epochs is not None else "model preset")
    print("lr               :", args.lr if args.lr is not None else "model preset")
    print("batch_size       :", args.batch_size if args.batch_size is not None else "model preset")
    print("seed             :", args.seed)
    print("model_path       :", args.model_path)
    print("=" * 80)
    print("")


# ==================== 主程序 ====================
def main(argv=None):
    args = make_arg_parser().parse_args(argv)

    vhdr_files = resolve_vhdr_files(args.vhdr_files)

    if args.show_config:
        print_config(args, vhdr_files=vhdr_files)
        return 0

    set_random_seeds(int(args.seed))

    class_labels = parse_int_list(args.class_labels)
    marker_labels = parse_int_list(args.marker_labels)
    channels = parse_text_list(args.channels)

    print_config(args, vhdr_files=vhdr_files)

    X, y, session_ids, selected_channels, rows = load_brainvision_epochs(
        vhdr_files=vhdr_files,
        channels=channels,
        class_labels=class_labels,
        marker_labels=marker_labels,
        epoch_start_sec=args.epoch_start_sec,
        epoch_sec=args.epoch_sec,
        target_srate=args.target_srate,
        notch_hz=args.notch_hz,
        bandpass_low=args.bandpass_low,
        bandpass_high=args.bandpass_high,
    )

    print("")
    print("=" * 80)
    print("Loaded all sessions")
    print("=" * 80)
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("selected_channels:", selected_channels)
    print("total_trials:", len(rows))
    print("Class counts:", {int(class_id): int(np.sum(y == class_id)) for class_id in class_labels})
    print("Marker to class mapping:", dict(zip(marker_labels, class_labels)))
    print(
        "Session counts:",
        {
            Path(str(vhdr_files[int(session)])).name: int(np.sum(session_ids == session))
            for session in np.unique(session_ids)
        },
    )

    if args.mode == "fixed-split":
        print("")
        print("Data mode: manually specified train sessions and test sessions.")
        run_fixed_split(
            X=X,
            y=y,
            session_ids=session_ids,
            selected_channels=selected_channels,
            class_labels=class_labels,
            marker_labels=marker_labels,
            args=args,
            vhdr_files=vhdr_files,
        )

    elif args.mode == "cross-session":
        print("")
        print("Data mode: leave one .vhdr file/session out as test session.")
        run_cross_session(
            X=X,
            y=y,
            session_ids=session_ids,
            class_labels=class_labels,
            args=args,
            session_names=[str(path) for path in vhdr_files],
        )

    elif args.mode == "train":
        print("")
        print("Data mode: all .vhdr files/sessions are used for final model training.")
        run_train_all(
            X=X,
            y=y,
            session_ids=session_ids,
            selected_channels=selected_channels,
            class_labels=class_labels,
            marker_labels=marker_labels,
            args=args,
            vhdr_files=vhdr_files,
        )

    else:
        raise ValueError("Unsupported mode: {}".format(args.mode))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

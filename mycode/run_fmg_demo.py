"""
FMG/EMG 力肌电信号分类 — 一键验证演示脚本
============================================
功能：
  1. 使用同目录下的 7 个动作 CSV 训练 LDA 分类器（自包含，不依赖外部模块）
  2. 输出测试集准确率、分类报告、混淆矩阵
  3. 保存混淆矩阵图片
  4. 从各动作文件中截取一段数据进行预测验证
  5. 打印预测结果对比表格

使用方法：
  python run_fmg_emg_demo.py

运行前请确保已安装依赖：
  pip install numpy scipy scikit-learn matplotlib joblib PyYAML
"""

import os
import re
import numpy as np
from collections import Counter
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# ═══════════════════════════════════════════════════════════════════
#  内联核心代码（原 tools.py + top.py）
# ═══════════════════════════════════════════════════════════════════

# ── 常量 ──
WIN_SIZE = 200
DEFAULT_OVERLAP_RATIO = 0.5
DEFAULT_SAMPLE_FREQUENCY = 2000
SIGNAL_EMG = "emg"
SIGNAL_FMG = "fmg"
DEFAULT_CHANNELS = list(range(16))
FEATURE_EMG_TDPSD = 8
FEATURE_FMG_MAV = 10
SUPPORTED_FEATURES = {FEATURE_EMG_TDPSD, FEATURE_FMG_MAV}

# ── 工具函数 ──


def _get_action_id_from_filename(fname, action_ids):
    if action_ids:
        for action_id in sorted(action_ids, key=len, reverse=True):
            if fname.startswith(action_id + "-") and fname.lower().endswith(".csv"):
                return action_id
        return None
    match = re.match(r"^([A-Za-z0-9_]+)-.+\.csv$", fname, re.IGNORECASE)
    return match.group(1) if match else None


def _calc_slide_size(win_size, overlap_ratio=DEFAULT_OVERLAP_RATIO):
    if win_size < 2:
        raise ValueError("win_size must be >= 2")
    overlap_ratio = min(max(float(overlap_ratio), 0.0), 0.95)
    slide_size = int(round(win_size * (1.0 - overlap_ratio)))
    return min(max(slide_size, 1), win_size)


def _make_windows(data, win_size=WIN_SIZE, overlap_ratio=DEFAULT_OVERLAP_RATIO):
    data = np.asarray(data, dtype=np.float32)
    data_len, ch_total = data.shape
    if data_len < win_size:
        return np.zeros((0, 0, 0), dtype=np.float32)
    slide = _calc_slide_size(win_size, overlap_ratio)
    n_frames = (data_len - win_size) // slide + 1
    frames = np.empty((n_frames, win_size, ch_total), dtype=np.float32)
    for i in range(n_frames):
        start = i * slide
        frames[i] = data[start:start + win_size]
    return frames


def _cal_emg_tdpsd(data_frame):
    n_frames, win_sz, ch_total = data_frame.shape
    feats = np.zeros((n_frames, ch_total * 6), dtype=np.float32)
    for fi in range(n_frames):
        for ci in range(ch_total):
            w = data_frame[fi, :, ci]
            d1 = w[1:] - w[:-1]
            d2 = d1[1:] - d1[:-1]
            m0 = np.sqrt(np.sum(np.square(w)))
            m2 = np.sqrt(np.mean(np.square(d1)))
            m4 = np.sqrt(np.mean(np.square(d2)))
            den = np.sqrt(max(m0 - m2, 1e-12)) * np.sqrt(max(m0 - m4, 1e-12))
            sp = m0 / den if den != 0 else 0.0
            ir = np.sqrt(max(np.square(m2) / (m0 * m4 + 1e-12), 0.0))
            wr = np.sum(np.abs(d1)) / (np.sum(np.abs(d2)) + 1e-12)
            o = ci * 6
            feats[fi, o:o + 6] = [
                np.log(max(m0, 1e-12)), np.log(max(m0 - m2, 1e-12)),
                np.log(max(m0 - m4, 1e-12)), np.log(max(sp, 1e-12)),
                np.log(max(ir, 1e-12)), np.log(max(wr, 1e-12)),
            ]
    return feats


def _cal_fmg_mav(data_frame):
    n_frames, _, ch_total = data_frame.shape
    feats = np.zeros((n_frames, ch_total), dtype=np.float32)
    for fi in range(n_frames):
        feats[fi] = np.mean(np.abs(data_frame[fi]), axis=0)
    return feats


def _filter_fmg_bandpass(data, fs=DEFAULT_SAMPLE_FREQUENCY):
    data = np.asarray(data, dtype=np.float32)
    if data.shape[0] < 2:
        return data
    from scipy.signal import butter, sosfilt, sosfiltfilt
    nyq = float(fs) * 0.5
    low = max(0.01 / nyq, 1e-7)
    high = min(2.0 / nyq, 0.999999)
    sos = butter(2, [low, high], btype="bandpass", output="sos")
    if data.shape[0] > 12:
        padlen = min(data.shape[0] - 1, 3 * (2 * len(sos) + 1))
        return sosfiltfilt(sos, data, axis=0, padlen=padlen).astype(np.float32, copy=False)
    return sosfilt(sos, data, axis=0).astype(np.float32, copy=False)


def _get_feature(data, fea_sel, win_size=WIN_SIZE, overlap_ratio=DEFAULT_OVERLAP_RATIO):
    frames = _make_windows(data, win_size, overlap_ratio)
    if frames.size == 0:
        return np.zeros((0, 0), dtype=np.float32)
    result = []
    for fid in fea_sel:
        if fid == FEATURE_EMG_TDPSD:
            result.append(_cal_emg_tdpsd(frames))
        elif fid == FEATURE_FMG_MAV:
            result.append(_cal_fmg_mav(frames))
    if not result:
        return np.zeros((frames.shape[0], 0), dtype=np.float32)
    return np.concatenate(result, axis=1).astype(np.float32, copy=False)


def _read_data(data_dir, chn_sel, fea_sel, win_size=WIN_SIZE,
               overlap_ratio=DEFAULT_OVERLAP_RATIO, split_ratio=0.7,
               random_state=42, action_map=None, fs=2000):
    if not os.path.isdir(data_dir):
        raise ValueError(f"data_dir not found: {data_dir}")
    files = sorted(f for f in os.listdir(data_dir) if f.lower().endswith(".csv"))
    if not files:
        raise ValueError(f"No CSV files found in {data_dir}")

    action_map = {str(k): str(v) for k, v in (action_map or {}).items()}
    action_ids = set(action_map.keys())
    X_all, y_all = [], []
    idx2actual = {}
    next_idx = 0

    # 简化通道分组（默认 0-7 EMG, 8-15 FMG）
    emg_cols = [i for i, c in enumerate(chn_sel) if c < 8]
    fmg_cols = [i for i, c in enumerate(chn_sel) if c >= 8]

    for fname in files:
        aid = _get_action_id_from_filename(fname, action_ids)
        if aid is None:
            continue
        if aid not in idx2actual:
            idx2actual[aid] = next_idx
            next_idx += 1

        fp = os.path.join(data_dir, fname)
        data = np.loadtxt(fp, delimiter=",", skiprows=5, usecols=chn_sel, dtype=np.float32)
        data = data.reshape(-1, len(chn_sel))

        # 分别处理 EMG 和 FMG
        all_feats = []
        if emg_cols:
            all_feats.append(_get_feature(data[:, emg_cols], [FEATURE_EMG_TDPSD],
                                          win_size, overlap_ratio))
        if fmg_cols:
            fmg_data = _filter_fmg_bandpass(data[:, fmg_cols], fs)
            all_feats.append(_get_feature(fmg_data, [FEATURE_FMG_MAV],
                                          win_size, overlap_ratio))

        if not all_feats:
            continue
        features = np.concatenate(all_feats, axis=1).astype(np.float32)
        if features.size == 0:
            continue
        X_all.append(features)
        y_all.append(np.full(features.shape[0], idx2actual[aid], dtype=np.int64))

    if not X_all:
        raise RuntimeError("No feature frames extracted.")
    X = np.concatenate(X_all, axis=0).astype(np.float32)
    y = np.concatenate(y_all, axis=0).astype(np.int64)
    # idx2actual → {idx: id}
    rev = {v: k for k, v in idx2actual.items()}
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, train_size=split_ratio, random_state=random_state,
        stratify=y if next_idx > 1 else None)
    return X_train, X_test, y_train, y_test, rev


def _plot_confusion_matrix(matrix, index2label=None, save_path=None):
    matrix = np.array(matrix, dtype=float)
    if index2label is not None:
        sorted_items = sorted(index2label.items(), key=lambda x: x[1])
        sorted_indices = [i for i, _ in sorted_items]
        sorted_labels = [label for _, label in sorted_items]
        matrix = matrix[sorted_indices, :][:, sorted_indices]
    else:
        sorted_labels = [str(i) for i in range(len(matrix))]

    denom = matrix.sum(axis=1, keepdims=True)
    denom[denom == 0] = 1
    pct = matrix / denom * 100
    n = matrix.shape[0]
    fig, ax = plt.subplots(figsize=(max(6, n), max(6, n)))
    ax.matshow(pct, cmap=plt.cm.Blues, vmin=0, vmax=100)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(sorted_labels)
    ax.set_yticklabels(sorted_labels)
    ax.xaxis.set_ticks_position("bottom")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{pct[i, j]:.2f}%", ha="center", va="center",
                    color="white" if pct[i, j] > 50 else "black")
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


# ── 简化分类器（仅预测用） ──

class _Classifier:
    """最小 LDA 分类器，仅封装 predict 所需状态。"""
    def __init__(self, chn_sel, fea_sel, fs=2000):
        self.chn_sel = chn_sel
        self.fea_sel = fea_sel
        self.fs = fs
        self.emg_cols = [i for i, c in enumerate(chn_sel) if c < 8]
        self.fmg_cols = [i for i, c in enumerate(chn_sel) if c >= 8]
        self.model = None
        self.idx2actual = None

    def predict(self, data):
        data = data[:, self.chn_sel]
        all_feats = []
        if self.emg_cols:
            all_feats.append(_get_feature(data[:, self.emg_cols],
                                          [FEATURE_EMG_TDPSD], WIN_SIZE, DEFAULT_OVERLAP_RATIO))
        if self.fmg_cols:
            fmg_data = _filter_fmg_bandpass(data[:, self.fmg_cols], self.fs)
            all_feats.append(_get_feature(fmg_data, [FEATURE_FMG_MAV],
                                          WIN_SIZE, DEFAULT_OVERLAP_RATIO))
        X = np.concatenate(all_feats, axis=1).astype(np.float32)
        if X.size == 0:
            raise ValueError("Input too short for a window.")
        y = self.model.predict(X)
        return [self.idx2actual.get(v) for v in y]


# ═══════════════════════════════════════════════════════════════════
#  配置
# ═══════════════════════════════════════════════════════════════════

SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = SCRIPT_DIR  # 数据集 CSV 与脚本在同一目录
OUTPUT_DIR = SCRIPT_DIR

ACTION_MAP = {
    "rest": "静息",
    "c": "握拳",
    "o": "张手",
    "wrist_down": "腕下压",
    "wrist_up": "腕上抬",
    "wrist_pronation": "腕内旋",
    "wrist_supination": "腕外旋",
}

CHANNELS = list(range(16))
FEATURES = [8, 10]
SPLIT_RATIO = 0.06  # 6% 训练, 94% 测试


def print_header(text):
    print(f"\n{'=' * 72}\n  {text}\n{'=' * 72}")


# ═══════════════════════════════════════════════════════════════════
#  主流程
# ═══════════════════════════════════════════════════════════════════

def run_training():
    print_header("1. 训练 LDA 分类器")
    X_train, X_test, y_train, y_test, idx2actual = _read_data(
        DATA_DIR, CHANNELS, FEATURES,
        win_size=WIN_SIZE, overlap_ratio=DEFAULT_OVERLAP_RATIO,
        split_ratio=SPLIT_RATIO, random_state=42,
        action_map=ACTION_MAP, fs=DEFAULT_SAMPLE_FREQUENCY,
    )
    print(f"  训练样本数: {X_train.shape[0]}")
    print(f"  测试样本数: {X_test.shape[0]}")
    print(f"  特征维度:   {X_train.shape[1]}")
    print(f"  类别数:     {len(idx2actual)}")
    print(f"  类别映射:   { {k: ACTION_MAP.get(v, v) for k, v in idx2actual.items()} }")

    model = LinearDiscriminantAnalysis(solver="svd")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n  ✅ 测试集准确率 (Accuracy): {acc:.4f}  ({acc * 100:.2f}%)")

    print("\n  分类报告 (Classification Report):")
    target_names = [f"{k}({ACTION_MAP.get(k, k)})" for k in sorted(idx2actual.values())]
    for line in classification_report(y_test, y_pred, target_names=target_names,
                                       zero_division=0).split("\n"):
        print(f"    {line}")

    cm = confusion_matrix(y_test, y_pred)
    print("\n  混淆矩阵 (Confusion Matrix):")
    ids = [idx2actual[i] for i in sorted(idx2actual.keys())]
    print(f"    {'':>20}", end="")
    for aid in ids:
        short = aid if len(aid) <= 12 else aid[:9] + ".."
        print(f"{short:>12}", end="")
    print()
    for i, (true_idx, true_id) in enumerate(sorted(idx2actual.items())):
        label = true_id if len(true_id) <= 12 else true_id[:9] + ".."
        print(f"    {label:>20}", end="")
        for j in range(len(idx2actual)):
            print(f"{cm[i, j]:>12}", end="")
        print()

    cm_path = os.path.join(OUTPUT_DIR, "fmg_emg_confusion_matrix.png")
    _plot_confusion_matrix(cm, index2label=idx2actual, save_path=cm_path)
    print(f"\n  📁 混淆矩阵已保存: {cm_path}")

    # 构建预测用分类器
    clf = _Classifier(CHANNELS, FEATURES, DEFAULT_SAMPLE_FREQUENCY)
    clf.model = model
    clf.idx2actual = idx2actual
    return clf


def run_prediction(clf):
    print_header("2. 验证预测 — 从各动作数据中截取片段进行预测")
    files = sorted(f for f in os.listdir(DATA_DIR) if f.lower().endswith(".csv"))
    print(f"  找到 {len(files)} 个动作文件:\n")

    results = []
    for fname in files:
        aid = _get_action_id_from_filename(fname, set(ACTION_MAP.keys()))
        if aid is None:
            continue
        fp = os.path.join(DATA_DIR, fname)
        data = np.loadtxt(fp, delimiter=",", skiprows=5, usecols=CHANNELS, dtype=np.float32)
        data = data.reshape(-1, len(CHANNELS))
        if data.shape[0] > 2000:
            start = data.shape[0] // 2 - 1000
            data = data[start:start + 2000]
        preds = clf.predict(data)
        counts = Counter(preds)
        final = counts.most_common(1)[0][0]
        ok = final == aid
        results.append((aid, final, ok))
        mark = "✅" if ok else "❌"
        print(f"  {mark}  {aid:20s} ({ACTION_MAP.get(aid, aid)})")
        print(f"      ├ 实际标签: {aid}")
        print(f"      ├ 预测标签: {final}")
        print(f"      ├ 置信度:   {counts.most_common(1)[0][1] / len(preds) * 100:.1f}%")
        print(f"      └ 一致:     {'是' if ok else '否'}")

    correct = sum(1 for _, _, ok in results if ok)
    total = len(results)
    print(f"\n  📊 预测验证结果: {correct}/{total} 正确 ({correct / total * 100:.1f}%)")


def main():
    print()
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║      FMG/EMG 力肌电信号 LDA 分类 — 一键验证演示                 ║")
    print("╠══════════════════════════════════════════════════════════════════╣")
    print(f"║  数据集:  本地目录 (7 个 CSV 文件)                              ║")
    print(f"║  动作数: 7 (静息/握拳/张手/腕下压/腕上抬/腕内旋/腕外旋)      ║")
    print(f"║  特征:   EMG TDPSD + FMG MAV                                   ║")
    print(f"║  算法:   LDA (Linear Discriminant Analysis)                     ║")
    print("╚══════════════════════════════════════════════════════════════════╝")

    clf = run_training()
    run_prediction(clf)

    print_header("3. 演示完成")
    print(f"  混淆矩阵图片: {os.path.join(OUTPUT_DIR, 'fmg_emg_confusion_matrix.png')}")


if __name__ == "__main__":
    main()

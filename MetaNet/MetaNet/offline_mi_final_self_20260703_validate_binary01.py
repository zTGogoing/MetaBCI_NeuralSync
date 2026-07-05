# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

import mne
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import MetaBCI.MetaBCI as _metabci_pkg

sys.modules.setdefault("metabci", _metabci_pkg)

from MetaBCI.MetaBCI.brainda.algorithms.deep_learning.eegnet import EEGNet
from MetaBCI.MetaBCI.brainda.algorithms.deep_learning.metaNet import MetaNet
from MetaBCI.MetaBCI.brainda.algorithms.utils.model_selection import set_random_seeds

warnings.filterwarnings("ignore")


DEFAULT_DATA_DIR = PROJECT_ROOT / "mycode" / "data" / "bp_rda"
DEFAULT_VHDR_FILES = [
    PROJECT_ROOT / "MetaBCI" / "demos" / "brainflow_demos" / "data" / "preprocessed_data" / "testwwzMI4s.vhdr",
    DEFAULT_DATA_DIR / "20260703WWZMI4S.vhdr",
]
DEFAULT_CHANNELS= ['FP1', 'FPZ', 'FP2', 'F7', 'F3', 'FZ', 'F4', 'F8', 'FC5', 'FC1', 'FC2', 'FC6', 'T7', 'C3', 'CZ', 'C4', 'T8', 'CP5', 'CP1', 'CP2', 'CP6', 'P7', 'P3', 'PZ', 'P4', 'P8', 'POZ', 'O1', 'O2', 'AF7', 'AF3', 'AF4', 'AF8', 'F5', 'F1', 'F2', 'F6', 'FC3', 'FCZ', 'FC4', 'C5', 'C1', 'C2', 'C6', 'CP3', 'CP4', 'P5', 'P1', 'P2', 'P6', 'PO5', 'PO3', 'PO4', 'PO6', 'FT7', 'FT8', 'TP7', 'TP8', 'PO7', 'PO8', 'OZ']
DEFAULT_MARKER_LABELS = [1, 2]
DEFAULT_LABELS = [0, 1]
DEFAULT_TARGET_SRATE =250
DEFAULT_EPOCH_START_SEC = 0.0
DEFAULT_EPOCH_SEC = 4.0
DEFAULT_WINDOW_SEC = 1.0
DEFAULT_STEP_SEC = 1.0
DEFAULT_MAX_EPOCHS = None


def parse_int_list(value):
    if isinstance(value, (list, tuple)):
        return [int(item) for item in value]
    return [int(item.strip()) for item in str(value).split(",") if item.strip()]


def parse_text_list(value):
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in str(value).split(",") if item.strip()]


def channel_key(name):
    return str(name).strip().upper()


def marker_label(name):
    match = re.search(r"S\s*(\d+)", str(name), flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    return None


def upper_ch_names(raw):
    raw.rename_channels({name: channel_key(name) for name in raw.ch_names}, verbose=False)
    return raw


def resolve_channels(raw, channels):
    wanted = [channel_key(name) for name in channels]
    available = {channel_key(name): name for name in raw.ch_names}
    missing = [name for name in wanted if name not in available]
    if missing:
        raise RuntimeError("Missing channels: {}".format(missing))
    return mne.pick_channels(raw.ch_names, wanted, ordered=True)


def resolve_vhdr_files(vhdr_files_text, vhdr_glob_text):
    files = []
    if str(vhdr_glob_text or "").strip():
        files = sorted(Path(path).resolve() for path in DEFAULT_DATA_DIR.glob(str(vhdr_glob_text).strip()))
    else:
        files = [Path(path).resolve() for path in parse_text_list(vhdr_files_text)]
    if not files:
        raise FileNotFoundError("No .vhdr files matched the requested input.")
    missing = [str(path) for path in files if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing .vhdr files: {}".format(missing))
    return files


def load_brainvision_epochs(
    vhdr_files,
    channels,
    labels,
    marker_labels=None,
    epoch_start_sec=0.0,
    epoch_sec=4.0,
    target_srate=250.0,
):
    labels = parse_int_list(labels)
    marker_labels = parse_int_list(marker_labels if marker_labels is not None else DEFAULT_MARKER_LABELS)
    if len(marker_labels) != len(labels):
        raise ValueError("marker_labels and labels must have the same length")
    if labels != list(range(len(labels))):
        raise ValueError("labels must be zero-based class ids, e.g. 0,1")
    marker_to_class = {marker: label for marker, label in zip(marker_labels, labels)}
    Xs = []
    ys = []
    session_ids = []
    rows = []
    last_picks = None

    for session_id, vhdr_file in enumerate(vhdr_files):
        vhdr_file = Path(vhdr_file)
        raw = mne.io.read_raw_brainvision(vhdr_file, preload=True, verbose=False)
        raw = upper_ch_names(raw)
        last_picks = resolve_channels(raw, channels)

        if float(raw.info["sfreq"]) > 2 * 50:
            raw.notch_filter(freqs=50, phase="zero-double", verbose=False)
        raw.filter(l_freq=4, h_freq=40, phase="zero-double", verbose=False)
        if abs(float(raw.info["sfreq"]) - float(target_srate)) > 1e-6:
            raw.resample(float(target_srate), npad="auto", verbose=False)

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

        tmin = float(epoch_start_sec)
        tmax = tmin + float(epoch_sec) - 1.0 / float(raw.info["sfreq"])
        epochs = mne.Epochs(
            raw,
            events,
            event_id=event_id,
            tmin=tmin,
            tmax=tmax,
            baseline=None,
            picks=last_picks,
            preload=True,
            verbose=False,
        )

        code_to_marker = {code: marker_label(name) for name, code in event_id.items()}
        X = epochs.get_data().astype(np.float64) * 1e6
        y = np.asarray([marker_to_class[code_to_marker[int(code)]] for code in epochs.events[:, 2]], dtype=np.int64)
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
        Xs.append(X)
        ys.append(y)
        session_ids.append(np.full(len(y), fill_value=session_id, dtype=np.int64))

    if not Xs:
        raise RuntimeError("No epochs loaded from requested BrainVision files.")
    return (
        np.concatenate(Xs, axis=0),
        np.concatenate(ys, axis=0),
        np.concatenate(session_ids, axis=0),
        last_picks,
        rows,
    )


def make_windows(X, y, srate, window_sec=1.0, step_sec=1.0, trial_indices=None):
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


class SVMWindowClassifier:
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
    model_name = str(model_name).strip().lower()
    if model_name == "metanet":
        model = MetaNet(n_channels, n_samples, n_classes)
    elif model_name == "eegnet":
        model = EEGNet(n_channels, n_samples, n_classes)
    elif model_name == "svm":
        return SVMWindowClassifier(srate=srate)
    else:
        raise ValueError("Unknown model '{}'. Use metanet, eegnet, or svm.".format(model_name))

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


def print_confusion_matrix(title, y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    print(title)
    print("rows=true target, cols=pred target")
    print("{:>10s} {}".format("target\\pred", " ".join("{:>6}".format(label) for label in labels)))
    for class_index, row in enumerate(cm):
        print("{:>10} {}".format(labels[class_index], " ".join("{:>6}".format(int(item)) for item in row)))


def majority_vote_by_trial(y_true, y_pred, trial_ids, n_classes):
    trial_true = []
    trial_pred = []
    for trial_id in np.unique(trial_ids):
        mask = trial_ids == trial_id
        true_class = int(y_true[mask][0])
        pred_class = int(np.bincount(y_pred[mask], minlength=n_classes).argmax())
        trial_true.append(true_class)
        trial_pred.append(pred_class)
    return np.asarray(trial_true, dtype=np.int64), np.asarray(trial_pred, dtype=np.int64)


def evaluate_split(
    X,
    y,
    train_trials,
    test_trials,
    labels,
    model_name,
    srate,
    window_sec,
    step_sec,
    max_epochs,
    lr,
    batch_size,
    title,
):
    train_X, train_y, _ = make_windows(
        X[train_trials],
        y[train_trials],
        srate=srate,
        window_sec=window_sec,
        step_sec=step_sec,
        trial_indices=train_trials,
    )
    test_X, test_y, test_trial_ids = make_windows(
        X[test_trials],
        y[test_trials],
        srate=srate,
        window_sec=window_sec,
        step_sec=step_sec,
        trial_indices=test_trials,
    )

    model = build_model(
        model_name,
        n_channels=train_X.shape[1],
        n_samples=train_X.shape[2],
        n_classes=len(labels),
        srate=srate,
        max_epochs=max_epochs,
        lr=lr,
        batch_size=batch_size,
    )
    model.fit(train_X, train_y)
    pred_y = np.asarray(model.predict(test_X), dtype=np.int64)
    window_acc = float(np.mean(pred_y == test_y))
    trial_true, trial_pred = majority_vote_by_trial(test_y, pred_y, test_trial_ids, n_classes=len(labels))
    trial_acc = float(np.mean(trial_pred == trial_true))
    print(
        "{}: train_trials={} test_trials={} train_windows={} test_windows={} window_acc={:.4f} trial_acc={:.4f}".format(
            title,
            len(train_trials),
            len(test_trials),
            train_X.shape[0],
            test_X.shape[0],
            window_acc,
            trial_acc,
        )
    )
    return {
        "window_true": test_y,
        "window_pred": pred_y,
        "trial_true": trial_true,
        "trial_pred": trial_pred,
        "window_acc": window_acc,
        "trial_acc": trial_acc,
    }


def summarize_results(name, results, labels):
    window_true = np.concatenate([result["window_true"] for result in results])
    window_pred = np.concatenate([result["window_pred"] for result in results])
    trial_true = np.concatenate([result["trial_true"] for result in results])
    trial_pred = np.concatenate([result["trial_pred"] for result in results])
    window_accs = [result["window_acc"] for result in results]
    trial_accs = [result["trial_acc"] for result in results]
    print("{} summary".format(name))
    print("window_acc mean={:.4f} std={:.4f}".format(float(np.mean(window_accs)), float(np.std(window_accs))))
    print("trial_acc  mean={:.4f} std={:.4f}".format(float(np.mean(trial_accs)), float(np.std(trial_accs))))
    print_confusion_matrix("Overall window confusion matrix:", window_true, window_pred, labels)
    print_confusion_matrix("Overall trial confusion matrix:", trial_true, trial_pred, labels)


def run_kfold_validation(X, y, labels, args):
    skf = StratifiedKFold(n_splits=int(args.n_splits), shuffle=True, random_state=int(args.seed))
    results = []
    for fold_i, (train_trials, test_trials) in enumerate(skf.split(np.arange(len(y)), y), start=1):
        results.append(
            evaluate_split(
                X,
                y,
                train_trials,
                test_trials,
                labels,
                args.model,
                args.target_srate,
                args.window_sec,
                args.step_sec,
                args.max_epochs,
                args.lr,
                args.batch_size,
                "Fold {}".format(fold_i),
            )
        )
    summarize_results("{}-fold CV model={}".format(args.n_splits, args.model), results, labels)
    return results


def run_holdout_validation(X, y, labels, args):
    trial_indices = np.arange(len(y))
    train_trials, test_trials = train_test_split(
        trial_indices,
        test_size=float(args.test_size),
        random_state=int(args.seed),
        stratify=y,
    )
    result = evaluate_split(
        X,
        y,
        np.asarray(train_trials, dtype=np.int64),
        np.asarray(test_trials, dtype=np.int64),
        labels,
        args.model,
        args.target_srate,
        args.window_sec,
        args.step_sec,
        args.max_epochs,
        args.lr,
        args.batch_size,
        "Holdout",
    )
    summarize_results("Holdout validation model={}".format(args.model), [result], labels)
    return [result]


def run_cross_session_validation(X, y, session_ids, labels, args, session_names):
    unique_sessions = np.unique(session_ids)
    if len(unique_sessions) < 2:
        raise RuntimeError(
            "cross-session validation needs at least 2 .vhdr files. "
            "Pass --vhdr-files file1,file2,... or --vhdr-glob '*MI*.vhdr'."
        )

    results = []
    for session_id in unique_sessions:
        train_trials = np.flatnonzero(session_ids != session_id)
        test_trials = np.flatnonzero(session_ids == session_id)
        session_name = session_names[int(session_id)] if int(session_id) < len(session_names) else str(session_id)
        results.append(
            evaluate_split(
                X,
                y,
                train_trials,
                test_trials,
                labels,
                args.model,
                args.target_srate,
                args.window_sec,
                args.step_sec,
                args.max_epochs,
                args.lr,
                args.batch_size,
                "Leave-session-out {}".format(Path(session_name).name),
            )
        )
    summarize_results("Cross-session validation model={}".format(args.model), results, labels)
    return results


def run_train_all_combined(X, y, labels, args):
    trial_indices = np.arange(len(y), dtype=np.int64)
    train_X, train_y, train_trial_ids = make_windows(
        X,
        y,
        srate=args.target_srate,
        window_sec=args.window_sec,
        step_sec=args.step_sec,
        trial_indices=trial_indices,
    )
    model = build_model(
        args.model,
        n_channels=train_X.shape[1],
        n_samples=train_X.shape[2],
        n_classes=len(labels),
        srate=args.target_srate,
        max_epochs=args.max_epochs,
        lr=args.lr,
        batch_size=args.batch_size,
    )
    model.fit(train_X, train_y)
    pred_y = np.asarray(model.predict(train_X), dtype=np.int64)
    window_acc = float(np.mean(pred_y == train_y))
    trial_true, trial_pred = majority_vote_by_trial(
        train_y,
        pred_y,
        train_trial_ids,
        n_classes=len(labels),
    )
    trial_acc = float(np.mean(trial_pred == trial_true))
    print(
        "Train-all combined: train_trials={} train_windows={} train_window_acc={:.4f} train_trial_acc={:.4f}".format(
            len(trial_indices),
            train_X.shape[0],
            window_acc,
            trial_acc,
        )
    )
    result = {
        "window_true": train_y,
        "window_pred": pred_y,
        "trial_true": trial_true,
        "trial_pred": trial_pred,
        "window_acc": window_acc,
        "trial_acc": trial_acc,
    }
    summarize_results("Train-all combined model={}".format(args.model), [result], labels)
    return [result]


def make_arg_parser():
    parser = argparse.ArgumentParser(description="MI binary 0/1 validation with selectable model and validation method.")
    parser.add_argument(
        "--validation",
        choices=["kfold", "holdout", "cross-session", "train-all"],
        default="cross-session",
        help=(
            "Validation/training strategy. kfold, holdout, and train-all first combine all "
            ".vhdr files; cross-session leaves one .vhdr file out for testing."
        ),
    )
    parser.add_argument("--model", choices=["metanet", "eegnet", "svm"], default="metanet")
    parser.add_argument(
        "--vhdr-files",
        default=",".join(str(path) for path in DEFAULT_VHDR_FILES),
        help="Comma-separated BrainVision .vhdr files.",
    )
    parser.add_argument(
        "--vhdr-glob",
        default="",
        help="Optional glob under mycode/data/bp_rda, e.g. '*MI*.vhdr'. Overrides --vhdr-files.",
    )
    parser.add_argument("--labels", default=",".join(map(str, DEFAULT_LABELS)))
    parser.add_argument(
        "--marker-labels",
        default=",".join(map(str, DEFAULT_MARKER_LABELS)),
        help="Comma-separated BrainVision stimulus markers mapped to --labels, e.g. 1,2 for labels 0,1.",
    )
    parser.add_argument("--channels", default=",".join(DEFAULT_CHANNELS))
    parser.add_argument("--epoch-start-sec", type=float, default=DEFAULT_EPOCH_START_SEC)
    parser.add_argument("--epoch-sec", type=float, default=DEFAULT_EPOCH_SEC)
    parser.add_argument("--target-srate", type=float, default=DEFAULT_TARGET_SRATE)
    parser.add_argument("--window-sec", type=float, default=DEFAULT_WINDOW_SEC)
    parser.add_argument("--step-sec", type=float, default=DEFAULT_STEP_SEC)
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=DEFAULT_MAX_EPOCHS,
        help="Override model preset max_epochs. Default keeps the model decorator preset.",
    )
    parser.add_argument("--lr", type=float, default=None, help="Override model preset learning rate.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override model preset batch size.")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=38)
    parser.add_argument("--show-config", action="store_true")
    return parser


def print_config(args, vhdr_files=None):
    files = vhdr_files if vhdr_files is not None else resolve_vhdr_files(args.vhdr_files, args.vhdr_glob)
    print("MI validation config:")
    print("  validation: {}".format(args.validation))
    print("  model: {}".format(args.model))
    print("  vhdr_files: {}".format([str(path) for path in files]))
    print("  marker_labels: {}".format(parse_int_list(args.marker_labels)))
    print("  labels: {}".format(parse_int_list(args.labels)))
    print("  channels: {}".format(parse_text_list(args.channels)))
    print("  epoch_start_sec: {}".format(args.epoch_start_sec))
    print("  epoch_sec: {}".format(args.epoch_sec))
    print("  target_srate: {}".format(args.target_srate))
    print("  window_sec: {}".format(args.window_sec))
    print("  step_sec: {}".format(args.step_sec))
    max_epochs_text = args.max_epochs if args.max_epochs is not None else "model preset"
    print("  max_epochs: {}".format(max_epochs_text))
    lr_text = args.lr if args.lr is not None else "model preset"
    batch_size_text = args.batch_size if args.batch_size is not None else "model preset"
    print("  lr: {}".format(lr_text))
    print("  batch_size: {}".format(batch_size_text))
    print("  n_splits: {}".format(args.n_splits))
    print("  test_size: {}".format(args.test_size))
    print("  seed: {}".format(args.seed))


def main(argv=None):
    args = make_arg_parser().parse_args(argv)
    vhdr_files = resolve_vhdr_files(args.vhdr_files, args.vhdr_glob)
    if args.show_config:
        print_config(args, vhdr_files=vhdr_files)
        return 0

    set_random_seeds(int(args.seed))
    labels = parse_int_list(args.labels)
    marker_labels = parse_int_list(args.marker_labels)
    X, y, session_ids, ch_picks, rows = load_brainvision_epochs(
        vhdr_files,
        channels=parse_text_list(args.channels),
        labels=labels,
        marker_labels=marker_labels,
        epoch_start_sec=args.epoch_start_sec,
        epoch_sec=args.epoch_sec,
        target_srate=args.target_srate,
    )
    print_config(args, vhdr_files=vhdr_files)
    print("Loaded epochs X={} y={} channels={} trials={}".format(X.shape, y.shape, len(ch_picks), len(rows)))
    print("Class counts:", {labels[class_i]: int(np.sum(y == class_i)) for class_i in range(len(labels))})
    print("Marker to class mapping:", dict(zip(marker_labels, labels)))
    print("Session counts:", {Path(str(vhdr_files[int(session)])).name: int(np.sum(session_ids == session)) for session in np.unique(session_ids)})
    if args.validation == "cross-session":
        print("Data mode: leave one .vhdr file out as the test session.")
    else:
        print("Data mode: combined {} .vhdr files before {}.".format(len(vhdr_files), args.validation))

    if args.validation == "kfold":
        run_kfold_validation(X, y, labels, args)
    elif args.validation == "holdout":
        run_holdout_validation(X, y, labels, args)
    elif args.validation == "cross-session":
        run_cross_session_validation(X, y, session_ids, labels, args, [str(path) for path in vhdr_files])
    elif args.validation == "train-all":
        run_train_all_combined(X, y, labels, args)
    else:
        raise ValueError("Unsupported validation method: {}".format(args.validation))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

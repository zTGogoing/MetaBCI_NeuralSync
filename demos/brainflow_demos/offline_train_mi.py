# -*- coding: utf-8 -*-
"""Offline MI model training from bp_rda_recorder.py NPZ files.

This script belongs to the offline training stage:

    bp_rda_recorder.py -> saved .npz -> offline_train_mi.py -> .joblib model

It does not connect to EEG hardware, does not present a paradigm, and does not
control the online workflow.
"""

import argparse
import csv
import datetime
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from metabci.brainda.online import build_online_decoder  # noqa: E402


# You can fill this in and run the file without command-line arguments.
NPZ_FILE = ""
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "bp_rda"
MODEL_DIR = Path(__file__).resolve().parents[2] / "data" / "models" / "mi"


def parse_channels(value):
    if value is None or str(value).strip() == "":
        return []
    return [item.strip() for item in str(value).split(",") if item.strip()]


def parse_int_list(value):
    if value is None or str(value).strip() == "":
        return []
    return [int(item.strip()) for item in str(value).split(",") if item.strip()]


def parse_optional_float_pair(value):
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in ("none", "off", "false"):
        return None
    parts = [float(item.strip()) for item in text.split(",") if item.strip()]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("expected two comma-separated numbers")
    low, high = parts
    if low <= 0 or high <= low:
        raise argparse.ArgumentTypeError("expected 0 < low < high")
    return (low, high)


def find_latest_npz(data_dir):
    files = sorted(Path(data_dir).glob("*.npz"), key=lambda path: path.stat().st_mtime)
    if not files:
        raise FileNotFoundError("no .npz files found in {}".format(data_dir))
    return files[-1]


def nonzero_trigger_events(trigger):
    trigger = np.asarray(np.rint(trigger), dtype=np.int32)
    samples = np.flatnonzero(trigger)
    if samples.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    return np.column_stack((samples, trigger[samples])).astype(np.int64)


def load_recording(npz_file):
    npz_file = Path(npz_file)
    with np.load(npz_file, allow_pickle=True) as data:
        eeg = np.asarray(data["eeg"], dtype=np.float64)
        trigger = np.asarray(data["trigger"], dtype=np.int32)
        if "events" in data:
            events = np.asarray(data["events"], dtype=np.int64)
        else:
            events = nonzero_trigger_events(trigger)
        srate = float(np.asarray(data["srate"]).ravel()[0])
        channel_names = [str(item) for item in data["channel_names"].tolist()]
    return eeg, trigger, events, srate, channel_names


def resolve_channel_indices(requested, channel_names):
    if not requested:
        return list(range(len(channel_names)))

    name_to_index = {name.upper(): index for index, name in enumerate(channel_names)}
    indices = []
    for item in requested:
        text = str(item).strip()
        if text.lstrip("-").isdigit():
            index = int(text)
            if not 0 <= index < len(channel_names):
                raise ValueError("channel index out of range: {}".format(text))
            indices.append(index)
        else:
            key = text.upper()
            if key not in name_to_index:
                raise ValueError(
                    "unknown channel '{}'; available channels: {}".format(
                        text,
                        ", ".join(channel_names),
                    )
                )
            indices.append(name_to_index[key])
    return indices


def extract_mi_windows(
    eeg,
    events,
    srate,
    labels,
    epoch_start_sec,
    epoch_sec,
    window_sec,
    step_sec,
):
    accepted = set(int(label) for label in labels)
    epoch_start_samples = int(round(epoch_start_sec * srate))
    epoch_samples = max(1, int(round(epoch_sec * srate)))
    window_samples = max(1, int(round(window_sec * srate)))
    step_samples = max(1, int(round(step_sec * srate)))
    if window_samples > epoch_samples:
        raise ValueError("--window-sec cannot be larger than --epoch-sec")

    X = []
    y = []
    trial_ids = []
    rows = []
    trial_id = 0

    for event_sample, label in np.asarray(events, dtype=np.int64):
        label = int(label)
        event_sample = int(event_sample)
        if accepted and label not in accepted:
            continue

        trial_start = event_sample + epoch_start_samples
        trial_stop = trial_start + epoch_samples
        if trial_start < 0 or trial_stop > eeg.shape[0]:
            print(
                "skip event label={} sample={} because epoch [{}, {}) exceeds recording".format(
                    label,
                    event_sample,
                    trial_start,
                    trial_stop,
                )
            )
            continue

        offset = 0
        window_index = 0
        while offset + window_samples <= epoch_samples:
            start = trial_start + offset
            stop = start + window_samples
            X.append(eeg[start:stop].T)
            y.append(label)
            trial_ids.append(trial_id)
            rows.append(
                {
                    "trial_id": trial_id,
                    "window_index": window_index,
                    "label": label,
                    "event_sample": event_sample,
                    "start_sample": start,
                    "stop_sample": stop,
                    "start_sec": start / srate,
                    "stop_sec": stop / srate,
                }
            )
            offset += step_samples
            window_index += 1
        trial_id += 1

    if not X:
        raise RuntimeError("no MI windows extracted; check labels, markers, and epoch settings")

    return (
        np.asarray(X, dtype=np.float64),
        np.asarray(y, dtype=np.int32),
        np.asarray(trial_ids, dtype=np.int32),
        rows,
    )


def split_trials(trial_ids, y, test_size, seed):
    from sklearn.model_selection import train_test_split

    unique_trials = np.unique(trial_ids)
    trial_labels = np.asarray([y[np.flatnonzero(trial_ids == trial)[0]] for trial in unique_trials])
    class_counts = Counter(trial_labels.tolist())
    if len(class_counts) < 2:
        raise RuntimeError("training needs at least two labels; found {}".format(dict(class_counts)))

    stratify = trial_labels if min(class_counts.values()) >= 2 else None
    train_trials, test_trials = train_test_split(
        unique_trials,
        test_size=float(test_size),
        random_state=int(seed),
        stratify=stratify,
    )
    train_mask = np.isin(trial_ids, train_trials)
    test_mask = np.isin(trial_ids, test_trials)
    return train_mask, test_mask, train_trials, test_trials


def predict_labels(decoder, X):
    labels = []
    scores = []
    for window in X:
        prediction = decoder.predict(window)
        labels.append(prediction.label)
        scores.append(prediction.score)
    return np.asarray(labels, dtype=np.int32), scores


def majority_vote(values):
    counts = Counter(int(item) for item in values)
    return counts.most_common(1)[0][0]


def trial_level_accuracy(test_trial_ids, y_true, y_pred):
    grouped_true = {}
    grouped_pred = defaultdict(list)
    for trial_id, truth, pred in zip(test_trial_ids, y_true, y_pred):
        grouped_true[int(trial_id)] = int(truth)
        grouped_pred[int(trial_id)].append(int(pred))

    truth_labels = []
    pred_labels = []
    for trial_id in sorted(grouped_true):
        truth_labels.append(grouped_true[trial_id])
        pred_labels.append(majority_vote(grouped_pred[trial_id]))

    truth_labels = np.asarray(truth_labels, dtype=np.int32)
    pred_labels = np.asarray(pred_labels, dtype=np.int32)
    return float(np.mean(truth_labels == pred_labels)), truth_labels, pred_labels


def save_window_table(path, rows, split_by_trial):
    fieldnames = [
        "split",
        "trial_id",
        "window_index",
        "label",
        "event_sample",
        "start_sample",
        "stop_sample",
        "start_sec",
        "stop_sec",
    ]
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            item = dict(row)
            item["split"] = split_by_trial.get(int(item["trial_id"]), "unused")
            writer.writerow(item)


def train_and_evaluate(args):
    import joblib
    from sklearn.metrics import accuracy_score, confusion_matrix

    configured_npz = args.npz_file or NPZ_FILE
    npz_file = Path(configured_npz) if configured_npz else find_latest_npz(args.data_dir)
    eeg, trigger, events, srate, channel_names = load_recording(npz_file)
    del trigger

    selected_indices = resolve_channel_indices(parse_channels(args.channels), channel_names)
    selected_names = [channel_names[index] for index in selected_indices]
    labels = parse_int_list(args.labels)

    X, y, trial_ids, window_rows = extract_mi_windows(
        eeg=eeg[:, selected_indices],
        events=events,
        srate=srate,
        labels=labels,
        epoch_start_sec=args.epoch_start,
        epoch_sec=args.epoch_sec,
        window_sec=args.window_sec,
        step_sec=args.step_sec,
    )

    train_mask, test_mask, train_trials, test_trials = split_trials(
        trial_ids=trial_ids,
        y=y,
        test_size=args.test_size,
        seed=args.seed,
    )

    eval_decoder = build_online_decoder(
        kind=args.decoder_kind,
        srate=srate,
        channel_names=selected_names,
        bandpass=args.decoder_bandpass,
        notch=args.decoder_notch,
    )
    eval_decoder.fit(X[train_mask], y[train_mask])
    y_pred, scores = predict_labels(eval_decoder, X[test_mask])

    window_accuracy = float(accuracy_score(y[test_mask], y_pred))
    trial_accuracy, trial_truth, trial_pred = trial_level_accuracy(
        trial_ids[test_mask],
        y[test_mask],
        y_pred,
    )
    class_labels = sorted(np.unique(y).astype(int).tolist())
    cm_window = confusion_matrix(y[test_mask], y_pred, labels=class_labels)
    cm_trial = confusion_matrix(trial_truth, trial_pred, labels=class_labels)

    final_decoder = build_online_decoder(
        kind=args.decoder_kind,
        srate=srate,
        channel_names=selected_names,
        bandpass=args.decoder_bandpass,
        notch=args.decoder_notch,
    )
    final_decoder.fit(X, y)

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = (
        Path(args.model_path)
        if args.model_path
        else model_dir / "{}_{}_{}.joblib".format(npz_file.stem, args.decoder_kind, stamp)
    )
    report_path = model_path.with_suffix(".json")
    windows_path = model_path.with_name("{}_windows.csv".format(model_path.stem))

    joblib.dump(final_decoder, model_path)

    split_by_trial = {int(trial): "train" for trial in train_trials}
    split_by_trial.update({int(trial): "test" for trial in test_trials})
    save_window_table(windows_path, window_rows, split_by_trial)

    report = {
        "npz_file": str(npz_file),
        "model_path": str(model_path),
        "windows_path": str(windows_path),
        "decoder_kind": args.decoder_kind,
        "srate": srate,
        "channels": selected_names,
        "labels": class_labels,
        "epoch_start_sec": args.epoch_start,
        "epoch_sec": args.epoch_sec,
        "window_sec": args.window_sec,
        "step_sec": args.step_sec,
        "n_trials": int(len(np.unique(trial_ids))),
        "n_train_trials": int(len(train_trials)),
        "n_test_trials": int(len(test_trials)),
        "n_windows": int(len(X)),
        "n_train_windows": int(np.count_nonzero(train_mask)),
        "n_test_windows": int(np.count_nonzero(test_mask)),
        "window_accuracy": window_accuracy,
        "trial_accuracy": trial_accuracy,
        "window_confusion_matrix": cm_window.tolist(),
        "trial_confusion_matrix": cm_trial.tolist(),
        "test_scores": [None if score is None else float(score) for score in scores],
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Loaded NPZ: {}".format(npz_file))
    print("EEG shape: {}".format(eeg.shape))
    print("Sampling rate: {:.3f} Hz".format(srate))
    print("Channels: {}".format(selected_names))
    print("Accepted labels: {}".format(class_labels))
    print("Extracted windows: X={} y={} trials={}".format(X.shape, y.shape, len(np.unique(trial_ids))))
    print("Train/test trials: {}/{}".format(len(train_trials), len(test_trials)))
    print("Window accuracy: {:.3f}".format(window_accuracy))
    print("Trial majority-vote accuracy: {:.3f}".format(trial_accuracy))
    print("Window confusion matrix labels {}: {}".format(class_labels, cm_window.tolist()))
    print("Trial confusion matrix labels {}: {}".format(class_labels, cm_trial.tolist()))
    print("Saved final model trained on all windows: {}".format(model_path))
    print("Saved report: {}".format(report_path))
    print("Saved window table: {}".format(windows_path))


def make_parser():
    parser = argparse.ArgumentParser(
        description="Train an offline MI decoder from bp_rda_recorder.py NPZ data."
    )
    parser.add_argument("--npz-file", default=None, help="recording .npz; default uses NPZ_FILE or latest in --data-dir")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--model-dir", default=str(MODEL_DIR))
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--channels", default="C3,CZ,C4")
    parser.add_argument("--labels", default="1,2")
    parser.add_argument("--epoch-start", type=float, default=0.0, help="seconds after marker to start epoch")
    parser.add_argument("--epoch-sec", type=float, default=4.0)
    parser.add_argument("--window-sec", type=float, default=1.0)
    parser.add_argument("--step-sec", type=float, default=1.0)
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=20260701)
    parser.add_argument(
        "--decoder-kind",
        choices=["csp_lda", "bandpower_mi"],
        default="csp_lda",
        help="decoder implemented in metabci.brainda.online",
    )
    parser.add_argument(
        "--decoder-bandpass",
        type=parse_optional_float_pair,
        default=(8.0, 30.0),
        help='decoder bandpass, for example "8,30"; use "none" to disable',
    )
    parser.add_argument(
        "--decoder-notch",
        type=parse_optional_float_pair,
        default=None,
        help='optional bandstop, for example "48,52"; use "none" to disable',
    )
    return parser


if __name__ == "__main__":
    train_and_evaluate(make_parser().parse_args())

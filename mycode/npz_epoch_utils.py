from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
from scipy import signal


def parse_labels(value):
    if isinstance(value, str):
        return [int(item.strip()) for item in value.split(",") if item.strip()]
    return [int(item) for item in value]


def find_latest_npz(data_dir):
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob("*.npz"), key=lambda path: path.stat().st_mtime)
    if not files:
        raise FileNotFoundError("No .npz files found in {}".format(data_dir))
    return files[-1]


def load_npz_recording(npz_file):
    npz_file = Path(npz_file)
    with np.load(npz_file, allow_pickle=True) as data:
        eeg = np.asarray(data["eeg"], dtype=np.float64)
        trigger = np.asarray(data["trigger"], dtype=np.int32) if "trigger" in data else None
        if "events" in data:
            events = np.asarray(data["events"], dtype=np.int64)
        elif trigger is not None:
            samples = np.flatnonzero(np.rint(trigger).astype(np.int32))
            events = np.column_stack((samples, trigger[samples])).astype(np.int64)
        else:
            events = np.empty((0, 2), dtype=np.int64)

        srate = float(np.asarray(data["srate"]).ravel()[0])
        if "channel_names" in data:
            channel_names = [str(item) for item in np.asarray(data["channel_names"]).ravel().tolist()]
        else:
            channel_names = ["CH{}".format(index + 1) for index in range(eeg.shape[1])]

    if events.ndim != 2 or events.shape[1] < 2:
        events = np.empty((0, 2), dtype=np.int64)
    events = events[:, :2].astype(np.int64)
    return {
        "npz_file": str(npz_file),
        "eeg": eeg,
        "trigger": trigger,
        "events": events,
        "srate": srate,
        "channel_names": channel_names,
    }


def _channel_key(name):
    return str(name).strip().upper()


def resolve_channels(channel_names, requested_channels):
    if requested_channels is None or len(requested_channels) == 0:
        return list(range(len(channel_names))), list(channel_names)

    requested_channels = [str(item).strip() for item in requested_channels if str(item).strip()]
    if all(item.lstrip("-").isdigit() for item in requested_channels):
        indices = [int(item) for item in requested_channels]
        bad = [index for index in indices if index < 0 or index >= len(channel_names)]
        if bad:
            raise ValueError("Channel indices out of range: {}".format(bad))
        return indices, [channel_names[index] for index in indices]

    name_to_index = {_channel_key(name): index for index, name in enumerate(channel_names)}
    found = []
    missing = []
    for name in requested_channels:
        key = _channel_key(name)
        if key in name_to_index:
            found.append(name_to_index[key])
        else:
            missing.append(name)
    if not found:
        raise ValueError(
            "None of the requested channels were found. requested={} available_preview={}".format(
                requested_channels,
                channel_names[:20],
            )
        )
    if missing:
        print("Warning: missing channels ignored: {}".format(missing))
    return found, [channel_names[index] for index in found]


def dedupe_events(events, srate, min_gap_sec=0.2):
    events = np.asarray(events, dtype=np.int64)
    if events.size == 0:
        return events.reshape(0, 2)
    min_gap_samples = max(1, int(round(float(min_gap_sec) * float(srate))))
    kept = []
    last_by_label = {}
    for sample, label in events[:, :2]:
        sample = int(sample)
        label = int(label)
        last = last_by_label.get(label)
        if last is not None and sample - last < min_gap_samples:
            continue
        kept.append((sample, label))
        last_by_label[label] = sample
    return np.asarray(kept, dtype=np.int64).reshape(-1, 2)


def extract_epochs_from_npz(
    npz_file,
    labels,
    channels,
    epoch_start_sec=0.0,
    epoch_sec=4.0,
    target_srate=250.0,
    dedupe_sec=0.2,
):
    labels = parse_labels(labels)
    label_to_class = {int(label): index for index, label in enumerate(labels)}
    rec = load_npz_recording(npz_file)
    eeg = rec["eeg"]
    srate = float(rec["srate"])
    channel_indices, selected_channels = resolve_channels(rec["channel_names"], channels)
    events = dedupe_events(rec["events"], srate=srate, min_gap_sec=dedupe_sec)

    start_offset = int(round(float(epoch_start_sec) * srate))
    input_samples = int(round(float(epoch_sec) * srate))
    output_srate = float(target_srate or srate)
    output_samples = int(round(float(epoch_sec) * output_srate))

    X = []
    y = []
    rows = []
    skipped = 0
    for sample, label in events:
        label = int(label)
        if label not in label_to_class:
            continue
        start = int(sample) + start_offset
        end = start + input_samples
        if start < 0 or end > eeg.shape[0]:
            skipped += 1
            continue
        epoch = eeg[start:end, channel_indices].T
        if abs(output_srate - srate) > 1e-6:
            epoch = signal.resample(epoch, output_samples, axis=-1)
        X.append(epoch.astype(np.float64, copy=False))
        y.append(label_to_class[label])
        rows.append(
            {
                "sample": int(sample),
                "time_sec": float(sample) / srate,
                "label": label,
                "class_index": int(label_to_class[label]),
            }
        )

    if not X:
        raise RuntimeError(
            "No epochs extracted from {}. Need labels {}; available labels {}".format(
                npz_file,
                labels,
                sorted(set(events[:, 1].astype(int).tolist())) if events.size else [],
            )
        )

    X = np.stack(X, axis=0)
    y = np.asarray(y, dtype=np.int64)
    meta = {
        "npz_file": str(Path(npz_file).resolve()),
        "input_srate": srate,
        "target_srate": output_srate,
        "epoch_start_sec": float(epoch_start_sec),
        "epoch_sec": float(epoch_sec),
        "labels": labels,
        "label_to_class": label_to_class,
        "class_to_label": {index: label for label, index in label_to_class.items()},
        "channel_indices": channel_indices,
        "channels": selected_channels,
        "events_total": int(events.shape[0]),
        "epochs_total": int(len(y)),
        "skipped_out_of_range": int(skipped),
        "class_counts": dict(Counter(y.tolist())),
        "label_counts": dict(Counter([row["label"] for row in rows])),
        "rows": rows,
    }
    return X, y, meta


def print_epoch_summary(title, X, y, meta):
    print("{} NPZ: {}".format(title, meta["npz_file"]))
    print("{} labels: {}".format(title, meta["labels"]))
    print("{} label_to_class: {}".format(title, meta["label_to_class"]))
    print("{} X shape: {} y shape: {}".format(title, X.shape, y.shape))
    print(
        "{} srate: input {:.3f} Hz -> target {:.3f} Hz".format(
            title,
            float(meta["input_srate"]),
            float(meta["target_srate"]),
        )
    )
    print("{} channels: {}".format(title, meta["channels"]))
    print("{} label_counts: {}".format(title, meta["label_counts"]))
    if meta.get("skipped_out_of_range"):
        print("{} skipped_out_of_range: {}".format(title, meta["skipped_out_of_range"]))

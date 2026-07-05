# -*- coding: utf-8 -*-
"""Example: load five subjects from the local SelfMI dataset."""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path
from typing import List, Optional

import mne

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from metabci.brainda.datasets import SelfMI  # noqa: E402


MI_LABELS = (1, 2, 3, 4)
DEFAULT_DATA_DIR = PROJECT_ROOT / "metabci" / "brainda" / "datasets" / "Self_Dataset"


def parse_subjects(text: str) -> List[int]:
    subjects = [int(item.strip()) for item in text.split(",") if item.strip()]
    if not subjects:
        raise argparse.ArgumentTypeError("subjects cannot be empty")
    return subjects


def marker_label(name: object) -> Optional[int]:
    match = re.search(r"S\s*(\d+)$", str(name))
    return int(match.group(1)) if match else None


def mi_event_counts(raw: mne.io.BaseRaw) -> Counter:
    events, event_id = mne.events_from_annotations(raw, verbose=False)
    code_to_name = {int(code): str(name) for name, code in event_id.items()}

    counts: Counter = Counter()
    for _, _, code in events:
        label = marker_label(code_to_name.get(int(code), ""))
        if label in MI_LABELS:
            counts[label] += 1
    return counts


def format_counts(counts: Counter) -> str:
    return ", ".join("S{}={}".format(label, int(counts.get(label, 0))) for label in MI_LABELS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Load local SelfMI BrainVision data for 5 subjects.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--subjects", type=parse_subjects, default=parse_subjects("1,2,3,4,5"))
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Load all EEG samples into memory. Default keeps MNE lazy loading to save RAM.",
    )
    args = parser.parse_args()

    dataset = SelfMI(data_dir=args.data_dir, preload=args.preload)
    print("Dataset:", dataset.dataset_code)
    print("Data dir:", dataset._resolve_data_dir())
    print("Subjects requested:", args.subjects)
    print("Preload:", dataset.preload)
    print()

    data = dataset.get_data(subjects=args.subjects, verbose=False)

    total_sessions = 0
    total_runs = 0
    total_counts: Counter = Counter()

    for subject, sessions in data.items():
        subject_counts: Counter = Counter()
        subject_runs = 0

        print("Subject S{:02d}".format(int(subject)))
        for session_name, runs in sessions.items():
            total_sessions += 1
            for run_name, raw in runs.items():
                total_runs += 1
                subject_runs += 1
                counts = mi_event_counts(raw)
                subject_counts.update(counts)

                duration = raw.n_times / float(raw.info["sfreq"])
                print(
                    "  {} / {}: channels={}, sfreq={:.1f} Hz, duration={:.1f}s, MI events [{}]".format(
                        session_name,
                        run_name,
                        len(raw.ch_names),
                        float(raw.info["sfreq"]),
                        duration,
                        format_counts(counts),
                    )
                )

        total_counts.update(subject_counts)
        print(
            "  Summary: runs={}, total MI events={}, label counts [{}]".format(
                subject_runs,
                sum(subject_counts.values()),
                format_counts(subject_counts),
            )
        )
        print()

    expected_subjects = set(range(1, 6))
    loaded_subjects = set(int(subject) for subject in data.keys())
    if loaded_subjects != expected_subjects:
        raise RuntimeError(
            "Expected subjects {}, but loaded {}".format(
                sorted(expected_subjects),
                sorted(loaded_subjects),
            )
        )

    print(
        "SUCCESS: loaded {} subjects, {} sessions, {} runs. Total MI events: {} [{}]".format(
            len(data),
            total_sessions,
            total_runs,
            sum(total_counts.values()),
            format_counts(total_counts),
        )
    )


if __name__ == "__main__":
    main()

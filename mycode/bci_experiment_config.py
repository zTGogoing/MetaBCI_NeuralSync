# -*- coding: utf-8 -*-
"""Shared constants for the formal EEG experiment.

Keep offline training and online decoding on the same sampling rate, window
length, and channel order.
"""

FORMAL_EEG_SRATE = 250.0
DECODE_WINDOW_SEC = 1.0
DECODE_STEP_SEC = 1.0
DECODE_WINDOW_SAMPLES = int(round(FORMAL_EEG_SRATE * DECODE_WINDOW_SEC))

FORMAL_EEG_CHANNELS_61 = [
    "Fp1", "Fpz", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "FC5", "FC1", "FC2", "FC6",
    "T7", "C3", "Cz", "C4", "T8",
    "CP5", "CP1", "CP2", "CP6",
    "P7", "P3", "Pz", "P4", "P8",
    "POz", "O1", "O2",
    "AF7", "AF3", "AF4", "AF8",
    "F5", "F1", "F2", "F6",
    "FC3", "FCz", "FC4",
    "C5", "C1", "C2", "C6",
    "CP3", "CP4",
    "P5", "P1", "P2", "P6",
    "PO5", "PO3", "PO4", "PO6",
    "FT7", "FT8", "TP7", "TP8",
    "PO7", "PO8", "Oz",
]

FORMAL_EEG_CHANNELS_CSV = ",".join(FORMAL_EEG_CHANNELS_61)

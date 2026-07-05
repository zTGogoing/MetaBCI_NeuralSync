# -*- coding: utf-8 -*-
"""Local self-recorded four-class MI dataset."""
from pathlib import Path
from typing import Dict, List, Optional, Union

from mne.channels import make_standard_montage
from mne.io import Raw, read_raw_brainvision

from .base import BaseDataset
from ..utils.channels import upper_ch_names


class SelfMI(BaseDataset):
    """Self-recorded BrainVision motor imagery dataset.

    The default data directory is the ``Self_Dataset`` folder placed beside
    this file. Each ``.vhdr`` file is exposed as one session with one run.
    """

    _EVENTS = {
        "forward": (1, (0, 4)),
        "backward": (2, (0, 4)),
        "left": (3, (0, 4)),
        "right": (4, (0, 4)),
    }

    _CHANNELS = [
        "FP1", "FPZ", "FP2", "F7", "F3", "FZ", "F4", "F8",
        "FC5", "FC1", "FC2", "FC6", "M1", "T7", "C3", "CZ",
        "C4", "T8", "M2", "CP5", "CP1", "CP2", "CP6", "P7",
        "P3", "PZ", "P4", "P8", "POZ", "O1", "O2", "AF7",
        "AF3", "AF4", "AF8", "F5", "F1", "F2", "F6", "FC3",
        "FCZ", "FC4", "C5", "C1", "C2", "C6", "CP3", "CP4",
        "P5", "P1", "P2", "P6", "PO5", "PO3", "PO4", "PO6",
        "FT7", "FT8", "TP7", "TP8", "PO7", "PO8", "OZ", "65",
        "66", "67", "68",
    ]

    def __init__(
        self,
        data_dir: Optional[Union[str, Path]] = None,
        preload: bool = False,
    ):
        self.data_dir = Path(data_dir) if data_dir is not None else Path(__file__).with_name("Self_Dataset")
        self.preload = bool(preload)
        super().__init__(
            dataset_code="self_mi",
            subjects=list(range(1, 6)),
            events=self._EVENTS,
            channels=self._CHANNELS,
            srate=1000,
            paradigm="imagery",
        )

    def _resolve_data_dir(self, path: Optional[Union[str, Path]] = None) -> Path:
        data_dir = Path(path) if path is not None else self.data_dir
        if data_dir.name != "Self_Dataset" and (data_dir / "Self_Dataset").exists():
            data_dir = data_dir / "Self_Dataset"
        return data_dir

    def data_path(
        self,
        subject: Union[str, int],
        path: Optional[Union[str, Path]] = None,
        force_update: bool = False,
        update_path: Optional[bool] = None,
        proxies: Optional[Dict[str, str]] = None,
        verbose: Optional[Union[bool, str, int]] = None,
    ) -> List[List[Union[str, Path]]]:
        if subject not in self.subjects:
            raise ValueError("Invalid subject id")

        data_dir = self._resolve_data_dir(path)
        subject_dir = data_dir / "S{:02d}".format(int(subject))
        if not subject_dir.exists():
            raise FileNotFoundError("Subject folder not found: {}".format(subject_dir))

        vhdr_files = sorted(subject_dir.glob("*.vhdr"))
        if not vhdr_files:
            raise FileNotFoundError("No .vhdr files found in {}".format(subject_dir))

        return [[vhdr_file] for vhdr_file in vhdr_files]

    def _get_single_subject_data(
        self,
        subject: Union[str, int],
        verbose: Optional[Union[bool, str, int]] = None,
    ) -> Dict[str, Dict[str, Raw]]:
        dests = self.data_path(subject)
        montage = make_standard_montage("standard_1005")
        montage.rename_channels({name: name.upper() for name in montage.ch_names})

        sessions = {}
        for isess, run_dests in enumerate(dests):
            runs = {}
            for irun, run_file in enumerate(run_dests):
                raw = read_raw_brainvision(run_file, preload=self.preload, verbose=verbose)
                raw = upper_ch_names(raw)

                misc_channels = {
                    ch_name: "misc"
                    for ch_name in ("65", "66", "67", "68")
                    if ch_name in raw.ch_names
                }
                if misc_channels:
                    raw.set_channel_types(misc_channels, verbose=verbose)

                raw.set_montage(montage, on_missing="ignore", verbose=verbose)
                runs["run_{:d}".format(irun)] = raw

            sessions["session_{:d}".format(isess)] = runs
        return sessions

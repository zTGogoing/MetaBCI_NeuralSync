import os
from pathlib import Path

import numpy as np
from psychopy import core, data, event, monitors, visual

from metabci.brainstim.framework import Experiment
from metabci.brainstim.utils import NeuroScanPort, NeuraclePort


# ==================== BP Marker Port Config ====================


BP_MARKER_PORT = "COM6"
BP_MARKER_DEVICE_TYPE = "BrainProducts"
BP_MARKER_BAUDRATE = 115200


class BrainProductsPort:
    """Serial byte marker port for Brain Products trigger input."""

    def __init__(self, port_addr, baudrate=115200):
        import serial

        self.port = serial.Serial(port=port_addr, baudrate=baudrate)
        self.setData(0)

    def setData(self, label):
        self.port.write(bytes([int(label)]))


def make_marker_port(port_addr, device_type, baudrate=115200):
    if os.environ.get("METABCI_VISUAL_ONLY_MARKERS") == "1":
        print("METABCI_VISUAL_ONLY_MARKERS=1, marker port disabled for visual-only simulation.")
        return None
    if not port_addr:
        return None
    if device_type in ("BrainProducts", "BP"):
        return BrainProductsPort(port_addr, baudrate=baudrate)
    if device_type == "NeuroScan":
        return NeuroScanPort(port_addr, use_serial=True, baudrate=baudrate)
    if device_type == "Neuracle":
        return NeuraclePort(port_addr, baudrate=baudrate)
    raise KeyError("Unknown device type: {}".format(device_type))


# ==================== Paradigm Routines ====================


def offline_mi_paradigm(
    win,
    tasks,
    trials_per_class,
    rest_state_time,
    prepare_time,
    cue_time,
    task_time,
    rest_time,
    baseline_marker=100,
    marker_reset=0,
    port_addr=None,
    device_type="BrainProducts",
    marker_baudrate=115200,
    image_size=(420, 420),
    enable_caa_targets=False,
):
    """Run image-cued offline MI or CAA-MI."""

    fps = int(np.rint(win.getActualFrameRate(nIdentical=20, nWarmUpFrames=20) or 60))
    marker_port = make_marker_port(port_addr, device_type, marker_baudrate)

    fixation = visual.TextStim(
        win,
        text="+",
        pos=(0, 35),
        height=192,
        color=[1, 1, 1],
        bold=True,
    )
    prepare_text = visual.TextStim(
        win,
        text="Ready",
        pos=(0, -210),
        height=46,
        color=[0.5, 0.5, 0.5],
    )
    rest_text = visual.TextStim(
        win,
        text="REST",
        pos=(0, 0),
        height=96,
        color=[1, 1, 1],
        bold=True,
    )
    progress_text = visual.TextStim(
        win,
        text="",
        pos=(0, -460),
        height=30,
        color=[0.35, 0.35, 0.35],
    )
    end_text = visual.TextStim(
        win,
        text="Finished",
        pos=(0, 0),
        height=72,
        color=[1, 1, 1],
        bold=True,
    )
    cue_stimuli = {
        task["name"]: visual.ImageStim(
            win,
            image=str(task["image"]),
            pos=(0, 20),
            size=image_size,
            units="pix",
        )
        for task in tasks
    }
    target_positions = {
        "up": (0, 330),
        "down": (0, -330),
        "left": (-560, 0),
        "right": (560, 0),
    }
    target_outlines, target_fills = {}, {}
    if enable_caa_targets:
        target_outlines = {
            name: visual.Rect(
                win,
                width=86,
                height=86,
                pos=pos,
                lineColor=[1, 1, 1],
                fillColor=None,
                lineWidth=4,
                units="pix",
            )
            for name, pos in target_positions.items()
        }
        target_fills = {
            name: visual.Rect(
                win,
                width=74,
                height=74,
                pos=pos,
                lineColor=[1, 1, 1],
                fillColor=[1, 1, 1],
                lineWidth=1,
                units="pix",
            )
            for name, pos in target_positions.items()
        }

    def check_exit():
        if event.getKeys(["q", "escape"]):
            if marker_port:
                marker_port.setData(marker_reset)
            core.quit()

    # Baseline acquisition: keep fixation so the subject stays attentive.
    for frame_i in range(int(round(rest_state_time * fps))):
        check_exit()
        fixation.draw()
        if frame_i == 0 and marker_port:
            win.callOnFlip(marker_port.setData, baseline_marker)
        win.flip()

    trials = data.TrialHandler(
        tasks,
        trials_per_class,
        name="offline_mi",
        method="random",
    )
    total_trials = len(tasks) * trials_per_class

    for trial_i, trial in enumerate(trials, start=1):
        progress_text.text = f"Trial {trial_i}/{total_trials}"

        for _ in range(int(round(prepare_time * fps))):
            check_exit()
            fixation.draw()
            prepare_text.draw()
            progress_text.draw()
            win.flip()

        cue_stimulus = cue_stimuli[trial["name"]]
        for _ in range(int(round(cue_time * fps))):
            check_exit()
            cue_stimulus.draw()
            progress_text.draw()
            win.flip()

        for frame_i in range(int(round(task_time * fps))):
            check_exit()
            if enable_caa_targets:
                fixation.draw()
                target_fills[trial["target"]].draw()
                for target_outline in target_outlines.values():
                    target_outline.draw()
            else:
                cue_stimulus.draw()
            progress_text.draw()
            if frame_i == 0 and marker_port:
                win.callOnFlip(marker_port.setData, trial["label"])
            win.flip()

        # Inter-trial rest: no fixation, allowing brief relaxation/movement.
        for frame_i in range(int(round(rest_time * fps))):
            check_exit()
            rest_text.draw()
            progress_text.draw()
            if frame_i == 0 and marker_port:
                win.callOnFlip(marker_port.setData, marker_reset)
            win.flip()

    for _ in range(int(round(2 * fps))):
        check_exit()
        end_text.draw()
        win.flip()


def offline_ssvep_paradigm(
    win,
    tasks,
    trials_per_class,
    rest_state_time,
    prepare_time,
    task_time,
    rest_time,
    baseline_marker=100,
    marker_reset=0,
    port_addr=None,
    device_type="BrainProducts",
    marker_baudrate=115200,
):
    """Run two-class offline SSVEP with a flickering central fixation cross."""

    fps = int(np.rint(win.getActualFrameRate(nIdentical=20, nWarmUpFrames=20) or 60))
    marker_port = make_marker_port(port_addr, device_type, marker_baudrate)

    fixation = visual.TextStim(
        win,
        text="+",
        pos=(0, 35),
        height=192,
        color=[1, 1, 1],
        bold=True,
    )
    prepare_text = visual.TextStim(
        win,
        text="Ready",
        pos=(0, -210),
        height=46,
        color=[0.5, 0.5, 0.5],
    )
    rest_text = visual.TextStim(
        win,
        text="REST",
        pos=(0, 0),
        height=96,
        color=[1, 1, 1],
        bold=True,
    )
    progress_text = visual.TextStim(
        win,
        text="",
        pos=(0, -460),
        height=30,
        color=[0.35, 0.35, 0.35],
    )
    end_text = visual.TextStim(
        win,
        text="Finished",
        pos=(0, 0),
        height=72,
        color=[1, 1, 1],
        bold=True,
    )
    flicker_cross = visual.TextStim(
        win,
        text="+",
        pos=(0, 0),
        height=320,
        color=[1, 1, 1],
        bold=True,
    )

    def check_exit():
        if event.getKeys(["q", "escape"]):
            if marker_port:
                marker_port.setData(marker_reset)
            core.quit()

    for frame_i in range(int(round(rest_state_time * fps))):
        check_exit()
        fixation.draw()
        if frame_i == 0 and marker_port:
            win.callOnFlip(marker_port.setData, baseline_marker)
        win.flip()

    trials = data.TrialHandler(
        tasks,
        trials_per_class,
        name="offline_ssvep",
        method="random",
    )
    total_trials = len(tasks) * trials_per_class

    for trial_i, trial in enumerate(trials, start=1):
        progress_text.text = f"Trial {trial_i}/{total_trials}"

        for _ in range(int(round(prepare_time * fps))):
            check_exit()
            fixation.draw()
            prepare_text.draw()
            progress_text.draw()
            win.flip()

        freq = trial["freq"]
        for frame_i in range(int(round(task_time * fps))):
            check_exit()
            if np.sin(2 * np.pi * freq * frame_i / fps) >= 0:
                flicker_cross.draw()
            progress_text.draw()
            if frame_i == 0 and marker_port:
                win.callOnFlip(marker_port.setData, trial["label"])
            win.flip()

        for frame_i in range(int(round(rest_time * fps))):
            check_exit()
            rest_text.draw()
            progress_text.draw()
            if frame_i == 0 and marker_port:
                win.callOnFlip(marker_port.setData, marker_reset)
            win.flip()

    for _ in range(int(round(2 * fps))):
        check_exit()
        end_text.draw()
        win.flip()


if __name__ == "__main__":
    # ==================== Window Settings ====================

    figure_dir = Path(__file__).resolve().parent / "figures"
    win_size = np.array([1920, 1080])
    bg_color_warm = np.array([-1, -1, -1])

    mon = monitors.Monitor(
        name="primary_monitor",
        width=59.6,
        distance=60,
        verbose=False,
    )
    mon.setSizePix(win_size)
    mon.save()

    ex = Experiment(
        monitor=mon,
        bg_color_warm=bg_color_warm,
        screen_id=0,
        win_size=win_size,
        is_fullscr=False,
        record_frames=False,
        disable_gc=False,
        process_priority="normal",
        use_fbo=False,
    )

    # ==================== Task Definitions ====================

    mi_tasks = [
        {"label": 1, "name": "forward", "image": figure_dir / "mi_forward.png"},
        {"label": 2, "name": "backward", "image": figure_dir / "mi_backward.png"},
        {"label": 3, "name": "left", "image": figure_dir / "mi_left.png"},
        {"label": 4, "name": "right", "image": figure_dir / "mi_right.png"},
    ]
    caa_mi_tasks = [
        {
            "label": 1,
            "name": "forward",
            "target": "up",
            "image": figure_dir / "mi_forward.png",
        },
        {
            "label": 2,
            "name": "backward",
            "target": "down",
            "image": figure_dir / "mi_backward.png",
        },
        {
            "label": 3,
            "name": "left",
            "target": "left",
            "image": figure_dir / "mi_left.png",
        },
        {
            "label": 4,
            "name": "right",
            "target": "right",
            "image": figure_dir / "mi_right.png",
        },
    ]
    ssvep_tasks = [
        {"label": 12, "name": "12Hz", "freq": 12},
        {"label": 15, "name": "15Hz", "freq": 15},
    ]

    """
    Offline MI
    """
    trials_per_class = 50
    rest_state_time = 30
    prepare_time = 1
    cue_time = 0
    task_time = 1
    rest_time = 1
    baseline_marker = 100
    marker_reset = 0
    port_addr = BP_MARKER_PORT
    device_type = BP_MARKER_DEVICE_TYPE
    marker_baudrate = BP_MARKER_BAUDRATE

    ex.register_paradigm(
        "offline MI",
        offline_mi_paradigm,
        tasks=mi_tasks,
        trials_per_class=trials_per_class,
        rest_state_time=rest_state_time,
        prepare_time=prepare_time,
        cue_time=cue_time,
        task_time=task_time,
        rest_time=rest_time,
        baseline_marker=baseline_marker,
        marker_reset=marker_reset,
        port_addr=port_addr,
        device_type=device_type,
        marker_baudrate=marker_baudrate,
        enable_caa_targets=False,
    )

    """
    CAA-MI
    """
    caa_trials_per_class = 20
    caa_rest_state_time = 30
    caa_prepare_time = 1
    caa_cue_time = 1
    caa_task_time = 4
    caa_rest_time = 2
    caa_baseline_marker = 100
    caa_marker_reset = 0
    caa_port_addr = BP_MARKER_PORT
    caa_device_type = BP_MARKER_DEVICE_TYPE
    caa_marker_baudrate = BP_MARKER_BAUDRATE

    ex.register_paradigm(
        "CAA-MI",
        offline_mi_paradigm,
        tasks=caa_mi_tasks,
        trials_per_class=caa_trials_per_class,
        rest_state_time=caa_rest_state_time,
        prepare_time=caa_prepare_time,
        cue_time=caa_cue_time,
        task_time=caa_task_time,
        rest_time=caa_rest_time,
        baseline_marker=caa_baseline_marker,
        marker_reset=caa_marker_reset,
        port_addr=caa_port_addr,
        device_type=caa_device_type,
        marker_baudrate=caa_marker_baudrate,
        enable_caa_targets=True,
    )

    """
    Offline SSVEP
    """
    ssvep_trials_per_class = 40                                                                 
    ssvep_rest_state_time = 30
    ssvep_prepare_time = 1
    ssvep_task_time = 4
    ssvep_rest_time = 2
    ssvep_baseline_marker = 100
    ssvep_marker_reset = 0
    ssvep_port_addr = BP_MARKER_PORT
    ssvep_device_type = BP_MARKER_DEVICE_TYPE
    ssvep_marker_baudrate = BP_MARKER_BAUDRATE

    ex.register_paradigm(
        "offline SSVEP",
        offline_ssvep_paradigm,
        tasks=ssvep_tasks,
        trials_per_class=ssvep_trials_per_class,
        rest_state_time=ssvep_rest_state_time,
        prepare_time=ssvep_prepare_time,
        task_time=ssvep_task_time,
        rest_time=ssvep_rest_time,
        baseline_marker=ssvep_baseline_marker,
        marker_reset=ssvep_marker_reset,
        port_addr=ssvep_port_addr,
        device_type=ssvep_device_type,
        marker_baudrate=ssvep_marker_baudrate,
    )
    ex.run()

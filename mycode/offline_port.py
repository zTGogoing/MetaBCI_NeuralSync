from pathlib import Path

import numpy as np
from psychopy import core, data, event, monitors, visual

from metabci.brainstim.framework import Experiment
from metabci.brainstim.utils import NeuroScanPort, NeuraclePort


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
    device_type="NeuroScan",
    image_size=(420, 420),
    enable_caa_targets=False,
):
    """Run image-cued offline MI or CAA-MI."""

    fps = int(np.rint(win.getActualFrameRate(nIdentical=20, nWarmUpFrames=20) or 60))
    if device_type == "NeuroScan":
        marker_port = NeuroScanPort(port_addr, use_serial=True) if port_addr else None
    elif device_type == "Neuracle":
        marker_port = NeuraclePort(port_addr) if port_addr else None
    else:
        raise KeyError("Unknown device type: {}".format(device_type))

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
    device_type="NeuroScan",
):
    """Run three-class offline SSVEP with a central flickering square.

    Labels:
        5 = 12 Hz stimulus
        6 = 15 Hz stimulus
        7 = no-stimulus task period
    """

    fps = int(np.rint(win.getActualFrameRate(nIdentical=20, nWarmUpFrames=20) or 60))
    if device_type == "NeuroScan":
        marker_port = NeuroScanPort(port_addr, use_serial=True) if port_addr else None
    elif device_type == "Neuracle":
        marker_port = NeuraclePort(port_addr) if port_addr else None
    else:
        raise KeyError("Unknown device type: {}".format(device_type))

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
    flicker_square = visual.Rect(
        win,
        width=110,
        height=110,
        pos=(0, 0),
        lineColor=[1, 1, 1],
        fillColor=[1, 1, 1],
        lineWidth=2,
        units="pix",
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

        freq = trial.get("freq")
        show_stimulus = freq is not None and float(freq) > 0
        for frame_i in range(int(round(task_time * fps))):
            check_exit()
            if not show_stimulus:
                flicker_square.draw()
            elif np.sin(2 * np.pi * float(freq) * frame_i / fps) >= 0:
                flicker_square.draw()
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


def offline_mi_ssvep_paradigm(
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
    device_type="NeuroScan",
):
    """Run four-class MI with direction-specific SSVEP arrow cues."""

    fps = int(np.rint(win.getActualFrameRate(nIdentical=20, nWarmUpFrames=20) or 60))
    if device_type == "NeuroScan":
        marker_port = NeuroScanPort(port_addr, use_serial=True) if port_addr else None
    elif device_type == "Neuracle":
        marker_port = NeuraclePort(port_addr) if port_addr else None
    else:
        raise KeyError("Unknown device type: {}".format(device_type))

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
    arrow_vertices = {
        "up": [(-55, -85), (55, -85), (55, 20), (105, 20), (0, 115), (-105, 20), (-55, 20)],
        "down": [(-55, 85), (55, 85), (55, -20), (105, -20), (0, -115), (-105, -20), (-55, -20)],
        "left": [(85, -55), (85, 55), (-20, 55), (-20, 105), (-115, 0), (-20, -105), (-20, -55)],
        "right": [(-85, -55), (-85, 55), (20, 55), (20, 105), (115, 0), (20, -105), (20, -55)],
    }
    arrow_positions = {
        "up": (0, 230),
        "down": (0, -230),
        "left": (-360, 0),
        "right": (360, 0),
    }
    arrow_stimuli = {
        direction: visual.ShapeStim(
            win,
            vertices=vertices,
            pos=arrow_positions[direction],
            fillColor=[1, 1, 1],
            lineColor=[1, 1, 1],
            lineWidth=2,
            closeShape=True,
            units="pix",
        )
        for direction, vertices in arrow_vertices.items()
    }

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
        name="offline_mi_ssvep",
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

        target = trial["target"]
        freq = trial["freq"]
        for frame_i in range(int(round(task_time * fps))):
            check_exit()
            target_on = np.sin(2 * np.pi * freq * frame_i / fps) >= 0
            for direction, arrow in arrow_stimuli.items():
                if direction == target:
                    arrow.opacity = 1.0 if target_on else 0.0
                else:
                    arrow.opacity = 1.0
                arrow.draw()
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
        {"label": 5, "name": "12Hz", "freq": 12},
        {"label": 6, "name": "15Hz", "freq": 15},
        {"label": 7, "name": "no_stimulus", "freq": None},
    ]
    mi_ssvep_tasks = [
        {"label": 1, "name": "forward", "target": "up", "freq": 11},
        {"label": 2, "name": "backward", "target": "down", "freq": 13},
        {"label": 3, "name": "left", "target": "left", "freq": 9},
        {"label": 4, "name": "right", "target": "right", "freq": 15},
    ]

    """
    Offline MI
    """
    trials_per_class = 20
    rest_state_time = 30
    prepare_time = 1
    cue_time = 0
    task_time = 4
    rest_time = 2
    baseline_marker = 100
    marker_reset = 0
    port_addr = "COM6"
    device_type = "NeuroScan"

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
    caa_port_addr = "COM6"
    caa_device_type = "NeuroScan"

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
        enable_caa_targets=True,
    )

    """
    Offline SSVEP
    """
    ssvep_trials_per_class = 20
    ssvep_rest_state_time = 30
    ssvep_prepare_time = 1
    ssvep_task_time = 4
    ssvep_rest_time = 2
    ssvep_baseline_marker = 100
    ssvep_marker_reset = 0
    ssvep_port_addr = "COM6"
    ssvep_device_type = "NeuroScan"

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
    )

    """
    MI-SSVEP
    """
    mi_ssvep_trials_per_class = 20
    mi_ssvep_rest_state_time = 5
    mi_ssvep_prepare_time = 1
    mi_ssvep_task_time = 4
    mi_ssvep_rest_time = 2
    mi_ssvep_baseline_marker = 100
    mi_ssvep_marker_reset = 0
    mi_ssvep_port_addr = "COM6"
    mi_ssvep_device_type = "NeuroScan"

    ex.register_paradigm(
        "MI-SSVEP",
        offline_mi_ssvep_paradigm,
        tasks=mi_ssvep_tasks,
        trials_per_class=mi_ssvep_trials_per_class,
        rest_state_time=mi_ssvep_rest_state_time,
        prepare_time=mi_ssvep_prepare_time,
        task_time=mi_ssvep_task_time,
        rest_time=mi_ssvep_rest_time,
        baseline_marker=mi_ssvep_baseline_marker,
        marker_reset=mi_ssvep_marker_reset,
        port_addr=mi_ssvep_port_addr,
        device_type=mi_ssvep_device_type,
    )
    ex.run()

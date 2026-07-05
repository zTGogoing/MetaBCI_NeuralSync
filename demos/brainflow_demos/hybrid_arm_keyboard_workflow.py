# -*- coding: utf-8 -*-
"""Animated keyboard scaffold for the hybrid force/EMG + EEG arm workflow.

This is a runnable MetaBCI brainflow workflow prototype, not a decoder.
Keyboard input is used only to simulate the signal-processing results that will
later be produced by real signal modules:

- Force/EMG detector: start, direction, fatigue, recovery.
- EEG/MI decoder: direction fallback, grasp, no-grasp.
- SSVEP decoder: position confirmation, grasp success, undo, mode switch.

Run:
    python demos/brainflow_demos/hybrid_arm_keyboard_workflow.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import patches
import numpy as np


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from metabci.brainflow.workflows import (  # noqa: E402
    Direction,
    EventType,
    HybridArmWorkflow,
    RobotArmController,
    WorkflowEvent,
)


plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


KEY_HELP = """Controls

Start and mode
  Space : force/EMG trigger exceeds threshold; start workflow
  T     : force/EMG fatigue ON; switch to EEG fallback control
  R     : force/EMG recovered; switch back to force/EMG control
  M     : manually switch between force/EMG and EEG modes

Navigation
  Arrow keys : move the robot arm in the current active mode
               Up=forward, Down=backward, Left=left, Right=right

Task confirmation
  P : SSVEP frequency 1
      Navigation stage: lock the red-arrow target and enter MI binary grasp
      Transport stage : lock the red-arrow destination while holding the object
  G : MI action imagery; close gripper and wait for SSVEP success
  C : SSVEP frequency 2; confirm grasp success and enter transport
  N : MI rest / no-grasp in MI stage;
      release object only after destination is confirmed in transport stage

Global
  B : undo / previous step
  X : stop the robot arm
  Q/Esc : finish and close the window
"""


SIGNAL_PLAN = """Future real-signal integration

The keyboard is only a temporary mock signal processor. Later, replace it with:

ForceEMGSerialDetector
  -> START
  -> DIRECTION(left/right/forward/backward)
  -> FATIGUE_ON / FATIGUE_OFF

Brainda MI decoder
  -> EEG DIRECTION, taking over navigation after force/EMG fatigue
  -> GRASP / NO_GRASP

SSVEP decoder
  -> POSITION_OK, freq1
  -> GRASP_SUCCESS, freq2
  -> UNDO / SWITCH_MODE

RobotArmController
  -> ready / move / hold_position / stop / grasp / release

Strict order
  Space -> Arrow keys -> P -> G -> C -> Arrow keys -> P -> N
"""


class AnimatedRobotArmController(RobotArmController):
    """Small 2-D arm animation target controller.

    The workflow calls this controller through the same command interface that
    a real robot driver should implement later.
    """

    STEP = 0.16

    def __init__(self):
        self.position = np.array([0.0, 0.0], dtype=float)
        self.target = np.array([0.0, 0.0], dtype=float)
        self.gripper_closed = False
        self.holding_object = False
        self.object_position = np.array([0.72, 0.55], dtype=float)
        self.locked_position = None
        self.payload_offset = np.array([0.07, -0.04], dtype=float)
        self.last_robot_text = "robot idle"

    def execute(self, command):
        super().execute(command)
        self.last_robot_text = command.name if command.value is None else "{}:{}".format(
            command.name, command.value
        )

        if command.name == "ready":
            self.gripper_closed = False
            self.holding_object = False
            self.locked_position = None
            self.last_robot_text = "ready"
        elif command.name == "move":
            self._set_move_target(command.value)
        elif command.name == "hold_position":
            self._lock_target_position()
            if self.gripper_closed:
                # In this keyboard demo, SSVEP grasp success means the payload
                # is now attached to the gripper and must move with the arm.
                self.holding_object = True
                self.object_position = self.position + self.payload_offset
        elif command.name == "stop":
            self.target = self.position.copy()
        elif command.name == "grasp":
            self.gripper_closed = True
        elif command.name == "release":
            self.gripper_closed = False
            self.holding_object = False

    def _lock_target_position(self):
        self.locked_position = self.target.copy()
        self.position = self.locked_position.copy()
        self.target = self.locked_position.copy()

    def _set_move_target(self, direction):
        if direction == Direction.LEFT.value:
            self.target += np.array([-self.STEP, 0.0])
        elif direction == Direction.RIGHT.value:
            self.target += np.array([self.STEP, 0.0])
        elif direction == Direction.FORWARD.value:
            self.target += np.array([0.0, self.STEP])
        elif direction == Direction.BACKWARD.value:
            self.target += np.array([0.0, -self.STEP])
        self.target = np.clip(self.target, -0.9, 0.9)

    def tick(self):
        delta = self.target - self.position
        distance = np.linalg.norm(delta)
        if distance > 1e-4:
            self.position += delta * min(1.0, 0.18)
        if self.holding_object:
            self.object_position = self.position + self.payload_offset


class KeyboardEventMapper:
    """Map matplotlib key events to WorkflowEvent objects."""

    DIRECTION_KEYS = {
        "left": Direction.LEFT.value,
        "right": Direction.RIGHT.value,
        "up": Direction.FORWARD.value,
        "down": Direction.BACKWARD.value,
    }

    def __init__(self, workflow):
        self.workflow = workflow

    def map_key(self, raw_key):
        if raw_key is None:
            return None
        key = raw_key.lower()

        if key == " ":
            return WorkflowEvent(EventType.START, source="force_emg")
        if key == "t":
            return WorkflowEvent(EventType.FATIGUE_ON, source="force_emg")
        if key == "r":
            return WorkflowEvent(EventType.FATIGUE_OFF, source="force_emg")
        if key == "m":
            return WorkflowEvent(EventType.SWITCH_MODE, source="ssvep")
        if key in self.DIRECTION_KEYS:
            return WorkflowEvent(
                EventType.DIRECTION,
                value=self.DIRECTION_KEYS[key],
                source=self.workflow.allowed_sources[self.workflow.mode],
            )
        if key == "p":
            return WorkflowEvent(EventType.POSITION_OK, source="ssvep", value="freq1")
        if key == "g":
            return WorkflowEvent(EventType.GRASP, source="eeg_mi")
        if key == "n":
            return WorkflowEvent(EventType.NO_GRASP, source="eeg_mi")
        if key == "c":
            return WorkflowEvent(EventType.GRASP_SUCCESS, source="ssvep", value="freq2")
        if key == "b":
            return WorkflowEvent(EventType.UNDO, source="ssvep")
        if key == "x":
            return WorkflowEvent(EventType.STOP, source="operator")
        if key in ("q", "escape"):
            return WorkflowEvent(EventType.END, source="operator")
        return None


class HybridArmAnimation:
    def __init__(self, args):
        self.args = args
        self.robot = AnimatedRobotArmController()
        self.workflow = HybridArmWorkflow(robot=self.robot)
        self.mapper = KeyboardEventMapper(self.workflow)
        self.event_log = []
        self.closed = False

        self.fig = None
        self.ax_scene = None
        self.ax_info = None
        self.base_patch = None
        self.object_patch = None
        self.target_patch = None
        self.locked_patch = None
        self.locked_vector_line = None
        self.locked_arrow = None
        self.locked_label = None
        self.gripper_patch = None
        self.arm_line = None
        self.command_arrow = None
        self.info_text = None
        self.help_text = None

    def setup(self):
        self.fig = plt.figure(figsize=(13, 7.5))
        self.fig.canvas.manager.set_window_title("MetaBCI Hybrid Arm Workflow")
        grid = self.fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0])
        self.ax_scene = self.fig.add_subplot(grid[0, 0])
        self.ax_info = self.fig.add_subplot(grid[0, 1])

        self._setup_scene()
        self._setup_info()
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("close_event", self.on_close)

        timer = self.fig.canvas.new_timer(interval=int(self.args.refresh * 1000))
        timer.add_callback(self.on_timer)
        timer.start()
        self._redraw()

    def _setup_scene(self):
        ax = self.ax_scene
        ax.set_title("Robot-arm workflow animation", fontsize=15, fontweight="bold")
        ax.set_xlim(-1.05, 1.05)
        ax.set_ylim(-1.05, 1.05)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.22)
        ax.set_xlabel("left / right")
        ax.set_ylabel("backward / forward")

        ax.add_patch(
            patches.Rectangle(
                (-0.95, -0.95),
                1.9,
                1.9,
                fill=False,
                edgecolor="#9ca3af",
                linewidth=1.2,
                linestyle="--",
            )
        )
        ax.text(-0.92, 0.98, "workspace", color="#6b7280", va="top", fontsize=10)

        self.base_patch = patches.Circle((0, 0), 0.055, color="#111827")
        self.target_patch = patches.Circle((0, 0), 0.035, color="#60a5fa", alpha=0.35)
        self.object_patch = patches.Rectangle(
            tuple(self.robot.object_position - np.array([0.05, 0.05])),
            0.10,
            0.10,
            facecolor="#f59e0b",
            edgecolor="#92400e",
            linewidth=1.6,
            alpha=0.95,
            zorder=5,
        )
        self.gripper_patch = patches.Circle(
            (0, 0),
            0.075,
            color="#2563eb",
            alpha=0.92,
            zorder=7,
        )
        self.arm_line, = ax.plot(
            [0, 0],
            [0, 0],
            color="#374151",
            lw=5,
            solid_capstyle="round",
            zorder=4,
        )
        self.locked_vector_line, = ax.plot(
            [0, 0],
            [0, 0],
            color="#22c55e",
            lw=4.2,
            linestyle="-",
            alpha=0.82,
            zorder=10,
            solid_capstyle="round",
        )
        self.locked_arrow = ax.annotate(
            "",
            xy=(0, 0),
            xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", lw=4, color="#22c55e"),
            zorder=11,
        )
        self.locked_patch = patches.Circle(
            (0, 0),
            0.12,
            fill=False,
            edgecolor="#22c55e",
            linewidth=3.2,
            zorder=12,
        )
        self.locked_label = ax.text(
            0,
            0,
            "LOCKED",
            color="#15803d",
            fontsize=9,
            fontweight="bold",
            visible=False,
            zorder=13,
        )
        self.command_arrow = ax.annotate(
            "",
            xy=(0, 0),
            xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", lw=2, color="#ef4444"),
            zorder=14,
        )

        for patch in [
            self.target_patch,
            self.object_patch,
            self.base_patch,
            self.locked_patch,
            self.gripper_patch,
        ]:
            ax.add_patch(patch)

        self.locked_patch.set_visible(False)
        self.locked_vector_line.set_visible(False)
        self.locked_arrow.set_visible(False)

        ax.legend(
            handles=[
                patches.Patch(color="#2563eb", label="end effector"),
                patches.Patch(color="#f59e0b", label="object"),
                patches.Patch(color="#60a5fa", alpha=0.35, label="move target"),
                patches.Patch(color="#22c55e", alpha=0.45, label="locked position"),
            ],
            loc="lower left",
            fontsize=9,
        )

    def _setup_info(self):
        self.ax_info.set_axis_off()
        self.info_text = self.ax_info.text(
            0.02,
            0.98,
            "",
            va="top",
            ha="left",
            fontsize=11,
            linespacing=1.35,
            family="monospace",
        )
        self.help_text = self.ax_info.text(
            0.02,
            0.49,
            KEY_HELP + "\n" + SIGNAL_PLAN,
            va="top",
            ha="left",
            fontsize=9.4,
            linespacing=1.22,
        )

    def on_key(self, event):
        mapped = self.mapper.map_key(event.key)
        if mapped is None:
            self._append_log("unknown key: {}".format(event.key))
            self._redraw()
            return

        snapshot = self.workflow.handle(mapped)
        self._append_log(
            "{} value={} src={} -> {}".format(
                mapped.event_type.value,
                mapped.value,
                mapped.source,
                snapshot.state.value,
            )
        )
        if mapped.event_type == EventType.END:
            self.closed = True
            plt.close(self.fig)
            return
        self._redraw()

    def on_close(self, _event):
        self.closed = True

    def on_timer(self):
        if self.closed:
            return False
        self.robot.tick()
        self._redraw()
        return True

    def _append_log(self, text):
        stamp = time.strftime("%H:%M:%S")
        self.event_log.append("[{}] {}".format(stamp, text))
        self.event_log = self.event_log[-8:]

    def _redraw(self):
        self._update_scene()
        self._update_info()
        self.fig.canvas.draw_idle()

    def _update_scene(self):
        pos = self.robot.position
        target = self.robot.target

        self.arm_line.set_data([0, pos[0]], [0, pos[1]])
        self.gripper_patch.center = tuple(pos)
        self.gripper_patch.set_color("#dc2626" if self.robot.gripper_closed else "#2563eb")
        self.target_patch.center = tuple(target)
        self.object_patch.set_xy(tuple(self.robot.object_position - np.array([0.05, 0.05])))
        self.object_patch.set_edgecolor("#16a34a" if self.robot.holding_object else "#92400e")
        self.object_patch.set_linewidth(3.0 if self.robot.holding_object else 1.6)

        if self.robot.locked_position is not None:
            locked = self.robot.locked_position
            self.locked_patch.center = tuple(locked)
            self.locked_patch.set_visible(True)
            self.locked_vector_line.set_data([0, locked[0]], [0, locked[1]])
            self.locked_vector_line.set_visible(True)
            self.locked_arrow.xy = tuple(locked)
            self.locked_arrow.set_position((0, 0))
            self.locked_arrow.set_visible(np.linalg.norm(locked) > 0.015)
            self.locked_label.set_position(tuple(locked + np.array([0.04, 0.04])))
            self.locked_label.set_visible(True)
        else:
            self.locked_patch.set_visible(False)
            self.locked_vector_line.set_visible(False)
            self.locked_arrow.set_visible(False)
            self.locked_label.set_visible(False)

        if np.linalg.norm(target - pos) > 0.015:
            self.command_arrow.set_visible(True)
            self.command_arrow.xy = tuple(target)
            self.command_arrow.set_position(tuple(pos))
        else:
            self.command_arrow.set_visible(False)

        mode_color = "#dc2626" if self.workflow.mode.value == "eeg" else "#16a34a"
        self.ax_scene.set_facecolor("#fff7ed" if self.workflow.fatigue else "#f8fafc")
        self.ax_scene.set_title(
            "Robot-arm workflow animation | mode={} | fatigue={}".format(
                self.workflow.mode.value,
                self.workflow.fatigue,
            ),
            color=mode_color,
            fontsize=14,
            fontweight="bold",
        )

    def _update_info(self):
        snapshot = self.workflow.snapshot()
        event_text = "None"
        if snapshot.last_event:
            event_text = "{} / {} / {}".format(
                snapshot.last_event.event_type.value,
                snapshot.last_event.value,
                snapshot.last_event.source,
            )

        command_text = "None"
        if snapshot.last_command:
            command_text = snapshot.last_command.name
            if snapshot.last_command.value is not None:
                command_text += ":{}".format(snapshot.last_command.value)

        locked_text = "None"
        if self.robot.locked_position is not None:
            locked_text = "({:.2f}, {:.2f})".format(
                self.robot.locked_position[0],
                self.robot.locked_position[1],
            )

        info = """Current status
state      : {state}
mode       : {mode}
fatigue    : {fatigue}
last event : {event}
robot cmd  : {command}
robot pos  : ({x:.2f}, {y:.2f})
gripper    : {gripper}
payload    : {payload}
locked pos : {locked}
message    : {message}

Recent events
{logs}
""".format(
            state=snapshot.state.value,
            mode=snapshot.mode.value,
            fatigue=snapshot.fatigue,
            event=event_text,
            command=command_text,
            x=self.robot.position[0],
            y=self.robot.position[1],
            gripper="closed" if self.robot.gripper_closed else "open",
            payload="attached" if self.robot.holding_object else "free",
            locked=locked_text,
            message=snapshot.message,
            logs="\n".join(self.event_log[-6:]) if self.event_log else "None",
        )
        self.info_text.set_text(info)

    def run(self):
        self.setup()
        plt.show()


def make_parser():
    parser = argparse.ArgumentParser(
        description="Animated keyboard scaffold for hybrid arm-control workflow."
    )
    parser.add_argument("--refresh", type=float, default=0.03)
    return parser


if __name__ == "__main__":
    HybridArmAnimation(make_parser().parse_args()).run()

# -*- coding: utf-8 -*-
"""Workflow primitives for hybrid BCI robot-arm control.

This module keeps the task logic separate from signal decoding. A decoder
only needs to emit events such as ``direction`` or ``fatigue_on``; the workflow
decides which state to enter and which robot command to run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional
import time


class WorkflowState(str, Enum):
    IDLE = "idle"
    NAVIGATION = "navigate_to_object"
    GRASP_DECISION = "mi_binary_grasp"
    GRASP_CONFIRM = "wait_grasp_success"
    TRANSPORT = "transport_object"
    DESTINATION_CONFIRMED = "destination_confirmed"
    FINISHED = "finished"


class ControlMode(str, Enum):
    FORCE_EMG = "force_emg"
    EEG = "eeg"


class EventType(str, Enum):
    START = "start"
    DIRECTION = "direction"
    FATIGUE_ON = "fatigue_on"
    FATIGUE_OFF = "fatigue_off"
    POSITION_OK = "position_ok"
    GRASP = "grasp"
    NO_GRASP = "no_grasp"
    GRASP_SUCCESS = "grasp_success"
    UNDO = "undo"
    SWITCH_MODE = "switch_mode"
    STOP = "stop"
    END = "end"


class Direction(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    FORWARD = "forward"
    BACKWARD = "backward"


@dataclass
class WorkflowEvent:
    event_type: EventType
    value: Optional[str] = None
    source: Optional[str] = None
    confidence: float = 1.0
    timestamp: float = field(default_factory=time.time)


@dataclass
class RobotCommand:
    name: str
    value: Optional[str] = None


@dataclass
class WorkflowSnapshot:
    state: WorkflowState
    mode: ControlMode
    fatigue: bool
    last_event: Optional[WorkflowEvent]
    last_command: Optional[RobotCommand]
    message: str


class RobotArmController:
    """Robot-arm controller interface.

    Replace this mock implementation with serial, socket, ROS, or vendor SDK
    calls. The method names are intentionally small and stable:
    ready, move, hold_position, stop, grasp, release.
    """

    def execute(self, command: RobotCommand) -> None:
        print("[robot] {}{}".format(
            command.name,
            "" if command.value is None else ":{}".format(command.value),
        ))


class HybridArmWorkflow:
    """State machine for force/EMG-first, EEG-fallback robot-arm control.

    Control principle:
    - Force/EMG is the primary navigation source.
    - When force/EMG fatigue is detected, EEG becomes the fallback source.
    - SSVEP events are used for confirmation and undo/switch commands.
    - MI is used for EEG direction control and grasp/no-grasp intent.
    """

    def __init__(self, robot: Optional[RobotArmController] = None):
        self.robot = robot or RobotArmController()
        self.state = WorkflowState.IDLE
        self.mode = ControlMode.FORCE_EMG
        self.fatigue = False
        self.last_event: Optional[WorkflowEvent] = None
        self.last_command: Optional[RobotCommand] = None
        self.message = "Waiting for force/EMG start trigger."
        self.history: List[WorkflowSnapshot] = []

        self.allowed_sources: Dict[ControlMode, str] = {
            ControlMode.FORCE_EMG: "force_emg",
            ControlMode.EEG: "eeg",
        }

    def snapshot(self) -> WorkflowSnapshot:
        return WorkflowSnapshot(
            state=self.state,
            mode=self.mode,
            fatigue=self.fatigue,
            last_event=self.last_event,
            last_command=self.last_command,
            message=self.message,
        )

    def _save_history(self) -> None:
        self.history.append(self.snapshot())
        if len(self.history) > 100:
            self.history = self.history[-100:]

    def _set_message(self, message: str) -> None:
        self.message = message
        print("[workflow] {}".format(message))

    def _execute(self, name: str, value: Optional[str] = None) -> RobotCommand:
        command = RobotCommand(name=name, value=value)
        self.last_command = command
        self.robot.execute(command)
        return command

    def handle(self, event: WorkflowEvent) -> WorkflowSnapshot:
        self._save_history()
        self.last_event = event

        if event.event_type == EventType.UNDO:
            return self.undo()
        if event.event_type == EventType.STOP:
            self._execute("stop")
            self._set_message("Emergency stop.")
            return self.snapshot()
        if event.event_type == EventType.END:
            self.state = WorkflowState.FINISHED
            self._execute("stop")
            self._set_message("Workflow finished.")
            return self.snapshot()

        if event.event_type == EventType.FATIGUE_ON:
            self.fatigue = True
            self.mode = ControlMode.EEG
            self._set_message("Force/EMG fatigue detected. Switched to EEG fallback.")
            return self.snapshot()

        if event.event_type == EventType.FATIGUE_OFF:
            self.fatigue = False
            self.mode = ControlMode.FORCE_EMG
            self._set_message("Force/EMG recovered. Switched back to force/EMG.")
            return self.snapshot()

        if event.event_type == EventType.SWITCH_MODE:
            self.mode = (
                ControlMode.EEG
                if self.mode == ControlMode.FORCE_EMG
                else ControlMode.FORCE_EMG
            )
            self._set_message("Manual mode switch: {}.".format(self.mode.value))
            return self.snapshot()

        if self.state == WorkflowState.IDLE:
            return self._handle_idle(event)
        if self.state == WorkflowState.NAVIGATION:
            return self._handle_navigation(event)
        if self.state == WorkflowState.GRASP_DECISION:
            return self._handle_grasp_decision(event)
        if self.state == WorkflowState.GRASP_CONFIRM:
            return self._handle_grasp_confirm(event)
        if self.state == WorkflowState.TRANSPORT:
            return self._handle_transport(event)
        if self.state == WorkflowState.DESTINATION_CONFIRMED:
            return self._handle_destination_confirmed(event)

        self._set_message("Event ignored in state {}.".format(self.state.value))
        return self.snapshot()

    def _handle_idle(self, event: WorkflowEvent) -> WorkflowSnapshot:
        if event.event_type == EventType.START:
            self.state = WorkflowState.NAVIGATION
            self._execute("ready")
            self._set_message("Started. Enter navigation.")
        else:
            self._set_message("Waiting for start trigger; ignored {}.".format(
                event.event_type.value
            ))
        return self.snapshot()

    def _handle_navigation(self, event: WorkflowEvent) -> WorkflowSnapshot:
        if event.event_type == EventType.DIRECTION:
            if not self._source_matches_mode(event):
                self._set_message(
                    "Direction ignored: source {} does not match mode {}.".format(
                        event.source, self.mode.value
                    )
                )
                return self.snapshot()

            if event.value not in [item.value for item in Direction]:
                self._set_message("Unknown direction: {}.".format(event.value))
                return self.snapshot()

            self._execute("move", event.value)
            self._set_message("Navigation command: {} by {}.".format(
                event.value, self.mode.value
            ))
            return self.snapshot()

        if event.event_type == EventType.POSITION_OK:
            self.state = WorkflowState.GRASP_DECISION
            self._execute("hold_position")
            self._set_message(
                "Pickup position confirmed by SSVEP. Arm is locked; enter MI binary grasp."
            )
            return self.snapshot()

        self._set_message("Navigation ignored {}.".format(event.event_type.value))
        return self.snapshot()

    def _handle_grasp_decision(self, event: WorkflowEvent) -> WorkflowSnapshot:
        if event.event_type == EventType.GRASP:
            self.state = WorkflowState.GRASP_CONFIRM
            self._execute("grasp")
            self._set_message(
                "MI binary result: grasp. Waiting for SSVEP grasp-success confirmation."
            )
            return self.snapshot()

        if event.event_type == EventType.NO_GRASP:
            self.state = WorkflowState.NAVIGATION
            self._execute("release")
            self._set_message("MI binary result: no grasp. Back to navigation.")
            return self.snapshot()

        self._set_message("Grasp decision ignored {}.".format(event.event_type.value))
        return self.snapshot()

    def _handle_grasp_confirm(self, event: WorkflowEvent) -> WorkflowSnapshot:
        if event.event_type == EventType.GRASP_SUCCESS:
            self.state = WorkflowState.TRANSPORT
            self._execute("hold_position")
            self._set_message(
                "Grasp success confirmed by SSVEP. Enter transport; carry the object to the destination."
            )
            return self.snapshot()

        if event.event_type == EventType.NO_GRASP:
            self.state = WorkflowState.GRASP_DECISION
            self._execute("release")
            self._set_message("Grasp failed or canceled. Back to grasp decision.")
            return self.snapshot()

        self._set_message("Grasp confirm ignored {}.".format(event.event_type.value))
        return self.snapshot()

    def _handle_transport(self, event: WorkflowEvent) -> WorkflowSnapshot:
        if event.event_type == EventType.DIRECTION:
            if not self._source_matches_mode(event):
                self._set_message(
                    "Transport ignored: source {} does not match mode {}.".format(
                        event.source, self.mode.value
                    )
                )
                return self.snapshot()

            if event.value not in [item.value for item in Direction]:
                self._set_message("Unknown transport direction: {}.".format(event.value))
                return self.snapshot()

            self._execute("move", event.value)
            self._set_message("Transport command: {} by {}.".format(
                event.value, self.mode.value
            ))
            return self.snapshot()

        if event.event_type == EventType.POSITION_OK:
            self.state = WorkflowState.DESTINATION_CONFIRMED
            self._execute("hold_position")
            self._set_message(
                "Destination confirmed by SSVEP. Arm holds the object; press N to release and finish."
            )
            return self.snapshot()

        if event.event_type == EventType.NO_GRASP:
            self._set_message(
                "Release ignored: confirm the destination with SSVEP position OK first."
            )
            return self.snapshot()

        self._set_message("Transport ignored {}.".format(event.event_type.value))
        return self.snapshot()

    def _handle_destination_confirmed(self, event: WorkflowEvent) -> WorkflowSnapshot:
        if event.event_type == EventType.NO_GRASP:
            self.state = WorkflowState.FINISHED
            self._execute("release")
            self._set_message("Object released at destination. Workflow finished.")
            return self.snapshot()

        if event.event_type == EventType.POSITION_OK:
            self._execute("hold_position")
            self._set_message(
                "Destination already confirmed. Arm is holding; press N to release and finish."
            )
            return self.snapshot()

        self._set_message(
            "Destination-confirmed state ignored {}.".format(event.event_type.value)
        )
        return self.snapshot()

    def _source_matches_mode(self, event: WorkflowEvent) -> bool:
        expected = self.allowed_sources[self.mode]
        return event.source in (None, expected)

    def undo(self) -> WorkflowSnapshot:
        if not self.history:
            self._set_message("No previous workflow state.")
            return self.snapshot()

        previous = self.history.pop()
        self.state = previous.state
        self.mode = previous.mode
        self.fatigue = previous.fatigue
        self.last_event = previous.last_event
        self.last_command = previous.last_command
        self.message = "Undo to state {}.".format(self.state.value)
        self._execute("stop")
        self._set_message(self.message)
        return self.snapshot()

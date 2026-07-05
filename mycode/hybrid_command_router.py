# -*- coding: utf-8 -*-
"""Hybrid EMG/EEG command router for robotic-arm control.

Control rule
------------
Initial mode can be EMG or EEG. In the current EEG-only workflow it starts in
EEG mode and EMG input is ignored.

EMG command 7 toggles the control source:
    EMG -> EEG -> EMG -> ...

In EMG mode, when EMG is enabled:
    EMG commands 1-6 are forwarded to the robotic arm.
    EMG command 7 only switches to EEG mode.
    EEG decoded commands are ignored.

In EEG mode:
    EMG commands are ignored when --ignore-emg is enabled.
    EMG command 7 only switches back to EMG mode.

    SSVEP stage is checked first:
        label 5/6 -> direct EEG control command.
        label 7   -> open the MI gate.

    MI stage is accepted after SSVEP label 7, or directly when
    --allow-direct-mi is enabled for 1-4 MI trial labels:
        MI label must match the current target label when answer gating is on.

The router accepts EMG commands over UDP, optionally from keyboard input, and
accepts EEG decoded commands over UDP from online_control.py.
"""

import argparse
import csv
import datetime
import json
import queue
import re
import select
import socket
import sys
import threading
import time
from pathlib import Path


VALID_COMMANDS = set(range(1, 8))


def parse_int_list(value):
    if value is None or str(value).strip() == "":
        return []
    return [int(item.strip()) for item in str(value).split(",") if item.strip()]


def parse_command_map(value):
    mapping = {}
    text = str(value or "").strip()
    if not text:
        return mapping
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError("command map item must look like 1:4, got {}".format(item))
        left, right = item.split(":", 1)
        mapping[int(left.strip())] = int(right.strip())
    return mapping


def sanitize_name(value):
    text = str(value or "").strip()
    return "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in text)


def parse_command_payload(payload):
    text = payload.decode("utf-8", errors="ignore").strip()
    if not text:
        return None, {"raw": text}

    meta = {"raw": text}
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None

    if isinstance(data, dict):
        meta.update(data)
        for key in ("command", "cmd", "predicted_label", "label"):
            if key in data and data[key] is not None:
                return int(data[key]), meta

    match = re.search(r"-?\d+", text)
    if match:
        return int(match.group(0)), meta
    return None, meta


def make_udp_socket(host, port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, int(port)))
    sock.setblocking(False)
    return sock


class ArmOutput:
    def __init__(self, mode, host, port, payload):
        self.mode = (mode or "print").lower()
        self.host = host
        self.port = int(port)
        self.payload = (payload or "json").lower()
        self.sock = None
        if self.mode in ("udp", "both"):
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, command, source, mode, meta):
        command = int(command)
        item = {
            "timestamp": datetime.datetime.now().isoformat(timespec="milliseconds"),
            "command": command,
            "source": source,
            "mode": mode,
            "meta": meta or {},
        }
        if self.mode in ("print", "both"):
            print(
                "ARM_COMMAND mode={} source={} command={}".format(
                    mode,
                    source,
                    command,
                ),
                flush=True,
            )

        if self.sock is not None:
            if self.payload == "plain":
                data = str(command).encode("utf-8")
            else:
                data = json.dumps(item, ensure_ascii=False).encode("utf-8")
            self.sock.sendto(data, (self.host, self.port))

    def close(self):
        if self.sock is not None:
            self.sock.close()
            self.sock = None


class HybridCommandRouter:
    def __init__(self, args):
        self.args = args
        self.started_at = time.perf_counter()
        self.event_index = 0
        self.mode = str(args.initial_mode).lower()
        self.ignore_emg = bool(args.ignore_emg)
        self.toggle_command = int(args.toggle_command)
        self.eeg_command_map = parse_command_map(args.eeg_command_map)
        self.answer_gating = bool(args.answer_gating)
        self.ssvep_direct_answer_gating = bool(args.ssvep_direct_answer_gating)
        self.target_sequence = parse_int_list(args.target_sequence)
        self.target_source = str(args.target_source).lower()
        self.round_index = 0
        self.mi_gate_label = int(args.mi_gate_label)
        self.allow_direct_mi = bool(args.allow_direct_mi)
        self.mi_gate_open = False
        self.mi_gate_target = None
        self.ssvep_direct_commands = set(parse_int_list(args.ssvep_direct_commands))
        self.last_emg_command = None
        self.last_emg_timestamp = ""
        self.last_eeg_command = None
        self.last_eeg_stage = ""
        self.last_eeg_timestamp = ""
        self.last_final_command = None
        self.last_final_source = ""
        self.last_final_timestamp = ""
        self.stop_event = threading.Event()
        self.keyboard_queue = queue.Queue()

        self.emg_sock = make_udp_socket(args.emg_host, args.emg_port)
        self.eeg_sock = make_udp_socket(args.eeg_host, args.eeg_port)
        self.sock_to_source = {
            self.emg_sock: "emg",
            self.eeg_sock: "eeg",
        }

        self.arm_output = ArmOutput(
            mode=args.arm_output_mode,
            host=args.arm_host,
            port=args.arm_port,
            payload=args.arm_payload,
        )
        self.log_file = None
        self.log_writer = None
        self.setup_log()

    def setup_log(self):
        if not self.args.log_dir:
            return
        log_dir = Path(self.args.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_id = sanitize_name(self.args.run_id)
        base_name = "hybrid_decision_{}_{}".format(run_id, stamp) if run_id else "hybrid_decision_{}".format(stamp)
        self.log_path = log_dir / "{}.csv".format(base_name)
        for index in range(10000):
            candidate = log_dir / (
                "{}.csv".format(base_name)
                if index == 0
                else "{}_{:03d}.csv".format(base_name, index)
            )
            if not candidate.exists():
                self.log_path = candidate
                break
        self.log_file = self.log_path.open("w", newline="", encoding="utf-8")
        self.log_writer = csv.DictWriter(
            self.log_file,
            fieldnames=[
                "run_id",
                "event_index",
                "timestamp",
                "elapsed_sec",
                "mode",
                "mode_before",
                "mode_after",
                "input_source",
                "input_command",
                "emg_decoded_command",
                "eeg_decoded_command",
                "eeg_stage",
                "eeg_mapped_command",
                "last_emg_command",
                "last_emg_timestamp",
                "last_eeg_stage",
                "last_eeg_command",
                "last_eeg_timestamp",
                "target_label",
                "trigger_label",
                "eeg_sample",
                "eeg_time_sec",
                "round_index",
                "mi_gate_open",
                "mi_gate_target",
                "action",
                "arm_executed",
                "final_arm_command",
                "final_arm_source",
                "last_final_arm_command",
                "last_final_arm_source",
                "last_final_arm_timestamp",
                "raw",
                "meta_json",
            ],
        )
        self.log_writer.writeheader()
        print("Hybrid router log: {}".format(self.log_path), flush=True)

    def log_event(
        self,
        source,
        command,
        action,
        output_command=None,
        output_source=None,
        meta=None,
        mode_before=None,
        mode_after=None,
        mapped_command=None,
    ):
        self.event_index += 1
        now = datetime.datetime.now().isoformat(timespec="milliseconds")
        elapsed = time.perf_counter() - self.started_at
        raw = ""
        stage = ""
        trigger_label = ""
        eeg_sample = ""
        eeg_time_sec = ""
        if isinstance(meta, dict):
            raw = str(meta.get("raw", ""))
            stage = str(meta.get("stage", ""))
            trigger_label = meta.get("trigger_label", "")
            eeg_sample = meta.get("sample", "")
            eeg_time_sec = meta.get("time_sec", "")

        if source == "emg" and command is not None:
            self.last_emg_command = int(command)
            self.last_emg_timestamp = now
        if source == "eeg" and command is not None:
            self.last_eeg_command = int(command)
            self.last_eeg_stage = stage
            self.last_eeg_timestamp = now
        if output_command is not None:
            self.last_final_command = int(output_command)
            self.last_final_source = output_source or source
            self.last_final_timestamp = now

        target = self.resolve_target(meta)
        if self.log_writer is not None:
            self.log_writer.writerow(
                {
                    "event_index": int(self.event_index),
                    "run_id": self.args.run_id,
                    "timestamp": now,
                    "elapsed_sec": "{:.6f}".format(elapsed),
                    "mode": self.mode,
                    "mode_before": mode_before if mode_before is not None else self.mode,
                    "mode_after": mode_after if mode_after is not None else self.mode,
                    "input_source": source,
                    "input_command": "" if command is None else int(command),
                    "emg_decoded_command": int(command) if source == "emg" and command is not None else "",
                    "eeg_decoded_command": int(command) if source == "eeg" and command is not None else "",
                    "eeg_stage": stage,
                    "eeg_mapped_command": "" if mapped_command is None else int(mapped_command),
                    "last_emg_command": "" if self.last_emg_command is None else int(self.last_emg_command),
                    "last_emg_timestamp": self.last_emg_timestamp,
                    "last_eeg_stage": self.last_eeg_stage,
                    "last_eeg_command": "" if self.last_eeg_command is None else int(self.last_eeg_command),
                    "last_eeg_timestamp": self.last_eeg_timestamp,
                    "target_label": "" if target is None else int(target),
                    "trigger_label": trigger_label,
                    "eeg_sample": eeg_sample,
                    "eeg_time_sec": eeg_time_sec,
                    "round_index": int(self.round_index),
                    "mi_gate_open": int(bool(self.mi_gate_open)),
                    "mi_gate_target": "" if self.mi_gate_target is None else int(self.mi_gate_target),
                    "action": action,
                    "arm_executed": int(output_command is not None),
                    "final_arm_command": "" if output_command is None else int(output_command),
                    "final_arm_source": "" if output_command is None else (output_source or source),
                    "last_final_arm_command": "" if self.last_final_command is None else int(self.last_final_command),
                    "last_final_arm_source": self.last_final_source,
                    "last_final_arm_timestamp": self.last_final_timestamp,
                    "raw": raw,
                    "meta_json": json.dumps(meta or {}, ensure_ascii=False, default=str),
                }
            )
            self.log_file.flush()

    def start_keyboard_thread(self):
        if not self.args.emg_keyboard:
            return

        def worker():
            print(
                "Keyboard EMG input enabled in this hybrid-router window. "
                "Type 7 then Enter here to toggle EMG <-> EEG.",
                flush=True,
            )
            while not self.stop_event.is_set():
                try:
                    line = sys.stdin.readline()
                except Exception:
                    break
                if not line:
                    break
                text = line.strip()
                if text.lower() in ("q", "quit", "exit"):
                    self.stop_event.set()
                    break
                command, meta = parse_command_payload(text.encode("utf-8"))
                self.keyboard_queue.put(("emg", command, meta))

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

    def apply_eeg_map(self, command):
        command = int(command)
        return int(self.eeg_command_map.get(command, command))

    def current_target(self):
        if not self.target_sequence:
            return None
        return int(self.target_sequence[self.round_index % len(self.target_sequence)])

    def event_target(self, meta):
        if not isinstance(meta, dict):
            return None
        for key in ("target_label", "cue_label", "trigger_label"):
            value = meta.get(key)
            if value is None or value == "":
                continue
            try:
                value = int(value)
            except (TypeError, ValueError):
                continue
            if value > 0:
                return value
        return None

    def resolve_target(self, meta):
        event_target = self.event_target(meta)
        if self.target_source == "event":
            return event_target
        if self.target_source == "sequence":
            return self.current_target()
        if event_target is not None:
            return event_target
        if self.mi_gate_target is not None:
            return self.mi_gate_target
        return self.current_target()

    def reset_eeg_round_state(self):
        self.mi_gate_open = False
        self.mi_gate_target = None

    def advance_round(self):
        if self.target_sequence and self.target_source in ("sequence", "auto"):
            self.round_index += 1
        self.reset_eeg_round_state()

    def maybe_forward_eeg_command(self, command, meta, route_name, check_target=True):
        raw_command = int(command)
        mapped_command = self.apply_eeg_map(raw_command)
        if mapped_command not in VALID_COMMANDS:
            print(
                "IGNORE source=eeg command={} mapped_command={} reason=out_of_range_after_map".format(
                    raw_command,
                    mapped_command,
                ),
                flush=True,
            )
            self.log_event(
                "eeg",
                raw_command,
                "ignored_mapped_out_of_range",
                meta=meta,
                mapped_command=mapped_command,
            )
            return

        target = self.resolve_target(meta)
        if check_target and self.answer_gating and target is not None and mapped_command != target:
            print(
                "EEG_REJECT stage={} command={} target={} round={}".format(
                    route_name,
                    mapped_command,
                    target,
                    self.round_index + 1,
                ),
                flush=True,
            )
            self.log_event(
                "eeg",
                raw_command,
                "rejected_target_mismatch",
                meta=meta,
                mapped_command=mapped_command,
            )
            return

        output_source = "eeg:{}".format(route_name)
        self.arm_output.send(mapped_command, source=output_source, mode=self.mode, meta=meta)
        self.log_event(
            "eeg",
            raw_command,
            "forwarded",
            output_command=mapped_command,
            output_source=output_source,
            meta=meta,
            mapped_command=mapped_command,
        )
        print(
            "EEG_ROUND_ACCEPT stage={} command={} target={} round={}".format(
                route_name,
                mapped_command,
                target if target is not None else "-",
                self.round_index + 1,
            ),
            flush=True,
        )
        self.advance_round()

    def handle_eeg_command(self, command, meta):
        stage = str((meta or {}).get("stage", "")).strip().lower()
        if not stage:
            stage = str((meta or {}).get("decoder", "")).strip().lower()
        if not stage:
            stage = "mi" if self.mi_gate_open else "ssvep"

        if stage == "ssvep":
            if command in self.ssvep_direct_commands:
                self.maybe_forward_eeg_command(
                    command,
                    meta,
                    route_name="ssvep",
                    check_target=self.ssvep_direct_answer_gating,
                )
                return
            if command == self.mi_gate_label:
                self.mi_gate_open = True
                self.mi_gate_target = self.resolve_target(meta)
                print(
                    "MI_GATE_OPEN ssvep_label={} target={} round={}".format(
                        command,
                        self.mi_gate_target if self.mi_gate_target is not None else "-",
                        self.round_index + 1,
                    ),
                    flush=True,
                )
                self.log_event("eeg", command, "mi_gate_open", meta=meta)
                return
            print(
                "IGNORE source=eeg stage=ssvep command={} reason=not_5_6_7".format(command),
                flush=True,
            )
            self.log_event("eeg", command, "ignored_ssvep_label", meta=meta)
            return

        if stage == "mi":
            if not self.mi_gate_open:
                if self.allow_direct_mi:
                    self.maybe_forward_eeg_command(command, meta, route_name="mi_direct")
                    return
                print(
                    "IGNORE source=eeg stage=mi command={} reason=mi_gate_closed".format(command),
                    flush=True,
                )
                self.log_event("eeg", command, "ignored_mi_gate_closed", meta=meta)
                return
            self.maybe_forward_eeg_command(command, meta, route_name="mi")
            return

        print(
            "IGNORE source=eeg stage={} command={} reason=unknown_stage".format(stage, command),
            flush=True,
        )
        self.log_event("eeg", command, "ignored_unknown_eeg_stage", meta=meta)

    def handle_command(self, source, command, meta):
        if command is None:
            self.log_event(source, command, "ignored_invalid", meta=meta)
            return
        command = int(command)
        mode_before = self.mode

        if command not in VALID_COMMANDS:
            print("IGNORE source={} command={} reason=out_of_range".format(source, command), flush=True)
            self.log_event(source, command, "ignored_out_of_range", meta=meta, mode_before=mode_before)
            return

        if source == "emg":
            if self.ignore_emg:
                print("IGNORE source=emg command={} reason=emg_disabled".format(command), flush=True)
                self.log_event(source, command, "ignored_emg_disabled", meta=meta, mode_before=mode_before)
                return

            if command == self.toggle_command:
                old_mode = self.mode
                self.mode = "eeg" if self.mode == "emg" else "emg"
                self.reset_eeg_round_state()
                print(
                    "MODE_SWITCH command={} {}->{}".format(command, old_mode, self.mode),
                    flush=True,
                )
                self.log_event(
                    source,
                    command,
                    "mode_switch_{}_to_{}".format(old_mode, self.mode),
                    meta=meta,
                    mode_before=old_mode,
                    mode_after=self.mode,
                )
                return

            if self.mode == "emg":
                self.arm_output.send(command, source="emg", mode=self.mode, meta=meta)
                self.log_event(
                    source,
                    command,
                    "forwarded",
                    output_command=command,
                    output_source="emg",
                    meta=meta,
                    mode_before=mode_before,
                )
            else:
                print(
                    "IGNORE source=emg command={} reason=eeg_mode".format(command),
                    flush=True,
                )
                self.log_event(source, command, "ignored_eeg_mode", meta=meta, mode_before=mode_before)
            return

        if source == "eeg":
            if self.mode == "eeg":
                self.handle_eeg_command(command, meta)
            else:
                print(
                    "IGNORE source=eeg command={} reason=emg_mode".format(command),
                    flush=True,
                )
                self.log_event(source, command, "ignored_emg_mode", meta=meta, mode_before=mode_before)
            return

        self.log_event(source, command, "ignored_unknown_source", meta=meta, mode_before=mode_before)

    def drain_keyboard_queue(self):
        while True:
            try:
                source, command, meta = self.keyboard_queue.get_nowait()
            except queue.Empty:
                return
            self.handle_command(source, command, meta)

    def run(self):
        print("Hybrid command router started.", flush=True)
        print("  initial_mode: {}".format(self.mode), flush=True)
        print("  ignore EMG input: {}".format(self.ignore_emg), flush=True)
        print("  EMG UDP: {}:{}".format(self.args.emg_host, self.args.emg_port), flush=True)
        print("  EEG UDP: {}:{}".format(self.args.eeg_host, self.args.eeg_port), flush=True)
        print("  toggle command: {}".format(self.toggle_command), flush=True)
        print("  target sequence: {}".format(self.target_sequence or "<accept any EEG command>"), flush=True)
        print("  target source: {}".format(self.target_source), flush=True)
        print("  answer gating: {}".format(self.answer_gating), flush=True)
        print("  SSVEP direct answer gating: {}".format(self.ssvep_direct_answer_gating), flush=True)
        print("  SSVEP direct commands: {}".format(sorted(self.ssvep_direct_commands)), flush=True)
        print("  SSVEP MI gate label: {}".format(self.mi_gate_label), flush=True)
        print("  direct MI without SSVEP gate: {}".format(self.allow_direct_mi), flush=True)
        print("  EEG command map: {}".format(self.eeg_command_map or "<identity>"), flush=True)
        print(
            "  arm output: mode={} target={}:{} payload={}".format(
                self.args.arm_output_mode,
                self.args.arm_host,
                self.args.arm_port,
                self.args.arm_payload,
            ),
            flush=True,
        )
        self.start_keyboard_thread()

        try:
            start_time = time.perf_counter()
            while not self.stop_event.is_set():
                if self.args.duration > 0 and time.perf_counter() - start_time >= self.args.duration:
                    break

                readable, _, _ = select.select([self.emg_sock, self.eeg_sock], [], [], 0.1)
                for sock in readable:
                    payload, addr = sock.recvfrom(4096)
                    source = self.sock_to_source[sock]
                    command, meta = parse_command_payload(payload)
                    if isinstance(meta, dict):
                        meta.setdefault("addr", "{}:{}".format(addr[0], addr[1]))
                    self.handle_command(source, command, meta)

                self.drain_keyboard_queue()
        except KeyboardInterrupt:
            print("Stopping hybrid router ...", flush=True)
        finally:
            self.close()

    def close(self):
        self.stop_event.set()
        self.arm_output.close()
        self.emg_sock.close()
        self.eeg_sock.close()
        if self.log_file is not None:
            self.log_file.close()
            print("Saved hybrid router log: {}".format(self.log_path), flush=True)


def make_parser():
    parser = argparse.ArgumentParser(description="Route EMG/EEG commands to robotic arm.")
    parser.add_argument("--emg-host", default="127.0.0.1")
    parser.add_argument("--emg-port", type=int, default=53001)
    parser.add_argument("--eeg-host", default="127.0.0.1")
    parser.add_argument("--eeg-port", type=int, default=53002)
    parser.add_argument("--initial-mode", choices=["emg", "eeg"], default="emg")
    parser.add_argument("--ignore-emg", action="store_true")
    parser.add_argument("--emg-keyboard", action="store_true")
    parser.add_argument("--toggle-command", type=int, default=7)
    parser.add_argument("--target-sequence", default="1,2,3,4,5,6")
    parser.add_argument("--target-source", choices=["event", "sequence", "auto"], default="event")
    parser.add_argument("--answer-gating", action="store_true", default=True)
    parser.add_argument("--no-answer-gating", action="store_false", dest="answer_gating")
    parser.add_argument("--ssvep-direct-answer-gating", action="store_true", default=True)
    parser.add_argument("--no-ssvep-direct-answer-gating", action="store_false", dest="ssvep_direct_answer_gating")
    parser.add_argument("--ssvep-direct-commands", default="5,6")
    parser.add_argument("--mi-gate-label", type=int, default=7)
    parser.add_argument("--allow-direct-mi", action="store_true")
    parser.add_argument(
        "--eeg-command-map",
        default="",
        help='optional EEG label-to-arm command map, for example "1:4,2:5"',
    )
    parser.add_argument("--arm-output-mode", choices=["print", "udp", "both", "none"], default="both")
    parser.add_argument("--arm-host", default="127.0.0.1")
    parser.add_argument("--arm-port", type=int, default=53003)
    parser.add_argument("--arm-payload", choices=["json", "plain"], default="json")
    parser.add_argument("--log-dir", default="")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--duration", type=float, default=0.0)
    return parser


if __name__ == "__main__":
    HybridCommandRouter(make_parser().parse_args()).run()

# -*- coding: utf-8 -*-
"""One-command launcher for MetaBCI collection, training, and online stages.

It starts separate visible PowerShell windows for each long-running component.

Examples
--------
Simulate collection only:
    python demos/brainflow_demos/start_bci_pipeline.py --mode simulate-collect --collect-duration 60

Train manually after collection:
    python demos/brainflow_demos/start_bci_pipeline.py --mode train --npz-file path/to/recording.npz

Real BP collection:
    python demos/brainflow_demos/start_bci_pipeline.py --mode collect --source bp --brainstim on
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path


CREATE_NEW_CONSOLE = 0x00000010 if sys.platform.startswith("win") else 0


def ps_quote(value):
    return "'{}'".format(str(value).replace("'", "''"))


def make_ps_command(cwd, python_exe, script, script_args):
    parts = ["Set-Location {}".format(ps_quote(cwd))]
    command = ["&", ps_quote(python_exe), ps_quote(script)]
    command.extend(ps_quote(item) for item in script_args)
    parts.append(" ".join(command))
    return "; ".join(parts)


def launch_window(name, cwd, python_exe, script, script_args, env_extra=None):
    ps_command = make_ps_command(cwd, python_exe, script, script_args)
    full_command = [
        "powershell.exe",
        "-NoExit",
        "-ExecutionPolicy",
        "Bypass",
        "-Command",
        ps_command,
    ]
    print("[start] {}: {}".format(name, Path(script).name))
    print("        {}".format(" ".join([str(script)] + list(script_args))))
    env = None
    if env_extra:
        import os

        env = os.environ.copy()
        env.update({str(key): str(value) for key, value in env_extra.items()})
    return subprocess.Popen(
        full_command,
        cwd=str(cwd),
        creationflags=CREATE_NEW_CONSOLE,
        env=env,
    )


def run_foreground(name, cwd, python_exe, script, script_args):
    command = [str(python_exe), str(script)] + [str(item) for item in script_args]
    print("[run] {}: {}".format(name, Path(script).name))
    print("      {}".format(" ".join(command)))
    return subprocess.run(command, cwd=str(cwd), check=False)


def start_background(name, cwd, python_exe, script, script_args, env_extra=None):
    command = [str(python_exe), str(script)] + [str(item) for item in script_args]
    print("[bg] {}: {}".format(name, Path(script).name))
    print("     {}".format(" ".join(command)))
    env = None
    if env_extra:
        import os

        env = os.environ.copy()
        env.update({str(key): str(value) for key, value in env_extra.items()})
    return subprocess.Popen(command, cwd=str(cwd), env=env)


def add_option(args_list, name, value):
    if value is not None:
        args_list.extend([name, str(value)])


def add_flag(args_list, name, enabled):
    if enabled:
        args_list.append(name)


def should_start_brainstim(args):
    if args.brainstim == "on":
        return True
    if args.brainstim == "off":
        return False
    if args.mode in ("simulate-collect", "simulate-full"):
        return True
    return args.source == "bp"


def paths_from_here(args):
    this_file = Path(__file__).resolve()
    meta_root = this_file.parents[2]
    project_root = this_file.parents[3]
    python_exe = Path(args.python).resolve() if args.python else Path(sys.executable).resolve()
    brainflow_dir = meta_root / "demos" / "brainflow_demos"
    brainstim_dir = meta_root / "demos" / "brainstim_demos"
    return project_root, meta_root, brainflow_dir, brainstim_dir, python_exe


def make_train_args(args, npz_file=None):
    train_args = []
    add_option(train_args, "--npz-file", npz_file)
    add_option(train_args, "--data-dir", args.save_dir)
    add_option(train_args, "--model-dir", args.model_dir)
    add_option(train_args, "--channels", args.channels)
    add_option(train_args, "--labels", args.classifier_events)
    add_option(train_args, "--epoch-start", args.train_epoch_start)
    add_option(train_args, "--epoch-sec", args.classifier_epoch)
    add_option(train_args, "--window-sec", args.classifier_window)
    add_option(train_args, "--step-sec", args.classifier_step)
    add_option(train_args, "--test-size", args.train_test_size)
    add_option(train_args, "--seed", args.train_seed)
    add_option(train_args, "--decoder-kind", args.train_decoder_kind)
    add_option(train_args, "--decoder-bandpass", args.decoder_bandpass)
    add_option(train_args, "--decoder-notch", args.decoder_notch)
    add_option(train_args, "--model-path", args.train_model_path)
    return train_args


def latest_npz(save_dir, since_time=None):
    paths = sorted(Path(save_dir).glob("*.npz"), key=lambda path: path.stat().st_mtime)
    if since_time is not None:
        paths = [path for path in paths if path.stat().st_mtime >= since_time]
    if not paths:
        raise FileNotFoundError("no .npz recording found in {}".format(save_dir))
    return paths[-1]


def terminate_background(processes):
    for name, proc in reversed(processes):
        if proc.poll() is None:
            print("[stop] {}".format(name))
            try:
                proc.terminate()
            except OSError:
                pass
    for _, proc in reversed(processes):
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass


def print_manual_train_commands(args, npz_file, project_root, python_exe, brainflow_dir):
    train_args = make_train_args(args, npz_file=npz_file)
    pipeline_command = [
        str(python_exe),
        str(brainflow_dir / "start_bci_pipeline.py"),
        "--mode",
        "train",
        "--npz-file",
        str(npz_file),
        "--save-dir",
        args.save_dir,
        "--model-dir",
        args.model_dir,
        "--channels",
        args.channels,
        "--classifier-events",
        args.classifier_events,
        "--classifier-epoch",
        str(args.classifier_epoch),
        "--classifier-window",
        str(args.classifier_window),
        "--classifier-step",
        str(args.classifier_step),
        "--train-decoder-kind",
        args.train_decoder_kind,
    ]
    direct_command = [str(python_exe), str(brainflow_dir / "offline_train_mi.py")] + [
        str(item) for item in train_args
    ]

    print("")
    print("Collection finished. Training is not started automatically.")
    print("Saved NPZ: {}".format(npz_file))
    print("")
    print("Train later with start_bci_pipeline.py:")
    print("cd {}".format(project_root))
    print(" ".join(pipeline_command))
    print("")
    print("Or train directly with offline_train_mi.py:")
    print("cd {}".format(project_root))
    print(" ".join(direct_command))


def run_simulate_collect(args):
    project_root, _, brainflow_dir, brainstim_dir, python_exe = paths_from_here(args)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    started_at = time.time()
    background = []

    print("Simulated collection flow:")
    print("  1. offline_port.py presents the paradigm")
    print("  2. test_signal.py generates fake RDA EEG + simulated labels")
    print("  3. rda_relay.py relays it to local clients")
    print("  4. bp_rda_recorder.py records for {:.1f}s".format(args.collect_duration))
    print("  5. training is manual after collection")
    if not should_start_brainstim(args):
        print("  note: brainstim is disabled by --brainstim off")
    print("")

    test_args = [
        "--host",
        args.host,
        "--port",
        str(args.source_port),
        "--srate",
        str(args.test_srate),
        "--block-samples",
        str(args.test_block_samples),
        "--event-interval-sec",
        str(args.test_event_interval),
        "--effect-size",
        str(args.test_effect_size),
        "--duration",
        str(args.collect_duration + 5.0),
    ]
    add_flag(test_args, "--no-events", args.test_no_events)

    relay_args = [
        "--source-host",
        args.host,
        "--source-port",
        str(args.source_port),
        "--listen-host",
        args.host,
        "--listen-port",
        str(args.relay_port),
        "--status-interval",
        str(args.status_interval),
    ]

    recorder_args = [
        "--host",
        args.host,
        "--port",
        str(args.relay_port),
        "--duration",
        str(args.collect_duration),
        "--save-dir",
        args.save_dir,
        "--session-name",
        args.session_name,
        "--subject",
        str(args.subject),
        "--run",
        str(args.run),
        "--status-interval",
        str(args.status_interval),
    ]
    add_flag(recorder_args, "--packet-debug", args.packet_debug)
    if args.packet_debug_limit is not None:
        add_option(recorder_args, "--packet-debug-limit", args.packet_debug_limit)
    add_flag(recorder_args, "--compressed", args.compressed)
    add_flag(recorder_args, "--no-save-fif", args.no_save_fif)

    try:
        background.append(
            (
                "simulated-rda",
                start_background("simulated-rda", project_root, python_exe, brainflow_dir / "test_signal.py", test_args),
            )
        )
        time.sleep(args.startup_delay)
        background.append(
            (
                "rda-relay",
                start_background("rda-relay", project_root, python_exe, brainflow_dir / "rda_relay.py", relay_args),
            )
        )
        time.sleep(args.startup_delay)

        recorder_proc = start_background(
            "rda-recorder",
            project_root,
            python_exe,
            brainflow_dir / "bp_rda_recorder.py",
            recorder_args,
        )
        background.append(("rda-recorder", recorder_proc))
        time.sleep(args.startup_delay)

        if should_start_brainstim(args):
            background.append(
                (
                    "brainstim",
                    launch_window(
                        "brainstim",
                        project_root,
                        python_exe,
                        brainstim_dir / "offline_port.py",
                        [],
                        env_extra={"METABCI_VISUAL_ONLY_MARKERS": "1"},
                    ),
                )
            )
            time.sleep(args.startup_delay)

        recorder_code = recorder_proc.wait()
        if recorder_code != 0:
            raise RuntimeError("bp_rda_recorder.py exited with code {}".format(recorder_code))
    finally:
        terminate_background(background)

    npz_file = latest_npz(save_dir, since_time=started_at)
    print_manual_train_commands(args, npz_file, project_root, python_exe, brainflow_dir)


def build_processes(args):
    project_root, _, brainflow_dir, brainstim_dir, python_exe = paths_from_here(args)

    processes = []

    def start(name, script, script_args, delay=None):
        proc = launch_window(name, project_root, python_exe, script, script_args)
        processes.append((name, proc))
        time.sleep(args.startup_delay if delay is None else delay)

    if args.mode == "train":
        train_args = make_train_args(args, npz_file=args.npz_file)
        start("offline-train-mi", brainflow_dir / "offline_train_mi.py", train_args, delay=0.0)
        return processes

    if args.source == "test":
        test_args = [
            "--host",
            args.host,
            "--port",
            str(args.source_port),
            "--srate",
            str(args.test_srate),
            "--block-samples",
            str(args.test_block_samples),
            "--event-interval-sec",
            str(args.test_event_interval),
            "--effect-size",
            str(args.test_effect_size),
        ]
        if args.test_duration > 0:
            add_option(test_args, "--duration", args.test_duration)
        add_flag(test_args, "--no-events", args.test_no_events)
        start("simulated-rda", brainflow_dir / "test_signal.py", test_args)
    else:
        print(
            "[info] Using real BP/RDA source at {}:{} . Make sure BrainVision Recorder RDA is already running.".format(
                args.host,
                args.source_port,
            )
        )

    relay_args = [
        "--source-host",
        args.host,
        "--source-port",
        str(args.source_port),
        "--listen-host",
        args.host,
        "--listen-port",
        str(args.relay_port),
        "--status-interval",
        str(args.status_interval),
    ]
    start("rda-relay", brainflow_dir / "rda_relay.py", relay_args)

    if args.mode in ("collect", "online") and not args.no_recorder:
        recorder_args = [
            "--host",
            args.host,
            "--port",
            str(args.relay_port),
            "--save-dir",
            args.save_dir,
            "--session-name",
            args.session_name,
            "--subject",
            str(args.subject),
            "--run",
            str(args.run),
            "--status-interval",
            str(args.status_interval),
        ]
        if args.collect_duration > 0:
            add_option(recorder_args, "--duration", args.collect_duration)
        add_flag(recorder_args, "--packet-debug", args.packet_debug)
        if args.packet_debug_limit is not None:
            add_option(recorder_args, "--packet-debug-limit", args.packet_debug_limit)
        add_flag(recorder_args, "--compressed", args.compressed)
        add_flag(recorder_args, "--no-save-fif", args.no_save_fif)
        start("rda-recorder", brainflow_dir / "bp_rda_recorder.py", recorder_args)

    if args.mode == "online" and not args.no_online:
        online_args = [
            "--host",
            args.host,
            "--port",
            str(args.relay_port),
            "--channels",
            args.channels,
            "--window",
            str(args.window),
            "--refresh",
            str(args.refresh),
            "--classifier-trigger-source",
            "rda",
            "--classifier-events",
            args.classifier_events,
            "--classifier-window",
            str(args.classifier_window),
            "--classifier-step",
            str(args.classifier_step),
            "--classifier-epoch",
            str(args.classifier_epoch),
            "--decoder-kind",
            args.decoder_kind,
        ]
        add_flag(online_args, "--passive", True)
        add_flag(online_args, "--enable-window-classifier", not args.no_classifier)
        add_option(online_args, "--model-path", args.model_path)
        add_option(online_args, "--decoder-bandpass", args.decoder_bandpass)
        add_option(online_args, "--decoder-notch", args.decoder_notch)
        start("online-mi", brainflow_dir / "my_mi_demo.py", online_args)

    if args.mode == "collect" and should_start_brainstim(args):
        start("brainstim", brainstim_dir / "offline_port.py", [], delay=0.0)

    return processes


def stop_processes(processes):
    for name, proc in reversed(processes):
        if proc.poll() is None:
            print("[stop] {}".format(name))
            try:
                proc.terminate()
            except OSError:
                pass


def monitor_processes(processes, args):
    if args.detach:
        print("[info] Detached. Child windows will keep running.")
        return

    print("")
    print("Pipeline is running. Press Ctrl+C here to stop launched processes.")
    print("You can also close each child PowerShell window manually.")
    try:
        while True:
            alive = [(name, proc) for name, proc in processes if proc.poll() is None]
            if not alive:
                print("All launched processes have exited.")
                break
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("")
        print("Stopping pipeline ...")
        stop_processes(processes)


def make_parser():
    parser = argparse.ArgumentParser(description="Start MetaBCI collection, training, or online pipeline.")
    parser.add_argument(
        "--mode",
        choices=["collect", "train", "online", "simulate-collect", "simulate-full"],
        default="collect",
        help="collect saves data; train trains from saved NPZ; online starts realtime decoding; simulate-collect records fake data and does not train",
    )
    parser.add_argument(
        "--source",
        choices=["test", "bp"],
        default="test",
        help="test starts test_signal.py; bp uses an already-running BrainVision Recorder RDA source",
    )
    parser.add_argument("--python", default=None, help="python executable; default is current interpreter")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--source-port", type=int, default=51244)
    parser.add_argument("--relay-port", type=int, default=51245)
    parser.add_argument("--startup-delay", type=float, default=1.0)
    parser.add_argument("--status-interval", type=float, default=2.0)
    parser.add_argument("--collect-duration", type=float, default=60.0)
    parser.add_argument("--detach", action="store_true", help="start child windows and exit launcher")

    parser.add_argument(
        "--brainstim",
        choices=["auto", "on", "off"],
        default="auto",
        help="auto starts brainstim for real BP and simulate-collect modes",
    )
    parser.add_argument("--no-recorder", action="store_true")
    parser.add_argument("--no-online", action="store_true")

    parser.add_argument("--save-dir", default="MetaBCI/data/bp_rda")
    parser.add_argument("--model-dir", default="MetaBCI/data/models/mi")
    parser.add_argument("--session-name", default="bp_rda")
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--packet-debug", action="store_true")
    parser.add_argument("--packet-debug-limit", type=int, default=20)
    parser.add_argument("--compressed", action="store_true")
    parser.add_argument("--no-save-fif", action="store_true")

    parser.add_argument("--channels", default="c3,cz,c4")
    parser.add_argument("--window", type=float, default=8.0)
    parser.add_argument("--refresh", type=float, default=0.02)
    parser.add_argument("--no-classifier", action="store_true")
    parser.add_argument("--classifier-events", default="1,2")
    parser.add_argument("--classifier-window", type=float, default=1.0)
    parser.add_argument("--classifier-step", type=float, default=1.0)
    parser.add_argument("--classifier-epoch", type=float, default=4.0)
    parser.add_argument("--decoder-kind", choices=["bandpower_mi", "csp_lda", "joblib"], default="bandpower_mi")
    parser.add_argument("--decoder-bandpass", default="8,30")
    parser.add_argument("--decoder-notch", default=None)
    parser.add_argument("--model-path", default=None)

    parser.add_argument("--npz-file", default=None, help="used by --mode train")
    parser.add_argument("--train-model-path", default=None)
    parser.add_argument("--train-decoder-kind", choices=["csp_lda", "bandpower_mi"], default="csp_lda")
    parser.add_argument("--train-epoch-start", type=float, default=0.0)
    parser.add_argument("--train-test-size", type=float, default=0.3)
    parser.add_argument("--train-seed", type=int, default=20260701)

    parser.add_argument("--test-srate", type=float, default=1000.0)
    parser.add_argument("--test-block-samples", type=int, default=25)
    parser.add_argument("--test-event-interval", type=float, default=6.0)
    parser.add_argument("--test-effect-size", type=float, default=0.0)
    parser.add_argument("--test-duration", type=float, default=0.0, help="only used by windowed --mode collect/online; 0 streams forever")
    parser.add_argument("--test-no-events", action="store_true")
    return parser


def main():
    args = make_parser().parse_args()
    if args.mode in ("simulate-collect", "simulate-full"):
        if args.mode == "simulate-full":
            print("[info] --mode simulate-full is kept as an alias; it now collects only and does not train.")
        args.source = "test"
        run_simulate_collect(args)
    else:
        processes = build_processes(args)
        monitor_processes(processes, args)


if __name__ == "__main__":
    main()

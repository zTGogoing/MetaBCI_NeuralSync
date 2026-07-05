# -*- coding: utf-8 -*-
"""One-command launcher for MetaBCI collection, training, and online stages.

It starts separate visible PowerShell windows for each long-running component.

Examples
--------
Simulate collection only:
    python MetaBCI/mycode/start_bci_pipeline.py --mode simulate-collect --collect-duration 60

Train manually after collection:
    python MetaBCI/mycode/start_bci_pipeline.py --mode train --npz-file path/to/recording.npz

Real BP collection:
    python MetaBCI/mycode/start_bci_pipeline.py --mode collect --source bp --brainstim on
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from bci_experiment_config import (
    DECODE_STEP_SEC,
    DECODE_WINDOW_SEC,
    FORMAL_EEG_CHANNELS_CSV,
    FORMAL_EEG_SRATE,
)

CREATE_NEW_CONSOLE = 0x00000010 if sys.platform.startswith("win") else 0


# ==================== User Config ====================
#
# You can run this file directly after editing this section.
# Command-line arguments still work and will override these defaults.
#
# CONFIG_MODE:
#   "simulate-collect" = show paradigm + simulated EEG/RDA + save NPZ, no training
#   "collect"          = real BP/RDA + save NPZ
#   "train"            = legacy simple MI trainer from an existing NPZ
#   "online"           = legacy online mode
#
# CONFIG_SOURCE:
#   "test" = use test_signal.py as simulated RDA source
#   "bp"   = use real BrainVision Recorder/BP RDA

CONFIG_MODE = "collect"
CONFIG_SOURCE = "bp"
CONFIG_BRAINSTIM = "on"

CONFIG_HOST = "127.0.0.1"
CONFIG_SOURCE_PORT = 51244
CONFIG_RELAY_PORT = 51245
# 0 means record until you stop bp_rda_recorder.py manually.
# Formal offline paradigms are much longer than 120s:
#   Offline MI: 30s baseline + 4 labels * 20 trials * (1+4+2)s + 2s ~= 592s
#   Offline SSVEP: 30s baseline + 3 labels * 40 trials * (1+4+2)s + 2s ~= 872s
CONFIG_COLLECT_DURATION = 0.0
CONFIG_PACKET_DEBUG = True
CONFIG_NO_SAVE_FIF = True

CONFIG_SAVE_DIR = str(Path(__file__).resolve().parent / "data" / "bp_rda")
CONFIG_MODEL_DIR = str(Path(__file__).resolve().parent / "data" / "models" / "mi")
CONFIG_FINAL_SSVEP_MODEL_PATH = str(Path(__file__).resolve().parent / "data" / "models" / "ssvep" / "ssvep_fbtdca_self.joblib")
CONFIG_FINAL_MI_MODEL_PATH = str(Path(__file__).resolve().parent / "data" / "models" / "mi_final" / "mi_secnet_self.joblib")
CONFIG_SESSION_NAME = "bp_rda"
CONFIG_SUBJECT = 1
CONFIG_RUN = 1

# Simulated signal settings, only used by CONFIG_SOURCE="test" or
# CONFIG_MODE="simulate-collect".
CONFIG_TEST_SRATE = FORMAL_EEG_SRATE
CONFIG_TEST_BLOCK_SAMPLES = 25
CONFIG_TEST_EVENT_INTERVAL = 6.0
CONFIG_TEST_EFFECT_SIZE = 0.0
CONFIG_TEST_NO_EVENTS = False
CONFIG_TEST_CHANNELS = FORMAL_EEG_CHANNELS_CSV

# Offline training settings.
CONFIG_NPZ_FILE = ""
CONFIG_CHANNELS = FORMAL_EEG_CHANNELS_CSV
CONFIG_LABELS = "1,2,3,4"
CONFIG_TRAIN_DECODER_KIND = "csp_lda"
CONFIG_TRAIN_EPOCH_START = 0.0
CONFIG_EPOCH_SEC = 4.0
CONFIG_WINDOW_SEC = DECODE_WINDOW_SEC
CONFIG_STEP_SEC = DECODE_STEP_SEC
CONFIG_TRAIN_TEST_SIZE = 0.3
CONFIG_TRAIN_SEED = 20260701
CONFIG_DECODER_BANDPASS = "4,40"
CONFIG_DECODER_NOTCH = None
CONFIG_TRAIN_MODEL_PATH = ""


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
    if value is not None and str(value) != "":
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
    meta_root = None
    for parent in this_file.parents:
        if (parent / "metabci").is_dir():
            meta_root = parent
            break
    if meta_root is None:
        raise RuntimeError("Could not find MetaBCI package root containing 'metabci'.")
    project_root = meta_root.parent
    python_exe = Path(args.python).resolve() if args.python else Path(sys.executable).resolve()
    brainflow_dir = this_file.parent
    brainstim_dir = this_file.parent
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


def print_effective_config(args):
    project_root, meta_root, brainflow_dir, brainstim_dir, python_exe = paths_from_here(args)
    source_mode = "simulated test_signal.py" if args.source == "test" else "real BrainVision Recorder / BP RDA"
    if args.mode in ("simulate-collect", "simulate-full"):
        source_mode = "simulated test_signal.py"

    print("")
    print("========== MetaBCI Train Pipeline Config ==========")
    print("Workspace        : {}".format(project_root))
    print("MetaBCI root     : {}".format(meta_root))
    print("mycode dir       : {}".format(brainflow_dir))
    print("Python           : {}".format(python_exe))
    print("")
    print("[Stage]")
    print("mode             : {}".format(args.mode))
    print("source           : {} ({})".format(args.source, source_mode))
    print("brainstim        : {}".format(args.brainstim))
    print("")
    print("[RDA Ports]")
    print("source RDA       : {}:{}".format(args.host, args.source_port))
    print("relay output     : {}:{}".format(args.host, args.relay_port))
    print("")
    print("[Simulated Signal: used when --source test or --mode simulate-collect]")
    print("test_signal.py   : {}".format(brainflow_dir / "test_signal.py"))
    print("test_channels    : {}".format(args.test_channels))
    print("test_srate       : {} Hz".format(args.test_srate))
    print("test_block       : {} samples/block".format(args.test_block_samples))
    print("test_event_gap   : {} s".format(args.test_event_interval))
    print("test_effect_size : {}".format(args.test_effect_size))
    print("test_no_events   : {}".format(args.test_no_events))
    print("")
    print("[Real BP Signal: used when --source bp]")
    print("BP/RDA required  : BrainVision Recorder RDA must already run on {}:{}".format(
        args.host,
        args.source_port,
    ))
    print("test_signal.py   : not started when --source bp")
    print("")
    print("[Recording]")
    print("recorder         : {}".format(brainflow_dir / "bp_rda_recorder.py"))
    print("collect_duration : {} s (0 means until Ctrl+C in collect mode)".format(args.collect_duration))
    print("save_dir         : {}".format(args.save_dir))
    print("session          : {}".format(args.session_name))
    print("subject/run      : sub{:02d} run{:02d}".format(args.subject, args.run))
    print("packet_debug     : {}".format(args.packet_debug))
    print("save_fif         : {}".format(not args.no_save_fif))
    print("")
    print("[Offline Training]")
    print("legacy trainer   : {}".format(brainflow_dir / "offline_train_mi.py"))
    print("SSVEP trainer    : {}".format(brainflow_dir / "Offline_ssvep_final_self.py"))
    print("MI trainer       : {}".format(brainflow_dir / "Offline_mi_final_self.py"))
    print("npz_file         : {}".format(args.npz_file or "latest/newly collected file"))
    print("model_dir        : {}".format(args.model_dir))
    print("final SSVEP model: {}".format(CONFIG_FINAL_SSVEP_MODEL_PATH))
    print("final MI model   : {}".format(CONFIG_FINAL_MI_MODEL_PATH))
    print("model_path       : {}".format(args.train_model_path or "auto"))
    print("channels         : {}".format(args.channels))
    print("labels           : {}".format(args.classifier_events))
    print("epoch_start      : {} s".format(args.train_epoch_start))
    print("epoch_sec        : {} s".format(args.classifier_epoch))
    print("window/step      : {} s / {} s".format(args.classifier_window, args.classifier_step))
    print("decoder          : {}".format(args.train_decoder_kind))
    print("bandpass/notch   : {} / {}".format(args.decoder_bandpass, args.decoder_notch))
    print("test_size        : {}".format(args.train_test_size))
    print("===================================================")
    print("")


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
    if args.collect_duration > 0:
        print("  4. bp_rda_recorder.py records for {:.1f}s".format(args.collect_duration))
    else:
        print("  4. bp_rda_recorder.py records until you stop it with Ctrl+C")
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
        "--channels",
        args.test_channels,
        "--block-samples",
        str(args.test_block_samples),
        "--event-interval-sec",
        str(args.test_event_interval),
        "--effect-size",
        str(args.test_effect_size),
    ]
    if args.collect_duration > 0:
        add_option(test_args, "--duration", args.collect_duration + 5.0)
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
            "--channels",
            args.test_channels,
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
        default=CONFIG_MODE,
        help="collect saves data; train trains from saved NPZ; online starts realtime decoding; simulate-collect records fake data and does not train",
    )
    parser.add_argument(
        "--source",
        choices=["test", "bp"],
        default=CONFIG_SOURCE,
        help="test starts test_signal.py; bp uses an already-running BrainVision Recorder RDA source",
    )
    parser.add_argument("--python", default=None, help="python executable; default is current interpreter")
    parser.add_argument("--host", default=CONFIG_HOST)
    parser.add_argument("--source-port", type=int, default=CONFIG_SOURCE_PORT)
    parser.add_argument("--relay-port", type=int, default=CONFIG_RELAY_PORT)
    parser.add_argument("--startup-delay", type=float, default=1.0)
    parser.add_argument("--status-interval", type=float, default=2.0)
    parser.add_argument("--collect-duration", type=float, default=CONFIG_COLLECT_DURATION)
    parser.add_argument("--detach", action="store_true", help="start child windows and exit launcher")
    parser.add_argument("--show-config", action="store_true", help="print resolved configuration and exit")

    parser.add_argument(
        "--brainstim",
        choices=["auto", "on", "off"],
        default=CONFIG_BRAINSTIM,
        help="auto starts brainstim for real BP and simulate-collect modes",
    )
    parser.add_argument("--no-recorder", action="store_true")
    parser.add_argument("--no-online", action="store_true")

    parser.add_argument("--save-dir", default=CONFIG_SAVE_DIR)
    parser.add_argument("--model-dir", default=CONFIG_MODEL_DIR)
    parser.add_argument("--session-name", default=CONFIG_SESSION_NAME)
    parser.add_argument("--subject", type=int, default=CONFIG_SUBJECT)
    parser.add_argument("--run", type=int, default=CONFIG_RUN)
    parser.add_argument("--packet-debug", action="store_true", default=CONFIG_PACKET_DEBUG)
    parser.add_argument("--no-packet-debug", action="store_false", dest="packet_debug")
    parser.add_argument("--packet-debug-limit", type=int, default=20)
    parser.add_argument("--compressed", action="store_true")
    parser.add_argument("--no-save-fif", action="store_true", default=CONFIG_NO_SAVE_FIF)
    parser.add_argument("--save-fif", action="store_false", dest="no_save_fif")

    parser.add_argument("--channels", default=CONFIG_CHANNELS)
    parser.add_argument("--window", type=float, default=8.0)
    parser.add_argument("--refresh", type=float, default=0.02)
    parser.add_argument("--no-classifier", action="store_true")
    parser.add_argument("--classifier-events", default=CONFIG_LABELS)
    parser.add_argument("--classifier-window", type=float, default=CONFIG_WINDOW_SEC)
    parser.add_argument("--classifier-step", type=float, default=CONFIG_STEP_SEC)
    parser.add_argument("--classifier-epoch", type=float, default=CONFIG_EPOCH_SEC)
    parser.add_argument("--decoder-kind", choices=["bandpower_mi", "csp_lda", "joblib"], default="bandpower_mi")
    parser.add_argument("--decoder-bandpass", default=CONFIG_DECODER_BANDPASS)
    parser.add_argument("--decoder-notch", default=CONFIG_DECODER_NOTCH)
    parser.add_argument("--model-path", default=None)

    parser.add_argument("--npz-file", default=CONFIG_NPZ_FILE, help="used by --mode train")
    parser.add_argument("--train-model-path", default=CONFIG_TRAIN_MODEL_PATH)
    parser.add_argument("--train-decoder-kind", choices=["csp_lda", "bandpower_mi"], default=CONFIG_TRAIN_DECODER_KIND)
    parser.add_argument("--train-epoch-start", type=float, default=CONFIG_TRAIN_EPOCH_START)
    parser.add_argument("--train-test-size", type=float, default=CONFIG_TRAIN_TEST_SIZE)
    parser.add_argument("--train-seed", type=int, default=CONFIG_TRAIN_SEED)

    parser.add_argument("--test-srate", type=float, default=CONFIG_TEST_SRATE)
    parser.add_argument("--test-channels", default=CONFIG_TEST_CHANNELS)
    parser.add_argument("--test-block-samples", type=int, default=CONFIG_TEST_BLOCK_SAMPLES)
    parser.add_argument("--test-event-interval", type=float, default=CONFIG_TEST_EVENT_INTERVAL)
    parser.add_argument("--test-effect-size", type=float, default=CONFIG_TEST_EFFECT_SIZE)
    parser.add_argument("--test-duration", type=float, default=0.0, help="only used by windowed --mode collect/online; 0 streams forever")
    parser.add_argument("--test-no-events", action="store_true", default=CONFIG_TEST_NO_EVENTS)
    parser.add_argument("--test-with-events", action="store_false", dest="test_no_events")
    return parser


def main():
    args = make_parser().parse_args()
    if args.mode in ("simulate-collect", "simulate-full") and args.source != "test":
        print(
            "[info] {} mode always uses simulated test_signal.py, so --source/CONFIG_SOURCE is forced from {} to test.".format(
                args.mode,
                args.source,
            )
        )
        args.source = "test"
    print_effective_config(args)
    if args.show_config:
        return
    if args.mode in ("simulate-collect", "simulate-full"):
        if args.mode == "simulate-full":
            print("[info] --mode simulate-full is kept as an alias; it now collects only and does not train.")
        run_simulate_collect(args)
    else:
        processes = build_processes(args)
        monitor_processes(processes, args)


if __name__ == "__main__":
    main()

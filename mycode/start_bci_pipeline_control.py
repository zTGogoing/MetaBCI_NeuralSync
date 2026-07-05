# -*- coding: utf-8 -*-
"""One-command launcher for online control/classification.

This is the control-stage launcher:

    RDA source/test_signal.py -> rda_relay.py -> online_control.py

It does not train a model. Train first with offline_train_mi.py or
start_bci_pipeline_train.py, then pass the saved .joblib model here.
"""

import argparse
import datetime
import subprocess
import sys
import time
from pathlib import Path

from bci_experiment_config import (
    DECODE_STEP_SEC,
    DECODE_WINDOW_SAMPLES,
    DECODE_WINDOW_SEC,
    FORMAL_EEG_CHANNELS_CSV,
    FORMAL_EEG_SRATE,
)

CREATE_NEW_CONSOLE = 0x00000010 if sys.platform.startswith("win") else 0
THIS_DIR = Path(__file__).resolve().parent


# =========================
# User config: edit here.
# =========================
# "bp": use BrainProducts/BrainVision RDA from CONFIG_HOST:CONFIG_SOURCE_PORT.
# "test": start test_signal.py and use simulated RDA data.
CONFIG_SOURCE = "bp"

CONFIG_HOST = "127.0.0.1"
CONFIG_SOURCE_PORT = 51244
CONFIG_RELAY_PORT = 51245

CONFIG_MODEL_PATH = ""
CONFIG_MODEL_DIR = str(THIS_DIR / "data" / "models" / "mi")
CONFIG_CHANNELS = FORMAL_EEG_CHANNELS_CSV

# Raw continuous EEG recording. This starts bp_rda_recorder.py and saves the
# full RDA stream from the relay.
CONFIG_SAVE_RAW_EEG = True
CONFIG_RAW_EEG_SAVE_DIR = str(THIS_DIR / "data" / "control_recordings")
CONFIG_RUN_ID = ""

# Online control logging. This saves every CONTROL_RESULT row, and optionally
# the 1-second EEG windows used by the decoder.
CONFIG_SAVE_CONTROL_LOG = True
CONFIG_CONTROL_LOG_DIR = str(THIS_DIR / "data" / "control_logs")
CONFIG_SAVE_CONTROL_WINDOWS = True
CONFIG_CONTROL_WINDOW_SAVE_EVERY = 1

# Old online_control mode only. The default hybrid EEG controller below is
# trigger-gated by RDA labels from online_UI_test.py.
CONFIG_CLASSIFIER_TRIGGER_SOURCE = "continuous"
CONFIG_CLASSIFIER_EVENTS = "1,2"
CONFIG_CLASSIFIER_WINDOW = DECODE_WINDOW_SEC
CONFIG_CLASSIFIER_STEP = DECODE_STEP_SEC
CONFIG_CLASSIFIER_EPOCH = 4.0
CONFIG_DECODER_BANDPASS = "4,40"
CONFIG_DECODER_NOTCH = "49,51"

# Realtime EEG command routing.
# Current formal run is EEG-only and MI-only: EMG is ignored, SSVEP decoding is
# disabled, and 1-4 labels are decoded directly by the MI model.
CONFIG_START_HYBRID_ROUTER = True
CONFIG_EEG_CONTROLLER = "hybrid"  # hybrid or online_control
CONFIG_INITIAL_CONTROL_MODE = "eeg"
CONFIG_IGNORE_EMG = True
CONFIG_EMG_COMMAND_HOST = "127.0.0.1"
CONFIG_EMG_COMMAND_PORT = 53001
CONFIG_EMG_KEYBOARD = False
CONFIG_SIMULATED_EMG = False
CONFIG_SIMULATED_EMG_SEQUENCE = "1,2,3,4,5,6"
CONFIG_SIMULATED_EMG_INTERVAL = 1.0
CONFIG_SIMULATED_EMG_DURATION = 0.0
CONFIG_EEG_COMMAND_HOST = "127.0.0.1"
CONFIG_EEG_COMMAND_PORT = 53002
CONFIG_TOGGLE_COMMAND = 7
CONFIG_EEG_COMMAND_MAP = ""
CONFIG_EEG_TARGET_SEQUENCE = "1,2,3,4"
CONFIG_EEG_TARGET_SOURCE = "event"  # event, sequence, auto
CONFIG_EEG_ANSWER_GATING = True
CONFIG_SSVEP_DIRECT_COMMANDS = "5,6"
CONFIG_SSVEP_DIRECT_ANSWER_GATING = True
CONFIG_MI_GATE_LABEL = 7
CONFIG_ALLOW_DIRECT_MI = True
CONFIG_ARM_OUTPUT_MODE = "both"  # print, udp, both, none

#CONFIG_ARM_HOST = "127.0.0.1"
CONFIG_ARM_HOST = "10.40.157.228"
CONFIG_ARM_PORT = 53003
CONFIG_ARM_PAYLOAD = "plain"  # json or plain
CONFIG_HYBRID_LOG_DIR = str(THIS_DIR / "data" / "hybrid_logs")

# Staged EEG controller config. In MI-only mode, SSVEP is not loaded because
# CONFIG_DIRECT_MI_EVENTS covers all CONFIG_EEG_TRIGGER_EVENTS.
CONFIG_SSVEP_MODEL_PATH = ""
CONFIG_SSVEP_CHANNELS = FORMAL_EEG_CHANNELS_CSV
CONFIG_SSVEP_BANDPASS = "7,55"
CONFIG_SSVEP_NOTCH = None
CONFIG_SSVEP_LABEL_MAP = "0:5,1:6,2:7,5:5,6:6,7:7"
CONFIG_MOCK_SSVEP_SEQUENCE = ""

# New MetaNet artifact style:
#   *_meta.joblib contains paths to:
#       *_final_epoch_params.pt
#       *_best_valid_loss_params.pt
# Set this to your newly saved *_meta.joblib file.
# Old joblib model packages are still supported.
CONFIG_MI_MODEL_PATH = str(THIS_DIR / "data" / "models" / "mi_final" / "mi_metanet_19ch_vhdr_fixed_split_meta.joblib")

# Which trained weight to use when CONFIG_MI_MODEL_PATH points to a new *_meta.joblib:
#   "best"  = valid_loss best epoch
#   "final" = final epoch
CONFIG_MI_WEIGHT_CHOICE = "final"

# If True and the MI model path is a new *_meta.joblib, the launcher will copy
# offline preprocessing settings from the meta file into realtime args:
# channels, bandpass, srate, window length, and window samples.
CONFIG_AUTO_SYNC_MI_FROM_META = True

# If True, raise an error when a critical realtime/offline setting cannot be matched.
# If False, only print warnings.
CONFIG_STRICT_MI_META_CHECK = True

# Runtime folder used to write a small selected-weight meta file.
# The downstream decoder receives this selected meta path as --mi-model-path.
CONFIG_RUNTIME_SELECTED_MODEL_DIR = str(THIS_DIR / "data" / "models" / "runtime_selected")

CONFIG_MI_CHANNELS = FORMAL_EEG_CHANNELS_CSV
CONFIG_MI_LABEL_MAP = "0:1,1:2,2:3,3:4"
# Scale realtime BP/RDA amplitudes to the same order as the offline VHDR
# training windows. For the 2026-07-04 BP recordings, filtered realtime std was
# about 70-75 while offline train/test window std was about 3, so 0.04 is a
# good first calibration.
CONFIG_MI_INPUT_SCALE = 0.04
# Empty string uses the real MI model. For system testing without model output,
# set this to "random:1,2,3,4" or a deterministic sequence such as "1,2,3,4".

#CONFIG_MOCK_MI_SEQUENCE = "random:1,2,3,4"
CONFIG_MOCK_MI_SEQUENCE = ""



CONFIG_HYBRID_EEG_LOG_DIR = str(THIS_DIR / "data" / "hybrid_eeg_logs")
CONFIG_EEG_DECODE_MODE = "trigger"  # trigger or continuous
CONFIG_EEG_TRIGGER_EVENTS = "1,2,3,4"
CONFIG_DIRECT_MI_EVENTS = "1,2,3,4"
CONFIG_MODEL_TARGET_SRATE = FORMAL_EEG_SRATE
CONFIG_MODEL_TARGET_WINDOW_SAMPLES = DECODE_WINDOW_SAMPLES
CONFIG_TEST_SRATE = FORMAL_EEG_SRATE
CONFIG_TEST_BLOCK_SAMPLES = 25

# Online visual paradigm. This is started by this launcher so the UI receives
# realtime decoder status without opening a second Python file manually.
CONFIG_START_UI = True
CONFIG_UI_MARKER_PORT = "COM6"
CONFIG_UI_DEVICE_TYPE = "BrainProducts"
CONFIG_UI_FULLSCREEN = True
CONFIG_UI_NO_GUI_FRAME = True
CONFIG_UI_SCREEN_ID = 0
CONFIG_UI_WIN_WIDTH = 1920
CONFIG_UI_WIN_HEIGHT = 1080
CONFIG_UI_STATUS_HOST = "127.0.0.1"
CONFIG_UI_STATUS_PORT = 53004
CONFIG_UI_START_DELAY = 1.0

# MI-only path planning. Edit this sequence to design the 1-4 movement path.
# Label mapping in online_UI_test.py: 1=forward, 2=backward, 3=left, 4=right.
CONFIG_MI_PATH_LABELS = "3,1,2,4,4,3,1,2,1,1,2,4,3"
CONFIG_AUTO_PATH_CONTROL = True
CONFIG_AUTO_PATH_START_COMMAND = 5
CONFIG_AUTO_PATH_END_COMMAND = 6
CONFIG_HIDE_SSVEP_UI = True


def ps_quote(value):
    return "'{}'".format(str(value).replace("'", "''"))


def make_ps_command(cwd, python_exe, script, script_args):
    command = ["&", ps_quote(python_exe), ps_quote(script)]
    command.extend(ps_quote(item) for item in script_args)
    return "Set-Location {}; {}".format(ps_quote(cwd), " ".join(command))


def launch_window(name, cwd, python_exe, script, script_args):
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
    print("        {}".format(" ".join([str(script)] + [str(item) for item in script_args])))
    return subprocess.Popen(
        full_command,
        cwd=str(cwd),
        creationflags=CREATE_NEW_CONSOLE,
    )


def add_option(args_list, name, value):
    if value is not None and str(value) != "":
        args_list.extend([name, str(value)])


def add_flag(args_list, name, enabled):
    if enabled:
        args_list.append(name)


def default_run_id():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def parse_int_list(value):
    if value is None or str(value).strip() == "":
        return []
    return [int(item.strip()) for item in str(value).split(",") if item.strip()]


def labels_to_standard_sequence(value):
    label_to_task = {
        1: "forward",
        2: "backward",
        3: "left",
        4: "right",
    }
    labels = parse_int_list(value)
    if not labels:
        raise ValueError("MI path labels cannot be empty.")
    bad = [label for label in labels if label not in label_to_task]
    if bad:
        raise ValueError("MI path labels must be 1-4, got {}".format(bad))
    return ",".join(label_to_task[label] for label in labels)


def trigger_events_need_ssvep(args):
    if args.eeg_controller != "hybrid":
        return False
    if args.eeg_decode_mode == "continuous":
        return True
    trigger_events = set(parse_int_list(args.eeg_trigger_events))
    direct_mi_events = set(parse_int_list(args.direct_mi_events))
    if not trigger_events:
        return True
    return bool(trigger_events - direct_mi_events)


def sanitize_name(value):
    text = str(value or "").strip()
    return "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in text)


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
    mycode_dir = this_file.parent
    python_exe = Path(args.python).resolve() if args.python else Path(sys.executable).resolve()
    return project_root, mycode_dir, python_exe


def latest_joblib(model_dirs):
    searched = []
    models = []
    for model_dir in model_dirs:
        path = Path(model_dir)
        searched.append(str(path))
        if path.exists():
            models.extend(path.glob("**/*.joblib"))
    models = sorted(models, key=lambda path: path.stat().st_mtime)
    if not models:
        raise FileNotFoundError(
            "No .joblib model found in {}. Pass --model-path or train a model first.".format(
                "; ".join(searched)
            )
        )
    return models[-1]



def parse_csv_text(value):
    """Parse a comma-separated string into a clean list of strings."""
    if value is None:
        return []
    return [item.strip() for item in str(value).split(",") if item.strip()]


def parse_bandpass_text(value):
    """Parse '4,40' into (4.0, 40.0)."""
    if value is None or str(value).strip() == "":
        return None
    text = str(value).strip().lower()
    if text in ("none", "off", "false"):
        return None
    parts = [float(item.strip()) for item in text.split(",") if item.strip()]
    if len(parts) != 2:
        raise ValueError("bandpass must be 'low,high', got {}".format(value))
    return (parts[0], parts[1])


def meta_bandpass_text(meta):
    """Convert offline meta bandpass_low/high into launcher text such as '4,40'."""
    low = meta.get("bandpass_low", None)
    high = meta.get("bandpass_high", None)
    if low is None and high is None:
        return None
    if low is None or high is None:
        raise ValueError("Only one side of bandpass is present in meta: low={}, high={}".format(low, high))
    return "{:g},{:g}".format(float(low), float(high))


def normalize_channel_list(channels):
    """Normalize channel list for comparison."""
    return [str(item).strip().upper() for item in channels if str(item).strip()]


def is_new_metanet_meta(package):
    """Return True for the new safe-save MetaNet meta.joblib style."""
    if not isinstance(package, dict):
        return False
    required = {"model_name", "n_channels", "n_samples", "channels", "final_params_path"}
    return required.issubset(set(package.keys()))


def is_old_joblib_package(package):
    """Return True for the old joblib package that contains the full model object."""
    if not isinstance(package, dict):
        return False
    required = {"model", "decoder_script", "predict_function", "meta"}
    return required.issubset(set(package.keys()))


def validate_old_joblib_model(path, name, expected_paradigm=None):
    """Validate the old offline model package format."""
    import importlib
    import joblib

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError("{} model file does not exist: {}".format(name, path))
    size = path.stat().st_size
    if size < 128:
        raise RuntimeError(
            "{} model file is too small/corrupt: {} ({} bytes). "
            "Retrain this model before starting realtime control.".format(name, path, size)
        )
    try:
        package = joblib.load(path)
    except Exception as exc:
        raise RuntimeError(
            "Could not load {} model {}: {}: {}. Retrain or replace this .joblib file.".format(
                name,
                path,
                type(exc).__name__,
                exc,
            )
        ) from exc
    if not is_old_joblib_package(package):
        raise RuntimeError("{} model must be an old offline package dict: {}".format(name, path))
    module = importlib.import_module(str(package["decoder_script"]))
    getattr(module, str(package["predict_function"]))
    model = package.get("model")
    meta = dict(package.get("meta") or {})
    if expected_paradigm and str(meta.get("paradigm", "")).upper() != str(expected_paradigm).upper():
        raise RuntimeError(
            "{} model paradigm mismatch: expected {}, got {} in {}".format(
                name,
                expected_paradigm,
                meta.get("paradigm", "<missing>"),
                path,
            )
        )
    print(
        "[check] {} old joblib model OK: {} paradigm={} algorithm={} decoder={}.{} model_type={}".format(
            name,
            path,
            meta.get("paradigm", "<unknown>"),
            meta.get("algorithm", "<unknown>"),
            package.get("decoder_script", "<unknown>"),
            package.get("predict_function", "<unknown>"),
            type(model).__name__,
        )
    )
    return path


def choose_metanet_weight_from_meta(meta, model_path, weight_choice):
    """
    Choose final or best weight from the new safe-save meta.joblib.
    Returns (actual_choice, params_path).
    """
    choice = str(weight_choice or "best").strip().lower()
    if choice not in ("best", "final"):
        raise ValueError("--mi-weight-choice must be 'best' or 'final', got {}".format(weight_choice))

    model_path = Path(model_path)

    if choice == "best":
        params_path = meta.get("best_params_path", None)
        if not params_path:
            print("[warn] best_params_path is missing in {}; fallback to final.".format(model_path))
            choice = "final"
            params_path = meta.get("final_params_path")
    else:
        params_path = meta.get("final_params_path")

    if not params_path:
        raise RuntimeError("No params path found in {}".format(model_path))

    params_path = Path(params_path)
    if not params_path.is_absolute():
        params_path = model_path.parent / params_path

    if not params_path.exists():
        if choice == "best":
            fallback = meta.get("final_params_path", None)
            if fallback:
                fallback = Path(fallback)
                if not fallback.is_absolute():
                    fallback = model_path.parent / fallback
                if fallback.exists():
                    print("[warn] best params not found: {} ; fallback to final: {}".format(params_path, fallback))
                    return "final", fallback
        raise FileNotFoundError("Selected {} params not found: {}".format(choice, params_path))

    return choice, params_path


def sync_realtime_args_from_mi_meta(args, meta, model_path):
    """
    Copy offline preprocessing settings from MI meta into realtime arguments.

    This makes the launched realtime pipeline use the same channel order,
    bandpass, window length, target srate, and target sample count as the offline model.
    """
    problems = []

    # 1) Channel order
    meta_channels = list(meta.get("channels") or [])
    if meta_channels:
        old_channels = args.mi_channels
        args.mi_channels = ",".join(meta_channels)
        args.channels = args.mi_channels
        print("[sync] MI channels from meta: {} -> {}".format(old_channels, args.mi_channels))
    else:
        problems.append("meta missing channels")

    # 2) Bandpass
    try:
        bp_text = meta_bandpass_text(meta)
        if bp_text is not None:
            old_bp = args.decoder_bandpass
            args.decoder_bandpass = bp_text
            print("[sync] MI bandpass from meta: {} -> {}".format(old_bp, args.decoder_bandpass))
    except Exception as exc:
        problems.append("could not sync bandpass: {}".format(exc))

    # 3) Notch
    # Important: your current realtime scripts often use None for notch. The old UI parser
    # expects a frequency pair for notch, not a single 50 Hz value, so we do not force it here.
    offline_notch = meta.get("notch_hz", None)
    if offline_notch not in (None, "", "None"):
        print(
            "[warn] Offline model meta says notch_hz={} Hz, but realtime CONFIG_DECODER_NOTCH is {}. "
            "This launcher does not force notch because downstream scripts may not accept a scalar notch value.".format(
                offline_notch,
                args.decoder_notch,
            )
        )

    # 4) Window length and step
    if meta.get("window_sec", None) is not None:
        old_win = args.classifier_window
        args.classifier_window = float(meta["window_sec"])
        print("[sync] classifier_window from meta: {} -> {}".format(old_win, args.classifier_window))
    else:
        problems.append("meta missing window_sec")

    if meta.get("step_sec", None) is not None:
        old_step = args.classifier_step
        args.classifier_step = float(meta["step_sec"])
        print("[sync] classifier_step from meta: {} -> {}".format(old_step, args.classifier_step))
    else:
        problems.append("meta missing step_sec")

    # 5) Target sampling rate and samples
    if meta.get("target_srate", None) is not None:
        old_srate = args.expected_eeg_srate
        args.expected_eeg_srate = float(meta["target_srate"])
        print("[sync] expected_eeg_srate from meta: {} -> {}".format(old_srate, args.expected_eeg_srate))
    else:
        problems.append("meta missing target_srate")

    if meta.get("n_samples", None) is not None:
        old_samples = args.expected_window_samples
        args.expected_window_samples = int(meta["n_samples"])
        print("[sync] expected_window_samples from meta: {} -> {}".format(old_samples, args.expected_window_samples))
    else:
        problems.append("meta missing n_samples")

    # 6) Label map
    class_to_marker = meta.get("class_to_marker", None)
    if isinstance(class_to_marker, dict) and class_to_marker:
        # New offline model outputs class 0/1/2/3, and class_to_marker maps them back to 1/2/3/4.
        items = sorted((int(k), int(v)) for k, v in class_to_marker.items())
        old_map = args.mi_label_map
        args.mi_label_map = ",".join("{}:{}".format(k, v) for k, v in items)
        print("[sync] MI label map from meta: {} -> {}".format(old_map, args.mi_label_map))
    else:
        print("[warn] meta missing class_to_marker; keeping MI label map: {}".format(args.mi_label_map))

    if problems:
        message = "MI meta {} has problems: {}".format(model_path, "; ".join(problems))
        if args.strict_mi_meta_check:
            raise RuntimeError(message)
        print("[warn] " + message)


def check_realtime_offline_match(args, meta, model_path):
    """
    Verify critical realtime settings against offline model meta.
    Raises if strict mode is enabled.
    """
    errors = []
    warnings = []

    meta_channels = normalize_channel_list(meta.get("channels") or [])
    online_channels = normalize_channel_list(parse_csv_text(args.mi_channels))
    if meta_channels and online_channels and meta_channels != online_channels:
        errors.append("channel order mismatch: offline={} online={}".format(meta_channels, online_channels))

    try:
        meta_bp = parse_bandpass_text(meta_bandpass_text(meta))
        online_bp = parse_bandpass_text(args.decoder_bandpass)
        if meta_bp != online_bp:
            errors.append("bandpass mismatch: offline={} online={}".format(meta_bp, online_bp))
    except Exception as exc:
        warnings.append("could not compare bandpass: {}".format(exc))

    if meta.get("window_sec", None) is not None and abs(float(meta["window_sec"]) - float(args.classifier_window)) > 1e-9:
        errors.append("window_sec mismatch: offline={} online={}".format(meta["window_sec"], args.classifier_window))

    if meta.get("step_sec", None) is not None and abs(float(meta["step_sec"]) - float(args.classifier_step)) > 1e-9:
        errors.append("step_sec mismatch: offline={} online={}".format(meta["step_sec"], args.classifier_step))

    if meta.get("target_srate", None) is not None and abs(float(meta["target_srate"]) - float(args.expected_eeg_srate)) > 1e-9:
        errors.append("target_srate mismatch: offline={} online={}".format(meta["target_srate"], args.expected_eeg_srate))

    if meta.get("n_samples", None) is not None and int(meta["n_samples"]) != int(args.expected_window_samples):
        errors.append("n_samples mismatch: offline={} online={}".format(meta["n_samples"], args.expected_window_samples))

    offline_notch = meta.get("notch_hz", None)
    online_notch = args.decoder_notch
    if offline_notch not in (None, "", "None") and online_notch in (None, "", "None"):
        warnings.append("offline used notch_hz={} Hz, realtime decoder_notch is None".format(offline_notch))

    for item in warnings:
        print("[warn] " + item)

    if errors:
        message = "Realtime/offline MI settings mismatch for {}:\n  - {}".format(
            model_path,
            "\n  - ".join(errors),
        )
        if args.strict_mi_meta_check:
            raise RuntimeError(message)
        print("[warn] " + message)
    else:
        print("[check] Critical realtime/offline MI settings match the meta file.")


def prepare_new_metanet_runtime_meta(model_path, args, run_id):
    """
    Load a new safe-save MetaNet *_meta.joblib, select best/final params,
    optionally sync realtime args, and write a selected-weight runtime meta file.

    The downstream decoder receives the selected runtime meta path as --mi-model-path.
    """
    import joblib

    model_path = Path(model_path)
    meta = joblib.load(model_path)

    if not is_new_metanet_meta(meta):
        raise RuntimeError("Not a new MetaNet meta.joblib: {}".format(model_path))

    actual_choice, params_path = choose_metanet_weight_from_meta(
        meta=meta,
        model_path=model_path,
        weight_choice=args.mi_weight_choice,
    )

    if args.auto_sync_mi_from_meta:
        sync_realtime_args_from_mi_meta(args, meta, model_path)

    check_realtime_offline_match(args, meta, model_path)

    runtime_dir = Path(args.runtime_model_dir)
    runtime_dir.mkdir(parents=True, exist_ok=True)

    selected_meta = dict(meta)
    selected_meta["paradigm"] = str(selected_meta.get("paradigm", "MI"))
    selected_meta["algorithm"] = str(selected_meta.get("algorithm", "MetaNet"))
    selected_meta["selected_weight_choice"] = actual_choice
    selected_meta["selected_params_path"] = str(params_path)
    selected_meta["params_path"] = str(params_path)
    selected_meta["source_meta_path"] = str(model_path)

    runtime_meta_path = runtime_dir / "{}_{}_runtime_meta.joblib".format(
        model_path.stem,
        actual_choice,
    )
    joblib.dump(selected_meta, runtime_meta_path)

    print(
        "[check] MI new MetaNet artifact OK: meta={} choice={} params={} runtime_meta={}".format(
            model_path,
            actual_choice,
            params_path,
            runtime_meta_path,
        )
    )

    return runtime_meta_path


def validate_or_prepare_mi_model(model_path, args, expected_paradigm="MI", run_id=""):
    """
    Accept either:
      1) old full-model joblib package
      2) new safe-save MetaNet *_meta.joblib

    Returns the path that should be passed to the realtime decoder.
    """
    import joblib

    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError("MI model file does not exist: {}".format(model_path))

    package = joblib.load(model_path)

    if is_new_metanet_meta(package):
        return prepare_new_metanet_runtime_meta(model_path, args, run_id=run_id)

    if is_old_joblib_package(package):
        validate_old_joblib_model(model_path, "MI", expected_paradigm=expected_paradigm)
        return model_path

    raise RuntimeError(
        "Unsupported MI model format: {}. Expected either old full-model .joblib package "
        "or new safe-save MetaNet *_meta.joblib.".format(model_path)
    )

def stop_processes(processes):
    for name, proc in reversed(processes):
        if proc.poll() is None:
            if name == "rda-recorder":
                print("[save] rda-recorder is left to save data; press Ctrl+C in its window if it is still running.")
                continue
            print("[stop] {}".format(name))
            try:
                proc.terminate()
            except OSError:
                pass


def monitor_processes(processes, detach):
    if detach:
        print("[info] Detached. Child windows will keep running.")
        return
    print("")
    print("Control pipeline is running.")
    print("Decision CSV is saved by hybrid-router; raw EEG NPZ is saved by rda-recorder.")
    print("For the cleanest NPZ save, press Ctrl+C in the rda-recorder window after the run.")
    print("Press Ctrl+C here to stop other launched processes.")
    try:
        while True:
            alive = [(name, proc) for name, proc in processes if proc.poll() is None]
            if not alive:
                print("All launched processes have exited.")
                break
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("")
        print("Stopping control pipeline ...")
        stop_processes(processes)


def build_processes(args):
    project_root, mycode_dir, python_exe = paths_from_here(args)
    run_id = sanitize_name(args.run_id) or default_run_id()
    recorder_session_name = sanitize_name("{}_{}".format(args.session_name, run_id))
    fallback_model_dir = mycode_dir.parent / "data" / "models" / "mi"
    if args.eeg_controller == "hybrid" and args.mi_model_path:
        model_path = Path(args.mi_model_path)
    else:
        model_path = (
            Path(args.model_path)
            if args.model_path
            else latest_joblib([args.model_dir, fallback_model_dir])
        )
    if not model_path.exists():
        raise FileNotFoundError("model file does not exist: {}".format(model_path))

    if args.eeg_controller == "hybrid":
        if trigger_events_need_ssvep(args) and not args.mock_ssvep_sequence:
            validate_old_joblib_model(args.ssvep_model_path, "SSVEP", expected_paradigm="SSVEP")
        if not args.mock_mi_sequence:
            model_path = validate_or_prepare_mi_model(model_path, args, expected_paradigm="MI", run_id=run_id)
    else:
        model_path = validate_or_prepare_mi_model(model_path, args, expected_paradigm="MI", run_id=run_id)

    processes = []

    def start(name, script, script_args, delay=None):
        proc = launch_window(name, project_root, python_exe, script, script_args)
        processes.append((name, proc))
        time.sleep(args.startup_delay if delay is None else delay)

    print("Using model: {}".format(model_path))
    print("Realtime run_id: {}".format(run_id))
    if args.with_recorder:
        print("Realtime raw EEG NPZ session prefix: {}".format(recorder_session_name))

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
        start("simulated-rda", mycode_dir / "test_signal.py", test_args)
    else:
        print(
            "[info] Using real BP/RDA source at {}:{} . Make sure it is already running.".format(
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
    start("rda-relay", mycode_dir / "rda_relay.py", relay_args)

    if args.with_recorder:
        recorder_args = [
            "--host",
            args.host,
            "--port",
            str(args.relay_port),
            "--save-dir",
            args.save_dir,
            "--session-name",
            recorder_session_name,
            "--subject",
            str(args.subject),
            "--run",
            str(args.run),
            "--status-interval",
            str(args.status_interval),
        ]
        add_flag(recorder_args, "--packet-debug", args.packet_debug)
        add_flag(recorder_args, "--no-save-fif", args.no_save_fif)
        start("rda-recorder", mycode_dir / "bp_rda_recorder.py", recorder_args)

    if args.start_hybrid_router:
        router_args = [
            "--emg-host",
            args.emg_command_host,
            "--emg-port",
            str(args.emg_command_port),
            "--eeg-host",
            args.eeg_command_host,
            "--eeg-port",
            str(args.eeg_command_port),
            "--initial-mode",
            args.initial_control_mode,
            "--toggle-command",
            str(args.toggle_command),
            "--target-sequence",
            args.eeg_target_sequence,
            "--target-source",
            args.eeg_target_source,
            "--ssvep-direct-commands",
            args.ssvep_direct_commands,
            "--mi-gate-label",
            str(args.mi_gate_label),
            "--arm-output-mode",
            args.arm_output_mode,
            "--arm-host",
            args.arm_host,
            "--arm-port",
            str(args.arm_port),
            "--arm-payload",
            args.arm_payload,
            "--log-dir",
            args.hybrid_log_dir,
            "--run-id",
            run_id,
        ]
        add_flag(router_args, "--ignore-emg", args.ignore_emg)
        add_flag(router_args, "--answer-gating", args.eeg_answer_gating)
        if not args.eeg_answer_gating:
            router_args.append("--no-answer-gating")
        add_flag(router_args, "--ssvep-direct-answer-gating", args.ssvep_direct_answer_gating)
        if not args.ssvep_direct_answer_gating:
            router_args.append("--no-ssvep-direct-answer-gating")
        add_flag(router_args, "--allow-direct-mi", args.allow_direct_mi)
        add_option(router_args, "--eeg-command-map", args.eeg_command_map)
        add_flag(router_args, "--emg-keyboard", args.emg_keyboard and not args.ignore_emg)
        start("hybrid-router", mycode_dir / "hybrid_command_router.py", router_args)

    if args.simulated_emg and not args.ignore_emg:
        sim_emg_args = [
            "--host",
            args.emg_command_host,
            "--port",
            str(args.emg_command_port),
            "--sequence",
            args.simulated_emg_sequence,
            "--interval-sec",
            str(args.simulated_emg_interval),
        ]
        if args.simulated_emg_duration > 0:
            add_option(sim_emg_args, "--duration", args.simulated_emg_duration)
        start("simulated-emg", mycode_dir / "simulated_emg_commands.py", sim_emg_args)

    if args.eeg_controller == "hybrid":
        # model_path may be the original old .joblib package, or a runtime-selected
        # new MetaNet *_runtime_meta.joblib that points to either best/final .pt params.
        mi_model_path = Path(model_path)
        hybrid_eeg_args = [
            "--host",
            args.host,
            "--port",
            str(args.relay_port),
            "--eeg-host",
            args.eeg_command_host,
            "--eeg-port",
            str(args.eeg_command_port),
            "--status-host",
            args.ui_status_host,
            "--status-port",
            str(args.ui_status_port),
            "--ssvep-channels",
            args.ssvep_channels,
            "--ssvep-bandpass",
            args.ssvep_bandpass,
            "--ssvep-label-map",
            args.ssvep_label_map,
            "--mi-model-path",
            str(mi_model_path),
            "--mi-channels",
            args.mi_channels,
            "--mi-bandpass",
            args.decoder_bandpass,
            "--mi-label-map",
            args.mi_label_map,
            "--mi-input-scale",
            str(args.mi_input_scale),
            "--window-sec",
            str(args.classifier_window),
            "--step-sec",
            str(args.classifier_step),
            "--expected-srate",
            str(args.expected_eeg_srate),
            "--expected-window-samples",
            str(args.expected_window_samples),
            "--decode-mode",
            args.eeg_decode_mode,
            "--trigger-events",
            args.eeg_trigger_events,
            "--mi-gate-label",
            str(args.mi_gate_label),
            "--log-dir",
            args.hybrid_eeg_log_dir,
            "--save-windows",
        ]
        add_option(hybrid_eeg_args, "--ssvep-model-path", args.ssvep_model_path)
        add_option(hybrid_eeg_args, "--ssvep-notch", args.ssvep_notch)
        add_option(hybrid_eeg_args, "--mock-ssvep-sequence", args.mock_ssvep_sequence)
        add_option(hybrid_eeg_args, "--mi-notch", args.decoder_notch)
        add_option(hybrid_eeg_args, "--mock-mi-sequence", args.mock_mi_sequence)
        add_option(hybrid_eeg_args, "--direct-mi-events", args.direct_mi_events)
        start("hybrid-eeg", mycode_dir / "hybrid_eeg_controller.py", hybrid_eeg_args, delay=0.0)
    else:
        control_args = [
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
            "--passive",
            "--enable-window-classifier",
            "--classifier-trigger-source",
            args.classifier_trigger_source,
            "--classifier-events",
            args.classifier_events,
            "--classifier-window",
            str(args.classifier_window),
            "--classifier-step",
            str(args.classifier_step),
            "--classifier-epoch",
            str(args.classifier_epoch),
            "--decoder-kind",
            "joblib",
            "--model-path",
            str(model_path),
        ]
        add_option(control_args, "--decoder-bandpass", args.decoder_bandpass)
        add_option(control_args, "--decoder-notch", args.decoder_notch)
        if args.eeg_command_port > 0:
            add_option(control_args, "--eeg-command-udp-host", args.eeg_command_host)
            add_option(control_args, "--eeg-command-udp-port", args.eeg_command_port)
        if args.save_control_log:
            add_option(control_args, "--control-log-dir", args.control_log_dir)
            add_option(control_args, "--control-log-name", args.control_log_name)
            add_flag(control_args, "--save-control-windows", args.save_control_windows)
            add_option(control_args, "--control-window-save-every", args.control_window_save_every)
        start("online-control", mycode_dir / "online_control.py", control_args, delay=0.0)
    if args.start_ui:
        standard_sequence = labels_to_standard_sequence(args.mi_path_labels)
        ui_args = [
            "--host",
            args.host,
            "--port",
            str(args.relay_port),
            "--marker-port",
            args.ui_marker_port,
            "--device-type",
            args.ui_device_type,
            "--screen-id",
            str(args.ui_screen_id),
            "--win-width",
            str(args.ui_win_width),
            "--win-height",
            str(args.ui_win_height),
            "--formal-status-host",
            args.ui_status_host,
            "--formal-status-port",
            str(args.ui_status_port),
            "--standard-sequence",
            standard_sequence,
            "--no-require-ssvep-gate-for-mi",
            "--control-udp-host",
            args.eeg_command_host,
            "--control-udp-port",
            str(args.eeg_command_port),
            "--auto-start-command",
            str(args.auto_path_start_command),
            "--auto-end-command",
            str(args.auto_path_end_command),
            "--direct-start",
            "--no-mock-keyboard",
        ]
        add_flag(ui_args, "--auto-path-control", args.auto_path_control)
        add_flag(ui_args, "--hide-ssvep", args.hide_ssvep_ui)
        if args.ui_fullscreen:
            ui_args.append("--fullscreen")
        else:
            ui_args.append("--windowed")
        add_flag(ui_args, "--no-gui-frame", args.ui_no_gui_frame)
        if args.ui_start_delay > 0:
            time.sleep(args.ui_start_delay)
        start("online-ui", mycode_dir / "online_UI_test.py", ui_args, delay=0.0)
    return processes


def make_parser():
    mycode_dir = THIS_DIR
    parser = argparse.ArgumentParser(
        description="Start simulated/real RDA source and online_control.py with a trained model."
    )
    parser.add_argument("--source", choices=["test", "bp"], default=CONFIG_SOURCE)
    parser.add_argument("--python", default=None)
    parser.add_argument("--host", default=CONFIG_HOST)
    parser.add_argument("--source-port", type=int, default=CONFIG_SOURCE_PORT)
    parser.add_argument("--relay-port", type=int, default=CONFIG_RELAY_PORT)
    parser.add_argument("--startup-delay", type=float, default=1.0)
    parser.add_argument("--status-interval", type=float, default=2.0)
    parser.add_argument("--detach", action="store_true")

    parser.add_argument("--model-path", default=CONFIG_MODEL_PATH or None)
    parser.add_argument("--model-dir", default=CONFIG_MODEL_DIR)
    parser.add_argument("--channels", default=CONFIG_CHANNELS)
    parser.add_argument("--window", type=float, default=8.0)
    parser.add_argument("--refresh", type=float, default=0.02)
    parser.add_argument(
        "--classifier-trigger-source",
        choices=["continuous", "rda", "software", "both"],
        default=CONFIG_CLASSIFIER_TRIGGER_SOURCE,
    )
    parser.add_argument("--classifier-events", default=CONFIG_CLASSIFIER_EVENTS)
    parser.add_argument("--classifier-window", type=float, default=CONFIG_CLASSIFIER_WINDOW)
    parser.add_argument("--classifier-step", type=float, default=CONFIG_CLASSIFIER_STEP)
    parser.add_argument("--classifier-epoch", type=float, default=CONFIG_CLASSIFIER_EPOCH)
    parser.add_argument("--decoder-bandpass", default=CONFIG_DECODER_BANDPASS)
    parser.add_argument("--decoder-notch", default=CONFIG_DECODER_NOTCH)

    parser.add_argument("--test-srate", type=float, default=CONFIG_TEST_SRATE)
    parser.add_argument("--test-block-samples", type=int, default=CONFIG_TEST_BLOCK_SAMPLES)
    parser.add_argument("--test-event-interval", type=float, default=6.0)
    parser.add_argument("--test-effect-size", type=float, default=0.0)
    parser.add_argument("--test-duration", type=float, default=0.0)
    parser.add_argument("--test-no-events", action="store_true")

    parser.add_argument("--with-recorder", action="store_true", default=CONFIG_SAVE_RAW_EEG)
    parser.add_argument("--no-recorder", action="store_false", dest="with_recorder")
    parser.add_argument("--save-dir", default=CONFIG_RAW_EEG_SAVE_DIR)
    parser.add_argument("--session-name", default="control")
    parser.add_argument("--run-id", default=CONFIG_RUN_ID, help="shared id for realtime raw .npz and decision .csv")
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--run", type=int, default=1)
    parser.add_argument("--packet-debug", action="store_true")
    parser.add_argument("--no-save-fif", action="store_true")
    parser.add_argument("--save-control-log", action="store_true", dest="save_control_log", default=CONFIG_SAVE_CONTROL_LOG)
    parser.add_argument("--no-control-log", action="store_false", dest="save_control_log")
    parser.add_argument("--control-log-dir", default=CONFIG_CONTROL_LOG_DIR)
    parser.add_argument("--control-log-name", default="control")
    parser.add_argument("--save-control-windows", action="store_true", default=CONFIG_SAVE_CONTROL_WINDOWS)
    parser.add_argument("--no-control-windows", action="store_false", dest="save_control_windows")
    parser.add_argument("--control-window-save-every", type=int, default=CONFIG_CONTROL_WINDOW_SAVE_EVERY)

    parser.add_argument("--eeg-controller", choices=["hybrid", "online_control"], default=CONFIG_EEG_CONTROLLER)
    parser.add_argument("--start-hybrid-router", action="store_true", default=CONFIG_START_HYBRID_ROUTER)
    parser.add_argument("--no-hybrid-router", action="store_false", dest="start_hybrid_router")
    parser.add_argument("--initial-control-mode", choices=["emg", "eeg"], default=CONFIG_INITIAL_CONTROL_MODE)
    parser.add_argument("--ignore-emg", action="store_true", default=CONFIG_IGNORE_EMG)
    parser.add_argument("--use-emg", action="store_false", dest="ignore_emg")
    parser.add_argument("--emg-command-host", default=CONFIG_EMG_COMMAND_HOST)
    parser.add_argument("--emg-command-port", type=int, default=CONFIG_EMG_COMMAND_PORT)
    parser.add_argument("--emg-keyboard", action="store_true", default=CONFIG_EMG_KEYBOARD)
    parser.add_argument("--no-emg-keyboard", action="store_false", dest="emg_keyboard")
    parser.add_argument("--simulated-emg", action="store_true", default=CONFIG_SIMULATED_EMG)
    parser.add_argument("--no-simulated-emg", action="store_false", dest="simulated_emg")
    parser.add_argument("--simulated-emg-sequence", default=CONFIG_SIMULATED_EMG_SEQUENCE)
    parser.add_argument("--simulated-emg-interval", type=float, default=CONFIG_SIMULATED_EMG_INTERVAL)
    parser.add_argument("--simulated-emg-duration", type=float, default=CONFIG_SIMULATED_EMG_DURATION)
    parser.add_argument("--eeg-command-host", default=CONFIG_EEG_COMMAND_HOST)
    parser.add_argument("--eeg-command-port", type=int, default=CONFIG_EEG_COMMAND_PORT)
    parser.add_argument("--toggle-command", type=int, default=CONFIG_TOGGLE_COMMAND)
    parser.add_argument("--eeg-command-map", default=CONFIG_EEG_COMMAND_MAP)
    parser.add_argument("--eeg-target-sequence", default=CONFIG_EEG_TARGET_SEQUENCE)
    parser.add_argument("--eeg-target-source", choices=["event", "sequence", "auto"], default=CONFIG_EEG_TARGET_SOURCE)
    parser.add_argument("--eeg-answer-gating", action="store_true", default=CONFIG_EEG_ANSWER_GATING)
    parser.add_argument("--no-eeg-answer-gating", action="store_false", dest="eeg_answer_gating")
    parser.add_argument("--ssvep-direct-commands", default=CONFIG_SSVEP_DIRECT_COMMANDS)
    parser.add_argument("--ssvep-direct-answer-gating", action="store_true", default=CONFIG_SSVEP_DIRECT_ANSWER_GATING)
    parser.add_argument("--mi-gate-label", type=int, default=CONFIG_MI_GATE_LABEL)
    parser.add_argument("--allow-direct-mi", action="store_true", default=CONFIG_ALLOW_DIRECT_MI)
    parser.add_argument("--no-direct-mi", action="store_false", dest="allow_direct_mi")
    parser.add_argument(
        "--arm-output-mode",
        choices=["print", "udp", "both", "none"],
        default=CONFIG_ARM_OUTPUT_MODE,
    )
    parser.add_argument("--arm-host", default=CONFIG_ARM_HOST)
    parser.add_argument("--arm-port", type=int, default=CONFIG_ARM_PORT)
    parser.add_argument("--arm-payload", choices=["json", "plain"], default=CONFIG_ARM_PAYLOAD)
    parser.add_argument("--hybrid-log-dir", default=CONFIG_HYBRID_LOG_DIR)
    parser.add_argument("--ssvep-model-path", default=CONFIG_SSVEP_MODEL_PATH)
    parser.add_argument("--ssvep-channels", default=CONFIG_SSVEP_CHANNELS)
    parser.add_argument("--ssvep-bandpass", default=CONFIG_SSVEP_BANDPASS)
    parser.add_argument("--ssvep-notch", default=CONFIG_SSVEP_NOTCH)
    parser.add_argument("--ssvep-label-map", default=CONFIG_SSVEP_LABEL_MAP)
    parser.add_argument("--mock-ssvep-sequence", default=CONFIG_MOCK_SSVEP_SEQUENCE)
    parser.add_argument("--mi-model-path", default=CONFIG_MI_MODEL_PATH)
    parser.add_argument(
        "--mi-weight-choice",
        choices=["best", "final"],
        default=CONFIG_MI_WEIGHT_CHOICE,
        help="When --mi-model-path is a new *_meta.joblib, choose best or final MetaNet weights.",
    )
    parser.add_argument(
        "--auto-sync-mi-from-meta",
        action="store_true",
        default=CONFIG_AUTO_SYNC_MI_FROM_META,
        help="Copy channels/bandpass/window/srate/label-map from the new MI meta file into realtime args.",
    )
    parser.add_argument(
        "--no-auto-sync-mi-from-meta",
        action="store_false",
        dest="auto_sync_mi_from_meta",
    )
    parser.add_argument(
        "--strict-mi-meta-check",
        action="store_true",
        default=CONFIG_STRICT_MI_META_CHECK,
        help="Raise an error if critical realtime/offline MI settings mismatch.",
    )
    parser.add_argument(
        "--no-strict-mi-meta-check",
        action="store_false",
        dest="strict_mi_meta_check",
    )
    parser.add_argument("--runtime-model-dir", default=CONFIG_RUNTIME_SELECTED_MODEL_DIR)
    parser.add_argument("--mi-channels", default=CONFIG_MI_CHANNELS)
    parser.add_argument("--mi-label-map", default=CONFIG_MI_LABEL_MAP)
    parser.add_argument("--mi-input-scale", type=float, default=CONFIG_MI_INPUT_SCALE)
    parser.add_argument("--mock-mi-sequence", default=CONFIG_MOCK_MI_SEQUENCE)
    parser.add_argument("--hybrid-eeg-log-dir", default=CONFIG_HYBRID_EEG_LOG_DIR)
    parser.add_argument("--eeg-decode-mode", choices=["trigger", "continuous"], default=CONFIG_EEG_DECODE_MODE)
    parser.add_argument("--eeg-trigger-events", default=CONFIG_EEG_TRIGGER_EVENTS)
    parser.add_argument("--direct-mi-events", default=CONFIG_DIRECT_MI_EVENTS)
    parser.add_argument("--expected-eeg-srate", type=float, default=CONFIG_MODEL_TARGET_SRATE)
    parser.add_argument("--expected-window-samples", type=int, default=CONFIG_MODEL_TARGET_WINDOW_SAMPLES)
    parser.add_argument("--start-ui", action="store_true", default=CONFIG_START_UI)
    parser.add_argument("--no-ui", action="store_false", dest="start_ui")
    parser.add_argument("--ui-marker-port", default=CONFIG_UI_MARKER_PORT)
    parser.add_argument("--ui-device-type", default=CONFIG_UI_DEVICE_TYPE)
    parser.add_argument("--ui-fullscreen", action="store_true", default=CONFIG_UI_FULLSCREEN)
    parser.add_argument("--ui-windowed", action="store_false", dest="ui_fullscreen")
    parser.add_argument("--ui-no-gui-frame", action="store_true", default=CONFIG_UI_NO_GUI_FRAME)
    parser.add_argument("--ui-screen-id", type=int, default=CONFIG_UI_SCREEN_ID)
    parser.add_argument("--ui-win-width", type=int, default=CONFIG_UI_WIN_WIDTH)
    parser.add_argument("--ui-win-height", type=int, default=CONFIG_UI_WIN_HEIGHT)
    parser.add_argument("--ui-status-host", default=CONFIG_UI_STATUS_HOST)
    parser.add_argument("--ui-status-port", type=int, default=CONFIG_UI_STATUS_PORT)
    parser.add_argument("--ui-start-delay", type=float, default=CONFIG_UI_START_DELAY)
    parser.add_argument("--mi-path-labels", default=CONFIG_MI_PATH_LABELS)
    parser.add_argument("--auto-path-control", action="store_true", default=CONFIG_AUTO_PATH_CONTROL)
    parser.add_argument("--no-auto-path-control", action="store_false", dest="auto_path_control")
    parser.add_argument("--auto-path-start-command", type=int, default=CONFIG_AUTO_PATH_START_COMMAND)
    parser.add_argument("--auto-path-end-command", type=int, default=CONFIG_AUTO_PATH_END_COMMAND)
    parser.add_argument("--hide-ssvep-ui", action="store_true", default=CONFIG_HIDE_SSVEP_UI)
    parser.add_argument("--show-ssvep-ui", action="store_false", dest="hide_ssvep_ui")
    parser.add_argument("--show-config", action="store_true")
    return parser


def print_config(args):
    print("Online control pipeline config")
    print("  source: {}".format(args.source))
    print("  RDA source: {}:{}".format(args.host, args.source_port))
    print("  relay output: {}:{}".format(args.host, args.relay_port))
    print("  test source srate: {} Hz".format(args.test_srate))
    print("  test source block: {} samples".format(args.test_block_samples))
    print("  model_path: {}".format(args.model_path or "<latest in model_dir>"))
    print("  model_dir: {}".format(args.model_dir))
    print("  channels: {}".format(args.channels))
    if args.eeg_controller == "online_control":
        print("  classifier_trigger_source: {}".format(args.classifier_trigger_source))
        print("  classifier_events: {}".format(args.classifier_events))
        print("  classifier_epoch: {} s".format(args.classifier_epoch))
    print("  EEG window: {} s".format(args.classifier_window))
    print("  EEG step: {} s".format(args.classifier_step))
    if args.eeg_controller == "hybrid":
        if trigger_events_need_ssvep(args):
            print("  decoder: staged SSVEP first; SSVEP 7 opens MI 1-4")
        else:
            print("  decoder: MI-only direct 1-4, no SSVEP model")
    else:
        print("  decoder: joblib model loaded by online_control.py")
    print("  decoder_bandpass: {}".format(args.decoder_bandpass))
    print("  decoder_notch: {}".format(args.decoder_notch))
    print("  save_raw_eeg: {}".format(args.with_recorder))
    print("  raw_eeg_save_dir: {}".format(args.save_dir))
    print("  run_id: {}".format(args.run_id or "<auto>"))
    print("  raw_eeg_session_prefix: {}_<run_id>".format(args.session_name))
    print("  save_control_log: {}".format(args.save_control_log))
    print("  control_log_dir: {}".format(args.control_log_dir))
    print("  save_control_windows: {}".format(args.save_control_windows))
    print("  control_window_save_every: {}".format(args.control_window_save_every))
    print("  eeg_controller: {}".format(args.eeg_controller))
    print("  start_hybrid_router: {}".format(args.start_hybrid_router))
    print("  hybrid initial mode: {}".format(args.initial_control_mode.upper()))
    print("  EMG ignored: {}".format(args.ignore_emg))
    print("  hybrid rule if EMG is enabled: command {} toggles EMG <-> EEG".format(args.toggle_command))
    print("  EEG target sequence: {}".format(args.eeg_target_sequence))
    print("  EEG target source: {}".format(args.eeg_target_source))
    print("  EEG answer gating: {}".format(args.eeg_answer_gating))
    print("  SSVEP direct commands: {}".format(args.ssvep_direct_commands))
    print("  SSVEP direct answer gating: {}".format(args.ssvep_direct_answer_gating))
    print("  SSVEP MI gate label: {}".format(args.mi_gate_label))
    print("  allow direct MI: {}".format(args.allow_direct_mi))
    print("  EMG command input: {}:{}".format(args.emg_command_host, args.emg_command_port))
    print("  EMG keyboard input: {}".format(args.emg_keyboard))
    print("  simulated EMG: {}".format(args.simulated_emg))
    print("  simulated EMG sequence: {}".format(args.simulated_emg_sequence))
    print("  simulated EMG interval: {} s".format(args.simulated_emg_interval))
    print("  EEG command input: {}:{}".format(args.eeg_command_host, args.eeg_command_port))
    print("  EEG command map: {}".format(args.eeg_command_map or "<identity>"))
    print("  arm output mode: {}".format(args.arm_output_mode))
    print("  arm output target: {}:{}".format(args.arm_host, args.arm_port))
    print("  arm payload: {}".format(args.arm_payload))
    print("  hybrid_log_dir: {}".format(args.hybrid_log_dir))
    print("  ssvep_model_path: {}".format(args.ssvep_model_path or "<mock/required>"))
    print("  ssvep_channels: {} channels".format(len([item for item in args.ssvep_channels.split(",") if item.strip()])))
    print("  ssvep_label_map: {}".format(args.ssvep_label_map))
    print("  mock_ssvep_sequence: {}".format(args.mock_ssvep_sequence or "<off>"))
    print("  mi_model_path: {}".format(args.mi_model_path or "<latest model_path>"))
    print("  mi_weight_choice: {}".format(args.mi_weight_choice))
    print("  auto_sync_mi_from_meta: {}".format(args.auto_sync_mi_from_meta))
    print("  strict_mi_meta_check: {}".format(args.strict_mi_meta_check))
    print("  runtime_model_dir: {}".format(args.runtime_model_dir))
    print("  mi_channels: {} channels".format(len([item for item in args.mi_channels.split(",") if item.strip()])))
    print("  mi_label_map: {}".format(args.mi_label_map))
    print("  mi_input_scale: {}".format(args.mi_input_scale))
    print("  mock_mi_sequence: {}".format(args.mock_mi_sequence or "<off>"))
    print("  hybrid_eeg_log_dir: {}".format(args.hybrid_eeg_log_dir))
    print("  EEG decode mode: {}".format(args.eeg_decode_mode))
    print("  EEG trigger events: {}".format(args.eeg_trigger_events))
    print("  direct MI events: {}".format(args.direct_mi_events))
    print("  MI path labels: {}".format(args.mi_path_labels))
    print("  MI path sequence: {}".format(labels_to_standard_sequence(args.mi_path_labels)))
    print("  auto path control: {}".format(args.auto_path_control))
    print("  auto path start/end commands: {}/{}".format(args.auto_path_start_command, args.auto_path_end_command))
    print("  BP/RDA raw srate: accepted from device; 1.0s raw windows are software-resampled for models")
    print("  model target srate: {} Hz".format(args.expected_eeg_srate))
    print("  model target window samples: {}".format(args.expected_window_samples))
    print("  formal channel count: {}".format(len(FORMAL_EEG_CHANNELS_CSV.split(","))))
    print("  start UI: {}".format(args.start_ui))
    print("  UI marker port: {}".format(args.ui_marker_port))
    print("  UI fullscreen: {}".format(args.ui_fullscreen))
    print("  UI no gui frame: {}".format(args.ui_no_gui_frame))
    print("  UI size: {}x{}".format(args.ui_win_width, args.ui_win_height))
    print("  UI decoder status UDP: {}:{}".format(args.ui_status_host, args.ui_status_port))
    print("  UI hide SSVEP: {}".format(args.hide_ssvep_ui))


def main():
    args = make_parser().parse_args()
    if args.show_config:
        print_config(args)
        return
    processes = build_processes(args)
    monitor_processes(processes, args.detach)


if __name__ == "__main__":
    main()

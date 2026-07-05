# My MetaBCI Workflow

This folder is the working entry point for the current project. Use these files
first; the original MetaBCI framework folders are kept as dependencies.

## Main Commands

Run simulated collection with paradigm display, simulated EEG/RDA, relay, and recorder:

```powershell
& D:/Anaconda/envs/metabci/python.exe MetaBCI/mycode/start_bci_pipeline.py --mode simulate-collect --brainstim on --collect-duration 120 --packet-debug --no-save-fif
```

Run simulated collection without the paradigm window:

```powershell
& D:/Anaconda/envs/metabci/python.exe MetaBCI/mycode/start_bci_pipeline.py --mode simulate-collect --brainstim off --collect-duration 120 --packet-debug --no-save-fif
```

Train manually after collection:

```powershell
& D:/Anaconda/envs/metabci/python.exe MetaBCI/mycode/start_bci_pipeline.py --mode train --npz-file MetaBCI/mycode/data/bp_rda/YOUR_RECORDING.npz
```

Run real BP collection:

```powershell
& D:/Anaconda/envs/metabci/python.exe MetaBCI/mycode/start_bci_pipeline.py --mode collect --source bp --brainstim on --collect-duration 0 --packet-debug
```

Run online decoding later with a trained model:

```powershell
& D:/Anaconda/envs/metabci/python.exe MetaBCI/mycode/start_bci_pipeline_control.py --source test --model-path MetaBCI/mycode/data/models/mi/YOUR_MODEL.joblib
```

Run online decoding with real BP later:

```powershell
& D:/Anaconda/envs/metabci/python.exe MetaBCI/mycode/start_bci_pipeline_control.py --source bp --model-path MetaBCI/mycode/data/models/mi/YOUR_MODEL.joblib
```

## File Roles

- `start_bci_pipeline.py`: one-command launcher for collection, training, and online stages.
- `offline_port.py`: brainstim paradigm display and marker logic.
- `test_signal.py`: simulated BrainVision RDA EEG source.
- `rda_relay.py`: relays one RDA source to recorder and online clients.
- `bp_rda_recorder.py`: always-on EEG recorder; saves `.npz`, marker csv, and optional FIF.
- `offline_train_mi.py`: offline model training from recorder `.npz` files.
- `start_bci_pipeline_control.py`: starts simulated/real RDA and `online_control.py` with a trained model.
- `online_decoders.py`: EEG preprocessing and decoder code used by offline and online scripts.
- `online_control.py`: formal online waveform display and online decoding/control result output.
- `my_mi_demo.py`: older online demo copy; keep it as reference.
- `inspect_bp_rda_npz.py`: inspect and plot saved recorder `.npz` files.
- `figures/`: images used by the paradigm.

## Where To Change Parameters

Collection duration and simulated source settings:

```powershell
start_bci_pipeline.py
--collect-duration
--test-srate
--test-block-samples
--test-event-interval
--test-effect-size
```

Paradigm timing and labels:

```python
offline_port.py
trials_per_class
rest_state_time
prepare_time
cue_time
task_time
rest_time
mi_tasks
ssvep_tasks
```

Offline training windows and algorithm:

```powershell
offline_train_mi.py
--channels C3,CZ,C4
--labels 1,2
--epoch-start 0
--epoch-sec 4
--window-sec 1
--step-sec 1
--decoder-kind csp_lda
```

Your custom EEG algorithm should go in:

```text
online_decoders.py
```

Then register it in `build_online_decoder()`.

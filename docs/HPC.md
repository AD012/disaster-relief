# HPC (Phase 5)

Training code: `src/train.py`, configs `configs/p5_head.yaml` and `configs/p5_lora.yaml`, jobs in `slurm/`.
Phase 5 is finished with `p5_head`. `p5_lora` (LoRA + head) was trained afterwards, on 2026-12-14, after the head-only test results were known; its plan was pre-registered in `docs/log.md`. See [What ran](#what-ran).

## What ran

Facts from `logs/`, `runs/p5_head/run.json`, `runs/p5_lora/run.json` and `sacct`.

| Job | ID | Node | Result |
|---|---|---|---|
| `p5-smoke` (1st) | 4223456 | g-02-05 | Failed at the data check: the data had been copied without the `raw/` level (see [Data layout](#data-layout)). Fixed by hand on the cluster. |
| `p5-smoke` (2nd) | 4223590 | g-01-02 | `SMOKE PASSED`: layout, GPU, versions, data, adapter tests, and both dry runs (head and LoRA). `sacct`: COMPLETED, exit 0:0, elapsed 00:12:34, 0 restarts. The saved log is partial because the earlier failed attempts also wrote to `logs/`; it was not a restart. |
| `p5-train` (`configs/p5_head.yaml`) | 4223638 | g-01-03 | Done. The log shows `restart 0`, and `run.json` records no resumes, so the job was not requeued. Training ran from 2026-11-26 00:07 to 04:36 UTC (4 h 29 min). `sacct`: COMPLETED, exit 0:0, elapsed 04:30:32, 0 restarts. |
| `p5-train` (`configs/p5_lora.yaml`, 1st) | 4301693 | — | Cancelled: a typo produced a wrong config path (`configs/p5_lora.yamlsqueue`). No training ran. |
| — | 4301631 | *pending* | FAILED in the same period; what it was: `sacct` *pending*. |
| `p5-train` (`configs/p5_lora.yaml`) | 4303692 | *pending* | Done at commit `f82d3bd` (clean). `run.json` records no resumes. Training ran from 2026-12-14 17:12 to 19:26 UTC. `sacct` (elapsed, node, restarts): *pending*. |

- **GPU:** NVIDIA GeForce RTX 3090 (24 GB), driver 580.173.02, CUDA 13.0.
- **Training settings:** bf16, batch 2 × gradient accumulation 4 (effective batch 8), 4 data workers.
- **Timing:** about 9.2 min per epoch (median 554 s): about 0.14 s per training tile, plus the full-val eval each epoch.
- **Stopping:** early stopping after epoch 29 (patience 5, min_delta 0.002). Best epoch 24: internal val AP50 0.9036.
- **LoRA + head:** about 9.5 min per epoch (median 571 s). 15 epochs logged (0–14; epoch 0 is the untrained model), early stopping after epoch 14. Best epoch 9: internal val AP50 0.9188. Epoch-0 val AP50 0.8581.
- **Checksums:** `runs/p5_lora/` was checked on the Mac against the cluster's `sha256` list (14 files, all match), kept as `results/p5_lora.sha256`.
- **Walltimes requested:** `train.sbatch` 0-08:00:00, `smoke.sbatch` 0-00:30:00. `--mem` 32G (train) and 16G (smoke) were enough.
- **Versions:**
  - Training on the cluster: Python 3.11.18, `torch 2.6.0+cu124`, `transformers 5.24.1`, `peft 0.22.0` (from `run.json`).
  - Evaluation on the Mac: `transformers 5.22.1`, `peft 0.21.2` (`requirements.lock.txt`), with torch on MPS in fp32.
  - The difference does not affect results. The cluster's epoch-0 val AP50 (untrained model, same weights as zero-shot) was 0.858, reproducing the zero-shot 0.857. The fine-tuned head re-scored on the Mac gives val AP50 0.902, against 0.9036 in the cluster's internal eval.
- **Outputs:**
  - Brought back to the Mac: `runs/p5_head/` and `runs/p5_lora/` (export, `checkpoints/last.pt`, `log.csv`, `run.json`) and `logs/`.
  - Not copied back: `results/metrics/p5-head-train.json`, which `train.py` writes inside the cluster checkout.

## Known

- **Clusters:** UT Dallas **Ganymede2** and **Juno**.
- **Scheduler:** Slurm.
- **Python:** Miniconda through `module load miniconda/4.12.0`. No Docker. The env is the conda **prefix** `$DR_ROOT/env`, not a named env (see [Environment](#environment)).
- **Queues:** preempt queues; jobs can be killed and requeued. `src/train.py --resume auto` and `slurm/train.sbatch` (`--requeue`, signal forwarding, exit code 75 → `scontrol requeue`) handle this.
- **Access:** campus network or UTD VPN required.
- **Partition:** `gpu-preempt`, with `--requeue`.
- **GPU request:** `--gres=gpu:nvidia_geforce_rtx_3090:1` (24 GB). This is what ran. The configs use batch 2 × accum 4 to fit it.
- **Project root:** `DR_ROOT=/mfs/io/groups/zare/Xander/disaster-relief`. Checkpoints and logs go under `runs/` and `logs/` there, **never under scratch**.

## Paths (`DR_ROOT`)

No absolute paths in code or configs. Everything that is not versioned resolves under `$DR_ROOT`.
- **Where `DR_ROOT` comes from:** the env var. Default: the repo's parent folder. The `.sbatch` files set it from the submit folder's parent.
- **Layout:**

```
$DR_ROOT/
  repo/       this git checkout (manifests, configs and results/metrics resolve here)
  data/       raw/<dataset>/ and processed/<dataset>/ (exact tree: Data layout below)
  env/        conda prefix env (Python 3.11, torch 2.6.0+cu124, pip)
  hf_cache/   HF_HOME (train.py uses it automatically if the folder exists)
  runs/       <run>/: checkpoints/, export/, log.csv, run.json, config.yaml
  logs/       Slurm stdout/stderr (<job-name>-<jobid>.out)
```

- **Same configs on the Mac and the HPC:** relative paths mean `run.json` records the resolved paths (`paths`), and the config hash doesn't change between machines.
- **Mac:** the repo's parent is `~/Documents/Code`, which has no `data/`. Either `export DR_ROOT=~/Documents/Code/disaster-relief` (data/ and a git-ignored runs/ inside the repo), or create a dedicated root with the layout above. `train.py` stops with a clear message if `data_root` is not found.
- **Symlinked repo:** set `DR_ROOT` explicitly. Python sees the physical path, so the default would be the link target's parent.

## Data layout

Image path = `$DR_ROOT / <data_root from the config> / <file_name from the manifest>`.
- `data_root` comes from the configs: `data/raw/sard-roboflow-tiles`, `data/processed/{heridal,visdrone}`.
- `file_name` comes from the manifests in the repo.
- Same rule in `src/train.py`, `tests/test_adapter.py`, `slurm/smoke.sbatch` and `tests/check_data.py`, all through `under_root()` in `src/utils.py`.
- Every manifest needs exactly this tree under `$DR_ROOT/data/`. Folders were listed from the manifests' `file_name` values with `python tests/check_data.py -v`.

```
$DR_ROOT/data/
  raw/                                   <- keep this level
    sard-roboflow-tiles/                 REQUIRED for training (~654 MB)
      train/images/                      all three are needed even for training: the frozen
      valid/images/                      splits mix Roboflow's folders (sard/train.json starts
      test/images/                       in valid/images, sard/val.json in train/images)
    heridal/images/test/                 optional: heridal/full_test.json (~771 MB incl. heridal.ndjson)
    visdrone/unzipped/VisDrone2019-DET-val/images/   optional: visdrone/full_val.json (~159 MB incl. the .zip)
  processed/                             optional: zero-shot tile sets
    heridal/tiles300/                    heridal/tiles300.json   (configs/zeroshot_heridal.yaml)
    visdrone/tiles300/                   visdrone/tiles300.json  (configs/zeroshot_visdrone.yaml)
```

**Levels a copy can easily flatten** (each breaks every path below it):
- `raw/` itself. Copying `data/raw/*` into `data/` gives `data/sard-roboflow-tiles`, the layout that failed the first smoke test with 3676 of 3676 train tiles missing.
- `images/` inside each Roboflow split (`train/images/…`, not `train/…`).
- The `train/`, `valid/` and `test/` split folders. Merging them into one folder breaks the manifests, which keep the Roboflow folder in `file_name`.
- `unzipped/VisDrone2019-DET-val/images/`, which is three levels deep, and `heridal/images/test/`.
- `processed/`, which sits beside `raw/`, not inside it.

**Copy from the Mac** (trailing slashes matter: copy the *contents* of `raw/` into `raw/`):

```
rsync -avP --exclude .DS_Store ~/Documents/Code/disaster-relief/data/raw/ <user>@<login-host>:/mfs/io/groups/zare/Xander/disaster-relief/data/raw/
# optional, zero-shot tile sets only:
rsync -avP --exclude .DS_Store ~/Documents/Code/disaster-relief/data/processed/ <user>@<login-host>:/mfs/io/groups/zare/Xander/disaster-relief/data/processed/
```

Check on the login node: `python tests/check_data.py` (stdlib only, seconds; `-v` also shows the rule, first image and folders for each manifest).
- It prints tiles and missing counts per manifest, plus the first 3 missing paths.
- It exits 1 if SARD train or val is incomplete.

## Environment

- **What the env is:** the conda prefix **`$DR_ROOT/env`**, with Python 3.11 and `torch 2.6.0+cu124`, all installed with **pip**. It is not a named env.
- **Activation in jobs and on login nodes** (as in `slurm/*.sbatch`):

```
set +u                        # Lmod and conda activate reference unset variables
module load miniconda/4.12.0
eval "$(conda shell.bash hook)"
conda activate "$DR_ROOT/env"
set -u
export PYTHONNOUSERSITE=1     # ignore ~/.local site-packages
export HF_HOME=$DR_ROOT/hf_cache
export HF_HUB_OFFLINE=1
```

- **No `module load` after activation.** It can reset paths set by the env.
- **Run git with `LD_LIBRARY_PATH= git …`** while the env is active. The env's OpenSSL breaks `git-remote-https` (fetch, pull, push).
- **Submit from `$DR_ROOT/repo`.** The log path `--output=../logs/%x-%j.out` is relative to the submit folder.

## Pre-submit checklist (login node)

1. Env active as above; `python -c "import torch; print(torch.__version__)"` prints `2.6.0+cu124`.
2. `cd $DR_ROOT/repo` and `LD_LIBRARY_PATH= git status`: clean, on the intended commit.
3. **`python tests/check_data.py`**: exits 0, with SARD train and val showing 0 missing.
4. `$DR_ROOT/hf_cache` holds `IDEA-Research/grounding-dino-tiny` (setup step 3).
5. `$DR_ROOT/runs` and `$DR_ROOT/logs` exist.
6. `sbatch slurm/smoke.sbatch` (first time), then `sbatch slurm/train.sbatch configs/<config>.yaml`.

## Open questions at the end of the project

Answered by what ran:
- **GPU:** the RTX 3090 worked for head-only training (bf16, batch 2 × 4). The A100 (`nvidia_a100-sxm4-80gb`) was never used.
- **Memory and time:** `--mem` 32G/16G and walltimes of 8 h and 30 min were enough.
- **CUDA:** driver 580.173.02 (CUDA 13.0) runs `torch 2.6.0+cu124`.
- **Offline compute nodes:** `HF_HUB_OFFLINE=1` with the model pre-downloaded into `$HF_HOME` worked.

Not needed for this project, so left unconfirmed:
- Whether there is a debug partition, and whether Ganymede2 and Juno use the same partition names.
- The storage quota.
- Job queue limits, and whether `scontrol requeue` works for users on the preempt partition. No preemption happened during training.

## Setup on the cluster (once, on a login node)

1. Create the layout: `mkdir -p $DR_ROOT/{data/raw,data/processed,hf_cache,runs,logs}`, with `DR_ROOT=/mfs/io/groups/zare/Xander/disaster-relief`.
   - Copy the repo **including `.git`** to `$DR_ROOT/repo`. This lets `run.json` record the commit and dirty flag; `train.py` refuses a dirty or git-less checkout unless given `--allow-dirty`.
   - Copy the data with the rsync commands in [Data layout](#data-layout), keeping the `raw/` level. Then run `python tests/check_data.py`.
2. Create the prefix env: `conda create -p $DR_ROOT/env python=3.11`.
   - Activate it as in [Environment](#environment).
   - Then `pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124`.
   - Then `pip install transformers peft pycocotools scipy pyyaml pillow`. The cluster env ended up with `transformers 5.24.1` and `peft 0.22.0`; the Mac uses 5.22.1 / 0.21.2. See [What ran](#what-ran) for why this does not matter.
   - Versions are recorded per run in `run.json`.
3. Download the model once: `HF_HOME=$DR_ROOT/hf_cache python -c "from transformers import AutoProcessor, GroundingDinoForObjectDetection as G; m='IDEA-Research/grounding-dino-tiny'; AutoProcessor.from_pretrained(m); G.from_pretrained(m)"`.
4. Go through the [pre-submit checklist](#pre-submit-checklist-login-node), then `cd $DR_ROOT/repo && sbatch slurm/smoke.sbatch`, then check `$DR_ROOT/logs/p5-smoke-<jobid>.out` for `SMOKE PASSED`. The job checks the layout, GPU, versions, that every train and val tile exists, the adapter tests and both dry runs.
   - Submit from `$DR_ROOT/repo`: `--output=../logs/%x-%j.out` is relative to the submit folder, because `#SBATCH` lines cannot expand env vars.

## Running

- `cd $DR_ROOT/repo && sbatch slurm/train.sbatch configs/p5_head.yaml` (job 4223638).
  - `configs/p5_lora.yaml` runs the same way (job 4303692, output `$DR_ROOT/runs/p5_lora`).
- Output in `$DR_ROOT/runs/<config>/`; the Slurm log goes to `$DR_ROOT/logs/p5-train-<jobid>.out`:
  - `checkpoints/last.pt`: full training state, written every epoch and on preemption.
  - `export/best/`, `export/last/`: weights for the detector.
  - `log.csv`: per-epoch train and val loss and val AP50.
  - `run.json`: commit, dirty flag, config hash, versions and restarts.
- A run with a changed config refuses to resume into the same output directory, because the config hash differs.
- Hyperparameter changes go through `--set key=value` (e.g. `--set train.lr=5e-5`) into a new output directory; compare runs on val AP50 only.
- After training:
  - The summary is written inside the repo, at `$DR_ROOT/repo/results/metrics/<run_name>-train.json`. Commit it.
  - The weights stay in `$DR_ROOT/runs/<config>/export/best/`.

## What training plugs into

- **Adapter path:** `src/detector.py`, `Detector(adapter=...)`, set from `configs/poc.yaml` under `detector.adapter`.
  - **Head mode:** `export/best/head.pt`, a state dict loaded with `strict=False`. **Tested** (`tests/test_adapter.py`): untrained weights give identical detections, and perturbed weights change them.
  - **LoRA mode:** `export/best/`, a PEFT directory (`adapter_config.json` + LoRA weights) with `head.pt` alongside. **Tested** (`tests/test_adapter.py`, `tests/test_lora_roundtrip.py`): detections before export equal detections after reloading through the hook. Trained in job 4303692 (best epoch 9); evaluated with `src/p5_detect.py` + `src/p5_lora_eval.py`.
  - The hook needs a small compatibility shim for PEFT 0.21 with transformers 5.22 (`peft_compat` in `src/detector.py`).
  - Only the head and LoRA weights are saved. The frozen base model is reloaded from `IDEA-Research/grounding-dino-tiny`.
- **What is trained:**
  - **Head:** the box MLP, one set of weights shared by all 6 decoder levels, plus the text projection. 329,476 parameters. The class head itself has no parameters: it is a dot product between image and text features.
  - **LoRA:** r = 8, alpha 16, dropout 0.05 on 72 decoder modules (self-attention, text cross-attention, image cross-attention value/output projections, FFN), an extra 466,944 parameters.
  - **Trainable in total:** head-only 329,476; LoRA + head 796,420.
  - **Encoder losses:** off, because the checkpoint's encoder class logits are unscaled.
  - **Frozen modules** stay in eval mode, with no dropout.
- **The three config switches** (in `configs/poc.yaml`, under `operating_point`):
  - `method`: `crc-frame` (default). `worst-block` exists only for the no-NMS calibration.
  - `nms`: `0.3` (the variant that passed; default) or `null` (plain baseline). Any other τ is refused.
  - `target`: `0.90` (default) or `0.80`.
  - A fine-tuned model needs its own calibration. For the head-only model this was done by `src/p5_eval.py --stage calib`; results are in `results/metrics/p5_head_summary.json` and `docs/results-phase5.md`.
  - `configs/poc.yaml` and the calibration files it reads (`conformal-*.json`) still belong to the zero-shot model. The PoC was not re-run with the fine-tuned head.
- **Frozen splits and manifests:** `data/manifests/sard/{train,val,calib,test}.json`. `src/train.py` opens only `train` and `val`, and refuses any other split. No re-splitting.
- **Selection rule:** hyperparameters and stopping points are chosen on **validation only** (early stopping: patience 5 epochs, min gain 0.002 val AP50). Epoch 0 is the untrained model scored the same way, so the full-val epoch 0 should reproduce the Phase 2 AP50 of 0.857. Calib is reserved for conformal calibration. **Test is used once**, with the final settings frozen.

## Mac limits (dry run only)

- A training step on MPS needs about 6.9 GB at batch 1 and 12.2 GB at batch 2; batch 2 swaps on the 16 GB M2 Air.
  - The dry run therefore uses batch 1: 20 train and 20 val tiles, 1 epoch.
  - Measured: head about 2–7 min, LoRA about 2–3.5 min, including the preemption and resume check.
- Real training needs the cluster.

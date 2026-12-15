# Disaster Relief: Person Detection in Drone Imagery

Detecting people in aerial search-and-rescue footage with an open-vocabulary detector ([Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny)), with leak-free evaluation, conformal recall guarantees, a proof-of-concept streaming pipeline and head-only fine-tuning on a Slurm cluster.

The main dataset is SARD (Search and Rescue Image Dataset for Person Detection). HERIDAL and VisDrone are used as out-of-domain checks.

![Zero-shot detections on held-out SARD test tiles](results/figures/baseline-test_all_tp.jpg)

*Zero-shot detections on SARD test tiles (prompt `"person."`, threshold 0.3). These are hand-picked successes; see [Results](#results) for the averages and `results/figures/` for failure cases.*

## Project status

All phases are complete. Head-only fine-tuning is the Phase 5 result. LoRA + head was run afterwards (trained 2026-12-14, scored 2026-12-15), after the head-only test results were known, with its gate and evaluation pre-registered in `docs/log.md`. On SARD test it is about equal to head-only; both beat zero-shot.

| Phase | Goal | Status | Tag | Branch |
|---|---|---|---|---|
| 0 | Environment and smoke test | Done | | |
| 1 | Data: COCO manifests and leak-free splits | Done | `phase1-splits` | `phase1-data` |
| 2 | Zero-shot baseline, evaluation tooling, out-of-domain check | Done | `phase2-complete` | `phase2-baseline`, `phase2-extras` |
| 3 | Conformal recall control (crc-frame, worst-block, NMS variant) | Done | `phase3-complete` | `phase3-conformal` |
| 4 | Proof-of-concept streaming pipeline (replay of test blocks) | Done | `phase4-poc` | `phase4-poc` |
| 5 | Head-only fine-tuning on the cluster, re-calibration, test once | Done (LoRA + head: run after the tag, ≈ head-only on test) | `phase5-complete` | `phase5-hpc` |

### Tags

All tags are on `origin`. `main` points to the same commit as `phase5-complete`.

| Tag | Commit | Notes |
|---|---|---|
| `phase1-splits` | `0d5f870` | Leak-free block splits |
| `phase2-done` | `914f2ff` | Older, extra tag: the frozen zero-shot **test** run (AP50 0.753). It stops before the calib run, HERIDAL/VisDrone checks and failure figures. |
| `phase2-complete` | `39565db` | End of Phase 2: everything above plus calib, HERIDAL/VisDrone and the 0.05-floor caches. Use this one for Phase 2. |
| `phase3-complete` | `01f443c` | Final conformal baseline at floor 0.01 |
| `phase4-poc` | `389ef48` | PoC replay. **Name clash:** a branch `phase4-poc` also exists and has moved past the tag (to `dbfdb85`), so plain `git checkout phase4-poc` is ambiguous. Use `git checkout refs/tags/phase4-poc` for the tagged state or `refs/heads/phase4-poc` for the branch. |
| `phase5-complete` | `eea4fef` | Head-only evaluation, hashes verified |

## Setup

Requires macOS with Apple Silicon (MPS) or any machine with CUDA or CPU, and [Miniforge](https://github.com/conda-forge/miniforge).

```bash
conda create -n disaster python=3.11 -y
conda activate disaster
pip install torch torchvision
pip install -r requirements.txt
export PYTORCH_ENABLE_MPS_FALLBACK=1   # also set in .env for VS Code
```

`requirements.lock.txt` pins the exact versions used for the reported results. Run every script from the repository root, because paths are relative to it.

Check the install with the smoke test, which downloads the model (~700 MB) on first run:

```bash
python src/smoke.py path/to/image.jpg   # prints "N boxes on mps", writes smoke_out.jpg
```

## Data

Images are **not** in git. Put them under `data/raw/` (gitignored). The COCO manifests in `data/manifests/` are committed, and their `file_name` paths are relative to each dataset's root.

| Dataset | Source | Local path | Used for |
|---|---|---|---|
| SARD, Roboflow export (v17, 3×3 tiles, YOLO format, class `human`) | [Roboflow Universe](https://universe.roboflow.com/datasets-pdabr/sard-8xjhy/dataset/17); original on [IEEE DataPort](https://ieee-dataport.org/documents/search-and-rescue-image-dataset-person-detection-sard) (DOI 10.21227/ahxm-k331) | `data/raw/sard-roboflow-tiles/` | Train, val, calib, test |
| HERIDAL (test split) | Ultralytics Platform NDJSON export; `src/fetch_heridal.py` downloads the images | `data/raw/heridal/` | Out-of-domain check |
| VisDrone2019-DET val | [Ultralytics release](https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip) | `data/raw/visdrone/unzipped/` | Out-of-domain check |

This SARD copy differs from the original release. It contains 5,755 tiles cut from 1,980 frames, each stretched to 640×640, with one `human` class. The original's pose labels (standing, lying and so on) are not included.

### Splits

The Roboflow train/val/test splits assign frames at random. As a result, 92% of test frames sit next to a near-identical training frame. `src/make_splits.py` re-splits the data:

- whole blocks of 40 consecutive frames go to one split;
- 5 frames are dropped at each boundary between different splits;
- boxes with a side under 4 px are marked as ignore regions (`iscrowd=1`).

| Split | Frames | Tiles | Boxes |
|---|---|---|---|
| train | 1,225 | 3,676 | 4,707 |
| val | 177 | 553 | 863 |
| calib | 218 | 586 | 754 |
| test | 210 | 539 | 620 |

The calib split is held out for conformal calibration (Phases 3 and 5). Use test only once per frozen setup, after settings are fixed on val.

## Repository layout

```
configs/            run configs (one YAML per experiment)
data/manifests/     COCO manifests (committed); sard/roboflow/ keeps the original splits
data/raw/           images (gitignored); data/processed/ holds the HERIDAL/VisDrone 300-tile sets
docs/               log.md (decisions), results-phase3*.md, results-phase5.md, HPC.md (cluster)
results/<run>/      per-run outputs: config.yaml, run.json (git commit, versions), cache/, metrics.json
results/metrics/    copies of every run's metrics (committed)
results/figures/    figures and example sheets for the report
slurm/              smoke.sbatch, train.sbatch (cluster jobs; see docs/HPC.md)
tests/              test_adapter.py, dry_run.sh, check_data.py
src/
  smoke.py              Phase 0 smoke test
  convert_sard.py       SARD YOLO export -> COCO
  make_splits.py        leak-free block splits + ignore regions
  convert_external.py   HERIDAL / VisDrone -> COCO
  fetch_heridal.py      download a HERIDAL split from the NDJSON export
  make_tiles.py         cut 640 px native-resolution tiles and sample a subset
  utils.py              seeding, run directories, provenance, metrics saving
  baseline.py           run the model once per (prompt, scale); cache raw detections
  evaluate.py           COCO AP + precision/recall/F1 sweep from the cache (no inference)
  analyze.py            per-block AP, block bootstrap CIs, box counts by size
  recall_calibration.py preliminary target-vs-achieved recall (Phase 2; superseded by conformal.py)
  show_examples.py      success/failure figure sheets
  conformal.py          Phase 3: crc-frame / worst-block recall control, box margin, LOBO, Figure 5
  conformal_nms.py      Phase 3: NMS variant, recalibrated per tau, chosen on val
  block_recall.py       per-block recall at a fixed threshold
  floor_misses.py       people with no box at the cache floor
  compare_caches.py     check a lower-floor cache against a higher-floor one
  detector.py           Detector class with the frozen settings and an optional adapter (head.pt or PEFT dir)
  pipeline.py           Phase 4: replay frames through the calibrated detector
  poc_examples.py       Phase 4: labelled example sheet
  train.py              Phase 5: head-only or LoRA + head training (resumable, preemption-safe)
  p5_detect.py          Phase 5: cache detections from the fine-tuned head with the frozen harness
  p5_eval.py            Phase 5: gate, recalibration, forgetting check, test once, Table 10
  p5_figure.py          Phase 5: recall-vs-false-boxes figure and target table (descriptive)
```

## Reproducing the pipeline

```bash
# Phase 1: data
python src/convert_sard.py            # -> data/manifests/sard/roboflow/
python src/make_splits.py             # -> data/manifests/sard/{train,val,calib,test}.json

# Phase 2: zero-shot baseline (inference cached; scoring is offline)
python src/baseline.py --config configs/baseline_val_full.yaml
python src/evaluate.py --run results/baseline-val-full
python src/analyze.py  --run results/baseline-val-full --variant person_s1

# Out-of-domain check
python src/fetch_heridal.py --split test
python src/convert_external.py heridal --split test
python src/make_tiles.py heridal --manifest full_test.json
python src/baseline.py --config configs/zeroshot_heridal.yaml
python src/evaluate.py --run results/zeroshot-heridal-tiles300
```

`baseline.py` saves every detection scoring at least the config's `cache_threshold` (0.05, or 0.01 for the Phase 3 calib/val re-runs), so threshold sweeps and calibration never re-run the model. An interrupted run resumes from its cache.

```bash
# Phase 3: conformal recall control (offline, from cached detections)
python src/baseline.py --config configs/baseline_calib_f001.yaml
python src/baseline.py --config configs/baseline_val_full_f001.yaml
python src/conformal.py               # -> results/metrics/conformal-baseline.json, docs/results-phase3.md, Figure 5
python src/conformal_nms.py           # -> results/metrics/conformal-nms.json, docs/results-phase3-nms.md
python src/block_recall.py --lam 0.25

# Phase 4: proof-of-concept replay (re-runs inference on the configured test blocks)
python src/pipeline.py --config configs/poc.yaml
python src/poc_examples.py --run results/poc-replay

# Phase 5: training runs on the cluster -- see docs/HPC.md. Evaluation runs on the Mac:
export DR_ROOT=~/Documents/Code/disaster-relief      # data/ and runs/p5_head/ inside the repo
for c in val_f001 calib_f001 heridal visdrone; do python src/p5_detect.py --config configs/p5_head_$c.yaml; done
python src/p5_eval.py --stage run && python src/p5_eval.py --stage val     # val stage includes the gate
python src/p5_eval.py --stage calib && python src/p5_eval.py --stage forget
python src/p5_detect.py --config configs/p5_head_test_f001.yaml             # test: once, after the above
python src/p5_eval.py --stage test --confirm-test-once                      # refuses a second scoring
python src/p5_figure.py               # descriptive figure and target table from the saved caches
```

Cluster training (`src/train.py`, `slurm/*.sbatch`, environment, data layout and pre-submit checklist) is documented in [`docs/HPC.md`](docs/HPC.md).

## Results

Full tables: [`docs/results-phase3.md`](docs/results-phase3.md), [`docs/results-phase3-nms.md`](docs/results-phase3-nms.md) and [`docs/results-phase5.md`](docs/results-phase5.md). The reasons behind each decision are in [`docs/log.md`](docs/log.md). All figures are in `results/figures/`.

### How to read the figures

| Box colour | Phase 2 and Phase 5 example sheets | Phase 4 example sheet |
|---|---|---|
| 🟩 green | person found; the number is the detector score | kept box on a person |
| 🟥 red | false box (score shown) | false box |
| 🟨 yellow | labelled person the model missed (label box) | missed person |
| ⬜ grey | ignored region (box side under 4 px) | not used |
| 🟦 cyan | not used | kept box grown by the box margin m |

Every sheet's caption says how its tiles were chosen: best case, worst case by a fixed rule, or hand-picked. The Phase 2 sheets use IoU ≥ 0.5 matching at score 0.3; the Phase 4 and Phase 5 sheets use IoU ≥ 0.3 at the calibrated threshold λ.

<details>
<summary><b>How to read the scores</b></summary>

- **AP50 / AP50:95:** COCO average precision with IoU 0.5 to match a label / averaged over IoU 0.5 to 0.95. **AP small:** labels smaller than 32×32 px.
- **Precision / recall @ 0.3:** at score threshold 0.3, one-to-one matching.
- **Found:** a person is found if some kept box has IoU ≥ 0.3 with their label (centre-in-box and IoU ≥ 0.5 are reported in the docs).
- **Frame recall (frame-averaged):** the mean over frames of the share of that frame's people found. This is the quantity the conformal guarantee controls. **Pooled recall** divides all people found by all people.
- **False boxes per tile:** kept boxes that match no person and no ignore region, divided by the number of 640×640 tiles.
- **λ:** the score threshold calibrated on the calib split for a target recall (`crc-frame`). **Box margin m:** how much to grow each kept box so that 90% of matched labels fit inside it.
- **[a, b]:** 2.5–97.5% block bootstrap over whole 40-frame scene blocks. These ranges are descriptive, because val and test have only 6–7 blocks each.
- **Gap:** achieved test frame recall minus the target.

</details>

### Phase 2: zero-shot baseline

Zero-shot Grounding DINO (tiny). Settings were chosen on val and then frozen: prompt `"person."`, native scale, score threshold 0.3. Brackets show 95% block-bootstrap intervals.

| Split | Tiles | AP50 | AP50:95 | AP small | Precision / recall @ 0.3 |
|---|---|---|---|---|---|
| SARD val | 553 | 0.857 [0.806, 0.905] | 0.470 | 0.283 | 0.86 / 0.80 |
| SARD calib | 586 | 0.856 | 0.460 | 0.183 | 0.85 / 0.78 |
| SARD test | 539 | 0.753 [0.678, 0.835] | 0.413 | 0.092 (84 boxes) | 0.72 / 0.71 |
| HERIDAL (300 tiles) | 300 | 0.872 | 0.520 | 0.284 | 0.71 / 0.87 |
| VisDrone (300 tiles) | 300 | 0.542 | 0.237 | 0.210 | 0.71 / 0.43 |

What these results show:
- **Val vs test.** The gap is mostly scene-to-scene variation: each split has only 6–7 scene blocks, and the bootstrap intervals overlap.
- **Box-style mismatch.** Half of the test false boxes (84 of 168) are loose boxes on real people that overlap the label by less than 50%.
- **Hardest real misses.** People in deep shadow or behind trees (figure below).

| Successes on test (best cases by rule) | Failures: forest shadow, test block 481–520 |
|---|---|
| ![Zero-shot successes on test](results/figures/baseline-test_all_tp.jpg) | ![Zero-shot misses under trees](results/figures/baseline-test_481-520_fn.jpg) |
| Tiles with the most people found and fewest errors, at most one per scene block. | Tiles with the most missed people (yellow) in the hardest test block. |

![False boxes in tall grass](results/figures/baseline-test_1321-1360_fp.jpg)

*Test block 1321–1360 (tall grass): tiles with the most false boxes (red). This block is the main source of background false boxes.*

### Phase 3: conformal recall control

`crc-frame` calibrates a score threshold λ on calib so that the expected per-frame miss rate is at most 1 − target. Frames are the calibration unit, and a person counts as found if some kept box has IoU ≥ 0.3 with them.
- **At the 0.90 target** (λ = 0.250), test frame recall is 0.861 [0.785, 0.935], with 0.456 false boxes per tile.
- **NMS variant (τ = 0.3, chosen on val):** false boxes per tile fall to 0.219, with frame recall 0.856.
- **Test falls short at every target** (by 0.03 to 0.11), because recall differs between scene blocks. The weakest test block, 481–520 (forest shadow), reaches 0.703.

| Target | λ | Val frame recall | Test frame recall | Test gap | Test false boxes/tile |
|---|---|---|---|---|---|
| 0.70 | 0.449 | 0.674 | 0.593 [0.502, 0.694] | −0.107 | 0.026 |
| 0.80 | 0.351 | 0.787 | 0.737 [0.645, 0.835] | −0.063 | 0.108 |
| 0.90 | 0.250 | 0.875 | 0.861 [0.785, 0.935] | −0.039 | 0.456 |
| 0.95 | 0.139 | 0.932 | 0.921 [0.865, 0.975] | −0.029 | 2.109 |

*Zero-shot, `crc-frame`, no NMS (Table 7 in the report).*

![Recall vs false boxes, zero-shot](results/figures/conformal-recall-vs-fp.png)

*Figure 5: frame recall against false boxes per tile on val and test. Dots mark the λ calibrated on calib for each target.*

![People with no box at the score floor](results/figures/floor-misses.jpg)

*The few people with no qualifying box even at the 0.01 score floor: an edge sliver, and people barely visible against dark rocks and tall grass.*

### Phase 4: proof-of-concept pipeline

The replay runs frames through detect → NMS → threshold → box margin, at `crc-frame` + NMS, target 0.90.
- **Speed:** 90 frames and 222 tiles at 0.83 s per tile on the M2 Air.
- **Per-block frame recall** (all three blocks are test): 0.938 (1321–1360, tall grass), 0.703 (481–520, forest shadow) and 0.987 (281–320, easy).
- **Consistency:** kept detections match the Phase 3 cache on 222 of 222 tiles.

![PoC example sheet](results/figures/poc-examples.jpg)

*Replay at `crc-frame` + NMS, target 0.90 (λ = 0.250, m = 0.304). Rows: best frame of the easy block; most false boxes in 1321–1360; most missed people in 481–520, shown as is; best frame of 481–520. Cyan boxes are the kept boxes grown by m.*

### Phase 5: head-only and LoRA + head fine-tuning (Table 10)

- **What was trained:**
  - **Head-only:** the box MLP and the text projection, 329,476 trainable parameters.
  - **LoRA + head:** the same head plus LoRA adapters (r 8, alpha 16) on 72 decoder modules, 796,420 trainable parameters in total.
- **Training:** an RTX 3090 on the cluster, bf16, batch 2 × gradient accumulation 4. The best epoch was chosen on val AP50, so val numbers are optimistic: 24 of 29 for head-only, 9 of 14 for LoRA + head (both early stopping).
- **Evaluation:** on the Mac with the frozen harness. λ was re-calibrated on calib for each model, and test was scored once per model.
- **LoRA timing:** LoRA + head was run after the head-only test results were known. Its gate (val AP50 above head-only's 0.9017) and evaluation were fixed in `docs/log.md` before training.

| Measure | Zero-shot | Head-only | LoRA + head |
|---|---|---|---|
| SARD val AP50 (gate: > 0.857; LoRA: > 0.9017) | 0.857 | 0.902 | 0.920 |
| SARD test AP50 | 0.753 [0.678, 0.835] | 0.817 [0.763, 0.877] | 0.823 [0.773, 0.875] |
| Test false boxes per tile, 0.90 target (no NMS) | 0.456 | 0.084 | 0.097 |
| Test frame recall, 0.90 target (no NMS) | 0.861 | 0.828 | 0.824 |
| HERIDAL AP50 (300 tiles) | 0.872 | 0.879 | 0.892 |
| VisDrone AP50 (300 tiles) | 0.542 | 0.457 | 0.492 |

More scores (same evaluation; full tables in [`docs/results-phase5.md`](docs/results-phase5.md)):

| Measure | Zero-shot | Head-only | LoRA + head |
|---|---|---|---|
| SARD val AP50:95 | 0.470 | 0.502 | 0.507 |
| SARD test AP50:95 | 0.413 | 0.454 | 0.460 |
| SARD test AP small | 0.092 | 0.143 | 0.152 |
| SARD test precision / recall @ 0.3 (IoU ≥ 0.5) | 0.722 / 0.706 | 0.793 / 0.775 | 0.771 / 0.788 |
| λ at the 0.90 target (calibrated on calib) | 0.250 | 0.343 | 0.355 |
| Test false boxes per tile, 0.90 target, NMS 0.3 | 0.219 | 0.050 | 0.065 |
| Test frame recall, 0.90 target, NMS 0.3 | 0.856 | 0.827 | 0.829 |
| HERIDAL AP50:95 | 0.520 | 0.531 | 0.530 |
| VisDrone AP50:95 | 0.237 | 0.185 | 0.195 |

What these results show:
- **Better detector.** AP rises by about the same amount under IoU ≥ 0.3, centre-in-box and IoU ≥ 0.5 matching. So the gain is not mainly tighter boxes. On test at 0.3, background false boxes drop from 60 to 26, and people with no box near them from 133 to 95. Loose boxes only drop from 84 to 71.
- **Far fewer false boxes at a calibrated threshold:** about 5× fewer at the 0.90 target.
- **The test shortfall is larger:** 0.828 against the 0.90 target, compared with 0.861 for zero-shot. Block 481–520 is still the weakest (0.688).
- **Forgetting on VisDrone** (urban scenes): AP50 drops by 0.085. HERIDAL, which is close to SARD, improves slightly.
- **LoRA + head ≈ head-only on SARD test.** Paired block bootstrap on the same test images: AP50 +0.006 [−0.013, +0.023]; recall at 0.3 +0.021 [+0.002, +0.033], precision −0.017 [−0.050, +0.025]. Its val gain (+0.018) did not carry over clearly. At the calibrated targets the two models find almost the same people (0.90: 493 vs 490 of 619).
- **LoRA + head forgets less on VisDrone:** AP50 0.492 vs 0.457 for head-only, +0.035 [+0.021, +0.048] by sequence. It is still below zero-shot (0.542). HERIDAL: 0.892, above both.

![Training curve](results/figures/p5-training-curve.png)

*Val AP50 per epoch during training (the cluster's internal eval). Dashed line: zero-shot 0.857. Epoch 0 is the untrained model; the best epoch is 24 (0.904), and training stopped early after epoch 29.*

![Zero-shot vs head-only on the same test frames](results/figures/p5-examples.jpg)

*The same three test frames as the Phase 4 sheet (picked before fine-tuning), each model at its own threshold for the 0.90 target (0.250 vs 0.343, no NMS). Head-only drops the background false boxes in the grass but still misses the people in forest shadow. This re-uses the saved test detections and is descriptive.*

![Recall vs false boxes, zero-shot vs head-only vs LoRA + head](results/figures/p5-recall-vs-fp.png)

*Frame recall against false boxes per tile. Dashed lines are zero-shot, solid lines head-only and dotted lines LoRA + head; squares, circles and triangles mark each model's calibrated λ per target. Both fine-tuned models give more recall for the same false boxes, but their λ under-covers more on test. On test the LoRA + head and head-only curves almost coincide.*

**Errors by cause at score 0.3 on test** (one-to-one matching at IoU ≥ 0.5, the Phase 2 rule):

| Model | People found | False: loose box on a person | False: duplicate | False: background | Missed: a loose box overlaps | Missed: no box near |
|---|---|---|---|---|---|---|
| Zero-shot | 437 | 84 | 24 | 60 | 49 | 133 |
| Head-only | 480 | 71 | 28 | 26 | 44 | 95 |

![Errors by cause](results/figures/p5-error-breakdown.png)

**Per-block test frame recall at the 0.90 target** (no NMS; each model at its own λ):

| Block | Scene | Frames | Zero-shot | Head-only |
|---|---|---|---|---|
| 201–240 | | 30 | 0.785 | 0.728 |
| 281–320 | easy | 25 | 0.987 | 0.973 |
| 481–520 | forest shadow | 30 | 0.703 | 0.688 |
| 1161–1200 | | 25 | 1.000 | 0.980 |
| 1321–1360 | tall grass | 35 | 0.952 | 0.900 |
| 1561–1600 | | 30 | 0.771 | 0.726 |
| 1681–1720 | | 35 | 0.856 | 0.839 |

![Per-block test recall](results/figures/p5-block-recall.png)

**Target vs achieved, head-only** (`crc-frame`, no NMS; λ calibrated on calib for each target):

| Target | λ | Val frame recall | Test frame recall | Test gap | Test false boxes/tile |
|---|---|---|---|---|---|
| 0.70 | 0.494 | 0.707 | 0.587 [0.504, 0.695] | −0.113 | 0.006 |
| 0.80 | 0.436 | 0.784 | 0.673 [0.598, 0.759] | −0.127 | 0.011 |
| 0.90 | 0.343 | 0.878 | 0.828 [0.749, 0.910] | −0.072 | 0.084 |
| 0.95 | 0.227 | 0.925 | 0.926 [0.875, 0.977] | −0.024 | 0.551 |

Per-condition results (pose, occlusion) are not available, because this SARD copy has no condition tags.

## Conventions

- Settings are chosen on **val**; **calib** is reserved for calibration; **test** is evaluated once per frozen setup.
- Every run writes `results/<run>/run.json` with the git commit and a dirty flag. Commit code before running.
- Metrics go to `results/metrics/` (tracked). Raw detection caches are force-added (`git add -f`) when later phases need them.
- Work happens on a branch per phase, merged to `main` when its checkpoint passes, with a tag per checkpoint.

## Citations and licences

- SARD: S. Sambolek and M. Ivašić-Kos, "Automatic person detection in search and rescue operations using deep CNN detectors," *IEEE Access*, 2021. Dataset DOI 10.21227/ahxm-k331. The Roboflow export lists its licence as undefined.
- HERIDAL: D. Božić-Štulić, Ž. Marušić and S. Gotovac, "Deep learning approach in aerial imagery for supporting land search and rescue missions," *IJCV*, 2019.
- VisDrone: P. Zhu et al., "Detection and tracking meet drones challenge," *IEEE TPAMI*, 2021. For academic, non-commercial use.
- Grounding DINO: S. Liu et al., "Grounding DINO: Marrying DINO with grounded pre-training for open-set object detection," *ECCV*, 2024.

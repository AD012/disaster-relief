# Run log

Decisions and their reasons, newest last. Results tables live in `docs/results-*.md`; numbers here are only what drove a decision.

## 2026-11-07: Phase 3, conformal baseline (branch `phase3-conformal`)

- **Plan written:** `docs/plan-phase3-4.md`.
- **Checked before designing:**
  - Every frame in calib, val and test contains people.
  - Share of people with a qualifying box (IoU ≥ 0.3) above the 0.05 floor: calib 97.7%, val 97.6%, test 95.2%.
  - Conclusion: test's ceiling at the 0.05 floor is about 0.95, so a shortfall at that target is partly a floor effect.
- **Matching:** "found" means any kept box with IoU ≥ 0.3. Each person therefore has a single found score, which makes recall monotone in λ, as conformal control requires. Centre-inside and IoU ≥ 0.5 are reported alongside. Precision and false boxes use one-to-one greedy matching (`evaluate.match_pairs`).
- **Calibration unit:**
  - *Frames, not blocks.* With 7 calib blocks, the conformal correction term is 1/(n+1) = 0.125, which makes targets above 0.875 impossible. With 218 frames the term is 0.005.
  - *Second rule, `worst-block`.* It calibrates each calib block separately and keeps the lowest λ, so it is conservative against scene shift and uses calib only.
- **Refactor check:** `evaluate.match_image` was split into `qualifies` and `match_pairs` so the box margin can use the matched pairs. Re-scoring val300 and re-drawing a figure gave byte-identical outputs.
- **Finding 1, frame vs pooled recall:** CRC controls *frame-averaged* recall, and calib meets every target under that measure (0.703 / 0.804 / 0.906 / 0.955). Pooled person recall is lower, because crowded frames are harder and frame averaging weights a 1-person frame the same as a 10-person frame. Tables report both.
- **Finding 2, crc-frame misses on val and test:**
  - Test shortfall: −13, −10, −8 and −5 points.
  - Val is also slightly short.
  - Leave-one-block-out (LOBO) shows λ barely moves between folds (for example 0.429–0.453 at the 0.70 target), while per-block recall ranges from about 0.49 to above 0.9.
  - The scene problem is therefore heterogeneous recall *at a fixed λ*, not an unstable λ. That is descriptive, given 6–7 blocks per split.
- **Finding 3, worst-block meets its targets on test (0.70 → 0.730, 0.80 → 0.822) but cannot reach 0.90 or above at the 0.05 floor.** Calib blocks 1–40 and 41–80 have about 9% of people with no box above the floor. A 0.01 floor (calib and val re-run, about 20 minutes) may fix this. Deferred to the checkpoint because a clean commit is required before re-running.
- **Box metric fix:** "box area ×" is now measured over matched pairs only, after clipping. Averaging over all kept boxes understated growth (×1.21 at m = 0.33), because large junk boxes clip at tile edges.
- **Figure:** symmetric-log x-axis, because the low-λ tail reaches 18 false boxes per tile.

## 2026-11-07: Checkpoint decisions (from review)

- **Guarantee:** keep the frame-averaged guarantee, with no people-weighted variant. Frame-averaged recall is now the headline column; pooled person recall is secondary. Both are defined once at the top of `docs/results-phase3.md`.
- **Lower floor:** re-run calib and val at a 0.01 floor (configs `baseline_calib_f001.yaml` and `baseline_val_full_f001.yaml`). Only `cache_threshold` changes. `text_threshold` stays 0.05, because in this processor it only picks label text and doesn't filter boxes.
  - **Test stays at its 0.05 floor.** Any λ below 0.05 is reported as "needs lower-floor run" for test instead of being scored, and a test re-run needs your approval.
  - **Expected check:** detections at or above 0.05 in the new caches should be identical to the old caches (same model and no NMS; only the floor differs).
- **`evaluate.py` refactor verified:** for val, test and calib, all 12 COCO statistics and the P/R/F1/TP/FP/FN counts at threshold 0.3 are identical to the committed Phase 2 metrics (AP50 0.857 / 0.753 / 0.856).
- **LOBO for both methods:** reports the share of blocks meeting each target and the median shortfall among blocks below it. For `worst-block`, a fold's λ is the minimum of the other 12 blocks' own thresholds.
- **Test is confirmatory only.** `worst-block` was introduced *after* the `crc-frame` test shortfall was seen. This is stated in the results doc.
- **False-box types at the 0.90 target:** with IoU ≥ 0.3 as the match rule, boxes overlapping a person at 0.3–0.5 now count as hits. So "loose" now means IoU 0.1–0.3, and most false boxes are duplicates or background. The Phase 2 breakdown used IoU 0.5 and isn't directly comparable.

## 2026-11-07: Floor 0.01 re-run and final Phase 3 outputs

- **Runs:** `baseline-calib-f001` (commit `d7d2c5e`) and `baseline-val-full-f001` (commit `38f4aa5`, started after the second commit). Both are clean, with identical inference code; frozen settings, only `cache_threshold` = 0.01. Speed: 0.87 s per tile for calib.
- **Check 2 (tolerance: same boxes, scores within 1e-4):** passed exactly. All 11,308 calib boxes and 10,613 val boxes above 0.05 match the 0.05-floor caches, with a score difference of 0 and a box difference of 0 px. No MPS nondeterminism was observed, so the old caches stay as they are.
- **Cache sizes:** 23.4 MB (calib) and 21.8 MB (val), over the ~10 MB limit, so **not committed**. Each `run.json` records `cache_committed: false`, the local path and the byte size. The caches regenerate from the committed configs in about 20 minutes.
- **Floor misses (no box with IoU ≥ 0.3 at all):** at 0.05, 17 of 748 calib and 21 of 860 val people. At 0.01, 2 calib (frames 1 and 184) and 2 val (frames 1739–1740). Crops are in `results/figures/floor-misses.jpg`; details in `results/metrics/floor-misses.json`. They look like an edge sliver (24×6 px) and people barely or not visible (dark rocks, tall grass), possibly label issues. Descriptive only.
- **Final outputs:** generated from commit `38f4aa5` with dirty=false. `crc-frame` thresholds are unchanged from the 0.05-floor run, because all of them were above 0.05. `worst-block` now reaches the 0.90 target at λ = 0.031, but at a cost of 51 false boxes per tile on val (precision 0.03), so it isn't usable operationally. Test isn't scored at that λ ("needs lower-floor run"), because test stays at 0.05 until you approve otherwise.
- **Phase 4 default:** your rule was `crc-frame` at 0.90 unless the lower floor let `worst-block` reach 0.90. It does reach it, but at 51 false boxes per tile, so my recommendation is to keep `crc-frame` at 0.90 (0.38 false boxes per tile on val). This needs your decision.
- **NMS:** kept out of the baseline, as instructed. It is proposed as a separate calibrated variant: duplicates are 95 of 211 val false boxes and 109 of 246 test false boxes at the 0.90 target.

## 2026-11-07: Decisions after the Phase 3 checkpoint

- **Phase 4 default:** `crc-frame` at the 0.90 target (λ = 0.250, box margin 0.304). α can be set to give target 0.80 or 0.90.
- **`worst-block` at 0.90:** reported as unusable on val (λ = 0.031, 51 false boxes per tile, precision 0.03). Unscored on test, because there will be no test run at the 0.01 floor.
- **Per-block frame recall at λ = 0.250** (`src/block_recall.py`, `results/metrics/block-recall-lambda0.25.json`):

  | Group | Blocks | Lowest | At or above 0.80 | At or above 0.90 |
  |---|---|---|---|---|
  | calib + val | 13 | 0.731 (val 801–840) | 11 | 7 |
  | test | 7 | 0.703 (481–520) | 4 | 3 |

## NMS variant: rules fixed before running

- **Variant:** class-agnostic greedy NMS on each tile's cached detections, before thresholding. Overlap thresholds τ ∈ {0.3, 0.4, 0.5, 0.6, 0.7}.
  - Lower-scoring boxes never suppress higher ones, so the boxes kept above λ don't depend on the cache floor. Test at its 0.05 floor is therefore valid for any λ ≥ 0.05.
- **For each τ:** recalibrate λ with `crc-frame` on calib with NMS applied, for targets 0.80 and 0.90, and recalibrate the box margin on the same pairs.
- **Selecting τ (val only, at the 0.90 target):**
  - *Eligible* if val frame recall ≥ the no-NMS value − 0.01, **and** val frame recall on frames with 3+ people ≥ the no-NMS value − 0.02.
  - *Chosen:* the eligible τ with the fewest val false boxes per tile; on a tie, the larger τ.
  - *The same τ* is used for the 0.80 target.
- **Pass rule (for plugging into Phase 4):** the chosen τ cuts val false boxes per tile by at least 20% against no NMS at the 0.90 target. If nothing passes, the Phase 4 pipeline runs without NMS.
- **Test:** scored once with the chosen τ, as confirmation only, from the existing 0.05-floor cache (no re-run).

## NMS variant: outcome (`src/conformal_nms.py`, `docs/results-phase3-nms.md`)

- **All five τ were eligible.** At the 0.90 target, val frame recall moves by at most −0.001 and 3+-people frame recall by at most −0.001.
- **Chosen τ = 0.3**, which gives the fewest val false boxes per tile: 0.382 → 0.199 (−48%). The pass rule required ≥ 20%, so it **passed**. λ stays 0.250 at the 0.90 target and 0.351 → 0.349 at 0.80; the box margins are unchanged.
- **Test confirmation, scored once from the existing 0.05-floor cache:**

  | Measure | No NMS | NMS τ = 0.3 |
  |---|---|---|
  | False boxes per tile | 0.456 | 0.219 (−52%) |
  | Precision | 0.672 | 0.808 |
  | Frame recall | 0.861 | 0.856 |
  | Frame recall, 3+-people frames | 0.775 | 0.764 |

- **Caveat on the 3+-people check:** it's not very selective on val, where 168 of 177 frames have 3 or more people. Test has 90 of 210 such frames, and there the cost is about one point of recall.
- **Phase 4:** because the variant passed, it is plugged in, as you instructed. The pipeline default is `crc-frame` at the 0.90 target **with NMS τ = 0.3** (λ and margin from the NMS calibration), labelled as such. A config switch (`nms: null`) gives the no-NMS baseline.

## 2026-11-10: Phase 4, proof-of-concept pipeline (branch `phase4-poc`)

- **Regenerated from clean commit `4626daf`:** NMS variant and block recall, with identical numbers.
- **`src/detector.py`:** wraps `baseline.detect` with the frozen settings, so its output is identical to the cached runs.
  - Optional `adapter`: a PEFT directory, or a state dict loaded with `strict=False`.
  - State-dict path tested: 40 head tensors saved and reloaded gave identical detections, with 0 unexpected keys. The PEFT path is untested until real LoRA weights exist.
- **`src/pipeline.py` + `configs/poc.yaml`:**
  - Each frame goes through: detect per tile → NMS (if set) → keep score ≥ λ → inflate by margin m → flag the frame if anything is kept.
  - λ and m are read from the calibration file for the configured method, target and NMS setting. The pipeline refuses an NMS τ that isn't the passed, chosen variant.
  - The summary records the operating point: method, λ, τ, margin, the calibration file's SHA-256 and its git commit, plus the run's own commit.
- **Default:** `crc-frame` + NMS τ = 0.3 at the 0.90 target (λ = 0.2503, m = 0.3043). Alternatives: `nms: null` for the plain baseline; target 0.80.
- **Replay blocks (all test, explicitly requested):**
  - 1321–1360: tall grass, the main source of false boxes.
  - 481–520: forest shadow, the weakest test block at 0.703.
  - 281–320: easy (0.987 at λ = 0.25 without NMS).
  - Running inference on these blocks is a re-run on test, approved by your instruction to replay them. Nothing is tuned on it.
- **Labels are used only for reporting:** per-block frame and pooled recall against 0.80 and 0.90, and false boxes per tile. The pipeline's own annotated images carry no labels; `src/poc_examples.py` draws a labelled sheet for the report.
- **Consistency test:** kept detections must equal the Phase 3 test cache after the same NMS and threshold (scores within 1e-4, boxes within 0.02 px). It passed on an 11-tile development run.
- **Near-duplicate frame skipping:** not implemented (optional). Recorded in `summary.json`.
- **Split buffers:** frames at block edges were dropped from the splits, so a "40-frame block" replays fewer frames.

## 2026-11-10: PoC replay (`results/poc-replay`, commit `fb95598`, dirty=false)

- **Operating point:** `crc-frame` + NMS τ = 0.3, target 0.90, λ = 0.2503, m = 0.3043. Calibration `conformal-nms.json`, sha256 `22654997…`, from commit `4626daf`.
- **Run:** 90 frames and 222 tiles at 0.80 s per tile. 266 boxes kept; all 90 frames flagged, which is expected because every SARD frame contains people.
- **Per-block frame recall** (descriptive; one block each):

  | Block | Frame recall | Against 0.80 | Against 0.90 | False boxes per tile |
  |---|---|---|---|---|
  | 1321–1360 | 0.938 | meets | meets | 0.29 |
  | 481–520 | 0.703 | **misses** | **misses** | 0.18 |
  | 281–320 | 0.987 | meets | meets | 0.17 |

  481–520 is shown as it is: tiny people in deep forest shadow (example `gss507`, 3 of 7 found).
- **Consistency:** kept detections match the Phase 3 cache on 222 of 222 tiles. Raw box counts differed on 5 tiles. Cause: a bug in the check, not the pipeline. The check re-filtered the cache with `> 0.05`, but the cache rounds scores to 4 decimals, so a score just above 0.05 is stored as 0.0500 and was dropped. Against the full cache all 5 match. The filter is removed in `pipeline.py`. `summary.json` from this run still shows `tiles_with_raw_count_mismatch: 5`, explained here.
- **Sizes:** the annotated images (11 MB) are not committed. `summary.json`, `run.json`, `config.yaml` and `frames/` (360 KB) are committed with `-f`.

## 2026-11-10: PoC review follow-ups

- **Split labels in `summary.json`:** read from the split manifests (`block_splits` in `pipeline.py`), not typed in.
  - All three replayed blocks are **test**, including the easy block 281–320.
  - Each test block carries the note "repeat look at test with a frozen operating point (nothing tuned)".
  - Blocks outside val, calib and test would get `held_out: false`, with their target comparisons only under `descriptive_only`.
- **Frame counts** appear next to every per-block number: 35, 30 and 25 frames, fewer than 40 because of the split buffers.
- **`flagged_frames`** is removed from the headline output. It stays in the JSON, marked uninformative on SARD, because every SARD frame contains people.
- **Example sheet captions** state how each frame was selected: best frame of the easy block (best case); most false boxes in 1321–1360 (worst case by rule); most missed people in 481–520 (worst case by rule, shown as is); best frame of 481–520 (best case).
  - The gss1337 observation is passed with `--note` and marked unconfirmed.
  - Command: `python src/poc_examples.py --note "gss1337=two red boxes sit on dark shapes next to a found person - possibly an unlabelled person (unconfirmed)"`.
- **Shadow-block misses (481–520):** recovering these people would need a much lower threshold and far more false boxes everywhere (worst-block at 0.90 needs λ = 0.031, which is unusable). This replaces a "can't recover" sentence that appeared only in the checkpoint message, not in this log.
- **Adapters:** LoRA adapter loading is untested until real weights exist; only head state dicts are tested.

## 2026-11-17: Phase 5 prep, training code and Mac dry run (branch `phase5-hpc`)

- **New files:**
  - `src/train.py`: head-only or LoRA + head training; reads only train and val.
  - `configs/p5_head.yaml`, `configs/p5_lora.yaml`.
  - `tests/test_adapter.py`, `tests/dry_run.sh`.
  - `slurm/train.sbatch`, `slurm/smoke.sbatch`.
  - `docs/HPC.md`: updated with the cluster facts; unknowns still marked.
- **Detector hook (`src/detector.py`):** the LoRA path was broken. PEFT 0.21 calls `get_input_embeddings()`, which transformers 5.22 leaves unimplemented for Grounding DINO. Fixed with `peft_compat()`. A PEFT directory may now also contain `head.pt`.
- **Decisions forced by the model:**
  - **Class head:** it has no parameters (a dot product between image and text features), so "head" means the box MLP plus the text projection: 329,476 parameters.
  - **Tied box MLP:** one set of weights is shared by 6 decoder levels and the output. It is trained as a head parameter, not by PEFT, because PEFT would give each tied copy its own adapter.
  - **Encoder losses (`*_enc`):** weight 0. The checkpoint's encoder class logits range from about −140 to +62, and `loss_ce_enc` is about 28,000 against about 0.1 for the decoder `loss_ce` on val.
  - **Frozen modules** stay in eval mode, with no dropout. MPS attention has no dropout kernel.
- **Adapter tests (`python -m unittest discover -s tests`, 4 tests, all passing):**
  - Untrained `head.pt` and untrained LoRA directories give identical detections on 2 val tiles.
  - Controls: perturbing the text projection, or LoRA B, changes the detections.
- **Dry runs (`bash tests/dry_run.sh <config>`):** 20 train and 20 val tiles, batch 1, 1 epoch, on MPS in fp32.
  - The runs had `dirty: true` because the code was not yet committed. That is acceptable for a dry run, and no results are taken from them.
  - **Head:** passed in 6 min 44 s. Epoch 0 val AP50 0.9302 (20-tile subset), epoch 1 0.9302.
  - **LoRA:** passed in 3 min 26 s. Epoch 0 0.9302, epoch 1 0.9297.
  - Both checked the preemption flow: simulated preemption, then exit 75; `--resume auto` resumed at step 3 of 20 and finished; a second resume reported "already finished"; the export loaded through `Detector`.
- **Incident:** the first head dry run, at batch 2, took **7 h 13 min**. That broke the 30-minute rule; it was not intended.
  - Cause: a training step at batch 2 needs about 12.2 GB on MPS, so the 16 GB Mac swapped (1,781 s per tile).
  - Fix: the dry run now uses batch 1 (6.9 GB, about 6–11 s per step). Mac runs from now on are wrapped in `timeout`.

## 2026-11-24: Phase 5 paths via `DR_ROOT`, Slurm partition and GPU

- **Path resolution:**
  - **No absolute paths:** `src/utils.py` gains `dr_root()`, `under_root()` and `in_repo()`. `DR_ROOT` comes from the env var; the default is the repo's parent folder.
  - **Under `$DR_ROOT`:** `data_root`, `output_dir` (default `$DR_ROOT/runs/<run_name>`) and the HF cache (`$DR_ROOT/hf_cache`, used if it exists).
  - **Inside the repo:** manifests and `results/metrics` (versioned).
  - **Logging:** `run.json` records the resolved paths; the config hash is the same on every machine.
  - **Clear error:** `train.py` exits with a message if `data_root` is missing.
- **HPC:** `DR_ROOT=/mfs/io/groups/zare/Xander/disaster-relief`, holding `repo/`, `data/`, `hf_cache/`, `runs/` and `logs/`. Checkpoints and logs never go under scratch.
- **Slurm** (`slurm/*.sbatch`):
  - `--partition=gpu-preempt`, `--gres=gpu:nvidia_a100-sxm4-80gb:1` (TODO-HPC: fallback `nvidia_geforce_rtx_3090:1`), `--requeue`.
  - `--output=../logs/%x-%j.out`, so jobs are submitted from `$DR_ROOT/repo`.
  - `DR_ROOT` is exported from the submit folder's parent.
  - The smoke job checks the layout and that every train and val tile exists.
- **Checked on the Mac** with a stand-in root in a temp folder (`repo` and `data` symlinked, real `runs/` and `logs/`, `DR_ROOT` set):
  - `python -m unittest discover -s tests`: 4 tests OK.
  - `tests/dry_run.sh`: passed for head (1 min 39 s) and LoRA (1 min 54 s), with preemption exit 75, resume at step 3 of 20, "already finished", and the export loading through `Detector`.
  - Val AP50 on the 20-tile subset:
    - Head: 0.9302 at epoch 0 and 0.9302 at epoch 1.
    - LoRA: 0.9302 at epoch 0 and 0.9306 at epoch 1. The gain is below `min_delta`, so epoch 1 is not "best".
  - All outputs landed in `$DR_ROOT/runs/`; nothing new was written inside the repo.
  - With the default `DR_ROOT` on the Mac (`~/Documents/Code`, no `data/`), `train.py` stops with the clear message.

## 2026-11-24: HPC smoke test data check failed; data layout pinned down (Mac side only)

- **Cluster failure:** "train 3676 tiles, 3676 missing under $DR_ROOT/data/raw/sard-roboflow-tiles". The datasets had been copied to `$DR_ROOT/data/{heridal,sard-roboflow-tiles,visdrone}`, without the `raw/` level. The cluster layout is being fixed by hand; the code is unchanged.
- **The path rule is correct and the same everywhere:** `$DR_ROOT / data_root (config) / file_name (manifest)`, through `under_root()`. `train.py`, `tests/test_adapter.py` and `slurm/smoke.sbatch` all use it.
- **Required tree** (from the manifests' `file_name` values):
  - **Required for training:** `data/raw/sard-roboflow-tiles/{train,valid,test}/images/`. All three folders are needed even for training, because the frozen splits mix Roboflow's folders.
  - **Optional:**
    - `data/raw/heridal/images/test/`
    - `data/raw/visdrone/unzipped/VisDrone2019-DET-val/images/`
    - `data/processed/{heridal,visdrone}/tiles300/`
- **New `tests/check_data.py`** (stdlib only, 0.2 s):
  - Reports tiles and missing counts for all 11 image manifests, plus the first 3 missing paths.
  - Exits 1 if SARD train or val is incomplete.
  - On the Mac with `DR_ROOT` set to the repo: all 11 manifests report 0 missing.
  - With the default `DR_ROOT` (`~/Documents/Code`): everything missing, exit 1. This is expected; the Mac data lives inside the repo.
- **`docs/HPC.md`:**
  - Data layout section (tree, levels a copy can flatten, rsync commands that keep `raw/`).
  - Environment section: prefix env `$DR_ROOT/env`, `torch 2.6.0+cu124` installed with pip, and the activation lines.
  - Pre-submit checklist, which now includes `check_data.py`.
  - The named env "disaster" is removed from the HPC docs. The README's `conda activate disaster` is the Mac env and stays.
- **Inconsistencies noted, not changed:**
  - Commit `8935cdd` is titled "bs2 x accum4", but the configs still say batch 4 and accum 1, and `train.sbatch` passes no `--set`.
  - The `--gres` comments still say "fall back to 3090", but the line itself already requests the 3090.
  - Phase 2–4 scripts (`baseline.py`, `pipeline.py`, `show_examples.py`, `floor_misses.py`) resolve `data_root` against the working directory, not `DR_ROOT`. Training is not affected.

## 2026-11-29: Phase 5 post-training evaluation, head-only (plan section F)

- **Run checked (`runs/p5_head`, Slurm job 4223638):**
  - Training commit `394ac17` (clean), config hash `2979a89b5a58`, which matches the export's `meta.json`.
  - CUDA bf16, batch 2 × accum 4.
  - Early stop after epoch 29 (patience 5, min_delta 0.002). Best epoch 24: val AP50 0.9036 in the internal eval.
  - `head.pt` (sha256 `29e05ca6…`) loads through the detector hook: 8 tensors loaded, 0 unexpected keys. All tied box-head copies take the new weights.
  - LoRA was not run (out of time).
- **New code (untracked when run):**
  - `src/p5_detect.py`: the frozen `baseline.detect` path through `Detector(adapter=…)`; same cache format as `baseline.py`.
  - `src/p5_eval.py`: imports the scorers from `evaluate`, `analyze`, `conformal` and `conformal_nms` unchanged.
  - Configs: `configs/p5_head_{val_f001,calib_f001,test_f001,heridal,visdrone}.yaml`.
  - Each `run.json` shows commit `394ac17` with dirty=false, because untracked files don't count. It also records the SHA-256 of `p5_detect.py`, `detector.py`, `baseline.py` and the config, so the commit that adds them can be matched.
- **Checks on the new scoring code:** it reproduces every published zero-shot number from the Phase 2–3 caches:
  - AP50: val 0.8567, test 0.753, HERIDAL 0.8716, VisDrone 0.5418.
  - crc-frame λ: 0.449 / 0.351 / 0.250 / 0.139.
  - Test error breakdown: 84 / 24 / 60 false, 182 missed.
- **Floors:**
  - Val, calib and test caches use a 0.01 floor.
  - AP is reported on the cache filtered to ≥ 0.05, as every zero-shot AP was.
  - HERIDAL and VisDrone use a 0.05 floor, as the zero-shot runs did.
- **Gate (val AP50 > zero-shot 0.857): PASSED**, with 0.902 [0.851, 0.938]. Caveat: val also chose the best epoch, so this number is optimistic.
- **Recalibration (crc-frame on calib; λ not reused):**
  - At the 0.90 target, λ is 0.343 without NMS and 0.341 with NMS 0.3 (zero-shot: 0.250 for both). The box margin is 0.278.
  - Val frame recall: 0.878 without NMS (0.879 with NMS). False boxes per tile: 0.051 without NMS (0.024 with NMS).
- **Forgetting check:**
  - HERIDAL AP50: 0.872 → 0.879.
  - **VisDrone AP50: 0.542 → 0.457** (AP50:95 0.237 → 0.185). This is forgetting on the urban, off-domain set.
- **Test used once:**
  - Inference run `results/p5-head-test-f001` on commit `394ac17`, plus the untracked eval files above. It was scored once by `p5_eval.py --stage test` after every setting was frozen (see `frozen` in `results/metrics/p5_head_summary.json`).
  - `p5_eval.py` refuses to score test a second time. Nothing was tuned on test.
- **Test results:**
  - AP50 0.817 [0.763, 0.877], against 0.753 zero-shot.
  - At the 0.90 target, frame recall is 0.828 without NMS and 0.827 with NMS (zero-shot: 0.861 / 0.856). False boxes per tile: 0.084 without NMS and 0.050 with NMS (zero-shot: 0.456 / 0.219).
  - Block 481–520: 0.688 (zero-shot 0.703).
- **Results:** tables are in `docs/results-phase5.md`.

## 2026-11-29: Phase 5 recall-vs-false-boxes figure and target table (descriptive reuse of test)

- **Descriptive reuse of already-scored test detections.** `src/p5_figure.py` reads only the saved caches and the frozen record in `results/metrics/p5_head_summary.json`:
  - Saved caches: `results/p5-head-{val,test}-f001`, `results/baseline-val-full-f001` and `results/baseline-test`.
  - It runs no new inference, and no threshold or setting is chosen from test.
  - Each target's λ is the crc-frame threshold calibrated on calib (no NMS) and frozen before test was scored.
- **Outputs:**
  - `results/figures/p5-recall-vs-fp.png`, in the style of Figure 5 (`conformal-recall-vs-fp.png`). The curves use one λ grid from 0.05 to 0.70, so that zero-shot test, which has a 0.05 floor, is comparable.
  - `results/metrics/p5_head_curves.json`.
  - A target-vs-achieved table in `docs/results-phase5.md`, in the style of Table 7.
- **Reading:** at matched recall, head-only gives far fewer false boxes on both val and test. But the calib-calibrated λ under-covers on test at every target:
  - Head-only gaps: −0.113, −0.127, −0.072 and −0.024.
  - Zero-shot gaps: −0.107, −0.063, −0.039 and −0.029.
  - Block 481–520 is the worst test block at every target.

## 2026-11-29: Phase 5 provenance verified at `e11a9e7`

- **Check:** every SHA-256 recorded in `results/p5-head-{val-f001,calib-f001,test-f001,heridal,visdrone}/run.json` was compared with the committed file at `e11a9e7` (`git show HEAD:<path>`) and with the working tree. All match.
  - Code: `src/p5_detect.py`, `src/detector.py`, `src/baseline.py`.
  - Each run's `configs/p5_head_*.yaml`.
- **Provenance is closed at `e11a9e7`:** the caches were produced by exactly the code and configs committed there, although each `run.json` shows commit `394ac17` with dirty=false.
- **Adapter:** `runs/p5_head/export/best/head.pt` is gitignored. Its recorded hash (`29e05ca6…`) matches the file on disk.
- **Scorers:** `src/p5_eval.py` and `src/p5_figure.py` only score the caches and were not hashed in `run.json`. They are committed at `e11a9e7`, so the metrics can be regenerated from there.
- **Not an eval run:** `results/p5-head-dryrun/run.json` holds only a training `config_hash`, a hash of the config contents rather than of a file.

## 2026-11-29: Phase 5 cluster run (record) and close-out

- **Cluster jobs** (from `logs/` and `runs/p5_head/run.json`):
  - **Smoke 4223456:** failed at the data check. The data had been copied without the `raw/` level; it was fixed by hand on the cluster.
  - **Smoke 4223590:** passed (`SMOKE PASSED`, both dry runs included). `sacct`: node g-01-02, elapsed 00:12:34, 0 restarts. The saved log is partial because the earlier failed attempts also wrote to `logs/`; it was not a restart.
  - **Train 4223638** (`configs/p5_head.yaml`, RTX 3090, node g-01-03): the log shows `restart 0` and `run.json` records no resumes, so it was not requeued (`sacct`: 0 restarts, elapsed 04:30:32). Training ran 00:07–04:36 UTC on 2026-11-26 and stopped early after epoch 29.
- **Versions:**
  - Training on the cluster: `transformers 5.24.1`, `peft 0.22.0`, `torch 2.6.0+cu124`.
  - Evaluation on the Mac: `transformers 5.22.1`, `peft 0.21.2`.
  - This does not affect results. The cluster's epoch-0 val AP50 (untrained model) was 0.858, reproducing the zero-shot 0.857, and the Mac re-scoring of the head gave 0.902 against the cluster's internal 0.9036.
- **Not copied back:** `results/metrics/p5-head-train.json` (written by `train.py` inside the cluster checkout).
- **LoRA + head was not run** (out of time). It is marked as such in `configs/p5_lora.yaml`, the `src/train.py` docstring, `docs/HPC.md` and the README. Only the untrained adapter and the dry runs were tested.
- **Docs close-out:**
  - README covers Phases 0–5, the tags (including the `phase4-poc` branch/tag clash and the extra `phase2-done` tag) and the results.
  - `docs/HPC.md` gains a "What ran" section.
  - The `TODO-HPC` comments in `slurm/*.sbatch` are replaced by notes; no `#SBATCH` values changed.
- **Untracked:** `results/p5-head-dryrun/`, which was committed by mistake in `e11a9e7` by a `results/p5-head-*` glob.
- **Phase 5 is closed.**

## 2026-12-07: README Results section expanded (figures, box key, extra tables)

- **README Results:** now shows the figures inline with captions on how tiles were chosen, a box-colour key for both sheet styles, a scores glossary, the zero-shot target table (Table 7), and for Phase 5 a "more scores" table, the error breakdown, per-block test recall and the head-only target table. All numbers are copied from `docs/results-phase3.md`, `docs/results-phase5.md` and `results/metrics/p5_head_summary.json`.
- **New figures, from saved outputs only** (no inference, nothing chosen on test):
  - `src/p5_examples.py` → `results/figures/p5-examples.jpg`: zero-shot vs head-only on test frames gss300, gss1337 and gss507, each at its own 0.90-target λ (0.250 / 0.343, no NMS), matching IoU ≥ 0.3.
    - **Descriptive reuse of already-scored test detections.** The frames are the Phase 4 PoC sheet's, picked by fixed rules before fine-tuning.
  - `src/p5_plots.py` → three charts:
    - `p5-training-curve.png`: from `runs/p5_head/log.csv`.
    - `p5-block-recall.png` and `p5-error-breakdown.png`: from the summary JSON; test numbers are descriptive reuse.
- **Scene names in the per-block table:** only for blocks already looked at (281–320 easy, 481–520 forest shadow, 1321–1360 tall grass). The other blocks are left blank.

## 2026-12-07: Test people found/missed at two operating points (descriptive)

- **Descriptive reuse of the test scoring.** Counted from saved detections only (`results/p5-head-test-f001`, `results/baseline-test`): no new inference, nothing chosen on test. Both λ values are the calib-calibrated ones in `results/metrics/p5_head_summary.json`. No NMS. Found = at least one kept box with IoU ≥ 0.3 (any box, not one-to-one), out of 619 test people (ignore regions excluded).

| Model, target | λ | Found | Missed | Pooled recall |
|---|---|---|---|---|
| Head-only, 0.95 | 0.227 | 556 | 63 | 0.898 |
| Zero-shot, 0.90 | 0.250 | 509 | 110 | 0.822 |

- **Agrees with the summary JSON:** pooled recall 0.8982 / 0.8223 matches `test.operating.{ft,zs}.no_nms` `recall`.
- **Matching rule matters a little:** with one-to-one matching at IoU ≥ 0.3 (`match_image`, as on the example sheets), the counts are 553 / 66 (0.893) and 505 / 114 (0.816).

## 2026-12-08: Head-only test people found/missed at the 0.90-target threshold (descriptive)

- **Descriptive reuse of the test scoring.** Counted from the saved head-only detections only (`results/p5-head-test-f001`): no new inference, nothing chosen on test. λ = 0.343 (calib-calibrated 0.90 target, from `results/metrics/p5_head_summary.json`), no NMS. Found = any kept box with IoU ≥ 0.3, out of 619 test people (ignore regions excluded); same rule as the 2026-12-07 entry.
- **Result:** found 490, missed 129, pooled recall 0.792. This matches the summary JSON's `test.operating.ft.no_nms["0.90"].recall` (0.7916).

## 2026-12-08: Three-threshold comparison sheet (descriptive)

- **Descriptive reuse of saved test detections** (`results/baseline-test`, `results/p5-head-test-f001`): no new inference, nothing chosen on test. Same frames as the PoC sheet (gss300, gss1337, gss507, picked by fixed rules before fine-tuning).
- `python src/p5_examples.py --sheet 3thr` → `results/figures/p5-examples-3thr.jpg`. Three rows per frame, each λ from `results/metrics/p5_head_summary.json`, calibrated on calib, no NMS:
  1. zero-shot at 0.250;
  2. head-only at 0.343 (fewest false boxes);
  3. head-only at 0.227 (highest recall).
- **Counting:**
  - Found = any kept box with IoU ≥ 0.3, as in the 556/63 count and the summary's pooled recall.
  - False boxes = one-to-one IoU ≥ 0.3 false positives, as in the summary's `fp_per_tile`, so duplicates count.
- **`p5-examples.jpg` unchanged:** the default `python src/p5_examples.py` still rebuilds it byte for byte (one-to-one found), which was checked by md5.

| Frame | Zero-shot 0.250 | Head-only 0.343 | Head-only 0.227 |
|---|---|---|---|
| gss300 | 4/4, 1 false | 4/4, 0 false | 4/4, 1 false |
| gss1337 | 6/6, 4 false | 6/6, 2 false | 6/6, 2 false |
| gss507 | 3/7, 0 false | 3/7, 0 false | 4/7, 1 false |

- **Not like the old sheet:** gss1337 head-only at 0.343 reads 6/6 here but 5/6 on `p5-examples.jpg`. One person's best box (IoU 0.55) is taken by a neighbour under one-to-one matching, but it still counts as found under the any-box rule.
- **Duplicate:** the extra gss507 find at 0.227 comes with a duplicate box on the same person (scores 0.289 and 0.242), which is the 1 false box.

## 2026-12-08: "Where fine-tuning helps" example sheet (frames selected to illustrate; descriptive)

- **Descriptive reuse of saved test detections** (`results/baseline-test`, `results/p5-head-test-f001`): no new inference, and nothing chosen for the model or thresholds.
- **Selected to illustrate, not typical:** the frames were picked *from the test results* to show cases where fine-tuning helps.
- **Command:** `python src/p5_examples_best.py` → `results/figures/p5-examples-best.jpg`.
- **Rows:** zero-shot at λ = 0.250 (0.90 target) and head-only at λ = 0.227 (0.95 target), both from `results/metrics/p5_head_summary.json`, no NMS.
- **Counting, as in the three-threshold sheet:**
  - Found = any kept box with IoU ≥ 0.3.
  - False boxes = one-to-one IoU ≥ 0.3 false positives.
- **Frame categories** over all 210 test frames (every frame has people), head-only vs zero-shot:

| Category | Frames | Rule |
|---|---|---|
| Better | 66 | more found and no more false boxes, or same found and fewer false boxes |
| Same | 69 | same found, same false boxes |
| Worse | 55 | fewer found and no fewer false boxes, or same found and more false boxes |
| Mixed | 20 | more found with more false boxes, or fewer found with fewer false boxes |

- **Totals reproduce the summary:** 556 vs 509 people found, and 297 vs 246 false boxes (0.551 vs 0.456 per tile).
- **Selection rule:** among "better" frames, rank by extra people found, then false boxes removed, then median person box side (visibility), then frame number. Take the top 4, at most one per 40-frame block.

| Frame | Block | Zero-shot | Head-only |
|---|---|---|---|
| gss510 | 481–520 | found 3/5, 3 false | found 5/5, 1 false |
| gss222 | 201–240 | found 1/4, 3 false | found 2/4, 0 false |
| gss1585 | 1561–1600 | found 1/2, 1 false | found 2/2, 0 false |
| gss1713 | 1681–1720 | found 1/2, 1 false | found 2/2, 0 false |

- **Existing sheets unchanged:** `p5-examples.jpg` and `p5-examples-3thr.jpg` have the same md5 as before.

## 2026-12-08: "Limitations on VisDrone" example sheet (tiles selected to illustrate limitations)

- **Saved detections only:** `results/zeroshot-visdrone-tiles300`, `results/p5-head-visdrone`. No new inference and nothing chosen for the models; only example tiles are selected.
- **Selected to illustrate limitations, not typical.**
- **Command:** `python src/p5_visdrone_limits.py` → `results/figures/p5-visdrone-limits.jpg` (1280×2790).
- **Scoring:** both models at score 0.3, one-to-one matching at IoU ≥ 0.5, as in `p5_eval.py --stage forget`. The per-tile counts sum to the stored `forgetting` tp/fp (checked by assertions):
  - zero-shot: 1429/3295 found, 578 false boxes;
  - head-only: 1113/3295 found, 488 false boxes.
- **Tile categories** (head-only vs zero-shot, same rules as the SARD best-cases sheet): better 46, same 85, worse 102, mixed 67 (of 300).
- **Median person size** (shorter side / height, px):

| Model | Found | Missed |
|---|---|---|
| Zero-shot | 14 / 31 (n = 1429) | 9 / 21 (n = 1866) |
| Head-only | 15 / 33 (n = 1113) | 9 / 21 (n = 2182) |

- **Selection rule:**
  - Only tiles where the median shorter side of the relevant people is ≥ 10 px.
  - Ranked by count, then that median, then tile id.
  - At most one tile per VisDrone sequence.
  - **Forgetting:** most people found by zero-shot but missed by head-only.
  - **Hard for both:** most people missed by both, with at least half the tile's people missed.

| Tag | Tile | Source image | Zero-shot | Head-only |
|---|---|---|---|---|
| forgetting | 6 | 0000001_04527_d_0000008 | found 13/32, 5 false | found 4/32, 0 false |
| forgetting | 50 | 0000193_01705_d_0000112 | found 11/32, 8 false | found 4/32, 6 false |
| hard for both | 27 | 0000086_01443_d_0000004 | found 12/78, 0 false | found 7/78, 0 false |
| hard for both | 190 | 0000291_03201_d_0000884 | found 6/67, 0 false | found 5/67, 0 false |

- **Rendering:** tiles are drawn at native size, with 2 px boxes. The 640×540 tile is padded with black.
- **Existing sheets unchanged:** `p5-examples.jpg`, `p5-examples-3thr.jpg` and `p5-examples-best.jpg` have the same md5 as before.

## 2026-12-08: "Limitations in rescue-like terrain" example sheet (selected to illustrate limitations)

- **Saved detections only:** no new inference, and nothing chosen for the models or thresholds.
- **Selected to illustrate limitations, not typical:** only example frames/tiles were picked.
- **Command:** `python src/p5_terrain_limits.py` → `results/figures/p5-terrain-limits.jpg` (1600×2849).
- **SARD rows** (test): zero-shot at λ = 0.250 and head-only at λ = 0.227, no NMS.
  - Found = any kept box with IoU ≥ 0.3.
  - False boxes = one-to-one IoU ≥ 0.3.
  - Totals asserted: 509 / 556 found.
- **HERIDAL rows** (300 tiles): both at score 0.3, one-to-one at IoU ≥ 0.5, as in the forgetting check. Totals asserted against the stored `forgetting` tp/fp.

| Source (unit) | Better | Same | Worse | Mixed |
|---|---|---|---|---|
| SARD test (210 frames) | 66 | 69 | 55 | 20 |
| HERIDAL (300 tiles) | 26 | 225 | 45 | 4 |

- **Median person size** (shorter side, px):

| Source | Model | Found | Missed |
|---|---|---|---|
| SARD | Zero-shot | 41 (n = 509) | 26 (n = 110) |
| SARD | Head-only | 40 (n = 556) | 22 (n = 63) |
| HERIDAL | Zero-shot | 53 (n = 294) | 42 (n = 43) |
| HERIDAL | Head-only | 53 (n = 300) | 49 (n = 37) |

- **Selection rules:**
  - **SARD "hard for both":** frames ranked by people missed by both, then median shorter side of those people. At most one per 40-frame block. Frames already on the other SARD sheets (gss300, 1337, 507, 510, 222, 1585, 1713) are skipped, so gss507 and gss222 (otherwise first) are not repeated.
  - **HERIDAL:** one "hard for both" and one "fine-tuned misses", ranked by count, then people with no kept box near them (IoU < 0.1), then median shorter side. Different source images.
- **Judged by eye:**
  - Source image ZRI_2061 is a park (gravel path, bench, paved edge), so it is excluded as not natural terrain.
  - The first run picked its tile 163. Excluding it also drops tiles 169 and 173 from the same image.

| Tag | Example | Scene | Zero-shot | Head-only |
|---|---|---|---|---|
| hard for both | SARD gss514 (481–520) | forest edge, shadow | found 3/6, 2 false | found 3/6, 1 false |
| hard for both | SARD gss1575 (1561–1600) | tall grass | found 1/3, 0 false | found 1/3, 0 false |
| hard for both | HERIDAL tile 110 (MED_0003) | rocks, scrub, shadow | found 1/3, 1 false | found 1/3, 1 false |
| fine-tuned misses | HERIDAL tile 45 (MED_3040) | rocky slope, bushes | found 1/1, 0 false | found 0/1, 0 false |

- **HERIDAL tile 110:** its two missed people stand together in shadow, and both models draw one merged box around them. That box counts as a false box and both people as missed at IoU ≥ 0.5. It is a merged-box failure, not a total miss.
- **HERIDAL tile 45:** head-only has no box near the person (a true miss).
- **Existing sheets unchanged:** all four other `p5-*.jpg` sheets have the same md5 as before.

## 2026-12-11: LoRA + head fine-tune: plan pre-registered before training

- **Status:** LoRA + head (`configs/p5_lora.yaml`) was marked not run in Phase 5. It is now being run.
- **Timing, stated plainly:** this run starts after the head-only results on test were known (test AP50 0.817, frame recall 0.828 and 0.084 false boxes per tile at the 0.90 target; see `results/metrics/p5_head_summary.json`). LoRA is therefore not a blind comparison. The gate and evaluation below are fixed now, before any LoRA training.
- **Settings:** as in `configs/p5_lora.yaml` at the commit that adds this entry, and not tuned afterwards:
  - LoRA r = 8, alpha = 16, dropout 0.05, on the decoder attention and FFN layers;
  - lr_lora 2e-4, head lr 1e-4;
  - 30 epochs, early stopping patience 5 with min_delta 0.002 on val AP50;
  - batch 2 × grad_accum 4, bf16.
- **Change rule:** any change to these settings, or a second LoRA run, will be logged here first, with the reason.
- **Data:** `src/train.py` reads only train and val (`ALLOWED_SPLITS`). The best epoch is chosen on val AP50.
- **Output:** `$DR_ROOT/runs/p5_lora` (from `slurm/train.sbatch`), with `export/best/` holding `adapter_config.json`, the LoRA weights and `head.pt`.
- **Gate:** on full val, measured exactly as for head-only (`p5_detect.py` cache at floor 0.01, scored at floor 0.05 by `p5_eval.py`), not from `train.py`'s internal log:
  - **Improvement:** LoRA val AP50 above head-only's stored val AP50 of 0.9017 (`results/metrics/p5_head_summary.json`), scored with the same `p5_detect` / `p5_eval` pipeline, counts as an improvement over head-only.
  - Gate stated to 4 decimals to avoid a rounding band; set before any LoRA training.
  - **Minimum:** LoRA val AP50 ≥ 0.857 (zero-shot) is required for LoRA to be evaluated further and reported as a fine-tuned model.
  - **Below 0.857:** the run is recorded here as failing the gate, with its val AP50, and is not evaluated further.
- **Evaluation:** repeats the head-only steps exactly:
  1. val gate;
  2. recalibrate crc-frame on calib (same targets 0.70/0.80/0.90/0.95, box margin, NMS variant);
  3. forgetting check on the HERIDAL and VisDrone 300-tile sets;
  4. test scored once, with the summary and tables written as for head-only.
  - No step is repeated after test.
  - Head-only results, configs and `results/metrics/p5_head_summary.json` are not changed.
- **Pre-flight on the Mac:** see the next entry.

## 2026-12-11: LoRA pre-flight on the Mac (before cluster work)

- **LoRA adapters:** 72 modules, 12 in each of the 6 decoder layers:
  - `self_attn`: query, key, value, out_proj;
  - `encoder_attn_text`: query, key, value, out_proj;
  - `encoder_attn`: value_proj, output_proj;
  - `fc1`, `fc2`.
- **Parameter counts:** 466,944 LoRA parameters plus 329,476 head parameters (box MLP and text projection), so 796,420 trainable in total.
- **Export:** `export/<best|last>/` holds `adapter_config.json`, `adapter_model.safetensors` and `head.pt`.
  - `src/detector.py` loads `head.pt` first, then the PEFT adapter.
  - The adapter hook reports `peft`, with 8 head keys loaded and 0 unexpected.
- **New test `tests/test_lora_roundtrip.py`:** in-memory detections equal the detections after export and reload through the hook, exactly.
  - Run for the untrained adapter.
  - Run for a control with seeded noise on LoRA B and the text projection, whose detections differ from the untrained ones, so the round trip really carries the weights.
- **Tests on the Mac:**
  - `python -m unittest discover -s tests -v`: 5 tests OK (4 existing, 1 new).
  - `tests/check_data.py`: OK.
  - `tests/dry_run.sh` for `p5_head` and `p5_lora`: both passed (preempt → exit 75, resume, already-finished, hook load).
- **Notes updated:** the "not run" notes in `configs/p5_lora.yaml` and the `src/train.py` docstring now say "run started 2026-12-11". No settings changed, and the head-only configs and results are untouched.

## 2026-12-15: LoRA + head run: provenance

- **Cancelled first submission:** job 4301693 was cancelled because a typo produced a wrong config path (`configs/p5_lora.yamlsqueue`). No training ran.
- **Training job 4303692:** elapsed time, node and restarts from `sacct`: *pending*.
- **Job 4301631** (FAILED in the same period): what it was, from `sacct`: *pending*.
- **Checksums verified:** all 14 files in `runs/p5_lora/` match the cluster's list (`shasum -a 256 -c`, paths relative to `runs/p5_lora`): same 14 paths, same hashes.
  - The list is kept for provenance as `results/p5_lora.sha256`. It is git-ignored like the rest of `results/`, so it needs `git add -f`.

## 2026-12-15: LoRA + head run summary and val gate (pre-registered 2026-12-11)

- **Run:** job 4303692 on CUDA, bf16, commit `f82d3bd` (the pre-registration commit, clean tree).
  - The config hash matches `configs/p5_lora.yaml` at that commit, and the export `meta.json` hash matches the run.
  - 0 resumes.
- **Training:** 15 epochs ran, 0–14 (epoch 0 is the untrained-model evaluation, then 14 training epochs; the limit was 30). Early stopping fired after epoch 14, with no gain > 0.002 over epoch 9 for 5 epochs.
  - *Corrected 2026-12-15: first written as "14 epochs".* `p5_lora_summary.json` `epochs_run` = 14 counts training epochs, the same definition as head-only's `epochs_run`.
  - Median 571 s per epoch (about 9.5 min). Epoch 0 (untrained model): val AP50 0.8581.
  - Best epoch 9: internal val AP50 0.9188.
  - Epochs 10, 12 and 14 scored 0.9195, 0.9204 and 0.9193 internally, but none beat 0.9188 by more than `min_delta` (0.002).
- **Val re-scoring** with the head-only pipeline:
  - `p5_detect.py` with `configs/p5_lora_val_f001.yaml`, cache floor 0.01.
  - `src/p5_lora_eval.py`, which uses `p5_eval`'s scorers unchanged: AP at floor 0.05, block bootstrap of 2000 resamples, seed 0.
  - The head-only and zero-shot val AP50 recomputed from their caches match the stored values.

| Val (553 tiles) | Zero-shot | Head-only | LoRA + head | LoRA 95% range |
|---|---|---|---|---|
| AP50 | 0.8567 | 0.9017 | **0.9198** | [0.8854, 0.9479] |
| AP50:95 | 0.4695 | 0.5018 | 0.5074 | [0.4736, 0.5798] |
| AP small | 0.2830 | 0.3329 | 0.3306 | [0.2035, 0.3690] |

- **Paired block bootstrap**, LoRA minus the other model on the same draws:
  - vs head-only: AP50 +0.0181 [0.0028, 0.0347], share > 0 = 0.994; AP50:95 +0.0056 [−0.0065, 0.0178], 0.80.
  - vs zero-shot: AP50 +0.0631 [0.0296, 0.0929], 1.00; AP50:95 +0.0379 [0.0193, 0.0589], 1.00.
- **Gate result:** LoRA val AP50 0.9198 is above head-only's stored 0.9017, so it **passes as an improvement**. It is also ≥ 0.857, so it is evaluated further.
  - Caveat, as for head-only: val also chose the best epoch, so this val AP50 is optimistic.
- **Gate accepted** on 2026-12-15. Calib, forgetting check and test follow (Step 2).
- **Code change:** `src/p5_detect.py` now accepts a LoRA export directory (hashed file by file) and checks unexpected head keys inside it. Head-only behaviour is unchanged.
  - The first LoRA val cache was made from an uncommitted tree (`dirty: true`). After the code was committed (`bd4d00d`), it was re-run from the clean tree: `run.json` records `dirty: false` at `bd4d00d`, and the cache is byte-identical to the first one.
  - Re-scored val AP50 is unchanged at 0.9198, and `p5_lora_summary.json` did not change. Same checkpoint (`export/best`, epoch 9); no other epoch was scored.
  - **Val is optimistic:** val also selected the epoch (early stopping and best export), so the val numbers above favour LoRA, as they did head-only. Test is the unbiased comparison.

## 2026-12-15: LoRA + head: calib, forgetting check and test (scored once)

- **Caches:** calib, HERIDAL and VisDrone were cached from the clean tree at `22ba56d`, and test from the clean tree at `8398523`.
  - All five LoRA caches (val, calib, test, HERIDAL, VisDrone) used the same adapter (`runs/p5_lora/export/best`, epoch 9, sha256 `ec631513…`).
  - Test was cached once and scored once (`p5_lora_eval.py --stage test --confirm-test-once`).
  - The freeze and the "test used" mark were written before any test detection was read. No re-runs and no tuning on test.
- **Box margin:** recalibrated on calib for each target, exactly as for head-only. `crc_point` re-derives it from each model's own calib matches.
- **Calib λ** (crc-frame on calib):

| NMS | Target | Zero-shot | Head-only | LoRA | LoRA margin |
|---|---|---|---|---|---|
| none | 0.90 | 0.2503 | 0.3428 | 0.3549 | 0.272 |
| none | 0.95 | 0.1392 | 0.2272 | 0.2058 | 0.301 |
| 0.3 | 0.90 | 0.2503 | 0.3409 | 0.3522 | 0.272 |
| 0.3 | 0.95 | 0.1293 | 0.2245 | 0.1966 | 0.316 |

- **Test, main comparison: LoRA vs head-only** (paired block bootstrap, 2000 resamples, same draws):
  - AP50 0.8227 vs 0.8169: +0.0058 [−0.0131, +0.0227], share > 0 = 0.70.
  - AP50:95 +0.0057 [−0.0086, +0.0207], 0.77.
  - **The val gain (+0.018) does not show clearly on test:** the AP difference is small and its interval spans 0.
  - At score 0.3 (IoU ≥ 0.3), recall is 0.853 vs 0.832, +0.021 [0.002, 0.033], share > 0 = 0.98. Precision is 0.834 vs 0.851, −0.017 [−0.050, +0.025], share > 0 = 0.19.
- **Test vs zero-shot:** AP50 +0.0697 [0.0339, 0.0977], AP50:95 +0.0461 [0.0263, 0.0659], both share > 0 = 1.00.
- **Operating points on test** (each model at its own calib λ):

| NMS | Target | Frame recall: ZS / head / LoRA | False boxes per tile: ZS / head / LoRA |
|---|---|---|---|
| none | 0.90 | 0.861 / 0.828 / 0.824 | 0.456 / 0.084 / 0.097 |
| none | 0.95 | 0.921 / 0.926 / 0.921 | 2.110 / 0.551 / 0.583 |
| 0.3 | 0.90 | 0.856 / 0.827 / 0.829 | 0.219 / 0.050 / 0.065 |
| 0.3 | 0.95 | 0.918 / 0.919 / 0.922 | 1.080 / 0.204 / 0.236 |

- **People found out of 619** (no NMS; any box IoU ≥ 0.3 / one-to-one):

| Target | Zero-shot | Head-only | LoRA |
|---|---|---|---|
| 0.90 | 509 / 505 | 490 / 482 | 493 / 485 |
| 0.95 | 558 / 556 | 556 / 553 | 558 / 556 |

- **Forgetting check,** with paired tile-level bootstrap (2000 resamples, seed 0, same tile draws for all models; computed from the existing caches by a scratch script, no new detections). **Superseded** by the grouped intervals in the next entry; kept for the record:

| Set | AP50 ZS / head / LoRA | LoRA − ZS | LoRA − head |
|---|---|---|---|
| HERIDAL | 0.872 / 0.879 / 0.892 | +0.020 [0.004, 0.036] | +0.013 [−0.002, 0.027] |
| VisDrone | 0.542 / 0.457 / 0.492 | −0.050 [−0.066, −0.037] | +0.035 [0.023, 0.046] |

  - AP50:95 differences: HERIDAL +0.011 [−0.003, 0.024] vs ZS and −0.001 [−0.013, 0.011] vs head; VisDrone −0.041 [−0.048, −0.034] vs ZS and +0.011 [0.007, 0.016] vs head.
  - **Caveat:** tiles are resampled independently. Tiles from the same source image or sequence are correlated (VisDrone: 300 tiles from 53 sequences), so these ranges are likely too narrow.
- **Val is optimistic:** val selected the epoch (early stopping, best export), so the val numbers favour LoRA. Test is the unbiased comparison.

## 2026-12-15: LoRA + head: grouped forgetting intervals, results doc, figure, README/HPC notes

- **Forgetting intervals redone by group** (`src/p5_lora_eval.py --stage forget_ci`; results in `results/metrics/p5_lora_summary.json` under `forgetting_ci`):
  - Paired bootstrap of whole groups, 2000 resamples, seed 0, same draws for all three models. Existing caches only; no new detections.
  - The stage is allowed after test because it never reads test.
  - They supersede the tile-level intervals in the entry above.
- **Groupings from the file names:**
  - **VisDrone:** sequence, the first field of the source image name (53 sequences).
  - **HERIDAL:** location code, e.g. `VRD` in `train_VRD_0012_JPG…` (14 codes, very uneven in size: 1 to 21 source images).
  - Source image is also shown for both (HERIDAL 119, VisDrone 224).

| Set | Resampled by | LoRA − zero-shot AP50 | LoRA − head-only AP50 |
|---|---|---|---|
| HERIDAL | location (14) | +0.020 [+0.005, +0.055] | +0.013 [+0.002, +0.038] |
| HERIDAL | source image (119) | +0.020 [+0.001, +0.038] | +0.013 [−0.003, +0.027] |
| VisDrone | sequence (53) | −0.050 [−0.073, −0.035] | +0.035 [+0.021, +0.048] |
| VisDrone | source image (224) | −0.050 [−0.066, −0.035] | +0.035 [+0.024, +0.046] |

- **HERIDAL caveat:** 14 location groups are too few for reliable percentile intervals. The location-level LoRA − head-only range excludes 0, but the source-image range does not. Both are reported, and neither is treated as decisive.
- **VisDrone:** by sequence, the conclusions do not change. LoRA forgets less than head-only (+0.035) but is still below zero-shot (−0.050).
- **Test precision difference,** LoRA − head-only at score 0.3, IoU ≥ 0.3: −0.017 [−0.050, +0.025]. The point estimate was missing in the first report.
- **`docs/results-phase5.md`:** regenerated by `p5_eval.py --stage doc`, then `p5_figure.py`.
  - `write_doc` now fills Table 10's LoRA column from `p5_lora_summary.json` and appends the LoRA sections: paired test comparison (vs head-only first), operating points with people counts, LoRA error breakdown, and the forgetting table with grouped ranges.
  - Without a LoRA summary it reproduces the previous doc byte for byte (checked). The head-only sections are unchanged.
- **`results/figures/p5-recall-vs-fp.png`:** regenerated with LoRA val/test curves (dotted) and markers (triangles). LoRA curves are in the new `results/metrics/p5_lora_curves.json`. `p5_head_curves.json` was not rewritten (unchanged curves).
- **README, `docs/HPC.md`, `slurm/train.sbatch`:** "not run" notes updated, LoRA results added, and trainable parameters given (head-only 329,476; LoRA + head 796,420).
- **Still pending:** `sacct` for jobs 4303692 and 4301631.

## 2026-12-16: LoRA + head example sheets (descriptive reuse of the single test scoring)

- **Script:** `src/p5_lora_examples.py` (all five sheets; `--sheet N` for one).
  - Uses saved detections only: no detector run, no re-scoring, nothing written to `results/metrics/` (checksums of every metrics JSON compared before and after), `test_used` untouched.
  - Caches: LoRA `results/p5-lora-test-f001` and `-visdrone` (adapter sha256 `ec631513…`, asserted against `frozen`); head-only `p5-head-test-f001` and `-visdrone`; zero-shot `baseline-test`.
- **Thresholds:** the stored crc-frame lambdas for the variant drawn.
  - LoRA 0.90 / 0.95 no NMS: 0.3549 / 0.2058; 0.95 with NMS 0.3: 0.1966.
  - Head-only 0.95 no NMS: 0.2272.
  - Zero-shot 0.95 with NMS 0.3: **0.1293** (its stored NMS-0.3 value; 0.1392 is the no-NMS value).
- **Counting:**
  - SARD: found = any kept box with IoU ≥ 0.3; false box = one-to-one IoU ≥ 0.3 false positive. Totals asserted against the summary's `found_any_box` counts.
  - VisDrone: score 0.3, one-to-one IoU ≥ 0.5. Totals asserted against the stored forgetting tp/fp.
- **Frames chosen by rule** (each rule is printed in the sheet's caption; ties: larger median person size, then frame/tile number):

| Sheet | Frame / tile | Block / sequence | Model A: found / false / missed | Model B: found / false / missed |
|---|---|---|---|---|
| 1 `p5-lora-95-vs-90.jpg` (LoRA 0.90 → 0.95) | gss513 | 481-520 | 3 / 1 / 4 | 6 / 7 / 1 |
| | gss1579 | 1561-1600 | 2 / 0 / 3 | 4 / 6 / 1 |
| | gss222 | 201-240 | 1 / 0 / 3 | 3 / 1 / 1 |
| | gss1700 | 1681-1720 | 1 / 0 / 2 | 3 / 1 / 0 |
| 2 `p5-lora-vs-zs-95.jpg` (zero-shot → LoRA, NMS 0.3) | gss220 | 201-240 | 3 / 9 / 2 | 3 / 1 / 2 |
| | gss1699 | 1681-1720 | 4 / 11 / 1 | 5 / 3 / 0 |
| | gss1332 | 1321-1360 | 2 / 8 / 0 | 2 / 1 / 0 |
| | gss1591 | 1561-1600 | 2 / 6 / 0 | 2 / 0 / 0 |
| 3 `p5-lora-vs-head-95.jpg` (head-only → LoRA) | gss1708 (LoRA finds more) | 1681-1720 | 2 / 0 / 1 | 3 / 1 / 0 |
| | gss222 (LoRA finds more) | 201-240 | 2 / 0 / 2 | 3 / 1 / 1 |
| | gss493 (head-only finds more) | 481-520 | 2 / 3 / 0 | 1 / 4 / 1 |
| | gss1711 (head-only finds more) | 1681-1720 | 2 / 1 / 0 | 1 / 1 / 1 |
| 4 `p5-lora-95-misses.jpg` (LoRA 0.95) | gss512 | 481-520 | 3 / 7 / 3 | |
| | gss1575 | 1561-1600 | 1 / 0 / 2 | |
| | gss219 | 201-240 | 2 / 1 / 2 | |
| | gss1716 | 1681-1720 | 2 / 0 / 2 | |
| 5 `p5-lora-visdrone.jpg` (head-only → LoRA, score 0.3) | tile 26 | 0000086 | 18 / 0 / 92 | 33 / 2 / 77 |
| | tile 8 | 0000022 | 12 / 3 / 12 | 20 / 4 / 4 |
| | tile 46 | 0000163 | 6 / 3 / 20 | 14 / 3 / 12 |
| | tile 189 | 0000291 | 9 / 0 / 38 | 15 / 5 / 32 |

- **Sheet 1:** extra people found at 0.95 vs 0.90 by block: 481-520 +22, 201-240 +14, 1561-1600 +11, 1321-1360 +8, 1681-1720 +8, 281-320 +2 (total +65 = 558 − 493).
- **Sheet 2, all test tiles (NMS 0.3, 0.95 targets):** found 554 vs 557 of 619, false boxes 582 vs 127 (zero-shot vs LoRA).
- **Sheet 3, all 210 test frames (0.95 targets, no NMS):**
  - LoRA vs head-only on (found, false boxes): better 50, same 96, worse 56, mixed 8.
  - On found people only: same 193, LoRA more 9, LoRA fewer 7, one frame swaps one person each way. 10 people are found only by LoRA and 8 only by head-only (558 vs 556).
  - No frame differs by more than one person, so the sheet-3 picks are decided by the tie-breaks.
- **Sheet 4, all 61 people LoRA misses at 0.95:**
  - Median box 30 × 46 px (median shorter side 25 px).
  - Best LoRA score at IoU ≥ 0.3 (any cached box, floor 0.01): 26 near misses at 0.10–0.206; 35 below 0.10, of which 8 have no box ≥ 0.01.
- **Sheet 5:** on all 300 VisDrone tiles, head-only finds 1113 people (488 false boxes) and LoRA 1297 (566).

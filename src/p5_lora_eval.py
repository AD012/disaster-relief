"""Phase 5 post-training evaluation of the LoRA + head model, following the 2026-12-11 pre-registration
in docs/log.md. Same scoring code as the head-only evaluation: every metric is computed by the helpers
imported unchanged from src/p5_eval.py (det_metrics, paired_diff: COCO AP at the 0.05 floor, block
bootstrap with 2000 resamples, seed 0), which in turn use evaluate.py / analyze.py / conformal.py.

    python src/p5_lora_eval.py --stage run    # summarise runs/p5_lora (log.csv, run.json, export)
    python src/p5_lora_eval.py --stage val    # score val; paired vs head-only and zero-shot; GATE

Gate (pre-registered 2026-12-11, stated to 4 decimals):
  improvement:  LoRA val AP50 above head-only's stored val AP50 of 0.9017
                (results/metrics/p5_head_summary.json), same p5_detect / p5_eval pipeline;
  floor:        LoRA val AP50 >= 0.857 (zero-shot) to be evaluated further and reported as a fine-tuned
                model; below that the run is recorded in docs/log.md as failing the gate and not evaluated.
Later stages (calib, forget, test) are added only after the gate result has been confirmed.

Writes results/metrics/p5_lora_summary.json (one key per stage). Head-only outputs are only read.
"""
import argparse, csv, json
from pathlib import Path

import numpy as np

import p5_eval as P
from utils import under_root

SUMMARY = Path("results/metrics/p5_lora_summary.json")
HEAD_SUMMARY = Path("results/metrics/p5_head_summary.json")
LORA = {"val": "results/p5-lora-val-f001"}
GATE_HEAD_AP50 = 0.9017   # head-only stored val AP50 (4 decimals), pre-registered
GATE_FLOOR_AP50 = 0.857   # zero-shot, pre-registered floor


def read():
    return json.loads(SUMMARY.read_text()) if SUMMARY.exists() else {}


def write(s):
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(s, indent=1, default=float))


def stage_run(s):
    run = under_root("runs/p5_lora")
    rj = json.loads((run / "run.json").read_text())
    rows = list(csv.DictReader(open(run / "log.csv")))
    cfg = __import__("yaml").safe_load((run / "config.yaml").read_text())
    meta = json.loads((run / "export/best/meta.json").read_text())
    epochs = [{"epoch": int(r["epoch"]), "val_AP50": float(r["val_AP50"]), "val_AP50:95": float(r["val_AP50:95"]),
               "val_loss": round(float(r["val_loss"]), 4), "best": r["best"] == "True"} for r in rows]
    n = len(rows) - 1
    es = cfg["early_stopping"]
    s["run"] = {"dir": str(run), "commit": rj["git"]["commit"], "dirty": rj["git"]["dirty"], "branch": rj["git"]["branch"],
                "config_hash": rj["config_hash"], "export_meta_hash_matches": meta["config_hash"] == rj["config_hash"],
                "export_meta_epoch": meta["epoch"], "slurm_job": rj.get("slurm_job"), "started": rj["started"],
                "updated": rj["updated"], "device": rj["device"], "precision": rj["precision"], "versions": rj["versions"],
                "batch_size": cfg["train"]["batch_size"], "grad_accum": cfg["train"]["grad_accum"],
                "effective_batch": cfg["train"]["batch_size"] * cfg["train"]["grad_accum"],
                "lora": cfg["lora"], "lr": cfg["train"]["lr"], "lr_lora": cfg["train"]["lr_lora"],
                "epochs_run": n, "epochs_max": cfg["train"]["epochs"], "early_stopped": n < cfg["train"]["epochs"],
                "early_stopping": es, "status": rj["status"], "resumes": len(rj.get("resumes", [])),
                "best": rj["best"], "params_trained": rj["params"]["trainable"], "params_head": rj["params"]["head"],
                "epoch0_val_AP50": epochs[0]["val_AP50"],
                "seconds_per_epoch_median": float(np.median([float(r["seconds"]) for r in rows[1:]])),
                "selection_note": "best epoch chosen on val AP50 (internal eval, floor 0.05, CUDA bf16); "
                                  "a new best needs a gain > min_delta over the current best",
                "epochs": epochs}
    r = s["run"]
    print(f"commit {r['commit'][:7]} ({r['branch']}) dirty={r['dirty']} config_hash {r['config_hash'][:12]} "
          f"(export meta matches: {r['export_meta_hash_matches']}, export epoch {r['export_meta_epoch']})")
    print(f"job {r['slurm_job']}: {r['device']} {r['precision']}, batch {r['batch_size']} x accum {r['grad_accum']}, "
          f"{r['epochs_run']} epochs of {r['epochs_max']}, early stopped: {r['early_stopped']}, {r['resumes']} resumes")
    print(f"epoch 0 (untrained) val AP50 {r['epoch0_val_AP50']:.4f}; best epoch {r['best']['epoch']} "
          f"val AP50 {r['best']['val_AP50']}; median {r['seconds_per_epoch_median']:.0f} s/epoch")
    for e in epochs:
        print(f"  epoch {e['epoch']:2} val AP50 {e['val_AP50']:.4f} AP50:95 {e['val_AP50:95']:.4f}{'  best' if e['best'] else ''}")


def stage_val(s):
    head = json.loads(HEAD_SUMMARY.read_text())["val"]
    lo = P.load(LORA["val"], P.AP_FLOOR)
    ft, zs = P.load(P.FT["val"], P.AP_FLOOR), P.load(P.ZS["val"], P.AP_FLOOR)
    res = {"lora": P.det_metrics(lo, rng=np.random.default_rng(P.SEED)),
           "lora_floor001": P.det_metrics(P.load(LORA["val"]), with_ranges=False),
           "ft_recomputed": P.det_metrics(ft, with_ranges=False),
           "zs_recomputed": P.det_metrics(zs, with_ranges=False)}
    res["lora"].pop("_boot")
    pl, pf, pz = P.prep(lo), P.prep(ft), P.prep(zs)
    res["diff_paired_vs_head"] = P.paired_diff(pl, pf)
    res["diff_paired_vs_zs"] = P.paired_diff(pl, pz)
    a = res["lora"]["AP50"]
    res["checks"] = {"head_recomputed_matches_stored": abs(res["ft_recomputed"]["AP50"] - head["ft"]["AP50"]) < 1e-4,
                     "zs_recomputed_matches_stored": abs(res["zs_recomputed"]["AP50"] - head["zs"]["AP50"]) < 1e-4}
    res["gate"] = {"pre_registered": "docs/log.md, 2026-12-11",
                   "improvement_rule": f"LoRA val AP50 above head-only's stored {GATE_HEAD_AP50} (4 decimals)",
                   "floor_rule": f"LoRA val AP50 >= {GATE_FLOOR_AP50} (zero-shot) to be evaluated further",
                   "lora_AP50": a, "improvement": a > GATE_HEAD_AP50, "above_floor": a >= GATE_FLOOR_AP50,
                   "evaluate_further": a >= GATE_FLOOR_AP50,
                   "caveat": "val also chose the best epoch, so this val AP50 is optimistic (as for head-only)"}
    s["val"] = res
    f, z = res["ft_recomputed"], res["zs_recomputed"]
    print(f"{'':18} {'zero-shot':>9} {'head-only':>9} {'LoRA':>9}  LoRA range")
    for k in ("AP50", "AP50:95", "AP_small"):
        print(f"{k:18} {z[k]:9.4f} {f[k]:9.4f} {res['lora'][k]:9.4f}  {res['lora']['ranges'][k]}")
    for name, key in (("head-only", "diff_paired_vs_head"), ("zero-shot", "diff_paired_vs_zs")):
        for m in ("AP50", "AP50:95"):
            d = res[key][m]
            base = (f if name == "head-only" else z)[m]
            print(f"paired LoRA - {name:9} {m:8} {res['lora'][m] - base:+.4f}  {d['range']}  share > 0: {d['share_above_0']}")
    print(f"LoRA AP50 at floor 0.01: {res['lora_floor001']['AP50']:.4f}; checks: {res['checks']}")
    g = res["gate"]
    print(f"GATE: LoRA val AP50 {a:.4f} | improvement over head-only (> {GATE_HEAD_AP50}): {g['improvement']} | "
          f"floor (>= {GATE_FLOOR_AP50}): {g['above_floor']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["run", "val"])
    a = ap.parse_args()
    s = read()
    {"run": stage_run, "val": stage_val}[a.stage](s)
    write(s)


if __name__ == "__main__":
    main()

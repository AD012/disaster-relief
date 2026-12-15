"""Phase 5 post-training evaluation of the LoRA + head model, following the 2026-12-11 pre-registration
in docs/log.md. Same scoring code as the head-only evaluation: every metric is computed by the helpers
imported unchanged from src/p5_eval.py (det_metrics, paired_diff: COCO AP at the 0.05 floor, block
bootstrap with 2000 resamples, seed 0), which in turn use evaluate.py / analyze.py / conformal.py.

    python src/p5_lora_eval.py --stage run    # summarise runs/p5_lora (log.csv, run.json, export)
    python src/p5_lora_eval.py --stage val    # score val; paired vs head-only and zero-shot; GATE
    python src/p5_lora_eval.py --stage calib  # crc-frame recalibration on calib (no NMS / NMS 0.3), applied to val
    python src/p5_lora_eval.py --stage forget # HERIDAL / VisDrone 300-tile sets vs zero-shot and head-only
    python src/p5_lora_eval.py --stage test --confirm-test-once   # refuses unless run/val/calib/forget are done;
                                                                  # test scored once, never again

Gate (pre-registered 2026-12-11, stated to 4 decimals):
  improvement:  LoRA val AP50 above head-only's stored val AP50 of 0.9017
                (results/metrics/p5_head_summary.json), same p5_detect / p5_eval pipeline;
  floor:        LoRA val AP50 >= 0.857 (zero-shot) to be evaluated further and reported as a fine-tuned
                model; below that the run is recorded in docs/log.md as failing the gate and not evaluated.
Test: the main comparison is LoRA vs head-only (paired block bootstrap on the same test images); LoRA vs
zero-shot is second. Head-only and zero-shot test numbers are recomputed from their saved caches with the same
code and checked against results/metrics/p5_head_summary.json; their operating points (lambda per target)
are the stored head-only ones. People found / missed out of 619 are counted at each model's own lambda, both
'any kept box with IoU >= 0.3' (the crc-frame rule) and one-to-one IoU >= 0.3.

Writes results/metrics/p5_lora_summary.json (one key per stage). Head-only outputs are only read.
"""
import argparse, csv, json
from pathlib import Path

import numpy as np

import p5_eval as P
from evaluate import iou, match_image
from utils import git_info, under_root

SUMMARY = Path("results/metrics/p5_lora_summary.json")
HEAD_SUMMARY = Path("results/metrics/p5_head_summary.json")
LORA = {"val": "results/p5-lora-val-f001", "calib": "results/p5-lora-calib-f001", "test": "results/p5-lora-test-f001",
        "heridal": "results/p5-lora-heridal", "visdrone": "results/p5-lora-visdrone"}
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


def require_gate(s):
    if not s.get("val", {}).get("gate", {}).get("evaluate_further"):
        raise SystemExit("gate not passed or val not scored (run --stage val first)")


def stage_calib(s):
    require_gate(s)
    head = json.loads(HEAD_SUMMARY.read_text())["calibration"]
    lo = P.calibrate_all(P.load(LORA["calib"]), P.load(LORA["val"]), np.random.default_rng(P.SEED))
    s["calibration"] = {"method": "crc-frame", "found": "IoU >= 0.3, any kept box", "box_coverage": 0.90,
                        "nms_tau": P.TAU, "targets": P.TARGETS, "lora": lo}
    for v in lo:
        print(f"== {v}")
        print(f"{'target':6} {'λ zs':>7} {'λ head':>7} {'λ LoRA':>7} {'m LoRA':>6} | val frame recall LoRA | val false boxes/tile LoRA")
        for t in lo[v]:
            b = lo[v][t]
            print(f"{t:6} {head['zs'][v][t]['lambda']:7.4f} {head['ft'][v][t]['lambda']:7.4f} {b['lambda']:7.4f} "
                  f"{b['box_margin']:6.3f} | {b['frame_recall']:.3f} {b['ranges']['frame_recall']} | "
                  f"{b['fp_per_tile']:.3f} {b['ranges']['fp_per_tile']}")


def stage_forget(s):
    require_gate(s)
    head = json.loads(HEAD_SUMMARY.read_text())["forgetting"]
    res = {}
    for name in ("heridal", "visdrone"):
        sp = P.load_plain(LORA[name])
        ids = [im["id"] for im in sp.images]
        st = P.coco_stats(P.coco_gt(sp), P.flat(sp), ids)
        res[name] = {"tiles": len(ids), "floor": sp.floor, "lora": {k: st[k] for k in ("AP50", "AP50:95", "AP_small")},
                     "lora_pr_at_0.3": P.Rules(sp).pr("iou50", ids),
                     "ft_stored": head[name]["ft"], "zs_stored": head[name]["zs"],
                     "same_tiles_as_head_only": head[name]["tiles"] == len(ids)}
        r, f, z = res[name]["lora"], head[name]["ft"], head[name]["zs"]
        print(f"{name}: AP50 zero-shot {z['AP50']:.4f} | head-only {f['AP50']:.4f} | LoRA {r['AP50']:.4f} "
              f"({r['AP50'] - z['AP50']:+.4f} vs zero-shot, {r['AP50'] - f['AP50']:+.4f} vs head-only); "
              f"AP50:95 {z['AP50:95']:.4f} | {f['AP50:95']:.4f} | {r['AP50:95']:.4f}")
    s["forgetting"] = res


def people_found(sp, lam):
    """People (ignore regions excluded) found at score >= lam: any kept box with IoU >= 0.3, and one-to-one IoU >= 0.3."""
    n = any_box = one = 0
    for im in sp.images:
        gts = sp.gts[im["id"]]
        ds = [d for d in sp.dets[im["id"]] if d["score"] >= lam]   # already score-sorted
        _, hit = match_image(ds, gts, "iou30")
        ov = iou(np.array([d["bbox"] for d in ds]), np.array([g["bbox"] for g in gts])) if ds and gts else None
        for j, g in enumerate(gts):
            if g["iscrowd"]:
                continue
            n += 1
            any_box += bool(ov is not None and (ov[:, j] >= 0.3).any())
            one += bool(hit[j])
    return {"people": n, "found_any_box": any_box, "missed_any_box": n - any_box,
            "found_one_to_one": one, "missed_one_to_one": n - one}


def stage_test(s, confirm):
    for k in ("run", "val", "calibration", "forgetting"):
        if k not in s:
            raise SystemExit(f"stage '{k}' missing: test is scored only after run/val/calib/forget")
    require_gate(s)
    if "test" in s or "test_used" in s:
        raise SystemExit("test already scored once (results/metrics/p5_lora_summary.json); not re-scoring")
    if not confirm:
        raise SystemExit("pass --confirm-test-once")
    if git_info()["dirty"]:
        raise SystemExit("uncommitted changes: commit before scoring test, so the record names the code")
    shas = {k: json.loads((Path(LORA[k]) / "run.json").read_text())["adapter_sha256"] for k in LORA}
    if len(set(shas.values())) != 1:
        raise SystemExit(f"runs used different adapters: {shas}")
    head = json.loads(HEAD_SUMMARY.read_text())
    cal = s["calibration"]["lora"]
    s["frozen"] = {"adapter": "runs/p5_lora/export/best", "adapter_epoch": s["run"]["best"]["epoch"],
                   "adapter_sha256": shas["test"], "prompt": "person.", "scale": 1.0, "precision": "fp32 (MPS)",
                   "threshold": P.THR, "method": "crc-frame",
                   "lambda": {v: {t: cal[v][t]["lambda"] for t in cal[v]} for v in cal},
                   "box_margin": {v: {t: cal[v][t]["box_margin"] for t in cal[v]} for v in cal}, "nms_tau": P.TAU,
                   "git": git_info()}
    s["test_used"] = {"times": 1, "git": git_info(), "note": "test scoring started; recorded before any test detection is read"}
    write(s)   # freeze and single-use mark recorded before test is touched

    rng = np.random.default_rng(P.SEED)
    lo01, lo = P.load(LORA["test"]), P.load(LORA["test"], P.AP_FLOOR)
    ft01, ft, zs = P.load(P.FT["test"]), P.load(P.FT["test"], P.AP_FLOOR), P.load(P.ZS["test"])
    res = {"lora": P.det_metrics(lo, rng=rng), "lora_floor001": P.det_metrics(lo01, with_ranges=False),
           "ft_recomputed": P.det_metrics(ft, with_ranges=False), "zs_recomputed": P.det_metrics(zs, with_ranges=False)}
    res["lora"].pop("_boot")
    pl = P.prep(lo)
    res["diff_paired_vs_head"] = P.paired_diff(pl, P.prep(ft))   # main comparison
    res["diff_paired_vs_zs"] = P.paired_diff(pl, P.prep(zs))
    res["checks"] = {"head_AP50_matches_stored": abs(res["ft_recomputed"]["AP50"] - head["test"]["ft"]["AP50"]) < 1e-4,
                     "zs_AP50_matches_stored": abs(res["zs_recomputed"]["AP50"] - head["test"]["zs"]["AP50"]) < 1e-4}
    res["operating"] = P.calibrate_all(P.load(LORA["calib"]), lo01, rng)
    for v in cal:
        for t in cal[v]:
            assert res["operating"][v][t]["lambda"] == cal[v][t]["lambda"], "lambda changed since freeze"
    hop = head["test"]["operating"]
    res["people"] = {}
    for v, tau in (("no_nms", None), (f"nms{P.TAU:g}", P.TAU)):
        sps = {"lora": lo01, "ft": ft01, "zs": zs}
        if tau:
            sps = {k: P.with_nms(x, tau) for k, x in sps.items()}
        lams = {"lora": res["operating"][v], "ft": hop["ft"][v], "zs": hop["zs"][v]}
        res["people"][v] = {t: {k: {"lambda": lams[k][t]["lambda"], **people_found(sps[k], lams[k][t]["lambda"])}
                                for k in sps} for t in ("0.90", "0.95")}
    res["error_breakdown"] = {r: P.error_breakdown(lo01, rule=r) for r in ("iou50", "iou30")}
    s["test"] = res
    s["test_used"]["note"] = "scored once with every setting frozen (see 'frozen'); never re-scored"
    write(s)
    print_test(s, head)


def print_test(s, head):
    t, h = s["test"], head["test"]
    f, z, lo = t["ft_recomputed"], t["zs_recomputed"], t["lora"]
    print(f"TEST (539 tiles, 619 people)   zero-shot  head-only  LoRA   LoRA range")
    for k in ("AP50", "AP50:95", "AP_small"):
        print(f"{k:28} {z[k]:9.4f} {f[k]:10.4f} {lo[k]:6.4f}  {lo['ranges'][k]}")
    for name, key in (("head-only (main)", "diff_paired_vs_head"), ("zero-shot", "diff_paired_vs_zs")):
        for m in ("AP50", "AP50:95", "iou30.recall", "iou30.precision"):
            d = t[key][m]
            print(f"paired LoRA - {name:16} {m:16} {d['range']}  share > 0: {d['share_above_0']}")
    print("checks:", t["checks"])
    for v in t["operating"]:
        for tg in ("0.90", "0.95"):
            a, b, c = h["operating"]["zs"][v][tg], h["operating"]["ft"][v][tg], t["operating"][v][tg]
            print(f"{v:6} target {tg}: λ {a['lambda']:.4f} / {b['lambda']:.4f} / {c['lambda']:.4f} | frame recall "
                  f"{a['frame_recall']:.3f} / {b['frame_recall']:.3f} / {c['frame_recall']:.3f} {c['ranges']['frame_recall']} | "
                  f"false boxes/tile {a['fp_per_tile']:.3f} / {b['fp_per_tile']:.3f} / {c['fp_per_tile']:.3f} {c['ranges']['fp_per_tile']}")
            pp = t["people"][v][tg]
            print("        found any-box / one-to-one (of 619): " + "; ".join(
                f"{k} {pp[k]['found_any_box']}/{pp[k]['found_one_to_one']}" for k in ("zs", "ft", "lora")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["run", "val", "calib", "forget", "test"])
    ap.add_argument("--confirm-test-once", action="store_true")
    a = ap.parse_args()
    s = read()
    if "test_used" in s and a.stage != "test":
        raise SystemExit("test already scored; earlier stages are frozen and not re-run")
    if a.stage == "test":
        stage_test(s, a.confirm_test_once)
        return
    {"run": stage_run, "val": stage_val, "calib": stage_calib, "forget": stage_forget}[a.stage](s)
    write(s)


if __name__ == "__main__":
    main()

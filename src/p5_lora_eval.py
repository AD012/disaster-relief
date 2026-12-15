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
    python src/p5_lora_eval.py --stage forget_ci   # grouped paired bootstrap of the forgetting differences
                                                   # (existing caches; allowed after test, never reads test)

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

import re
from collections import defaultdict

import p5_eval as P
from analyze import FastAP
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


def forget_groups(name, sp):
    """Resampling units from the source file names. VisDrone: sequence (first field of the source image name).
    HERIDAL: location code (e.g. VRD in train_VRD_0012_JPG...), the shoot site, so similar terrain stays together.
    Both: also by source image (tiles of one photo), for comparison."""
    out = {"source_image": defaultdict(list)}
    main = "sequence" if name == "visdrone" else "location"
    out[main] = defaultdict(list)
    for im in sp.images:
        stem = Path(im["source_image"]).stem
        out["source_image"][stem].append(im["id"])
        key = stem.split("_")[0] if name == "visdrone" else re.match(r"(?:train|test|val)_([A-Z]+)_", stem).group(1)
        out[main][key].append(im["id"])
    return main, out


def stage_forget_ci(s):
    """Paired bootstrap of LoRA - zero-shot and LoRA - head-only AP on HERIDAL / VisDrone, resampling whole groups
    (same draws for all models; 2000 resamples, seed 0; AP by analyze.FastAP as in p5_eval's block bootstrap).
    Supersedes the tile-level intervals in docs/log.md (tiles of one sequence/site are correlated)."""
    if "forgetting" not in s:
        raise SystemExit("run --stage forget first")
    res = {}
    for name in ("heridal", "visdrone"):
        sps = {"lora": P.load_plain(LORA[name]), "ft": P.load_plain(P.FT[name]), "zs": P.load_plain(P.ZS[name])}
        ids = [im["id"] for im in sps["lora"].images]
        assert all([im["id"] for im in x.images] == ids for x in sps.values()), "different tiles"
        fast = {k: FastAP(P.coco_gt(x), P.flat(x), ids) for k, x in sps.items()}
        point = {k: f.ap(ids) for k, f in fast.items()}   # (AP50:95, AP50)
        main, groups = forget_groups(name, sps["lora"])
        res[name] = {"main_grouping": main, "point": {k: {"AP50": round(v[1], 4), "AP50:95": round(v[0], 4)} for k, v in point.items()}}
        for g, members in groups.items():
            keys = sorted(members)
            rng = np.random.default_rng(P.SEED)
            draws = defaultdict(list)
            for _ in range(P.N_BOOT):
                drawn = [i for k in rng.choice(keys, size=len(keys)) for i in members[k]]
                a = {k: f.ap(drawn) for k, f in fast.items()}
                for o in ("zs", "ft"):
                    draws[f"AP50 LoRA-{o}"].append(a["lora"][1] - a[o][1])
                    draws[f"AP50:95 LoRA-{o}"].append(a["lora"][0] - a[o][0])
            res[name][g] = {"groups": len(keys), "diff": {}}
            for k, v in draws.items():
                m, o = k.split(" LoRA-")
                i = 1 if m == "AP50" else 0
                res[name][g]["diff"][k] = {"point": round(point["lora"][i] - point[o][i], 4), "range": P.pct(v),
                                           "share_above_0": round(float(np.mean(np.array(v) > 0)), 4)}
            for k, d in res[name][g]["diff"].items():
                print(f"{name:8} by {g:12} ({len(keys):3} groups) {k:18} {d['point']:+.4f} {d['range']}  share > 0: {d['share_above_0']}")
    s["forgetting_ci"] = {"method": "paired bootstrap of whole groups, 2000 resamples, seed 0, same draws for all models",
                          "groupings": {"heridal": "location code from the file name (main); source image",
                                        "visdrone": "sequence = first field of the file name (main); source image"},
                          "supersedes": "tile-level intervals in docs/log.md (2026-12-15)", "git": git_info(), **res}


def f3(v, r=None):
    return P.f3(v, r)


def doc_lines(lo, head):
    """Markdown for docs/results-phase5.md: LoRA column values for Table 10 and the LoRA sections (called by p5_eval.write_doc)."""
    t, v, hop, fg = lo["test"], lo["val"], head["test"]["operating"], lo["forgetting"]
    col = {"SARD val AP50": f3(v["lora"]["AP50"], v["lora"]["ranges"]["AP50"]),
           "SARD val AP50:95": f3(v["lora"]["AP50:95"], v["lora"]["ranges"]["AP50:95"]),
           "SARD val AP small": f3(v["lora"]["AP_small"]),
           "SARD test AP50": f3(t["lora"]["AP50"], t["lora"]["ranges"]["AP50"]),
           "SARD test AP50:95": f3(t["lora"]["AP50:95"], t["lora"]["ranges"]["AP50:95"]),
           "SARD test AP small": f3(t["lora"]["AP_small"])}
    for c in ("iou30", "centre", "iou50"):
        r = t["lora"]["rules"][c]
        col[f"SARD test P / R at 0.3 ({P.RULES[c]})"] = f"{r['precision']:.3f} / {r['recall']:.3f}"
    for var, lab in (("no_nms", "no NMS"), (f"nms{P.TAU:g}", f"NMS {P.TAU:g}")):
        x = t["operating"][var]["0.90"]
        col[f"crc-frame λ at 0.90 target ({lab})"] = f3(x["lambda"])
        col[f"Test frame recall at 0.90 target ({lab})"] = f3(x["frame_recall"], x["ranges"]["frame_recall"])
        col[f"Test false boxes/tile at 0.90 target ({lab})"] = f3(x["fp_per_tile"], x["ranges"]["fp_per_tile"])
        col[f"Test frame recall, block 481-520 ({lab})"] = f3(x["per_block"]["481-520"]["frame_recall"])
    for name, lab in (("heridal", "HERIDAL"), ("visdrone", "VisDrone")):
        r = fg[name]["lora"]
        col[f"{lab} 300 tiles AP50 / AP50:95"] = f"{r['AP50']:.3f} / {r['AP50:95']:.3f}"

    L, F, Z = t["lora"], t["ft_recomputed"], t["zs_recomputed"]
    run = lo["run"]

    def d(key, m, a, b):
        x = t[key][m]
        return f"{a - b:+.4f} [{x['range'][0]:+.4f}, {x['range'][1]:+.4f}] | {x['share_above_0']:.2f}"

    out = ["", "## LoRA + head (run after the head-only test results were known)", "",
           f"Pre-registered in `docs/log.md` (2026-12-11) before training; generated by `src/p5_lora_eval.py` "
           f"(`results/metrics/p5_lora_summary.json`). Model: `runs/p5_lora/export/best` (LoRA r {run['lora']['r']}, alpha "
           f"{run['lora']['alpha']}, on 72 decoder modules, plus the same head), epoch {run['best']['epoch']} of {run['epochs_run']} "
           f"(early stopping), training commit `{run['commit'][:7]}`, {run['params_trained']:,} trainable parameters "
           f"(head-only: {run['params_head']:,}). Same harness, scorers, floors and bootstrap as head-only; λ and box margin "
           "recalibrated on calib; test cached once and scored once. Val also chose the epoch, so val numbers are optimistic.", "",
           "**Summary.** On SARD test, LoRA + head ≈ head-only: the AP difference is small and its interval spans 0. "
           "Both clearly beat zero-shot. LoRA + head forgets less than head-only on VisDrone, but is still below zero-shot there. "
           f"The val gate (LoRA {v['lora']['AP50']:.4f} > head-only 0.9017) passed; the val gain did not carry over clearly to test.", "",
           "### Test: LoRA + head vs head-only (main comparison) and vs zero-shot", "",
           "Paired block bootstrap (same 40-frame-block draws for both models, 2000 resamples). Δ = LoRA minus the other model.", "",
           "| Comparison | Measure | Other model | LoRA + head | Δ [range] | Share of draws > 0 |", "|---|---|---|---|---|---|"]
    for key, other, lab in (("diff_paired_vs_head", F, "**vs head-only (main)**"), ("diff_paired_vs_zs", Z, "vs zero-shot")):
        for m, a, b in (("AP50", L["AP50"], other["AP50"]), ("AP50:95", L["AP50:95"], other["AP50:95"]),
                        ("iou30.recall", L["rules"]["iou30"]["recall"], other["rules"]["iou30"]["recall"]),
                        ("iou30.precision", L["rules"]["iou30"]["precision"], other["rules"]["iou30"]["precision"])):
            name = {"iou30.recall": "Recall at 0.3 (IoU ≥ 0.3)", "iou30.precision": "Precision at 0.3 (IoU ≥ 0.3)"}.get(m, m)
            out.append(f"| {lab} | {name} | {b:.4f} | {a:.4f} | {d(key, m, a, b)} |")
    out += ["", "### Operating points on test (each model at its own calib-calibrated λ)", "",
            "People found out of 619: *any* = some kept box with IoU ≥ 0.3 (the crc-frame rule); *1:1* = one-to-one IoU ≥ 0.3.", "",
            "| NMS | Target | Model | λ | Box margin | Frame recall [range] | False boxes/tile [range] | Found (any / 1:1) |",
            "|---|---|---|---|---|---|---|---|"]
    for var, lab in (("no_nms", "none"), (f"nms{P.TAU:g}", f"{P.TAU:g}")):
        for tg in ("0.90", "0.95"):
            for k, name in (("zs", "zero-shot"), ("ft", "head-only"), ("lora", "LoRA + head")):
                x = (t["operating"] if k == "lora" else hop[k])[var][tg]
                pp = t["people"][var][tg][k]
                out.append(f"| {lab} | {tg} | {name} | {x['lambda']:.4f} | {x['box_margin']:.3f} | "
                           f"{f3(x['frame_recall'], x['ranges']['frame_recall'])} | {f3(x['fp_per_tile'], x['ranges']['fp_per_tile'])} | "
                           f"{pp['found_any_box']} / {pp['found_one_to_one']} |")
    e = t["error_breakdown"]
    out += ["", "LoRA + head errors by cause at threshold 0.3, test (as the head-only table above):", "",
            "| Matching | People found | False: loose | False: duplicate | False: background | False total | Missed: loose box overlaps | Missed: no box near | Missed total |",
            "|---|---|---|---|---|---|---|---|---|"]
    for r in ("iou50", "iou30"):
        x = e[r]
        out.append(f"| {P.RULES[r]} | {x['tp']} | {x['fp_loose']} | {x['fp_duplicate']} | {x['fp_background']} | {x['fp_total']} | "
                   f"{x['fn_loose_box_overlaps']} | {x['fn_no_box_near']} | {x['fn_total']} |")
    ci = lo.get("forgetting_ci")
    out += ["", "### Forgetting check, three models (300-tile sets, floor 0.05)", ""]
    if ci:
        out += [f"Δ = LoRA minus the other model; ranges from a paired bootstrap of whole groups ({ci['groupings']['heridal']} for "
                f"HERIDAL; {ci['groupings']['visdrone']} for VisDrone), same draws for all models, 2000 resamples.", ""]
    out += ["| Set | AP50 zero-shot | AP50 head-only | AP50 LoRA + head | Resampled by | Δ vs zero-shot [range] | Δ vs head-only [range] |",
            "|---|---|---|---|---|---|---|"]
    for name, lab in (("heridal", "HERIDAL"), ("visdrone", "VisDrone")):
        r = fg[name]
        aps = f"{r['zs_stored']['AP50']:.3f} | {r['ft_stored']['AP50']:.3f} | {r['lora']['AP50']:.3f}"
        if not ci:
            out.append(f"| {lab} | {aps} | n/a | {r['lora']['AP50'] - r['zs_stored']['AP50']:+.3f} | "
                       f"{r['lora']['AP50'] - r['ft_stored']['AP50']:+.3f} |")
            continue
        main = ci[name]["main_grouping"]
        for gname in (main, "source_image"):
            g = ci[name][gname]
            cell = lambda x: f"{x['point']:+.3f} [{x['range'][0]:+.3f}, {x['range'][1]:+.3f}]"
            label = f"{gname.replace('_', ' ')} ({g['groups']})"
            out.append(f"| {lab} | {aps} | {label} | {cell(g['diff']['AP50 LoRA-zs'])} | {cell(g['diff']['AP50 LoRA-ft'])} |")
    if ci:
        out += ["", "HERIDAL has only 14 location codes of very uneven size, so its location-level ranges are coarse; the "
                "source-image ranges (119 photos) are shown beside them. VisDrone's 53 sequences are the main unit there. "
                "These supersede the tile-level ranges first written in `docs/log.md`."]
    return col, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["run", "val", "calib", "forget", "test", "forget_ci"])
    ap.add_argument("--confirm-test-once", action="store_true")
    a = ap.parse_args()
    s = read()
    if a.stage == "forget_ci":   # reads only HERIDAL / VisDrone caches, so it is allowed after test
        stage_forget_ci(s)
        write(s)
        return
    if "test_used" in s and a.stage != "test":
        raise SystemExit("test already scored; earlier stages are frozen and not re-run")
    if a.stage == "test":
        stage_test(s, a.confirm_test_once)
        return
    {"run": stage_run, "val": stage_val, "calib": stage_calib, "forget": stage_forget}[a.stage](s)
    write(s)


if __name__ == "__main__":
    main()

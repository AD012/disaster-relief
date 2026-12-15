"""Phase 5 post-training evaluation of the head-only model (plan section F), with the frozen harness.

    python src/p5_eval.py --stage run      # 1: summarise runs/p5_head (log.csv, run.json)
    python src/p5_eval.py --stage val      # 2: score val, three match rules, block-bootstrap ranges, GATE
    python src/p5_eval.py --stage calib    # 3: crc-frame recalibration on calib (no NMS / NMS 0.3), applied to val
    python src/p5_eval.py --stage forget   # 4: HERIDAL / VisDrone 300-tile sets vs zero-shot
    python src/p5_eval.py --stage test --confirm-test-once   # 5-6: refuses unless 1-4 are done; test scored once

Every number for both models comes from the same code: scorers are imported unchanged from
evaluate.py (coco_stats, match_at, match_image, match_ap), analyze.py (FastAP, block bootstrap of AP)
and conformal.py / conformal_nms.py (person_found_scores, calibrate_crc, calibrate_box_margin,
block_stats, pooled, bootstrap, nms). Zero-shot numbers are recomputed from the Phase 2/3 caches and
checked against the published values. AP is reported at the 0.05 floor (as every zero-shot AP was);
caches at the 0.01 floor are filtered to >= 0.05 for that, and the 0.01-floor AP is kept beside it.

Writes results/metrics/p5_head_summary.json (one key per stage) and docs/results-phase5.md.
"""
import argparse, copy, csv, json
from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze import FastAP
from conformal import (BLOCK, CRITERIA, Split, block_stats, bootstrap, calibrate_box_margin, calibrate_crc,
                       matched_margins, per_block, person_found_scores, pooled)
from conformal_nms import nms
from evaluate import coco_stats, iou, match_image
from utils import git_info, under_root

SUMMARY = Path("results/metrics/p5_head_summary.json")
LORA_SUMMARY = Path("results/metrics/p5_lora_summary.json")   # read only by write_doc (LoRA column and sections)
DOC = Path("docs/results-phase5.md")
FT = {"val": "results/p5-head-val-f001", "calib": "results/p5-head-calib-f001", "test": "results/p5-head-test-f001",
      "heridal": "results/p5-head-heridal", "visdrone": "results/p5-head-visdrone"}
ZS = {"val": "results/baseline-val-full-f001", "calib": "results/baseline-calib-f001", "test": "results/baseline-test",
      "heridal": "results/zeroshot-heridal-tiles300", "visdrone": "results/zeroshot-visdrone-tiles300"}
# Published zero-shot values (README Phase 2 table, docs/results-phase3*.md); recomputed here as a check.
ZS_PUBLISHED = {"val_AP50": 0.8567, "test_AP50": 0.753, "heridal_AP50": 0.8716, "heridal_AP50:95": 0.5196,
                "visdrone_AP50": 0.5418, "visdrone_AP50:95": 0.2366, "val_lambda_0.90": 0.250,
                "test_frame_recall_0.90": 0.861, "test_frame_recall_0.90_nms": 0.856}
GATE_ZS_AP50 = 0.857
TARGETS = [0.70, 0.80, 0.90, 0.95]
TAU = 0.3          # NMS overlap threshold chosen in Phase 3 (docs/results-phase3-nms.md)
THR = 0.3          # frozen operating threshold for P/R and the error breakdown
AP_FLOOR = 0.05    # floor of every published zero-shot AP
RULES = {"iou30": "IoU ≥ 0.3", "centre": "centre in box", "iou50": "IoU ≥ 0.5"}
N_BOOT, SEED = 2000, 0


# ---------- helpers ----------

def load(run, floor=None):
    """conformal.Split, optionally with detections below `floor` dropped (exactly what a run at that floor caches)."""
    sp = Split(run)
    if floor is not None and floor > sp.floor + 1e-12:
        sp = copy.copy(sp)
        sp.dets = defaultdict(list, {k: [d for d in v if d["score"] >= floor] for k, v in sp.dets.items()})
        sp.floor = floor
    return sp


def load_plain(run):
    """Same fields as conformal.Split (images, gts, dets sorted by score) for sets without SARD frame numbers."""
    from types import SimpleNamespace
    from utils import load_config
    run = Path(run)
    cfg = load_config(run / "config.yaml")
    coco = json.loads((Path(cfg["manifests"]) / f"{cfg['split']}.json").read_text())
    ids = set(json.loads((run / "run.json").read_text())["image_ids"])
    sp = SimpleNamespace(run=run, name=cfg["split"], floor=cfg["cache_threshold"],
                         images=[im for im in coco["images"] if im["id"] in ids], gts=defaultdict(list), dets=defaultdict(list))
    for a in coco["annotations"]:
        if a["image_id"] in ids:
            sp.gts[a["image_id"]].append(a)
    for d in json.loads((run / "cache" / "person_s1.json").read_text()):
        sp.dets[d["image_id"]].append(d)
    for ds in sp.dets.values():
        ds.sort(key=lambda d: -d["score"])
    return sp


def flat(sp):
    return [d for ds in sp.dets.values() for d in ds]


def coco_gt(sp):
    import contextlib, io
    from pycocotools.coco import COCO
    from utils import load_config
    cfg = load_config(sp.run / "config.yaml")
    with contextlib.redirect_stdout(io.StringIO()):
        return COCO(str(Path(cfg["manifests"]) / f"{cfg['split']}.json"))


def blocks_of(sp):
    out = defaultdict(list)
    for im in sp.images:
        out[sp.block[im["id"]]].append(im["id"])
    return out


class Rules:
    """Per-image matches under each rule, so AP and P/R at THR can be re-aggregated for any multiset of images.
    AP mirrors evaluate.match_ap (101-point, 100 dets/image); P/R mirrors evaluate.match_at."""

    def __init__(self, sp):
        self.per = {}
        for c in RULES:
            rows = {}
            for im in sp.images:
                gts = sp.gts[im["id"]]
                ds = sp.dets[im["id"]][:100]
                labels, _ = match_image(ds, gts, c)
                keep = [(d["score"], lab == "tp") for d, lab in zip(ds, labels) if lab != "ignored"]
                at = [d for d in sp.dets[im["id"]] if d["score"] >= THR]
                lab_t, _ = match_image(at, gts, c)
                rows[im["id"]] = {"scores": [k[0] for k in keep], "hits": [k[1] for k in keep],
                                  "n_gt": sum(not g["iscrowd"] for g in gts),
                                  "tp": lab_t.count("tp"), "fp": lab_t.count("fp")}
            self.per[c] = rows

    def ap(self, c, ids):
        rows = [self.per[c][i] for i in ids]
        n_gt = sum(r["n_gt"] for r in rows)
        scores = np.array([s for r in rows for s in r["scores"]])
        hits = np.array([h for r in rows for h in r["hits"]], bool)
        if not n_gt or not len(scores):
            return 0.0
        order = np.argsort(-scores, kind="mergesort")
        tp, fp = np.cumsum(hits[order]), np.cumsum(~hits[order])
        rc, pr = tp / n_gt, tp / np.maximum(tp + fp, np.spacing(1))
        pr = np.maximum.accumulate(pr[::-1])[::-1]
        idx = np.searchsorted(rc, np.linspace(0, 1, 101), side="left")
        return float(np.mean([pr[i] if i < len(pr) else 0.0 for i in idx]))

    def pr(self, c, ids):
        rows = [self.per[c][i] for i in ids]
        tp, fp, n = (sum(r[k] for r in rows) for k in ("tp", "fp", "n_gt"))
        return {"precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / n if n else 0.0, "tp": tp, "fp": fp, "fn": n - tp}


def det_metrics(sp, with_ranges=True, rng=None):
    """COCO AP (IoU 0.5 / 0.5:0.95 / small), and per-rule AP + P/R at THR; ranges from a whole-block bootstrap."""
    gt, ids = coco_gt(sp), [im["id"] for im in sp.images]
    dets = flat(sp)
    out = {"tiles": len(ids), "floor": sp.floor, **{k: coco_stats(gt, dets, ids)[k] for k in ("AP50", "AP50:95", "AP_small")},
           "rules": {}}
    rules = Rules(sp)
    for c in RULES:
        out["rules"][c] = {"AP": round(rules.ap(c, ids), 4), **{k: (round(v, 4) if isinstance(v, float) else v)
                                                                 for k, v in rules.pr(c, ids).items()}}
    if with_ranges:
        out["ranges"], out["_boot"] = boot_ranges(sp, gt, dets, rules, rng)
    return out


def boot_draws(sp, gt, dets, rules, rng):
    fast, blocks = FastAP(gt, dets, [im["id"] for im in sp.images]), blocks_of(sp)
    keys, draws = sorted(blocks), defaultdict(list)
    for _ in range(N_BOOT):
        ids = [i for b in rng.choice(keys, size=len(keys)) for i in blocks[b]]
        ap_all, ap50 = fast.ap(ids, "all")
        draws["AP50"].append(ap50)
        draws["AP50:95"].append(ap_all)
        s = fast.ap(ids, "small")
        if s:
            draws["AP_small"].append(s[0])
        for c in RULES:
            draws[f"{c}.AP"].append(rules.ap(c, ids))
            p = rules.pr(c, ids)
            draws[f"{c}.precision"].append(p["precision"])
            draws[f"{c}.recall"].append(p["recall"])
    return draws


def pct(v):
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def boot_ranges(sp, gt, dets, rules, rng):
    d = boot_draws(sp, gt, dets, rules, rng)
    return {k: pct(v) for k, v in d.items()}, d


def paired_diff(ft, zs, rng_seed=SEED):
    """Paired block bootstrap of (fine-tuned - zero-shot) on the same images: same block draws for both."""
    out = {}
    blocks = blocks_of(ft["sp"])
    keys = sorted(blocks)
    rng = np.random.default_rng(rng_seed)
    draws = defaultdict(list)
    fa, fz = ft["fast"], zs["fast"]
    for _ in range(N_BOOT):
        ids = [i for b in rng.choice(keys, size=len(keys)) for i in blocks[b]]
        draws["AP50"].append(fa.ap(ids)[1] - fz.ap(ids)[1])
        draws["AP50:95"].append(fa.ap(ids)[0] - fz.ap(ids)[0])
        for c in RULES:
            draws[f"{c}.AP"].append(ft["rules"].ap(c, ids) - zs["rules"].ap(c, ids))
            draws[f"{c}.recall"].append(ft["rules"].pr(c, ids)["recall"] - zs["rules"].pr(c, ids)["recall"])
            draws[f"{c}.precision"].append(ft["rules"].pr(c, ids)["precision"] - zs["rules"].pr(c, ids)["precision"])
    return {k: {"range": pct(v), "share_above_0": round(float(np.mean(np.array(v) > 0)), 4)} for k, v in draws.items()}


def prep(sp):
    gt, ids = coco_gt(sp), [im["id"] for im in sp.images]
    return {"sp": sp, "fast": FastAP(gt, flat(sp), ids), "rules": Rules(sp)}


def strip(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


def read_summary():
    return json.loads(SUMMARY.read_text()) if SUMMARY.exists() else {}


def write_summary(s):
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(s, indent=1, default=float))


def with_nms(sp, tau):
    out = copy.copy(sp)
    out.dets = defaultdict(list, {k: nms(v, tau) for k, v in sp.dets.items()})
    return out


def crc_point(calib, split, target, rng, n_boot=N_BOOT):
    """crc-frame lambda + box margin on calib; frame/pooled recall, precision, false boxes, box coverage on `split`."""
    cs = person_found_scores(calib, "iou30")
    lam = calibrate_crc(cs[0], cs[1], round(1 - target, 4))
    if lam is None:
        return {"lambda": None, "note": "unreachable at the calib floor"}
    margins = [m for _, m in matched_margins(calib, lam)]
    margin = calibrate_box_margin(margins)
    out = {"lambda": round(lam, 4), "box_margin": round(margin, 4), "box_calib_pairs": len(margins)}
    if split is None:
        return out
    if lam < split.floor - 1e-9:
        out["skipped"] = f"lambda below {split.name} floor {split.floor}"
        return out
    scores = {c: person_found_scores(split, c) for c in CRITERIA}
    st = block_stats(split, scores, lam, margin)
    p = pooled(st, CRITERIA)
    out.update(frame_recall=round(p["iou30"]["frame_recall"], 4), recall=round(p["iou30"]["recall"], 4),
               precision=round(p["iou30"]["precision"], 4), fp_per_tile=round(p["iou30"]["fp_per_tile"], 4),
               frame_recall_centre=round(p["centre"]["frame_recall"], 4), frame_recall_iou50=round(p["iou50"]["frame_recall"], 4),
               box_coverage=round(p["box"]["coverage"], 4), box_area_ratio=round(p["box"]["area_ratio"], 3),
               per_block=per_block(st), counts=p["counts"])
    if n_boot:
        r = bootstrap(st, ["iou30"], n_boot, rng)
        out["ranges"] = {k: r[f"iou30.{k}"] for k in ("frame_recall", "precision", "fp_per_tile")}
        out["ranges"]["box_coverage"] = r["box.coverage"]
    return out


def calibrate_all(calib, split, rng, n_boot=N_BOOT):
    res = {}
    for variant, tau in (("no_nms", None), (f"nms{TAU:g}", TAU)):
        c = calib if tau is None else with_nms(calib, tau)
        s = None if split is None else (split if tau is None else with_nms(split, tau))
        res[variant] = {f"{t:.2f}": crc_point(c, s, t, rng, n_boot) for t in TARGETS}
    return res


def error_breakdown(sp, thr=THR, rule="iou50"):
    """Phase 2 breakdown (README 'box-style mismatch'): one-to-one matching under `rule` at score >= thr.
    False box -> duplicate (best IoU with a person >= the rule's IoU), loose (0.1 to that IoU), background (< 0.1).
    Missed person -> 'loose box overlaps' if some false box has IoU >= 0.1 with them, else 'no box near'."""
    t_hi = {"iou50": 0.5, "iou30": 0.3}[rule]
    out = defaultdict(int)
    for im in sp.images:
        gts = sp.gts[im["id"]]
        ds = [d for d in sp.dets[im["id"]] if d["score"] >= thr]
        labels, hit = match_image(ds, gts, rule)
        real = [j for j, g in enumerate(gts) if not g["iscrowd"]]
        people = np.array([gts[j]["bbox"] for j in real]) if real else np.zeros((0, 4))
        fps = [d for d, lab in zip(ds, labels) if lab == "fp"]
        for d in fps:
            best = float(iou(np.array([d["bbox"]]), people).max()) if len(people) else 0.0
            out["fp_duplicate" if best >= t_hi else "fp_loose" if best >= 0.1 else "fp_background"] += 1
        for j in real:
            if hit[j]:
                out["tp"] += 1
                continue
            near = fps and iou(np.array([x["bbox"] for x in fps]), np.array([gts[j]["bbox"]])).max() >= 0.1
            out["fn_loose_box_overlaps" if near else "fn_no_box_near"] += 1
    out["fp_total"] = out["fp_duplicate"] + out["fp_loose"] + out["fp_background"]
    out["fn_total"] = out["fn_loose_box_overlaps"] + out["fn_no_box_near"]
    out["tiles"] = len(sp.images)
    return dict(out)


# ---------- stages ----------

def stage_run(s):
    run = under_root("runs/p5_head")
    rj = json.loads((run / "run.json").read_text())
    rows = list(csv.DictReader(open(run / "log.csv")))
    cfg = __import__("yaml").safe_load((run / "config.yaml").read_text())
    meta = json.loads((run / "export/best/meta.json").read_text())
    from transformers import GroundingDinoForObjectDetection
    from detector import load_adapter
    net = GroundingDinoForObjectDetection.from_pretrained("IDEA-Research/grounding-dino-tiny")
    _, info = load_adapter(net, run / "export/best/head.pt")
    epochs = [{"epoch": int(r["epoch"]), "val_AP50": float(r["val_AP50"]), "val_AP50:95": float(r["val_AP50:95"]),
               "val_loss": round(float(r["val_loss"]), 4), "best": r["best"] == "True"} for r in rows]
    s["run"] = {"dir": str(run), "commit": rj["git"]["commit"], "dirty": rj["git"]["dirty"], "branch": rj["git"]["branch"],
                "config_hash": rj["config_hash"], "export_meta_hash_matches": meta["config_hash"] == rj["config_hash"],
                "slurm_job": rj.get("slurm_job"), "device": rj["device"], "precision": rj["precision"], "versions": rj["versions"],
                "batch_size": cfg["train"]["batch_size"], "grad_accum": cfg["train"]["grad_accum"],
                "effective_batch": cfg["train"]["batch_size"] * cfg["train"]["grad_accum"],
                "epochs_run": len(rows) - 1, "epochs_max": cfg["train"]["epochs"],
                "early_stopped": len(rows) - 1 < cfg["train"]["epochs"], "early_stopping": cfg["early_stopping"],
                "status": rj["status"], "resumes": len(rj.get("resumes", [])),
                "best": rj["best"], "params_trained": rj["params"]["trainable"],
                "seconds_per_epoch_median": float(np.median([float(r["seconds"]) for r in rows[1:]])),
                "selection_note": "best epoch chosen on val AP50 (internal eval, floor 0.05, CUDA bf16)",
                "adapter_load": info, "epochs": epochs}
    r = s["run"]
    print(f"commit {r['commit'][:7]} dirty={r['dirty']} config_hash {r['config_hash'][:12]} (export meta matches: {r['export_meta_hash_matches']})")
    print(f"{r['device']} {r['precision']}, batch {r['batch_size']} x accum {r['grad_accum']} = {r['effective_batch']}, "
          f"{r['epochs_run']} epochs, {r['resumes']} resumes, best epoch {r['best']['epoch']} val AP50 {r['best']['val_AP50']}")
    print("adapter load:", info)
    for e in epochs:
        print(f"  epoch {e['epoch']:2} val AP50 {e['val_AP50']:.4f} AP50:95 {e['val_AP50:95']:.4f}{'  best' if e['best'] else ''}")


def stage_val(s):
    rng = np.random.default_rng(SEED)
    ft01, ft, zs = load(FT["val"]), load(FT["val"], AP_FLOOR), load(ZS["val"], AP_FLOOR)
    res = {"ft": det_metrics(ft, rng=rng), "zs": det_metrics(zs, rng=np.random.default_rng(SEED)),
           "ft_floor001": det_metrics(ft01, with_ranges=False)}
    res["diff_paired"] = paired_diff(prep(ft), prep(zs))
    for k in ("ft", "zs"):
        res[k].pop("_boot")
    ok = abs(res["zs"]["AP50"] - ZS_PUBLISHED["val_AP50"]) < 1e-4
    a = res["ft"]["AP50"]
    res["gate"] = {"rule": f"fine-tuned val AP50 (COCO, floor {AP_FLOOR}) > zero-shot {GATE_ZS_AP50}",
                   "ft_AP50": a, "zs_AP50": res["zs"]["AP50"], "zs_recomputed_matches_published": ok,
                   "passed": a > GATE_ZS_AP50,
                   "caveat": "val also chose the best epoch, so this val AP50 is optimistic; calib and test are untouched by training"}
    s["val"] = res
    print_val(res)


def print_val(res):
    print(f"{'':16} {'zero-shot':>26} {'head-only':>26}")
    for k in ("AP50", "AP50:95", "AP_small"):
        z, f = res["zs"], res["ft"]
        print(f"{k:16} {z[k]:.4f} {z['ranges'][k]!s:>19} {f[k]:.4f} {f['ranges'][k]!s:>19}")
    for c, name in RULES.items():
        for m in ("AP", "precision", "recall"):
            z, f = res["zs"]["rules"][c][m], res["ft"]["rules"][c][m]
            d = res["diff_paired"][f"{c}.{m}"]
            print(f"{name + ' ' + m:22} {z:.4f} {res['zs']['ranges'][f'{c}.{m}']}  {f:.4f} {res['ft']['ranges'][f'{c}.{m}']}  "
                  f"diff {f - z:+.4f} {d['range']}")
    g = res["gate"]
    print(f"GATE: val AP50 {g['ft_AP50']:.4f} vs zero-shot {GATE_ZS_AP50} -> {'PASS' if g['passed'] else 'FAIL'}"
          f" (zero-shot recomputed {g['zs_AP50']:.4f}, matches published: {g['zs_recomputed_matches_published']})")


def stage_calib(s):
    if not s.get("val", {}).get("gate", {}).get("passed"):
        raise SystemExit("gate not passed (run --stage val first)")
    rng = np.random.default_rng(SEED)
    ft = calibrate_all(load(FT["calib"]), load(FT["val"]), rng)
    zs = calibrate_all(load(ZS["calib"]), load(ZS["val"]), np.random.default_rng(SEED))
    s["calibration"] = {"method": "crc-frame", "found": "IoU >= 0.3, any kept box", "box_coverage": 0.90,
                        "nms_tau": TAU, "targets": TARGETS, "ft": ft, "zs": zs,
                        "zs_lambda_0.90_matches_published": abs(zs["no_nms"]["0.90"]["lambda"] - ZS_PUBLISHED["val_lambda_0.90"]) < 5e-4}
    for v in ft:
        print(f"== {v}")
        print(f"{'target':6} {'λ zs':>7} {'λ ft':>7} {'m ft':>6} | val frame recall zs / ft | val false boxes/tile zs / ft")
        for t in ft[v]:
            a, b = zs[v][t], ft[v][t]
            print(f"{t:6} {a['lambda']:7.4f} {b['lambda']:7.4f} {b['box_margin']:6.3f} | {a['frame_recall']:.3f} / {b['frame_recall']:.3f} "
                  f"{b['ranges']['frame_recall']} | {a['fp_per_tile']:.3f} / {b['fp_per_tile']:.3f} {b['ranges']['fp_per_tile']}")
        print("per-block val frame recall at 0.90 (zs -> ft):",
              {k: f"{zs[v]['0.90']['per_block'][k]['frame_recall']:.3f} -> {b['frame_recall']:.3f}" for k, b in ft[v]["0.90"]["per_block"].items()})


def stage_forget(s):
    res = {}
    for name in ("heridal", "visdrone"):
        f, z = load_plain(FT[name]), load_plain(ZS[name])
        gf, gz = coco_gt(f), coco_gt(z)
        ids = [im["id"] for im in f.images]
        a, b = coco_stats(gf, flat(f), ids), coco_stats(gz, flat(z), ids)
        res[name] = {"tiles": len(ids), "floor": f.floor,
                     "ft": {k: a[k] for k in ("AP50", "AP50:95", "AP_small")},
                     "zs": {k: b[k] for k in ("AP50", "AP50:95", "AP_small")},
                     "ft_pr_at_0.3": Rules(f).pr("iou50", ids), "zs_pr_at_0.3": Rules(z).pr("iou50", ids),
                     "zs_matches_published": abs(b["AP50"] - ZS_PUBLISHED[f"{name}_AP50"]) < 1e-4
                     and abs(b["AP50:95"] - ZS_PUBLISHED[f"{name}_AP50:95"]) < 1e-4}
        r = res[name]
        print(f"{name}: AP50 {r['zs']['AP50']:.4f} -> {r['ft']['AP50']:.4f} ({r['ft']['AP50'] - r['zs']['AP50']:+.4f}), "
              f"AP50:95 {r['zs']['AP50:95']:.4f} -> {r['ft']['AP50:95']:.4f} ({r['ft']['AP50:95'] - r['zs']['AP50:95']:+.4f}); "
              f"zero-shot matches published: {r['zs_matches_published']}")
    s["forgetting"] = res


def stage_test(s, confirm):
    for k in ("run", "val", "calibration", "forgetting"):
        if k not in s:
            raise SystemExit(f"stage '{k}' missing: test is scored only after stages 1-4")
    if not s["val"]["gate"]["passed"]:
        raise SystemExit("gate failed: test is not scored")
    if "test" in s:
        raise SystemExit("test already scored once (results/metrics/p5_head_summary.json); not re-scoring")
    if not confirm:
        raise SystemExit("pass --confirm-test-once")
    cal = s["calibration"]["ft"]
    shas = {k: json.loads((Path(FT[k]) / "run.json").read_text())["adapter_sha256"] for k in FT}
    if len(set(shas.values())) != 1:
        raise SystemExit(f"runs used different adapters: {shas}")
    s["frozen"] = {"adapter": "runs/p5_head/export/best/head.pt", "adapter_sha256": shas["test"],
                   "prompt": "person.", "scale": 1.0, "precision": "fp32 (MPS)", "threshold": THR, "method": "crc-frame",
                   "lambda": {v: {t: cal[v][t]["lambda"] for t in cal[v]} for v in cal},
                   "box_margin": {v: {t: cal[v][t]["box_margin"] for t in cal[v]} for v in cal}, "nms_tau": TAU}
    write_summary(s)  # freeze recorded before test is touched

    rng = np.random.default_rng(SEED)
    ft01, ft, zs = load(FT["test"]), load(FT["test"], AP_FLOOR), load(ZS["test"])
    res = {"ft": det_metrics(ft, rng=rng), "zs": det_metrics(zs, rng=np.random.default_rng(SEED)),
           "ft_floor001": det_metrics(ft01, with_ranges=False)}
    res["diff_paired"] = paired_diff(prep(ft), prep(zs))
    for k in ("ft", "zs"):
        res[k].pop("_boot")
    res["zs_matches_published"] = abs(res["zs"]["AP50"] - ZS_PUBLISHED["test_AP50"]) < 5e-4
    # Operating points: lambdas re-derived from the frozen calib caches and checked against the frozen record.
    res["operating"] = {"ft": calibrate_all(load(FT["calib"]), ft01, rng),
                        "zs": calibrate_all(load(ZS["calib"]), zs, np.random.default_rng(SEED))}
    for v in cal:
        for t in cal[v]:
            assert res["operating"]["ft"][v][t]["lambda"] == cal[v][t]["lambda"], "lambda changed since freeze"
    res["error_breakdown"] = {m: {r: error_breakdown(sp, rule=r) for r in ("iou50", "iou30")} for m, sp in (("zs", zs), ("ft", ft01))}
    res["error_breakdown_zs_matches_phase2"] = (res["error_breakdown"]["zs"]["iou50"]["fp_loose"], res["error_breakdown"]["zs"]["iou50"]["fp_total"],
                                                res["error_breakdown"]["zs"]["iou50"]["fn_total"]) == (84, 168, 182)
    s["test"] = res
    s["test_used"] = {"times": 1, "git": git_info(), "note": "scored once with every setting frozen (see 'frozen')"}
    write_summary(s)
    write_doc(s)
    print(DOC.read_text())


# ---------- report ----------

def f3(v, r=None):
    return "n/a" if v is None else (f"{v:.3f} [{r[0]:.3f}, {r[1]:.3f}]" if r else f"{v:.3f}")


def write_doc(s):
    v, t, fg, cal, op = s["val"], s["test"], s["forgetting"], s["calibration"], s["test"]["operating"]
    run = s["run"]
    B = "481-520"
    nn, nm = "no_nms", f"nms{TAU:g}"

    def blk(x):
        pb = x.get("per_block", {})
        return pb[B]["frame_recall"] if B in pb else None

    L = ["# Phase 5 results: head-only fine-tuning vs zero-shot", "",
         f"Generated by `src/p5_eval.py` (`results/metrics/p5_head_summary.json`). Fine-tuned model: `runs/p5_head/export/best/head.pt` "
         f"(epoch {run['best']['epoch']} of {run['epochs_run']}, training commit `{run['commit'][:7]}`, config hash `{run['config_hash'][:12]}`, "
         f"{run['device']} {run['precision']}, batch {run['batch_size']} × accum {run['grad_accum']}). "
         "Evaluation uses the frozen harness: prompt `person.`, scale 1.0, fp32 on MPS, the same scorers as Phase 2–3. "
         f"AP is computed at the 0.05 floor, as every zero-shot AP was. Ranges are 2.5–97.5% block-bootstrap percentiles ({N_BOOT} resamples "
         "of whole 40-frame blocks; descriptive, with 6–7 blocks per split).", "",
         "**Val chose the best epoch**, so val numbers for the fine-tuned model are optimistic. Calib and test were not used in training or selection. "
         "Test was scored once, after every setting below was frozen.", "",
         "## Table 10: zero-shot vs head-only", "",
         "| Measure | Zero-shot | Head-only | LoRA + head |", "|---|---|---|---|"]

    lora_col, lora_sections = {}, []
    if LORA_SUMMARY.exists():   # LoRA + head results (src/p5_lora_eval.py), if that model has been scored on test
        lora = json.loads(LORA_SUMMARY.read_text())
        if "test" in lora:
            from p5_lora_eval import doc_lines
            lora_col, lora_sections = doc_lines(lora, s)
            L[0] = "# Phase 5 results: zero-shot, head-only and LoRA + head"
            L[-4] = "## Table 10: zero-shot vs head-only vs LoRA + head"

    def row(name, z, f):
        L.append(f"| {name} | {z} | {f} | {lora_col.get(name, 'not run (time)')} |")

    row("SARD val AP50", f3(v["zs"]["AP50"], v["zs"]["ranges"]["AP50"]), f3(v["ft"]["AP50"], v["ft"]["ranges"]["AP50"]))
    row("SARD val AP50:95", f3(v["zs"]["AP50:95"], v["zs"]["ranges"]["AP50:95"]), f3(v["ft"]["AP50:95"], v["ft"]["ranges"]["AP50:95"]))
    row("SARD val AP small", f3(v["zs"]["AP_small"]), f3(v["ft"]["AP_small"]))
    row("SARD test AP50", f3(t["zs"]["AP50"], t["zs"]["ranges"]["AP50"]), f3(t["ft"]["AP50"], t["ft"]["ranges"]["AP50"]))
    row("SARD test AP50:95", f3(t["zs"]["AP50:95"], t["zs"]["ranges"]["AP50:95"]), f3(t["ft"]["AP50:95"], t["ft"]["ranges"]["AP50:95"]))
    row("SARD test AP small", f3(t["zs"]["AP_small"]), f3(t["ft"]["AP_small"]))
    for c in ("iou30", "centre", "iou50"):
        z, f = t["zs"]["rules"][c], t["ft"]["rules"][c]
        row(f"SARD test P / R at 0.3 ({RULES[c]})", f"{z['precision']:.3f} / {z['recall']:.3f}", f"{f['precision']:.3f} / {f['recall']:.3f}")
    for var, lab in ((nn, "no NMS"), (nm, f"NMS {TAU:g}")):
        z, f = op["zs"][var]["0.90"], op["ft"][var]["0.90"]
        row(f"crc-frame λ at 0.90 target ({lab})", f3(z["lambda"]), f3(f["lambda"]))
        row(f"Test frame recall at 0.90 target ({lab})", f3(z.get("frame_recall"), z.get("ranges", {}).get("frame_recall")),
            f3(f.get("frame_recall"), f.get("ranges", {}).get("frame_recall")))
        row(f"Test false boxes/tile at 0.90 target ({lab})", f3(z.get("fp_per_tile"), z.get("ranges", {}).get("fp_per_tile")),
            f3(f.get("fp_per_tile"), f.get("ranges", {}).get("fp_per_tile")))
        row(f"Test frame recall, block {B} ({lab})", f3(blk(z)), f3(blk(f)))
    for name, lab in (("heridal", "HERIDAL"), ("visdrone", "VisDrone")):
        r = fg[name]
        row(f"{lab} 300 tiles AP50 / AP50:95", f"{r['zs']['AP50']:.3f} / {r['zs']['AP50:95']:.3f}", f"{r['ft']['AP50']:.3f} / {r['ft']['AP50:95']:.3f}")

    L += ["", "## Gain by match rule (paired block bootstrap of head-only − zero-shot)", "",
          "If the gain were mostly tighter boxes on people already found, it would be much larger under IoU ≥ 0.5 than under IoU ≥ 0.3 or centre-in-box.", "",
          "| Split | Rule | AP zero-shot | AP head-only | Δ AP [range] | Δ recall at 0.3 [range] | Δ precision at 0.3 [range] |", "|---|---|---|---|---|---|---|"]
    for split, res in (("val", v), ("test", t)):
        for c in RULES:
            d = res["diff_paired"]
            L.append(f"| {split} | {RULES[c]} | {res['zs']['rules'][c]['AP']:.3f} | {res['ft']['rules'][c]['AP']:.3f} | "
                     f"{res['ft']['rules'][c]['AP'] - res['zs']['rules'][c]['AP']:+.3f} [{d[c + '.AP']['range'][0]:+.3f}, {d[c + '.AP']['range'][1]:+.3f}] | "
                     f"{res['ft']['rules'][c]['recall'] - res['zs']['rules'][c]['recall']:+.3f} [{d[c + '.recall']['range'][0]:+.3f}, {d[c + '.recall']['range'][1]:+.3f}] | "
                     f"{res['ft']['rules'][c]['precision'] - res['zs']['rules'][c]['precision']:+.3f} [{d[c + '.precision']['range'][0]:+.3f}, {d[c + '.precision']['range'][1]:+.3f}] |")

    L += ["", "## Recalibrated crc-frame thresholds (calib), applied to val", "",
          "| Variant | Target | λ zero-shot | λ head-only | Box margin m (head-only) | Val frame recall zero-shot | Val frame recall head-only | Val false boxes/tile zero-shot | Val false boxes/tile head-only |",
          "|---|---|---|---|---|---|---|---|---|"]
    for var, lab in ((nn, "no NMS"), (nm, f"NMS {TAU:g}")):
        for tg in cal["ft"][var]:
            z, f = cal["zs"][var][tg], cal["ft"][var][tg]
            L.append(f"| {lab} | {tg} | {f3(z['lambda'])} | {f3(f['lambda'])} | {f3(f['box_margin'])} | {f3(z['frame_recall'])} | "
                     f"{f3(f['frame_recall'], f['ranges']['frame_recall'])} | {f3(z['fp_per_tile'])} | {f3(f['fp_per_tile'], f['ranges']['fp_per_tile'])} |")
    L += ["", "Per-block val frame recall at the 0.90 target:", "", "| Variant | Block | Frames | Zero-shot | Head-only |", "|---|---|---|---|---|"]
    for var, lab in ((nn, "no NMS"), (nm, f"NMS {TAU:g}")):
        for b, x in cal["ft"][var]["0.90"]["per_block"].items():
            L.append(f"| {lab} | {b} | {x['frames']} | {cal['zs'][var]['0.90']['per_block'][b]['frame_recall']:.3f} | {x['frame_recall']:.3f} |")
    L += ["", "Per-block test frame recall at the 0.90 target:", "", "| Variant | Block | Frames | Zero-shot | Head-only |", "|---|---|---|---|---|"]
    for var, lab in ((nn, "no NMS"), (nm, f"NMS {TAU:g}")):
        for b, x in op["ft"][var]["0.90"]["per_block"].items():
            L.append(f"| {lab} | {b} | {x['frames']} | {op['zs'][var]['0.90']['per_block'][b]['frame_recall']:.3f} | {x['frame_recall']:.3f} |")

    e = t["error_breakdown"]
    L += ["", "## Errors by cause at threshold 0.3, test (as the Phase 2 breakdown)", "",
          "One-to-one matching at the stated IoU, score ≥ 0.3. A false box is a *duplicate* if it overlaps a person by at least that IoU (the person was already matched), "
          "*loose* if 0.1 up to that IoU, *background* below 0.1. A missed person has a *loose box overlapping* if some false box has IoU ≥ 0.1 with them. "
          f"Zero-shot at IoU ≥ 0.5 reproduces the Phase 2 numbers (84 / 168 false, 182 missed): {t['error_breakdown_zs_matches_phase2']}.", "",
          "| Matching | Model | People found | False: loose | False: duplicate | False: background | False total | Missed: loose box overlaps | Missed: no box near | Missed total |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in ("iou50", "iou30"):
        for m, lab in (("zs", "zero-shot"), ("ft", "head-only")):
            x = e[m][r]
            L.append(f"| {RULES[r]} | {lab} | {x['tp']} | {x['fp_loose']} | {x['fp_duplicate']} | {x['fp_background']} | {x['fp_total']} | "
                     f"{x['fn_loose_box_overlaps']} | {x['fn_no_box_near']} | {x['fn_total']} |")
    L += ["", "## Forgetting check (300-tile sets, floor 0.05, same settings)", "",
          "| Set | AP50 zero-shot | AP50 head-only | AP50:95 zero-shot | AP50:95 head-only | P / R at 0.3 zero-shot | P / R at 0.3 head-only |", "|---|---|---|---|---|---|---|"]
    for name, lab in (("heridal", "HERIDAL"), ("visdrone", "VisDrone")):
        r = fg[name]
        L.append(f"| {lab} | {r['zs']['AP50']:.3f} | {r['ft']['AP50']:.3f} | {r['zs']['AP50:95']:.3f} | {r['ft']['AP50:95']:.3f} | "
                 f"{r['zs_pr_at_0.3']['precision']:.2f} / {r['zs_pr_at_0.3']['recall']:.2f} | {r['ft_pr_at_0.3']['precision']:.2f} / {r['ft_pr_at_0.3']['recall']:.2f} |")
    L += lora_sections
    DOC.write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["run", "val", "calib", "forget", "test", "doc"])
    ap.add_argument("--confirm-test-once", action="store_true")
    a = ap.parse_args()
    s = read_summary()
    if a.stage == "test":
        return stage_test(s, a.confirm_test_once)
    if a.stage == "doc":
        return write_doc(s)
    if "test" in s:
        raise SystemExit("test already scored; earlier stages are frozen and not re-run")
    {"run": stage_run, "val": stage_val, "calib": stage_calib, "forget": stage_forget}[a.stage](s)
    s.setdefault("generated", {})[a.stage] = git_info()
    write_summary(s)


if __name__ == "__main__":
    main()

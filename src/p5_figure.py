"""Descriptive figure and target table for Phase 5, from saved detections only (no inference, nothing chosen on test).

    python src/p5_figure.py

(a) Frame recall (found: IoU >= 0.3) vs false boxes per tile, val and test, zero-shot vs head-only (and LoRA + head
    when results/metrics/p5_lora_summary.json holds its test scoring; markers from that file's frozen calib λ), in the
    style of the Phase 3 figure (conformal.plot). Curves use the same lambda grid for all four caches, starting
    at 0.05 (the zero-shot test floor). Dots: the calib-calibrated crc-frame lambda for each target, read from
    the frozen record in results/metrics/p5_head_summary.json (zero-shot lambdas recomputed from the zero-shot calib cache).
(b) Target vs achieved table for head-only (no NMS), lambdas from calib.
Writes results/figures/p5-recall-vs-fp.png, results/metrics/p5_head_curves.json (rewritten only if its curves change),
results/metrics/p5_lora_curves.json (with LoRA) and a section of docs/results-phase5.md.
"""
import json
from pathlib import Path

import numpy as np

from conformal import CRITERIA, TARGETS, curve, person_found_scores
from p5_eval import DOC, FT, LORA_SUMMARY, SUMMARY, ZS, load
from utils import git_info

MARK = "## Target vs achieved, head-only (descriptive)"
GRID = np.round(np.arange(0.05, 0.71, 0.01), 3)


def plot(curves, marks, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = {"val": "#2a78d6", "test": "#eb6834"}  # categorical slots 1-2, as Figure 5
    styles = {"zs": ("--", "zero-shot"), "ft": ("-", "head-only"), "lora": (":", "LoRA + head")}
    marker = {"zs": ("s", 7), "ft": ("o", 8), "lora": ("^", 8)}
    ink, ink2, surface = "#0b0b0b", "#52514e", "#fcfcfb"
    fig, ax = plt.subplots(figsize=(7.5, 4.8), facecolor=surface)
    ax.set_facecolor(surface)
    for (model, split), pts in curves.items():
        ls, lab = styles[model]
        ax.plot([p["fp_per_tile"] for p in pts], [p["frame_recall"] for p in pts], ls, color=colours[split], lw=2,
                label=f"SARD {split}, {lab}")
        for m in marks[(model, split)]:
            ax.plot(m["fp_per_tile"], m["frame_recall"], marker[model][0], ms=marker[model][1],
                    color=colours[split], mfc=surface if model == "zs" else colours[split],
                    mec=colours[split] if model == "zs" else surface, mew=2, zorder=3)
            if model == "ft":
                ax.annotate(f"{m['target']:.2f}", (m["fp_per_tile"], m["frame_recall"]), textcoords="offset points",
                            xytext=(-30, 6) if split == "val" else (8, -14), fontsize=8, color=ink2)
    for t in TARGETS:
        ax.axhline(t, color="#d9d8d3", lw=1, zorder=0)
    ax.set_xscale("symlog", linthresh=0.05)
    ax.set_xlim(-0.005, 12)
    ax.set_xticks([0, 0.05, 0.1, 0.5, 1, 2, 5, 10])
    ax.set_xticklabels(["0", "0.05", "0.1", "0.5", "1", "2", "5", "10"])
    ax.set_xlabel("False boxes per tile (symmetric log scale)", color=ink2)
    ax.set_ylabel("Frame-averaged recall (found: IoU ≥ 0.3)", color=ink2)
    lora = any(m == "lora" for m, _ in curves)
    ax.set_title(("Recall vs false boxes, zero-shot vs head-only vs LoRA + head (crc-frame, no NMS)\n" if lora else
                  "Recall vs false boxes, zero-shot vs head-only (crc-frame, no NMS)\n") +
                 ("Markers: calib-calibrated λ per target\n"
                  "(circles head-only, labelled; squares zero-shot; triangles LoRA + head)" if lora else
                  "Markers: calib-calibrated λ per target (circles head-only, labelled; squares zero-shot)"),
                 fontsize=10, color=ink, loc="left")
    ax.tick_params(colors=ink2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b5b4ad")
    ax.legend(frameon=False, labelcolor=ink, fontsize=8, loc="lower right")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=200, facecolor=surface)


def main():
    s = json.loads(SUMMARY.read_text())
    assert "test" in s, "test must already be scored (p5_eval.py --stage test); this script only reuses it"
    cal, op = s["calibration"], s["test"]["operating"]
    curves, marks = {}, {}
    for model, runs in (("zs", ZS), ("ft", FT)):
        for split in ("val", "test"):
            sp = load(runs[split])
            scores = {"iou30": person_found_scores(sp, "iou30")}
            curves[(model, split)] = curve(sp, scores, GRID)
            src = cal[model]["no_nms"] if split == "val" else op[model]["no_nms"]
            marks[(model, split)] = [{"target": float(t), "lambda": src[t]["lambda"], "frame_recall": src[t]["frame_recall"],
                                      "fp_per_tile": src[t]["fp_per_tile"]} for t in src]
    head_out = Path("results/metrics/p5_head_curves.json")
    head_rec = json.loads(json.dumps({"curves": {f"{m}/{sp}": v for (m, sp), v in curves.items()},
                                      "marks": {f"{m}/{sp}": v for (m, sp), v in marks.items()}}, default=float))
    old = json.loads(head_out.read_text()) if head_out.exists() else {}
    if {k: old.get(k) for k in ("curves", "marks")} != head_rec:   # unchanged curves: keep the file (and its git record)
        head_out.write_text(json.dumps({"git": git_info(), "grid": [float(g) for g in GRID],
                                        "note": "descriptive reuse of already-scored test detections", **head_rec}, indent=1, default=float))
    lo = json.loads(LORA_SUMMARY.read_text()) if LORA_SUMMARY.exists() else {}
    if "test" in lo:
        from p5_lora_eval import LORA
        for split in ("val", "test"):
            sp = load(LORA[split])
            curves[("lora", split)] = curve(sp, {"iou30": person_found_scores(sp, "iou30")}, GRID)
            src = lo["calibration"]["lora"]["no_nms"] if split == "val" else lo["test"]["operating"]["no_nms"]
            marks[("lora", split)] = [{"target": float(t), "lambda": src[t]["lambda"], "frame_recall": src[t]["frame_recall"],
                                       "fp_per_tile": src[t]["fp_per_tile"]} for t in src]
        Path("results/metrics/p5_lora_curves.json").write_text(json.dumps(
            {"git": git_info(), "grid": [float(g) for g in GRID], "note": "descriptive reuse of already-scored test detections",
             "curves": {f"lora/{sp}": curves[("lora", sp)] for sp in ("val", "test")},
             "marks": {f"lora/{sp}": marks[("lora", sp)] for sp in ("val", "test")}}, indent=1, default=float))
    plot(curves, marks, Path("results/figures/p5-recall-vs-fp.png"))

    f = lambda v, r=None: f"{v:.3f} [{r[0]:.3f}, {r[1]:.3f}]" if r else f"{v:.3f}"
    L = [MARK, "",
         "From saved detections only (no new inference). λ for each target is the crc-frame threshold calibrated on calib (no NMS), "
         "frozen before test was scored; nothing here is chosen on test. Test numbers are descriptive reuse of the one test scoring. "
         "Found = some kept box with IoU ≥ 0.3; false boxes use one-to-one matching at IoU ≥ 0.3. Ranges: block bootstrap (descriptive). "
         "Zero-shot λ / test frame recall in brackets-free columns for comparison. Figure: `results/figures/p5-recall-vs-fp.png`.", "",
         "| Target | λ | Val frame recall | Val false boxes/tile | Test frame recall | Test gap (frame) | Test false boxes/tile | Test worst block (frame) | Zero-shot: λ / test frame recall / test gap / test false boxes/tile |",
         "|---|---|---|---|---|---|---|---|---|"]
    for t in cal["ft"]["no_nms"]:
        v, te, z = cal["ft"]["no_nms"][t], op["ft"]["no_nms"][t], op["zs"]["no_nms"][t]
        pb = te["per_block"]
        w = min(pb, key=lambda k: pb[k]["frame_recall"])
        L.append(f"| {t} | {v['lambda']:.3f} | {f(v['frame_recall'], v['ranges']['frame_recall'])} | {f(v['fp_per_tile'], v['ranges']['fp_per_tile'])} | "
                 f"{f(te['frame_recall'], te['ranges']['frame_recall'])} | {te['frame_recall'] - float(t):+.3f} | "
                 f"{f(te['fp_per_tile'], te['ranges']['fp_per_tile'])} | {pb[w]['frame_recall']:.3f} ({w}, {pb[w]['frames']} frames) | "
                 f"{z['lambda']:.3f} / {z['frame_recall']:.3f} / {z['frame_recall'] - float(t):+.3f} / {z['fp_per_tile']:.3f} |")
    section = "\n".join(L) + "\n"
    doc = DOC.read_text()
    doc = doc.split(MARK)[0].rstrip("\n") + "\n\n" + section
    DOC.write_text(doc)
    print(section)


if __name__ == "__main__":
    main()

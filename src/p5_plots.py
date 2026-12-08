"""Phase 5 summary charts from saved outputs only (no inference, nothing chosen on test).

    python src/p5_plots.py

- results/figures/p5-training-curve.png: val AP50 per epoch (runs/p5_head/log.csv, under $DR_ROOT),
  zero-shot 0.857 as a reference line, best epoch marked.
- results/figures/p5-block-recall.png: per-block test frame recall at the 0.90 target (no NMS),
  zero-shot vs head-only, each at its own calib-calibrated lambda (results/metrics/p5_head_summary.json).
- results/figures/p5-error-breakdown.png: test errors by cause at score 0.3, one-to-one matching at
  IoU >= 0.5 (the Phase 2 breakdown), zero-shot vs head-only (same summary file).
Zero-shot is the grey reference; head-only is categorical slot 1 (as in the Phase 3 figure).
"""
import csv, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils import under_root

INK, INK2, SURFACE, GRID, AXIS = "#0b0b0b", "#52514e", "#fcfcfb", "#d9d8d3", "#b5b4ad"
FT, ZS = "#2a78d6", "#8a8984"
OUT = Path("results/figures")


def style(ax, title, xlabel=None, ylabel=None):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2)
    ax.tick_params(colors=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)


def training_curve():
    rows = list(csv.DictReader(open(under_root("runs/p5_head/log.csv"))))
    ep = [int(r["epoch"]) for r in rows]
    ap = [float(r["val_AP50"]) for r in rows]
    best = max((i for i, r in enumerate(rows) if r["best"] == "True"), key=lambda i: ap[i])
    fig, ax = plt.subplots(figsize=(7, 3.8), facecolor=SURFACE)
    ax.axhline(0.857, color=ZS, lw=1.5, ls="--", label="zero-shot val AP50 (0.857)")
    ax.plot(ep, ap, color=FT, lw=2, marker="o", ms=4, label="head-only val AP50 (internal eval)")
    ax.plot(ep[best], ap[best], "o", ms=10, color=FT, mec=SURFACE, mew=2, zorder=3)
    ax.annotate(f"best: epoch {ep[best]}, {ap[best]:.3f}", (ep[best], ap[best]), textcoords="offset points",
                xytext=(-60, -22), fontsize=8, color=INK2)
    ax.annotate(f"early stop after epoch {ep[-1]}", (ep[-1], ap[-1]), textcoords="offset points",
                xytext=(-100, -40), fontsize=8, color=INK2)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    style(ax, "Phase 5 head-only training: val AP50 per epoch\nEpoch 0 = untrained model; RTX 3090, bf16, batch 2 × 4",
          "Epoch", "Val AP50 (COCO, IoU 0.5)")
    ax.set_ylim(0.85, 0.91)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="center right")
    fig.tight_layout()
    fig.savefig(OUT / "p5-training-curve.png", dpi=200, facecolor=SURFACE)


def block_recall(s):
    op = s["test"]["operating"]
    zs, ft = op["zs"]["no_nms"]["0.90"], op["ft"]["no_nms"]["0.90"]
    blocks = sorted(ft["per_block"], key=lambda b: int(b.split("-")[0]))[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.8), facecolor=SURFACE)
    for i, b in enumerate(blocks):
        z, f = zs["per_block"][b]["frame_recall"], ft["per_block"][b]["frame_recall"]
        ax.plot([z, f], [i, i], color=GRID, lw=2, zorder=1)
        ax.plot(z, i, "o", ms=9, mfc=SURFACE, mec=ZS, mew=2, zorder=2, label="zero-shot (λ = %.3f)" % zs["lambda"] if i == 0 else None)
        ax.plot(f, i, "o", ms=9, color=FT, mec=SURFACE, mew=1.5, zorder=3, label="head-only (λ = %.3f)" % ft["lambda"] if i == 0 else None)
    ax.axvline(0.90, color=INK2, lw=1, ls=":")
    ax.text(0.903, -0.35, "target 0.90", fontsize=8, color=INK2)
    ax.set_yticks(range(len(blocks)))
    ax.set_yticklabels([f"{b} ({ft['per_block'][b]['frames']} frames)" for b in blocks])
    ax.set_xlim(0.65, 1.01)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    style(ax, "Per-block test frame recall at the 0.90 target (no NMS)\nEach model at its own λ calibrated on calib; descriptive",
          "Frame-averaged recall (found: IoU ≥ 0.3)")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "p5-block-recall.png", dpi=200, facecolor=SURFACE)


def error_breakdown(s):
    e = s["test"]["error_breakdown"]
    panels = [("False boxes", [("loose box on a person\n(IoU 0.1–0.5)", "fp_loose"), ("duplicate", "fp_duplicate"),
                               ("background\n(IoU < 0.1)", "fp_background")]),
              ("Missed people", [("a loose box overlaps\n(IoU ≥ 0.1)", "fn_loose_box_overlaps"), ("no box near", "fn_no_box_near")])]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), facecolor=SURFACE, gridspec_kw={"width_ratios": [3, 2]})
    for ax, (title, cats) in zip(axes, panels):
        x = range(len(cats))
        for off, (key, colour, lab) in zip((-0.19, 0.19), (("zs", ZS, "zero-shot"), ("ft", FT, "head-only"))):
            vals = [e[key]["iou50"][k] for _, k in cats]
            bars = ax.bar([i + off for i in x], vals, width=0.36, color=colour, label=lab, edgecolor=SURFACE, linewidth=2)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 2, str(v), ha="center", fontsize=8, color=INK)
        ax.set_xticks(list(x))
        ax.set_xticklabels([c for c, _ in cats], fontsize=8)
        tot = {k: e[k]["iou50"]["fp_total" if title == "False boxes" else "fn_total"] for k in ("zs", "ft")}
        style(ax, f"{title}: {tot['zs']} → {tot['ft']}", ylabel="Count on test (539 tiles)" if title == "False boxes" else None)
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle("Test errors by cause at score 0.3 (one-to-one matching, IoU ≥ 0.5), zero-shot vs head-only",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "p5-error-breakdown.png", dpi=200, facecolor=SURFACE)


def main():
    s = json.loads(Path("results/metrics/p5_head_summary.json").read_text())
    training_curve()
    block_recall(s)
    error_breakdown(s)
    for f in ("p5-training-curve.png", "p5-block-recall.png", "p5-error-breakdown.png"):
        print(OUT / f, f"{(OUT / f).stat().st_size / 1e3:.0f} KB")


if __name__ == "__main__":
    main()

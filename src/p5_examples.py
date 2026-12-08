"""Zero-shot vs head-only on the same test frames, each at its own calibrated threshold (descriptive).

    python src/p5_examples.py

Uses saved detections only (no inference): zero-shot results/baseline-test, head-only
results/p5-head-test-f001. Each model is drawn at its own crc-frame lambda for the 0.90 target
(no NMS), from results/metrics/p5_head_summary.json, so the sheet shows the operating points
behind Table 10. The frames are the ones already on the Phase 4 PoC sheet (gss300, gss1337, gss507),
picked by fixed rules before fine-tuning; nothing here was chosen by looking at head-only results.
Matching is one-to-one at IoU >= 0.3, as in the conformal analysis.
Colours as show_examples.py: green found (score), yellow missed, red false box (score), grey ignored.
Output: results/figures/p5-examples.jpg

    python src/p5_examples.py --sheet 3thr

Same frames, layout, colours and legend, three rows per frame: zero-shot at its 0.90-target lambda
(0.250), head-only at its 0.90-target lambda (0.343) and at its 0.95-target lambda (0.227), all from
the summary JSON, no NMS. Here a person counts as found if ANY kept box has IoU >= 0.3 (the rule behind
the summary's pooled recall, e.g. 556/63); false boxes are the one-to-one IoU >= 0.3 false positives
(the summary's fp_per_tile, duplicates included). Yellow marks only people no kept box finds.
Descriptive reuse of saved test detections. Output: results/figures/p5-examples-3thr.jpg
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from evaluate import iou, match_image
from show_examples import legend_bar
from utils import load_config

FRAMES = [("gss300", "easy block 281-320 (PoC best case)"),
          ("gss1337", "tall grass 1321-1360 (PoC: most false boxes)"),
          ("gss507", "forest shadow 481-520 (PoC: most missed people)")]
RUNS = [("zero-shot", Path("results/baseline-test"), "zs"), ("head-only", Path("results/p5-head-test-f001"), "ft")]
TILE, HEAD = 320, 24


def load(run):
    cfg = load_config(run / "config.yaml")
    dets = defaultdict(list)
    for d in json.loads((run / "cache" / "person_s1.json").read_text()):
        dets[d["image_id"]].append(d)
    return cfg, dets


def draw_tile(img, dets, gts, font, any_box=False):
    labels, hit = match_image(dets, gts, "iou30")
    if any_box and dets and gts:
        import numpy as np
        ov = iou(np.array([d["bbox"] for d in dets]), np.array([g["bbox"] for g in gts]))
        hit = [bool((ov[:, j] >= 0.3).any()) for j in range(len(gts))]
    draw = ImageDraw.Draw(img)
    for g, h in zip(gts, hit):
        if g["iscrowd"] or not h:
            x, y, w, h_ = g["bbox"]
            draw.rectangle([x, y, x + w, y + h_], outline="grey" if g["iscrowd"] else "yellow", width=4)
    for d, lab in zip(dets, labels):
        if lab in ("tp", "fp"):
            c = "lime" if lab == "tp" else "red"
            x, y, w, h_ = d["bbox"]
            draw.rectangle([x, y, x + w, y + h_], outline=c, width=4)
            draw.text((x + 2, max(y - 24, 0)), f"{d['score']:.2f}", fill=c, font=font, stroke_width=2, stroke_fill="black")
    found = sum(h for g, h in zip(gts, hit) if not g["iscrowd"])
    return img.resize((TILE, TILE)), found, sum(not g["iscrowd"] for g in gts), labels.count("fp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", choices=["2thr", "3thr"], default="2thr")
    three = ap.parse_args().sheet == "3thr"
    summary = json.loads(Path("results/metrics/p5_head_summary.json").read_text())
    op = summary["test"]["operating"]
    lam = {k: op[k]["no_nms"]["0.90"]["lambda"] for k in ("zs", "ft")}
    rows = [(f"{name}, threshold = {lam[key]:.3f}", key, lam[key]) for name, _, key in RUNS]
    if three:
        hi = op["ft"]["no_nms"]["0.95"]["lambda"]
        rows = [(f"zero-shot, threshold = {lam['zs']:.3f}", "zs", lam["zs"]),
                (f"head-only, threshold = {lam['ft']:.3f} (fewest false boxes)", "ft", lam["ft"]),
                (f"head-only, threshold = {hi:.3f} (highest recall)", "ft", hi)]
    coco = json.loads(Path("data/manifests/sard/test.json").read_text())
    gts = defaultdict(list)
    for a in coco["annotations"]:
        gts[a["image_id"]].append(a)
    loaded = {key: load(run) for _, run, key in RUNS}
    font_box, font = ImageFont.load_default(size=22), ImageFont.load_default(size=16)

    strips = []
    for frame, note in FRAMES:
        ims = sorted([im for im in coco["images"] if im["source_frame"] == frame], key=lambda im: im["id"])
        title = Image.new("RGB", (TILE * 5, HEAD + 4), "black")
        ImageDraw.Draw(title).text((6, 6), f"{frame}: {note}", fill="white", font=font)
        strips.append(title)
        for label, key, thr in rows:
            cfg, dets = loaded[key]
            row = Image.new("RGB", (TILE * 5, HEAD + TILE), "black")
            tot = [0, 0, 0]
            for i, im in enumerate(ims):
                img = Image.open(Path(cfg["data_root"]) / im["file_name"]).convert("RGB")
                kept = sorted([d for d in dets[im["id"]] if d["score"] >= thr], key=lambda d: -d["score"])
                tile, f, n, fp = draw_tile(img, kept, gts[im["id"]], font_box, any_box=three)
                tot = [tot[0] + f, tot[1] + n, tot[2] + fp]
                row.paste(tile, (TILE * i, HEAD))
            ImageDraw.Draw(row).text((6, 3), f"{label}: found {tot[0]}/{tot[1]}, false boxes {tot[2]}",
                                     fill="#d9d8d3", font=font)
            print(f"{frame} | {label}: found {tot[0]}/{tot[1]}, false boxes {tot[2]}")
            strips.append(row)
    caption = Image.new("RGB", (TILE * 5, 26), "black")
    footer = ("Test frames from the PoC sheet; each model at a threshold calibrated on the calibration split, no NMS; "
              "matching IoU >= 0.3. Descriptive reuse of saved test detections." if three else
              "Test frames from the PoC sheet; each model at its own calib-calibrated threshold (lambda) for the 0.90 "
              "target (no NMS); matching IoU >= 0.3. Descriptive reuse of saved test detections.")
    ImageDraw.Draw(caption).text((6, 5), footer,
                                 fill="#d9d8d3", font=ImageFont.load_default(size=13))
    strips += [caption, legend_bar(TILE * 5, font)]
    sheet = Image.new("RGB", (TILE * 5, sum(s.height for s in strips)), "black")
    y = 0
    for s in strips:
        sheet.paste(s, (0, y))
        y += s.height
    out = Path(f"results/figures/p5-examples{'-3thr' if three else ''}.jpg")
    sheet.save(out, quality=88)
    print(out, sheet.size, f"{out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()

"""'Limitations on VisDrone' example sheet, from the saved VisDrone 300-tile detections (descriptive).

    python src/p5_visdrone_limits.py

No inference and nothing chosen for the models: zero-shot (results/zeroshot-visdrone-tiles300) and
head-only (results/p5-head-visdrone), both at score 0.3, one-to-one matching at IoU >= 0.5, exactly as
in p5_eval.py --stage forget (the per-tile counts sum to the tp/fp stored under `forgetting` in
results/metrics/p5_head_summary.json; the script asserts this). Only the example tiles are selected,
to illustrate limitations.

Per tile: found = people matched one-to-one; missed = the rest (iscrowd/tiny boxes are ignore regions,
drawn grey); false boxes = unmatched kept boxes. Categories (head-only vs zero-shot), as in
p5_examples_best.py: better / same / worse / mixed on (found, false boxes).
Person size = the box's shorter side in pixels (also its height), at native tile resolution.

Selection (tiles from different VisDrone sequences, i.e. the first field of the source image name):
  forgetting:     most people found by zero-shot but missed by head-only;
  hard for both:  most people missed by both models, with at least half the tile's people missed.
Only tiles where the median shorter side of those people is >= 10 px (visible at sheet size); ties
broken by that median, then tile id. Two of each. Tiles are drawn at native size (not shrunk).
Output: results/figures/p5-visdrone-limits.jpg
"""
import json
import statistics
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from evaluate import match_image
from p5_eval import FT, ZS, load_plain
from p5_examples_best import category, wrap
from show_examples import legend_bar

THR, RULE, MIN_SIDE = 0.3, "iou50", 10
ROWS = [("zero-shot", "zs"), ("head-only fine-tuned", "ft")]
TILE, HEAD = 640, 24
FOOTER = ("VisDrone tiles selected to illustrate limitations. On all 300 tiles, AP50 falls from 0.542 (zero-shot) to "
          "0.457 after fine-tuning on SARD, and recall at score 0.3 from 0.43 to 0.34. Same score threshold 0.3 for "
          "both models; matching IoU >= 0.5.")


def side(g):
    return min(g["bbox"][2:])


def tile_stats(sp, im):
    gts = sp.gts[im["id"]]
    ds = [d for d in sp.dets[im["id"]] if d["score"] >= THR]
    labels, hit = match_image(ds, gts, RULE)
    return ds, labels, hit


def draw(img, ds, labels, gts, hit, font):
    dr = ImageDraw.Draw(img)
    for g, h in zip(gts, hit):
        if g["iscrowd"] or not h:
            x, y, w, h_ = g["bbox"]
            dr.rectangle([x, y, x + w, y + h_], outline="grey" if g["iscrowd"] else "yellow", width=2)
    for d, lab in zip(ds, labels):
        if lab in ("tp", "fp"):
            c = "lime" if lab == "tp" else "red"
            x, y, w, h_ = d["bbox"]
            dr.rectangle([x, y, x + w, y + h_], outline=c, width=2)
            dr.text((x + 1, max(y - 14, 0)), f"{d['score']:.2f}", fill=c, font=font, stroke_width=1, stroke_fill="black")
    return img


def main():
    sp = {"zs": load_plain(ZS["visdrone"]), "ft": load_plain(FT["visdrone"])}
    images = sp["ft"].images
    assert [im["id"] for im in images] == [im["id"] for im in sp["zs"].images]
    stored = json.loads(Path("results/metrics/p5_head_summary.json").read_text())["forgetting"]["visdrone"]

    per, cats, sizes = {}, Counter(), {k: {"found": [], "missed": []} for _, k in ROWS}
    tot = {k: [0, 0] for _, k in ROWS}
    for im in images:
        gts = sp["ft"].gts[im["id"]]
        people = [j for j, g in enumerate(gts) if not g["iscrowd"]]
        r = {"im": im, "gts": gts, "people": people, "seq": Path(im["source_image"]).name.split("_")[0]}
        for _, k in ROWS:
            ds, labels, hit = tile_stats(sp[k], im)
            r[k] = (ds, labels, hit, sum(hit[j] for j in people), labels.count("fp"))
            tot[k][0] += r[k][3]
            tot[k][1] += r[k][4]
            for j in people:
                sizes[k]["found" if hit[j] else "missed"].append(gts[j])
        r["forget"] = [j for j in people if r["zs"][2][j] and not r["ft"][2][j]]
        r["both"] = [j for j in people if not r["zs"][2][j] and not r["ft"][2][j]]
        cats[category(r["ft"][3] - r["zs"][3], r["ft"][4] - r["zs"][4])] += 1
        per[im["id"]] = r
    for k, key in (("zs", "zs_pr_at_0.3"), ("ft", "ft_pr_at_0.3")):
        assert tot[k] == [stored[key]["tp"], stored[key]["fp"]], (k, tot[k], stored[key])

    n_people = sum(len(r["people"]) for r in per.values())
    print(f"{len(per)} VisDrone tiles, {n_people} people; totals match the stored forgetting check:")
    for name, k in ROWS:
        print(f"  {name}: found {tot[k][0]}/{n_people}, false boxes {tot[k][1]}")
    print("tile categories (head-only vs zero-shot):")
    for c in ("better", "same", "worse", "mixed"):
        print(f"  {c:6s} {cats[c]:4d}")
    print("median person size, px (shorter side / height):")
    for name, k in ROWS:
        print("  " + name + ": " + "; ".join(
            f"{s} {statistics.median(side(g) for g in v):.0f} / {statistics.median(g['bbox'][3] for g in v):.0f} (n={len(v)})"
            for s, v in sizes[k].items()))

    def ranked(key, extra=lambda r: True):
        ok = [r for r in per.values() if r[key] and extra(r)
              and statistics.median(side(r["gts"][j]) for j in r[key]) >= MIN_SIDE]
        return sorted(ok, key=lambda r: (-len(r[key]), -statistics.median(side(r["gts"][j]) for j in r[key]), r["im"]["id"]))

    picks, used = [], set()
    for key, tag, extra in (("forget", "forgetting", lambda r: True),
                            ("both", "hard for both", lambda r: 2 * len(r["both"]) >= len(r["people"]))):
        n = 0
        print(f"top '{tag}' candidates (tile, source image, people, count, median shorter side px):")
        for r in ranked(key, extra)[:8]:
            take = n < 2 and r["seq"] not in used
            if take:
                picks.append((r, tag))
                used.add(r["seq"])
                n += 1
            print(f"  {r['im']['id']:4d} {Path(r['im']['source_image']).stem}  {len(r['people']):3d}  {len(r[key]):3d}  "
                  f"{statistics.median(side(r['gts'][j]) for j in r[key]):.0f}{'  <- picked' if take else ''}")

    font_box, font, tfont = ImageFont.load_default(size=13), ImageFont.load_default(size=16), ImageFont.load_default(size=14)
    cells = []
    for r, tag in picks:
        im = r["im"]
        cell = Image.new("RGB", (TILE, HEAD + 4 + 2 * (HEAD + TILE)), "black")
        dr = ImageDraw.Draw(cell)
        tw = dr.textlength(tag, font=tfont)
        dr.rounded_rectangle([6, 5, 6 + tw + 12, 5 + 19], radius=4, fill="#3a3936")
        dr.text((12, 7), tag, fill="white", font=tfont)
        dr.text((6 + tw + 22, 6), f"tile {im['id']}: {Path(im['source_image']).stem}", fill="white", font=font)
        y = HEAD + 4
        for name, k in ROWS:
            ds, labels, hit, found, fp = r[k]
            img = Image.open(_data_root(sp[k]) / im["file_name"]).convert("RGB")
            draw(img, ds, labels, r["gts"], hit, font_box)
            label = f"{name}: found {found}/{len(r['people'])}, false boxes {fp}"
            dr.text((6, y + 3), label, fill="#d9d8d3", font=font)
            cell.paste(img, (0, y + HEAD))
            print(f"[{tag}] tile {im['id']} | {label}")
            y += HEAD + TILE
        cells.append(cell)

    width = 2 * TILE
    grid = Image.new("RGB", (width, 2 * cells[0].height), "black")
    for i, c in enumerate(cells):
        grid.paste(c, ((i % 2) * TILE, (i // 2) * c.height))
    cfont = ImageFont.load_default(size=13)
    lines = wrap(FOOTER, cfont, width - 12, ImageDraw.Draw(Image.new("RGB", (1, 1))))
    caption = Image.new("RGB", (width, 8 + 17 * len(lines)), "black")
    for i, line in enumerate(lines):
        ImageDraw.Draw(caption).text((6, 5 + 17 * i), line, fill="#d9d8d3", font=cfont)
    strips = [grid, caption, legend_bar(width, font)]
    sheet = Image.new("RGB", (width, sum(s.height for s in strips)), "black")
    y = 0
    for s in strips:
        sheet.paste(s, (0, y))
        y += s.height
    out = Path("results/figures/p5-visdrone-limits.jpg")
    sheet.save(out, quality=88)
    print(out, sheet.size, f"{out.stat().st_size / 1e6:.2f} MB")


def _data_root(split):
    from utils import load_config, under_root
    return under_root(load_config(split.run / "config.yaml")["data_root"])


if __name__ == "__main__":
    main()

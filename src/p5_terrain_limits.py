"""'Limitations in rescue-like terrain' example sheet, from saved detections only (descriptive).

    python src/p5_terrain_limits.py

No inference and nothing chosen for the models or thresholds; only example frames/tiles are selected,
to illustrate limitations.

A) SARD test frames (results/baseline-test, results/p5-head-test-f001): zero-shot at its 0.90-target
   lambda (0.250), head-only at its 0.95-target lambda (0.227), from results/metrics/p5_head_summary.json,
   no NMS. Found = any kept box with IoU >= 0.3; false boxes = one-to-one IoU >= 0.3 false positives
   (as p5_examples_best.py). Unit: frame (all its tiles).
B) HERIDAL 300 tiles (results/zeroshot-heridal-tiles300, results/p5-head-heridal): both at score 0.3,
   one-to-one at IoU >= 0.5, as p5_eval.py --stage forget (totals asserted against the stored
   `forgetting` tp/fp). Unit: tile.

Categories (head-only vs zero-shot, on found and false boxes): better / same / worse / mixed, as in
p5_examples_best.py. Person size = the box's shorter side in pixels at native resolution.

Selection:
  SARD, "hard for both": frames ranked by people missed by both models, then median shorter side of
    those people; at most one per 40-frame block; frames already shown on the other SARD sheets
    (p5-examples, -3thr, -best) are skipped so the scenes are new. Two frames.
  HERIDAL: one "hard for both" (most people missed by both) and one "fine-tuned misses" (most people
    zero-shot found and head-only missed); ties broken by how many of those people have no kept box
    near them (IoU < 0.1, a true miss rather than a loose box), then median shorter side, then tile id.
    Different source images. Source images judged by eye NOT to be natural terrain are skipped
    (NOT_NATURAL below; checked after a first run picked a park tile).
Output: results/figures/p5-terrain-limits.jpg
"""
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluate import iou, match_image
from p5_eval import FT, ZS, load_plain
from p5_examples import HEAD, TILE, draw_tile, load
from p5_examples_best import category, frame_no, wrap
from p5_visdrone_limits import _data_root, draw
from show_examples import legend_bar

SHOWN = {"gss300", "gss1337", "gss507", "gss510", "gss222", "gss1585", "gss1713"}  # other SARD sheets
NOT_NATURAL = {"train_ZRI_2061": "park: gravel path, bench, paved edge (tiles 163, 169, 173)"}
BLOCK, WIDTH, HTILE = 40, 5 * TILE, 640
FOOTER = ("Rescue-like terrain examples selected to illustrate limitations: people in deep shadow, under vegetation "
          "or among rocks are still missed. SARD rows at each model's calibrated threshold (IoU >= 0.3); HERIDAL rows "
          "at score 0.3 (IoU >= 0.5).")
ROW_NAMES = {"zs": "zero-shot", "ft": "head-only fine-tuned"}


def side(g):
    return min(g["bbox"][2:])


def med_side(gs):
    return statistics.median(side(g) for g in gs) if gs else 0


def any_hit(ds, gts, t=0.3):
    if not ds or not gts:
        return [False] * len(gts)
    ov = iou(np.array([d["bbox"] for d in ds]), np.array([g["bbox"] for g in gts]))
    return [bool((ov[:, j] >= t).any()) for j in range(len(gts))]


def report(name, unit, cats, sizes):
    print(f"{name}: {sum(cats.values())} {unit}; categories (head-only vs zero-shot):")
    for c in ("better", "same", "worse", "mixed"):
        print(f"  {c:6s} {cats[c]:4d}")
    print(f"  median person size, shorter side px:")
    for k in ("zs", "ft"):
        print(f"    {ROW_NAMES[k]}: " + "; ".join(f"{s} {med_side(v):.0f} (n={len(v)})" for s, v in sizes[k].items()))


def sard():
    op = json.loads(Path("results/metrics/p5_head_summary.json").read_text())["test"]["operating"]
    lam = {"zs": op["zs"]["no_nms"]["0.90"]["lambda"], "ft": op["ft"]["no_nms"]["0.95"]["lambda"]}
    runs = {"zs": load(Path("results/baseline-test")), "ft": load(Path("results/p5-head-test-f001"))}
    coco = json.loads(Path("data/manifests/sard/test.json").read_text())
    gts = defaultdict(list)
    for a in coco["annotations"]:
        gts[a["image_id"]].append(a)
    frames = defaultdict(list)
    for im in coco["images"]:
        frames[im["source_frame"]].append(im)
    font_box = ImageFont.load_default(size=22)

    def kept(k, i):
        return sorted([d for d in runs[k][1][i] if d["score"] >= lam[k]], key=lambda d: -d["score"])

    stats, cats, sizes = {}, Counter(), {k: {"found": [], "missed": []} for k in ("zs", "ft")}
    for f, ims in frames.items():
        s = {"both": []}
        for k in ("zs", "ft"):
            tot = [0, 0, 0]
            for im in ims:
                _, fd, n, fp = draw_tile(Image.new("RGB", (im["width"], im["height"])), kept(k, im["id"]), gts[im["id"]],
                                         font_box, any_box=True)
                tot = [tot[0] + fd, tot[1] + n, tot[2] + fp]
            s[k] = tot
        for im in ims:
            g = gts[im["id"]]
            hz, hf = any_hit(kept("zs", im["id"]), g), any_hit(kept("ft", im["id"]), g)
            for j, x in enumerate(g):
                if not x["iscrowd"]:
                    sizes["zs"]["found" if hz[j] else "missed"].append(x)
                    sizes["ft"]["found" if hf[j] else "missed"].append(x)
                    if not hz[j] and not hf[j]:
                        s["both"].append(x)
        cats[category(s["ft"][0] - s["zs"][0], s["ft"][2] - s["zs"][2])] += 1
        stats[f] = s
    assert sum(s["zs"][0] for s in stats.values()) == 509 and sum(s["ft"][0] for s in stats.values()) == 556
    report("SARD test", "frames", cats, sizes)

    ranked = sorted((f for f, s in stats.items() if s["both"] and f not in SHOWN),
                    key=lambda f: (-len(stats[f]["both"]), -med_side(stats[f]["both"]), frame_no(f)))
    picks, used = [], set()
    print("SARD 'hard for both' candidates (frame, block, missed by both / people, median shorter side px):")
    for f in ranked[:10]:
        b = (frame_no(f) - 1) // BLOCK
        take = len(picks) < 2 and b not in used
        if take:
            picks.append(f)
            used.add(b)
        print(f"  {f:8s} {b * BLOCK + 1}-{b * BLOCK + BLOCK}  {len(stats[f]['both'])}/{stats[f]['zs'][1]}  "
              f"{med_side(stats[f]['both']):.0f}{'  <- picked' if take else ''}")

    sections = []
    font, tfont = ImageFont.load_default(size=16), ImageFont.load_default(size=14)
    for f in picks:
        ims = sorted(frames[f], key=lambda im: im["id"])
        b = (frame_no(f) - 1) // BLOCK
        title = Image.new("RGB", (WIDTH, HEAD + 4), "black")
        tag_strip(title, "hard for both", f"SARD {f}: test block {b * BLOCK + 1}-{b * BLOCK + BLOCK}", font, tfont)
        parts = [title]
        for k in ("zs", "ft"):
            row = Image.new("RGB", (WIDTH, HEAD + TILE), "black")
            tot = [0, 0, 0]
            for i, im in enumerate(ims):
                img = Image.open(Path(runs[k][0]["data_root"]) / im["file_name"]).convert("RGB")
                tile, fd, n, fp = draw_tile(img, kept(k, im["id"]), gts[im["id"]], font_box, any_box=True)
                tot = [tot[0] + fd, tot[1] + n, tot[2] + fp]
                row.paste(tile, (TILE * i, HEAD))
            assert tot == stats[f][k]
            label = f"{ROW_NAMES[k]}: found {tot[0]}/{tot[1]}, false boxes {tot[2]}"
            ImageDraw.Draw(row).text((6, 3), label, fill="#d9d8d3", font=font)
            print(f"[hard for both] SARD {f} | {label}")
            parts.append(row)
        sections += parts
    return sections


def heridal():
    sp = {"zs": load_plain(ZS["heridal"]), "ft": load_plain(FT["heridal"])}
    stored = json.loads(Path("results/metrics/p5_head_summary.json").read_text())["forgetting"]["heridal"]
    per, cats, sizes = [], Counter(), {k: {"found": [], "missed": []} for k in ("zs", "ft")}
    tot = {k: [0, 0] for k in sp}
    for im in sp["ft"].images:
        g = sp["ft"].gts[im["id"]]
        people = [j for j, x in enumerate(g) if not x["iscrowd"]]
        r = {"im": im, "g": g, "people": people, "src": Path(im["source_image"]).stem}
        for k in sp:
            ds = [d for d in sp[k].dets[im["id"]] if d["score"] >= 0.3]
            labels, hit = match_image(ds, g, "iou50")
            r[k] = (ds, labels, hit, sum(hit[j] for j in people), labels.count("fp"))
            r[k + "_near"] = any_hit(ds, g, 0.1)
            tot[k][0] += r[k][3]
            tot[k][1] += r[k][4]
            for j in people:
                sizes[k]["found" if hit[j] else "missed"].append(g[j])
        r["both"] = [j for j in people if not r["zs"][2][j] and not r["ft"][2][j]]
        r["forget"] = [j for j in people if r["zs"][2][j] and not r["ft"][2][j]]
        r["both_true"] = sum(not r["zs_near"][j] and not r["ft_near"][j] for j in r["both"])
        r["forget_true"] = sum(not r["ft_near"][j] for j in r["forget"])
        cats[category(r["ft"][3] - r["zs"][3], r["ft"][4] - r["zs"][4])] += 1
        per.append(r)
    for k, key in (("zs", "zs_pr_at_0.3"), ("ft", "ft_pr_at_0.3")):
        assert tot[k] == [stored[key]["tp"], stored[key]["fp"]], (k, tot[k], stored[key])
    report("HERIDAL", "tiles", cats, sizes)

    picks, used = [], set()
    for key, tag in (("both", "hard for both"), ("forget", "fine-tuned misses")):
        ranked = sorted((r for r in per if r[key] and r["src"].split("_JPG")[0] not in NOT_NATURAL), key=lambda r: (-len(r[key]), -r[key + "_true"],
                                                                   -med_side([r["g"][j] for j in r[key]]), r["im"]["id"]))
        print(f"HERIDAL '{tag}' candidates (tile, source, count / people, no box near, median shorter side px):")
        n = 0
        for r in ranked[:8]:
            take = n == 0 and r["src"] not in used
            if take:
                picks.append((r, tag))
                used.add(r["src"])
                n += 1
            print(f"  {r['im']['id']:4d} {r['src'][:30]:30s} {len(r[key])}/{len(r['people'])}  {r[key + '_true']}  "
                  f"{med_side([r['g'][j] for j in r[key]]):.0f}{'  <- picked' if take else ''}")

    font, tfont, font_box = ImageFont.load_default(size=16), ImageFont.load_default(size=14), ImageFont.load_default(size=13)
    col = WIDTH // 2
    band = Image.new("RGB", (WIDTH, HEAD + 4 + 2 * (HEAD + HTILE)), "black")
    for c, (r, tag) in enumerate(picks):
        im, x0 = r["im"], c * col
        head = Image.new("RGB", (col, HEAD + 4), "black")
        tag_strip(head, tag, f"HERIDAL tile {im['id']}: {r['src'].split('_JPG')[0]}", font, tfont)
        band.paste(head, (x0, 0))
        y = HEAD + 4
        for k in ("zs", "ft"):
            ds, labels, hit, found, fp = r[k]
            img = Image.open(_data_root(sp[k]) / im["file_name"]).convert("RGB")
            draw(img, ds, labels, r["g"], hit, font_box)
            label = f"{ROW_NAMES[k]}: found {found}/{len(r['people'])}, false boxes {fp}"
            ImageDraw.Draw(band).text((x0 + 6, y + 3), label, fill="#d9d8d3", font=font)
            band.paste(img, (x0, y + HEAD))
            print(f"[{tag}] HERIDAL tile {im['id']} | {label}")
            y += HEAD + HTILE
    return [band]


def tag_strip(img, tag, text, font, tfont):
    dr = ImageDraw.Draw(img)
    tw = dr.textlength(tag, font=tfont)
    dr.rounded_rectangle([6, 5, 6 + tw + 12, 5 + 19], radius=4, fill="#3a3936")
    dr.text((12, 7), tag, fill="white", font=tfont)
    dr.text((6 + tw + 22, 6), text, fill="white", font=font)


def main():
    strips = sard() + heridal()
    cfont, font = ImageFont.load_default(size=13), ImageFont.load_default(size=16)
    lines = wrap(FOOTER, cfont, WIDTH - 12, ImageDraw.Draw(Image.new("RGB", (1, 1))))
    caption = Image.new("RGB", (WIDTH, 8 + 17 * len(lines)), "black")
    for i, line in enumerate(lines):
        ImageDraw.Draw(caption).text((6, 5 + 17 * i), line, fill="#d9d8d3", font=cfont)
    strips += [caption, legend_bar(WIDTH, font)]
    sheet = Image.new("RGB", (WIDTH, sum(s.height for s in strips)), "black")
    y = 0
    for s in strips:
        sheet.paste(s, (0, y))
        y += s.height
    out = Path("results/figures/p5-terrain-limits.jpg")
    sheet.save(out, quality=88)
    print(out, sheet.size, f"{out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()

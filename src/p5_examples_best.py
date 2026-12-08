"""'Where fine-tuning helps' example sheet, from saved test detections only (descriptive).

    python src/p5_examples_best.py

No inference and nothing chosen for the model or thresholds: zero-shot (results/baseline-test) at
its 0.90-target lambda (0.250) and head-only (results/p5-head-test-f001) at its 0.95-target lambda
(0.227), both from results/metrics/p5_head_summary.json, no NMS. Only the example frames are
selected, to illustrate where fine-tuning helps.

Per test frame (all its tiles): found = people with ANY kept box at IoU >= 0.3; false boxes =
one-to-one IoU >= 0.3 false positives (duplicates count), as in p5_examples.py --sheet 3thr.
Categories (head-only vs zero-shot):
  better: more found and no more false boxes, or same found and fewer false boxes
  worse:  fewer found and no fewer false boxes, or same found and more false boxes
  same:   same found and same false boxes
  mixed:  more found with more false boxes, or fewer found with fewer false boxes
Ranking among 'better': extra people found, then false boxes removed, then median person box side
(bigger people are easier to see at sheet size), then frame number. Top 4, at most one per
40-frame block. Output: results/figures/p5-examples-best.jpg
"""
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from p5_examples import HEAD, TILE, draw_tile, load
from show_examples import legend_bar

ROWS = [("zero-shot", Path("results/baseline-test"), "zs", "0.90"),
        ("head-only fine-tuned", Path("results/p5-head-test-f001"), "ft", "0.95")]
FOOTER = ("Example test frames selected to illustrate where fine-tuning helps. Across all 619 test people, the "
          "fine-tuned model finds 556 vs 509 for zero-shot, at a similar false-box rate. Matching IoU >= 0.3, no NMS. "
          "Descriptive reuse of saved test detections.")
N_PICK, BLOCK = 4, 40


def frame_no(f):
    return int(f.removeprefix("gss"))


def category(d_found, d_fp):
    if (d_found > 0 and d_fp <= 0) or (d_found == 0 and d_fp < 0):
        return "better"
    if (d_found < 0 and d_fp >= 0) or (d_found == 0 and d_fp > 0):
        return "worse"
    if d_found == 0 and d_fp == 0:
        return "same"
    return "mixed"


def wrap(text, font, width, draw):
    lines, cur = [], ""
    for w in text.split():
        t = f"{cur} {w}".strip()
        if draw.textlength(t, font=font) > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = t
    return lines + [cur]


def main():
    op = json.loads(Path("results/metrics/p5_head_summary.json").read_text())["test"]["operating"]
    lam = {key: op[key]["no_nms"][t]["lambda"] for _, _, key, t in ROWS}
    coco = json.loads(Path("data/manifests/sard/test.json").read_text())
    gts = defaultdict(list)
    for a in coco["annotations"]:
        gts[a["image_id"]].append(a)
    frames = defaultdict(list)
    for im in coco["images"]:
        frames[im["source_frame"]].append(im)
    loaded = {key: load(run) for _, run, key, _ in ROWS}

    def kept(key, image_id):
        return sorted([d for d in loaded[key][1][image_id] if d["score"] >= lam[key]], key=lambda d: -d["score"])

    font_box, font = ImageFont.load_default(size=22), ImageFont.load_default(size=16)
    stats = {}
    for f, ims in frames.items():
        s = {}
        for _, _, key, _ in ROWS:
            tot = [0, 0, 0]
            for im in ims:
                _, fd, n, fp = draw_tile(Image.new("RGB", (im["width"], im["height"])), kept(key, im["id"]), gts[im["id"]],
                                         font_box, any_box=True)
                tot = [tot[0] + fd, tot[1] + n, tot[2] + fp]
            s[key] = tot
        sides = [min(g["bbox"][2:]) for im in ims for g in gts[im["id"]] if not g["iscrowd"]]
        s["size"] = statistics.median(sides) if sides else 0
        s["cat"] = category(s["ft"][0] - s["zs"][0], s["ft"][2] - s["zs"][2])
        stats[f] = s

    cats = Counter(s["cat"] for s in stats.values())
    with_people = Counter(s["cat"] for s in stats.values() if s["zs"][1])
    print(f"{len(stats)} test frames ({sum(with_people.values())} with people):")
    for c in ("better", "same", "worse", "mixed"):
        print(f"  {c:6s} {cats[c]:4d}   (frames with people: {with_people[c]})")
    tot = {k: [sum(s[k][i] for s in stats.values()) for i in range(3)] for k in ("zs", "ft")}
    print(f"  check totals: zero-shot found {tot['zs'][0]}/{tot['zs'][1]}, false {tot['zs'][2]}; "
          f"head-only found {tot['ft'][0]}/{tot['ft'][1]}, false {tot['ft'][2]}")

    ranked = sorted((f for f, s in stats.items() if s["cat"] == "better"),
                    key=lambda f: (-(stats[f]["ft"][0] - stats[f]["zs"][0]), -(stats[f]["zs"][2] - stats[f]["ft"][2]),
                                   -stats[f]["size"], frame_no(f)))
    picks, used = [], set()
    for f in ranked:
        b = (frame_no(f) - 1) // BLOCK
        if b not in used:
            picks.append(f)
            used.add(b)
        if len(picks) == N_PICK:
            break
    print("top 'better' candidates (frame, block, +found, -false, median person side px):")
    for f in ranked[:12]:
        s = stats[f]
        b = (frame_no(f) - 1) // BLOCK
        print(f"  {f:8s} {b * BLOCK + 1}-{b * BLOCK + BLOCK}  +{s['ft'][0] - s['zs'][0]}  -{s['zs'][2] - s['ft'][2]}  "
              f"{s['size']:.0f}{'  <- picked' if f in picks else ''}")

    width = TILE * max(len(frames[f]) for f in picks)
    strips = []
    for f in picks:
        ims = sorted(frames[f], key=lambda im: im["id"])
        b = (frame_no(f) - 1) // BLOCK
        title = Image.new("RGB", (width, HEAD + 4), "black")
        ImageDraw.Draw(title).text((6, 6), f"{f}: test block {b * BLOCK + 1}-{b * BLOCK + BLOCK}", fill="white", font=font)
        strips.append(title)
        for name, _, key, _ in ROWS:
            cfg = loaded[key][0]
            row = Image.new("RGB", (width, HEAD + TILE), "black")
            tot = [0, 0, 0]
            for i, im in enumerate(ims):
                img = Image.open(Path(cfg["data_root"]) / im["file_name"]).convert("RGB")
                tile, fd, n, fp = draw_tile(img, kept(key, im["id"]), gts[im["id"]], font_box, any_box=True)
                tot = [tot[0] + fd, tot[1] + n, tot[2] + fp]
                row.paste(tile, (TILE * i, HEAD))
            assert tot == stats[f][key]
            label = f"{name}: found {tot[0]}/{tot[1]}, false boxes {tot[2]}"
            ImageDraw.Draw(row).text((6, 3), label, fill="#d9d8d3", font=font)
            print(f"{f} | {label}")
            strips.append(row)
    cfont = ImageFont.load_default(size=13)
    lines = wrap(FOOTER, cfont, width - 12, ImageDraw.Draw(Image.new("RGB", (1, 1))))
    caption = Image.new("RGB", (width, 8 + 17 * len(lines)), "black")
    for i, line in enumerate(lines):
        ImageDraw.Draw(caption).text((6, 5 + 17 * i), line, fill="#d9d8d3", font=cfont)
    strips += [caption, legend_bar(width, font)]
    sheet = Image.new("RGB", (width, sum(s.height for s in strips)), "black")
    y = 0
    for s in strips:
        sheet.paste(s, (0, y))
        y += s.height
    out = Path("results/figures/p5-examples-best.jpg")
    sheet.save(out, quality=88)
    print(out, sheet.size, f"{out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()

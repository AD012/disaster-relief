"""LoRA + head example sheets, from SAVED detections only (descriptive reuse of the single test scoring).

    python src/p5_lora_examples.py            # all five sheets
    python src/p5_lora_examples.py --sheet 3  # one sheet (1-5)

No inference, no re-scoring of test, nothing written outside results/figures/. Caches: LoRA + head
(results/p5-lora-test-f001, -visdrone; adapter sha256 checked against p5_lora_summary.json "frozen"),
head-only (results/p5-head-test-f001, -visdrone) and zero-shot (results/baseline-test). Thresholds are the
stored crc-frame lambdas: LoRA from p5_lora_summary.json "frozen", head-only and zero-shot from
p5_head_summary.json test.operating, each for the variant drawn (no NMS, or NMS 0.3 on both models).

SARD test frames (all tiles of a frame): found = person (ignore regions excluded) with ANY kept box at IoU >= 0.3
(the crc-frame rule behind the summary's found_any_box counts; the script asserts the totals); false box = one-to-one
IoU >= 0.3 false positive (duplicates count); missed = not found. Block = 40-frame test block.
VisDrone tiles: score 0.3, one-to-one IoU >= 0.5, exactly as the forgetting check (totals asserted against the
stored tp/fp). Colours as p5-examples-best.jpg: green found (score), red false box (score), yellow missed.

Sheets (selection rules are also printed in each caption):
 1 p5-lora-95-vs-90.jpg    LoRA 0.90 vs 0.95 target, no NMS; most extra people found at 0.95, one per block,
                           the 3 named blocks first.
 2 p5-lora-vs-zs-95.jpg    zero-shot vs LoRA at 0.95, NMS 0.3; LoRA finds every person zero-shot finds, ranked by
                           zero-shot's extra false boxes, one per block.
 3 p5-lora-vs-head-95.jpg  head-only vs LoRA at 0.95, no NMS; 2 frames where LoRA finds most people head-only misses,
                           2 the other way round.
 4 p5-lora-95-misses.jpg   LoRA at 0.95, no NMS; most missed people, one per block; each missed person's box size
                           and highest LoRA score (any cached box, floor 0.01, IoU >= 0.3).
 5 p5-lora-visdrone.jpg    head-only vs LoRA on VisDrone at score 0.3; most people LoRA finds that head-only misses,
                           one tile per sequence.
Ties: smaller opposite-direction count where relevant, then larger median person shorter side (easier to see at
sheet size), then frame / tile number.
"""
import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import p5_eval as P
from evaluate import iou, match_image
from p5_examples_best import category, wrap
from p5_visdrone_limits import draw as draw_vd, tile_stats as vd_stats, THR as VD_THR
from show_examples import legend_bar
from utils import load_config, under_root

LORA_SUMMARY, HEAD_SUMMARY = Path("results/metrics/p5_lora_summary.json"), Path("results/metrics/p5_head_summary.json")
RUNS = {"lora": "results/p5-lora-test-f001", "ft": P.FT["test"], "zs": P.ZS["test"]}
NAMES = {"lora": "LoRA + head", "ft": "head-only", "zs": "zero-shot"}
OUT = Path("results/figures")
TILE, PER_ROW, BLOCK = 320, 3, 40
GREY, WHITE = "#d9d8d3", "white"
PREFERRED = (481, 1561, 201)   # sheet 1: blocks 481-520, 1561-1600, 201-240
DESCR = "Descriptive reuse of the saved test detections (test scored once; nothing re-run)."


def font(n):
    return ImageFont.load_default(size=n)


def fno(f):
    return int(f.removeprefix("gss"))


def block_of(f):
    b = (fno(f) - 1) // BLOCK * BLOCK + 1
    return f"{b}-{b + BLOCK - 1}"


def side(g):
    return min(g["bbox"][2:])


# ---------- SARD test: per-frame counts at a model / variant / lambda ----------

class Frames:
    def __init__(self):
        lo, hd = json.loads(LORA_SUMMARY.read_text()), json.loads(HEAD_SUMMARY.read_text())
        self.lo = lo
        sha = lo["frozen"]["adapter_sha256"]
        for k in ("test", "visdrone"):
            got = json.loads((Path(f"results/p5-lora-{k}" + ("-f001" if k == "test" else "")) / "run.json").read_text())["adapter_sha256"]
            assert got == sha, (k, got, sha)
        hop = hd["test"]["operating"]
        self.lam = {("lora", v): {t: lo["frozen"]["lambda"][v][t] for t in ("0.90", "0.95")} for v in ("no_nms", "nms0.3")}
        for m in ("ft", "zs"):
            for v in ("no_nms", "nms0.3"):
                self.lam[(m, v)] = {t: hop[m][v][t]["lambda"] for t in ("0.90", "0.95")}
        self.sp = {}
        for m, run in RUNS.items():
            base = P.load(run)
            self.sp[(m, "no_nms")] = base
            self.sp[(m, "nms0.3")] = P.with_nms(base, P.TAU)
        self.root = {m: under_root(load_config(Path(run) / "config.yaml")["data_root"]) for m, run in RUNS.items()}
        ref = self.sp[("lora", "no_nms")]
        self.frames = defaultdict(list)
        for im in sorted(ref.images, key=lambda im: im["id"]):
            self.frames[im["source_frame"]].append(im)
        self.gts = ref.gts
        self.people = {im["id"]: [j for j, g in enumerate(self.gts[im["id"]]) if not g["iscrowd"]] for im in ref.images}
        self._cache = {}
        self.stored_people = lo["test"]["people"]

    def kept(self, m, v, lam, iid):
        return sorted([d for d in self.sp[(m, v)].dets[iid] if d["score"] >= lam], key=lambda d: -d["score"])

    def tile(self, m, v, lam, iid):
        """(found set of gt indices, false boxes, kept dets, one-to-one labels)."""
        key = (m, v, lam, iid)
        if key not in self._cache:
            ds, gts = self.kept(m, v, lam, iid), self.gts[iid]
            labels, _ = match_image(ds, gts, "iou30")
            found = set()
            if ds and gts:
                ov = iou(np.array([d["bbox"] for d in ds]), np.array([g["bbox"] for g in gts]))
                found = {j for j in self.people[iid] if (ov[:, j] >= 0.3).any()}
            self._cache[key] = (found, labels.count("fp"), ds, labels)
        return self._cache[key]

    def frame(self, m, v, lam, f):
        """{'found': {(iid, j)}, 'fp': n, 'n': people}"""
        found, fp, n = set(), 0, 0
        for im in self.frames[f]:
            fd, p, _, _ = self.tile(m, v, lam, im["id"])
            found |= {(im["id"], j) for j in fd}
            fp += p
            n += len(self.people[im["id"]])
        return {"found": found, "fp": fp, "n": n}

    def all_people(self, f):
        return {(im["id"], j) for im in self.frames[f] for j in self.people[im["id"]]}

    def med_side(self, f, which=None):
        ps = which if which is not None else self.all_people(f)
        return statistics.median(side(self.gts[i][j]) for i, j in ps) if ps else 0

    def check_totals(self, m, v, t):
        lam = self.lam[(m, v)][t]
        tot = sum(len(self.frame(m, v, lam, f)["found"]) for f in self.frames)
        stored = self.stored_people[v][t][m]
        assert stored["lambda"] == lam and tot == stored["found_any_box"], (m, v, t, tot, stored)
        return tot


def one_per_block(ranked, n, used=None):
    picks, used = [], set() if used is None else used
    for f in ranked:
        if block_of(f) not in used:
            picks.append(f)
            used.add(block_of(f))
        if len(picks) == n:
            break
    return picks


# ---------- drawing ----------

def draw_tile(img, ds, labels, gts, found, people, fbox, numbers=None):
    dr = ImageDraw.Draw(img)
    for j, g in enumerate(gts):
        if g["iscrowd"] or j not in found:
            x, y, w, h = g["bbox"]
            dr.rectangle([x, y, x + w, y + h], outline="grey" if g["iscrowd"] else "yellow", width=4)
            if numbers and j in numbers:
                lab = str(numbers[j])
                fn = font(34)
                tw = dr.textlength(lab, font=fn)
                ty = y + h + 2 if y + h + 40 < img.height else max(y - 40, 0)
                dr.text((min(x, img.width - tw - 2), ty), lab, fill="yellow", font=fn, stroke_width=3, stroke_fill="black")
    for d, lab in zip(ds, labels):
        if lab in ("tp", "fp"):
            c = "lime" if lab == "tp" else "red"
            x, y, w, h = d["bbox"]
            dr.rectangle([x, y, x + w, y + h], outline=c, width=4)
            dr.text((x + 2, max(y - 24, 0)), f"{d['score']:.2f}", fill=c, font=fbox, stroke_width=2, stroke_fill="black")
    return img.resize((TILE, TILE))


def plural(n, word):
    return f"{n} {word}" + ("" if n == 1 else "es" if word.endswith("x") else "s")


def counts_text(r):
    return f"found {len(r['found'])} of {r['n']}, {plural(r['fp'], 'false box')}"


def panel(F, f, m, v, lam, label, tag=None, numbers=None, ncols=None):
    """Frame panel: 2-line header (frame/block/model, counts) + its tiles in rows of PER_ROW."""
    ims = F.frames[f]
    ncols = ncols or min(len(ims), PER_ROW)
    rows = -(-len(ims) // PER_ROW)
    hh = 48
    p = Image.new("RGB", (ncols * TILE, hh + rows * TILE), "black")
    dr = ImageDraw.Draw(p)
    x = 6
    if tag:
        tw = dr.textlength(tag, font=font(14))
        dr.rounded_rectangle([x, 4, x + tw + 12, 23], radius=4, fill="#3a3936")
        dr.text((x + 6, 6), tag, fill=WHITE, font=font(14))
        x += tw + 20
    dr.text((x, 5), f"{f} · block {block_of(f)} · {label}", fill=WHITE, font=font(16))
    r = F.frame(m, v, lam, f)
    dr.text((6, 26), counts_text(r), fill=GREY, font=font(16))
    for i, im in enumerate(ims):
        fd, _, ds, labels = F.tile(m, v, lam, im["id"])
        img = Image.open(F.root[m] / im["file_name"]).convert("RGB")
        nums = {j: n for (iid, j), n in (numbers or {}).items() if iid == im["id"]}
        t = draw_tile(img, ds, labels, F.gts[im["id"]], fd, F.people[im["id"]], font(22), nums)
        p.paste(t, ((i % PER_ROW) * TILE, hh + (i // PER_ROW) * TILE))
    return p, r


def hstack(parts, gap=12):
    w = sum(p.width for p in parts) + gap * (len(parts) - 1)
    out = Image.new("RGB", (w, max(p.height for p in parts)), "black")
    x = 0
    for p in parts:
        out.paste(p, (x, 0))
        x += p.width + gap
    return out


def finish(strips, caption, name):
    width = max(s.width for s in strips)
    cf = font(13)
    lines = []
    for para in caption.split("\n"):
        lines += wrap(para, cf, width - 12, ImageDraw.Draw(Image.new("RGB", (1, 1))))
    cap = Image.new("RGB", (width, 10 + 17 * len(lines)), "black")
    for i, line in enumerate(lines):
        ImageDraw.Draw(cap).text((6, 5 + 17 * i), line, fill=GREY, font=cf)
    strips = strips + [cap, legend_bar(width, font(16))]
    sep = 10
    sheet = Image.new("RGB", (width, sum(s.height for s in strips) + sep * (len(strips) - 1)), "black")
    y = 0
    for s in strips:
        sheet.paste(s, (0, y))
        y += s.height + sep
    out = OUT / name
    sheet.save(out, quality=88)
    print(f"-> {out} {sheet.size} {out.stat().st_size / 1e6:.2f} MB")


def pair_sheet(F, picks, left, right, title, caption, name, tags=None):
    """picks: frames; left/right: (model, variant, target, label)."""
    rows, table = [], []
    for i, f in enumerate(picks):
        ncols = max(min(len(F.frames[g]), PER_ROW) for g in picks)
        parts, rec = [], [f, block_of(f)]
        for m, v, t, label in (left, right):
            lam = F.lam[(m, v)][t]
            p, r = panel(F, f, m, v, lam, f"{label} (threshold {lam:.4f})", tag=(tags[i] if tags and not parts else None), ncols=ncols)
            parts.append(p)
            rec.append((len(r["found"]), r["fp"], r["n"] - len(r["found"])))
        rows.append(hstack(parts))
        table.append(rec)
    head = Image.new("RGB", (max(r.width for r in rows), 30), "black")
    ImageDraw.Draw(head).text((6, 5), title, fill=WHITE, font=font(18))
    finish([head] + rows, caption, name)
    return table


def print_table(name, cols, table):
    print(f"\n{name}\n  frame     block      " + "   ".join(f"{c:>26}" for c in cols))
    for rec in table:
        print(f"  {rec[0]:9} {rec[1]:10} " + "   ".join(f"found {a:2d} / false {b:2d} / missed {c:2d}" for a, b, c in rec[2:]))


# ---------- sheets ----------

def sheet1(F):
    l90, l95 = F.lam[("lora", "no_nms")]["0.90"], F.lam[("lora", "no_nms")]["0.95"]
    gain, per_block = {}, Counter()
    for f in F.frames:
        a, b = F.frame("lora", "no_nms", l90, f), F.frame("lora", "no_nms", l95, f)
        gain[f] = (len(b["found"] - a["found"]), b["fp"] - a["fp"])
        per_block[block_of(f)] += gain[f][0]
    print("extra people found at 0.95 vs 0.90 (LoRA, no NMS), by block:",
          ", ".join(f"{b} +{n}" for b, n in per_block.most_common(8)), f"| total +{sum(per_block.values())}")
    rank = lambda fs: sorted(fs, key=lambda f: (-gain[f][0], gain[f][1], -F.med_side(f), fno(f)))
    pref = [f"{b}-{b + BLOCK - 1}" for b in PREFERRED]
    picks = []
    for b in pref:   # best frame of each preferred block
        c = rank([f for f in F.frames if block_of(f) == b and gain[f][0] > 0])
        if c:
            picks.append(c[0])
    picks += one_per_block(rank([f for f in F.frames if gain[f][0] > 0]), 4 - len(picks), {block_of(f) for f in picks})
    print("top candidates (frame, block, extra found, extra false boxes, median side):")
    for f in rank(F.frames)[:10]:
        print(f"  {f:8} {block_of(f):10} +{gain[f][0]} {gain[f][1]:+d} {F.med_side(f):.0f}{'  <- picked' if f in picks else ''}")
    cap = ("Selection rule: test frames ranked by the number of extra people LoRA + head finds at its 0.95-target "
           "threshold compared with its 0.90-target threshold (ties: fewer extra false boxes, then larger median person "
           "size, then frame number); at most one frame per 40-frame block; the best frame from each of blocks 481-520, "
           "1561-1600 and 201-240 first (where most of the gain is), then the best remaining frame from any other block. "
           f"Same model and detections in both columns, no NMS. Over all 619 test people: {F.check_totals('lora', 'no_nms', '0.90')} "
           f"found at 0.90 vs {F.check_totals('lora', 'no_nms', '0.95')} at 0.95. Found = some kept box with IoU >= 0.3. " + DESCR)
    t = pair_sheet(F, picks, ("lora", "no_nms", "0.90", "LoRA, 0.90 target"), ("lora", "no_nms", "0.95", "LoRA, 0.95 target"),
                   "Lowering the threshold finds more people (LoRA + head, 0.90 vs 0.95 target)", cap, "p5-lora-95-vs-90.jpg")
    print_table("Sheet 1: p5-lora-95-vs-90.jpg", ["LoRA 0.90", "LoRA 0.95"], t)


def sheet2(F):
    v = "nms0.3"
    lz, ll = F.lam[("zs", v)]["0.95"], F.lam[("lora", v)]["0.95"]
    sc = {}
    for f in F.frames:
        z, l = F.frame("zs", v, lz, f), F.frame("lora", v, ll, f)
        sc[f] = (z["found"] <= l["found"], z["fp"] - l["fp"], len(l["found"]) - len(z["found"]))
    ok = [f for f in F.frames if sc[f][0] and sc[f][1] > 0]
    ranked = sorted(ok, key=lambda f: (-sc[f][1], -F.med_side(f), fno(f)))
    picks = one_per_block(ranked, 4)
    print("top candidates (frame, block, extra zero-shot false boxes, LoRA extra found, median side):")
    for f in ranked[:10]:
        print(f"  {f:8} {block_of(f):10} {sc[f][1]:+d} {sc[f][2]:+d} {F.med_side(f):.0f}{'  <- picked' if f in picks else ''}")
    fz = sum(F.frame("zs", v, lz, f)["fp"] for f in F.frames)
    fl = sum(F.frame("lora", v, ll, f)["fp"] for f in F.frames)
    cap = ("Selection rule: test frames where LoRA + head finds every person zero-shot finds (same people, or more), ranked by "
           "how many more false boxes zero-shot has (ties: larger median person size, then frame number); at most one frame "
           "per 40-frame block. Both models at their own 0.95-target threshold for NMS 0.3 (zero-shot 0.1293, LoRA 0.1966), "
           f"NMS 0.3 applied to both. Over all 539 test tiles: found {F.check_totals('zs', v, '0.95')} vs "
           f"{F.check_totals('lora', v, '0.95')} of 619 people, false boxes {fz} vs {fl} (zero-shot vs LoRA). "
           "Found = some kept box with IoU >= 0.3; false box = unmatched in one-to-one matching at IoU >= 0.3. " + DESCR)
    t = pair_sheet(F, picks, ("zs", v, "0.95", "zero-shot, 0.95 target, NMS 0.3"), ("lora", v, "0.95", "LoRA, 0.95 target, NMS 0.3"),
                   "Same recall, far fewer false boxes (zero-shot vs LoRA + head, 0.95 target)", cap, "p5-lora-vs-zs-95.jpg")
    print_table("Sheet 2: p5-lora-vs-zs-95.jpg", ["zero-shot 0.95 NMS", "LoRA 0.95 NMS"], t)


def sheet3(F):
    v = "no_nms"
    lh, ll = F.lam[("ft", v)]["0.95"], F.lam[("lora", v)]["0.95"]
    st, cats, cats_p = {}, Counter(), Counter()
    for f in F.frames:
        h, l = F.frame("ft", v, lh, f), F.frame("lora", v, ll, f)
        st[f] = (l["found"] - h["found"], h["found"] - l["found"])
        c = category(len(l["found"]) - len(h["found"]), l["fp"] - h["fp"])
        cats[c] += 1
        cats_p[c] += bool(h["n"])
    print(f"LoRA vs head-only at 0.95, no NMS, {len(F.frames)} test frames (frames with people in brackets):")
    for c in ("better", "same", "worse", "mixed"):
        print(f"  LoRA {c:6s} {cats[c]:4d}  ({cats_p[c]})")
    found_cmp = Counter("more" if len(st[f][0]) > len(st[f][1]) else "fewer" if len(st[f][0]) < len(st[f][1])
                        else "same" if not st[f][0] else "swap" for f in F.frames)
    print("  found only (ignoring false boxes):", dict(found_cmp),
          f"| people LoRA-only {sum(len(a) for a, _ in st.values())}, head-only-only {sum(len(b) for _, b in st.values())}")
    key = lambda i: (lambda f: (-len(st[f][i]), len(st[f][1 - i]), -F.med_side(f, st[f][i]), fno(f)))
    lo_more = sorted([f for f in F.frames if st[f][0]], key=key(0))[:2]
    hd_more = sorted([f for f in F.frames if st[f][1] and f not in lo_more], key=key(1))[:2]
    for tag, fs, i in (("LoRA finds more", lo_more, 0), ("head-only finds more", hd_more, 1)):
        print(f"  {tag}: " + ", ".join(f"{f} ({block_of(f)}) {len(st[f][i])} vs {len(st[f][1 - i])}" for f in fs))
    for tag, i in (("LoRA-only", 0), ("head-only-only", 1)):
        print(f"  top '{tag}' candidates:", ", ".join(f"{f}:{len(st[f][i])}/{len(st[f][1 - i])}"
                                                    for f in sorted([f for f in F.frames if st[f][i]], key=key(i))[:6]))
    cap = ("Selection rule: the 2 test frames where LoRA + head finds the most people that head-only misses, and the 2 where "
           "head-only finds the most people that LoRA misses (ties: fewer people found the other way round, then larger "
           "median size of those people, then frame number). Both at their own 0.95-target threshold (head-only 0.2272, "
           f"LoRA 0.2058), no NMS. Overall they tie: {F.check_totals('ft', v, '0.95')} vs {F.check_totals('lora', v, '0.95')} "
           f"of 619 people found (head-only vs LoRA); frames where LoRA does better / same / worse / mixed on (found, false boxes): "
           f"{cats['better']} / {cats['same']} / {cats['worse']} / {cats['mixed']}. Found = some kept box with IoU >= 0.3. " + DESCR)
    t = pair_sheet(F, lo_more + hd_more, ("ft", v, "0.95", "head-only, 0.95 target"), ("lora", v, "0.95", "LoRA, 0.95 target"),
                   "Where LoRA + head and head-only differ (0.95 target, no NMS)", cap, "p5-lora-vs-head-95.jpg",
                   tags=["LoRA finds more"] * 2 + ["head-only finds more"] * 2)
    print_table("Sheet 3: p5-lora-vs-head-95.jpg", ["head-only 0.95", "LoRA 0.95"], t)


def sheet4(F):
    v, m = "no_nms", "lora"
    lam = F.lam[(m, v)]["0.95"]
    full = F.sp[(m, v)]
    missed = {}
    for f in F.frames:
        missed[f] = sorted(F.all_people(f) - F.frame(m, v, lam, f)["found"])
    allm = [p for ps in missed.values() for p in ps]
    assert len(allm) == F.stored_people[v]["0.95"][m]["missed_any_box"] == 61, len(allm)

    def best(iid, j):
        ds, g = full.dets[iid], F.gts[iid][j]
        if not ds:
            return None
        ov = iou(np.array([d["bbox"] for d in ds]), np.array([g["bbox"]]))[:, 0]
        s = [d["score"] for d, o in zip(ds, ov) if o >= 0.3]
        return max(s) if s else None

    info = {p: (F.gts[p[0]][p[1]]["bbox"], best(*p)) for p in allm}
    near = sum(1 for _, s in info.values() if s is not None and 0.10 <= s < lam)
    low = sum(1 for _, s in info.values() if s is None or s < 0.10)
    none = sum(1 for _, s in info.values() if s is None)
    ws, hs = [b[2] for b, _ in info.values()], [b[3] for b, _ in info.values()]
    print(f"61 missed people at LoRA 0.95 (no NMS): median box {statistics.median(ws):.0f} x {statistics.median(hs):.0f} px "
          f"(w x h), median shorter side {statistics.median(min(b[2], b[3]) for b, _ in info.values()):.0f} px, "
          f"median area {statistics.median(b[2] * b[3] for b, _ in info.values()):.0f} px²")
    print(f"  highest LoRA score (any cached box, IoU >= 0.3): 0.10-{lam} (near miss) {near}; below 0.10 {low} "
          f"(of which no box >= 0.01 at IoU >= 0.3: {none}); check {near + low} = 61")
    ranked = sorted([f for f in F.frames if missed[f]], key=lambda f: (-len(missed[f]), -F.med_side(f, missed[f]), fno(f)))
    picks = one_per_block(ranked, 4)
    print("top candidates (frame, block, missed, of people):")
    for f in ranked[:10]:
        print(f"  {f:8} {block_of(f):10} {len(missed[f])} / {len(F.all_people(f))}{'  <- picked' if f in picks else ''}")

    cells, table = [], []
    for f in picks:
        nums = {p: i + 1 for i, p in enumerate(missed[f])}
        p, r = panel(F, f, m, v, lam, f"LoRA, 0.95 target (threshold {lam:.4f})", numbers=nums, ncols=PER_ROW)
        lines = []
        for pp, i in nums.items():
            b, s = info[pp]
            lines.append(f"{i}: {b[2]:.0f} x {b[3]:.0f} px, best LoRA score " + (f"{s:.3f}" if s is not None else "none >= 0.01"))
        ft = font(14)
        note_lines = []
        for k in range(0, len(lines), 2):
            note_lines.append("    ".join(lines[k:k + 2]))
        note = Image.new("RGB", (p.width, 8 + 18 * (len(note_lines) + 1)), "black")
        nd = ImageDraw.Draw(note)
        nd.text((6, 3), "missed (yellow, numbered): box w x h, highest LoRA score at IoU >= 0.3:", fill=WHITE, font=ft)
        for k, line in enumerate(note_lines):
            nd.text((6, 21 + 18 * k), line, fill=GREY, font=ft)
        cell = Image.new("RGB", (p.width, p.height + note.height), "black")
        cell.paste(p, (0, 0))
        cell.paste(note, (0, p.height))
        cells.append(cell)
        table.append([f, block_of(f), (len(r["found"]), r["fp"], r["n"] - len(r["found"]))])
        for line in lines:
            print(f"    {f} {line}")
    grid_rows = [hstack(cells[i:i + 2], gap=16) for i in range(0, len(cells), 2)]
    head = Image.new("RGB", (max(g.width for g in grid_rows), 30), "black")
    ImageDraw.Draw(head).text((6, 5), "Still missed at the 0.95 target (LoRA + head, no NMS)", fill=WHITE, font=font(18))
    cap = ("Selection rule: the test frames with the most people LoRA + head misses at its 0.95-target threshold (0.2058, "
           "no NMS), at most one frame per 40-frame block (ties: larger median size of the missed people, then frame number). "
           f"Of all 619 test people, 61 are missed: median box {statistics.median(ws):.0f} x {statistics.median(hs):.0f} px; "
           f"{near} have a best LoRA score of 0.10-0.206 (near misses) and {low} below 0.10. Best score = highest score of any "
           "cached LoRA box (cache floor 0.01) with IoU >= 0.3 with the person. Found = some kept box with IoU >= 0.3. " + DESCR)
    finish([head] + grid_rows, cap, "p5-lora-95-misses.jpg")
    print_table("Sheet 4: p5-lora-95-misses.jpg", ["LoRA 0.95"], table)


def sheet5(F):
    sp = {"ft": P.load_plain(P.FT["visdrone"]), "lora": P.load_plain("results/p5-lora-visdrone")}
    ids = [im["id"] for im in sp["lora"].images]
    assert ids == [im["id"] for im in sp["ft"].images]
    stored = {"ft": json.loads(HEAD_SUMMARY.read_text())["forgetting"]["visdrone"]["ft_pr_at_0.3"],
              "lora": F.lo["forgetting"]["visdrone"]["lora_pr_at_0.3"]}
    per, tot = [], {k: [0, 0] for k in sp}
    for im in sp["lora"].images:
        gts = sp["lora"].gts[im["id"]]
        people = [j for j, g in enumerate(gts) if not g["iscrowd"]]
        r = {"im": im, "gts": gts, "people": people, "seq": Path(im["source_image"]).name.split("_")[0]}
        for k in sp:
            ds, labels, hit = vd_stats(sp[k], im)
            r[k] = (ds, labels, hit, sum(hit[j] for j in people), labels.count("fp"))
            tot[k][0] += r[k][3]
            tot[k][1] += r[k][4]
        r["gain"] = [j for j in people if r["lora"][2][j] and not r["ft"][2][j]]
        r["loss"] = [j for j in people if r["ft"][2][j] and not r["lora"][2][j]]
        per.append(r)
    for k in sp:
        assert tot[k] == [stored[k]["tp"], stored[k]["fp"]], (k, tot[k], stored[k])
    n = sum(len(r["people"]) for r in per)
    print(f"VisDrone 300 tiles, {n} people, score 0.3, IoU 0.5: head-only found {tot['ft'][0]}, false {tot['ft'][1]}; "
          f"LoRA found {tot['lora'][0]}, false {tot['lora'][1]} (match stored forgetting tp/fp)")
    msd = lambda r, js: statistics.median(side(r["gts"][j]) for j in js) if js else 0
    ranked = sorted([r for r in per if r["gain"]], key=lambda r: (-len(r["gain"]), len(r["loss"]), -msd(r, r["gain"]), r["im"]["id"]))
    picks, used = [], set()
    for r in ranked:
        if r["seq"] not in used:
            picks.append(r)
            used.add(r["seq"])
        if len(picks) == 4:
            break
    print("top candidates (tile, sequence, LoRA-only found, head-only-only found, median side of LoRA-only):")
    for r in ranked[:10]:
        print(f"  {r['im']['id']:4d} {r['seq']:14} {len(r['gain'])} {len(r['loss'])} {msd(r, r['gain']):.0f}"
              f"{'  <- picked' if any(r is p for p in picks) else ''}")
    T, HH = 640, 48
    cells, table = [], []
    for r in picks:
        im = r["im"]
        parts, rec = [], [im["id"], r["seq"]]
        for k, label in (("ft", "head-only"), ("lora", "LoRA + head")):
            ds, labels, hit, found, fp = r[k]
            c = Image.new("RGB", (T, HH + T), "black")
            dr = ImageDraw.Draw(c)
            dr.text((6, 5), f"tile {im['id']} · sequence {r['seq']} · {label}, score 0.3", fill=WHITE, font=font(16))
            dr.text((6, 26), f"found {found} of {len(r['people'])}, {plural(fp, 'false box')}", fill=GREY, font=font(16))
            img = Image.open(_root(sp[k]) / im["file_name"]).convert("RGB")
            c.paste(draw_vd(img, ds, labels, r["gts"], hit, font(13)), (0, HH))
            parts.append(c)
            rec.append((found, fp, len(r["people"]) - found))
        cells.append(hstack(parts))
        table.append(rec)
    rows = [hstack(cells[i:i + 2], gap=24) for i in range(0, 4, 2)]
    head = Image.new("RGB", (rows[0].width, 30), "black")
    ImageDraw.Draw(head).text((6, 5), "Less forgetting than head-only on VisDrone (head-only vs LoRA + head, score 0.3)",
                              fill=WHITE, font=font(18))
    fc = F.lo["forgetting_ci"]["visdrone"]["sequence"]["diff"]["AP50 LoRA-ft"]
    cap = ("Selection rule: VisDrone tiles ranked by the number of people LoRA + head finds that head-only misses (ties: fewer "
           "people found the other way round, then larger median size of those people, then tile id); one tile per VisDrone "
           "sequence. Both models at score 0.3 with one-to-one matching at IoU >= 0.5, as in the forgetting check; grey = "
           f"ignore region. On all 300 tiles ({n} people): head-only finds {tot['ft'][0]} with {tot['ft'][1]} false boxes, LoRA "
           f"{tot['lora'][0]} with {tot['lora'][1]}; AP50 0.457 vs 0.492 (paired difference {fc['point']:+.3f}, "
           f"[{fc['range'][0]:+.3f}, {fc['range'][1]:+.3f}] resampling sequences), still below zero-shot's 0.542. "
           "Descriptive reuse of the saved VisDrone detections.")
    finish([head] + rows, cap, "p5-lora-visdrone.jpg")
    print("\nSheet 5: p5-lora-visdrone.jpg\n  tile  sequence        head-only                        LoRA")
    for rec in table:
        print(f"  {rec[0]:4d}  {rec[1]:14} " + "   ".join(f"found {a:2d} / false {b:2d} / missed {c:2d}" for a, b, c in rec[2:]))


def _root(split):
    return under_root(load_config(split.run / "config.yaml")["data_root"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", type=int, choices=range(1, 6), action="append")
    sheets = ap.parse_args().sheet or [1, 2, 3, 4, 5]
    F = Frames()
    for s in sheets:
        print(f"\n===== sheet {s} =====")
        [sheet1, sheet2, sheet3, sheet4, sheet5][s - 1](F)


if __name__ == "__main__":
    main()

"""Cache detections from a fine-tuned adapter with the frozen Phase 2 harness (Phase 5 evaluation).

    DR_ROOT=... python src/p5_detect.py --config configs/p5_head_val_f001.yaml

Same as baseline.py (prompt "person.", scale 1.0, fp32, baseline.detect, same rounding and
COCO-results cache format), except the model is loaded through detector.Detector with
cfg["adapter"] (resolved under $DR_ROOT). The cache lands in results/<run_name>/cache/person_s1.json,
so evaluate.py, analyze.py and conformal.py read it unchanged. run.json also records the
adapter's SHA-256, the loader's key counts, and the SHA-256 of this script and its configs.
Existing caches are skipped. cfg["adapter"] may be a head.pt file (head-only) or a LoRA export directory
(adapter_config.json + LoRA weights + head.pt); a directory is hashed file by file.
"""
import argparse, hashlib, json, time
from pathlib import Path

from PIL import Image

from baseline import select_images, variant_name
from detector import Detector
from utils import load_config, set_seed, start_run, under_root

REPO = Path(__file__).resolve().parents[1]


def sha256(path):
    """SHA-256 of a file; for a directory (LoRA export), of the sorted 'relative path  file hash' lines."""
    path = Path(path)
    if path.is_dir():
        lines = "".join(f"{f.relative_to(path).as_posix()}  {sha256(f)}\n" for f in sorted(path.rglob("*")) if f.is_file())
        return hashlib.sha256(lines.encode()).hexdigest()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    assert cfg["prompts"] == ["person."] and cfg["scales"] == [1.0], "frozen settings only"

    set_seed(cfg["seed"])
    images = select_images(cfg)
    adapter = under_root(cfg["adapter"])
    det = Detector(adapter=adapter, floor=cfg["cache_threshold"], text_threshold=cfg["text_threshold"])
    info = det.adapter_info
    if info.get("unexpected") or info.get("head", {}).get("unexpected"):   # head.pt file, or head.pt inside a LoRA dir
        raise SystemExit(f"adapter has unexpected keys: {det.adapter_info}")
    run_dir = start_run(cfg, image_ids=[im["id"] for im in images], adapter_sha256=sha256(adapter),
                        adapter_info=det.adapter_info, data_root=str(under_root(cfg["data_root"])),
                        code_sha256={p: sha256(REPO / p) for p in ("src/p5_detect.py", "src/detector.py", "src/baseline.py")},
                        config_sha256=sha256(args.config))
    out_path = run_dir / "cache" / f"{variant_name('person.', 1.0)}.json"
    out_path.parent.mkdir(exist_ok=True)
    if out_path.exists():
        print(f"{out_path}: cached, skipping")
        return

    dets, t0 = [], time.perf_counter()
    root = under_root(cfg["data_root"])
    for i, im in enumerate(images, 1):
        for d in det.detect(Image.open(root / im["file_name"]).convert("RGB")):
            dets.append({"image_id": im["id"], "category_id": 1, **d})
        if i % 50 == 0 or i == len(images):
            print(f"{cfg['run_name']}: {i}/{len(images)} ({(time.perf_counter() - t0) / i:.2f} s/img)", flush=True)
    out_path.write_text(json.dumps([{k: d[k] for k in ("image_id", "category_id", "score", "bbox")} for d in dets]))
    (run_dir / "timings.json").write_text(json.dumps({"person_s1": round((time.perf_counter() - t0) / len(images), 3)}))


if __name__ == "__main__":
    main()

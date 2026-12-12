"""LoRA + head export round trip: detections from the in-memory model must equal, exactly, the
detections after src/train.py's export is reloaded through the src/detector.py adapter hook.

    python -m unittest tests.test_lora_roundtrip -v      (or: python -m unittest discover -s tests -v)

Trains nothing. Builds the configs/p5_lora.yaml model (PEFT LoRA on the decoder + head), exports it with
train.export, reloads it with Detector(adapter=...), and compares detections on 2 val tiles (never calib
or test), on the same device and through the same detect() path.
  1. untrained adapter (LoRA B = 0, pretrained head): before == after reload;
  2. control: LoRA B and the text projection nudged by fixed seeded noise (not training), so the
     adapter is no longer the identity: before == after reload, and both differ from case 1. This shows
     the round trip carries the real LoRA and head weights (case 1 alone would also pass if the hook
     silently dropped them).
Also checks the export holds BOTH adapter files and head.pt, and the hook reports a PEFT load with no
unexpected head keys. Loads the model about 4 times; a few minutes on the M2 Air.
"""
import gc, os, sys, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
os.chdir(ROOT)
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch

from detector import FROZEN, Detector
from test_adapter import val_tiles
from train import build, export
from utils import get_device, load_config

CONFIG = "configs/p5_lora.yaml"


def detect_in_memory(model, proc, images, device):
    """Detector.detect on an already-built model (same rounding and post-processing as the hook path)."""
    d = Detector.__new__(Detector)
    d.prompt, d.scale = FROZEN["prompt"], FROZEN["scale"]
    d.cfg = {"cache_threshold": FROZEN["cache_threshold"], "text_threshold": FROZEN["text_threshold"]}
    d.device, d.proc, d.model = device, proc, model.eval()
    return [d.detect(im) for im in images]


class LoraExportRoundTrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.images = val_tiles()
        cls.device = get_device()
        cls.cfg = load_config(CONFIG)
        assert cls.cfg["mode"] == "lora"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def round_trip(self, name, perturb):
        model, proc, head = build(self.cfg, self.device)
        if perturb:
            g = torch.Generator().manual_seed(0)
            with torch.no_grad():
                for n, p in sorted(model.named_parameters()):
                    if "lora_B" in n or "text_projection" in n:
                        p.add_((torch.randn(p.shape, generator=g) * 0.05).to(p.device))
        before = detect_in_memory(model, proc, self.images, self.device)
        path = Path(export(model, head, self.cfg, Path(self.tmp.name) / name, {"untrained": not perturb}))
        del model
        gc.collect()

        files = {f.name for f in path.iterdir()}
        self.assertIn("adapter_config.json", files)
        self.assertTrue(files & {"adapter_model.safetensors", "adapter_model.bin"}, files)
        self.assertIn("head.pt", files)

        det = Detector(adapter=path, device=self.device)
        after = [det.detect(im) for im in self.images]
        info = det.adapter_info
        del det
        gc.collect()
        self.assertEqual(info["type"], "peft")
        self.assertEqual(info["head"]["unexpected"], 0)
        self.assertGreater(info["head"]["loaded"], 0)
        self.assertTrue(any(before), "no detections on the test tiles; the comparison would be vacuous")
        self.assertEqual(after, before)
        return before

    def test_round_trip(self):
        untrained = self.round_trip("untrained", perturb=False)
        nudged = self.round_trip("nudged", perturb=True)
        self.assertNotEqual(nudged, untrained, "nudged adapter gave the same detections; control is vacuous")


if __name__ == "__main__":
    unittest.main(verbosity=2)

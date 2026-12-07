"""🔗 A Civitai workflow .zip dropped on Chain (or picked with 📂 Open): its biggest workflow opens, the others named."""
import json
import os
import tempfile
import zipfile
from pathlib import Path

import bee_backend

ROOT = Path(__file__).resolve().parents[2]
WF = {
    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux-2-klein-9b.safetensors"}},
    "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "a fox", "clip": ["9", 0]}},
    "3": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0], "negative": ["2", 0],
                                               "latent_image": ["4", 0], "seed": 1, "steps": 4, "cfg": 1,
                                               "sampler_name": "euler", "scheduler": "simple", "denoise": 1}},
    "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
    "5": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["9", 0]}},
    "6": {"class_type": "SaveImage", "inputs": {"images": ["5", 0]}},
}


def test_zip_opens_biggest():
    with tempfile.TemporaryDirectory() as d:
        z = os.path.join(d, "klein_workflows.zip")
        with zipfile.ZipFile(z, "w") as f:
            f.writestr("main.json", json.dumps(WF))
            f.writestr("tiny.json", json.dumps({"1": {"class_type": "Note", "inputs": {}}}))
        r = bee_backend.handle_quick("comfy_chain", {"path": z})
        assert r["steps"] and r["steps"][0]["type"] == "make"
        assert any("biggest (main.json)" in n and "tiny.json" in n for n in r["notes"])


def test_ui_accepts_zip():
    js = (ROOT / "app/renderer/flow.js").read_text()
    html = (ROOT / "app/renderer/index.html").read_text()
    assert "/\\.zip$/i.test(file.name)" in js and ".zip,application/zip" in html

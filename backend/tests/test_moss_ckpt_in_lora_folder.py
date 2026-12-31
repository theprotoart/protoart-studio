"""🧩 A MOSS-Image checkpoint saved in a LoRA folder (Mac: "Dirty Kromoss", 10 GB, in "Proto Studio Lora and base") is
listed as a model too, like FLUX.2 Klein and Qwen-Image files there."""
import json
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _fake_moss(path, size=3_200_000_000):
    head = {"model.diffusion_model.shared_block_modulation.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]},
            "model.diffusion_model.layers.0.proj.ffn_up_gate.weight": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [8, 16]}}
    raw = json.dumps(head).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw + b"\0" * 16)
        f.truncate(size)  # (sparse: no real 3 GB written)


def test_moss_checkpoint_in_a_lora_folder_is_a_model():
    import model_hub
    import paths
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "Dirty Kro mossMoss.safetensors"
        _fake_moss(f)
        saved = paths.LORAS_DIR, model_hub.MODEL_DIRS
        paths.LORAS_DIR, model_hub.MODEL_DIRS = Path(d), []
        try:
            found = model_hub._klein_in_lora_dirs(set())
        finally:
            paths.LORAS_DIR, model_hub.MODEL_DIRS = saved
        assert [m["family"] for m in found] == ["moss"], found
        spec = model_hub.local_to_spec(found[0])
        assert spec["moss"] and spec["moss_file"] == str(f) and "MOSS-Image" in spec["label"]

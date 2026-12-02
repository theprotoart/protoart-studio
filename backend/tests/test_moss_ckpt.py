"""🧩 Single-file MOSS-Image checkpoints (Civitai's "MOSS Image" checkpoints, ComfyUI's format, often fp8): the app
recognises them (not as SD 1.5), lists them as MOSS-Image models and converts them once to its MOSS-Image format
(moss_ckpt.py reads, moss_worker.convert writes: checked here end to end on a tiny MOSS-shaped checkpoint, with a
numpy stand-in for MLX)."""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import civitai  # noqa: E402
import model_hub  # noqa: E402
import moss_ckpt  # noqa: E402

HERE = Path(__file__).resolve().parent


def test_fp8_values():
    E, F = moss_ckpt.F8_E4M3, moss_ckpt.F8_E5M2
    assert (E[0x38], E[0x40], E[0x7E], E[0x01], E[0xB8]) == (1.0, 2.0, 448.0, 2 ** -9, -1.0)
    assert (F[0x3C], F[0x7B], F[0x01]) == (1.0, 57344.0, 2 ** -16)


def _file(keys, folder):
    head, off = {}, 0
    for k in keys:
        head[k] = {"dtype": "F32", "shape": [1], "data_offsets": [off, off + 4]}
        off += 4
    h = json.dumps(head).encode()
    p = Path(folder) / "juggernaut_moss_turbo_v1_fp8_scaled.safetensors"
    p.write_bytes(struct.pack("<Q", len(h)) + h + b"\0" * off)
    return p


def test_recognised_as_moss_not_sd15():
    keys = ["model.diffusion_model.shared_block_modulation.weight", "model.diffusion_model.layers.0.proj.ffn_up_gate.weight",
            "model.diffusion_model.video_embedder.weight"]
    assert model_hub._family_from_keys(keys) == "moss"
    assert model_hub._family_from_keys(["model.diffusion_model.input_blocks.0.0.weight"]) == "sd15"
    with tempfile.TemporaryDirectory() as d:
        info = model_hub.inspect_local(_file(keys, d))
        spec = model_hub.local_to_spec(info)
    assert info["family"] == "moss" and spec["moss"] and spec["engine"] == "mlx" and spec["moss_file"].endswith(".safetensors")
    assert spec["defaults"]["steps"] == 8 and spec["defaults"]["cfg"] == 1.0  # a Turbo checkpoint by its name
    e = (HERE.parent / "engine.py").read_text()
    assert "moss_ckpt.is_moss_keys(" in e and 'weights = self._moss_converted(spec["moss_file"], weights)' in e


def test_civitai_allows_it():
    info = civitai.describe({"type": "Checkpoint"}, {"baseModel": "MOSS Image", "files": [
        {"name": "juggernaut_moss_turbo_v1_fp8_scaled.safetensors", "primary": True, "sizeKB": 5e6}]})
    assert info["ok"] and any("MOSS-Image checkpoint" in n for n in info["notes"])


def test_plan_names_scales_and_fused_qkv():
    keys = ["model.diffusion_model.layers.0.proj.qkv.weight", "model.diffusion_model.layers.0.proj.qkv.scale_weight",
            "model.diffusion_model.time_embedding.2.weight", "model.diffusion_model.shared_block_modulation.weight",
            "scaled_fp8", "model.diffusion_model.rope.bands", "vae.decoder.x.weight"]
    pl = moss_ckpt.plan(keys)
    assert pl["layers.0.proj.k.weight"] == ("model.diffusion_model.layers.0.proj.qkv.weight",
                                           "model.diffusion_model.layers.0.proj.qkv.scale_weight", 1)
    assert "time_embedding.1.weight" in pl and "rope.bands" not in pl and not any("vae" in k or "scale" in k for k in pl)


def test_convert_end_to_end():
    r = subprocess.run([sys.executable, "-I", str(HERE / "moss_convert_dry.py")], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, (r.stdout + r.stderr)[-1500:]
    assert "every layer there" in r.stdout

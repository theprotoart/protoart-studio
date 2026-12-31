"""🧩 MOSS-Image checkpoints in ComfyUI's INT8 ConvRot format (Mac: "Dirty-MossV3-CONVROT8": "this checkpoint stores
weights as U8, which Protoart Studio can't read yet"). Weights are int8 times a per-row scale, stored rotated by a
regular Hadamard matrix in groups of 256; the U8 tensors are only ComfyUI's notes."""
import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _write(path, tensors):
    head, blobs, off = {}, [], 0
    for k, (dtype, arr) in tensors.items():
        b = arr.tobytes()
        head[k] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    raw = json.dumps(head).encode()
    Path(path).write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


def test_hadamard_is_orthogonal_and_undoes_itself():
    import moss_ckpt
    h = moss_ckpt.hadamard(256)
    assert np.allclose(h @ h, np.eye(256), atol=1e-5) and np.allclose(h, h.T)


def test_int8_convrot_weight_comes_back():
    import moss_ckpt
    rng = np.random.default_rng(0)
    w = rng.normal(0, 0.02, (24, 512)).astype(np.float32)
    w[3, 7] = 0.6  # (an outlier: what the rotation is for)
    h = moss_ckpt.hadamard(256)
    rot = (w.reshape(24, 2, 256) @ h.T).reshape(24, 512)
    scale = np.abs(rot).max(1, keepdims=True) / 127
    q = np.clip(np.round(rot / scale), -127, 127).astype(np.int8)
    note = np.frombuffer(json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}).encode(), np.uint8)
    att = np.frombuffer(b'{"attention": "comfy_kitchen_int8"}', np.uint8)
    p = "model.diffusion_model.layers.0."
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "m.safetensors"
        _write(f, {p + "proj.qkv.weight": ("I8", q), p + "proj.qkv.weight_scale": ("F32", scale.astype(np.float32)),
                   p + "proj.qkv.comfy_quant": ("U8", note), p + "comfy_attention.config": ("U8", att),
                   "model.diffusion_model.shared_block_modulation.weight": ("F32", np.zeros((6, 2), np.float32))})
        r = moss_ckpt.Reader(f)
        pl = moss_ckpt.plan(r.keys())
        assert not any("comfy_attention" in n for n in pl)  # (a note, not a weight)
        whole = np.concatenate([moss_ckpt.weight(r, *pl[f"layers.0.proj.{x}.weight"]) for x in "qkv"])
        assert np.abs(whole - w).max() < 0.01 and abs(whole[3, 7] - 0.6) < 0.01

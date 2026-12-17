"""🧩 Your own Qwen-Image 2.1 file: recognised (ComfyUI names, diffusers names, split files), the unreadable kinds
(NF4, GGUF) said plainly, and (where MLX is installed) a small made-up model converted into a reference copy's 4-bit
layout, with every layer matching the source within 4-bit rounding."""
import json
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import qwen21_ckpt as Q  # noqa: E402


def _write(path, tensors, prefix=""):
    """A safetensors file from {name: float32 array} (bf16) or (int8 array, row scale)."""
    header, blobs, off = {}, [], 0
    for k, v in tensors.items():
        if isinstance(v, tuple):  # ComfyUI int8: weight + weight_scale per row
            q, sc = v
            for kk, arr, dt in ((k, q.astype(np.int8), "I8"), (k.replace(".weight", ".weight_scale"), sc.astype(np.float32), "F32")):
                b = arr.tobytes()
                header[prefix + kk] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
                blobs.append(b); off += len(b)
            continue
        u = (np.ascontiguousarray(v, np.float32).view(np.uint32) >> 16).astype(np.uint16)
        b = u.tobytes()
        header[prefix + k] = {"dtype": "BF16", "shape": list(v.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b); off += len(b)
    h = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h))); f.write(h); f.write(b"".join(blobs))


def _model(rng, blocks=2, d=128):
    t = {"img_in.weight": rng.standard_normal((d, 64)), "txt_in.in_layer.weight": rng.standard_normal((d, 64)),
         "txt_in.text_norm.weight": rng.standard_normal((64,)), "modulation.1.weight": rng.standard_normal((d * 2, d)),
         "proj_out.weight": rng.standard_normal((64, d))}
    for b in range(blocks):
        for n in ("attn.to_q", "attn.to_k", "img_mlp.gate_layer"):
            t[f"transformer_blocks.{b}.{n}.weight"] = rng.standard_normal((d, d))
        t[f"transformer_blocks.{b}.attn.norm_q.weight"] = rng.standard_normal((d // 4,))
    return {k: v.astype(np.float32) * 0.05 for k, v in t.items()}


def test_detect_kinds():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        m = _model(rng)
        _write(d / "comfy.safetensors", m, "model.diffusion_model.")
        info = Q.detect_path(d / "comfy.safetensors")
        assert info and info["fmt"] == "qwen21" and info["blocks"] == 2
        half = list(m)
        (d / "tr").mkdir()
        _write(d / "tr" / "diffusion_pytorch_model-00001-of-00002.safetensors", {k: m[k] for k in half[:5]})
        _write(d / "tr" / "diffusion_pytorch_model-00002-of-00002.safetensors", {k: m[k] for k in half[5:]})
        assert len(Q.files_of(d / "tr" / "diffusion_pytorch_model-00001-of-00002.safetensors")) == 2
        assert Q.detect_path(d / "tr")["blocks"] == 2
        old = {"img_in.weight": m["img_in.weight"], "txt_in.weight": m["img_in.weight"],
               "transformer_blocks.0.img_mlp.net.0.proj.weight": m["img_in.weight"]}
        _write(d / "old.safetensors", old)
        assert Q.detect_path(d / "old.safetensors") is None  # (the older Qwen-Image)
        nf4 = dict(m)
        nf4["transformer_blocks.0.attn.to_q.weight.absmax"] = np.ones(4, np.float32)
        _write(d / "nf4.safetensors", nf4)
        assert "NF4" in Q.detect_path(d / "nf4.safetensors")["unreadable"]
        assert "GGUF" in Q.gguf_note("Qwen-Image-2.1-Uncensored-Q4_K_M.gguf")


def test_convert_small():
    try:
        import mlx.core as mx
    except Exception:
        return  # (the fast engine's Python only)
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        m = _model(rng)
        # the reference: the fast engine's names and layout, 4-bit where the real copy is (2-D weights)
        ref = d / "ref"
        (ref / "transformer").mkdir(parents=True)
        (ref / "text_encoder").mkdir()
        arrays = {}
        for k, v in m.items():
            name = k[:-len(".weight")].replace("modulation.", "modulation.layers.")
            if v.ndim == 2:
                q, s, b = mx.quantize(mx.array(v).astype(mx.bfloat16), group_size=64, bits=4)
                arrays[f"{name}.weight"], arrays[f"{name}.scales"], arrays[f"{name}.biases"] = q, s, b
            else:
                arrays[f"{name}.weight"] = mx.array(v).astype(mx.bfloat16)
        mx.save_safetensors(str(ref / "transformer" / "0.safetensors"), arrays)
        (ref / "transformer" / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "0.safetensors" for k in arrays}}))
        # the user's file: ComfyUI names, int8 with row scales for the blocks, bf16 for the rest
        src = {}
        for k, v in m.items():
            if k.startswith("transformer_blocks.") and v.ndim == 2:
                sc = np.abs(v).max(1) / 127.0
                src[k] = (np.round(v / sc[:, None]), sc)
            else:
                src[k] = v
        _write(d / "mine.safetensors", src, "model.diffusion_model.")
        r = Q.convert(str(d / "mine.safetensors"), str(ref), str(d / "out"), say=lambda *_: None)
        assert r["fmt"] == "qwen21"
        got = mx.load(str(d / "out" / "transformer" / "0.safetensors"))
        for k, v in m.items():
            name = k[:-len(".weight")].replace("modulation.", "modulation.layers.")
            if v.ndim == 2:
                w = mx.dequantize(got[f"{name}.weight"], got[f"{name}.scales"], got[f"{name}.biases"], group_size=64, bits=4)
                err = float(np.abs(np.array(w.astype(mx.float32)) - v).max())
                assert err < 0.25 * float(np.abs(v).max()), (k, err)
            else:
                assert np.allclose(np.array(got[f"{name}.weight"].astype(mx.float32)), v, atol=1e-3), k
        assert (d / "out" / "text_encoder").is_symlink() and (d / "out" / ".protoart-done").exists()


def test_app_sees_it():
    """Added as a file: the model list shows it as your Qwen-Image 2.1 file on the fast engine; a non-mflux repo with
    Qwen-Image 2.1 in its name isn't taken for a fast-engine copy."""
    import model_hub
    rng = np.random.default_rng(2)
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "Qwen-Image-2.1-Uncensored-bf16.safetensors"
        _write(f, _model(rng), "model.diffusion_model.")
        m = model_hub.inspect_local(str(f))
        assert m["family"] == "qwen21" and m["qwen21_own"]
        spec = model_hub.local_to_spec({k: m[k] for k in ("id", "path", "kind", "family", "label")})  # (as saved)
        assert spec["engine"] == "mlx" and spec["qwen21_file"] == str(f) and spec["defaults"]["steps"] == 40
        import file_add
        import klein_ckpt
        info = file_add.classify(klein_ckpt.read_header(f)[0], f.name, f.stat().st_size)
        assert info["family"] == "qwen21" and info["store"] == "models" and "4-bit copy" in info["note"]
    assert not model_hub._looks_mflux("chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized",
                                      {"comfyui/qwen-image-2.1-uncensored-bf16.safetensors": 1, "gguf/x-Q4_K_M.gguf": 1})
    assert model_hub._looks_mflux("mflux-community/qwen-image-2-1-mflux-q4", {"transformer/0.safetensors": 1})

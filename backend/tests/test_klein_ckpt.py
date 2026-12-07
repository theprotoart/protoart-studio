"""🧩 Your own FLUX.2 Klein checkpoint: a Klein 4B / 9B picture model in one file (BFL / ComfyUI names or diffusers
ones; bf16, fp8 or ComfyUI int8) is recognised, listed as a fast-engine model (in a models folder or a LoRA folder),
every layer of the fast engine's Klein is found in it (the fused q/k/v split in three, the last layer's halves
swapped), and its numbers are read back exactly (int8 × its row scale, fp8 through its table)."""
import json
import struct
import tempfile
from pathlib import Path

import numpy as np

import klein_ckpt as kc
import model_hub

# the fast engine's Klein 9B layer names (its 4-bit copy: mflux-community/flux2-klein-9b-mflux-q4)
TOP = ["context_embedder", "double_stream_modulation_img.linear", "double_stream_modulation_txt.linear",
       "norm_out.linear", "proj_out", "single_stream_modulation.linear", "time_guidance_embed.linear_1",
       "time_guidance_embed.linear_2", "x_embedder"]
DBL = ["attn.add_k_proj", "attn.add_q_proj", "attn.add_v_proj", "attn.norm_added_k", "attn.norm_added_q", "attn.norm_k",
       "attn.norm_q", "attn.to_add_out", "attn.to_k", "attn.to_out", "attn.to_q", "attn.to_v", "ff.linear_in",
       "ff.linear_out", "ff_context.linear_in", "ff_context.linear_out"]
SGL = ["attn.norm_k", "attn.norm_q", "attn.to_out", "attn.to_qkv_mlp_proj"]


def mflux_names(d=8, s=24):
    return TOP + [f"transformer_blocks.{b}.{n}" for b in range(d) for n in DBL] + \
        [f"single_transformer_blocks.{b}.{n}" for b in range(s) for n in SGL]


def bfl_header(d=8, s=24, dtype="I8"):
    h = {"__metadata__": {}}
    for n in ("img_in", "txt_in", "time_in.in_layer", "time_in.out_layer", "double_stream_modulation_img.lin",
              "double_stream_modulation_txt.lin", "single_stream_modulation.lin", "final_layer.adaLN_modulation.1",
              "final_layer.linear"):
        h[n + ".weight"] = {"dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 32]}
    for b in range(d):
        for n in ("img_attn.qkv", "img_attn.proj", "img_mlp.0", "img_mlp.2", "txt_attn.qkv", "txt_attn.proj", "txt_mlp.0", "txt_mlp.2"):
            h[f"double_blocks.{b}.{n}.weight"] = {"dtype": dtype, "shape": [6, 4], "data_offsets": [0, 24]}
        for n in ("img_attn.norm.query_norm", "img_attn.norm.key_norm", "txt_attn.norm.query_norm", "txt_attn.norm.key_norm"):
            h[f"double_blocks.{b}.{n}.scale"] = {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]}
    for b in range(s):
        for n in ("linear1", "linear2"):
            h[f"single_blocks.{b}.{n}.weight"] = {"dtype": dtype, "shape": [6, 4], "data_offsets": [0, 24]}
        for n in ("norm.query_norm", "norm.key_norm"):
            h[f"single_blocks.{b}.{n}.scale"] = {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]}
    return h


def test_detect_sizes_and_kinds():
    assert kc.detect(bfl_header()) == {"size": "9b", "fmt": "bfl", "dtype": "int8"}
    assert kc.detect(bfl_header(5, 20, "BF16"))["size"] == "4b"
    assert kc.detect(bfl_header(19, 38)) is None  # FLUX.1-sized: not Klein
    lora = {"__metadata__": {}, "diffusion_model.double_blocks.0.img_attn.qkv.lokr_w1": {"dtype": "BF16", "shape": [4, 4]}}
    assert kc.detect(lora) is None
    assert kc.looks_like_base("SNOFS_v1.4_Klein_9b_Base.safetensors") and not kc.looks_like_base("dare-merged-9b")


def test_every_layer_has_a_source():
    have = {k.rsplit(".", 1)[0] for k in bfl_header() if k != "__metadata__"}
    for name in mflux_names():
        src, suffix, part = kc.source_of(name)
        assert src in have, name
        assert suffix == ("scale" if "attn.norm_" in name else "weight")
    assert kc.source_of("transformer_blocks.3.attn.add_v_proj") == ("double_blocks.3.txt_attn.qkv", "weight", 2)
    assert kc.source_of("norm_out.linear")[2] == "swap"
    assert kc.source_of("transformer_blocks.0.attn.to_out", "diffusers")[0] == "transformer_blocks.0.attn.to_out.0"
    assert kc.source_of("time_guidance_embed.linear_1", "diffusers")[0] == "time_guidance_embed.timestep_embedder.linear_1"


def _write(path, tensors):
    head, blobs, off = {}, [], 0
    for k, (dt, shape, raw) in tensors.items():
        head[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    h = json.dumps(head).encode()
    Path(path).write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def test_numbers_read_back():
    w = np.array([[1, -2], [3, 4]], np.int8)
    sc = np.array([[0.5], [0.25]], np.float32)
    bf = np.array([1.5, -2.0], np.float32)
    bf16 = (bf.view(np.uint32) >> 16).astype(np.uint16)
    fp8 = np.array([0x38, 0xC0], np.uint8)  # e4m3: 1.0, -2.0
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "k.safetensors"
        _write(f, {"a.weight": ("I8", [2, 2], w.tobytes()), "a.weight_scale": ("F32", [2, 1], sc.tobytes()),
                   "b.scale": ("BF16", [2], bf16.tobytes()), "c.weight": ("F8_E4M3", [2], fp8.tobytes()),
                   "c.scale_weight": ("F32", [], np.array(3.0, np.float32).tobytes())})
        r = kc.Reader(f)
        assert np.allclose(r.weight("a"), [[0.5, -1.0], [0.75, 1.0]])
        assert np.allclose(r.weight("b", "scale"), [1.5, -2.0])
        assert np.allclose(r.weight("c"), [3.0, -6.0])
        r.close()


def test_listed_as_a_fast_engine_model():
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "my-klein-9b-base.safetensors"
        h = bfl_header()
        raw = json.dumps(h).encode()
        f.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 64)
        info = model_hub.inspect_local(f)
        assert info["family"] == "flux2" and info["klein"] == "9b"
        spec = model_hub.local_to_spec(info)
        assert spec["engine"] == "mlx" and spec["klein_file"] == str(f) and spec["mlx_base"] == "flux2-klein-9b"
        assert spec["defaults"]["steps"] == 28 and "file" not in spec  # (a "base" Klein: more steps)
        assert "FLUX.2 Klein 9B" in spec["label"]

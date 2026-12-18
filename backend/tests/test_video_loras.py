"""🎬 Video → LoRAs: your MiniMax-H3 LoRAs on the video model. A turbo one replaces the built-in speed-up, others go
on top at their strengths; files written with other names get a renamed copy; an adult LoRA with a picture: the clip
is checked, and an explicit one isn't saved."""
import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import video_loras as vl  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def _write(path, tensors, meta=None):
    head, blob, off = {}, b"", 0
    if meta:
        head["__metadata__"] = meta
    for k, arr in tensors.items():
        b = np.asarray(arr, np.float32).tobytes()
        head[k] = {"dtype": "F32", "shape": list(np.asarray(arr).shape), "data_offsets": [off, off + len(b)]}
        blob += b
        off += len(b)
    raw = json.dumps(head).encode()
    raw += b" " * (-len(raw) % 8)
    Path(path).write_bytes(struct.pack("<Q", len(raw)) + raw + blob)


def _read(path):
    data = Path(path).read_bytes()
    n = struct.unpack("<Q", data[:8])[0]
    head = json.loads(data[8:8 + n])
    out = {}
    for k, v in head.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        out[k] = np.frombuffer(data[8 + n + a:8 + n + b], np.float32).reshape(v["shape"])
    return out


def test_speed_names():
    for n in ("minimax_h3_dmad_full_dareties_v4_step600_comfy", "minimax_h3_turbo_4step_ema", "MiniMax H3 Turbo LoRas",
              "h3_lightning_8steps", "pdmd_h3"):
        assert vl.is_speed(n), n
    for n in ("MMH3 Mystic XXX", "cinematic_style_h3", "hyperreal_h3", "dmadness_style"):
        assert not vl.is_speed(n), n
    js = (ROOT / "app" / "renderer" / "video.js").read_text()
    assert "(?<![a-z])p?dm[ae]?d(?![a-z])" in js and "acc[-_ ]?lora" in js  # (the same words in the window)


def test_names_the_models_way():
    assert vl.model_key("diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight") == "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight"
    assert vl.model_key("transformer.blocks.3.mlp.fc1.lora_down.weight") == "diffusion_model.blocks.3.mlp.fc1.lora_A.weight"
    assert vl.model_key("model.diffusion_model.blocks.3.mlp.fc1.lora_up.weight") == "diffusion_model.blocks.3.mlp.fc1.lora_B.weight"
    assert vl.model_key("diffusion_model.blocks.3.mlp.fc1.alpha") == "diffusion_model.blocks.3.mlp.fc1.alpha"
    assert vl.model_key("__metadata__") is None and vl.model_key("some.other.weight") is None


def test_ready_uses_the_file_or_a_renamed_copy():
    with tempfile.TemporaryDirectory() as d:
        good = Path(d) / "good.safetensors"
        _write(good, {"diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": np.ones((2, 4)),
                      "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": np.ones((6, 2))})
        p, n = vl.ready(good, Path(d) / "cache")
        assert p == str(good) and n == 1
        other = Path(d) / "kohya.safetensors"
        a, b = np.arange(8).reshape(2, 4), np.arange(12).reshape(6, 2)
        _write(other, {"transformer.blocks.1.mlp.fc1.lora_down.weight": a, "transformer.blocks.1.mlp.fc1.lora_up.weight": b,
                       "transformer.blocks.1.mlp.fc1.alpha": np.array([2.0])}, meta={"ss_name": "x"})
        p, n = vl.ready(other, Path(d) / "cache")
        assert p != str(other) and n == 1 and Path(p).exists()
        t = _read(p)
        assert np.array_equal(t["diffusion_model.blocks.1.mlp.fc1.lora_A.weight"], a)
        assert np.array_equal(t["diffusion_model.blocks.1.mlp.fc1.lora_B.weight"], b)
        assert t["diffusion_model.blocks.1.mlp.fc1.alpha"][0] == 2.0
        assert vl.ready(other, Path(d) / "cache")[0] == p  # (made once)
        assert _read(other).keys() == {"transformer.blocks.1.mlp.fc1.lora_down.weight", "transformer.blocks.1.mlp.fc1.lora_up.weight",
                                       "transformer.blocks.1.mlp.fc1.alpha"}  # your file is unchanged


def test_adult_lora_with_a_picture_is_checked_not_refused():
    assert vl.is_adult({"name": "MMH3 Mystic XXX", "file": "/x/mmh3-mystic-xxx.safetensors"}, {})
    assert vl.is_adult({"name": "calm", "nsfw_auto": True}, {})
    assert vl.is_adult({"name": "calm"}, {"calm": True})
    assert vl.is_adult({"name": "MMH3 Mystic XXX"}, {"MMH3 Mystic XXX": False})  # (marking it safe doesn't undo this rule)
    assert not vl.is_adult({"name": "cinematic_style_h3", "file": "/x/cinematic.safetensors"}, {})
    eng = (ROOT / "backend" / "engine.py").read_text()
    assert "if pictures and vl.is_adult(row, marks):\n                self._video_check = True" in eng
    assert "self._check_clip(res[\"video\"])" in eng and 'self._swap_safeguard(Image.fromarray(' in eng
    assert 'pictures=bool(refs or refmods or first or last or (args.get("continue") or {}).get("refs")' in eng  # (🧬 RefMods count too)


def test_several_loras_sum_with_strengths():
    import h3_video as hv

    class W:
        def __init__(self, v, has=True):
            self.v, self.has = v, has

        def delta(self, prefix, x):
            return np.full(3, self.v) if self.has else None
    s = hv.SeveralLoras([(W(1.0), 1.0), (W(2.0), 0.5), (W(9.0, has=False), 1.0)])
    assert np.allclose(s.delta("blocks.0.attn.qkv_proj", None), [2.0, 2.0, 2.0])
    assert hv.LORA_HITS["layers"] == 1


def test_wired_up():
    eng = (ROOT / "backend" / "engine.py").read_text()
    hve = (ROOT / "backend" / "h3_video_engine.py").read_text()
    wk = (ROOT / "backend" / "h3_video_worker.py").read_text()
    civ = (ROOT / "backend" / "civitai.py").read_text()
    assert "loras=vloras, speed_lora=speed_lora" in eng and "def _video_loras(" in eng
    assert '"loras": [[str(p), float(w)] for p, w in (loras or [])]' in hve and 'f = {**f, "lora": str(speed_lora)}' in hve
    assert 'extra_loras=req.get("loras") or ()' in wk
    assert '("h3", None)' in civ
    import civitai
    assert civitai.family_of("MiniMax H3") == ("h3", None)


def test_kohya_block_names_reach_the_model():
    """🕺 The Pose Transfer LoRA is written kohya-style ("lora_unet_blocks_0_attn_qkv_proj"): its layers must reach the
    model's own names ("blocks.0.attn.qkv_proj"), or it is silently never used."""
    import video_loras
    assert video_loras.model_key("lora_unet_blocks_0_attn_qkv_proj.lora_down.weight") == \
        "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight"
    assert video_loras.model_key("lora_unet_blocks_49_mlp_fc2.lora_up.weight") == "diffusion_model.blocks.49.mlp.fc2.lora_B.weight"
    assert video_loras.model_key("lora_unet_blocks_7_attn_out_proj.alpha") == "diffusion_model.blocks.7.attn.out_proj.alpha"
    assert video_loras.model_key("diffusion_model.blocks.3.mlp.fc1.lora_A.weight") == "diffusion_model.blocks.3.mlp.fc1.lora_A.weight"

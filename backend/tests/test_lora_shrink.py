"""🗜 Shrink a LoRA: each layer cut to its strongest directions (plain SVD), the MOSS-Image mini turbo's trick."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _make(path, layout="kohya", rank=32, main=10.0, rest=0.3, alpha=None):
    import torch
    from safetensors.torch import save_file
    g = torch.Generator().manual_seed(1)
    d = {}
    for i in range(3):
        u = torch.randn(96, rank, generator=g)
        v = torch.randn(rank, 64, generator=g)
        s = torch.tensor([main] + [rest] * (rank - 1))
        if layout == "kohya":
            d[f"lora_unet_l{i}.lora_up.weight"] = (u * s).half()
            d[f"lora_unet_l{i}.lora_down.weight"] = v.half()
            d[f"lora_unet_l{i}.alpha"] = torch.tensor(float(alpha or rank))
        else:
            d[f"transformer.l{i}.lora_B.weight"] = (u * s).half()
            d[f"transformer.l{i}.lora_A.weight"] = v.half()
    save_file(d, str(path), metadata={"ss_base_model_version": "test"})


def _delta(path, base, layout="kohya"):
    from safetensors.torch import load_file
    t = load_file(str(path))
    if layout == "kohya":
        up, down = t[base + ".lora_up.weight"].float(), t[base + ".lora_down.weight"].float()
        a = float(t[base + ".alpha"]) if base + ".alpha" in t else down.shape[0]
        return up @ down * (a / down.shape[0])
    return t[base + ".lora_B.weight"].float() @ t[base + ".lora_A.weight"].float()


def test_shrink_keeps_most_and_is_exact_at_full_rank():
    import lora_merge
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "big.safetensors"
        _make(src, alpha=16)  # (an alpha that isn't the rank: its scale must be kept)
        r1 = lora_merge.shrink(src, Path(d) / "r1.safetensors", rank=1)
        assert r1["rank"] == 1 and r1["from_rank"] == 32 and 0.95 < r1["kept"] < 1 and r1["size_mb"] < r1["from_mb"] / 10
        full = lora_merge.shrink(src, Path(d) / "r32.safetensors", rank=32)
        assert full["kept"] > 0.9999
        a, b = _delta(src, "lora_unet_l0"), _delta(Path(d) / "r32.safetensors", "lora_unet_l0")
        assert float((a - b).norm() / a.norm()) < 2e-3
        a1 = _delta(Path(d) / "r1.safetensors", "lora_unet_l0")
        assert float((a - a1).norm() / a.norm()) < 0.25  # (rank 1 is close: most of it lies in one direction)


def test_peft_layout_kept_and_keep_share():
    import lora_merge
    from safetensors import safe_open
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "peft.safetensors"
        _make(src, layout="peft", rank=8, main=5, rest=1)
        r = lora_merge.shrink(src, Path(d) / "small.safetensors", rank=8, keep=0.5)
        with safe_open(str(Path(d) / "small.safetensors"), framework="pt") as f:
            keys, meta = list(f.keys()), f.metadata()
        assert all(k.startswith("transformer.l") and (".lora_A." in k or ".lora_B." in k) for k in keys)
        assert r["rank"] < 8 and meta["protoart_shrunk_from"] == "peft.safetensors" and meta["ss_base_model_version"] == "test"


def test_wired():
    root = Path(__file__).resolve().parents[2]
    bb = (root / "backend" / "bee_backend.py").read_text()
    assert 'if kind == "lora_shrink":' in bb and "def shrink_lora(a" in bb and '"lora_merge", "lora_shrink", "train_autocaption",' in bb
    assert 'if a.get("small_copy") and isinstance(res, dict) and res.get("path"):' in bb
    js = (root / "app" / "renderer" / "app.js").read_text()
    assert 'runJob("lora_shrink"' in js and "small_copy: true, small_rank:" in js
    html = (root / "app" / "renderer" / "index.html").read_text()
    assert "setTrainMode('shrink')" in html and 'v-model="train.small_copy"' in html

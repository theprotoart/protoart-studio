"""Checks the fast engine's 🌾 Steppe (steppe_mlx.py) against TensorForger's own PyTorch code (vendor/steppe) on this
Mac, with the real Steppe weights and random FLUX.2 latents. Run by “Check Steppe.command”.

  python check_steppe.py torch   (the app's Python: PyTorch; downloads Steppe once, saves inputs and output)
  python check_steppe.py mlx     (venv-mlx: the fast engine; compares)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "vendor"))
import paths  # noqa: E402

paths.apply_hub_cache()
OUT = Path.home() / ".protoartstudio" / "tmp" / "steppecheck"
REPO, FILE = "TensorForger/Steppe-Flux.2", "steppe_flux_2_200M_1step.safetensors"
H, W, SEED, HFF = 24, 32, 5, 0.9


def run_torch():
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download
    import steppe as ref
    OUT.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(REPO, FILE)
    up = ref.load_upscaler_file(path, dtype=torch.float32)
    rng = np.random.default_rng(1)
    src = rng.standard_normal((1, 32, H, W)).astype(np.float32)         # Steppe's own (unpacked, normalized) space
    noise = rng.standard_normal((1, 32, 1, 2 * H, 2 * W)).astype(np.float32)
    model = up.model
    hff, mask = ref.sampling.hff_inputs(HFF, torch.device("cpu"))
    s = torch.from_numpy(src)[:, :, None]
    settings = ref.UpscaleSettings(hff=HFF)
    res = ref.sampling.upscale_window(model, s, torch.from_numpy(noise), settings, lambda: None)
    np.savez(OUT / "ref.npz", src=src, noise=noise, out=res[:, :, 0].numpy(), weights_path=path)
    print("✓ reference made (PyTorch, float32)")


def run_mlx():
    import numpy as np
    import mlx.core as mx
    import steppe_mlx
    d = np.load(OUT / "ref.npz")
    worst = 0.0
    for dtype in (mx.float32, mx.float16):
        st = steppe_mlx.Steppe(str(d["weights_path"]), dtype=dtype)
        src = mx.array(d["src"]).transpose(0, 2, 3, 1)
        noise = mx.array(d["noise"][:, :, 0]).transpose(0, 2, 3, 1)
        cond = st.condition(1.0, HFF, 1.0)
        v = st.velocity(noise, src, cond).astype(mx.float32)
        out = steppe_mlx.bilinear2x(src.astype(mx.float32)) + st.residual_std * (noise - v)
        out = np.asarray(out).transpose(0, 3, 1, 2)
        ref = d["out"]
        err = float(np.abs(out - ref).mean() / (np.abs(ref).mean() + 1e-8))
        ok = err < (0.002 if dtype == mx.float32 else 0.02)
        worst = max(worst, err if dtype == mx.float32 else 0)
        print(f"{'✓' if ok else '✗'} {('float32' if dtype == mx.float32 else 'float16')}: {err * 100:.3f}% off")
    if worst < 0.002:
        import json
        (Path.home() / ".protoartstudio" / "fast_steppe_ok.json").write_text(json.dumps({"ok": True}))
        print("The fast engine's Steppe matches TensorForger's own code.")


if __name__ == "__main__":
    run_torch() if sys.argv[1:] == ["torch"] else run_mlx()

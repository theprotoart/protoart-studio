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
        # the reference ran in float32, where PyTorch's RMS norm epsilon is float32's (the app follows the files'
        # bfloat16, as Steppe itself loads them)
        st.cond_eps = float(np.finfo(np.float32).eps)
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
    whole_picture(str(d["weights_path"]))


# FLUX.2 VAE sources the app uses (FLUX.2 Klein 4B, FLUX 3 Klein), with the revisions engine.py pins
VAE_SOURCES = (("ar9av/FLUX.2-klein-4B-mflux-4bit", "86214a1c1caaea43b7c25b452b74ec08cd33d3e7", "flux2"),
               ("mflux-community/flux-3-image-klein-mflux-q4", "79c0034de040c460e9685bf0127f40af042a2abe", "flux3"))


def whole_picture(weights):
    """The app's own path (mlx_worker.Worker.steppe): only the VAE of a FLUX.2 Klein / FLUX 3 on this Mac, a picture
    in, the picture 2× out."""
    import numpy as np
    from PIL import Image
    from huggingface_hub import snapshot_download
    import mlx_worker
    src = None
    for repo, rev, fam in VAE_SOURCES:
        try:
            snapshot_download(repo, revision=rev, local_files_only=True, allow_patterns=["vae/*"])
            src = (repo, rev, fam)
            break
        except Exception:  # noqa: BLE001
            continue
    if src is None:
        print("– whole picture: skipped (neither FLUX.2 Klein 4B nor FLUX 3 Klein is on this Mac)")
        return
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:384, 0:512]
    pic = np.stack([xx / 2, yy / 1.5, 128 + 60 * np.sin(xx / 17.0)], -1) + rng.normal(0, 6, (384, 512, 3))
    inp, out = OUT / "picture.png", OUT / "steppe_2x.png"
    Image.fromarray(pic.clip(0, 255).astype("uint8")).save(inp)
    w = mlx_worker.Worker()
    w.steppe({"image": str(inp), "out": str(out), "times": 1, "file": weights, "hff": 0.9, "seed": 0,
              "vae_repo": src[0], "vae_family": src[2], "vae_revision": src[1]})
    res = np.asarray(Image.open(out).convert("RGB"), dtype=np.float32)
    small = np.asarray(Image.open(out).convert("RGB").resize((512, 384), Image.BICUBIC), dtype=np.float32)
    diff = float(np.abs(small - pic.clip(0, 255)).mean())
    ok = res.shape == (768, 1024, 3) and np.isfinite(res).all() and res.std() > 5 and diff < 25
    print(f"{'✓' if ok else '✗'} whole picture with {src[0].split('/')[1]}'s decoder: {res.shape[1]}×{res.shape[0]}, "
          f"{diff:.1f} levels from the original on average (saved: {out})")


if __name__ == "__main__":
    run_torch() if sys.argv[1:] == ["torch"] else run_mlx()

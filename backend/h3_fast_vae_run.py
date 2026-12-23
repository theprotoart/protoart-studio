"""🎬 Decode one clip's MiniMax H3 video latents with ⚡ Sol-H3-VAE or ✨ CrispVAE (h3_fast_vae.py), in its own process.

python h3_fast_vae_run.py <code dir> <weights> <latents .npz> <out .npy>
  latents: the clip's normalised video latents, key "video", (24, T, H, W)
  out: uint8 frames (F, 16H, 16W, 3), written as they are decoded
Progress lines on stdout: {"type": "progress", "step": n, "steps": m}, then {"type": "done", ...}.

The decoder itself is the CrispVAE authors' crispvae.py (GPL-3.0), downloaded on this Mac and imported from <code dir>;
it is not part of this app. This file only feeds it latents and saves what it returns.
"""
import json
import sys
import time


def out(**ev):
    print(json.dumps(ev), flush=True)


def main(code_dir, weights, latents, dest):
    import numpy as np
    import torch
    sys.path.insert(0, code_dir)
    import crispvae  # (downloaded, pinned, checked: h3_fast_vae.py)

    t = time.time()
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, dtype = None, None
    for dt in (torch.bfloat16, torch.float16):  # bf16 as its authors run it; fp16 where this Mac's GPU lacks bf16
        try:
            model = crispvae.load_crispvae(weights, device=dev, dtype=dt)
            probe = torch.zeros(1, 4, device=dev, dtype=dt) @ torch.zeros(4, 1, device=dev, dtype=dt)
            probe.cpu()
            dtype = dt
            break
        except (RuntimeError, TypeError) as e:
            model = None
            last = e
    if model is None:
        raise SystemExit(f"couldn't load the decoder on {dev}: {last}")
    z = np.load(latents)["video"].astype(np.float32)
    if z.ndim != 4 or z.shape[0] != 24:
        raise SystemExit(f"expected video latents (24, T, H, W), got {z.shape}")
    _, T, H, W = z.shape
    frames = model.n_frames(T, model.block, model.trim)
    buf = np.lib.format.open_memmap(dest, mode="w+", dtype=np.uint8, shape=(frames, 16 * H, 16 * W, 3))
    zt = torch.from_numpy(z)[None].to(dev)
    blocks = -(-T // model.block)
    done = 0
    with torch.no_grad():
        for f0, rgb in model.iter_decode(zt):
            u8 = (rgb.float().clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            buf[f0:f0 + u8.shape[0]] = u8
            done += 1
            out(type="progress", step=min(done, blocks), steps=blocks)
    buf.flush()
    peak = 0.0
    if dev == "mps":
        try:
            peak = torch.mps.driver_allocated_memory() / 1e9
        except Exception:  # noqa: BLE001
            pass
    out(type="done", frames=int(frames), seconds=round(time.time() - t, 1), device=dev, dtype=str(dtype).split(".")[-1],
        gpu_gb=round(peak, 2))


if __name__ == "__main__":
    main(*sys.argv[1:5])

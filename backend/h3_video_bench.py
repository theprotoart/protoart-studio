"""🎬 MiniMax-H3 video on this Mac, step 2: how long does one drawing step take?

Times one of the video model's 50 blocks on a full-size packed sequence (text | audio | video rows, built as the
real pipeline builds them) and multiplies by 50: the blocks are identical, so one block times 50 is one step
(PipeNetwork/minimax-h3-mlx measured that extrapolation within 1% of a real step). Inputs are random: this measures
time and memory, not pictures.

  python h3_video_bench.py <fl2va int8 file> <out.json> [WxH:seconds ...]

Runs with the fast engine's Python (MLX) on the INT8 file as downloaded (no 4-bit copy needed for timing).
The first run also reads the block from the drive and builds the GPU kernels; the second is the drawing alone."""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))

FPS, AUDIO_PER_S = 24, 40
ROPE_FRAMES = (1, 4, 4, 4, 4)


def frames_for(seconds):
    """Pixel frames for a clip, snapped up to 17n+5 (what the video decoder works in), and its latent frames."""
    n = max(1, int(round(seconds * FPS)))
    while n % 17 != 5:
        n += 1
    return n, (n - 5) // 17 * 5 + 2


def positions(ntext, latent_frames, rows, cols, audio):
    """(t, h, w) rotary coordinates of [text | audio (stereo, channel-major) | video] (packing.py of the Mac port)."""
    area = (rows * cols) ** 0.5

    def axis(n):
        left = (1 - n / area) / 2
        return (left + np.arange(n) * (n / area) / n) * 32

    hh, ww = np.meshgrid(axis(rows), axis(cols), indexing="ij")
    grid = np.stack([hh.ravel(), ww.ravel()], -1)
    text = np.zeros((ntext, 3))
    text[:, 0] = np.arange(ntext)
    sound = np.zeros((2 * audio, 3))
    sound[:, 0] = np.tile(ntext + np.arange(audio), 2)
    sound[:audio, 2], sound[audio:, 2] = grid[0, 1], grid[-1, 1]
    spans = np.array([5 / 3 * ROPE_FRAMES[i % 5] for i in range(latent_frames)])
    t = ntext + np.concatenate([[0], np.cumsum(spans[:-1])])
    video = np.zeros((latent_frames, rows * cols, 3))
    video[:, :, 0] = t[:, None]
    video[:, :, 1:] = grid[None]
    return np.concatenate([text, sound, video.reshape(-1, 3)]).astype(np.float32)


def attention_chunked(q, k, v, chunk):
    """Full attention, a slice of query rows at a time: one long GPU job can trip macOS's GPU watchdog."""
    import mlx.core as mx
    outs = []
    for a in range(0, q.shape[2], chunk):
        o = mx.fast.scaled_dot_product_attention(q[:, :, a:a + chunk], k, v, scale=q.shape[-1] ** -0.5)
        mx.eval(o)
        outs.append(o)
    out = mx.concatenate(outs, axis=2)
    return out.transpose(0, 2, 1, 3).reshape(q.shape[2], -1)


def block(w, core, b, x, angles, tab, segments, chunk):
    import mlx.core as mx
    from h3_image_mlx.dit import mlp, modulate, shifted
    t = {}
    s = time.perf_counter()
    h = shifted(core.norm(x, w[b + ".norm1.weight"]), tab[:, 1], tab[:, 0], segments)
    q, k, v = [core.heads(p, 128) for p in mx.split(w.linear(b + ".attn.qkv_proj", h), 3, -1)]
    q, k = core.norm(q, w[b + ".attn.q_norm.weight"]), core.norm(k, w[b + ".attn.k_norm.weight"])
    q, k = core.rope(q, angles), core.rope(k, angles)
    mx.eval(q, k, v)
    t["qkv"] = time.perf_counter() - s
    s = time.perf_counter()
    a = attention_chunked(q, k, v, chunk)
    t["attention"] = time.perf_counter() - s
    s = time.perf_counter()
    x = x + modulate(w.linear(b + ".attn.out_proj", a), tab[:, 2], segments)
    mx.eval(x)
    h = shifted(core.norm(x, w[b + ".norm2.weight"]), tab[:, 4], tab[:, 3], segments)
    parts = [mlp(w, b + ".mlp", h[i:i + 4096]) for i in range(0, h.shape[0], 4096)]  # rows are independent
    for p in parts:
        mx.eval(p)
    x = x + modulate(mx.concatenate(parts), tab[:, 5], segments)
    mx.eval(x)
    t["mlp"] = time.perf_counter() - s
    return x, t


def bench(path, width, height, seconds, ntext=80, chunk=2048):
    import mlx.core as mx
    from h3_image_mlx import core
    from h3_image_mlx.dit import curve_coordinates, precompute
    core.backend.set("portable")
    mx.set_cache_limit(256 << 20)
    rows, cols = height // 32, width // 32
    nframes, lat = frames_for(seconds)
    audio = int(round(nframes / FPS * AUDIO_PER_S))
    w = core.Weights(path, resident=True)  # the 2nd run reuses the block's weights: drawing time alone
    if "audio_patch_proj.weight" not in w.header:
        raise SystemExit("this isn't the H3 video model (no audio input)")
    angles = (mx.array(positions(ntext, lat, rows, cols, audio))[:, :, None] * w["rope.inv_freq"]).reshape(
        ntext + 2 * audio + lat * rows * cols, -1)
    n = angles.shape[0]
    tab = precompute(w, "blocks.0", curve_coordinates(w, [0.9]), 3, 6)[0]
    segments = [(0, ntext, 1), (ntext, ntext + 2 * audio, 2), (ntext + 2 * audio, n, 0)]
    rng = np.random.default_rng(0)
    x = mx.array(rng.standard_normal((n, 5376), dtype=np.float32)).astype(mx.bfloat16)
    mx.eval(x, angles, tab)
    mx.reset_peak_memory()
    runs = []
    for _ in range(2):  # the first run also compiles the GPU kernels
        s = time.perf_counter()
        y, parts = block(w, core, "blocks.0", x, angles, tab, segments, chunk)
        mx.eval(y)
        runs.append((time.perf_counter() - s, parts))
    secs, parts = runs[-1]
    first = runs[0][0]
    return {"size": f"{width}x{height}", "seconds": seconds, "frames": nframes, "latent_frames": lat,
            "rows": n, "block_s": round(secs, 2), "first_run_s": round(first, 2), "parts": {k: round(v, 2) for k, v in parts.items()},
            "step_min": round(secs * 50 / 60, 1), "eight_steps_h": round(secs * 50 * 8 / 3600, 2),
            "peak_gb": round(mx.get_peak_memory() / 1e9, 2)}


def main():
    path, dest = sys.argv[1], Path(sys.argv[2])
    asks = sys.argv[3:] or ["480x480:2", "480x480:5", "640x640:5", "768x768:5"]
    results = []
    for a in asks:
        size, secs = a.split(":")
        wd, ht = (int(v) for v in size.split("x"))
        print(f"timing {wd}x{ht}, {secs} s…", flush=True)
        try:
            r = bench(path, wd, ht, float(secs))
        except Exception as e:  # keep going: a bigger size may simply not fit
            r = {"size": size, "seconds": float(secs), "error": f"{type(e).__name__}: {e}"}
        print(json.dumps(r), flush=True)
        results.append(r)
        dest.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

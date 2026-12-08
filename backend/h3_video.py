"""🎬 MiniMax-H3 video (FL2VA: text to video with sound) on Apple Silicon: the three stages, MLX side.

Run by h3_video_worker.py with the fast engine's Python, one stage per process (each hands its memory back):
  text  the prompt through the 32B prompt reader MiniMax-H3-Image already has (the same file, byte for byte), up to
        layer 50 of 64: H3 video reads the hidden state after layer 50, before any norm.
  dit   the 33B video model, streamed one block at a time (h3-image-mlx's loop: the video checkpoint has the same 50
        blocks), over one packed sequence [text | audio (stereo) | video], video and audio on their own schedules
        (shift 12 and 3) from one forward per step; the 8-step turbo LoRA beside the INT8 weights.
  vae   the video decoder (vendor/h3_video_mlx/video_vae.py, streamed) and the audio decoder (BigVGAN, 0.6 GB).

Packing and schedules follow PipeNetwork/minimax-h3-mlx (Apache-2.0); positions checked against its packing.py."""
import json
import re
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

FPS, AUDIO_PER_S, SAMPLE_RATE = 24, 40, 32000
ROPE_FRAMES = (1, 4, 4, 4, 4)
TEXT_LAYER = 50
SHIFT_VIDEO, SHIFT_AUDIO = 12.0, 3.0
# ➕ Continue a clip: the previous clip's last 7 latent frames (22 frames, ~0.9 s: one 1-frame and four 4-frame steps of
# ROPE_FRAMES, then a 1 and a 4, so the new clip's first 7 sit on the same rhythm) and the sound over the same time are
# put at the start of the new clip and held there while the rest is drawn: the motion and the sound carry on.
HOLD_LATENTS, HOLD_FRAMES = 7, 22
HOLD_AUDIO = int(round(HOLD_FRAMES / 24 * 40))  # audio rows per channel (40 a second)
REF_T = 0.999  # reference pictures are noised to this time and held there (diffusers: keyframe_noise_aug)


# ------------------------------------------------------------------------------------------------- geometry
def frames_for(seconds):
    """Pixel frames for a clip, snapped up to 17n+5 (what the video decoder works in), and its latent frames."""
    n = max(1, int(round(seconds * FPS)))
    while n % 17 != 5:
        n += 1
    return n, (n - 5) // 17 * 5 + 2


def audio_latents(nframes):
    return int(round(nframes / FPS * AUDIO_PER_S))


def _grid(rows, cols):
    """One frame's (h, w) rotary coordinates: aspect-normalized, centred, scaled by 32."""
    area = (rows * cols) ** 0.5

    def axis(n):
        left = (1 - n / area) / 2
        return (left + np.arange(n) * (n / area) / n) * 32

    hh, ww = np.meshgrid(axis(rows), axis(cols), indexing="ij")
    return np.stack([hh.ravel(), ww.ravel()], -1)


def positions(ntext, latent_frames, rows, cols, audio, refs=(), anchors=None):
    """(t, h, w) rotary coordinates of [text | pictures | audio (stereo, channel-major) | video].

    Reference pictures (Ref2VA; `refs`: each one's (rows, cols) of patches) are one frame at their own size and take
    one integer slot of the shared clock each; the generated audio and video start where they end (diffusers'
    build_ref2va_packed_sequence). Keyframes (FL2VA; `anchors`: "first" / "last" per picture) are pictures on the
    clip's own grid, placed at the time of the first or the last generated frame, and don't move the clock (diffusers'
    build_packed_sequence). Both together (⭐ references and 🖼 a start / 🏁 end picture; `anchors` None for each
    reference): the references take their slots first, and the keyframes sit at the first / last frame of the clip
    that starts after them."""
    grid = _grid(rows, cols)
    spans = np.array([5 / 3 * ROPE_FRAMES[i % 5] for i in range(latent_frames)])
    text = np.zeros((ntext, 3))
    text[:, 0] = np.arange(ntext)
    parts = [text]
    kinds = list(anchors) if anchors else [None] * len(refs)
    plain = sum(1 for a in kinds if a is None)
    origin = ntext + plain
    slot = 0
    for i, (h, w) in enumerate(refs):
        r = np.zeros((h * w, 3))
        if kinds[i]:
            if (h, w) != (rows, cols):
                raise ValueError("a keyframe must be the clip's own size")
            r[:, 0] = origin if kinds[i] == "first" else origin + spans.sum() - 5 / 3
        else:
            r[:, 0] = ntext + slot
            slot += 1
        r[:, 1:] = _grid(h, w)
        parts.append(r)
    sound = np.zeros((2 * audio, 3))
    sound[:, 0] = np.tile(origin + np.arange(audio), 2)
    sound[:audio, 2], sound[audio:, 2] = grid[0, 1], grid[-1, 1]
    t = origin + np.concatenate([[0], np.cumsum(spans[:-1])])
    video = np.zeros((latent_frames, rows * cols, 3))
    video[:, :, 0] = t[:, None]
    video[:, :, 1:] = grid[None]
    return np.concatenate(parts + [sound, video.reshape(-1, 3)]).astype(np.float32)


def segments(tags, ref_rows, audio, video_rows):
    """Which modulation row each run of the packed sequence takes: 0 video, 1 text, 2 audio, 3 reference.
    Text rows go by their tags (a reference's vision block inside the prompt is tagged video, 0)."""
    tags = np.asarray(tags, int)
    ntext = len(tags)
    cuts = np.r_[0, np.flatnonzero(np.diff(tags)) + 1, ntext]
    out = [(int(a), int(b), int(tags[a])) for a, b in zip(cuts[:-1], cuts[1:])]
    at = ntext
    for n in ref_rows:
        out.append((at, at + n, 3))
        at += n
    out += [(at, at + 2 * audio, 2), (at + 2 * audio, at + 2 * audio + video_rows, 0)]
    return out


def sigmas(steps, shift, subset=None):
    """linspace(1, 0, steps+1) with the flow shift s*x / (1 + (s-1)*x), in float32 as the reference builds it.
    subset (points, picks): the schedule a few-step adapter was distilled on instead, e.g. ⚡ 3 steps: TaoMate's
    points 0, 16, 33, 49 of the 50-point grid linspace(1, 0, 50) (video 1, .96117, .85333, 0 at shift 12)."""
    if subset:
        points, picks = subset
        base = np.linspace(1, 0, int(points), dtype=np.float32)[list(picks)]
    else:
        base = np.linspace(1, 0, steps + 1, dtype=np.float32)
    s = np.float32(shift)
    return (s * base / (np.float32(1) + np.float32(shift - 1) * base)).astype(np.float32)


# ⚡ 3 steps: TaoLiveAIGC's TaoMate-H3 3-step adapter (Kijai's rank-19 ComfyUI copy), run on the schedule it was
# distilled on (as found by Phosphene, MIT: github.com/mrbizarro/phosphene, docs/H3_ENGINE.md).
SCHEDULES = {"fast3": (50, (0, 16, 33, 49))}


def schedule(name, steps):
    """-> (steps, subset) for a named schedule; anything else: the even grid of `steps`."""
    sub = SCHEDULES.get(name or "")
    return (len(sub[1]) - 1, sub) if sub else (int(steps), None)


# ------------------------------------------------------------------------------------------------- H3-Tiny
# H3-Tiny (fuyi25/minimax-h3-tiny, code Apache-2.0; weights under the MiniMax H3 Community License) prunes MiniMax-H3 to
# 42 blocks. Its ComfyUI files use the same keys and INT8 ConvRot format as Comfy-Org's. The few-step file differs in
# one place: each block's modulation comes from two times, the step's t and its endpoint r (the next point of the grid),
# through the time embedders and rank-8 AdaLN factors, so it can't be tabulated over t alone (no adaln_t_table). These
# follow its comfyui/__init__.py and scripts/convert_comfyui.py.
def block_names(keys):
    """The DiT blocks a checkpoint holds, in order (blocks.0 … blocks.N-1)."""
    n = {int(k.split(".")[1]) for k in keys if k.startswith("blocks.") and k.split(".")[1].isdigit()}
    if not n or n != set(range(len(n))):
        raise ValueError(f"the video model's blocks aren't numbered 0..N-1 ({sorted(n)[:5]}…)")
    return [f"blocks.{i}" for i in range(len(n))]


def is_fewstep(keys):
    return "r_time_embedder.proj_in.weight" in keys


def fewstep_times(sv, sa):
    """Per step: (t, r) for the video (and text) rows and for the audio rows; t = 1 - sigma, r = the next grid point."""
    sv, sa = np.asarray(sv, np.float64), np.asarray(sa, np.float64)
    return 1 - sv[:-1], 1 - sv[1:], 1 - sa[:-1], 1 - sa[1:]


def time_embedding(get, prefix, t):
    """ComfyUI's MiniMax-H3 TimeEmbedder: sinusoid [cos | sin] of t (0..1), proj_in, SiLU, proj_out."""
    w1, b1 = get(prefix + ".proj_in.weight").astype(np.float64), get(prefix + ".proj_in.bias").astype(np.float64)
    w2, b2 = get(prefix + ".proj_out.weight").astype(np.float64), get(prefix + ".proj_out.bias").astype(np.float64)
    half = w1.shape[1] // 2
    freqs = np.exp(-np.log(10000.0) * np.arange(half, dtype=np.float64) / half)
    args = np.asarray(t, np.float64)[:, None] * freqs[None]
    emb = np.concatenate([np.cos(args), np.sin(args)], -1)
    h = emb @ w1.T + b1
    return (h / (1 + np.exp(-h))) @ w2.T + b2


def fewstep_acts(get, t, r):
    """AdaLN input of each step: silu(emb(t) + emb_r(r - t))."""
    t, r = np.asarray(t, np.float64), np.asarray(r, np.float64)
    e = time_embedding(get, "time_embedder", t) + time_embedding(get, "r_time_embedder", r - t)
    return e / (1 + np.exp(-e))


def adaln_mods(get, keys, prefix, acts, modalities, parts):
    """Modulation (steps, modalities, parts, hidden) from AdaLN inputs: rank-r factors (linear_1, linear_2) or one
    dense projection (linear)."""
    p = prefix + ".adaln_proj."
    if p + "linear_1.weight" in keys:
        h = acts @ get(p + "linear_1.weight").astype(np.float64).T + get(p + "linear_1.bias")
        y = h @ get(p + "linear_2.weight").astype(np.float64).T + get(p + "linear_2.bias")
    else:
        y = acts @ get(p + "linear.weight").astype(np.float64).T + get(p + "linear.bias")
    return y.reshape(len(acts), modalities, parts, -1)


def patchify(latent):
    """(24, F, H, W) -> rows (F*H/2*W/2, 96): frame-major, then row-major; features (channel, dy, dx)."""
    c, f, h, w = latent.shape
    return latent.reshape(c, f, h // 2, 2, w // 2, 2).transpose(1, 2, 4, 0, 3, 5).reshape(-1, c * 4)


def unpatchify(rows, f, h, w, c=24):
    return rows.reshape(f, h // 2, w // 2, c, 2, 2).transpose(3, 0, 1, 4, 2, 5).reshape(c, f, h, w)


# ------------------------------------------------------------------------------------------------- 1. prompt
def encode_prompt(text_file, tokenizer, prompt, layer=TEXT_LAYER):
    """The 32B reader's hidden state after `layer` layers (pre-norm), one prompt, no chat template (as H3 reads it)."""
    import mlx.core as mx
    import h3_platos_worker as pw
    core, w, lm, n = pw.model(text_file)
    ids = pw.tokenize(tokenizer, [prompt])[0]
    x = pw.states(core, w, lm, n, [ids], [layer])[layer][0]
    return mx.array(x).astype(mx.bfloat16)


class _Labels:
    """h3-image-mlx's vision presentation labels a picture "Picture i: "; MiniMax-H3 video's Ref2VA labels it
    "<Picture i>: " (diffusers MiniMaxH3Ref2VATextEncoderStep), and its prompts name it <Picture i>."""

    def __init__(self, tok):
        self.tok = tok

    def encode(self, text, **kw):
        m = re.fullmatch(r"Picture (\d+): ", text)
        return self.tok.encode(f"<Picture {m[1]}>: " if m else text, **kw)


def ref_label(text):
    """What _Labels sends to the tokenizer (tested without MLX)."""
    m = re.fullmatch(r"Picture (\d+): ", text)
    return f"<Picture {m[1]}>: " if m else text


def encode_prompt_refs(text_file, tokenizer, prompt, refs, layer=TEXT_LAYER):
    """Ref2VA: each reference picture as "<Picture i>: " plus its Qwen3-VL vision block (h3-image-mlx's vision.py:
    the picture at a 1024 short edge, DeepStack, 3-axis rotary), then the prompt; the hidden state after `layer`
    layers, pre-norm. -> (embedding (n, 5120), tags (n,): 1 text, 0 a vision block's rows)."""
    import mlx.core as mx
    import h3_worker
    from tokenizers import Tokenizer
    from h3_image_mlx.core import attention, heads, norm, rope
    from h3_image_mlx.vision import prepare_prompt
    core = h3_worker.patch()
    core.backend.set("portable")
    w = core.Weights(text_file)
    x, angles, rows, deep, tags = prepare_prompt(w, _Labels(Tokenizer.from_file(str(tokenizer))), prompt,
                                                 [str(r) for r in refs])
    w.pool = ThreadPoolExecutor(1)
    for i in range(layer):
        if i + 1 < layer:
            w.ahead(f"model.layers.{i + 1}", keep=(f"model.layers.{i}",))
        p = f"model.layers.{i}."
        h = norm(x, w[p + "input_layernorm.weight"], 1e-6)
        q, k, v = (heads(w.linear(p + f"self_attn.{n}_proj", h), 128) for n in ("q", "k", "v"))
        q, k = norm(q, w[p + "self_attn.q_norm.weight"], 1e-6), norm(k, w[p + "self_attn.k_norm.weight"], 1e-6)
        q, k = rope(q, angles), rope(k, angles)
        x = x + w.linear(p + "self_attn.o_proj", attention(q, k, v, mask="causal"))
        h = norm(x, w[p + "post_attention_layernorm.weight"], 1e-6)
        g = w.linear(p + "mlp.gate_proj", h)
        x = x + w.linear(p + "mlp.down_proj", (g * mx.sigmoid(g)) * w.linear(p + "mlp.up_proj", h))
        if i < len(deep):
            x = x.at[rows].add(deep[i].astype(x.dtype))
        mx.eval(x)
    w.pool.shutdown()
    return x.astype(mx.bfloat16), tags


def fit_keyframe(src, width, height, dst):
    """A keyframe stretched onto the clip's canvas (diffusers: PIL resize, LANCZOS), saved as `dst`."""
    from PIL import Image, ImageOps
    with Image.open(src) as im:
        ImageOps.exif_transpose(im).convert("RGB").resize((int(width), int(height)), Image.Resampling.LANCZOS).save(dst)
    return dst


def encode_references(vae_file, refs, exact=False):  # exact: True / False for all, or one per picture
    """Each picture through the video VAE's encoder (the same CNN as MiniMax-H3-Image's, byte for byte;
    h3-image-mlx's ref_vae.encode_reference, posterior sampled with seed 42), normalized with the video VAE's own
    latent statistics. Reference pictures go in at up to a 2048 short edge; keyframes (`exact`) at their own size,
    the clip's. -> [(24, H, W) float32]"""
    import mlx.core as mx
    from h3_image_mlx import core
    from h3_image_mlx import ref_vae
    mx.set_cache_limit(256 << 20)
    w = core.Weights(vae_file, True)
    stats = {k: np.asarray(w[k].astype(mx.float32)).ravel().tolist() for k in ("latents_mean", "latents_std")}
    sized = ref_vae.reference_image
    from PIL import Image
    as_is = lambda path, _: np.asarray(Image.open(path).convert("RGB"), np.float32) / 255  # noqa: E731
    each = list(exact) if isinstance(exact, (list, tuple)) else [bool(exact)] * len(refs)
    out = []
    try:
        for r, ex in zip(refs, each):
            ref_vae.reference_image = as_is if ex else sized
            z = ref_vae.encode_reference(w, str(r), stats)
            mx.eval(z)
            out.append(np.asarray(z.astype(mx.float32)))
    finally:
        ref_vae.reference_image = sized
    return out


# ------------------------------------------------------------------------------------------------- 2. the video model
def _attention(q, k, v, chunk=2048):
    """Full attention, a slice of query rows at a time (one long GPU job can trip macOS's GPU watchdog)."""
    import mlx.core as mx
    outs = []
    for a in range(0, q.shape[2], chunk):
        o = mx.fast.scaled_dot_product_attention(q[:, :, a:a + chunk], k, v, scale=q.shape[-1] ** -0.5)
        mx.eval(o)
        outs.append(o)
    return mx.concatenate(outs, axis=2).transpose(0, 2, 1, 3).reshape(q.shape[2], -1)


def _block(w, core, b, x, angles, tab, segments):
    import mlx.core as mx
    from h3_image_mlx.dit import mlp, modulate, shifted
    h = shifted(core.norm(x, w[b + ".norm1.weight"]), tab[:, 1], tab[:, 0], segments)
    q, k, v = [core.heads(p, 128) for p in mx.split(w.linear(b + ".attn.qkv_proj", h), 3, -1)]
    q, k = core.norm(q, w[b + ".attn.q_norm.weight"]), core.norm(k, w[b + ".attn.k_norm.weight"])
    q, k = core.rope(q, angles), core.rope(k, angles)
    mx.eval(q, k, v)
    x = x + modulate(w.linear(b + ".attn.out_proj", _attention(q, k, v)), tab[:, 2], segments)
    mx.eval(x)
    h = shifted(core.norm(x, w[b + ".norm2.weight"]), tab[:, 4], tab[:, 3], segments)
    parts = []
    for i in range(0, h.shape[0], 4096):  # rows are independent: keep the 28672-wide middle small
        p = mlp(w, b + ".mlp", h[i:i + 4096])
        mx.eval(p)
        parts.append(p)
    x = x + modulate(mx.concatenate(parts), tab[:, 5], segments)
    mx.eval(x)
    return x


LORA_HITS = {}  # 🎚 how many of the model's layers your LoRAs reached (0 = written for other names: said so)


class SeveralLoras:
    """Several LoRA files beside the model's projections: each one's x·Aᵀ·Bᵀ·alpha/rank times its strength, summed
    (core.Weights.delta reads one file; this reads each)."""

    def __init__(self, items):
        self.items = list(items)
        self.seen = set()

    def delta(self, prefix, x):
        total = None
        for w, s in self.items:
            d = w.delta(prefix, x)
            if d is not None:
                self.seen.add(prefix)
                LORA_HITS["layers"] = len(self.seen)
                d = d * s
                total = d if total is None else total + d
        return total


def denoise(dit_file, embedding, width, height, seconds, seed, steps=8, lora=None, progress=lambda s, n, secs: None,
            cancel=lambda: False, tags=None, refs=(), anchors=None, sched=None, hold=None, extra_loras=()):
    """-> (video latents (24, F, H/16, W/16), audio rows (2*A, 32)), both normalized, float32 numpy.

    `refs`: reference pictures (Ref2VA), each its normalized VAE latent (24, H, W) from encode_references, with the
    prompt's `tags` (encode_prompt_refs). They sit before the generated rows, noised to t = 0.999 and never updated,
    at the video modulation of t = 0.999 (r = t). `anchors` ("first" / "last" per picture, None for a reference)
    makes them keyframes (FL2VA: your picture as the first and/or last frame) instead of reference pictures.
    `hold` (➕ continue a clip): (video latents (24, K, H/16, W/16), audio rows left (Ka, 32), right (Ka, 32)), the
    previous clip's end: the new clip's first K latent frames and Ka audio rows are set to them at every step (noised to
    that step's time with the same noise, as an image is held while the rest is filled in) and exactly at the end."""
    import mlx.core as mx
    import h3_worker
    from h3_image_mlx.dit import curve_coordinates, precompute, prepare_text
    core = h3_worker.patch()  # reads the 4-bit copy too (and the INT8 file as downloaded)
    if width % 32 or height % 32:
        raise ValueError("width and height must be multiples of 32")
    core.backend.set("portable")
    mx.set_cache_limit(256 << 20)
    w = core.Weights(dit_file)
    if "audio_patch_proj.weight" not in w.header:
        raise ValueError("this isn't the MiniMax-H3 video model (it has no audio input)")
    w.pool = ThreadPoolExecutor(1)  # read the next block while this one draws
    if is_fewstep(w.header):
        lora, extra_loras = None, ()  # the turbo LoRA (and yours) are for the 50-block model; H3-Tiny few-step needs none
    items = ([(lora, 1.0)] if lora else []) + [(f, float(s)) for f, s in (extra_loras or ())]
    if len(items) == 1 and items[0][1] == 1.0:
        w.lora = core.Weights(items[0][0])
    elif items:  # 🎚 your LoRAs on top of the speed-up one, each at its own strength
        w.lora = SeveralLoras([(core.Weights(f), s) for f, s in items])
    nframes, lat = frames_for(seconds)
    audio = audio_latents(nframes)
    rows, cols = height // 32, width // 32
    steps, subset = schedule(sched, steps)
    sv, sa = sigmas(steps, SHIFT_VIDEO, subset), sigmas(steps, SHIFT_AUDIO, subset)
    blocks = block_names(w.header)  # 50 in MiniMax-H3, 42 in H3-Tiny
    mods = []
    if is_fewstep(w.header):  # H3-Tiny few-step: each step's modulation from its time t and its endpoint r
        get = lambda k: np.asarray(w[k].astype(mx.float32))  # noqa: E731
        tv, rv, ta, ra = fewstep_times(sv, sa)
        av, aa = fewstep_acts(get, tv, rv), fewstep_acts(get, ta, ra)
        for b in blocks:
            mv, ma = adaln_mods(get, w.header, b, av, 3, 6), adaln_mods(get, w.header, b, aa, 3, 6)
            mc = adaln_mods(get, w.header, b, fewstep_acts(get, [REF_T], [REF_T]), 3, 6)  # references
            mods.append(mx.array(np.stack([mv[:, 0], mv[:, 1], ma[:, 2], np.repeat(mc[:, 0], steps, 0)],
                                          axis=1).astype(np.float32)))
        fv = mx.array(adaln_mods(get, w.header, "final_layer", av, 1, 2).astype(np.float32))
        fa = mx.array(adaln_mods(get, w.header, "final_layer", aa, 1, 2).astype(np.float32))
    else:
        cv, ca = curve_coordinates(w, sv[:-1]), curve_coordinates(w, sa[:-1])
        cr = curve_coordinates(w, [1 - REF_T])
        for b in blocks:  # per step: video and text rows at the video time, audio rows at the audio time
            mv, ma, mc = precompute(w, b, cv, 3, 6), precompute(w, b, ca, 3, 6), precompute(w, b, cr, 3, 6)
            mods.append(mx.stack([mv[:, 0], mv[:, 1], ma[:, 2], mx.repeat(mc[:, 0], steps, 0)],
                                 axis=1).astype(mx.float32))
        fv, fa = precompute(w, "final_layer", cv, 1, 2), precompute(w, "final_layer", ca, 1, 2)
    text = prepare_text(w, embedding)
    mx.eval(text, fv, fa, *mods)
    w.release()
    mx.clear_cache()
    ntext = text.shape[0]
    tags = np.ones(ntext, int) if tags is None else np.asarray(tags, int)
    if len(tags) != ntext:
        raise ValueError(f"{len(tags)} tags for {ntext} prompt rows")
    grids = [(z.shape[1] // 2, z.shape[2] // 2) for z in refs]
    ref_rows = [h * c for h, c in grids]
    fixed = [text]
    for z in refs:  # noised to t = 0.999 once, then fixed (diffusers: scale_noise at the keyframe noise level)
        r = patchify(np.asarray(z, np.float32)[:, None])
        aug = np.random.default_rng(seed).standard_normal(r.shape, dtype=np.float32)
        fixed.append(w.linear("video_patch_proj", mx.array(r * REF_T + aug * (1 - REF_T))).astype(text.dtype))
    prefix = mx.concatenate(fixed)
    start = ntext + sum(ref_rows)  # the generated rows begin here
    n = start + 2 * audio + lat * rows * cols
    pos = mx.array(positions(ntext, lat, rows, cols, audio, grids, anchors))
    angles = (pos[:, :, None] * w["rope.inv_freq"]).reshape(n, -1)
    segs = segments(tags, ref_rows, audio, lat * rows * cols)
    rng = np.random.default_rng(seed)
    latent = rng.standard_normal((24, lat, rows * 2, cols * 2), dtype=np.float32)
    patches = mx.array(patchify(latent))
    sound = mx.array(rng.standard_normal((2 * audio, 32), dtype=np.float32))
    pin = None
    if hold is not None:
        hv_lat, al, ar = (np.asarray(x, np.float32) for x in hold)
        k, ka = hv_lat.shape[1], al.shape[0]
        if hv_lat.shape[0] != 24 or tuple(hv_lat.shape[2:]) != (rows * 2, cols * 2):
            raise ValueError("the clip to continue is another size: continue it at its own size")
        if k >= lat or ka >= audio or ar.shape != al.shape:
            raise ValueError("the new part is too short to continue a clip")
        nh = k * rows * cols
        kv, ev = mx.array(patchify(hv_lat)), patches[:nh]
        kl, kr, el, er = mx.array(al), mx.array(ar), sound[:ka], sound[audio:audio + ka]

        def pin(p, snd, s_v, s_a):
            p = mx.concatenate([kv * (1 - s_v) + ev * s_v, p[nh:]])
            snd = mx.concatenate([kl * (1 - s_a) + el * s_a, snd[ka:audio], kr * (1 - s_a) + er * s_a, snd[audio + ka:]])
            return p, snd
    vw = w["final_layer.video_out.weight"].astype(mx.float32).reshape(-1, 96, 5376)[0]
    vb = w["final_layer.video_out.bias"].astype(mx.float32).reshape(-1, 96)[0]
    aw = w["final_layer.audio_out.weight"].astype(mx.float32)
    ab = w["final_layer.audio_out.bias"].astype(mx.float32)
    mx.eval(prefix, angles, patches, sound, vw, vb, aw, ab)
    for step in range(steps):
        t0 = time.monotonic()
        if pin is not None:
            patches, sound = pin(patches, sound, float(sv[step]), float(sa[step]))
        x = mx.concatenate([prefix, w.linear("audio_patch_proj", sound).astype(text.dtype),
                            w.linear("video_patch_proj", patches).astype(text.dtype)])
        for i, b in enumerate(blocks):
            if cancel():
                raise KeyboardInterrupt
            w.ahead(blocks[(i + 1) % len(blocks)], keep=(b,))
            x = _block(w, core, b, x, angles, mods[i][step], segs)
        shift_v, scale_v = fv[step, 0]
        shift_a, scale_a = fa[step, 0]
        h = core.norm(x[start:], w["final_layer.norm.weight"]).astype(mx.float32)
        ha = h[:2 * audio] * (1 + scale_a) + shift_a
        hv = h[2 * audio:] * (1 + scale_v) + shift_v
        patches = patches + float(sv[step] - sv[step + 1]) * (hv @ vw.T + vb)
        sound = sound + float(sa[step] - sa[step + 1]) * (ha @ aw.T + ab)
        mx.eval(patches, sound)
        progress(step + 1, steps, time.monotonic() - t0)
    if pin is not None:
        patches, sound = pin(patches, sound, 0.0, 0.0)
    if w.pool is not None:
        w.pool.shutdown()
    return unpatchify(np.array(patches), lat, rows * 2, cols * 2), np.array(sound)


# ------------------------------------------------------------------------------------------------- 3. decoders
def decode_video(vae_file, latent, progress=lambda done, total: None):
    import mlx.core as mx
    from h3_image_mlx import core
    from h3_video_mlx.video_vae import StreamedDecoder
    mx.set_cache_limit(256 << 20)
    return StreamedDecoder(core.Weights(vae_file), progress=progress).decode(latent)


def decode_audio(audio_file, rows):
    """rows (2*A, 32) normalized -> stereo waveform (2, A*800) in [-1, 1] at 32 kHz."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from h3_video_mlx.audio_vae import AudioVAE, AudioVAEConfig
    raw = mx.load(str(audio_file))
    model = AudioVAE(AudioVAEConfig())
    want = {k for k, _ in tree_flatten(model.parameters())}
    weights = {}
    for k, t in raw.items():
        if k not in want or not (k.startswith(("decoder.", "dec_in_proj."))):
            continue
        if k.endswith(".weight") and t.ndim == 3:  # transposed convs (C_in, C_out, k), plain convs (C_out, C_in, k)
            t = t.transpose(1, 2, 0) if ".ups." in k else t.transpose(0, 2, 1)
        weights[k] = t.astype(mx.float32)
    model.load_weights(list(weights.items()), strict=False)
    a = rows.shape[0] // 2
    lat = rows.reshape(2, a, 32).transpose(0, 2, 1)
    mean = np.asarray(raw["latents_mean"].astype(mx.float32)).reshape(1, -1, 1)
    std = np.asarray(raw["latents_std"].astype(mx.float32)).reshape(1, -1, 1)
    out = model.decode(mx.array(lat * std + mean))
    mx.eval(out)
    return np.array(out)[:, 0, :]


def write_wav(path, stereo):
    pcm = (np.clip(stereo.T, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        f.writeframes(pcm.tobytes())


def read_wav(path):
    """A .wav written by write_wav -> stereo (2, n) in [-1, 1]."""
    with wave.open(str(path), "rb") as f:
        ch, n = f.getnchannels(), f.getnframes()
        pcm = np.frombuffer(f.readframes(n), "<i2").astype(np.float32) / 32767
    pcm = pcm.reshape(-1, ch).T
    return pcm if ch == 2 else np.repeat(pcm[:1], 2, 0)


def write_joined(path, before, frames):
    """➕ The clip so far (an .mp4) and the new part's frames ((F, H, W, 3) in [0, 1]) as one .mp4, the old frames
    copied one at a time (a long chain never has to fit in memory). -> frames written."""
    import cv2
    h, w = frames.shape[1:3]
    cap = cv2.VideoCapture(str(before))
    for codec in ("avc1", "mp4v"):
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), FPS, (w, h))
        if vw.isOpened():
            break
    else:
        raise RuntimeError("couldn't write the video file")
    n = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if f.shape[:2] != (h, w):
            f = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)
        vw.write(f)
        n += 1
    cap.release()
    if not n:
        vw.release()
        raise RuntimeError(f"couldn't read the clip to continue ({Path(before).name})")
    for f in frames:
        vw.write(cv2.cvtColor((f * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
    vw.release()
    return n + len(frames)


def write_video(path, frames):
    """(F, H, W, 3) in [0, 1] -> an .mp4 (H.264 where macOS offers it). -> the file written."""
    import cv2
    h, w = frames.shape[1:3]
    for codec in ("avc1", "mp4v"):
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), FPS, (w, h))
        if vw.isOpened():
            for f in frames:
                vw.write(cv2.cvtColor((f * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
            vw.release()
            return path
    raise RuntimeError("couldn't write the video file")


def contact_sheet(frames, path, n=6):
    from PIL import Image
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    pics = [Image.fromarray((frames[i] * 255 + 0.5).astype(np.uint8)) for i in idx]
    w, h = pics[0].size
    sheet = Image.new("RGB", (w * n, h))
    for k, p in enumerate(pics):
        sheet.paste(p, (k * w, 0))
    sheet.save(path)
    return json.dumps([int(i) for i in idx])

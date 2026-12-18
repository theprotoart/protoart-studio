"""Live previews while an image is being made (like Draw Things shows).

The model works on a small "latent" picture (1/8 or 1/16 of the final size). A fixed linear mix
of its channels gives a rough colour preview for almost no cost, so no extra model is needed.
Factor tables are the widely used community approximations (as in ComfyUI's latent previews).
Only numpy + Pillow are used, so the MLX engine's separate Python can use this file too.
"""
import base64
import io

import numpy as np

FACTORS = {
    "sd15": ([[0.3512, 0.2297, 0.3227], [0.3250, 0.4974, 0.2350],
              [-0.2829, 0.1762, 0.2721], [-0.2120, -0.2616, -0.7177]], [0.0, 0.0, 0.0]),
    "sdxl": ([[0.3651, 0.4232, 0.4341], [-0.2533, -0.0042, 0.1068],
              [0.1076, 0.1111, -0.0362], [-0.3165, -0.2492, -0.2188]], [0.1084, -0.0175, -0.0011]),
    # ERNIE-Image uses the FLUX.2 autoencoder: 32 channels (packed as 128 = 32 x 2x2 patches)
    "ernie": ([[0.0058, 0.0113, 0.0073], [0.0495, 0.0443, 0.0836], [-0.0099, 0.0096, 0.0644], [0.2144, 0.3009, 0.3652], [0.0166, -0.0039, -0.0054], [0.0157, 0.0103, -0.016], [-0.0398, 0.0902, -0.0235], [-0.0052, 0.0095, 0.0109], [-0.3527, -0.2712, -0.1666], [-0.0301, -0.0356, -0.018], [-0.0107, 0.0078, 0.0013], [0.0746, 0.009, -0.0941], [0.0156, 0.0169, 0.007], [-0.0034, -0.004, -0.0114], [0.0032, 0.0181, 0.008], [-0.0939, -0.0008, 0.0186], [0.0018, 0.0043, 0.0104], [0.0284, 0.0056, -0.0127], [-0.0024, -0.0022, -0.003], [0.1207, -0.0026, 0.0065], [0.0128, 0.0101, 0.0142], [0.0137, -0.0072, -0.0007], [0.0095, 0.0092, -0.0059], [0.0, -0.0077, -0.0049], [-0.0465, -0.0204, -0.0312], [0.0095, 0.0012, -0.0066], [0.029, -0.0034, 0.0025], [0.022, 0.0169, -0.0048], [-0.0332, -0.0457, -0.0468], [-0.0085, 0.0389, 0.0609], [-0.0076, 0.0003, -0.0043], [-0.0111, -0.046, -0.0614]], [-0.0329, -0.0718, -0.0851]),
    # FLUX.1 autoencoder: 16 channels (community approximation, as in ComfyUI)
    "flux": ([[-0.0346, 0.0244, 0.0681], [0.0034, 0.0210, 0.0687], [0.0275, -0.0668, -0.0433], [-0.0174, 0.0160, 0.0617],
              [0.0859, 0.0721, 0.0329], [0.0004, 0.0383, 0.0115], [0.0405, 0.0861, 0.0915], [-0.0236, -0.0185, -0.0259],
              [-0.0245, 0.0250, 0.1180], [0.1008, 0.0755, -0.0421], [-0.0515, 0.0201, 0.0011], [0.0428, -0.0012, -0.0036],
              [0.0817, 0.0765, 0.0749], [-0.1264, -0.0522, -0.1103], [-0.0280, -0.0881, -0.0499], [-0.1262, -0.0982, -0.0778]],
             [-0.0329, -0.0718, -0.0851]),
}


def unpack_flux_tokens(tokens, height, width):
    """FLUX keeps its latents as a sequence of 2x2 patches: (seq, 64) -> (16, H/8, W/8)."""
    tokens = np.asarray(tokens, dtype=np.float32)
    h2, w2 = height // 16, width // 16
    return tokens.reshape(h2, w2, 16, 2, 2).transpose(2, 0, 3, 1, 4).reshape(16, h2 * 2, w2 * 2)


def unpack_flux2_tokens(tokens, height, width):
    """FLUX.2 keeps its latents as a sequence of 128-channel tokens (32 channels x 2x2): (seq, 128) -> (128, H/16, W/16),
    the same layout ERNIE-Image uses (both have the FLUX.2 autoencoder)."""
    tokens = np.asarray(tokens, dtype=np.float32)
    h2, w2 = height // 16, width // 16
    return tokens.reshape(h2, w2, -1).transpose(2, 0, 1)


def _unpack_128(lat):
    c, h, w = lat.shape
    lat = lat.reshape(c // 4, 2, 2, h, w).transpose(0, 3, 1, 4, 2)
    return lat.reshape(c // 4, h * 2, w * 2)


def zimage_latents(lat):
    """Z-Image's (mflux) latents, (16, 1, h, w) or (1, 16, 1, h, w) or (16, h, w), as (16, h, w)."""
    lat = np.asarray(lat, dtype=np.float32)
    while lat.ndim > 3 and lat.shape[0] == 1 and lat.shape[1] != 1:
        lat = lat[0]
    if lat.ndim == 4:
        lat = lat[:, 0]
    if lat.ndim != 3 or lat.shape[0] != 16:
        raise ValueError(f"unexpected Z-Image latents {lat.shape}")
    return lat


def latent_to_rgb(lat, family):
    """lat: numpy array (C, H, W) for one image. Returns uint8 (H, W, 3)."""
    lat = np.asarray(lat, dtype=np.float32)
    if family == "flux2":
        family = "ernie"  # same autoencoder
    if family == "ernie" and lat.shape[0] == 128:
        lat = _unpack_128(lat)
    factors, bias = FACTORS.get(family) or FACTORS["sd15"]
    f = np.asarray(factors, dtype=np.float32)
    if lat.shape[0] != f.shape[0]:
        raise ValueError("unexpected latent shape for preview")
    s = float(lat.std())
    if family not in ("ernie", "flux") and s > 1.5:
        lat = lat / s  # early, very noisy steps (k-diffusion style samplers scale the noise up)
    rgb = np.einsum("chw,cr->hwr", lat, f) + np.asarray(bias, dtype=np.float32)
    return (np.clip((rgb + 1.0) / 2.0, 0, 1) * 255).astype(np.uint8)


def x0_guess(prev, cur, s0, s1):
    """Where a flow-matching picture is heading: two latents in a row (at noise levels s0 then s1) give the step's
    direction, and following it to noise 0 gives the finished picture's guess. Early steps show the picture, not noise."""
    if prev is None or s0 is None or s1 is None or abs(float(s1) - float(s0)) < 1e-6:
        return cur
    prev = np.asarray(prev, dtype=np.float32)
    cur = np.asarray(cur, dtype=np.float32)
    if prev.shape != cur.shape:
        return cur
    guess = cur - float(s1) * (cur - prev) / (float(s1) - float(s0))
    return guess if np.isfinite(guess).all() else cur


def fit_factors(lat, rgb):
    """A latent-to-colour mix learned from one finished picture: lat (C, h, w), rgb uint8 (h, w, 3) the picture shrunk
    to the latent's size. Returns (factors C x 3, bias 3) in the -1..1 range latent_to_rgb uses."""
    lat = np.asarray(lat, dtype=np.float32)
    c = lat.shape[0]
    x = np.concatenate([lat.reshape(c, -1).T, np.ones((lat[0].size, 1), np.float32)], axis=1)
    y = np.asarray(rgb, dtype=np.float32).reshape(-1, 3) / 127.5 - 1.0
    sol = np.linalg.lstsq(x, y, rcond=None)[0]
    return sol[:c].tolist(), sol[c].tolist()


def rgb_from_factors(lat, factors, bias):
    lat = np.asarray(lat, dtype=np.float32)
    rgb = np.einsum("chw,cr->hwr", lat, np.asarray(factors, dtype=np.float32)) + np.asarray(bias, dtype=np.float32)
    return (np.clip((rgb + 1.0) / 2.0, 0, 1) * 255).astype(np.uint8)


def rgb_to_data_url(rgb, max_side=384, quality=72):
    from PIL import Image
    img = Image.fromarray(rgb)
    scale = max_side / max(img.size)
    if scale > 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def latent_to_data_url(lat, family, max_side=384, quality=72):
    from PIL import Image
    img = Image.fromarray(latent_to_rgb(lat, family))
    scale = max_side / max(img.size)
    if scale > 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


# ---------------------------------------------------------------- 🖼 a live preview for any model
# A model the app has no colour table for (Qwen-Image 2.1, Krea 2, FLUX 3, Ideogram 4, FIBO 2, and any model the fast
# engine adds later) still gets a live preview:
#   1. to_grid lays its latents out as (channels, h, w), whatever shape the model keeps them in: a picture's grid at
#      1/8, 1/16 or 1/32 of the size, with or without a batch / frame axis, or a sequence of tokens (packed patches
#      become extra channels at the token's grid);
#   2. learn() fits, after each finished picture, the least-squares mix of those channels that gives the picture's
#      colours (kept in preview_colours.json, averaged over pictures), so from the second picture on the preview has
#      the model's real colours;
#   3. before that, the first time a model is used, its three main directions (principal components) are shown as
#      colours: the shapes and light come through, the colours are not the real ones yet.

SCALES = (8, 16, 32, 4)
_MAPS = None


def _maps_file():
    import os
    from pathlib import Path
    return Path(os.environ.get("PROTOART_HOME") or (Path.home() / ".protoartstudio")) / "preview_colours.json"


def _maps():
    global _MAPS
    if _MAPS is None:
        try:
            import json
            _MAPS = json.loads(_maps_file().read_text())
        except Exception:  # noqa: BLE001
            _MAPS = {}
    return _MAPS


def to_grid(lat, height, width):
    """Latents of any layout -> (C, h, w) float32 for a picture of height × width."""
    a = np.asarray(lat, dtype=np.float32)
    shape = a.shape
    for f in SCALES:
        h, w = height // f, width // f
        if h < 2 or w < 2:
            continue
        # channels first: (..., C, [frames,] h, w)
        if a.ndim >= 3 and shape[-2:] == (h, w):
            g = a.reshape(-1, h, w)
            return g
        # channels last: (..., h, w, C)
        if a.ndim >= 3 and shape[-3:-1] == (h, w):
            return np.moveaxis(a.reshape(h, w, -1), -1, 0)
    flat = a.reshape(-1, shape[-1]) if a.ndim >= 2 else None
    if flat is not None:
        n = flat.shape[0]
        for f in SCALES:
            h, w = height // f, width // f
            if h >= 2 and w >= 2 and n == h * w:  # a sequence of tokens, row by row
                return flat.T.reshape(-1, h, w)
    raise ValueError(f"latents shaped {shape} don't match a {width}×{height} picture")


def _to_url(rgb, max_side=384, quality=72):
    from PIL import Image
    img = Image.fromarray(rgb)
    scale = max_side / max(img.size)
    if scale > 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _pca_rgb(g, st=None):
    """The latents' three main directions as colours (signs kept steady between steps, via `st`)."""
    c, h, w = g.shape
    x = g.reshape(c, -1).T
    x = x - x.mean(axis=0, keepdims=True)
    step = max(1, x.shape[0] // 4096)
    _, _, vt = np.linalg.svd(x[::step], full_matrices=False)
    basis = vt[:3]
    if basis.shape[0] < 3:
        basis = np.vstack([basis, np.zeros((3 - basis.shape[0], c), np.float32)])
    prev = (st or {}).get("pca_basis")
    if prev is not None and prev.shape == basis.shape:
        for i in range(3):
            if float(basis[i] @ prev[i]) < 0:
                basis[i] = -basis[i]
    elif prev is None:
        for i in range(3):  # (a fixed sign: the largest weight positive)
            if basis[i, np.argmax(np.abs(basis[i]))] < 0:
                basis[i] = -basis[i]
    if st is not None:
        st["pca_basis"] = basis
    y = x @ basis.T
    lo, hi = np.percentile(y, 2, axis=0), np.percentile(y, 98, axis=0)
    y = (y - lo) / np.maximum(hi - lo, 1e-6)
    return (np.clip(y, 0, 1).reshape(h, w, 3) * 255).astype(np.uint8)


def colours(g, key, st=None):
    """(h, w, 3) uint8: the learned colours for `key` when there are some for this many channels, else PCA."""
    m = _maps().get(key)
    if m and len(m.get("w") or []) == g.shape[0] + 1:
        wb = np.asarray(m["w"], dtype=np.float32)  # (C + 1, 3): the channels' mix, then the bias
        rgb = np.einsum("chw,cr->hwr", g, wb[:-1]) + wb[-1]
        return (np.clip((rgb + 1.0) / 2.0, 0, 1) * 255).astype(np.uint8)
    return _pca_rgb(g, st)


def any_model_preview(g, key, st=None):
    return _to_url(colours(g, key, st))


def learn(key, g, image, keep=0.5):
    """After a finished picture: fit how latents `g` (C, h, w) mix into the picture's colours, and keep it under `key`
    (averaged with what was learned before: `keep` of the old)."""
    from PIL import Image
    c, h, w = g.shape
    if c > 512 or h * w < (c + 1) * 4:
        return False
    small = np.asarray(image.convert("RGB").resize((w, h), Image.BOX), dtype=np.float32) / 127.5 - 1.0
    x = np.concatenate([g.reshape(c, -1).T, np.ones((h * w, 1), np.float32)], axis=1)
    sol, *_ = np.linalg.lstsq(x, small.reshape(-1, 3), rcond=None)
    if not np.isfinite(sol).all():
        return False
    maps = _maps()
    old = maps.get(key)
    if old and len(old.get("w") or []) == c + 1:
        sol = keep * np.asarray(old["w"], dtype=np.float32) + (1 - keep) * sol
    maps[key] = {"w": np.round(sol, 5).tolist(), "n": int((old or {}).get("n", 0)) + 1}
    try:
        import json
        f = _maps_file()
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(maps))
        tmp.replace(f)
    except OSError:
        pass
    return True

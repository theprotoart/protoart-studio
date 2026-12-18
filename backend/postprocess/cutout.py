"""✂ Cut out (remove the background): finds the people, animals or things in front and makes everything else
see-through, for PNGs, stickers and Puppet warp.

The model is BiRefNet lite (MIT licence, ZhengPeng7/BiRefNet; ONNX export by onnx-community), ~224 MB, downloaded
once from Hugging Face at a pinned revision (huggingface_hub checks the file), then offline. It runs on the CPU
with ONNX Runtime: a few seconds, and no image model has to be loaded.

The model gives a "matte": how sure it is, for every pixel, that the pixel belongs to the subject (0..1). The
refining controls work on that matte, the same way in the window's live preview and in the saved file:
  threshold  where "subject" starts (lower keeps more: wisps of hair, a tail; higher drops faint bits)
  softness   how gradual the edge is (0 = a hard cut, like a sticker)
  grow       grow (+) or shrink (-) the edge by that many pixels (shrink takes away a halo of old background)
and, when saving, two clean-ups: small separate bits are dropped, and the edge's colours are taken from inside the
subject, so no fringe of the old background is left around it.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

REPO = "onnx-community/BiRefNet_lite-ONNX"
REVISION = "de15b22ba131738a16dff04aab8bdf8dc32e3ac1"   # pinned: the file can't change under us
FILE = "onnx/model.onnx"
MB = 224
SIZE = 1024
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

# Other finders, from rembg (danielgatis/rembg, MIT; the models: U²-Net and DIS / IS-Net, Apache-2.0; the anime one
# by SkyTNT, Apache-2.0). Downloaded once from rembg's GitHub release (curl first: some Macs block Python's own
# connections) into the data folder. size, mean, std, and whether pixels are first scaled by the picture's maximum
# (rembg's U²-Net preprocessing).
FINDERS = {
    "birefnet": {"label": "BiRefNet (best all-round)", "mb": MB},
    "isnet-anime": {"label": "Anime & illustration (IS-Net anime)", "mb": 168, "size": 1024,
                    "mean": (0.5, 0.5, 0.5), "std": (1.0, 1.0, 1.0)},
    "isnet-general-use": {"label": "General (IS-Net)", "mb": 170, "size": 1024,
                          "mean": (0.5, 0.5, 0.5), "std": (1.0, 1.0, 1.0)},
    "u2net_human_seg": {"label": "People (U²-Net human)", "mb": 168, "size": 320, "max_scale": True,
                        "mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)},
    "u2net": {"label": "Classic (U²-Net)", "mb": 168, "size": 320, "max_scale": True,
              "mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)},
}
# ✂ BiRefNet-V2 (ZhengPeng7/BiRefNet-V2, MIT; arXiv 2611.11272): BiRefNet rebuilt on a DINOv3 backbone, much finer
# on hair, wires, nets and see-through edges. Its own ONNX exports (onnx/ in each model's repo, input "input_image"
# 1×3×1024×1024 normalised like v1, output logits). The weights: MIT and Meta's DINOv3 License (commercial use allowed
# by its terms; the author's note in the repo's README). Downloaded from Hugging Face on first use, not shipped.
# Full-size V2 on Macs under 16 GB: its 8-bit file (354 MB, ~1 GB while it works) instead of float32 (1.25 GB, ~3 GB).
V2 = {
    "birefnet_v2": ("ZhengPeng7/BiRefNet-V2-DIS5K", True),
    "birefnet_v2_lite": ("ZhengPeng7/BiRefNet-V2_lite-DIS5K", False),
    "birefnet_v2_hrsod": ("ZhengPeng7/BiRefNet-V2-HRSOD", True),
    "birefnet_v2_cod": ("ZhengPeng7/BiRefNet-V2-COD", True),
}
FINDERS.update({
    "birefnet_v2": {"label": "BiRefNet V2", "mb": 354},
    "birefnet_v2_lite": {"label": "BiRefNet V2 lite", "mb": 144},
    "birefnet_v2_hrsod": {"label": "BiRefNet V2 big subject", "mb": 354},
    "birefnet_v2_cod": {"label": "BiRefNet V2 hidden things", "mb": 354},
})


def v2_file(finder, ram_gb=None):
    """(repo, file in it) of a BiRefNet-V2 finder: the 8-bit export on Macs under 16 GB for the full-size ones."""
    repo, big = V2[finder]
    if ram_gb is None:
        try:
            import psutil
            ram_gb = psutil.virtual_memory().total / 1e9
        except Exception:  # noqa: BLE001
            ram_gb = 8.0
    return repo, ("onnx/model_quantized.onnx" if big and ram_gb < 16 else "onnx/model.onnx")


REMBG_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/{name}.onnx"
# When GitHub can't be reached (some networks, VPNs and Macs block it), the same files from a Hugging Face copy, checked
# against the SHA-256 of rembg's own release files (measured from GitHub, 1.6.31): a file that doesn't match is thrown away
REMBG_HF = "tomjackson2023/rembg"
REMBG_SHA256 = {
    "u2net_human_seg": "01eb6a29a5c4d8edb30b56adad9bb3a2a0535338e480724a213e0acfd2d1c73c",
    "u2net": "8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491",
    "isnet-anime": "f15622d853e8260172812b657053460e20806f04b9e05147d49af7bed31a6e99",
    "isnet-general-use": "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a",
}


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

_sessions = {}


def _rembg_path(name):
    import paths
    return paths.HOME / "rembg" / f"{name}.onnx"


def _fetch_rembg(name):
    import os
    import subprocess
    import urllib.request
    import net
    dest = _rembg_path(name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    url = REMBG_URL.format(name=name)
    ok = False
    if net.CURL and os.path.exists(net.CURL):
        r = subprocess.run([net.CURL, "-sS", "-L", "--fail", "--connect-timeout", "20", "--max-time", "900",
                            "-A", "ProtoartStudio", "-o", str(tmp), url], capture_output=True, text=True)
        ok = r.returncode == 0
    if not ok:
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ProtoartStudio"}),
                                        timeout=60) as resp, open(tmp, "wb") as f:
                while True:
                    b = resp.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            ok = True
        except Exception:  # noqa: BLE001  (GitHub unreachable: try the Hugging Face copy below)
            ok = False
    if not ok or not tmp.exists() or tmp.stat().st_size < 1_000_000:
        tmp.unlink(missing_ok=True)
        if name not in REMBG_SHA256:
            raise RuntimeError(f"the {name} model didn't download (GitHub couldn't be reached)")
        import shutil
        from huggingface_hub import hf_hub_download
        shutil.copyfile(hf_hub_download(REMBG_HF, f"{name}.onnx"), tmp)
    want = REMBG_SHA256.get(name)
    if want and _sha256(tmp) != want:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"the {name} model that downloaded isn't the right file (its checksum doesn't match), so it wasn't used")
    tmp.replace(dest)
    return dest


def session(download=True, finder="birefnet"):
    finder = finder if finder in FINDERS else "birefnet"
    if finder not in _sessions:
        import onnxruntime as ort
        if finder == "birefnet":
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(REPO, FILE, revision=REVISION, local_files_only=not download)
        elif finder in V2:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(*v2_file(finder), local_files_only=not download)
        else:
            path = _rembg_path(finder)
            if not path.exists():
                if not download:
                    raise FileNotFoundError(str(path))
                path = _fetch_rembg(finder)
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        _sessions[finder] = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    return _sessions[finder]


def downloaded(finder="birefnet"):
    if finder in V2:
        try:
            from huggingface_hub import hf_hub_download
            hf_hub_download(*v2_file(finder), local_files_only=True)
            return True
        except Exception:  # noqa: BLE001
            return False
    if finder in FINDERS and finder != "birefnet":
        return _rembg_path(finder).exists()
    try:
        from huggingface_hub import hf_hub_download
        hf_hub_download(REPO, FILE, revision=REVISION, local_files_only=True)
        return True
    except Exception:
        return False


def matte(image, sess=None, finder="birefnet"):
    """image: PIL. Returns a float32 array (h, w) in 0..1: 1 = the subject."""
    finder = finder if finder in FINDERS else "birefnet"
    sess = sess or session(finder=finder)
    rgb = image.convert("RGB")
    w, h = rgb.size
    f = FINDERS[finder]
    size = f.get("size", SIZE)
    x = np.asarray(rgb.resize((size, size), Image.BILINEAR), np.float32)
    x = x / max(1.0, float(x.max())) if f.get("max_scale") else x / 255.0
    mean = np.array(f.get("mean", MEAN), np.float32)
    std = np.array(f.get("std", STD), np.float32)
    x = ((x - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)
    inp = sess.get_inputs()[0]
    outs = sess.run(None, {inp.name: x})
    if finder.startswith("birefnet"):
        out = outs[-1] if outs[-1].ndim == 4 else outs[0]   # the finest prediction
    else:
        out = outs[0]   # rembg's models: the first output is the fused, finest one
    m = np.asarray(out, np.float32).reshape(-1, out.shape[-2], out.shape[-1])[0]
    if finder.startswith("birefnet"):
        if m.min() < -0.01 or m.max() > 1.01:   # logits -> 0..1
            m = 1.0 / (1.0 + np.exp(-np.clip(m, -30, 30)))
    else:   # rembg normalises each prediction to 0..1
        m = (m - m.min()) / max(1e-6, float(m.max() - m.min()))
    big = Image.fromarray(np.clip(m * 255, 0, 255).astype(np.uint8), "L").resize((w, h), Image.BILINEAR)
    return np.asarray(big, np.float32) / 255.0


def _slide(a, r, fn, axis):
    """max (grow) or min (shrink) over a window of 2r+1 pixels along one axis, like the window's preview"""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    f = maximum_filter1d if fn == "max" else minimum_filter1d
    return f(a, size=2 * r + 1, axis=axis, mode="nearest")


def refine(m, threshold=0.5, softness=0.1, grow=0):
    """The matte -> alpha (0..1), with the refining controls (see the top of this file). Mirrors the window's
    preview (app.js: cutRefine)."""
    t = float(np.clip(threshold, 0.01, 0.99))
    s = float(np.clip(softness, 0.0, 1.0))
    lo, hi = t - s / 2, t + s / 2
    if hi - lo < 1e-3:
        a = (m >= t).astype(np.float32)
    else:
        a = np.clip((m - lo) / (hi - lo), 0, 1)
        a = a * a * (3 - 2 * a)   # smoothstep
    g = int(round(grow or 0))
    if g:
        fn = "max" if g > 0 else "min"
        a = _slide(_slide(a, abs(g), fn, 1), abs(g), fn, 0)
    return a.astype(np.float32)


def clean_bits(a, keep_frac=0.004):
    """drop small separate specks (less than 0.4 % of the picture), keep everything big"""
    import cv2
    solid = (a > 0.5).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(solid, 8)
    if n <= 2:
        return a
    min_area = keep_frac * a.size
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    drop = np.zeros(n, bool)
    for i in range(1, n):
        if i != biggest and stats[i, cv2.CC_STAT_AREA] < min_area:
            drop[i] = True
    if not drop.any():
        return a
    # take the dropped bits out together with their soft edges
    gone = drop[labels].astype(np.uint8)
    gone = cv2.dilate(gone, np.ones((5, 5), np.uint8))
    return a * (1 - gone)


def apply_fix(alpha, data_url):
    """✍ Cut out's touch-ups (a PNG painted on the preview, any size): red = keep, blue = take away"""
    import base64
    import io
    h, w = alpha.shape
    raw = base64.b64decode(str(data_url).split(",", 1)[-1])
    f = np.asarray(Image.open(io.BytesIO(raw)).convert("RGBA").resize((w, h), Image.NEAREST))
    on = f[..., 3] > 127
    keep = on & (f[..., 0] > 127)
    gone = on & (f[..., 2] > 127) & ~keep
    out = alpha.copy()
    out[keep] = 1.0
    out[gone] = 0.0
    return out


def fix_edge_colours(rgb, a, radius=6):
    """In the see-through edge, use colours from inside the subject (spread outwards), so no fringe of the old
    background stays around it."""
    import cv2
    img = rgb.astype(np.float32)
    inner = (a > 0.95).astype(np.float32)
    if inner.sum() < 16:
        return rgb
    k = (radius * 2 + 1, radius * 2 + 1)
    num = cv2.GaussianBlur(img * inner[..., None], k, radius)
    den = cv2.GaussianBlur(inner, k, radius)[..., None]
    spread = np.where(den > 1e-3, num / np.maximum(den, 1e-3), img)
    w = np.clip((0.95 - a) / 0.95, 0, 1)[..., None]   # the more see-through, the more of the spread colour
    w = np.where(a[..., None] > 0.01, w, 0)
    return np.clip(img * (1 - w) + spread * w, 0, 255).astype(np.uint8)


def compose(image, alpha, background=None, fix_edges=True):
    """-> PIL RGBA (background None / "transparent") or RGB on a colour ("#rrggbb")."""
    rgb = np.asarray(image.convert("RGB"))
    if fix_edges:
        rgb = fix_edge_colours(rgb, alpha)
    a8 = np.clip(alpha * 255 + 0.5, 0, 255).astype(np.uint8)
    if not background or background == "transparent":
        return Image.fromarray(np.dstack([rgb, a8]), "RGBA")
    c = str(background).lstrip("#")
    try:
        col = np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], np.float32)
    except ValueError:
        col = np.array([255, 255, 255], np.float32)
    out = rgb.astype(np.float32) * alpha[..., None] + col * (1 - alpha[..., None])
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8), "RGB")


def selection_png(alpha, width, height, threshold=0.5):
    """the subject as a painted selection (pink where it is), the size of the painting area -> PNG bytes"""
    import io
    m = Image.fromarray((alpha >= threshold).astype(np.uint8) * 255, "L").resize((int(width), int(height)), Image.BILINEAR)
    on = np.asarray(m) >= 128
    rgba = np.zeros((on.shape[0], on.shape[1], 4), np.uint8)
    rgba[on] = (255, 64, 129, 255)
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG")
    return buf.getvalue()

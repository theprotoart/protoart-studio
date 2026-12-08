"""🌊 What a depth map can do to a picture (Tools → 🌊 Depth effects, and Chain's 🧰 Tool steps), with the app's own code.

Each effect takes the picture (RGB uint8, H × W × 3) and its depth (float32 0..1, H × W, near = 1, from Depth Anything V2,
the same map Tools → Depth map makes):
  🔭 lens_blur  : portrait mode: what's at the focus distance stays sharp, nearer and farther things blur more and more.
  🌫 fog        : mist that thickens with distance (and, if asked, cooler and paler far away).
  🎯 mask       : the near part or the far part as a mask (white = picked), for the next step to redraw only that.
  🧊 normal_map : which way each surface faces (RGB, OpenGL: green up; DirectX flips green), for 3-D and relighting.
  👓 stereo     : a 3-D picture: side by side (for a viewer or cross-eyed) or red-cyan (anaglyph glasses).
  🎬 camera_frames : a few seconds of slow camera move (push in, orbit, rise) from one picture: nearer things move more.
"""
import numpy as np

FOCUS = ("near", "middle", "far")
MOTIONS = ("push", "orbit", "rise", "pull")


def _depth(depth, shape):
    import cv2
    d = np.asarray(depth, np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    if d.max() > 1.5:
        d = d / 255.0
    if d.shape != tuple(shape[:2]):
        d = cv2.resize(d, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    lo, hi = float(np.percentile(d, 1)), float(np.percentile(d, 99))
    return np.clip((d - lo) / max(1e-6, hi - lo), 0, 1)


def focus_value(depth, focus="near", point=None):
    """The depth that stays sharp: at a point (x, y in 0..1), or "near" (the subject in front), "middle" or "far"."""
    d = np.asarray(depth, np.float32)
    if point is not None:
        h, w = d.shape
        x, y = int(np.clip(float(point[0]), 0, 1) * (w - 1)), int(np.clip(float(point[1]), 0, 1) * (h - 1))
        y0, y1, x0, x1 = max(0, y - 3), y + 4, max(0, x - 3), x + 4
        return float(np.median(d[y0:y1, x0:x1]))
    return float(np.percentile(d, {"near": 92, "middle": 50, "far": 8}.get(focus, 92)))


def lens_blur(rgb, depth, strength=0.5, focus="near", point=None, depth_of_field=0.08):
    """🔭 strength 0..1 (1: the farthest blur is ~2.5% of the picture's short side); depth_of_field: how deep the sharp
    slice is (0..1 of the depth range)."""
    import cv2
    img = np.asarray(rgb, np.uint8)
    d = _depth(depth, img.shape)
    f = focus_value(d, focus, point)
    away = np.clip(np.abs(d - f) - depth_of_field / 2, 0, None) / max(1e-6, 1 - depth_of_field / 2)
    rmax = max(0.0, float(strength)) * 0.025 * min(img.shape[:2])
    if rmax < 0.6:
        return img.copy()
    levels = 6
    radii = np.linspace(0, rmax, levels)
    stack = [img.astype(np.float32)]
    for r in radii[1:]:
        k = int(r * 2) * 2 + 1  # a round (disc) blur, like a lens
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)).astype(np.float32)
        stack.append(cv2.filter2D(img.astype(np.float32), -1, disc / disc.sum(), borderType=cv2.BORDER_REFLECT))
    pos = np.clip(cv2.GaussianBlur(away, (0, 0), 1.5) * (levels - 1), 0, levels - 1)
    lo = np.floor(pos).astype(np.int32)
    hi = np.minimum(lo + 1, levels - 1)
    t = (pos - lo)[..., None]
    out = np.zeros_like(stack[0])
    for i in range(levels):
        w = ((lo == i)[..., None] * (1 - t)) + ((hi == i)[..., None] * t)
        if w.any():
            out += stack[i] * w
    return np.clip(out, 0, 255).round().astype(np.uint8)


def fog(rgb, depth, amount=0.6, start=0.2, colour=(214, 219, 226), cool=True):
    """🌫 amount 0..1 at the far end; start: how far away it begins (0..1 of the depth range); cool: far colours paler
    and bluer, as in real air."""
    img = np.asarray(rgb, np.float32)
    d = _depth(depth, img.shape)
    far = 1 - d
    t = np.clip((far - start) / max(1e-6, 1 - start), 0, 1) ** 1.3 * float(np.clip(amount, 0, 1))
    t = t[..., None]
    if cool:
        grey = img.mean(-1, keepdims=True)
        img = img * (1 - 0.5 * t) + grey * (0.5 * t)
        img = img + t * np.array([-6, 0, 10], np.float32)
    out = img * (1 - t) + np.array(colour, np.float32) * t
    return np.clip(out, 0, 255).round().astype(np.uint8)


def mask(depth, keep="near", threshold=0.5, softness=0.05):
    """🎯 -> mask uint8 (255 = picked): what's nearer than `threshold` (keep "near") or farther (keep "far")."""
    import cv2
    d = np.asarray(depth, np.float32)
    if d.max() > 1.5:
        d = d / 255.0
    s = max(1e-3, float(softness))
    m = np.clip((d - (1 - float(threshold)) + s / 2) / s, 0, 1)  # threshold 0.5: the nearer half
    if keep == "far":
        m = 1 - m
    m = cv2.morphologyEx((m * 255).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return m


def auto_threshold(depth):
    """The depth that best splits the subject from the background (Otsu on the depth's histogram), as `threshold`."""
    import cv2
    df = np.clip(np.asarray(depth, np.float32), 0, 1)
    t, _ = cv2.threshold((df * 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = t / 255.0
    lo, hi = df[df <= t], df[df > t]
    cut = (float(lo.mean()) + float(hi.mean())) / 2 if lo.size and hi.size else 0.5  # halfway between the two groups
    return float(1 - cut)


def normal_map(depth, strength=4.0, directx=False):
    """🧊 -> RGB uint8. strength: how steep the surfaces read."""
    import cv2
    d = cv2.GaussianBlur(np.asarray(depth, np.float32), (0, 0), 1.2)
    if d.max() > 1.5:
        d = d / 255.0
    scale = float(strength) * max(d.shape) / 512.0
    dx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3) * scale
    dy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3) * scale
    n = np.dstack([-dx, dy if not directx else -dy, np.ones_like(d)])
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return ((n + 1) * 0.5 * 255).round().astype(np.uint8)


def _shift(img, d, px):
    """The picture seen from a little to the side: each pixel moved sideways by px × (its depth − the middle)."""
    import cv2
    h, w = d.shape
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, xs - px * (d - 0.5), ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def autostereogram(depth, strength=0.5, pattern=None, seed=0):
    """👓 Magic Eye: a repeating pattern whose repeats are pulled closer where the depth is near (Thimbleby, Inglis and
    Witten's linking method, one row at a time). pattern: an RGB tile to repeat (the picture itself, shrunk), or random
    colour dots. -> RGB uint8 the size of the depth."""
    import cv2
    d = np.asarray(depth, np.float32)
    h, w = d.shape
    period = max(24, w // 9)  # the far plane's repeat (about an eye gap on screen)
    mu = 0.25 + 0.2 * float(np.clip(strength, 0, 1))  # how much nearer the near plane is
    rng = np.random.default_rng(seed)
    if pattern is None:
        tile = rng.integers(0, 256, (h, period, 3), dtype=np.uint8)
    else:
        t = cv2.resize(np.asarray(pattern, np.uint8), (period, max(1, int(period * pattern.shape[0] / max(1, pattern.shape[1])))))
        tile = np.tile(t, (h // t.shape[0] + 1, 1, 1))[:h]
    sep = np.round(period * (1 - mu * d) / (1 - mu * d / 2)).astype(np.int32)  # the repeat at each pixel
    out = np.zeros((h, w, 3), np.uint8)
    for y in range(h):
        same = np.arange(w)
        s = sep[y]
        left = same - s // 2
        right = left + s
        ok = (left >= 0) & (right < w)
        for x in np.nonzero(ok)[0]:  # link the two pixels each eye sees as one point
            a, b = same[left[x]], right[x]
            while a != same[a]:
                a = same[a]
            same[b] = a
        row = out[y]
        for x in range(w):
            row[x] = tile[y, x % period] if same[x] == x else row[same[x]]
    return out


def stereo(rgb, depth, strength=0.5, mode="anaglyph"):
    """👓 mode "anaglyph" (red-cyan), "sbs" (side by side, left eye on the left) or "magic" (an autostereogram).
    strength 0..1 (1: ~3% of the width)."""
    img = np.asarray(rgb, np.uint8)
    d = _depth(depth, img.shape)
    if mode == "magic":  # random dots in the picture's own colours (a pattern needs fine detail for the eyes to lock on)
        import cv2
        rng = np.random.default_rng(0)
        pix = img.reshape(-1, 3)[rng.integers(0, img.shape[0] * img.shape[1], 4096)]
        dots = pix[rng.integers(0, len(pix), (img.shape[0], max(24, img.shape[1] // 9)))]
        dots = cv2.resize(dots, (dots.shape[1], dots.shape[0]), interpolation=cv2.INTER_NEAREST)
        return autostereogram(d, strength, pattern=dots)
    px = float(np.clip(strength, 0, 1)) * 0.03 * img.shape[1]
    left, right = _shift(img, d, px / 2), _shift(img, d, -px / 2)
    if mode == "sbs":
        return np.concatenate([left, right], axis=1)
    out = right.copy()
    lg = left.astype(np.float32)
    out[..., 0] = np.clip(0.299 * lg[..., 0] + 0.587 * lg[..., 1] + 0.114 * lg[..., 2], 0, 255).astype(np.uint8)
    return out


def camera_frames(rgb, depth, motion="push", seconds=4.0, amount=0.5, fps=24):
    """🎬 Frames (H × W × 3 uint8, an iterator) of a slow camera move: "push" in, "pull" back, "orbit" (side to side
    around the subject) or "rise". amount 0..1: how far the camera goes; nearer things move more (parallax). The picture
    is enlarged a little so the edges never show."""
    import cv2
    img = np.asarray(rgb, np.uint8)
    h, w = img.shape[:2]
    d = cv2.GaussianBlur(_depth(depth, img.shape), (0, 0), 2.0)
    n = max(2, int(round(float(seconds) * fps)))
    a = float(np.clip(amount, 0, 1))
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    cx, cy = (w - 1) / 2, (h - 1) / 2
    over = 1.0 + 0.06 * a  # the overscan that hides the edges
    for i in range(n):
        t = i / (n - 1)
        e = 0.5 - 0.5 * np.cos(np.pi * t)  # eased start and stop
        par = d - 0.5
        if motion in ("push", "pull"):
            z = (e if motion == "push" else 1 - e) * 0.18 * a
            k = over * (1 + z * (0.6 + 0.8 * d))  # nearer things grow more as the camera comes in
            mx, my = cx + (xs - cx) / k, cy + (ys - cy) / k
        elif motion == "orbit":
            s = np.sin(2 * np.pi * t) * 0.035 * a * w
            mx, my = cx + (xs - cx) / over - s * par, cy + (ys - cy) / over
        else:  # rise
            s = (e - 0.5) * 0.05 * a * h
            mx, my = cx + (xs - cx) / over, cy + (ys - cy) / over + s * par
        yield cv2.remap(img, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

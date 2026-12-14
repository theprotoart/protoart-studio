"""🎯 One-click masks for 🎚 Adjust: the sky, found without a model (instant, nothing to download).

The sky is the smooth, bright-ish area that reaches the top of the picture and has the colours of the sky seen
there: its colours are learned from the smooth parts of the top rows (blue, grey, white, a sunset's orange), every
pixel is scored by how close it is to them (lightness counts less, so the sky's fade to the horizon stays in) and by
how smooth it is (leaves, buildings and faces have texture), only the parts joined to the top are kept, small holes
are filled, and the edge is refined against the picture's own colours (branches against the sky stay out).
-> a float mask 0..1 at the picture's size, or None when there's no sky. The 👤 subject and the background come from
✂ Cut out's model (the `cutout` job, mode "mask") in the app.
"""
import numpy as np

SIDE = 640  # worked out at this size, then scaled up (soft, so that's fine)


def _lab(rgb):
    import cv2
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)


def sky(rgb):
    """rgb: uint8 H×W×3 -> float32 H×W mask (0..1), or None if no sky is found."""
    import cv2
    H, W = rgb.shape[:2]
    k = min(1.0, SIDE / max(H, W))
    small = cv2.resize(rgb, (max(8, round(W * k)), max(8, round(H * k))), interpolation=cv2.INTER_AREA) if k < 1 else rgb
    h, w = small.shape[:2]
    lab = _lab(small)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    tex = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (0, 0), max(1.0, w / 300))
    smooth = tex < 14.0
    # smooth areas (no edges or texture inside), split by every edge in the picture
    T = max(7.0, min(16.0, float(np.percentile(tex, 35)) * 1.5))
    smooth = (tex < T).astype(np.uint8)
    smooth = cv2.morphologyEx(smooth, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n_lab, labs, stats, _c = cv2.connectedComponentsWithStats(smooth, connectivity=4)
    if n_lab < 2:
        return None
    top = max(2, h // 10)
    L = lab[..., 0]
    med = float(np.median(L))
    keep = np.zeros((h, w), bool)
    for i in np.unique(labs[:top]):
        if i == 0 or stats[i, cv2.CC_STAT_AREA] < h * w * 0.004:
            continue
        reg = labs == i
        ys = np.nonzero(reg)[0]
        if (ys > h * 0.75).mean() > 0.25:  # mostly low in the picture: a floor, a wall, a road
            continue
        lab_r = lab[reg]
        bright = lab_r[:, 0].mean() >= med * 0.9
        bluish = lab_r[:, 2].mean() < 128 - 4  # (b below neutral: blue)
        if bright or bluish:
            keep |= reg
    if keep.mean() < 0.01:
        return None
    score = np.clip(1 - (tex - T * 0.6) / T, 0, 1)
    # holes (a bird, a gap in a cloud) filled; a branch or a roof that reaches into the sky stays out by its texture
    keep = keep.astype(np.uint8)
    holes = 1 - keep
    nh, hl, st, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    for i in range(1, nh):
        x, y, bw, bh, area = st[i]
        if area < h * w * 0.004 and y > 0 and y + bh < h and x > 0 and x + bw < w:
            keep[hl == i] = 1
    m = keep.astype(np.float32)
    # a soft edge that follows the picture: the hard mask blurred, then pulled towards the colour score
    m = cv2.GaussianBlur(m, (0, 0), max(1.0, w / 400))
    m = np.clip(m * (0.35 + 0.65 * np.clip(score * 1.6, 0, 1)) * 1.25, 0, 1)
    if k < 1:
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
    return m.astype(np.float32)


def to_png_data_url(mask, size=None):
    """float 0..1 mask -> a grey PNG data URL (white = selected), resized to size=(w, h) if given."""
    import base64
    import io
    import cv2
    from PIL import Image
    m = mask
    if size and (m.shape[1], m.shape[0]) != tuple(size):
        m = cv2.resize(m, tuple(int(v) for v in size), interpolation=cv2.INTER_LINEAR)
    buf = io.BytesIO()
    Image.fromarray(np.clip(m * 255 + 0.5, 0, 255).astype(np.uint8), "L").save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

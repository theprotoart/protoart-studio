"""🛹 Mockup (Image to image → Combine → Mockup): your design printed on a blank product (a skateboard deck, a
t-shirt, a mug, a phone case, a poster) exactly as it is: no AI redraw, so lettering and logos stay sharp.

  1. The product's outline: a picture with see-through parts (✂ Cut out) gives it directly; on a plain background
     it is found by itself (what differs from the border colour, the biggest piece, holes filled).
  2. The design placed in it: Fill (covers it), Fit (all of it shows) or Stretch, turned to the product's long side,
     then your scale, nudge and tilt; or pinned by 4 corners onto a product photographed at an angle.
  3. Printed, not pasted: the product's light and shade (wood grain, folds, shine) multiplied over the design, as
     much as "Print" says; dark details (a deck's bolt holes) show through.

Pure numpy / OpenCV, so a preview is quick enough to follow a slider."""
import numpy as np

MAX_PREVIEW = 900
_cache = {}  # path -> (mtime, RGBA array): the same two pictures are read again for every preview


class MockupError(ValueError):
    pass


def _load(path):
    import os
    from PIL import Image, ImageOps
    import pictures
    try:
        real = pictures.prepare(path)
        key = (str(real), os.path.getmtime(real))
    except Exception:
        raise MockupError(f"Couldn't open {path}.")
    hit = _cache.get(str(path))
    if hit and hit[0] == key:
        return hit[1]
    try:
        im = ImageOps.exif_transpose(Image.open(real))
        arr = np.asarray(im.convert("RGBA"))
    except Exception:
        raise MockupError(f"Couldn't read the picture {path}.")
    if len(_cache) > 4:
        _cache.clear()
    _cache[str(path)] = (key, arr)
    return arr


def _shrink(arr, side):
    import cv2
    h, w = arr.shape[:2]
    k = min(1.0, side / max(h, w))
    if k >= 1:
        return arr, 1.0
    return cv2.resize(arr, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA), k


def product_mask(rgba):
    """-> (mask float 0..1 at the picture's size, found: bool). See-through parts win; else the plain background."""
    import cv2
    a = rgba[..., 3]
    if a.min() < 250:  # a cut-out: its own outline
        return a.astype(np.float32) / 255, True
    rgb = rgba[..., :3].astype(np.int16)
    h, w = a.shape
    b = max(2, min(h, w) // 100)
    border = np.concatenate([rgb[:b].reshape(-1, 3), rgb[-b:].reshape(-1, 3), rgb[:, :b].reshape(-1, 3), rgb[:, -b:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    spread = np.abs(border - bg).max(axis=1)
    if np.percentile(spread, 75) > 40:  # not a plain background
        return np.ones((h, w), np.float32), False
    diff = np.abs(rgb - bg).max(axis=2)
    m = (diff > max(18, np.percentile(spread, 95) + 10)).astype(np.uint8)
    k = max(3, min(h, w) // 150) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return np.ones((h, w), np.float32), False
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (labels == big).astype(np.uint8)
    # fill holes (a deck's bolt holes, a shirt's print area): the outside is what the border reaches
    flood = np.pad(m, 1)  # (a ring of background round it, so the outside is one piece)
    cv2.floodFill(flood, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 1)
    m[flood[1:-1, 1:-1] == 0] = 1
    share = m.mean()
    if share < 0.02 or share > 0.97:
        return np.ones((h, w), np.float32), False
    m = cv2.GaussianBlur(m.astype(np.float32), (3, 3), 0)  # (a soft 1-pixel edge)
    return m, True


def area_box(mask):
    ys, xs = np.nonzero(mask > 0.5)
    if not len(xs):
        h, w = mask.shape
        return 0, 0, w, h
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def default_corners(box):
    x0, y0, x1, y1 = box
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _place(design, box, size, fit="fill", scale=1.0, dx=0.0, dy=0.0, angle=0.0, turn=0):
    """The design (RGBA) on a transparent layer the product's size: centred in the box, then scaled, nudged, tilted."""
    import cv2
    d = np.rot90(design, k=turn % 4) if turn % 4 else design
    dh, dw = d.shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    if fit == "stretch":
        sx, sy = bw / dw, bh / dh
    else:
        s = max(bw / dw, bh / dh) if fit == "fill" else min(bw / dw, bh / dh)
        sx = sy = s
    sx, sy = sx * scale, sy * scale
    cx, cy = x0 + bw / 2 + dx * bw, y0 + bh / 2 + dy * bh
    t = np.deg2rad(angle)
    c, s_ = np.cos(t), np.sin(t)
    # x' = R·S·(x - design centre) + area centre
    M = np.array([[c * sx, -s_ * sy, 0], [s_ * sx, c * sy, 0]], np.float64)
    M[:, 2] = [cx, cy] - M[:, :2] @ [dw / 2, dh / 2]
    w, h = size
    return cv2.warpAffine(d, M, (w, h), flags=cv2.INTER_LANCZOS4 if max(sx, sy) > 1 else cv2.INTER_AREA,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def _pin(design, corners, size, turn=0):
    """The design stretched onto 4 corners (top-left, top-right, bottom-right, bottom-left) of the product."""
    import cv2
    d = np.rot90(design, k=turn % 4) if turn % 4 else design
    dh, dw = d.shape[:2]
    src = np.float32([[0, 0], [dw, 0], [dw, dh], [0, dh]])
    M = cv2.getPerspectiveTransform(src, np.float32(corners))
    return cv2.warpPerspective(d, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def auto_turn(design_shape, box):
    """A quarter turn when the design and the product run different ways (a tall deck graphic on a deck lying flat)."""
    dh, dw = design_shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    return 1 if (dw >= dh) != (bw >= bh) and max(dw, dh) > 1.15 * min(dw, dh) and max(bw, bh) > 1.15 * min(bw, bh) else 0


def compose(product, design, o):
    """product, design: RGBA arrays. o: {fit, scale, dx, dy, angle, turn ("auto" | 0..3), blend (BLENDS), print
    0..1 (Multiply's texture), opacity 0..1, corners?}.
    -> (RGBA array, info {box, found, corners, turn})."""
    import cv2
    mask, found = product_mask(product)
    h, w = mask.shape
    box = area_box(mask) if found else (0, 0, w, h)
    turn = o.get("turn", "auto")
    turn = auto_turn(design.shape, box) if turn in (None, "auto") else int(turn)
    corners = o.get("corners")
    if corners:
        layer = _pin(design, corners, (w, h), turn)
        quad = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(quad, np.int32(np.round(corners)), 1)
        quad = quad.astype(np.float32)
        area = quad * mask if found else quad
    else:
        layer = _place(design, box, (w, h), o.get("fit", "fill"), float(o.get("scale", 1) or 1),
                       float(o.get("dx", 0) or 0), float(o.get("dy", 0) or 0), float(o.get("angle", 0) or 0), turn)
        area = mask
    base = product[..., :3].astype(np.float32)
    lum = base @ np.float32([0.299, 0.587, 0.114])
    inside = lum[(area > 0.5)]
    ref = float(np.percentile(inside, 92)) if inside.size else 255.0
    shade = np.clip(lum / max(ref, 1.0), 0, 1.15)[..., None]
    ink = blend(base, layer[..., :3].astype(np.float32), o.get("blend") or "multiply", shade,
                float(np.clip(o.get("print", 0.85), 0, 1)))
    opacity = float(np.clip(o.get("opacity", 1.0) if o.get("opacity") is not None else 1.0, 0, 1))
    a = (layer[..., 3:4].astype(np.float32) / 255) * area[..., None] * opacity
    out = base * (1 - a) + np.clip(ink, 0, 255) * a
    res = np.dstack([out.round().astype(np.uint8), product[..., 3]])
    return res, {"box": list(box), "found": bool(found), "corners": corners or default_corners(box), "turn": turn}


BLENDS = ("multiply", "softlight", "overlay", "normal")


def blend(base, design, mode, shade, texture):
    """How the design meets the product (0-255 floats). multiply: the product's light and shade over the design, as much
    as `texture` says (ink on wood); softlight / overlay: the design tints the product, its texture stays (a dyed or
    worn look; overlay is stronger); normal: the design as it is (a sticker)."""
    if mode == "normal":
        return design
    if mode in ("softlight", "overlay"):
        a, b = base / 255.0, design / 255.0
        if mode == "softlight":  # (the Pegtop soft light: smooth, no hard edge at mid grey)
            r = (1 - 2 * b) * a * a + 2 * b * a
        else:
            r = np.where(a < 0.5, 2 * a * b, 1 - 2 * (1 - a) * (1 - b))
        return np.clip(r, 0, 1) * 255.0
    return design * (1 - texture + texture * shade)


def scaled(o, k):
    """The placement for a smaller copy: corners scale with the picture; the rest is in fractions already."""
    if o.get("corners"):
        o = {**o, "corners": [[x * k, y * k] for x, y in o["corners"]]}
    return o


def preview(product_path, design_path, o, side=MAX_PREVIEW):
    """-> (RGBA small, info with box/corners in the FULL picture's pixels, scale)"""
    prod, k = _shrink(_load(product_path), side)
    des, _k = _shrink(_load(design_path), side * 2)
    res, info = compose(prod, des, scaled(o, k))
    info["box"] = [round(v / k) for v in info["box"]]
    info["corners"] = [[round(x / k), round(y / k)] for x, y in info["corners"]]
    info["scale"] = k
    return res, info


def full(product_path, design_path, o):
    return compose(_load(product_path), _load(design_path), o)

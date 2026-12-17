"""🛹 Mockup (Image to image → Combine → Mockup): your design printed on a blank product (a skateboard deck, a
t-shirt, a mug, a phone case, a poster) exactly as it is: no AI redraw, so lettering and logos stay sharp.

  1. The product's outline: a picture with see-through parts (✂ Cut out) gives it directly; on a plain background
     it is found by itself (what differs from the border colour, the biggest piece, holes filled).
  2. The design placed in it: Fill (covers it), Fit (all of it shows) or Stretch, turned to the product's long side,
     then your scale, nudge and tilt; or pinned by 4 corners onto a product photographed at an angle.
  3. Printed, not pasted: the product's light and shade (wood grain, folds, shine) multiplied over the design, as
     much as "Print" says; dark details (a deck's bolt holes) show through.
  4. 🌀 Wrapped (optional): Photoshop's Displace filter. A map of the product (its light and shade, or its depth from
     Depth Anything) pushes each part of the design sideways and up / down by how light or near it is there, so a
     print bends with the folds of a shirt or the curve of a mug. Horizontal and Vertical set how far, like Photoshop's
     scales; the map is blurred a little first (as Photoshop's guides advise) so the design bends instead of tearing.
  The print area can also be painted (🖌): then that is the outline, on any photo (a jersey on a person).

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


WRAP_REACH = 0.04  # 🌀 100% Horizontal / Vertical moves a part of the design up to 4% of the picture's long side


def wrap_map(product, depth=None):
    """🌀 The displacement map (float32 0..1 at the product's size): the given depth map (near = 1), else the product's
    own light and shade. Blurred a little, so the design bends with the folds rather than tearing at every speck."""
    import cv2
    h, w = product.shape[:2]
    if depth is not None:
        m = np.asarray(depth, np.float32)
        if m.ndim == 3:
            m = m[..., :3].mean(axis=2)
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        m = m / (255.0 if m.max() > 1.5 else 1.0)
    else:
        m = product[..., :3].astype(np.float32) @ np.float32([0.299, 0.587, 0.114]) / 255.0
    sigma = max(1.0, 0.004 * max(h, w))
    return cv2.GaussianBlur(m, (0, 0), sigma)


def wrap(layer, dmap, area, amount_x, amount_y):
    """🌀 Photoshop's Displace on the placed design (RGBA layer): each pixel comes from (x - dx, y - dy), where
    dx, dy = (map - the map's average over the print area) × the reach. Mid tones stay put, lighter / nearer parts push
    one way and darker / farther ones the other, so the design follows the shape under it."""
    import cv2
    ax, ay = float(amount_x or 0), float(amount_y or 0)
    if ax <= 0 and ay <= 0:
        return layer
    h, w = dmap.shape
    wt = area if area is not None and float(area.sum()) > 1 else np.ones_like(dmap)
    centre = float((dmap * wt).sum() / max(1e-6, float(wt.sum())))
    reach = WRAP_REACH * max(h, w)
    d = dmap - centre
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx = xs - d * (reach * min(ax, 2.0))
    my = ys - d * (reach * min(ay, 2.0))
    return cv2.remap(layer, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def compose(product, design, o, area=None, depth=None):
    """product, design: RGBA arrays. o: {fit, scale, dx, dy, angle, turn ("auto" | 0..3), blend (BLENDS), print
    0..1 (Multiply's texture), opacity 0..1, corners?, wrap_x / wrap_y 0..2 (🌀 how far the design bends; 0 = flat),
    wrap_map ("light" | "depth")}. area: a painted print area (float 0..1 at the product's size), used as the outline;
    depth: a depth map (near = light) for wrap_map "depth".
    -> (RGBA array, info {box, found, corners, turn})."""
    import cv2
    if o.get("blend") == "torn":  # 📜 the second picture shows through a torn hole where you painted
        return torn(product, design, o, area)
    if area is not None and float((area > 0.5).sum()) > 16:
        mask, found = area.astype(np.float32), True
    else:
        mask, found = product_mask(product)
    h, w = mask.shape
    box = area_box(mask) if found else (0, 0, w, h)
    turn = o.get("turn", "auto")
    if design is None:  # 🎨 a colour layer only
        if _hex(o.get("color")) is None:
            raise MockupError("Add your design (the picture to print on it), or pick a 🎨 colour.")
        design, turn = np.zeros((2, 2, 4), np.uint8), 0
    turn = auto_turn(design.shape, box) if turn in (None, "auto") else int(turn)
    corners = o.get("corners")
    colour = _hex(o.get("color"))
    if colour is not None:  # 🎨 a colour layer, clipped to the area (Photoshop's fill layer with a clipping mask)
        layer = np.zeros((h, w, 4), np.uint8)
        layer[..., :3], layer[..., 3] = colour, 255
        area = mask
    elif corners:
        layer = _pin(design, corners, (w, h), turn)
        quad = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(quad, np.int32(np.round(corners)), 1)
        quad = quad.astype(np.float32)
        area = quad * mask if found else quad
    else:
        layer = _place(design, box, (w, h), o.get("fit", "fill"), float(o.get("scale", 1) or 1),
                       float(o.get("dx", 0) or 0), float(o.get("dy", 0) or 0), float(o.get("angle", 0) or 0), turn)
        area = mask
    wx, wy = float(o.get("wrap_x") or 0), float(o.get("wrap_y") or 0)
    if (wx > 0 or wy > 0) and colour is None:  # 🌀 bent to follow the shape under it
        use_depth = o.get("wrap_map") == "depth" and depth is not None
        layer = wrap(layer, wrap_map(product, depth if use_depth else None), area, wx, wy)
    base = product[..., :3].astype(np.float32)
    lum = base @ np.float32([0.299, 0.587, 0.114])
    inside = lum[(area > 0.5)]
    ref = float(np.percentile(inside, 92)) if inside.size else 255.0
    shade = np.clip(lum / max(ref, 1.0), 0, 1.15)[..., None]
    ink = blend(base, layer[..., :3].astype(np.float32), o.get("blend") or "multiply", shade,
                float(np.clip(o.get("print", 0.85), 0, 1)))
    opacity = float(np.clip(o.get("opacity", 1.0) if o.get("opacity") is not None else 1.0, 0, 1))
    a = (layer[..., 3:4].astype(np.float32) / 255) * area[..., None] * opacity
    if o.get("under"):  # 🎚 Blend If · Underlying layer: hidden over the product's darkest / lightest parts
        a = a * blend_if(lum, o["under"])[..., None]
    out = base * (1 - a) + np.clip(ink, 0, 255) * a
    res = np.dstack([out.round().astype(np.uint8), product[..., 3]])
    return res, {"box": list(box), "found": bool(found), "corners": corners or default_corners(box), "turn": turn}


BLENDS = ("multiply", "softlight", "overlay", "normal", "torn")


def _hex(c):
    """"#rrggbb" -> [r, g, b] (uint8), else None."""
    import re
    if isinstance(c, str) and re.fullmatch(r"#?[0-9a-fA-F]{6}", c.strip()):
        c = c.strip().lstrip("#")
        return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], np.uint8)
    return None


def blend_if(lum, under):
    """Photoshop's Blend If, Underlying Layer: [black, black_split, white_split, white] (0-255). Where the product
    under it is darker than `black` the layer is hidden, fading in up to `black_split` (Alt-dragging the triangle
    apart); the same at the light end, between `white_split` and `white`. -> 0..1 at the picture's size."""
    b0, b1, w0, w1 = [float(v) for v in (list(under) + [0, 0, 255, 255])[:4]]
    b1, w0 = max(b0, b1), min(w0, w1)
    vis = np.ones_like(lum, np.float32)
    if b1 > 0:
        vis *= np.clip((lum - b0) / max(b1 - b0, 1.0), 0, 1) if b1 > b0 else (lum >= b0).astype(np.float32)
    if w0 < 255:
        vis *= np.clip((w1 - lum) / max(w1 - w0, 1.0), 0, 1) if w1 > w0 else (lum <= w1).astype(np.float32)
    return vis


def _noise(h, w, cell, rng):
    """Smooth random values (-1..1) that change about every `cell` pixels."""
    import cv2
    gh, gw = max(2, int(h / cell) + 2), max(2, int(w / cell) + 2)
    return cv2.resize(rng.uniform(-1, 1, (gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)


def torn(product, design, o, area):
    """📜 Torn paper: the design (a second picture, lined up over the whole picture: Fill, then your scale and nudge)
    shows through a torn hole where `area` is painted, as a torn piece of paper: a ragged edge, a strip of white paper
    fibre round it (o["edge"] 0..1, how wide) and a soft shadow on the picture under it. o["seed"]: a different tear.
    -> (RGBA array, info)."""
    import cv2
    h, w = product.shape[:2]
    if area is None or float((area > 0.5).sum()) < 16:
        raise MockupError("🖌 Paint where the paper is torn (around the eyes, a face, an object) on picture 1.")
    side = float(max(h, w))
    rng = np.random.default_rng(int(o.get("seed") or 0) & 0xFFFFFFFF)
    layer = _place(design, (0, 0, w, h), (w, h), "fill", float(o.get("scale", 1) or 1),
                   float(o.get("dx", 0) or 0), float(o.get("dy", 0) or 0), float(o.get("angle", 0) or 0), 0)
    m = (area > 0.5).astype(np.uint8)
    # signed distance to the painted outline (pixels, + inside), so the tear can wander either side of it
    sd = cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)
    rough = (_noise(h, w, side / 18, rng) * 0.6 + _noise(h, w, side / 70, rng) * 0.3 + _noise(h, w, side / 260, rng) * 0.1)
    fibre = _noise(h, w, side / 400, rng) * 0.6 + _noise(h, w, side / 120, rng) * 0.4
    edge = float(np.clip(o.get("edge", 0.5) if o.get("edge") is not None else 0.5, 0, 1))
    reach = side * 0.014  # how far the tear wanders from the painted line
    width = side * (0.003 + 0.016 * edge)  # the white strip of paper
    soft = lambda x: np.clip(x + 0.5, 0, 1)  # noqa: E731  (a 1-pixel antialiased edge)
    hole = soft(sd + reach * rough)
    paper = soft(sd + reach * rough + width * (1.0 + 0.55 * fibre))
    sh_r = max(1.0, side * 0.006)
    shadow = cv2.GaussianBlur(paper, (0, 0), sh_r)
    shadow = cv2.warpAffine(shadow, np.float32([[1, 0, side * 0.003], [0, 1, side * 0.005]]), (w, h), borderMode=cv2.BORDER_CONSTANT)
    base = product[..., :3].astype(np.float32)
    out = base * (1 - 0.5 * shadow * (1 - paper))[..., None]
    tone = 236 + 14 * np.clip(_noise(h, w, side / 500, rng) * 0.5 + 0.5, 0, 1)  # paper: off-white, a little uneven
    near_hole = np.clip(1 + (sd + reach * rough) / max(1.0, width * 0.9), 0, 1)  # greyer fibres at the torn edge
    tone = tone - 28 * near_hole * np.clip(fibre * 0.5 + 0.5, 0, 1)
    pc = np.dstack([tone, tone - 2, tone - 7])
    out = out * (1 - paper[..., None]) + pc * paper[..., None]
    inner = 1 - 0.18 * np.clip(1 - cv2.GaussianBlur(hole, (0, 0), max(1.0, side * 0.002)), 0, 1)  # the photo's edge a touch darker
    a = hole[..., None] * (layer[..., 3:4].astype(np.float32) / 255)
    out = out * (1 - a) + layer[..., :3].astype(np.float32) * inner[..., None] * a
    res = np.dstack([np.clip(out, 0, 255).round().astype(np.uint8), product[..., 3]])
    return res, {"box": [0, 0, w, h], "found": True, "corners": default_corners((0, 0, w, h)), "turn": 0}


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


def _sized(a, shape):
    """A painted area (PIL / array, 0..255 or 0..1) or a depth map, at an (h, w) size, as float32 0..1."""
    import cv2
    if a is None:
        return None
    a = np.asarray(a, np.float32)
    if a.ndim == 3:
        a = a[..., 3] if a.shape[2] == 4 and a[..., 3].min() < 250 else a[..., :3].mean(axis=2)
    if a.max() > 1.5:
        a = a / 255.0
    h, w = shape[:2]
    return a if a.shape == (h, w) else cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)


def _depth(path):
    return None if not path else _load(path)[..., :3].mean(axis=2)


def preview(product_path, design_path, o, side=MAX_PREVIEW, area=None):
    """area: a painted print area (any size). -> (RGBA small, info with box/corners in the FULL picture's pixels, scale)"""
    prod, k = _shrink(_load(product_path), side)
    des = _shrink(_load(design_path), side * 2)[0] if design_path else None  # (none for a 🎨 colour layer)
    res, info = compose(prod, des, scaled(o, k), _sized(area, prod.shape), _sized(_depth(o.get("depth")), prod.shape))
    info["box"] = [round(v / k) for v in info["box"]]
    info["corners"] = [[round(x / k), round(y / k)] for x, y in info["corners"]]
    info["scale"] = k
    return res, info


def full(product_path, design_path, o, area=None):
    prod = _load(product_path)
    return compose(prod, _load(design_path) if design_path else None, o, _sized(area, prod.shape),
                   _sized(_depth(o.get("depth")), prod.shape))

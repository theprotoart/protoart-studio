"""📐 Perspective (Tools, Image to image, Library): straighten leaning buildings and walls seen at an angle, like a
photo editor's perspective tool.

The app (app/renderer/perspective.js) has the guides you place: two lines that should be vertical, two that should be
horizontal, both, or the four corners of something that should be a rectangle. It turns them into four points and
where they should go (with the Intensity slider), shows the result live, and sends the points here to make the
picture: one perspective warp (OpenCV, Lanczos) of the picture's own pixels, cut to the biggest straight-edged
rectangle inside it (or kept whole, with see-through corners).

auto_guides() finds the guides for ⚡ Auto: the long, nearly upright and nearly level straight edges in the picture
(OpenCV's line segment detector), two of each, as far apart as it can find.
"""
import math

import numpy as np

MAX_SIDE = 8192  # (a very strong correction can ask for a huge picture: it's scaled down to fit this)


def _gray(path, longest=1200):
    import cv2
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("L")
        W, H = im.size
        k = min(1.0, longest / max(W, H))
        if k < 1:
            im = im.resize((max(1, round(W * k)), max(1, round(H * k))), Image.LANCZOS)
        return np.asarray(im), k, (W, H)


def _segments(gray):
    import cv2
    try:
        lsd = cv2.createLineSegmentDetector(0)
        found = lsd.detect(gray)[0]
        segs = [] if found is None else found.reshape(-1, 4)
    except Exception:  # (an OpenCV without the detector: edges and the Hough transform instead)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
        found = cv2.HoughLinesP(edges, 1, np.pi / 360, 60, minLineLength=max(20, min(gray.shape) // 12), maxLineGap=6)
        segs = [] if found is None else found.reshape(-1, 4)
    return [tuple(map(float, s)) for s in segs]


def _pick_two(cands, along):
    """The best pair of guide lines: long, and far apart (along = 0: by x for upright lines, 1: by y for level ones)."""
    cands = sorted(cands, key=lambda c: -c["len"])[:24]
    best, score = None, 0.0
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            a, b = cands[i], cands[j]
            gap = abs(a["mid"][along] - b["mid"][along])
            s = gap * min(a["len"], b["len"])
            if s > score:
                best, score = (a, b), s
    if not best:
        return None
    a, b = sorted(best, key=lambda c: c["mid"][along])
    return [a["pts"], b["pts"]]


def auto_guides(path):
    """{"v": [line, line] or None, "h": [line, line] or None, "size": [W, H]}: each line two points [x, y] in the
    picture's own pixels (upright lines top first, level lines left first)."""
    gray, k, (W, H) = _gray(path)
    h, w = gray.shape
    short = min(w, h)
    ups, levels = [], []
    for x1, y1, x2, y2 in _segments(gray):
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < short * 0.08:
            continue
        ang = abs(math.degrees(math.atan2(dy, dx))) % 180  # 0 level, 90 upright
        if abs(ang - 90) < 22:
            top, bot = ((x1, y1), (x2, y2)) if y1 < y2 else ((x2, y2), (x1, y1))
            ups.append({"len": length, "mid": ((x1 + x2) / 2, (y1 + y2) / 2), "pts": [list(top), list(bot)]})
        elif min(ang, 180 - ang) < 22:
            left, right = ((x1, y1), (x2, y2)) if x1 < x2 else ((x2, y2), (x1, y1))
            levels.append({"len": length, "mid": ((x1 + x2) / 2, (y1 + y2) / 2), "pts": [list(left), list(right)]})
    v = _pick_two(ups, 0) if len(ups) >= 2 else None
    hz = _pick_two(levels, 1) if len(levels) >= 2 else None
    if v and abs(v[0][0][0] - v[1][0][0]) < w * 0.12:  # (two edges of the same pillar don't say much)
        v = None
    if hz and abs(hz[0][0][1] - hz[1][0][1]) < h * 0.12:
        hz = None
    def stretch(lines, along):  # each line drawn longer (the same slant), so its handles are easy to grab
        if not lines:
            return lines
        out = []
        for (ax, ay), (bx, by) in lines:
            if along == 1:  # upright: from 10 % to 90 % of the height
                t0, t1 = (h * 0.1 - ay) / ((by - ay) or 1e-6), (h * 0.9 - ay) / ((by - ay) or 1e-6)
            else:  # level: from 10 % to 90 % of the width
                t0, t1 = (w * 0.1 - ax) / ((bx - ax) or 1e-6), (w * 0.9 - ax) / ((bx - ax) or 1e-6)
            p = lambda t: [min(w, max(0.0, ax + (bx - ax) * t)), min(h, max(0.0, ay + (by - ay) * t))]
            out.append([p(t0), p(t1)])
        return out
    v, hz = stretch(v, 1), stretch(hz, 0)
    back = lambda lines: None if not lines else [[[round(p[0] / k, 1), round(p[1] / k, 1)] for p in line] for line in lines]
    return {"v": back(v), "h": back(hz), "size": [W, H]}


def biggest_rect(quad, cells=200):
    """The biggest axis-aligned rectangle inside a convex four-sided shape (the warped picture), as (x, y, w, h):
    the shape is laid on a grid, then the largest rectangle of inside cells (the histogram method)."""
    q = np.asarray(quad, dtype=np.float64)
    x0, y0 = q.min(axis=0)
    x1, y1 = q.max(axis=0)
    cw, ch = (x1 - x0) / cells, (y1 - y0) / cells
    xs = x0 + (np.arange(cells) + 0.5) * cw
    ys = y0 + (np.arange(cells) + 0.5) * ch
    gx, gy = np.meshgrid(xs, ys)
    inside = np.ones_like(gx, dtype=bool)
    for i in range(4):
        ax, ay = q[i]
        bx, by = q[(i + 1) % 4]
        cross = (bx - ax) * (gy - ay) - (by - ay) * (gx - ax)
        s = np.sign((bx - ax) * (q[(i + 2) % 4][1] - ay) - (by - ay) * (q[(i + 2) % 4][0] - ax)) or 1.0
        inside &= cross * s >= 0
    best = (0, 0, 0, 0, 0)  # area, row, col, rows, cols
    heights = np.zeros(cells, dtype=int)
    for r in range(cells):
        heights = np.where(inside[r], heights + 1, 0)
        stack = []
        for c in range(cells + 1):
            hgt = heights[c] if c < cells else 0
            start = c
            while stack and stack[-1][1] >= hgt:
                start, sh = stack.pop()
                area = sh * (c - start)
                if area > best[0]:
                    best = (area, r - sh + 1, start, sh, c - start)
            stack.append((start, hgt))
    _, r0, c0, rows, cols = best
    if not rows:
        return (float(x0), float(y0), float(x1 - x0), float(y1 - y0))
    # (shrunk by half a cell on each side, so no see-through edge is left)
    return (float(x0 + c0 * cw + cw / 2), float(y0 + r0 * ch + ch / 2), float(max(1, cols - 1) * cw), float(max(1, rows - 1) * ch))


def warp(path, src, dst, crop=True, box=None):
    """The picture straightened: src → dst (four points each, picture pixels). crop: cut to the biggest rectangle
    inside (box: the one the app showed, in the same output coordinates); else the whole warped picture with
    see-through corners. Returns a PIL image."""
    import cv2
    from PIL import Image, ImageOps
    s = np.float32(src).reshape(4, 2)
    d = np.float32(dst).reshape(4, 2)
    if cv2.contourArea(cv2.convexHull(s)) < 4 or cv2.contourArea(cv2.convexHull(d)) < 4:
        raise ValueError("The guide points are too close together: spread them out along straight edges.")
    M = cv2.getPerspectiveTransform(s, d)
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        im = im.convert("RGBA" if (crop is False or "A" in im.getbands()) else "RGB")
        arr = np.asarray(im)
    H, W = arr.shape[:2]
    # (the correction's horizon crossing the picture folds part of it through infinity: the copy came out blank)
    wz = [M[2, 0] * x + M[2, 1] * y + M[2, 2] for x, y in ((0, 0), (W, 0), (W, H), (0, H))]
    if min(wz) <= 0 or min(wz) / max(wz) < 0.2:
        raise ValueError("That correction is too strong for these guides (it would fold the picture over itself): "
                         "lower the Intensity, or put the guides on the edges of one wall instead of the whole street.")
    corners = cv2.perspectiveTransform(np.float32([[[0, 0]], [[W, 0]], [[W, H]], [[0, H]]]), M).reshape(4, 2)
    if crop:
        rect = biggest_rect(corners)
        if box:  # (the app's own, if it's inside: what you saw is what you get)
            bx, by, bw, bh = (float(box.get(k, 0)) for k in ("x", "y", "w", "h"))
            if bw > 1 and bh > 1 and bw * bh <= rect[2] * rect[3] * 1.02:
                rect = (bx, by, bw, bh)
    else:
        mn, mx = corners.min(axis=0), corners.max(axis=0)
        rect = (float(mn[0]), float(mn[1]), float(mx[0] - mn[0]), float(mx[1] - mn[1]))
    x, y, w, h = rect
    scale = min(1.0, MAX_SIDE / max(w, h, 1))
    T = np.array([[scale, 0, -x * scale], [0, scale, -y * scale], [0, 0, 1]], dtype=np.float64)
    out_w, out_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    border = (0, 0, 0, 0) if arr.shape[2] == 4 else (0, 0, 0)
    out = cv2.warpPerspective(arr, T @ M, (out_w, out_h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=border)
    return Image.fromarray(out)

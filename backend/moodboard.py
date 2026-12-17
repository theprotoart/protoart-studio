"""🧩 Moodboard: several pictures on one board (a grid, a masonry of columns, or one big picture with the rest
beside it), with a gap, a background colour, rounded corners, an optional title and a strip of the pictures' main
colours. No AI: the board is a picture like any other, to keep, to share, or to give a model as the look to follow
(Chain's "Moodboard → a new picture in its look", Image to image's Edit with words)."""
import math

import numpy as np

LAYOUTS = ("grid", "masonry", "hero")
RATIOS = {"square": (1, 1), "portrait": (4, 5), "landscape": (16, 9), "story": (9, 16)}
MAX_PICTURES = 12


class MoodboardError(Exception):
    pass


def _hex(c, default=(244, 241, 236)):
    c = str(c or "").strip().lstrip("#")
    if len(c) == 6:
        try:
            return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))
        except ValueError:
            pass
    return default


def _cover(im, w, h):
    """The picture cut to fill w × h (centred), as a CSS background-size: cover."""
    from PIL import Image
    k = max(w / im.width, h / im.height)
    nw, nh = max(1, math.ceil(im.width * k)), max(1, math.ceil(im.height * k))
    im = im.resize((nw, nh), Image.LANCZOS)
    x, y = (nw - w) // 2, (nh - h) // 2
    return im.crop((x, y, x + w, y + h))


def _rounded(w, h, r):
    from PIL import Image, ImageDraw
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, w - 1, h - 1), radius=max(0, int(r)), fill=255)
    return m


def grid_boxes(n, W, H, gap):
    """n cells filling W × H: as many columns as makes the cells closest to square."""
    best = None
    for cols in range(1, n + 1):
        rows = math.ceil(n / cols)
        cw, ch = (W - gap * (cols - 1)) / cols, (H - gap * (rows - 1)) / rows
        score = abs(math.log(max(cw, 1) / max(ch, 1))) + 0.15 * (cols * rows - n)
        if best is None or score < best[0]:
            best = (score, cols, rows)
    _, cols, rows = best
    boxes = []
    for i in range(n):
        r, c = divmod(i, cols)
        in_row = min(cols, n - r * cols)  # the last row's cells spread out to fill it
        cw = (W - gap * (in_row - 1)) / in_row
        ch = (H - gap * (rows - 1)) / rows
        x, y = c * (cw + gap), r * (ch + gap)
        boxes.append((round(x), round(y), round(x + cw), round(y + ch)))
    return boxes


def masonry_boxes(aspects, W, H, gap):
    """Columns of pictures at their own shapes, each column stretched to the full height (Pinterest-like)."""
    n = len(aspects)
    cols = max(1, min(4, round(math.sqrt(n * (W / H)))))
    groups = [[] for _ in range(cols)]
    heights = [0.0] * cols
    for i, a in enumerate(aspects):  # (into the shortest column, in order)
        c = heights.index(min(heights))
        groups[c].append(i)
        heights[c] += 1.0 / max(a, 0.05)
    cw = (W - gap * (cols - 1)) / cols
    boxes = [None] * n
    for c, idx in enumerate(groups):
        if not idx:
            continue
        free = H - gap * (len(idx) - 1)
        total = sum(1.0 / max(aspects[i], 0.05) for i in idx)
        y = 0.0
        for i in idx:
            h = free * (1.0 / max(aspects[i], 0.05)) / total
            x = c * (cw + gap)
            boxes[i] = (round(x), round(y), round(x + cw), round(y + h))
            y += h + gap
    return boxes


def hero_boxes(n, W, H, gap):
    """The first picture big on the left (two thirds), the others stacked in a grid on the right."""
    if n == 1:
        return [(0, 0, W, H)]
    big_w = round((W - gap) * (0.62 if W >= H else 1.0))
    if W >= H:
        rest = grid_boxes(n - 1, W - big_w - gap, H, gap)
        return [(0, 0, big_w, H)] + [(x + big_w + gap, y, x2 + big_w + gap, y2) for x, y, x2, y2 in rest]
    big_h = round((H - gap) * 0.6)
    rest = grid_boxes(n - 1, W, H - big_h - gap, gap)
    return [(0, 0, W, big_h)] + [(x, y + big_h + gap, x2, y2 + big_h + gap) for x, y, x2, y2 in rest]


def palette(images, k=5, seed=0):
    """The pictures' k main colours (k-means on a small sample of their pixels), darkest first."""
    px = []
    for im in images:
        a = np.asarray(im.convert("RGB").resize((48, 48)), np.float32).reshape(-1, 3)
        px.append(a)
    data = np.concatenate(px)
    # (a farthest-point start: each first guess as far as can be from the ones before, so distinct colours stay distinct)
    cent = [data[np.argmin(((data - data.mean(0)) ** 2).sum(1))]]
    while len(cent) < min(k, len(data)):
        d = np.min([((data - c) ** 2).sum(1) for c in cent], axis=0)
        cent.append(data[int(d.argmax())])
    cent = np.array(cent, np.float32)
    for _ in range(12):
        d = ((data[:, None, :] - cent[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        for j in range(len(cent)):
            sel = data[lab == j]
            if len(sel):
                cent[j] = sel.mean(0)
    cent = sorted((tuple(int(v) for v in c) for c in cent), key=lambda c: 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2])
    return cent


def compose(images, o=None):
    """images: PIL pictures (2-12). o: {layout, ratio, size (long side), gap (fraction of the size), radius (fraction
    of a cell's short side), bg ("#rrggbb"), title, palette (bool)} -> RGB picture."""
    from PIL import Image, ImageDraw, ImageFont
    o = o or {}
    if not images:
        raise MoodboardError("Pick at least two pictures for the moodboard.")
    images = [im.convert("RGB") for im in images[:MAX_PICTURES]]
    rw, rh = RATIOS.get(o.get("ratio") or "landscape", RATIOS["landscape"])
    long_side = int(max(512, min(4096, int(o.get("size") or 2048))))
    W, H = (long_side, round(long_side * rh / rw)) if rw >= rh else (round(long_side * rw / rh), long_side)
    gap = int(round(max(0.0, min(0.08, float(o.get("gap", 0.015)))) * long_side))
    margin = gap
    bg = _hex(o.get("bg"))
    title = str(o.get("title") or "").strip()[:80]
    pal = bool(o.get("palette", True))
    top = 0
    font = None
    if title:
        size = max(18, round(long_side * 0.035))
        for name in ("/System/Library/Fonts/Supplemental/Georgia.ttf", "/System/Library/Fonts/Helvetica.ttc",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", "DejaVuSans.ttf"):
            try:
                font = ImageFont.truetype(name, size)
                break
            except OSError:
                continue
        font = font or ImageFont.load_default()
        top = round(size * 1.9)
    strip = round(long_side * 0.045) if pal else 0
    area_w, area_h = W - 2 * margin, H - 2 * margin - top - (strip + gap if strip else 0)
    layout = o.get("layout") if o.get("layout") in LAYOUTS else "grid"
    if layout == "masonry":
        boxes = masonry_boxes([im.width / im.height for im in images], area_w, area_h, gap)
    elif layout == "hero":
        boxes = hero_boxes(len(images), area_w, area_h, gap)
    else:
        boxes = grid_boxes(len(images), area_w, area_h, gap)
    board = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(board)
    radius_f = max(0.0, min(0.5, float(o.get("radius", 0.04))))
    for im, (x0, y0, x1, y1) in zip(images, boxes):
        w, h = max(1, x1 - x0), max(1, y1 - y0)
        cell = _cover(im, w, h)
        r = radius_f * min(w, h)
        board.paste(cell, (margin + x0, margin + top + y0), _rounded(w, h, r) if r >= 1 else None)
    if title:
        lum = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
        d.text((margin, margin + top * 0.12), title, fill=(30, 28, 26) if lum > 128 else (240, 238, 232), font=font)
    if strip:
        cols = palette(images)
        y0 = H - margin - strip
        sw = (W - 2 * margin - gap * (len(cols) - 1)) / len(cols)
        for i, c in enumerate(cols):
            x0 = margin + i * (sw + gap)
            d.rounded_rectangle((round(x0), y0, round(x0 + sw), y0 + strip), radius=round(strip * 0.25), fill=c)
    return board

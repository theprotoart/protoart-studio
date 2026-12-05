"""🧱 Canvas (Image to image): a board you grow one frame at a time. The page sends what's under the frame as a
picture with see-through parts (the empty board); this turns it into what the inpainting step needs:

  * the picture to start from: the empty part pre-filled with blurred, stretched colours from what is there (like
    ↔ Expand does) plus a little noise, so the model has something sensible to start from;
  * the mask (white = draw here): the empty part, reaching a little into what's there so the seam is redrawn too;
  * the paste-back mask (an alpha picture): where the new pixels go on the board, softened at the edges.

A frame that is all picture is a "redraw this part" (the whole frame, softened at its edges); a frame that is all
empty is a new picture from scratch."""
import numpy as np

OVERLAP = 24  # how far the redrawn seam reaches into the picture that's there (pixels)


def _blur(img, radius):
    from PIL import ImageFilter
    return img.filter(ImageFilter.GaussianBlur(radius)) if radius > 0 else img


def prep(rgba, overlap=OVERLAP, feather=12):
    """rgba: PIL RGBA (alpha < 128 = empty board). -> (start RGB, mask L, paste L, empty share 0..1)."""
    from PIL import Image
    rgba = rgba.convert("RGBA")
    w, h = rgba.size
    a = np.asarray(rgba.split()[-1]) >= 128
    empty = 1.0 - float(a.mean())
    rgb = np.asarray(rgba.convert("RGB")).astype(np.float32)
    rng = np.random.default_rng(0)
    if empty >= 0.999:  # nothing there yet: a new picture from scratch
        start = np.clip(np.full((h, w, 3), 128, np.float32) + rng.normal(0, 24, (h, w, 3)), 0, 255)
        full = Image.new("L", (w, h), 255)
        return Image.fromarray(start.astype(np.uint8)), full, full, 1.0
    if empty <= 0.001:  # all picture: redraw the whole frame, its edges blended into the board around it
        paste = Image.new("L", (w, h), 0)
        from PIL import ImageDraw
        ImageDraw.Draw(paste).rectangle([feather, feather, w - 1 - feather, h - 1 - feather], fill=255)
        return rgba.convert("RGB"), Image.new("L", (w, h), 255), _blur(paste, feather / 2), 0.0
    # partly empty: fill the empty part with what's around it, blurred (a normalised blur spreads the colours out)
    keep = a.astype(np.float32)
    filled = rgb * keep[..., None]
    radius = max(w, h) / 12
    num = np.asarray(_blur(Image.fromarray(filled.astype(np.uint8)), radius)).astype(np.float32)
    den = np.asarray(_blur(Image.fromarray((keep * 255).astype(np.uint8)), radius)).astype(np.float32)[..., None] / 255
    spread = num / np.maximum(den, 1e-3)
    if (den < 0.02).any():  # far from anything: the picture's average colour
        mean = rgb[a].mean(axis=0)
        spread = np.where(den < 0.02, mean, spread)
    spread = np.clip(spread + rng.normal(0, 18, spread.shape), 0, 255)
    start = np.where(a[..., None], rgb, spread).astype(np.uint8)
    hole = Image.fromarray(((~a) * 255).astype(np.uint8))
    from PIL import ImageFilter
    grown = hole.filter(ImageFilter.MaxFilter(2 * (overlap // 2) + 1)) if overlap else hole
    mask = _blur(grown, overlap / 3).point(lambda v: 255 if v > 8 else 0)  # (the model's own mask: firm)
    paste = _blur(grown, overlap / 2)  # where the new pixels go: soft over the seam
    paste = Image.fromarray(np.maximum(np.asarray(paste), np.asarray(hole)))  # (all of the empty part, always)
    return Image.fromarray(start), mask, paste, empty


def inner(rgba):
    """For the models that expand a picture outwards (↔ Expand: FLUX.2 Klein, the fast models, MiniMax-H3): the part
    of the frame that has picture in it (its bounding box) and how far the frame reaches past it on each side.
    -> ((x0, y0, x1, y1), {left, top, right, bottom}) or None when the frame is all empty or all picture."""
    a = np.asarray(rgba.convert("RGBA").split()[-1]) >= 128
    if a.all() or not a.any():
        return None
    ys, xs = np.nonzero(a)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    w, h = rgba.size
    return (x0, y0, x1, y1), {"left": x0, "top": y0, "right": w - x1, "bottom": h - y1}


def grow(w, h, fx, fy, fw, fh):
    """The board (w x h) after a fill of the frame at (fx, fy) (it may stick out on any side).
    -> (new w, new h, dx, dy): the old board goes at (dx, dy) on the new one."""
    dx, dy = max(0, -fx), max(0, -fy)
    return max(w, fx + fw) + dx, max(h, fy + fh) + dy, dx, dy

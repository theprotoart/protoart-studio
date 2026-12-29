"""🎨 Style transfer: the style picture cut into a collage of swatches before the edit model sees it.

Given the whole style picture, an edit model also copies bits of its SUBJECT (an elf's teal hair turned up on a
rabbit). Cut into shuffled, flipped pieces, the picture keeps its medium, line, shading, palette and texture, but no
character, face or layout is left to copy. The pieces are taken where the picture has the most going on (the
subject's rendering, not a plain background)."""
import random

from PIL import Image, ImageOps, ImageStat


def swatch(im, seed=0, size=1024, cols=4, rows=4):
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    side = max(32, int(min(w, h) * 0.2))  # (small pieces: no whole eye, ear or face survives)
    rng = random.Random(int(seed) & 0xFFFFFFFF)
    # candidate squares on a grid, the busiest (most detail) first, then a few at random so it isn't all one area
    cands = []
    step = max(16, side // 2)
    for y in range(0, max(1, h - side + 1), step):
        for x in range(0, max(1, w - side + 1), step):
            crop = im.crop((x, y, x + side, y + side))
            cands.append((sum(ImageStat.Stat(crop.convert("L")).stddev), x, y))
    cands.sort(reverse=True)
    n = cols * rows
    picks = [c for c in cands[: max(n, len(cands) // 2)]]
    rng.shuffle(picks)
    picks = picks[:n] or [(0, 0, 0)]
    cell = size // max(cols, rows)
    out = Image.new("RGB", (cell * cols, cell * rows), (255, 255, 255))
    for k in range(n):
        _, x, y = picks[k % len(picks)]
        p = im.crop((x, y, x + side, y + side)).resize((cell, cell), Image.LANCZOS)
        if rng.random() < 0.5:
            p = ImageOps.mirror(p)
        if rng.random() < 0.5:
            p = p.rotate(rng.choice((90, 180, 270)))
        out.paste(p, ((k % cols) * cell, (k // cols) * cell))
    return out

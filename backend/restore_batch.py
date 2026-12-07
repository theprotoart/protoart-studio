"""📁 Restore a folder: every old photo in a folder (and its subfolders) restored one after another, the results in a
second folder with the same subfolders and names. Ideas from Juiceman8686's Fibo 2 Batch Photo Restore (MIT): the grey
scanner edge trimmed, black-and-white photos kept black and white, a crash never leaving a broken file (written as
.part first), a photo that failed twice skipped and listed, and pressing Run again carrying on where it stopped.
Protoart Studio's own code (Apache-2.0); the restore itself is ✨ Edit with words with the model you pick."""
import json
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp", ".heic", ".heif"}
ATTEMPTS = "_restore_attempts.json"
FAILED = "_restore_failed.txt"
MAX_ATTEMPTS = 2

PROMPT_COLOUR = ("Restore this old photo: fix the fading and colour casts, remove the dust, spots, scratches, creases and "
                 "stains, and fill in torn or missing areas, with natural, faithful colours. Keep every face, expression, "
                 "hair, clothes, pose and the composition exactly the same, and keep the photo's film look and grain.")
PROMPT_BW = ("Restore this old black-and-white photo: fix the fading, remove the dust, spots, scratches, creases and "
             "stains, and fill in torn or missing areas. Keep it black and white, and keep every face, expression, "
             "clothes, pose and the composition exactly the same, with the photo's film look and grain.")
PROMPT_COLOURIZE = ("Repair and colourize this old photo: fix the cracks, scratches, stains and torn or missing areas, and "
                    "give it natural, realistic colours. Keep every face, expression, hair, clothes and the composition "
                    "exactly the same.")


def photos(folder, out_folder=None):
    """Every photo under folder (subfolders too), skipping folders that start with _ or . (so an output folder put
    inside the input folder is never read), sorted."""
    root = Path(folder)
    out = Path(out_folder).resolve() if out_folder else None
    found = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if any(part.startswith(("_", ".")) for part in rel.parts[:-1]) or p.name.startswith("."):
            continue
        if out is not None:
            try:
                p.resolve().relative_to(out)
                continue  # (inside the output folder)
            except ValueError:
                pass
        if p.is_file() and p.suffix.lower() in EXTS:
            found.append(p)
    return found


def result_path(src, in_folder, out_folder, png=False):
    rel = Path(src).relative_to(in_folder)
    return Path(out_folder) / rel.with_suffix(".png" if png else ".jpg")


def is_grey(image, limit=0.06):
    """A black-and-white (or sepia-toned) photo: hardly any colour in it."""
    import numpy as np
    a = np.asarray(image.convert("RGB").resize((256, 256)), np.float32) / 255.0
    sat = a.max(axis=2) - a.min(axis=2)
    return float(np.percentile(sat, 90)) < limit


def trim_scanner_edge(image, extra=0.005):
    """The grey (or black) scanner bed around a print: rows and columns at the edges that are one flat, even tone
    that isn't white (a white print border is part of the print and stays). Then a small inset (0.5 %)."""
    import numpy as np
    g = np.asarray(image.convert("L"), np.float32)
    h, w = g.shape

    def flat(v):  # a scanner-bed line: even and grey/black, not the white of a print border
        return v.std() < 7 and v.mean() < 225

    top = 0
    while top < h // 4 and flat(g[top]):
        top += 1
    bottom = h
    while bottom > h * 3 // 4 and flat(g[bottom - 1]):
        bottom -= 1
    left = 0
    while left < w // 4 and flat(g[top:bottom, left]):
        left += 1
    right = w
    while right > w * 3 // 4 and flat(g[top:bottom, right - 1]):
        right -= 1
    # only where the bed ends at a clear edge (a dark sky or a plain wall in the photo itself is flat too)
    edge = lambda a, b: abs(float(a.mean()) - float(b.mean())) > 20
    if top and not (top + 2 < h and edge(g[top - 1], g[top + 2])):
        top = 0
    if bottom < h and not (bottom - 3 >= 0 and edge(g[bottom], g[bottom - 3])):
        bottom = h
    if left and not (left + 2 < w and edge(g[top:bottom, left - 1], g[top:bottom, left + 2])):
        left = 0
    if right < w and not (right - 3 >= 0 and edge(g[top:bottom, right], g[top:bottom, right - 3])):
        right = w
    if (top, bottom, left, right) == (0, h, 0, w):
        return image, False
    dx, dy = int((right - left) * extra), int((bottom - top) * extra)
    return image.crop((left + dx, top + dy, right - dx, bottom - dy)), True


class Attempts:
    """How many times each photo was started (in the output folder), so a photo that keeps failing is skipped."""

    def __init__(self, out_folder):
        self.path = Path(out_folder) / ATTEMPTS
        try:
            self.data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            self.data = {}

    def count(self, rel):
        return int(self.data.get(str(rel), 0))

    def start(self, rel):
        self.data[str(rel)] = self.count(rel) + 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1))

    def failed(self, rel, why):
        with open(Path(self.path.parent) / FAILED, "a") as f:
            f.write(f"{rel}\t{why}\n")


def save(image, dest, grey=False):
    """Written as .part first and renamed, so a crash never leaves a broken file. JPEG 95 (PNG if asked)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    im = image.convert("L") if grey else image.convert("RGB")
    if dest.suffix.lower() == ".png":
        im.save(part, "PNG")
    else:
        im.save(part, "JPEG", quality=95)
    part.replace(dest)
    return dest

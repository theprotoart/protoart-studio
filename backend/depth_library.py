"""📌 Saved depth maps: depth maps kept like presets, to start a Chain from again (a 🖼 Picture step → 📌 Saved depth
map…). Kept small (the long side at most 768 px, greyscale PNG: a depth map has no fine detail worth keeping) in
<data folder>/depthmaps as "<name>_depth.png", so a guide recognises it as a map already made."""
import re
from pathlib import Path

import paths

MAX_SIDE = 768


def folder():
    d = Path(paths.HOME) / "depthmaps"
    d.mkdir(parents=True, exist_ok=True)
    return d


def safe_name(name):
    s = re.sub(r"[^\w\- ]+", "", str(name or "")).strip()[:60]
    return re.sub(r"\s+", " ", s) or "depth map"


def save(src, name):
    from PIL import Image
    p = Path(str(src or ""))
    if not p.is_file():
        raise ValueError("That depth map isn't there any more: run the chain again first.")
    nm = safe_name(name)
    out = folder() / f"{nm}_depth.png"
    k = 2
    while out.exists():
        out = folder() / f"{nm} {k}_depth.png"
        k += 1
    with Image.open(p) as im:
        g = im.convert("L")
        g.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
        g.save(out, optimize=True)
    return {"name": out.name[:-len("_depth.png")], "path": str(out), "width": g.width, "height": g.height}


def listing():
    out = []
    for f in sorted(folder().glob("*_depth.png"), key=lambda f: f.stat().st_mtime, reverse=True):
        out.append({"name": f.name[:-len("_depth.png")], "path": str(f), "saved": int(f.stat().st_mtime)})
    return out


def delete(name):
    f = folder() / f"{safe_name(name)}_depth.png"
    if f.parent == folder() and f.is_file():
        f.unlink()
        return True
    return False

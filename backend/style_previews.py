"""🎨 Style previews: one small picture per style, the same corgi in each (made on this Mac with "🐶 Make previews"
in the Styles grid), kept in ~/.protoartstudio/style-previews/<style id>.webp."""
import re
from pathlib import Path

import paths

SIZE = 256


def folder():
    return paths.HOME / "style-previews"


def _safe_id(style_id):
    s = re.sub(r"[^a-z0-9-]+", "-", str(style_id).lower()).strip("-")
    if not s or len(s) > 120:
        raise ValueError("bad style id")
    return s


def listing():
    d = folder()
    if not d.is_dir():
        return {}
    return {p.stem: str(p) for p in sorted(d.glob("*.webp"))}


def save(src, style_id):
    """The middle square of a finished picture, 256 x 256 WebP -> its path."""
    from PIL import Image, ImageOps
    sid = _safe_id(style_id)
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        side = min(im.size)
        left, top = (im.width - side) // 2, (im.height - side) // 2
        im = im.crop((left, top, left + side, top + side)).resize((SIZE, SIZE), Image.LANCZOS)
        d = folder()
        d.mkdir(parents=True, exist_ok=True)
        out = d / f"{sid}.webp"
        im.save(out, "WEBP", quality=82, method=6)
    return str(out)

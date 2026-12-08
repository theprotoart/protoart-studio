"""🔗 A Chain's recipe kept inside the pictures it made, like ComfyUI keeps its workflow in the PNGs it saves: drop the
picture back on the Chain canvas and the chain that made it opens. A PNG text chunk "protoart_chain" holds the chain
(steps, settings and cables; no file paths). The picture's pixels and its other text chunks (prompt and settings) are
kept as they are; JPEG pictures are left alone (saving them again would lose quality)."""
import json
import os
from pathlib import Path

KEY = "protoart_chain"
MAX = 2 * 1024 * 1024  # a chain is a few KB; anything this big isn't one


def embed(path, chain):
    """Write `chain` (a dict with kind "protoart_chain") into the PNG at `path`. -> True when written."""
    p = Path(path)
    if p.suffix.lower() != ".png" or not p.is_file() or not isinstance(chain, dict) or chain.get("kind") != KEY:
        return False
    text = json.dumps(chain, separators=(",", ":"))
    if len(text) > MAX:
        return False
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo
    with Image.open(p) as im:
        im.load()
        meta = PngInfo()
        for k, v in (im.info or {}).items():
            if isinstance(v, str) and k != KEY:
                meta.add_text(k, v)
        meta.add_text(KEY, text)
        tmp = p.with_name(p.name + ".part")
        im.save(tmp, "PNG", pnginfo=meta)
    os.replace(tmp, p)
    return True


def read(path):
    """-> the chain kept in the picture at `path`, or None."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            v = (im.info or {}).get(KEY)
        if isinstance(v, str) and len(v) <= MAX:
            d = json.loads(v)
            if isinstance(d, dict) and d.get("kind") == KEY and isinstance(d.get("nodes"), list):
                return d
    except Exception:  # noqa: BLE001  (not a picture, or not ours)
        return None
    return None

"""🧥 3D Mockup: the pictures and clips the 3D viewer (app/renderer/mockup3d.js) renders, saved to the Library.

The viewer draws everything itself (three.js, in the app); this only receives what it rendered:
  save_picture(data_url) -> a PNG file for edits.import_into_library
  Clip: start(fps, w, h) -> id; add(id, jpeg data URL) per frame; finish(id) -> (mp4, poster png, frames)
A clip is written as frames arrive (nothing kept in memory but the writer), and dropped if it's never finished.
"""
import base64
import io
import os
import threading
import time
import uuid
from pathlib import Path

MAX_SIDE = 4096          # a picture's longest side
MAX_FRAMES = 24 * 20     # 20 s at 24 fps
MAX_BYTES = 40_000_000   # one picture / frame, as sent
FPS = (12, 15, 24, 25, 30, 60)
STALE_S = 300            # a clip with no frame for 5 minutes is dropped

_clips = {}
_lock = threading.Lock()


class Mockup3DError(ValueError):
    pass


def _decode(data):
    from PIL import Image
    raw = str(data or "")
    if not raw:
        raise Mockup3DError("Nothing was rendered.")
    try:
        b = base64.b64decode(raw.split(",", 1)[-1], validate=False)
    except Exception:  # noqa: BLE001
        raise Mockup3DError("Couldn't read the rendered picture.")
    if len(b) > MAX_BYTES:
        raise Mockup3DError("That picture is too big.")
    try:
        im = Image.open(io.BytesIO(b))
        im.load()
    except Exception:  # noqa: BLE001
        raise Mockup3DError("Couldn't read the rendered picture.")
    if max(im.size) > MAX_SIDE:
        raise Mockup3DError(f"Pictures can be up to {MAX_SIDE} pixels on a side.")
    return im.convert("RGB")


def save_picture(data, folder):
    """The viewer's PNG/JPEG data URL -> a PNG in `folder` (for edits.import_into_library, which copies it)."""
    im = _decode(data)
    os.makedirs(folder, exist_ok=True)
    f = os.path.join(folder, f"mockup3d_{uuid.uuid4().hex[:8]}.png")
    im.save(f)
    return f, im.size


def _even(n):
    return max(2, int(n) // 2 * 2)


def _sweep(now=None):
    now = now or time.time()
    for cid, c in list(_clips.items()):
        if now - c["touched"] > STALE_S:
            _drop(cid)


def _drop(cid):
    c = _clips.pop(cid, None)
    if c:
        try:
            c["writer"].release()
        except Exception:  # noqa: BLE001
            pass
        Path(c["video"]).unlink(missing_ok=True)


def start(folder, fps, width, height, stem="mockup3d"):
    """A new clip writing to `folder`/<time>_<stem>_video.mp4 -> its id."""
    import faceswap_video as fv
    fps = int(fps) if int(fps or 0) in FPS else 24
    w, h = _even(width), _even(height)
    if max(w, h) > MAX_SIDE:
        raise Mockup3DError(f"Clips can be up to {MAX_SIDE} pixels on a side.")
    Path(folder).mkdir(parents=True, exist_ok=True)
    name = f"{time.strftime('%H%M%S')}_{stem}_{uuid.uuid4().hex[:4]}_video"
    video, poster = Path(folder) / f"{name}.mp4", Path(folder) / f"{name}.png"
    with _lock:
        _sweep()
        cid = uuid.uuid4().hex
        _clips[cid] = {"writer": fv.open_writer(video, fps, (w, h)), "video": str(video), "poster": str(poster),
                       "size": (w, h), "fps": fps, "frames": 0, "touched": time.time()}
    return cid


def add(cid, data):
    """One frame (a data URL) onto the clip; resized to the clip's size if it differs. -> frames so far."""
    import cv2
    import numpy as np
    with _lock:
        c = _clips.get(str(cid))
        if not c:
            raise Mockup3DError("That clip was stopped (or took too long); start it again.")
        if c["frames"] >= MAX_FRAMES:
            raise Mockup3DError(f"Clips can be up to {MAX_FRAMES // 24} seconds.")
        im = _decode(data)
        if im.size != c["size"]:
            im = im.resize(c["size"])
        if c["frames"] == 0:
            im.save(c["poster"])
        c["writer"].write(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR))
        c["frames"] += 1
        c["touched"] = time.time()
        return c["frames"]


def finish(cid):
    """Close the clip -> {video, poster, frames, fps, width, height}."""
    with _lock:
        c = _clips.pop(str(cid), None)
    if not c:
        raise Mockup3DError("That clip was stopped (or took too long); start it again.")
    c["writer"].release()
    if c["frames"] == 0:
        Path(c["video"]).unlink(missing_ok=True)
        raise Mockup3DError("The clip has no frames.")
    return {"video": c["video"], "poster": c["poster"], "frames": c["frames"], "fps": c["fps"],
            "width": c["size"][0], "height": c["size"][1]}


def cancel(cid):
    with _lock:
        _drop(str(cid))

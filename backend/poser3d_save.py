"""🎭 3D pose stage: the passes it hands over (PNG data URLs: the OpenPose skeleton, depth, the shaded mannequins,
normals) saved as pictures, and the people's points (OpenPose-18, as the stage projected them) beside the skeleton and
mannequin pictures as <picture>.keypoints.json, so 🦴 Krea 2's pose control draws its own skeleton from the exact
points instead of finding them again (krea2_pose / engine._krea2_pose_prepare)."""
import base64
import json
import time
from pathlib import Path

PASSES = ("openpose", "depth", "mannequin", "normal")
MAX_BYTES = 40 * 1024 * 1024  # (a 4096 px PNG is well under this)


def _png(data_url):
    if not isinstance(data_url, str) or not data_url.startswith("data:image/png;base64,"):
        raise ValueError("the stage sent something that isn't a PNG picture")
    raw = base64.b64decode(data_url.split(",", 1)[1], validate=True)
    if len(raw) > MAX_BYTES or not raw.startswith(b"\x89PNG"):
        raise ValueError("the stage's picture is too big or not a PNG")
    return raw


def people_op18(people):
    """the stage's flat [x, y, c, …] lists (18 points each) -> [[(x, y, c), …18], …]; a point not seen has c = 0"""
    out = []
    for flat in people or []:
        if not isinstance(flat, list) or len(flat) < 54:
            continue
        pts = []
        for i in range(18):
            x, y, c = (float(v or 0) for v in flat[3 * i:3 * i + 3])
            pts.append((x, y, 1.0 if c >= 1 else 0.0))
        if any(c for _, _, c in pts):
            out.append(pts)
    return out


def save(a, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    passes = a.get("passes") or {}
    w, h = int(a.get("width") or 1024), int(a.get("height") or 1024)
    people = people_op18(a.get("people"))
    out = {"people": len(people), "width": w, "height": h}
    for name in PASSES:
        if passes.get(name):
            p = folder / f"stage-{stamp}-{name}.png"
            p.write_bytes(_png(passes[name]))
            out[name] = str(p)
            if name in ("openpose", "mannequin") and people:
                Path(str(p) + ".keypoints.json").write_text(json.dumps(
                    {"version": "poser3d-openpose18/v1", "width": w, "height": h, "people": people}))
    if "openpose" not in out:
        raise ValueError("the stage didn't send its pose picture")
    return out


def read_points(picture):
    """<picture>.keypoints.json beside a stage picture -> (people OpenPose-18, (width, height)) or None"""
    f = Path(str(picture) + ".keypoints.json")
    if not f.is_file():
        return None
    try:
        d = json.loads(f.read_text())
        return [[tuple(map(float, pt)) for pt in person] for person in d["people"]], (int(d["width"]), int(d["height"]))
    except Exception:  # noqa: BLE001
        return None

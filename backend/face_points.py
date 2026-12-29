"""🎯 Face points: Google's GLR v4 small (google/glr-v4, Apache-2.0; a 33 MB TFLite ViT) finds 729 points on a face
(the face itself, eyes, irises, lips, tongue, nose, ears, neck and scalp) from a 448 × 448 crop around it. From them:
exact outlines of the face and its parts (in place of an oval), and measurements of the expression (how open the
mouth and eyes are, a smile) for 😀 Copy an expression.

Runs on the processor with LiteRT (ai-edge-litert, Apache-2.0), in a few hundredths of a second a face. The model is
downloaded once (~33 MB) the first time it's needed; without it (offline, or the library missing) everything falls
back to the old ovals.

The point groups (face_points_parts.json) were made from the model's own metadata.json: its 637 connectivity edges
form separate contours (the face mesh, each eye's rings and iris, the lips, the nose, the ears, the neck).
"""
import hashlib
import json
import shutil
import threading
from pathlib import Path

import numpy as np

import paths

REPO = "google/glr-v4"
SUBDIR = "v4_0/tflite/glr_head_small"
FILES = {  # name -> SHA-256 (checked after download)
    "model.tflite": "3bc19356b095dd4973e9781c771eb0838787f7dc5c3e1544b56c7670d01cb174",
    "metadata.json": "6e3426d4e9d84eeef0fc6fd29b00ed01ce7ea57d7da85e729a00c16bf41102b2",
}
SIZE = 448
EXPANSION = 0.2
DOWNLOAD_MB = 33
PARTS = json.loads((Path(__file__).resolve().parent / "face_points_parts.json").read_text())["parts"]

_lock = threading.Lock()
_runner = None


class FacePointsError(Exception):
    pass


def folder():
    return paths.WEIGHTS_DIR / "glr_v4_small"


def library_ok():
    try:
        import ai_edge_litert.interpreter  # noqa: F401
        return True
    except Exception:
        return False


def ready():
    d = folder()
    return library_ok() and all((d / f).is_file() for f in FILES)


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure(emit=None, allow_download=True):
    """The model files, downloaded once (and checked). -> True when ready."""
    if ready():
        return True
    if not library_ok():
        return False
    if not allow_download:
        return False
    import net
    if net.strict:  # Settings → Privacy → Strict offline: nothing is downloaded
        return False
    d = folder()
    d.mkdir(parents=True, exist_ok=True)
    if emit:
        emit({"type": "status", "msg": f"🎯 Downloading the face points model (one time, ~{DOWNLOAD_MB} MB; Google GLR v4, Apache-2.0)…"})
    was = net.is_online()
    net.set_online(True)  # (the app opens the connection only while something downloads)
    try:
        from huggingface_hub import hf_hub_download
        for name, sha in FILES.items():
            if (d / name).is_file():
                continue
            src = hf_hub_download(REPO, f"{SUBDIR}/{name}")
            if _sha(src) != sha:
                raise FacePointsError(f"The face points model's {name} didn't match its checksum, so it wasn't used.")
            tmp = d / (name + ".part")
            shutil.copyfile(src, tmp)
            tmp.replace(d / name)
    finally:
        net.set_online(was)
    return ready()


def _get_runner():
    global _runner
    if _runner is None:
        from ai_edge_litert.interpreter import Interpreter
        it = Interpreter(model_path=str(folder() / "model.tflite"), num_threads=2)
        it.allocate_tensors()
        _runner = it.get_signature_runner("serving_default")
    return _runner


def roi(box):
    """The model's crop around a face box [x0, y0, x1, y1] (pixels): a square grown by 20 %, as its metadata says.
    -> 2 × 3 affine matrix from picture pixels to the 448 × 448 crop."""
    x0, y0, x1, y1 = map(float, box[:4])
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0) * (1 + EXPANSION)
    s = SIZE / max(side, 1.0)
    return np.array([[s, 0, SIZE / 2 - cx * s], [0, s, SIZE / 2 - cy * s]], np.float32)


def find(image, box):
    """The 729 points of the face in `box` (PIL image, pixel box) -> (points [729, 2] in picture pixels, spread [729]
    in pixels: how unsure each point is), or None when the model isn't here."""
    if not ready():
        return None
    import cv2
    rgb = np.asarray(image.convert("RGB"))
    m = roi(box)
    crop = cv2.warpAffine(rgb, m, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    with _lock:
        out = _get_runner()(image=crop[None].astype(np.uint8))
    lm = np.asarray(out["landmarks_pixel"][0], np.float32)
    var = np.asarray(out["landmarks_variances"][0, :, 0], np.float32)
    inv = cv2.invertAffineTransform(m)
    pts = lm @ inv[:, :2].T + inv[:, 2]
    return pts, np.sqrt(np.maximum(var, 0)) / m[0, 0]


def hull(pts, names):
    """The convex outline of some point groups -> [[x, y], …] (picture pixels)."""
    import cv2
    idx = sorted({i for n in names for i in PARTS[n]})
    h = cv2.convexHull(pts[idx].astype(np.float32))
    return h[:, 0, :].tolist()


FACE = ("face", "eye_left", "eye_right", "mouth", "nose")
SHAPES = {  # what each choice outlines
    "face": FACE,
    "eyes": ("eye_left", "eye_right"),  # (two outlines, one per eye)
    "mouth": ("mouth",),
    "nose": ("nose",),
}


def outlines(pts, what="face"):
    """The outlines for a choice ('face', 'eyes', 'mouth', 'nose') -> list of polygons (picture pixels)."""
    import cv2
    if what == "eyes":
        return [hull(pts, ("eye_left",)), hull(pts, ("eye_right",))]
    if what == "nose":  # the nostrils and the bridge: from between the eyes down to the base of the nose
        le, re_ = pts[PARTS["eye_left"]], pts[PARTS["eye_right"]]
        d = np.linalg.norm(le[:, None, :] - re_[None, :, :], axis=2)
        i, j = np.unravel_index(np.argmin(d), d.shape)
        bridge = (le[i] + re_[j]) / 2
        base = pts[PARTS["nose"]]
        h = cv2.convexHull(np.vstack([base, bridge[None]]).astype(np.float32))
        return [h[:, 0, :].tolist()]
    return [hull(pts, SHAPES.get(what, FACE))]


def plausible(pts, box, spread=None):
    """Whether the points look like a real face in the box (a statue, a cartoon, a blank area or a back of a head can
    give nonsense): the model must be sure of them (its own spread: about 1 % of the box on real faces, 14-43 % on a
    blank picture or a plain oval) and the face outline about the size of the finder's box and centred near it.
    `box` must be the finder's box, never one made from these points."""
    import cv2
    x0, y0, x1, y1 = map(float, box[:4])
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    if spread is not None and float(np.median(np.asarray(spread)[PARTS["face"]])) / bw > 0.05:
        return False
    face = np.asarray(hull(pts, FACE), np.float32)
    area = cv2.contourArea(face)
    cx, cy = face.mean(0)
    return (0.3 * bw * bh < area < 3.5 * bw * bh and abs(cx - (x0 + x1) / 2) < 0.6 * bw and abs(cy - (y0 + y1) / 2) < 0.6 * bh)


def face_mask(size, polys, grow=0.0, blur=0.0):
    """A soft mask (PIL 'L') of polygons. grow / blur in pixels."""
    from PIL import Image, ImageDraw, ImageFilter
    m = Image.new("L", size, 0)
    d = ImageDraw.Draw(m)
    for p in polys:
        if len(p) >= 3:
            d.polygon([tuple(map(float, q)) for q in p], fill=255)
    if grow > 0.5:
        k = int(grow) * 2 + 1
        m = m.filter(ImageFilter.MaxFilter(min(k, 99)))
    if blur > 0.3:
        m = m.filter(ImageFilter.GaussianBlur(blur))
    return m


def expression(pts):
    """How open the mouth is, in words a picture model follows ('the mouth wide open'), plus the number (the lips'
    height over the distance between the eyes; closed lips measure about 0.05-0.12). Only the mouth: the eye rings
    don't measure eyelids reliably across faces, and the picture of the expression shows the rest."""
    le, re_ = pts[PARTS["eye_left"]].mean(0), pts[PARTS["eye_right"]].mean(0)
    ang = np.arctan2(le[1] - re_[1], le[0] - re_[0])
    c, s = np.cos(-ang), np.sin(-ang)
    q = (pts - (le + re_) / 2) @ np.array([[c, -s], [s, c]], np.float32).T  # the face made level
    eye_dist = float(np.linalg.norm(le - re_)) or 1.0
    mouth_h = float(np.ptp(q[PARTS["mouth"]][:, 1])) / eye_dist
    words = ("the mouth wide open" if mouth_h > 0.5 else "the mouth open" if mouth_h > 0.3
             else "the lips slightly parted" if mouth_h > 0.18 else "the mouth closed")
    return {"words": [words], "mouth_open": round(mouth_h, 3)}

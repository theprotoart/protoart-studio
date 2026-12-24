"""🦴 Krea 2 pose control: the Krea-2 Pose Control-LoRA (adhit-420/Krea-2-PoseControl-LoRA-checkpoints, MIT,
© 2026 Adhit; https://github.com/s-adhit/krea2-pose-control-LoRA) on the fast engine.

It isn't a ControlNet: the pose picture is drawn as its "PoseBridge" skeleton, encoded with Krea 2's own VAE, and
joins the image latent at every step through a wider input layer, with rank-64 deltas on every block. That is the
same layout as the Krea 2 depth Control-LoRA mflux loads (Krea2Controlnet: first.weight / first.bias and
blocks.<i>.<target>.A / B), so mflux runs it as it is (mlx_worker: the "control:" variant).

The skeleton must be the one it was trained on (render_coco17_people below, ported from the authors' MIT renderer):
17 COCO body points (no hands or face), 3 px lines in the OpenPose colours, white 4 px dots, on black.
"""
import hashlib
from pathlib import Path

REPO = "adhit-420/Krea-2-PoseControl-LoRA-checkpoints"
FILE = "release/krea2-pose-control-mix025.safetensors"
SHA256 = "6d97e9c2e102e07928fc8864346401a0d2e6082d610ca6b037c4704102e3f8d1"
MB = 862
MIN_RAM_GB = 24  # the whole Krea 2 with its text reader (mflux's Krea2Controlnet has no reader-apart mode)
LICENCE = "MIT (the pose control); Krea 2's own licence applies to the pictures"
STEPS, STRENGTH = 8, 1.0  # the authors' frozen settings (Turbo, 8 steps, no CFG); 1.25-1.5 holds the pose harder

# --- the authors' PoseBridge renderer (MIT), unchanged in what it draws
COCO_TO_BODY18 = (0, 15, 14, 17, 16, 5, 2, 6, 3, 7, 4, 11, 8, 12, 9, 13, 10)
BODY_LIMBS = ((1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
              (0, 1), (0, 14), (0, 15), (14, 16), (15, 17))
BODY_COLORS = ((255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0),
               (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255),
               (170, 0, 255), (255, 0, 255), (255, 0, 170))
LINE_WIDTH = 3
ENDPOINT_RADIUS = 4
# pose.py's OpenPose-18 order -> COCO-17 (pose.py made its 18 from COCO; this undoes it)
OP18_TO_COCO = {0: 0, 15: 1, 14: 2, 17: 3, 16: 4, 5: 5, 2: 6, 6: 7, 3: 8, 7: 9, 4: 10, 11: 11, 8: 12, 12: 13, 9: 14,
                13: 15, 10: 16}


def _body18(coco17, threshold):
    body = [[0.0, 0.0, 0.0] for _ in range(18)]
    for ci, bi in enumerate(COCO_TO_BODY18):
        x, y, s = (float(v) for v in coco17[ci])
        body[bi] = [x, y, s if s >= threshold else 0.0]
    ls, rs = body[5], body[2]
    if ls[2] > 0 and rs[2] > 0:
        body[1] = [(ls[0] + rs[0]) / 2.0, (ls[1] + rs[1]) / 2.0, min(ls[2], rs[2])]
    return body


def render_coco17_people(size, people, threshold=0.5):
    """people: lists of 17 [x, y, confidence] in COCO order, in the picture's pixels -> PIL RGB, black background"""
    from PIL import Image, ImageDraw
    w, h = (int(v) for v in size)
    canvas = Image.new("RGB", (w, h), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    for person in people:
        body = _body18(person, threshold)
        for i, (a, b) in enumerate(BODY_LIMBS):
            if body[a][2] > 0 and body[b][2] > 0:
                draw.line((tuple(int(round(v)) for v in body[a][:2]), tuple(int(round(v)) for v in body[b][:2])),
                          fill=BODY_COLORS[i], width=LINE_WIDTH)
        for x, y, c in body:  # (dots after all the lines, as trained)
            if c > 0:
                cx, cy = int(round(x)), int(round(y))
                draw.ellipse((cx - ENDPOINT_RADIUS, cy - ENDPOINT_RADIUS, cx + ENDPOINT_RADIUS, cy + ENDPOINT_RADIUS),
                             fill=(255, 255, 255))
    return canvas


def coco17_from_op18(person):
    """one pose.py person (18 OpenPose points, (x, y, score)) -> 17 COCO [x, y, score]"""
    out = [[0.0, 0.0, 0.0] for _ in range(17)]
    for op, ci in OP18_TO_COCO.items():
        x, y, s = person[op]
        out[ci] = [float(x), float(y), float(s)]
    return out


def raster(people_op18, src_size, size, threshold=0.3):
    """pose.py's people found in a picture of src_size -> the PoseBridge picture at size (the size drawn)"""
    sx, sy = size[0] / src_size[0], size[1] / src_size[1]
    people = [[[x * sx, y * sy, s] for x, y, s in coco17_from_op18(p)] for p in people_op18]
    return render_coco17_people(size, people, threshold=threshold)


def looks_like_a_skeleton(image):
    """a pose map already (coloured lines on black), not a photo or a mannequin"""
    import numpy as np
    a = np.asarray(image.convert("RGB").resize((128, 128)), np.float32)
    dark = (a.max(axis=2) < 24).mean()
    return dark > 0.8


def checkpoint(emit=None, allow_download=True):
    """The pose control file on this Mac (downloaded once, checked by SHA-256) -> its path"""
    from huggingface_hub import hf_hub_download
    try:
        p = hf_hub_download(REPO, FILE, local_files_only=True)
    except Exception:  # noqa: BLE001
        if not allow_download:
            raise
        if emit:
            emit({"type": "status", "msg": f"Downloading Krea 2's pose control (~{MB} MB, first time only)…"})
        p = hf_hub_download(REPO, FILE)
    p = Path(p)
    mark = p.with_name(p.name + ".sha-ok")
    if not (mark.exists() and mark.read_text().strip() == SHA256):
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        if h.hexdigest() != SHA256:
            raise RuntimeError("the downloaded Krea 2 pose control isn't the expected file (its checksum differs)")
        try:
            mark.write_text(SHA256)
        except OSError:
            pass
    return str(p)

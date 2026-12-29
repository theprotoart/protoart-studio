"""Face detailer (like ADetailer): find each face, redraw it larger with the same model and prompt,
and blend it back. Faces come out sharper and in the image's own style.

Also: helpers for inpainting masks and outpainting (expanding the canvas).
"""
import numpy as np


FIND_SIDE = 1600  # RetinaFace looks at a copy no bigger than this (faces in a group photo stay 100 px or more)


def detect_scaled(net, bgr, min_score, side=FIND_SIDE):
    """RetinaFace (facexlib) on a copy of the picture no bigger than `side`, its boxes and landmarks put back in the
    picture's pixels. On the full size a big photo (a 4000 × 6000 scan, a phone picture) made feature maps of several
    GB on the CPU: an 8 GB Mac swapped for many minutes on the first step of a face swap."""
    import cv2
    h, w = bgr.shape[:2]
    k = min(1.0, side / max(h, w))
    small = bgr if k >= 1.0 else cv2.resize(bgr, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    dets = net.detect_faces(small, conf_threshold=min_score)
    if dets is None or k >= 1.0:
        return dets
    dets = np.array(dets, dtype=np.float32)
    if dets.size:
        dets[:, :4] /= k
        dets[:, 5:15] /= k
    return dets


class FaceFinder:
    """RetinaFace (facexlib, already used by Restore faces). Runs on the CPU."""

    def __init__(self, weights_dir):
        import torch
        from facexlib.detection import init_detection_model
        self.torch = torch
        self.net = init_detection_model("retinaface_resnet50", half=False, device=torch.device("cpu"),
                                        model_rootpath=str(weights_dir))

    def find(self, image, min_score=0.6, min_size=24):
        """-> list of face boxes (x1, y1, x2, y2), biggest first"""
        import cv2
        bgr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        with self.torch.no_grad():
            dets = detect_scaled(self.net, bgr, min_score)
        boxes = []
        for d in dets if dets is not None else []:
            x1, y1, x2, y2 = [float(v) for v in d[:4]]
            if min(x2 - x1, y2 - y1) >= min_size:
                boxes.append((x1, y1, x2, y2))
        boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        return boxes


def face_prompts(text, n):
    """“prompt for face 1 || prompt for face 2 || …” (faces counted left to right) -> one prompt per face. Faces
    beyond the list use the last one; an empty part means that face keeps the main prompt."""
    parts = [p.strip() for p in (text or "").split("||")]
    if not parts:
        parts = [""]
    return [parts[min(k, len(parts) - 1)] for k in range(n)]


def exact_face(image, box):
    """🎯 The face's outline (picture pixels) from the face points model, or None (not downloaded, no library, or the
    points don't look like this face). Never downloads: face_outlines and the selection tool do that once."""
    try:
        import numpy as np
        import face_points as fp
        if not fp.ready():
            return None
        b = list(map(float, box[:4]))
        got = fp.find(image, b)
        if got is None or not fp.plausible(got[0], b, got[1]):  # (checked against the finder's own box)
            return None
        h = np.asarray(fp.hull(got[0], fp.FACE))  # then once more on the points' own face outline: tighter, as GLR expects
        again = fp.find(image, [*h.min(0), *h.max(0)])
        pts = again[0] if again is not None and fp.plausible(again[0], b, again[1]) else got[0]
        return fp.hull(pts, fp.FACE)
    except Exception as e:  # noqa: BLE001
        print("[detailer] exact face outline skipped:", e, flush=True)
        return None


def face_crop(image, box, padding=1.8, work=512, grow=0.18, blur=1.0, hair=False, exact=True):
    """Square region around a face, its size in the image, and the mask (ellipse) in work-size coords.
    grow: how far the mask reaches past the face (fraction of its width); blur: edge softness (1 = normal);
    hair: the mask also covers the hair above and beside the face. exact: the face's own outline from the face points
    model when it's on this Mac (else, or for a statue or cartoon it can't read, the oval)."""
    from PIL import Image, ImageDraw, ImageFilter
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * padding
    side = min(side, max(image.width, image.height))
    left = int(max(0, min(image.width - side, cx - side / 2)))
    top = int(max(0, min(image.height - side, cy - side / 2)))
    side_i = int(min(side, image.width - left, image.height - top))
    region = (left, top, left + side_i, top + side_i)
    crop = image.crop(region).resize((work, work), Image.LANCZOS)
    s = work / side_i
    fx1, fy1, fx2, fy2 = (x1 - left) * s, (y1 - top) * s, (x2 - left) * s, (y2 - top) * s
    g = max(0.0, min(1.0, float(grow))) * (fx2 - fx1)
    mask = Image.new("L", (work, work), 0)
    poly = None if hair or not exact else exact_face(image, box)
    if poly is not None:  # 🎯 the face's own outline (Google GLR face points), grown a little, in place of the oval
        ImageDraw.Draw(mask).polygon([((x - left) * s, (y - top) * s) for x, y in poly], fill=255)
        k = int(g * 0.5) * 2 + 1
        if k > 1:
            mask = mask.filter(ImageFilter.MaxFilter(min(k, 61)))
    elif hair:  # the hair: a taller, wider shape reaching up over the head and down to the ears
        fw = fx2 - fx1
        ImageDraw.Draw(mask).ellipse([fx1 - g - 0.25 * fw, fy1 - g - 0.55 * fw, fx2 + g + 0.25 * fw, fy2 + g], fill=255)
    else:
        ImageDraw.Draw(mask).ellipse([fx1 - g, fy1 - g * 1.4, fx2 + g, fy2 + g], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(max(0.5, work / 48 * max(0.1, min(4.0, float(blur))))))
    return crop, region, mask


def box_crop(image, box, padding=2.5, work=768, feather=0.12):
    """🖐 Square region around a box (a hand) with room around it, and a soft-edged RECTANGLE mask (the box made
    a third bigger) in work-size coords. A rectangle, not the hand's outline: a tight mask keeps a bad hand's shape,
    a box lets the model draw it again properly (the Impact Pack hand-fix finding: bbox, crop factor 2.5)."""
    from PIL import Image, ImageDraw, ImageFilter
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = min(max(x2 - x1, y2 - y1) * padding, max(image.width, image.height))
    left = int(max(0, min(image.width - side, cx - side / 2)))
    top = int(max(0, min(image.height - side, cy - side / 2)))
    side_i = int(max(8, min(side, image.width - left, image.height - top)))
    region = (left, top, left + side_i, top + side_i)
    crop = image.crop(region).resize((work, work), Image.LANCZOS)
    s = work / side_i
    # the hand and a margin round it are ALL new (a half-blended edge over the hand left see-through "ghost" fingers
    # where the old and the new hand disagreed); the soft edge is further out, over the background
    bw, bh = (x2 - x1) * s, (y2 - y1) * s
    rect = lambda g: [(x1 - left) * s - bw * g, (y1 - top) * s - bh * g, (x2 - left) * s + bw * g, (y2 - top) * s + bh * g]
    soft = Image.new("L", (work, work), 0)
    ImageDraw.Draw(soft).rectangle(rect(0.42), fill=255)
    soft = soft.filter(ImageFilter.GaussianBlur(max(1.0, min(bw, bh) * 0.12, work * feather / 12)))
    core = Image.new("L", (work, work), 0)
    ImageDraw.Draw(core).rectangle(rect(0.2), fill=255)
    from PIL import ImageChops
    mask = ImageChops.lighter(soft, core)
    return crop, region, mask


def paste_back(image, new_crop, region, mask):
    """Blend the redrawn face back using the (soft) mask."""
    from PIL import Image
    left, top, right, bottom = region
    size = (right - left, bottom - top)
    patch = new_crop.resize(size, Image.LANCZOS)
    m = mask.resize(size, Image.LANCZOS)
    out = image.copy()
    out.paste(patch, (left, top), m)
    return out


# ------------------------------------------------------------------ inpainting / outpainting
def decode_mask(data, size):
    """data: 'data:image/png;base64,...' or a file path. White (or opaque) = redraw. -> PIL 'L' at size."""
    import base64
    import io
    from PIL import Image
    if isinstance(data, str) and data.startswith("data:"):
        raw = base64.b64decode(data.split(",", 1)[1])
        im = Image.open(io.BytesIO(raw))
    else:
        im = Image.open(data)
    im.load()
    m = None
    if im.mode in ("RGBA", "LA") or "transparency" in im.info:
        a = im.convert("RGBA").split()[-1]  # painted strokes are opaque
        lo, _ = a.getextrema()
        if lo < 250:
            m = a
        # (else: opaque all over, a white-on-black mask saved with an alpha channel, as a canvas makes it: its alpha
        # says "everywhere" — read its light instead, or a marked area would change the whole picture)
    if m is None:
        m = im.convert("L")
    m = m.resize(size, Image.LANCZOS)
    return m.point(lambda v: 255 if v > 32 else 0)


def soften(mask, blur):
    from PIL import ImageFilter
    if blur and blur > 0:
        return mask.filter(ImageFilter.GaussianBlur(blur))
    return mask


def outpaint_canvas(image, left=0, right=0, top=0, bottom=0, overlap=16):
    """Bigger canvas with the picture placed inside. The new area is pre-filled with stretched,
    blurred edge colours (gives the model something sensible to start from) plus a little noise.
    -> (canvas RGB, mask L: white = area to fill)"""
    from PIL import Image, ImageDraw, ImageFilter
    w, h = image.size
    W, H = w + left + right, h + top + bottom
    base = image.convert("RGB").resize((W, H), Image.BICUBIC).filter(ImageFilter.GaussianBlur(max(W, H) / 24))
    arr = np.asarray(base).astype(np.float32)
    rng = np.random.default_rng(0)
    arr = np.clip(arr + rng.normal(0, 18, arr.shape), 0, 255).astype(np.uint8)
    canvas = Image.fromarray(arr)
    canvas.paste(image.convert("RGB"), (left, top))
    mask = Image.new("L", (W, H), 255)
    ov_l = overlap if left else 0
    ov_t = overlap if top else 0
    ov_r = overlap if right else 0
    ov_b = overlap if bottom else 0
    ImageDraw.Draw(mask).rectangle([left + ov_l, top + ov_t, left + w - 1 - ov_r, top + h - 1 - ov_b], fill=0)
    return canvas, mask.filter(ImageFilter.GaussianBlur(overlap / 2))

"""🖐 A correct hand shape to follow, for Fix hands (the idea of HandRefiner, MIT: a depth map of a well-formed hand
in the same pose guides the redraw; without its MeshGraphormer / MANO hand model, whose licence is research-only).

1. RTMPose-m (hand, 21 keypoints; OpenMMLab's architecture and decoding, Apache-2.0; weights tasmulaev/rtmpose-m-distill,
   Apache-2.0, a fine-tune of RTMPose-m Hand5, ~55 MB ONNX on Hugging Face) finds the wrist, the knuckles and the
   joints of each finger in the hand's box. Its skeleton always has five fingers, even on a drawn hand with six.
2. `render` draws a hand on that skeleton as a depth map (near = light): a rounded palm and five rounded fingers,
   widths in proportion to the hand's size. That is what Z-Image's Union ControlNet (depth) or Klein (a second
   picture) is given to follow while the hand is redrawn.

The preprocessing and SimCC decoding follow rtmlib (Apache-2.0): a square crop 1.25 × the box, mean/std of ImageNet
in RGB, argmax of simcc_x / simcc_y divided by the split ratio 2.
"""
import math

import numpy as np

REPO = "tasmulaev/rtmpose-m-distill"
FILE = "onnx/rtmpose-m-distill-256x256.onnx"
SIZE_MB = 55
INPUT = 256
SPLIT = 2.0
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)

# 21 keypoints: 0 wrist; thumb 1-4; index 5-8; middle 9-12; ring 13-16; little 17-20 (each: base knuckle → tip)
FINGERS = {"thumb": (1, 2, 3, 4), "index": (5, 6, 7, 8), "middle": (9, 10, 11, 12), "ring": (13, 14, 15, 16),
           "little": (17, 18, 19, 20)}
PALM = (0, 1, 2, 5, 9, 13, 17)
# width of each bone, in units of the hand's size (wrist → middle knuckle): base, middle, end bone
WIDTH = {"thumb": (0.30, 0.27, 0.23), "index": (0.22, 0.19, 0.17), "middle": (0.23, 0.20, 0.18),
         "ring": (0.21, 0.19, 0.17), "little": (0.18, 0.16, 0.14)}


def _warp(center, scale, size=INPUT, inv=False):
    """rtmlib's get_warp_matrix (no rotation): the square scale × scale round `center` onto size × size."""
    import cv2

    def third(a, b):
        d = a - b
        return b + np.float32([-d[1], d[0]])

    c = np.float32(center)
    src = np.float32([c, c + [0.0, -float(scale) / 2], [0, 0]])
    src[2] = third(src[0], src[1])
    dst = np.float32([[size / 2, size / 2], [size / 2, 0.0], [0, 0]])
    dst[2] = third(dst[0], dst[1])
    return cv2.getAffineTransform(dst, src) if inv else cv2.getAffineTransform(src, dst)


def crop_for(image_rgb, box, padding=1.25):
    """The model's input for one hand box (x1, y1, x2, y2 in the picture): (input 1×3×256×256, center, scale)."""
    import cv2
    x1, y1, x2, y2 = [float(v) for v in box]
    center = np.float32([(x1 + x2) / 2, (y1 + y2) / 2])
    scale = max(x2 - x1, y2 - y1) * padding
    m = _warp(center, scale)
    img = cv2.warpAffine(np.ascontiguousarray(image_rgb), m, (INPUT, INPUT), flags=cv2.INTER_LINEAR).astype(np.float32)
    img = (img - MEAN) / STD
    return img.transpose(2, 0, 1)[None].astype(np.float32), center, scale


def decode(simcc_x, simcc_y, center, scale):
    """SimCC → 21 (x, y) in the picture and a score each."""
    sx, sy = np.asarray(simcc_x)[0], np.asarray(simcc_y)[0]
    xs, ys = sx.argmax(1).astype(np.float32), sy.argmax(1).astype(np.float32)
    score = 0.5 * (sx.max(1) + sy.max(1))
    pts = np.stack([xs, ys], 1) / SPLIT  # in the 256 × 256 input
    pts = pts / INPUT * float(scale) + (np.asarray(center, np.float32) - float(scale) / 2)
    return pts, score


class HandPose:
    def __init__(self, onnx_path):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        self.outs = [o.name for o in self.sess.get_outputs()]

    def keypoints(self, image_rgb, box):
        """image_rgb: H×W×3 uint8 (RGB); box in its pixels → (21×2 points, 21 scores)."""
        x, center, scale = crop_for(image_rgb, box)
        simcc_x, simcc_y = self.sess.run(self.outs, {self.inp: x})[:2]
        return decode(simcc_x, simcc_y, center, scale)


def hand_size(p):
    """The hand's size (palm length, wrist → middle knuckle) for the finger widths, read robustly: a hand seen from
    the back or with its wrist in a sleeve has a short wrist → knuckle line in the picture, which drew thin, rake-like
    fingers. The knuckles' span and the fingers' lengths say how big it really is."""
    p = np.asarray(p, np.float32)
    palm = float(np.linalg.norm(p[9] - p[0]))
    span = float(np.linalg.norm(p[5] - p[17])) * 1.25  # (the knuckles span about 0.8 of the palm's length)
    fingers = [float(np.linalg.norm(p[b] - p[a])) + float(np.linalg.norm(p[c] - p[b])) + float(np.linalg.norm(p[d] - p[c]))
               for a, b, c, d in (FINGERS["index"], FINGERS["middle"], FINGERS["ring"])]
    return max(palm, span, float(np.median(fingers)) * 1.05)


def confident(scores):
    """🖐 A skeleton sure enough to redraw a hand to (Klein copies its shape closely): most points clearly found. An
    unsure one (a hand half hidden, small or blurred in an old photo) drew a wrong hand: then the hand is redrawn
    without it."""
    sc = np.asarray(scores, np.float32)
    return sc.size == 21 and float(sc.mean()) >= 0.5 and int((sc < 0.3).sum()) <= 2


def usable(pts, scores, box=None, min_score=0.25):
    """A skeleton worth drawing: most points found, the hand not tiny, and (with a box) inside it more or less."""
    pts, scores = np.asarray(pts, np.float32), np.asarray(scores, np.float32)
    if pts.shape != (21, 2) or int((scores < min_score).sum()) > 7 or scores[[0, 9]].min() < min_score:
        return False
    size = float(np.linalg.norm(pts[9] - pts[0]))
    if size < 6:
        return False
    if box is not None:
        x1, y1, x2, y2 = box
        m = max(x2 - x1, y2 - y1) * 0.5
        inside = ((pts[:, 0] > x1 - m) & (pts[:, 0] < x2 + m) & (pts[:, 1] > y1 - m) & (pts[:, 1] < y2 + m)).mean()
        if inside < 0.8:
            return False
    return True


def render(pts, size, ss=2):
    """A hand drawn on the skeleton as a depth map (near = light, background black) at size × size, and a mask of
    it (L, a little bigger than the hand). pts: 21 × 2 in that square's pixels. → (PIL RGB, PIL L)."""
    import cv2
    from PIL import Image
    p = np.asarray(pts, np.float32) * ss
    W = int(size * ss)
    hand = hand_size(p)
    depth = np.zeros((W, W), np.float32)
    sil = np.zeros((W, W), np.uint8)

    def dome(mask, half, base):
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        return np.where(mask > 0, base + 0.32 * np.sqrt(np.clip(dist / max(1.0, half), 0, 1)), 0).astype(np.float32)

    # the palm: the hull of the wrist, the thumb's base and the four knuckles, a little rounder than the points
    hull = cv2.convexHull(np.round(p[list(PALM)]).astype(np.int32))
    palm = np.zeros((W, W), np.uint8)
    cv2.fillConvexPoly(palm, hull, 255, cv2.LINE_AA)
    r = max(1, int(hand * 0.08))
    palm = cv2.dilate(palm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    depth = np.maximum(depth, dome(palm, hand * 0.35, 0.50))
    sil |= palm
    # the fingers, palm side first so each finger lies over it; tips a touch nearer than their base
    for name in ("little", "ring", "middle", "index", "thumb"):
        ids = FINGERS[name]
        f = np.zeros((W, W), np.uint8)
        chain = ((1, 1), (1, 2), (2, 3), (3, 4)) if name == "thumb" else ((0, 1), (1, 2), (2, 3))
        joints = [0] + list(ids) if name == "thumb" else list(ids)
        for k, (a, b) in enumerate(chain):
            if name == "thumb" and k == 0:
                continue
            wa = WIDTH[name][min(k - (1 if name == "thumb" else 0), 2)] * hand
            pa = tuple(int(round(v)) for v in p[joints[a]])
            pb = tuple(int(round(v)) for v in p[joints[b]])
            cv2.line(f, pa, pb, 255, max(1, int(round(wa))), cv2.LINE_AA)
            cv2.circle(f, pa, max(1, int(round(wa / 2))), 255, -1, cv2.LINE_AA)
            cv2.circle(f, pb, max(1, int(round(wa / 2 * 0.95))), 255, -1, cv2.LINE_AA)
        f = (f > 127).astype(np.uint8) * 255
        depth = np.maximum(depth, dome(f, WIDTH[name][0] * hand / 2, 0.56 if name != "thumb" else 0.60))
        sil |= f
    depth = cv2.resize(depth, (size, size), interpolation=cv2.INTER_AREA)
    depth = cv2.GaussianBlur(depth, (0, 0), max(0.6, hand / ss * 0.01))
    img = Image.fromarray(np.clip(depth * 255, 0, 255).astype(np.uint8)).convert("RGB")
    grow = max(3, int(hand * 0.25))
    sil = cv2.dilate(sil, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    sil = cv2.resize(sil, (size, size), interpolation=cv2.INTER_AREA)
    return img, Image.fromarray(sil)


def to_crop(pts, region, work):
    """Points in the picture → in a work × work crop of `region` (left, top, right, bottom)."""
    left, top, right, bottom = region
    k = work / max(1, right - left)
    return (np.asarray(pts, np.float32) - [left, top]) * k


def box_in_crop(box, region, work):
    left, top, right, bottom = region
    k = work / max(1, right - left)
    return [(box[0] - left) * k, (box[1] - top) * k, (box[2] - left) * k, (box[3] - top) * k]


def skin_guide(crop, depth, sil, box=None, side=None):
    """🖐 Klein's picture 2: the crop with the correct hand drawn in the hand's OWN skin colour (taken from the crop
    around the hand), shaded by the depth map, so Klein copies a shape and not a colour. A grey depth map as picture 2
    made the redrawn fingers grey / bluish. side: made smaller (fewer picture tokens: each step is quicker).
    crop: PIL RGB (work × work); depth: PIL RGB; sil: PIL L; box: the hand in crop pixels. -> PIL RGB."""
    import cv2
    from PIL import Image
    c = np.asarray(crop.convert("RGB"), np.float32)
    h, w = c.shape[:2]
    d = np.asarray(depth.convert("L").resize((w, h), Image.BILINEAR), np.float32) / 255.0
    m = np.asarray(sil.convert("L").resize((w, h), Image.BILINEAR), np.float32) / 255.0
    pick = m > 0.5
    m = (d > 0.05).astype(np.float32)  # (painted only where the hand is: the outline mask is drawn a little bigger)
    if box is not None:  # the skin colour: the crop's pixels inside both the hand's box and the drawn hand
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        inside = np.zeros_like(pick)
        inside[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = True
        if (pick & inside).sum() > 50:
            pick = pick & inside
    px = c[pick] if pick.sum() > 50 else c.reshape(-1, 3)
    lum = px @ np.float32([0.299, 0.587, 0.114])
    lo, hi = np.percentile(lum, [35, 85])  # skin, not the dark gaps or bright highlights between the old fingers
    skin = px[(lum >= lo) & (lum <= hi)].mean(axis=0) if ((lum >= lo) & (lum <= hi)).any() else px.mean(axis=0)
    shade = 0.62 + 0.55 * np.clip((d - 0.5) / 0.4, 0, 1)  # the dome: nearer = lighter
    hand = np.clip(skin[None, None, :] * shade[..., None], 0, 255)
    a = cv2.GaussianBlur(m, (0, 0), max(1.0, w / 400))[..., None]
    out = Image.fromarray((c * (1 - a) + hand * a).astype(np.uint8))
    return out.resize((side, side), Image.LANCZOS) if side and side < w else out

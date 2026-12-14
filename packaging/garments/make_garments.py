"""🧥 3D Mockup's starter garments, made from scratch (no third-party model, so nothing to licence): a t-shirt and a
hoodie as "ghost mannequin" shapes. Each is its front outline, filled out like a cushion (the height of each point is how
far it is from the edge), with soft folds at the sleeves and the waist, a neck opening, and for the hoodie a hood lying
on the back and a front pocket. Front and back are separate UV halves (u 0-0.5 the front, 0.5-1 the back seen from
behind), so a design is printed straight into the picture painted on the garment.

  python3 packaging/garments/make_garments.py   ->   app/renderer/assets/garments/{tee,hoodie}.js
(a script that adds the garment to window.PROTOART_GARMENTS: the app's page is a file, and a file page can't fetch())
"""
import base64
import json
import math
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parents[2] / "app" / "renderer" / "assets" / "garments"
PX = 120  # grid points per unit (the garment is ~1 unit tall)
FINE = 4  # the outline is measured this much finer than the grid, so the edge vertices sit on the smooth outline


def outline_tee():
    # the right half (x >= 0), from the neck round to the hem; mirrored for the left
    return [(0.115, 0.985), (0.20, 0.965), (0.30, 0.935), (0.40, 0.86), (0.53, 0.70), (0.455, 0.625), (0.33, 0.705),
            (0.305, 0.60), (0.300, 0.40), (0.305, 0.20), (0.310, 0.02), (0.0, 0.01)]


def outline_hoodie():
    return [(0.115, 0.985), (0.21, 0.965), (0.32, 0.93), (0.42, 0.84), (0.50, 0.62), (0.56, 0.36), (0.58, 0.12),
            (0.50, 0.10), (0.47, 0.34), (0.40, 0.58), (0.35, 0.62), (0.335, 0.40), (0.335, 0.12), (0.325, 0.01),
            (0.0, 0.0)]


def chaikin(poly, n):
    """Rounds a closed outline's corners (cloth has no sharp corners)."""
    for _ in range(n):
        out = []
        for i in range(len(poly)):
            (ax, ay), (bx, by) = poly[i], poly[(i + 1) % len(poly)]
            out += [(0.75 * ax + 0.25 * bx, 0.75 * ay + 0.25 * by), (0.25 * ax + 0.75 * bx, 0.25 * ay + 0.75 * by)]
        poly = out
    return poly


def full(half):
    right = half
    left = [(-x, y) for (x, y) in reversed(half) if x > 0]
    return right + left


def mask_of(poly, box, k=1):
    x0, y0, x1, y1 = box
    w, h = (int((x1 - x0) * PX) + 1) * k, (int((y1 - y0) * PX) + 1) * k
    m = np.zeros((h, w), np.uint8)
    pts = np.array([[(x - x0) * PX * k * 16, (y1 - y) * PX * k * 16] for (x, y) in poly], np.int32)
    cv2.fillPoly(m, [pts], 255, lineType=cv2.LINE_AA, shift=4)
    return np.where(m >= 128, 255, 0).astype(np.uint8)


def sdf_of(poly, box, neck=None):
    """Signed distance to the outline (units, + inside) and its unit gradient, both at the grid's points."""
    fine = mask_of(poly, box, FINE)
    if neck is not None:
        fine[mask_of(neck, box, FINE) > 0] = 0
    din = cv2.distanceTransform(fine, cv2.DIST_L2, 5)
    dout = cv2.distanceTransform(255 - fine, cv2.DIST_L2, 5)
    sd = (din - dout) / (PX * FINE)
    sd = cv2.GaussianBlur(sd, (0, 0), FINE * 0.5)
    gy, gx = np.gradient(sd)
    n = np.sqrt(gx * gx + gy * gy) + 1e-9
    take = lambda a: a[::FINE, ::FINE]  # noqa: E731  the grid's points
    return take(sd), take(gx / n), take(-gy / n)  # gradient in garment units (y up)


def smooth_noise(shape, scale, seed):
    rng = np.random.default_rng(seed)
    small = rng.standard_normal((max(2, int(shape[0] / scale)), max(2, int(shape[1] / scale)))).astype(np.float32)
    return cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)


def surface(poly, box, thick, neck=None, seed=1, folds=1.0, pocket=None):
    """-> grid of heights (front side; the back mirrors it, a little flatter) and the mask of the cloth."""
    x0, y0, x1, y1 = box
    sd, gx, gy = sdf_of(poly, box, neck)
    d = np.clip(sd, 0, None)  # units from the edge (the neck's edge included)
    filled = (sd > 0).astype(np.uint8) * 255
    r0 = 0.16
    z = thick * np.sqrt(np.clip(d / r0, 0, 1)) * (1.0 - 0.15 * np.clip((d - r0) / 0.2, 0, 1))
    h, w = filled.shape
    ys = y1 - np.arange(h)[:, None] / PX
    xs = x0 + np.arange(w)[None, :] / PX
    # folds: soft diagonal drapes at the sleeves, horizontal ripples at the waist, none on the chest (the print area)
    chest = np.exp(-(((xs) / 0.22) ** 2 + ((ys - 0.62) / 0.22) ** 2))
    n1 = smooth_noise((h, w), 26, seed) * 0.010
    n2 = smooth_noise((h, w), 9, seed + 1) * 0.004
    sleeve = np.clip((np.abs(xs) - 0.28) / 0.08, 0, 1)
    waist = np.clip((0.30 - ys) / 0.25, 0, 1)
    ripple = 0.006 * np.sin(ys * 70 + np.sin(xs * 9) * 1.5) * waist
    drape = 0.008 * np.sin((xs * 0.8 + ys) * 55) * sleeve
    z = z + folds * (1 - chest * 0.85) * (n1 + n2 + ripple + drape) * np.clip(d / 0.03, 0, 1)
    if pocket is not None:  # 👜 a kangaroo pocket, a little proud of the front
        pm = mask_of(pocket, box).astype(np.float32) / 255
        pm = cv2.GaussianBlur(pm, (0, 0), 2.0)
        z = z + 0.012 * pm
    # the cloth's grid points: inside, and one ring outside, which mesh() pulls onto the outline
    cloth = cv2.dilate(filled, np.ones((3, 3), np.uint8))
    z = np.where(sd > 0, z, 0.0)
    return z, cloth, (sd, gx, gy)


def mesh(z, cloth, box, edge, back_flat=0.92, zoff=0.0, uv_box=None, both=True):
    x0, y0, x1, y1 = box
    sd, gx, gy = edge
    h, w = cloth.shape
    ub = uv_box or box
    idx = -np.ones((h, w), np.int64)
    ys_, xs_ = np.nonzero(cloth)
    pos, uv = [], []
    for side in ((0, 1) if both else (0,)):
        start = len(pos)
        sign = 1.0 if side == 0 else -back_flat
        for (r, c) in zip(ys_, xs_):
            x = x0 + c / PX
            y = y1 - r / PX
            if sd[r, c] < 0:  # outside: onto the outline (so the edge is smooth, not in steps)
                x -= sd[r, c] * gx[r, c]
                y -= sd[r, c] * gy[r, c]
            pos.append((x, y, zoff + sign * z[r, c]))
            u = (x - ub[0]) / (ub[2] - ub[0])
            v = (y - ub[1]) / (ub[3] - ub[1])
            uv.append((0.5 * u if side == 0 else 0.5 + 0.5 * (1 - u), v))
        idx[ys_, xs_] = np.arange(len(ys_)) + start
        if side == 0:
            front_idx = idx.copy()
        else:
            back_idx = idx.copy()
    tris = []
    for side, ix in ((0, front_idx),) + (((1, back_idx),) if both else ()):
        a = ix[:-1, :-1]; b = ix[:-1, 1:]; c = ix[1:, :-1]; d = ix[1:, 1:]
        ok = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0)
        A, B, C, D = a[ok], b[ok], c[ok], d[ok]
        if side == 0:  # facing +z (rows go down in y)
            t = np.stack([np.stack([A, C, B], 1), np.stack([B, C, D], 1)], 1).reshape(-1, 3)
        else:
            t = np.stack([np.stack([A, B, C], 1), np.stack([B, D, C], 1)], 1).reshape(-1, 3)
        tris.append(t)
    return np.array(pos, np.float32), np.array(uv, np.float32), np.concatenate(tris).astype(np.uint32)


def pack(parts, print_areas, name, label, half_units):
    P, U, I, off = [], [], [], 0
    for (p, u, i) in parts:
        P.append(p); U.append(u); I.append(i + off); off += len(p)
    P, U, I = np.concatenate(P), np.concatenate(U), np.concatenate(I)
    b64 = lambda a: base64.b64encode(a.tobytes()).decode()  # noqa: E731
    return {"name": name, "label": label, "positions": b64(P), "uvs": b64(U), "indices": b64(I),
            "vertices": int(len(P)), "triangles": int(len(I)), "print_areas": print_areas,
            "texture": [2, 1], "half_units": half_units,  # a 2:1 picture, each half (front, back) this many units across and up
            "made_by": "packaging/garments/make_garments.py (Protoart Studio's own, no third-party model)"}


def uv_rect(box, rect, side):
    """A print area in garment units (x0, y0, x1, y1) -> its rectangle in the texture (u0, v0, u1, v1)."""
    bx0, by0, bx1, by1 = box
    u0, u1 = (rect[0] - bx0) / (bx1 - bx0), (rect[2] - bx0) / (bx1 - bx0)
    v0, v1 = (rect[1] - by0) / (by1 - by0), (rect[3] - by0) / (by1 - by0)
    if side == "front":
        return [0.5 * u0, v0, 0.5 * u1, v1]
    return [0.5 + 0.5 * (1 - u1), v0, 0.5 + 0.5 * (1 - u0), v1]


def build(kind):
    if kind == "tee":
        poly, box = chaikin(full(outline_tee()), 1), (-0.56, 0.0, 0.56, 1.0)
        neck = [(-0.115, 1.02), (0.115, 1.02), (0.11, 0.975), (0.06, 0.925), (0.0, 0.912), (-0.06, 0.925), (-0.11, 0.975)]
        z, cloth, edge = surface(poly, box, 0.15, neck=neck, seed=3)
        parts = [mesh(z, cloth, box, edge)]
        areas = {"front": uv_rect(box, (-0.19, 0.38, 0.19, 0.84), "front"), "back": uv_rect(box, (-0.20, 0.36, 0.20, 0.86), "back")}
        return pack(parts, areas, "tee", "T-shirt", [box[2] - box[0], box[3] - box[1]])
    poly, box = chaikin(full(outline_hoodie()), 1), (-0.60, -0.01, 0.60, 1.0)
    neck = [(-0.12, 1.02), (0.12, 1.02), (0.115, 0.97), (0.07, 0.92), (0.0, 0.905), (-0.07, 0.92), (-0.115, 0.97)]
    pocket = [(-0.20, 0.33), (0.20, 0.33), (0.25, 0.12), (-0.25, 0.12)]
    z, cloth, edge = surface(poly, box, 0.17, neck=neck, seed=5, folds=1.2, pocket=pocket)
    body = mesh(z, cloth, box, edge)
    # 🧢 the hood, down: a soft cushion lying on the upper back, behind the neck
    hbox = (-0.24, 0.70, 0.24, 1.10)
    hood_poly = [(0.0, 1.09), (0.12, 1.07), (0.21, 1.00), (0.23, 0.90), (0.19, 0.78), (0.10, 0.72), (0.0, 0.71),
                 (-0.10, 0.72), (-0.19, 0.78), (-0.23, 0.90), (-0.21, 1.00), (-0.12, 1.07)]
    hood_poly = chaikin(hood_poly, 4)
    hz, hcloth, hedge = surface(hood_poly, hbox, 0.06, seed=9, folds=0.8)
    hood = mesh(hz, hcloth, hbox, hedge, back_flat=1.0, zoff=-0.215, uv_box=hbox)
    hood = (hood[0], np.full_like(hood[1], 0.999), hood[2])  # (the hood takes the garment's plain colour, no print)
    areas = {"front": uv_rect(box, (-0.19, 0.40, 0.19, 0.82), "front"), "back": uv_rect(box, (-0.21, 0.30, 0.21, 0.66), "back")}
    return pack([body, hood], areas, "hoodie", "Hoodie", [box[2] - box[0], box[3] - box[1]])


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for kind in ("tee", "hoodie"):
        g = build(kind)
        f = OUT / f"{kind}.js"
        f.write_text("// made by packaging/garments/make_garments.py (don't edit)\n(window.PROTOART_GARMENTS = window.PROTOART_GARMENTS || {})"
                     f"[{json.dumps(kind)}] = {json.dumps(g, separators=(',', ':'))};\n")
        print(kind, g["vertices"], "vertices", g["triangles"], "triangles", round(f.stat().st_size / 1e6, 2), "MB")

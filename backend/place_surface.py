"""🧷 Place on a surface (Chain): a flat picture (a poster, an ad, a logo) laid onto a flat surface in a photo (a
billboard, a sign, a screen, a wall) in perspective. The surface comes as a mask (Chain's 🎯 Select: "the billboard")
whose four corners are found here, or as four corners given by hand (0-1 of the photo). The design is bent with a
homography onto those corners and, if asked, keeps the surface's light and shade (Multiply-style shading), so it
looks printed there rather than pasted on. No AI. Written for the app (OpenCV / NumPy / Pillow)."""
import numpy as np


def order_corners(pts):
    """4 points -> top-left, top-right, bottom-right, bottom-left."""
    p = np.asarray(pts, np.float32).reshape(4, 2)
    s, d = p.sum(1), np.diff(p, axis=1).ravel()
    return np.array([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]], np.float32)


def corners_from_mask(mask):
    """The four corners of the biggest blob in a mask (L, 0/255): a quadrilateral fitted to its outline (corners of
    a polygon approximation when it has 4, else the four extreme points of its convex hull). None if there's none."""
    import cv2
    m = (np.asarray(mask) > 127).astype(np.uint8) * 255
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < m.size * 0.002:
        return None
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    for eps in (0.02, 0.03, 0.05, 0.08, 0.12):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            return order_corners(ap.reshape(4, 2))
    h = hull.reshape(-1, 2).astype(np.float32)
    s, d = h.sum(1), h[:, 0] - h[:, 1]
    return order_corners([h[np.argmin(s)], h[np.argmax(d)], h[np.argmax(s)], h[np.argmin(d)]])


def place(photo, design, corners, fit="fill", shading=0.6, feather=1.5):
    """photo, design: PIL images; corners: 4 (x, y) in photo pixels (any order). fit: "fill" (the design cropped to
    the surface's shape), "fit" (whole, with a border of the design's own edge colour), "stretch". shading 0-1: how
    much of the surface's own light and shade shows through. -> PIL RGB."""
    import cv2
    from PIL import Image
    ph = np.asarray(photo.convert("RGB")).astype(np.float32)
    H, W = ph.shape[:2]
    q = order_corners(corners)
    tw = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    th = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    want = max(1e-3, tw / max(1e-3, th))  # the surface's shape seen square-on (roughly)
    de = design.convert("RGBA")
    dw, dh = de.size
    have = dw / dh
    if fit == "fill":  # crop the design to the surface's shape
        if have > want:
            nw = int(round(dh * want)); de = de.crop(((dw - nw) // 2, 0, (dw - nw) // 2 + nw, dh))
        else:
            nh = int(round(dw / want)); de = de.crop((0, (dh - nh) // 2, dw, (dh - nh) // 2 + nh))
    elif fit == "fit":  # the whole design, centred, the rest in its own edge colour
        rgb = np.asarray(de.convert("RGB"))
        edge = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]).mean(0).astype(np.uint8)
        if have > want:
            cw, ch = dw, int(round(dw / want))
        else:
            cw, ch = int(round(dh * want)), dh
        canvas = Image.new("RGBA", (cw, ch), tuple(int(v) for v in edge) + (255,))
        canvas.paste(de, ((cw - dw) // 2, (ch - dh) // 2), de)
        de = canvas
    d = np.asarray(de).astype(np.float32)
    dh, dw = d.shape[:2]
    src = np.array([[0, 0], [dw, 0], [dw, dh], [0, dh]], np.float32)
    M = cv2.getPerspectiveTransform(src, q)
    warped = cv2.warpPerspective(d, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    a = np.clip(warped[..., 3:4] / 255.0, 0, 1)
    if feather > 0:
        a = cv2.GaussianBlur(a, (0, 0), feather)[..., None]
    col = warped[..., :3]
    shading = max(0.0, min(1.0, float(shading)))
    if shading > 0:  # the surface's own light and shade (its brightness, evened out to 1 on average under the design)
        lum = cv2.cvtColor(ph.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        lum = cv2.GaussianBlur(lum, (0, 0), max(1.0, min(W, H) / 400))
        inside = a[..., 0] > 0.5
        mean = float(lum[inside].mean()) if inside.any() else 128.0
        shade = np.clip(lum / max(1.0, mean), 0.25, 1.6)[..., None]
        col = col * (1 - shading + shading * shade)
    out = ph * (1 - a) + np.clip(col, 0, 255) * a
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))

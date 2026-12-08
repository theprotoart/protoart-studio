"""🧩 Photo blend face replacement (no AI model): the classic Photoshop way (Lasso the face, Free Transform it onto the
other face, Image → Adjustments → Match Color, contract the selection, Edit → Auto-Blend Layers with Seamless Tones
and Colors), done by the app:
  1. the source face's 5 landmarks are lined up with the target face's (a similarity: move, turn, scale; the mirror
     image is tried too and kept when it lines up better, like Flip Horizontal);
  2. a face-shaped selection from the landmarks (eyes, nose, mouth, down to the chin), contracted a little;
  3. the source face's colours are matched to the target's skin inside it (mean and spread in Lab, like Match Color);
  4. it's merged with a gradient-domain (Poisson) blend, so tones and colours run on smoothly into the target (what
     Auto-Blend's Seamless Tones does), then the very edge is feathered.
The face that comes in is the real photo's face, pixel for pixel: no identity model, so no AI look, but the head
angle and lighting have to be close (front faces to front faces) for it to look right. Written for this app with
OpenCV and numpy; nothing downloaded."""
import numpy as np


def _similarity(src_pts, dst_pts):
    import cv2
    M, _ = cv2.estimateAffinePartial2D(np.asarray(src_pts, np.float32), np.asarray(dst_pts, np.float32), method=cv2.LMEDS)
    if M is None:
        return None, 1e9
    pred = np.c_[np.asarray(src_pts, np.float32), np.ones(5, np.float32)] @ M.T
    return M, float(np.mean(np.linalg.norm(pred - dst_pts, axis=1)))


def line_up(src_bgr, src_lm, dst_lm, size_hw):
    """The source picture warped onto the target's frame so its face sits on the target face.
    -> (warped BGR, mirrored?)"""
    import cv2
    h, w = size_hw
    src_lm = np.asarray(src_lm, np.float32)
    dst_lm = np.asarray(dst_lm, np.float32)
    M, err = _similarity(src_lm, dst_lm)
    # mirrored: x flipped, and left / right landmarks swapped (eyes, mouth corners)
    sw = src_bgr.shape[1]
    flm = src_lm.copy()
    flm[:, 0] = sw - 1 - flm[:, 0]
    flm = flm[[1, 0, 2, 4, 3]]
    Mf, errf = _similarity(flm, dst_lm)
    mirrored = Mf is not None and errf < err * 0.8
    if mirrored:
        src_bgr, M = cv2.flip(src_bgr, 1), Mf
    if M is None:
        raise ValueError("couldn't line up the two faces")
    return cv2.warpAffine(src_bgr, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT), mirrored


def face_mask(lm, size_hw, contract=0.06):
    """A face-shaped selection from 5 landmarks: an oval from the brows to the chin, cheek to cheek, a little smaller
    than the face (contracted), 0..255 uint8."""
    import cv2
    h, w = size_hw
    lm = np.asarray(lm, np.float32)
    le, re, nose, lm_, rm = lm
    eyes = (le + re) / 2
    mouth = (lm_ + rm) / 2
    d = float(np.linalg.norm(re - le)) or 1.0
    up = mouth - eyes
    down = float(np.linalg.norm(up)) or d
    ang = float(np.degrees(np.arctan2(re[1] - le[1], re[0] - le[0])))
    centre = eyes + up * 0.45  # between the brows and the chin
    axes = (d * 1.05 * (1 - contract), (down * 1.55) * (1 - contract))
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (int(round(centre[0])), int(round(centre[1]))), (max(2, int(axes[0])), max(2, int(axes[1]))),
                ang, 0, 360, 255, -1)
    return m


def match_color(src_bgr, dst_bgr, mask):
    """Match Color: the source's colours inside the mask shifted and scaled (Lab mean and spread) to the target's."""
    import cv2
    sel = mask > 127
    if sel.sum() < 50:
        return src_bgr
    s = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    t = cv2.cvtColor(dst_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = s.copy()
    for c in range(3):
        sm, ss = s[..., c][sel].mean(), s[..., c][sel].std() + 1e-3
        tm, ts = t[..., c][sel].mean(), t[..., c][sel].std() + 1e-3
        k = float(np.clip(ts / ss, 0.6, 1.6))  # (a mild spread change: the face's own contrast mostly stays)
        out[..., c] = (s[..., c] - sm) * k + tm
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def blend_face(src_bgr, src_lm, dst_bgr, dst_lm, amount=1.0, seamless=True):
    """One face of the source photo onto one face of the target. -> BGR"""
    import cv2
    h, w = dst_bgr.shape[:2]
    warped, _ = line_up(src_bgr, src_lm, dst_lm, (h, w))
    mask = face_mask(dst_lm, (h, w))
    warped = match_color(warped, dst_bgr, mask)
    ys, xs = np.where(mask > 0)
    if not len(ys):
        return dst_bgr
    out = dst_bgr
    if seamless:
        # Poisson blending needs the selection inside the picture: pad by its size so a face at the edge works too
        pad = int(max(ys.max() - ys.min(), xs.max() - xs.min()) // 2 + 4)
        big = cv2.copyMakeBorder(dst_bgr, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        srcb = cv2.copyMakeBorder(warped, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        mb = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        cx, cy = int((xs.min() + xs.max()) / 2) + pad, int((ys.min() + ys.max()) / 2) + pad
        try:
            mixed = cv2.seamlessClone(srcb, big, mb, (cx, cy), cv2.NORMAL_CLONE)[pad:pad + h, pad:pad + w]
            warped = mixed
        except cv2.error:  # (a selection OpenCV won't take: the colour-matched face with a soft edge instead)
            pass
    # feather the very edge, and Amount (how much of the new face)
    d = max(3, int(np.sqrt(len(ys)) * 0.06))
    soft = cv2.GaussianBlur(cv2.erode(mask, np.ones((d, d), np.uint8)), (2 * d + 1, 2 * d + 1), 0).astype(np.float32) / 255.0
    a = (soft * float(np.clip(amount, 0, 1)))[..., None]
    return (a * warped.astype(np.float32) + (1 - a) * out.astype(np.float32)).clip(0, 255).astype(np.uint8)

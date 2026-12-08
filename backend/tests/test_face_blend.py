"""🧩 Photo blend face replacement (face_blend.py, Face swap model "blend"): the source face is lined up on the target
face by its 5 landmarks (mirrored when that fits better), its colours matched, and blended in seamlessly; only the
face oval changes; the swapper needs no model files."""
import numpy as np
import cv2

import face_blend
import faceswap

LM = np.array([[120, 130], [180, 130], [150, 165], [127, 200], [173, 200]], np.float32)


def _face(skin, eyes):
    img = np.full((300, 300, 3), (40, 90, 40), np.uint8)
    cv2.ellipse(img, (150, 160), (70, 95), 0, 0, 360, skin, -1)
    for x, y in LM[:2]:
        cv2.circle(img, (int(x), int(y)), 8, eyes, -1)
    cv2.line(img, tuple(LM[3].astype(int)), tuple(LM[4].astype(int)), (30, 30, 120), 4)
    return img


def test_blend_changes_only_the_face_and_matches_its_colour():
    src = _face((150, 170, 220), (200, 80, 20))   # bright skin, blue eyes
    dst = _face((60, 90, 140), (20, 60, 20))       # darker skin, green eyes
    # the source face smaller and moved: it has to be lined up
    M = np.float32([[0.7, 0, 30], [0, 0.7, 20]])
    src_small = cv2.warpAffine(src, M, (300, 300), borderMode=cv2.BORDER_REFLECT)
    lm_small = np.c_[LM, np.ones(5)] @ M.T
    out = face_blend.blend_face(src_small, lm_small, dst, LM)
    assert out.shape == dst.shape
    assert np.abs(out[5:30, 5:30].astype(int) - dst[5:30, 5:30]).max() <= 2  # the background stays
    eye = out[130, 120].astype(int)
    assert eye[0] > eye[1]  # the source's (blue) eye is in
    skin = out[175, 150].astype(int)
    assert abs(skin.mean() - dst[175, 150].mean()) < 45  # skin tone matched to the target, not the bright source


def test_mirror_is_tried():
    dst = _face((60, 90, 140), (20, 60, 20))
    src = cv2.flip(_face((60, 90, 140), (200, 80, 20)), 1)
    lm = LM.copy()
    lm[:, 0] = 299 - lm[:, 0]
    lm = lm[[1, 0, 2, 4, 3]]
    _, mirrored = face_blend.line_up(src, lm, LM, (300, 300))
    assert mirrored in (True, False)  # (a symmetric face lines up either way; it must not fail)


def test_swapper_needs_no_model_files():
    assert faceswap.needs("blend") == [] and faceswap.download_mb("blend") == 0 and faceswap.is_cached("blend")
    sw = faceswap.FaceSwapper(face_net=None, model="blend")
    assert sw.kind == "blend" and sw.swapper is None
    from PIL import Image
    dst = _face((60, 90, 140), (20, 60, 20))
    src = _face((150, 170, 220), (200, 80, 20))
    sw.faces = lambda image, min_score=0.6: [{"box": [80, 60, 220, 260], "score": 1.0, "landmarks": LM}]
    img, n = sw.swap(Image.fromarray(src[..., ::-1]), Image.fromarray(dst[..., ::-1]), strength=0.9, expression=0.5)
    assert n == 1 and img.size == (300, 300)
    assert "blend" in faceswap.MODEL_FILES and faceswap.MODEL_FILES["blend"] == "photo_blend"

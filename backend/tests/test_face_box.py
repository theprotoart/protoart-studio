"""▭ A face marked by a box (Chain's Picture step) picks the face(s) in it for the swap."""
import faceswap


def F(x0, y0, x1, y1):
    return {"box": [x0, y0, x1, y1], "score": 0.9}


def test_centre_inside():
    faces = [F(10, 10, 60, 60), F(200, 20, 260, 80), F(400, 30, 460, 90)]
    got = faceswap.faces_in_box(faces, "box:0.35,0,0.55,0.5", (500, 400))
    assert got == [faces[1]]


def test_overlap_when_no_centre_inside():
    faces = [F(10, 10, 60, 60), F(200, 20, 260, 80)]
    got = faceswap.faces_in_box(faces, "box:0.44,0.1,0.48,0.15", (500, 400))  # a small box on the edge of face 2
    assert got == [faces[1]]


def test_nothing_there_and_bad_box():
    faces = [F(10, 10, 60, 60)]
    assert faceswap.faces_in_box(faces, "box:0.8,0.8,0.9,0.9", (500, 400)) == []
    assert faceswap.faces_in_box(faces, "box:oops", (500, 400)) == []


def test_reversed_corners():
    faces = [F(200, 20, 260, 80)]
    assert faceswap.faces_in_box(faces, "box:0.55,0.5,0.35,0", (500, 400)) == faces


def test_faces_are_found_on_a_smaller_copy_of_a_big_photo():
    """😀 A 4000 × 6000 photo through RetinaFace at full size used several GB (a face swap sat on step 0 for minutes on
    an 8 GB Mac): it looks at a copy no bigger than 1600 px, and its boxes and landmarks come back in full-size pixels."""
    import numpy as np
    import detailer
    seen = {}

    class Net:
        def detect_faces(self, bgr, conf_threshold=0.6):
            seen["shape"] = bgr.shape
            return np.array([[100, 200, 300, 400, 0.99] + [150, 250] * 5], np.float32)

    big = np.zeros((6000, 4000, 3), np.uint8)
    d = detailer.detect_scaled(Net(), big, 0.6)
    assert max(seen["shape"][:2]) == 1600
    k = 6000 / 1600
    assert np.allclose(d[0, :4], [100 * k, 200 * k, 300 * k, 400 * k], rtol=1e-3) and np.isclose(d[0, 5], 150 * k, rtol=1e-3)
    small = np.zeros((800, 600, 3), np.uint8)
    d = detailer.detect_scaled(Net(), small, 0.6)
    assert seen["shape"] == (800, 600, 3) and d[0][0] == 100  # small pictures as they are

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

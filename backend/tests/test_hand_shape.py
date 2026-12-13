"""🖐 Fix hands with a correct hand shape (hand_shape.py): the keypoint model's crop and decoding (as rtmlib), the
depth map drawn on a skeleton, and what Fix hands sends to the fast engine with it (Z-Image: Union ControlNet,
depth; Klein: a second picture), and without it."""
import sys
import threading
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hand_shape as H  # noqa: E402

OPEN_HAND = np.array([[128, 220], [100, 200], [80, 180], [66, 160], [56, 140], [100, 130], [96, 100], [94, 80], [92, 62],
                      [124, 124], [124, 90], [124, 68], [124, 48], [146, 128], [150, 96], [152, 76], [154, 58],
                      [166, 138], [174, 114], [178, 98], [182, 84]], np.float32)


def test_crop_and_decode_round_trip():
    m = H._warp(np.float32([300, 200]), 100)
    assert np.allclose(m @ [300, 200, 1], [128, 128]) and np.allclose(m @ [350, 250, 1], [256, 256])
    sx, sy = np.zeros((1, 21, 512)), np.zeros((1, 21, 512))
    sx[0, :, 128], sy[0, :, 384] = 1, 1  # (64, 192) in the 256 input
    pts, sc = H.decode(sx, sy, [300, 200], 100)
    assert np.allclose(pts[0], [275, 225]) and sc[0] == 1.0
    x, c, s = H.crop_for(np.zeros((400, 600, 3), np.uint8), [260, 160, 340, 240])
    assert x.shape == (1, 3, 256, 256) and x.dtype == np.float32 and s == 100


def test_usable():
    assert H.usable(OPEN_HAND, np.full(21, 0.8), [50, 40, 190, 230])
    low = np.full(21, 0.8)
    low[:9] = 0.1
    assert not H.usable(OPEN_HAND, low)
    assert not H.usable(OPEN_HAND, np.full(21, 0.8), [400, 400, 450, 450])  # not the hand in that box
    assert not H.usable(OPEN_HAND * 0.01, np.full(21, 0.8))  # too small


def test_render_draws_five_fingers():
    import cv2
    img, mask = H.render(OPEN_HAND, 256)
    d = np.asarray(img.convert("L"))
    assert img.size == (256, 256) and d[0, 0] == 0 and d.max() > 180
    # a line across the four fingers (y = 90) crosses four separate light stretches
    row = d[90] > 60
    runs = int(np.sum(row[1:] & ~row[:-1]))
    assert runs == 4, runs
    assert np.asarray(mask).mean() > (d > 0).mean() * 255 * 0.9  # the mask covers the hand


def _engine(tmp, family):
    import engine
    from PIL import Image
    e = engine.Engine.__new__(engine.Engine)
    e.emit = lambda ev: None
    e.previews = False
    e.cancel_event = threading.Event()
    e.wait_if_paused = lambda: None
    image = Image.new("RGB", (800, 600), (180, 140, 120))
    e._source_picture = lambda args, what="picture": ({"path": "/x.png", "id": 3, "settings": {}}, image)
    seen = {"reqs": [], "loads": []}
    e._mlx_load = lambda spec, loras, **kw: seen["loads"].append((spec["family"], kw.get("variant")))

    def request(msg, on_event=None):
        seen["reqs"].append(dict(msg))
        Image.new("RGB", (msg["width"], msg["height"]), (200, 150, 130)).save(msg["out"])

    e.mlx = types.SimpleNamespace(request=request)
    e.library = types.SimpleNamespace(add_image=lambda path, settings, parent_id=None, kind=None: {"id": 9, "settings": settings})
    e._save = lambda result, settings, suffix="": str(Path(tmp) / f"o_{suffix}.png")
    e._content_check = lambda rec, result: rec
    e._zunion_file = lambda: "/cn/union.safetensors"
    e._hand_maps = lambda image, boxes, work: [H.render(OPEN_HAND * work / 256, work)[0], None][:len(boxes)]
    seen["home"], seen["thumbs"] = engine.paths.HOME, engine.thumbs.make
    engine.paths.HOME = Path(tmp)
    engine.thumbs.make = lambda *a, **k: None
    model = {"zimage": "zimage_turbo_mlx_q4", "flux2": "flux2_klein_mlx_q4"}[family]
    return e, seen, model


def _done(seen):
    import engine
    engine.paths.HOME, engine.thumbs.make = seen["home"], seen["thumbs"]


def test_fix_hands_zimage_follows_the_shape(tmp_path):
    e, seen, model = _engine(tmp_path, "zimage")
    try:
        rec = e.face_redraw({"model": model, "target": "hands", "boxes": [[0.3, 0.3, 0.45, 0.5], [0.6, 0.3, 0.75, 0.5]],
                             "strength": 0.5, "seed": 4})
    finally:
        _done(seen)
    a, b = seen["reqs"]
    assert a["cmd"] == "control_generate" and a["kind"] == "zimage_depth" and a["scale"] == 0.75
    assert a["control_image"] != a["image"] and 0.1 < a["image_strength"] < 0.5
    assert b["kind"] == "zimage_depth" and b["scale"] == 0.0  # the hand with no skeleton: the control is off
    assert rec["settings"]["hand_fix"]["shaped"] == 1


def test_fix_hands_klein_gets_a_second_picture(tmp_path):
    e, seen, model = _engine(tmp_path, "flux2")
    try:
        e.face_redraw({"model": model, "target": "hands", "boxes": [[0.3, 0.3, 0.45, 0.5]], "strength": 0.5, "seed": 4})
    finally:
        _done(seen)
    (a,) = seen["reqs"]
    assert a["cmd"] == "generate" and len(a["image_paths"]) == 2 and "depth map of a correct hand" in a["prompt"]


def test_fix_hands_shape_off(tmp_path):
    e, seen, model = _engine(tmp_path, "zimage")
    try:
        e.face_redraw({"model": model, "target": "hands", "boxes": [[0.3, 0.3, 0.45, 0.5]], "hand_shape": False, "seed": 4})
    finally:
        _done(seen)
    (a,) = seen["reqs"]
    assert a["cmd"] == "generate" and "init_image" in a  # as before

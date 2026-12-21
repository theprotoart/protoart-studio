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
                             "strength": 0.5, "seed": 4, "hand_shape": True})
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
        e.face_redraw({"model": model, "target": "hands", "boxes": [[0.3, 0.3, 0.45, 0.5]], "strength": 0.5, "seed": 4,
                       "hand_shape": True})
    finally:
        _done(seen)
    (a,) = seen["reqs"]
    assert a["cmd"] == "generate" and len(a["image_paths"]) == 2 and "correct hand roughly painted in" in a["prompt"]


def test_fix_hands_shape_off(tmp_path):
    e, seen, model = _engine(tmp_path, "zimage")
    try:
        e.face_redraw({"model": model, "target": "hands", "boxes": [[0.3, 0.3, 0.45, 0.5]], "hand_shape": False, "seed": 4})
    finally:
        _done(seen)
    (a,) = seen["reqs"]
    assert a["cmd"] == "generate" and "init_image" in a  # as before


def test_klein_gets_the_hand_in_its_own_skin_colour_not_a_grey_map():
    """🖐 A grey depth map as Klein's picture 2 made the new fingers grey / bluish: the guide is now the crop with
    the correct hand painted in the hand's own skin colour, made smaller (quicker steps)."""
    import numpy as np
    from PIL import Image
    crop = Image.new("RGB", (256, 256), (30, 30, 40))  # a dark jacket
    a = np.asarray(crop).copy()
    a[60:200, 70:190] = (150, 100, 70)  # the old hand: brown skin
    crop = Image.fromarray(a)
    depth, sil = H.render(OPEN_HAND, 256)
    g = H.skin_guide(crop, depth, sil, [70, 60, 190, 200], side=128)
    assert g.size == (128, 128)
    ga = np.asarray(g.resize((256, 256))).astype(int)
    hand = np.asarray(sil.resize((256, 256))) > 200
    r, gg, b = ga[hand].mean(axis=0)
    assert r > gg > b and r - b > 25  # skin-coloured (warm), not grey
    assert tuple(ga[5, 5]) == (30, 30, 40) or abs(ga[5, 5] - [30, 30, 40]).max() < 6  # the rest is the photo


def test_hand_colours_are_matched_from_around_the_hand_only():
    """keep_tones painted the old picture's local colours onto moved fingers (grey fingertips over a dark jacket);
    match_around corrects only the overall cast, measured outside the redrawn part."""
    import numpy as np
    from PIL import Image, ImageDraw
    import color_match
    orig = Image.new("RGB", (200, 200), (30, 30, 40))
    new = Image.new("RGB", (200, 200), (30, 30, 40))
    ImageDraw.Draw(new).rectangle([80, 80, 120, 180], fill=(160, 110, 80))  # a new finger, over the jacket
    mask = Image.new("L", (200, 200))
    ImageDraw.Draw(mask).rectangle([60, 60, 140, 190], fill=255)
    out = np.asarray(color_match.match_around(new, orig, mask)).astype(int)
    assert out[150, 100][0] > 120 and out[150, 100][0] - out[150, 100][2] > 40  # still skin, not the jacket's colour
    src = open("engine.py").read()
    assert "color_match.match_around(new, crop, mask)" in src and "hand_shape.skin_guide(crop, hmap, sil" in src


def test_hand_shape_is_opt_in_and_needs_a_sure_skeleton(tmp_path):
    """On a real photo the hand finder drew wrong poses (a curled hand as splayed fingers): the shape is off unless
    asked for, and then only a confidently found skeleton is used. Fingers are sized from the knuckles and finger
    lengths too (a hand seen from the back drew thin, rake-like fingers)."""
    import numpy as np
    e, seen, model = _engine(tmp_path, "flux2")
    try:
        e.face_redraw({"model": model, "target": "hands", "boxes": [[0.3, 0.3, 0.45, 0.5]], "strength": 0.5, "seed": 4})
    finally:
        _done(seen)
    (a,) = seen["reqs"]
    assert len(a["image_paths"]) == 1  # no hand_shape: Klein just fixes the hand
    assert H.confident(np.full(21, 0.8)) and not H.confident(np.r_[np.full(18, 0.8), [0.1, 0.1, 0.2]])
    assert not H.confident(np.full(21, 0.45))
    squashed = OPEN_HAND.copy().astype(np.float32)
    squashed[0] = squashed[9] + (squashed[0] - squashed[9]) * 0.25  # the wrist seen end-on: a short palm line
    assert H.hand_size(squashed) > 0.8 * H.hand_size(OPEN_HAND)
    for f in ("i2i_canvas.js", "flow.js"):
        src = (Path(__file__).resolve().parents[2] / "app" / "renderer" / f).read_text()
        assert "this.hf.shape === true" in src or "n.handShape === true" in src  # (hands only: 🦶 / 🦵 never)

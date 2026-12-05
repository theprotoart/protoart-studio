"""🔍 Face close-ups for Edit with words' extra pictures, and 🎭 Face detail with a newer model (crop, redraw, stitch)."""
from pathlib import Path

import numpy as np
from PIL import Image

import engine


class _Finder:
    def __init__(self, boxes):
        self.boxes = boxes

    def find(self, image, **k):
        return list(self.boxes)


def _eng(boxes):
    e = engine.Engine.__new__(engine.Engine)
    e.face_finder = _Finder(boxes)
    e.said = []
    e.emit = lambda m: e.said.append(m)
    return e


def test_face_closeups_are_added_after_the_extra_pictures():
    e = _eng([(380, 120, 440, 190)])  # a small face in a 800 x 600 picture
    refs = [Image.new("RGB", (800, 600), (90, 90, 90)), Image.new("RGB", (800, 600), (10, 10, 10))]
    prompt = e._add_face_closeups(refs, "swap the head", 3)
    assert len(refs) == 3 and refs[2].size == (768, 768)  # one close-up (no room for the second)
    assert "Picture 4 is a close-up of the face in Picture 2" in prompt and prompt.startswith("swap the head")
    big = _eng([(50, 40, 750, 580)])  # the picture is already a close-up: nothing added
    refs = [Image.new("RGB", (800, 600))]
    assert big._add_face_closeups(refs, "x", 3) == "x" and len(refs) == 1
    none = _eng([])
    refs = [Image.new("RGB", (800, 600))]
    assert none._add_face_closeups(refs, "x", 3) == "x" and len(refs) == 1


def test_face_redraw_changes_only_the_faces(tmp_path):
    e = _eng([(200, 150, 280, 250)])
    src = tmp_path / "in.png"
    img = Image.new("RGB", (640, 480), (100, 120, 140))
    img.save(src)
    sent = []

    class _Mlx:
        def request(self, req, on_event=None):
            sent.append(req)
            stripes = np.zeros((req["height"], req["width"], 3), np.uint8)
            stripes[:, (np.arange(req["width"]) // 64) % 2 == 1] = 255
            Image.fromarray(stripes).save(req["out"])  # (new detail: the broad colours are put back to the original's)

    e.mlx = _Mlx()
    e._mlx_load = lambda spec, loras, **k: None
    e._source_picture = lambda a: ({"path": str(src), "id": 7, "settings": {}}, Image.open(src))
    e.wait_if_paused = lambda: None
    import threading
    e.cancel_event = threading.Event()
    saved = {}

    def _save(out, settings, suffix=""):
        p = tmp_path / f"out_{suffix}.png"
        out.save(p)
        saved["img"], saved["settings"] = out, settings
        return p

    e._save = _save

    class _Lib:
        def add_image(self, path, settings, parent_id=None, kind=""):
            return {"id": 8, "path": str(path), "kind": kind, "parent": parent_id}

    e.library = _Lib()
    e._content_check = lambda rec, im: rec
    old_thumbs, old_home = engine.thumbs.make, engine.paths.HOME
    try:
        engine.thumbs.make = lambda *a, **k: None
        engine.paths.HOME = tmp_path
        rec = e.face_redraw({"path": str(src), "model": "zimage_turbo_mlx_q4", "strength": 0.3, "seed": 4})
    finally:
        engine.thumbs.make, engine.paths.HOME = old_thumbs, old_home
    assert rec["kind"] == "faces" and rec["parent"] == 7
    assert len(sent) == 1 and abs(sent[0]["image_strength"] - 0.7) < 1e-6 and Path(sent[0]["init_image"]).name.startswith("face_in")
    out = np.asarray(saved["img"]).astype(int)
    assert tuple(out[10, 10]) == (100, 120, 140)  # far from the face: untouched
    face = np.abs(out[170:230, 210:270] - np.array([100, 120, 140])).mean()
    assert face > 10  # the face: redrawn
    assert saved["settings"]["face_detail"]["faces"] == 1


def test_face_redraw_needs_a_fast_model_and_passes_through_without_faces(tmp_path):
    e = _eng([])
    src = tmp_path / "in.png"
    Image.new("RGB", (64, 64)).save(src)
    e._source_picture = lambda a: ({"path": str(src), "id": 3}, Image.open(src))
    try:
        e.face_redraw({"path": str(src), "model": "sd15"})
        assert False
    except engine.UserError as err:
        assert "Z-Image" in str(err)
    assert e.face_redraw({"path": str(src), "model": "zimage_turbo_mlx_q4"}) == {"path": str(src), "id": 3}


def test_box_crop_gives_a_soft_rectangle_with_room():
    import detailer
    img = Image.new("RGB", (800, 600))
    crop, region, mask = detailer.box_crop(img, (380, 280, 420, 330), padding=2.5, work=512)
    left, top, right, bottom = region
    assert crop.size == (512, 512) and right - left == bottom - top == 125  # 2.5 × the hand's longer side
    m = np.asarray(mask)
    assert m[256, 256] == 255 and m[5, 5] == 0  # the hand area (a third bigger), not the whole crop
    assert m[256, 256 + 120] < 255  # softened edge
    x_edge = int((420 - left) * 512 / 125)  # the hand's own edge is fully new (a soft edge there made ghost fingers)
    assert m[256, x_edge - 2] == 255 and m[256, x_edge + 6] == 255


def test_hands_with_klein_are_fixed_by_an_edit(tmp_path):
    e = _eng([])
    e.hand_boxes = lambda image: [(300, 200, 360, 280)]
    src = tmp_path / "in.png"
    Image.new("RGB", (640, 480), (100, 120, 140)).save(src)
    sent = []

    class _Mlx:
        def request(self, req, on_event=None):
            sent.append(req)
            Image.new("RGB", (req["width"], req["height"]), (90, 110, 130)).save(req["out"])

    e.mlx = _Mlx()
    loaded = {}
    e._mlx_load = lambda spec, loras, **k: loaded.update(k)
    e._source_picture = lambda a: ({"path": str(src), "id": 7, "settings": {}}, Image.open(src))
    e.wait_if_paused = lambda: None
    import threading
    e.cancel_event = threading.Event()
    e._save = lambda out, settings, suffix="": (tmp_path / f"o_{suffix}.png", out.save(tmp_path / f"o_{suffix}.png"))[0]
    e.library = type("L", (), {"add_image": lambda self, p, s, parent_id=None, kind="": {"id": 9, "path": str(p), "kind": kind, "s": s}})()
    e._content_check = lambda rec, im: rec
    old_thumbs, old_home = engine.thumbs.make, engine.paths.HOME
    try:
        engine.thumbs.make = lambda *a, **k: None
        engine.paths.HOME = tmp_path
        rec = e.face_redraw({"path": str(src), "model": "flux2_klein_mlx_q4", "target": "hands"})
    finally:
        engine.thumbs.make, engine.paths.HOME = old_thumbs, old_home
    assert loaded.get("variant") == "edit"
    assert sent[0]["image_paths"] and "init_image" not in sent[0] and sent[0]["prompt"].startswith("Fix the hand")
    assert rec["s"]["hand_fix"]["hands"] == 1 and rec["path"].endswith("o_hands.png")


def test_find_hands_asks_for_a_box_per_hand():
    """🔍 Find hands: one box per hand (phrase grounding); the outline search gave one region for all and no boxes,
    so no hands were found. A box covering most of the picture (a whole person) is left out."""
    e = _eng([])
    asked = []

    class _Fl:
        def find_words(self, image, words, boxes_only=False):
            asked.append((words, boxes_only))
            return [], [[10, 10, 60, 70], [100, 100, 130, 140], [0, 0, 600, 450]]
    e.interrogator = _Fl()
    e._florence_ready = lambda: None
    e.unload = lambda: None
    boxes = e.hand_boxes(Image.new("RGB", (640, 480)))
    assert asked == [("hand", True)]
    assert boxes == [(10.0, 10.0, 60.0, 70.0), (100.0, 100.0, 130.0, 140.0)]

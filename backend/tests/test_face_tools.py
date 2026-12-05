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

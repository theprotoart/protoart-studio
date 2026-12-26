"""🎭 Person swap (SAM 3.1): SAM finds the person, they're painted black with their pose skeleton on top, the picture
reader's pose words go into the instruction, and the new person is put onto the original (never onto the black).
Also: the person swaps say where glasses come from (they used to keep the old person's)."""
import threading
from pathlib import Path

import numpy as np
from PIL import Image

import engine
import person_swap

ROOT = Path(__file__).resolve().parents[2]
APP = (ROOT / "app" / "renderer" / "app.js").read_text()
CANVAS = (ROOT / "app" / "renderer" / "i2i_canvas.js").read_text()
HTML = (ROOT / "app" / "renderer" / "index.html").read_text()
ENG = (ROOT / "backend" / "engine.py").read_text()
VLM = (ROOT / "backend" / "vlm.py").read_text()
NOTICES = (ROOT / "THIRD_PARTY_NOTICES.md").read_text()


def _blob(h, w, box):
    m = np.zeros((h, w), bool)
    x1, y1, x2, y2 = box
    m[y1:y2, x1:x2] = True
    return m


def test_pick_follows_the_painted_area_else_the_biggest():
    a, b = _blob(100, 200, (10, 10, 60, 90)), _blob(100, 200, (120, 5, 190, 95))  # b is bigger
    found = [(0.9, a, (10, 10, 60, 90)), (0.8, b, (120, 5, 190, 95))]
    assert person_swap.pick(found) is b
    hint = _blob(100, 200, (20, 20, 40, 40))
    assert person_swap.pick(found, hint) is a
    assert person_swap.pick([], hint) is None


def test_grow_fills_holes_and_adds_room():
    m = _blob(200, 200, (50, 50, 150, 150))
    m[90:110, 90:110] = False  # a hole (the gap between an arm and the body)
    g = person_swap.grow(m, (200, 200))
    assert g[100, 100] and g[48, 100] and not g[10, 10]


def test_blackout_paints_the_person_and_draws_their_skeleton():
    img = Image.new("RGB", (200, 200), (200, 180, 160))
    m = _blob(200, 200, (60, 20, 140, 190))
    person = [(0.0, 0.0, 0.0)] * 18
    person[1] = (100, 50, 0.9)   # neck
    person[2] = (80, 55, 0.9)    # right shoulder
    person[8] = (90, 120, 0.9)   # right hip
    out = np.array(person_swap.blackout(img, m, person_swap.person_keypoints([person], m)))
    assert (out[10, 10] == [200, 180, 160]).all()  # outside: untouched
    inside = out[m]
    assert (inside == 0).all(axis=1).mean() > 0.8 and (inside.sum(axis=1) > 0).any()  # black, with coloured lines


def test_skeleton_must_lie_in_the_mask():
    m = _blob(100, 100, (0, 0, 40, 100))
    inside = [(10.0, 10.0 + i, 0.9) for i in range(18)]
    outside = [(80.0, 10.0 + i, 0.9) for i in range(18)]
    assert person_swap.person_keypoints([outside, inside], m) == [inside]
    assert person_swap.person_keypoints([outside], m) == []


def test_the_instruction_has_the_pose_words_and_the_glasses_rule():
    p = person_swap.prompt_for("Keep the outfit.", "Sitting on a crate, smiling, playing the guitar")
    assert "black silhouette" in p and "skeleton" in p and "birthmarks" in p and "around the eyes" in p
    assert "glasses" not in p.lower()  # 🕶 the word alone made models add glasses
    assert "The pose and expression: Sitting on a crate, smiling, playing the guitar." in p and p.endswith("Keep the outfit.")
    assert "pose and expression" not in person_swap.prompt_for("", "")


class _Masker:
    def __init__(self, found):
        self.found = found

    def masks(self, image, text="person", threshold=0.4):
        self.text = text
        return self.found


class _Pose:
    def keypoints(self, image):
        return [[(100.0, 40.0 + 5 * i, 0.9) for i in range(18)]]


class _Patch:
    def __init__(self):
        self.undo = []

    def setattr(self, obj, name, value):
        self.undo.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def restore(self):
        for obj, name, value in reversed(self.undo):
            setattr(obj, name, value)


def _eng(found, monkeypatch):
    e = engine.Engine.__new__(engine.Engine)
    e.events = []
    e.emit = e.events.append
    e.cancel_event = threading.Event()
    e._sam_masker = _Masker(found)
    e.pose_detector = _Pose()
    e.unload = lambda: None
    e.drop_helpers = lambda: None
    e.enhancer = None
    monkeypatch.setattr(engine, "total_ram_gb", lambda: 32)
    monkeypatch.setattr(person_swap, "download", lambda emit=None, allow_download=True: "/nowhere")
    import vlm
    monkeypatch.setattr(vlm, "supported", lambda: False)
    return e


def test_prepare_blacks_out_the_found_person():
    monkeypatch = _Patch()
    try:
        _blacks_out(monkeypatch)
    finally:
        monkeypatch.restore()


def _blacks_out(monkeypatch):
    img = Image.new("RGB", (200, 200), (90, 160, 200))
    found = [(0.9, _blob(200, 200, (70, 30, 130, 190)), (70, 30, 130, 190))]
    e = _eng(found, monkeypatch)
    pic, mask, prompt = e._person_swap_prepare(img, None, "Keep the outfit.", {"ps_target": "the man"})
    assert e._sam_masker.text == "the man"
    a, m = np.array(pic), np.array(mask) > 127
    assert m[100, 100] and not m[5, 5] and (a[5, 5] == [90, 160, 200]).all()
    assert (a[m] == 0).all(axis=1).mean() > 0.7
    assert e._person_swap_last == {"found": 1, "skeleton": True, "pose_words": "", "marks": None}
    assert prompt.endswith("Keep the outfit.")


def test_prepare_falls_back_to_the_painted_area():
    monkeypatch = _Patch()
    try:
        _falls_back(monkeypatch)
    finally:
        monkeypatch.restore()


def _falls_back(monkeypatch):
    img = Image.new("RGB", (100, 100), (90, 160, 200))
    e = _eng([], monkeypatch)
    hint = Image.fromarray((_blob(100, 100, (30, 30, 70, 90)) * 255).astype(np.uint8), "L")
    _, mask, _ = e._person_swap_prepare(img, hint, "", {})
    assert np.array(mask)[60, 50] > 127
    try:
        e._person_swap_prepare(img, None, "", {})
        raise AssertionError("no person and nothing painted should stop with a message")
    except engine.UserError as err:
        assert "found no person" in str(err)


def test_wired_into_edit_with_words_and_the_ui():
    assert 'args.get("recipe") == "person_swap"' in ENG and "self._person_swap_prepare(image, mask, prompt, args)" in ENG
    assert "image = crop_orig" in ENG and "stitch = (whole_orig, stitch[1], stitch[2])" in ENG  # onto the original
    assert '"pose": ("Describe only the body pose and the facial expression' in VLM
    assert 'id: "person_swap"' in APP and 'ps_target: String(this.form.ps_target' in APP and 'id: "person_swap"' in CANVAS
    assert "form.edit_recipe === 'person_swap'" in HTML and 'v-model="form.ps_target"' in HTML
    assert person_swap.SAM_REVISION and len(person_swap.SAM_REVISION) == 40 and "LICENSE" in person_swap.SAM_FILES
    assert "SAM 3.1" in NOTICES


def test_swaps_say_where_glasses_come_from():
    assert "SWAP_FACE_ITEMS" in ENG and 'PERSON_RECIPES + ("into_pose",)' in ENG
    assert "glasses" not in engine.SWAP_FACE_ITEMS.lower() and "birthmark" in engine.SWAP_FACE_ITEMS.lower()
    assert "lighter or darker skin" in engine.SWAP_FACE_ITEMS and "smooth the skin" in engine.SWAP_FACE_ITEMS
    assert "birthmark" in person_swap.prompt_for("", "").lower()
    assert "self._read_marks(refs[0])" in ENG and '"marks": ("Look closely at the main person' in VLM


def test_marks_are_read_from_the_picture_reader():
    m = person_swap.read_marks("Glasses: no. Skin: vitiligo patches around the mouth, eyes and on both hands and forearms.")
    assert m["glasses"] is False and "vitiligo" in m["skin"] and "hands" in m["skin"]
    m = person_swap.read_marks("Glasses: yes, black rectangular frames. Skin: none")
    assert m["glasses"] is True and "rectangular" in m["glasses_look"] and m["skin"] == ""
    assert person_swap.read_marks("A woman smiling.") is None


def test_no_glasses_means_the_word_never_appears():
    p = person_swap.prompt_for("", "", {"glasses": False, "glasses_look": "", "skin": "vitiligo on the chest and hands"})
    assert "glasses" not in p.lower() and "eyes are bare" in p
    assert "vitiligo on the chest and hands" in p and "don't even out" in p
    p = person_swap.prompt_for("", "", {"glasses": True, "glasses_look": "black frames", "skin": ""})
    assert "same glasses as in Picture 2 (black frames)" in p
    w = person_swap.marks_words({"glasses": None, "glasses_look": "", "skin": ""})
    assert "glasses" not in w.lower()


def test_face_and_skin_words_are_off_unless_turned_on():
    # 🕶 the user decides the words: nothing is added unless "Add face & skin words for me" is on
    assert 'args.get("swap_face_items", False)' in ENG and 'args.get("read_marks", False)' in ENG
    p = person_swap.prompt_for("", "", None, face=False)
    assert "birthmark" not in p and "glasses" not in p.lower() and "Picture 2" in p
    assert "swap_face_items: !!this.swapFaceWords" in APP and 'loadJSON("protoart.swapFaceWords", false)' in APP
    assert "toggleSwapFaceWords()" in HTML

"""↔ Expand with Qwen-Image 2.1 Edit, and ✏️ Edit with words on Krea 2: what goes to the fast engine (it's stood in
for: it hands back the picture it was given)."""
import sys
import threading
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _engine(tmp, image):
    import engine
    from PIL import Image
    e = engine.Engine.__new__(engine.Engine)
    e.emit = lambda ev: None
    e.previews = False
    e.cancel_event = threading.Event()
    e._source_picture = lambda args, what="picture": ({"path": None, "id": None}, image)
    seen = {"loads": []}

    def load(spec, loras, **kw):
        seen["loads"].append((spec["family"], kw.get("variant"), kw.get("extra_loras")))
        return 8

    def request(msg, on_event=None):
        seen["req"] = msg
        Image.open(msg["image_paths"][0]).convert("RGB").resize((msg["width"], msg["height"])).save(msg["out"])

    e._mlx_load = load
    e.mlx = types.SimpleNamespace(request=request)
    e.library = types.SimpleNamespace(add_image=lambda path, settings, parent_id=None, kind=None: {"id": 1, "settings": settings, "kind": kind})
    e._save = lambda result, settings, suffix="": str(Path(tmp) / f"out_{suffix}.png")
    e._content_check = lambda rec, result: rec
    seen["home"], seen["thumbs"] = engine.paths.HOME, engine.thumbs.make
    engine.paths.HOME = Path(tmp)
    engine.thumbs.make = lambda *a, **k: None
    return e, seen


def _restore(seen):
    import engine
    engine.paths.HOME, engine.thumbs.make = seen["home"], seen["thumbs"]


def test_expand_with_qwen_edit(tmp_path):
    import engine
    from PIL import Image
    image = Image.new("RGB", (640, 480), (30, 140, 90))
    e, seen = _engine(tmp_path, image)
    try:
        rec = e.outpaint_klein({"edit_model": "qwen21_turbo_mlx_q4", "prompt": "a beach", "seed": 3,
                                "outpaint": {"left": 160, "right": 160, "edit": True}})
    finally:
        _restore(seen)
    assert seen["loads"] == [("qwen21", "edit", None)]
    req = seen["req"]
    assert req["prompt"].startswith("Outpaint:") and req["prompt"].endswith("Around it: a beach")
    assert len(req["image_paths"]) == 1 and req["width"] > req["height"]
    st = rec["settings"]
    assert st["inpaint"]["engine"] == "qwen21_edit" and st["loras"] == [] and rec["kind"] == "outpaint"


def test_expand_without_the_switch_stays_the_fast_redraw(tmp_path):
    from PIL import Image
    image = Image.new("RGB", (640, 480), (30, 140, 90))
    e, seen = _engine(tmp_path, image)
    e.mlx.request = lambda msg, on_event=None: (seen.__setitem__("req", msg),
                                                Image.open(msg["init_image"]).save(msg["out"]))
    try:
        e.outpaint_klein({"edit_model": "qwen21_turbo_mlx_q4", "prompt": "", "outpaint": {"left": 160}})
    finally:
        _restore(seen)
    assert seen["loads"][0][1] is None and "init_image" in seen["req"]  # ⚡ the picture model redraws (as before)


def test_krea2_edit_route(tmp_path):
    from PIL import Image
    image = Image.new("RGB", (900, 1200), (200, 120, 90))
    ref = tmp_path / "person.png"
    Image.new("RGB", (600, 800), (10, 10, 10)).save(ref)
    e, seen = _engine(tmp_path, image)
    e._krea2_edit_lora = lambda fname: f"/loras/{fname}"
    e._krea2_reader_dir = lambda spec: None
    e._steppe_available = lambda: False
    try:
        e.edit_words({"edit_model": "krea2_turbo_mlx_mixed", "prompt": "put the person from picture 2 on the sofa",
                      "refs": [str(ref)], "krea2_kind": "identity", "seed": 1, "_return_image": True})
    finally:
        _restore(seen)
    fam, variant, extra = seen["loads"][0]
    assert fam == "krea2" and variant == "edit" and extra == [("/loras/krea2_identity_edit_v2_r64.safetensors", 1.0)]
    req = seen["req"]
    assert req["steps"] == 8 and req["cfg"] == 1.0 and len(req["image_paths"]) == 2
    k = req["krea2_edit"]
    assert k["places"] == ["aligned", "beside"] and k["boosts"][0] == 1.0 and 2 <= k["boosts"][1] <= 3 and k["grounding_px"] == 768


def test_krea2_edit_faster(tmp_path):
    from PIL import Image
    image = Image.new("RGB", (900, 1200), (200, 120, 90))
    sizes = {}
    for speed in ("best", "fast"):
        e, seen = _engine(tmp_path, image)
        e._krea2_edit_lora = lambda fname: f"/loras/{fname}"
        e._krea2_reader_dir = lambda spec: None
        e._steppe_available = lambda: False
        try:
            e.edit_words({"edit_model": "krea2_turbo_mlx_mixed", "prompt": "make it night", "krea2_speed": speed, "seed": 1})
        finally:
            _restore(seen)
        sizes[speed] = (seen["req"]["steps"], seen["req"]["width"] * seen["req"]["height"])
    assert sizes["best"][0] == 8 and sizes["fast"][0] == 6
    assert sizes["fast"][1] < sizes["best"][1] * 0.8  # a smaller picture too


def test_expand_with_klein_9b_zooms_out(tmp_path):
    """✨ Klein 9B: no green border (it kept it as a green bar) and no 4B outpaint LoRA: it's shown the picture itself,
    asked to zoom out to the wider frame, and the picture is found in the result and put back."""
    from PIL import Image
    image = Image.new("RGB", (640, 480), (30, 140, 90))
    e, seen = _engine(tmp_path, image)
    sizes = {}

    def request(msg, on_event=None):
        seen["req"] = msg
        ref = Image.open(msg["image_paths"][0]).convert("RGB")
        sizes["ref"] = ref.size
        # a zoomed-out drawing: grey around, the picture in the middle at its place
        out = Image.new("RGB", (msg["width"], msg["height"]), (120, 120, 120))
        k = msg["width"] / 960
        out.paste(ref.resize((round(640 * k), round(480 * k))), (round(160 * k), 0))
        out.save(msg["out"])

    e.mlx.request = request
    try:
        rec = e.outpaint_klein({"edit_model": "flux2_klein9b_mlx_q4", "prompt": "", "seed": 3, "outpaint": {"left": 160, "right": 160}})
    finally:
        _restore(seen)
    fam, variant, extra = seen["loads"][0]
    assert fam == "flux2" and variant == "edit" and extra is None  # (no outpaint LoRA)
    req = seen["req"]
    assert req["prompt"].startswith("Zoom out from Picture 1: show the same scene in a wider frame")
    r = sizes["ref"]
    assert abs(r[0] / r[1] - 640 / 480) < 0.05  # the picture itself, not the wide green canvas
    assert rec["settings"]["inpaint"]["engine"] == "flux2_klein9b" and rec["settings"]["loras"] == []

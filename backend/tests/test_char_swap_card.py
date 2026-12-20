"""🕺 Image to image → Swap a character: two jobs (this person in that picture / copy a pose), each with its ways
(Edit with words' recipes, the first picked for you), and the matching simple Chain templates."""
import json
import subprocess
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "app" / "renderer"


def _char():
    js = (R / "i2i_canvas.js").read_text()
    out = subprocess.run(["node", "-e", js + "\nconst C = globalThis.CHAR_SWAP; console.log(JSON.stringify({swap: C.swap, pose: C.pose,"
                          " k1: C.kindOf('replace_subject'), k2: C.kindOf('pose_transfer'), k3: C.kindOf('head_swap')}));"],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_two_jobs_and_their_ways():
    c = _char()
    assert [m["id"] for m in c["swap"]["methods"]] == ["replace_subject", "into_pose", "character_swap", "swap_anything"]
    assert [m["id"] for m in c["pose"]["methods"]] == ["copy_pose", "pose_transfer"]
    assert c["swap"]["p1"] == "who goes out" and c["swap"]["p2"] == "who goes in"
    assert (c["k1"], c["k2"], c["k3"]) == ("swap", "pose", None)
    app = (R / "app.js").read_text()
    for kind in ("swap", "pose"):  # every way is a real recipe
        for m in c[kind]["methods"]:
            assert f'{{ id: "{m["id"]}", label:' in app


def test_card_and_templates():
    html = (R / "index.html").read_text()
    assert 'class="char-swap"' in html and "charSwapPictures" in html and "pickCharMethod(m.id)" in html
    flow = (R / "flow.js").read_text()
    assert 'id: "swapperson"' in flow and 'id: "copyposesimple"' in flow


def test_painted_person_is_the_one_changed():
    """🎭 Swap anything / the other swaps with one of two people painted: the picture is cut close around them (not
    edited whole, where the model picked the other player), and the words say which side they're on."""
    import sys
    sys.path.insert(0, str(R.parents[1] / "backend"))
    from PIL import Image, ImageDraw
    import engine
    assert {"swap_anything", "into_pose", "replace_subject", "character_swap", "head_swap"} <= set(engine.PERSON_RECIPES)
    m = Image.new("L", (1000, 700))
    ImageDraw.Draw(m).ellipse((0, 50, 560, 700), fill=255)  # the player on the left, painted (more than half the picture)
    assert engine.crop_around(m.getbbox(), m.size) is None  # (the old way: the whole picture edited)
    box = engine.crop_around(m.getbbox(), m.size, context=0.12, min_side=256, most=0.92)
    assert box and box[2] < 1000
    assert engine.painted_side(m.crop(box)) == "on the left"
    whole = Image.new("L", (600, 800), 255)
    assert engine.painted_side(whole) == ""
    src = (R.parents[1] / "backend" / "engine.py").read_text()
    assert 'person = args.get("recipe") in PERSON_RECIPES' in src and "Only the person {where} of Picture 1 changes" in src


def test_unchanged_paint_is_said():
    import sys
    sys.path.insert(0, str(R.parents[1] / "backend"))
    from PIL import Image, ImageDraw
    import engine
    a = Image.new("RGB", (200, 200), (90, 60, 40))
    m = Image.new("L", (200, 200))
    ImageDraw.Draw(m).rectangle((20, 20, 120, 180), fill=255)
    b = a.copy()
    ImageDraw.Draw(b).rectangle((140, 20, 190, 180), fill=(250, 250, 250))  # changed outside the paint only
    assert engine.painted_unchanged(a, b, m)
    ImageDraw.Draw(b).rectangle((30, 30, 110, 170), fill=(250, 250, 250))
    assert not engine.painted_unchanged(a, b, m)

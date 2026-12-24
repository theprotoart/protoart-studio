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
    assert [m["id"] for m in c["swap"]["methods"]] == ["replace_subject", "person_swap", "smart_swap", "replace_character", "into_pose", "body_swap", "character_swap", "swap_anything"]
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


def test_only_what_changed_is_taken():
    """🧑 A ▭ box over one player and part of the other: the background and the other player come back exactly as the
    original (no soft halo, no seam), and the new person comes through whole, with a crisp edge."""
    import sys
    sys.path.insert(0, str(R.parents[1] / "backend"))
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw
    import engine
    W, H = 800, 560
    yy, xx = np.mgrid[0:H, 0:W]
    bg = np.stack([80 + xx * 0.1, 60 + yy * 0.1, 50 + 0 * xx], 2).astype(np.float32)
    before = bg.copy()
    cv2.ellipse(before, (260, 330), (160, 240), 0, 0, 360, (70, 50, 120), -1)
    cv2.ellipse(before, (560, 300), (150, 260), 0, 0, 360, (200, 190, 180), -1)
    after = bg + np.random.default_rng(0).normal(0, 3, bg.shape)
    cv2.ellipse(after, (560, 300), (150, 260), 0, 0, 360, (205, 186, 184), -1)  # the other one, redrawn a little different
    cv2.ellipse(after, (270, 320), (140, 250), 0, 0, 360, (220, 200, 150), -1)  # the new person
    B = Image.fromarray(np.clip(before, 0, 255).astype(np.uint8))
    A = Image.fromarray(np.clip(after, 0, 255).astype(np.uint8))
    box = Image.new("L", (W, H))
    ImageDraw.Draw(box).rectangle((60, 10, 500, 555), fill=255)
    mm = np.asarray(engine.change_matte(B, A, box))
    for x, y in [(100, 500), (120, 40), (470, 250)]:  # background, and the other player inside the box: the original
        assert mm[y, x] == 0, (x, y, mm[y, x])
    assert mm[320, 270] == 255 and mm[320, 395] > 200  # the new person, to their edge
    assert (mm[320, 412:450] > 20).sum() < 6  # a crisp edge: just outside them it is the original again (the old way faded ~50 px)
    src = (R.parents[1] / "backend" / "engine.py").read_text()
    assert "m = change_matte(image, result, m) or m" in src


def test_fix_hands_klein_takes_six_steps():
    src = (R.parents[1] / "backend" / "engine.py").read_text()
    assert "HAND_STEPS_KLEIN = 6" in src
    assert 'if body and edit and spec["family"] == "flux2":' in src and "steps = max(steps, HAND_STEPS_KLEIN)" in src


def test_fix_hands_square_is_smaller_on_small_macs():
    src = (R.parents[1] / "backend" / "engine.py").read_text()
    assert "HAND_WORK_SMALL = 576" in src
    assert 'work = HAND_WORK_SMALL if 0 < total_ram_gb() < 12 else 768' in src
    # 6 steps at 576² ≈ 3.4 steps at 768²: less time than the old 4 steps at 768
    assert 6 * (576 / 768) ** 2 < 4


def test_recipe_lora_not_fetched_before_lora_list_is_read():
    js = (R.parents[1] / "app" / "renderer" / "app.js").read_text()
    a = js[js.index("    recipeAutoGet() {"):js.index("    editRecipeLora(r = this.editRecipe())")]
    assert "this.lorasReady" in a
    assert "this.lorasReady = true;" in js[js.index("    async refreshLoras() {"):][:200]

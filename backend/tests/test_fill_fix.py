"""🖌 FLUX.1 Fill keeps what it drew (fill_fix.py): instructions read as descriptions, Grow, and the paste-back area."""
import numpy as np
from PIL import Image, ImageDraw

import fill_fix


def test_instructions_are_read_as_what_should_be_there():
    assert fill_fix.describe('change the Jersey number to "34"') == 'the Jersey number "34", clearly printed'
    assert fill_fix.describe("change the jacket to red") == "red jacket"
    assert fill_fix.describe("make the jacket red") == "red jacket"
    assert fill_fix.describe("add a red hat") == "a red hat"
    assert fill_fix.describe("replace the sky with a stormy sunset") == "a stormy sunset"
    assert fill_fix.describe("white jersey number 34") is None  # a description already: left alone
    assert fill_fix.describe("a red scarf") is None


def test_grow_makes_the_painted_area_bigger():
    m = Image.new("L", (100, 100))
    ImageDraw.Draw(m).rectangle([40, 40, 59, 59], fill=255)
    g = np.asarray(fill_fix.grow(m, 6)) > 127
    assert g[34, 50] and g[50, 65] and not g[30, 50]
    assert fill_fix.grow(m, 0) is m


def test_what_the_model_drew_past_the_paint_is_kept_whole():
    orig = Image.new("RGB", (200, 120), (180, 30, 30))
    ImageDraw.Draw(orig).rectangle([40, 30, 80, 90], fill=(250, 250, 250))  # the old "2"
    ImageDraw.Draw(orig).rectangle([110, 30, 150, 90], fill=(250, 250, 250))  # the "4"
    drawn = orig.copy()
    g = ImageDraw.Draw(drawn)
    g.rectangle([40, 30, 80, 90], fill=(180, 30, 30))
    g.rectangle([36, 30, 84, 40], fill=(250, 250, 250))  # a new "3": its top spills left of the paint
    g.rectangle([36, 55, 84, 62], fill=(250, 250, 250))
    g.rectangle([36, 82, 84, 90], fill=(250, 250, 250))
    g.rectangle([74, 30, 84, 90], fill=(250, 250, 250))
    mask = Image.new("L", (200, 120))
    ImageDraw.Draw(mask).rectangle([46, 34, 86, 88], fill=255)  # painted, but short of the 2's left side
    area = np.asarray(fill_fix.paste_area(orig, drawn, mask))
    assert area[35, 38] > 127 and area[60, 38] > 127  # the spill is pasted back too
    assert area[60, 130] < 20 and area[10, 10] < 20  # the "4" and the rest stay the original's
    out = np.asarray(Image.composite(drawn, orig, Image.fromarray(area)))
    assert out[48, 42][1] < 60  # the old 2's left edge is gone (red jersey there now)


def test_fill_uses_them():
    src = open("engine.py").read()
    assert "fill_fix.describe(prompt)" in src and "fill_fix.paste_area(keep, drawn" in src and 'args.get("fill_grow")' in src

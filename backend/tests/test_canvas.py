"""🧱 Canvas (Image to image) and the page's other choices: the fill preparation (backend/canvas_fill.py), the board
growing, the four big Image to image choices and what a picture dropped on Create's prompt box is for."""
import base64
import io
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

import canvas_fill

ROOT = Path(__file__).resolve().parents[2]


def _js(expr):
    js = "globalThis.window = undefined;\n" + (ROOT / "app" / "renderer" / "i2i_canvas.js").read_text() + \
         f"\nconst C = globalThis.CanvasLogic, D = globalThis.DropLogic, G = globalThis.I2I_GROUPS;\nconsole.log(JSON.stringify({expr}));"
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr[-800:]
    return json.loads(r.stdout)


def _half(size=256, fill=(0, 90, 200)):
    """A frame half over a picture: the left half picture, the right half empty board."""
    im = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    im.paste(Image.new("RGBA", (size // 2, size), fill + (255,)), (0, 0))
    return im


def test_half_empty_frame_is_filled_and_masked():
    start, mask, paste, empty = canvas_fill.prep(_half())
    assert abs(empty - 0.5) < 1e-6
    s, m, p = np.asarray(start), np.asarray(mask), np.asarray(paste)
    assert start.mode == "RGB" and mask.mode == "L" and paste.mode == "L"
    assert tuple(s[100, 20]) == (0, 90, 200)  # the picture stays as it is
    assert abs(int(s[100, 240, 2]) - 200) < 70  # the empty part starts from the picture's colours, not black
    assert m[100, 240] == 255 and m[100, 20] == 0  # draw in the empty part, not far into the picture
    assert m[100, 128 - 6] == 255  # the seam (a little into the picture) is redrawn too
    assert p[100, 250] == 255 and p[100, 10] == 0  # pasted back over the empty part only…
    assert 0 < p[100, 120] < 255  # …softly over the seam


def test_all_picture_frame_redraws_with_soft_edges():
    start, mask, paste, empty = canvas_fill.prep(Image.new("RGBA", (128, 128), (10, 200, 30, 255)))
    assert empty == 0.0
    assert np.asarray(mask).min() == 255  # the whole frame is redrawn (by Change, set on the page)
    p = np.asarray(paste)
    assert p[64, 64] == 255 and p[0, 64] < 128 and p[64, 0] < 128  # its edges blend into the board around it


def test_empty_frame_is_a_new_picture():
    start, mask, paste, empty = canvas_fill.prep(Image.new("RGBA", (64, 96), (0, 0, 0, 0)))
    assert empty == 1.0 and start.size == (64, 96)
    assert np.asarray(mask).min() == 255 and np.asarray(paste).min() == 255


def test_board_grows_to_take_the_frame():
    assert canvas_fill.grow(640, 480, 384, -16, 512, 512) == (896, 512, 0, 16)
    assert canvas_fill.grow(640, 480, -256, 0, 512, 512) == (896, 512, 256, 0)
    assert canvas_fill.grow(640, 480, 64, 0, 512, 480) == (640, 480, 0, 0)  # inside: the same board
    for args in ((640, 480, 384, -16, 512, 512), (640, 480, -256, -300, 512, 512), (640, 480, 64, 0, 512, 480)):
        w, h, dx, dy = canvas_fill.grow(*args)
        assert _js(f"C.grow({', '.join(map(str, args))})") == {"w": w, "h": h, "dx": dx, "dy": dy}  # page = engine


def test_canvas_view_logic():
    assert _js("C.startFrame(640, 480, 512)") == {"fx": 384, "fy": -16}  # half off the right side
    assert _js("C.startFrame(0, 0, 1024)") == {"fx": 0, "fy": 0}  # an empty board: the frame is the picture
    assert _js("C.overlap(640, 480, 384, 0, 512)") == 256 * 480 / 512 ** 2
    assert _js("C.overlap(640, 480, 2000, 0, 512)") == 0
    assert _js("C.bounds(0, 0, 0, 0, 512)") == {"x0": 0, "y0": 0, "x1": 512, "y1": 512}
    assert _js("[C.side('sd15'), C.side('sdxl'), C.snap(13), C.snap(-13)]") == [512, 1024, 16, -16]


def test_big_choices_hold_every_mode_once():
    groups = _js("G")
    assert [g["id"] for g in groups] == ["edit", "faces", "people", "restyle", "detail", "fix", "combine", "canvas"]  # (🧱 Canvas: its own view)
    assert next(g for g in groups if g["id"] == "canvas")["modes"] == []
    assert next(g for g in groups if g["id"] == "people")["modes"] == []  # (🕺 Edit with words' character recipes)
    modes = [m for g in groups for m in g["modes"]]
    assert len(modes) == len(set(modes))
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    for m in modes:
        assert f"pickI2iMode('{m}')" in html
    assert sorted(modes) == sorted(set(__import__("re").findall(r"pickI2iMode\('(\w+)'\)", html)))


def test_dropped_picture_suggestion():
    assert _js("D.suggest('make the jacket red')") == "edit"
    assert _js("D.suggest('Please remove the car')") == "edit"
    assert _js("D.suggest('a cosy cabin in the snowy woods at night')") == "guide"
    assert _js("D.suggest('')") == "prompt"
    assert _js("D.suggest('cat')") == "prompt"


def test_canvas_prep_command(tmp_path):
    import bee_backend
    import paths
    old = paths.HOME
    try:
        paths.HOME = tmp_path
        buf = io.BytesIO()
        _half(128).save(buf, "PNG")
        out = bee_backend.handle_quick("canvas_prep", {"data": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()})
    finally:
        paths.HOME = old
    assert abs(out["empty"] - 0.5) < 1e-3
    for k in ("path", "mask", "paste"):
        assert Path(out[k]).is_file()
    assert Image.open(out["paste"]).mode == "RGBA"


def test_expand_part_and_how_far_the_frame_reaches():
    part = canvas_fill.inner(_half(256))
    assert part == ((0, 0, 128, 256), {"left": 0, "top": 0, "right": 128, "bottom": 0})
    assert canvas_fill.inner(Image.new("RGBA", (64, 64), (0, 0, 0, 0))) is None  # all empty: a new picture
    assert canvas_fill.inner(Image.new("RGBA", (64, 64), (9, 9, 9, 255))) is None  # all picture: an edit


def test_each_fill_choice_does_the_right_job():
    assert _js("[C.route('klein', 0.5), C.route('h3', 0), C.route('fast', 1), C.route('sd', 0.5), C.route('sd', 1)]") == \
        ["expand", "edit", "new", "inpaint", "inpaint"]
    assert _js("C.ENGINES") == ["klein", "fast", "h3", "sd"]


def test_canvas_prep_says_where_expand_would_work(tmp_path):
    import bee_backend
    import paths
    old = paths.HOME
    try:
        paths.HOME = tmp_path
        corner = Image.new("RGBA", (128, 128), (0, 0, 0, 0))  # two filled parts with an empty corner between them
        corner.paste(Image.new("RGBA", (64, 64), (0, 90, 200, 255)), (0, 0))
        corner.paste(Image.new("RGBA", (128, 32), (0, 90, 200, 255)), (0, 96))
        outs = []
        for im in (_half(128), corner):
            buf = io.BytesIO()
            im.save(buf, "PNG")
            outs.append(bee_backend.handle_quick("canvas_prep", {"data": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}))
    finally:
        paths.HOME = old
    half, ragged = outs
    assert half["pads"] == {"left": 0, "top": 0, "right": 64, "bottom": 0} and not half["ragged"]
    assert Image.open(half["inner"]).size == (64, 128)
    assert ragged["ragged"]


def test_magnet_pulls_the_frame_onto_the_board_edges():
    # near the right edge, half off: pulled exactly half off; near the top edge: lined up with it
    assert _js("C.magnet(640, 480, 396, 12, 512)") == {"fx": 384, "fy": 0}
    assert _js("C.magnet(640, 480, 200, 104, 512)") == {"fx": 200, "fy": 104}  # far from anything: left where it is
    assert _js("C.magnet(640, 480, -250, -30, 512)") == {"fx": -256, "fy": -32}  # half off the left, near the top
    assert _js("C.magnet(0, 0, 13, 5, 512)") == {"fx": 13, "fy": 5}  # an empty canvas: nothing to snap to

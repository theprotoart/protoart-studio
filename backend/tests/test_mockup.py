"""🛹 Mockup: the product's outline, the design's placement and the printed look (backend/mockup.py)."""
import unittest
import numpy as np
from PIL import Image, ImageDraw

import mockup


def _deck(w=400, h=120, bg=(255, 255, 255), wood=(220, 190, 140)):
    """A rounded deck on a plain background with two dark bolt holes and a darker band (its shade)."""
    im = Image.new("RGBA", (w, h), bg + (255,))
    g = ImageDraw.Draw(im)
    g.rounded_rectangle([20, 15, w - 20, h - 15], radius=40, fill=wood + (255,))
    g.rectangle([20, 90, w - 20, 100], fill=tuple(int(c * 0.6) for c in wood) + (255,))
    for x in (80, 320):
        g.ellipse([x - 3, 55, x + 3, 61], fill=(40, 40, 40, 255))
    return np.asarray(im)


def _design(w=60, h=160, colour=(200, 30, 30)):
    return np.asarray(Image.new("RGBA", (w, h), colour + (255,)))


def test_outline_found_on_a_plain_background_with_its_holes():
    m, found = mockup.product_mask(_deck())
    assert found
    assert m[58, 80] > 0.5  # a bolt hole is inside the product (it prints dark, it isn't cut out)
    assert m[5, 5] < 0.5 and m[60, 200] > 0.5
    assert mockup.area_box(m) == (20, 15, 381, 106)


def test_cut_out_picture_gives_its_own_outline_and_busy_backgrounds_say_so():
    d = _deck().copy()
    d[..., 3] = 0
    d[30:90, 50:350, 3] = 255
    m, found = mockup.product_mask(d)
    assert found and m[60, 200] == 1 and m[10, 10] == 0
    noise = (np.random.default_rng(1).random((120, 400, 4)) * 255).astype(np.uint8)
    noise[..., 3] = 255
    m, found = mockup.product_mask(noise)
    assert not found and m.min() == 1  # (the whole picture: the page suggests Cut out or corner pins)


def test_design_turns_to_run_along_the_product():
    assert mockup.auto_turn((160, 60), (0, 0, 400, 120)) == 1  # a tall graphic on a deck lying flat
    assert mockup.auto_turn((60, 160), (0, 0, 400, 120)) == 0  # already wide
    assert mockup.auto_turn((100, 100), (0, 0, 400, 120)) == 0  # square: left as it is


def test_printed_with_the_products_light_and_shade():
    out, info = mockup.compose(_deck(), _design(), {"fit": "fill", "print": 1.0})
    assert info["found"] and info["turn"] == 1
    assert tuple(out[5, 5, :3]) == (255, 255, 255)  # outside: untouched
    lit, band, hole = out[40, 200, :3].astype(int), out[95, 200, :3].astype(int), out[58, 80, :3].astype(int)
    assert lit[0] > 150 and lit[1] < 60  # the design's red
    assert band[0] < lit[0] * 0.8  # darker where the product is darker
    assert hole.max() < 70  # a bolt hole shows through
    flat, _ = mockup.compose(_deck(), _design(), {"fit": "fill", "print": 0.0})
    assert tuple(flat[95, 200, :3]) == (200, 30, 30)  # Print 0: the design as it is


def test_fit_keeps_all_of_the_design_and_fill_covers():
    fit, _ = mockup.compose(_deck(), _design(), {"fit": "fit", "turn": 0, "print": 0})
    fill, _ = mockup.compose(_deck(), _design(), {"fit": "fill", "turn": 0, "print": 0})
    red = lambda a: (np.abs(a[..., :3].astype(int) - (200, 30, 30)).max(axis=2) < 3)
    assert red(fill)[40:80, 60:340].all()
    assert not red(fit)[60, 60] and red(fit)[60, 200]  # a tall design fitted: only the middle


def test_corner_pins_and_moving():
    pins = [[100, 30], [300, 30], [300, 90], [100, 90]]
    out, info = mockup.compose(_deck(), _design(), {"corners": pins, "print": 0})
    assert info["corners"] == pins
    assert tuple(out[60, 200, :3]) == (200, 30, 30) and tuple(out[60, 60, :3]) != (200, 30, 30)
    moved, _ = mockup.compose(_deck(), _design(w=40, h=40), {"fit": "fit", "turn": 0, "dx": 0.3, "print": 0})
    red = np.abs(moved[..., :3].astype(int) - (200, 30, 30)).max(axis=2) < 3
    xs = np.nonzero(red[60])[0]
    assert xs.mean() > 250  # moved right by 30% of the product's width


def test_preview_reports_full_size_coordinates(tmp_path):
    Image.fromarray(_deck(1800, 540)).save(tmp_path / "deck.png")
    Image.fromarray(_design()).save(tmp_path / "art.png")
    small, info = mockup.preview(str(tmp_path / "deck.png"), str(tmp_path / "art.png"), {"fit": "fill"}, side=900)
    assert small.shape[1] == 900 and info["scale"] == 0.5
    assert abs(info["box"][2] - 1781) <= 3  # in the full picture's pixels
    full, finfo = mockup.full(str(tmp_path / "deck.png"), str(tmp_path / "art.png"), {"fit": "fill"})
    assert full.shape[:2] == (540, 1800)


def test_preview_command(tmp_path):
    import bee_backend
    Image.fromarray(_deck()).save(tmp_path / "deck.png")
    Image.fromarray(_design()).save(tmp_path / "art.png")
    r = bee_backend.handle_quick("mockup_preview", {"product": str(tmp_path / "deck.png"), "design": str(tmp_path / "art.png"),
                                                    "place": {"fit": "fill"}})
    assert r["data"].startswith("data:image/png;base64,") and r["found"] and r["width"] == 400
    try:
        bee_backend.handle_quick("mockup_preview", {"product": str(tmp_path / "deck.png"), "design": ""})
        assert False
    except ValueError as e:
        assert "design" in str(e)


def test_blend_modes_and_opacity():
    deck, art = _deck(), _design()
    ml, _ = mockup.compose(deck, art, {"fit": "fill", "blend": "multiply", "print": 1.0})
    sl, _ = mockup.compose(deck, art, {"fit": "fill", "blend": "softlight"})
    nm, _ = mockup.compose(deck, art, {"fit": "fill", "blend": "normal"})
    half, _ = mockup.compose(deck, art, {"fit": "fill", "blend": "normal", "opacity": 0.5})
    wood = deck[40, 200, :3].astype(int)
    assert tuple(nm[40, 200, :3]) == (200, 30, 30)  # Normal: the design as it is, even on the dark band
    assert tuple(nm[95, 200, :3]) == (200, 30, 30)
    assert np.abs(half[40, 200, :3].astype(int) - (np.array([200, 30, 30]) + wood) / 2).max() <= 1  # 50%: halfway
    s = sl[40, 200, :3].astype(int)
    assert s[0] > s[1] and abs(s[1] - wood[1]) < abs(30 - wood[1])  # soft light: a red tint, the wood still there
    assert sl[95, 200, 0] < sl[40, 200, 0]  # the darker band stays darker
    assert ml[95, 200, 0] < ml[40, 200, 0]
    assert set(mockup.BLENDS) == {"multiply", "softlight", "overlay", "normal", "torn"}


def _stripes(w=200, h=100):
    """A design of thin vertical stripes (where they sit shows how far the wrap moved them)."""
    a = np.zeros((h, w, 4), np.uint8)
    a[..., 3] = 255
    a[:, ::20, :3] = 255
    return a


def _shirt(w=200, h=100):
    """A flat grey 'shirt' with a light fold down its right half (light = the map pushes the design)."""
    a = np.full((h, w, 4), 128, np.uint8)
    a[..., 3] = 255
    a[:, 120:180, :3] = 230
    return a


def test_wrap_off_changes_nothing_and_on_bends_the_design_along_the_fold():
    o = {"fit": "stretch", "print": 0.0, "blend": "normal"}
    flat, _ = mockup.compose(_shirt(), _stripes(), o)
    off, _ = mockup.compose(_shirt(), _stripes(), {**o, "wrap_x": 0, "wrap_y": 0})
    assert np.array_equal(flat, off)
    bent, _ = mockup.compose(_shirt(), _stripes(), {**o, "wrap_x": 2.0})

    def stripes(row):  # where the white stripes are along a row
        return np.nonzero(row[:, 0] > 127)[0]

    shift = lambda a, b: int(np.median(stripes(b)[:len(stripes(a))] - stripes(a)[:len(stripes(b))]))  # noqa: E731
    flat_l, bent_l = flat[50, 10:100], bent[50, 10:100]
    flat_f, bent_f = flat[50, 125:175], bent[50, 125:175]
    # the flat part moves a pixel or so at most (as a whole); over the light fold the stripes move several pixels
    assert abs(shift(flat_l, bent_l)) <= 2
    assert abs(shift(flat_f, bent_f)) >= 3


def test_wrap_by_depth_and_a_painted_print_area():
    o = {"fit": "stretch", "print": 0.0, "blend": "normal", "wrap_x": 1.0, "wrap_map": "depth"}
    depth = np.zeros((100, 200), np.float32)
    depth[:, 50:100] = 1.0  # a near bump on the left half instead
    by_depth, _ = mockup.compose(_shirt(), _stripes(), o, depth=depth)
    by_light, _ = mockup.compose(_shirt(), _stripes(), {**o, "wrap_map": "light"})
    assert not np.array_equal(by_depth, by_light)
    area = np.zeros((100, 200), np.float32)
    area[20:80, 40:160] = 1  # 🖌 painted: only there
    out, info = mockup.compose(_shirt(), _stripes(), {"fit": "stretch", "print": 0.0, "blend": "normal"}, area=area)
    assert info["found"] and info["box"] == [40, 20, 160, 80]
    assert tuple(out[5, 5, :3]) == (128, 128, 128)  # outside the painted area: the shirt as it was


def test_the_backend_passes_the_painted_area_and_a_depth_map():
    src = open("bee_backend.py").read()
    assert "mockup.preview(prod, des, o, int(a.get(\"side\") or mockup.MAX_PREVIEW), area)" in src
    assert "mockup.full(prod, des, o, area)" in src and 'if kind == "mockup_depth":' in src
    assert "def mockup_depth(self, args)" in open("engine.py").read()


class TestTornPaper(unittest.TestCase):
    """📜 Torn paper: a second picture through a ragged hole where it's painted, with a white paper edge and a shadow."""

    def _pics(self):
        import numpy as np
        outside = np.dstack([np.full((200, 300, 3), (40, 60, 120), np.uint8), np.full((200, 300), 255, np.uint8)])
        inside = np.dstack([np.full((100, 150, 3), (200, 30, 30), np.uint8), np.full((100, 150), 255, np.uint8)])
        area = np.zeros((200, 300), np.float32)
        area[70:130, 80:220] = 1
        return outside, inside, area

    def test_hole_edge_and_outside(self):
        import numpy as np
        outside, inside, area = self._pics()
        res, info = mockup.compose(outside, inside, {"blend": "torn", "edge": 0.5, "seed": 1}, area=area)
        rgb = res[..., :3].astype(int)
        self.assertEqual(info["box"], [0, 0, 300, 200])  # moved over the whole picture
        self.assertTrue(np.all(np.abs(rgb[100, 150] - [200, 30, 30]) < 40))  # the middle: the second picture
        self.assertTrue(np.all(np.abs(rgb[5, 5] - [40, 60, 120]) < 3))  # far away: untouched
        white = (rgb.min(axis=2) > 200).sum()
        self.assertGreater(white, 300)  # a strip of white paper round the hole
        self.assertLess(white, 200 * 300 * 0.25)

    def test_seed_changes_the_tear(self):
        import numpy as np
        outside, inside, area = self._pics()
        a, _ = mockup.compose(outside, inside, {"blend": "torn", "seed": 1}, area=area)
        b, _ = mockup.compose(outside, inside, {"blend": "torn", "seed": 2}, area=area)
        c, _ = mockup.compose(outside, inside, {"blend": "torn", "seed": 1}, area=area)
        self.assertTrue(np.array_equal(a, c))
        self.assertFalse(np.array_equal(a, b))

    def test_needs_painting(self):
        outside, inside, _ = self._pics()
        with self.assertRaises(mockup.MockupError):
            mockup.compose(outside, inside, {"blend": "torn"}, area=None)

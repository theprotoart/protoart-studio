"""🌈 Gradient map (postprocess/gradient_map.py): recolour by brightness, only where selected."""
import unittest

import numpy as np

from postprocess import gradient_map as gm


def _dress():
    a = np.full((60, 80, 3), 200, np.uint8)  # a light background
    a[20:50, 20:60] = np.linspace(5, 60, 40, dtype=np.uint8)[None, :, None]  # a black dress with folds (dark → less dark)
    m = np.zeros((60, 80), np.float32)
    m[20:50, 20:60] = 1
    return a, m


class TestGradientMap(unittest.TestCase):
    def test_only_the_selected_part(self):
        a, m = _dress()
        out = gm.apply(a, m, preset="red", lift=0.4)
        self.assertTrue(np.array_equal(out[5, 5], a[5, 5]))  # outside: untouched
        px = out[35, 50].astype(int)
        self.assertGreater(px[0], px[1] + 30)  # the dress is red now
        self.assertGreater(int(out[35, 58, 0]), int(out[35, 22, 0]))  # its light and shade kept (folds)

    def test_whole_picture_and_amount(self):
        a, _ = _dress()
        self.assertTrue(np.array_equal(gm.apply(a, None, colour="#1f3fa8", amount=0), a))
        out = gm.apply(a, None, preset="bw")
        self.assertLess(np.abs(out.astype(int) - a.astype(int)).max(), 30)  # black → white on a grey picture: about the same

    def test_one_colour_and_reverse(self):
        st = gm.stops_of(colour="#ff0000")
        self.assertEqual(len(st), 3)
        t = gm.lut(st)
        self.assertLess(t[0].sum(), t[-1].sum())
        r = gm.lut(st, reverse=True)
        self.assertTrue(np.allclose(t[0], r[-1]))

    def test_colour_only_keeps_the_light(self):
        a, m = _dress()
        out = gm.apply(a, m, colour="#00a000", blend="colour", lift=0)
        lum_in = a[35, 30].astype(float).mean()
        self.assertLess(abs(out[35, 30].astype(float).mean() - lum_in), 25)

    def test_blending_modes(self):
        b = np.float32([0.2, 0.5, 0.8]); c = np.float32([0.6, 0.6, 0.6])
        self.assertTrue(np.allclose(gm.blend_with(b, c, "multiply"), b * c))
        self.assertTrue(np.allclose(gm.blend_with(b, c, "screen"), 1 - (1 - b) * (1 - c)))
        self.assertTrue(np.allclose(gm.blend_with(b, np.float32([0.5] * 3), "soft_light"), b))  # 50% grey: no change
        a, m = _dress()
        light = gm.apply(a, m, colour="#ff0000", blend="screen", lift=0)
        dark = gm.apply(a, m, colour="#ff0000", blend="multiply", lift=0)
        self.assertGreaterEqual(int(light[35, 40].astype(int).sum()), int(a[35, 40].astype(int).sum()))  # screen lightens
        self.assertLessEqual(int(dark[35, 40].astype(int).sum()), int(a[35, 40].astype(int).sum()))  # multiply darkens
        self.assertEqual(gm.opts_of({"blend": "overlay"})["blend"], "overlay")
        self.assertEqual(gm.opts_of({"blend": "nonsense"})["blend"], "map")

    def test_opts(self):
        o = gm.opts_of({"preset": "gold", "lift": 5, "amount": -1})
        self.assertEqual((o["preset"], o["lift"], o["amount"]), ("gold", 1, 0))
        self.assertEqual(gm.opts_of({"colour": "#123456"})["colour"], "#123456")
        with self.assertRaises(ValueError):
            gm.opts_of({"colour": "red!"})


if __name__ == "__main__":
    unittest.main()

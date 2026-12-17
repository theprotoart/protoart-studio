"""🎚 Mockup's Blend If (Underlying layer) and 🎨 colour layer (a flat colour clipped to the print area, Multiply)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mockup  # noqa: E402


def _product():
    p = np.full((60, 80, 4), 255, np.uint8)
    p[10:50, 10:70, :3] = 200  # a light grey shirt…
    p[25:35, 20:60, :3] = 30   # …with a dark band (a shadow)
    return p


def test_blend_if_hides_over_dark():
    lum = np.array([[0, 40, 80, 120, 255]], np.float32)
    v = mockup.blend_if(lum, [40, 80, 255, 255])
    assert v[0, 0] == 0 and v[0, 1] == 0 and abs(v[0, 2] - 1) < 1e-6 and v[0, 4] == 1
    v = mockup.blend_if(lum, [0, 0, 120, 255])
    assert v[0, 0] == 1 and v[0, 4] == 0 and 0 < v[0, 3] <= 1


def test_colour_layer_multiply_clipped():
    prod = _product()
    area = np.zeros((60, 80), np.float32)
    area[10:50, 10:70] = 1
    res, _ = mockup.compose(prod, None, {"color": "#ff0000", "blend": "multiply", "print": 1.0}, area)
    assert res[45, 40, 0] > 150 and res[45, 40, 1] < 60  # the shirt is red now
    assert tuple(res[2, 2, :3]) == (255, 255, 255)  # outside the area: untouched
    assert res[30, 40, 0] < res[45, 40, 0]  # its shadow still darker (Multiply)
    res2, _ = mockup.compose(prod, None, {"color": "#ff0000", "blend": "multiply", "print": 1.0, "under": [60, 90, 255, 255]}, area)
    assert tuple(res2[30, 40, :3]) == tuple(prod[30, 40, :3])  # Blend If: not over the dark band
    try:
        mockup.compose(prod, None, {"blend": "multiply"}, area)
        assert False
    except mockup.MockupError:
        pass

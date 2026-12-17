"""🧩 Moodboard: every layout fills the board without overlaps, the colour strip takes the pictures' colours."""
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import moodboard as M  # noqa: E402


def _overlap(a, b):
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def test_layouts_fill_without_overlap():
    for n in range(1, 10):
        for name, boxes in (("grid", M.grid_boxes(n, 1000, 600, 10)), ("hero", M.hero_boxes(n, 1000, 600, 10)),
                            ("masonry", M.masonry_boxes([1.5, 0.7, 1.0, 1.3, 0.8, 1.0, 2.0, 0.6, 1.1][:n], 1000, 600, 10))):
            assert len(boxes) == n, name
            for i, a in enumerate(boxes):
                assert 0 <= a[0] < a[2] <= 1001 and 0 <= a[1] < a[3] <= 601, (name, n, a)
                for b in boxes[i + 1:]:
                    assert not _overlap(a, b), (name, n, a, b)
            covered = sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes)
            assert covered > 0.8 * 1000 * 600, (name, n, covered)


def test_compose_board():
    pics = [Image.new("RGB", (300, 200), c) for c in ((200, 40, 40), (40, 160, 60), (30, 60, 200), (230, 200, 40))]
    for layout in M.LAYOUTS:
        b = M.compose(pics, {"layout": layout, "ratio": "landscape", "size": 1024, "title": "Spring drop", "palette": True, "bg": "#101010"})
        assert b.size == (1024, 576)
    cols = M.palette(pics, k=4)
    assert len(cols) == 4 and any(c[0] > 150 and c[1] < 100 for c in cols)  # the red is among them
    s = M.compose(pics, {"ratio": "story", "size": 1000})
    assert s.size == (562, 1000)

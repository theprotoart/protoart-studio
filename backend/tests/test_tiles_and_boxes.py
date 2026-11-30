"""Cosmetics: the picked 🎭 Transform look shows a faint yellow zigzag (a border alone was hard to see on a busy
thumbnail), and the picture boxes (👗 Change outfit's boxes, More pictures) show the whole picture instead of cropping
a full-length character to its middle."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSS = (ROOT / "app" / "renderer" / "style.css").read_text() + (ROOT / "app" / "renderer" / "rack.css").read_text()


def _rule(selector):
    m = re.findall(r"(?:^|\n)" + re.escape(selector) + r" \{([^}]*)\}", CSS)
    assert m, selector
    return m[-1]


def test_picked_look_has_a_zigzag():
    r = _rule(".tf-tile.on::after")
    assert "svg" in r and "polyline" in r and "pointer-events: none" in r
    assert re.search(r"opacity[=:]\s*['\"]?0?\.[1-4]", r)  # faint


def test_boxes_show_the_whole_picture():
    for sel in (".pair-slot img", ".edit-ref img", ".edit-ref.h3-main img, .edit-ref.h3-empty-slot .h3-empty, .edit-ref.h3-main .h3-empty",
                ".edit-refs .edit-ref.h3-slot img, .edit-refs .edit-ref.h3-slot .h3-empty"):
        assert "object-fit: contain" in _rule(sel), sel

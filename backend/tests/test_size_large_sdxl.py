"""Create → Size, SDXL: the Max size dial's Large (1280) had no shape buttons (the list stopped at Medium)."""
import re
from pathlib import Path


def test_sdxl_has_large_shapes_in_the_same_columns():
    js = (Path(__file__).resolve().parents[2] / "app" / "renderer" / "app.js").read_text()
    block = js[js.index("        sdxl: [[\"Square 1:1\""):js.index("      };", js.index("        sdxl: [[\"Square 1:1\""))]
    shapes = [(l, int(w), int(h)) for l, w, h in re.findall(r'\["([^"]+)", (\d+), (\d+)\]', block)]
    ratio = lambda w, h: round(max(w, h) / min(w, h) * 20) / 20  # as sizeGrid groups them into columns
    medium = {ratio(w, h) for l, w, h in shapes if not l.startswith(("Large", "Small"))}
    large = [(l, w, h) for l, w, h in shapes if l.startswith("Large")]
    assert len(large) == 9 and ("Large square", 1280, 1280) in large
    for l, w, h in large:
        assert w % 16 == 0 and h % 16 == 0, l                       # FLUX shares these: multiples of 16
        assert abs((w * h) ** 0.5 - 1280) / 1280 < 0.06, l          # lands on the dial's Large (1280)
        assert w == h or ratio(w, h) in medium, l                   # lines up under the Medium buttons
    assert ("Cinema 21:9", 1536, 640) in shapes and ("Tall 9:21", 640, 1536) in shapes  # Civitai's SDXL list

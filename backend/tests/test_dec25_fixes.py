"""Dec 25 fixes: ✨ Ready-made looks (🧊 Glass) in view under the words, 🗑 Clear canvas in Paint, ↔ Before / after on
Image to image results, LoRAs for your own edit model (a Klein file you added), SAM 3.1 found where it was downloaded."""
import tempfile
from pathlib import Path

import person_swap

ROOT = Path(__file__).resolve().parents[2]
HTML = (ROOT / "app" / "renderer" / "index.html").read_text()
APP = (ROOT / "app" / "renderer" / "app.js").read_text()
PAINT = (ROOT / "app" / "renderer" / "paint_tool.js").read_text()


def test_looks_are_not_inside_a_closed_section():
    for k in range(2):
        start = [i for i in range(len(HTML)) if HTML.startswith("✨ Ready-made looks</label>", i)][k]
        before = HTML[:start]
        assert before.count("<details") == before.count("</details>")  # (not inside a <details>)
    assert HTML.count("txPreset('glass')") == 2


def test_paint_clear_canvas():
    assert "paintClear()" in PAINT and 'class="ghost small paint-clear" @click="paintClear()"' in HTML


def test_i2i_before_after():
    assert 'ref="i2iSlideCanvas"' in HTML and "i2iSlideDrag($event)" in HTML and "↔ Before / after" in HTML
    assert "async i2iSlideDraw(" in APP and "i2iSlide: true," in APP


def test_own_edit_model_takes_its_familys_loras():
    assert "🧩 your own edit model (a FLUX.2 Klein / Krea 2 / Qwen file you added)" in APP


def test_sam_is_found_where_it_was_downloaded():
    import paths
    keep = paths.HOME
    d = Path(tempfile.mkdtemp())
    snap = d / "snap"
    snap.mkdir()
    (snap / "model.safetensors").write_bytes(b"x")
    (snap / "config.json").write_text("{}")
    paths.HOME = d
    try:
        person_swap._remember(snap)
        assert person_swap.download(emit=lambda m: (_ for _ in ()).throw(AssertionError("no download message"))) == str(snap)
        assert person_swap.downloaded()
    finally:
        paths.HOME = keep

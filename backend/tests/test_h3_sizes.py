"""MiniMax-H3-Image at 16 MP (what it's trained on: 3552 × 4736 for a 3:4 portrait), MiniMax's edit speed-up (the
person at 2 MP and each outfit or product picture at 1 MP while drawing at 16 MP), and the LCM sampler choice."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[2]


def test_sixteen_megapixel_sizes():
    import h3_engine
    assert (3552, 4736) in h3_engine.SIZES and (4736, 3552) in h3_engine.SIZES
    assert h3_engine.MAX_SIDE >= 4736 and 3552 % 32 == 0 and 4736 % 32 == 0
    assert h3_engine.SAMPLERS == ("euler", "lcm")


def test_reference_megapixels(tmp_path):
    from PIL import Image
    import h3_engine
    from engine import Engine
    person, coat = tmp_path / "p.png", tmp_path / "c.png"
    Image.new("RGB", (3000, 4000)).save(person)
    Image.new("RGB", (1200, 1200)).save(coat)
    s = h3_engine.mp_side(person, 2.0)
    assert s % 32 == 0 and 1.7e6 < s * (s * 4 / 3) < 2.1e6  # ~2 MP, the shape kept
    c = h3_engine.mp_side(coat, 1.0)
    assert c % 32 == 0 and 0.85e6 < c * c <= 1.05e6
    assert h3_engine.mp_side(coat, 4.0) == 1200  # never enlarged
    big = Engine._h3_ref_sides([person, coat], 3552, 4736)
    assert big == [s, c]
    small = Engine._h3_ref_sides([person, coat], 1024, 1024, first=1024, extra=512)
    assert small == [1024, 512]  # smaller pictures: as before


def test_lcm_and_sixteen_mp_in_the_app():
    dit = (ROOT / "backend" / "vendor" / "h3_image_mlx" / "dit.py").read_text()
    assert 'os.environ.get("H3_LCM")' in dit and "clean = patches + sigma * velocity" in dit
    worker = (ROOT / "backend" / "h3_worker.py").read_text()
    assert 'os.environ["H3_LCM"] = "1.1,0.9"' in worker
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    assert '{ id: "xxl", label: "16 MP", side: xxl }' in app and 'h3: [1024, 1280, 1536, 1280, 2048, 4096]' in app and 'h3_sampler: this.form.h3_sampler' in app
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    assert "form.h3_sampler = 'lcm'" in html and "'2048', '4096']" in html



def test_big_sizes_drawn_small_then_enlarged():
    """⬆ 3552 × 4736 took over an hour on an 8 GB Mac: above ~6.5 MP it's drawn at about 2 MP in the same shape (4 MP
    with 🧠 Best quality) and enlarged with Real-ESRGAN; the size presets have 3:4 / 4:3 at 1, 2, 3 and 16 MP."""
    from engine import Engine
    w, h = Engine.h3_draw_size(3552, 4736, Engine.H3_DRAW_PX)
    assert w % 32 == 0 and h % 32 == 0 and abs(w / h - 0.75) < 0.01 and 1.9e6 < w * h <= 2.1e6
    w, h = Engine.h3_draw_size(4736, 3552, 2048 * 2048)
    assert abs(w / h - 4 / 3) < 0.01 and 3.8e6 < w * h <= 2048 * 2048
    assert 3552 * 4736 > Engine.H3_UPSCALE_ABOVE > 2048 * 2048  # 2048 (Best) is still drawn as it is
    src = (ROOT / "backend" / "engine.py").read_text()
    assert 'args.get("h3_upscale", True) is not False' in src and "self._h3_enlarge(image, (width, height))" in src
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    for label, ww, hh in (("3:4 portrait · 2 MP", 1248, 1664), ("3:4 portrait · 16 MP (its training shape)", 3552, 4736)):
        assert f'["{label}", {ww}, {hh}]' in app and ww * 4 == hh * 3
    assert "form.h3_upscale !== false" in (ROOT / "app" / "renderer" / "index.html").read_text()

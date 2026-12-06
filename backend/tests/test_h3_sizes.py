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
    assert 'os.environ.get("H3_LCM")' in dit and "clean = patches - sigma * velocity" in dit
    worker = (ROOT / "backend" / "h3_worker.py").read_text()
    assert 'os.environ["H3_LCM"] = "1.1,0.9"' in worker
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    assert '{ id: "xxl", label: "16 MP", side: 4096 }' in app and 'h3_sampler: this.form.h3_sampler' in app
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    assert "form.h3_sampler = 'lcm'" in html and "'2048', '4096']" in html


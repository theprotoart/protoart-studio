"""📐 Quick big picture: MOSS-Image drawn at half the size, 🌾 Steppe doubles its latents before its own decoder."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import memory  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_moss_sizes():
    assert memory.fits_px("moss", "generate", ram=8, history=[], defaults="moss") == 600_000
    assert 1024 * 1024 > 600_000 >= 768 * 768        # Medium (1024) is drawn at 512 and doubled; Small (768) as it is
    assert memory.fits_px("moss", "generate", ram=32, history=[], defaults="moss") == 16_800_000


def test_wired_in():
    w = (ROOT / "moss_worker.py").read_text()
    assert "self.pipe.decode = decode_bigger" in w and "            if st:\n                self.pipe.decode = decode" in w  # put back after each picture
    assert "def steppe_double(latents, st):" in w
    e = (ROOT / "engine.py").read_text()
    assert 'draw = self.fit_size(model_id, "moss", width, height, args)' in e and 'req["steppe"] = {"file": steppe_file' in e
    assert "def fit_size(self, model_id, kind, width, height, args):" in e
    b = (ROOT / "bee_backend.py").read_text()
    assert 'out["fit"] = {"width"' in b
    h = (ROOT.parent / "app" / "renderer" / "index.html").read_text()
    assert "📐 Quick big picture" in h
    a = (ROOT.parent / "app" / "renderer" / "app.js").read_text()
    assert 'if (cmd === "generate" && plainArgs.fit_draw === false) plainArgs.fit_memory = false;' in a

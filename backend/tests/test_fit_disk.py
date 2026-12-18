"""📐 memory.fit_size (Z-Image & co. drawn at what fits on a small Mac) and 💽 memory.disk_low."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import memory  # noqa: E402


def test_fit_size_small_mac():
    w, h = memory.fit_size(1536, 1536, 1_100_000, ram=8)
    assert w * h <= 1_100_000 and w % 16 == 0 and h % 16 == 0 and abs(w - h) <= 16


def test_fit_size_keeps_shape():
    w, h = memory.fit_size(1344, 2016, 1_100_000, ram=8)
    assert abs(w / h - 1344 / 2016) < 0.03


def test_fit_size_fits_or_big_mac():
    assert memory.fit_size(1024, 1024, 1_100_000, ram=8) is None
    assert memory.fit_size(1536, 1536, 1_100_000, ram=32) is None


def test_disk_low():
    assert memory.disk_low(free_gb=1.2, ram=8) == 1.2
    assert memory.disk_low(free_gb=40, ram=8) is None
    assert memory.disk_low(free_gb=1.2, ram=64) is None


def test_engine_uses_fit_for_other_fast_models():
    src = (Path(__file__).resolve().parents[1] / "engine.py").read_text()
    assert 'enlarge_how = "esrgan"' in src and "memory.fit_size(width, height, fit)" in src
    bb = (Path(__file__).resolve().parents[1] / "bee_backend.py").read_text()
    assert '"disk_low"' in bb and '"how": "esrgan"' in bb

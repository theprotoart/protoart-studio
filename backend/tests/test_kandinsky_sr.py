"""🎨 Kandinsky ImageSR 2.0 as an ⏩ Instant upscaler: ×1–2 runs at ×2 and ×3–4 at ×4 (then sized exactly), the tile
count is 1024 px tiles overlapping a quarter (the UI says the same), the runtime is pinned and installed without git,
and Enhance sends the upscaler and Creativity."""
from pathlib import Path

import kandinsky_sr as ks

ROOT = Path(__file__).resolve().parents[2]


def test_plan():
    assert ks.plan(512, 512, 2) == (2, 1)
    assert ks.plan(512, 512, 1) == (2, 1)
    assert ks.plan(1024, 1024, 4) == (4, 25)
    assert ks.plan(768, 768, 3)[0] == 4
    assert ks.plan(1024, 768, 2) == (2, 6)


def test_pinned_without_git():
    assert len(ks.RUNTIME_SHA) == 40 and ks.SPEC.endswith(ks.RUNTIME_SHA + ".zip") and ks.SPEC.startswith("https://github.com/")
    assert ks.REPO == "vanch007/Kandinsky-ImageSR-2.0-mlx-4bit"


def test_ui():
    js = (ROOT / "app/renderer/app.js").read_text()
    html = (ROOT / "app/renderer/index.html").read_text()
    assert 'id: "kandinsky"' in js and "creativity: 4" in js and "post.enh.upscaler === 'kandinsky'" in html
    eng = (ROOT / "backend/engine.py").read_text()
    assert 'get("upscaler") == "kandinsky"' in eng and "def kandinsky_upscale" in eng

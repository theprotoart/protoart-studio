"""✨ Z-Image Turbo 8-bit beside the 4-bit copy, and the MiniMax-H3 layout label kept to MiniMax-H3 pictures."""
from pathlib import Path

import engine
import pc_models

APP = (Path(__file__).resolve().parents[2] / "app" / "renderer" / "app.js").read_text()


def test_the_8bit_copy():
    q8, q4 = engine.MODELS["zimage_turbo_mlx_q8"], engine.MODELS["zimage_turbo_mlx_q4"]
    assert q8["family"] == q4["family"] == "zimage" and q8["mlx_base"] == q4["mlx_base"] == "z-image-turbo"
    assert q8["mlx_repo"] == "mflux-community/z-image-turbo-mflux-q8" and len(q8["mlx_revision"]) == 40
    assert q8["sharper_of"] == "zimage_turbo_mlx_q4" and q8["min_ram_gb"] == 16 and q8["defaults"] == q4["defaults"]
    assert pc_models.DUPLICATES["zimage_turbo_mlx_q8"] == "zimage_turbo_mlx_q4"
    assert "x.sharper_of === m.id" in APP and "✨ Use the 8-bit copy" in APP


def test_h3_layout_only_on_h3_pictures():
    assert "h3_preset" not in engine.look_info({"model": "zimage_turbo_mlx_q4", "h3_preset": "Gongbi painting"})
    assert engine.look_info({"model": "h3_image", "h3_preset": "Gongbi painting"})["h3_preset"] == "Gongbi painting"


def test_try_anyway_can_be_pressed():
    html = (Path(__file__).resolve().parents[2] / "app" / "renderer" / "index.html").read_text()
    assert "@click=\"m.enough_ram ? useModel(m) : tryAnyway(m)\"" in html and ':disabled="m.enough_ram && ramBlocked(m)"' in html
    assert "    tryAnyway(m) {" in APP and "this.opts.force_load = true" in APP

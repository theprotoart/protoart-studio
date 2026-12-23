"""🧱🧱 MiniMax-H3 at full BF16 on Macs with more memory: the picture model's and the video model's original weights."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import h3_engine as he  # noqa: E402
import h3_video_engine as hve  # noqa: E402

R = Path(__file__).resolve().parents[2]


def test_bf16_files_are_the_original_weights():
    dit, text = he.BF16_FILES
    assert dit["path"].endswith("minimax_h3_image_pruned_bf16.safetensors") and dit["bytes"] > 40e9
    assert text["path"].endswith("qwen3vl_32b_minimax_h3_bf16.safetensors") and text["bytes"] > 50e9
    for e in he.BF16_FILES:  # pinned to a revision, never "main"
        assert "/main/" not in e["huggingface"] and len(e["sha256"]) == 64
    assert he.BF16_MIN_RAM == 64 and 80 < he.BF16_GB < 90
    assert hve.BF16["path"].endswith("fl2va_pruned_bf16.safetensors") and len(hve.BF16["revision"]) == 40
    assert len(hve.BF16["sha256"]) == 64


def test_paths_pick_bf16_only_when_whole(tmp_path):
    old_home, old_hub = he.paths.HOME, he.paths.hub_cache
    he.paths.HOME = tmp_path
    he.paths.hub_cache = lambda: tmp_path / "hub"
    try:
        said = []
        p = he._paths("bf16", lambda ev: said.append(ev))
        assert p["dit"] == he.files()["dit"] and said  # not here: the 4-bit copy, and it says so
        for e in he.BF16_FILES:
            f = he.downloads() / e["path"]
            f.parent.mkdir(parents=True, exist_ok=True)
            with open(f, "wb") as fh:
                fh.truncate(e["bytes"])  # (sparse: the right size, no real bytes)
        assert he.bf16_downloaded()
        p = he._paths("bf16")
        assert p["dit"].name.endswith("_bf16.safetensors") and p["text"].name.endswith("_bf16.safetensors")
        assert p["precision"] == "bf16"
        assert he.status()["bf16"]["ready"] and he.status()["bf16"]["download_gb"] == 0
    finally:
        he.paths.HOME, he.paths.hub_cache = old_home, old_hub


def test_worker_passes_bf16_to_the_engine():
    src = (R / "backend" / "h3_worker.py").read_text()
    assert 'precision="bf16" if req.get("precision") == "bf16"' in src
    assert '"precision": pp.pop("precision", "")' in (R / "backend" / "h3_engine.py").read_text()


def test_video_precision_gating():
    assert hve.precision_for("bf16", 128) == "bf16"
    assert hve.precision_for("bf16", 48) == "8bit"  # not enough memory: the next one down
    assert hve.precision_for("8bit", 16) == "4bit"
    assert hve.precision_for("nonsense", 192) == "4bit"


def test_ui_offers_them_on_big_macs():
    html = (R / "app" / "renderer" / "index.html").read_text()
    assert 'v-model="opts.h3_bf16"' in html and "(sys.ram_gb || 0) >= 64" in html
    assert "vid.h3prec = 'bf16'" in html
    assert "h3_precision: v.h3prec" in (R / "app" / "renderer" / "video.js").read_text()
    assert json.loads((R / "backend" / "vendor" / "h3_image_mlx" / "weights-bf16.json").read_text())["files"]

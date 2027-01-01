"""🎬 MiniMax-H3 video LoRAs in the video model's own loras folder (h3-video/loras) are listed for Video, as type
MiniMax-H3; the app's own turbo LoRA there isn't (Mac, Jan 2027, 1.6.60: H3_DR34ML4Y_beta1 wasn't found). Video's LoRA
picker has ↻ Refresh."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_video_lora_folder_scanned():
    import loras
    import paths
    tmp = Path(tempfile.mkdtemp())
    (tmp / "h3-video" / "loras").mkdir(parents=True)
    old = os.environ.get("HF_HUB_CACHE")
    os.environ["HF_HUB_CACHE"] = str(tmp)
    try:
        assert tmp / "h3-video" / "loras" in loras._h3_video_lora_dirs()
    finally:
        if old is None:
            os.environ.pop("HF_HUB_CACHE", None)
        else:
            os.environ["HF_HUB_CACHE"] = old
    src = (Path(__file__).resolve().parents[1] / "loras.py").read_text()
    assert 'dict(l, family="h3", source="folder", video=True)' in src
    assert loras._internal({"name": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16", "file": "x"})


def test_refresh_button():
    root = Path(__file__).resolve().parents[2] / "app" / "renderer"
    assert "vidLoraRefresh" in (root / "index.html").read_text()
    assert "async vidLoraRefresh()" in (root / "video.js").read_text()


if __name__ == "__main__":
    test_video_lora_folder_scanned(); test_refresh_button(); print("ok")

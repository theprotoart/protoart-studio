"""✨ The picked Enhance writer (Gemma 4 and the rest) in every tab: a ✍️ menu in Image to image, Chain's steps and
Video; Video's ✨ enhance now writes a clip description (MiniMax-H3 video brief); "Enhance every time I press Generate"
uses the picked writer too (Jan 2027)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))


def test_video_brief():
    from postprocess import prompt_enhance as pe
    assert pe.style_for("video") == "video"
    assert "sound" in pe.SYSTEM["video"] and "camera" in pe.SYSTEM["video"]
    assert pe.EXAMPLES["video"]
    out = pe.clean("A woman turns to the camera and smiles.", "woman smiling, stone_ski", "video")
    assert out.endswith("stone_ski")


def test_generate_uses_picked_writer():
    src = (ROOT / "backend" / "engine.py").read_text()
    assert '"writer": args.get("enhance_writer") or "auto"' in src
    assert '"contrast_tags", "video")' in src
    js = (ROOT / "app" / "renderer" / "app.js").read_text()
    assert 'plainArgs.enhance_writer = loadJSON("protoart.enhanceWriter", "auto")' in js


def test_writer_menus_in_tabs():
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    for cls in ("i2i-writer", "fn-writer", "vid-writer"):
        assert f'class="enh-writer {cls}"' in html, cls
    assert 'class="enh-writer i2i-writer"' in html and html.count('class="enh-writer i2i-writer"') == 3
    assert "async vidEnhance()" in (ROOT / "app" / "renderer" / "video.js").read_text()


if __name__ == "__main__":
    test_video_brief(); test_generate_uses_picked_writer(); test_writer_menus_in_tabs(); print("ok")

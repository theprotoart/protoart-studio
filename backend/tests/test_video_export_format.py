"""🎬 Save video as… in the Video export format (H.264, HEVC, ProRes 422 / 4444), made by macOS's own exporter."""
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "app"


def test_formats_and_wiring():
    main = (APP / "main.js").read_text()
    for k, preset in (("h264", "PresetHighestQuality"), ("hevc", "PresetHEVCHighestQuality"),
                      ("prores422", "PresetAppleProRes422LPCM"), ("prores4444", "PresetAppleProRes4444LPCM")):
        assert f"{k}: {{" in main and preset in main
    assert 'handle("video:saveAs"' in main and "/usr/bin/avconvert" in main and '"-l", "JavaScript"' in main
    assert "saveVideoAs" in (APP / "preload.js").read_text()
    html = (APP / "renderer" / "index.html").read_text()
    assert 'value="prores4444"' in html and "saveVideoAs(r)" in html and "saveVideoAs(detail)" in html


def test_prores_needs_16gb():
    js = (APP / "renderer" / "app.js").read_text()
    assert "videoProResOk() { return !(this.sys && this.sys.ram_gb > 0 && this.sys.ram_gb < 15.5); }" in js

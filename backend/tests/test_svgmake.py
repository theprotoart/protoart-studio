"""✒️ Redraw with AI (Unlimited-SVG): the picture letterboxed on white to 2048, the answer cut to the <svg> part,
closed off when it reached the length limit, nothing that runs or loads from elsewhere kept, and the view cropped
back to the picture (the white bars left out). The UI has the Trace / Redraw with AI switch and the set-up button."""
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

import svgmake

ROOT = Path(__file__).resolve().parents[2]


def test_prepare_letterbox_and_transparency():
    im = Image.new("RGBA", (400, 200), (255, 0, 0, 0))  # fully see-through red -> white
    sq, box = svgmake.prepare(im)
    assert sq.size == (2048, 2048) and sq.mode == "RGB"
    assert box == (0, 512, 2048, 1024)
    assert sq.getpixel((1024, 1024)) == (255, 255, 255)
    assert sq.getpixel((10, 10)) == (255, 255, 255)
    sq2, box2 = svgmake.prepare(Image.new("RGB", (300, 300), (0, 0, 255)))
    assert box2 == (0, 0, 2048, 2048) and sq2.getpixel((5, 5)) == (0, 0, 255)


def test_clean_keeps_only_the_svg_and_nothing_that_runs():
    raw = ('SVG: <svg viewBox="0 0 2048 2048"><script>alert(1)</script><rect onclick="x()" width="5" height="5" '
           'fill="#ff0000"/><image href="https://example.com/a.png"/><use href="#a"/>'
           '<foreignObject><div>hi</div></foreignObject></svg> trailing')
    svg, cut = svgmake.clean(raw)
    assert not cut
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert "script" not in svg and "onclick" not in svg and "foreignObject" not in svg
    assert "example.com" not in svg and 'href="#a"' in svg
    assert 'xmlns="http://www.w3.org/2000/svg"' in svg
    ET.fromstring(svg)  # still well-formed


def test_clean_closes_an_answer_cut_short():
    raw = '<svg viewBox="0 0 10 10"><g fill="#000"><path d="M0 0L5 5Z"/><g><rect width="2" height="2"/><path d="M1 '
    svg, cut = svgmake.clean(raw)
    assert cut
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    assert svg.count("<g") == svg.count("</g>")
    assert svgmake.count_shapes(svg) == 2 and svgmake.count_colours(svg) == 1


def test_no_svg_is_a_clear_error():
    try:
        svgmake.clean("I can't draw that")
    except svgmake.SvgError as e:
        assert "SVG" in str(e)
    else:
        raise AssertionError("expected SvgError")


def test_crop_back_to_the_picture():
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024" width="1024" height="1024"><rect/></svg>'
    out = svgmake.crop_to(svg, (0, 512, 2048, 1024))
    head = re.match(r"<svg[^>]*>", out).group(0)
    assert 'viewBox="0 256 1024 512"' in head and 'width="2048"' in head and 'height="1024"' in head
    assert head.count("viewBox") == 1 and out.endswith("<rect/></svg>")
    assert svgmake.crop_to(svg, (0, 0, 2048, 2048)) == svg
    no_vb = svgmake.crop_to('<svg xmlns="http://www.w3.org/2000/svg"><rect/></svg>', (512, 0, 1024, 2048))
    assert 'viewBox="512 0 1024 2048"' in no_vb


def test_settings_and_status_shape():
    import tempfile
    assert svgmake.SPEC == "mlx-vlm==0.8.3" and svgmake.REPO == "baidu/Unlimited-SVG"
    assert svgmake.TEMPERATURE["drawing"] == 0.0 and 0.5 <= svgmake.TEMPERATURE["photo"] <= 0.8
    real = svgmake.folder
    with tempfile.TemporaryDirectory() as tmp:
        svgmake.folder = lambda: Path(tmp) / "none"
        try:
            st = svgmake.status()
        finally:
            svgmake.folder = real
    assert st["ready"] is False and st["keep_gb"] < st["full_gb"]


def test_ui_has_the_switch_and_setup():
    html = (ROOT / "app/renderer/index.html").read_text()
    js = (ROOT / "app/renderer/app.js").read_text()
    assert "setVecMethod('ai')" in html and "setupSvg" in html and "post.vec.kind = 'photo'" in html
    assert '"svg_setup"' in js and 'method: v.method === "ai" ? "ai" : "trace"' in js
    assert "AI redraw" in js  # How to + What's new


def test_conversion_on_the_processor():
    """The one-time 8-bit conversion hit a GPU Timeout on the 8 GB Mac while saving: it runs on the processor."""
    assert "mx.set_default_device(mx.cpu)" in svgmake._CONVERT

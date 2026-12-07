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


def test_reader_files_kept_and_repaired():
    """The Mac test's 8-bit copy had no tokenizer or processor files (mlx-vlm's conversion left them out), so it
    couldn't load: they're copied beside the weights, and a copy without them gets only those fetched."""
    import tempfile
    assert "copy_small(src, out)" in svgmake._CONVERT and "allow_patterns=SMALL" in svgmake._REPAIR
    real = svgmake.folder
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "config.json").write_text("{}")
        (d / "model.safetensors").write_bytes(b"")
        svgmake.folder = lambda: d
        try:
            assert svgmake.weights_made() and not svgmake._has_reader_files(d)
            (d / "tokenizer_config.json").write_text("{}")
            assert svgmake._has_reader_files(d)
        finally:
            svgmake.folder = real
    ns = {}
    exec("import os, shutil\n" + svgmake._SMALL_COPY, ns)
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        for n in ("tokenizer.json", "processor_config.json", "config.json", "model-00001.safetensors", "README.md"):
            (Path(a) / n).write_text("x")
        (Path(b) / "config.json").write_text("ours")
        ns["copy_small"](a, b)
        got = sorted(p.name for p in Path(b).iterdir())
        assert got == ["config.json", "processor_config.json", "tokenizer.json"] and (Path(b) / "config.json").read_text() == "ours"


def test_processor_built_by_hand_when_mlx_vlm_cannot():
    """On the Mac, mlx-vlm's load() failed with transformers' "Unrecognized processing class" although every file was
    there (its own processor route hid the real error): the worker then builds UnlimitedSVGProcessor from the folder."""
    d = svgmake._DRAW
    assert "UnlimitedSVGProcessor(tokenizer=tok, **pc)" in d and "load_model(p)" in d and "StoppingCriteria(" in d
    compile(d, "draw", "exec")


def test_tidy_and_own_size():
    """Baidu's auto_map made mlx-vlm's first load fail and the model load twice: it's removed; and the SVG is shown
    at the picture's own size (not the 2048 square's)."""
    import json as _json
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "config.json").write_text(_json.dumps({"model_type": "deepseek_vl_v2", "auto_map": {"AutoConfig": "x.Y"}}))
        (d / "tokenizer_config.json").write_text(_json.dumps({"tokenizer_class": "TokenizersBackend"}))
        (d / "modeling_unlimitedsvg.py").write_text("import torch")
        (d / "protoart_source.json").write_text("{}")
        svgmake.tidy(d)
        assert "auto_map" not in _json.loads((d / "config.json").read_text()) and not (d / "modeling_unlimitedsvg.py").exists()
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024"><rect/></svg>'
    out = svgmake.crop_to(svg, (0, 341, 2048, 1365), size=(1200, 800))
    assert 'width="1200"' in out and 'height="800"' in out
    assert "*.py" not in svgmake.SMALL


def test_nothing_pinned_on_small_macs():
    """The 8 GB Mac restarted during the photo test: mlx-vlm pins ("wires") the model while writing. On small Macs
    the worker turns that off, keeps the cache small and caps memory."""
    d = svgmake._DRAW
    assert "mx.set_wired_limit = lambda" in d and "mx.set_memory_limit(" in d and "mx.set_cache_limit(1 << 30)" in d
    src = (Path(__file__).resolve().parents[1] / "svgmake.py").read_text()
    assert '"small_mac": bool(0 < ram < 12)' in src


def test_repeated_attributes_made_valid():
    """The photo test's SVG had fill="…" twice in one path: not valid XML, so browsers refuse the whole picture."""
    import xml.etree.ElementTree as ET
    raw = '<svg viewBox="0 0 10 10"><path fill="#f9e9da" d="M1 1L5 5" fill="none" stroke="#81543d"/><rect width="2"/></svg>'
    svg, _ = svgmake.clean(raw)
    root = ET.fromstring(svg)
    path = root[0]
    assert path.get("fill") == "none" and path.get("stroke") == "#81543d" and path.get("d") == "M1 1L5 5"
    assert svg.count("fill=") == 1

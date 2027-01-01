"""◐ Paint's preview (Mac video: the picture jumped between two sizes as a slider moved; "use my scroll wheel to zoom
in"; "click outside of that window to close"): shown at one size whatever its resolution, scroll-wheel zoom at the
pointer with drag to move and double-click to fit, and a click outside the window closes it."""
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "app" / "renderer"


def test_preview_keeps_one_size_and_zooms():
    tool = (R / "paint_tool.js").read_text()
    html = (R / "index.html").read_text()
    assert "p.disp = { w: Math.round(out.width * fit), h: Math.round(out.height * fit) }" in tool
    assert ':style="paintView()"' in html and '@wheel.prevent="paintWheel($event)"' in html and '@dblclick="paintZoomReset()"' in html
    assert "Math.min(8, z0 * Math.exp(-e.deltaY * 0.0015))" in tool


def test_click_outside_closes():
    html = (R / "index.html").read_text()
    assert '@pointerdown.self="paintOutside = true"' in html and "paintOutside && !paint.saving && paintClose()" in html


def test_pencil_illustration_look():
    """✏️ Pencil illustration (Jan 2027, after three reference drawings): bold outlines, grey inner lines, soft shading."""
    import os
    root = os.path.join(os.path.dirname(__file__), "..", "..", "app", "renderer")
    eng = open(os.path.join(root, "paint_engine.js")).read()
    tool = open(os.path.join(root, "paint_tool.js")).read()
    assert '{ id: "illus", icon: "✏️", label: "Pencil illustration", kind: "illus"' in eng
    assert 'if (look.kind === "illus")' in eng and "const dodgeLines" in eng
    assert 'illus: ["Shading", "Light", "Dark"]' in tool and 'illus: ["Inner lines", "Few", "Many"]' in tool


def test_prompt_reader_clear():
    """Tools → Prompt reader: ✕ Clear empties the written prompt (Jan 2027)."""
    import os
    html = open(os.path.join(os.path.dirname(__file__), "..", "..", "app", "renderer", "index.html")).read()
    assert "tool.promptText = ''; tool.promptCopied = false" in html


def test_lora_rows_keep_width():
    """The ☰ handle (it replaced ▲▼) keeps its room with one LoRA (hidden), so a second LoRA doesn't narrow the row (Jan 2027)."""
    import os
    root = os.path.join(os.path.dirname(__file__), "..", "..", "app", "renderer")
    html = open(os.path.join(root, "index.html")).read()
    assert html.count('<span class="lora-grip" :class="{ghosted:') == 4 and "lora-mvs" not in html
    assert ".lora-grip.ghosted { visibility: hidden; }" in open(os.path.join(root, "style.css")).read()

"""↶ Undo / redo in the prompt boxes: renderer/text_undo.js, wired to ⌘Z and Edit → Undo / Redo (also after the app
changes a prompt: Styles, Enhance, presets)."""
import subprocess
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "app"


def test_wired():
    html = (R / "renderer" / "index.html").read_text()
    js = (R / "renderer" / "app.js").read_text()
    main = (R / "main.js").read_text()
    assert '<script src="text_undo.js"></script>' in html
    assert "window.TextUndo.install()" in js and "editUndo(what)" in js and 'if (what === "undo" || what === "redo") return this.editUndo(what);' in js
    assert 'accelerator: "CmdOrCtrl+Z", click: () => send("menu:action", "undo")' in main
    assert 'accelerator: "Shift+CmdOrCtrl+Z", click: () => send("menu:action", "redo")' in main
    assert '{ role: "undo"' not in main  # (the browser's own undo forgot the history after the app changed a prompt)


def test_caret():
    out = subprocess.run(["node", "-e", "const T=require(process.argv[1]); console.log(T.caretFor('a red fox','a blue fox'), "
                          "T.caretFor('abc','abcdef'), T.caretFor('Photo of a fox, gold','a fox'))", str(R / "renderer" / "text_undo.js")],
                         capture_output=True, text=True, timeout=30)
    assert out.stdout.split() == ["6", "6", "5"], out.stdout + out.stderr


def test_one_cmd_z_is_one_undo_in_the_picture_tools():
    """⌘Z in Adjust, Puppet warp or Compose undid twice: the tool's own key handler, then Edit → Undo (the menu's
    shortcut fires too). The key handlers mark it, and Edit → Undo leaves it; a menu click alone still undoes."""
    from pathlib import Path
    r = Path(__file__).resolve().parents[2] / "app" / "renderer"
    app = (r / "app.js").read_text()
    assert app.count("window.__undoKeyAt = Date.now()") == 2 and "(window.__undoKeyAt || 0) < 150" in app
    assert "window.__undoKeyAt = Date.now()" in (r / "compose_tool.js").read_text()
    assert "this.cpsMaskUndo();  // (Compose" in app or "return this.cpsMaskUndo();  // (Compose" in app

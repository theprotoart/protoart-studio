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

"""📄 Paper lettering: five cut-and-folded paper looks drawn from your words (no AI), wired into Tools and saved to the
Library through adjust_save."""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JS = (ROOT / "app" / "renderer" / "paper_text.js").read_text()


def test_looks():
    out = subprocess.run(["node", "-e", JS + "\nconsole.log(JSON.stringify(globalThis.PaperTextLogic.STYLES.map((s) => [s.id, s.mode, s.hinge])))"],
                         capture_output=True, text=True, check=True)
    looks = json.loads(out.stdout)
    assert [l[0] for l in looks] == ["peel", "foldup", "swing", "ribbon", "pressed"]
    assert {l[1] for l in looks} == {"out", "in", "swing", "ribbon"}


def test_wired_up():
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    assert 'id: "paper_text", icon: "📄"' in app and "paper_text: () => this.ptextOpen()" in app and "window.PaperTextMixin]" in app
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    assert '<script src="paper_text.js"></script>' in html and 'ref="ptextCanvas"' in html and "(!tool.source && !q.free)" in html
    be = (ROOT / "backend" / "bee_backend.py").read_text()
    assert 'paper = a.get("editor") == "Paper lettering"' in be and '{"paper_text": adjust}' in be
    # (one colour layer for every flap: "source-in" fills one at a time wiped out the flaps outside each fill)
    assert "fx.drawImage(C, 0, 0);" in JS and "tx.drawImage(C2, 0, 0);" in JS

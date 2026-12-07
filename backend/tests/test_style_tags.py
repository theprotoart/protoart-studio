"""🎨 Styles on SD 1.5 / SDXL: every one of the styles (149, then 184) has a short tag form and a negative (SD reads 77 tokens, so
the long sentence styles pushed your own words out); the style goes after your words; look-alike styles get clearer
names without changing the saved name."""
import json
import shutil
import subprocess
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "app" / "renderer"


def _load():
    js = ("global.window = {};\n" + f"require({json.dumps(str(R / 'zimage_styles.js'))});" + f"require({json.dumps(str(R / 'style_tags.js'))});" +
          "\nconsole.log(JSON.stringify({s: window.Z_STYLES.map((x) => x.cat + '/' + x.name), t: window.STYLE_TAGS, l: window.STYLE_LABELS}));")
    p = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, p.stderr[-500:]
    return json.loads(p.stdout)


def test_every_style_has_a_short_form():
    if not shutil.which("node"):
        return
    d = _load()
    assert len(d["s"]) >= 149
    missing = [k for k in d["s"] if k not in d["t"]]
    assert not missing, missing
    assert not [k for k in d["t"] if k not in d["s"]]  # (no tags for a style that isn't there)
    for k, (tags, neg) in d["t"].items():
        assert 3 <= len(tags.split(",")) and len(tags.split()) <= 22, k  # a few tags: well inside 77 tokens with your words
        assert neg and len(neg.split()) <= 30, k
    assert all(k in d["s"] for k in d["l"])


def test_applied_after_your_words_on_sd():
    app = (R / "app.js").read_text()
    i = app.index("    applyZStyle(name, cat) {")
    body = app[i:app.index("\n    },", i)]
    assert 'f.prompt = f.prompt.trim() + post' in body and "f.negative_prompt = (f.negative_prompt || \"\").trim() + neg" in body
    assert "SD_FAMILIES.includes(this.family)" in app
    html = (R / "index.html").read_text()
    assert '<script src="style_tags.js"></script>' in html and "applyZStyle(S.name, S.cat)" in html
    assert "one of 123" not in html

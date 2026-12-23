"""📚 Style library: built from the SDXL Prompt Styler packs (MIT), tidied: no artists, no brand names, no adult entries."""
import json
import re
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "app" / "renderer"


def _lib():
    t = (R / "style_library.js").read_text()
    assert "MIT" in t and "twri" in t
    m = re.search(r"window\.LIB_STYLES = (\[.*?\]);\n", t, re.S)
    c = re.search(r"window\.LIB_STYLE_CATS = (\[.*?\]);", t, re.S)
    return json.loads(m.group(1)), json.loads(c.group(1))


def test_library_contents():
    L, cats = _lib()
    assert 2000 < len(L) < 3000 and 30 <= len(cats) <= 60
    assert sum(n for _, n in cats) == len(L)
    assert len({(S["cat"], S["name"]) for S in L}) == len(L)
    bad = re.compile(r"ghibli|disney|pixar|zelda|\bmario\b|pok[eé]mon|minecraft|vogue|hogwarts|\bcanon\b|nikon|hasselblad|klimt|"
                     r"\bdal[ií]\b|hentai|erotic|\bnude\b|naked|nsfw|\(\w+:\d", re.I)
    hits = [S["name"] for S in L if bad.search(S["name"] + " " + S["pre"] + " " + S["post"] + " " + S["neg"])]
    assert not hits, hits[:10]
    assert all(set(S) == {"name", "cat", "pre", "post", "neg"} for S in L)


def test_library_wired_in():
    html = (R / "index.html").read_text()
    js = (R / "app.js").read_text()
    assert html.index('src="zimage_styles.js"') < html.index('src="style_library.js"') < html.index('src="app.js"')
    assert "'Library'" in html and "zstyle.lcat" in html and "twri" in html
    assert "libStyles()" in js and "if (S.lib) {" in js and '"lib-"' in js
    assert "SD_FAMILIES.includes(this.family) || Number(f.cfg) > 1.5" in js

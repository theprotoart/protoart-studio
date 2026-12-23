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
    assert 3500 < len(L) < 4500 and 45 <= len(cats) <= 65
    assert sum(c[1] for c in cats) == len(L) and sum(c[2] for c in cats) == sum(1 for S in L if not S.get("nsfw"))
    assert len({(S["cat"], S["name"]) for S in L}) == len(L)
    bad = re.compile(r"ghibli|disney|pixar|zelda|\bmario\b|pok[eé]mon|minecraft|vogue|hogwarts|\bcanon\b|nikon|hasselblad|klimt|"
                     r"\bdal[ií]\b|hentai|erotic|\bnude\b|naked|nsfw|\(\w+:\d", re.I)
    sexual = re.compile(r"hentai|erotic|\bnude\b|naked|nsfw|boudoir|naturist|lingerie|\bsex\b|torture\b|tortured (?!souls)", re.I)
    text = lambda S: S["name"] + " " + S["pre"] + " " + S["post"]
    hits = [S["name"] for S in L if bad.search(sexual.sub("", text(S)) if S.get("nsfw") else text(S)) or (not S.get("nsfw") and sexual.search(text(S)))]
    assert not hits, hits[:10]
    youth = re.compile(r"school|teen|\byoung|loli|child|girlish|petite", re.I)
    assert not [S["name"] for S in L if S.get("nsfw") and youth.search(text(S))]
    assert all({"name", "cat", "pre", "post", "neg"} <= set(S) <= {"name", "cat", "pre", "post", "neg", "aka", "nsfw"} for S in L)
    nsfw = {S["name"] for S in L if S.get("nsfw")}
    assert {"Boudoir Photography", "Torture Chamber", "Intimate naturist photography"} <= nsfw and 10 < len(nsfw) < 40
    assert any(S["cat"] == "Underground cities" for S in L)
    looks = [S for S in L if "looks" in S["cat"] and S["cat"].split(":")[0] in ("Painters' looks", "Illustration & comics looks", "Photographers' looks", "Sculpture, design & architecture looks", "Digital & concept art looks")]
    assert len(looks) > 1200
    artists = (Path(__file__).resolve().parents[2] / "packaging" / "tools" / "artist_looks.txt").read_text().splitlines()
    names = {ln.split("|")[0].strip() for ln in artists if "|" in ln}
    shown = " ".join(S["name"] + " " + S["post"] for S in looks)
    assert not [n for n in ("Alphonse Mucha", "Vincent Van Gogh", "Greg Rutkowski", "Rembrandt", "Turner", "Caravaggio") if n.split()[-1] in shown]
    assert "Alphonse Mucha" in names
    assert any(S["name"] == "Haunted site of past violence" and not S.get("nsfw") for S in L)


def test_library_wired_in():
    html = (R / "index.html").read_text()
    js = (R / "app.js").read_text()
    assert html.index('src="zimage_styles.js"') < html.index('src="style_library.js"') < html.index('src="app.js"')
    assert "'Library'" in html and "zstyle.lcat" in html and "twri" in html
    assert "libStyles()" in js and "if (S.lib) {" in js and '"lib-"' in js
    assert "SD_FAMILIES.includes(this.family) || Number(f.cfg) > 1.5" in js
    assert "this.hideNsfw || this.opts.sfw_mode ? L.filter((S) => !S.nsfw) : L" in js and "libMatch(S, q)" in js

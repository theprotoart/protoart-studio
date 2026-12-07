"""🎨 Styles grid (phase 2): picture cards with No Style first, ★ Popular / All / ♥ Favourites / categories and
search; 🐶 Make previews makes the same corgi for each style, kept as small WebP files on this Mac."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
R = Path(__file__).resolve().parents[2] / "app" / "renderer"


def test_preview_files(tmp_path):
    from PIL import Image
    import paths
    import style_previews
    old = paths.HOME
    paths.HOME = tmp_path
    try:
        src = tmp_path / "big.png"
        Image.new("RGB", (1024, 768), (200, 120, 40)).save(src)
        out = style_previews.save(str(src), "photo-noir-photo")
        with Image.open(out) as im:
            assert im.size == (256, 256) and im.format == "WEBP"
        assert style_previews.listing() == {"photo-noir-photo": out}
        for bad in ("", "//", "a" * 200):
            try:
                style_previews.save(str(src), bad)
                raise AssertionError(bad)
            except ValueError:
                pass
        assert style_previews.save(str(src), "../../etc").endswith("/style-previews/etc.webp")  # (made safe)
    finally:
        paths.HOME = old


def test_grid_in_the_app():
    app = (R / "app.js").read_text()
    html = (R / "index.html").read_text()
    for name in ("Popular", "All", "Favourites"):
        assert f"'{name}'" in html
    assert 'class="zcard none"' in html and "styleFav(S)" in html and "makeStylePreviews(true)" in html
    assert "const STYLE_POPULAR = [" in app and 'saveJSON("protoart.styleFavs"' in app
    assert '"a corgi sitting on a grassy hill, facing the viewer"' in app and "seed: 7" in app
    pop = app[app.index("const STYLE_POPULAR = ["):app.index("];", app.index("const STYLE_POPULAR = ["))]
    import re
    names = re.findall(r'"([^"]+/[^"]+)"', pop)
    styles = (R / "zimage_styles.js").read_text()
    for n in names:
        assert f'"name": "{n.split("/", 1)[1]}"' in styles, n
    bee = (Path(__file__).resolve().parents[1] / "bee_backend.py").read_text()
    assert 'if cmd == "style_previews":' in bee and '"style_preview_save"' in bee


def test_one_styles_panel_and_shipped_previews():
    """🎨 One place for styles (the grid in Create → 🎨 Styles): the second copy (the Style presets card of name buttons)
    is gone. Previews that come with the app (assets/styles, listed in style_thumbs.js) show when this Mac has made
    none; 🐶 Make previews is a button at the top, only while pictures are missing."""
    from pathlib import Path
    R = Path(__file__).resolve().parents[2] / "app" / "renderer"
    html, app = (R / "index.html").read_text(), (R / "app.js").read_text()
    assert "zstyle-card" not in html and "Show style presets" not in html
    assert '<script src="style_thumbs.js"></script>' in html and "window.STYLE_THUMBS" in (R / "style_thumbs.js").read_text()
    assert '"assets/styles/" + id + ".webp"' in app
    assert html.count("makeStylePreviews(true)") == 1 and 'zstyleList().some((S) => !stylePic(S))' in html

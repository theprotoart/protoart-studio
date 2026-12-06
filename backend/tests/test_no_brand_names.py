"""Presets and hints use plain descriptions, not brand names (no trademark worries)."""
import re
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "app" / "renderer"
BRANDS = r"Kodak|\bPortra\b|Ektar|Kodachrome|Fujifilm|Velvia|Superia|Instax|Polaroid|CineStill|Ilford|Tri-X|T-Max|Holga|Lomo|Contax|Instamatic|Ghibli|Pixar|Instagram"


def test_film_looks_and_styles():
    app = (R / "app.js").read_text()
    films = app[app.index("const FILM_LOOKS"):app.index("];", app.index("const FILM_LOOKS"))]
    assert not re.search(BRANDS, films)
    assert not re.search(BRANDS, (R / "zimage_styles.js").read_text())


def test_no_like_photoshop_in_hints():
    html = re.sub(r"<!--.*?-->", "", (R / "index.html").read_text(), flags=re.S)
    assert not re.search(r"[Ll]ike Photoshop|ComfyUI's (KSampler|Color Match|Ultimate)", html)


def test_one_name_for_how_much_to_change():
    html = (R / "index.html").read_text()
    assert "Change strength" not in html and "Denoise (change strength)" not in html
    assert html.count("How much to change") >= 4


def test_style_tags_have_no_brand_names():
    assert not re.search(BRANDS, (R / "style_tags.js").read_text())

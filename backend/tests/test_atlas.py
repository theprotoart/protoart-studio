"""🧭 Atlas: every look points at real menu items, prompts read well in both forms, "any" becomes a wildcard,
and the lists carry no brand, character or artist names."""
import json
import re
import subprocess
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "app" / "renderer"
JS = (R / "atlas_data.js").read_text() + "\n" + (R / "atlas.js").read_text()


def _node(expr):
    out = subprocess.run(["node", "-e", JS + f"\nconst L = globalThis.AtlasLogic, D = globalThis.ATLAS_DATA;"
                          "const blank = () => Object.fromEntries(D.FIELDS.map((f) => [f.id, '']));"
                          f"console.log(JSON.stringify({expr}));"], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_every_look_uses_real_items():
    bad = _node("Object.values(L.LOOKS).flatMap((l) => [!L.item('subject', l.subject) && l.n + ' subject']"
                ".concat(Object.entries(l.set).filter(([k, v]) => !L.item(k, v)).map(([k, v]) => l.n + ' ' + k + '=' + v))).filter(Boolean)")
    assert bad == []
    assert _node("Object.keys(L.LOOKS).length") >= 50


def test_sentences_and_tags():
    v = "Object.assign(blank(), {subject: 'Young woman', age: 'Twenties', hair: 'Bob cut', hair_colour: 'Auburn', " \
        "accessory: 'Cat in arms', pose: 'Walking', place: 'Rainy neon street', medium: 'Film photo', mood: 'Energetic'})"
    s = _node(f"L.sentences({v})")
    assert s.startswith("A grainy film photo of a young woman in her twenties, with auburn hair in a sleek bob and a cat in her arms.")
    assert "She is walking." in s and "An energetic mood." in s
    t = _node(f"L.tags({v})")
    assert t.startswith("film photography, film grain, 1girl") and "auburn hair" in t and "1woman" not in t


def test_people_menus_ignored_for_animals_and_any_is_a_wildcard():
    s = _node("L.sentences(Object.assign(blank(), {subject: '?Animals', outfit: 'Hoodie', place: 'Forest'}))")
    assert "hoodie" not in s and s.startswith("{A cat|A dog|")
    t = _node("L.tags(Object.assign(blank(), {subject: 'Cat', place: '??'}))")
    assert re.search(r"\{city street\|", t)


def test_surprise_keeps_your_picks():
    out = _node("Array.from({length: 20}, () => L.surprise(Object.assign(blank(), {subject: 'Chef', medium: 'Oil painting'}), {subject: true, medium: true}))")
    assert all(o["subject"] == "Chef" and o["medium"] == "Oil painting" for o in out)


BRANDS = r"Kodak|Portra|Fuji|Polaroid|Instax|Lego|LEGO|Playmobil|Ghibli|Pixar|Disney|Marvel|DC Comics|Pok[eé]mon|Nintendo|" \
         r"Barbie|Star Wars|Hogwarts|Iron Man|Batman|Superman|Mario|Hokusai|Van Gogh|Monet|Picasso|Rembrandt|Mucha|" \
         r"Wallace|Gromit|Coraline|Apple|iPhone|Nike|Adidas|Chanel|Gucci|Vogue|LinkedIn|Instagram|Tarantino|Wes Anderson"


def test_no_brand_character_or_artist_names():
    assert not re.search(r"\b(" + BRANDS + r")\b", (R / "atlas_data.js").read_text())

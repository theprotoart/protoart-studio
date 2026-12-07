"""✍️ FIBO 2.0: the quick caption (the small writer fills in a form, the JSON is built here), FIBO-vlm's detailed one
(a fast-engine command), the ready-made 4-bit copies on 8 GB Macs, and 🙂 🖐 faces and hands fixed afterwards."""
import json
from pathlib import Path

import fibo_caption as fc

ROOT = Path(__file__).resolve().parents[2]

FORM = """SUMMARY: A documentary photo of an intimate jazz club: a guitarist plays on a small stage while a couple in the front row watches him.
SUBJECT: a male guitarist in a dark shirt with a hollow-body guitar | center left, on the stage | playing mid-song, eyes half closed
SUBJECT: a man and a woman sitting close together | right foreground, front row | watching the guitarist, faces lit by the stage
SETTING: a dark wood jazz club with candles on small tables
LIGHT: warm amber stage light with haze | from above the stage
MOOD: intimate and warm; amber; gold; deep brown
CAMERA: eye level | 35mm | shallow depth of field
STYLE: photograph
TEXT: none"""


def test_form_to_caption():
    cap = fc.build(fc.parse(FORM), "jazz club, guitarist, a couple watching")
    assert cap["short_description"].startswith("A documentary photo") and len(cap["objects"]) == 2
    assert cap["objects"][1]["location"] == "right foreground, front row" and "watching" in cap["objects"][1]["action"]
    assert cap["lighting"] == {"conditions": "warm amber stage light with haze", "direction": "from above the stage"}
    assert cap["aesthetics"]["mood_atmosphere"] == "intimate and warm" and "gold" in cap["aesthetics"]["color_scheme"]
    assert cap["photographic_characteristics"]["lens_focal_length"] == "35mm" and cap["style_medium"] == "photograph"
    assert "text_render" not in cap and cap["context"].startswith("jazz club")
    t = fc.build(fc.parse('SUMMARY: a shop sign\nTEXT: "FRESH BREAD"'), "a bakery sign")
    assert t["text_render"] == [{"text": "FRESH BREAD"}]


def test_quick_falls_back_and_knows_a_caption():
    text, ok = fc.quick("an owl at dawn", lambda m, n: "I can't do forms, sorry.")
    assert not ok and json.loads(text) == {"short_description": "an owl at dawn"}
    text, ok = fc.quick("jazz", lambda m, n: FORM)
    assert ok and json.loads(text)["objects"]
    assert fc.is_caption('{"short_description": "x"}') and not fc.is_caption("an owl") and not fc.is_caption("{broken")


def test_wired_in():
    eng = (ROOT / "backend" / "engine.py").read_text()
    i = eng.index('"fibo2_turbo_mlx_q4": {')
    spec = eng[i:eng.index("},", i)]
    assert "mflux-community/fibo-2-0-edit-turbo-mflux-q4" in spec and '"min_ram_gb": 8' in spec and "mlx_quantize" not in spec
    assert "def fibo_caption(self, args):" in eng
    worker = (ROOT / "backend" / "mlx_worker.py").read_text()
    assert 'elif cmd == "fibo_caption":' in worker and "FiboVLM(quantize=4)" in worker
    bb = (ROOT / "backend" / "bee_backend.py").read_text()
    assert '"fibo_caption", "find_hands"' in bb and "return eng.fibo_caption(a)" in bb
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    assert "async fiboFix(res)" in app and 'target: "hands"' in app and 'this.form.fibo_fix !== false' in app
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    assert 'fiboCaption(false)' in html and 'fiboCaption(true)' in html


def test_seedvr2_upscaler():
    """🌱 SeedVR2 3B (4-bit) is a ⏩ Instant upscaler choice, run in the fast engine with the transformer let go before
    decoding and 256-pixel decoder tiles (it ran out of graphics memory on 8 GB otherwise)."""
    worker = (ROOT / "backend" / "mlx_worker.py").read_text()
    assert 'elif cmd == "seedvr2":' in worker and "AbstractFramework/seedvr2-3b-4bit" in worker
    assert "m.transformer = None" in worker and "vae_decode_tile_size=256" in worker
    eng = (ROOT / "backend" / "engine.py").read_text()
    assert 'get("upscaler") == "seedvr2"' in eng and "def seedvr2_upscale(self, image, factor=2.0):" in eng
    assert '{ id: "seedvr2", group: "all"' in (ROOT / "app" / "renderer" / "app.js").read_text()

"""✨ Enhance for Z-Image: natural language in Z-Image's 6-part order (Subject, Scene, Composition, Lighting, Style,
Constraints), subject (and any words to render) first, about 50–60 words (its attention fades after ~75 tokens), no
negative phrasing (Turbo has no CFG: every constraint is said positively), no (word:1.3) weights, and specific
lighting plus sensory detail for photos."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from postprocess import prompt_enhance as pe  # noqa: E402


def test_its_own_style_and_rules():
    assert pe.style_for("zimage") == "zimage"
    s = pe.SYSTEM["zimage"]
    for must in ("Subject, Scene, Composition, Lighting, Style, Constraints", "50 to 60 words", "positively",
                 "(word:1.3)", "skin texture", "film grain", "Chinese"):
        assert must in s, must
    ex_in, ex_out = pe.EXAMPLES["zimage"]
    assert 40 <= len(ex_out.split()) <= 62 and "(" not in ex_out
    assert all(40 <= len(b.split()) <= 62 for _, b in pe.MORE_EXAMPLES["zimage"])


def test_tidy_keeps_it_short_positive_and_unweighted():
    long = ("A (red fox:1.3) with a thick winter coat stands in fresh snow. A quiet pine forest at dawn stretches behind it. "
            "Low-angle close-up, shallow depth of field. Soft golden side light rims the fur. Wildlife photograph, "
            "fine fur texture, film grain. No people, no text, no blur. Avoid oversaturated colours. "
            "Extra trailing detail about distant mountains and clouds and birds that will be ignored anyway by the model.")
    t = pe.clean(long, "a fox in snow", "zimage")
    assert "(" not in t and ":1.3" not in t and t.startswith("A red fox")
    assert "No people" not in t and "Avoid" not in t
    assert len(t.split()) <= 62


def test_quoted_words_kept():
    t = pe.clean('A neon sign on a brick wall at night. Wet street, blue light.', 'a sign that says "OPEN 24H"', "zimage")
    assert '"OPEN 24H"' in t


def test_the_engine_uses_it():
    e = (Path(__file__).resolve().parents[1] / "engine.py").read_text()
    assert 'style in ("natural", "zimage")' in e and '"zimage", "h3", "lettering", "tags", "contrast", "contrast_tags", "video")' in e

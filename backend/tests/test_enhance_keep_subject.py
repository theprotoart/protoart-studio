"""Enhance keeps a detailed prompt's subject: MOSS-Image's lettering brief only when words are asked for, and LoRA
trigger words (stone_ski) put back if the rewrite drops them (Dec 31 2026)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from postprocess import prompt_enhance as pe


def test_wants_text():
    assert not pe.wants_text("a close-up photograph of a woman's face in red lace, stone_ski")
    assert pe.wants_text('a bakery sign that says "FRESH BREAD"')
    assert pe.wants_text("a concert poster for a jazz night")


def test_trigger_kept():
    out = pe.clean("A woman in red lace, dramatic light, blue eyes.", "close-up of a woman, red lace, stone_ski", "natural")
    assert out.endswith("stone_ski"), out
    out2 = pe.clean("A woman, stone_ski style, red lace light.", "a woman, stone_ski", "natural")
    assert out2.count("stone_ski") == 1, out2


def test_engine_uses_natural_for_moss_portrait():
    src = open(os.path.join(os.path.dirname(__file__), "..", "engine.py")).read()
    assert 'style == "lettering" and not pe.wants_text(prompt)' in src
    assert "len(prompt.split()) > 60" in src


if __name__ == "__main__":
    test_wants_text(); test_trigger_kept(); test_engine_uses_natural_for_moss_portrait(); print("ok")

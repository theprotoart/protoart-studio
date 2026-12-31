"""A LoRA renamed after it was picked (Mac: "LoRA 'humid-p-moss-image-base-epoch-10' wasn't made for this model": the
file is now humid-p-further-moss-image-base-epoch-10): the file it became is used when that's clear, and a LoRA
that's really gone says so (not "wasn't made for this model")."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_renamed_lora_found():
    import engine
    av = {"humid-p-further-moss-image-base-epoch-10": {"family": "moss"}, "humid-p-zit-epoch-10": {"family": "zimage"},
          "other-moss": {"family": "moss"}}
    assert engine.renamed_lora("humid-p-moss-image-base-epoch-10", av, "moss") == "humid-p-further-moss-image-base-epoch-10"
    assert engine.renamed_lora("nothing-like-it", av, "moss") is None
    two = {"a-b-x": {"family": "moss"}, "a-b-y": {"family": "moss"}}
    assert engine.renamed_lora("a-b", two, "moss") is None  # (two equally likely: not guessed)


def test_gone_lora_message():
    src = (Path(__file__).resolve().parents[1] / "engine.py").read_text()
    assert 'raise UserError(missing_lora_text(str(r.get("name")), list(available)))' in src

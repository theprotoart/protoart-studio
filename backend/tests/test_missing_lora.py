"""A LoRA renamed after it was picked: say so and name the renamed file, not "can't be used with Z-Image"."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine import missing_lora_text  # noqa: E402


def test_renamed_lora_named():
    t = missing_lora_text("amanda-zit-zimage-turbo-epoch-10",
                          ["amanda-c-zimage-turbo-epoch-10", "amanda-zit-further-zimage-turbo-epoch-10", "dennette_zimage-turbo-epoch-10"])
    assert "isn't in your LoRA folders" in t and "'amanda-zit-further-zimage-turbo-epoch-10'" in t


def test_nothing_close():
    t = missing_lora_text("castle-style", ["dennette_zimage-turbo-epoch-10"])
    assert "Did you mean" not in t and "+ LoRA" in t

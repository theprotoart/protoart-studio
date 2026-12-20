"""Every recipe LoRA the app offers from Hugging Face can actually be downloaded (is on the backend's list)."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bee_backend as bb  # noqa: E402


def test_every_recipe_hf_lora_is_allowed():
    js = (Path(__file__).resolve().parents[2] / "app" / "renderer" / "app.js").read_text()
    found = set(re.findall(r'hf:\s*\{\s*repo:\s*"([^"]+)",\s*file:\s*"([^"]+)"', js))
    assert found, "no recipe LoRAs found"
    missing = sorted(found - set(bb.RECIPE_HF_LORAS))
    assert not missing, missing

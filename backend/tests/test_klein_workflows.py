"""The ComfyUI FLUX.2 Klein workflows (Comfy-Org/workflow_templates, MIT) as the app does them: two-picture recipes
(🏷 Logo on a product, 🛋 Person into a room) and real guidance for your own Klein *Base* file in Edit with words."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = (ROOT / "app/renderer/app.js").read_text()
ENGINE = (ROOT / "backend/engine.py").read_text()


def test_recipes_listed_without_lora():
    block = APP[APP.index("const EDIT_RECIPES = ["):APP.index("\n];", APP.index("const EDIT_RECIPES = ["))]
    for rid in ("logo_on_product", "person_into_room"):
        i = block.index(f'id: "{rid}"')
        assert "files: null" in block[i:i + 300]


def test_base_klein_edit_uses_its_guidance():
    assert 'edit_cfg = float((spec.get("defaults") or {}).get("cfg") or 1.0) if spec.get("klein_file")' in ENGINE
    assert '"cfg": edit_cfg' in ENGINE

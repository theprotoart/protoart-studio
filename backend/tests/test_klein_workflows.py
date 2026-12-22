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


def test_klein_base_download_entry():
    import sys
    sys.path.insert(0, str(ROOT / "backend"))
    import engine
    sp = engine.MODELS["flux2_klein_base4b_mlx_q4"]
    assert sp["min_ram_gb"] >= 16 and sp["license"] == "Apache-2.0" and sp["defaults"]["cfg"] > 1
    assert sp["klein_base_hf"][0] == "Comfy-Org/flux2-klein"
    got = engine.all_models()["flux2_klein_base4b_mlx_q4"]
    if not got.get("klein_file"):  # (not downloaded here): not offered as ready
        assert engine.Engine.spec_cached(engine.Engine.__new__(engine.Engine), got) is False


def test_klein_base9b_entry():
    import sys
    sys.path.insert(0, str(ROOT / "backend"))
    import engine
    sp = engine.MODELS["flux2_klein_base9b_mlx_q4"]
    assert sp["min_ram_gb"] >= 24 and sp["gated"] and sp["klein_size"] == "9b" and sp["mlx_base"] == "flux2-klein-9b"

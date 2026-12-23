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
    assert 'if spec.get("family") == "flux2" and not h3 and not krea else 1.0)' in ENGINE
    assert '"cfg": edit_cfg' in ENGINE


FULL = {"flux2_klein_base4b_mlx_q4": "flux2-klein-base-4b", "flux2_klein_base9b_mlx_q4": "flux2-klein-base-9b",
        "zimage_base_mlx_q4": "z-image", "ernie_base_mlx_q4": "ernie-image", "flux3_klein_base_mlx_q4": "flux3-image-klein-base",
        "flux_dev_mlx_q4": "dev", "krea2_raw_mlx_q4": "krea-2-raw"}


def test_full_models_listed_for_bigger_macs():
    import sys
    sys.path.insert(0, str(ROOT / "backend"))
    import engine
    import mlx_worker
    fams = {"flux2": "flux2", "zimage": "zimage", "ernie": "ernie", "flux3": "flux3", "flux": "flux", "krea2": "krea2"}
    for mid, base in FULL.items():
        sp = engine.MODELS[mid]
        assert sp["mlx_base"] == base and sp["mlx_repo"].startswith("mflux-community/")
        assert sp["min_ram_gb"] >= 16 and sp["defaults"]["cfg"] > 1 and sp["defaults"]["steps"] >= 25
        assert sp["full_of"] in engine.MODELS and engine.MODELS[sp["full_of"]]["family"] == sp["family"]
        assert mlx_worker._family(base) == fams[sp["family"]]
    assert engine.MODELS["flux2_klein_base9b_mlx_q4"]["min_ram_gb"] >= 32
    assert engine.MODELS["krea2_raw_mlx_q4"]["min_ram_gb"] >= 48
    rows = {r["id"]: r for r in engine.list_models()} if hasattr(engine, "list_models") else None
    if rows:
        assert rows["zimage_base_mlx_q4"]["full_of"] == "zimage_turbo_mlx_q4"


def test_h3_full_and_moss_full():
    import sys
    sys.path.insert(0, str(ROOT / "backend"))
    import engine
    import h3_engine
    assert engine.MODELS["moss_mlx"]["full_of"] == "moss_turbo_mlx"
    f = h3_engine.files()
    assert h3_engine._paths(False)["dit"] == f["dit"]
    seen = []
    p = h3_engine._paths(True, seen.append)
    assert p["dit"] == (f["dit_int8"] if h3_engine.downloaded() else f["dit"])
    assert 'full = bool(getattr(self, "h3_full", False)) and ram >= 32' in ENGINE and 'full = "bf16"' in ENGINE

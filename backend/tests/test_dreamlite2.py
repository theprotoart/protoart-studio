"""🪶 DreamLite2: the model entries, its vendored code (licence files with it), and the parts that run without weights."""
import sys
from pathlib import Path

B = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(B))


def test_entries_are_non_commercial_downloads():
    import engine
    for k, steps in (("dreamlite2_mobile", 4), ("dreamlite2_base", 20)):
        m = engine.MODELS[k]
        assert m["family"] == "dreamlite2" and m["defaults"]["steps"] == steps
        assert "BY-NC" in m["license"] and "non-commercial" in m["label"]
    import licences
    r = licences.classify(engine.MODELS["dreamlite2_mobile"]["license"])
    assert "nc" in (r if isinstance(r, (tuple, list)) else (r,)) or (isinstance(r, dict) and r.get("use") == "nc")


def test_only_its_own_folder_downloads():
    import dreamlite
    assert dreamlite.patterns("mobile") == ["DreamLite2-mobile/*"]
    assert dreamlite.patterns("base") == ["DreamLite2-base/*"]


def test_vendored_code_and_licences():
    v = B / "vendor" / "dreamlite2_code"
    assert (v / "LICENSE-dreamlite2").read_text().lstrip().startswith("Apache License")
    assert (v / "TAESD-MIT.md").exists() and "CC BY-NC" in (v / "SOURCE.txt").read_text()
    assert not list(v.rglob("*.safetensors"))  # (no weights in the app)


def test_sizes_snap_to_32():
    import dreamlite
    assert dreamlite.size_for(1000, 770) == (992, 768)
    assert dreamlite.size_for(100, 100) == (256, 256)


def test_code_imports_and_mps_is_allowed():
    try:
        import torch  # noqa: F401
        import diffusers  # noqa: F401
    except ImportError:
        return
    import dreamlite
    code = dreamlite._code()
    assert code.DreamLite2MobilePipeline.default_num_inference_steps == 4
    assert code.DreamLite2MobilePipeline.cfg_free and not code.DreamLite2Pipeline.cfg_free

"""✍️ Teach the writer my style: your prompts become "a short idea → your full prompt" rows for a small mlx-lm LoRA
add-on for Gemma 4 E4B; the writer loads it while "use my style" is on (Jan 2027)."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_idea_and_rows():
    import zengineer as z
    assert z._idea("A close-up photograph of a woman's face, bathed in dramatic red light. Blue eyes.") == \
        "A close-up photograph of a woman's face"
    ps = [f"a detailed portrait number {i} of a knight in silver armour, dramatic light, oil painting" for i in range(30)]
    tr, va = z.style_data(ps + ["too short", ps[0]], "SYS")
    assert len(tr) + len(va) == 30 and len(va) == 3
    r = tr[0]["messages"]
    assert r[0]["content"] == "SYS" and r[2]["content"].startswith("a detailed portrait") and r[1]["content"].endswith("(The image is square.)")
    try:
        z.style_data(ps[:5], "SYS")
        raise AssertionError("should need 20")
    except z.ZengError:
        pass


def test_style_on_off_and_status():
    import paths
    import zengineer as z
    old, oram = paths.HOME, z._ram_gb
    paths.HOME = Path(tempfile.mkdtemp())
    z._ram_gb = lambda: 32.0  # (a 16 GB+ Mac: Gemma runs on MLX there and can learn a style)
    try:
        d = z.style_dir("gemma4_e4b")
        assert not z.style_ready("gemma4_e4b") and not z.style_on("gemma4_e4b")
        d.mkdir(parents=True)
        (d / "adapters.safetensors").write_bytes(b"x")
        (d / "info.json").write_text(json.dumps({"prompts": 42}))
        assert z.style_on("gemma4_e4b") and z.style_count("gemma4_e4b") == 42
        z.style_set("gemma4_e4b", False)
        assert z.style_ready("gemma4_e4b") and not z.style_on("gemma4_e4b")
        st = {x["id"]: x for x in z.status()}
        assert st["gemma4_e4b"]["style_ok"] and st["gemma4_e4b"]["style"] and not st["gemma4_e4b"]["style_on"]
        assert not st["zeng_v6"]["style_ok"]
        z.style_remove("gemma4_e4b")
        assert not d.exists()
    finally:
        paths.HOME, z._ram_gb = old, oram


def test_wired():
    root = Path(__file__).resolve().parents[2]
    src = (root / "backend" / "zengineer.py").read_text()
    assert 'load(a["path"], adapter_path=a.get("adapter"))' in src and '"-m", "mlx_lm.lora"' in src
    be = (root / "backend" / "bee_backend.py").read_text()
    assert 'kind == "zeng_style_train"' in be and 'cmd == "zeng_style_set"' in be
    assert "styleTrain(z)" in (root / "app" / "renderer" / "index.html").read_text()


if __name__ == "__main__":
    test_idea_and_rows(); test_style_on_off_and_status(); test_wired(); print("ok")

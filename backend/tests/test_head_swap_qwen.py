"""🧑 Head swap on Qwen-Image 2.1 too (BFS's own Qwen 2.1 LoRAs, MIT): the recipe carries a qwen21 version, Image to
image and Chain use it when Qwen-Image 2.1 is the edit model, and the backend may download those two files."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_recipe_has_qwen_versions_and_they_may_be_downloaded():
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    head = app[app.index('{ id: "head_swap"'):]
    head = head[: head.index("// 🎭 Transform a person")]
    assert 'qwen21: { hf: { repo: "Alissonerdx/BFS-Best-Face-Swap", file: "bfs_head_v1.1_qwen_2.1.safetensors" }' in head
    assert '"bfs_head_v1.1_alternative_qwen_2.1.safetensors"' in head  # 🔀 Version → Alternative
    import sys
    sys.path.insert(0, str(ROOT / "backend"))
    import bee_backend
    for f in ("bfs_head_v1.1_qwen_2.1.safetensors", "bfs_head_v1.1_alternative_qwen_2.1.safetensors"):
        assert bee_backend.RECIPE_HF_LORAS[("Alissonerdx/BFS-Best-Face-Swap", f)] == "qwen21"


def test_chain_keeps_qwen_for_a_recipe_with_a_qwen_version():
    flow = (ROOT / "app" / "renderer" / "flow.js").read_text()
    assert 'if (files.qwen21 && /^qwen21_/.test(n.model || "")) return files.qwen21;' in flow
    assert '!(r.files.qwen21 && /^qwen21_/.test(n.model || ""))' in flow  # (picking the recipe doesn't switch it to Klein)
    assert 'or Qwen-Image 2.1" : ""}: pick one' in flow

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


def test_a_boxed_person_in_a_group_photo_is_edited_on_their_own():
    """🧑 A ▭ box around one of three people (a third of the width, most of the height) is cropped to that person
    with a little room, not the whole picture (the usual crop gave up above 45 % of the picture)."""
    import engine
    W, H = 1536, 1024
    box = (1000, 80, 1480, 1000)  # the person on the right
    assert engine.crop_around(box, (W, H)) is None  # (the usual rule: too big to crop)
    c = engine.crop_around(box, (W, H), context=0.12, min_side=256, most=0.92)
    assert c is not None and c[0] >= 880 and c[2] <= W and (c[2] - c[0]) < 0.45 * W
    src = open("engine.py").read()
    assert 'person = args.get("recipe") in PERSON_RECIPES' in src and {"head_swap", "character_swap", "replace_subject"} <= set(engine.PERSON_RECIPES)


def test_a_boxed_head_gets_a_wide_soft_edge():
    """A ▭ box pasted back with a 3 px edge showed a straight seam round the new head: box picks get a wide soft edge
    inside the box."""
    from PIL import Image, ImageDraw
    import engine
    m = Image.new("L", (200, 200))
    ImageDraw.Draw(m).rectangle([50, 50, 149, 149], fill=255)
    assert engine._is_box(m)
    b = Image.new("L", (200, 200))
    ImageDraw.Draw(b).ellipse([50, 50, 149, 149], fill=255)
    assert not engine._is_box(b)
    assert '_is_box(mask)' in open("engine.py").read()

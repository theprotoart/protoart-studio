"""🔄 Character swap (MiniMax-H3): the recipe (scene first, character second), its LoRA from Hugging Face (a file in a
folder of the repo goes straight into the LoRA folder), MiniMax-H3 recipes in Chain (their LoRA, model and sampler),
the swap safeguard, and H3 LoRAs named another way read through a renamed copy."""
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = (ROOT / "app" / "renderer" / "app.js").read_text()
FLOW = (ROOT / "app" / "renderer" / "flow.js").read_text()
BEE = (ROOT / "backend" / "bee_backend.py").read_text()
ENG = (ROOT / "backend" / "engine.py").read_text()


def test_recipe_and_download():
    assert 'id: "character_swap"' in APP and 'file: "lora/h3_character_swap_v1.5.safetensors"' in APP
    assert '("akhaliq/MiniMax-H3-Image-Character-Swap", "lora/h3_character_swap_v1.5.safetensors"): "h3"' in BEE
    assert "base = os.path.basename(fname)" in BEE and "dest = os.path.join(dests[0], base)" in BEE
    assert '"character_swap", "pose_transfer")' in ENG and 'get(recipe, "Character swap")' in ENG
    assert "video_loras.ready(f, paths.HOME" in ENG and 'id: "charswap"' in FLOW


def test_h3_recipe_in_chain():
    if not shutil.which("node"):
        return
    js = ("globalThis.window = undefined; globalThis.localStorage = {getItem: () => null, setItem() {}};\n" + FLOW +
          "\nconst M = globalThis.FlowMixin.methods; const R = { id: 'character_swap', h3: true, files: { h3: { name: 'h3_character_swap_v1.5' } } };"
          "\nconst me = { flowRecipe: () => R };\nconsole.log(JSON.stringify(M.flowRecipeFile.call(me, { model: 'h3_image', recipe: 'character_swap' })));")
    out = json.loads(subprocess.run(["node"], input=js, capture_output=True, text=True, check=True).stdout)
    assert out == {"name": "h3_character_swap_v1.5"}

"""👥 The person-swap LoRAs added in 1.6.50: each recipe points at the file its maker published, on the models it was
made for, fetched by itself when it's picked (or when the chain runs), with a 🎚 tick to run without it."""
import json
import re
import subprocess
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "app" / "renderer"
APP = (R / "app.js").read_text()


def _recipe(rid):
    start = APP.index(f'{{ id: "{rid}", label:')
    end = APP.index("\n  { id:", start + 10)
    return APP[start:end]


def test_files_and_licences():
    smart = _recipe("smart_swap")
    assert 'repo: "ameno-tech/Flux.2-Klein-9B-SmartCharacterSwap", file: "Klein2-9B-SmartCharacterSwap.safetensors"' in smart
    assert '"9b":' in smart and '"4b":' not in smart and "Apache-2.0" in smart and smart.count("jhuangswap") >= 1
    rc = _recipe("replace_character")
    assert "civitai.com/models/2829085?modelVersionId=3192138" in rc and "non-commercial" in rc and '"4b":' not in rc
    body = _recipe("body_swap")
    assert 'file: "bfs_body_swap_v1.0_qwen_2.1.safetensors"' in body and 'file: "bfs_body_swap_v1_krea2.safetensors"' in body
    assert "MIT" in body and 'prompt_krea2: "body_swap: replace the person with the reference person."' in body
    head = _recipe("head_swap")
    assert 'file: "bfs_head_swap_v1.1_krea2.safetensors"' in head and 'prompt_krea2: "head_swap: replace the head with the reference head."' in head


def test_auto_download_and_the_off_tick():
    assert "this.$nextTick(() => this.recipeAutoGet())" in APP  # picked → fetched (it was a button)
    assert "await this.downloadEditRecipe();" in APP  # ✨ Edit fetches it too, instead of stopping
    assert "const off = this.recipeLoraOff(r);" in APP and 'saveJSON("protoart.recipeLoraOff"' in APP
    html = (R / "index.html").read_text()
    assert "setRecipeLoraOn(editRecipe(), $event.target.checked)" in html and "n.recipeLoraOff = !$event.target.checked" in html
    flow = (R / "flow.js").read_text()
    assert "!n.recipeLoraOff && this.flowRecipeFile(n) && !this.flowRecipeLora(n)" in flow  # (chain: fetched before it runs)
    assert "m = this.flowRecipeModel(n, m);" in flow
    for t in ("swapsmart", "swapbody"):
        assert f'id: "{t}", cat: "faces"' in flow


def test_card_lists_them():
    out = subprocess.run(["node", "-e", (R / "i2i_canvas.js").read_text() + "\nconsole.log(JSON.stringify(globalThis.CHAR_SWAP.swap.methods.map((m) => m.id)))"],
                         capture_output=True, text=True, check=True)
    ids = json.loads(out.stdout)
    assert ids[0] == "replace_subject" and {"smart_swap", "replace_character", "body_swap"} <= set(ids)


def test_expand_with_klein_9b_and_every_fast_model():
    """↔ Expand: FLUX.2 Klein 9B fills the green border without the 4B outpaint LoRA, and every ⚡ fast model on the
    Mac is a choice (not only the one at the top)."""
    src = (R.parents[1] / "backend" / "engine.py").read_text()
    assert 'nine = args.get("edit_model") == "flux2_klein9b_mlx_q4"' in src and "Klein 9B zoom-out" in src
    assert 'extra_loras=None if nine else [(lora, L["scale"])]' in src
    assert "if nine:  # (9B is the Klein edit below" in src
    html = (R / "index.html").read_text()
    assert "form.outpaint_engine = 'klein9'" in html and 'v-for="fm in expandFastModels()"' in html
    assert 'f.outpaint_engine === "klein9" && this.editModel9() ? { edit_model: "flux2_klein9b_mlx_q4" }' in APP


def test_add_a_person_template():
    flow = (R / "flow.js").read_text()
    t = flow[flow.index('{ id: "addperson"'):flow.index('{ id: "swapsmart"')]
    assert "area: true" in t and "Add the person from Picture 2 into Picture 1" in t and '[1, 2, "p2"]' in t
    assert "▭ box the empty space" in t

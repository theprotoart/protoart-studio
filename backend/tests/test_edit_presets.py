"""💾 Edit presets (Edit with words in Image to image and Chain): saved, listed by name, replaced by name, deleted;
only the edit's own keys kept; the edit's own LoRAs go with the job after a recipe's."""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import paths

ROOT = Path(__file__).resolve().parents[2]


def test_save_list_delete():
    import edit_presets
    old = paths.HOME
    paths.HOME = Path(tempfile.mkdtemp())
    try:
        r = edit_presets.save("Keep my face", {"edit_model": "flux2_klein9b_mlx_q4", "prompt": "make it night",
                                              "loras": [{"name": "real skin", "weight": "0.7"}, {"bad": 1}], "seed": 5})
        assert r == [{"name": "Keep my face", "settings": {"edit_model": "flux2_klein9b_mlx_q4", "prompt": "make it night",
                                                          "loras": [{"name": "real skin", "weight": 0.7}]}}]
        edit_presets.save("another", {"recipe": "head_swap"})
        edit_presets.save("Keep my face", {"prompt": "day"})
        names = [p["name"] for p in edit_presets.listing()]
        assert names == ["another", "Keep my face"] and edit_presets.listing()[1]["settings"]["prompt"] == "day"
        assert [p["name"] for p in edit_presets.delete("another")] == ["Keep my face"]
        try:
            edit_presets.save("  ", {})
            ok = False
        except ValueError:
            ok = True
        assert ok
    finally:
        paths.HOME = old


def test_edit_loras_go_with_the_job():
    if not shutil.which("node"):
        return
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    def m(name):
        i = app.index("    " + name + "(")
        return app[i:app.index("\n    },", i) + 7]
    js = ("const M = {" + m("editLoraFamily") + m("editLoraArgs") + "};\n"
          "const me = { ...M, form: { edit_loras: [{ name: 'skin', weight: 0.6 }, { name: 'sdxl one', weight: 1 }] },"
          " loras: [{ name: 'skin', family: 'flux2' }, { name: 'sdxl one', family: 'sdxl' }, { name: 'head', family: 'flux2' }],"
          " editModelId: () => 'flux2_klein_mlx_q4', recipeEditArgs: () => ({ recipe: 'head_swap', loras: [{ name: 'head', weight: 1 }], edit_model: 'flux2_klein_mlx_q4' }) };\n"
          "console.log(JSON.stringify([me.editLoraArgs(), M.editLoraFamily('h3_image'), M.editLoraFamily('fibo2_turbo_mlx_q4')]));")
    out = json.loads(subprocess.run(["node"], input=js, capture_output=True, text=True, check=True).stdout)
    assert out[0]["loras"] == [{"name": "head", "weight": 1}, {"name": "skin", "weight": 0.6}] and out[1:] == ["h3", ""]
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    assert "edit-presets-card" in html and "flowEditPresetApply(n" in html and "...this.editLoraArgs()," in app

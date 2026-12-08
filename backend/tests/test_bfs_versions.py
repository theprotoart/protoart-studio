"""🧑 Head swap → Version: BFS's alternative files (Klein 4B v1.1 optional, 9B step-3500 rank 128) can be picked,
downloaded from the allowed list, and used in Image to image and Chain."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[2]


def test_alt_files_listed_and_allowed():
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    bee = (ROOT / "backend" / "bee_backend.py").read_text()
    for f in ("bfs_head_v1.1_optional_flux-klein_4b.safetensors", "bfs_head_v1_flux-klein_9b_step3500_rank128.safetensors"):
        assert f in app, f
        assert f'("Alissonerdx/BFS-Best-Face-Swap", "{f}"): "flux2"' in bee, f
    assert 'recipeAlt: loadJSON("protoart.recipeAlt", {})' in app
    assert 'this.recipeIs9b(r, file)' in app and 'file === r.files["9b"]' not in app


def test_version_picker_and_chain():
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    flow = (ROOT / "app" / "renderer" / "flow.js").read_text()
    assert 'setRecipeAlt(editRecipe(), true)' in html and 'recipeIs9b(editRecipe(), editRecipeFile())' in html
    assert 'this.recipeFiles ? this.recipeFiles(r) : r.files' in flow


def test_recipe_files_logic():
    import json
    import subprocess
    js = r"""
    const fs = require('fs');
    const src = fs.readFileSync(process.argv[1], 'utf8');
    const grab = (name) => { const m = src.match(new RegExp('\\n    ' + name + '\\(([^)]*)\\) \\{([\\s\\S]*?)\\n    \\},')); return new Function(...m[1].split(',').map(s => s.split('=')[0].trim()).filter(Boolean), m[2]); };
    const ctx = { recipeAlt: {} };
    ctx.recipeFiles = grab('recipeFiles').bind(ctx);
    ctx.recipeIs9b = (r, file) => !!file && (file === (r.files || {})['9b'] || file === ((r.alt || {}).files || {})['9b']);
    const r = { id: 'head_swap', files: { '4b': { name: 'a4' }, '9b': { name: 'a9' } }, alt: { files: { '4b': { name: 'b4' }, '9b': { name: 'b9' } } } };
    const out = [ctx.recipeFiles(r)['4b'].name];
    ctx.recipeAlt = { head_swap: true };
    out.push(ctx.recipeFiles(r)['4b'].name, ctx.recipeFiles(r)['9b'].name, ctx.recipeIs9b(r, r.alt.files['9b']));
    out.push(ctx.recipeFiles({ id: 'x', files: { '4b': { name: 'c' } } })['4b'].name);
    console.log(JSON.stringify(out));
    """
    res = subprocess.run(["node", "-e", js, str(ROOT / "app" / "renderer" / "app.js")], capture_output=True, text=True)
    assert json.loads(res.stdout) == ["a4", "b4", "b9", True, "c"], res.stderr

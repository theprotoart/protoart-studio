"""🖌 Inpaint with Z-Image Turbo (any-model inpainting on the fast engine): the painted area is drawn, the rest is put
back to the picture at every step (mlx_inpaint wraps mflux's schedulers). The MLX part runs on a Mac; this checks the
mask on the latent grid and the wiring."""
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))


def test_mask_grid():
    import mlx_inpaint
    p = Path(tempfile.mkdtemp()) / "m.png"
    m = Image.new("L", (512, 512), 0); ImageDraw.Draw(m).rectangle((0, 0, 255, 511), fill=255); m.save(p)
    g = mlx_inpaint.mask_grid(str(p), 64, 64, blur=1.0)
    assert g.shape == (64, 64) and g[32, 5] > 0.99 and g[32, 60] < 0.01 and 0.2 < g[32, 32] < 0.8  # (soft edge)
    assert set(mlx_inpaint.FAMILIES) == {"zimage", "krea2", "flux", "ernie", "flux2"} and mlx_inpaint.latent_creator("qwen21") is None


def test_wired_up():
    w = (ROOT / "backend" / "mlx_worker.py").read_text(); e = (ROOT / "backend" / "engine.py").read_text()
    a = (ROOT / "app" / "renderer" / "app.js").read_text(); mi = (ROOT / "backend" / "mlx_inpaint.py").read_text()
    assert "mlx_inpaint.masked_steps(m, self.family" in w and "with inpaint:" in w
    assert 'req.update(inpaint_mask=paint["path"]' in e and 'Image.composite(image, paint["picture"].convert("RGB"), paint["mask"])' in e
    assert '"_mlx_mask": mask' in e and 'const FAST_INPAINT = ["zimage", "krea2", "flux", "ernie", "flux2"]' in a and "fastInpaint" in a
    # mflux calls scheduler.step(noise=…, timestep=…, latents=…): the wrapper keeps those names
    assert "def step(self, noise, timestep, latents, **kw)" in mi and "grid.reshape((1,) * (enc.ndim - 2) + (gh, gw))" in mi


def test_inpaint_button_open_for_zimage():
    a = (ROOT / "app" / "renderer" / "app.js").read_text()
    assert '!(m.engine === "mlx" && FAST_INPAINT.includes(m.family))' in a


def test_full_models_too():
    """The full (Base) fast-engine models share their Turbo's family, so they inpaint too."""
    import engine
    import mlx_inpaint
    ms = engine.all_models()
    for mid in ("zimage_base_mlx_q4", "krea2_raw_mlx_q4", "flux_dev_mlx_q4", "ernie_base_mlx_q4", "flux2_klein9b_mlx_q4", "flux2_klein_mlx_q4"):
        if mid in ms:
            assert ms[mid].get("engine") == "mlx" and ms[mid]["family"] in mlx_inpaint.FAMILIES, mid


def test_picking_a_fast_model_stays_in_inpaint():
    a = (ROOT / "app" / "renderer" / "app.js").read_text(); h = (ROOT / "app" / "renderer" / "index.html").read_text()
    i = a.index('if (this.form.i2i_mode === "inpaint" && m && m.engine === "mlx" && FAST_INPAINT.includes(m.family) && !ownEdit)')
    assert i < a.index("if (KLEIN_EDIT_IDS.includes(id) || ownEdit)") and "this.selectModel(id);  // 🖌" in a
    assert "editModel() && form.i2i_mode !== 'inpaint'" in h
    mi = (ROOT / "backend" / "mlx_inpaint.py").read_text()
    assert "def _flux2_latents(" in mi and "Hl.bn_normalize_vae_encoded_latents(lc.patchify_latents(enc)" in mi


def test_chain_inpaint_template():
    f = (ROOT / "app" / "renderer" / "flow.js").read_text()
    assert '{ id: "inpaintfast", cat: "fix", icon: "🖌"' in f and '{ type: "redraw", at: [2, 0], strength: 1.0' in f


def test_hidden_models_said():
    a = (ROOT / "app" / "renderer" / "app.js").read_text()
    assert "fastPaintHidden() {" in a and a.count("...this.fastPaintHidden()]") == 2 and "for (const k of this.editModelsOwnKlein()) if (!list.some((m) => m.id === k.id)) list.push(k);" in a


def test_klein_inpaint_passes_the_image_to_image_check():
    """The image-to-image check sent Klein to Edit with words, also for Inpaint (the client's custom 9B failed)."""
    e = (ROOT / "backend" / "engine.py").read_text()
    assert 'klein_paint = family == "flux2" and spec.get("engine") == "mlx" and bool(args.get("mask"))' in e
    assert 'family not in ("anima", "h3") and not klein_paint and not' in e

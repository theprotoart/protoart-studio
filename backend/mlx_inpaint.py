"""🖌 Inpaint with a model that wasn't made for it, on the fast engine (Z-Image Turbo first), the way Draw Things and
ComfyUI's "VAE Encode for inpaint" do it with ordinary models: at every step, outside the painted area the latents are
put back to your picture, noised to where that step is; only the painted area is drawn. The model sees the real
surroundings all the way, so what it draws fits them (light, colours, the face around new glasses).

It works by wrapping mflux's schedulers' step() for the length of one picture (the model's own loop is untouched), so
it's the same code for every mflux model whose latents come from LatentCreator (picture → VAE → pack_latents):
FAMILIES lists the ones checked on a Mac. Written for the app (same idea as moss_worker's painted-area keep)."""
from contextlib import contextmanager

FAMILIES = {"zimage": "mflux.models.z_image.latent_creator.ZImageLatentCreator",
            "krea2": "mflux.models.krea2.latent_creator.krea2_latent_creator.Krea2LatentCreator",
            "flux": "mflux.models.flux.latent_creator.flux_latent_creator.FluxLatentCreator",
            "ernie": "mflux.models.ernie_image.latent_creator.ErnieLatentCreator",
            "flux2": "mflux.models.flux2.latent_creator.flux2_latent_creator.Flux2LatentCreator"}  # (Klein: its own prep, _flux2_latents)
# the steppers each family's loop calls: ("sched", module, class) = step(noise=, timestep=, latents=) on a scheduler;
# ("krea", module, class) = Krea 2's own steppers, step(i, x, v, denoised)
STEPPERS = [("sched", "mflux.models.common.schedulers.linear_scheduler", "LinearScheduler"),
            ("sched", "mflux.models.common.schedulers.flow_match_euler_discrete_scheduler", "FlowMatchEulerDiscreteScheduler"),
            ("krea", "mflux.models.krea2.model.krea2_sampler", "EulerStepper"),
            ("krea", "mflux.models.krea2.model.krea2_sampler", "ErSdeStepper")]


def latent_creator(family):
    path = FAMILIES.get(family)
    if not path:
        return None
    import importlib
    mod, name = path.rsplit(".", 1)
    return getattr(importlib.import_module(mod), name)


def mask_grid(mask_path, w, h, blur=1.0):
    """The painted area (white = redraw) on the latent grid (w × h), softened by `blur` latent pixels: 0-1 floats."""
    import numpy as np
    from PIL import Image, ImageFilter
    m = Image.open(mask_path).convert("L").resize((w, h), Image.BOX)
    if blur > 0:
        m = m.filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(m, np.float32) / 255.0


@contextmanager
def masked_steps(model, family, image_path, mask_path, seed, width, height, blur=1.0):
    """While active, every mflux scheduler step keeps your picture outside the painted area (see the module note)."""
    lc = latent_creator(family)
    if lc is None:
        raise RuntimeError(f"painted-area inpainting isn't set up for {family} on the fast engine yet")
    if family == "flux2":
        clean, noise0, keep = _flux2_latents(model, lc, image_path, mask_path, seed, width, height, blur)
    else:
        clean, noise0, keep = _plain_latents(model, lc, family, image_path, mask_path, seed, width, height, blur)
    if keep.shape != clean.shape:
        raise RuntimeError(f"painted-area inpainting: mask {keep.shape} vs picture {clean.shape}")
    saved = {}
    yield from _run(clean, noise0, keep, saved)


def _plain_latents(model, lc, family, image_path, mask_path, seed, width, height, blur):
    """Z-Image, Krea 2, FLUX.1, ERNIE: LatentCreator's picture → VAE → pack (ERNIE: + its batch-norm)."""
    import mlx.core as mx
    from mflux.models.common.latent_creator.latent_creator import LatentCreator
    enc = LatentCreator.encode_image(vae=model.vae, image_path=image_path, height=height, width=width,
                                     tiling_config=getattr(model, "tiling_config", None))
    clean = lc.pack_latents(enc, height, width)
    if family == "ernie":  # (ERNIE's latents are normalised by its VAE's batch-norm, as its own image to image does)
        clean = lc.bn_normalize_latents(clean, vae=model.vae)
    clean = clean.astype(mx.float32)
    noise0 = lc.create_noise(seed, height, width).astype(mx.float32)  # (the same noise the picture starts from)
    gh, gw = int(enc.shape[-2]), int(enc.shape[-1])
    grid = mx.array(mask_grid(mask_path, gw, gh, blur))
    keep = lc.pack_latents(mx.broadcast_to(grid.reshape((1,) * (enc.ndim - 2) + (gh, gw)), enc.shape), height, width)
    keep = keep.astype(mx.float32)
    return clean, noise0, keep


def _flux2_latents(model, lc, image_path, mask_path, seed, width, height, blur):
    """FLUX.2 Klein: the same steps as its own image to image (Flux2Klein._prepare_img2img_latents): picture → VAE →
    even size → patchify (2×2) → batch-norm → pack; the noise from prepare_packed_latents; the mask on the 2×2 grid."""
    import mlx.core as mx
    from mflux.models.common.latent_creator.latent_creator import LatentCreator
    from mflux.models.flux2.variants.edit.flux2_klein_edit_helpers import _Flux2KleinEditHelpers as Hl
    from mflux.models.flux2.variants.txt2img.flux2_klein import Flux2Klein
    noise0, _ids, lh, lw = lc.prepare_packed_latents(seed=seed, height=height, width=width, batch_size=1)
    enc = LatentCreator.encode_image(vae=model.vae, image_path=image_path, height=height, width=width,
                                     tiling_config=getattr(model, "tiling_config", None))
    enc = Hl.crop_to_even_spatial(Hl.ensure_4d_latents(enc))
    enc = Flux2Klein._match_latent_spatial_size(encoded=enc, target_height=lh * 2, target_width=lw * 2)
    enc = Hl.bn_normalize_vae_encoded_latents(lc.patchify_latents(enc), vae=model.vae)
    clean = lc.pack_latents(enc).astype(mx.float32)
    grid = mx.array(mask_grid(mask_path, lw, lh, blur / 2))
    keep = lc.pack_latents(mx.broadcast_to(grid.reshape((1, 1, lh, lw)), enc.shape)).astype(mx.float32)
    return clean, noise0.astype(mx.float32), keep


def _run(clean, noise0, keep, saved):
    import importlib
    import mlx.core as mx

    def blend(out, sig, i):
        nxt = float(sig[int(i) + 1]) if int(i) + 1 < sig.shape[0] else 0.0
        ref = (1.0 - nxt) * clean + nxt * noise0
        return (keep * out.astype(mx.float32) + (1.0 - keep) * ref).astype(out.dtype)

    def wrap(style, cls):
        orig = cls.step
        if style == "sched":
            def step(self, noise, timestep, latents, **kw):  # (mflux calls it with noise=, timestep=, latents=)
                out = orig(self, noise=noise, timestep=timestep, latents=latents, **kw)
                return blend(out, kw.get("sigmas", self.sigmas), timestep)
        else:
            def step(self, i, x, v, denoised):  # (Krea 2's Euler / ER-SDE steppers)
                return blend(orig(self, i, x, v, denoised), self.sigmas, i)
        saved[cls] = orig
        cls.step = step

    try:
        for style, mod, name in STEPPERS:
            try:
                cls = getattr(importlib.import_module(mod), name)
            except (ImportError, AttributeError):
                continue  # (an mflux without that model)
            wrap(style, cls)
        yield
    finally:
        for cls, orig in saved.items():
            cls.step = orig

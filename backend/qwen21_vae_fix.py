"""🧽 Texture-fix VAE for Qwen-Image 2.1 (madebyollin/texture-fix-vae-for-qwen-image-2.1), run inside the mlx worker.

An unofficial finetune of Qwen-Image 2.1's own VAE: the same latents, a retrained decoder that draws fine texture
cleanly instead of with the stock VAE's faint checkerboard (its page: rFID 3.38 → 2.07 on COCO; PSNR a little lower).
Qwen research licence (non-commercial), the same as Qwen-Image 2.1 itself. Each Mac downloads it from its page; the app
doesn't share it.

Its diffusers folder (config.json + diffusion_pytorch_model.safetensors, 1.35 GB at full precision) is read with the
same weight list mflux uses for the model, so the weights land exactly where the stock VAE's did:
txt2img (Qwen21WeightDefinition: Qwen21VAE) and editing (QwenImage21WeightDefinition: QwenImage21VAE). The model's
picture weights are untouched; only its VAE's weights are replaced."""
import os
import shutil
from pathlib import Path

REPO = "madebyollin/texture-fix-vae-for-qwen-image-2.1"
REVISION = None  # its latest (2026-10-05 release: the fp16-safe one)
FILES = ["config.json", "diffusion_pytorch_model.safetensors"]
MB = 1350


def folder_for(snapshot):
    """mflux reads a component from <root>/vae/: a small folder of links to the downloaded files, next to them."""
    snap = Path(snapshot)
    root = snap.parent.parent / "protoart-vae-root"
    vae = root / "vae"
    vae.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        src, dst = snap / name, vae / name
        if not src.exists():
            raise FileNotFoundError(f"{name} is missing from the texture-fix VAE download")
        if dst.is_symlink() or dst.exists():
            if dst.resolve() == src.resolve():
                continue
            dst.unlink()
        try:
            os.symlink(src.resolve(), dst)
        except OSError:  # a drive without links (exFAT): copy
            shutil.copy2(src, dst)
    return str(root)


def _definition(edit):
    if edit:
        from mflux.models.qwen21.weights.qwen_image21_weight_definition import QwenImage21WeightDefinition as D
    else:
        from mflux.models.qwen21.weights.qwen21_weight_definition import Qwen21WeightDefinition as D
    comp = [c for c in D.get_components() if c.name == "vae"]

    class VaeOnly(D):
        @staticmethod
        def get_components():
            return comp

        @staticmethod
        def get_tokenizers():
            return []

        @staticmethod
        def get_download_patterns():
            return ["vae/*.safetensors", "vae/*.json"]

    return VaeOnly


def apply_to(model, root, edit=False):
    """Replace `model.vae`'s weights with the texture-fix VAE's (root: a folder with vae/ inside). Returns how many
    weights were read."""
    import mlx.core as mx
    from mflux.models.common.weights.loading.weight_applier import WeightApplier
    from mflux.models.common.weights.loading.weight_loader import WeightLoader
    from mlx.utils import tree_flatten, tree_map
    D = _definition(edit)
    before = next((v.dtype for _, v in tree_flatten(model.vae.parameters()) if mx.issubdtype(v.dtype, mx.floating)), None)
    weights = WeightLoader.load(weight_definition=D, model_path=str(root))
    n = sum(1 for _ in _leaves(weights.components.get("vae")))
    if not n:
        raise ValueError("the texture-fix VAE file has no weights for Qwen-Image 2.1's VAE")
    WeightApplier.apply_and_quantize(weights=weights, models={"vae": model.vae}, quantize_arg=None, weight_definition=D)
    del weights
    if before is not None:  # the precision the model's own VAE had (bf16 or float32): the same memory as before
        model.vae.update(tree_map(lambda v: v.astype(before) if mx.issubdtype(v.dtype, mx.floating) else v,
                                  model.vae.parameters()))
    mx.eval(model.vae.parameters())
    return n


def _leaves(tree):
    if isinstance(tree, dict):
        for v in tree.values():
            yield from _leaves(v)
    elif isinstance(tree, (list, tuple)):
        for v in tree:
            yield from _leaves(v)
    elif tree is not None:
        yield tree

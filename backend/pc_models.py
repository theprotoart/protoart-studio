"""🖥 Protoart Studio PC: the models that run on an NVIDIA card through PyTorch (diffusers), in place of the Mac's MLX
copies. Listed only on the PC edition (platform_info.IS_PC); the Mac app never sees them.

SD 1.5, SDXL, ERNIE-Image and Anima already run on PyTorch and work on the PC as they are. Added here:
  FLUX.2 Klein 4B (black-forest-labs/FLUX.2-klein-4B, Apache-2.0) and Z-Image Turbo (Tongyi-MAI/Z-Image-Turbo,
  Apache-2.0), in bf16, with diffusers' own pipelines. Cards with less than 16 GB of video memory run them with
  model CPU offload (only the part working sits on the card).
"""
import time

SPECS = {
    "flux2_klein_pc": {
        "label": "FLUX.2 Klein 4B · NVIDIA", "family": "flux2", "engine": "torch", "pc_torch": "flux2",
        "repo": "black-forest-labs/FLUX.2-klein-4B", "license": "Apache-2.0", "source": "Black Forest Labs",
        "defaults": {"width": 1024, "height": 1024, "steps": 4, "cfg": 1.0},
        "min_ram_gb": 16, "vram_gb": 8, "download_gb": 16,  # (about: the 4B transformer and Qwen3-4B reader in bf16)
    },
    "zimage_turbo_pc": {
        "label": "Z-Image Turbo · NVIDIA", "family": "zimage", "engine": "torch", "pc_torch": "zimage",
        "repo": "Tongyi-MAI/Z-Image-Turbo", "license": "Apache-2.0", "source": "Tongyi-MAI",
        "defaults": {"width": 1024, "height": 1024, "steps": 9, "cfg": 1.0},
        "min_ram_gb": 16, "vram_gb": 8, "download_gb": 21,  # (about: the 6B transformer and Qwen3-4B reader in bf16)
    },
}

PIPELINES = {"flux2": "Flux2KleinPipeline", "zimage": "ZImagePipeline"}


def mac_only(spec):
    """True for models that need the Mac's fast engine (MLX) or its own workers: hidden on the PC."""
    return bool(spec.get("engine") in ("mlx", "h3") or spec.get("moss") or spec.get("h3") or spec.get("mlx_base")
                or spec.get("flux_fill") and spec.get("engine") == "mlx")


def for_edition(models, is_pc):
    """The model table this edition shows: the PC drops Mac-only models and adds its own; the Mac is unchanged."""
    if not is_pc:
        return models
    out = {k: v for k, v in models.items() if not mac_only(v)}
    out.update(SPECS)
    return out


def load(spec, device, dtype, vram_gb=0, emit=lambda ev: None):
    """The diffusers pipeline for a PC model, on the card (or offloaded on cards with less video memory)."""
    import diffusers
    cls = getattr(diffusers, PIPELINES[spec["pc_torch"]], None)
    if cls is None:
        raise RuntimeError(f"This diffusers version has no {PIPELINES[spec['pc_torch']]}: update the app.")
    pipe = cls.from_pretrained(spec["repo"], torch_dtype=dtype)
    if device == "cuda" and vram_gb and vram_gb < 16:
        pipe.enable_model_cpu_offload()
        emit({"type": "status", "msg": f"{spec['label']}: {vram_gb:.0f} GB on the graphics card, so only the working "
                                       "part is kept there (a little slower)."})
    else:
        pipe.to(device)
    return pipe


def generate(pipe, spec, prompt, width, height, steps, cfg, seed, device, on_step=lambda i, n: None, cancel=None):
    """One picture (PIL) from a PC model."""
    import torch
    g = torch.Generator(device="cpu" if device == "mps" else device).manual_seed(int(seed) % 2**32)

    def cb(p, i, t, kw):
        on_step(i + 1, steps)
        if cancel is not None and cancel.is_set():
            p._interrupt = True
        return kw

    kw = dict(prompt=prompt, width=int(width), height=int(height), num_inference_steps=int(steps), generator=g,
              callback_on_step_end=cb)
    if spec["pc_torch"] == "zimage":
        kw["guidance_scale"] = 0.0 if float(cfg) <= 1.0 else float(cfg)  # (Turbo: no guidance)
    else:
        kw["guidance_scale"] = float(cfg)
    t0 = time.time()
    img = pipe(**kw).images[0]
    print(f"[timing] {spec['label']}: {time.time() - t0:.1f}s for {steps} steps at {width}x{height}", flush=True)
    return img

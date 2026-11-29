"""SDXL / Pony / Illustrious on the Apple GPU (MLX) for Create and Change it: when it's used, and where its weights
come from. The worker is sdxl_mlx_worker.py, in the fast engine's Python (venv-mlx). Anything it can't do yet keeps
using the PyTorch engine, and so does any picture where it fails (engine.py falls back)."""
import os
from pathlib import Path

import mlx_engine
import paths

SAMPLERS = ("euler", "euler_karras", "euler_a", "dpmpp_2m", "dpmpp_2m_karras", "dpmpp_2m_sde_karras")
DEFAULT_SAMPLER = "dpmpp_2m_karras"


class SdxlMlxEngine(mlx_engine.MlxEngine):
    def __init__(self, emit, cancel_event, pause_event=None):
        super().__init__(emit, cancel_event, pause_event)
        self.worker_script = mlx_engine.HERE / "sdxl_mlx_worker.py"


def why_not(args, used):
    """None when the fast engine can make this picture; else why not (for the Backend log).
    used: the extras switched on for this picture (name -> truthy), worked out by engine.generate."""
    if os.environ.get("PROTOART_NO_SDXL_MLX"):
        return "turned off (PROTOART_NO_SDXL_MLX)"
    if not mlx_engine.supported() or not mlx_engine.installed():
        return "the fast engine isn't installed"
    s = args.get("sampler") or DEFAULT_SAMPLER
    if s not in SAMPLERS:
        return f"sampler {s}"
    on = [k for k, v in used.items() if v]
    if on:
        return "uses " + ", ".join(on)
    for lo in args.get("loras") or []:
        if isinstance(lo, dict) and str(lo.get("file", "")).endswith(".tdict"):
            return "a DiffusionBee LoRA"
    return None


def load_msg(spec, slug, ram_gb, vae_file=None):
    """The worker's load command for this model, or None when its files aren't a kind the fast engine reads."""
    import local_configs
    small = 0 < ram_gb < 16
    m = {"bits": 8 if small else None, "te_bits": 8 if small else None, "attn_mb": 1024 if 0 < ram_gb < 12 else 0,
         "cache_gb": 1 if small else 4, "vae_file": vae_file}
    if spec.get("quantize_unet") and spec.get("local_name"):  # SDXL Base 8-bit: Protoart's own copy
        d = paths.QUANT_DIR / spec["local_name"]
        parts = {p: str(d / p) for p in ("text_encoder", "text_encoder_2", "vae")}
        unet = d / "unet" / "diffusion_pytorch_model.safetensors"
        if not unet.exists() or not all(Path(p).is_dir() for p in parts.values()):
            return None
        m.update(recipe=str(d), dirs=parts, unet_sdnq=str(unet))
    elif spec.get("file") and str(spec["file"]).endswith(".safetensors") and not spec.get("inpaint"):
        src = Path(spec["file"])
        try:
            import loras as lora_scan
            if "v_pred" in lora_scan.read_safetensors_header(src):
                return None  # v-prediction models (some NoobAI): not yet
            st = src.stat()
            rec = local_configs.ensure("sdxl")  # the config and tokenizer files (no weights)
        except Exception:  # noqa: BLE001
            return None
        if not rec:
            return None
        m.update(recipe=str(rec), file=str(src))
        copy = paths.QUANT_DIR / f"unet8_{slug(src.stem)}_{st.st_size}_{int(st.st_mtime)}"
        if (copy / "quantization_config.json").exists():  # the 8-bit copy Low-memory mode made: smaller to read
            m["unet_sdnq"] = str(copy / "diffusion_pytorch_model.safetensors")
    else:
        return None
    m["key"] = repr(sorted((k, v) for k, v in m.items() if k != "key"))
    return m

"""SDXL / Pony / Illustrious and SD 1.5 on the Apple GPU (MLX) for Create and Change it: when it's used, and where its weights
come from. The worker is sdxl_mlx_worker.py, in the fast engine's Python (venv-mlx). Anything it can't do yet keeps
using the PyTorch engine, and so does any picture where it fails (engine.py falls back)."""
import os
from pathlib import Path

import mlx_engine
import paths

SAMPLERS = ("euler", "euler_karras", "euler_a", "dpmpp_2m", "dpmpp_2m_karras", "dpmpp_2m_sde_karras", "lcm")
DEFAULT_SAMPLER = "dpmpp_2m_karras"


class SdxlMlxEngine(mlx_engine.MlxEngine):
    def __init__(self, emit, cancel_event, pause_event=None):
        super().__init__(emit, cancel_event, pause_event)
        self.worker_script = mlx_engine.HERE / "sdxl_mlx_worker.py"


def why_not(args, used):
    """None when the fast engine can make this picture; else why not (for the Backend log).
    used: the extras switched on for this picture (name -> truthy), worked out by engine.generate."""
    if mlx_engine.PC:  # 🖥 Protoart Studio PC: SD 1.5 / SDXL run on the NVIDIA card with PyTorch
        return "the PC runs SD 1.5 / SDXL with PyTorch on its graphics card"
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


def _folder_parts(d, family):
    """A diffusers model folder (SDXL Base 8-bit, a Quantize copy, a Hugging Face download, a folder of yours):
    {"recipe", "dirs", "unet_sdnq"?} or None. The picture model may be an SDNQ 8-bit copy (int8 + scale)."""
    d = Path(d)
    parts = ("text_encoder", "vae") + (("text_encoder_2",) if family == "sdxl" else ())
    if not (d / "unet").is_dir() or not all((d / p).is_dir() for p in parts) or not (d / "tokenizer").is_dir():
        return None
    out = {"recipe": str(d), "dirs": {p: str(d / p) for p in parts}}
    import json
    q = d / "unet" / "quantization_config.json"
    qc = None
    if q.exists():
        try:
            qc = json.loads(q.read_text())
        except (OSError, ValueError):
            return None
    else:  # newer saves keep the 8-bit settings inside unet/config.json
        try:
            qc = json.loads((d / "unet" / "config.json").read_text()).get("quantization_config")
        except (OSError, ValueError, AttributeError):
            qc = None
    if qc:
        files = sorted((d / "unet").glob("*.safetensors"))
        if qc.get("quant_method") != "sdnq" or qc.get("weights_dtype") != "int8" or len(files) != 1:
            return None  # (another kind of compression: PyTorch)
        out["unet_sdnq"] = str(files[0])
    else:
        out["dirs"]["unet"] = str(d / "unet")
    return out


def load_msg(spec, slug, ram_gb, vae_file=None):
    """The worker's load command for this model, or None when its files aren't a kind the fast engine reads."""
    import local_configs
    family = spec.get("family")
    if family not in ("sd15", "sdxl"):
        return None
    small = 0 < ram_gb < 16
    sdxl = family == "sdxl"
    # SD 1.5 stays in half precision (1.7 GB fits; DiffusionBee does the same); SDXL's big layers are 8-bit under 16 GB
    m = {"family": family, "bits": 8 if small and sdxl else None, "te_bits": 8 if small and sdxl else None,
         "attn_mb": 1024 if 0 < ram_gb < 12 else 0, "cache_gb": 1 if small else 4, "vae_file": vae_file}
    folder = None
    if spec.get("quantize_unet") and spec.get("local_name"):  # SDXL Base 8-bit: Protoart's own copy
        folder = paths.QUANT_DIR / spec["local_name"]
    elif spec.get("local_dir"):
        folder = spec["local_dir"]
    elif spec.get("repo") and not spec.get("file") and not spec.get("tdict"):
        try:  # a Hugging Face download (SD 1.5, SDXL Base full precision), only if it's already on this Mac
            from huggingface_hub import snapshot_download
            folder = snapshot_download(spec["repo"], local_files_only=True)
        except Exception:  # noqa: BLE001
            return None
    if folder is not None:
        got = _folder_parts(folder, family)
        if got is None:
            return None
        m.update(got)
    elif spec.get("file") and str(spec["file"]).endswith(".safetensors") and not spec.get("inpaint"):
        src = Path(spec["file"])
        try:
            import loras as lora_scan
            if "v_pred" in lora_scan.read_safetensors_header(src):
                return None  # v-prediction models (some NoobAI): not yet
            st = src.stat()
            rec = local_configs.ensure(family)  # the config and tokenizer files (no weights)
        except Exception:  # noqa: BLE001
            return None
        if not rec:
            return None
        m.update(recipe=str(rec), file=str(src))
        copy = paths.QUANT_DIR / f"unet8_{slug(src.stem)}_{st.st_size}_{int(st.st_mtime)}"
        if sdxl and (copy / "quantization_config.json").exists():  # the 8-bit copy Low-memory mode made
            m["unet_sdnq"] = str(copy / "diffusion_pytorch_model.safetensors")
        if str(src).startswith("/Volumes/"):  # 💾 on an external drive: the parts used are kept on this Mac too
            m["local_copy"] = str(paths.QUANT_DIR / f"local_{slug(src.stem)}_{st.st_size}_{int(st.st_mtime)}.safetensors")
    else:
        return None
    if spec.get("inpaint"):
        return None
    m["key"] = repr(sorted((k, v) for k, v in m.items() if k != "key"))
    return m

"""DreamLite2 (ByteDance): a compact 0.39B diffusion transformer that makes pictures from words and edits pictures
from an instruction (one picture, or several in order), with a Qwen3.5 text encoder and a tiny TAEF2 VAE.

  Mobile  4 steps, no guidance (distilled; the quick one, made for phones)
  Base    20 steps with guidance

The inference code is ByteDance's own (vendor/dreamlite2_code, Apache-2.0; its TAESD/TAEF2 parts MIT). The weights
are CC BY-NC 4.0 (non-commercial), so they are never bundled: they download from Hugging Face when you pick the model.
"""
import sys
from pathlib import Path

REPO = "ByteDance/DreamLite2"
FOLDERS = {"mobile": "DreamLite2-mobile", "base": "DreamLite2-base"}
LICENCE = "CC BY-NC 4.0 (ByteDance DreamLite2 weights: non-commercial use only)"
_VENDOR = Path(__file__).resolve().parent / "vendor" / "dreamlite2_code"


def _code():
    if str(_VENDOR) not in sys.path:
        sys.path.insert(0, str(_VENDOR))
    import dreamlite2 as code  # ByteDance's package (vendored)
    return code


def patterns(variant):
    return [f"{FOLDERS[variant]}/*"]


def download(variant, local_only=False):
    """-> the variant's folder (transformer/, text_encoder/, tokenizer/, vae/ …), downloaded the first time."""
    from huggingface_hub import snapshot_download
    root = snapshot_download(REPO, allow_patterns=patterns(variant), local_files_only=local_only)
    return Path(root) / FOLDERS[variant]


def is_cached(variant):
    try:
        d = download(variant, local_only=True)
    except Exception:
        return False
    return (d / "transformer" / "diffusion_pytorch_model.safetensors").exists()


def load_pipeline(variant, dtype, device):
    """-> ByteDance's pipeline on `device` (cuda, mps or cpu)."""
    code = _code()
    cls = code.DreamLite2MobilePipeline if variant == "mobile" else code.DreamLite2Pipeline
    # ("cpu" only records the backend in their code: it accepts cuda/ascend/cpu, and .to() then moves to any device)
    backend = "cuda" if str(device).startswith("cuda") else "cpu"
    pipe = cls.from_pretrained(download(variant), dtype=dtype, device_backend=backend)
    return pipe.to(str(device))


def size_for(width, height):
    """Sizes must be multiples of 32 (the model works at 1/32 of the picture)."""
    return max(256, int(round(width / 32)) * 32), max(256, int(round(height / 32)) * 32)


class StepWatch:
    """Counts denoising steps from the transformer's calls and lets a callback stop the run or report progress."""

    def __init__(self, transformer, on_step):
        import torch
        self.torch = torch
        self.last = None
        self.step = -1
        self.on_step = on_step
        self.handle = transformer.register_forward_pre_hook(self._hook, with_kwargs=True)

    def _hook(self, module, args, kwargs):
        t = kwargs.get("timestep")
        v = float(t.flatten()[0]) if self.torch.is_tensor(t) else t
        if v != self.last:
            self.last = v
            self.step += 1
            self.on_step(self.step)

    def remove(self):
        self.handle.remove()

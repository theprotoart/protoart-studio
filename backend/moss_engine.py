"""MOSS-Image (OpenMOSS, Apache-2.0) on the Apple GPU: a 5B text-to-image model that is especially good at lettering
(signs, posters, book covers, infographics) and layouts.

It runs with moss-image-mlx (felix-ab, Apache-2.0), a pure-MLX port checked against the official pipeline, in its
own Python environment (~/.protoartstudio/venv-moss: it needs newer libraries than the other engines), installed
once at a pinned commit. The worker (moss_worker.py) talks JSON lines, like the fast engine's.

Weights: VisualInference/MOSS-Image-SFT-MLX-compact (8-bit transformer, 6-bit Qwen3.5-9B text encoder, FLUX.2
small VAE decoder; ~12 GB) at a pinned revision. Turbo: a trained few-step student (VisualInference/
MOSS-Image-SFT-Turbo-MLX) plus nynxz's destripe LoRA, 15 passes instead of 100.
"""
import os
import shutil
import sys
from pathlib import Path

import mlx_engine
from mlx_engine import EngineError, CancelledError  # noqa: F401  (re-exported for engine.py)

HERE = Path(__file__).resolve().parent
_HOME = Path(os.environ.get("PROTOART_HOME") or (Path.home() / ".protoartstudio"))
VENV = _HOME / "venv-moss"
PY = VENV / "bin" / "python"
MARKER = VENV / ".protoart-installed"
COMMIT = "da75091341702bdd14c07bb2ce72705abc25724e"   # moss-image-mlx 0.2.0, pinned: the code can't change under us
# the source archive of that exact commit (no git needed on the Mac)
SPEC = f"moss-image-mlx @ https://github.com/felix-ab/moss-image-mlx/archive/{COMMIT}.tar.gz"
INSTALL_GB = 1.0

REPO = "VisualInference/MOSS-Image-SFT-MLX-compact"
REVISION = "310ab44798e3711eb134c1b7d30a73083c91af58"
PATTERNS = ["*.json", "*.jinja", "LICENSE", "NOTICE", "scheduler/*", "text_encoder/*", "tokenizer/*", "transformer/*",
            "vae/*"]
STUDENT = {"repo": "VisualInference/MOSS-Image-SFT-Turbo-MLX", "file": "turbo_student.safetensors",
           "revision": "4dd94eeb06457a12ad5ca8f3b2df5674d06378a7"}
DESTRIPE = {"repo": "nynxz/MOSS-Image", "file": "loras/moss_sft_destripe_top64_bf16.safetensors",
            "revision": "7b071d5915362f0101f0aa913315fd10a0772059", "strength": 1.5}
# 8 GB Macs: a smaller copy of the picture model ("transformer"), made once on this Mac from the download above.
# It's the part used on every step, so it has to fit in memory; the text encoder runs once per prompt (the encoded
# prompt is kept), so it stays as published (6-bit) and is shared with the download, not copied. In the small copy,
# attention and the first and last blocks stay 8-bit and the feed-forward layers (most of the weights) become 4-bit:
# ~5.3 GB -> ~3.5 GB. The author's notes found an all-6-bit or smaller transformer lost fine detail, so the parts
# that place things (attention) and the ends of the network keep full 8-bit precision.
SMALL_RAM_GB = 14     # Macs with less memory than this use the small copy
SMALL_TAG = "a8f4-v1"  # change when the recipe changes: a new copy is made
SMALL_GB = 3.6
from moss_small import small_spec, bits_for  # noqa: E402,F401  (shared with the worker)
# The same small copy, ready-made on Protoart Studio's Hugging Face page (Apache-2.0, credits in its model card): 8 GB
# Macs download it (~10.5 GB) instead of the 12 GB original plus making it. Pinned to the upload's commit. If it
# can't be downloaded, the Mac makes its own copy as before.
SMALL_REPO = "brushpenbob/moss-image-sft-mlx-8gb"
SMALL_REVISION = "06f43b78a19d7a1ebf16fd6f486eb8e647ff5634"
SMALL_DOWNLOAD_GB = 10.5
SLOW_PREFIX = "/Volumes/"  # other drives (external, often slow); see slow_parts
SMALL_PATTERNS = ["*.json", "*.jinja", "*.txt", "*.model", "LICENSE", "NOTICE", "README.md", "transformer/*",
                  "text_encoder/*", "tokenizer/*", "scheduler/*", "vae/*"]


def slow_parts(d=None):
    """Parts of the 8 GB version that are links into another drive (/Volumes/…). The model reads them while the
    graphics chip waits; from a slow external drive (37 MB/s measured) one layer takes over 5 s and macOS's GPU
    watchdog stops the run ("GPU Timeout Error"). Those parts are copied to this Mac's own drive once."""
    d = Path(d or small_dir())
    out = []
    for f in sorted(d.iterdir()) if d.exists() else []:
        if f.is_symlink() and str(f.resolve()).startswith("/Volumes/"):
            out.append(f)
    return out


def localize(d=None, emit=lambda m: None):
    """Copy the parts that live on another drive into the 8 GB version's own folder (see slow_parts)."""
    d = Path(d or small_dir())
    for f in slow_parts(d):
        src = f.resolve()
        tmp = f.with_name(f.name + ".copying")
        shutil.rmtree(tmp, ignore_errors=True)
        if tmp.exists():
            tmp.unlink()
        emit(f"Copying MOSS-Image's {f.name.replace('_', ' ')} to this Mac's drive (one time)…")
        if src.is_dir():
            shutil.copytree(src, tmp, symlinks=False)
        else:
            shutil.copy2(src, tmp)
        f.unlink()
        tmp.rename(f)


def slow_parts_gb(d=None):
    total = 0
    for f in slow_parts(d):
        r = f.resolve()
        total += sum(x.stat().st_size for x in r.rglob("*") if x.is_file()) if r.is_dir() else r.stat().st_size
    return total / 2**30


def small_ready_made(download=False):
    """The ready-made 8 GB copy's folder (None if it isn't published yet, or isn't here and download is False)."""
    if not SMALL_REPO:
        return None
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(SMALL_REPO, revision=SMALL_REVISION, allow_patterns=SMALL_PATTERNS,
                                 local_files_only=not download)
    except Exception:
        if download:
            raise
        return None


def ready_made_local(path, emit=lambda m: None, free_gb=None):
    """The ready-made 8 GB copy downloaded to an external drive (/Volumes/…) is copied to this Mac's own drive once,
    for the same reason as localize(): reading it from a slow drive makes the graphics chip time out. Returns the
    folder to use (the original if it's already on this Mac's drive)."""
    src = Path(path)
    if not str(src.resolve()).startswith(SLOW_PREFIX):
        return str(src)
    dst = _HOME / "fast-copies" / f"moss-8gb-{(SMALL_REVISION or 'x')[:10]}"
    if (dst / ".protoart-done").exists():
        return str(dst)
    need = sum(f.stat().st_size for f in src.rglob("*") if f.is_file()) / 2**30
    if free_gb is not None and free_gb < need + 2:
        return str(src)  # not enough room here: use it where it is
    tmp = dst.with_name(dst.name + ".copying")
    shutil.rmtree(tmp, ignore_errors=True)
    emit(f"Copying MOSS-Image's 8 GB version to this Mac's drive (one time, ~{need:.0f} GB)…")
    shutil.copytree(src, tmp, symlinks=False)
    (tmp / ".protoart-done").write_text(SMALL_REVISION or "")
    shutil.rmtree(dst, ignore_errors=True)
    tmp.rename(dst)
    return str(dst)


def small_dir():
    return _HOME / "quantized" / f"moss-image-sft-{REVISION[:10]}-{SMALL_TAG}"


def small_ready(d=None):
    d = Path(d or small_dir())
    return (d / ".protoart-done").exists() and (d / "transformer" / "config.json").exists()


# ✏️ Edits (moss_edit.py): chinoll's edit LoRA (rank 64, PEFT; its page states no licence: MOSS-Image's Apache-2.0
# covers the base model) and FLUX.2's VAE encoder from OpenMOSS's own release (Apache-2.0), fetched when first asked
EDIT_LORA = {"repo": "chinoll/Moss-Image-Edit", "file": "adapter_model.safetensors", "mb": 297}
VAE_REPO = "OpenMOSS-Team/MOSS-Image-SFT"
VAE_FILES = ("vae/config.json", "vae/diffusion_pytorch_model.safetensors")
EDIT_STEPS, EDIT_CFG, EDIT_REF_EDGE = 30, 5.0, 1024  # the edit LoRA's settings (CFG 5; references drawn-size: engine)


def has_vae_encoder(vae_dir):
    """True when a vae/ folder holds the encoder too (its safetensors headers name encoder.* weights)."""
    import json as _json
    import struct
    for f in sorted(Path(vae_dir).glob("*.safetensors")) if vae_dir and Path(vae_dir).is_dir() else []:
        try:
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                if any(k.startswith("encoder.") for k in _json.loads(fh.read(n))):
                    return True
        except Exception:
            continue
    return False


def edit_files(weights=None, download=False):
    """(edit LoRA file, a vae/ folder with the encoder), or None when they aren't here and download is False. The
    MOSS-Image copy's own vae/ is used when it has the encoder."""
    from huggingface_hub import hf_hub_download
    try:
        lora = hf_hub_download(EDIT_LORA["repo"], EDIT_LORA["file"], local_files_only=not download)
        own = Path(weights) / "vae" if weights else None
        if own is not None and has_vae_encoder(own):
            return lora, str(own)
        got = [hf_hub_download(VAE_REPO, f, local_files_only=not download) for f in VAE_FILES]
        return lora, str(Path(got[0]).parent)
    except Exception:
        if download:
            raise
        return None


def vae_encoder_dir(weights=None, download=False):
    """🖼 A vae/ folder with FLUX.2's encoder (for image to image): the MOSS-Image copy's own, else OpenMOSS's
    (~170 MB, fetched once). None when it isn't here and download is False."""
    from huggingface_hub import hf_hub_download
    own = Path(weights) / "vae" if weights else None
    if own is not None and has_vae_encoder(own):
        return str(own)
    try:
        got = [hf_hub_download(VAE_REPO, f, local_files_only=not download) for f in VAE_FILES]
        return str(Path(got[0]).parent)
    except Exception:
        if download:
            raise
        return None


# sizes near one megapixel (the model's training size), multiples of 16
SIZES = [(1024, 1024), (896, 1152), (1152, 896), (832, 1216), (1216, 832), (768, 1344), (1344, 768), (768, 768)]


def installed():
    return PY.exists() and MARKER.exists() and MARKER.read_text().strip() == COMMIT and os.path.exists(os.path.realpath(PY))


def turbo_files(download=False):
    """Local paths of the turbo student and the destripe LoRA (None if not on this Mac and download is False)."""
    from huggingface_hub import hf_hub_download
    out = []
    for f in (STUDENT, DESTRIPE):
        try:
            out.append(hf_hub_download(f["repo"], f["file"], revision=f["revision"], local_files_only=not download))
        except Exception:
            if download:
                raise
            return None
    return out


def weights_dir(download=False):
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(REPO, revision=REVISION, allow_patterns=PATTERNS, local_files_only=not download)
    except Exception:
        if download:
            raise
        return None


class MossEngine(mlx_engine.MlxEngine):
    def __init__(self, emit, cancel_event, pause_event=None):
        super().__init__(emit, cancel_event, pause_event)
        self.python = PY
        self.worker_script = HERE / "moss_worker.py"

    def install(self):
        if not mlx_engine.supported():
            raise EngineError("MOSS-Image needs a Mac with Apple Silicon (M1 or newer).")
        if installed():
            return
        VENV.parent.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(VENV.parent).free / 2**30
        if free < INSTALL_GB + 1:
            raise EngineError(f"Installing MOSS-Image's engine needs about {INSTALL_GB:.0f} GB free; only {free:.1f} GB is free.")
        self.emit({"type": "status", "msg": "Installing MOSS-Image's engine (one time, a few minutes)…"})
        if VENV.exists():
            shutil.rmtree(VENV, ignore_errors=True)
        base = getattr(sys, "_base_executable", None) or sys.executable
        self._run([base, "-m", "venv", str(VENV)])
        self._run([str(PY), "-m", "pip", "install", "--upgrade", "pip"], quiet=True)
        self._run([str(PY), "-m", "pip", "install", SPEC])
        MARKER.write_text(COMMIT)
        self.emit({"type": "status", "msg": "MOSS-Image's engine installed"})

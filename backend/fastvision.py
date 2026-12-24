"""⚡ Fast vision: ✂ Cut out (BiRefNet), 🌊 depth (Depth Anything V2 Small) and 🔍 Real-ESRGAN upscaling through
fastforks (vendor/fastforks, Apache-2.0; https://github.com/kleinicke/fastforks): the same models and weights, run
faster: custom CUDA kernels on NVIDIA RTX 30 cards and newer (Protoart Studio PC), Metal / fp16 paths on Apple
silicon. Real-ESRGAN gives exactly the same pixels (checked in the tests); the others the same pictures within
rounding.

Only on a graphics chip (CUDA or Apple's MPS); on the CPU the app's own paths are used. Anything that goes wrong here
(no kernels for this card, a download that fails, an out-of-memory) turns that model off for the rest of the session
and the app's own path does the job: this is a speed-up, never a new way to fail.

Weights: BiRefNet lite and Depth Anything V2 Small download once (MIT / Apache-2.0, pinned by SHA-256 in fastforks'
cards) into ~/.protoartstudio/fastforks; Real-ESRGAN reuses the files the app already has. The kernel binaries (built
by fastforks from its Apache-2.0 sources) download the same way, by SHA-256, from Hugging Face (fastforks/kernel-libs).
"""
import os
import sys
from pathlib import Path

VENDOR = Path(__file__).resolve().parent / "vendor"
UPSCALERS = {  # the app's Real-ESRGAN ids -> fastforks' (the same networks and the same files)
    "realesrgan_x4plus": "realesrgan-x4plus",
    "realesrgan_x2plus": "realesrgan-x2plus",
    "realesrgan_anime6b": "realesrgan-x4plus-anime-6b",
    "realesr_general_x4v3": "realesr-general-x4v3",
}
MATTE_ID = "birefnet-lite"
DEPTH_ID = "depth-anything-v2-s"

enabled = True  # Settings → ⚡ Fast vision (bee_backend sets it)
_off = {}  # model id -> why it was turned off this session
_held = {}  # one model kept per kind ("matte", "depth", "upscale"): (id, weights, model)
last = {}  # kind -> the backend fastforks used (for the job's details / the tests)


def _prepare():
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    import paths
    os.environ.setdefault("FASTFORKS_CACHE", str(paths.HOME / "fastforks"))
    os.environ["FASTFORKS_COMMERCIAL_ONLY"] = "1"  # (only MIT / BSD / Apache weights; nothing non-commercial)
    try:  # Strict offline (Settings → Privacy): nothing downloads, the app's own paths are used
        import net
        if net.strict:
            os.environ["FASTFORKS_OFFLINE"] = "1"
        else:
            os.environ.pop("FASTFORKS_OFFLINE", None)
    except Exception:  # noqa: BLE001
        pass


def device():
    """'cuda' / 'mps' when there's a graphics chip to run on, else None (the app's own CPU paths are as quick)"""
    if not enabled or not (VENDOR / "fastforks" / "__init__.py").is_file():
        return None
    try:
        import platform_info
        d = platform_info.torch_device()
    except Exception:  # noqa: BLE001
        return None
    return d if d in ("cuda", "mps") else None


def usable(model_id):
    return device() is not None and model_id not in _off


def _turn_off(model_id, e):
    _off[model_id] = str(e)[:300]
    _held.clear()
    print(f"[fast vision] {model_id} off for this session (the app's own path is used): {e}", file=sys.stderr, flush=True)


def _load(kind, task, model_id, weights=None):
    held = _held.get(kind)
    if held and held[0] == model_id and held[1] == weights:
        return held[2]
    _held.pop(kind, None)
    _prepare()
    import importlib
    mod = importlib.import_module(f"fastforks.{task}")
    kw = {"device": device()}
    if weights:
        kw["weights"] = str(weights)
    import net
    opened = not net.strict and not net.is_online()
    if opened:  # (a first download of its weights or kernels: the connection opens for this load only)
        net.set_online(True)
    try:
        model = mod.load(model_id, **kw)
    finally:
        if opened:
            net.set_online(False)
    _held[kind] = (model_id, weights, model)
    return model


def free():
    _held.clear()


def matte(image):
    """✂ BiRefNet lite: float32 H × W in 0..1 (1 = the subject), or None (use the app's own)"""
    if not usable(MATTE_ID):
        return None
    try:
        import numpy as np
        r = _load("matte", "matting", MATTE_ID)(image.convert("RGB"))
        last["matte"] = str(getattr(r, "backend", ""))
        a = r.alpha.detach().float().cpu().numpy() if hasattr(r.alpha, "detach") else np.asarray(r.alpha, np.float32)
        return np.clip(a.reshape(image.height, image.width), 0, 1).astype(np.float32)
    except Exception as e:  # noqa: BLE001
        _turn_off(MATTE_ID, e)
        return None


def depth(image):
    """🌊 Depth Anything V2 Small: float32 H × W in 0..1, near = 1 (as the app's), or None"""
    if not usable(DEPTH_ID):
        return None
    try:
        import numpy as np
        r = _load("depth", "depth", DEPTH_ID)(image.convert("RGB"))
        last["depth"] = str(getattr(r, "backend", ""))
        d = r.inverse_depth
        d = d.detach().float().cpu().numpy() if hasattr(d, "detach") else np.asarray(d, np.float32)
        d = d.reshape(image.height, image.width)
        lo, hi = float(np.percentile(d, 0.5)), float(np.percentile(d, 99.5))
        return np.clip((d - lo) / max(1e-6, hi - lo), 0, 1).astype(np.float32)
    except Exception as e:  # noqa: BLE001
        _turn_off(DEPTH_ID, e)
        return None


def upscale(mid, image, weights, tile=512):
    """🔍 Real-ESRGAN (the app's file `weights`): PIL RGB at the model's own scale, or None"""
    ff = UPSCALERS.get(mid)
    if not ff or not usable(ff) or not weights or not Path(weights).is_file():
        return None
    try:
        import numpy as np
        from PIL import Image
        r = _load("upscale", "restoration", ff, weights)(image.convert("RGB"), tile=tile if max(image.size) > tile else None)
        last["upscale"] = str(getattr(r, "backend", ""))
        t = r.image.detach().float().clamp(0, 1).cpu().numpy() if hasattr(r.image, "detach") else np.asarray(r.image, np.float32)
        if t.ndim == 3 and t.shape[0] == 3:
            t = t.transpose(1, 2, 0)
        return Image.fromarray((t * 255.0).round().astype(np.uint8), "RGB")
    except Exception as e:  # noqa: BLE001
        _turn_off(ff, e)
        return None


def status():
    """What Settings shows: on / off, the device, and anything turned off this session"""
    return {"enabled": enabled, "device": device(), "off": dict(_off), "last": dict(last),
            "vendored": (VENDOR / "fastforks" / "__init__.py").is_file()}

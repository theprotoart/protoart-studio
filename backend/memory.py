"""🧠 One place that makes room in memory before a job (plan step 2).

The image engines keep their model in memory between jobs (that's what makes the next picture quick), and the
engines decide for themselves when to step aside for each other (engine.unload and friends). What none of them
saw: a job of Tools (remove, cut out, face swap, upscale…) starting while the fast engine still holds a 4-6 GB
model, which on an 8 GB Mac pushes macOS into swap for the whole job.

So before such a job, on Macs under 24 GB: when the free memory is under what the job needs, the engines this job
doesn't use stop, the biggest held model first, until there's room. The next picture reloads its model (seconds,
from the file cache) instead of every step of this job crawling through swap. What was freed goes into the job's
⏱ report.
"""
import time

import jobclock

# GB a job needs free to run without swapping (its own models and work, roughly; measured on an 8 GB M1)
NEEDS = {"heal": 1.5, "peel": 2.0, "cutout": 1.0, "papercut": 1.0, "harmonize": 2.5, "relight": 3.0,
         "faceswap": 3.0, "faceswap_faces": 1.0, "tiled_upscale": 2.5, "detail_upscale": 4.5, "postprocess": 2.0,
         "interrogate": 2.0, "enhance_prompt": 3.0, "find_text": 1.5, "find_words": 1.5, "vectorize": 0.5,
         "film": 0.5, "fx": 0.5, "make3d": 4.0}
# jobs that never use the Create image model held by PyTorch (it can go too when memory is short)
NO_IMAGE_MODEL = {"heal", "peel", "cutout", "papercut", "faceswap", "faceswap_faces", "interrogate", "find_text",
                  "find_words", "vectorize", "film", "fx", "make3d",
                  "detail_upscale"}  # (🧱 Z-Image Tile with an SD 1.5 model still loaded: a GPU timeout on 8 GB)
BIG_MAC_GB = 24


def _free_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / 1e9
    except Exception:  # noqa: BLE001
        return -1.0


def _total_gb():
    try:
        import psutil
        return psutil.virtual_memory().total / 1e9
    except Exception:  # noqa: BLE001
        return -1.0


def _alive(worker):
    p = getattr(worker, "proc", None)
    return p is not None and p.poll() is None


def make_room(eng, kind, free_gb=None, total_gb=None, settle=0.5):
    """Free what this job doesn't use until it has room. Returns the names of what was stopped."""
    need = NEEDS.get(kind)
    total = _total_gb() if total_gb is None else total_gb
    if eng is None or not need or total <= 0 or total >= BIG_MAC_GB:
        return []
    free = free_gb if free_gb is not None else _free_gb
    if total < 12:  # (8 GB Macs: macOS counts pages it would have to compress or swap out as "available", so a
        need *= 1.5  # job that just fits by that count still swapped; a face swap with 3 people went to ~100 GB of swap)
    have = free() if callable(free) else free
    if have < 0 or have >= need:
        return []
    freed = []
    # the fast engines' models first (FLUX / ERNIE / Z-Image 3-6 GB, SDXL 2-4 GB, MOSS), then PyTorch's image model
    for name, attr in (("the fast engine's model", "mlx"), ("the fast SDXL engine", "sdxl_mlx"),
                       ("MOSS-Image", "moss")):
        w = getattr(eng, attr, None)
        if w is not None and _alive(w):
            w.stop()
            freed.append(name)
            time.sleep(settle)  # macOS takes a moment to count the pages as free
            have = free() if callable(free) else have + 3.0
            if have >= need:
                break
    if have < need and kind in NO_IMAGE_MODEL and getattr(eng, "pipe", None) is not None:
        eng.unload(keep_mlx=True, keep_sdxl=True)
        freed.append("the Create image model")
    if freed:
        print(f"[memory] {kind}: needed {need:.1f} GB free, stopped {', '.join(freed)}", flush=True)
        jobclock.note({"type": "memory", "freed": freed})
    return freed


# ------------------------------------------------------------ 📐 the size that fits (plan step 3)
FIT_DEFAULTS = {  # pixels a picture can be drawn at without macOS swapping, before this Mac has measured its own
    "generate": ((12, 1_100_000), (24, 2_400_000)),
    "edit_words": ((12, 600_000), (24, 1_300_000)),
    # 🔍 Edit with words asked for detail (Sharp / Full size): drawn at the size asked; made smaller (and 🌾 Steppe)
    # only once this Mac's ⏱ reports show it swapping at that size
    "edit_words_hq": ((12, 2_400_000), (24, 4_200_000)),
    # MOSS-Image: not memory but time (each step ~35 s at 768 on an 8 GB Mac): past ~0.6 MP, half the size + Steppe
    "moss": ((16, 600_000), (24, 1_100_000)),
}


def _speed_lines():
    import json
    import paths
    try:
        lines = (paths.HOME / "logs" / "speed.jsonl").read_text().splitlines()
    except OSError:
        return []
    out = []
    for line in lines[-KEEP_FIT_LINES:]:
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def fit_size(width, height, fit, ram=None):
    """📐 (w, h) to draw a picture at so it has at most `fit` pixels (same shape, multiples of 16), on a Mac under
    24 GB; None when it already fits, or on a bigger Mac."""
    ram = _total_gb() if ram is None else ram
    if not (0 < ram < BIG_MAC_GB) or not fit or width * height <= fit:
        return None
    k = (fit / float(width * height)) ** 0.5
    return max(256, int(width * k) // 16 * 16), max(256, int(height * k) // 16 * 16)


DISK_LOW_GB = 8.0


def disk_low(free_gb=None, ram=None):
    """💽 The startup disk's free space in GB when it's too little for macOS to move memory to it (on a Mac under
    24 GB, where big pictures do that), else None. Seen on an 8 GB Mac: a chain of big Z-Image / MOSS pictures wrote
    30-200 GB of swap and the disk's free space fell from 11 GB to 1 GB."""
    ram = _total_gb() if ram is None else ram
    if not (0 < ram < BIG_MAC_GB):
        return None
    if free_gb is None:
        try:
            import shutil
            free_gb = shutil.disk_usage("/").free / 2**30
        except OSError:
            return None
    return round(free_gb, 1) if 0 <= free_gb < DISK_LOW_GB else None


KEEP_FIT_LINES = 2000
SWAPPED_MB = 500


def fits_px(model, kind="generate", ram=None, history=None, defaults=None):
    """The biggest picture (pixels) this model draws on this Mac without running out of memory: learned from the ⏱
    reports (the biggest size that didn't swap, below the smallest that did), else a safe default for the memory."""
    ram = _total_gb() if ram is None else ram
    big = 16_800_000
    default = big
    for limit, px in FIT_DEFAULTS.get(defaults or kind, FIT_DEFAULTS["generate"]):
        if 0 < ram < limit:
            default = px
            break
    rows = [r for r in (_speed_lines() if history is None else history)
            if r.get("model") == model and r.get("kind") == kind and r.get("width") and r.get("height")
            and r.get("swap_mb") is not None and r.get("ok", True)]
    if not rows:
        return default
    px = lambda r: int(r["width"]) * int(r["height"])  # noqa: E731
    bad = [px(r) for r in rows if r["swap_mb"] >= SWAPPED_MB]
    good = [px(r) for r in rows if r["swap_mb"] < SWAPPED_MB]
    if bad:
        low = min(bad)
        below = [g for g in good if g < low]
        return max(below) if below else int(low * 0.6)
    return max(default, max(good))

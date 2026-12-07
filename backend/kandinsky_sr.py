"""🎨 Kandinsky ImageSR 2.0 (Kandinsky Lab, MIT; 4B, one step per tile): an AI upscaler, ×2 or ×4, with a Creativity
setting (0 = stays closest to the picture, 8 = makes up the most detail). Offered in Enhance → ⏩ Instant beside SeedVR2.

It runs on the Apple GPU through vanch007's MLX port (mlx-kandinsky-imagesr-2, MIT, pinned), with vanch007's ready-made
4-bit build of the weights (~4.6 GB, downloaded once), in its own Python environment (~/.protoartstudio/venv-kandinsky)
so it can't disturb the fast engine's, and as a short-lived process (its memory back at once). It works in 1024-pixel
tiles of the result, blended at the seams: a ×4 of a 1024 picture is 25 tiles.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
_HOME = Path(os.environ.get("PROTOART_HOME") or (Path.home() / ".protoartstudio"))
VENV = _HOME / "venv-kandinsky"
PY = VENV / "bin" / "python"
RUNTIME_SHA = "6ff513b6c6193f9bc216d55ff8536a2199131146"
SPEC = f"https://github.com/vanch007/mlx-kandinsky-imagesr-2/archive/{RUNTIME_SHA}.zip"  # (no git needed)
REPO = "vanch007/Kandinsky-ImageSR-2.0-mlx-4bit"
REVISION = "ac6513cf1a97e2434bfdc55b047b68e0a97b5b6c"  # the one the Mac test used
DOWNLOAD_GB, INSTALL_GB = 4.6, 0.6
FACTORS = (2, 4)
TILE = 1024


class SrError(Exception):
    pass


def supported():
    import platform
    return sys.platform == "darwin" and platform.machine() == "arm64"


def installed():
    return PY.exists() and (VENV / ".protoart-installed").exists() and os.path.exists(os.path.realpath(PY))


def downloaded():
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(REPO, revision=REVISION, local_files_only=True)
        return True
    except Exception:  # noqa: BLE001
        return False


def plan(width, height, factor):
    """(the factor the model runs at, its tiles) for a picture asked `factor`× bigger: 1–2 → ×2, 3–4 → ×4 (then the
    result is resized to the size asked for)."""
    f = 2 if float(factor) <= 2 else 4
    out_w, out_h = width * f, height * f
    step = int(TILE * 0.75)  # (tiles overlap a quarter)
    tiles = max(1, -(-max(0, out_w - TILE) // step) + 1) * max(1, -(-max(0, out_h - TILE) // step) + 1)
    return f, tiles


def _python_for_venv():
    try:
        import mlx_engine
        if mlx_engine.PY.exists():
            return str(mlx_engine.PY)  # the fast engine's Python (3.10+, Apple Silicon)
    except Exception:  # noqa: BLE001
        pass
    return getattr(sys, "_base_executable", None) or sys.executable


def install(emit, cancel_event=None):
    """One-time: its own environment with the MLX runtime (needs the internet once)."""
    if installed():
        return
    if not supported():
        raise SrError("Kandinsky ImageSR needs a Mac with Apple Silicon (M1 or newer).")
    VENV.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(VENV.parent).free / 2**30
    if free < INSTALL_GB + 1:
        raise SrError(f"Setting up Kandinsky ImageSR needs about {INSTALL_GB + 1:.0f} GB free; only {free:.1f} GB is.")
    emit({"type": "status", "msg": "🎨 Setting up Kandinsky ImageSR (one time, a minute or two)…"})
    shutil.rmtree(VENV, ignore_errors=True)
    for cmd in ([_python_for_venv(), "-m", "venv", str(VENV)], [str(PY), "-m", "pip", "install", "-q", "--upgrade", "pip"],
                [str(PY), "-m", "pip", "install", "-q", SPEC]):
        p = subprocess.run(cmd, capture_output=True, text=True)
        if cancel_event is not None and cancel_event.is_set():
            raise SrError("stopped")
        if p.returncode:
            raise SrError("Kandinsky ImageSR couldn't be set up: " + (p.stderr or p.stdout).strip().splitlines()[-1][:200])
    (VENV / ".protoart-installed").write_text(SPEC)


_RUN = r'''
import json, sys, time
a = json.loads(sys.argv[1])
def say(**m): print(json.dumps(m), flush=True)
try:
    import mlx.core as mx
    from huggingface_hub import snapshot_download
    try:
        path = snapshot_download(a["repo"], revision=a.get("revision"), local_files_only=True)
    except Exception:
        say(type="status", msg="🎨 Downloading Kandinsky ImageSR (~4.6 GB, first time only)…")
        path = snapshot_download(a["repo"], revision=a.get("revision"))
    say(type="status", msg="🎨 Kandinsky ImageSR: getting ready…")
    from mlx_kandinsky_imagesr import KandinskyImageSRPipeline
    pipe = KandinskyImageSRPipeline.from_pretrained(path)
    mx.reset_peak_memory()
    started = time.time()
    say(type="status", msg=f"🎨 Kandinsky ImageSR: ×{a['factor']}, {a['tiles']} tile{'s' if a['tiles'] != 1 else ''}…")
    kw = {"creativity": int(a["creativity"])} if a.get("creativity") is not None else {}
    img = pipe(a["image"], upscale_factor=int(a["factor"]), tile_batch_size=1, **kw).images[0]
    img.save(a["out"])
    say(type="done", seconds=round(time.time() - started, 1), peak_gb=round(mx.get_peak_memory() / 1e9, 2),
        size=list(img.size), snapshot=path.rstrip("/").split("/")[-1])
except Exception as e:
    import traceback; traceback.print_exc()
    say(type="error", msg=f"{type(e).__name__}: {e}")
'''


def upscale(image, factor=4, creativity=4, emit=None, cancel_event=None, allow_download=True):
    """PIL picture -> (bigger PIL picture, info). ×1–2 runs at ×2, ×3–4 at ×4; then resized to exactly `factor`×."""
    from PIL import Image
    emit = emit or (lambda m: None)
    install(emit, cancel_event)
    if not downloaded() and not allow_download:
        raise SrError("offline: Kandinsky ImageSR isn't downloaded yet (~4.6 GB the first time)")
    w, h = image.size
    f, tiles = plan(w, h, factor)
    creativity = max(0, min(8, int(creativity if creativity is not None else 4)))
    env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="0" if allow_download else "1")
    with tempfile.TemporaryDirectory(prefix="protoart-ksr-") as tmp:
        src, out = Path(tmp) / "in.png", Path(tmp) / "out.png"
        image.convert("RGB").save(src)
        p = subprocess.Popen([str(PY), "-c", _RUN, json.dumps({"repo": REPO, "revision": REVISION, "image": str(src),
                                                               "out": str(out), "factor": f, "tiles": tiles,
                                                               "creativity": creativity})],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=tmp, env=env)
        tail, stop = [], threading.Event()

        def read_err():
            for line in p.stderr:
                tail.append(line.rstrip())
                del tail[:-30]
                print("[kandinsky]", line.rstrip(), file=sys.stderr, flush=True)

        def watch():  # tiles take a while each: Stop works between messages too
            while not stop.wait(0.5):
                if cancel_event is not None and cancel_event.is_set():
                    p.kill()
                    return

        threading.Thread(target=read_err, daemon=True).start()
        threading.Thread(target=watch, daemon=True).start()
        result, started = None, time.time()
        try:
            for line in p.stdout:
                try:
                    m = json.loads(line)
                except ValueError:
                    continue
                if m.get("type") == "status":
                    emit({"type": "status", "msg": m["msg"]})
                elif m.get("type") in ("done", "error"):
                    result = m
            p.wait()
        finally:
            stop.set()
        if cancel_event is not None and cancel_event.is_set():
            raise SrError("stopped")
        if not result or result.get("type") == "error":
            raise SrError((result or {}).get("msg") or "\n".join(tail[-4:]) or "Kandinsky ImageSR stopped")
        big = Image.open(out).convert("RGB")
        big.load()
    want = (round(w * float(factor)), round(h * float(factor)))
    if big.size != want:
        big = big.resize(want, Image.LANCZOS)
    print(f"[timing] Kandinsky ImageSR ×{f}: {time.time() - started:.0f}s, {tiles} tiles, peak {result.get('peak_gb')} GB, "
          f"snapshot {result.get('snapshot')}", flush=True)
    return big, {"factor_run": f, "tiles": tiles, "creativity": creativity, "seconds": result.get("seconds"),
                 "peak_gb": result.get("peak_gb")}

"""🖥 Protoart Studio PC: PyTorch for the NVIDIA card, installed the first time the app opens.

The PC package carries its own Python and every other library (packaging/build_pc_app.py), but not PyTorch: the CUDA
build is about 3 GB, so it is fetched once from PyTorch's own index into ~/.protoartstudio/pc-torch and put on the
path when the backend starts (add_to_path). Pinned to the version the Mac app is tested with."""
import json
import os
import subprocess
import sys
import time

import paths

TORCH = "torch==2.14.1"
TORCHVISION = "torchvision==0.29.1"
INDEX = "https://download.pytorch.org/whl/cu128"  # CUDA 12.8: GeForce 10-series (Pascal) up to the newest cards
DOWNLOAD_GB = 3.2


def folder():
    return paths.HOME / "pc-torch"


def add_to_path():
    """Called first thing on the PC: the installed PyTorch is importable from here on, in this process and in every
    helper process it starts (the PC's fast engine, pc_worker.py, and the others inherit PYTHONPATH)."""
    d = str(folder())
    if os.path.isdir(d) and d not in sys.path:
        sys.path.insert(0, d)
    parts = [p for p in (os.environ.get("PYTHONPATH") or "").split(os.pathsep) if p]
    if d not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([d] + parts)


def status():
    have = False
    try:
        import importlib.util
        have = importlib.util.find_spec("torch") is not None
    except Exception:  # noqa: BLE001
        pass
    rec = {}
    try:
        rec = json.loads((folder() / "protoart_install.json").read_text())
    except (OSError, ValueError):
        pass
    return {"torch": have, "installed": rec, "download_gb": DOWNLOAD_GB, "folder": str(folder())}


def install(on_event=lambda ev: None, cancel_event=None):
    """pip install the CUDA PyTorch into folder(), reporting pip's progress lines as status messages."""
    d = folder()
    d.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-input", "--upgrade",
           "--target", str(d), "--index-url", INDEX, TORCH, TORCHVISION, "--progress-bar", "off"]
    on_event({"type": "status", "msg": f"Setting up the NVIDIA engine (PyTorch, one time, about {DOWNLOAD_GB} GB)…"})
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, creationflags=flags)
    tail = []
    for line in p.stdout:
        line = line.rstrip()
        tail = (tail + [line])[-20:]
        if cancel_event is not None and cancel_event.is_set():
            p.kill()
            raise RuntimeError("cancelled")
        if line.startswith(("Collecting", "Downloading", "Installing", "Successfully")):
            on_event({"type": "status", "msg": "NVIDIA engine: " + line[:160]})
    if p.wait() != 0:
        raise RuntimeError("Couldn't install PyTorch: " + " / ".join(tail[-3:]))
    (d / "protoart_install.json").write_text(json.dumps({"torch": TORCH, "torchvision": TORCHVISION, "index": INDEX,
                                                         "when": time.strftime("%Y-%m-%d %H:%M:%S")}))
    add_to_path()
    return status()

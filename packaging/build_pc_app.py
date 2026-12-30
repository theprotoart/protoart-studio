#!/usr/bin/env python3
"""🖥 Build Protoart Studio PC (Windows, 64-bit, NVIDIA): dist/Protoart-Studio-PC-<version>.zip

Runs on a Mac, Linux or Windows computer with Python 3.12 and Node (no Windows needed): everything Windows-specific is
downloaded as ready-made Windows files, each checked by SHA-256:
  - Electron <version from app/package.json>, win32-x64 (from Electron's GitHub releases)
  - Python 3.12.7 for Windows (astral-sh/python-build-standalone, the same build family as the Mac app's)
  - the backend's libraries as Windows wheels (pip --platform win_amd64), at the versions in requirements.lock.txt
PyTorch is not inside: the CUDA build (~3 GB) is installed the first time the app opens (backend/pc_setup.py).

The result is a folder you unzip anywhere and start with "Protoart Studio PC.exe". (A signed installer comes later.)

Usage:  python3 packaging/build_pc_app.py            (downloads are kept in ~/.protoartstudio/build-cache-pc)
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = json.loads((ROOT / "app" / "package.json").read_text())["version"]
ELECTRON = json.loads((ROOT / "app" / "package.json").read_text())["devDependencies"]["electron"]
NAME = "Protoart Studio PC"
OUT = ROOT / "dist" / f"Protoart-Studio-PC-{VERSION}"
CACHE = Path(os.environ.get("PROTOART_HOME") or Path.home() / ".protoartstudio") / "build-cache-pc"

PY = {"url": "https://github.com/astral-sh/python-build-standalone/releases/download/20241016/"
             "cpython-3.12.7%2B20241016-x86_64-pc-windows-msvc-install_only.tar.gz",
      "sha256": "f05531bff16fa77b53be0776587b97b466070e768e6d5920894de988bdcd547a"}
ELECTRON_SHA = {"44.7.0": "eee30dc8fa1f5ea95490e59f44e46ea68dd24c6e93d22facf70fe5c2d4c2665c"}
# Not on the PC: PyTorch (installed on first run) and Mac-only libraries
SKIP = {"torch", "torchvision", "mlx", "mlx-metal", "mflux"}
EXTRA = ["colorama==0.4.6", "tzdata"]  # (Windows needs them: click's colours, time zones)
# 🖥 The PC runs every model through diffusers' own pipelines (FLUX 3, MiniMax-H3, Krea 2, Qwen-Image 2.1, LTX-2.3…),
# which need a newer diffusers than the Mac's pinned commit (the Mac runs most of them with MLX instead): these pins
# replace the lock file's for the PC.
PC_PINS = {"diffusers": "diffusers==0.43.0", "transformers": "transformers==5.27.1", "huggingface_hub": "huggingface_hub==2.7.0",
           "hf_xet": "hf-xet==1.8.2", "kernels": "kernels==0.19.3", "tomlkit": "tomlkit==0.15.3"}


def step(t):
    print(f"\n== {t}", flush=True)


def fail(t):
    print(f"\nStopped: {t}", flush=True)
    sys.exit(1)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url, name, want):
    CACHE.mkdir(parents=True, exist_ok=True)
    dest = CACHE / name
    if not dest.exists() or sha256(dest) != want:
        print(f"Downloading {name}…", flush=True)
        part = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ProtoartStudio-build"})) as r, \
                open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        part.replace(dest)
    if sha256(dest) != want:
        dest.unlink()
        fail(f"{name} didn't match its checksum (deleted; run again).")
    return dest


def requirements():
    """The lock file's pins for the PC: no PyTorch, no git URLs (those are built as wheels separately)."""
    pins, git = [], []
    for line in (ROOT / "backend" / "requirements.lock.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        name = re.split(r"[=<>!~ @]", line)[0].strip().lower().replace("-", "_")
        if name in PC_PINS:
            continue
        if " @ git+" in line:
            git.append(line)
            continue
        if name not in SKIP:
            pins.append(line)
    return pins + EXTRA + list(PC_PINS.values()), git


def main():
    if ELECTRON not in ELECTRON_SHA:
        fail(f"no checksum recorded for Electron {ELECTRON}: add it to ELECTRON_SHA (from its SHASUMS256.txt).")
    step(f"Protoart Studio PC {VERSION} (Electron {ELECTRON}, Python 3.12.7)")
    if OUT.exists():
        shutil.rmtree(OUT)
    res = OUT / "resources"

    step("1/6 Electron for Windows")
    ez = fetch(f"https://github.com/electron/electron/releases/download/v{ELECTRON}/electron-v{ELECTRON}-win32-x64.zip",
               f"electron-v{ELECTRON}-win32-x64.zip", ELECTRON_SHA[ELECTRON])
    with zipfile.ZipFile(ez) as z:
        z.extractall(OUT)
    (OUT / "electron.exe").rename(OUT / f"{NAME}.exe")
    for f in ("default_app.asar",):
        p = res / f
        if p.exists():
            p.unlink()

    step("2/6 Python 3.12.7 for Windows")
    pt = fetch(PY["url"], "cpython-3.12.7-x86_64-pc-windows-msvc.tar.gz", PY["sha256"])
    with tarfile.open(pt) as t:
        t.extractall(res, filter="data")  # → resources/python/python.exe
    if not (res / "python" / "python.exe").exists():
        fail("python.exe isn't where the app looks for it (resources/python/python.exe).")

    step("3/6 Libraries (Windows wheels)")
    pins, git = requirements()
    site = res / "python" / "Lib" / "site-packages"
    wheels = CACHE / "git-wheels"
    shutil.rmtree(wheels, ignore_errors=True)  # (fresh each build: only this build's versions; pip's own cache keeps the downloads)
    shutil.rmtree(CACHE / "win-wheels", ignore_errors=True)
    wheels.mkdir(parents=True, exist_ok=True)
    for g in git:  # diffusers / refiners at their pinned commits: pure Python, so the wheel built here is the same
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "-q", "-w", str(wheels), g.split(" @ ", 1)[1]],
                       check=True)
    win = CACHE / "win-wheels"
    win.mkdir(parents=True, exist_ok=True)
    plat = ["--platform", "win_amd64", "--python-version", "3.12", "--implementation", "cp", "--only-binary=:all:"]
    for pin in pins:  # a Windows wheel each; a package published only as source must be pure Python: built here
        r = subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "--disable-pip-version-check",
                            "-d", str(win), *plat, pin], capture_output=True, text=True)
        if r.returncode != 0:
            before = set(wheels.glob("*.whl"))
            subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "-q", "-w", str(wheels), pin], check=True)
            made = set(wheels.glob("*.whl")) - before
            if any(not w.name.endswith("-none-any.whl") for w in made):
                fail(f"{pin} has no Windows wheel and isn't pure Python.")
            print(f"  {pin}: built from source (pure Python)")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--disable-pip-version-check", "--target",
                    str(site), *plat, *[str(w) for w in sorted(win.glob("*.whl"))],
                    *[str(w) for w in sorted(wheels.glob("*.whl"))]], check=True)
    for f in site.glob("*.dist-info/direct_url.json"):  # (they'd record this computer's download folder)
        f.unlink()

    step("4/6 The app and its engine")
    app = res / "app"
    (app / "node_modules" / "vue" / "dist").mkdir(parents=True)
    for f in ("main.js", "phone_server.js", "preload.js", "package.json", "update_key.pub"):
        if (ROOT / "app" / f).exists():
            shutil.copy2(ROOT / "app" / f, app / f)
    pj = json.loads((app / "package.json").read_text())
    pj["productName"] = NAME
    pj["description"] = "Local image generation on Windows with an NVIDIA graphics card."
    (app / "package.json").write_text(json.dumps(pj, indent=2))
    shutil.copytree(ROOT / "app" / "renderer", app / "renderer")
    if (ROOT / "app" / "build").exists():
        shutil.copytree(ROOT / "app" / "build", app / "build")
    vue = ROOT / "app" / "node_modules" / "vue" / "dist"
    if not (vue / "vue.global.prod.js").exists():
        fail("Vue is missing from app/node_modules: run setup once (npm install in app/).")
    for f in ("vue.global.prod.js", "vue.runtime.global.prod.js"):
        shutil.copy2(vue / f, app / "node_modules" / "vue" / "dist" / f)
    subprocess.run(["node", str(ROOT / "packaging" / "precompile_template.js"), str(app / "renderer")], check=True)
    ignore = shutil.ignore_patterns(".venv", ".venv-mlx", "tests", "__pycache__", "*.pyc", "*.bak", "bench_*.py")
    shutil.copytree(ROOT / "backend", res / "backend", ignore=ignore)

    step("5/6 Checks")
    home = str(Path.home())  # (/Users/<name> or C:\\Users\\<name>: a plain /root is in libraries' own text)
    leaks = [str(p) for p in res.rglob("*") if len(Path(home).parts) >= 3 and p.suffix in (".py", ".json", ".js", ".html", ".txt", ".pth")
             and p.is_file() and home in p.read_text(errors="ignore")]
    if leaks:
        fail("these files mention your home folder (username): " + ", ".join(leaks[:5]))
    for must in (f"{NAME}.exe", "resources/python/python.exe", "resources/backend/bee_backend.py",
                 "resources/app/main.js", "resources/backend/pc_setup.py"):
        if not (OUT / must).exists():
            fail(f"{must} is missing from the build.")
    (OUT / "READ ME FIRST.txt").write_text(
        f"Protoart Studio PC {VERSION}\r\n\r\n"
        f"1. Unzip this folder anywhere (for example Documents), not inside Program Files.\r\n"
        f"2. Open \"{NAME}.exe\". Windows may say it protected your PC: More info → Run anyway (the app isn't signed yet).\r\n"
        f"3. The first time, press \"Set it up now\": the NVIDIA engine (about 3 GB) is downloaded once.\r\n\r\n"
        f"Needs Windows 10 or 11 (64-bit) and an NVIDIA graphics card (GeForce GTX 10-series or newer) with an "
        f"up-to-date driver. Models are downloaded when you first use them.\r\n", encoding="utf-8")

    shutil.copy2(ROOT / "packaging" / "PC_TESTING.txt", OUT / "TESTING (for testers).txt")
    step("6/6 Zip")
    zpath = OUT.parent / f"{OUT.name}.zip"
    if zpath.exists():
        zpath.unlink()
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(OUT.rglob("*")):
            z.write(p, Path(OUT.name) / p.relative_to(OUT))
    digest = sha256(zpath)
    Path(str(zpath) + ".sha256").write_text(f"{digest}  {zpath.name}\n")
    print(f"\nDone: {zpath} ({zpath.stat().st_size / 1e6:.0f} MB)\nSHA-256 {digest}")


if __name__ == "__main__":
    main()

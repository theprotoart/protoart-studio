"""Copy the parts of fastforks-core that Protoart Studio uses into backend/vendor/fastforks.

fastforks (https://github.com/kleinicke/fastforks, Apache-2.0) runs published vision models faster (custom CUDA
kernels on NVIDIA RTX 30 and newer, Metal / MLX on Apple silicon) with the same weights. Its wheel also carries model
code under other licences (SAM License, DINOv3, Sapiens2, VGGT…), so the wheel itself is never shipped: only the
core, the kernel sources and the model families below, each checked to be MIT, BSD or Apache, are copied.

    python3 packaging/vendor_fastforks.py path/to/fastforks_core-0.5.0-py3-none-any.whl

Kept families: matting/birefnet (✂ Cut out), depth/depth_anything_v2 (🌊 depth), restoration/realesrgan and
restoration/compact (🔍 upscaling). Kernel binaries are not in the wheel: fastforks downloads them by SHA-256 from
Hugging Face (fastforks/kernel-libs) the first time, like model weights.
"""
import hashlib
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "backend" / "vendor" / "fastforks"
WHEEL_NAME = "fastforks_core-0.5.0-py3-none-any.whl"
WHEEL_SHA256 = "7d03e9b2b7a5d8f4fed6d053a6320a2cc54e2cf720fc1f691fbc243d3901eaee"
KEEP_TASKS = {"matting": ["birefnet"], "depth": ["depth_anything_v2"], "restoration": ["realesrgan", "compact"]}
SHARED_DIRS = ["cnn_kernels", "cspnext", "deform_conv", "depth_anything_v2", "swin_v1", "swin_sr", "timm_blocks"]
PERMISSIVE = re.compile(r"MIT License|Apache License|BSD \d-Clause|BSD-\d-Clause|Redistribution and use in source and "
                        r"binary forms|Permission is hereby granted, free of charge", re.I)


def licence_ok(folder):
    files = sorted(folder.glob("LICENSE*"))
    if not files:
        return True  # (fastforks' own code: the package's Apache-2.0)
    return all(PERMISSIVE.search(f.read_text(errors="ignore")[:4000]) for f in files)


def main(wheel):
    wheel = Path(wheel)
    sha = hashlib.sha256(wheel.read_bytes()).hexdigest()
    print("wheel sha256:", sha)
    if WHEEL_SHA256 and sha != WHEEL_SHA256:
        sys.exit("that isn't the pinned fastforks-core wheel")
    tmp = ROOT / "build" / "fastforks_unpack"
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(wheel) as z:
        z.extractall(tmp)
    src = tmp / "fastforks"
    shutil.rmtree(DEST, ignore_errors=True)
    DEST.mkdir(parents=True)
    for name in ("__init__.py", "__main__.py", "py.typed"):  # the package's own top level (not sam3d.py: Meta's SAM 3D)
        shutil.copy2(src / name, DEST / name)
    for d in ("_core", "_optimize", "kernels"):  # (not compat/: drop-in wrappers for other node packs)
        if (src / d).is_dir():
            shutil.copytree(src / d, DEST / d)
    # kernels: every library must be permissive (its meta / manifest says so)
    for lib in sorted((DEST / "kernels").iterdir()):
        if lib.is_dir():
            meta = " ".join(p.read_text(errors="ignore") for p in lib.glob("*.toml"))
            m = re.search(r'licence\s*=\s*"([^"]+)"', meta)
            if m and not re.search(r"MIT|Apache|BSD", m.group(1)):
                shutil.rmtree(lib)
                print("dropped kernel library", lib.name, m.group(1))
    shared = DEST / "shared"
    shared.mkdir()
    for f in (src / "shared").iterdir():
        if f.is_file() and "sapiens" not in f.name:  # (Sapiens2 ports: not used here, and kept apart from its licence)
            shutil.copy2(f, shared / f.name)
    shutil.rmtree(DEST / "kernels" / "sapiens2_ops", ignore_errors=True)
    for d in SHARED_DIRS:
        if (src / "shared" / d).is_dir():
            if not licence_ok(src / "shared" / d):
                sys.exit(f"shared/{d} isn't MIT / BSD / Apache")
            shutil.copytree(src / "shared" / d, shared / d)
    for task, families in KEEP_TASKS.items():
        (DEST / task / "models").mkdir(parents=True)
        for f in (src / task).iterdir():
            if f.is_file():
                shutil.copy2(f, DEST / task / f.name)
        if (src / task / "models" / "__init__.py").is_file():
            shutil.copy2(src / task / "models" / "__init__.py", DEST / task / "models" / "__init__.py")
        for fam in families:
            folder = src / task / "models" / fam
            if not licence_ok(folder):
                sys.exit(f"{task}/{fam} isn't MIT / BSD / Apache")
            shutil.copytree(folder, DEST / task / "models" / fam)
    # no installed distribution: the version comes from here, not importlib.metadata
    init = DEST / "__init__.py"
    t = init.read_text()
    t = t.replace('__version__ = importlib.metadata.version("fastforks-core")', '__version__ = "0.5.0"  # (vendored)')
    init.write_text(t)
    cards = DEST / "_core" / "cards.py"
    c = cards.read_text()
    assert 'RELEASE = importlib.metadata.version("fastforks-core")' in c
    cards.write_text(c.replace('RELEASE = importlib.metadata.version("fastforks-core")', 'RELEASE = "0.5.0"  # (vendored)'))
    # platformdirs isn't one of the app's packages: the app always sets FASTFORKS_CACHE (fastvision.py)
    files = DEST / "_core" / "files.py"
    f = files.read_text()
    assert "import platformdirs\n" in f and 'Path(platformdirs.user_cache_dir("fastforks"))' in f
    f = f.replace("import platformdirs\n", "try:\n    import platformdirs\nexcept ImportError:  # (vendored: the app sets FASTFORKS_CACHE)\n    platformdirs = None\n", 1)
    f = f.replace('Path(platformdirs.user_cache_dir("fastforks"))',
                  '(Path(platformdirs.user_cache_dir("fastforks")) if platformdirs else Path.home() / ".cache" / "fastforks")')
    files.write_text(f)
    lic = tmp / "fastforks_core-0.5.0.dist-info" / "licenses"
    for name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        if (lic / name).is_file():
            shutil.copy2(lic / name, DEST / name)
    (DEST / "VENDORED.txt").write_text(
        f"fastforks-core 0.5.0 (wheel sha256 {sha}), a subset copied by packaging/vendor_fastforks.py:\n"
        f"core, kernels (sources only), shared {', '.join(SHARED_DIRS)}, "
        + ", ".join(f"{t}/{'+'.join(f)}" for t, f in KEEP_TASKS.items())
        + ".\nApache-2.0 (LICENSE); each kept model folder has its upstream licence (MIT / BSD / Apache).\n")
    for p in DEST.rglob("__pycache__"):
        shutil.rmtree(p, ignore_errors=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print("vendored into", DEST, sum(f.stat().st_size for f in DEST.rglob("*") if f.is_file()) // 1024, "KB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else WHEEL_NAME)

"""🖥 Protoart Studio PC: LoRA training for the newer models (FLUX.2 Klein, FLUX 3 Klein, Z-Image, ERNIE, Qwen-Image 2.1,
Krea 2, MOSS-Image, Ideogram 4) on the NVIDIA card, with Ostris's AI Toolkit (MIT: github.com/ostris/ai-toolkit) in
place of the Mac's MLX trainer (mlx_train.py).

AI Toolkit pins its own diffusers / transformers / PyTorch, so it lives in its own Python environment
(~/.protoartstudio/venv-aitk), set up the first time you train: its code at a pinned commit (a GitHub archive, no git
needed), PyTorch for CUDA, then its requirements (git+ requirements are fetched as archives too). The Train tab's
pictures and captions are written to a folder, a job file (YAML) is written for the model's AI Toolkit "arch", and
`run.py` runs it; its progress lines become the Train tab's progress, and the finished LoRA goes to your LoRA folder.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import paths

AITK = {"repo": "ostris/ai-toolkit", "commit": "6eb28f05499e115caab83de46e65756d60bd3c00"}
TORCH = ["torch==2.14.1", "torchvision==0.29.1"]
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"

# the app's model family (and size) -> AI Toolkit's arch and the base model it trains on (LoRAs trained on the full
# "Base" models work on the quick distilled ones too, as with the Mac's trainer)
ARCHS = {
    "flux2_4b": ("flux2_klein_4b", "black-forest-labs/FLUX.2-klein-base-4B"),
    "flux2_9b": ("flux2_klein_9b", "black-forest-labs/FLUX.2-klein-base-9B"),
    "flux3": ("flux3", "black-forest-labs/flux-3-image-klein-base"),
    "zimage": ("zimage", "Tongyi-MAI/Z-Image-Turbo"),
    "ernie": ("ernie_image", "baidu/ERNIE-Image-Turbo"),
    "qwen21": ("qwen_image_2", "Qwen/Qwen-Image-2.1"),
    "krea2": ("krea2", "krea/Krea-2-Raw"),
    "moss": ("moss_image", "OpenMOSS-Team/MOSS-Image-Base"),
    "ideogram4": ("ideogram4", "ideogram-ai/ideogram-4-fp8"),
}


class TrainError(Exception):
    pass


class Cancelled(Exception):
    pass


def home():
    return paths.HOME / "ai-toolkit"


def venv():
    return paths.HOME / "venv-aitk"


def python():
    v = venv()
    return v / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _marker():
    return venv() / ".protoart-aitk"


def installed():
    try:
        return _marker().read_text().strip() == AITK["commit"] and python().exists() and (home() / "run.py").exists()
    except OSError:
        return False


def arch_for(spec):
    """(arch, base repo) for this model, or None if AI Toolkit can't train it."""
    fam = spec.get("family")
    if fam == "flux2":
        key = "flux2_9b" if "9b" in str(spec.get("mlx_base") or "") else "flux2_4b"
    else:
        key = fam
    return ARCHS.get(key)


def _env():
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0")
    env.pop("PYTHONPATH", None)  # (the app's own libraries stay out of AI Toolkit's environment)
    env.pop("PYTHONHOME", None)
    return env


def _run(cmd, emit, cancel_event, label, cwd=None):
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                         errors="replace", env=_env(), cwd=cwd, creationflags=flags)
    tail, last = [], 0.0
    for line in p.stdout:
        line = line.rstrip()
        tail = (tail + [line])[-30:]
        print("[aitk]", line, file=sys.stderr, flush=True)
        if cancel_event is not None and cancel_event.is_set():
            p.kill()
            raise Cancelled()
        if line.startswith(("Collecting", "Downloading", "Installing")) and time.time() - last > 1.5:
            emit({"type": "status", "msg": f"{label}: {line[:120]}"})
            last = time.time()
    if p.wait() != 0:
        raise TrainError(f"{label} didn't finish: " + " / ".join(tail[-4:]))


def _requirements(src):
    """AI Toolkit's requirements with git+ lines as GitHub archives (no git needed on the PC) and without PyTorch
    (installed first, for CUDA)."""
    out = []
    for name in ("requirements_base.txt", "requirements.txt"):
        f = src / name
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            line = line.split("#")[0].strip()
            if not line or line.startswith("-r"):
                continue
            m = re.match(r"git\+https://github\.com/([^/]+/[^@/]+?)(?:\.git)?@([0-9a-f]{7,40})", line)
            if m:
                pkg = m.group(1).split("/")[1]
                out.append(f"{pkg} @ https://github.com/{m.group(1)}/archive/{m.group(2)}.zip")
                continue
            if line.startswith("git+"):
                continue
            if re.split(r"[=<>!~ ]", line)[0].lower() in ("torch", "torchvision", "torchaudio"):
                continue
            out.append(line)
    return out


def install(emit, cancel_event=None):
    """AI Toolkit at its pinned commit, in its own Python environment (once; a few GB)."""
    if installed():
        return
    emit({"type": "status", "msg": "Setting up the LoRA trainer for the newer models (one time, about 6 GB)…"})
    h = home()
    if not (h / "run.py").exists():
        url = f"https://github.com/{AITK['repo']}/archive/{AITK['commit']}.zip"
        z = paths.HOME / "tmp" / "ai-toolkit.zip"
        z.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ProtoartStudio"}), timeout=120) as r, \
                open(z, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        tmp = paths.HOME / "tmp" / "ai-toolkit-src"
        with zipfile.ZipFile(z) as zf:
            zf.extractall(tmp)
        top = next(p for p in tmp.iterdir() if p.is_dir())
        if h.exists():
            shutil.move(str(h), str(h) + f".old-{int(time.time())}")  # (never deleted: kept beside)
        shutil.move(str(top), str(h))
        z.unlink(missing_ok=True)
    if not python().exists():
        _run([sys.executable, "-m", "venv", str(venv())], emit, cancel_event, "Making the trainer's Python")
    py = str(python())
    _run([py, "-m", "pip", "install", "--upgrade", "pip"], emit, cancel_event, "Updating pip")
    _run([py, "-m", "pip", "install", *TORCH, "--index-url", TORCH_INDEX], emit, cancel_event,
         "Installing PyTorch for the trainer")
    req = h / "protoart-requirements.txt"
    req.write_text("\n".join(_requirements(h)) + "\n")
    _run([py, "-m", "pip", "install", "-r", str(req)], emit, cancel_event, "Installing the trainer")
    _marker().write_text(AITK["commit"])


def job_config(name, arch, base, folder, out_dir, steps, lr, rank, res, trigger):
    """AI Toolkit's job (as JSON, which its YAML reader accepts) for one LoRA."""
    return {"job": "extension", "config": {"name": name, "process": [{
        "type": "sd_trainer", "training_folder": str(out_dir), "device": "cuda:0", "trigger_word": trigger or None,
        "network": {"type": "lora", "linear": int(rank), "linear_alpha": int(rank)},
        "save": {"dtype": "float16", "save_every": max(50, int(steps) // 4), "max_step_saves_to_keep": 2},
        "datasets": [{"folder_path": str(folder), "caption_ext": "txt", "caption_dropout_rate": 0.05,
                      "cache_latents_to_disk": True, "resolution": [int(res)]}],
        "train": {"batch_size": 1, "steps": int(steps), "gradient_accumulation": 1, "train_unet": True,
                  "train_text_encoder": False, "gradient_checkpointing": True, "noise_scheduler": "flowmatch",
                  "optimizer": "adamw8bit", "lr": float(lr), "dtype": "bf16", "cache_text_embeddings": True,
                  "disable_sampling": True},
        "model": {"name_or_path": base, "arch": arch, "quantize": True, "quantize_te": True, "low_vram": True},
    }]}, "meta": {"name": name, "version": "1.0", "made_by": "Protoart Studio PC"}}


STEP_RE = re.compile(r"(\d+)/(\d+) \[")


def train(spec, items, caption_for, args, name, final_path, emit, cancel_event=None):
    a = arch_for(spec)
    if not a:
        raise TrainError(f"LoRA training for {spec['label'].split(' · ')[0]} isn't on Protoart Studio PC yet.")
    arch, base = a
    install(emit, cancel_event)
    trigger = (args.get("trigger") or "").strip()
    steps = int(args.get("steps") or 1000)
    lr = float(args.get("lr") or 1e-4)
    rank = int(args.get("rank") or 16)
    res = int(args.get("resolution") or 1024)
    work = paths.HOME / "train_work" / "aitk" / name
    if work.exists():
        shutil.move(str(work), str(work) + f".old-{int(time.time())}")
    data = work / "dataset"
    data.mkdir(parents=True)
    from PIL import Image
    for i, it in enumerate(items):  # the pictures (as PNG) and their captions, side by side as AI Toolkit reads them
        stem = f"{i:04d}"
        Image.open(it["path"]).convert("RGB").save(data / f"{stem}.png")
        (data / f"{stem}.txt").write_text(caption_for(it, trigger), encoding="utf-8")
    out_dir = work / "output"
    cfg = work / "job.yaml"
    cfg.write_text(json.dumps(job_config(name, arch, base, data, out_dir, steps, lr, rank, res, trigger), indent=1))
    emit({"type": "status", "msg": f"Training {name} on the graphics card (AI Toolkit, {arch}); the first time it "
                                   "downloads the base model…"})
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    p = subprocess.Popen([str(python()), "run.py", str(cfg)], cwd=str(home()), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=_env(),
                         creationflags=flags)
    started, tail, buf = time.time(), [], ""
    while True:
        ch = p.stdout.read(1)
        if not ch:
            break
        if ch in "\r\n":
            line, buf = buf, ""
            if not line.strip():
                continue
            tail = (tail + [line])[-30:]
            m = STEP_RE.search(line)
            if m and int(m.group(2)) == steps:
                emit({"type": "progress", "image": 1, "images": 1, "step": int(m.group(1)), "steps": steps})
            else:
                print("[aitk]", line, file=sys.stderr, flush=True)
        else:
            buf += ch
        if cancel_event is not None and cancel_event.is_set():
            p.kill()
            raise Cancelled()
    if p.wait() != 0:
        raise TrainError("The trainer stopped: " + " / ".join(tail[-4:]))
    made = sorted((out_dir / name).glob(f"{name}*.safetensors"), key=lambda f: f.stat().st_mtime)
    if not made:
        raise TrainError("The trainer finished but no LoRA file was found (see Settings → Backend log).")
    Path(final_path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(made[-1], final_path)
    return {"path": str(final_path), "name": name, "steps": steps, "seconds": round(time.time() - started),
            "checkpoints": [str(f) for f in made[:-1]], "trainer": "AI Toolkit"}

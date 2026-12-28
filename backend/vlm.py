"""Image → prompt with a modern vision model: Qwen3.5 4B (Apache-2.0, image + text) on the Apple GPU through
mlx-vlm. It looks at the picture and writes a detailed, natural-language prompt (subject, clothing, pose, setting,
light, colours, framing, style): what FLUX, FLUX.2 and ERNIE read best.

It runs in its own Python environment (~/.protoartstudio/venv-vlm, installed once) so its libraries can never
disturb the fast engine's, and as a short-lived process (vlm_worker.py) that exits after each picture, so its
~3 GB of memory is given back straight away (it matters on 8 GB Macs).

🧠 Macs with 16 GB or more can pick a bigger reader instead (Settings → Options → Pictures are read by): Inkling 2 Mini
by Thinking Machines (Apache-2.0; 26B, 3.4B active per word), in a community MLX build sized to the Mac: 2-bit
(~10 GB) under 32 GB, 4-bit (~16.5 GB) from 32 GB. It needs a newer mlx-vlm than Qwen's, so it gets its own
environment (venv-vlm-inkling): Qwen's can never be broken by it. Everything that uses the picture reader (Describe,
✨ Enhance on Automatic, layout planning, Chain's 📝 Describe) uses the chosen one.
"""
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
_HOME = Path(os.environ.get("PROTOART_HOME") or (Path.home() / ".protoartstudio"))
VENV = _HOME / "venv-vlm"
PY = VENV / "bin" / "python"
MARKER = VENV / ".protoart-installed"
SPEC = "mlx-vlm==0.7.4"   # exact tested version
INSTALL_GB = 1.5

REPO = "mlx-community/Qwen3.5-4B-MLX-4bit"
REVISION = "32f3e8ecf65426fc3306969496342d504bfa13f3"   # pinned: the files can't change under us
DOWNLOAD_GB = 3.1
LABEL = "Qwen3.5 4B"

# 🧠 the bigger reader (16 GB+ Macs). Pinned versions: check for newer builds now and then.
BIG = {
    "id": "inkling", "label": "Inkling 2 Mini", "min_ram": 16,
    "venv": _HOME / "venv-vlm-inkling", "spec": "mlx-vlm==0.8.2", "install_gb": 2.5,
    "variants": [  # (smallest Mac memory in GB, repo, revision, download GB)
        (32, "VisualInference/Inkling-2-Mini-MLX-4bit", "443e30e1ddbb05b711975a6b549ffe209755edc6", 16.5),
        (16, "VisualInference/Inkling-2-Mini-MLX-2bit", "7c24e179b60b7fbf2834ec09b6ffbe64765b754d", 10.4),
    ],
    # answer straight away (no reasoning), and read long prompts in 256-token bites (keeps the peak memory low)
    "template_kw": {"reasoning_effort": "none"},
    "gen_kw": {"prefill_step_size": 256, "skip_special_tokens": True},
}
# 🔬 the small readers: VisionPsy2 by Tether AI Research (tether-ai-research/qvac-visionpsy2; Apache 2.0, "for research
# and educational purposes" in its README), fine-tuned from Qwen3.5-0.8B and the same architecture (qwen3_5), so the
# Qwen reader's own environment (mlx-vlm 0.7.4) reads its BF16 files as they are: no llama.cpp, nothing extra to
# install. 850M: the best of the two; 490M: pruned, the quickest. Non-thinking mode, the picture before the words (as
# its README says). Revision "main": not pinned yet (check the commit and pin it).
SMALL = {
    "visionpsy2": {"label": "VisionPsy2 850M", "repo": "qvac/VisionPsy2-850M", "gb": 1.8},
    "visionpsy2_490": {"label": "VisionPsy2 490M", "repo": "qvac/VisionPsy2-490M", "gb": 1.0},
    # 🌙 Moondream 2 (vikhyatk, Apache-2.0; 1.9B), as Draw Things offers it: its 2025-06-21 release (a tag on the repo,
    # so the files can't change), which mlx-vlm 0.7.4 reads as it is (its "moondream1" config → mlx-vlm's moondream2;
    # the tokenizer comes from moondream/starmie-v1). A plain prompt, no chat template switches.
    "moondream2": {"label": "Moondream 2", "repo": "vikhyatk/moondream2", "revision": "2025-06-21", "gb": 3.9, "template": {}},
}
SMALL_REVISION = "main"
SMALL_TEMPLATE = {"enable_thinking": False}
CHOICE_FILE = _HOME / "picture_reader.json"

STYLES = {
    # for FLUX / FLUX.2 / ERNIE / SDXL: one rich paragraph
    "natural": ("Describe this image as a prompt for an AI image generator. Write one detailed paragraph of plain "
                "sentences covering: the main subject (who or what, appearance, clothing, pose, expression), what "
                "they are doing, the setting and background, the lighting, the main colours, the camera angle and "
                "framing, and the art style or medium (photo, painting, anime, 3D render…). Mention any visible text "
                "in quotes. Do not start with 'This image' or 'The image'. No lists, no headings, no preamble."),
    # shorter, for quick ideas
    "short": ("Describe this image as a short prompt for an AI image generator: one or two sentences with the "
              "subject, setting, lighting and style. Do not start with 'This image'. No preamble."),
    # 🎨 Style transfer: only the look, never the subject (the edit model is told what to copy, in words)
    "style": ("Describe only the visual style of this image, not what it shows, so an artist could redraw a different "
              "picture in exactly this style. Start with the medium (for example digital illustration, anime cel "
              "shading, oil painting, ink drawing, watercolour, 3D render, stop-motion clay, vintage photo). Then: whether it is flat or "
              "three-dimensional, the materials and surface texture, how shapes and faces are sculpted, simplified or "
              "exaggerated, the line or brushwork, the lighting, the colour palette, depth of field and the finish. "
              "One paragraph under 80 words. Never name the people, characters, artists, studios or brands. No "
              "preamble."),
    # 🕶 Person swaps: what the NEW person has on their face and skin (so glasses aren't invented and vitiligo,
    # freckles or tattoos aren't lost) -> read by person_swap.read_marks
    "marks": ("Look closely at the main person in this photo. Answer in exactly this form: 'Glasses: yes, <what "
              "they look like>' or 'Glasses: no' (sunglasses count as yes; only say yes if they clearly wear them). "
              "Then 'Skin: ' and every visible skin marking with where it is: vitiligo or other lighter or darker "
              "patches, freckles, moles, birthmarks, scars, tattoos, face piercings; or 'Skin: none'. Under 60 "
              "words. No preamble."),
    # 🧍 Person swap: only the pose and the expression (the person is redrawn as someone else in that pose)
    "pose": ("Describe only the body pose and the facial expression of the main person in this photo, for an artist "
             "who will draw a different person in the same pose. Say how they stand, sit or lie, where their head "
             "turns and where they look, what each arm and hand is doing (holding anything?), what the legs do, and "
             "their expression (smiling, mouth open, eyes closed…). One or two sentences, under 60 words. Do not "
             "describe their face shape, age, hair, skin, clothes or the background. No preamble."),
}


class VlmError(Exception):
    pass


class Cancelled(Exception):
    pass


def supported():
    return sys.platform == "darwin" and platform.machine() == "arm64"


def installed():
    return PY.exists() and MARKER.exists() and os.path.exists(os.path.realpath(PY))


def downloaded(repo=None, revision=None):
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(repo or REPO, revision=revision or REVISION, local_files_only=True)
        return True
    except Exception:
        return False


# ------------------------------------------------------------------------------------------- 🧠 which reader
def _ram_gb():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        return 0.0


def big_variant(ram_gb=None):
    """(repo, revision, download GB) of the bigger reader that suits this Mac, or None under 16 GB."""
    ram = _ram_gb() if ram_gb is None else ram_gb
    for need, repo, rev, gb in BIG["variants"]:
        if ram >= need - 0.5:  # (a "16 GB" Mac reports a little under 16)
            return repo, rev, gb
    return None


def choice(ram_gb=None):
    """"inkling" when it was picked and this Mac can run it, otherwise "qwen"."""
    try:
        picked = json.loads(CHOICE_FILE.read_text()).get("reader")
    except (OSError, ValueError, AttributeError):
        picked = None
    if picked in SMALL:
        return picked
    return "inkling" if picked == "inkling" and big_variant(ram_gb) else "qwen"


def set_choice(reader):
    if reader == "inkling" and not big_variant():
        raise VlmError(f"{BIG['label']} needs a Mac with {BIG['min_ram']} GB of memory or more.")
    CHOICE_FILE.parent.mkdir(parents=True, exist_ok=True)
    CHOICE_FILE.write_text(json.dumps({"reader": reader if reader in SMALL or reader == "inkling" else "qwen"}))
    return status()


def label():
    c = choice()
    return BIG["label"] if c == "inkling" else SMALL[c]["label"] if c in SMALL else LABEL


def needs_room(ram_gb=None):
    """The bigger reader is in use on a Mac where it and an image model don't fit together: free the image model first."""
    ram = _ram_gb() if ram_gb is None else ram_gb
    return choice(ram) == "inkling" and ram < 48


def _big_py():
    return BIG["venv"] / "bin" / "python"


def big_installed():
    py = _big_py()
    return py.exists() and (BIG["venv"] / ".protoart-installed").exists() and os.path.exists(os.path.realpath(py))


def status():
    v = big_variant()
    return {"choice": choice(), "qwen": {"label": LABEL, "gb": DOWNLOAD_GB, "ready": supported() and installed() and downloaded()},
            "inkling": {"label": BIG["label"], "min_ram": BIG["min_ram"], "enough_ram": bool(v) and supported(),
                        "gb": v[2] if v else BIG["variants"][-1][3], "bits": (4 if v[0].endswith("4bit") else 2) if v else None,
                        "ready": bool(v) and supported() and big_installed() and downloaded(v[0], v[1])},
            **{k: {"label": m["label"], "gb": m["gb"],
                   "ready": supported() and installed() and downloaded(m["repo"], m.get("revision", SMALL_REVISION))} for k, m in SMALL.items()}}


def _current():
    """{py, repo, revision, gb, label, template_kw, gen_kw, venv, spec, install_gb} of the reader in use."""
    if choice() == "inkling":
        repo, rev, gb = big_variant()
        return {"py": _big_py(), "repo": repo, "revision": rev, "gb": gb, "label": BIG["label"],
                "template_kw": BIG["template_kw"], "gen_kw": BIG["gen_kw"], "venv": BIG["venv"], "spec": BIG["spec"],
                "install_gb": BIG["install_gb"], "installed": big_installed}
    c = choice()
    if c in SMALL:  # (the Qwen reader's environment: the same mlx-vlm reads VisionPsy2)
        m = SMALL[c]
        return {"py": PY, "repo": m["repo"], "revision": m.get("revision", SMALL_REVISION), "gb": m["gb"], "label": m["label"],
                "template_kw": m.get("template", SMALL_TEMPLATE), "gen_kw": {}, "venv": VENV, "spec": SPEC, "install_gb": INSTALL_GB,
                "installed": installed}
    return {"py": PY, "repo": REPO, "revision": REVISION, "gb": DOWNLOAD_GB, "label": LABEL, "template_kw": {},
            "gen_kw": {}, "venv": VENV, "spec": SPEC, "install_gb": INSTALL_GB, "installed": installed}


def _run(cmd, emit, cancel_event, what):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(HERE))
    tail, last = [], 0
    for line in p.stdout:
        line = line.rstrip()
        tail = (tail + [line])[-30:]
        print("[vlm-install]", line, file=sys.stderr, flush=True)
        if cancel_event is not None and cancel_event.is_set():
            p.kill()
            raise Cancelled()
        if line.startswith(("Collecting", "Downloading", "Installing")) and time.time() - last > 1:
            emit({"type": "status", "msg": f"{what}: " + line[:90]})
            last = time.time()
    if p.wait() != 0:
        raise VlmError(f"{what} failed:\n" + "\n".join(tail[-8:]))


def install(emit, cancel_event=None, which=None):
    """One-time install of mlx-vlm into its own environment (needs the internet once). which: _current() by default."""
    r = which or {"py": PY, "venv": VENV, "spec": SPEC, "install_gb": INSTALL_GB, "gb": DOWNLOAD_GB, "label": LABEL,
                  "installed": installed}
    if not supported():
        raise VlmError(f"Describing with {r['label']} needs a Mac with Apple Silicon (M1 or newer).")
    if r["installed"]():
        return
    if not allow_install_now():
        raise VlmError("offline: the picture reader isn't installed yet")  # retried online by the backend
    venv, py = r["venv"], r["py"]
    venv.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(venv.parent).free / 2**30
    if free < r["install_gb"] + r["gb"] + 1:
        raise VlmError(f"Setting up the picture reader needs about {r['install_gb'] + r['gb']:.0f} GB free; "
                       f"only {free:.1f} GB is free.")
    emit({"type": "status", "msg": f"Setting up the picture reader {r['label']} (one time, a few minutes)…"})
    if venv.exists():  # half-finished install: start over
        shutil.rmtree(venv, ignore_errors=True)
    base = getattr(sys, "_base_executable", None) or sys.executable
    _run([base, "-m", "venv", str(venv)], emit, cancel_event, "Setting up the picture reader")
    _run([str(py), "-m", "pip", "install", "--upgrade", "pip"], emit, cancel_event, "Setting up the picture reader")
    _run([str(py), "-m", "pip", "install", r["spec"]], emit, cancel_event, "Installing the picture reader")
    (venv / ".protoart-installed").write_text(r["spec"])


def allow_install_now():
    try:
        import net
        return net.is_online()
    except Exception:
        return True


def ready():
    """The reader in use is installed and downloaded already (text jobs use it only then: they never start a download)."""
    r = _current()
    return supported() and r["installed"]() and downloaded(r["repo"], r["revision"])


def chat(text, emit=None, cancel_event=None, max_tokens=500, temperature=0.0):
    """A text-only answer from the same model (no picture), as written: line breaks kept, thinking removed.
    Only when ready(); runs the worker once, like describe(). temperature > 0: a different answer each time."""
    if not ready():
        raise VlmError(f"{label()} isn't set up")
    r = _current()
    sampling = {"temperature": float(temperature), "top_p": 0.92, "repetition_penalty": 1.12} if temperature else {}
    raw = _ask(_request(r, None, text, max_tokens, sampling), emit or (lambda m: None), cancel_event,
               dict(os.environ, PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1"), r["py"])
    if "</think>" in raw:
        raw = raw.split("</think>", 1)[1]
    return raw.replace("<think>", "").strip()


def describe(image_path, style="natural", emit=None, cancel_event=None, allow_download=True, max_tokens=320):
    """Returns the prompt text. Runs vlm_worker.py once; it exits afterwards (memory back at once)."""
    emit = emit or (lambda m: None)
    r = _current()
    install(emit, cancel_event, r)
    if not downloaded(r["repo"], r["revision"]):
        if not allow_download:
            raise VlmError(f"offline: {r['label']} isn't downloaded yet")
        emit({"type": "status", "msg": f"Downloading {r['label']} (~{r['gb']:.0f} GB, first time only)…"})
    else:
        emit({"type": "status", "msg": f"Reading the picture with {r['label']}…"})
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    if allow_download:
        env["HF_HUB_OFFLINE"] = "0"
    return clean(_ask(_request(r, str(image_path), STYLES.get(style, STYLES["natural"]), max_tokens), emit,
                      cancel_event, env, r["py"]))


def _request(r, image, prompt, max_tokens, sampling=None):
    req = {"repo": r["repo"], "revision": r["revision"], "image": image, "max_tokens": int(max_tokens), "prompt": prompt,
           **(sampling or {})}
    if r["template_kw"]:
        req["template_kw"] = r["template_kw"]
    if r["gen_kw"]:
        req["gen_kw"] = r["gen_kw"]
    return req


def _ask(req, emit, cancel_event, env, py=None):
    p = subprocess.Popen([str(py or PY), str(HERE / "vlm_worker.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, cwd=str(HERE), env=env)
    err_tail = []

    def read_err():
        for line in p.stderr:
            err_tail.append(line.rstrip())
            del err_tail[:-40]
            print("[vlm]", line.rstrip(), file=sys.stderr, flush=True)

    threading.Thread(target=read_err, daemon=True).start()
    p.stdin.write(json.dumps(req) + "\n")
    p.stdin.close()
    result = None
    for line in p.stdout:
        if cancel_event is not None and cancel_event.is_set():
            p.kill()
            raise Cancelled()
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if msg.get("type") == "status":
            emit({"type": "status", "msg": msg.get("msg", "")})
        elif msg.get("type") in ("done", "error"):
            result = msg
    p.wait()
    if result is None:
        raise VlmError("The picture reader stopped unexpectedly:\n" + "\n".join(err_tail[-6:]))
    if result["type"] == "error":
        raise VlmError(result.get("msg") or "The picture reader failed.")
    return result.get("text") or ""


def clean(text):
    """Tidy the model's answer into a prompt: no thinking block, quotes, preamble or line breaks."""
    t = text
    if "</think>" in t:
        t = t.split("</think>", 1)[1]
    t = t.replace("<think>", "").strip().strip('"').strip()
    for pre in ("Prompt:", "Here is a prompt:", "Here's a prompt:", "Sure!", "Sure,"):
        if t.lower().startswith(pre.lower()):
            t = t[len(pre):].strip()
    return " ".join(t.split())

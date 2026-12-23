"""🎬 More video models, for Macs with more memory: LTX-2.3 and LTX-2.5 (Lightricks; video with sound) and Wan 2.2 5B
(Alibaba Wan; text or a picture to 720p video, no sound), beside MiniMax H3 in the Video tab.

The code that runs them is other people's, used as it is, each in its own Python (so its packages can't break the app's):
  LTX: dgrauet/ltx-2-mlx (MIT), a pure MLX port of LTX-2.3 and LTX-2.5, at a pinned commit.
  Wan: Blaizzy/mlx-video by Prince Canuma (MIT), at a pinned commit.
Both are installed from their GitHub archives (no git needed) on first use, and run as a separate process: Stop ends it
at once, and the memory guard stops it before macOS swaps so hard the Mac freezes (as for MiniMax H3).

Each model shows only on Macs with enough memory (min_ram_gb, from the ports' own figures); between min_ram_gb and
roomy_gb LTX streams its weights from the drive (--low-ram): slower, but it fits. Weights come from Hugging Face into
the downloaded-models folder; the revision is recorded the first time (video_more.json) and used from then on.

Licences: LTX-2 Community License (free to use for people and companies with under US$10 million a year in revenue;
above that, a paid licence from Lightricks), accepted in the app before anything is downloaded; its text reader is
Google's Gemma 3 12B (Gemma Terms of Use). Wan 2.2: Apache-2.0."""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import paths

HERE = Path(__file__).resolve().parent

ENGINES = {
    "ltx": {"name": "LTX", "venv": "venv-ltx", "module": "ltx_pipelines_mlx",
            "code": "dgrauet/ltx-2-mlx (MIT)", "code_url": "https://github.com/dgrauet/ltx-2-mlx",
            "commit": "8c3558bb09266fe9d3cb5599119b1740c02eb985",
            "packages": ["ltx-core-mlx @ https://github.com/dgrauet/ltx-2-mlx/archive/{commit}.tar.gz#subdirectory=packages/ltx-core-mlx",
                         "ltx-pipelines-mlx @ https://github.com/dgrauet/ltx-2-mlx/archive/{commit}.tar.gz#subdirectory=packages/ltx-pipelines-mlx"]},
    "wan": {"name": "Wan", "venv": "venv-wan", "module": "mlx_video",
            "code": "Blaizzy/mlx-video by Prince Canuma (MIT)", "code_url": "https://github.com/Blaizzy/mlx-video",
            "commit": "87db56a51758fefb748a359b90a5283bb8ba4837",
            "packages": ["mlx-video @ https://github.com/Blaizzy/mlx-video/archive/{commit}.tar.gz",
                         "opencv-python-headless"]},  # (Wan writes its .mp4 with OpenCV, as the app does)
}

LTX_TEXT = "mlx-community/gemma-3-12b-it-4bit"  # LTX-2.3's text reader (LTX-2.5's packs carry their own)
LTX_LICENCE = {"name": "LTX-2 Community License", "url": "https://github.com/Lightricks/LTX-2/blob/main/LICENSE",
               "short": "free for people and companies with under US$10 million a year in revenue"}
WAN_LICENCE = {"name": "Apache-2.0", "url": "https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B", "short": "free to use, also commercially"}

LTX_SIZES = [(768, 512), (512, 768), (640, 640), (1024, 576), (576, 1024), (1280, 704), (704, 1280)]
WAN_SIZES = [(1280, 704), (704, 1280), (960, 544), (544, 960)]

# min_ram_gb: shown on Macs with at least this much memory; roomy_gb: from here up, no weight streaming
MODELS = {
    "ltx23_q4": {"label": "LTX-2.3 · 4-bit · video with sound", "engine": "ltx", "repo": "dgrauet/ltx-2.3-mlx-q4",
                 "text": LTX_TEXT, "download_gb": 19, "min_ram_gb": 16, "roomy_gb": 24, "audio": True,
                 "sizes": LTX_SIZES, "lengths": [2, 4, 5, 8, 10], "licence": LTX_LICENCE,
                 "note": "LTX-2.3 (22B) at 4 bits: the one for 16 GB Macs."},
    "ltx23_q8": {"label": "LTX-2.3 · 8-bit · video with sound", "engine": "ltx", "repo": "dgrauet/ltx-2.3-mlx-q8",
                 "text": LTX_TEXT, "download_gb": 34, "min_ram_gb": 32, "roomy_gb": 48, "audio": True,
                 "sizes": LTX_SIZES, "lengths": [2, 4, 5, 8, 10], "licence": LTX_LICENCE,
                 "note": "LTX-2.3 at 8 bits: finer detail than 4-bit."},
    "wan22_5b": {"label": "Wan 2.2 5B · 8-bit · 720p, no sound", "engine": "wan", "repo": "Anes1032/Wan2.2-TI2V-5B-mlx-q8",
                 "text": None, "download_gb": 18, "min_ram_gb": 32, "roomy_gb": 32, "audio": False,
                 "sizes": WAN_SIZES, "lengths": [2, 3, 5], "licence": WAN_LICENCE,
                 "note": "Wan 2.2 TI2V-5B: text or a start picture to 720p video at 24 frames a second."},
    "ltx25_q4": {"label": "LTX-2.5 · 4-bit · video with sound", "engine": "ltx", "repo": "dgrauet/ltx-2.5-mlx-q4",
                 "text": None, "download_gb": 47, "min_ram_gb": 64, "roomy_gb": 96, "audio": True,
                 "sizes": LTX_SIZES, "lengths": [2, 4, 5, 8, 10], "licence": LTX_LICENCE,
                 "note": "LTX-2.5, the newest (August 2026), at 4 bits."},
    "ltx25_q8": {"label": "LTX-2.5 · 8-bit · video with sound (best)", "engine": "ltx", "repo": "dgrauet/ltx-2.5-mlx-q8",
                 "text": None, "download_gb": 75, "min_ram_gb": 96, "roomy_gb": 128, "audio": True,
                 "sizes": LTX_SIZES, "lengths": [2, 4, 5, 8, 10], "licence": LTX_LICENCE,
                 "note": "LTX-2.5 at 8 bits: the best of these, for Macs with 96 GB or more."},
}

FPS = 24


class VideoError(Exception):
    pass


class Cancelled(Exception):
    pass


# ------------------------------------------------------------------ what this Mac can run
def ram_gb():
    try:
        import engine
        return float(engine.total_ram_gb())
    except Exception:  # noqa: BLE001
        return 8.0


def _pc():
    import platform_info
    return platform_info.IS_PC


def choices(ram=None):
    """The Video tab's model menu: [{id, label, fits, why, ...}], MiniMax H3 first (it's in engine.make_video)."""
    ram = ram_gb() if ram is None else ram
    out = []
    pc = _pc()
    for mid, m in MODELS.items():
        if pc:  # 🖥 the PC: LTX-2.3 and Wan 2.2 through diffusers (pc_video.py); LTX-2.5 isn't in diffusers' plain pipelines yet
            import pc_video
            if mid not in pc_video.PC_MODELS:
                continue
            m = dict(m, label=m["label"].replace(" · 4-bit", "").replace(" · 8-bit", "") + " · NVIDIA",
                     min_ram_gb=pc_video.PC_MODELS[mid].get("min_ram_gb", 32))
        fits = ram >= m["min_ram_gb"]
        out.append({"id": mid, "label": m["label"], "engine": m["engine"], "audio": m["audio"], "fits": fits,
                    "download_gb": m["download_gb"], "min_ram_gb": m["min_ram_gb"], "note": m["note"],
                    "streams": fits and ram < m["roomy_gb"] and m["engine"] == "ltx",
                    "sizes": [list(s) for s in m["sizes"]], "lengths": m["lengths"],
                    "licence": m["licence"]["name"], "licence_short": m["licence"]["short"], "licence_url": m["licence"]["url"],
                    "code": ENGINES[m["engine"]]["code"], "ready": ready(mid),
                    "why": "" if fits else f"needs a Mac with {m['min_ram_gb']} GB of memory or more (this one has {ram:.0f} GB)"})
    return out


# ------------------------------------------------------------------ licence (LTX)
def _state_file():
    return paths.HOME / "video_more.json"


def _state():
    try:
        return json.loads(_state_file().read_text())
    except (OSError, ValueError):
        return {}


def _save_state(s):
    _state_file().parent.mkdir(parents=True, exist_ok=True)
    _state_file().write_text(json.dumps(s, indent=1))


def licence_accepted(mid):
    m = MODELS[mid]
    return m["licence"] is not LTX_LICENCE or bool(_state().get("ltx_licence"))


def accept_licence(accepted=True):
    s = _state()
    s["ltx_licence"] = bool(accepted)
    _save_state(s)


# ------------------------------------------------------------------ the engines' own Pythons
def venv(eng):
    return paths.HOME / ENGINES[eng]["venv"]


def python(eng):
    return venv(eng) / "bin" / "python"


def _marker(eng):
    return venv(eng) / ".protoart-installed"


def installed(eng):
    try:
        return _marker(eng).read_text().strip() == ENGINES[eng]["commit"] and python(eng).exists()
    except OSError:
        return False


def pip_specs(eng):
    e = ENGINES[eng]
    return [p.format(commit=e["commit"]) for p in e["packages"]]


def install(eng, on_event, cancel_event=None):
    """The engine's own Python with the port at its pinned commit (a few minutes, once; about 1-2 GB)."""
    if installed(eng):
        return
    v = venv(eng)
    v.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(v.parent).free / 2**30 < 4:
        raise VideoError(f"Installing the {ENGINES[eng]['name']} video engine needs about 3 GB free on this Mac's drive.")
    on_event({"type": "stage", "stage": "install", "engine": eng})
    if v.exists():  # a broken or half-finished install: start over
        shutil.rmtree(v, ignore_errors=True)
    base = getattr(sys, "_base_executable", None) or sys.executable
    _run([base, "-m", "venv", str(v)], {}, lambda ev: None, cancel_event)
    _run([str(python(eng)), "-m", "pip", "install", "--upgrade", "pip"], {}, lambda ev: None, cancel_event)
    _run([str(python(eng)), "-m", "pip", "install", *pip_specs(eng)], {}, lambda ev: None, cancel_event)
    _marker(eng).write_text(ENGINES[eng]["commit"])


# ------------------------------------------------------------------ the model files
def _repo_dir(repo):
    return paths.hub_cache() / ("models--" + repo.replace("/", "--"))


def _local(repo):
    """The downloaded snapshot of repo at its recorded revision, or None."""
    rec = (_state().get("repos") or {}).get(repo)
    if not rec:
        return None
    p = _repo_dir(repo) / "snapshots" / rec.get("sha", "")
    return p if rec.get("sha") and p.is_dir() and any(p.iterdir()) else None


def repos(mid):
    m = MODELS[mid]
    return [r for r in (m["repo"], m["text"]) if r]


def ready(mid):
    if _pc():  # (🖥 diffusers fetches the files as the model loads)
        return True
    return installed(MODELS[mid]["engine"]) and all(_local(r) for r in repos(mid))


DOWNLOAD_PY = r"""
import json, sys
from huggingface_hub import snapshot_download, HfApi
repo = sys.argv[1]
rev = sys.argv[2] or None
sha = rev or HfApi().model_info(repo).sha
p = snapshot_download(repo, revision=sha, max_workers=4)
print(json.dumps({"path": p, "sha": sha}), flush=True)
"""


def _dir_bytes(p):
    total = 0
    for root, _, files in os.walk(p):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def download(mid, on_event, cancel_event=None):
    """The model's files (and LTX-2.3's text reader) into the downloaded-models folder, at the revision recorded the
    first time; progress as {"type": "download", "done", "total"} in bytes."""
    m = MODELS[mid]
    eng = m["engine"]
    missing = [r for r in repos(mid) if not _local(r)]
    if not missing:
        return
    need = m["download_gb"] * 1e9 - sum(_dir_bytes(_repo_dir(r)) for r in repos(mid))
    free = shutil.disk_usage(paths.hub_cache() if paths.hub_cache().exists() else paths.HOME).free
    if need > 0 and free < need + 3e9:
        raise VideoError(f"{m['label']} needs about {m['download_gb']} GB free in the downloaded-models folder; only "
                         f"{free / 1e9:.0f} GB is free (Settings → Folders can move it to another drive).")
    total = m["download_gb"] * 1e9
    s = _state()
    for repo in missing:
        stop = threading.Event()

        def tick():
            while not stop.wait(1.0):
                done = sum(_dir_bytes(_repo_dir(r)) for r in repos(mid))
                on_event({"type": "download", "done": min(done, total), "total": total})

        t = threading.Thread(target=tick, daemon=True)
        t.start()
        try:
            rev = ((s.get("repos") or {}).get(repo) or {}).get("sha", "")
            env = {"HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_ENABLE_HF_TRANSFER": "0"}
            res = _run([str(python(eng)), "-c", DOWNLOAD_PY, repo, rev], env, lambda ev: None, cancel_event, want_json=True)
        finally:
            stop.set()
        if not res or not res.get("sha"):
            raise VideoError(f"Downloading {repo} didn't finish; try again.")
        s = _state()
        s.setdefault("repos", {})[repo] = {"sha": res["sha"], "at": time.strftime("%Y-%m-%d")}
        _save_state(s)


# ------------------------------------------------------------------ ffmpeg (LTX writes its clip and sound with it)
FFMPEG_PLACES = ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/opt/local/bin/ffmpeg")


def ffmpeg():
    """The Mac's own ffmpeg (Homebrew's, MacPorts', or a file chosen in the Video tab), or None. The app doesn't ship
    one: the usual builds are GPL, which Protoart doesn't bundle."""
    chosen = _state().get("ffmpeg")
    if chosen and os.access(chosen, os.X_OK):
        return chosen
    found = shutil.which("ffmpeg")
    if found:
        return found
    return next((p for p in FFMPEG_PLACES if os.access(p, os.X_OK)), None)


def set_ffmpeg(path):
    """Use this ffmpeg file (or None: look for one again). -> the one now used, or None."""
    s = _state()
    if path:
        if not (os.path.isfile(path) and os.access(path, os.X_OK)) or Path(path).name not in ("ffmpeg",):
            raise VideoError("That isn't an ffmpeg program (pick the file named ffmpeg).")
        s["ffmpeg"] = str(path)
    else:
        s.pop("ffmpeg", None)
    _save_state(s)
    return ffmpeg()


def needs_ffmpeg(mid):
    return MODELS[mid]["engine"] == "ltx" and not _pc()  # (🖥 the PC writes the clip itself)


def status():
    """For the Video tab: the menu, LTX's licence, ffmpeg."""
    return {"models": choices(), "ltx_accepted": bool(_state().get("ltx_licence")), "ltx_licence": LTX_LICENCE,
            "ffmpeg": ffmpeg(), "ram_gb": round(ram_gb())}


def split_audio(video, wav):
    """The clip's sound as a .wav beside it (the Video tab plays the picture muted and the sound from its .wav, as
    for MiniMax H3). -> wav, or None when the clip has no sound."""
    ff = ffmpeg()
    if not ff:
        return None
    r = subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(video), "-vn", "-acodec", "pcm_s16le", "-ar", "48000",
                        str(wav)], capture_output=True)
    return str(wav) if r.returncode == 0 and os.path.exists(wav) and os.path.getsize(wav) > 1000 else None


def poster(video, png):
    """The clip's first frame as its picture in the Library."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise VideoError("The clip couldn't be read back.")
    cv2.imwrite(str(png), frame)
    return str(png)


# ------------------------------------------------------------------ one clip
def frames_for(mid, seconds):
    """LTX wants 8k+1 frames, Wan 4k+1, at 24 a second (Wan 2.2 5B: up to 121, about 5 s)."""
    n = max(1, round(float(seconds) * FPS))
    if MODELS[mid]["engine"] == "ltx":
        return 8 * max(1, round((n - 1) / 8)) + 1
    return min(121, 4 * max(1, round((n - 1) / 4)) + 1)


def fit_size(mid, width, height):
    """The model's nearest size with the same shape (the menu only offers these; this keeps old settings working)."""
    sizes = MODELS[mid]["sizes"]
    want = width / max(1, height)
    return min(sizes, key=lambda s: (abs(math.log((s[0] / s[1]) / want)), abs(s[0] * s[1] - width * height)))


def command(mid, prompt, width, height, seconds, seed, out, quality="fast", first=None, last=None, ram=None):
    """The port's command line for one clip (a list for subprocess)."""
    m = MODELS[mid]
    eng = m["engine"]
    width, height = fit_size(mid, width, height)
    n = frames_for(mid, seconds)
    py = str(python(eng))
    if eng == "ltx":
        model = _local(m["repo"]) or m["repo"]
        cmd = [py, "-m", "ltx_pipelines_mlx", "generate", "--prompt", prompt, "--output", str(out), "--model", str(model),
               "--seed", str(int(seed)), "--width", str(width), "--height", str(height), "--frames", str(n),
               "--frame-rate", str(FPS)]
        if m["text"]:
            cmd += ["--gemma", str(_local(m["text"]) or m["text"])]
        cmd += ["--distilled"] if quality != "best" else ["--two-stage"]
        if first:
            cmd += ["--image", str(first), "0", "1.0"]
        if last:
            cmd += ["--image", str(last), str(n - 1), "1.0"]
        if (ram_gb() if ram is None else ram) < m["roomy_gb"]:
            cmd += ["--low-ram"]
        return cmd
    cmd = [py, "-m", "mlx_video.models.wan_2.generate", "--model-dir", str(_local(m["repo"]) or m["repo"]),
           "--prompt", prompt, "--width", str(width), "--height", str(height), "--num-frames", str(n),
           "--seed", str(int(seed)), "--output-path", str(out)]
    if quality != "best":
        cmd += ["--steps", "30"]  # (its own default is 50: about 40% quicker, still clean at 720p)
    if first:
        cmd += ["--image", str(first)]
    return cmd


STEP_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
PHASE_RE = re.compile(r"^\[([^\]]{2,60})\]\s*\.\.\.")


def _run(cmd, extra_env, on_event, cancel_event=None, want_json=False):
    """Runs cmd; Stop kills it; the memory guard kills it before macOS starts swapping hard. Lines (and tqdm's
    carriage-return updates) become {"type": "phase", "label"} and {"type": "step", "step", "steps"} events."""
    try:
        import h3_engine
        memory, starving = h3_engine.memory, h3_engine.starving
    except Exception:  # noqa: BLE001
        memory, starving = (lambda: None), (lambda a, b: False)
    env = dict(os.environ, PYTHONUNBUFFERED="1", **extra_env)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=str(HERE))
    done = threading.Event()
    starved = []
    base = memory()

    def watch():
        while not done.is_set() and proc.poll() is None:
            if cancel_event is not None and cancel_event.wait(0.5):
                proc.kill()
                return
            if cancel_event is None:
                done.wait(0.5)
            if base and starving(base, memory()):
                starved.append(True)
                proc.kill()
                return

    threading.Thread(target=watch, daemon=True).start()
    tail, buf, last_json = [], b"", None

    def line(text):
        nonlocal last_json
        text = re.sub(r"\x1b\[[0-9;]*m", "", text).strip()
        if not text:
            return
        tail.append(text)
        del tail[:-60]
        if want_json and text.startswith("{"):
            try:
                last_json = json.loads(text)
            except ValueError:
                pass
            return
        ph = PHASE_RE.match(text)
        if ph:
            on_event({"type": "phase", "label": ph.group(1)})
            return
        if "%|" in text or "it/s" in text or "s/it" in text:
            st = STEP_RE.findall(text)
            if st:
                a, b = map(int, st[-1])
                if 0 < b < 100000:
                    on_event({"type": "step", "step": a, "steps": b, "label": text.split(":")[0][:40]})

    try:
        while True:
            chunk = proc.stdout.read1(4096) if hasattr(proc.stdout, "read1") else proc.stdout.read(4096)
            if not chunk:
                break
            buf += chunk
            parts = re.split(rb"[\r\n]", buf)
            buf = parts.pop()
            for p in parts:
                line(p.decode("utf-8", "replace"))
        if buf:
            line(buf.decode("utf-8", "replace"))
        proc.wait()
    finally:
        done.set()
    if cancel_event is not None and cancel_event.is_set():
        raise Cancelled()
    if starved:
        raise VideoError("The video was stopped because this Mac ran out of memory (it would have frozen the computer). "
                         "Use a smaller size or a shorter clip, close other apps, and try again.")
    if proc.returncode:
        msg = "\n".join(tail[-12:])
        print("[video_more] failed:", msg, flush=True)
        last = next((t for t in reversed(tail) if t and not t.startswith(" ")), str(proc.returncode))
        raise VideoError(f"The video engine stopped: {last[:300]}")
    return last_json


def clip(mid, prompt, width, height, seconds, seed, work, on_event, cancel_event=None, quality="fast",
         first=None, last=None):
    """One clip into work/clip.mp4 -> {"video", "width", "height", "frames", "seconds"}. Offline while it runs."""
    m = MODELS[mid]
    if not ready(mid):
        raise VideoError(f"{m['label']} isn't set up yet.")
    if last and m["engine"] != "ltx":
        raise VideoError(f"{m['label']} starts from a picture but can't end on one: take 🏁 End off, or use LTX.")
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    out = work / "clip.mp4"
    cmd = command(mid, prompt, width, height, seconds, seed, out, quality, first, last)
    w, h = fit_size(mid, width, height)
    t0 = time.time()
    env = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
    if needs_ffmpeg(mid):
        ff = ffmpeg()
        if not ff:
            raise VideoError("LTX writes its clip with ffmpeg, which isn't on this Mac. Install it with Homebrew "
                             "(brew install ffmpeg), or pick your ffmpeg file in the Video tab, then try again.")
        env["PATH"] = os.path.dirname(ff) + os.pathsep + os.environ.get("PATH", "")
    _run(cmd, env, on_event, cancel_event)
    if not out.exists():
        raise VideoError("The video engine finished but wrote no clip.")
    return {"video": str(out), "width": w, "height": h, "frames": frames_for(mid, seconds), "seconds": time.time() - t0}

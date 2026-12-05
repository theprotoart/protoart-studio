"""🎬 Video: MiniMax-H3 (FL2VA, text to video with sound) on Apple Silicon, also on 8 GB Macs.

Files (Comfy-Org/MiniMax-H3, downloaded once into the downloaded-models folder, ~28.7 GB): the video model (pruned
INT8 ConvRot, 21 GB, the same 50 blocks as MiniMax-H3-Image), the video and audio decoders and the 8-step turbo LoRA.
The prompt reader is MiniMax-H3-Image's (the same file, byte for byte), so MiniMax-H3-Image must be set up first.

Each clip runs in three processes (h3_video_worker.py: text, dit, vae) with the fast engine's Python, through
h3_engine._run (Stop and the memory guard work the same). Measured on an 8 GB M1: a 2-second 480x480 clip in ~1.5 h
reading the model from an external drive.

Licence: the MiniMax H3 Community License; nothing is downloaded or run before the person has accepted it."""
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

import h3_engine
import paths

HERE = Path(__file__).resolve().parent
WORKER = HERE / "h3_video_worker.py"
REPO = "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/"
FILES = [  # (path in the repository and in the downloads folder, bytes)
    ("diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors", 20970379616),
    ("vae/minimax_h3_video_vae_fp16.safetensors", 5207808496),
    ("vae/minimax_h3_audio_vae_fp32.safetensors", 605254808),
    ("loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors", 1956193000),
]
DOWNLOAD_GB = sum(b for _, b in FILES) / 1e9
LICENCE_NAME = "MiniMax H3 Community License"
LICENCE_URL = "https://huggingface.co/MiniMaxAI/MiniMax-H3"
SIZES = [(480, 480), (640, 640), (768, 768), (864, 480), (1024, 576), (1344, 768), (480, 864), (576, 1024),
         (768, 1344), (480, 320), (672, 448), (320, 480), (448, 672)]  # (the last four: a photo's 3:2 and 2:3 shapes)
LENGTHS = [2, 5, 10, 15]
STEPS = 8  # the turbo LoRA's


class VideoError(Exception):
    pass


def downloads():
    return paths.hub_cache() / "h3-video"


def files():
    d = downloads()
    dit, vae, audio, lora = (d / p for p, _ in FILES)
    return {"dit": dit, "vae": vae, "audio_vae": audio, "lora": lora}


def _licence_file():
    return paths.HOME / "h3-video-licence.json"


def licence_accepted():
    try:
        return bool(json.loads(_licence_file().read_text()).get("accepted"))
    except (OSError, ValueError):
        return False


def accept_licence(accepted=True):
    _licence_file().write_text(json.dumps({"accepted": bool(accepted), "at": time.time()}))
    return licence_accepted()


def _have(path, size):
    try:
        return path.stat().st_size == size
    except OSError:
        return False


def ready():
    return all(_have(downloads() / p, b) for p, b in FILES)


def status():
    need = sum(b for p, b in FILES if not _have(downloads() / p, b))
    return {"accepted": licence_accepted(), "ready": ready(), "download_gb": round(need / 1e9, 1), "four": four_ready(),
            "reader_ready": h3_engine.ready(), "downloads": str(downloads()), "licence": LICENCE_NAME,
            "url": LICENCE_URL, "sizes": SIZES, "lengths": LENGTHS, "steps": STEPS, "fast": _fast_status()}


def _fast_status():
    """⚡ Fast draft (H3-Tiny): what's on this Mac already."""
    try:
        import h3_tiny
        i = h3_tiny.info()
        return {"ready": h3_tiny.ready(), "four": h3_tiny.four_path().exists() if h3_tiny.ready() else False,
                "download_gb": 0 if h3_tiny.ready() else round((i or {}).get("size", 18.06e9) / 1e9, 1),
                "decoders": vae_ready(), "steps": h3_tiny.STEPS}
    except Exception as e:  # noqa: BLE001
        return {"ready": False, "error": str(e)[:200]}


def vae_ready():
    """The two decoders (video and sound): all ⚡ Fast draft needs from this download besides H3-Tiny."""
    return all(_have(downloads() / p, b) for p, b in FILES[1:3])


def download(on_event, cancel_event=None, only_decoders=False):
    if not licence_accepted():
        raise VideoError(f"Accept the {LICENCE_NAME} first.")
    todo = [(p, b) for p, b in (FILES[1:3] if only_decoders else FILES) if not _have(downloads() / p, b)]
    if not todo:
        return
    total = sum(b for _, b in todo)
    if h3_engine.free_gb(downloads()) < total / 2**30 + 2:
        raise VideoError(f"🎬 Video needs about {total / 1e9:.0f} GB free in the downloaded-models folder "
                         f"({downloads().parent}); only {h3_engine.free_gb(downloads()):.0f} GB is free.")
    got, last = [0], [0.0]

    def tick(n):
        got[0] += n
        if time.time() - last[0] > 1.5:
            last[0] = time.time()
            on_event({"type": "download", "done": got[0], "total": total})

    for p, b in todo:
        try:
            h3_engine._fetch(REPO + p, downloads() / p, b, tick, cancel_event)
        except h3_engine.Cancelled:
            raise
        except Exception as e:  # noqa: BLE001
            raise VideoError(f"Couldn't download {Path(p).name} ({str(e)[:200]}). Check the internet connection and "
                             "press the button again: it carries on where it stopped.")
    on_event({"type": "download", "done": total, "total": total})


# ⚡ the speed-up: a 4-bit copy of the video model (12.5 GB instead of 21) and a copy of the turbo LoRA, on this Mac's
# own drive when there's room (else beside the downloads). Each step reads the whole model and the LoRA from the drive:
# on an 8 GB Mac with the 8-bit files on an external drive that reading took 6 of a step's 10 minutes.
FOUR_GB = 12.6


def four_dir():
    """Where the 4-bit copy is (or goes): one already made wins; else this Mac's drive if it keeps 8 GB free after."""
    spots = [paths.HOME / "h3-video-4bit", downloads() / "4bit"]
    for d in spots:
        if (d / "dit-4bit.safetensors").exists():
            return d
    home = spots[0]
    probe = home if home.exists() else home.parent
    return home if h3_engine.free_gb(probe) >= FOUR_GB + 2 + 8 else spots[1]


def four_files():
    d = four_dir()
    return {"dit": d / "dit-4bit.safetensors", "lora": d / Path(FILES[3][0]).name}


def make_four(python, on_event, cancel_event=None):
    """The 4-bit copy (h3_worker.py convert: the same ConvRot INT8 to MLX 4-bit as MiniMax-H3-Image's, ~20-30 min once)
    and the LoRA beside it. The downloaded files are kept: the app never deletes model files."""
    f, ff = files(), four_files()
    ff["dit"].parent.mkdir(parents=True, exist_ok=True)
    if not ff["dit"].exists():
        if h3_engine.free_gb(ff["dit"].parent) < FOUR_GB + 2:
            raise VideoError(f"Making the video model's 4-bit copy needs about {FOUR_GB + 2:.0f} GB free; only "
                             f"{h3_engine.free_gb(ff['dit'].parent):.0f} GB is free on {ff['dit'].parent}.")
        h3_engine._run(python, ["convert", f["dit"], ff["dit"]],
                       lambda ev: ev.get("type") == "progress" and on_event(
                           {"type": "convert", "done": ev["done"], "total": ev["total"]}), cancel_event)
    if not _have(ff["lora"], FILES[3][1]) and ff["lora"].parent != f["lora"].parent:
        part = ff["lora"].with_name(ff["lora"].name + ".part")
        shutil.copyfile(f["lora"], part)
        part.replace(ff["lora"])


def four_ready():
    ff = four_files()
    return ff["dit"].exists() and _have(ff["lora"], FILES[3][1])


def rows(width, height, seconds, ntext=40):
    """How long the packed sequence is (what a step's time grows with)."""
    import h3_video
    nframes, lat = h3_video.frames_for(seconds)
    return ntext + 2 * h3_video.audio_latents(nframes) + lat * (width // 32) * (height // 32)


REF_OR_FRAMES = ("Use either a ⭐ Reference or start / end pictures, not both: the video model was made for one or the other. "
                 "To have your character in a moving clip, put them in the start picture.")
UPSCALER = "realesrgan_x2plus"  # 🔍 Enlarge 2×: the most natural fur of the three tried on the bear test


def star_prompt(prompt, refs):
    """⭐ Reference: the picture is <Picture 1> for the model; say so when the description doesn't."""
    if refs and "picture 1" not in prompt.lower():
        return "The subject of <Picture 1> is the star of this clip. " + prompt
    return prompt


def clip(python, prompt, width, height, seconds, seed, on_event=lambda ev: None, cancel_event=None, steps=STEPS,
         refs=(), first=None, fast=False, enlarge=False, last=None):
    """One clip -> {"video": .mp4 (no sound), "audio": .wav, "poster": .png, "frames", "timings"} in a temp folder the
    caller moves from (work["dir"]).
    refs: ⭐ Reference (pictures the clip is about; <Picture 1>…); first: 🖼 Start from this picture (the clip's
    first frame); last: 🏁 End on this picture (its last frame; with first: the motion from one to the other). fast: ⚡ Fast draft with H3-Tiny (6 steps, no LoRA). enlarge: every frame 2× with Real-ESRGAN after."""
    refs = [str(r) for r in (refs or []) if r]
    if refs and (first or last):
        raise VideoError(REF_OR_FRAMES)
    if fast:
        import h3_tiny
        if not (h3_tiny.ready() and vae_ready()):
            raise VideoError("⚡ Fast draft isn't on this Mac yet.")
    elif not ready():
        raise VideoError("The video model isn't on this Mac yet.")
    if not h3_engine.ready():
        raise VideoError("🎬 Video reads prompts with MiniMax-H3-Image's prompt reader: set up MiniMax-H3-Image first "
                         "(Create → choose MiniMax-H3-Image and make one picture).")
    if (width, height) not in SIZES and (width % 32 or height % 32):
        raise VideoError("The width and height must be multiples of 32.")
    for p in refs + [x for x in (first, last) if x]:
        if not Path(p).is_file():
            raise VideoError(f"The picture {Path(p).name} isn't there any more: choose it again.")
    f, hf = files(), h3_engine.files()
    if fast:
        f = {**f, "dit": h3_tiny.best(), "lora": ""}
        steps = h3_tiny.STEPS
    elif four_ready():  # ⚡ the 4-bit copy and the LoRA on this Mac's drive: much less to read every step
        f = {**f, **four_files()}
    work = Path(tempfile.mkdtemp(prefix="h3v-", dir=str(paths.HOME / "tmp") if (paths.HOME / "tmp").exists() else None))
    (work / "request.json").write_text(json.dumps({
        "prompt": star_prompt(prompt, refs), "width": int(width), "height": int(height), "seconds": float(seconds),
        "seed": int(seed) % 2**31, "steps": int(steps), "refs": refs, "first": first or None, "last": last or None,
        "paths": {"text": str(hf["text"]), "tokenizer": str(hf["tokenizer"]), "dit": str(f["dit"]),
                  "lora": str(f["lora"]), "vae": str(f["vae"]), "audio_vae": str(f["audio_vae"])}}))
    timings = {}
    stages = ["text"] + (["refs"] if refs or first or last else []) + ["dit", "vae"]
    try:
        for s in stages:
            on_event({"type": "stage", "stage": s})
            done = h3_engine._run(python, ["stage", s, work], on_event, cancel_event, worker=WORKER)
            timings[s] = (done or {}).get("seconds")
            if s == "vae":
                timings["frames"] = (done or {}).get("frames")
        if enlarge:
            on_event({"type": "stage", "stage": "enlarge"})
            t = time.time()
            _enlarge(python, work, on_event, cancel_event)
            timings["enlarge"] = round(time.time() - t, 1)
    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return {"dir": str(work), "video": str(work / "video.mp4"), "audio": str(work / "audio.wav"),
            "poster": str(work / "poster.png"), "timings": timings}


def _enlarge(python, work, on_event, cancel_event=None):
    """🔍 Every frame of work/video.mp4 2× (h3_video_upscale.py, in the fast engine's Python, which has PyTorch);
    the bigger clip and poster replace the small ones."""
    import re
    import subprocess
    p = subprocess.Popen([str(python), str(HERE / "h3_video_upscale.py"), str(work), "2", UPSCALER],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(HERE))
    tail = []
    for line in p.stdout:
        tail = (tail + [line.rstrip()])[-12:]
        if cancel_event is not None and cancel_event.is_set():
            p.kill()
            raise h3_engine.Cancelled()
        m = re.search(r"frame (\d+)/(\d+)", line)
        if m:
            on_event({"type": "progress", "stage": "enlarge", "step": int(m.group(1)), "steps": int(m.group(2))})
    if p.wait() != 0:
        raise VideoError("Enlarging the clip failed:\n" + "\n".join(tail[-6:]))
    big = work / f"video_2x_{UPSCALER}.mp4"
    os.replace(big, work / "video.mp4")
    from PIL import Image
    poster = work / "poster.png"
    if poster.exists():
        im = Image.open(poster)
        im.resize((im.width * 2, im.height * 2), Image.LANCZOS).save(poster)

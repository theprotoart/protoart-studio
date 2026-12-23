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
# ⚡ 3 steps: TaoLiveAIGC's TaoMate-H3 3-step adapter, Kijai's rank-19 ComfyUI copy (182 MB; alpha = rank), used in
# place of the 8-step turbo LoRA on the schedule it was distilled on (h3_video.SCHEDULES["fast3"]). A MiniMax H3 Model
# Derivative: the MiniMax H3 Community License, the same one accepted for the video model. Fetched from its author's
# page at a pinned revision and checked (size and SHA-256), never re-hosted. Found through Phosphene (MIT).
FAST3 = {"repo": "Kijai/MiniMax-H3_comfy", "revision": "098f8c48fccead9a93191c166ca31a130659d3bd",
         "file": "loras/minimax_h3_taomate_3step_lora_avg_rank_19_bf16.safetensors", "bytes": 181697688,
         "sha256": "de9663d974a884b477556748239c6f28239f7ca1825be270f98f023ff5dab6a7", "steps": 3,
         "page": "https://huggingface.co/TaoLiveAIGC/TaoMate-H3"}
# 🧱🧱 Full BF16: the video model's original, unquantized weights (Comfy-Org's pruned BF16 repack, the same pixels as
# MiniMax's 66 GB BF16 file), read as they are, for Macs with 64 GB+. Pinned to the commit that added it; checked by
# SHA-256 once downloaded (a "<file>.ok" note beside it). The turbo LoRA and decoders are the ones above.
BF16 = {"path": "diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors",
        "revision": "692fad86c2884d799044955bfdcd9a5bdccd98a9",
        "sha256": "a32572fb90b5508b201ec7c2eddcc184b13ddfd3c6f6d2cf06a0b46535d541b4", "gb": 40.2}
PRECISIONS = {"4bit": 0, "8bit": 32, "bf16": 64}  # 🧱 which copy of the video model draws, and the memory each needs (GB)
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
    return {"dit": dit, "vae": vae, "audio_vae": audio, "lora": lora, "dit_bf16": d / BF16["path"]}


def bf16_ready():
    p = files()["dit_bf16"]
    return p.exists() and p.with_name(p.name + ".ok").exists()


def precision_for(asked, ram_gb):
    """The copy that draws: what was asked, if this Mac has the memory for it (else the next one down)."""
    order = ["bf16", "8bit", "4bit"]
    asked = asked if asked in PRECISIONS else "4bit"
    for p in order[order.index(asked):]:
        if ram_gb >= PRECISIONS[p]:
            return p
    return "4bit"


def download_bf16(on_event, cancel_event=None):
    """🧱🧱 the original BF16 video model (about 40 GB), resumable, then checked against its SHA-256."""
    import hashlib
    import urllib.request
    if not licence_accepted():
        raise VideoError(f"Accept the {LICENCE_NAME} first.")
    if bf16_ready():
        return
    dest = files()["dit_bf16"]
    url = f"https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/{BF16['revision']}/{BF16['path']}"
    if not dest.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "ProtoartStudio", "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:  # the size, from the server ("bytes 0-0/<total>")
            size = int((r.headers.get("Content-Range") or "/0").rsplit("/", 1)[-1] or 0)
        if size < 30e9:
            raise VideoError("Couldn't find the size of the full BF16 video model; try again later.")
        if h3_engine.free_gb(dest.parent if dest.parent.exists() else downloads()) < size / 2**30 + 2:
            raise VideoError(f"🧱🧱 Full BF16 needs about {size / 1e9:.0f} GB free in the downloaded-models folder.")
        got, last = [0], [0.0]

        def tick(n):
            got[0] += n
            if time.time() - last[0] > 1.5:
                last[0] = time.time()
                on_event({"type": "download", "done": got[0], "total": size})

        try:
            h3_engine._fetch(url, dest, size, tick, cancel_event)
        except h3_engine.Cancelled:
            raise
        except Exception as e:  # noqa: BLE001
            raise VideoError(f"Couldn't download the full BF16 video model ({str(e)[:200]}). Check the internet "
                             "connection and try again: it carries on where it stopped.")
    on_event({"type": "verify"})
    h, n = hashlib.sha256(), 0
    with open(dest, "rb") as fh:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise h3_engine.Cancelled()
            b = fh.read(16 << 20)
            if not b:
                break
            h.update(b)
            n += len(b)
    if h.hexdigest() != BF16["sha256"]:
        raise VideoError(f"The full BF16 video model ({dest.name}) didn't match its checksum, so it isn't used. "
                         "Move it out of the downloads folder and try again.")
    dest.with_name(dest.name + ".ok").write_text(json.dumps({"sha256": BF16["sha256"], "bytes": n}))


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
            "url": LICENCE_URL, "sizes": SIZES, "lengths": LENGTHS, "steps": STEPS, "fast": _fast_status(),
            "fast3": {"ready": fast3_ready(), "download_mb": round(FAST3["bytes"] / 1e6), "steps": FAST3["steps"]},
            "precision": {"bf16_ready": bf16_ready(), "bf16_gb": BF16["gb"], "min_ram": PRECISIONS}}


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


def fast3_path():
    return downloads() / "fast3" / Path(FAST3["file"]).name


def fast3_ready():
    return _have(fast3_path(), FAST3["bytes"])


def download_fast3(on_event, cancel_event=None):
    """The 3-step adapter (182 MB), once; checked against its SHA-256 before it's kept."""
    import hashlib
    if not licence_accepted():
        raise VideoError(f"Accept the {LICENCE_NAME} first.")
    if fast3_ready():
        return
    dest = fast3_path()
    url = f"https://huggingface.co/{FAST3['repo']}/resolve/{FAST3['revision']}/{FAST3['file']}"
    got, last = [0], [0.0]

    def tick(n):
        got[0] += n
        if time.time() - last[0] > 1.5:
            last[0] = time.time()
            on_event({"type": "download", "done": got[0], "total": FAST3["bytes"]})

    try:
        h3_engine._fetch(url, dest, FAST3["bytes"], tick, cancel_event)
    except h3_engine.Cancelled:
        raise
    except Exception as e:  # noqa: BLE001
        raise VideoError(f"Couldn't download the 3-step adapter ({str(e)[:200]}). Check the internet connection and "
                         "try again.")
    h = hashlib.sha256()
    with open(dest, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != FAST3["sha256"]:
        dest.unlink(missing_ok=True)
        raise VideoError("The 3-step adapter didn't match its checksum, so it was deleted. Try again.")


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


HOLD_SECONDS = 22 / 24  # ➕ continue a clip: the previous clip's last 22 frames are held at the start (h3_video.HOLD_FRAMES)
CONT_FIRST = ("➕ A part that continues a clip starts where the clip ends, so it can't also start from a picture: remove "
              "🖼 Start from this picture (a ⭐ Reference or 🏁 End on this picture still work).")
CONT_GONE = ("The clip to continue isn't complete on this Mac any more (its .mp4, .wav or saved motion file is missing): "
             "continue a clip made with this version of the app.")
UPSCALER = "realesrgan_x2plus"  # 🔍 Enlarge 2×: the most natural fur of the three tried on the bear test


def star_prompt(prompt, refs):
    """⭐ Reference: the picture is <Picture 1> for the model; say so when the description doesn't."""
    if refs and "picture 1" not in prompt.lower():
        return "The subject of <Picture 1> is the star of this clip. " + prompt
    return prompt


def clip(python, prompt, width, height, seconds, seed, on_event=lambda ev: None, cancel_event=None, steps=STEPS,
         refs=(), first=None, fast=False, enlarge=False, last=None, quick3=False, cont=None, loras=(), speed_lora=None,
         refmods=(), precision="4bit", decoder=None):
    """One clip -> {"video": .mp4 (no sound), "audio": .wav, "poster": .png, "frames", "timings"} in a temp folder the
    caller moves from (work["dir"]).
    refs: ⭐ Reference (pictures the clip is about; <Picture 1>…); first: 🖼 Start from this picture (the clip's
    first frame); last: 🏁 End on this picture (its last frame; with first: the motion from one to the other).
    References and start / end pictures can go together (e.g. the start picture, and a close-up of the person in it).
    cont: ➕ continue a clip ({"latents", "video", "audio"} of the clip so far, at this size, not enlarged): its last
    ~0.9 s is held at the start of this part, and the result is the whole clip with this part joined on. fast: ⚡ Fast draft with H3-Tiny (6 steps, no LoRA). quick3: ⚡ 3 steps (the full model with the 3-step adapter). enlarge: every frame 2× with Real-ESRGAN after (True), or "steppe": the latents doubled by Steppe-H3-Video before the decoder.
    loras: 🎚 your LoRAs on top [(file, strength)]; speed_lora: your ⚡ turbo LoRA in place of the app's own (8 steps).
    refmods: 🧬 RefMods [{path, strength, copies}] (h3_refmod): people / things as ready-made reference latents,
    named <Subject 1>… in the prompt.
    The prompt gets its guards first (h3_guards: no sung lines, no invented rings, no "…" in spoken words)."""
    import h3_guards
    prompt, guards = h3_guards.apply(prompt)
    refs = [str(r) for r in (refs or []) if r]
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
    if cont:
        if first:
            raise VideoError(CONT_FIRST)
        cont = {k: str(cont.get(k) or "") for k in ("latents", "video", "audio")}
        if not all(Path(v).is_file() for v in cont.values()):
            raise VideoError(CONT_GONE)
        seconds = float(seconds) + HOLD_SECONDS  # (the held start is drawn too, then left out)
    f, hf = files(), h3_engine.files()
    if fast:
        f = {**f, "dit": h3_tiny.best(), "lora": ""}
        steps = h3_tiny.STEPS
    if quick3 and not fast:
        if not fast3_ready():
            raise VideoError("⚡ 3 steps' adapter isn't on this Mac yet.")
    sched = None
    if not fast and precision == "bf16":  # 🧱🧱 the original BF16 weights (64 GB+ Macs)
        if not bf16_ready():
            raise VideoError("🧱🧱 The full BF16 video model isn't on this Mac yet.")
        f = {**f, "dit": f["dit_bf16"]}
    elif not fast and precision != "8bit" and four_ready():  # ⚡ the 4-bit copy and the LoRA on this Mac's drive: much less to read every step
        f = {**f, **four_files()}
    if not fast and precision in ("8bit", "bf16"):  # the finer prompt reader too, when it's here
        if precision == "bf16" and h3_engine.bf16_downloaded():
            hf = {**hf, "text": hf["text_bf16"]}
        elif h3_engine._have(h3_engine.FILES[1]):
            hf = {**hf, "text": hf["text_int8"]}
    if quick3 and not fast:  # the 3-step adapter in place of the 8-step turbo LoRA, on its own schedule
        f = {**f, "lora": fast3_path()}
        steps, sched = FAST3["steps"], "fast3"
    if speed_lora and not fast and not quick3:  # 🎚 your turbo LoRA in place of the app's own, at its 8 steps
        f = {**f, "lora": str(speed_lora)}
        steps = STEPS
    work = Path(tempfile.mkdtemp(prefix="h3v-", dir=str(paths.HOME / "tmp") if (paths.HOME / "tmp").exists() else None))
    (work / "request.json").write_text(json.dumps({
        "prompt": star_prompt(prompt, refs), "width": int(width), "height": int(height), "seconds": float(seconds),
        "seed": int(seed) % 2**31, "steps": int(steps), "schedule": sched, "refs": refs, "first": first or None, "last": last or None,
        "refmods": list(refmods or []), "hold": cont or None, "decoder": decoder or None, "loras": [[str(p), float(w)] for p, w in (loras or [])] if not fast else [],
        "paths": {"text": str(hf["text"]), "tokenizer": str(hf["tokenizer"]), "dit": str(f["dit"]),
                  "lora": str(f["lora"]), "vae": str(f["vae"]), "audio_vae": str(f["audio_vae"])}}))
    timings = {}
    steppe = enlarge == "steppe"  # 🌾 the latents doubled before the decoder, in place of Real-ESRGAN after it
    if steppe:
        on_event({"type": "stage", "stage": "steppe_get"})
        sf = steppe_file(download=True)
        req = json.loads((work / "request.json").read_text())
        req["steppe"] = {"file": str(sf), "steps": STEPPE["steps"]}
        (work / "request.json").write_text(json.dumps(req))
        enlarge = False
    stages = ["text"] + (["refs"] if refs or first or last or refmods else []) + ["dit"] + (["steppe"] if steppe else []) + ["vae"]
    try:
        for s in stages:
            on_event({"type": "stage", "stage": s})
            done = h3_engine._run(python, ["stage", s, work], on_event, cancel_event, worker=WORKER)
            timings[s] = (done or {}).get("seconds")
            if s == "vae":
                timings["frames"] = (done or {}).get("frames")
                timings["sound"] = (done or {}).get("levelled")
        if enlarge and (work / "video.mp4").exists():  # (➕ a later part joins onto the clip at its made size)
            shutil.copyfile(work / "video.mp4", work / "video_base.mp4")
        if enlarge:
            on_event({"type": "stage", "stage": "enlarge"})
            t = time.time()
            _enlarge(python, work, on_event, cancel_event)
            timings["enlarge"] = round(time.time() - t, 1)
    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return {"dir": str(work), "video": str(work / "video.mp4"), "audio": str(work / "audio.wav"),
            "poster": str(work / "poster.png"), "latents": str(work / "latents.npz"), "base": str(work / "video_base.mp4"),
            "timings": timings, "guards": guards, "prompt_used": prompt}


# 🌾 Steppe-H3-Video (TensorForger): a 260M latent upscaler for H3 video, before the decoder; the weights are under the
# MiniMax H3 Community License (the code, vendor/steppe_h3, is MIT): fetched on this Mac when asked, never shipped
STEPPE = {"repo": "TensorForger/Steppe-H3-Video", "file": "steppe_h3_video_259M_4step.safetensors", "steps": 4}


def steppe_file(download=False):
    """The Steppe-H3-Video file here (downloaded first when asked), or None."""
    from huggingface_hub import hf_hub_download
    try:
        return hf_hub_download(STEPPE["repo"], STEPPE["file"], local_files_only=True)
    except Exception:
        if not download:
            return None
    import net
    was = net.is_online()
    net.set_online(True)
    try:
        return hf_hub_download(STEPPE["repo"], STEPPE["file"])
    finally:
        net.set_online(was)


def UPSCALER_RUN(python, work, factor, upscaler, on_progress, cancel_event=None):
    """h3_video_upscale.py on work/video.mp4 (any Real-ESRGAN upscaler, any factor) -> work/video_<factor>x….mp4;
    on_progress({"step", "steps"}). (🔍 Video → Make a video bigger.)"""
    import re
    import subprocess
    p = subprocess.Popen([str(python), str(HERE / "h3_video_upscale.py"), str(work), f"{float(factor):g}", upscaler],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(HERE))
    tail = []
    for line in p.stdout:
        tail = (tail + [line.rstrip()])[-12:]
        if cancel_event is not None and cancel_event.is_set():
            p.kill()
            raise h3_engine.Cancelled()
        m = re.search(r"frame (\d+)/(\d+)", line)
        if m:
            on_progress({"step": int(m.group(1)), "steps": int(m.group(2))})
    if p.wait() != 0:
        raise VideoError("Making the video bigger failed:\n" + "\n".join(tail[-6:]))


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

"""🖥 Protoart Studio PC: MiniMax-H3 on an NVIDIA card through diffusers' own MiniMax-H3 pipelines (modular, from
MiniMax's repositories), in place of the Mac's MLX engine (h3_engine / h3_video_engine).

  picture(): MiniMax-H3-Image (MiniMaxAI/MiniMax-H3-Image; its Qwen3-VL prompt reader comes from MiniMaxAI/MiniMax-H3),
             text to picture, or an edit from reference pictures.
  clip():    MiniMax-H3 video with sound (MiniMaxAI/MiniMax-H3): from words (t2va), a first and/or last picture
             (fl2va), or reference pictures (ref2va).
Both models are guidance-distilled (no negative prompt, no guidance, fixed steps). They're big (the 33B transformer in
bf16, plus the 32B reader): on cards with less memory than that, diffusers keeps only the working part on the card
(model offload), so a 64 GB+ PC is needed. Weights: MiniMax H3 Community License (accepted in the app first).
"""
import json
import shutil
import tempfile
import time
import wave
from pathlib import Path

import paths

IMAGE_REPO = "MiniMaxAI/MiniMax-H3-Image"
VIDEO_REPO = "MiniMaxAI/MiniMax-H3"
FPS = 24
MIN_RAM_GB = 64

_pipes = {}  # (repo, workflow) -> loaded pipeline (one at a time)


class H3PcError(Exception):
    pass


def _load(repo, workflow=None, loras=(), on_event=lambda ev: None):
    import torch
    key = (repo, workflow, json.dumps([list(x) for x in loras or []]))
    if key in _pipes:
        return _pipes[key]
    _pipes.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    on_event({"type": "status", "msg": "Loading MiniMax-H3 on the graphics card (the first time it downloads)…"})
    import pc_worker
    kw = {"workflow": workflow} if workflow else {}
    dt = torch.bfloat16 if not torch.cuda.is_available() or torch.cuda.is_bf16_supported() else torch.float16
    pipe = pc_worker.modular_pipeline(repo, dt, "cuda" if torch.cuda.is_available() else "cpu", **kw)
    for i, (f, w) in enumerate(loras or []):  # 🎚 your MiniMax-H3 LoRAs
        pipe.load_lora_weights(str(f), adapter_name=f"l{i}")
    if loras:
        pipe.set_adapters([f"l{i}" for i in range(len(loras))], adapter_weights=[float(w) for _, w in loras])
    _pipes[key] = pipe
    return pipe


def _gen(seed):
    import torch
    return torch.Generator("cpu").manual_seed(int(seed) % 2**32)


def picture(prompt, out, width, height, seed, refs=(), loras=(), on_event=lambda ev: None):
    """One MiniMax-H3-Image picture (PNG) -> out."""
    from PIL import Image
    pipe = _load(IMAGE_REPO, loras=loras, on_event=on_event)
    kw = dict(prompt=prompt, height=int(height), width=int(width), generator=_gen(seed))
    if refs:
        kw["image"] = [Image.open(r).convert("RGB") for r in refs]
    on_event({"type": "stage", "stage": "dit"})
    t0 = time.time()
    imgs = pipe(**kw, output="images")
    img = imgs[0] if isinstance(imgs, (list, tuple)) else imgs
    img.save(out)
    return {"dit": round(time.time() - t0, 1)}


def _write_mp4(frames, path):
    import cv2
    import numpy as np
    arr = [np.asarray(f.convert("RGB") if hasattr(f, "convert") else f) for f in frames]
    if arr and arr[0].dtype != np.uint8:
        arr = [(np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8) for a in arr]
    h, w = arr[0].shape[:2]
    for codec in ("avc1", "mp4v"):
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), FPS, (w, h))
        if vw.isOpened():
            for a in arr:
                vw.write(cv2.cvtColor(a, cv2.COLOR_RGB2BGR))
            vw.release()
            return len(arr), arr
    raise H3PcError("couldn't write the video file")


def _write_wav(audio, rate, path):
    import numpy as np
    a = audio.detach().float().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio, dtype=np.float32)
    a = np.squeeze(a)
    if a.ndim == 1:
        a = a[None]
    if a.shape[0] > a.shape[-1]:  # (samples, channels) -> (channels, samples)
        a = a.T
    pcm = (np.clip(a, -1, 1) * 32767).astype("<i2").T.copy()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(int(rate))
        w.writeframes(pcm.tobytes())


def clip(prompt, width, height, seconds, seed, on_event=lambda ev: None, cancel_event=None, refs=(), first=None,
         last=None, loras=(), fast=False):
    """One clip with sound -> {"dir", "video", "audio", "poster", "timings", …} like h3_video_engine.clip."""
    from PIL import Image
    workflow = "ref2va" if refs else None
    pipe = _load(VIDEO_REPO, workflow, loras, on_event)
    frames = int(round(float(seconds) * FPS)) + 1
    kw = dict(prompt=prompt, height=int(height), width=int(width), num_frames=frames, generator=_gen(seed))
    if first:
        kw["image"] = Image.open(first).convert("RGB")
    if last:
        kw["last_image"] = Image.open(last).convert("RGB")
    if refs:
        kw["references"] = [Image.open(r).convert("RGB") for r in refs]
    on_event({"type": "stage", "stage": "dit"})
    t0 = time.time()
    res = pipe(**kw, output=["videos", "audio", "sampling_rate"])
    if cancel_event is not None and cancel_event.is_set():
        raise H3PcError("Stopped")
    t_dit = time.time() - t0
    work = Path(tempfile.mkdtemp(prefix="h3pc-", dir=str(paths.HOME / "tmp") if (paths.HOME / "tmp").exists() else None))
    vids = res["videos"]
    video = vids[0] if isinstance(vids, (list, tuple)) and vids and isinstance(vids[0], (list, tuple)) else vids
    n, arr = _write_mp4(video, work / "video.mp4")
    Image.fromarray(arr[len(arr) // 2]).save(work / "poster.png")
    audio = res.get("audio")
    if audio is not None:
        _write_wav(audio[0] if getattr(audio, "ndim", 0) == 3 else audio, res.get("sampling_rate") or 48000, work / "audio.wav")
    else:
        shutil.copyfile(Path(__file__).with_name("silence.wav"), work / "audio.wav") if Path(__file__).with_name("silence.wav").exists() \
            else _write_wav([[0.0] * 4800], 48000, work / "audio.wav")
    return {"dir": str(work), "video": str(work / "video.mp4"), "audio": str(work / "audio.wav"),
            "poster": str(work / "poster.png"), "latents": "", "base": "",
            "timings": {"dit": round(t_dit, 1), "frames": n}, "guards": [], "prompt_used": prompt}

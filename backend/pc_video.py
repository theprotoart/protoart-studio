"""🖥 Protoart Studio PC: LTX-2.3 (video with sound) and Wan 2.2 5B on an NVIDIA card through diffusers, in place of the
Mac's MLX ports (video_more.py runs them on the Mac). Same results dict as video_more.clip, plus the sound as a .wav.

  LTX-2.3:  diffusers/LTX-2.3-Distilled-Diffusers (⚡ Fast, 8 steps, no guidance) or diffusers/LTX-2.3-Diffusers
            (🎯 Best), LTX2Pipeline / LTX2ImageToVideoPipeline. LTX-2 Community License (accepted in the app).
  Wan 2.2:  Wan-AI/Wan2.2-TI2V-5B-Diffusers, WanPipeline / WanImageToVideoPipeline. Apache-2.0.
Both offload to the computer's memory on cards with less video memory (model CPU offload)."""
import time
import wave
from pathlib import Path

PC_MODELS = {
    "ltx23_q4": {"kind": "ltx", "fast": "diffusers/LTX-2.3-Distilled-Diffusers", "best": "diffusers/LTX-2.3-Diffusers"},
    "wan22_5b": {"kind": "wan", "fast": "Wan-AI/Wan2.2-TI2V-5B-Diffusers", "best": "Wan-AI/Wan2.2-TI2V-5B-Diffusers"},
    # LTX-2.5: Lightricks' own diffusers pack (the distilled model; its sampling schedule is in the repo, so no step
    # count is passed). The full model (transformer_full/) isn't fetched: ~72 GB instead of ~110 GB. 64 GB+ PCs.
    "ltx25_q4": {"kind": "ltx", "fast": "Lightricks/LTX-2.5-Diffusers", "best": "Lightricks/LTX-2.5-Diffusers",
                 "own_schedule": True, "min_ram_gb": 64},
}
_pipe = {}


def _load(cls_name, repo, on_event):
    import torch
    import diffusers
    key = (cls_name, repo)
    if key in _pipe:
        return _pipe[key]
    _pipe.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    on_event({"type": "phase", "label": "loading the model on the graphics card (the first time it downloads)"})
    dt = torch.bfloat16 if not torch.cuda.is_available() or torch.cuda.is_bf16_supported() else torch.float16
    pipe = getattr(diffusers, cls_name).from_pretrained(repo, torch_dtype=dt)
    if torch.cuda.is_available():
        pipe.enable_model_cpu_offload()
    _pipe[key] = pipe
    return pipe


def _frames_to_mp4(frames, path, fps):
    import cv2
    import numpy as np
    arr = []
    for f in frames:
        a = np.asarray(f.convert("RGB")) if hasattr(f, "convert") else np.asarray(f)
        if a.dtype != np.uint8:
            a = (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)
        arr.append(a)
    h, w = arr[0].shape[:2]
    for codec in ("avc1", "mp4v"):
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (w, h))
        if vw.isOpened():
            for a in arr:
                vw.write(cv2.cvtColor(a, cv2.COLOR_RGB2BGR))
            vw.release()
            return len(arr), w, h
    raise RuntimeError("couldn't write the video file")


def _wav(audio, rate, path):
    import numpy as np
    a = audio.detach().float().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio, dtype=np.float32)
    a = np.squeeze(a)
    if a.ndim == 1:
        a = a[None]
    if a.shape[0] > a.shape[-1]:
        a = a.T
    pcm = (np.clip(a, -1, 1) * 32767).astype("<i2").T.copy()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(int(rate))
        w.writeframes(pcm.tobytes())
    return str(path)


def clip(mid, prompt, width, height, seconds, seed, work, on_event, cancel_event=None, quality="fast", first=None,
         last=None):
    import torch
    from PIL import Image
    m = PC_MODELS[mid]
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    fps = 24
    gen = torch.Generator("cpu").manual_seed(int(seed) % 2**32)
    if m["kind"] == "ltx":
        frames = int(round(float(seconds) * fps / 8)) * 8 + 1
        repo = m["best" if quality == "best" else "fast"]
        cls = "LTX2ImageToVideoPipeline" if first else "LTX2Pipeline"
        pipe = _load(cls, repo, on_event)
        steps = 8 if m.get("own_schedule") else 40 if quality == "best" else 8
        kw = dict(prompt=prompt, width=int(width), height=int(height), num_frames=frames, frame_rate=float(fps),
                  generator=gen)
        if not m.get("own_schedule"):
            kw["num_inference_steps"] = steps
            if quality != "best":
                kw["guidance_scale"] = 1.0
        if first:
            kw["image"] = Image.open(first).convert("RGB")
    else:
        frames = min(121, int(round(float(seconds) * fps / 4)) * 4 + 1)
        cls = "WanImageToVideoPipeline" if first else "WanPipeline"
        pipe = _load(cls, m["fast"], on_event)
        steps = 50 if quality == "best" else 30
        kw = dict(prompt=prompt, width=int(width), height=int(height), num_frames=frames, num_inference_steps=steps,
                  guidance_scale=5.0, generator=gen)
        if first:
            kw["image"] = Image.open(first).convert("RGB")
    if last and m["kind"] != "ltx":
        raise RuntimeError("Wan starts from a picture but can't end on one: take 🏁 End off, or use LTX.")

    def cb(p, i, t, k):
        if cancel_event is not None and cancel_event.is_set():
            p._interrupt = True
        on_event({"type": "step", "step": i + 1, "steps": steps})
        return k

    t0 = time.time()
    out = pipe(**kw, callback_on_step_end=cb)
    video = out.frames[0]
    n, w, h = _frames_to_mp4(video, work / "clip.mp4", fps)
    audio = None
    if getattr(out, "audio", None) is not None:
        rate = getattr(getattr(pipe, "vocoder", None), "config", None)
        rate = getattr(rate, "output_sampling_rate", None) or getattr(pipe, "audio_sampling_rate", 24000)
        audio = _wav(out.audio[0], rate, work / "clip.wav")
    return {"video": str(work / "clip.mp4"), "audio_wav": audio, "width": w, "height": h, "frames": n,
            "seconds": round(time.time() - t0, 1)}

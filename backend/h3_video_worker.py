"""🎬 MiniMax-H3 video, one stage per process (run with the fast engine's Python, like h3_worker.py):

  python h3_video_worker.py stage text|refs|dit|vae <work folder>

request.json in the work folder: prompt, width, height, seconds, seed, steps, refs (pictures, optional) and paths
{text, tokenizer, dit, lora,
vae, audio_vae}. Each stage leaves its result in the folder for the next: embedding.safetensors, latents.npz, then
video.mp4 + audio.wav + sheet.png. Progress and results are JSON lines on stdout."""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))
sys.path.insert(0, str(HERE))


def out(**kw):
    print(json.dumps(kw), flush=True)


def stage(name, work):
    import mlx.core as mx
    import h3_video as hv
    work = Path(work)
    req = json.loads((work / "request.json").read_text())
    p = req["paths"]
    t = time.time()
    refs = list(req.get("refs") or [])
    # 🖼 keyframes (FL2VA): your picture as the first (and/or last) frame, stretched onto the clip's canvas; with ⭐
    # references too, the references come first (Picture 1…) and the keyframes after them
    keys = [(a, req[a]) for a in ("first", "last") if req.get(a)]
    anchors = ([None] * len(refs) + [a for a, _ in keys]) if keys else None
    exact = [False] * len(refs) + [True] * len(keys)
    if keys:
        refs = refs + [str(hv.fit_keyframe(f, req["width"], req["height"], work / f"keyframe_{a}.png")) for a, f in keys]
    # 🧬 RefMods (h3_refmod): ready-made reference latents after the pictures and keyframes, with no vision block in
    # the prompt (<Subject 1>… in the words); each copy is its own reference
    mods = list(req.get("refmods") or [])
    if mods and anchors is not None:
        anchors = None  # (filled in by the refs / dit stages once the copies are counted)
    if name == "text":
        if refs:  # 🐱 reference pictures (Ref2VA): "<Picture i>: " + each one's vision block, then the prompt
            e, tags = hv.encode_prompt_refs(p["text"], p["tokenizer"], req["prompt"], refs)
            mx.save_safetensors(str(work / "embedding.safetensors"), {"embedding": e, "tags": tags})
        else:
            e = hv.encode_prompt(p["text"], p["tokenizer"], req["prompt"])
            mx.save_safetensors(str(work / "embedding.safetensors"), {"embedding": e})
        out(type="done", stage=name, seconds=round(time.time() - t, 1), tokens=int(e.shape[0]))
    elif name == "refs":
        zs = hv.encode_references(p["vae"], refs, exact=exact) if refs else []
        if mods:
            import h3_refmod
            zs = zs + h3_refmod.blocks(mods, lambda f: np.asarray(mx.load(f)["latent"].astype(mx.float32)))
        np.savez(work / "references.npz", *zs)
        out(type="done", stage=name, seconds=round(time.time() - t, 1), sizes=[list(z.shape) for z in zs],
            peak_gb=round(mx.get_peak_memory() / 1e9, 2))
    elif name == "dit":
        loaded = mx.load(str(work / "embedding.safetensors"))
        e, tags = loaded["embedding"], loaded.get("tags")
        zs = []
        if refs or mods:
            f = np.load(work / "references.npz")
            zs = [f[f"arr_{i}"] for i in range(len(f.files))]
        if mods and keys:  # references (pictures), the keyframes, then the RefMods' copies (plain references)
            anchors = [None] * (len(refs) - len(keys)) + [a for a, _ in keys] + [None] * (len(zs) - len(refs))
        hold = None
        if req.get("hold"):  # ➕ continue a clip: its end is held at the start of this one
            z = np.load(req["hold"]["latents"])
            v, a = z["video"], z["audio"]
            half = a.shape[0] // 2
            ka = hv.HOLD_AUDIO
            hold = (v[:, -hv.HOLD_LATENTS:], a[half - ka:half], a[2 * half - ka:])
        video, audio = hv.denoise(
            p["dit"], e, int(req["width"]), int(req["height"]), float(req["seconds"]), int(req["seed"]),
            int(req.get("steps") or 8), p.get("lora"),
            progress=lambda s, n, secs: out(type="progress", stage="dit", step=s, steps=n, seconds=round(secs, 1)),
            tags=None if tags is None else np.asarray(tags), refs=zs, anchors=anchors, sched=req.get("schedule"), hold=hold,
            extra_loras=req.get("loras") or ())
        np.savez(work / "latents.npz", video=video, audio=audio)
        out(type="done", stage=name, seconds=round(time.time() - t, 1), peak_gb=round(mx.get_peak_memory() / 1e9, 2),
            lora_layers=hv.LORA_HITS.get("layers"))
    elif name == "steppe":  # 🌾 Steppe-H3-Video (TensorForger; MIT code, MiniMax H3 licence weights): the video latents
        # made twice as big by a small generative upscaler, before the decoder (vendor/steppe_h3, PyTorch on the GPU)
        import torch
        sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))
        from steppe_h3 import UpscaleSettings, load_upscaler_file
        z = np.load(work / "latents.npz")
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        up = load_upscaler_file(req["steppe"]["file"], dtype=torch.bfloat16 if dev in ("mps", "cuda") else torch.float32)
        up.model.to(dev)
        lat = torch.from_numpy(np.ascontiguousarray(z["video"], np.float32))[None]
        n = [0]

        def tick():
            n[0] += 1
            out(type="progress", stage="steppe", step=n[0], steps=int(req["steppe"].get("steps") or 4))
        big = up.upscale(lat, UpscaleSettings(spatial=True, temporal=bool(req["steppe"].get("fps2")), seed=int(req.get("seed") or 0)),
                         device=dev, on_pass=tick)[0].numpy()
        np.savez(work / "latents_big.npz", video=big, audio=z["audio"])
        del up
        if dev == "mps":
            torch.mps.empty_cache()
        out(type="done", stage=name, seconds=round(time.time() - t, 1), size=list(big.shape))
    elif name == "vae":
        zfile = work / ("latents_big.npz" if (work / "latents_big.npz").exists() else "latents.npz")
        z = np.load(zfile)
        dec = req.get("decoder")
        if dec:  # ⚡ Sol-H3-VAE / ✨ CrispVAE (h3_fast_vae): in its own process on the GPU, then on as usual
            frames = fast_decode(dec, zfile, work)
        else:
            frames = hv.decode_video(p["vae"], z["video"],
                                     progress=lambda d, n: out(type="progress", stage="vae", step=d, steps=n))
        hold = req.get("hold")
        if hold:  # ➕ the held start is the previous clip's end: left out, and this part joined after the clip so far
            frames = frames[hv.HOLD_FRAMES:]
            total = hv.write_joined(work / "video.mp4", hold["video"], frames)
        else:
            hv.write_video(work / "video.mp4", frames)
            total = int(frames.shape[0])
        sheet = hv.contact_sheet(frames, work / "sheet.png")
        from PIL import Image
        Image.fromarray((frames[len(frames) // 2] * 255 + 0.5).astype(np.uint8)).save(work / "poster.png")
        t_video = time.time() - t
        sound = hv.decode_audio(p["audio_vae"], z["audio"])
        import h3_loudness
        if hold:
            sound = sound[:, int(round(hv.HOLD_FRAMES / hv.FPS * hv.SAMPLE_RATE)):]
        sound, lv = h3_loudness.level(sound, hv.SAMPLE_RATE)  # 🔊 every clip at one loudness
        if hold:
            sound = np.concatenate([hv.read_wav(hold["audio"]), sound], 1)
        hv.write_wav(work / "audio.wav", sound)
        out(type="done", stage=name, seconds=round(time.time() - t, 1), video_s=round(t_video, 1),
            frames=total, part_frames=int(frames.shape[0]), size=list(frames.shape[1:3]), sheet=sheet,
            loudness=round(float(np.sqrt(np.mean(sound ** 2))), 4), levelled=lv, peak_gb=round(mx.get_peak_memory() / 1e9, 2))
    else:
        raise SystemExit(f"unknown stage {name}")


def fast_decode(dec, zfile, work):
    """The clip's frames ((F, H, W, 3) float32 in [0, 1]) from h3_fast_vae_run.py, its progress passed on."""
    import subprocess
    dest = Path(work) / "frames_fast.npy"
    p = subprocess.Popen([sys.executable, dec["runner"], dec["code"], dec["weights"], str(zfile), str(dest)],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    done = None
    for line in p.stdout:
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("type") == "progress":
            out(type="progress", stage="vae", step=ev["step"], steps=ev["steps"])
        elif ev.get("type") == "done":
            done = ev
    err = p.stderr.read()
    if p.wait() != 0 or done is None:
        raise SystemExit("the other video decoder stopped: " + (err.strip().splitlines() or ["no message"])[-1][:300])
    print("[h3] " + dec["kind"] + " decoder: " + json.dumps(done), file=sys.stderr, flush=True)
    frames = np.load(dest, mmap_mode="r").astype(np.float32) / 255.0
    try:
        dest.unlink()
    except OSError:
        pass
    return frames


if __name__ == "__main__":
    if sys.argv[1] == "stage":
        stage(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(f"unknown command {sys.argv[1]}")

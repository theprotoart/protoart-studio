"""🎬 MiniMax-H3 video, first real clip: runs the three stages (h3_video_worker.py), each in its own process, and
puts video.mp4, audio.wav, sheet.png and timings.json in the output folder. If a stage already finished (its file
is there), it is skipped, so the test can be stopped and run again.

  python h3_video_test.py <output folder> <text 4-bit file> <tokenizer> <dit> <lora or none> <video vae> <audio vae>
                          [prompt] [WxH] [seconds] [steps] [seed] [reference pictures, comma-separated] [first frame]"""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPT = ("A golden retriever puppy runs across a sunny meadow toward the camera, ears flapping, tall grass swaying; "
          "birds chirp and the puppy barks happily.")


def main():
    a = sys.argv[1:]
    work = Path(a[0]).resolve()
    work.mkdir(parents=True, exist_ok=True)
    w, h = (int(v) for v in (a[8] if len(a) > 8 else "480x480").split("x"))
    req = {"prompt": a[7] if len(a) > 7 and a[7] else PROMPT, "width": w, "height": h,
           "seconds": float(a[9]) if len(a) > 9 else 2.0, "steps": int(a[10]) if len(a) > 10 else 8,
           "seed": int(a[11]) if len(a) > 11 else 7,
           "refs": [r for r in (a[12].split(",") if len(a) > 12 else []) if r],
           "first": a[13] if len(a) > 13 and a[13] else None,
           "paths": dict(zip(["text", "tokenizer", "dit", "lora", "vae", "audio_vae"], a[1:7]))}
    if req["paths"]["lora"] in ("", "none", "-"):  # ⚡ H3-Tiny few-step needs no LoRA
        req["paths"]["lora"] = ""
    for k, v in [*req["paths"].items(), *(("reference picture", r) for r in req["refs"]), ("first frame", req["first"])]:
        if v and not Path(v).exists():
            raise SystemExit(f"missing {k}: {v}")
    old = work / "request.json"
    if old.exists() and json.loads(old.read_text()) != req:  # a different request: start over
        for f in ("embedding.safetensors", "references.npz", "latents.npz", "video.mp4", "audio.wav", "sheet.png"):
            (work / f).unlink(missing_ok=True)
    old.write_text(json.dumps(req, indent=1))
    timings = json.loads((work / "timings.json").read_text()) if (work / "timings.json").exists() else {}
    print(f"{w}x{h}, {req['seconds']} s, {req['steps']} steps, seed {req['seed']}\nprompt: {req['prompt']}\n"
          + (f"references: {', '.join(req['refs'])}\n" if req["refs"] else "")
          + (f"first frame: {req['first']}\n" if req["first"] else ""), flush=True)
    stages = [("text", "embedding.safetensors")] + ([("refs", "references.npz")] if req["refs"] or req["first"] else []) + \
        [("dit", "latents.npz"), ("vae", "audio.wav")]
    for name, made in stages:
        if (work / made).exists():
            print(f"[{name}] already done", flush=True)
            continue
        print(f"[{name}] …", flush=True)
        t = time.time()
        proc = subprocess.Popen([sys.executable, str(HERE / "h3_video_worker.py"), "stage", name, str(work)],
                                stdout=subprocess.PIPE, text=True, cwd=str(HERE))
        last = None
        for line in proc.stdout:
            line = line.strip()
            if not line.startswith("{"):
                continue
            ev = json.loads(line)
            last = ev
            if ev.get("type") == "progress":
                extra = f", {ev['seconds']} s" if "seconds" in ev else ""
                left = ""
                if ev["stage"] == "dit":
                    left = f" — about {round(ev['seconds'] * (ev['steps'] - ev['step']) / 60)} min to go"
                print(f"   {ev['stage']} {ev['step']}/{ev['steps']}{extra}{left}", flush=True)
        if proc.wait():
            raise SystemExit(f"[{name}] stopped with an error (see above)")
        timings[name] = {**(last or {}), "wall_s": round(time.time() - t, 1)}
        (work / "timings.json").write_text(json.dumps(timings, indent=1))
        print(f"[{name}] done in {round(time.time() - t)} s", flush=True)
    print(f"\nDone: {work / 'video.mp4'} and {work / 'audio.wav'}", flush=True)


if __name__ == "__main__":
    main()

"""✨ Enhance with Z-Engineer (BennyDaBall, Apache-2.0): 4B prompt-writing models fine-tuned from Z-Image-Turbo's own
text encoder (Qwen3 4B), V4 and V6. They're published only as full-size files and GGUF, so a one-time set-up on this
Mac downloads the full-size model (~8 GB, temporary), shrinks it to a 4-bit MLX version (~2.3 GB, kept with the
downloaded models) and deletes the full-size copy. It runs in the picture reader's environment (mlx-vlm, which brings mlx-lm).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import paths
import vlm

HERE = Path(__file__).resolve().parent

MODELS = {
    "zeng_v6": {"label": "Z-Engineer V6", "repo": "BennyDaBall/Z-Image-Engineer-V6",
                "page": "https://huggingface.co/BennyDaBall/Z-Image-Engineer-V6"},
    "zeng_v4": {"label": "Z-Engineer V4", "repo": "BennyDaBall/Qwen3-4b-Z-Image-Engineer-V4",
                "page": "https://huggingface.co/BennyDaBall/Qwen3-4b-Z-Image-Engineer-V4",
                "note": "built on an uncensored (abliterated) base: it writes whatever it's asked for"},
    # bigger general writers for Macs with the memory (not prompt-tuned: they're given the same brief as the
    # built-in writer for each model, e.g. Z-Image's 6-part rules). Apache-2.0, by DavidAU.
    "fable_9b": {"label": "Qwen3.5 9B Defiant Fable", "general": True, "min_ram": 16, "full_gb": 19.3, "keep_gb": 5.5,
                 "repo": "DavidAU/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP",
                 "revision": "60b8234bfe68666c2768b71ebf9a6cfea2bd2853",
                 "page": "https://huggingface.co/DavidAU/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP",
                 "note": "uncensored: it writes whatever it's asked for"},
    "fable_27b": {"label": "Qwen3.6 27B Fable Fusion", "general": True, "min_ram": 32, "full_gb": 0, "keep_gb": 16.9,
                  "ready_made": True,  # DavidAU's 27B as a ready 4-bit MLX copy (the original is 56 GB)
                  "repo": "philipjohnbasile/Qwen3.6-27B-Fable-Fusion-711-MTPLX-4bit",
                  "revision": "4e63f04c4374d5128d0c747f631822c5839ff1ff",
                  "page": "https://huggingface.co/DavidAU/Qwen3.6-27B-Fable-Fusion-711-Uncensored-Heretic-NM-DAU-NEO-MAX-MTP-GGUF",
                  "note": "uncensored: it writes whatever it's asked for"},
    # 💎 Google's Gemma 4 E4B (Apache-2.0, Apr 2026): ~4B effective parameters, shrunk to 4-bit MLX on this Mac from
    # Google's own files (~16 GB download, temporary; ~5 GB kept). Given the built-in writer's brief, like the others.
    # Needs an mlx-lm that knows Gemma 4 (0.31+): set-up updates it if it doesn't.
    "gemma4_e4b": {"label": "Gemma 4 E4B (Google)", "general": True, "min_ram": 8, "full_gb": 16.0, "keep_gb": 5.2,
                   "repo": "google/gemma-4-E4B-it", "needs_arch": "gemma4",
                   "page": "https://huggingface.co/google/gemma-4-E4B-it",
                   "note": "Google's model: it may decline some requests", "style": True, "llama_under_16": True},
    # 🧪 NVIDIA's Dory 1.0 4B (OpenMDW-1.1): not an MLX model: llama-server built on this Mac from NVIDIA's llama.cpp
    # branch, with NVIDIA's own 4-bit file (dory_llama.py). Given the built-in writer's brief, like the general writers
    "dory_4b": {"label": "Dory 1.0 4B (NVIDIA · experimental)", "general": True, "runtime": "llama", "min_ram": 8,
                "full_gb": 3.7, "keep_gb": 3.7, "repo": "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF",
                "page": "https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF",
                "note": "experimental: set-up builds NVIDIA's llama.cpp branch on this Mac (needs Apple's command line "
                        "tools and cmake), then downloads 3.7 GB"},
}
FULL_GB, KEEP_GB = 8.1, 2.4


def _llama(mid):
    """Runs through llama.cpp: Dory always; Gemma 4 E4B on Macs under 16 GB (MLX can't hold its 5.6 GB per-layer
    embedding in one Metal buffer there: dory_llama's Gemma section)."""
    m = MODELS.get(mid, {})
    if m.get("runtime") == "llama":
        return True
    ram = _ram_gb()
    return bool(m.get("llama_under_16") and ram and ram < 16)


def _gemma_gguf(mid):
    return _llama(mid) and mid == "gemma4_e4b"


def _sizes(mid):
    m = MODELS[mid]
    if _gemma_gguf(mid):
        return 4.6, 4.6  # (the ready-made 4-bit GGUF: no full-size download)
    return float(m.get("full_gb", FULL_GB)), float(m.get("keep_gb", KEEP_GB))


def _ram_gb():
    try:
        import psutil
        return psutil.virtual_memory().total / 1e9
    except Exception:  # noqa: BLE001
        return 0.0

# Our own wording of the author's recommended brief (one paragraph, staging, light, optics, no meta talk)
SYSTEM = ("You are a prompt engineer for text-to-image models. Treat the user's idea as production intent and expand "
          "it into one polished paragraph of about 150 to 220 words. Keep the subject, action, setting, mood and every "
          "explicit detail exactly as given. Add concrete staging in the foreground, midground and background, "
          "plausible lighting with its direction and colour, textures and materials, and lens, framing and depth of "
          "field (keep any the user gave). Never repeat a phrase. No camera brand names, no bullet points, no line "
          "breaks, no meta commentary. Output the paragraph only, in English.")


class ZengError(Exception):
    pass


def folder(mid):
    """Kept with the downloaded models (Settings → Model folders → Downloaded models folder), so it goes to an
    external drive when that folder is on one; a copy made before, in the data folder, is still found."""
    if mid not in MODELS:  # only the known helper models: an id is never a path (security audit, path traversal)
        raise ValueError("Unknown prompt helper model.")
    if _llama(mid):
        import dory_llama
        return dory_llama.gemma_folder() if _gemma_gguf(mid) else dory_llama.folder()
    old = paths.HOME / "llm" / f"{mid}-mlx-4bit"
    if (old / "config.json").exists():
        return old
    return paths.hub_cache() / "protoart-mlx" / f"{mid}-mlx-4bit"


def ready(mid):
    if _llama(mid):
        import dory_llama
        return dory_llama.gemma_ready() if _gemma_gguf(mid) else dory_llama.ready()
    d = folder(mid)
    return mid in MODELS and (d / "config.json").exists() and any(d.glob("*.safetensors")) and vlm.installed()


def status():
    ram = _ram_gb()
    return [{"id": k, "label": v["label"], "ready": ready(k), "page": v["page"], "note": v.get("note", ""),
             "full_gb": _sizes(k)[0], "keep_gb": _sizes(k)[1], "general": bool(v.get("general")),
             "min_ram": v.get("min_ram", 8), "enough_ram": not ram or ram >= v.get("min_ram", 8) - 0.5,
             "style_ok": bool(v.get("style")) and not _llama(k), "style": style_ready(k), "style_on": style_on(k), "style_n": style_count(k)}
            for k, v in MODELS.items()]


def _run_py(code, args, emit, cancel_event, what, timeout=None):
    """Run a short script in the picture reader's Python, passing JSON lines back."""
    p = subprocess.Popen([str(vlm.PY), "-c", code, json.dumps(args)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, cwd=str(HERE), env=dict(os.environ, PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="0"))
    tail = []

    def read_err():
        for line in p.stderr:
            tail.append(line.rstrip())
            del tail[:-30]
            print(f"[{what}]", line.rstrip(), file=sys.stderr, flush=True)

    threading.Thread(target=read_err, daemon=True).start()
    result = None
    for line in p.stdout:
        if cancel_event is not None and cancel_event.is_set():
            p.kill()
            from engine import Cancelled
            raise Cancelled()
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if msg.get("type") == "status":
            emit({"type": "status", "msg": msg["msg"]})
        elif msg.get("type") == "progress":  # (✍️ style training's steps)
            emit(msg)
        elif msg.get("type") in ("done", "error"):
            result = msg
    p.wait()
    if not result or result.get("type") == "error":
        raise ZengError((result or {}).get("msg") or "\n".join(tail[-6:]) or f"{what} stopped")
    return result


_CONVERT = r'''
import json, os, shutil, sys
a = json.loads(sys.argv[1])
def say(m): print(json.dumps({"type": "status", "msg": m}), flush=True)
try:
    from huggingface_hub import snapshot_download
    pats = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"]
    if a.get("ready_made"):  # already a 4-bit MLX copy: just fetched into its folder
        say(f"{a['label']}: downloading (~{a['keep_gb']:.0f} GB)…")
        snapshot_download(a["repo"], revision=a.get("revision"), allow_patterns=pats, local_dir=a["out"])
        print(json.dumps({"type": "done", "src": ""}), flush=True)
        sys.exit(0)
    say(f"{a['label']}: downloading the full-size model (~{a['full_gb']:.0f} GB, temporary)…")
    src = snapshot_download(a["repo"], revision=a.get("revision"), allow_patterns=pats)
    from mlx_lm import convert
    import mlx.core as mx
    out = a["out"]
    # (8 GB Mac, Jan 2027: shrinking Gemma 4's 16 GB on the graphics chip stopped with "GPU Timeout Error": under
    # memory pressure one step takes longer than macOS allows the GPU. The processor has no such limit: slower, but it
    # finishes. Macs under 16 GB use it from the start; any other Mac falls back to it after a GPU timeout.)
    if a.get("cpu"):
        mx.set_default_device(mx.cpu)
    say(f"{a['label']}: shrinking it to a 4-bit Mac version ({'on the processor, 10–30 minutes' if a.get('cpu') else 'a few minutes'})…")
    shutil.rmtree(out, ignore_errors=True)
    try:
        convert(hf_path=src, mlx_path=out, quantize=True, q_bits=4, q_group_size=64)
    except RuntimeError as e:
        if a.get("cpu") or not ("METAL" in str(e) or "Timeout" in str(e)):
            raise
        say(f"{a['label']}: the graphics chip timed out, shrinking on the processor instead (10–30 minutes)…")
        mx.set_default_device(mx.cpu)
        shutil.rmtree(out, ignore_errors=True)
        convert(hf_path=src, mlx_path=out, quantize=True, q_bits=4, q_group_size=64)
    if not any(f.endswith(".safetensors") for f in os.listdir(out)):
        raise RuntimeError("the shrunk model wasn't written")
    print(json.dumps({"type": "done", "src": src}), flush=True)
except Exception as e:
    import traceback; traceback.print_exc()
    print(json.dumps({"type": "error", "msg": f"{type(e).__name__}: {e}"}), flush=True)
'''

_WRITE = r'''
import json, sys
a = json.loads(sys.argv[1])
try:
    from mlx_lm import load, generate
    from mlx_lm.sample_utils import make_sampler, make_logits_processors
    model, tok = load(a["path"], adapter_path=a.get("adapter")) if a.get("adapter") else load(a["path"])
    msgs = [{"role": "system", "content": a["system"]}, {"role": "user", "content": a["prompt"]}]
    try:
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except TypeError:
        prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    text = generate(model, tok, prompt=prompt, max_tokens=int(a.get("max_tokens") or 420), verbose=False,
                    sampler=make_sampler(temp=float(a.get("temperature") or 0.8), top_p=0.92),
                    logits_processors=make_logits_processors(repetition_penalty=1.1))
    print(json.dumps({"type": "done", "text": text}), flush=True)
except Exception as e:
    import traceback; traceback.print_exc()
    print(json.dumps({"type": "error", "msg": f"{type(e).__name__}: {e}"}), flush=True)
'''


def setup(mid, emit, cancel_event=None):
    """One-time: picture reader's environment (if needed) -> mlx-lm -> download, shrink, delete the full-size copy."""
    if mid not in MODELS:
        raise ZengError("That isn't one of the prompt writer models.")
    ram = _ram_gb()
    if ram and ram < MODELS[mid].get("min_ram", 8) - 0.5:
        raise ZengError(f"{MODELS[mid]['label']} needs a Mac with {MODELS[mid]['min_ram']} GB of memory or more.")
    if not vlm.supported():
        raise ZengError("Z-Engineer needs a Mac with Apple Silicon (M1 or newer).")
    if ready(mid):
        return {"id": mid, "ready": True}
    if _llama(mid):
        import dory_llama
        try:
            (dory_llama.gemma_setup if _gemma_gguf(mid) else dory_llama.setup)(emit, cancel_event)
        except dory_llama.DoryError as e:
            raise ZengError(str(e))
        return {"id": mid, "ready": ready(mid)}
    out = folder(mid)
    out.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out.parent).free / 2**30  # both the download and the kept copy go there
    full_gb, keep_gb = _sizes(mid)
    if free < full_gb + keep_gb + 1:
        raise ZengError(f"Setting up {MODELS[mid]['label']} needs about {full_gb + keep_gb + 1:.0f} GB free for a "
                        f"while (any full-size model is deleted afterwards); only {free:.1f} GB is free.")
    vlm.install(emit, cancel_event)  # the picture reader's environment (mlx-vlm), if it isn't there yet
    m = MODELS[mid]
    need = f"import mlx_lm.models.{m['needs_arch']}" if m.get("needs_arch") else "import mlx_lm"
    chk = subprocess.run([str(vlm.PY), "-c", need], capture_output=True)
    if chk.returncode != 0:  # not there, or too old to know this model (Gemma 4 needs mlx-lm 0.31+)
        emit({"type": "status", "msg": "Installing or updating the text model runner (one time)…"})
        vlm._run([str(vlm.PY), "-m", "pip", "install", "-U", "mlx-lm"], emit, cancel_event, "Installing mlx-lm")
        if subprocess.run([str(vlm.PY), "-c", need], capture_output=True).returncode != 0:
            raise ZengError(f"{m['label']} needs a newer text model runner (mlx-lm) than could be installed.")
    r = _run_py(_CONVERT, {"repo": m["repo"], "revision": m.get("revision"), "out": str(out), "label": m["label"],
                           "ready_made": bool(m.get("ready_made")), "full_gb": full_gb, "keep_gb": keep_gb,
                           "cpu": bool(ram and ram < 16)},
                emit, cancel_event, "zeng-setup")
    src = r.get("src") or ""
    # the full-size download was only needed for shrinking: delete it (only the app's own download, in the HF cache)
    if src and "models--" in src:
        repo_dir = Path(src).parents[1]
        if repo_dir.name == "models--" + m["repo"].replace("/", "--"):
            shutil.rmtree(repo_dir, ignore_errors=True)
    emit({"type": "status", "msg": f"{MODELS[mid]['label']} is ready for ✨ Enhance"})
    return {"id": mid, "ready": ready(mid)}


def write(mid, idea, shape, angle=None, emit=None, cancel_event=None, temperature=0.8, system=None):
    """system: the brief for the general writers (the built-in writer's for this model); Z-Engineer uses its own."""
    if not ready(mid):
        raise ZengError(f"{MODELS.get(mid, {}).get('label', mid)} isn't set up")
    extra = f" This time, {angle}." if angle else ""
    brief = system if (system and MODELS[mid].get("general")) else SYSTEM
    if _llama(mid):
        import dory_llama
        try:
            w = dory_llama.gemma_write if _gemma_gguf(mid) else dory_llama.write
            return w(brief, f"{idea}\n(The image is {shape}.{extra})", emit, cancel_event, temperature)
        except dory_llama.DoryError as e:
            raise ZengError(str(e))
    r = _run_py(_WRITE, {"path": str(folder(mid)), "system": brief, "prompt": f"{idea}\n(The image is {shape}.{extra})",
                         "temperature": temperature, "adapter": str(style_dir(mid)) if style_on(mid) else None},
                emit or (lambda m: None), cancel_event, "zeng")
    text = str(r.get("text") or "")
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    if "<channel|>" in text:  # Gemma 4's thinking channel (when it thinks anyway): only what comes after it
        text = text.rsplit("<channel|>", 1)[1]
    text = re.sub(r"<\|?(?:channel|turn|end_of_turn|eos)\|?>|<end_of_turn>", " ", text)
    return " ".join(text.replace("<think>", "").split()).strip()


def remove(mid):
    if _llama(mid):
        import dory_llama
        dory_llama.gemma_remove() if _gemma_gguf(mid) else dory_llama.remove()
        return
    shutil.rmtree(folder(mid), ignore_errors=True)


# ----------------------------------------------------------------------------------- ✍️ Teach the writer my style
# A small LoRA add-on for a writer (Gemma 4 E4B), trained on this Mac with mlx-lm (MIT) from your own prompts (📒 My
# prompts and ⭐ starred pictures): each becomes "a short idea → your full prompt", so the writer learns to expand a
# quick idea the way you write. Kept next to the writer (style/), used while "use my style" is on; removable.

def style_dir(mid):
    return folder(mid) / "style"


def style_ready(mid):
    return (style_dir(mid) / "adapters.safetensors").exists()


def style_on(mid):
    return style_ready(mid) and not (style_dir(mid) / "off").exists()


def style_count(mid):
    try:
        return int(json.loads((style_dir(mid) / "info.json").read_text()).get("prompts") or 0)
    except Exception:
        return 0


def style_set(mid, on):
    d = style_dir(mid)
    if not style_ready(mid):
        return
    if on:
        (d / "off").unlink(missing_ok=True)
    else:
        (d / "off").write_text("off")


def style_remove(mid):
    shutil.rmtree(style_dir(mid), ignore_errors=True)


def _idea(p):
    """The short idea a prompt grew from: its first clause, up to about 14 words (what you'd type before ✨ Enhance)."""
    t = re.sub(r"<lora:[^>]+>", " ", p)
    t = re.split(r"(?<=[.!?;])\s|,\s(?=[a-z])", " ".join(t.split()), maxsplit=1)[0]
    w = t.split()[:14]
    return " ".join(w).rstrip(".,;:!?") if w else p[:80]


def style_data(prompts, system):
    """(train, valid) rows in mlx-lm's chat format: a short idea → your full prompt. Duplicates and very short ones out."""
    seen, rows = set(), []
    for p in prompts:
        p = " ".join(re.sub(r"<lora:[^>]+>", " ", str(p or "")).split())
        if len(p.split()) < 8 or p.lower() in seen:
            continue
        seen.add(p.lower())
        rows.append({"messages": [{"role": "system", "content": system},
                                  {"role": "user", "content": _idea(p) + "\n(The image is square.)"},
                                  {"role": "assistant", "content": p}]})
    if len(rows) < STYLE_MIN:
        raise ZengError(f"Teaching the writer your style needs at least {STYLE_MIN} of your own prompts of 8 words or "
                        f"more (📒 My prompts, or ⭐ star pictures in the Library): {len(rows)} found.")
    k = max(1, len(rows) // 10)
    return rows[k:], rows[:k]


STYLE_MIN = 20

_TRAIN = r'''
import json, re, subprocess, sys
a = json.loads(sys.argv[1])
def run(layers_flag):
    cmd = [sys.executable, "-m", "mlx_lm.lora", "--model", a["model"], "--train", "--data", a["data"],
           "--adapter-path", a["out"], "--iters", str(a["iters"]), "--batch-size", "1", layers_flag, "8",
           "--max-seq-length", "768", "--learning-rate", "1e-4", "--steps-per-report", "10",
           "--steps-per-eval", str(a["iters"]), "--save-every", str(a["iters"]), "--grad-checkpoint"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = []
    for line in p.stdout:
        tail.append(line.rstrip()); del tail[:-20]
        m = re.search(r"Iter (\d+)", line)
        if m:
            print(json.dumps({"type": "progress", "step": int(m.group(1)), "total": a["iters"]}), flush=True)
    return p.wait(), "\n".join(tail)
try:
    code, tail = run("--num-layers")
    if code and "unrecognized arguments" in tail:
        code, tail = run("--lora-layers")  # (older mlx-lm)
    if code:
        raise RuntimeError(tail[-600:])
    print(json.dumps({"type": "done"}), flush=True)
except Exception as e:
    print(json.dumps({"type": "error", "msg": f"{type(e).__name__}: {e}"}), flush=True)
'''


def style_train(mid, prompts, system, emit, cancel_event=None):
    if mid not in MODELS or not MODELS[mid].get("style"):
        raise ZengError("Only Gemma 4 E4B can learn your style for now.")
    if _llama(mid):
        raise ZengError("Teaching Gemma 4 your style needs a Mac with 16 GB of memory or more (on smaller Macs it runs "
                        "as a ready-made file that can't be trained).")
    if not ready(mid):
        raise ZengError(f"Set up {MODELS[mid]['label']} first (✨ Enhance → ✍️ Writes with).")
    train, valid = style_data(prompts, system)
    d = style_dir(mid)
    shutil.rmtree(d, ignore_errors=True)
    (d / "data").mkdir(parents=True)
    for name, rows in (("train", train), ("valid", valid)):
        (d / "data" / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    iters = max(100, min(600, len(train) * 3))
    emit({"type": "status", "msg": f"✍️ Teaching {MODELS[mid]['label']} your style: {len(train) + len(valid)} prompts, {iters} steps…"})

    def prog(m):
        if m.get("type") == "progress":
            emit({"type": "progress", "image": 1, "images": 1, "step": m["step"], "steps": m["total"]})
        else:
            emit(m)
    try:
        _run_py(_TRAIN, {"model": str(folder(mid)), "data": str(d / "data"), "out": str(d), "iters": iters}, prog,
                cancel_event, "style")
    except BaseException:
        shutil.rmtree(d, ignore_errors=True)  # (no half-trained add-on left behind)
        raise
    if not style_ready(mid):
        shutil.rmtree(d, ignore_errors=True)
        raise ZengError("Training finished but no style add-on was written.")
    (d / "info.json").write_text(json.dumps({"prompts": len(train) + len(valid), "iters": iters}))
    return {"id": mid, "style": True, "prompts": len(train) + len(valid)}

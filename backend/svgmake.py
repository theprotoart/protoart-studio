"""✒️ Vectorize → 🧠 AI redraw: Baidu's Unlimited-SVG (MIT code and weights; 3.3B mixture-of-experts on
DeepSeek-OCR, ~0.5B used per word) looks at a picture and writes it out as SVG code: shapes, paths, gradients and
text, like an artist redrawing it with a pen tool, instead of tracing flat colour areas.

It runs in its own Python environment (~/.protoartstudio/venv-svg, mlx-vlm 0.8.3: the first release that reads it),
so the picture reader's environments are never touched, and as a short-lived process that exits after each picture.

One-time set-up: Baidu publishes only the full-size model (6.7 GB). It's downloaded, shrunk to an 8-bit Mac version
(~3.9 GB, kept with the downloaded models; the picture-reading part stays full precision) and the full-size copy is
deleted. 8-bit, not 4-bit: smaller copies of this family start repeating themselves on long answers, and an SVG is a
very long answer (up to 30,000 words of code).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import paths
import vlm

HERE = Path(__file__).resolve().parent
VENV = vlm._HOME / "venv-svg"
PY = VENV / "bin" / "python"
SPEC = "mlx-vlm==0.8.3"   # exact tested version
INSTALL_GB = 2.5
REPO = "baidu/Unlimited-SVG"
REVISION = "b639846504cd82058351bd2db65da17c4a848b6c"  # the one the Mac test used
PAGE = "https://huggingface.co/baidu/Unlimited-SVG"
LABEL = "Unlimited-SVG"
FULL_GB, KEEP_GB = 6.7, 3.9
MIN_RAM = 8
MAX_TOKENS = 30000       # Baidu's own limit
SIDE = 2048              # it reads a 2048 × 2048 picture (letterboxed on white)
TEMPERATURE = {"drawing": 0.0, "photo": 0.6}  # Baidu: 0–0.3 for logos, diagrams, charts; 0.5–0.8 for photos


class SvgError(Exception):
    pass


def folder():
    """Kept with the downloaded models (so on the external drive when that folder is there)."""
    return paths.hub_cache() / "protoart-mlx" / "unlimited-svg-mlx-8bit"


def supported():
    return vlm.supported()


def installed():
    return PY.exists() and (VENV / ".protoart-installed").exists() and os.path.exists(os.path.realpath(PY))


# the small files that tell mlx-vlm how to read text and pictures for this model (its tokenizer and processor);
# mlx-vlm's conversion doesn't carry all of them over, and without them the model can't be loaded
SMALL = ["*.json", "*.txt", "*.model", "*.jinja", "*.tiktoken"]  # (not Baidu's *.py: PyTorch code mlx-vlm doesn't use)
KEEP_OURS = ("config.json", "model.safetensors.index.json", "protoart_source.json")


def _has_reader_files(d):
    return any((d / n).exists() for n in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model"))


def tidy(d=None):
    """Point the folder's settings at mlx-vlm's own Unlimited-SVG code only: Baidu's "auto_map" sends transformers
    to their PyTorch files, which fail without PyTorch, so mlx-vlm's first try failed and the model loaded twice
    (~4 minutes lost on the Mac test). Removed from the settings files, and those .py files deleted (ours only)."""
    d = Path(d or folder())
    for name in ("config.json", "tokenizer_config.json", "processor_config.json"):
        f = d / name
        try:
            cfg = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(cfg, dict) and "auto_map" in cfg:
            cfg.pop("auto_map")
            f.write_text(json.dumps(cfg, indent=2))
    for f in d.glob("*.py"):
        if (d / "protoart_source.json").exists():
            f.unlink()


def weights_made():
    d = folder()
    return (d / "config.json").exists() and any(d.glob("*.safetensors"))


def ready():
    return weights_made() and _has_reader_files(folder()) and installed()


def _ram_gb():
    return vlm._ram_gb()


def status():
    ram = _ram_gb()
    return {"label": LABEL, "ready": supported() and ready(), "supported": supported(), "page": PAGE,
            "full_gb": FULL_GB, "keep_gb": KEEP_GB, "install_gb": INSTALL_GB, "min_ram": MIN_RAM,
            "enough_ram": not ram or ram >= MIN_RAM - 0.5}


def _which():
    return {"py": PY, "venv": VENV, "spec": SPEC, "install_gb": INSTALL_GB, "gb": KEEP_GB, "label": LABEL,
            "installed": installed}


def _run_py(code, args, emit, cancel_event, what, on_msg=None):
    """A short script in the SVG environment's Python; JSON lines back ({"type": status|progress|done|error})."""
    p = subprocess.Popen([str(PY), "-c", code, json.dumps(args)], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, cwd=str(HERE), env=dict(os.environ, PYTHONUNBUFFERED="1",
                                                             HF_HUB_OFFLINE="0" if args.get("online") else "1"))
    tail = []

    def read_err():
        for line in p.stderr:
            tail.append(line.rstrip())
            del tail[:-30]
            print(f"[{what}]", line.rstrip(), file=sys.stderr, flush=True)

    threading.Thread(target=read_err, daemon=True).start()
    stop = threading.Event()

    def watch():  # a long SVG writes for minutes: Stop must work between lines too
        while not stop.wait(0.5):
            if cancel_event is not None and cancel_event.is_set():
                p.kill()
                return

    threading.Thread(target=watch, daemon=True).start()
    result = None
    try:
        for line in p.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if msg.get("type") == "status":
                emit({"type": "status", "msg": msg["msg"]})
            elif msg.get("type") == "progress" and on_msg:
                on_msg(msg)
            elif msg.get("type") in ("done", "error"):
                result = msg
        p.wait()
    finally:
        stop.set()
    if cancel_event is not None and cancel_event.is_set():
        from engine import Cancelled
        raise Cancelled()
    if not result or result.get("type") == "error":
        raise SvgError((result or {}).get("msg") or "\n".join(tail[-6:]) or f"{what} stopped")
    return result


_SMALL_COPY = r'''
SMALL = %r
KEEP_OURS = %r
def copy_small(src, out):
    """The tokenizer and processor files from Baidu's folder, beside the 8-bit weights (ours kept)."""
    import fnmatch
    for root, _, files in os.walk(src):
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), src)
            if "/" in rel or f in KEEP_OURS or f.endswith(".safetensors.index.json"):
                continue
            if any(fnmatch.fnmatch(f, p) for p in SMALL) and not os.path.exists(os.path.join(out, f)):
                shutil.copyfile(os.path.join(root, f), os.path.join(out, f))
''' % (SMALL, KEEP_OURS)

_CONVERT = r'''
import json, os, shutil, sys
a = json.loads(sys.argv[1])
def say(m): print(json.dumps({"type": "status", "msg": m}), flush=True)
''' + _SMALL_COPY + r'''
try:
    from huggingface_hub import snapshot_download
    say(f"Unlimited-SVG: downloading the full-size model (~{a['full_gb']:.0f} GB, temporary)…")
    src = snapshot_download(a["repo"], revision=a.get("revision"))
    say("Unlimited-SVG: making the 8-bit Mac version (a few minutes)…")
    import mlx.core as mx
    # on the processor, not the graphics chip: writing a 3 GB part in one go took longer than macOS lets the chip
    # work on one task (a "GPU Timeout" on an 8 GB Mac); the processor has no such limit and this is done only once
    mx.set_default_device(mx.cpu)
    from mlx_vlm.convert import convert
    out = a["out"]
    shutil.rmtree(out, ignore_errors=True)
    convert(hf_path=src, mlx_path=out, quantize=True, q_bits=8, q_group_size=64)
    if not any(f.endswith(".safetensors") for f in os.listdir(out)):
        raise RuntimeError("the 8-bit copy wasn't written")
    copy_small(src, out)
    with open(os.path.join(out, "protoart_source.json"), "w") as f:
        json.dump({"repo": a["repo"], "revision": os.path.basename(src.rstrip("/")), "bits": 8}, f)
    print(json.dumps({"type": "done", "src": src}), flush=True)
except Exception as e:
    import traceback; traceback.print_exc()
    print(json.dumps({"type": "error", "msg": f"{type(e).__name__}: {e}"}), flush=True)
'''

_REPAIR = r'''
import json, os, shutil, sys
a = json.loads(sys.argv[1])
''' + _SMALL_COPY + r'''
try:
    from huggingface_hub import snapshot_download
    print(json.dumps({"type": "status", "msg": "Unlimited-SVG: fetching its reader files (small, one time)…"}), flush=True)
    src = snapshot_download(a["repo"], revision=a.get("revision"), allow_patterns=SMALL)
    copy_small(src, a["out"])
    print(json.dumps({"type": "done", "src": src}), flush=True)
except Exception as e:
    import traceback; traceback.print_exc()
    print(json.dumps({"type": "error", "msg": f"{type(e).__name__}: {e}"}), flush=True)
'''

_DRAW = r'''
import json, sys, time
a = json.loads(sys.argv[1])
def send(m): print(json.dumps(m), flush=True)
try:
    send({"type": "status", "msg": "✒️ Unlimited-SVG: getting ready…"})
    import mlx.core as mx
    if a.get("small_mac"):
        # 8 GB Macs: mlx-vlm "wires" the model while it writes (pins it in memory, never paged out) up to macOS's
        # whole recommended working set; with the model's ~4 GB pinned, the Mac froze and restarted during the
        # photo test. Here nothing is pinned, the cache is kept small and the total is capped.
        mx.set_wired_limit = lambda *_a, **_k: 0
        mx.set_cache_limit(1 << 30)
        mx.set_memory_limit(int(a.get("memory_gb", 5.5) * 1e9))
    from mlx_vlm import load, stream_generate
    from mlx_vlm.prompt_utils import apply_chat_template
    try:
        model, processor = load(a["path"])
    except Exception:
        # mlx-vlm's own route hides the real reason its Unlimited-SVG processor didn't load (it then asks
        # transformers, which knows nothing of it): build the same processor by hand from the folder's own files
        import traceback
        from pathlib import Path
        traceback.print_exc()
        send({"type": "status", "msg": "✒️ Unlimited-SVG: reading its settings another way…"})
        from mlx_vlm.models.unlimited_svg.processing_unlimited_svg import UnlimitedSVGProcessor
        from mlx_vlm.utils import StoppingCriteria, load_model, load_tokenizer
        p = Path(a["path"])
        try:
            processor = UnlimitedSVGProcessor.from_pretrained(str(p), trust_remote_code=True)
        except Exception:
            traceback.print_exc()
            from transformers import PreTrainedTokenizerFast
            tc = json.loads((p / "tokenizer_config.json").read_text())
            tok = PreTrainedTokenizerFast(tokenizer_file=str(p / "tokenizer.json"), bos_token=tc.get("bos_token"),
                                          eos_token=tc.get("eos_token"), pad_token=tc.get("pad_token"))
            pc = {k: v for k, v in json.loads((p / "processor_config.json").read_text()).items() if k != "processor_class"}
            processor = UnlimitedSVGProcessor(tokenizer=tok, **pc)
        model = load_model(p)
        processor.detokenizer = load_tokenizer(p, return_tokenizer=False)(processor.tokenizer)
        processor.tokenizer.stopping_criteria = StoppingCriteria(
            getattr(model.config, "eos_token_id", None), processor.tokenizer,
            additional_eos_token_ids=getattr(processor, "additional_eos_token_ids", ()))
        if hasattr(model, "attach_processor"):
            model.attach_processor(processor)
    prompt = apply_chat_template(processor, model.config, "<image> SVG:", num_images=1)
    kw = {"max_tokens": int(a["max_tokens"]), "temperature": float(a["temperature"])}
    if a.get("kv_bits"):
        kw["kv_bits"] = int(a["kv_bits"])
    send({"type": "status", "msg": "✒️ Unlimited-SVG: looking at the picture…"})
    parts, last, n, peak, started = [], 0.0, 0, 0.0, time.time()
    for r in stream_generate(model, processor, prompt, image=[a["image"]], **kw):
        parts.append(r.text or "")
        n = r.generation_tokens or n + 1
        peak = max(peak, r.peak_memory or 0.0)
        if time.time() - last > 2:
            last = time.time()
            send({"type": "progress", "tokens": n, "max": int(a["max_tokens"]), "tps": r.generation_tps})
    send({"type": "done", "text": "".join(parts), "tokens": n, "peak_gb": round(peak, 2),
          "seconds": round(time.time() - started, 1)})
except Exception as e:
    import traceback; traceback.print_exc()
    send({"type": "error", "msg": f"{type(e).__name__}: {e}"})
'''


def setup(emit, cancel_event=None):
    """One-time: the SVG environment -> download the full-size model, make the 8-bit copy, delete the full-size one."""
    if not supported():
        raise SvgError("Redrawing as SVG needs a Mac with Apple Silicon (M1 or newer).")
    ram = _ram_gb()
    if ram and ram < MIN_RAM - 0.5:
        raise SvgError(f"Unlimited-SVG needs a Mac with {MIN_RAM} GB of memory or more.")
    if ready():
        return status()
    if not vlm.allow_install_now():
        raise SvgError("Setting up Unlimited-SVG needs the internet once.")
    out = folder()
    if weights_made() and installed():  # the 8-bit copy is there but its reader files aren't: only those
        _run_py(_REPAIR, {"repo": REPO, "revision": REVISION, "out": str(out), "online": True}, emit, cancel_event,
                "svg-setup")
        if not ready():
            raise SvgError("Unlimited-SVG's reader files couldn't be fetched: try again.")
        emit({"type": "status", "msg": "Unlimited-SVG is ready"})
        return status()
    out.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out.parent).free / 2**30
    if free < FULL_GB + KEEP_GB + 1:
        raise SvgError(f"Setting up Unlimited-SVG needs about {FULL_GB + KEEP_GB + 1:.0f} GB free for a while "
                       f"(the full-size model is deleted afterwards); only {free:.1f} GB is free there.")
    try:
        vlm.install(emit, cancel_event, _which())
    except vlm.Cancelled:
        from engine import Cancelled
        raise Cancelled()
    except vlm.VlmError as e:
        raise SvgError(str(e).replace("the picture reader", "Unlimited-SVG"))
    r = _run_py(_CONVERT, {"repo": REPO, "revision": REVISION, "out": str(out), "full_gb": FULL_GB, "online": True},
                emit, cancel_event, "svg-setup")
    src = r.get("src") or ""
    if src and "models--" in src:  # only the app's own full-size download, in the HF cache
        repo_dir = Path(src).parents[1]
        if repo_dir.name == "models--" + REPO.replace("/", "--"):
            shutil.rmtree(repo_dir, ignore_errors=True)
    emit({"type": "status", "msg": "Unlimited-SVG is ready"})
    return status()


def remove():
    shutil.rmtree(folder(), ignore_errors=True)


def prepare(image, side=SIDE):
    """What Baidu's own scripts do: see-through parts on white, then letterboxed (white bars) to a square."""
    from PIL import Image
    im = image
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        bg.alpha_composite(im)
        im = bg
    im = im.convert("RGB")
    w, h = im.size
    s = side / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    im = im.resize((nw, nh), Image.LANCZOS)
    sq = Image.new("RGB", (side, side), (255, 255, 255))
    sq.paste(im, ((side - nw) // 2, (side - nh) // 2))
    return sq, ((side - nw) // 2, (side - nh) // 2, nw, nh)


_BAD_TAGS = ("script", "foreignObject", "iframe", "object", "embed")


def clean(text):
    """The model's answer -> (svg, cut_short). Only the <svg>…</svg> part; nothing that could run or load from
    elsewhere (scripts, event handlers, outside links); an answer cut off at the word limit is closed off so it
    still opens (whatever was drawn so far)."""
    t = text or ""
    i = t.find("<svg")
    if i < 0:
        raise SvgError("Unlimited-SVG didn't write an SVG for this picture. Try again, or try ✒️ Trace.")
    t = t[i:]
    j = t.rfind("</svg>")
    cut = j < 0
    if cut:
        k = t.rfind(">")  # drop the half-written last tag
        t = t[:k + 1] if k > 0 else t
        opened = re.findall(r"<(g|defs|clipPath|mask|pattern|linearGradient|radialGradient|text|symbol)\b[^>]*?(?<!/)>", t)
        closed = re.findall(r"</(g|defs|clipPath|mask|pattern|linearGradient|radialGradient|text|symbol)>", t)
        stack = list(opened)
        for c in closed:  # (rough: close what's still open, innermost first)
            if c in stack:
                del stack[len(stack) - 1 - stack[::-1].index(c)]
        t += "".join(f"</{n}>" for n in reversed(stack)) + "</svg>"
    else:
        t = t[:j + len("</svg>")]
    for tag in _BAD_TAGS:
        t = re.sub(rf"<{tag}\b.*?</{tag}\s*>", "", t, flags=re.S | re.I)
        t = re.sub(rf"<{tag}\b[^>]*/?>", "", t, flags=re.I)
    t = re.sub(r"""\son[a-z]+\s*=\s*("[^"]*"|'[^']*')""", " ", t, flags=re.I)
    t = re.sub(r"(\b(?:xlink:)?href\s*=\s*)([\"'])(?!#|data:image/)[^\"']*\2", r"\1\2#\2", t, flags=re.I)
    t = _dedupe_attributes(t)
    if "xmlns=" not in t[:300]:
        t = t.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
    return t, cut


_TAG = re.compile(r"<([A-Za-z][\w:.-]*)((?:\s+[^\s=>/]+\s*=\s*(?:\"[^\"]*\"|'[^']*'))*)\s*(/?)>")
_ATTR = re.compile(r"\s+([^\s=>/]+)\s*=\s*(\"[^\"]*\"|'[^']*')")


def _dedupe_attributes(t):
    """The model sometimes writes an attribute twice in one tag (fill="…" fill="…"): that isn't valid XML, so
    browsers and editors refuse the whole file. The last one is kept: the model writes it as a correction (a
    line drawn as fill="#…" d="…" fill="none" stroke="…")."""
    def fix(m):
        vals = {}
        for name, val in _ATTR.findall(m.group(2)):
            vals[name] = val  # (insertion order of the first time it was written; the last value)
        if len(vals) == len(_ATTR.findall(m.group(2))):
            return m.group(0)
        return f"<{m.group(1)}{''.join(f' {k}={v}' for k, v in vals.items())}{m.group(3)}>"
    return _TAG.sub(fix, t)


def count_shapes(svg):
    return len(re.findall(r"<(path|rect|circle|ellipse|polygon|polyline|line|text)\b", svg))


def count_colours(svg):
    return len(set(c.lower() for c in re.findall(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b", svg)))


def draw(image, kind="drawing", emit=None, cancel_event=None, on_progress=None, ram_gb=None):
    """PIL picture -> (svg text, info). Runs the worker once; it exits afterwards (its memory back at once)."""
    emit = emit or (lambda m: None)
    if not ready():
        raise SvgError("Unlimited-SVG isn't set up yet.")
    tidy()
    sq, box = prepare(image)
    ram = _ram_gb() if ram_gb is None else ram_gb
    with tempfile.TemporaryDirectory(prefix="protoart-svg-") as tmp:
        p = Path(tmp) / "in.png"
        sq.save(p)
        r = _run_py(_DRAW, {"path": str(folder()), "image": str(p), "max_tokens": MAX_TOKENS,
                            "temperature": TEMPERATURE.get(kind, 0.0),
                            # 8 GB Macs: a long answer's memory (the KV cache) kept at 8-bit
                            "kv_bits": 8 if 0 < ram < 12 else None,
                            "small_mac": bool(0 < ram < 12), "memory_gb": 5.5},
                    emit, cancel_event, "svg", on_msg=on_progress)
    svg, cut = clean(r.get("text") or "")
    svg = crop_to(svg, box, size=image.size)
    return svg, {"tokens": r.get("tokens"), "peak_gb": r.get("peak_gb"), "seconds": r.get("seconds"), "cut_short": cut,
                 "shapes": count_shapes(svg), "colors": count_colours(svg), "bytes": len(svg.encode("utf-8"))}


def crop_to(svg, box, side=SIDE, size=None):
    """The model drew the letterboxed square: set the SVG's view to just the picture (white bars left out), when its
    own coordinates are that square."""
    x, y, w, h = box
    if (x, y) == (0, 0) and w == side and h == side and not size:
        return svg
    m = re.match(r"<svg\b[^>]*>", svg)
    if not m:
        return svg
    head = m.group(0)
    vb = re.search(r'viewBox\s*=\s*"([^"]+)"', head)
    if vb:
        try:
            vx, vy, vw, vh = [float(v) for v in vb.group(1).replace(",", " ").split()]
        except ValueError:
            return svg
    else:
        vx, vy, vw, vh = 0.0, 0.0, float(side), float(side)
    sx, sy = vw / side, vh / side
    nb = f'{vx + x * sx:g} {vy + y * sy:g} {w * sx:g} {h * sy:g}'
    new = re.sub(r'\s(width|height|viewBox)\s*=\s*"[^"]*"', "", head)
    ow, oh = size or (w, h)  # (shown at the picture's own size)
    new = new[:-1].rstrip("/") + f' viewBox="{nb}" width="{ow}" height="{oh}">'
    return new + svg[m.end():]

"""Protoart Studio backend process.

Protocol (one JSON object per line):
  UI -> backend (stdin):   {"id": 7, "cmd": "generate", "args": {...}}
  backend -> UI (stdout):  {"type": "result", "id": 7, "data": ...}
                           {"type": "error",  "id": 7, "msg": "..."}
                           {"type": "status" | "progress" | "image" | "ready", ...}
Logs and library chatter go to stderr, so stdout only ever carries protocol lines.

Like DiffusionBee, the UI talks to Python over stdin/stdout; unlike DiffusionBee,
messages are structured JSON instead of 4-letter prefixes, and quick commands
(library, presets) are answered even while an image is generating.
"""
import json
import re
import os
import shutil
import sys
import threading
import time
import traceback
from pathlib import Path

# Keep stdout clean: protocol messages use a private copy of the real stdout,
# and anything else that prints (libraries, warnings) is redirected to stderr.
_proto_out = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)


class _Tee:
    """Everything the engine prints also goes to ~/.protoartstudio/logs/backend.log, so the log survives
    the window reloading or the app closing (Settings -> Backend log shows the end of this file)."""

    def __init__(self, stream, path):
        self.stream = stream
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.stat().st_size > 5_000_000:  # keep it small
                path.replace(path.with_suffix(".old.log"))
            self.file = open(path, "a", buffering=1, encoding="utf-8", errors="replace")
        except OSError:
            self.file = None

    def write(self, s):
        self.stream.write(s)
        if self.file:
            try:
                self.file.write(s)
            except Exception:
                pass
        return len(s)

    def flush(self):
        self.stream.flush()
        if self.file:
            try:
                self.file.flush()
            except Exception:
                pass

    def __getattr__(self, name):
        return getattr(self.stream, name)


_home = os.environ.get("PROTOART_HOME") or os.environ.get("BEESTUDIO_HOME") or os.path.expanduser("~/.protoartstudio")
LOG_PATH = Path(_home) / "logs" / "backend.log"
sys.stderr = _Tee(sys.stderr, LOG_PATH)
sys.stdout = sys.stderr
import time as _t  # noqa: E402
print(f"\n===== Protoart Studio backend started {_t.strftime('%Y-%m-%d %H:%M:%S')} =====", file=sys.stderr, flush=True)

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# The standalone app's own Python doesn't know where macOS keeps its certificates: point every library at
# certifi's list so the one-time downloads (models, the fast engine) work over HTTPS.
try:
    import certifi as _certifi
    os.environ.setdefault("SSL_CERT_FILE", _certifi.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", _certifi.where())
except Exception:
    pass
# Lets transformers load SDNQ-quantized text encoders (ERNIE 4/8-bit builds).
os.environ.setdefault("DIFFUSERS_SDNQ_TRANSFORMERS", "1")
try:
    _RAM_GB = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
except (ValueError, OSError, AttributeError):
    _RAM_GB = 0
if 0 < _RAM_GB <= 16:
    # Older/smaller Macs: let PyTorch's Metal backend spill to macOS's normal memory management
    # instead of stopping with "MPS backend out of memory" when it reaches its own cap.
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import paths  # noqa: E402
import platform_info  # noqa: E402
if platform_info.IS_PC:  # 🖥 Protoart Studio PC: the NVIDIA PyTorch installed on first run (pc_setup.py)
    import pc_setup  # noqa: E402
    pc_setup.add_to_path()
paths.apply_hub_cache()  # the downloaded-models folder chosen in Settings, before any model library loads
import net  # noqa: E402  (puts the model libraries in offline/no-telemetry mode before they load)
import samplers  # noqa: E402
import loras  # noqa: E402
import nsfw as content  # noqa: E402
import civitai  # noqa: E402
import diffusionbee  # noqa: E402
import jobclock  # noqa: E402
import memory  # noqa: E402
import embeddings  # noqa: E402
import model_hub  # noqa: E402
from library import Library  # noqa: E402

_out_lock = threading.Lock()


def _pc_words(msg):
    """🖥 Protoart Studio PC: the engine's messages say "this PC" where the Mac app says "this Mac"."""
    for k in ("msg", "error", "tail"):
        v = msg.get(k)
        if isinstance(v, str) and "Mac" in v:
            msg = dict(msg, **{k: v.replace("this Mac", "this PC").replace("This Mac", "This PC")
                               .replace("your Mac", "your PC").replace("Your Mac", "Your PC")
                               .replace("on a Mac", "on a PC")})
    return msg


def emit(msg):
    import platform_info
    if platform_info.IS_PC and isinstance(msg, dict):
        msg = _pc_words(msg)
    with _out_lock:
        _proto_out.write(json.dumps(msg) + "\n")
        _proto_out.flush()


def log(*a):
    print("[backend]", *a, file=sys.stderr, flush=True)


paths.ensure_dirs()
library = Library(paths.DB_PATH)
import thumbs  # noqa: E402
# After the rename from BeeStudio, fix image paths that still point into the old data folder.
if paths.HOME != paths.LEGACY_HOME and not paths.LEGACY_HOME.exists():
    library.rewrite_path_prefix(str(paths.LEGACY_HOME), str(paths.HOME))
diffusionbee.enabled = bool(library.get_setting("import_diffusionbee", True))
net.strict = bool(library.get_setting("strict_offline", False))
model_hub.LOCAL_MODELS[:] = [m for m in (library.get_setting("local_models", []) or []) if isinstance(m, dict)]
model_hub.MODEL_DIRS[:] = [d for d in (library.get_setting("model_dirs", []) or []) if isinstance(d, str)]
model_hub.MODEL_FAMILY.update({k: v for k, v in (library.get_setting("model_families", {}) or {}).items()
                               if isinstance(k, str) and v in ("sd15", "sdxl")})
model_hub.MODEL_FLAVOR.update({k: v for k, v in (library.get_setting("model_flavors", {}) or {}).items()
                               if isinstance(k, str) and v in loras.FLAVORS})
model_hub.USER_MODELS[:] = [m for m in (library.get_setting("user_models", []) or []) if isinstance(m, dict)]
import local_copy  # noqa: E402
local_copy.KEPT.update({k: v for k, v in (library.get_setting("kept_copies", {}) or {}).items()
                        if isinstance(k, str) and isinstance(v, str) and "/" not in v})
loras.EXTRA_DIRS[:] = [d for d in (library.get_setting("lora_dirs", []) or []) if isinstance(d, str)]
embeddings.EXTRA_DIRS[:] = [d for d in (library.get_setting("embedding_dirs", []) or []) if isinstance(d, str)]
import vaes as _vaes  # noqa: E402
import controlnet as _cn  # noqa: E402
import libraries  # noqa: E402
_vaes.EXTRA_DIRS[:] = [d for d in (library.get_setting("vae_dirs", []) or []) if isinstance(d, str)]
_cn.EXTRA_DIRS[:] = [d for d in (library.get_setting("controlnet_dirs", []) or []) if isinstance(d, str)]
net.apply_hf_token(library.get_setting("hf_token"))  # Hugging Face sign-in for gated models (if you saved one)
loras.FOLDER_FAMILY.update({k: v for k, v in (library.get_setting("lora_dir_families", {}) or {}).items()
                            if isinstance(k, str) and v in loras.FAMILIES})
loras.NAME_FAMILY.update({k: v for k, v in (library.get_setting("lora_families", {}) or {}).items()
                          if isinstance(k, str) and v in loras.FAMILIES})
loras.NAME_FLAVOR.update({k: v for k, v in (library.get_setting("lora_flavors", {}) or {}).items()
                          if isinstance(k, str) and v in loras.FLAVORS})
_store = library.get_setting("model_store")  # 📦 model files moved to another drive (Settings → Model files)
STORE_MISSING = None
if _store:
    if os.path.isdir(_store):
        paths.apply_store(_store)
    else:  # the drive isn't plugged in: carry on with the data folder (the moved files are just missing for now)
        STORE_MISSING = _store
        log("model files folder not found (drive not connected?), using the data folder for now:", _store)
_custom_images_dir = library.get_setting("images_dir")
if _custom_images_dir:
    paths.IMAGES_DIR = Path(_custom_images_dir)
    try:
        paths.IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    except OSError:
        log("custom image folder unavailable, using default:", _custom_images_dir)
        paths.IMAGES_DIR = paths.HOME / "images"
_engine = None
_engine_lock = threading.Lock()
PAUSED = threading.Event()  # Pause button: the running image waits at its next step, and no new job starts


def engine():
    global _engine
    with _engine_lock:
        if _engine is None:
            if os.environ.get("BEESTUDIO_FAKE_ENGINE"):  # used by tests: no torch, no models
                from tests.fake_engine import FakeEngine as Engine
            else:
                from engine import Engine  # heavy import (torch) deferred until needed
            _engine = Engine(library, emit)
            _engine.pause_event = PAUSED
        return _engine


settings = {"force_load": False, "low_memory": False, "image_format": "png", "jpeg_quality": 92, "previews": True,
            "embed_meta": "details", "check_pictures": False, "sfw_mode": False,
            "texture_vae": True, "ultraflux_vae": False, "h3_full": False, "h3_bf16": False, "fast_vision": True}  # 🧽 Qwen-Image 2.1 with the texture-fix VAE (qwen21_vae_fix.py)  # embed_meta: "details" (prompt + settings, no file paths) or "none"
HEAVY = ("pc_setup", "video_upscale", "gradient_map", "file_add", "svg_setup", "restore_folder", "fibo_caption", "find_hands", "make_video", "lora_likeness", "labs_platos", "steppe_upscale", "make3d", "harmonize", "relight", "store_move", "zeng_setup", "zeng_style_train", "lora_hf_download", "quantize", "tiled_upscale", "detail_upscale", "face_redraw", "ckpt_merge", "lora_extract", "faceswap", "faceswap_files", "faceswap_faces", "face_outlines", "snapback", "depth_mask", "mockup_depth", "depth_video", "depth_3d", "ckpt_convert", "heal", "edit_words", "vae_get", "vectorize", "preload", "nsfw_scan", "people_scan", "model_delete", "civitai_download", "link_install", "addon_install", "addon_run", "model_keep_local", "model_keep", "lora_base_find", "cutout", "papercut", "film", "fx", "peel", "peel_save", "chain_peel", "chain_peel_layers", "chain_stack", "find_text", "find_words", "procreate_layers", "downloads_move", "model_download", "vae_fix_get", "model_check", "model_redownload", "generate", "postprocess", "interrogate", "enhance_prompt", "plan_regions", "train_lora", "train_embedding", "lora_merge", "lora_shrink", "train_autocaption", "control_preview",
         "convert_tdict", "compare")


def _folder_bytes(root):
    total = 0
    for dirpath, _dirs, files in os.walk(root):
        for f in files:
            try:
                total += os.lstat(os.path.join(dirpath, f)).st_size
            except OSError:
                pass
    return total


def engine_cancelled():
    return _engine is not None and _engine.cancel_event.is_set()


def move_downloads(a, emit_progress):
    """Move every downloaded model from one folder to another (Settings -> Downloaded models -> Move)."""
    import shutil as _sh
    src, dst = Path(a["from"]).expanduser(), Path(a["to"]).expanduser()
    if not src.is_dir():
        return {"moved": 0}
    if src.resolve() == dst.resolve():
        return {"moved": 0}
    dst.mkdir(parents=True, exist_ok=True)
    entries = [e for e in src.iterdir() if e.name.startswith(("models--", "datasets--", "spaces--", ".locks", "protoart-mlx"))]
    sizes = {e: _folder_bytes(e) for e in entries}
    total = max(1, sum(sizes.values()))
    done, moved, skipped = 0, 0, []
    for e in entries:
        if engine_cancelled():
            break
        target = dst / e.name
        emit_progress(done, total, f"Moving {e.name.replace('models--', '').replace('--', '/')}…")
        if target.exists():
            skipped.append(e.name)  # already there (e.g. moved before): leave both copies alone
        else:
            _sh.move(str(e), str(target))  # same drive: instant; another drive: copied, then the original removed
            moved += 1
        done += sizes[e]
    emit_progress(total, total, "Done")
    return {"moved": moved, "skipped": skipped, "gb": round(total / 1e9, 1)}


def _persp_src(a):
    """📐 the picture to straighten: a Library picture's file (by id), else the path given."""
    p = a.get("path")
    if a.get("image_id") is not None:
        rec = library.get_image(int(a["image_id"]))
        if rec:
            p = rec["path"]
    if not p or not os.path.isfile(str(p)):
        raise ValueError("That picture wasn't found.")
    return str(p)


def job_model_label(cmd, a):
    """🧠 The name of the model a job without a "model" uses (Edit with words and the other Image to image jobs),
    for its row in the queue. "" when it can't be told."""
    base = a.get("base") if isinstance(a.get("base"), dict) else {}
    mid = a.get("edit_model") or base.get("model")
    if not mid and cmd == "edit_words":
        try:
            import engine as _e
            mid = _e.Engine.EDIT_MODEL
        except Exception:
            mid = None
    if not mid:
        return ""
    try:
        import engine as _e
        return str((_e.all_models().get(mid) or {}).get("label") or mid)
    except Exception:
        return str(mid)


def job_label(cmd, a):
    if cmd == "labs_platos":
        return "🧪 Plato's Key test (Labs)"
    if cmd == "make_video":
        p = (a.get("prompt") or "").strip().replace("\n", " ")
        import video_more
        m = video_more.MODELS.get(a.get("model") or "")
        return (f"🎬 Video{' · ' + m['label'].split(' · ')[0] if m else ''} {a.get('width')}×{a.get('height')}, {a.get('seconds')} s · "
                + (p[:60] + ("…" if len(p) > 60 else "")))
    if cmd == "compare":
        import grid
        p = ((a.get("base") or {}).get("prompt") or "").strip().replace("\n", " ")
        axes = grid.AXES.get(a.get("x_axis"), "?") + (" × " + grid.AXES.get(a.get("y_axis"), "?") if a.get("y_axis") else "")
        return f"Compare {axes} · " + (p[:60] + ("…" if len(p) > 60 else ""))
    if cmd == "downloads_move":
        return "Move downloaded models to " + str(a.get("to"))
    if cmd == "preload":
        import engine as _e
        return "Get " + str(_e.all_models().get(a.get("model"), {}).get("label", a.get("model"))) + " ready"
    if cmd == "nsfw_scan":
        return "Check Library pictures (content filter)"
    if cmd == "people_scan":
        return "Find people in Library pictures (Hide People)"
    if cmd == "lora_likeness":
        return "🎯 Likeness of the samples"
    if cmd == "store_move":
        return "Move model files" + (f" to {os.path.basename(str(a.get('dest')))}" if a.get("dest") else " back to this Mac")
    if cmd == "svg_setup":
        return "Set up Unlimited-SVG (one time)"
    if cmd == "zeng_style_train":
        return "✍️ Teach the writer my style"
    if cmd == "zeng_setup":
        import zengineer
        return f"Set up {(zengineer.MODELS.get(str(a.get('id'))) or {}).get('label', 'the prompt writer')} (one time)"
    if cmd == "lora_hf_download":
        return f"Download LoRA · {a.get('file') or ''}"
    if cmd == "civitai_download":
        return "Download from Civitai · " + str(a.get("name") or a.get("url") or "")
    if cmd == "link_install":
        return "Install from a link · " + str(a.get("name") or a.get("url") or "")
    if cmd == "file_add":
        return "📥 Add · " + os.path.basename(str(a.get("path") or ""))
    if cmd == "addon_install":
        return "Install the add-on · " + str(a.get("name") or a.get("repo") or "")
    if cmd == "addon_run":
        return "🧩 " + str(a.get("name") or a.get("id") or "Add-on")
    if cmd == "model_keep":
        return ("Keep on this Mac · " if a.get("keep", True) else "Remove the copy on this Mac · ") + str(a.get("label") or a.get("id"))
    if cmd == "model_keep_local":
        return "Keep a copy on this Mac · " + os.path.basename(str(a.get("path") or ""))
    if cmd == "lora_base_find":
        return "Find the base model of " + os.path.basename(str(a.get("model") or ""))
    if cmd == "model_delete":
        import engine as _e
        return "Delete " + str(_e.all_models().get(a.get("model"), {}).get("label", a.get("model"))) + " from this Mac"
    if cmd in ("model_check", "model_redownload"):
        import engine as _e
        lab = _e.all_models().get(a.get("model"), {}).get("label", a.get("model"))
        return ("Check the files of " if cmd == "model_check" else "Download damaged files again: ") + str(lab)
    if cmd == "model_download":
        import engine as _e
        spec = _e.all_models().get(a.get("model"), {})
        return f"Download {spec.get('label', a.get('model'))} (~{spec.get('download_gb', '?')} GB)"
    if cmd == "convert_tdict":
        n = len(a.get("files") or [])
        return f"Convert {n} DiffusionBee file{'s' if n != 1 else ''} to .safetensors"
    if cmd == "control_preview":
        return f"ControlNet map ({a.get('type')})"
    if cmd == "train_lora":
        if a.get("continue_stopped"):
            return f"Continue training · {a.get('name') or 'LoRA'}"
        return f"Train LoRA · {a.get('name') or 'my_lora'} · {a.get('steps') or '?'} steps"
    if cmd == "train_embedding":
        return f"Train embedding · {a.get('name') or 'my_embedding'} · {a.get('steps') or '?'} steps"
    if cmd == "lora_merge":
        return f"Merge {len(a.get('items') or [])} LoRAs → {a.get('name') or 'merged_lora'}"
    if cmd == "lora_shrink":
        return f"🗜 Shrink {a.get('name') or 'a LoRA'} → rank {a.get('rank') or 4}"
    if cmd == "train_autocaption":
        return "Caption training images (" + ("tags" if a.get("mode") == "tags" else "describe") + ")"
    if cmd == "generate":
        n = int(a.get("num_images") or 1)
        p = (a.get("prompt") or "").strip().replace("\n", " ")
        return (f"{n}× " if n > 1 else "") + (p[:80] + ("…" if len(p) > 80 else "") or "(no prompt)")
    if cmd == "postprocess":
        return {"faces": "Restore faces", "enhance": "Enhance & upscale", "both": "Enhance + restore faces",
                "depth": "Depth map", "canny": "Edge map", "pose": "Pose map"}.get(a.get("action"), "Post-process") + \
            (f" · image #{a.get('image_id')}" if a.get("image_id") is not None
             else f" · {Path(str(a['path'])).name}" if a.get("path") else "")
    if cmd == "restore_folder":
        return f"📁 Restore a folder · {Path(str(a.get('folder') or '')).name}"
    if cmd == "fibo_caption":
        return "✍️ FIBO caption" + (" (detailed, FIBO-vlm)" if a.get("detailed") else "")
    if cmd == "enhance_prompt":
        return {"to_tags": "Convert the prompt to tags", "to_natural": "Convert the prompt to sentences"}.get(
            a.get("family"), "Enhance prompt")
    if cmd == "plan_regions":
        return "Plan the layout"
    if cmd == "faceswap_faces":
        return "Face swap · find the faces"
    if cmd == "face_outlines":
        return "🎯 Face outlines"
    if cmd == "snapback":
        return "🧲 SnapBack"
    if cmd == "faceswap":
        return "Face swap"
    if cmd == "depth_mask":
        return "🎯 Near / far mask"
    if cmd == "mockup_depth":
        return "🌀 Wrap · reading the depth"
    if cmd == "depth_video":
        return "🎬 3D camera move"
    if cmd == "video_upscale":
        return "🔍 Video bigger · " + {"seedvr2": "SeedVR2 3B", "seedvr2_7b": "SeedVR2 7B"}.get(str(a.get("upscaler") or ""), "upscaler")
    if cmd == "depth_3d":
        return "🧊 Depth in 3D" + (f" · saving .{a.get('save')}" if a.get("save") else "")
    if cmd == "faceswap_files":
        n = len(a.get("files") or [])
        return f"Face swap · {n} file{'' if n == 1 else 's'}"
    if cmd == "quantize":
        return f"Make a {a.get('bits', 8)}-bit copy"
    if cmd == "find_hands":
        return "🖐 Finding the hands"
    if cmd == "face_redraw":
        return ({"hands": "🖐 Fix hands · ", "feet": "🦶 Fix feet · ", "limbs": "🦵 Fix limbs · "}.get(a.get("target"), "🎭 Face detail · ")
                + str(a.get("model") or "Z-Image"))
    if cmd == "detail_upscale":
        return "Tiled upscale · " + {"ztile": "Z-Image Tile", "fluxup": "FLUX.1 upscaler"}.get(a.get("engine"), "Z-Image") + (f" · image #{a.get('image_id')}" if a.get("image_id") is not None else "")
    if cmd == "steppe_upscale":
        return f"🌾 Steppe {int(float(a.get('scale') or 2))}×" + (f" · image #{a.get('image_id')}" if a.get("image_id") is not None else "")
    if cmd == "tiled_upscale":
        return "Tiled upscale" + (f" · image #{a.get('image_id')}" if a.get("image_id") is not None else "")
    if cmd == "ckpt_merge":
        return "Merge two models"
    if cmd == "lora_extract":
        return "Make a LoRA from " + os.path.basename(str(a.get("model") or ""))
    if cmd == "ckpt_convert":
        return "Convert " + os.path.basename(str(a.get("path") or "")) + " to .safetensors"
    if cmd == "papercut":
        return "Paper cut-out"
    if cmd == "fx":
        return "✨ Effects lab"
    if cmd == "gradient_map":
        return "🌈 Gradient map" + (" · selected part" if a.get("mask") else "")
    if cmd == "film":
        import postprocess.film as _film
        return "🎞 Film look · " + _film.STOCKS.get(a.get("stock") or "", {}).get("label", "")
    if cmd == "harmonize":
        return "🎯 Match colours · " + ("the background to the subject" if a.get("direction") == "background" else "the subject to the background")
    if cmd == "procreate_layers":
        return "Procreate layers · " + os.path.basename(str(a.get("path") or ""))
    if cmd == "cutout":
        return {"mask": "Find the subject", "matte": "Cut out · find the subject", "layers": "Split into layers"}.get(a.get("mode"), "Cut out · save")
    if cmd == "make3d":
        return "🧊 Make 3D" + (f" · image #{a.get('image_id')}" if a.get("image_id") is not None else "")
    if cmd == "relight":
        return "💡 Relight · " + str(a.get("prompt") or "")[:40]
    if cmd == "heal":
        return "Remove (spot heal)" + (f" · image #{a.get('image_id')}" if a.get("image_id") is not None else "")
    if cmd == "vae_get":
        return "Download the recommended VAE"
    if cmd == "edit_words" and isinstance(a.get("outpaint"), dict):
        return "Expand with FLUX.2" + (f" · image #{a.get('image_id')}" if a.get("image_id") is not None else "")
    if cmd == "find_text":
        return "Find the text in the picture"
    if cmd == "find_words":
        return f"Select “{str(a.get('words') or '')[:40]}”"
    if cmd == "peel":
        return "Peel off a layer"
    if cmd == "peel_save":
        return "Save the layers (.psd)"
    if cmd == "edit_words" and isinstance(a.get("camera"), dict):
        return "Camera angle · " + str(a["camera"].get("view") or "")[:48]
    if cmd == "edit_words" and isinstance(a.get("combine"), dict):
        return "Combine · " + ((a.get("prompt") or "")[:40] or "add to the scene")
    if cmd == "edit_words":
        return "Edit with words · " + ((a.get("prompt") or "")[:40] or "FLUX.2")
    if cmd == "vectorize" and a.get("method") == "ai":
        return "✒️ Redraw as SVG (Unlimited-SVG)"
    if cmd == "vectorize":
        return f"Vectorize · {a.get('colors') or 8} colours"
    return "Image → prompt (" + ("tags" if a.get("mode") == "tags" else "describe") + ")"


class JobQueue:
    """FIFO of heavy jobs. Any waiting job can be removed; the running one can be stopped.

    Every change is broadcast to the UI as {"type": "queue", "jobs": [...]}.
    """

    def __init__(self):
        self._cv = threading.Condition()
        self._waiting = []   # list of dicts: id, cmd, args, label, model
        self.running = None  # job dict currently executing
        self.closed = False
        self.last_active = time.time()

    def snapshot(self):
        jobs = ([dict(self._public(self.running), state="running")] if self.running else [])
        jobs += [dict(self._public(j), state="queued") for j in self._waiting]
        return jobs

    @staticmethod
    def _public(j):
        a = j.get("args") or {}
        info = {"id": j["id"], "cmd": j["cmd"], "label": j["label"], "model": j.get("model")}
        if isinstance(a.get("prompt"), str) and a.get("prompt").strip():  # 🔽 the whole prompt, to read in the queue
            info["prompt"] = a["prompt"].strip()[:4000]
        if a.get("recipe"):
            info["recipe"] = str(a["recipe"])
        if j["cmd"] == "edit_words" and a.get("edit_model"):  # ⏱ its time is learned per edit model (MiniMax-H3 ≫ Klein)
            info["edit_model"] = str(a["edit_model"])
            t = a.get("moss_turbo")
            if isinstance(t, dict) and t.get("steps"):  # ⚡ a MOSS-Image edit with its turbo: timed on its own (4 steps ≪ 30)
                info["moss_turbo"] = {"steps": int(t["steps"])}
        if not info.get("model"):  # 🧠 the model an Image to image job uses, named in its queue row (like Create's)
            lab = job_model_label(j["cmd"], a)
            if lab:
                info["model_label"] = lab
        if j["cmd"] in ("make_video", "edit_words") and a.get("width") and a.get("height"):  # 📐 its size, shown in the queue
            info.update(width=a.get("width"), height=a.get("height"))
        if a.get("h3_speed") in ("fast", "balanced"):  # ⚡ MiniMax-H3 in 2 / 3 steps: its time estimate is shorter
            info["h3_speed"] = a["h3_speed"]
        if j["cmd"] in ("edit_words", "heal", "peel", "gradient_map") and a.get("init_image") and not a.get("from_tools"):
            info["i2i"] = True  # Edit with words / Remove: progress shows in Image to image, where they were started
        if j["cmd"] == "generate":  # what the UI needs to estimate how long the job will take
            if a.get("h3_best"):  # ⬆ / 🧠 MiniMax-H3: the size it really draws at (jobDrawMp)
                info["h3_best"] = True
            if a.get("h3_upscale") is False:
                info["h3_upscale"] = False
            info.update(steps=a.get("steps"), images=a.get("num_images") or 1, width=a.get("width"),
                        height=a.get("height"), strength=a.get("strength") if a.get("init_image") else None,
                        enhance=bool(a.get("enhance_prompt")), faces=bool(a.get("restore_faces")),
                        fast=bool(a.get("fast")), nsfw_prompt=content.prompt_flag(a.get("prompt")),
                        sampler=samplers.label(a.get("sampler")) or None, cfg=a.get("cfg"),  # 🎛 shown in the queue
                        engine=a.get("ui_engine") or None,  # ⚡ the SDXL fast engine: its own time-left figures
                        # which tab made it: the live preview shows only there (Create or Image to image)
                        i2i=bool(a.get("init_image") or (isinstance(a.get("control"), dict) and a["control"].get("type"))),
                        loras=[{"name": l.get("name"), "weight": l.get("weight", 1.0)} for l in (a.get("loras") or [])
                               if isinstance(l, dict)])
        elif j["cmd"] == "compare":
            b = a.get("base") or {}
            try:
                import grid
                cells = len(grid.parse_values(a.get("x_axis"), a.get("x_values"))) * \
                    (len(grid.parse_values(a.get("y_axis"), a.get("y_values"))) if a.get("y_axis") else 1)
            except Exception:
                cells = 1
            info.update(steps=b.get("steps"), images=cells, width=b.get("width"), height=b.get("height"),
                        sampler=samplers.label(b.get("sampler")) or None, cfg=b.get("cfg"),
                        model=b.get("model"), loras=[{"name": l.get("name"), "weight": l.get("weight", 1.0)}
                                                     for l in (b.get("loras") or []) if isinstance(l, dict)])
        elif j["cmd"] in ("train_lora", "train_embedding"):
            info.update(steps=a.get("steps"), images=1)
        elif j["cmd"] == "postprocess":
            info.update(action=a.get("action"), upscale=(a.get("options") or {}).get("upscale_factor"))
        return info

    def _broadcast(self):
        emit({"type": "queue", "jobs": self.snapshot(), "paused": PAUSED.is_set()})

    def set_paused(self, on):
        """Pause / resume. Paused: the running image waits at its next step and no waiting job starts."""
        with self._cv:
            if on:
                PAUSED.set()
            else:
                PAUSED.clear()
            self._broadcast()
            self._cv.notify_all()

    def put(self, job, front=False):
        with self._cv:
            self.last_active = time.time()
            if front:
                self._waiting.insert(0, job)
            else:
                self._waiting.append(job)
            self._broadcast()
            self._cv.notify()

    def put_at(self, job, at):
        """A job into the waiting list at a place (0 = next)."""
        with self._cv:
            self.last_active = time.time()
            self._waiting.insert(max(0, min(int(at), len(self._waiting))), job)
            self._broadcast()
            self._cv.notify()

    def get(self):
        with self._cv:
            while (not self._waiting or PAUSED.is_set()) and not self.closed:
                self._cv.wait(1.0 if PAUSED.is_set() else None)
            if not self._waiting:
                return None
            self.running = self._waiting.pop(0)
            if _engine is not None:
                _engine.cancel_event.clear()  # under the lock
                _engine.skip_event.clear()  # (same: a skip meant for an earlier job must not leak), so a cancel for this job can't be lost
            self._broadcast()
            return self.running

    def done(self):
        with self._cv:
            self.running = None
            self.last_active = time.time()
            self._broadcast()

    def move(self, job_id, delta):
        """Move a waiting job up (delta < 0) or down in the queue. Returns its new place (0 = next), or None."""
        with self._cv:
            i = next((k for k, j in enumerate(self._waiting) if j["id"] == job_id), None)
            if i is None:
                return None
            k = max(0, min(len(self._waiting) - 1, i + int(delta)))
            if k != i:
                self._waiting.insert(k, self._waiting.pop(i))
                self._broadcast()
            return k

    def cancel(self, job_id):
        """Returns 'removed' (was waiting), 'stopping' (was running) or None."""
        with self._cv:
            for j in self._waiting:
                if j["id"] == job_id:
                    self._waiting.remove(j)
                    emit({"type": "error", "id": job_id, "msg": "Removed from queue", "cancelled": True})
                    self._broadcast()
                    return "removed"
            if self.running and self.running["id"] == job_id:
                if _engine is not None:
                    _engine.cancel_event.set()
                return "stopping"
        return None

    def cancel_all(self):
        with self._cv:
            for j in self._waiting:
                emit({"type": "error", "id": j["id"], "msg": "Removed from queue", "cancelled": True})
            self._waiting.clear()
            if self.running and _engine is not None:
                _engine.cancel_event.set()
            PAUSED.clear()  # nothing left to pause
            self._broadcast()

    def busy(self):
        with self._cv:
            return bool(self.running or self._waiting)

    def busy_with_work(self):
        """True if anything other than a preload is running or waiting."""
        with self._cv:
            return any(j["cmd"] != "preload" for j in ([self.running] if self.running else []) + self._waiting)

    def make_way(self, model=None, preload=False):
        """A real job arrived: drop waiting preloads, and stop a running one that loads a different model
        (one loading the same model lets it finish; so does a job that uses no model, but only on Macs with 12 GB or
        more: on 8 GB a face swap waited minutes behind a getting-ready SDXL load it didn't need, which also took
        the memory it did need). preload=True: another preload arrived, which only replaces the waiting ones."""
        with self._cv:
            for j in [j for j in self._waiting if j["cmd"] == "preload"]:
                self._waiting.remove(j)
                emit({"type": "result", "id": j["id"], "data": {"skipped": "replaced"}})
            r = self.running
            if not preload and r and r["cmd"] == "preload" and (
                    r.get("model") != model if model is not None else 0 < _ram_gb() < 12):
                r["stop"] = True  # (the engine may still be starting up: the worker checks this once it has one)
                if _engine is not None:
                    _engine.cancel_event.set()
            self._broadcast()

    def close(self):
        with self._cv:
            self.closed = True
            self._cv.notify_all()


jobs = JobQueue()


_train_folders = set()  # training folders opened in this session (captions may only be written there)


def handle_quick(cmd, a):
    """Commands answered immediately on the reader thread."""
    if cmd == "ping":
        return "pong"
    if cmd == "system_info":
        return engine().system_info()
    if cmd == "h3_licence":  # MiniMax-H3-Image's licence card: state, or accept / withdraw
        return engine().h3_licence(a)
    if cmd == "refmod_list":  # 🎬 Video → 🧬 RefMods: the files in ~/.protoartstudio/refmods
        import h3_refmod
        return {"mods": h3_refmod.listing(), "folder": str(h3_refmod.folder())}
    if cmd == "refmod_add":  # 🧬 copy RefMod files into the RefMods folder (a RefMod is 1-2 MB)
        import h3_refmod
        added, bad = [], []
        for f in a.get("paths") or []:
            d = h3_refmod.describe(f)
            if not d["ok"]:
                bad.append(f"{d['name']}: {d['why']}")
                continue
            dst = h3_refmod.folder() / Path(f).name
            if Path(f).resolve() != dst.resolve():
                shutil.copy2(f, dst)
            added.append(d["name"])
        return {"added": added, "bad": bad, "mods": h3_refmod.listing()}
    if cmd == "pc_setup_status":  # 🖥 PC: is the NVIDIA engine (PyTorch) here yet?
        import pc_setup
        return {**pc_setup.status(), "edition": platform_info.EDITION}
    if cmd == "video_status":  # 🎬 Video tab: what's on this Mac, the licence (accept / withdraw with "accept")
        import h3_video_engine
        if "accept" in a:
            h3_video_engine.accept_licence(bool(a["accept"]))
        import video_more  # 🎬 LTX and Wan on Macs with more memory
        if "accept_ltx" in a:
            video_more.accept_licence(bool(a["accept_ltx"]))
        if "ffmpeg" in a:
            try:
                video_more.set_ffmpeg(a["ffmpeg"] or None)
            except video_more.VideoError as e:
                return {**h3_video_engine.status(), "more": video_more.status(), "error": str(e)}
        import h3_fast_vae  # ⚡ / ✨ other decoders for MiniMax H3 (16 GB+)
        return {**h3_video_engine.status(), "more": video_more.status(), "decoders": h3_fast_vae.status()}
    if cmd == "list_models":
        if a.get("fresh"):  # just moved a model to the Trash (or added one): look in the folders again now
            model_hub._dirs_result["at"] = 0
        all_marks = content.load_marks()
        marks, people = all_marks["models"], all_marks["people_models"]
        rows = engine().list_models()
        for r in rows:
            r["people"] = bool(people.get(r["id"]))
            r["nsfw_mark"] = marks.get(r["id"])
            r["nsfw"] = content.effective(r.get("nsfw_auto"), r["nsfw_mark"])
        return rows
    if cmd == "list_samplers":
        return samplers.list_for(a.get("family", "sd15"), a.get("engine") or "")
    if cmd == "list_loras":
        all_marks = content.load_marks()
        marks, people = all_marks["loras"], all_marks["people_loras"]
        rows = loras.all_loras(paths.LORAS_DIR)
        for r in rows:
            r["people"] = bool(people.get(r["name"]))
            r["nsfw_mark"] = marks.get(r["name"])
            r["nsfw"] = content.effective(r.get("nsfw_auto"), r["nsfw_mark"])
        return rows
    if cmd == "content_mark":  # your own NSFW mark on a model or LoRA (value: true, false or null = automatic)
        v = a.get("value")
        kind = "models" if a.get("kind") == "model" else "loras"
        if a.get("tag") == "people":  # "made of real people" tag (Hide People); value true = tagged
            kind = "people_" + kind
            v = True if v else None
        content.set_mark(kind, str(a.get("name")), None if v is None else bool(v))
        return True
    if cmd == "content_status":
        return {"checker_installed": content.checker_installed(), "checker_mb": int(content.CHECKER_GB * 1000),
                "faces_unchecked": len(library.faces_unchecked()), **library.nsfw_counts()}
    if cmd == "library_nsfw_mark":
        v = a.get("mark")
        return library.set_nsfw_mark(a.get("ids") or [], None if v is None else bool(v))
    if cmd == "fast_vision_status":  # ⚡ Settings: is fast vision on, on which chip, anything turned off this session
        import fastvision
        fastvision.enabled = settings.get("fast_vision", True) is not False
        return fastvision.status()
    if cmd == "set_settings":
        settings.update({k: v for k, v in a.items() if k in settings})
        return settings
    if cmd == "comfy_chain":  # 🔗 Chain → 📂 Open a ComfyUI workflow: its samplers and tools as Chain steps (read only)
        import comfy_chain
        path = a.get("path")
        if path and not (os.path.isabs(path) and os.path.isfile(path)):
            raise ValueError("That file wasn't found.")
        if path and path.lower().endswith(".zip"):  # a Civitai workflow download: its biggest workflow
            import tempfile
            import link_import
            tmp = Path(tempfile.mkdtemp(prefix="wf-", dir=str(paths.HOME / "tmp") if (paths.HOME / "tmp").is_dir() else None))
            z = tmp / "workflow.zip"
            shutil.copyfile(path, z)
            found = []
            for f in link_import.workflow_files(str(z)):
                try:
                    g = link_import.graph_from_file(f)
                except Exception:  # noqa: BLE001
                    g = None
                if g:
                    found.append((link_import._size(g), f))
            if not found:
                raise ValueError("That .zip has no ComfyUI workflow in it (no .json, or a picture with one inside).")
            found.sort(reverse=True)
            r = comfy_chain.read(path=found[0][1])
            if len(found) > 1:
                r.setdefault("notes", []).append(f"The .zip had {len(found)} workflows: this is the biggest ({os.path.basename(found[0][1])}). "
                             "The others: " + ", ".join(os.path.basename(f) for _, f in found[1:]))
            return r
        if a.get("probe"):  # a picture dropped on Chain: a workflow inside it, or just a picture (no error, no traceback)
            import chain_embed
            mine = chain_embed.read(path) if path else None
            if mine:  # 🔗 a picture a chain made here: that chain
                return {"chain": mine}
            try:
                return comfy_chain.read(path=path, text=a.get("text"))
            except (ValueError, OSError):
                return {"found": False}
        return comfy_chain.read(path=path, text=a.get("text"))
    if cmd == "chain_embed":  # 🔗 keep the chain inside the pictures it made (unless Settings says no details in pictures)
        import chain_embed
        if settings.get("embed_meta") == "none":
            return {"written": 0}
        n = 0
        for p in (a.get("paths") or [])[:50]:
            if isinstance(p, str) and os.path.isabs(p) and str(Path(p).resolve()).startswith(str(paths.IMAGES_DIR.resolve())):
                try:
                    n += bool(chain_embed.embed(p, a.get("chain")))
                except Exception:  # noqa: BLE001  (a picture that can't be rewritten: left as it is)
                    pass
        return {"written": n}
    if cmd == "speed_report":  # 📊 this Mac's typical time per picture (How to → Speeds)
        import speed_report
        from engine import MODELS, total_ram_gb
        return speed_report.mine({k: v.get("label", "") for k, v in MODELS.items()}, total_ram_gb())
    if cmd == "pdf_prompts":  # 📄 the prompts in a PDF (Create → 📋 List, or a PDF dropped in Tools)
        import pdf_prompts
        return pdf_prompts.scan(a.get("path"), mode=a.get("mode") or "auto", tidy=bool(a.get("tidy")))
    if cmd == "lora_triggers":
        name = a.get("name")
        row = next((l for l in loras.all_loras(paths.LORAS_DIR) if l["name"] == name), None)
        saved = (library.get_setting("lora_triggers", {}) or {}).get(name)
        if row is None:
            return {"found": [], "suggested": [], "saved": saved}
        original = diffusionbee.originals().get(row["file"]) if row["file"].endswith(".tdict") else None
        res = loras.find_triggers(row["file"], original)
        res["saved"] = saved
        res["strength"] = loras.sidecar_strength(row["file"])  # the page's recommended strength (Civitai downloads)
        return res
    if cmd == "lora_triggers_save":
        allt = library.get_setting("lora_triggers", {}) or {}
        words = [w.strip() for w in (a.get("words") or []) if str(w).strip()]
        if words:
            allt[a["name"]] = words
        else:
            allt.pop(a["name"], None)  # empty = go back to the automatically found words
        library.set_setting("lora_triggers", allt)
        return allt.get(a["name"])
    if cmd == "wildcards_list":
        import wildcards
        wildcards.folder().mkdir(parents=True, exist_ok=True)
        return {"folder": str(wildcards.folder()), "files": wildcards.list_files()}
    if cmd == "wildcards_preview":
        import random as _r
        import wildcards
        text = a.get("text") or ""
        return [wildcards.resolve(text, _r.Random()) for _ in range(int(a.get("count") or 4))]
    if cmd == "settings_reset":
        # Back to defaults. Never deletes images, models, LoRAs, presets, saved trigger words or the library.
        if jobs.busy():
            raise ValueError("Wait for the queue to finish first.")
        done = []
        if a.get("folders"):
            paths.IMAGES_DIR = paths.HOME / "images"
            paths.IMAGES_DIR.mkdir(parents=True, exist_ok=True)
            library.set_setting("images_dir", None)
            loras.EXTRA_DIRS[:] = []
            library.set_setting("lora_dirs", [])
            loras.FOLDER_FAMILY.clear()
            library.set_setting("lora_dir_families", {})
            model_hub.MODEL_DIRS[:] = []
            model_hub.invalidate()
            library.set_setting("model_dirs", [])
            done.append("folders")
        if a.get("settings"):
            net.strict = False
            library.set_setting("strict_offline", False)
            diffusionbee.enabled = True
            library.set_setting("import_diffusionbee", True)
            settings.update({"force_load": False, "low_memory": False, "image_format": "png", "jpeg_quality": 92,
                             "previews": True, "embed_meta": "details"})
            done.append("settings")
        return {"done": done, "images_dir": str(paths.IMAGES_DIR), "default_loras": str(paths.LORAS_DIR)}
    if cmd == "edit_start":
        import edits
        src_id = a.get("image_id")
        src_path = a.get("path")
        settings_ = None
        if src_id is not None:
            rec = library.get_image(int(src_id))
            if rec is None:
                raise ValueError("That picture isn't in the library any more.")
            src_path, settings_ = rec["path"], rec.get("settings")
        return {"file": edits.start(src_path, src_id, settings_, a.get("editor") or "PhotoCraft"),
                "folder": str(edits.folder())}
    if cmd == "image_b64":  # Adjust, when the window's own file reader isn't there (app not fully restarted)
        import base64
        import pictures
        p = str(a.get("path") or "")
        if not pictures.is_supported(p) or not os.path.isfile(p):
            raise ValueError("That picture wasn't found.")
        p = pictures.prepare(p)  # HEIC, TIFF, AVIF, RAW…: a PNG made by macOS, which the window can show
        if os.path.getsize(p) > 200 * 1024 * 1024:
            raise ValueError("That picture is too big to adjust.")
        with open(p, "rb") as fh:
            return {"data": base64.b64encode(fh.read()).decode("ascii")}
    if cmd == "adjust_save":  # Adjust (sliders and filters): the page wrote the finished PNG; add it to the Library
        import edits
        tmp_dir = os.path.realpath(str(paths.HOME / "adjust"))
        if a.get("data_b64"):  # (sent inline when the window's own file writer isn't there)
            import base64
            import uuid
            raw = base64.b64decode(a["data_b64"])
            if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("The adjusted picture isn't a PNG.")
            os.makedirs(tmp_dir, exist_ok=True)
            a["file"] = os.path.join(tmp_dir, f"adjust_{uuid.uuid4().hex[:8]}.png")
            with open(a["file"], "wb") as fh:
                fh.write(raw)
        f = os.path.realpath(str(a.get("file") or ""))
        if not f.startswith(tmp_dir + os.sep) or not os.path.isfile(f):
            raise ValueError("The adjusted picture wasn't found.")
        src_id = a.get("image_id")
        src_path = a.get("path")
        settings_ = {}
        if src_id is not None:
            src = library.get_image(int(src_id))
            if src:
                src_path = src["path"]
        adjust = a.get("adjust") if isinstance(a.get("adjust"), dict) else {}
        warp = a.get("editor") == "Puppet warp"  # Tools → 🪡 Puppet warp saves through here too
        text = a.get("editor") == "Text"  # and Tools → 🔤 Replace text
        board = a.get("editor") == "Canvas"  # and Image to image → 🧱 Canvas
        paper = a.get("editor") == "Paper lettering"  # and Tools → 📄 Paper lettering (a new picture, no source)
        painted = a.get("editor") == "Paint"  # and 🖌 Paint (a painting of the source, made in the window)
        composed = a.get("editor") in ("Double exposure", "Place on a surface", "Fire trail")  # and the 🧪 Compose window
        qr = a.get("editor") == "QR code"  # and ⛓ Chain's ▦ QR code step (a new picture, no source)
        info = {"source_id": src_id, "source_path": src_path,
                "editor": a.get("editor") if composed or qr else "Puppet warp" if warp else "Text" if text else "Canvas" if board else "Paper lettering" if paper else "Paint" if painted else "Adjust", "settings": settings_}
        if paper:
            settings_["prompt"] = "📄 Paper lettering: " + str(adjust.get("text") or "").replace("\n", " ")[:120]
        if qr:
            settings_["prompt"] = "▦ QR code: " + str(adjust.get("text") or "").replace("\n", " ")[:120]
        if composed:
            settings_["prompt"] = "🧪 " + a.get("editor") + (": " + str(adjust.get("text"))[:120] if adjust.get("text") else "")
        try:
            rec = edits.import_into_library(library, paths.IMAGES_DIR, thumbs, f, info, emit,
                                            extra={"compose": adjust} if composed else {"qr": adjust} if qr else {"puppet": adjust} if warp else {"text": adjust} if text else {"canvas": adjust} if board else {"paper_text": adjust} if paper else {"paint": adjust} if painted else {"adjust": adjust},
                                            suffix="composed" if composed else "qr" if qr else "warped" if warp else "text" if text else "canvas" if board else "paper" if paper else "painted" if painted else "adjusted")
        finally:
            try:
                os.remove(f)
            except OSError:
                pass
        return rec
    if cmd in ("mockup3d_import", "mockup3d_models", "mockup3d_model_get", "mockup3d_model_redo", "mockup3d_model_remove"):
        import model3d_import as m3
        try:
            if cmd == "mockup3d_import":
                return m3.import_file(a.get("path") or "", a.get("label"), a.get("up"), int(a.get("turn") or 0))
            if cmd == "mockup3d_models":
                return m3.listing()
            if cmd == "mockup3d_model_get":
                return m3.get(a.get("id"))
            if cmd == "mockup3d_model_redo":
                return m3.redo(a.get("id"), a.get("up"), int(a.get("turn") or 0))
            return m3.remove(a.get("id"))
        except m3.ImportError3D as e:
            raise ValueError(str(e))
    if cmd == "crop_save":  # ✂ Crop: the picture's own pixels cut to a box (no resampling), saved as a new Library picture
        import uuid
        import edits
        from PIL import Image as _Img
        src_id = a.get("image_id")
        src_path = a.get("path")
        if src_id is not None:
            src = library.get_image(int(src_id))
            if src:
                src_path = src["path"]
        if not src_path or not os.path.isfile(src_path):
            raise ValueError("That picture wasn't found.")
        b = a.get("box") or {}
        with _Img.open(src_path) as im:
            im.load()
            W, H = im.size
            x0 = max(0, min(W - 1, int(round(float(b.get("x", 0))))))
            y0 = max(0, min(H - 1, int(round(float(b.get("y", 0))))))
            x1 = max(x0 + 1, min(W, int(round(float(b.get("x", 0)) + float(b.get("w", W))))))
            y1 = max(y0 + 1, min(H, int(round(float(b.get("y", 0)) + float(b.get("h", H))))))
            out = im.crop((x0, y0, x1, y1))
            if out.mode not in ("RGB", "RGBA"):
                out = out.convert("RGBA" if "A" in out.getbands() else "RGB")
        tmp_dir = os.path.realpath(str(paths.HOME / "adjust"))
        os.makedirs(tmp_dir, exist_ok=True)
        f = os.path.join(tmp_dir, f"crop_{uuid.uuid4().hex[:8]}.png")
        out.save(f)
        info = {"source_id": src_id, "source_path": src_path, "editor": "Crop", "settings": {}}
        try:
            return edits.import_into_library(library, paths.IMAGES_DIR, thumbs, f, info, emit,
                                             extra={"crop": {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0}}, suffix="cropped")
        finally:
            try:
                os.remove(f)
            except OSError:
                pass
    if cmd == "perspective_auto":  # 📐 ⚡ Auto: the picture's long upright and level straight edges, as guide lines
        import perspective
        return perspective.auto_guides(_persp_src(a))
    if cmd == "perspective_save":  # 📐 the picture straightened by the guides, saved as a new Library picture
        import uuid
        import edits
        import perspective
        src_path = _persp_src(a)
        out = perspective.warp(src_path, a.get("src"), a.get("dst"), crop=a.get("crop", True) is not False, box=a.get("box"))
        tmp_dir = os.path.realpath(str(paths.HOME / "adjust"))
        os.makedirs(tmp_dir, exist_ok=True)
        f = os.path.join(tmp_dir, f"persp_{uuid.uuid4().hex[:8]}.png")
        out.save(f)
        info = {"source_id": a.get("image_id"), "source_path": src_path, "editor": "Perspective", "settings": {}}
        try:
            return edits.import_into_library(library, paths.IMAGES_DIR, thumbs, f, info, emit,
                                             extra={"perspective": {"mode": a.get("mode"), "intensity": a.get("intensity"),
                                                                    "crop": a.get("crop", True) is not False}},
                                             suffix="straightened")
        finally:
            try:
                os.remove(f)
            except OSError:
                pass
    if cmd == "place_surface":  # 🧷 (Chain) a design laid onto a billboard / sign / screen in a photo, in perspective
        import uuid
        import edits
        import detailer
        import place_surface
        import pictures
        from PIL import Image, ImageOps
        src_path = str(a.get("path") or "")
        photo = ImageOps.exif_transpose(Image.open(pictures.prepare(src_path))).convert("RGB")
        design = ImageOps.exif_transpose(Image.open(pictures.prepare(str(a.get("design") or ""))))
        W, H = photo.size
        corners = a.get("corners")
        if isinstance(corners, list) and len(corners) == 4:
            q = [[float(x) * W, float(y) * H] for x, y in corners]
        elif a.get("mask"):
            q = place_surface.corners_from_mask(detailer.decode_mask(a["mask"], photo.size))
            if q is None:
                from engine import UserError
                raise UserError("🧷 The selection is too small to place the picture on: select the billboard or sign itself.")
        else:
            from engine import UserError
            raise UserError("🧷 Say where it goes: cable a 🎯 Select (e.g. “the billboard”) into Place on a surface.")
        out = place_surface.place(photo, design, q, fit=a.get("fit") or "fill", shading=float(a.get("shading", 0.6)))
        tmp_dir = os.path.realpath(str(paths.HOME / "adjust"))
        os.makedirs(tmp_dir, exist_ok=True)
        f = os.path.join(tmp_dir, f"surface_{uuid.uuid4().hex[:8]}.png")
        out.save(f)
        info = {"source_id": a.get("image_id"), "source_path": src_path, "editor": "Place on a surface", "settings": {}}
        try:
            return edits.import_into_library(library, paths.IMAGES_DIR, thumbs, f, info, emit,
                                             extra={"place_surface": {"design": os.path.basename(str(a.get("design") or "")), "fit": a.get("fit") or "fill",
                                                                      "shading": float(a.get("shading", 0.6)), "corners": [[round(x / W, 4), round(y / H, 4)] for x, y in q.tolist()] if hasattr(q, "tolist") else corners}},
                                             suffix="placed")
        finally:
            try:
                os.remove(f)
            except OSError:
                pass
    if cmd == "edit_check":
        import edits
        recs = edits.check(lambda f, info: edits.import_into_library(library, paths.IMAGES_DIR, thumbs, f, info, emit))
        return {"imported": recs, "pending": edits.pending()}
    if cmd == "edit_pending":
        import edits
        return {"pending": edits.pending(), "folder": str(edits.folder())}
    if cmd == "edit_finish":
        import edits
        return {"pending": edits.finish(a.get("name"))}
    if cmd == "export_image":  # Library → Batch edit & export: one picture at a time (the page shows progress)
        import batch_export
        tmp_dir = os.path.realpath(str(paths.HOME / "adjust"))
        rec = None
        if a.get("image_id") is not None:
            rec = library.get_image(int(a["image_id"]))
            if rec is None:
                raise ValueError("That picture isn't in the Library any more.")
        src = rec["path"] if rec else None
        tmp = a.get("tmp_file")
        if a.get("data_b64") and not tmp:  # (sent inline when the window's own file writer isn't there)
            import base64
            import uuid
            raw = base64.b64decode(a["data_b64"])
            if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError("The adjusted picture isn't a PNG.")
            os.makedirs(tmp_dir, exist_ok=True)
            tmp = os.path.join(tmp_dir, f"export_{uuid.uuid4().hex[:8]}.png")
            with open(tmp, "wb") as fh:
                fh.write(raw)
        if tmp:  # the page already applied an Adjust preset and wrote the result here
            tmp = os.path.realpath(str(tmp))
            if not tmp.startswith(tmp_dir + os.sep) or not os.path.isfile(tmp):
                raise ValueError("The adjusted picture wasn't found.")
        if not (tmp or (src and os.path.isfile(src))):
            raise ValueError(f"The picture file is missing: {src}")
        dest = str(a.get("dest") or "")
        if not os.path.isabs(dest) or re.search(r"\.app(/|$)", dest):
            raise ValueError("Choose the folder to save to.")
        settings_ = None
        if rec:
            settings_ = dict(rec.get("settings") or {})
            settings_.update({k: rec[k] for k in ("prompt", "negative_prompt", "model", "sampler", "steps", "cfg", "seed")
                              if k in rec})
            settings_["loras"] = rec.get("loras") or []
        try:
            info = batch_export.name_info(rec, src or tmp, int(a.get("n") or 1), a.get("preset") or "")
            opts = dict(a.get("opts") or {})
            opts["_orig_ext"] = os.path.splitext(src or tmp)[1]  # "same format" means the original's
            out = batch_export.export_one(tmp or src, dest, opts, info, settings_)
            if src and os.path.isfile(src):
                out["src_bytes"] = os.path.getsize(src)
            return out
        finally:
            if tmp:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    if cmd == "image_prepare":  # a picture you dropped or picked: HEIC, TIFF, RAW… become a PNG the app can show
        import pictures
        out = pictures.prepare(a.get("path"))
        pictures.clear_cache()
        return {"path": out, "converted": out != str(a.get("path"))}
    if cmd == "library_get":
        rec = library.get_image(int(a.get("id")))
        if rec is None:
            raise ValueError("That picture isn't in the Library any more.")
        return rec
    if cmd == "export_presets_get":
        return [x for x in (library.get_setting("export_presets", []) or []) if isinstance(x, dict)]
    if cmd == "export_presets_set":
        presets = [{"name": str(x["name"]).strip()[:60] or "Preset", "set": x["set"]}
                   for x in (a.get("presets") or [])[:100]
                   if isinstance(x, dict) and isinstance(x.get("name"), str) and isinstance(x.get("set"), dict)]
        library.set_setting("export_presets", presets)
        return presets
    if cmd == "default_export_dir":
        d = Path.home() / "Pictures" / "Protoart Exports"
        return {"path": str(d)}
    if cmd == "adjust_presets_get":  # Adjust: your saved combinations of sliders and filters
        return [x for x in (library.get_setting("adjust_presets", []) or []) if isinstance(x, dict)]
    if cmd == "adjust_presets_set":
        presets = []
        for x in (a.get("presets") or [])[:200]:
            if isinstance(x, dict) and isinstance(x.get("name"), str) and isinstance(x.get("set"), dict):
                presets.append({"name": x["name"].strip()[:60] or "Preset", "set": x["set"]})
        library.set_setting("adjust_presets", presets)
        return presets
    if cmd == "lora_triggers_all":
        return library.get_setting("lora_triggers", {}) or {}
    if cmd == "list_embeddings":  # Create (above the negative prompt) and Settings → Embeddings
        roles = library.get_setting("embedding_roles", {}) or {}
        out = []
        for e in embeddings.all_embeddings():
            row = {k: e.get(k) for k in ("name", "family", "file", "source", "vectors", "size_kb", "nsfw_auto")}
            role = embeddings.role_for(e.get("name"), roles)  # where you said it goes (Train, Models), else by its name
            row["negative"] = role == "negative" if role else embeddings.is_negative_name(e.get("name"))
            row["role_set"] = bool(role)
            out.append(row)
        return out
    if cmd == "embedding_role":  # which box an embedding goes in: "prompt" or "negative" ("" = decide by its name)
        name = str(a.get("name") or "").strip()[:120]
        role = a.get("role") if a.get("role") in ("prompt", "negative") else None
        if not name:
            raise ValueError("No embedding name.")
        roles = dict(library.get_setting("embedding_roles", {}) or {})
        if role:
            roles[embeddings.base_name(name)] = role
        else:
            roles.pop(embeddings.base_name(name), None)
        library.set_setting("embedding_roles", roles)
        return {"name": name, "role": role}
    if cmd == "embedding_dirs_get":
        return {"dirs": embeddings.EXTRA_DIRS, "default": embeddings.own_dir()}
    if cmd == "embedding_dirs_set":
        dirs = []
        for d in a.get("dirs") or []:
            if isinstance(d, str) and os.path.isabs(d) and d not in dirs and d != embeddings.own_dir():
                dirs.append(d)
        embeddings.EXTRA_DIRS[:] = dirs
        library.set_setting("embedding_dirs", dirs)
        return {"dirs": dirs, "default": embeddings.own_dir()}
    if cmd == "embedding_add_files":  # Settings → Embeddings → Add embedding files… (copies them in)
        files = [f for f in (a.get("files") or []) if isinstance(f, str) and os.path.isabs(f)]
        return embeddings.add_files(files[:200])
    if cmd == "lora_dirs_get":
        return {"dirs": loras.EXTRA_DIRS, "default": str(paths.LORAS_DIR), "families": dict(loras.FOLDER_FAMILY),
                "access": {d: paths.folder_access(d) for d in loras.EXTRA_DIRS}}
    if cmd == "lora_dirs_set":
        dirs = []
        for d in a.get("dirs") or []:
            if isinstance(d, str) and os.path.isabs(d) and d not in dirs:
                dirs.append(d)
        loras.EXTRA_DIRS[:] = dirs
        library.set_setting("lora_dirs", dirs)
        keep = set(dirs) | {str(paths.LORAS_DIR)}  # a removed folder (and its sub-folders) forgets its type
        for k in [k for k in loras.FOLDER_FAMILY
                  if not any(k == d or k.startswith(d.rstrip("/") + "/") for d in keep)]:
            del loras.FOLDER_FAMILY[k]
        library.set_setting("lora_dir_families", dict(loras.FOLDER_FAMILY))
        return {"dirs": dirs, "default": str(paths.LORAS_DIR), "families": dict(loras.FOLDER_FAMILY)}
    if cmd == "model_family":  # a base model file's type, picked by you: SD 1.5 or SDXL (null = automatic)
        mid, fam = str(a.get("id") or ""), a.get("family")
        if ":" not in mid:
            raise ValueError("Only your own model files can be re-typed.")
        fl = fam if fam in loras.FLAVORS else None  # Pony / Illustrious / NoobAI: an SDXL model of that kind
        fam = "sdxl" if fl else fam
        if fl:
            model_hub.MODEL_FLAVOR[mid] = fl
        else:
            model_hub.MODEL_FLAVOR.pop(mid, None)
        library.set_setting("model_flavors", dict(model_hub.MODEL_FLAVOR))
        if fam in ("sd15", "sdxl"):
            model_hub.MODEL_FAMILY[mid] = fam
        else:
            model_hub.MODEL_FAMILY.pop(mid, None)
        library.set_setting("model_families", dict(model_hub.MODEL_FAMILY))
        if _engine is not None and _engine.loaded_key and _engine.loaded_key[0] == mid and not jobs.busy():
            _engine.unload()  # it loads as the new type next time
        return dict(model_hub.MODEL_FAMILY)
    if cmd == "lora_family":  # one LoRA's type, picked by you (family null = back to automatic)
        name, fam = str(a.get("name") or ""), a.get("family")
        if not name:
            raise ValueError("Which LoRA?")
        fl = fam if fam in loras.FLAVORS else None  # Pony / Illustrious / NoobAI: an SDXL LoRA made for that kind
        fam = "sdxl" if fl else fam
        if fl:
            loras.NAME_FLAVOR[name] = fl
        else:
            loras.NAME_FLAVOR.pop(name, None)
        library.set_setting("lora_flavors", dict(loras.NAME_FLAVOR))
        moved = None
        if fam in loras.FAMILIES and a.get("move", True):
            moved = move_lora_to_type_folder(name, fam)  # into the LoRA folder set to that type, if there is one
        if fam in loras.FAMILIES:
            loras.NAME_FAMILY[name] = fam
        else:
            loras.NAME_FAMILY.pop(name, None)
        library.set_setting("lora_families", dict(loras.NAME_FAMILY))
        return {"families": dict(loras.NAME_FAMILY), "moved": moved}
    if cmd == "lora_sort":  # Settings → LoRA folders → Sort into type folders (dry_run: just the plan)
        if not a.get("dry_run") and jobs.busy():
            raise ValueError("Wait for the queue to finish first (a LoRA may be in use).")
        return sort_loras(a.get("dir"), dry_run=bool(a.get("dry_run")))
    if cmd == "lora_dir_family":  # Settings → LoRA folders → "these are …": every LoRA in the folder is that type
        d, fam = a.get("dir"), a.get("family")
        if not isinstance(d, str) or not os.path.isabs(d):
            raise ValueError("Pick a folder first.")
        if fam in loras.FAMILIES:
            loras.FOLDER_FAMILY[d] = fam
        else:
            loras.FOLDER_FAMILY.pop(d, None)  # "detect automatically"
        library.set_setting("lora_dir_families", dict(loras.FOLDER_FAMILY))
        return {"dirs": loras.EXTRA_DIRS, "default": str(paths.LORAS_DIR), "families": dict(loras.FOLDER_FAMILY)}
    if cmd == "log_tail":
        try:
            with open(LOG_PATH, "rb") as f:
                f.seek(0, 2)
                size = f.tell()
                f.seek(max(0, size - int(a.get("bytes") or 20000)))
                text = f.read().decode("utf-8", "replace")
                # the home folder (your username) is shown as ~ so the log can be shared safely
                return {"text": text.replace(str(Path.home()), "~"), "path": str(LOG_PATH)}
        except OSError:
            return {"text": "", "path": str(LOG_PATH)}
    if cmd == "log_clear":
        try:
            with open(LOG_PATH, "w"):
                pass
            old_log = LOG_PATH.with_suffix(".old.log")
            if old_log.exists():
                old_log.unlink()
        except OSError as e:
            raise ValueError(f"Couldn't clear the log: {e}")
        return True
    if cmd == "convert_list":
        out = []
        picked = [p for p in (a.get("paths") or []) if isinstance(p, str) and os.path.isabs(p)]
        if picked:  # Tools → Convert → Pick files or a folder…: .tdict files anywhere you choose
            import tdict_reader
            want, folders = set(), []
            for p in picked:
                rp = os.path.realpath(p)
                if os.path.isdir(rp):
                    folders.append(rp)
                elif rp.endswith(".tdict") and os.path.isfile(rp):
                    want.add(rp)
                _convert_picked.add(rp)
            found = tdict_reader.scan(folders, recursive=True) + \
                tdict_reader.scan(sorted({os.path.dirname(w) for w in want}), recursive=False)
            seen = set()
            for i in found:
                rf = os.path.realpath(i["file"])
                inside = rf in want or any(rf.startswith(f + os.sep) for f in folders)
                if not inside or rf in seen:
                    continue
                seen.add(rf)
                if i["kind"] in ("lora", "checkpoint", "embedding", "controlnet") and not i.get("error"):
                    out.append({"file": i["file"], "name": i["name"], "kind": i["kind"], "family": i.get("family"),
                                "size_mb": i.get("size_mb")})
            return {"items": out, "picked": True, "default_out": str(paths.CONVERTED_DIR), "free_gb": round(
                __import__("shutil").disk_usage(paths.HOME).free / 2**30, 1)}
        for i in diffusionbee.items(force=True):
            if i["kind"] in ("lora", "checkpoint", "embedding", "controlnet") and not i.get("error"):
                out.append({"file": i["file"], "name": i["name"], "kind": i["kind"], "family": i.get("family"),
                            "size_mb": i.get("size_mb")})
        return {"items": out, "default_out": str(paths.CONVERTED_DIR), "free_gb": round(
            __import__("shutil").disk_usage(paths.HOME).free / 2**30, 1)}
    if cmd == "fx_preview":  # ✨ the effect's live preview (small, not saved)
        return _engine.fx_preview(a) if _engine is not None else None
    if cmd == "film_preview":  # 🎞 the film look's live preview (small, not saved)
        return _engine.film_preview(a) if _engine is not None else None
    if cmd == "papercut_preview":  # 📄 the paper cut-out's live preview (small, not saved) from the found subject
        return _engine.papercut_preview(a) if _engine is not None else None
    if cmd == "select_object":
        import select_object
        from PIL import Image, ImageOps
        import pictures
        src = a.get("path") or ""
        if not os.path.isfile(src):
            raise ValueError("Couldn't open the picture.")
        image = ImageOps.exif_transpose(Image.open(pictures.prepare(src)))
        r = a.get("rect") or [0, 0, 1, 1]
        url, found = select_object.select(image, [float(v) for v in r[:4]], int(a.get("width") or image.width),
                                          int(a.get("height") or image.height))
        return {"mask": url, "found": found}
    if cmd == "list_vaes":
        import vaes
        return {"vaes": vaes.list_vaes(), "folder": str(paths.VAE_DIR)}
    if cmd == "vae_auto":  # what Create → VAE "Automatic" will use with this model
        import vaes
        from engine import all_models
        spec = all_models().get(a.get("model")) or {}
        name, why = vaes.auto_for(spec.get("file"), spec.get("family"))
        return {"name": name, "why": why}
    if cmd == "list_controlnets":
        import controlnet as cnet
        return {"controlnets": cnet.user_files(), "folder": str(paths.CONTROLNET_DIR)}
    if cmd == "control_types":
        import controlnet as cnet
        return cnet.list_types()
    if cmd == "train_scan":
        import trainer
        items = trainer.scan_dataset(a.get("folder"), include_skipped=True)
        _train_folders.add(os.path.realpath(str(a.get("folder"))))
        used = sum(1 for it in items if it["fit"] != trainer.SKIP)
        return {"items": items, "suggested_steps": trainer.suggest_steps(used)}
    if cmd == "idol_status":  # 🧊 Make 3D (Idol, 16 GB+ Macs): set up? models here? this Mac's memory, the token
        import idol3d
        return idol3d.status()
    if cmd == "splat_points":  # 🧊 a Make 3D .ply as points for the app's viewer (only the app's own 3D folder)
        import idol3d
        p = os.path.realpath(str(a.get("path") or ""))
        base = os.path.realpath(str(paths.IMAGES_DIR / "3D"))
        if not (p.startswith(base + os.sep) and p.endswith(".ply") and os.path.isfile(p)):
            raise ValueError("That 3D file wasn't found.")
        return idol3d.read_ply(p)
    if cmd == "mesh3d_status":  # 🧊 Make 3D: is it set up, is the model here (and its licence notice)
        import mesh3d
        return mesh3d.status()
    if cmd == "train_set_make":  # 🧩 Train → Build a training set: copies of the made pictures + a caption file each
        name = re.sub(r"[^\w\- ]+", "_", str(a.get("name") or "")).strip()[:60] or "training set"
        root = paths.HOME / "training sets"
        dest, k = root / name, 2
        while dest.exists():
            dest, k = root / f"{name} {k}", k + 1
        dest.mkdir(parents=True)
        n = 0
        for it in (a.get("items") or [])[:200]:
            if not isinstance(it, dict):
                continue
            src = Path(str(it.get("path") or ""))
            if not src.is_file() or src.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
                continue
            n += 1
            out = dest / f"{n:03d}{src.suffix.lower()}"
            shutil.copy2(src, out)  # a copy: the picture in the Library stays where it is
            out.with_suffix(".txt").write_text(" ".join(str(it.get("caption") or "").split()), encoding="utf-8")
        if not n:
            shutil.rmtree(dest, ignore_errors=True)
            raise ValueError("None of the pictures could be copied into the training set.")
        _train_folders.add(os.path.realpath(str(dest)))
        return {"folder": str(dest), "count": n}
    if cmd == "train_captions_save":
        import trainer
        # only caption files next to images in a training folder that was opened in the Train tab
        items = [it for it in (a.get("items") or []) if isinstance(it, dict)
                 and os.path.realpath(os.path.dirname(str(it.get("path", "")))) in _train_folders]
        return trainer.save_captions(items)
    if cmd in ("train_framing_save", "train_square_copies"):  # Train tab: how each picture is cropped to a square
        import trainer
        folder = os.path.realpath(str(a.get("folder")))
        if folder not in _train_folders:
            raise ValueError("Open the training folder in the Train tab first.")
        framing = a.get("framing") if isinstance(a.get("framing"), dict) else {}
        if cmd == "train_framing_save":
            return {"saved": trainer.save_framing(folder, framing)}
        res = int(a.get("size") or 512)
        if res not in (512, 768, 1024):
            raise ValueError("Pick 512, 768 or 1024.")
        trainer.save_framing(folder, framing)
        r = trainer.save_square_copies(folder, res, framing)
        _train_folders.add(os.path.realpath(r["folder"]))
        return r
    if cmd == "link_check":  # Models → 📥 Add from link → Check (reads; installs nothing)
        import link_import
        import settings_import
        if net.strict:
            raise ValueError("Strict offline mode is on (Settings → Privacy), so links can't be checked.")
        net.ensure_downloads_work()
        try:  # (connection problems are said as they are: not as a Hugging Face download problem)
            url = str(a.get("url") or "").strip()
            get_file = link_import.fetch
            token = library.get_setting("civitai_token")
            if a.get("as_file") and token and civitai.key_goes_to(url):  # (the key only ever goes to Civitai itself)
                get_file = lambda u, d: link_import.fetch(u, d, {"Authorization": f"Bearer {token}"})  # noqa: E731
            r = link_import.check(url, str(paths.HOME / "tmp" / "links"), _have_file, settings_import.read,
                                  get_file=get_file, as_file=bool(a.get("as_file")))
            if r.get("kind") == "addon":  # 🧩 a Protoart add-on: its summary, at the exact commit Install will use
                import addons
                try:
                    r = addons.inspect(r["owner"], r["repo"], link_import.curl_json, host=r.get("host") or "github.com",
                                       get_text=link_import.curl_text)
                except (ValueError, KeyError, LookupError) as e:
                    raise ValueError(f"That's a Protoart add-on, but {e}.")
        except link_import.RateLimited:
            problem = "GitHub's limit of checks per hour was reached (about 60 an hour without signing in): try again in an hour."
        except ConnectionError as e:
            problem = f"{e} Check the internet connection, then press Check again."
        except LookupError:
            problem = "That wasn't found (it may be private, or the link has a typo)."
        else:
            return r
        raise ValueError(problem)  # (outside the except: not read as a Hugging Face download problem)
    if cmd == "estimate":  # ⏱ before a picture starts: how long one like it took on this Mac, and 📐 the size it's drawn at
        out = jobclock.estimate(a.get("model"), a.get("kind") or "generate", a.get("width"), a.get("height")) or {}
        try:
            from engine import all_models
            import memory
            fam = (all_models().get(a.get("model")) or {}).get("family")
            kind = {"flux2": "generate", "flux3": "generate", "moss": "moss"}.get(fam)
            w, h = int(a.get("width") or 0), int(a.get("height") or 0)
            spec_ = all_models().get(a.get("model")) or {}
            if not kind and fam and spec_.get("engine") == "mlx" and fam not in ("sdxl", "sd15", "h3") \
                    and a.get("fit_memory", True) is not False:
                # 📐 Z-Image, ERNIE, FLUX.1…: drawn at the size that fits this Mac, then enlarged (Real-ESRGAN)
                fs = memory.fit_size(w, h, memory.fits_px(a.get("model"), "generate"))
                if fs:
                    out["fit"] = {"width": fs[0], "height": fs[1], "how": "esrgan", "steppe_here": True}
            if kind and a.get("fit_memory", True) is not False and w * h > memory.fits_px(
                    a.get("model"), "generate", defaults=kind):
                from huggingface_hub import try_to_load_from_cache
                out["fit"] = {"width": max(256, round(w / 32) * 16), "height": max(256, round(h / 32) * 16),
                              "steppe_here": isinstance(try_to_load_from_cache("TensorForger/Steppe-Flux.2",
                                                                               "steppe_flux_2_200M_1step.safetensors"), str)}
        except Exception:  # noqa: BLE001
            pass
        return out or None
    if cmd == "fast_check":  # 📋 Create's 🔥 / 🐌 line: what would keep this picture off the fast engine
        import capabilities
        import sdxl_mlx
        from engine import all_models
        spec = all_models().get(a.get("model")) or {}
        fam = spec.get("family")
        if fam not in ("sd15", "sdxl") or spec.get("engine") == "mlx":
            return None
        flags = capabilities.quick_flags(a, spec, fam)
        out = [{"id": i, "label": w} for i, w in capabilities.sd_blockers(flags)]
        s_ = a.get("sampler") or sdxl_mlx.DEFAULT_SAMPLER
        if not a.get("fast") and s_ not in sdxl_mlx.SAMPLERS:
            out.insert(0, {"id": "sampler", "label": f"the {s_} sampler"})
        return {"blockers": out}
    if cmd == "speed_report":  # ⏱ picture info → where the time went (the job that made this picture)
        return jobclock.for_record(a.get("record"))
    if cmd == "addon_list":  # Tools → 🧩 Add-ons
        import addons
        return {"addons": [{"id": k, "manifest": v["manifest"], "sha": v.get("sha"), "from": v.get("from"),
                            "installed_at": v.get("installed_at")} for k, v in addons.installed().items()]}
    if cmd == "addon_remove":
        import addons
        addons.remove(str(a.get("id") or ""))
        return {"removed": a.get("id")}
    if cmd == "civitai_inspect":  # Settings → Models → From Civitai → Check
        if net.strict:
            raise ValueError("Strict offline mode is on (Settings → Privacy), so Civitai can't be checked.")
        net.ensure_downloads_work()  # route through curl when a firewall blocks Python (no other change)
        info = civitai.inspect(a.get("url"), library.get_setting("civitai_token"))
        info["destinations"] = civitai_destinations(info)
        try:  # "you may already have this"
            look = [d["path"] for d in info["destinations"]]
            if info.get("kind") == "lora":
                look += list(loras.EXTRA_DIRS) + [str(paths.LORAS_DIR)]
            elif info.get("kind") == "checkpoint":
                look += [str(paths.MODELS_DIR)] + list(model_hub.MODEL_DIRS)
            info["duplicates"] = civitai.find_duplicates(info, list(dict.fromkeys(look)))
        except Exception as e:
            log("duplicate check failed:", e)
            info["duplicates"] = []
        return info
    if cmd == "civitai_key_get":
        return {"set": bool(library.get_setting("civitai_token"))}
    if cmd == "civitai_key_set":  # kept in this Mac's library database; only ever sent to civitai.com
        key = str(a.get("key") or "").strip()
        if key and not re.fullmatch(r"[A-Za-z0-9_\-]{16,128}", key):
            raise ValueError("That doesn't look like a Civitai API key (civitai.com → Account settings → API keys).")
        library.set_setting("civitai_token", key or None)
        if key and a.get("check"):
            # check it with Civitai straight away (a signed-in-only request), so a wrong key shows up here
            net.ensure_downloads_work()
            try:
                civitai._get_json(civitai.API + "/models?limit=1&favorites=true", key)
            except ValueError as e:
                msg = str(e)
                if "log in" in msg:
                    msg = "Saved, but Civitai didn't accept this key: it may be mistyped or deleted. Copy it again from civitai.com (Account settings → API Keys)."
                return {"set": True, "ok": False, "msg": msg}
            return {"set": True, "ok": True}
        return {"set": bool(key)}
    if cmd == "hf_token_get":
        return {"set": bool(library.get_setting("hf_token"))}
    if cmd == "hf_token_set":  # kept in this Mac's library database; only ever sent to huggingface.co
        tok = str(a.get("token") or "").strip()
        if tok and not re.fullmatch(net.HF_TOKEN_RE, tok):
            raise ValueError("That doesn't look like a Hugging Face access token (they start with hf_; "
                             "huggingface.co → Settings → Access Tokens).")
        library.set_setting("hf_token", tok or None)
        net.apply_hf_token(tok or None)
        if tok and a.get("check") and not net.strict:
            was = net.is_online()
            net.set_online(True)
            try:
                from huggingface_hub import HfApi
                HfApi().whoami(token=tok)
            except Exception as e:
                bad = "401" in str(e) or "Unauthorized" in str(e) or "Invalid" in str(e)
                return {"set": True, "ok": False, "msg": "Saved, but Hugging Face didn't accept this token: it may be "
                        "mistyped or deleted. Copy it again (huggingface.co → Settings → Access Tokens)." if bad
                        else f"Saved. (Couldn't check it with Hugging Face right now: {str(e)[:120]})"}
            finally:
                net.set_online(was)
            return {"set": True, "ok": True}
        return {"set": bool(tok)}
    if cmd in ("chain_list", "chain_save", "chain_get", "chain_delete", "chain_rename", "chain_duplicate"):  # ⭐ Chain → My chains
        import my_chains
        if cmd == "chain_rename":
            return my_chains.rename(a.get("name"), a.get("new"))
        if cmd == "chain_duplicate":
            return my_chains.duplicate(a.get("name"))
        if cmd == "chain_list":
            return {"chains": my_chains.listing()}
        if cmd == "chain_save":
            return my_chains.save(a.get("name"), a.get("chain"), a.get("source"))
        if cmd == "chain_get":
            return my_chains.get(a.get("name"))
        return my_chains.delete(a.get("name"))
    if cmd == "file_check":  # 📥 files dropped on the window: what each is, and where it would go (nothing copied)
        import file_add
        out = []
        for p in [str(x) for x in (a.get("paths") or [])][:20]:
            try:
                out.append(file_add.check(p))
            except (ValueError, OSError) as e:
                out.append({"path": p, "name": os.path.basename(p), "kind": "unknown", "store": None,
                            "label": "can't read", "note": str(e)})
        return {"files": out}
    if cmd == "model_inspect":
        if net.strict:
            raise ValueError("Strict offline mode is on (Settings → Privacy), so Hugging Face can't be checked.")
        was = net.is_online()
        net.set_online(True)
        try:
            return model_hub.inspect(a.get("source"))
        finally:
            net.set_online(was)
    if cmd == "store_info":  # 📦 Settings → Model files
        return store_info()
    if cmd == "ollama_status":  # ✨ Enhance → the models you run in Ollama on this Mac ([] when it isn't running)
        import ollama_writer
        return ollama_writer.models()
    if cmd == "train_control":  # ⏯ while a LoRA trains: 💾 Save now, or the learning speed
        import trainer
        try:
            return trainer.control(str(a.get("action") or ""), a.get("value"))
        except (trainer.TrainError, TypeError, ValueError) as e:
            raise ValueError(str(e))
    if cmd == "charsheet_plan":  # 📋 Character sheet: the H3 Character Sheet Designer's prompt and sheet shape
        import charsheet
        from engine import total_ram_gb
        try:
            return charsheet.plan(str(a.get("sheet") or "five"), str(a.get("style") or "none"),
                                  "full" if a.get("size") == "full" else "auto", total_ram_gb(), str(a.get("extra") or ""))
        except charsheet.SheetError as e:
            raise ValueError(str(e))
    if cmd == "reader_status":  # Settings → Pictures are read by: Qwen3.5 4B or 🧠 Inkling 2 Mini (16 GB+ Macs)
        import vlm
        return vlm.status()
    if cmd == "reader_set":
        import vlm
        try:
            return vlm.set_choice(str(a.get("reader") or "qwen"))
        except vlm.VlmError as e:
            raise ValueError(str(e))
    if cmd == "svg_status":  # ✒️ Vectorize → 🧠 AI redraw (Unlimited-SVG): set up or not
        import svgmake
        return svgmake.status()
    if cmd == "svg_remove":
        import svgmake
        svgmake.remove()
        return svgmake.status()
    if cmd == "zeng_status":  # ✨ Enhance → Z-Engineer V4 / V6 and the bigger writers: set up or not
        import zengineer
        return zengineer.status()
    if cmd == "zeng_remove":
        import zengineer
        zengineer.remove(str(a.get("id")))
        return zengineer.status()
    if cmd == "zeng_style_set":  # ✍️ use my style: on / off (the add-on stays)
        import zengineer
        zengineer.style_set(str(a.get("id")), bool(a.get("on")))
        return zengineer.status()
    if cmd == "zeng_style_remove":
        import zengineer
        zengineer.style_remove(str(a.get("id")))
        return zengineer.status()
    if cmd == "poselib_list":  # 🧍 Pose library (Shisei, CC0, and your own): the poses, angles and what each has
        import poselib
        return poselib.listing()
    if cmd == "poselib_add":  # ＋ your own pose pictures
        import poselib
        return {"added": poselib.add_mine([str(x) for x in (a.get("paths") or [])])}
    if cmd == "poselib_remove":
        import poselib
        poselib.remove_mine(a.get("id"))
        return None
    if cmd == "poselib_unhide":  # ↺ Show hidden: the library's poses you hid come back
        import poselib
        for pid in list(poselib.hidden()):
            poselib.set_hidden(pid, False)
        return None
    if cmd == "poser3d_save":  # 🎭 the 3D pose stage's passes (data URLs) saved as pictures, the poses' points beside them
        import poser3d_save
        return poser3d_save.save(a, paths.HOME / "poses" / "stage")
    if cmd in ("poselib_thumbs", "poselib_get"):
        ids = [str(x) for x in (a.get("ids") or [a.get("id")])]
        if net.strict and not all(i.startswith("mine:") for i in ids):  # your own poses are on this Mac already
            raise ValueError("Strict offline mode is on (Settings → Privacy): the pose pictures download from GitHub.")
        import poselib
        if cmd == "poselib_thumbs":
            return poselib.thumbs([str(x) for x in (a.get("ids") or [])], str(a.get("view") or "front"))
        return poselib.get(str(a.get("id")), str(a.get("view") or "front"), str(a.get("kind") or "pose"))
    if cmd == "train_stopped":  # ▶ Continue training: the last stopped training, if its progress is still there
        import trainer
        return trainer.stopped_info()
    if cmd == "train_stopped_forget":
        import trainer
        trainer.forget_stop()
        return None
    if cmd == "privacy_get":
        return {"strict": net.strict}
    if cmd == "privacy_set":
        net.strict = bool(a.get("strict"))
        library.set_setting("strict_offline", net.strict)
        if net.strict:
            net.set_online(False)
        return {"strict": net.strict}
    if cmd == "model_add":
        m = a.get("model") or {}
        keep = {k: m.get(k) for k in ("id", "repo", "file", "family", "class_name", "variant", "download_gb", "label")}
        if m.get("engine") == "mlx":  # ⚡ fast-engine conversion: only a name it recognises (checked again here)
            guess = model_hub.fast_alias(str(keep["repo"] or ""))
            if not guess:
                raise ValueError("Check the model first.")
            keep.update(engine="mlx", mlx_base=guess[0], family=guess[1], id="fast:" + keep["repo"],
                        mlx_revision=m.get("mlx_revision") if isinstance(m.get("mlx_revision"), str) else None)
        if not keep["id"] or not keep["repo"] or keep["family"] not in model_hub.DEFAULTS:
            raise ValueError("Check the model first.")
        model_hub.USER_MODELS[:] = [x for x in model_hub.USER_MODELS if x.get("id") != keep["id"]] + [keep]
        library.set_setting("user_models", model_hub.USER_MODELS)
        return model_hub.USER_MODELS
    if cmd == "model_remove":
        model_hub.USER_MODELS[:] = [x for x in model_hub.USER_MODELS if x.get("id") != a.get("id")]
        library.set_setting("user_models", model_hub.USER_MODELS)
        return model_hub.USER_MODELS
    if cmd == "model_local_inspect":
        out, errors, lora_folders = [], [], []
        known = {os.path.realpath(d) for d in [str(paths.LORAS_DIR)] + list(loras.EXTRA_DIRS)}
        for pth in a.get("paths") or []:
            # a folder that also holds LoRAs (.safetensors under 1.5 GB, or DiffusionBee .tdict files) is
            # suggested as a LoRA folder, so its LoRAs show up too. For a picked file: the folder it's in.
            folder = pth if isinstance(pth, str) and os.path.isdir(pth) else (
                os.path.dirname(pth) if isinstance(pth, str) and os.path.isfile(pth) else None)
            if folder and os.path.realpath(folder) not in known and \
                    all(f["path"] != folder for f in lora_folders):
                n_lora = len(loras.scan(folder, only_loras=True)) + sum(
                    1 for i in diffusionbee.tdict_reader.scan([folder], recursive=True) if i.get("kind") == "lora")
                if n_lora:
                    lora_folders.append({"path": folder, "loras": n_lora})
            try:
                found, notes = model_hub.inspect_any(pth)  # a plain folder is searched for models inside it
                out += found
                errors += notes
            except Exception as e:
                errors.append(f"{os.path.basename(str(pth))}: {e}")
        if lora_folders:  # their LoRAs are taken care of: drop the "add it under LoRA folders" hints
            errors = [e for e in errors if "LoRA" not in e and "DiffusionBee" not in e]
        return {"found": out, "errors": errors, "lora_folders": lora_folders}
    if cmd == "model_local_add":
        keep_keys = ("id", "path", "kind", "family", "class_name", "label", "download_gb", "bits", "klein", "qwen21_own")
        for m in a.get("models") or []:
            entry = {k: m.get(k) for k in keep_keys}
            if not entry["id"] or not entry["path"] or entry["family"] not in model_hub.DEFAULTS:
                continue
            model_hub.LOCAL_MODELS[:] = [x for x in model_hub.LOCAL_MODELS if x.get("id") != entry["id"]] + [entry]
        library.set_setting("local_models", model_hub.LOCAL_MODELS)
        return model_hub.LOCAL_MODELS
    if cmd == "model_relocate":  # right-click a model whose file went missing → Reconnect: point it at the file again
        new = str(a.get("path") or "")
        if not os.path.isabs(new) or not os.path.exists(new):
            raise ValueError("That file wasn't found.")
        old_id = str(a.get("id") or "")
        try:
            entry = model_hub.inspect_local(new)
        except Exception as e:
            raise ValueError(f"That doesn't look like a model file this app can use ({e}).")
        old = next((x for x in model_hub.LOCAL_MODELS if x.get("id") == old_id), None)
        if old:  # keep what you set for it (its type and name)
            entry["family"] = old.get("family") or entry.get("family")
            if old.get("label") and old.get("label") != os.path.basename(str(old.get("path") or "")):
                entry["label"] = old["label"]
            for k in ("bits",):
                if old.get(k):
                    entry[k] = old[k]
        keep_keys = ("id", "path", "kind", "family", "class_name", "label", "download_gb", "bits", "klein", "qwen21_own")
        entry = {k: entry.get(k) for k in keep_keys}
        model_hub.LOCAL_MODELS[:] = [x for x in model_hub.LOCAL_MODELS if x.get("id") not in (old_id, entry["id"])] + [entry]
        library.set_setting("local_models", model_hub.LOCAL_MODELS)
        model_hub.invalidate()
        return {"id": entry["id"], "old": old_id, "label": entry.get("label")}
    if cmd == "kept_list":  # ⚡ Settings → Models kept on this Mac: downloaded models, most used first
        return kept_list()
    if cmd in ("depth_saved_list", "depth_save", "depth_saved_delete"):  # 📌 Saved depth maps (Chain)
        import depth_library
        if cmd == "depth_save":
            return depth_library.save(a.get("path"), a.get("name"), a.get("data"))
        if cmd == "depth_saved_delete":
            return {"deleted": depth_library.delete(a.get("name"))}
        return {"maps": depth_library.listing(), "folder": depth_library.folder_path()}
    if cmd == "make_shape":  # ⬛ any picture -> a solid shape to start from (its see-through outline, or its dark parts)
        import numpy as np
        import pictures
        from PIL import Image, ImageOps
        src = Path(str(a.get("path") or ""))
        if not src.is_file():
            raise FileNotFoundError("That picture isn't there any more (moved or deleted).")
        with Image.open(pictures.prepare(str(src))) as im:
            im = ImageOps.exif_transpose(im).convert("RGBA")
        alpha = np.asarray(im.getchannel("A"), np.float32) / 255
        soft = None  # (how much of the shape each pixel is, 0-1, when the threshold has a white point too)
        if (alpha < 0.05).mean() > 0.05:  # a cut-out / PNG with transparency: its outline is the shape
            shape = alpha > 0.5
            how = "its outline"
        else:  # a drawing, a logo or a photo: the parts darker than the threshold are the shape (or the lighter ones)
            lum = np.asarray(im.convert("L"), np.float32)
            thr = max(1.0, min(254.0, float(a.get("threshold") or 128)))  # the threshold slider (0-255)
            shape = lum < thr
            if a.get("invert"):
                shape = ~shape
            # 🎯 picked colours (a colour-range selection): each ＋ colour adds the parts close to it (how close:
            # fuzz, 1-200), each − colour takes them out; a soft grey edge where a colour only nearly matches
            samples = [c for c in (a.get("samples") or []) if isinstance(c, dict) and len(c.get("rgb") or []) == 3][:24]
            if samples:
                rgb = np.asarray(im.convert("RGB"), np.float32)
                fz = max(1.0, min(200.0, float(a.get("fuzz") or 40)))
                def near(cs):
                    best = np.zeros(lum.shape, np.float32)
                    for c in cs:
                        dist = np.sqrt(((rgb - np.asarray(c["rgb"], np.float32)) ** 2).sum(-1))
                        best = np.maximum(best, np.clip((fz - dist) / (fz * 0.5), 0, 1))
                    return best
                soft = np.maximum(shape.astype(np.float32), near([c for c in samples if c.get("add")])) * \
                    (1 - near([c for c in samples if not c.get("add")]))
                shape = soft > 0.5
            how = "its light parts" if a.get("invert") else "its dark parts"
        if a.get("solid") and shape.any():  # ⬛ one solid silhouette: the holes inside the outline filled in
            import cv2
            filled = np.pad(shape.astype(np.uint8), 1)
            cv2.floodFill(filled, None, (0, 0), 2)               # everything reachable from the edge is background
            shape = (filled[1:-1, 1:-1] != 2)
            if soft is not None:
                soft = np.where(shape, np.maximum(soft, shape & (soft <= 0.5)), soft)  # (the holes filled in solid)
            how += ", filled in solid"
        if not shape.any() or shape.all():
            raise ValueError("No shape found in that picture: try ‘Light parts are the shape’, or a picture with a see-through background.")
        if soft is not None:  # (the soft edge's greys count for the shape's box too)
            ys, xs = np.nonzero(soft > 0.02)
            mask = Image.fromarray((soft[ys.min():ys.max() + 1, xs.min():xs.max() + 1] * 255).astype(np.uint8))
        else:
            ys, xs = np.nonzero(shape)
            mask = Image.fromarray((shape[ys.min():ys.max() + 1, xs.min():xs.max() + 1] * 255).astype(np.uint8))
        if not a.get("width"):  # the picture's own shape, up to 1536 px
            k0 = min(1.0, 1536 / max(im.size))
            a = {**a, "width": int(im.width * k0), "height": int(im.height * k0)}
        W, H = max(256, int(a.get("width") or 1024)), max(256, int(a.get("height") or 1024))
        k = min(W * 0.86 / mask.width, H * 0.86 / mask.height)
        mask = mask.resize((max(1, round(mask.width * k)), max(1, round(mask.height * k))), Image.LANCZOS)
        dark = a.get("dark", True) is not False
        out = Image.new("RGB", (W, H), (30, 30, 30) if dark else (255, 255, 255))
        fill = Image.new("RGB", mask.size, (200, 200, 200) if dark else (0, 0, 0))
        out.paste(fill, ((W - mask.width) // 2, (H - mask.height) // 2), mask)
        tmp = Path(paths.HOME) / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        dest = tmp / f"shape_{os.getpid()}_{int(_t.time() * 1000)}.png"
        if a.get("negative"):  # 🔤 Fill a shape → ◐ Invert: the shape white on black (the material goes around it)
            out = ImageOps.invert(out)
        out.save(dest)
        return {"path": str(dest), "width": W, "height": H, "how": how}
    if cmd == "file_exists":  # ↺ Use these settings: is the picture an edit started from still there
        return Path(str(a.get("path") or "")).is_file()
    if cmd == "pattern_prompt":  # 🔁 Seamless pattern: the wording for step 1 and for the seam pass
        import pattern
        return {"prompt": pattern.first_prompt(str(a.get("source") or "words"), str(a.get("use") or "fabric"), str(a.get("what") or "")),
                "seam": pattern.SEAM_PROMPT}
    if cmd == "pattern_prep":  # 🔁 the picture shifted by half (its edges meet in the middle) + the cross to repaint
        import pattern
        src = Path(str(a.get("path") or ""))
        if not src.is_file():
            raise FileNotFoundError("The picture isn't there any more (moved or deleted).")
        return pattern.prepare(src, Path(paths.HOME) / "tmp", f"{os.getpid()}_{int(_t.time() * 1000)}")
    if cmd == "style_previews":  # 🎨 Styles grid: the corgi preview made for each style on this Mac, {style id: path}
        import style_previews
        return style_previews.listing()
    if cmd == "style_preview_save":  # 🐶 one finished preview -> a small square WebP for its card
        import style_previews
        return {"path": style_previews.save(a["src"], a["id"])}
    if cmd == "save_drawing":  # 🔤 a picture drawn in the app (the word shape) -> a PNG file to start from
        import base64
        import io
        from PIL import Image
        raw = base64.b64decode(str(a.get("data") or "").split(",", 1)[-1])
        if len(raw) > 40_000_000:
            raise ValueError("That picture is too big.")
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        tmp = Path(paths.HOME) / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        out = tmp / f"{str(a.get('name') or 'drawing')[:20]}_{os.getpid()}_{int(_t.time() * 1000)}.png"
        im.save(out)
        return {"path": str(out), "width": im.width, "height": im.height}
    if cmd == "drawthings_scan":  # 🎨 From Draw Things: what's in its models folder and how to have each here
        import drawthings_import
        from engine import all_models
        extra = [a["folder"]] if isinstance(a.get("folder"), str) and a["folder"] else []
        return drawthings_import.scan(extra, {k: v.get("label") for k, v in all_models().items()})
    if cmd == "moodboard_make":  # 🧩 Moodboard: several pictures on one board (preview: a small one as data; else into the Library)
        import moodboard
        import pictures
        from PIL import Image, ImageOps
        files = [str(p) for p in (a.get("paths") or []) if isinstance(p, str) and p and os.path.exists(p)][:moodboard.MAX_PICTURES]
        if len(files) < 2:
            raise ValueError("Pick at least two pictures for the moodboard.")
        o = a.get("options") if isinstance(a.get("options"), dict) else {}
        preview = bool(a.get("preview"))
        ims = []
        for f in files:
            with Image.open(pictures.prepare(f)) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((700, 700) if preview else (2400, 2400))
                ims.append(im.copy())
        try:
            board = moodboard.compose(ims, {**o, "size": 900 if preview else int(o.get("size") or 2048)})
        except moodboard.MoodboardError as e:
            raise ValueError(str(e))
        if preview:
            import base64
            import io
            buf = io.BytesIO()
            board.save(buf, "JPEG", quality=85)
            return {"data": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(), "width": board.width, "height": board.height}
        import uuid
        import edits
        tmp_dir = os.path.realpath(str(paths.HOME / "adjust"))
        os.makedirs(tmp_dir, exist_ok=True)
        f = os.path.join(tmp_dir, f"moodboard_{uuid.uuid4().hex[:8]}.png")
        board.save(f)
        info_ = {"source_id": None, "source_path": files[0], "editor": "Moodboard",
                 "settings": {"prompt": str(o.get("title") or "Moodboard"), "width": board.width, "height": board.height}}
        try:
            return edits.import_into_library(library, paths.IMAGES_DIR, thumbs, f, info_, emit,
                                             extra={"moodboard": {"pictures": files, **{k: o.get(k) for k in ("layout", "ratio", "title", "palette", "bg")}}},
                                             suffix="moodboard")
        finally:
            try:
                os.remove(f)
            except OSError:
                pass
    if cmd in ("mockup_preview", "mockup_save"):  # 🛹 Mockup: a design printed on a blank product (no AI: exact)
        import mockup
        prod, des = str(a.get("product") or ""), str(a.get("design") or "")
        o = a.get("place") if isinstance(a.get("place"), dict) else {}
        if not prod or not (des or mockup._hex(o.get("color")) is not None):  # (🎨 a colour layer needs no design)
            raise ValueError("Add the blank product (1 · Picture) and your design first.")
        area = None
        if a.get("area"):  # 🖌 a painted print area (or a 🎯 Select's mask in Chain): that is the outline
            import detailer
            try:
                ph, pw = mockup._load(prod).shape[:2]
                area = detailer.decode_mask(a["area"], (pw, ph))
            except mockup.MockupError:
                raise
            except Exception:
                raise ValueError("Couldn't read the painted print area.")
        try:
            if cmd == "mockup_preview":
                import base64
                import io
                from PIL import Image
                res, info = mockup.preview(prod, des, o, int(a.get("side") or mockup.MAX_PREVIEW), area)
                buf = io.BytesIO()
                Image.fromarray(res).save(buf, "PNG", compress_level=1)
                return {"data": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), **info,
                        "width": res.shape[1], "height": res.shape[0]}
            import uuid
            import edits
            from PIL import Image
            res, info = mockup.full(prod, des, o, area)
        except mockup.MockupError as e:
            raise ValueError(str(e))
        tmp_dir = os.path.realpath(str(paths.HOME / "adjust"))
        os.makedirs(tmp_dir, exist_ok=True)
        f = os.path.join(tmp_dir, f"mockup_{uuid.uuid4().hex[:8]}.png")
        im = Image.fromarray(res)
        (im if im.getextrema()[3][0] < 255 else im.convert("RGB")).save(f)
        info_ = {"source_id": a.get("image_id"), "source_path": prod, "editor": "Mockup", "settings": {}}
        try:
            return edits.import_into_library(library, paths.IMAGES_DIR, thumbs, f, info_, emit,
                                             extra={"mockup": {"design": des, **o, "turn": info["turn"], "painted": area is not None}},
                                             suffix="mockup")
        finally:
            try:
                os.remove(f)
            except OSError:
                pass
    if cmd == "adjust_mask":  # 🎯 Adjust's one-click masks: ☁ the sky (no model); 👤 subject / background use cutout
        import smart_mask
        import pictures
        from PIL import Image, ImageOps
        import numpy as np
        p = str(a.get("path") or "")
        if not p or not os.path.exists(p):
            raise ValueError("The picture isn't there any more.")
        with Image.open(pictures.prepare(p)) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            rgb.thumbnail((1600, 1600))
            arr = np.asarray(rgb)
        m = smart_mask.sky(arr)
        w, h = int(a.get("width") or arr.shape[1]), int(a.get("height") or arr.shape[0])
        if m is None:
            return {"found": False}
        return {"found": True, "mask": smart_mask.to_png_data_url(m, (max(1, w), max(1, h))), "share": round(float(m.mean()), 3)}
    if cmd in ("mockup3d_save", "mockup3d_clip"):  # 🧥 3D Mockup: what the 3D viewer rendered, into the Library
        import mockup3d
        import edits
        try:
            if cmd == "mockup3d_save":
                f, size = mockup3d.save_picture(a.get("data"), os.path.realpath(str(paths.HOME / "adjust")))
                info_ = {"source_id": a.get("image_id"), "source_path": str(a.get("design") or f), "editor": "3D Mockup", "settings": {}}
                try:
                    return edits.import_into_library(library, paths.IMAGES_DIR, thumbs, f, info_, emit,
                                                     extra={"mockup3d": a.get("look") if isinstance(a.get("look"), dict) else {}},
                                                     suffix="mockup3d")
                finally:
                    try:
                        os.remove(f)
                    except OSError:
                        pass
            step = str(a.get("step") or "")
            if step == "start":
                from datetime import datetime as _dt
                day = paths.IMAGES_DIR / _dt.now().strftime("%Y-%m-%d")
                return {"clip": mockup3d.start(day, a.get("fps") or 24, a.get("width") or 1080, a.get("height") or 1080)}
            if step == "frame":
                return {"frames": mockup3d.add(a.get("clip"), a.get("data"))}
            if step == "cancel":
                mockup3d.cancel(a.get("clip"))
                return {"ok": True}
            if step == "end":
                r = mockup3d.finish(a.get("clip"))
                look = a.get("look") if isinstance(a.get("look"), dict) else {}
                meta = {"prompt": f"3D mockup ({look.get('motion') or 'turn'})", "model": "3d_mockup", "negative_prompt": "", "seed": 0,
                        "width": r["width"], "height": r["height"], "video": r["video"], "fps": r["fps"], "frames": r["frames"],
                        "clip_seconds": round(r["frames"] / r["fps"], 1), "mockup3d": look}
                rec = library.add_image(r["poster"], meta, kind="video")  # (not `settings`: that's the app's settings)
                emit({"type": "image", "record": rec})
                return rec
            raise ValueError("Unknown clip step.")
        except mockup3d.Mockup3DError as e:
            raise ValueError(str(e))
    if cmd == "canvas_prep":  # 🧱 Canvas: what's under the frame (a PNG with see-through empty parts) -> inpaint inputs
        import base64
        import io
        import canvas_fill
        import numpy as np
        from PIL import Image
        raw = base64.b64decode(str(a.get("data") or "").split(",", 1)[-1])
        if len(raw) > 60_000_000:
            raise ValueError("That frame is too big.")
        frame = Image.open(io.BytesIO(raw))
        frame.load()
        start, mask, paste, empty = canvas_fill.prep(frame)
        part = canvas_fill.inner(frame)  # (for the models that expand a picture outwards)
        tmp = Path(paths.HOME) / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        stem = tmp / f"canvas_{os.getpid()}_{int(_t.time() * 1000)}"
        start.save(f"{stem}.png")
        mask.save(f"{stem}_mask.png")
        rgba = Image.new("RGBA", paste.size, (255, 255, 255, 0))
        rgba.putalpha(paste)
        rgba.save(f"{stem}_paste.png")
        out = {"path": f"{stem}.png", "mask": f"{stem}_mask.png", "paste": f"{stem}_paste.png", "empty": round(empty, 4)}
        if part:
            start.crop(part[0]).save(f"{stem}_inner.png")
            x0, y0, x1, y1 = part[0]
            hole = 1.0 - float((np.asarray(frame.convert("RGBA").split()[-1])[y0:y1, x0:x1] >= 128).mean())
            out.update(inner=f"{stem}_inner.png", pads=part[1], ragged=hole > 0.01)  # (an empty corner inside it)
        return out
    if cmd == "sheet_crop":  # 🧩 one figure's part of a character sheet, to touch it up in ✂ Cut out
        from PIL import Image, ImageOps
        src = Path(str(a.get("path") or ""))
        if not src.is_file():
            raise FileNotFoundError("The sheet isn't there any more (moved or deleted).")
        x0, y0, x1, y1 = (int(v) for v in a.get("box") or (0, 0, 0, 0))
        import pictures
        with Image.open(pictures.prepare(str(src))) as im:
            piece = ImageOps.exif_transpose(im).convert("RGB").crop((x0, y0, x1, y1))
        tmp = Path(paths.HOME) / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        out = tmp / f"sheet_figure_{os.getpid()}_{int(_t.time() * 1000)}.png"
        piece.save(out)
        return {"path": str(out), "width": piece.width, "height": piece.height}
    if cmd == "auto_keep_set":
        library.set_setting("auto_keep_copies", bool(a.get("on")))
        return {"on": bool(a.get("on"))}
    if cmd == "model_keep_check":  # before 💾 Keep a copy on this Mac: is there room? (nothing is written)
        return local_copy.check(a.get("path"))
    if cmd == "model_local_remove":
        model_hub.LOCAL_MODELS[:] = [x for x in model_hub.LOCAL_MODELS if x.get("id") != a.get("id")]
        library.set_setting("local_models", model_hub.LOCAL_MODELS)
        return model_hub.LOCAL_MODELS
    if cmd == "folder_forget":  # Settings → Moved a folder? → Forget: the app stops using it (files untouched)
        root = str(a.get("path") or "").rstrip("/")
        if not root or not os.path.isabs(root):
            raise ValueError("Pick a folder.")
        under = lambda d: bool(d) and (d.rstrip("/") == root or d.startswith(root + "/"))
        for lst, key in {id(v[0]): v for v in _LIB_TARGETS.values()}.values():
            lst[:] = [d for d in lst if not under(d)]
            library.set_setting(key, list(lst))
        model_hub.LOCAL_MODELS[:] = [m for m in model_hub.LOCAL_MODELS if not under(os.path.dirname(m.get("path") or ""))]
        library.set_setting("local_models", model_hub.LOCAL_MODELS)
        if under(library.get_setting("main_folder", "") or ""):
            library.set_setting("main_folder", "")
        _lib_refresh_caches()
        return {"folders": folder_roots()}
    if cmd == "folders_get":
        return folder_roots()
    if cmd == "folder_relink":
        if jobs.busy():
            raise ValueError("Wait for the queue to finish first.")
        res = relink_folder(a.get("old"), a.get("new"))
        res["folders"] = folder_roots()
        return res
    if cmd == "model_dirs_get":
        return {"dirs": model_hub.MODEL_DIRS, "local": model_hub.LOCAL_MODELS,
                "access": {d: paths.folder_access(d) for d in model_hub.MODEL_DIRS}}
    if cmd == "model_dirs_set":
        dirs = []
        for d in a.get("dirs") or []:
            if isinstance(d, str) and os.path.isabs(d) and d not in dirs:
                dirs.append(d)
        model_hub.MODEL_DIRS[:] = dirs
        model_hub.invalidate()
        library.set_setting("model_dirs", dirs)
        return {"dirs": dirs, "local": model_hub.LOCAL_MODELS, "access": {d: paths.folder_access(d) for d in dirs}}
    if cmd == "ckpt_list":  # Tools → Convert → old .ckpt checkpoints in your folders
        import ckpt_convert
        dirs = [str(paths.MODELS_DIR)] + list(model_hub.MODEL_DIRS) + [os.path.dirname(m.get("path") or m.get("file") or "")
                                                                      for m in (model_hub.USER_MODELS or []) if isinstance(m, dict)]
        return {"items": ckpt_convert.find_ckpts([d for d in dict.fromkeys(dirs) if d]), "out_dir": str(paths.MODELS_DIR)}
    if cmd == "read_settings":  # Create → 📥 load settings from a picture or a .json (read only)
        import settings_import
        path = a.get("path") or ""
        if not os.path.isabs(path) or not os.path.isfile(path):
            raise ValueError("That file wasn't found.")
        try:
            return settings_import.read(path)
        except ValueError:
            raise
        except Exception as e:
            raise ValueError(f"Couldn't read settings from that file ({type(e).__name__}).")
    if cmd == "main_folder_get":
        return main_folder_state()
    if cmd == "main_folder_set":
        return main_folder_set(a.get("path") or "")
    if cmd == "protect_merge":
        return engine().protect_merge(a)
    if cmd in ("libraries_detect", "libraries_refresh"):
        return libraries_state(rescan=True)
    if cmd == "libraries_get":
        return libraries_state(rescan=False)
    if cmd == "libraries_use":
        return libraries_use(a.get("root"), bool(a.get("use", True)), a.get("info"))
    if cmd == "libraries_add":
        info = libraries.inspect_any(a.get("path"))
        return libraries_use(info["root"], True, info)
    if cmd == "libraries_dismiss":
        library.set_setting("libraries_asked", True)
        return libraries_state(rescan=False)
    if cmd == "model_list_added":
        return model_hub.USER_MODELS
    if cmd == "diffusionbee_info":
        return diffusionbee.summary()
    if cmd == "diffusionbee_set":
        diffusionbee.enabled = bool(a.get("enabled"))
        library.set_setting("import_diffusionbee", diffusionbee.enabled)
        return diffusionbee.summary()
    if cmd == "library_query":
        rows = library.query(text=a.get("text"), loras=a.get("loras"), starred_only=a.get("starred_only", False),
                             model=a.get("model"), kind=a.get("kind"), limit=a.get("limit", 200),
                             offset=a.get("offset", 0), seed=a.get("seed"), hide_nsfw=bool(a.get("hide_nsfw")),
                             hide_people=bool(a.get("hide_people")), color=a.get("color") or None)
        thumbs.ensure(rows)
        return rows
    if cmd == "thumbs_for_paths":  # 🔗 Chain's step pictures: the Library's 384-px thumbnails instead of full-size files
        ids = library.ids_for_paths(a.get("paths") or [])
        rows = [{"id": i, "path": p} for p, i in ids.items()]
        thumbs.ensure(rows)
        return {r["path"]: r["thumb"] for r in rows if r.get("thumb")}
    if cmd == "library_color":  # 🏷 colour-tag one or several pictures
        return library.set_color(a.get("ids") or [a.get("id")], a.get("color") or "")
    if cmd == "library_star":
        return library.set_starred(int(a["id"]), bool(a["starred"]))
    if cmd == "library_loras":
        return library.used_loras()
    if cmd == "library_delete":
        res = library.delete_images(a.get("ids") or [], include_versions=bool(a.get("include_versions")),
                                    delete_files=a.get("delete_files", True), dry_run=bool(a.get("dry_run")))
        if not a.get("dry_run"):
            thumbs.remove(res["ids"])
        return res
    if cmd == "prompt_flags":  # 📒 saved prompts: which ones ask for adult content (hidden while Hide NSFW is on)
        return {"flags": [bool(content.prompt_flag(t)) for t in (a.get("texts") or [])[:1000]]}
    if cmd == "ip_status":  # Create → Image prompt: which adapter files are on this Mac already (no network)
        from huggingface_hub import hf_hub_download

        def have(f):
            try:
                hf_hub_download("h94/IP-Adapter", f, local_files_only=True)
                return True
            except Exception:
                return False
        kinds = {"style": ("ip-adapter_sd15.safetensors", "ip-adapter_sdxl_vit-h.safetensors"),
                 "plus": ("ip-adapter-plus_sd15.safetensors", "ip-adapter-plus_sdxl_vit-h.safetensors"),
                 "face": ("ip-adapter-plus-face_sd15.safetensors", "ip-adapter-plus-face_sdxl_vit-h.safetensors")}
        return {"encoder": have("models/image_encoder/model.safetensors"),
                "kinds": {k: {"sd15": have("models/" + a15), "sdxl": have("sdxl_models/" + axl)}
                          for k, (a15, axl) in kinds.items()}}
    if cmd == "unload_model":  # Create → reset all: give back the memory of the loaded model and its LoRAs
        if jobs.busy() or _engine is None:
            return {"unloaded": False}
        _engine.unload()
        _engine.release_memory()
        return {"unloaded": True}
    if cmd == "free_original":
        if jobs.busy():
            raise ValueError("Wait for the queue to finish first.")
        return engine().free_original(a.get("model"))
    if cmd == "images_dir_get":
        return {"path": str(paths.IMAGES_DIR), "default": str(paths.HOME / "images"),
                "access": paths.folder_access(str(paths.IMAGES_DIR))}
    if cmd == "krea2_mixed_dir":  # 🪶 where Krea 2's original files and its small copy are kept ({path} to change it)
        import shutil as _sh
        import krea2_mixed
        new = a.get("path")
        if new:
            p = Path(new).expanduser()
            if not p.is_absolute() or not p.parent.exists():
                raise ValueError("Pick a folder on a connected drive.")
            library.set_setting("krea2_mixed_dir", str(p))
        base, copy, missing = krea2_mixed.dirs(library.get_setting("krea2_mixed_dir"), paths.hub_cache())
        free = None
        try:
            free = None if missing else round(_sh.disk_usage(base if base.exists() else base.parent).free / 2**30, 1)
        except OSError:
            pass
        return {"path": str(base), "copy": str(copy), "missing": missing, "free_gb": free,
                "set": bool(library.get_setting("krea2_mixed_dir"))}
    if cmd == "downloads_dir_get":
        import shutil as _sh
        cur = paths.hub_cache()
        free = None
        try:
            free = round(_sh.disk_usage(cur if cur.exists() else cur.parent).free / 1e9, 1)
        except OSError:
            pass
        return {"path": str(cur), "default": str(paths.DEFAULT_HUB_CACHE), "custom": paths.configured_hub_cache() is not None,
                "missing": paths.HUB_CACHE_MISSING, "free_gb": free}
    if cmd == "downloads_dir_size":
        return {"gb": round(_folder_bytes(Path(a.get("path") or paths.hub_cache())) / 1e9, 1)}
    if cmd == "downloads_dir_set":
        new = a.get("path")
        if new:
            p = Path(new).expanduser()
            if not p.is_absolute():
                raise ValueError("Pick a folder.")
            p.mkdir(parents=True, exist_ok=True)
            probe = p / ".protoart_write_test"
            try:
                probe.write_text("ok")
                probe.unlink()
            except OSError:
                raise ValueError(f"Can't write to {p}: pick a folder you can save files in.")
            paths.save_hub_cache(p)
        else:
            paths.save_hub_cache(None)
        return {"path": str(p) if new else str(paths.DEFAULT_HUB_CACHE), "restart": True}
    if cmd == "images_dir_set":
        return set_images_dir(a.get("path"), bool(a.get("move_existing")))
    if cmd in ("edit_presets_list", "edit_presets_save", "edit_presets_delete"):  # 💾 Edit with words presets
        import edit_presets
        if cmd == "edit_presets_save":
            return edit_presets.save(a.get("name"), a.get("settings"))
        if cmd == "edit_presets_delete":
            return edit_presets.delete(a.get("name"))
        return edit_presets.listing()
    if cmd == "presets_list":
        return library.list_presets()
    if cmd == "presets_save":
        return library.save_preset(a.get("name"), a.get("settings") or {})
    if cmd == "presets_delete":
        return library.delete_preset(a.get("name"))
    raise KeyError(cmd)


# ---- model libraries other apps keep (Stability Matrix, ComfyUI, A1111 / Forge, InvokeAI, Fooocus) ----
# Read in place: using one only adds its folders to the lists this app looks in. Nothing in them is changed.
_LIB_TARGETS = {  # kind -> (list in memory, saved setting)
    "checkpoints": (model_hub.MODEL_DIRS, "model_dirs"),
    "diffusion": (model_hub.MODEL_DIRS, "model_dirs"),
    "loras": (loras.EXTRA_DIRS, "lora_dirs"),
    "embeddings": (embeddings.EXTRA_DIRS, "embedding_dirs"),
    "vaes": (_vaes.EXTRA_DIRS, "vae_dirs"),
    "controlnets": (_cn.EXTRA_DIRS, "controlnet_dirs"),
}
_lib_found = {"at": 0, "list": []}

# ---- Main folder: one folder of yours that holds everything, in plain sub-folders ----
# Models/, LoRAs/, Embeddings/, VAE/ and ControlNet/ (existing folders with the usual other names are reused, e.g.
# "Stable-diffusion" or "Lora"). Missing sub-folders are created empty; nothing already there is moved or changed.
MAIN_SUBS = {  # kind -> (folder name to create, other names that count)
    "checkpoints": ("Models", ("models", "checkpoints", "stable-diffusion", "stablediffusion", "stable_diffusion")),
    "loras": ("LoRAs", ("loras", "lora")),
    "embeddings": ("Embeddings", ("embeddings", "embedding", "textual_inversion", "textualinversion")),
    "vaes": ("VAE", ("vae", "vaes")),
    "controlnets": ("ControlNet", ("controlnet", "controlnets")),
}


def _main_sub(root, kind, create):
    name, others = MAIN_SUBS[kind]
    try:
        for e in os.listdir(root):
            if e.lower().replace(" ", "") in others and os.path.isdir(os.path.join(root, e)):
                return os.path.join(root, e)
    except OSError:
        pass
    p = os.path.join(root, name)
    if create:
        os.makedirs(p, exist_ok=True)
    return p


def main_folder_state():
    root = library.get_setting("main_folder", "") or ""
    out = {"path": root, "access": paths.folder_access(root) if root else "", "subs": {}}
    if root and out["access"] == "ok":
        out["subs"] = {k: _main_sub(root, k, False) for k in MAIN_SUBS}
    return out


def main_folder_set(path):
    old = library.get_setting("main_folder", "") or ""
    if old:  # stop using the old main folder's sub-folders (the files stay where they are)
        for kind in MAIN_SUBS:
            lst, key = _LIB_TARGETS[kind]
            pre = old.rstrip("/") + "/"
            lst[:] = [d for d in lst if not (d + "/").startswith(pre)]
            library.set_setting(key, list(lst))
    if path:
        if not os.path.isabs(path):
            raise ValueError("Pick a folder.")
        acc = paths.folder_access(path)
        if acc != "ok":
            raise ValueError("That folder can't be read" + (" yet: click Allow when macOS asks about a removable volume, then try again."
                                                            if acc == "denied" else " (is the drive connected?)."))
        for kind in MAIN_SUBS:
            sub = _main_sub(path, kind, True)
            lst, key = _LIB_TARGETS[kind]
            if sub not in lst:
                lst.append(sub)
            library.set_setting(key, list(lst))
    library.set_setting("main_folder", path or "")
    _lib_refresh_caches()
    return main_folder_state()


def _lib_refresh_caches():
    model_hub.invalidate()
    for mod in (loras, embeddings):
        for fn in ("invalidate", "clear_cache"):
            if callable(getattr(mod, fn, None)):
                try:
                    getattr(mod, fn)()
                except Exception:
                    pass


def libraries_state(rescan=False):
    used = [u for u in (library.get_setting("libraries", []) or []) if isinstance(u, dict) and u.get("root")]
    if rescan or not _lib_found["at"]:
        try:
            _lib_found["list"] = libraries.detect()
        except Exception:
            _lib_found["list"] = []
        _lib_found["at"] = _t.time()
        # Refresh also re-reads every folder you watch, in case new files were missed the first time.
        _lib_refresh_caches()
        # Recount the ones in use (they may live somewhere detect() doesn't look, e.g. a folder you picked).
        for u in used:
            if os.path.isdir(u["root"]):
                try:
                    fresh = libraries.inspect(u.get("layout"), u["root"])
                    if fresh:
                        u.update(counts=fresh["counts"], files=fresh["files"], gb=fresh["gb"])
                        u["missing"] = False
                except Exception:
                    pass
            else:
                u["missing"] = True
    roots = {u["root"] for u in used}
    found = [dict(f, used=f["root"] in roots, summary=libraries.summary_line(f)) for f in _lib_found["list"]]
    for u in used:
        u["summary"] = libraries.summary_line(u) if u.get("counts") else ""
    new = [f for f in found if not f["used"] and f["files"]]
    return {"found": found, "used": used, "asked": bool(library.get_setting("libraries_asked", False)),
            "offer": new if not library.get_setting("libraries_asked", False) else []}


def libraries_use(root, use=True, info=None):
    """Start or stop using a library. Only this app's own folder lists change; the library is never touched."""
    if not isinstance(root, str) or not root:
        raise ValueError("Which library?")
    used = [u for u in (library.get_setting("libraries", []) or []) if isinstance(u, dict) and u.get("root")]
    if use:
        if not info or info.get("root") != root:
            info = next((f for f in _lib_found["list"] if f["root"] == root), None)
        if not info:
            info = libraries.inspect_any(root)
        added = {}
        for kind, folders in (info.get("dirs") or {}).items():
            if kind not in _LIB_TARGETS:
                continue
            lst, _ = _LIB_TARGETS[kind]
            for d in folders:
                if isinstance(d, str) and os.path.isabs(d) and d not in lst:
                    lst.append(d)
                    added.setdefault(kind, []).append(d)
        used = [u for u in used if u["root"] != root] + [{
            "root": root, "layout": info.get("layout"), "name": info.get("name"), "dirs": info.get("dirs"),
            "added": added, "counts": info.get("counts"), "files": info.get("files"), "gb": info.get("gb")}]
    else:
        entry = next((u for u in used if u["root"] == root), None)
        if entry:
            for kind, folders in (entry.get("added") or {}).items():
                lst, _ = _LIB_TARGETS.get(kind, (None, None))
                if lst is None:
                    continue
                for d in folders:
                    while d in lst:
                        lst.remove(d)
        used = [u for u in used if u["root"] != root]
    for lst, key in {key: (lst, key) for lst, key in _LIB_TARGETS.values()}.values():
        library.set_setting(key, list(lst))
    library.set_setting("libraries", used)
    library.set_setting("libraries_asked", True)
    _lib_refresh_caches()
    return libraries_state(rescan=False)


def _dir_size(d):
    total = 0
    for root, _dirs, files in os.walk(d):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def store_info():
    """📦 Settings → Model files: where the app's own model files are, and how much each kind takes."""
    kinds = []
    for name, attr in paths.STORE.items():
        d = getattr(paths, attr)
        kinds.append({"name": name, "path": str(d), "gb": round(_dir_size(d) / 1e9, 2) if os.path.isdir(d) else 0})
    root = paths.STORE_ROOT
    free = None
    try:
        free = round(shutil.disk_usage(str(root or paths.HOME)).free / 2**30, 1)
    except OSError:
        pass
    return {"root": str(root) if root else None, "default": str(paths.HOME), "kinds": kinds, "free_gb": free,
            "missing": STORE_MISSING, "total_gb": round(sum(k["gb"] for k in kinds), 2)}


def store_move(a, eng):
    """Move the app's own model files (LoRAs, embeddings, checkpoints, VAEs, ControlNets, 8-bit copies, converted
    models) to <dest>/Protoart models, or back to the data folder (dest empty). Everything that pointed at them is
    pointed at the new place (like Settings → Moved a folder?). Nothing is deleted: files are moved one by one, and a
    file whose move fails stays where it was."""
    from engine import UserError
    global STORE_MISSING
    back = not a.get("dest")
    if back:
        new_root = None
    else:
        dest = os.path.normpath(str(a.get("dest")))
        if not os.path.isabs(dest) or not os.path.isdir(dest):
            raise UserError("Pick a folder on the drive to move them to (is the drive connected?).")
        new_root = Path(dest) if os.path.basename(dest) == "Protoart models" else Path(dest) / "Protoart models"
        # Not inside a folder the app already reads from (your LoRA / model / embedding folders, the main folder):
        # it would read the moved files twice and list them twice. Next to such a folder is fine.
        mine = list(loras.EXTRA_DIRS) + list(model_hub.MODEL_DIRS) + list(embeddings.EXTRA_DIRS) + \
            [library.get_setting("main_folder", "") or ""]
        for d in mine:
            d = os.path.normpath(str(d or "")).rstrip("/")
            if d and (str(new_root) == d or str(new_root).startswith(d + "/")):
                raise UserError(f"{dest} is inside {d}, a folder the app already reads your models or LoRAs from, so "
                                "they'd be listed twice. Pick a place next to it instead (for example the drive itself).")
        try:
            new_root.mkdir(parents=True, exist_ok=True)
            probe = new_root / ".protoart-write-test"
            probe.write_text("ok")
            probe.unlink()
        except OSError as e:
            raise UserError(f"Can't write to {new_root} ({e.strerror or e}). Is the drive read-only, or does macOS need "
                            "permission for removable volumes (System Settings → Privacy & Security → Files and Folders)?")
    plan = []
    for name, attr in paths.STORE.items():
        src = Path(getattr(paths, attr))
        dst = (new_root / name) if new_root else paths.store_default(name)
        same = str(src) == str(dst) or (src.exists() and dst.exists() and src.resolve() == dst.resolve())
        if same:
            continue
        plan.append((name, attr, src, dst))
    need = sum(_dir_size(src) for _n, _a, src, _d in plan if src.is_dir())
    try:
        free = shutil.disk_usage(str(new_root or paths.HOME)).free
    except OSError:
        free = None
    if free is not None and need > free - 1e9:
        raise UserError(f"Moving them needs about {need / 1e9:.1f} GB there; only {free / 2**30:.1f} GB is free.")
    eng.emit({"type": "status", "msg": f"Moving {need / 1e9:.1f} GB of model files…"})
    done, failed, moved_files = 0, [], 0
    for name, attr, src, dst in plan:
        dst.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            for entry in sorted(src.iterdir()):
                if eng.cancel_event.is_set():
                    break
                target = dst / entry.name
                if target.exists():
                    failed.append(f"{entry}: there's already a {entry.name} there (left where it was)")
                    continue
                size = _dir_size(entry) if entry.is_dir() else entry.stat().st_size
                eng.emit({"type": "progress", "image": 1, "images": 1, "step": int(done / 1e6),
                          "steps": max(1, int(need / 1e6)), "label": f"Moving {name}: {entry.name}"})
                try:
                    shutil.move(str(entry), str(target))
                    moved_files += 1
                except OSError as e:
                    failed.append(f"{entry}: {e.strerror or e}")
                done += size
        # point everything that used the old folder at the new one (LoRA folders and types, models, marks, Library)
        try:
            relink_folder(str(src), str(dst))
        except Exception as e:
            log("store_move relink", src, "->", dst, ":", e)
        setattr(paths, attr, dst)
    paths.apply_store(new_root)
    library.set_setting("model_store", str(new_root) if new_root else None)
    STORE_MISSING = None
    try:
        model_hub.invalidate()
    except Exception:
        pass
    if eng.cancel_event.is_set():
        eng.emit({"type": "status", "msg": "Stopped: what was moved already is in the new place and works there"})
    return {"root": str(new_root) if new_root else None, "moved": moved_files, "failed": failed[:20],
            "gb": round(done / 1e9, 2)}


def relink_folder(old, new):
    """You moved a folder (e.g. to another drive): point everything that used it at the new place.
    LoRA folders and their assigned types, watched model folders, models you added, your NSFW / People marks,
    the Library's record of which model made each picture, and the image folder are all updated."""
    old = os.path.normpath(str(old or "")).rstrip("/")
    new = os.path.normpath(str(new or "")).rstrip("/")
    if not old or not os.path.isabs(old) or not os.path.isabs(new):
        raise ValueError("Pick the folder's new location.")
    if not os.path.isdir(new):
        raise ValueError(f"{new} isn't a folder (is the drive connected?).")
    if old == new:
        return {"changed": 0, "pictures": 0, "images": 0, "old": old, "new": new}

    def move(p):
        """old/… -> new/…; anything else unchanged."""
        if not isinstance(p, str):
            return p
        for pre in ("local:", ""):
            if p.startswith(pre):
                body = p[len(pre):]
                if body == old or body.startswith(old + "/"):
                    return pre + new + body[len(old):]
        return p

    # Guard against picking the wrong folder: something you set up must actually be there.
    known = [m.get("path") for m in model_hub.LOCAL_MODELS] + list(loras.EXTRA_DIRS) + list(model_hub.MODEL_DIRS) + \
        list(embeddings.EXTRA_DIRS)
    inside = [p for p in known if isinstance(p, str) and p.startswith(old + "/")]  # (the folder itself proves nothing)
    if inside and not any(os.path.exists(move(p)) for p in inside):
        raise ValueError(f"None of your models or folders from {os.path.basename(old)} are in {new}. "
                         f"Pick the folder that is now “{os.path.basename(old)}” (the same folder, in its new place).")

    changed = 0

    def fix_list(lst):
        nonlocal changed
        out = []
        for x in lst:
            y = move(x)
            changed += y != x
            if y not in out:
                out.append(y)
        return out

    loras.EXTRA_DIRS[:] = fix_list(list(loras.EXTRA_DIRS))
    library.set_setting("lora_dirs", list(loras.EXTRA_DIRS))
    embeddings.EXTRA_DIRS[:] = fix_list(list(embeddings.EXTRA_DIRS))
    library.set_setting("embedding_dirs", list(embeddings.EXTRA_DIRS))
    fam = {move(k): v for k, v in loras.FOLDER_FAMILY.items()}
    changed += sum(1 for k in loras.FOLDER_FAMILY if move(k) != k)
    loras.FOLDER_FAMILY.clear()
    loras.FOLDER_FAMILY.update(fam)
    library.set_setting("lora_dir_families", dict(fam))
    model_hub.MODEL_DIRS[:] = fix_list(list(model_hub.MODEL_DIRS))
    library.set_setting("model_dirs", list(model_hub.MODEL_DIRS))
    for m in model_hub.LOCAL_MODELS:
        for k in ("id", "path"):
            if move(m.get(k)) != m.get(k):
                m[k] = move(m[k])
                changed += 1
    library.set_setting("local_models", model_hub.LOCAL_MODELS)
    model_hub.invalidate()
    fams = {move(k): v for k, v in model_hub.MODEL_FAMILY.items()}
    changed += sum(1 for k in model_hub.MODEL_FAMILY if move(k) != k)
    model_hub.MODEL_FAMILY.clear()
    model_hub.MODEL_FAMILY.update(fams)
    library.set_setting("model_families", dict(fams))
    marks = content.load_marks()
    for kind, d in marks.items():
        for k in list(d):
            if move(k) != k:
                content.set_mark(kind, move(k), d[k])
                content.set_mark(kind, k, None)
                changed += 1
    pictures = library.relink_models(lambda m: move(m))
    changed += library.relink_preset_models(lambda m: move(m))
    images = library.rewrite_path_prefix(old, new)  # pictures saved inside the moved folder
    if isinstance(paths.IMAGES_DIR, Path) and move(str(paths.IMAGES_DIR)) != str(paths.IMAGES_DIR):
        paths.IMAGES_DIR = Path(move(str(paths.IMAGES_DIR)))
    return {"changed": changed, "pictures": pictures, "images": images, "old": old, "new": new}


# Sub-folder names recognised as "this type" when sorting (case-insensitive); new ones get the first-column name.
TYPE_FOLDER_NAMES = {"sd15": ("sd 1.5", "sd1.5", "sd15", "sd1", "sd-1.5", "sd_1.5", "1.5", "sd 1"),
                     "sdxl": ("sdxl", "xl", "sd xl"), "flux": ("flux", "flux.1", "flux1"),
                     "flux2": ("flux.2", "flux2", "flux 2", "flux2 klein", "klein"), "ernie": ("ernie",)}
TYPE_FOLDER_NEW = {"sd15": "SD 1.5", "sdxl": "SDXL", "flux": "FLUX", "flux2": "FLUX.2", "ernie": "ERNIE"}
SIDECAR_SKIP = (".safetensors", ".tdict", ".ckpt")


def _sidecars(src):
    folder, stem = os.path.dirname(src), os.path.splitext(os.path.basename(src))[0]
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    return [os.path.join(folder, f) for f in names
            if f != os.path.basename(src) and f.startswith(stem + ".") and not f.endswith(SIDECAR_SKIP)]


def sort_loras(root, dry_run=True):
    """Sort the LoRAs in one LoRA folder into a sub-folder per model type (SD 1.5 / SDXL / FLUX / ERNIE).
    Uses sub-folders you already have (e.g. 'Flux', 'sdxl', 'SD1'), creates the missing ones, sets each one's
    type, and moves every LoRA whose type is known (with its trigger-word / preview files). LoRAs of unknown
    type and base models stay where they are; nothing is ever overwritten."""
    import shutil
    if not isinstance(root, str) or not os.path.isdir(root):
        raise ValueError("Pick one of your LoRA folders.")
    root = root.rstrip("/")
    real_root = os.path.realpath(root)
    # existing sub-folders by type: one you already labelled wins, then a recognised name
    folders = {}
    for d, f in loras.FOLDER_FAMILY.items():
        if f in TYPE_FOLDER_NEW and os.path.dirname(d.rstrip("/")) == root and os.path.isdir(d):
            folders.setdefault(f, d)
    try:
        subdirs = sorted(e for e in os.listdir(root) if os.path.isdir(os.path.join(root, e)))
    except OSError as e:
        raise ValueError(f"Can't read {root}: {e.strerror}")
    for fam, names in TYPE_FOLDER_NAMES.items():
        if fam not in folders:
            hit = next((e for e in subdirs if e.strip().lower() in names), None)
            if hit:
                folders[fam] = os.path.join(root, hit)
    plan_folders = {fam: {"path": folders.get(fam) or os.path.join(root, TYPE_FOLDER_NEW[fam]),
                          "exists": fam in folders} for fam in TYPE_FOLDER_NEW}
    moves, unknown, skipped = [], [], []
    db_root = os.path.realpath(str(diffusionbee.ROOT))
    for row in loras.all_loras(paths.LORAS_DIR):
        src = os.path.realpath(row.get("file") or "")
        if not src.startswith(real_root + os.sep) or src.startswith(db_root + os.sep):
            continue
        fam = row["family"] if row.get("family_set") else row.get("detected_family", row.get("family"))
        if fam not in TYPE_FOLDER_NEW:
            unknown.append(row["name"])
            continue
        dest_dir = plan_folders[fam]["path"]
        if os.path.dirname(src) == os.path.realpath(dest_dir):
            continue  # already sorted
        clash = next((f for f in [src] + _sidecars(src)
                      if os.path.exists(os.path.join(dest_dir, os.path.basename(f)))), None)
        if clash:
            skipped.append({"name": row["name"], "why": f"{os.path.basename(clash)} is already in {os.path.basename(dest_dir)}"})
            continue
        moves.append({"name": row["name"], "family": fam, "from": src, "to": dest_dir})
    counts = {}
    for m in moves:
        counts[m["family"]] = counts.get(m["family"], 0) + 1
    out = {"dir": root, "folders": plan_folders, "moves": len(moves), "by_type": counts,
           "unknown": unknown, "skipped": skipped, "done": False}
    if dry_run:
        return out
    used = {m["family"] for m in moves} | {f for f, v in plan_folders.items() if v["exists"]}
    for fam in used:  # make the folders that are needed and label them with their type
        d = plan_folders[fam]["path"]
        os.makedirs(d, exist_ok=True)
        loras.FOLDER_FAMILY[d] = fam
    library.set_setting("lora_dir_families", dict(loras.FOLDER_FAMILY))
    moved, errors = 0, []
    for m in moves:
        try:
            for f in [m["from"]] + _sidecars(m["from"]):
                shutil.move(f, os.path.join(m["to"], os.path.basename(f)))
            moved += 1
        except OSError as e:
            errors.append(f"{m['name']}: {e.strerror}")
    out.update(done=True, moved=moved, errors=errors)
    return out


def merge_loras(a, emit_progress=None):
    """Train tab → Merge LoRAs. a: {"items": [{"name", "weight"}], "name", "mode": "exact"|"smaller", "rank"}.
    Only LoRAs of one model type, as .safetensors. The result goes into Protoart's LoRA folder for that type."""
    import lora_merge
    rows = {l["name"]: l for l in loras.all_loras(paths.LORAS_DIR)}
    picked = []
    for it in (a.get("items") or []):
        row = rows.get(it.get("name"))
        if not row:
            raise ValueError(f"LoRA not found: {it.get('name')}")
        picked.append((row, it))
    fams = {r.get("family") for r, _ in picked}
    if len(fams) != 1 or None in fams or "unknown" in fams:
        raise ValueError("Pick LoRAs made for the same model type (all SD 1.5, all SDXL…); LoRAs of unknown type "
                         "need a type first (Models tab → Fix a type).")
    fam = fams.pop()
    name = lora_merge.safe_name(a.get("name"))
    dest_dir = next((d for d, f in loras.FOLDER_FAMILY.items() if f == fam
                     and os.path.dirname(d.rstrip("/")) == str(paths.LORAS_DIR) and os.path.isdir(d)), str(paths.LORAS_DIR))
    out = Path(dest_dir) / f"{name}.safetensors"
    if out.exists() or name in rows:
        raise ValueError(f"A LoRA called '{name}' already exists. Pick another name.")
    items = [{"path": r["file"], "weight": float(it.get("weight", 1.0)), "name": r["name"]} for r, it in picked]
    try:
        res = lora_merge.merge(items, out, mode="smaller" if a.get("mode") == "smaller" else "exact",
                               rank=int(a.get("rank") or 32), emit=emit_progress, cancelled=engine_cancelled)
    except lora_merge.MergeError as e:
        raise ValueError(str(e))
    res["family"] = fam
    return res


def shrink_lora(a, emit_progress=None):
    """Train tab → 🗜 Shrink a LoRA. a: {"name", "rank", "keep"?}. A small copy next to the original (or, where that
    folder can't be written, in Protoart's LoRA folder for its type); the original isn't changed."""
    import lora_merge
    row = next((l for l in loras.all_loras(paths.LORAS_DIR) if l["name"] == a.get("name")), None)
    if not row:
        raise ValueError(f"LoRA not found: {a.get('name')}")
    rk = max(1, min(256, int(a.get("rank") or 4)))
    src = Path(row["file"])
    out = src.with_name(f"{src.stem}_r{rk}.safetensors")
    if not os.access(src.parent, os.W_OK):
        fam = row.get("family")
        dest_dir = next((d for d, f in loras.FOLDER_FAMILY.items() if f == fam
                         and os.path.dirname(d.rstrip("/")) == str(paths.LORAS_DIR) and os.path.isdir(d)), str(paths.LORAS_DIR))
        out = Path(dest_dir) / out.name
    if out.exists():
        raise ValueError(f"{out.name} is already there (from an earlier shrink): remove or rename it first.")
    try:
        keep = float(a["keep"]) if a.get("keep") else None
        res = lora_merge.shrink(src, out, rank=rk, keep=keep, emit=emit_progress, cancelled=engine_cancelled)
    except lora_merge.MergeError as e:
        raise ValueError(str(e))
    res["family"] = row.get("family")
    return res


def make_default_type_folders():
    """First run: Protoart's own LoRA folder starts with one sub-folder per model type, already labelled,
    so new LoRAs can be dropped straight into the right one."""
    if library.get_setting("default_type_folders_made"):
        return
    try:
        for fam, name in TYPE_FOLDER_NEW.items():
            d = os.path.join(str(paths.LORAS_DIR), name)
            if not any(v == fam and os.path.dirname(k.rstrip("/")) == str(paths.LORAS_DIR) for k, v in loras.FOLDER_FAMILY.items()):
                os.makedirs(d, exist_ok=True)
                loras.FOLDER_FAMILY.setdefault(d, fam)
        library.set_setting("lora_dir_families", dict(loras.FOLDER_FAMILY))
        library.set_setting("default_type_folders_made", True)
    except OSError as e:
        log("couldn't make the LoRA type folders:", e)


def _have_file(directory, name):
    """Is a file a workflow names (by its file name) already on this Mac, in the folders for its kind?"""
    want = os.path.basename(str(name)).lower()
    stem = os.path.splitext(want)[0]
    try:
        if directory == "loras":
            return any(os.path.basename(str(l.get("file") or "")).lower() == want or l.get("name", "").lower() == stem
                       for l in loras.all_loras(paths.LORAS_DIR))
        if directory == "checkpoints":
            import engine
            return any(os.path.basename(str(m.get("file") or "")).lower() == want for m in engine.all_models().values())
        if directory == "vae":
            return any(os.path.basename(str(v.get("file") or "")).lower() == want for v in _vaes.list_vaes())
        if directory == "controlnet":
            return any(os.path.basename(str(c.get("file") or c.get("path") or "")).lower() == want for c in _cn.user_files())
    except Exception as e:  # noqa: BLE001
        log("have-file check failed:", repr(e)[:160])
    return False


def link_install_job(a, eng):
    """Install a file a ComfyUI workflow names (📥 Add from link): Hugging Face .safetensors with curl, Civitai through
    its own download (API key, checks). Only into Protoart's folder for its kind (loras, models, vaes, controlnets)."""
    import link_import
    from engine import UserError
    if net.strict:
        raise UserError("Strict offline mode is on (Settings → Privacy): turn it off to install.")
    import file_add
    f = {"name": str(a.get("name") or ""), "directory": str(a.get("directory") or ""), "url": str(a.get("url") or "")}
    store, why = link_import.install_target(f, picked=bool(a.get("picked")))
    if not store:
        raise UserError(f"{f['name']} can't be installed from here: {why}.")
    dest = file_add.dest_dir(store)
    from urllib.parse import urlparse
    host = urlparse(f["url"]).netloc.lower().removeprefix("www.")
    if host in ("civitai.com", "civitai.red"):
        return civitai_job({"url": f["url"], "dest": str(dest), "name": f["name"], "skip_existing": True}, eng)
    name = link_import.re.sub(r"[^\w.\- ]+", "_", os.path.basename(f["name"])) or "model.safetensors"
    if not (name.lower().endswith(".safetensors") or (store == "text_encoders" and name.lower().endswith(".gguf"))):
        raise UserError("Only .safetensors files are installed (other kinds can hold hidden code).")
    os.makedirs(dest, exist_ok=True)
    final = os.path.join(str(dest), name)
    if os.path.exists(final):
        return {"path": final, "had": True}
    net.set_online(True)
    try:
        net.curl_download(link_import.direct_url(f["url"]), final, label=name, emit=eng.emit, cancel_event=eng.cancel_event)
    finally:
        net.set_online(False)
    if store == "text_encoders":  # 🔤 checked now it's here: a reader that fits neither Klein isn't kept
        import klein_te
        info = klein_te.detect_file(final)
        if not info or not info.get("size"):
            try:
                os.remove(final)  # (the file this job just downloaded, not one of yours)
            except OSError:
                pass
            raise UserError(f"{name} downloaded, but it isn't a text reader for FLUX.2 Klein 4B or 9B, so it wasn't kept.")
    model_hub.invalidate()
    eng.emit({"type": "status", "msg": f"{name} installed in {dest}"})
    return {"path": final, "store": store}


def file_add_job(a, eng):
    """📥 A file dropped on the window -> copied into the app's folder for its kind (a clone on the same drive:
    instant, no extra space). The file you dropped is only read."""
    import file_add
    from engine import UserError
    path = str(a.get("path") or "")
    eng.emit({"type": "status", "msg": f"Adding {os.path.basename(path)}…"})
    try:
        r = file_add.add(path, a.get("store") or None)
    except (ValueError, OSError) as e:
        raise UserError(str(e))
    model_hub.invalidate()
    where = {"loras": "the LoRA list", "models": "the model list", "vaes": "Create → VAE", "controlnets": "ControlNet",
             "embeddings": "Embeddings", "text_encoders": "the model list (FLUX.2 Klein · with reader …)"}.get(r["store"], r["store"])
    eng.emit({"type": "status", "msg": f"{os.path.basename(r['path'])} " + ("was already there" if r.get("had") else "added")
              + f": it's in {where}"})
    return r


def addon_install_job(a, eng):
    """🧩 Install a Protoart add-on at the exact commit its summary showed (📥 Add from link → Install)."""
    import addons
    from engine import UserError
    owner, repo, sha = (str(a.get(k) or "") for k in ("owner", "repo", "sha"))
    host = str(a.get("host") or "github.com")
    if host not in addons.FORGES or not (re.fullmatch(r"[\w.\-]{1,100}", owner) and re.fullmatch(r"[\w.\-]{1,100}", repo)
            and re.fullmatch(r"[0-9a-f]{40}", sha)):
        raise UserError("Check the link again, then press Install.")
    if net.strict:
        raise UserError("Strict offline mode is on (Settings → Privacy): turn it off to install.")
    was = net.is_online()
    net.set_online(True)
    try:
        rec = addons.install(owner, repo, sha, emit=eng.emit, curl=net.CURL, host=host)
    except (ValueError, RuntimeError, ConnectionError) as e:
        raise UserError(str(e))
    finally:
        net.set_online(was)
    eng.emit({"type": "status", "msg": f"{rec['manifest']['name']} is installed: it's in Tools → 🧩 Add-ons"})
    return {"id": rec["id"], "manifest": rec["manifest"], "sha": rec["sha"]}


def addon_run_job(a, eng):
    """🧩 Run an installed add-on (Tools → 🧩 Add-ons): its pictures go in, what it makes goes to the Library."""
    import addons
    import thumbs
    from engine import UserError
    aid = str(a.get("id") or "")
    rec = addons.installed().get(aid)
    if not rec:
        raise UserError("That add-on isn't installed any more.")
    m = rec["manifest"]
    out_dir = paths.HOME / "tmp" / "addons" / f"{aid}-{int(time.time() * 1000)}"
    (out_dir / "in").mkdir(parents=True, exist_ok=True)
    given = a.get("inputs") or {}
    inputs, parent = {}, None
    for i in m["inputs"]:
        v = given.get(i["id"], i.get("default"))
        if i["type"] == "image":
            if not v:
                raise UserError(f"Pick a picture for {i.get('label') or i['id']}.")
            src, image = eng._source_picture(v if isinstance(v, dict) else {"path": str(v)})
            parent = parent or src.get("id")
            path = out_dir / "in" / f"{i['id']}.png"
            image.save(path)
            v = str(path)
        elif i["type"] == "number":
            try:
                v = float(v if v is not None else 0)
            except (TypeError, ValueError):
                v = 0.0
            lo, hi = i.get("min"), i.get("max")
            v = max(float(lo), v) if lo is not None else v
            v = min(float(hi), v) if hi is not None else v
            v = int(v) if float(v).is_integer() and float(i.get("step") or 1).is_integer() else v
        elif i["type"] == "choice":
            opts = [str(o) for o in i.get("options") or []]
            v = str(v) if str(v) in opts else (opts[0] if opts else "")
        elif i["type"] == "toggle":
            v = bool(v)
        else:
            v = str(v or "")[:2000]
        inputs[i["id"]] = v
    started = time.time()
    eng.emit({"type": "status", "msg": f"Running {m['name']}…"})
    try:
        r = addons.run(aid, inputs, str(out_dir), emit=eng.emit, cancel_event=eng.cancel_event)
    except InterruptedError:
        raise
    except (ValueError, RuntimeError) as e:
        raise UserError(str(e))
    from PIL import Image
    records = []
    shown = {k: v for k, v in inputs.items() if not str(v).startswith(str(out_dir))}
    for p in r["images"][:20]:
        try:
            img = Image.open(p)
            img.load()
        except Exception:  # noqa: BLE001
            continue
        settings = {"addon": {"id": aid, "name": m["name"], "version": m["version"], "sha": rec.get("sha"),
                              "inputs": shown}, "width": img.width, "height": img.height,
                    "seconds": round(time.time() - started, 1)}
        path = eng._save(img, settings, suffix=aid)
        record = eng.library.add_image(path, settings, parent_id=parent, kind="addon")
        record["thumb"] = str(thumbs.make(record["id"], path, img) or "") or None
        eng.emit({"type": "image", "record": record})
        records.append(record)
    shutil.rmtree(out_dir, ignore_errors=True)
    if not records and not r["text"]:
        raise UserError(f"{m['name']} finished but made nothing.")
    return {"records": records, "text": r["text"], "sandboxed": r["sandboxed"]}


def civitai_destinations(info):
    """Where a Civitai download can go, best first: LoRAs into a folder set to their type (yours before
    Protoart's own), checkpoints into your checkpoints folder or a watched models folder."""
    out = []
    if info.get("kind") == "lora":
        fam = info.get("family")
        app_dir = str(paths.LORAS_DIR)
        typed = [d for d, f in loras.FOLDER_FAMILY.items() if f == fam and os.path.isdir(d)]
        typed.sort(key=lambda d: d.startswith(app_dir))  # your own folders first
        out += [{"path": d, "label": f"{os.path.basename(d)} ({civitai_family_label(fam)} LoRAs)"} for d in typed]
        for d in list(loras.EXTRA_DIRS) + [app_dir]:
            if os.path.isdir(d) and all(o["path"] != d for o in out):
                out.append({"path": d, "label": os.path.basename(d.rstrip("/")) + (" (Protoart's LoRA folder)" if d == app_dir else "")})
    elif info.get("kind") == "embedding":
        out.append({"path": embeddings.own_dir(), "label": "Protoart's embeddings folder"})
        out += [{"path": d, "label": os.path.basename(d.rstrip("/")) + " (your embeddings folder)"}
                for d in embeddings.EXTRA_DIRS if os.path.isdir(d)]
    elif info.get("kind") == "vae":
        out.append({"path": str(paths.VAE_DIR), "label": "Protoart's VAE folder"})
    elif info.get("kind") == "controlnet":
        out.append({"path": str(paths.CONTROLNET_DIR), "label": "Protoart's ControlNet folder"})
    elif info.get("kind") == "checkpoint":
        out.append({"path": str(paths.MODELS_DIR), "label": "Your checkpoints (Protoart)"})
        out += [{"path": d, "label": os.path.basename(d.rstrip("/")) + " (watched models folder)"}
                for d in model_hub.MODEL_DIRS if os.path.isdir(d)]
    return out


def civitai_family_label(fam):
    return {"sd15": "SD 1.5", "sdxl": "SDXL", "flux": "FLUX", "flux2": "FLUX.2", "ernie": "ERNIE"}.get(fam, "other")


def civitai_job(a, eng):
    """Download a model/LoRA from Civitai into the chosen folder (Settings → Models → From Civitai)."""
    if net.strict:
        raise ValueError("Strict offline mode is on (Settings → Privacy): turn it off to download from Civitai.")
    token = library.get_setting("civitai_token")
    net.set_online(True)
    try:
        info = civitai.inspect(a.get("url"), token)
        dests = [d["path"] for d in civitai_destinations(info)]
        dest = a.get("dest") if a.get("dest") in dests else (dests[0] if dests else None)
        if not dest:
            raise ValueError("No folder to save it in: add a LoRA folder or a models folder first.")
        eng.emit({"type": "status", "msg": f"Downloading {info['name']} from Civitai…"})

        def progress(got, total):
            if got < 0:
                eng.emit({"type": "status", "msg": f"Checking {info['name']} (making sure the file arrived whole)…"})
                return
            if total:
                eng.emit({"type": "progress", "image": 1, "images": 1, "step": int(got / 1e6), "steps": max(1, int(total / 1e6))})
            eng.emit({"type": "status", "msg": f"Downloading {info['name']}: {got / 1e6:.0f}"
                                               + (f" of {total / 1e6:.0f} MB" if total else " MB")})
        try:
            f = info.get("file") or {}
            have = os.path.join(dest, civitai.safe_filename(f.get("name"), civitai.allowed_extensions(info.get("kind"))))
            if f.get("name") and os.path.exists(have):  # already downloaded: that file is used (not an error)
                eng.emit({"type": "status", "msg": f"{os.path.basename(have)} is already there"})
                return {"path": have, "name": os.path.splitext(os.path.basename(have))[0], "kind": info["kind"],
                        "family": info.get("family"), "dest": dest, "had": True, "strength": info.get("strength"),
                        "trained_words": info.get("trained_words") or []}
            path = civitai.download(info, dest, token, progress, cancelled=eng.cancel_event.is_set)
            if info.get("vae_file"):  # the VAE its page offers: fetched with it, used with it automatically
                eng.emit({"type": "status", "msg": f"Downloading the VAE that comes with {info['name']}…"})
                try:
                    civitai.download_vae(info, str(paths.VAE_DIR), token, progress, cancelled=eng.cancel_event.is_set)
                except InterruptedError:
                    raise
                except Exception as err:  # the model itself is fine; it just uses its own VAE
                    print("[civitai] couldn't download the model's VAE:", err, flush=True)
        except InterruptedError:
            from engine import Cancelled
            raise Cancelled()
    finally:
        net.set_online(False)
    name = os.path.splitext(os.path.basename(path))[0]
    if info["kind"] == "embedding" and not embeddings.is_embedding_file(path):
        try:
            os.remove(path)  # our own download, not an embedding after all
        except OSError:
            pass
        raise ValueError(f"{os.path.basename(path)} from Civitai isn't an embedding the app can read, so it wasn't kept.")
    if info.get("nsfw") and info["kind"] in ("lora", "checkpoint"):  # Civitai marks it NSFW: so does the content filter (your own mark still wins)
        kind, key = ("loras", name) if info["kind"] == "lora" else ("models", None)
        if info["kind"] == "checkpoint":
            key = ("file:" + os.path.basename(path)) if dest == str(paths.MODELS_DIR) else ("local:" + path)
        if key and key not in content.load_marks()[kind]:
            content.set_mark(kind, key, True)
    model_hub.invalidate()
    eng.emit({"type": "status", "msg": f"{info['name']} downloaded to {dest}"})
    return {"path": path, "name": name, "kind": info["kind"], "family": info.get("family"), "dest": dest,
            "strength": info.get("strength"), "trained_words": info.get("trained_words") or []}


# ✨ Edit with words recipes whose LoRA is on Hugging Face: only these files can be fetched this way
# (repo, file) -> the model type it's for (its LoRA folder and type). Recommended LoRAs (Z-Image's Flow-DPO) too.
RECIPE_HF_LORAS = {
    # ⚡ MOSS-Image · Base's default 8-step turbo: lodestones' DMD2 LoRA distilled from MOSS-Image-Base, shipped in the
    # Kromoss repo (Apache-2.0). "*name": found by its file name in the repo (whatever folder it's in), saved as save_as
    ("lodestones/Kromoss", "*8-steps-dmd2-lora.safetensors|lora_dmd2.safetensors|8-steps-dmd-lora.safetensors"): "moss",  # (its first name | the name it has now)
    # ⚡ SDXL in 4 steps: DMD2 (tianweiy; CC BY-NC-SA 4.0, non-commercial): offered, never on by default, never shipped
    ("tianweiy/DMD2", "dmd2_sdxl_4step_lora_fp16.safetensors"): "sdxl",
    ("n8te0/adonis_flux2klein", "adonis_refine.safetensors"): "flux2",  # ✨ Adonis (LoKr; no licence stated: fetched, never shipped)
    ("n8te0/adonis_flux2klein", "adonis_post.safetensors"): "flux2",
    ("Alissonerdx/BFS-Best-Face-Swap", "bfs_head_v1_flux-klein_4b.safetensors"): "flux2",
    ("Alissonerdx/BFS-Best-Face-Swap", "bfs_head_v1_flux-klein_9b_step3750_rank64.safetensors"): "flux2",
    # 🧑 Head swap's alternative versions (the BFS page lists them beside the main ones, without saying which is better)
    ("Alissonerdx/BFS-Best-Face-Swap", "bfs_head_v1.1_optional_flux-klein_4b.safetensors"): "flux2",
    ("Alissonerdx/BFS-Best-Face-Swap", "bfs_head_v1_flux-klein_9b_step3500_rank128.safetensors"): "flux2",
    # 🧑 Head swap on Qwen-Image 2.1 (BFS's own Qwen 2.1 versions, MIT): the recommended v1.1 and its alternative
    ("Alissonerdx/BFS-Best-Face-Swap", "bfs_head_v1.1_qwen_2.1.safetensors"): "qwen21",
    ("Alissonerdx/BFS-Best-Face-Swap", "bfs_head_v1.1_alternative_qwen_2.1.safetensors"): "qwen21",
    # 🌊 Character into a depth map: thedeoxen's RefControl depth LoRA (Apache-2.0)
    ("thedeoxen/refcontrol-FLUX.2-klein-4B-reference-depth-lora", "flux2_klein_4b_refcontrol_depth.safetensors"): "flux2",
    ("F16/z-image-turbo-flow-dpo", "zit_fdpo_v1.safetensors"): "zimage",  # Flow-DPO lighting LoRA, Apache-2.0
    # 🫥 Find hidden parts: nomadoor's FLUX.2 Klein 9B Schematic amodal-segmentation LoRA (FLUX non-commercial, like Klein 9B)
    ("nomadoor/flux-2-klein-9B-schematic-lora", "loras/flux2-klein-schematic-amodal-segmentation-lora.safetensors"): "flux2",
    # 🕺 Pose transfer for MiniMax-H3-Image (made by supermansundies, whose page was removed; Z4z3's re-upload of the
    # same file, labelled Apache-2.0; the base model's MiniMax H3 Community License applies): fetched on this Mac
    # when asked, never shipped with the app
    ("Z4z3/Minimax-H3-Image-Pose-Transfer-Lora", "minimax-h3-image_pose-transfer_v2.safetensors"): "h3",
    # 🔄 Character swap for MiniMax-H3-Image (akatz-ai's video LoRA, ported to pictures and shared by akhaliq; the
    # MiniMax-H3-Image Community License, as its page says): the adapter alone, not the 40 GB merged model
    ("akhaliq/MiniMax-H3-Image-Character-Swap", "lora/h3_character_swap_v1.5.safetensors"): "h3",
    # ✏️ Krea 2 editing (conradlocke's identity / general edit LoRAs, V2: personal / non-commercial use, and the Krea 2
    # Community License): fetched on this Mac when asked, never shipped with the app
    ("conradlocke/krea2-identity-edit", "krea2_identity_edit_v2_r64.safetensors"): "krea2",
    ("conradlocke/krea2-identity-edit", "krea2_general_edit_v2_r64.safetensors"): "krea2",
    # 🧍 Body swap (BFS's own body swap, MIT) on Qwen-Image 2.1 and Krea 2, and 🧑 Head swap's Krea 2 version
    ("Alissonerdx/BFS-Best-Face-Swap", "bfs_body_swap_v1.0_qwen_2.1.safetensors"): "qwen21",
    ("Alissonerdx/BFS-Best-Face-Swap", "bfs_body_swap_v1_krea2.safetensors"): "krea2",
    ("Alissonerdx/BFS-Best-Face-Swap", "bfs_head_swap_v1.1_krea2.safetensors"): "krea2",
    # 🧬 Smart character swap for Klein 9B (ameno-tech, Apache-2.0)
    ("ameno-tech/Flux.2-Klein-9B-SmartCharacterSwap", "Klein2-9B-SmartCharacterSwap.safetensors"): "flux2",
    # ⚡ Kromoss Turbo: lodestones' 8-step DMD LoRA for Kromoss (OPD-priming), guidance 1 (Apache-2.0)
    ("lodestones/Kromoss", "experimental/opd-priming-8-steps-dmd-lora_cfg-static_46000.safetensors"): "moss",
}


def lora_hf_job(a, eng):
    """A recipe's (or a recommended) LoRA from Hugging Face, into the LoRA folder for its model type (like a Civitai
    download). Only the files listed in RECIPE_HF_LORAS."""
    from engine import UserError
    repo, fname = str(a.get("repo") or ""), str(a.get("file") or "")
    if (repo, fname) not in RECIPE_HF_LORAS:
        raise UserError("That LoRA isn't one of the recipes' LoRAs.")
    if net.strict:
        raise UserError("Strict offline mode is on (Settings → Privacy): turn it off to download the LoRA.")
    family = RECIPE_HF_LORAS[(repo, fname)]
    log(f"LoRA from Hugging Face: {repo} {fname}")
    dests = [d["path"] for d in civitai_destinations({"kind": "lora", "family": family})]
    if not dests:
        raise UserError("No LoRA folder to save it in.")
    find = fname[1:] if fname.startswith("*") else ""
    base = os.path.basename(fname)  # (a file in a folder of the repo, e.g. lora/…, goes straight into the LoRA folder)
    if find:
        base = re.sub(r"[^\w.\-]+", "_", str(a.get("save_as") or find.split("|")[0]))
        if not base.endswith(".safetensors"):
            base += ".safetensors"
    dest = os.path.join(dests[0], base)
    if os.path.exists(dest):
        return {"path": dest, "name": os.path.splitext(base)[0], "already": True}
    eng.emit({"type": "status", "msg": f"Downloading {base} from Hugging Face…"})
    was = net.is_online()
    net.set_online(True)
    src = None
    try:
        try:
            from huggingface_hub import hf_hub_download
            if find:  # (the repo's file list: the one ending in that name)
                from huggingface_hub import HfApi
                names = find.split("|")  # ("a|b": any of these names, the first one found wins)
                files = HfApi().list_repo_files(repo)
                hits = [f for n in names for f in sorted(files, key=len) if f == n or f.endswith("/" + n)]
                if not hits:
                    log(f"{repo} has no {find}; its .safetensors files: {[f for f in files if f.endswith('.safetensors')][:30]}")
                    raise UserError(f"{' / '.join(names)} isn't in {repo} any more.")
                fname = hits[0]
            src = hf_hub_download(repo, fname)
        except UserError:
            raise
        except Exception as e:  # noqa: BLE001
            # 🧱 a firewall or VPN that blocks Python (the Mac's log: "a site was blocked for Python"): the same file
            # with curl, the way the app's other downloads get around it; a "*name" is found by trying its usual folders
            if net.hf_auth_problem(e, repo):
                raise UserError(net.hf_auth_problem(e, repo))
            print(f"[lora] {repo}: Python couldn't download ({e}); trying with curl", flush=True)
            fname = _hf_curl_find(repo, find) if find else fname
            if not fname:
                raise UserError(f"Couldn't find {find} in {repo} (Python's downloads are blocked here and curl didn't find it).")
            net.curl_download(f"https://huggingface.co/{repo}/resolve/main/{fname}", dest, label=base, emit=eng.emit,
                              cancel_event=eng.cancel_event)
    except UserError:
        raise
    except Exception as e:  # noqa: BLE001
        raise UserError(net.hf_auth_problem(e, repo) or f"Couldn't download {base}: {e}")
    finally:
        net.set_online(was)
    if src:
        import shutil
        tmp = dest + ".part"
        shutil.copyfile(src, tmp)
        os.replace(tmp, dest)
    loras.NAME_FAMILY[os.path.splitext(base)[0]] = family
    library.set_setting("lora_families", dict(loras.NAME_FAMILY))
    eng.emit({"type": "status", "msg": f"{base} downloaded to {dests[0]}"})
    return {"path": dest, "name": os.path.splitext(base)[0]}



def _hf_curl_find(repo, name):
    """A file's path in a Hugging Face repo found with curl (for Macs where Python's connections are blocked): the
    name itself, then in the folders such files usually sit in. None if none answers."""
    import subprocess
    for path in [p for n in name.split("|") for p in (n, f"loras/{n}", f"lora/{n}", f"experimental/{n}", f"turbo/{n}", f"diffusion_models/{n}")]:
        try:
            code = subprocess.run(["curl", "-sIL", "-o", "/dev/null", "-w", "%{http_code}", "--max-time", "20",
                                   f"https://huggingface.co/{repo}/resolve/main/{path}"],
                                  capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception:  # noqa: BLE001
            continue
        if code == "200":
            return path
    return None

def kept_list():
    """The downloaded Hugging Face models (picture models and the fast engine's), with their size, whether their files
    are on an external drive and whether a copy is kept on this Mac. Most used first."""
    import kept
    from engine import all_models
    uses = library.model_use_counts()
    rows, seen = [], set()
    for mid, spec in all_models().items():
        repo = spec.get("mlx_repo") or spec.get("repo")
        if not repo or "/" not in str(repo) or repo in seen or spec.get("file") or spec.get("tdict"):
            continue
        snap = kept.snapshot(repo, spec.get("mlx_revision"))
        if snap is None:
            continue
        seen.add(repo)
        rows.append({"id": mid, "repo": repo, "label": spec.get("label", mid), "gb": round(kept.size(snap) / 1e9, 1),
                     "external": kept.on_external(snap), "kept": kept.kept_path(repo) is not None, "uses": uses.get(mid, 0)})
    rows.sort(key=lambda r: (-r["uses"], r["label"]))
    import shutil
    return {"rows": rows, "free_gb": round(shutil.disk_usage(str(paths.HOME)).free / 1e9, 1),
            "auto": library.get_setting("auto_keep_copies", True) is not False}


def model_keep_job(a, eng):
    """⚡ Keep a copy on this Mac (or remove the copy) of a downloaded model whose files are on an external drive."""
    import kept
    from engine import Cancelled, UserError, all_models
    spec = all_models().get(str(a.get("id") or ""))
    repo = spec and (spec.get("mlx_repo") or spec.get("repo"))
    if not repo:
        raise UserError("That model isn't one that can be kept on this Mac.")
    if not a.get("keep", True):
        gb = kept.remove(repo)
        eng.emit({"type": "status", "msg": f"Removed the copy of {spec['label']} from this Mac ({gb} GB freed); it loads from the drive again"})
        return {"removed": gb}

    def progress(done, total):
        eng.emit({"type": "progress", "image": 1, "images": 1, "step": max(1, int(done / 1e8)), "steps": max(1, int(total / 1e8))})
        eng.emit({"type": "status", "msg": f"Copying {spec['label']} to this Mac: {done / 1e9:.1f} of {total / 1e9:.1f} GB"})
    try:
        dest = kept.keep(repo, spec.get("mlx_revision"), progress, cancelled=eng.cancel_event.is_set)
    except ValueError as e:
        raise UserError(str(e))
    except InterruptedError:
        raise Cancelled()
    eng.unload()  # the next picture loads from the copy
    eng.emit({"type": "status", "msg": f"{spec['label']} is kept on this Mac: it loads from here from now on"})
    return {"kept": str(dest)}


def keep_local_job(a, eng):
    """Models → right-click → 💾 Keep a copy on this Mac: copy a drive's model file into Protoart's models folder.
    The original is only read. Your marks (NSFW, People) and the type you picked move to the copy."""
    from engine import Cancelled, UserError
    src, old_id = str(a.get("path") or ""), str(a.get("id") or "")
    name = os.path.basename(src)

    def progress(done, total):
        eng.emit({"type": "progress", "image": 1, "images": 1, "step": max(1, int(done / 1e8)), "steps": max(1, int(total / 1e8))})
        eng.emit({"type": "status", "msg": f"Copying {name} to this Mac: {done / 1e9:.1f} of {total / 1e9:.1f} GB"})
    try:
        r = local_copy.copy(src, progress, cancelled=eng.cancel_event.is_set)
    except ValueError as e:
        raise UserError(str(e))
    except InterruptedError:
        raise Cancelled()
    except OSError as e:
        raise UserError(f"Couldn't copy {name}: {e.strerror or e}. Nothing was changed on the drive.")
    library.set_setting("kept_copies", dict(local_copy.KEPT))
    marks = content.load_marks()
    for kind in ("models", "people_models"):
        if old_id in marks[kind] and r["id"] not in marks[kind]:
            content.set_mark(kind, r["id"], marks[kind][old_id])
    if old_id in model_hub.MODEL_FAMILY and r["id"] not in model_hub.MODEL_FAMILY:
        model_hub.MODEL_FAMILY[r["id"]] = model_hub.MODEL_FAMILY[old_id]
        library.set_setting("model_families", dict(model_hub.MODEL_FAMILY))
    model_hub.invalidate()
    eng.emit({"type": "status", "msg": f"{name} is now on this Mac ({r['gb']} GB): it loads from here from now on"})
    return dict(r, old=old_id)


def move_lora_to_type_folder(name, fam):
    """Move a LoRA file (and its sidecar files: trigger words, preview, info) into the LoRA folder you set to
    type `fam`. Only from your own LoRA folders; never overwrites. Returns {"to": folder} / {"skipped": why}."""
    import shutil
    row = next((l for l in loras.all_loras(paths.LORAS_DIR) if l["name"] == name), None)
    if row is None or not row.get("file"):
        return {"skipped": "LoRA not found"}
    src = os.path.realpath(row["file"])
    own = [os.path.realpath(d) for d in [str(paths.LORAS_DIR)] + list(loras.EXTRA_DIRS)]
    if not any(src.startswith(d + os.sep) for d in own):
        return {"skipped": "it isn't in one of your LoRA folders (DiffusionBee's own files are left where they are)"}
    # your folders stay yours: a LoRA in your own folders never moves into the app's built-in LoRA folder
    # (e.g. from your external drive onto the Mac), and one in the built-in folder stays in it
    app_dir = os.path.realpath(str(paths.LORAS_DIR))
    in_app = src.startswith(app_dir + os.sep)

    def same_side(d):
        r = os.path.realpath(d)
        return (r == app_dir or r.startswith(app_dir + os.sep)) == in_app
    targets = [d for d, f in loras.FOLDER_FAMILY.items() if f == fam and os.path.isdir(d) and same_side(d)]
    if not targets:
        return {"skipped": "none of your LoRA folders is set to that type yet: use “Sort into type folders” "
                           "(Settings → LoRA folders) to make them"}
    if any(src.startswith(os.path.realpath(t) + os.sep) for t in targets):
        return {"skipped": "already in a folder of that type"}
    # several folders of that type (e.g. yours and Protoart's own): the one closest to the LoRA's current place
    dest_dir = max(targets, key=lambda t: len(os.path.commonpath([src, os.path.realpath(t)])))
    stem, folder = os.path.splitext(os.path.basename(src))[0], os.path.dirname(src)
    files = [src] + [os.path.join(folder, f) for f in os.listdir(folder)
                     if f != os.path.basename(src) and (f.startswith(stem + ".") and not f.endswith((".safetensors", ".tdict")))]
    clash = [f for f in files if os.path.exists(os.path.join(dest_dir, os.path.basename(f)))]
    if clash:
        return {"skipped": f"{os.path.basename(clash[0])} already exists in {dest_dir}"}
    for f in files:
        shutil.move(f, os.path.join(dest_dir, os.path.basename(f)))
    return {"to": dest_dir, "files": len(files)}


def folder_roots():
    """The folders you've told the app about, and whether each one is there right now (Settings → Moved a folder?)."""
    roots = []
    for d in list(loras.EXTRA_DIRS) + list(model_hub.MODEL_DIRS) + list(embeddings.EXTRA_DIRS) + \
            [os.path.dirname(m.get("path") or "") for m in model_hub.LOCAL_MODELS]:
        d = (d or "").rstrip("/")
        if d and d not in roots and not any(d.startswith(r + "/") for r in roots):
            roots = [r for r in roots if not r.startswith(d + "/")] + [d]
    return [{"path": r, "found": os.path.isdir(r)} for r in roots]


def set_images_dir(new, move_existing):
    # Only a job that saves pictures has to finish first. The model the app loads ahead of time when it starts (a
    # "preload", which can take a minute or more from an external drive) saves nothing, so it no longer blocks this:
    # it used to refuse the new folder for that whole minute, with an empty-looking queue.
    if jobs.busy_with_work():
        raise ValueError("A picture is being made: wait for it (and anything waiting in the queue) to finish, "
                         "then choose the image folder again.")
    new = Path(str(new or "")).expanduser()
    if not new.is_absolute():
        raise ValueError("Choose a folder")
    new.mkdir(parents=True, exist_ok=True)
    probe = new / ".beestudio_write_test"
    try:
        probe.write_text("ok")
        probe.unlink()
    except OSError as e:
        raise ValueError(f"Can't save images in {new}: {e.strerror}")
    old = paths.IMAGES_DIR
    result = {"path": str(new), "moved": 0, "failed": []}
    if move_existing and Path(old).resolve() != new.resolve():
        result.update(library.relocate(old, new))
    paths.IMAGES_DIR = new
    library.set_setting("images_dir", str(new))
    return result


def _handle_line(line):
    """One message from the app."""
    line = line.strip()
    if not line:
        return
    try:
        msg = json.loads(line)
    except json.JSONDecodeError:
        log("bad message", line[:200])
        return
    mid, cmd, a = msg.get("id"), msg.get("cmd"), msg.get("args") or {}
    if cmd == "cancel_job":
        emit({"type": "result", "id": mid, "data": jobs.cancel(a.get("job_id"))})
        return
    if cmd == "queue_move":  # ▲ / ▼ beside a waiting job: change which one starts next
        emit({"type": "result", "id": mid, "data": jobs.move(a.get("job_id"), a.get("delta") or 0)})
        return
    if cmd == "pause":  # Pause / Resume generating (args: {"on": true|false})
        jobs.set_paused(bool(a.get("on", True)))
        emit({"type": "result", "id": mid, "data": {"paused": PAUSED.is_set()}})
        return
    if cmd == "skip_image":  # stop just the image being made now; the job goes on to its next image
        if _engine is not None and jobs.running and jobs.running.get("cmd") == "generate":
            _engine.skip_event.set()
        emit({"type": "result", "id": mid, "data": True})
        return
    if cmd in ("cancel", "cancel_all"):  # "cancel" kept for compatibility: stops everything
        jobs.cancel_all()
        emit({"type": "result", "id": mid, "data": True})
        return
    if cmd == "queue_get":
        emit({"type": "result", "id": mid, "data": jobs.snapshot()})
        return
    if cmd == "preload" and jobs.busy_with_work():
        emit({"type": "result", "id": mid, "data": {"skipped": "busy"}})  # only uses idle time
        return
    # Quick Tools jobs don't wait behind a long generation, but only on Macs with room for a second model:
    # on 8-12 GB, two models at once pushes macOS into heavy swapping and the whole computer can freeze.
    # 🩹 Remove is the exception: LaMa is small (~1 GB while it works, a few seconds), so it never waits, even on 8 GB
    # (like HitPaw's remover, which is the same kind of model)
    if cmd in SIDE_LANE and jobs.running and (SIDE_LANE_RAM_OK or cmd == "heal") and a.get("finder") != "alphaanything":
        threading.Thread(target=run_side, args=(mid, cmd, a), daemon=True).start()
        return
    if cmd in HEAVY:
        at = a.pop("_queue_at", None) if isinstance(a, dict) else None  # ▶ Run it now: the stopped job comes back next
        job = {"id": mid, "cmd": cmd, "args": a, "label": job_label(cmd, a), "model": a.get("model")}
        if isinstance(at, int) and at >= 0:
            jobs.make_way(a.get("model") or (a.get("base") or {}).get("model"))
            jobs.put_at(job, at)
            return
        jobs.make_way(a.get("model") or (a.get("base") or {}).get("model"), preload=cmd == "preload")
        # Image -> prompt is quick and the user is waiting on it, so it jumps the queue.
        jobs.put(job, front=cmd in ("fibo_caption", "interrogate", "enhance_prompt", "plan_regions", "control_preview", "faceswap_faces", "face_outlines", "find_words", "find_text"))
        return
    if cmd in NET_QUICK or cmd in LIB_QUICK:  # the internet, or 🖼 the Library: never wait behind other commands
        threading.Thread(target=run_quick, args=(mid, cmd, a), daemon=True).start()
        return
    if cmd in SCAN_QUICK:  # 📂 listing folders (external drives can take a while): one at a time, in their own lane
        _scan_lane().put((mid, cmd, a))
        return
    run_quick(mid, cmd, a)


def reader():
    for line in sys.stdin:
        try:
            _handle_line(line)
        except Exception as e:  # noqa: BLE001  one bad message must never stop the engine listening (every button
            # would spin forever with nothing to recover): answer that message with the error and carry on
            log("message failed:", repr(e)[:300])
            try:
                mid = json.loads(line).get("id")
            except Exception:  # noqa: BLE001
                mid = None
            if mid is not None:
                emit({"type": "error", "id": mid, "msg": friendly_error(e)})
    jobs.close()  # stdin closed: the app quit


# Tools jobs that run on the processor (not the graphics chip) and take seconds: while a picture is being made they
# run beside it instead of waiting in the queue (Remove with smart fill uses LaMa on the CPU; quick fill is OpenCV).
SIDE_LANE = ("gradient_map", "heal", "cutout", "harmonize", "papercut", "film", "fx", "peel", "peel_save")


def _ram_gb():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        return 0


SIDE_LANE_RAM_OK = _ram_gb() >= 15.5  # a "16 GB" Mac reports a little under 16


def run_side(mid, cmd, a):
    from engine import UserError
    def side_emit(m):
        emit(dict(m, job=mid))
    try:
        eng = engine()
        if cmd == "heal":
            data = eng.heal(a, emit=side_emit)
        elif cmd == "cutout":
            data = eng.cutout(a, emit=side_emit)
        elif cmd == "harmonize":
            data = eng.harmonize(a, emit=side_emit)
        elif cmd == "papercut":
            data = eng.papercut(a, emit=side_emit)
        elif cmd == "film":
            data = eng.film(a, emit=side_emit)
        elif cmd == "gradient_map":
            data = eng.gradient_map(a, emit=side_emit)
        elif cmd == "fx":
            data = eng.fx(a, emit=side_emit)
        elif cmd == "peel":
            data = eng.peel(a, emit=side_emit)
        elif cmd == "peel_save":
            data = eng.peel_save(a, emit=side_emit)
        else:
            raise KeyError(cmd)
        emit({"type": "result", "id": mid, "data": data})
    except UserError as e:
        emit({"type": "error", "id": mid, "msg": str(e)})
    except Exception as e:
        log(traceback.format_exc())
        emit({"type": "error", "id": mid, "msg": friendly_error(e)})


# quick commands that talk to a website (up to ~25 s if it's slow or blocked): run beside the reader, so the
# app stays responsive (an unanswered Check used to leave every other button waiting)
NET_QUICK = ("perspective_auto", "perspective_save", "place_surface", "style_preview_save", "select_object", "film_preview", "fx_preview", "pattern_prompt", "pattern_prep", "kept_list", "sheet_crop", "save_drawing", "canvas_prep", "mockup_preview", "mockup_save", "make_shape", "papercut_preview", "civitai_inspect", "civitai_key_set", "hf_token_set", "model_inspect",
             "train_square_copies", "poselib_thumbs", "poselib_get", "pdf_prompts", "speed_report")  # (that one isn't online, but can take a while for a big folder)


# 🖼 The Library's own reads: they only read library.sqlite (its lock, check_same_thread=False) and its thumbnails, so
# they run in their own thread. At start-up they waited in line behind the models, LoRAs, embeddings and DiffusionBee
# folders being listed (folders on external drives): the Library showed "0 images" for about a minute.
LIB_QUICK = {"library_query", "library_get", "library_loras", "thumbs_for_paths", "content_status",
             "estimate"}  # (⏱ estimate: asked on every size / model change, reads only; it waited 3-6 s on a folder scan)
# 📂 Commands that list folders (models, LoRAs, embeddings… often on an external drive, which can take tens of seconds
# to wake up): one after another in their own thread, so the commands behind them (the Library, the queue, buttons)
# don't wait. Before, they ran in the thread that reads the app's messages, so nothing else was even read meanwhile.
SCAN_QUICK = {"list_models", "list_loras", "list_embeddings", "list_vaes", "list_controlnets", "control_types",
              "diffusionbee_info", "folders_get", "train_scan", "drawthings_scan", "refmod_list"}
_scan_q = None
_scan_q_lock = threading.Lock()


def _scan_lane():
    global _scan_q
    with _scan_q_lock:
        if _scan_q is None:
            import queue as _queue
            _scan_q = _queue.Queue()

            def work():
                while True:
                    mid, cmd, a = _scan_q.get()
                    run_quick(mid, cmd, a)
            threading.Thread(target=work, daemon=True).start()
    return _scan_q


SLOW_QUICK_S = 3.0  # (a quick command slower than this is written to the log, with how long it took)


def run_quick(mid, cmd, a):
    t0 = time.time()
    try:
        emit({"type": "result", "id": mid, "data": handle_quick(cmd, a)})
    except KeyError:
        emit({"type": "error", "id": mid, "msg": f"Unknown command {cmd}"})
    except Exception as e:
        plain = isinstance(e, ValueError) or type(e).__name__ == "UserError"  # the commands' own messages: plain words
        log(f"[{cmd}] {e}" if plain else traceback.format_exc())  # (a message for you, e.g. "No shape found", isn't a crash)
        emit({"type": "error", "id": mid, "msg": str(e) if plain else friendly_error(e)})
    finally:
        took = time.time() - t0
        if took > SLOW_QUICK_S:
            log(f"[slow] {cmd} took {took:.1f}s")


_convert_picked = set()  # files and folders picked in Tools → Convert this session (their .tdict files may be converted)


def convert_tdict_job(a, job_id):
    """Convert DiffusionBee .tdict files to .safetensors (numpy only; the originals are kept)."""
    import tdict_reader
    roots = diffusionbee.allowed_roots()
    files = [f for f in (a.get("files") or []) if isinstance(f, str) and f.endswith(".tdict")
             and (any(os.path.realpath(f).startswith(r + os.sep) for r in roots)  # DiffusionBee's or your folders
                  or os.path.realpath(f) in _convert_picked                      # or files / folders you picked
                  or any(os.path.realpath(f).startswith(r + os.sep) for r in _convert_picked))]
    out_dir = a.get("out_dir") or str(paths.CONVERTED_DIR)
    lora_dir = str(paths.LORAS_DIR) if a.get("loras_to_lora_folder", True) else out_dir
    done, errors = [], []
    for i, f in enumerate(files):
        if _engine is not None and _engine.cancel_event.is_set():
            break
        name = os.path.basename(f)
        emit({"type": "status", "msg": f"Converting {i + 1}/{len(files)}: {name}…", "job": job_id})
        emit({"type": "progress", "image": 1, "images": 1, "step": i, "steps": len(files), "job": job_id})
        try:
            kind = tdict_reader.describe(f)["kind"]
            dest = lora_dir if kind == "lora" else out_dir
            done.append({"from": f, "to": tdict_reader.convert_to_safetensors(f, dest), "kind": kind})
        except Exception as e:
            errors.append(f"{name}: {e}")
    return {"converted": done, "errors": errors, "out_dir": out_dir}


def sfw_check(kind, a):
    """Safe-for-work mode: refuse prompts that ask for adult content, and LoRAs or models marked (or named) NSFW."""
    if not settings.get("sfw_mode") or kind not in ("generate", "edit_words", "enhance_prompt", "plan_regions"):
        return
    from engine import UserError
    off = " (Safe-for-work mode is on; switch it off with 🛡 SFW at the top of Settings.)"
    texts = a.get("prompt")
    for t in (texts if isinstance(texts, list) else [texts]):
        if content.prompt_flag(t):
            raise UserError("This prompt asks for adult content, so it wasn't made." + off)
    marks = content.load_marks()
    names = [l.get("name") for l in (a.get("loras") or []) if isinstance(l, dict)]
    if names:
        rows = {r["name"]: r for r in loras.all_loras(paths.LORAS_DIR)}
        for n in names:
            mark = (marks.get("loras") or {}).get(n)
            auto = bool(rows.get(n, {}).get("nsfw_auto")) or content.name_flag(n)
            if mark is True or (mark is None and auto):
                raise UserError(f"The LoRA “{n}” is marked NSFW, so it can't be used." + off)
    mid = a.get("model")
    if kind == "generate" and mid:
        mark = (marks.get("models") or {}).get(mid)
        if mark is True or (mark is None and content.name_flag(mid)):
            raise UserError("This model is marked NSFW, so it can't be used." + off)


def friendly_error(e):
    """Any error, in plain words: the known kinds get what to do; the rest stays short (the details are in
    Settings → Backend log), never "RuntimeError: MPS backend out of memory (MPS allocated: …)"."""
    t = f"{type(e).__name__}: {e}"
    low = t.lower()
    known = net.hf_auth_problem(e) if hasattr(net, "hf_auth_problem") else None
    known = known or download_problem(e) or ckpt_problem(e)
    if known:
        return known
    if any(k in low for k in ("insufficient memory", "outofmemory", "out of memory", "failed to allocate",
                              "kiogpucommandbuffercallbackerroroutofmemory", "cannot allocate memory")):
        return ("Your Mac ran out of memory for this. Try a smaller size or fewer pictures, close other apps "
                "(browsers use a lot), and try again.")
    if "errno 28" in low or "no space left" in low:
        return ("Your Mac's drive is full, so this couldn't be saved. Free some space (empty the Bin, or move big files "
                "elsewhere), then try again.")
    if "gpu timeout" in low or "kiogpucommandbuffercallbackerrortimeout" in low:
        return "The graphics chip took too long and macOS stopped it. Close other apps and try again, or use a smaller size."
    if "permission denied" in low or "operation not permitted" in low:
        return ("macOS didn't let the app open a file or folder it needs. If it's on an external drive, check the drive "
                "is connected; otherwise allow Protoart Studio in System Settings → Privacy & Security → Files and Folders.")
    if isinstance(e, FileNotFoundError) or "no such file or directory" in low:
        name = os.path.basename(str(getattr(e, "filename", "") or "")) or "a file it needs"
        return (f"The app couldn't find {name}. If it's on an external drive, check the drive is connected, then try "
                "again.")
    if ("shapes cannot be multiplied" in low or "size mismatch" in low or "must match the size of tensor" in low):
        # (a LoRA or add-on made for another model or size: a 4B Klein LoRA on 9B crashed with "mat1 and mat2 shapes…")
        return ("A LoRA or add-on you picked doesn't fit this model (it was made for a different model or size). "
                "Turn the LoRAs off, or pick ones made for this model, and try again.")
    first = str(e).strip().splitlines()[0][:200] if str(e).strip() else type(e).__name__
    return f"Something went wrong: {first}. (Details are in Settings → Backend log.)"


def ckpt_problem(e):
    """An old .ckpt that newer PyTorch won't open: point to the converter instead of "Weights only load failed…"."""
    t = f"{type(e).__name__}: {e}"
    if "Weights only load failed" in t or ("weights_only" in t and "Unsupported global" in t):
        return ("This model is an older .ckpt file that newer PyTorch won't open directly. Make a .safetensors copy in "
                "Tools → Convert → Old .ckpt files… (it reads the file safely and leaves the .ckpt as it is), then pick the copy.")
    return None


def RATE_LIMITED(text):
    """Hugging Face said "429 Too Many Requests": it limits how many files one address may fetch in a short time."""
    return "429" in text and ("Too Many Requests" in text or "huggingface" in text.lower()) or "Too Many Requests" in text


def rate_limit_message():
    return ("Hugging Face is limiting downloads from this Mac right now (too many requests in a short time: “429”). "
            "Nothing is wrong with the app or your internet. Wait a few minutes and try again"
            + ("." if os.environ.get("HF_TOKEN") else ", or save a free Hugging Face access token in Settings → Models: "
               "signed-in downloads are allowed far more requests."))


def download_problem(e):
    """A one-time download that couldn't happen (no internet, huggingface.co unreachable): a plain message instead of
    "OSError: … does not appear to have a file named config.json" / "Can't load image processor…"."""
    seen, text = set(), []
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        text.append(f"{type(e).__name__}: {e}")
        e = e.__cause__ or e.__context__
    t = " ".join(text)
    offline = any(w in t for w in ("Could not resolve host", "nodename nor servname", "ConnectError", "ConnectionError",
                                   "LocalEntryNotFoundError", "OfflineModeIsEnabled", "Network is unreachable"))
    missing = any(w in t for w in ("does not appear to have a file named", "Can't load image processor",
                                   "Can't load the configuration", "Can't load tokenizer"))
    if RATE_LIMITED(t):
        return rate_limit_message()
    gone = any(w in t for w in ("404", "Entry Not Found", "EntryNotFoundError", "RepositoryNotFoundError"))
    if gone and not any(w in t for w in ("Could not resolve host", "nodename nor servname", "Network is unreachable")):
        # the Mac reached Hugging Face, but the file isn't there (renamed or removed by its publisher)
        return ("A file this needs wasn't found on Hugging Face (the publisher may have renamed or removed it), so it "
                "couldn't be downloaded. Your internet connection is fine. Try another option for now, and tell us on "
                "Discord or GitHub so the app can be updated; details are in Settings → Backend log.")
    if offline or missing:
        return ("This needs a one-time download from Hugging Face, and your Mac couldn't reach huggingface.co. "
                "Check the internet connection (and that Strict offline is off in Settings → Privacy), then try again. "
                "After that it works offline.")
    return None


def keep_mask(a):
    """🛡 “Keep what I painted, change the rest”: the painted / selected area turned round, so every job that reads a
    mask (Edit with words, Redraw, inpaint…) changes everything except it. Returns the job's args (changed in place)."""
    if not (a.get("mask_keep") and isinstance(a.get("mask"), str) and a["mask"]):
        return a
    import base64
    import io
    from PIL import Image, ImageOps
    import detailer
    from engine import UserError
    src = a.get("init_image") or a.get("path")
    try:
        size = Image.open(src).size if src and os.path.exists(str(src)) else None
    except Exception:
        size = None
    raw = a["mask"]
    if size is None:
        im = Image.open(io.BytesIO(base64.b64decode(raw.split(",", 1)[1]))) if raw.startswith("data:") else Image.open(raw)
        size = im.size
    m = ImageOps.invert(detailer.decode_mask(raw, size).convert("L"))
    if not m.getbbox():
        raise UserError("🛡 Everything is kept: paint or select only what must stay as it is, and the rest changes.")
    buf = io.BytesIO()
    m.save(buf, "PNG")
    a["mask"] = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    a["mask_kept"] = True
    return a


def run_job(kind, a):
    sfw_check(kind, a)
    keep_mask(a)
    if kind == "convert_tdict":
        return convert_tdict_job(a, jobs.running["id"] if jobs.running else None)
    eng = engine()
    if kind == "downloads_move":
        def prog(done, total, msg):
            eng.emit({"type": "progress", "image": 1, "images": 1, "step": int(done / 1e6), "steps": int(total / 1e6)})
            eng.emit({"type": "status", "msg": msg})
        return move_downloads(a, prog)
    if kind == "model_download":
        return eng.download_model(a.get("model"), remake=bool(a.get("remake")))
    if kind == "vae_fix_get":  # 🧽 / 🔬 the decoder that goes with a model, asked at its Download (📦 Models)
        return eng.download_vae_fix(a.get("family"))
    if kind == "model_check":
        return eng.check_model(a.get("model"), force=bool(a.get("force")))
    if kind == "model_redownload":
        return eng.redownload_model(a.get("model"), a.get("blobs") or [])
    if kind == "pc_setup":  # 🖥 PC: install the NVIDIA engine (PyTorch, ~3 GB) once
        import pc_setup  # (net: the module's own; importing it here made `net` local to all of run_job, and
        # ✨ Enhance → Set up and Unlimited-SVG's set-up stopped with "cannot access local variable 'net'")
        net.set_online(True)
        try:
            return pc_setup.install(eng.emit, eng.cancel_event)
        finally:
            net.set_online(False)
    if kind == "preload":
        return eng.preload(a, force=settings["force_load"], low_memory=settings["low_memory"])
    if kind == "nsfw_scan":
        return eng.nsfw_scan(a)
    if kind == "people_scan":
        return eng.people_scan(a)
    if kind == "lora_likeness":
        return eng.lora_likeness(a)
    if kind == "model_delete":
        return eng.delete_model(a)
    if kind == "store_move":
        return store_move(a, eng)
    if kind == "svg_setup":
        import svgmake
        from engine import UserError
        if net.strict:
            raise UserError("Strict offline mode is on (Settings → Privacy): turn it off to set up Unlimited-SVG.")
        was = net.is_online()
        net.set_online(True)
        try:
            return svgmake.setup(eng.emit, eng.cancel_event)
        except svgmake.SvgError as e:
            raise UserError(str(e))
        finally:
            net.set_online(was)
    if kind == "zeng_setup":
        import zengineer
        from engine import UserError
        if net.strict:
            raise UserError("Strict offline mode is on (Settings → Privacy): turn it off to set up Z-Engineer.")
        was = net.is_online()
        net.set_online(True)
        try:
            return zengineer.setup(str(a.get("id")), eng.emit, eng.cancel_event)
        except zengineer.ZengError as e:
            raise UserError(str(e))
        finally:
            net.set_online(was)
    if kind == "zeng_style_train":  # ✍️ Teach the writer my style: a small add-on trained on your prompts (no network)
        import zengineer
        from engine import UserError
        from postprocess import prompt_enhance as pe
        if eng._holds_model():
            eng.unload()  # (training needs the memory)
        try:
            return zengineer.style_train(str(a.get("id")), list(a.get("prompts") or []), pe.SYSTEM["natural"], eng.emit,
                                         eng.cancel_event)
        except zengineer.ZengError as e:
            raise UserError(str(e))
    if kind == "lora_hf_download":
        return lora_hf_job(a, eng)
    if kind == "civitai_download":
        return civitai_job(a, eng)
    if kind == "link_install":
        return link_install_job(a, eng)
    if kind == "file_add":
        return file_add_job(a, eng)
    if kind == "addon_install":
        return addon_install_job(a, eng)
    if kind == "addon_run":
        return addon_run_job(a, eng)
    if kind == "model_keep_local":
        return keep_local_job(a, eng)
    if kind == "model_keep":
        return model_keep_job(a, eng)
    if kind == "postprocess":
        return eng.postprocess(a, force=settings["force_load"])
    if kind == "labs_platos":
        return eng.labs_platos(a)
    if kind == "make_video":
        return eng.make_video(a)
    if kind == "interrogate":
        return eng.interrogate(a)
    if kind == "enhance_prompt":
        return eng.enhance_prompt(a)
    if kind == "fibo_caption":
        return eng.fibo_caption(a)
    if kind == "restore_folder":
        return eng.restore_folder(a)
    if kind == "plan_regions":
        return eng.plan_regions(a)
    if kind == "compare":
        return eng.compare(a, force=settings["force_load"], low_memory=settings["low_memory"])
    if kind == "train_lora":
        res = eng.train_lora(a)
        if a.get("small_copy") and isinstance(res, dict) and res.get("path"):  # 🗜 also a small copy, next to it
            try:
                import lora_merge
                rk = int(a.get("small_rank") or 4)
                p = Path(res["path"])
                eng.emit({"type": "status", "msg": f"🗜 Making a small copy (rank {rk})…"})
                small = lora_merge.shrink(p, p.with_name(f"{p.stem}_small_r{rk}.safetensors"), rank=rk)
                res["small"] = small
            except Exception as e:  # noqa: BLE001  (the LoRA itself is saved either way)
                res["small_error"] = str(e)
        return res
    if kind == "train_embedding":
        if os.path.realpath(str(a.get("folder"))) not in _train_folders:
            raise ValueError("Open the training folder in the Train tab first.")
        return eng.train_embedding(a)
    if kind == "lora_merge":
        return merge_loras(a, emit_progress=eng.emit)
    if kind == "lora_shrink":
        return shrink_lora(a, emit_progress=eng.emit)
    if kind == "train_autocaption":
        if os.path.realpath(str(a.get("folder"))) not in _train_folders:
            raise ValueError("Open the training folder in the Train tab first.")
        return eng.train_autocaption(a)
    if kind == "control_preview":
        return eng.control_preview(a)
    if kind == "relight":
        return eng.relight(a)
    if kind == "make3d":
        return eng.make3d(a)
    if kind == "heal":
        return eng.heal(a)
    if kind == "cutout":
        return eng.cutout(a)
    if kind == "harmonize":  # 🎯 Match colours (Tools)
        return eng.harmonize(a)
    if kind == "papercut":
        return eng.papercut(a)
    if kind == "gradient_map":  # 🌈 Gradient map (Tools, Image to image, Chain)
        return eng.gradient_map(a)
    if kind == "film":  # 🎞 Film look (Tools)
        return eng.film(a)
    if kind == "fx":  # ✨ Effects lab (Tools)
        return eng.fx(a)
    if kind == "find_text":
        return eng.find_text(a)
    if kind == "find_words":
        return eng.find_words(a)
    if kind == "chain_peel":  # 🔗🧅 Chain's Peel layer step (both parts into the Library)
        return eng.chain_peel(a)
    if kind == "chain_peel_layers":  # 🔗🧅 Chain's Peel step, All into layers (a .psd and each layer)
        return eng.chain_peel_layers(a)
    if kind == "chain_stack":  # 🔗🧩 Chain's Stack layers step
        return eng.chain_stack(a)
    if kind == "peel":
        return eng.peel(a)
    if kind == "peel_save":
        return eng.peel_save(a)
    if kind == "procreate_layers":
        return eng.procreate_layers(a)
    if kind == "vectorize":
        return eng.vectorize(a)
    if kind == "edit_words":
        return eng.edit_words(a)
    if kind == "faceswap_faces":
        return eng.faceswap_faces(a)
    if kind == "face_outlines":
        return eng.face_outlines(a)
    if kind == "snapback":
        return eng.snapback(a)
    if kind == "faceswap":
        return eng.faceswap(a)
    if kind == "faceswap_files":
        return eng.faceswap_files(a)
    if kind == "depth_mask":
        return eng.depth_mask(a)
    if kind == "mockup_depth":
        return eng.mockup_depth(a)
    if kind == "depth_video":
        return eng.depth_video(a)
    if kind == "video_upscale":
        return eng.video_upscale(a)
    if kind == "depth_3d":
        return eng.depth_3d(a)
    if kind == "steppe_upscale":
        return eng.steppe_upscale(a)
    if kind == "tiled_upscale":
        return eng.tiled_upscale(a)
    if kind == "face_redraw":
        return eng.face_redraw(a)
    if kind == "find_hands":
        return eng.find_hands(a)
    if kind == "detail_upscale":  # ✨ Flow-DPO on by default: downloaded the first time (skipped offline)
        dpo = None
        if a.get("flow_dpo", True):
            try:
                dpo = lora_hf_job({"repo": "F16/z-image-turbo-flow-dpo", "file": "zit_fdpo_v1.safetensors"}, eng)["path"]
            except Exception as e:  # noqa: BLE001
                print("[detail] Flow-DPO skipped:", e, flush=True)
                eng.emit({"type": "status", "msg": "Flow-DPO couldn't be downloaded now: upscaling without it"})
        return eng.detail_upscale(a, flow_dpo=dpo)
    if kind == "quantize":
        r = eng.quantize_model(a)
        entry = {"id": "local:" + r["path"], "path": r["path"], "kind": "folder", "family": r["family"],
                 "class_name": None, "label": r["label"], "download_gb": r["gb"], "bits": r["bits"]}
        model_hub.LOCAL_MODELS[:] = [x for x in model_hub.LOCAL_MODELS if x.get("id") != entry["id"]] + [entry]
        library.set_setting("local_models", model_hub.LOCAL_MODELS)
        model_hub.invalidate()
        return dict(r, id=entry["id"])
    if kind == "ckpt_merge":
        import ckpt_merge
        from engine import UserError, Cancelled
        eng.unload()
        try:
            r = ckpt_merge.merge(a.get("a"), a.get("b"), float(a.get("multiplier", 0.5)), mode=a.get("mode") or "sum",
                                 c=a.get("c"), name=a.get("name"), emit=eng.emit, cancel_event=eng.cancel_event)
        except ValueError as e:
            raise UserError(str(e))
        except InterruptedError:
            raise Cancelled()
        model_hub.invalidate()
        return r
    if kind == "lora_base_find":  # Tools → Convert → LoRA → 🔍 Find it: which of your models it was made from
        import lora_extract
        from engine import UserError, Cancelled
        eng.unload()
        cands = [c for c in (a.get("candidates") or []) if isinstance(c, str) and os.path.isabs(c)][:80]
        folders = [f for f in (a.get("folders") or []) if isinstance(f, str) and os.path.isabs(f)][:8]
        if folders:  # 🔍 Scan a folder or drive: every full model in it (and its sub-folders)
            eng.emit({"type": "status", "msg": "Looking for models in " + ", ".join(os.path.basename(f.rstrip("/")) or f for f in folders) + "…"})
            found = lora_extract.models_in_folders(folders, family=a.get("family") or None)
            cands = list(dict.fromkeys(cands + found))
            if not found:
                eng.emit({"type": "status", "msg": "No full models of this type were found there"})
        if not cands:
            raise UserError("There are no other models of this type to compare with.")

        def progress(i, n, path):
            eng.emit({"type": "progress", "image": 1, "images": 1, "step": i + 1, "steps": n})
            eng.emit({"type": "status", "msg": f"Comparing with {os.path.basename(path)} ({i + 1} of {n})…"})
        try:
            ranked = lora_extract.find_base(a.get("model"), cands, progress, cancelled=eng.cancel_event.is_set)
        except ValueError as e:
            raise UserError(str(e))
        except InterruptedError:
            raise Cancelled()
        return {"ranked": ranked, "verdict": lora_extract.verdict(ranked), "compared": len(cands)}
    if kind == "lora_extract":  # Tools → Convert → Model → LoRA
        import lora_extract
        from engine import UserError, Cancelled
        eng.unload()
        try:
            r = lora_extract.extract(a.get("model"), a.get("base"), rank=int(a.get("rank") or 32), name=a.get("name"),
                                     text_encoder=a.get("text_encoder", True) is not False, emit=eng.emit,
                                     cancel_event=eng.cancel_event)
        except ValueError as e:
            raise UserError(str(e))
        except InterruptedError:
            raise Cancelled()
        return r
    if kind == "ckpt_convert":
        import ckpt_convert
        from engine import UserError
        eng.unload()  # an 8 GB Mac needs the memory to read a 2–7 GB checkpoint
        try:
            r = ckpt_convert.convert(a.get("path"), half=a.get("half", True), emit=eng.emit, cancel_event=eng.cancel_event)
        except ValueError as e:
            raise UserError(str(e))
        except InterruptedError:
            from engine import Cancelled
            raise Cancelled()
        model_hub.invalidate()
        return r
    if kind == "vae_get":
        import vaes
        from engine import UserError
        if net.strict:
            raise UserError("Strict offline mode is on (Settings → Privacy): turn it off to download the VAE.")
        return vaes.get_recommended(a.get("family"), emit=eng.emit)
    return eng.generate(a, force=settings["force_load"], low_memory=settings["low_memory"])


def tmp_cleanup(max_age_h=24):
    """The app's own working folder (~/.protoartstudio/tmp): take out what's older than a day. Pictures handed to
    the engines (Edit with words, Expand, Puppet warp…), mattes, Peel's layers, training work and old speed tests
    are left behind when a job is force-stopped or the app quits mid-job. Only this folder is touched; nothing of
    yours (pictures, models, LoRAs) lives in it."""
    import shutil
    root = Path(paths.HOME) / "tmp"
    if not root.is_dir():
        return 0
    cut = _t.time() - max_age_h * 3600
    freed = 0
    for p in list(root.iterdir()):
        try:
            if p.is_symlink():
                continue
            newest = p.stat().st_mtime
            if p.is_dir():
                for q in p.rglob("*"):
                    try:
                        newest = max(newest, q.stat().st_mtime)
                    except OSError:
                        pass
            if newest > cut:
                continue
            size = sum(q.stat().st_size for q in p.rglob("*") if q.is_file()) if p.is_dir() else p.stat().st_size
            shutil.rmtree(p) if p.is_dir() else p.unlink()
            freed += size
        except OSError:
            continue
    if freed > 50e6:
        log(f"tmp cleanup: freed {freed / 1e9:.1f} GB of old working files")
    return freed


IDLE_FREE_S = 10 * 60  # Macs under 16 GB: a model left loaded this long with nothing to do is let go


def idle_free():
    """Macs under 16 GB: after 10 minutes with nothing to do, let the loaded model go. Left in memory, macOS swaps it out
    while you use other apps, and the next picture then starts deep in swap (slower than loading it again)."""
    ram = _ram_gb()
    if not 0 < ram < 15.5:
        return
    while not jobs.closed:
        time.sleep(30)
        try:
            with jobs._cv:
                eng = _engine
                if eng is None or jobs.running or jobs._waiting or PAUSED.is_set() \
                        or time.time() - getattr(jobs, "last_active", time.time()) < IDLE_FREE_S:
                    continue
                holding = eng.pipe is not None or getattr(eng, "loaded_key", None) is not None \
                    or any(getattr(getattr(eng, w, None), "proc", None) is not None for w in ("mlx", "sdxl_mlx"))
                if not holding:
                    continue
                eng.unload()
                eng.drop_helpers()
                jobs.last_active = time.time()
            log("idle for 10 minutes: model let go to free memory")
            emit({"type": "model_unloaded", "why": "idle"})
        except Exception as e:  # noqa: BLE001
            log("idle free failed:", repr(e)[:200])


def main():
    threading.Thread(target=idle_free, daemon=True).start()  # small Macs: free memory when nothing is happening
    threading.Thread(target=tmp_cleanup, daemon=True).start()  # old working files (never your own files)
    make_default_type_folders()
    try:
        os.makedirs(embeddings.own_dir(), exist_ok=True)  # Settings → Embeddings: drop embedding files in here
    except OSError:
        pass
    threading.Thread(target=reader, daemon=True).start()
    emit({"type": "ready"})
    from engine import Cancelled, UserError
    while True:
        job = jobs.get()
        if job is None:
            break
        mid, kind, a = job["id"], job["cmd"], job["args"]
        eng = None
        try:
            eng = engine()
            with jobs._cv:  # a preload stopped by a new job while the engine was still starting (first job after launch)
                if job.get("stop"):
                    eng.cancel_event.set()
            eng.current_job = mid
            jobclock.start(mid, kind, a)  # ⏱ where this job's time goes (job_report at the end)
            eng._cut_describe = a.get("describe")  # ✂️ Smart cut-out: what to cut out
            try:  # 🧠 room in memory for this job (stops what it doesn't use when memory is short)
                memory.make_room(eng, kind)
            except Exception:  # noqa: BLE001
                log(traceback.format_exc())
            try:  # 💽 macOS writes memory it runs out of to the startup disk: almost full, everything slows and stalls
                low = memory.disk_low()
                if low is not None:
                    emit({"type": "disk_low", "free_gb": low, "job": mid})
            except Exception:  # noqa: BLE001
                log(traceback.format_exc())
            eng.output_format = ("jpeg" if settings["image_format"] == "jpeg" else "png",
                                 max(50, min(100, int(settings["jpeg_quality"] or 92))))
            eng.previews = bool(settings.get("previews", True))
            eng.texture_vae = settings.get("texture_vae", True) is not False
            try:  # ⚡ Fast vision (fastforks): Cut out, depth and Real-ESRGAN faster on the graphics chip
                import fastvision
                fastvision.enabled = settings.get("fast_vision", True) is not False
            except Exception:  # noqa: BLE001
                pass
            eng.ultraflux_vae = settings.get("ultraflux_vae") is True
            eng.h3_full = settings.get("h3_full") is True  # 🧱 MiniMax-H3-Image from its 8-bit files (32 GB+ Macs)
            eng.h3_bf16 = settings.get("h3_bf16") is True  # 🧱🧱 MiniMax-H3-Image from its original BF16 files (64 GB+ Macs)
            eng.embed_meta = "none" if settings.get("embed_meta") == "none" else "details"
            eng.check_pictures = bool(settings.get("check_pictures") or settings.get("sfw_mode"))
            forced = bool(a.get("allow_download")) and not net.strict  # ⬇ "Download it now" in the app
            if forced:
                emit({"type": "status", "msg": "Downloading anything this needs from Hugging Face (first time only)…", "job": mid})
                net.set_online(True)
            try:
                data = run_job(kind, a)  # offline first: uses only what's already on this Mac
            except Cancelled:
                raise
            except Exception as first:
                if forced or kind in ("preload", "model_delete", "civitai_download") or not net.looks_like_missing_download(first):
                    raise  # a preload never downloads (and a forced download was already online)
                if net.strict:
                    raise UserError("This needs files that aren't on your Mac yet, and Strict offline mode is on. "
                                    "Turn it off in Settings → Privacy to allow the one-time download.")
                log("needs a download; retrying online:", first)
                emit({"type": "status", "msg": "Downloading files this needs from Hugging Face (first time only)…", "job": mid})
                net.set_online(True)
                try:
                    data = run_job(kind, a)
                finally:
                    net.set_online(False)
            emit({"type": "result", "id": mid, "data": data})
        except Cancelled:
            emit({"type": "error", "id": mid, "msg": "Stopped", "cancelled": True})
        except UserError as e:
            log(f"{kind}: {str(e)[:300]}")  # (said to you on screen; written here too, so a quiet failure can be traced)
            emit({"type": "error", "id": mid, "msg": str(e)})
        except Exception as e:
            log(traceback.format_exc())
            emit({"type": "error", "id": mid, "msg": friendly_error(e)})  # say what to do, in plain words
        finally:
            if forced:
                net.set_online(False)
            try:
                rep = jobclock.finish()
                if rep and rep.get("total", 0) >= 3 and (rep.get("steps") or rep.get("load")):
                    emit(dict(rep, type="job_report", job=mid))
            except Exception:  # noqa: BLE001
                log(traceback.format_exc())
            if eng is not None:
                eng.current_job = None
                try:
                    getattr(eng, "release_memory", lambda: None)()
                except Exception:
                    log(traceback.format_exc())  # never let cleanup stop the queue
            jobs.done()
            if not jobs.busy():
                emit({"type": "status", "msg": "Idle"})


if __name__ == "__main__":
    main()

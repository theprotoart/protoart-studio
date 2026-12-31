"""Add new base models from Hugging Face as they're released.

Paste a model id ("owner/name"), a link to it, or a link to a single .safetensors checkpoint.
We read only small files (model_index.json / the safetensors header) to work out what kind of
model it is and how big the download will be; the real download happens the first time you
generate with it.
"""
import json
import re

FAMILY_BY_PIPELINE = {
    "StableDiffusionPipeline": "sd15",
    "StableDiffusionXLPipeline": "sdxl",
    "ErnieImagePipeline": "ernie",
}
FAMILY_LABEL = {"sd15": "SD 1.5", "sdxl": "SDXL", "ernie": "ERNIE", "other": "Other", "flux2": "FLUX.2 Klein",
                "zimage": "Z-Image", "qwen21": "Qwen-Image 2.1", "moss": "MOSS-Image", "krea2": "Krea 2", "ideogram4": "Ideogram 4", "fast": "Fast engine model"}
DEFAULTS = {
    "sd15": {"width": 512, "height": 512, "steps": 25, "cfg": 7.0},
    "sdxl": {"width": 1024, "height": 1024, "steps": 30, "cfg": 6.0},
    "ernie": {"width": 1024, "height": 1024, "steps": 8, "cfg": 1.0},
    "other": {"width": 1024, "height": 1024, "steps": 28, "cfg": 4.5},
    "flux2": {"width": 1024, "height": 1024, "steps": 4, "cfg": 1.0},
    "moss": {"width": 1024, "height": 1024, "steps": 30, "cfg": 3.0},
    "zimage": {"width": 1024, "height": 1024, "steps": 9, "cfg": 1.0},
    "qwen21": {"width": 1024, "height": 1024, "steps": 40, "cfg": 4.0},
    "krea2": {"width": 1024, "height": 1024, "steps": 8, "cfg": 1.0},
    "ideogram4": {"width": 1024, "height": 1024, "steps": 20, "cfg": 7.0},
    "fast": {"width": 1024, "height": 1024, "steps": 20, "cfg": 3.5},
}

# ⚡ Fast-engine (MLX) conversions on Hugging Face, recognised by their name (most specific first):
# (words in the repo name, mflux model name, family, steps, cfg). New models the fast engine learns can be added
# here, or by anyone in ~/.protoartstudio/fast_models.json (see fast_file_models below) without an app update.
FAST_ALIASES = [
    (("klein", "9b"), "flux2-klein-9b", "flux2", 4, 1.0),
    (("klein", "4b"), "flux2-klein-4b", "flux2", 4, 1.0),
    (("z-image", "turbo"), "z-image-turbo", "zimage", 9, 1.0),
    (("z-image",), "z-image", "zimage", 28, 4.0),
    (("qwen-image-2", "turbo"), "qwen-image-2.1-turbo", "qwen21", 8, 1.0),
    (("qwen-image-2",), "qwen-image-2.1", "qwen21", 40, 4.0),
    (("krea-2", "raw"), "krea-2-raw", "krea2", 28, 4.0),
    (("krea-2",), "krea-2", "krea2", 8, 1.0),
    (("ideogram-4",), "ideogram-4-fp8", "ideogram4", 20, 7.0),
]
_CLASS_RE = re.compile(r"^mflux(\.[A-Za-z_]\w*)+:[A-Za-z_]\w*$")  # only classes from the fast engine's own package


def fast_alias(repo):
    name = repo.lower().replace("_", "-").replace(".", "-")
    for words, alias, family, steps, cfg in FAST_ALIASES:
        if all(w.replace(".", "-") in name for w in words):
            return alias, family, steps, cfg
    return None


def _looks_mflux(repo, files):
    """A fast-engine (mflux) copy: its parts are numbered files (transformer/0.safetensors…) or it says mflux. Other
    repos with the same model's name (a ComfyUI file, GGUF files, a diffusers folder of a fine-tune, like
    Qwen-Image-2.1-Uncensored-Omni-Quantized) aren't: their files are listed one by one, and a Qwen-Image 2.1 or
    FLUX.2 Klein picture model among them becomes your own file (made into a 4-bit copy on first use)."""
    if "mflux" in repo.lower():
        return True
    return any(re.search(r"(^|/)\d+\.safetensors$", n) for n in files)


def fast_file_models(path):
    """Your own list of fast-engine models (a JSON file you write; nothing is downloaded until you pick one):
    [{"repo": "owner/some-model-mflux-q4", "mlx_base": "<mflux model name>", "label": "…", "min_ram_gb": 16,
      "steps": 8, "cfg": 1.0, "revision": "<optional commit>", "mlx_class": "mflux.models.x.y:Class (only for a
      kind of model this app doesn't know yet)"}]. Bad entries are skipped and reported in the log."""
    out = {}
    try:
        with open(path) as f:
            items = json.load(f)
    except FileNotFoundError:
        return out
    except Exception as e:
        print(f"[models] {path} couldn't be read: {e}", flush=True)
        return out
    for it in items if isinstance(items, list) else []:
        try:
            repo = str(it["repo"]).strip()
            if not re.match(r"^[\w.-]+/[\w.-]+$", repo):
                raise ValueError("repo should look like owner/name")
            guess = fast_alias(repo)
            base = str(it.get("mlx_base") or (guess and guess[0]) or "").strip()
            if not re.match(r"^[\w.-]+$", base):
                raise ValueError("mlx_base (the fast engine's name for the model) is missing")
            cls = it.get("mlx_class")
            if cls and not _CLASS_RE.match(str(cls)):
                raise ValueError("mlx_class must be mflux.<module path>:<Class>")
            family = it.get("family") if it.get("family") in DEFAULTS else (guess[1] if guess else "fast")
            if family == "fast" and not cls:
                raise ValueError("a kind of model this app doesn't know needs mlx_class")
            d = dict(DEFAULTS[family])
            if guess:
                d.update(steps=guess[2], cfg=guess[3])
            for k in ("steps", "cfg", "width", "height"):
                if isinstance(it.get(k), (int, float)) and it[k] > 0:
                    d[k] = it[k]
            gb = float(it.get("download_gb") or 0)
            mid = "fast:" + repo
            out[mid] = {
                "label": f"{it.get('label') or repo.split('/')[1]} · ⚡ fast engine (your list)", "family": family,
                "quant": "MLX", "engine": "mlx", "mlx_repo": repo, "mlx_revision": it.get("revision") or None,
                "mlx_base": base, **({"mlx_class": cls} if cls else {}),
                "download_gb": gb, "engine_gb": 1.5, "source": "fast_list",
                "min_ram_gb": int(it.get("min_ram_gb") or max(8, round(gb * 1.6))),
                "defaults": d, **({"license": str(it["license"])} if it.get("license") else {}),
            }
        except Exception as e:
            print(f"[models] skipped an entry in {path}: {e}", flush=True)
    return out

USER_MODELS = []  # set by the backend from the saved setting "user_models"


def parse_source(text):
    """-> (repo_id, filename or None)"""
    t = (text or "").strip()
    t = re.sub(r"^(?:https?://)?(www\.)?huggingface\.co/", "", t)
    t = t.split("?")[0].split("#")[0].strip("/")
    from urllib.parse import unquote
    t = unquote(t)  # (a link copied from the browser has %20 for each space in the file name)
    m = re.match(r"^([\w.-]+/[\w.-]+)/(?:blob|resolve)/[^/]+/(.+)$", t)
    if m:
        return m.group(1), m.group(2)
    parts = t.split("/")
    if len(parts) >= 3 and parts[-1].endswith((".safetensors", ".ckpt")):
        return "/".join(parts[:2]), "/".join(parts[2:])
    if len(parts) == 2 and all(re.match(r"^[\w.-]+$", p) for p in parts):
        return t, None
    raise ValueError("Paste a Hugging Face model id like 'owner/model-name', or a link to the model page.")


def model_id_for(repo, filename=None):
    return "hf:" + repo + (":" + filename if filename else "")


def _family_from_keys(keys):
    import moss_ckpt
    if moss_ckpt.is_moss_keys(keys):  # (before SD 1.5: ComfyUI's MOSS-Image files use "model.diffusion_model." too)
        return "moss"
    joined = "\n".join(keys)
    if "conditioner.embedders.1" in joined:
        return "sdxl"
    if "model.diffusion_model.input_blocks." in joined or ("model.diffusion_model." in joined and "input_blocks." in joined):
        return "sd15"  # (SD's own UNet layers: ComfyUI's Klein and Qwen-Image files use "model.diffusion_model." too)
    return None


def inspect(text):
    from huggingface_hub import HfApi, hf_hub_download
    repo, filename = parse_source(text)
    api = HfApi()
    try:
        info = api.model_info(repo, files_metadata=True)
    except Exception as e:
        msg = str(e)
        import net
        problem = net.hf_auth_problem(e, repo)
        if problem:
            raise ValueError(problem)
        if "404" in msg:
            raise ValueError(f"Couldn't find '{repo}' on Hugging Face.")
        raise ValueError(f"Couldn't reach Hugging Face: {msg[:200]}")
    files = {s.rfilename: (s.size or 0) for s in (info.siblings or [])}
    notes = []
    if filename:
        if filename not in files:
            raise ValueError(f"'{filename}' isn't in {repo}.")
        family = None
        try:
            keys = [k for k in _hf_header(repo, filename) if k != "__metadata__"]
            family = _family_from_keys(keys)
        except Exception:
            pass
        if family is None or family == "moss":
            # a LoRA, a FLUX.2 Klein / MOSS-Image file, a VAE, a text reader…: installed into the app's folder for it
            return _files_found(repo, {filename: files[filename]}, info)
        size = files[filename]
        class_name = None
        variant = None
    elif "model_index.json" not in files and fast_alias(repo) and _looks_mflux(repo, files):
        import sys, platform
        alias, family, steps, cfg = fast_alias(repo)
        size = sum(sz for n, sz in files.items() if n.endswith(".safetensors"))
        gb = round(size / 1e9, 1)
        label = repo.split("/")[1].replace("_", " ")
        notes.append(f"⚡ A fast-engine (MLX) version of {FAMILY_LABEL[family]} (“{alias}”).")
        if not (sys.platform == "darwin" and platform.machine() == "arm64"):
            notes.append("The fast engine needs a Mac with Apple Silicon.")
        if getattr(info, "gated", False):
            notes.append("This model is gated: accept its licence on huggingface.co first.")
        return {"id": "fast:" + repo, "repo": repo, "file": None, "family": family,
                "family_label": FAMILY_LABEL[family] + " · ⚡ fast engine", "class_name": None, "variant": None,
                "download_gb": gb, "label": label, "notes": notes, "engine": "mlx", "mlx_base": alias,
                "mlx_revision": getattr(info, "sha", None), "steps": steps, "cfg": cfg}
    else:
        if "model_index.json" not in files:
            if any(n.lower().endswith((".safetensors", ".gguf")) for n in files):
                return _files_found(repo, files, info)  # LoRAs, single-file models, readers: one by one
            raise ValueError(f"{repo} isn't a diffusers model (no model_index.json) and has no .safetensors files.")
        with open(hf_hub_download(repo, "model_index.json")) as f:
            index = json.load(f)
        class_name = index.get("_class_name", "")
        family = FAMILY_BY_PIPELINE.get(class_name, "other")
        variant = "fp16" if any(".fp16." in n for n in files) else None
        comps = [k for k, v in index.items() if not k.startswith("_") and isinstance(v, list) and v[0]]
        size = 0
        for name, sz in files.items():
            top = name.split("/")[0]
            if top not in comps or not name.endswith((".safetensors", ".gguf")):
                continue
            if variant and ".fp16." not in name and any(n.startswith(top + "/") and ".fp16." in n for n in files):
                continue  # skip the full-precision copy when an fp16 one exists
            size += sz
        if family == "other":
            notes.append(f"{class_name}: runs with the model's own sampler; LoRAs and Fast mode aren't available.")
    gb = round(size / 1e9, 1)
    if gb > 12:
        notes.append("Large model: on a Mac with 8–16 GB it may be very slow or not fit.")
    if getattr(info, "gated", False):
        import os
        notes.append("This model is gated: open its page on huggingface.co while signed in and accept its licence"
                     + ("." if os.environ.get("HF_TOKEN") else ", and save a Hugging Face access token below (free account)."))
    label = (filename.rsplit("/", 1)[-1].rsplit(".", 1)[0] if filename else repo.split("/")[1]).replace("_", " ")
    return {"id": model_id_for(repo, filename), "repo": repo, "file": filename, "family": family,
            "family_label": FAMILY_LABEL[family], "class_name": class_name, "variant": variant,
            "download_gb": gb, "label": label, "notes": notes}


def _hf_header(repo, filename):
    """A Hugging Face .safetensors file's list of layers, read without downloading it (only its header)."""
    from huggingface_hub import HfApi
    fm = HfApi().parse_safetensors_file_metadata(repo, filename)  # (get_safetensors_metadata is for a whole repo)
    header = {"__metadata__": dict(fm.metadata or {})}
    for k, t in fm.tensors.items():
        header[k] = {"dtype": t.dtype, "shape": list(t.shape)}
    return header


def _files_found(repo, files, info):
    """📥 A Hugging Face link to files the app adds one by one (not a whole model): what each is, and its folder."""
    import file_add
    rows, more = file_add.hf_files(repo, files, lambda n: _hf_header(repo, n))
    notes = []
    if more:
        notes.append(f"{more} more files aren't shown: paste the link to one file to add it.")
    if getattr(info, "gated", False):
        import os
        notes.append("This repo is gated: open its page on huggingface.co while signed in and accept its conditions"
                     + ("." if os.environ.get("HF_TOKEN") else ", and save a Hugging Face access token below (free account)."))
    return {"kind": "files", "id": "files:" + repo, "repo": repo, "files": rows, "notes": notes,
            "label": repo.split("/")[1].replace("_", " ")}


def to_spec(m):
    """Saved entry -> engine model spec."""
    family = m["family"]
    gb = float(m.get("download_gb") or 0)
    if m.get("engine") == "mlx":  # ⚡ a fast-engine conversion
        d = dict(DEFAULTS.get(family) or DEFAULTS["fast"])
        guess = fast_alias(m["repo"])
        if guess:
            d.update(steps=guess[2], cfg=guess[3])
        return {"label": f"{m.get('label') or m['repo']} · ⚡ fast engine (added)", "family": family, "quant": "MLX",
                "engine": "mlx", "mlx_repo": m["repo"], "mlx_revision": m.get("mlx_revision"),
                "mlx_base": m["mlx_base"], "download_gb": gb, "engine_gb": 1.5, "source": "hub",
                "min_ram_gb": max(8, round(gb * 1.6)), "defaults": d}
    spec = {
        "label": f"{m.get('label') or m['repo']} (added)", "family": family, "repo": m["repo"],
        "download_gb": gb, "min_ram_gb": max(8, round(gb * 1.3)), "quant": None, "source": "hub",
        "defaults": dict(m.get("defaults") or DEFAULTS[family]), "class_name": m.get("class_name"),
    }
    if m.get("file"):
        spec["hub_file"] = m["file"]
    if m.get("variant"):
        spec["variant"] = m["variant"]
    return spec


# ------------------------------------------------------------------ models from your own files (offline)
MODEL_FLAVOR = {}   # saved setting "model_flavors": model id -> "pony" / "illustrious" / "noobai" you picked (SDXL)
MODEL_FAMILY = {}   # saved setting "model_families": model id -> "sd15"/"sdxl" you picked for a model file
LOCAL_MODELS = []   # saved setting "local_models": files or diffusers folders you added
MODEL_DIRS = []     # saved setting "model_dirs": folders scanned for checkpoints
_scan_cache = {}
_dirs_result = {"key": None, "at": 0.0, "found": []}  # whole-scan result, reused for a few seconds
_folder_cache = {}


def invalidate():
    """Call after the watched folders or added models change."""
    _dirs_result["key"] = None


def _safetensors_keys(path):
    import struct
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n <= 0 or n > 200_000_000:
            raise ValueError("not a safetensors file")
        header = json.loads(f.read(n))
    return [k for k in header if k != "__metadata__"], header.get("__metadata__") or {}


def is_inpaint_header(header):
    """An inpainting checkpoint: its first layer takes 9 channels (picture + mask + masked picture), not 4.
    It can only fill in painted areas, so it belongs to Inpaint / Expand, not Create."""
    for k in ("model.diffusion_model.input_blocks.0.0.weight", "conv_in.weight"):
        shape = (header.get(k) or {}).get("shape") if isinstance(header.get(k), dict) else None
        if shape and len(shape) == 4:
            return shape[1] == 9
    return False


def is_inpaint_file(path):
    import struct
    try:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            if n <= 0 or n > 200_000_000:
                return False
            return is_inpaint_header(json.loads(f.read(n)))
    except (OSError, ValueError):
        return False


def inspect_local(path):
    """Work out what a file or folder on this Mac is. No internet."""
    from pathlib import Path
    p = Path(path)
    if p.is_dir():
        idx = p / "model_index.json"
        if not idx.is_file():
            raise ValueError(f"{p.name} isn't a diffusers model folder (it has no model_index.json).")
        class_name = json.loads(idx.read_text()).get("_class_name", "")
        family = FAMILY_BY_PIPELINE.get(class_name, "other")
        ck = (str(p), idx.stat().st_mtime)
        size = _folder_cache.get(ck)
        if size is None:  # adding up a big folder is slow: remember it until model_index.json changes
            size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and f.suffix in (".safetensors", ".bin", ".gguf"))
            _folder_cache[ck] = size
        notes = [] if family != "other" else [f"{class_name}: runs with the model's own sampler; LoRAs and Fast mode aren't available."]
        return {"id": "local:" + str(p), "path": str(p), "kind": "folder", "family": family,
                "family_label": FAMILY_LABEL[family], "class_name": class_name, "label": p.name,
                "download_gb": round(size / 1e9, 1), "notes": notes}
    if not p.is_file():
        raise ValueError(f"Can't find {path}.")
    suffix = p.suffix.lower()
    notes = []
    if suffix == ".safetensors":
        keys, meta = _safetensors_keys(p)
        if any(m in k.lower() for k in keys for m in ("lora_up", "lora_down", "lora_a", "lora_b")):
            raise ValueError(f"{p.name} is a LoRA, not a base model. Add its folder under LoRA folders instead.")
        family = _family_from_keys(keys)
        klein = None
        qwen = None
        if family is None:
            import klein_ckpt  # 🧩 a FLUX.2 Klein 4B / 9B checkpoint: made into a fast-engine 4-bit copy on first use
            klein = klein_ckpt.detect_file(p)
            family = "flux2" if klein else None
        if family is None:
            import qwen21_ckpt  # 🧩 a Qwen-Image 2.1 picture model (a fine-tune): the same, from Qwen-Image 2.1's copy
            qwen = qwen21_ckpt.detect_path(p)
            if qwen and qwen.get("unreadable"):
                raise ValueError(f"{p.name}: a Qwen-Image 2.1 model, but {qwen['unreadable']}.")
            family = "qwen21" if qwen else None
        if family is None:
            raise ValueError(f"{p.name}: only SD 1.5, SDXL, MOSS-Image, FLUX.2 Klein and Qwen-Image 2.1 single-file "
                             "checkpoints can be added as files. For other model types, add the model's folder (the one "
                             "with model_index.json).")
    elif suffix == ".gguf":
        import qwen21_ckpt
        raise ValueError(qwen21_ckpt.gguf_note(p) or f"{p.name}: GGUF picture models can't be read here; use a "
                         ".safetensors checkpoint.")
    elif suffix == ".ckpt":
        family = "sdxl" if p.stat().st_size > 5e9 else "sd15"
        notes.append("Older .ckpt format: guessed the type from its size. .safetensors files are safer and load faster.")
    else:
        raise ValueError("Pick a .safetensors or .ckpt checkpoint, or a diffusers model folder.")
    out = {"id": "local:" + str(p), "path": str(p), "kind": "file", "family": family,
           "family_label": FAMILY_LABEL[family], "class_name": None,
           "label": p.stem.replace("_", " "), "download_gb": round(p.stat().st_size / 1e9, 1), "notes": notes}
    if suffix == ".safetensors" and family == "flux2" and klein:
        out.update(klein=klein["size"], klein_dtype=klein["dtype"])
        return out
    if suffix == ".safetensors" and family == "qwen21" and qwen:
        out.update(qwen21_own=True, qwen21_dtype=qwen["dtype"])
        return out
    if suffix == ".safetensors" and is_inpaint_file(p):
        out["inpaint"] = True
        notes.append("An inpainting model: used by Image to image → Inpaint and Expand (not Create).")
    return out


def inspect_any(path):
    """Like inspect_local, but a plain folder (not a diffusers model) is searched for models inside it.
    -> (found list, notes list). Raises ValueError with a friendly message when nothing usable is there."""
    from pathlib import Path
    p = Path(path)
    if not p.is_dir() or (p / "model_index.json").is_file():
        return [inspect_local(p)], []
    found, notes, seen = [], [], set()
    for idx in list(p.glob("*/model_index.json")) + list(p.glob("*/*/model_index.json")):
        try:
            found.append(inspect_local(idx.parent))
            seen.add(idx.parent)
        except Exception:
            pass
    skipped_small = 0
    for f in sorted(list(p.rglob("*.safetensors")) + list(p.rglob("*.ckpt"))):
        if f.name.startswith("._") or any(parent in seen for parent in f.parents):
            continue
        try:
            if f.stat().st_size < 1.5e9:
                skipped_small += 1  # LoRAs, embeddings, VAEs: not base models
                continue
            found.append(inspect_local(f))
        except Exception:
            pass
    tdicts = [f for f in p.rglob("*.tdict")]
    if tdicts:
        notes.append(f"{len(tdicts)} DiffusionBee file(s) (.tdict) in {p.name}: add this folder under Settings → "
                     "LoRA folders (or watch it as a models folder) and they show up: LoRAs in the LoRA list, "
                     "models as “(DiffusionBee)”.")
    if skipped_small and not found:
        notes.append(f"{skipped_small} smaller file(s) look like LoRAs or embeddings: add their folder under LoRA folders instead.")
    if not found:
        if notes:
            raise ValueError(" ".join(notes))
        raise ValueError(f"No base models found in {p.name} (looked for .safetensors / .ckpt checkpoints over 1.5 GB "
                         "and diffusers model folders).")
    return found, notes


import threading as _threading
_scan_lock = _threading.Lock()
STALE_OK_S = 600  # 📂 a scan up to 10 minutes old is given at once (and redone in the background)


def scan_model_dirs():
    """Checkpoints (.safetensors over 1.5 GB that aren't LoRAs) and diffusers folders inside MODEL_DIRS.
    The model list is asked for often, so a scan is reused for 10 seconds (walking big folders is slow)."""
    import threading
    import time
    key = tuple(MODEL_DIRS)
    age = time.time() - _dirs_result["at"]
    if _dirs_result["key"] == key and age < 10:
        return list(_dirs_result["found"])
    if _dirs_result["key"] == key and age < STALE_OK_S:
        # (an older scan, given now, while a new one runs in the background: a folder on an external drive took 3-6 s
        # to walk, and every size / model change in Create (estimate) waited for it)
        if _scan_lock.acquire(blocking=False):
            def again():
                try:
                    _dirs_result.update(key=key, at=time.time(), found=_scan_dirs())
                finally:
                    _scan_lock.release()
            threading.Thread(target=again, daemon=True).start()
        return list(_dirs_result["found"])
    with _scan_lock:
        if _dirs_result["key"] == key and time.time() - _dirs_result["at"] < 10:
            return list(_dirs_result["found"])
        found = _scan_dirs()
        _dirs_result.update(key=key, at=time.time(), found=found)
    return list(found)


_SCAN_DISK = {"loaded": False, "dirty": False}  # ⚡ the scan's findings kept on disk between runs (like the LoRA list)


def _scan_disk_file():
    try:
        import paths
        from pathlib import Path
        return Path(paths.HOME) / "model_scan_cache.json"
    except Exception:  # noqa: BLE001
        return None


def _scan_disk_load():
    """What earlier runs found in your model folders (path, modified time, size → the model): a checkpoint that hasn't
    changed isn't opened again when the app starts (on an external drive that took many seconds)."""
    if _SCAN_DISK["loaded"]:
        return
    _SCAN_DISK["loaded"] = True
    f = _scan_disk_file()
    try:
        if f and f.is_file():
            data = json.loads(f.read_text())
            if data.get("v") == 1:
                for k, v in (data.get("found") or {}).items():
                    path, mt, size = k.rsplit("|", 2)
                    _scan_cache.setdefault((path, float(mt), int(size)), v)
    except (OSError, ValueError):
        pass


def _scan_disk_save():
    if not _SCAN_DISK["dirty"]:
        return
    f = _scan_disk_file()
    if not f:
        return
    try:
        rows = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in _scan_cache.items() if len(k) == 3 and isinstance(k[0], str)}
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps({"v": 1, "found": rows}))
        tmp.replace(f)
        _SCAN_DISK["dirty"] = False
    except (OSError, TypeError, ValueError):
        pass


def _scan_dirs():
    from pathlib import Path
    _scan_disk_load()
    found = []
    has_index = {}  # (a folder holding a diffusers model: asked once per folder, not once per file in it)
    for d in MODEL_DIRS:
        root = Path(d)
        if not root.is_dir():
            continue
        for idx in list(root.glob("*/model_index.json")) + ([root / "model_index.json"] if (root / "model_index.json").exists() else []):
            try:
                found.append(inspect_local(idx.parent))
            except Exception:
                pass
        for f in root.rglob("*.safetensors"):
            if f.name.startswith("._"):
                continue
            pp = f.parent.parent
            if pp not in has_index:
                has_index[pp] = (pp / "model_index.json").exists()
            if has_index[pp]:
                continue
            # the app's own downloads (a Hugging Face cache inside the downloads folder) and one part of a model split
            # into several files (…-00001-of-00003) aren't models of yours: MOSS-Image Base's parts showed up as one
            if any(part.startswith("models--") for part in f.parts) or re.search(r"-\d{5}-of-\d{5}\.safetensors$", f.name):
                continue
            try:
                st = f.stat()
                if st.st_size < 1.5e9:
                    continue
                key = (str(f), st.st_mtime, st.st_size)
                if key not in _scan_cache:
                    try:
                        _scan_cache[key] = inspect_local(f)
                    except Exception:
                        _scan_cache[key] = None
                    _SCAN_DISK["dirty"] = True
                if _scan_cache[key]:
                    found.append(dict(_scan_cache[key], source_dir=str(root)))
            except OSError:
                continue
    _scan_disk_save()
    found += _klein_in_lora_dirs({f.get("path") for f in found})
    found += klein_readers()
    return found


def klein_readers():
    """🔤 Your own FLUX.2 Klein text readers (in the app's text_encoders folder): each is a model in the list, the
    ready-made Klein of its size with that reader (klein_te.py)."""
    from pathlib import Path
    out = []
    try:
        import paths
        root = Path(paths.TEXT_ENCODERS_DIR)
    except Exception:  # noqa: BLE001
        return out
    if not root.is_dir():
        return out
    for f in sorted(list(root.rglob("*.safetensors")) + list(root.rglob("*.gguf"))):
        try:
            if f.name.startswith("._"):
                continue
            st = f.stat()
            if st.st_size < 5e8:
                continue
            key = ("reader", str(f), st.st_mtime, st.st_size)
            if key not in _scan_cache:
                import klein_te
                info = klein_te.detect_file(f)
                _scan_cache[key] = {"id": "reader:" + str(f), "path": str(f), "kind": "reader", "family": "flux2",
                                    "family_label": FAMILY_LABEL["flux2"], "class_name": None, "klein": info["size"],
                                    "klein_te": str(f), "label": f.stem, "notes": [],
                                    "download_gb": round(st.st_size / 1e9, 1)} if info and info.get("size") else None
            if _scan_cache[key]:
                out.append(dict(_scan_cache[key], source_dir=str(root)))
        except (OSError, ValueError):
            continue
    return out


def _klein_in_lora_dirs(seen):
    """FLUX.2 Klein, Qwen-Image and MOSS-Image checkpoints kept in a LoRA folder (they're often saved there by mistake):
    listed as models too."""
    from pathlib import Path
    out = []
    try:
        import loras
        import paths
        dirs = [str(paths.LORAS_DIR)] + list(loras.EXTRA_DIRS)
    except Exception:  # noqa: BLE001
        return out
    for d in dict.fromkeys(dirs):
        root = Path(d)
        if not root.is_dir() or any(str(root).startswith(str(md)) for md in MODEL_DIRS):
            continue
        for f in root.rglob("*.safetensors"):
            try:
                if f.name.startswith("._") or str(f) in seen or f.stat().st_size < 3e9:
                    continue
                st = f.stat()
                key = ("klein", str(f), st.st_mtime, st.st_size)
                if key not in _scan_cache:
                    import klein_ckpt
                    import qwen21_ckpt
                    q = None if klein_ckpt.detect_file(f) else qwen21_ckpt.detect_path(f)
                    own = klein_ckpt.detect_file(f) or (q and not q.get("unreadable") and not re.search(r"-0000[2-9]-of-", f.name))
                    if not own:  # 🧩 a MOSS-Image checkpoint (Kromoss and other fine-tunes) kept with the LoRAs
                        import moss_ckpt
                        try:
                            own = moss_ckpt.is_moss_keys(moss_ckpt.read_header(f)[0])
                        except (OSError, ValueError):
                            own = False
                    _scan_cache[key] = inspect_local(f) if own else None
                if _scan_cache[key]:
                    out.append(dict(_scan_cache[key], source_dir=str(root)))
            except (OSError, ValueError):
                continue
    return out


def local_to_spec(m):
    family = m["family"]
    if m.get("kind") == "file" and str(m.get("path", "")).endswith(".safetensors"):  # (entries saved before these were kept)
        if family == "qwen21" and not m.get("qwen21_own"):
            m = dict(m, qwen21_own=True)
        elif family == "flux2" and not m.get("klein"):
            import klein_ckpt
            info = klein_ckpt.detect_file(m["path"])
            if info:
                m = dict(m, klein=info["size"])
    spec = {
        "label": f"{m.get('label') or m['path']} ({'your inpainting file' if m.get('inpaint') else 'your file'})",
        "family": family, "download_gb": 0, **({"inpaint": True} if m.get("inpaint") else {}),
        "min_ram_gb": max(8, round(float(m.get("download_gb") or 0) * 1.3)), "quant": None, "source": "local",
        "defaults": dict(DEFAULTS[family]), "class_name": m.get("class_name"),
    }
    if m.get("bits"):  # a smaller copy made in Tools → Quantize: its own label, and it fits in less memory
        spec["label"] = m.get("label") or spec["label"]
        spec["quant"] = f"{m['bits']}-bit"
        spec["min_ram_gb"] = 8
        spec["sdnq"] = True
    if family == "moss" and m.get("kind") != "folder":
        # 🧩 a single-file MOSS-Image checkpoint: converted once to the app's MOSS-Image format on first use, then run
        # like MOSS-Image (its prompt reader and picture decoder are MOSS-Image's own; moss_ckpt.py)
        import moss_ckpt
        turbo = moss_ckpt.turbo_name(m["path"])
        spec.update(label=f"{m.get('label') or m['path']} (your MOSS-Image file)", engine="mlx", moss=True,
                    moss_file=m["path"], file=m["path"], min_ram_gb=8, quant="8-bit MLX",
                    defaults={"width": 1024, "height": 1024, "steps": 8 if turbo else 30, "cfg": 1.0 if turbo else 5.0})
        return spec
    if m.get("klein_te"):
        # 🔤 your own text reader for FLUX.2 Klein: the ready-made Klein of its size, with that reader swapped in (its
        # fast-engine copy is made once, klein_te.py)
        size = m["klein"]
        spec.update(label=f"FLUX.2 Klein {size.upper()} · with reader {m.get('label') or m['path']}", engine="mlx",
                    klein_te=m["path"], klein_size=size, mlx_base=f"flux2-klein-{size}", mlx_repo="",
                    quant="Q4 MLX", download_gb=0, engine_gb=1.5, license="FLUX.2 Klein's (non-commercial for 9B); "
                    "the reader's as its maker says", min_ram_gb=16 if size == "9b" else 8,
                    low_memory_min_ram_gb=8 if size == "9b" else None,
                    defaults={"width": 1024, "height": 1024, "steps": 4, "cfg": 1.0})
        return spec
    if m.get("klein") and m.get("kind") != "folder":
        # 🧩 your FLUX.2 Klein checkpoint: on the fast engine, from its 4-bit copy (made once, klein_ckpt.py), with the
        # ready-made Klein's text reader and picture decoder
        import klein_ckpt
        size = m["klein"]
        base = klein_ckpt.looks_like_base(m["path"])
        spec.update(label=f"{m.get('label') or m['path']} (your FLUX.2 Klein {size.upper()} file)", engine="mlx",
                    klein_file=m["path"], klein_size=size, mlx_base=f"flux2-klein-{size}", mlx_repo="",
                    quant="Q4 MLX", download_gb=0, engine_gb=1.5, license="as its maker says (FLUX.2 Klein: non-commercial)",
                    min_ram_gb=16 if size == "9b" else 8, low_memory_min_ram_gb=8 if size == "9b" else None,
                    defaults={"width": 1024, "height": 1024, "steps": 28 if base else 4, "cfg": 3.5 if base else 1.0})
        return spec
    if m.get("qwen21_own") and m.get("kind") != "folder":
        # 🧩 your Qwen-Image 2.1 model: on the fast engine, from its 4-bit copy (made once, qwen21_ckpt.py), with the
        # ready-made Qwen-Image 2.1's text reader and picture decoder
        import qwen21_ckpt
        turbo = qwen21_ckpt.looks_turbo(m["path"])
        spec.update(label=f"{m.get('label') or m['path']} (your Qwen-Image 2.1 file)", engine="mlx",
                    qwen21_file=m["path"], mlx_base="qwen-image-2.1", mlx_repo="",
                    quant="Q4 MLX", download_gb=0, engine_gb=1.5, license="as its maker says (Qwen-Image 2.1: Qwen Research, non-commercial)",
                    min_ram_gb=24, low_memory_min_ram_gb=8,  # (as the ready-made copy: 8-16 GB Macs read the prompt on its own)
                    defaults={"width": 1024, "height": 1024, "steps": 8 if turbo else 40, "cfg": 1.0})
        return spec
    if m.get("kind") == "folder":
        spec["local_dir"] = m["path"]
    else:
        spec["file"] = m["path"]
        spec["low_memory_min_ram_gb"] = 8 if family == "sdxl" else None
    return spec

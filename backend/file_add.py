"""📥 Adding a file you have (dropped on the app's window, or linked on Hugging Face): what it is, and the app's
folder it belongs in.

  classify(header, name, size)  the kind of a .safetensors file from its list of layers (no weights read)
  check(path)                    the same for a file on this Mac (.safetensors, .gguf, .ckpt, workflows)
  add(path, store)               copies it into the app's folder for its kind; the file you dropped is only read

Kinds -> folders: LoRA -> loras, picture model (SD 1.5 / SDXL / MOSS-Image / FLUX.2 Klein) -> models, VAE -> vaes,
ControlNet -> controlnets, embedding -> embeddings, Klein text reader (Qwen3) -> text_encoders.
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

KIND_LABEL = {"lora": "LoRA", "model": "picture model", "vae": "VAE (picture decoder)", "controlnet": "ControlNet",
              "embedding": "embedding", "text_encoder": "text reader", "workflow": "workflow",
              "unknown": "unknown kind"}
STORE_OF = {"lora": "loras", "model": "models", "vae": "vaes", "controlnet": "controlnets", "embedding": "embeddings",
            "text_encoder": "text_encoders"}
# ComfyUI's folder names (in workflows and on Hugging Face) -> the app's
COMFY_DIR = {"loras": "loras", "models": "checkpoints", "vaes": "vae", "controlnets": "controlnet",
             "text_encoders": "text_encoders", "embeddings": "embeddings"}


def _family_label(fam):
    import model_hub
    return {"flux2": "FLUX.2", "flux": "FLUX.1", "flux3": "FLUX 3", "h3": "MiniMax-H3"}.get(fam) or \
        model_hub.FAMILY_LABEL.get(fam) or (fam or "")


def classify(header, name="", size=0):
    """header: the .safetensors header ({layer: {"dtype", "shape"}}, with "__metadata__").
    -> {"kind", "store", "family", "label", "note"} (store None: the app can't use it)."""
    import loras
    keys = [k for k in header if k != "__metadata__"]
    low = "\n".join(keys).lower()
    out = {"kind": "unknown", "store": None, "family": None, "note": ""}
    if any(m in low for m in loras.LORA_KEY_MARKERS) or re.search(r"lokr_w|hada_w|\.lora\.|oft_", low):
        fam = loras.detect_family(header, name)
        out.update(kind="lora", store="loras", family=None if fam == "unknown" else fam)
        if fam == "flux2" and size:
            out["note"] = "For FLUX.2 Klein: it's checked against 4B / 9B when you use it."
    else:
        try:
            import embeddings
            emb = embeddings.classify(header)
        except Exception:  # noqa: BLE001
            emb = None
        if emb:
            out.update(kind="embedding", store="embeddings", family=emb.get("family") if isinstance(emb, dict) else None)
    if out["kind"] == "unknown":
        import model_hub
        import klein_ckpt
        import klein_te
        fam = model_hub._family_from_keys(keys)
        klein = None if fam else klein_ckpt.detect(header)
        import qwen21_ckpt
        qwen = None if (fam or klein) else qwen21_ckpt.detect(header)
        if qwen and qwen.get("unreadable"):
            out.update(kind="model", store=None, family="qwen21", note=f"A Qwen-Image 2.1 model, but {qwen['unreadable']}.")
        elif qwen:
            out.update(kind="model", store="models", family="qwen21",
                       note="A Qwen-Image 2.1 picture model: a 4-bit copy for the fast engine is made the first time you "
                            "use it (it uses the ready-made Qwen-Image 2.1's text reader and decoder).")
        elif fam or klein:
            out.update(kind="model", store="models", family=fam or "flux2")
            dtypes = {str((v or {}).get("dtype")) for k, v in header.items() if k != "__metadata__"}
            if fam == "moss" and "I8" in dtypes:
                out.update(store=None, note="An int8 MOSS-Image copy, which the app can't read yet: use the bf16 one "
                                            "(…_bf16.safetensors).")
            if klein:
                out["klein"] = klein["size"]
                out["note"] = (f"A FLUX.2 Klein {klein['size'].upper()} picture model: a 4-bit copy for the fast "
                               "engine is made the first time you use it.")
        elif re.search(r"(?:^|\n)(?:first_stage_model\.|vae\.)?(?:decoder\.conv_in|decoder\.up_blocks|decoder\.up\.)", low) \
                and "encoder" in low and "diffusion_model" not in low and not re.search(r"double_blocks|transformer_blocks", low):
            conv_in = next((v.get("shape") for k, v in header.items() if k.endswith("decoder.conv_in.weight")), None)
            if conv_in and len(conv_in) == 4 and conv_in[1] == 32:
                out.update(kind="vae", store=None, family="flux2",
                           note="FLUX.2's own picture decoder: the app's FLUX.2 Klein models already have it.")
            else:
                out.update(kind="vae", store="vaes", note="Picked in Create → VAE for SD 1.5 / SDXL models.")
        elif re.search(r"(?:^|\n)(?:control_model\.|controlnet_|input_hint_block|controlnet_cond_embedding)", low) \
                or "controlnet_blocks" in low:
            out.update(kind="controlnet", store="controlnets")
        else:
            info = klein_te._from_header({k: (v or {}).get("shape") or [] for k, v in header.items() if k != "__metadata__"})
            if info and not re.search(r"double_blocks|transformer_blocks|diffusion_model", low):
                out.update(kind="text_encoder", store="text_encoders" if info["size"] else None, klein=info["size"])
                out["note"] = (f"A text reader for FLUX.2 Klein {info['size'].upper()} "
                               f"({klein_te.READER_NAME[info['size']]}): it shows in the model list as "
                               f"“FLUX.2 Klein {info['size'].upper()} · with this reader”." if info["size"] else
                               f"A text reader {info['hidden']} wide: it fits neither Klein 4B (2560) nor 9B (4096).")
            elif re.search(r"double_blocks|single_blocks|transformer_blocks|joint_blocks|diffusion_model", low):
                out["note"] = ("A picture model of a kind this app can't load from one file (it knows SD 1.5, SDXL, "
                               "MOSS-Image, FLUX.2 Klein and Qwen-Image 2.1 ones).")
    fam = out.get("family")
    out["label"] = KIND_LABEL[out["kind"]] + (f" · {_family_label(fam)}" if fam and out["kind"] != "embedding" else "")
    return out


def _gguf_check(p):
    import klein_te
    info = klein_te.detect_file(p)
    if info:
        if info["size"]:
            return {"kind": "text_encoder", "store": "text_encoders", "klein": info["size"], "family": None,
                    "label": f"text reader · FLUX.2 Klein {info['size'].upper()}",
                    "note": (f"A {klein_te.READER_NAME[info['size']]} text reader (llama.cpp file): it shows in the "
                             f"model list as “FLUX.2 Klein {info['size'].upper()} · with this reader”; its fast-engine "
                             "copy is made the first time you use it.")}
        return {"kind": "text_encoder", "store": None, "family": None, "label": "text reader",
                "note": f"A text reader {info['hidden']} wide: it fits neither Klein 4B (2560) nor 9B (4096)."}
    try:
        arch = klein_te.GGUF(p).arch()
    except (OSError, ValueError):
        arch = ""
    return {"kind": "unknown", "store": None, "family": None, "label": "GGUF file",
            "note": (f"A GGUF {arch} file: the app reads GGUF only for Klein text readers (Qwen3); GGUF picture "
                     "models aren't supported (use the .safetensors version).") if arch else "Not a GGUF file the app can read."}


def check(path):
    """A file on this Mac -> what it is and where it would go (no copying)."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"Can't find {p.name}.")
    size = p.stat().st_size
    suffix = p.suffix.lower()
    base = {"path": str(p), "name": p.name, "size_gb": round(size / 1e9, 2)}
    if suffix in (".json", ".zip"):
        return {**base, "kind": "workflow", "store": None, "family": None, "label": "workflow",
                "note": "Opens in Chain (ComfyUI workflows from Civitai and others)."}
    if suffix == ".gguf":
        r = _gguf_check(p)
    elif suffix == ".safetensors":
        import loras
        try:
            header = loras.read_safetensors_header(p)
        except (OSError, ValueError):
            raise ValueError(f"{p.name} isn't a readable .safetensors file (is it still downloading?).")
        r = classify(header, p.stem, size)
    elif suffix in (".ckpt", ".pt", ".pth", ".bin"):
        r = {"kind": "unknown", "store": None, "family": None, "label": "older format",
             "note": ("Older files can hold hidden code, so the app doesn't add them directly: turn an old model "
                      ".ckpt into .safetensors in Tools → 🔁 Convert first.")}
    else:
        r = {"kind": "unknown", "store": None, "family": None, "label": "not a model file",
             "note": "Drop .safetensors (LoRAs, models, VAEs, ControlNets), .gguf text readers, or workflows (.json / .zip)."}
    r.update(base)
    here = where_it_is(p, r.get("store"))
    if here:
        r["already"] = here
    return r


def _folders():
    import paths
    import loras
    return {"loras": [str(paths.LORAS_DIR)] + list(loras.EXTRA_DIRS), "models": [str(paths.MODELS_DIR)] + _model_dirs(),
            "vaes": [str(paths.VAE_DIR)], "controlnets": [str(paths.CONTROLNET_DIR)],
            "embeddings": [str(paths.EMBEDDINGS_DIR)], "text_encoders": [str(paths.TEXT_ENCODERS_DIR)]}


def _model_dirs():
    try:
        import model_hub
        return list(model_hub.MODEL_DIRS)
    except Exception:  # noqa: BLE001
        return []


def where_it_is(p, store=None):
    """The app folder for `store` (any, when None) this file is already in (or under), else None. (A text reader that
    was downloaded into a LoRA folder isn't "already in the app": the LoRA list doesn't use it.)"""
    rp = os.path.realpath(str(p))
    for st, dirs in _folders().items():
        if store and st != store:
            continue
        for d in dirs:
            rd = os.path.realpath(d)
            if rp.startswith(rd.rstrip(os.sep) + os.sep):
                return st
    return None


def dest_dir(store):
    import paths
    if store not in paths.STORE:
        raise ValueError(f"unknown folder {store}")
    return Path(getattr(paths, paths.STORE[store]))


def _copy(src, dst):
    """A copy that costs no space on the same APFS drive (a clone), else a normal copy."""
    part = dst.with_name(dst.name + ".part")
    if sys.platform == "darwin":
        r = subprocess.run(["/bin/cp", "-c", str(src), str(part)], capture_output=True)
        if r.returncode == 0:
            part.rename(dst)
            return "clone"
    shutil.copyfile(src, part)
    part.rename(dst)
    return "copy"


def add(path, store=None):
    """Copy a checked file into the app's folder for its kind. -> {"path", "store", "had"|"how"}."""
    r = check(path)
    store = store or r.get("store")
    if not store:
        raise ValueError(f"{r['name']}: {r.get('note') or 'the app has no place for this kind of file'}")
    if r.get("already"):
        return {"path": r["path"], "store": r["already"], "had": True}
    d = dest_dir(store)
    d.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^\w.\- ()+]+", "_", r["name"])
    final = d / name
    if final.exists():
        if final.stat().st_size == os.path.getsize(path):
            return {"path": str(final), "store": store, "had": True}
        final = d / f"{Path(name).stem} (2){Path(name).suffix}"
    how = _copy(Path(path), final)
    return {"path": str(final), "store": store, "how": how}


# ------------------------------------------------------------------------------------------ on Hugging Face
def hf_files(repo, files, header_of, limit=16):
    """The files of a Hugging Face repo that the app can add one by one (LoRAs, single-file models, readers).
    files: {name: size}; header_of(name) -> safetensors header dict (or raises). -> [row]"""
    rows = []
    cands = [n for n in files if n.lower().endswith((".safetensors", ".gguf")) and not n.split("/")[-1].startswith(".")]
    cands.sort(key=lambda n: (n.count("/"), n))
    for n in cands[:limit]:
        size = files[n] or 0
        row = {"name": n.split("/")[-1], "path_in_repo": n, "size_gb": round(size / 1e9, 2),
               "url": f"https://huggingface.co/{repo}/resolve/main/{quote(n)}"}
        if n.lower().endswith(".gguf"):
            low = n.lower()
            if "qwen3" in low or "qwen-3" in low:
                size_tag = "4b" if re.search(r"4b", low) else "9b" if re.search(r"8b", low) else None
                row.update(kind="text_encoder", store="text_encoders" if size_tag else None, klein=size_tag,
                           label="text reader" + (f" · FLUX.2 Klein {size_tag.upper()}" if size_tag else ""),
                           note="Checked again after it downloads.")
            else:
                row.update(kind="unknown", store=None, label="GGUF file",
                           note="GGUF picture models aren't supported (use the .safetensors version).")
        else:
            try:
                row.update(classify(header_of(n), n.split("/")[-1].rsplit(".", 1)[0], size))
            except Exception as e:  # noqa: BLE001
                row.update(kind="unknown", store=None, label="couldn't read", note=str(e)[:160])
        row["directory"] = COMFY_DIR.get(row.get("store") or "", "")
        rows.append(row)
    return rows, max(0, len(cands) - limit)

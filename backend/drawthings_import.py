"""🎨 From Draw Things: what's in Draw Things' models folder, and how to have the same here.

Draw Things keeps its models in its own format (.ckpt files that are SQLite databases of tensors under the names of its
own graph, often compressed to 5–8 bits by its own codecs), so they can't be loaded here as they are. This finds them,
reads Draw Things' own lists of what they are (custom.json for models you imported, custom_lora.json for LoRAs), and
for each one says what to do:
- a model of a kind this app has (SD 1.5, SDXL, FLUX.1, FLUX.2 Klein, FLUX 3, Z-Image, ERNIE, MOSS-Image, Qwen-Image,
  Krea 2, SeedVR2…): the app's own download of the same model (one click in 📦 Models), or, for a model you imported
  into Draw Things from a file, that original file added here;
- a LoRA: Draw Things exports LoRAs as .safetensors (its LoRA manager); that file drops straight in here;
- text readers, decoders, ControlNets and other helpers: the app has its own, so they aren't needed.
Only reads; nothing in Draw Things' folder is changed.
"""
import json
import os
import re
from pathlib import Path

DEFAULT_DIRS = ["~/Library/Containers/com.liuliu.draw-things/Data/Documents/Models"]

# Draw Things' model version (its ModelVersion raw values) -> this app's model type
VERSION_FAMILY = {
    "v1": "sd15", "sdxl_base_v0.9": "sdxl", "ssd_1b": "sdxl", "flux1": "flux", "flux2_4b": "flux2", "flux2_9b": "flux2",
    "flux2": "flux2", "flux3_5b": "flux3", "z_image": "zimage", "ernie_image": "ernie", "moss_image": "moss",
    "qwen_image_2.1": "qwen21", "krea_2": "krea2", "ideogram_4": "ideogram4", "ideogram_4.6": "ideogram4",
    "minimax_h3_image": "h3", "seedvr2_3b": "seedvr2", "seedvr2_7b": "seedvr2",
}
FAMILY_NAME = {"sd15": "SD 1.5", "sdxl": "SDXL", "flux": "FLUX.1", "flux2": "FLUX.2 Klein", "flux3": "FLUX 3",
               "zimage": "Z-Image", "ernie": "ERNIE-Image", "moss": "MOSS-Image", "qwen21": "Qwen-Image 2.1",
               "krea2": "Krea 2", "ideogram4": "Ideogram 4", "h3": "MiniMax-H3-Image", "seedvr2": "SeedVR2"}
# Draw Things' own catalogue files, by name: (pattern, family, this app's model id or None)
CATALOGUE = [
    (r"^sd_v1\.5_(?!inpainting)", "sd15", "sd15"), (r"^sd_v1\.4_", "sd15", "sd15"),
    (r"^sd_xl_base_1\.0", "sdxl", "sdxl_int8"), (r"^flux_1_schnell", "flux", "flux_schnell_mlx_q4"),
    (r"^flux_1_dev", "flux", "flux_dev_mlx_q8"), (r"^flux_1_fill", "flux", "flux_fill_mlx"),
    (r"^flux_2_klein_(base_)?4b", "flux2", "flux2_klein_mlx_q4"), (r"^flux_2_klein_(base_)?9b", "flux2", "flux2_klein9b_mlx_q4"),
    (r"^flux_3", "flux3", "flux3_klein_mlx_q4"), (r"^z_image_turbo", "zimage", "zimage_turbo_mlx_q4"),
    (r"^z_image_1", "zimage", None), (r"^ernie_image_turbo", "ernie", "ernie_turbo_mlx_q4"), (r"^ernie_image", "ernie", None),
    (r"^moss_image_sft", "moss", "moss_mlx"), (r"^moss_image_base", "moss", "moss_base_mlx"),
    (r"^qwen_image_2\.1.*turbo", "qwen21", "qwen21_turbo_mlx_q4"), (r"^qwen_image_2\.1", "qwen21", "qwen21_mlx_q4"),
    (r"^krea_2", "krea2", "krea2_turbo_mlx_q4"), (r"^ideogram_4", "ideogram4", "ideogram4_mlx_q4"),
    (r"^minimax_h3_image", "h3", "h3_image"), (r"^seedvr2", "seedvr2", None),
]
# helpers (not pictures models): the app has its own
HELPER = re.compile(r"(^|_)(clip|t5|umt5|qwen\d?(\.\d)?_\d+b|llama|vae|encoder|controlnet|ip_adapter|upscaler|realesrgan|"
                    r"esrgan|restoreformer|codeformer|gfpgan|face_|depth_|pose_|lama|siglip|eva02|mistral|gemma|ti_)", re.I)
LORA = re.compile(r"_lora(_|\.|$)", re.I)


def folders(extra=None):
    out = []
    for d in list(extra or []) + DEFAULT_DIRS:
        p = Path(os.path.expanduser(str(d)))
        if p.is_dir() and p not in out:
            out.append(p)
    return out


def _json(path):
    try:
        v = json.loads(Path(path).read_text())
        return v if isinstance(v, list) else []
    except (OSError, ValueError):
        return []


def _size_gb(p):
    try:
        return round(p.stat().st_size / 1e9, 2)
    except OSError:
        return 0.0


def scan(extra=None, catalogue=None):
    """-> {folders, items: [{file, name, kind ("model" | "lora" | "helper"), family, family_name, size_gb, imported,
    app_model (an id here, or None), action (what to do), note}], denied: [folders macOS didn't let us read]}.
    catalogue: {model id: label} of this app's models (for the "get it here" names)."""
    catalogue = catalogue or {}
    found, denied, seen = [], [], set()
    for root in folders(extra):
        try:
            files = sorted(root.glob("*.ckpt"))
        except PermissionError:
            denied.append(str(root))
            continue
        custom = {x.get("file"): x for x in _json(root / "custom.json") if isinstance(x, dict)}
        loras = {x.get("file"): x for x in _json(root / "custom_lora.json") if isinstance(x, dict)}
        for f in files:
            if f.name in seen or f.name.startswith("."):
                continue
            seen.add(f.name)
            spec = custom.get(f.name) or {}
            lspec = loras.get(f.name) or {}
            item = {"file": str(f), "name": spec.get("name") or lspec.get("name") or f.stem, "size_gb": _size_gb(f),
                    "imported": bool(spec or lspec), "family": None, "family_name": "", "app_model": None, "kind": "model",
                    "action": "", "note": ""}
            if lspec or LORA.search(f.name):
                fam = VERSION_FAMILY.get(str(lspec.get("version") or ""))
                item.update(kind="lora", family=fam, family_name=FAMILY_NAME.get(fam, ""),
                            action="export",
                            note=("In Draw Things, open the LoRA manager, pick this LoRA and Export it: the .safetensors it "
                                  "saves drops straight into this app (🏷 LoRAs) and works with "
                                  f"{FAMILY_NAME.get(fam, 'its model type')} here."))
            elif HELPER.search(f.stem) and not spec:
                item.update(kind="helper", action="none", note="A helper (text reader, decoder, ControlNet…): this app has its own.")
            else:
                fam = VERSION_FAMILY.get(str(spec.get("version") or ""))
                app_id = None
                for pat, pfam, pid in CATALOGUE:
                    if re.search(pat, f.name, re.I):
                        fam, app_id = fam or pfam, pid
                        break
                item.update(family=fam, family_name=FAMILY_NAME.get(fam, ""))
                if spec and fam:  # you imported it into Draw Things: its original file is what this app reads
                    item.update(action="original", note=(f"A {FAMILY_NAME[fam]} model you imported into Draw Things. Draw "
                                "Things keeps it in its own format; add the original .safetensors you imported (📦 Models "
                                "→ Add a file, or drop it on the window) and it works here too."))
                elif app_id:
                    item.update(app_model=app_id, action="download",
                                note=f"The same model is in this app: {catalogue.get(app_id) or app_id} (📦 Models).")
                elif fam:
                    item.update(action="original", note=f"A {FAMILY_NAME[fam]} model: add its .safetensors here (📦 Models → Add a file).")
                else:
                    item.update(action="none", note="A kind of model this app doesn't run (yet).")
            found.append(item)
    return {"folders": [str(p) for p in folders(extra)], "items": found, "denied": denied}

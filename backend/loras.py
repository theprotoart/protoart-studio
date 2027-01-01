"""Find LoRA files and work out which model family each one belongs to.

Reads only the small JSON header of each .safetensors file (no torch needed),
so scanning a folder of hundreds of LoRAs is instant.
"""
import json
import re
import struct
from pathlib import Path

import nsfw

# Every model type a LoRA can be made for. The app's "Fix a type" buttons and LoRA lists come from this list
# (bee_backend "lora_families"), so a new base model only needs adding here (and a label in FAMILY_LABEL in app.js).
FAMILIES = ("sd15", "sdxl", "flux", "flux2", "flux3", "ernie", "zimage", "qwen21", "krea2", "fibo2", "moss", "h3",
            "ideogram4")

# Words in a LoRA's metadata (modelspec.architecture, ss_base_model_version) or its file name that name the model it was
# trained for: the way a new model's LoRAs are recognised before anything else is known about them. Checked in order
# (more specific first); a new model needs only a line here (and its family in FAMILIES / the app's LORA_FAMILIES).
NAME_HINTS = (
    ("h3", ("minimaxh3", "minimax-h3", "minimax_h3", "minimax h3", "h3image", "h3-image", "h3_image")),
    ("ideogram4", ("ideogram4", "ideogram-4", "ideogram_4", "ideogram 4")),
    ("moss", ("moss-image", "moss_image", "mossimage", "moss")),
    ("zimage", ("z-image", "z_image", "zimage", "zit_", "zit-")),
    ("qwen21", ("qwen-image", "qwen_image", "qwenimage")),
    ("krea2", ("krea-2", "krea_2", "krea2")),
    ("fibo2", ("fibo-2", "fibo_2", "fibo2", "fibo")),
    ("flux3", ("flux3", "flux.3", "flux-3", "flux_3", "flux 3")),
    ("flux2", ("flux2", "flux.2", "flux-2", "flux_2", "klein")),
    ("ernie", ("ernie",)),
)


def hint_family(*texts):
    """The model family named in any of these texts (metadata values, file name), or None."""
    t = " ".join(str(x).lower() for x in texts if x)
    if not t:
        return None
    for fam, words in NAME_HINTS:
        if any(w in t for w in words):
            return fam
    return None


# SDXL "flavours": fine-tuned SDXL families that are used differently from plain SDXL
# (own quality tags; their LoRAs often don't mix well with other SDXL models).
FLAVORS = ("pony", "illustrious", "noobai")
_FLAVOR_HINTS = {
    "noobai": ("noobai", "noob ai", "noob xl", "noobxl", "nai xl", "noob"),
    "illustrious": ("illustrious", "illustriousxl", "ilxl", "il xl", "waiillustrious", "wai illustrious", "wainsfw"),
    "pony": ("pony", "ponyxl", "ponydiffusion", "pdxl", "autismmix", "autism mix", "score 9"),
}


def detect_flavor(*texts):
    """'pony', 'illustrious', 'noobai' or None, from names and metadata (file name, model name, base model)."""
    import re as _re
    text = " ".join(str(t) for t in texts if t).lower()
    text = _re.sub(r"[_\-.]+", " ", text)
    squashed = text.replace(" ", "")
    for flavor in ("noobai", "illustrious", "pony"):  # NoobAI is built on Illustrious: check it first
        for h in _FLAVOR_HINTS[flavor]:
            if (" " in h and h in text) or h in text.split() or (len(h) > 4 and h.replace(" ", "") in squashed):
                return flavor
    return None


def flavor_from_meta(meta, *names):
    meta = meta or {}
    return detect_flavor(*names, meta.get("ss_sd_model_name"), meta.get("ss_base_model_version"),
                         meta.get("modelspec.title"), meta.get("modelspec.architecture"), meta.get("ss_output_name"))


def read_safetensors_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n <= 0 or n > 100_000_000:
            raise ValueError("not a safetensors file")
        return json.loads(f.read(n))


ERNIE_SHAPE = re.compile(r"layers[._]\d+[._]mlp[._](?:gate_proj|up_proj|linear_fc[12])\b")
ZIMAGE_SHAPE = re.compile(r"(?:^|[._])(?:noise|context)_refiner[._]|layers[._]\d+[._]feed_forward[._]w[123]\b"
                          r"|layers[._]\d+[._]attention[._](?:to_q|to_k|to_v|to_out|qkv|out)\b")


def structure_family(joined):
    """ERNIE-Image or Z-Image, when the layer names say so (both are "diffusion_model.layers.N…" LoRAs, so the
    prefix alone can't tell them apart): ERNIE's feed-forward is mlp.gate_proj / up_proj / linear_fc2, Z-Image's is
    feed_forward.w1/w2/w3 with attention.to_q… and its noise / context refiners. None when neither shows."""
    if ERNIE_SHAPE.search(joined):
        return "ernie"
    if ZIMAGE_SHAPE.search(joined):
        return "zimage"
    return None


def detect_family(header, name=None):
    """The model family of a LoRA from its safetensors header (and, when its keys don't tell, its file name `name`):
    one of FAMILIES, or 'unknown'."""
    meta = header.get("__metadata__") or {}
    explicit = (meta.get("beestudio_family") or "").lower()
    if explicit in FAMILIES:
        return explicit
    base = (meta.get("ss_base_model_version") or meta.get("modelspec.architecture") or "").lower()
    if "xl" in base:
        return "sdxl"
    if base.startswith("sd_v1") or "v1" in base and "stable-diffusion" in base:
        return "sd15"
    named = hint_family(base)
    if named:
        return named
    if "flux" in base:
        return "flux"

    keys = [k for k in header if k != "__metadata__"]
    joined = "\n".join(keys)
    # FLUX 3 Image Klein: per-mode blocks (image / image_cond / txt), checked before FLUX.1/2 (it has single blocks too)
    if re.search(r"(?:^|[._])(?:content_)?mode_blocks[._]|txt_mode_blocks|image_cond|ref_time_in|target_timestep_embedder", joined):
        return "flux3"
    # FLUX: double/single stream blocks (Kohya "lora_unet_double_blocks_", diffusers "single_transformer_blocks")
    if any(m in joined for m in ("double_blocks", "single_blocks", "single_transformer_blocks", "context_embedder")):
        return _flux_generation(joined)
    sdxl_markers = (
        "lora_te2_", "text_encoder_2", "conditioner.embedders.1",
        "transformer_blocks_9", "transformer_blocks.9",  # SDXL mid/down blocks have 10 blocks
        "add_embedding", "label_emb",
    )
    if any(m in joined for m in sdxl_markers):
        return "sdxl"
    unet_markers = ("lora_unet_", "unet.", "input_blocks", "down_blocks", "mid_block")
    if any(m in joined for m in unet_markers):
        return "sd15"
    # MOSS-Image's picture model: layers.N.proj.(q|k|v|o|ffn_up_gate|ffn_down) (its own module names)
    if re.search(r"layers[._]\d+[._]proj[._](?:ffn_up_gate|ffn_down|q|k|v|o)\b", joined):
        return "moss"
    # MiniMax-H3-Image: blocks.N.attn.qkv_proj / out_proj, blocks.N.mlp.fc1 / fc2, and its token_refiner
    if re.search(r"(?:^|[._])token_refiner[._]blocks", joined) or (
            re.search(r"blocks[._]\d+[._]attn[._]qkv_proj", joined) and re.search(r"blocks[._]\d+[._]mlp[._]fc1", joined)):
        return "h3"
    shaped = structure_family(joined)
    if shaped:
        return shaped
    if any(k.startswith(("transformer.", "diffusion_model.", "lora_transformer_")) for k in keys):
        # a "diffusion_model." LoRA of a newer model: ERNIE unless its file name / title says which ("…-zimage-…")
        return hint_family(name, meta.get("modelspec.title"), meta.get("ss_output_name")) or "ernie"
    return hint_family(name, meta.get("modelspec.title"), meta.get("ss_output_name")) or "unknown"


def _flux_generation(joined):
    """FLUX.1 and FLUX.2 LoRAs use the same key names; the number of blocks tells them apart: FLUX.2 [klein] 4B has
    5 double + 20 single blocks, FLUX.1 has 19 + 38. A LoRA that only touches a few early blocks stays 'flux'."""
    import re
    dbl = [int(n) for n in re.findall(r"(?:double_blocks|(?<!single_)transformer_blocks)[._](\d+)", joined)]
    sgl = [int(n) for n in re.findall(r"single_(?:transformer_)?blocks[._](\d+)", joined)]
    if dbl and sgl and max(dbl) == 4 and 15 <= max(sgl) <= 19:
        return "flux2"
    return "flux"


EXTRA_DIRS = []  # more folders to look in (Settings -> LoRA folders), set by the backend
FOLDER_FAMILY = {}  # folder -> "sd15" / "sdxl" / "flux" / "ernie": every LoRA in it counts as that type
NAME_FAMILY = {}    # LoRA name -> type you picked for that one LoRA (wins over its folder and the file)
NAME_FLAVOR = {}    # LoRA name -> "pony" / "illustrious" / "noobai" you picked (an SDXL LoRA made for that kind)
_header_cache = {}  # path -> (mtime, size, family, is_lora, meta)
LORA_KEY_MARKERS = ("lora", "lokr", "hada", "oft_", "dora_scale")


def _file_info(p):
    st = p.stat()
    c = _header_cache.get(str(p))
    if c and c[0] == st.st_mtime and c[1] == st.st_size:
        return c[2], c[3], c[4], st
    try:
        header = read_safetensors_header(p)
        family = detect_family(header, p.stem)
        meta = header.get("__metadata__") or {}
        is_lora = any(m in k.lower() for k in header if k != "__metadata__" for m in LORA_KEY_MARKERS)
        if not is_lora:
            import embeddings
            if embeddings.classify(header):
                family = "embedding"  # a textual inversion: listed under Embeddings, not as a LoRA
    except Exception:
        family, meta, is_lora = "unknown", {}, False
    _header_cache[str(p)] = (st.st_mtime, st.st_size, family, is_lora, meta)
    return family, is_lora, meta, st


def clip_skip_from_meta(meta):
    """The CLIP skip a LoRA was trained with (Kohya writes ss_clip_skip), or None. Many anime-style
    SD 1.5 LoRAs were trained with 2 and look best with the same setting."""
    try:
        v = int(str((meta or {}).get("ss_clip_skip") or "").strip())
    except ValueError:
        return None
    return v if 1 < v <= 12 else None


# ⚡ what each LoRA file is, kept on disk between runs (path -> [mtime, size, row facts]): opening the app used to
# read every LoRA's header again (48–72 s on an 8 GB Mac with LoRAs on an external drive); now a file that hasn't
# changed costs one stat. Only the facts the list needs are kept, not the LoRA's whole metadata.
_ROW_CACHE = None
_ROW_DIRTY = False
ROW_CACHE_VERSION = 1


def _row_cache_file():
    try:
        import paths
        return Path(paths.HOME) / "lora_list_cache.json"
    except Exception:
        return None


def _row_cache():
    global _ROW_CACHE
    if _ROW_CACHE is None:
        _ROW_CACHE = {}
        f = _row_cache_file()
        try:
            if f and f.is_file():
                data = json.loads(f.read_text())
                if data.get("v") == ROW_CACHE_VERSION:
                    _ROW_CACHE = data.get("rows") or {}
        except (OSError, ValueError):
            _ROW_CACHE = {}
    return _ROW_CACHE


def save_row_cache():
    """Write the LoRA facts to disk (after a scan that learned something new)."""
    global _ROW_DIRTY
    if not _ROW_DIRTY:
        return
    f = _row_cache_file()
    if not f:
        return
    try:
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps({"v": ROW_CACHE_VERSION, "rows": _ROW_CACHE}))
        tmp.replace(f)
        _ROW_DIRTY = False
    except OSError:
        pass


def _row_facts(p, st):
    """The list's facts about one LoRA file: from the disk cache when the file hasn't changed, else its header."""
    global _ROW_DIRTY
    cache, key = _row_cache(), str(p)
    c = cache.get(key)
    if c and c[0] == st.st_mtime and c[1] == st.st_size:
        return c[2]
    family, is_lora, meta, _st = _file_info(p)
    facts = {"family": family, "is_lora": is_lora}
    if str(meta.get("beestudio_family") or "").lower() in FAMILIES:
        facts["family_own"] = True
    cs = clip_skip_from_meta(meta)
    if cs:
        facts["clip_skip"] = cs
    if family in ("sdxl", "unknown"):
        fl = flavor_from_meta(meta, p.stem)
        if fl:
            facts["flavor"] = fl
    if nsfw.name_flag(p.stem) or nsfw.meta_flag(meta):
        facts["nsfw_auto"] = True
    few = few_steps_of(p.stem) or few_steps_of(meta.get("source")) or few_steps_of(meta.get("ss_output_name"))
    if few:
        facts["few_steps"] = few
    cache[key] = [st.st_mtime, st.st_size, facts]
    _ROW_DIRTY = True
    return facts


def scan(lora_dir, only_loras=False):
    """only_loras: skip files that aren't LoRAs (for shared folders that also hold checkpoints)."""
    out = []
    d = Path(lora_dir)
    if not d.is_dir():
        return out
    for p in sorted(d.glob("**/*.safetensors")):
        if p.name.startswith("._"):
            continue  # macOS resource-fork files on external drives
        try:
            st = p.stat()
            facts = _row_facts(p, st)
        except OSError:
            continue
        family, is_lora = facts["family"], facts["is_lora"]
        if family == "embedding":
            continue  # Settings → Embeddings lists these
        if only_loras and (not is_lora or st.st_size > 2_500_000_000):
            continue
        row = {"name": p.stem, "file": str(p), "family": family, "size_mb": round(st.st_size / 1e6, 1),
               "added": added_time(st)}
        for k in ("family_own", "clip_skip", "flavor", "nsfw_auto", "few_steps"):  # (made here / trained CLIP skip / Pony… / NSFW / ⚡ turbo)
            if facts.get(k):
                row[k] = facts[k]
        if "few_steps" not in row and few_steps_of(p.stem):  # (a file read before this was looked for: by its name)
            row["few_steps"] = few_steps_of(p.stem)
        out.append(row)
    return out


_FEW = re.compile(r"(?<![0-9])(\d{1,2})[ _-]?steps?(?![a-z])", re.I)


def few_steps_of(text):
    """⚡ a few-step (turbo) LoRA's step count from its name or its file's notes ("moss_image_sft_4step_v2.0_rank1",
    "HaDeS-MOSS-Turbo-8steps-v1.0", "MOSS-Image-SFT-8-steps-dmd"), else None. 1–12 steps only."""
    m = _FEW.search(str(text or ""))
    if not m:
        return None
    n = int(m.group(1))
    return n if 1 <= n <= 12 else None


def added_time(st):
    """When the file arrived on this disk, for "Newest first". Copying, downloading or moving a file in sets its
    status-change time (st_ctime) even when the copy keeps the original's modified date, so the later of the two."""
    return int(max(st.st_mtime, st.st_ctime))


def folder_family(path):
    """The type you assigned to the LoRA folder this file is in (the deepest matching folder), or None."""
    best, fam = -1, None
    p = str(path)
    for d, f in FOLDER_FAMILY.items():
        if f in FAMILIES and (p == d or p.startswith(d.rstrip("/") + "/")) and len(d) > best:
            best, fam = len(d), f
    return fam


INTERNAL_LORAS = ("flux-outpaint-lora", "lynia z53tudg0j6st8xbx", "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16")  # fal's outpaint LoRA (↔ Expand uses it)


def _internal(row):
    name = str(row.get("name", "")).lower()
    path = str(row.get("file", "")).lower()
    if "models--visualinference--moss-image-sft-turbo-mlx" in path or "models--nynxz--moss-image" in path:
        return True  # MOSS-Image Turbo's own adapters (turbo_student, destripe): always on already, not yours to add
    return name in INTERNAL_LORAS or "flux-2-klein-4b-outpaint-lora" in path or "lynia" in name.replace(" ", "") and "comfy_converted" in name


def all_loras(lora_dir):
    """Your LoRA folders and DiffusionBee's, with each folder's assigned type applied (Settings → LoRA folders)."""
    # LoRAs the app uses by itself (Expand's outpaint LoRA) aren't for picking in Create
    out = [r for r in _all_loras(lora_dir) if not _internal(r)]
    save_row_cache()
    if FOLDER_FAMILY or NAME_FAMILY or NAME_FLAVOR:
        for row in out:
            fl = NAME_FLAVOR.get(row["name"])
            if fl in FLAVORS:
                row["flavor"], row["flavor_set"] = fl, True
            fam = NAME_FAMILY.get(row["name"]) if NAME_FAMILY.get(row["name"]) in FAMILIES else None
            if fam:
                row["family_set"] = True  # you picked it for this LoRA
            elif not row.get("family_own"):  # a LoRA trained here keeps its type in any folder
                fam = folder_family(row.get("file", ""))
            if fam and fam != row.get("family"):
                row["detected_family"] = row.get("family")
                row["family"] = fam
    return out


def _added_of(path):
    try:
        return added_time(Path(path).stat())
    except OSError:
        return 0


def _extra_dirs():
    """LoRA folders you added, then the folders you watch for models (Models → Watch a folder): a LoRA dropped
    anywhere in those is found too, as the Models tab says (before, only the LoRA folders were looked in)."""
    dirs = list(EXTRA_DIRS)
    try:
        import model_hub
        dirs += [d for d in model_hub.MODEL_DIRS if d not in dirs]
    except Exception:
        pass
    return dirs


def _h3_video_lora_dirs():
    """The MiniMax-H3 video model's loras folders (in the download folder and the app's own 4-bit copy)."""
    out = []
    try:
        import paths  # (h3_video_engine.downloads(), without importing the video engine)
        for d in (paths.hub_cache() / "h3-video" / "loras", Path(paths.HOME) / "h3-video-4bit" / "loras"):
            if d.is_dir() and d not in out:
                out.append(d)
    except Exception:
        pass
    return out


def _all_loras(lora_dir):
    """Your LoRA folder, any extra LoRA folders, plus LoRAs from DiffusionBee (read in place)."""
    out = scan(lora_dir)
    taken = {l["name"] for l in out}
    for extra in _extra_dirs():
        try:
            for l in scan(extra, only_loras=True):
                if l["name"] in taken:
                    continue  # same LoRA already listed
                taken.add(l["name"])
                out.append(dict(l, source="folder"))
        except Exception as e:
            import sys
            print("[loras] couldn't scan", extra, e, file=sys.stderr, flush=True)
    # 🎬 MiniMax-H3 video LoRAs dropped in the video model's own loras folder (h3-video/loras, next to its turbo
    # LoRA): listed as MiniMax-H3 LoRAs for Video (Mac, Jan 2027: H3_DR34ML4Y_beta1 there wasn't found)
    for vdir in _h3_video_lora_dirs():
        try:
            for l in scan(vdir, only_loras=True):
                if l["name"] in taken:
                    continue
                taken.add(l["name"])
                out.append(dict(l, family="h3", source="folder", video=True))
        except Exception as e:
            import sys
            print("[loras] couldn't scan", vdir, e, file=sys.stderr, flush=True)
    try:
        import diffusionbee
        for i in diffusionbee.loras():
            name = i["name"]
            if name in taken:
                continue  # the original .safetensors is already listed: prefer it
            taken.add(name)
            out.append({"name": name, "file": i["file"], "family": i["family"],
                        "size_mb": i["size_mb"], "source": "diffusionbee", "added": _added_of(i["file"]),
                        **({"nsfw_auto": True} if nsfw.name_flag(name) else {})})
    except Exception as e:  # never let a bad DiffusionBee file break the LoRA list
        import sys
        print("[loras] DiffusionBee scan failed:", e, file=sys.stderr, flush=True)
    return out


# ------------------------------------------------------------------ trigger words
def _split_words(text):
    if isinstance(text, list):
        items = text
    else:
        items = re.split(r"[,\n]", str(text))
    out = []
    for w in items:
        w = str(w).strip().strip(",").strip()
        if w and len(w) < 120 and w.lower() not in (x.lower() for x in out):
            out.append(w)
    return out


GENERIC_TAGS = {"1girl", "1boy", "solo", "male focus", "female focus", "looking at viewer", "simple background",
                "white background", "smile", "standing", "upper body", "full body", "realistic", "photorealistic",
                "portrait", "outdoors", "indoors", "short hair", "long hair", "black hair", "brown hair", "blonde hair",
                "shirt", "open mouth", "closed mouth", "blush", "teeth", "jewelry", "multiple girls", "multiple boys"}


def triggers_from_meta(meta):
    """(trigger words, suggested tags) from a LoRA's embedded training metadata."""
    words = []
    for key in ("modelspec.trigger_phrase", "ss_trigger_words", "trigger_words", "trigger_phrase", "activation_text"):
        if meta.get(key):
            words += _split_words(meta[key])
    suggested = []
    freq = meta.get("ss_tag_frequency")
    if freq:
        try:
            data = json.loads(freq) if isinstance(freq, str) else freq
            counts = {}
            for tags in data.values():
                for t, n in tags.items():
                    t = t.strip()
                    counts[t] = counts.get(t, 0) + int(n)
            ranked = sorted(counts.items(), key=lambda kv: -kv[1])
            suggested = [t for t, _ in ranked if t and t.lower() not in GENERIC_TAGS][:8]
        except Exception:
            pass
    return words, suggested


def triggers_from_sidecars(path):
    """Civitai / A1111 helper files saved next to a LoRA: <name>.civitai.info, <name>.json, <name>.txt"""
    p = Path(path)
    words = []
    for side in (p.with_suffix(".civitai.info"), p.with_suffix(".info"), p.with_suffix(".json")):
        try:
            if side.is_file() and side.stat().st_size < 5_000_000:
                data = json.loads(side.read_text(errors="ignore"))
                for key in ("trainedWords", "activation text", "activation_text", "trigger_words", "triggerWords"):
                    if data.get(key):
                        words += _split_words(data[key])
        except Exception:
            pass
    txt = p.with_suffix(".txt")
    try:
        if txt.is_file() and txt.stat().st_size < 2000:
            words += _split_words(txt.read_text(errors="ignore"))
    except Exception:
        pass
    return _split_words(words)


def sidecar_strength(path):
    """The strength its Civitai page recommends (saved in <name>.civitai.info when it was downloaded), or None."""
    try:
        side = Path(path).with_suffix(".civitai.info")
        if side.is_file() and side.stat().st_size < 5_000_000:
            v = float(json.loads(side.read_text(errors="ignore")).get("strength"))
            return v if -5 <= v <= 5 and v != 0 else None
    except Exception:  # noqa: BLE001
        pass
    return None


def find_triggers(path, original=None):
    """Look everywhere we can for a LoRA's trigger words. `original` is the source .safetensors a
    DiffusionBee import came from (if it still exists, e.g. on an external drive)."""
    words, suggested = [], []
    for f in [path] + ([original] if original else []):
        if not f:
            continue
        fp = Path(f)
        try:
            if fp.suffix == ".safetensors" and fp.is_file():
                _, _, meta, _ = _file_info(fp)
                w, s = triggers_from_meta(meta)
                words += w
                suggested += s
            words += triggers_from_sidecars(fp)
        except OSError:
            continue
    words = _split_words(words)
    suggested = [s for s in _split_words(suggested) if s.lower() not in (w.lower() for w in words)]
    return {"found": words, "suggested": suggested[:8]}

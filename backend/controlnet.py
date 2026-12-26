"""ControlNet for the Image to image tab (SD 1.5, and your own SDXL ControlNets).

A ControlNet makes the picture follow a "control map" made from your image: its edges (Canny),
depth, line art, a scribble, or the image itself (Tile, for adding detail / upscaling).

Models: your DiffusionBee ControlNets are used in place when you have them (offline); otherwise
the official ControlNet 1.1 model is downloaded once from Hugging Face. Your own ControlNet files
(~/.protoartstudio/controlnets, Civitai downloads go there) can be SD 1.5 or SDXL (Pony, Illustrious and
NoobAI use SDXL's): the file says which, and its size (full, mid or small) is read from the file too.
"""
import os
from pathlib import Path

import numpy as np

TYPES = {
    #  id: (label, Hugging Face repo, DiffusionBee file name hint, what the map is)
    "tile": ("Tile (add detail, keep the picture)", "lllyasviel/control_v11f1e_sd15_tile", "tile",
             "the image itself"),
    "canny": ("Canny edges (keep outlines)", "lllyasviel/control_v11p_sd15_canny", "canny", "edge lines"),
    "depth": ("Depth (keep the 3-D layout)", "lllyasviel/control_v11f1p_sd15_depth", "depth", "a depth map"),
    "lineart": ("Line art (keep the drawing)", "lllyasviel/control_v11p_sd15_lineart", "lineart", "line art"),
    "scribble": ("Scribble (from a rough sketch)", "lllyasviel/control_v11p_sd15_scribble", "scribble",
                 "the sketch's lines"),
    "softedge": ("Soft edges (looser outlines)", "lllyasviel/control_v11p_sd15_softedge", "softedge",
                 "soft edges"),
    "openpose": ("OpenPose (copy a person's pose)", "lllyasviel/control_v11p_sd15_openpose", "openpose",
                 "the pose skeleton"),
    # QR Code Monster v2 (monster-labs, OpenRAIL++, downloaded from Hugging Face when first used, never shipped): a QR
    # code (or any black-and-white pattern, a logo, words) hidden in the picture; the map is the picture as it is,
    # best on a mid-grey (#808080) background
    "qrcode": ("QR code / pattern (QR Code Monster)", "monster-labs/control_v1p_sd15_qrcode_monster", "qrcode_monster",
               "your QR code or black-and-white pattern, as it is"),
}
SUBFOLDER = {"qrcode": "v2"}  # (the repo's v2 ControlNet sits in a folder: v1 at the top is older)
# Xinsir ControlNet Union ProMax (SDXL, Apache-2.0): one ~2.5 GB model that does every map type for SDXL models
# (including Pony / Illustrious / NoobAI). Each type is a "control mode" number inside the model.
UNION_REPO = "xinsir/controlnet-union-sdxl-1.0"
UNION_FILES = ("config_promax.json", "diffusion_pytorch_model_promax.safetensors")
UNION_GB = 2.5
UNION_MODES = {  # our map type -> (Union control mode, label)
    "openpose": (0, "OpenPose (copy a person's pose)"),
    "depth": (1, "Depth (keep the 3-D layout)"),
    "softedge": (2, "Soft edges (looser outlines)"),
    "scribble": (2, "Scribble (from a rough sketch)"),
    "canny": (3, "Canny edges (keep outlines)"),
    "lineart": (3, "Line art (keep the drawing)"),
    "tile": (6, "Tile (add detail, keep the picture)"),
}
DEPTH_REPO = "depth-anything/Depth-Anything-V2-Small-hf"
# Depth Anything V2 (https://github.com/DepthAnything/Depth-Anything-V2), Hugging Face ports.
#   size: (repo, download GB, licence)
DEPTH_MODELS = {
    "small": ("depth-anything/Depth-Anything-V2-Small-hf", 0.1, "Apache 2.0"),
    "base": ("depth-anything/Depth-Anything-V2-Base-hf", 0.4, "CC BY-NC 4.0 (non-commercial)"),
    "large": ("depth-anything/Depth-Anything-V2-Large-hf", 1.3, "CC BY-NC 4.0 (non-commercial)"),
    # Depth Anything 3 (only its Apache-2.0 sizes; depth_models.py) and Marigold v1.1 (finest edges, slow)
    "da3_small": ("SpatialHub/depth-anything-3-onnx", 0.14, "Apache 2.0"),
    "da3_base": ("SpatialHub/depth-anything-3-onnx", 0.54, "Apache 2.0"),
    "da3_large": ("SpatialHub/depth-anything-3-onnx", 1.34, "Apache 2.0"),
    "marigold": ("prs-eth/marigold-depth-v1-1", 1.7, "CreativeML Open RAIL++-M"),
    "marigold_fine": ("prs-eth/marigold-depth-v1-1", 1.7, "CreativeML Open RAIL++-M"),
}
DEPTH_LABELS = {"small": "Depth Anything V2 Small", "base": "Depth Anything V2 Base", "large": "Depth Anything V2 Large",
                "da3_small": "Depth Anything 3 Small", "da3_base": "Depth Anything 3 Base",
                "da3_large": "Depth Anything 3 Mono-Large", "marigold": "Marigold v1.1",
                "marigold_fine": "Marigold v1.1 (4 runs averaged)"}
SKIP_DBEE = set()   # kinds whose DiffusionBee file gave a broken (flat grey) result this session
LAST_SOURCE = {}    # kind -> "diffusionbee" | "official"
DOWNLOAD_GB = 1.45


def list_types():
    found = _dbee_items()  # scan DiffusionBee's folders once, not once per type
    out = []
    # "fast": the fast engine (Apple GPU) runs it (its weights are here in a layout it reads, and checked on this Mac)
    ok = fast_checked()
    for k, (label, repo, hint, what) in TYPES.items():
        out.append({"id": k, "label": label, "map": what, "diffusionbee": bool(_dbee_file(hint, found)), "family": "sd15",
                    "fast": bool(mlx_file(k, ok))})
    union_fast = bool(mlx_file("union:canny", ok))
    for k, (_mode, label) in UNION_MODES.items():
        out.append({"id": "union:" + k, "label": "Union ProMax · " + label, "map": TYPES[k][3], "family": "sdxl",
                    "union": True, "makes_map": k, "size_mb": int(UNION_GB * 1024), "fast": union_fast})
    for u in user_files():
        if u.get("problem"):
            continue  # listed in the Models tab with the reason; it can't be picked
        m = guess_map(u["name"])
        fam = {"sd15": "SD 1.5", "sdxl": "SDXL"}.get(u["family"], "")
        out.append({"id": "user:" + u["name"], "label": f"{u['name']} (your {fam} ControlNet)".replace("  ", " "),
                    "map": TYPES[m][3] if m in TYPES and m != "tile" else "your picture as it is",
                    "user": True, "size_mb": u["size_mb"], "family": u["family"], "makes_map": m,
                    "fast": u["layout"] == "diffusers" and u["family"] in ok})
    return out


# The kind of map a ControlNet file expects, from words in its name ("…canny…", "depth", "openpose"…):
# that map is made from your picture for it, as for the built-in ones. Anything else gets the picture as it is.
_MAP_WORDS = (("openpose", "openpose"), ("pose", "openpose"), ("canny", "canny"), ("depth", "depth"),
              ("lineart", "lineart"), ("line_art", "lineart"), ("line-art", "lineart"), ("anime_line", "lineart"),
              ("softedge", "softedge"), ("soft_edge", "softedge"), ("hed", "softedge"), ("pidi", "softedge"),
              ("scribble", "scribble"), ("sketch", "scribble"), ("tile", "tile"))


def guess_map(name):
    import re
    low = str(name).lower()
    for word, kind in _MAP_WORDS:
        if re.search(r"(^|[^a-z])" + re.escape(word), low):
            return kind
    return None


_INFO = {}  # file -> (mtime, size, info) so the folder isn't re-read every time the list is shown


def inspect_file(path):
    """What a ControlNet file is, from its weight names and shapes (nothing is loaded):
    {"family": "sd15"|"sdxl"|None, "layout": "diffusers"|"ldm", "problem": None or why it can't be used}."""
    try:
        st = os.stat(path)
    except OSError as e:
        return {"family": None, "layout": None, "problem": f"can't read the file ({e.strerror})"}
    hit = _INFO.get(path)
    if hit and hit[0] == st.st_mtime and hit[1] == st.st_size:
        return hit[2]
    info = _inspect(path)
    _INFO[path] = (st.st_mtime, st.st_size, info)
    return info


def _shapes(path):
    """Weight names and shapes from a .safetensors file's header (a few KB read, no weights)."""
    import json
    import struct
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if not 2 <= n <= 100_000_000:
            raise ValueError("bad header")
        head = json.loads(f.read(n))
    return {k: tuple(v.get("shape") or ()) for k, v in head.items() if k != "__metadata__" and isinstance(v, dict)}


def _inspect(path):
    try:
        shapes = _shapes(path)
    except Exception as e:
        return {"family": None, "layout": None, "problem": f"not a readable .safetensors file ({e.__class__.__name__})"}
    keys = list(shapes)
    low = " ".join(keys[:4000]).lower()
    if "lllite" in low:
        return {"family": "sdxl", "layout": None, "problem": "a ControlNet-LLLite file (not supported yet)"}
    if "task_embedding" in shapes or any(k.startswith(("spatial_ch_projs", "control_add_embedding")) for k in keys):
        return {"family": "sdxl", "layout": None, "problem": "a ControlNet Union file (several controls in one SDXL file). Your own Union files can't be used yet: use the built-in Union ProMax instead (Image to image → ControlNet, with an SDXL model)"}
    if any(k.startswith(("adapter.", "body.0.")) for k in keys) and not any("zero_conv" in k or "controlnet_" in k for k in keys):
        return {"family": None, "layout": None, "problem": "a T2I-Adapter, not a ControlNet (not supported yet)"}
    if any(".lora_" in k or "lora_controlnet" in k or k.endswith((".up", ".down")) for k in keys):
        return {"family": "sdxl", "layout": None, "problem": "a Control-LoRA file (not supported yet)"}
    if any(k.startswith(("controlnet_cond_embedding.", "controlnet_down_blocks.")) for k in keys):
        layout = "diffusers"
    elif any("input_hint_block" in k or "zero_convs" in k for k in keys):
        layout = "ldm"
    else:
        return {"family": None, "layout": None, "problem": "doesn't look like a ControlNet"}
    dims = {shp[1] for k, shp in shapes.items() if k.endswith("attn2.to_k.weight") and len(shp) == 2}
    if 2048 in dims or any(k.endswith(("add_embedding.linear_1.weight", "label_emb.0.0.weight")) for k in keys):
        fam = "sdxl"
    elif 768 in dims:
        fam = "sd15"
    elif 1024 in dims:
        return {"family": None, "layout": layout, "problem": "an SD 2 ControlNet (SD 2 isn't supported)"}
    elif not dims:
        fam = "sdxl" if any("label_emb" in k or "add_embedding" in k for k in keys) else "sd15"
    else:
        return {"family": None, "layout": layout, "problem": "made for a model type this app doesn't know"}
    return {"family": fam, "layout": layout, "problem": None}


def is_pattern_name(name):
    """QR code / pattern / illusion ControlNets (QR Code Monster, QR Pattern…): not supported in this version, so they
    aren't offered (on Apple Silicon they gave flat grey pictures)."""
    import re
    return bool(re.search(r"(qr|monster|illusion|pattern|spiral|hidden)", str(name), re.I))


EXTRA_DIRS = []  # ControlNet folders of a model library you use (Stability Matrix, ComfyUI…), read in place


def user_files():
    """Your own ControlNet files (~/.protoartstudio/controlnets, Civitai downloads go there), SD 1.5 or SDXL."""
    import paths
    from pathlib import Path
    out, taken = [], set()
    for d in [paths.CONTROLNET_DIR] + [Path(x) for x in EXTRA_DIRS]:
        if not d.is_dir():
            continue
        try:
            files = sorted(d.rglob("*.safetensors"))
        except OSError:
            continue
        for p in files:
            if p.name.startswith("._") or p.stem in taken:
                continue
            # the app's own working folders (e.g. ".union-promax": links to the built-in Union ProMax) aren't yours
            if any(part.startswith(".") for part in p.relative_to(d).parts[:-1]):
                continue
            taken.add(p.stem)
            try:
                size = round(p.stat().st_size / 1e6, 1)
            except OSError:
                continue
            info = inspect_file(str(p))
            problem = info["problem"] or ("a QR code / pattern ControlNet, which this version doesn't support"
                                          if is_pattern_name(p.stem) else None)
            out.append({"name": p.stem, "file": str(p), "size_mb": size, "family": info["family"],
                        "layout": info["layout"], "problem": problem, "map": guess_map(p.stem)})
    return out


def is_union(kind):
    return str(kind).startswith("union:") and kind[len("union:"):] in UNION_MODES


def map_kind(kind):
    """The kind of map a ControlNet needs ("union:canny" -> "canny")."""
    return kind[len("union:"):] if is_union(kind) else kind


def union_mode(kind):
    return UNION_MODES[map_kind(kind)][0]


def family_of(kind):
    """The model type a ControlNet works with: "sd15" (the built-in ones), or what your file is made for."""
    if is_union(kind):
        return "sdxl"
    if str(kind).startswith("user:"):
        name = kind[len("user:"):]
        return next((u["family"] for u in user_files() if u["name"] == name), None)
    return "sd15" if kind in TYPES else None


def is_known(kind):
    return kind in TYPES or is_union(kind) or (str(kind).startswith("user:") and any("user:" + u["name"] == kind and not u["problem"]
                                                                   for u in user_files()))


def _load_user(kind, unet, dtype, emit):
    """Your own ControlNet file, converted in place (no download): the same way DiffusionBee's are read."""
    import diffusers
    import torch
    from safetensors.torch import load_file
    name = kind[len("user:"):]
    u = next((u for u in user_files() if u["name"] == name), None)
    if not u:
        raise ValueError(f"the ControlNet file “{name}” isn't in the ControlNet folder any more")
    if u["problem"]:
        raise ValueError(f"“{name}” is {u['problem']}")
    f = u["file"]
    return _load_user_xl(kind, name, f, u["layout"], unet, dtype, emit, family=u["family"])


def _read_half(path, dtype=None):
    """A .safetensors file's weights, each turned into dtype (float16 on Apple GPUs) as it's read: a float32 file
    (many Civitai ControlNets are 1.4 GB float32) then never sits in memory at full size."""
    from safetensors import safe_open
    out = {}
    with safe_open(path, framework="pt") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            out[k] = t.to(dtype) if dtype is not None and t.is_floating_point() else t
    return out


def _xl_state(path, layout, layers_per_block, dtype=None):
    """A ControlNet file's weights (SD 1.5 or SDXL), in diffusers' layout."""
    sd = _read_half(path, dtype)
    if layout == "diffusers":
        return sd
    from diffusers.loaders.single_file_utils import convert_controlnet_checkpoint
    sd = {(k[len("control_model."):] if k.startswith("control_model.") else k): v for k, v in sd.items()}
    out = convert_controlnet_checkpoint(sd, {"layers_per_block": layers_per_block})
    for a, b in (("label_emb.0.0", "add_embedding.linear_1"), ("label_emb.0.2", "add_embedding.linear_2")):
        for part in ("weight", "bias"):
            if f"{a}.{part}" in sd:
                out[f"{b}.{part}"] = sd[f"{a}.{part}"]
    return {k: v for k, v in out.items() if v is not None}


def xl_config(state, unet_config):
    """The ControlNet's shape (SD 1.5 or SDXL): the UNet's own, with as many transformer layers per block as the file has
    (diffusers' full, mid and small SDXL ControlNets differ only there) and its own conditioning encoder."""
    import re
    n_down = len(unet_config["block_out_channels"])
    depth = [0] * n_down
    for k in state:
        m = re.match(r"down_blocks\.(\d+)\.attentions\.\d+\.transformer_blocks\.(\d+)\.", k)
        if m and int(m.group(1)) < n_down:
            depth[int(m.group(1))] = max(depth[int(m.group(1))], int(m.group(2)) + 1)
    mid = 0
    for k in state:
        m = re.match(r"mid_block\.attentions\.0\.transformer_blocks\.(\d+)\.", k)
        if m:
            mid = max(mid, int(m.group(1)) + 1)
    if mid and depth[-1] and mid != depth[-1]:
        raise ValueError("its middle and last blocks have different depths, which this app can't build yet")
    # SD 1.5: the last down block has no attention but the middle block does, so only the middle block's depth
    # goes in the last slot (diffusers reads the middle block's depth from there); the down block stays plain
    down_types = tuple("CrossAttnDownBlock2D" if d else "DownBlock2D" for d in depth)
    layers = [max(1, d) for d in depth]
    if mid and not depth[-1]:
        layers[-1] = mid
    # conditioning encoder: conv_in, then pairs of (same, downsample) convs; its channel list is read from the file
    cond = []
    if "controlnet_cond_embedding.conv_in.weight" in state:
        cond.append(int(state["controlnet_cond_embedding.conv_in.weight"].shape[0]))
        i = 1
        while f"controlnet_cond_embedding.blocks.{i}.weight" in state:
            cond.append(int(state[f"controlnet_cond_embedding.blocks.{i}.weight"].shape[0]))
            i += 2
    cin = state.get("controlnet_cond_embedding.conv_in.weight")
    keep = ("in_channels", "flip_sin_to_cos", "freq_shift", "only_cross_attention", "block_out_channels",
            "layers_per_block", "downsample_padding", "mid_block_scale_factor", "act_fn", "norm_num_groups", "norm_eps",
            "cross_attention_dim", "attention_head_dim", "num_attention_heads", "use_linear_projection", "class_embed_type",
            "num_class_embeds", "upcast_attention", "resnet_time_scale_shift", "projection_class_embeddings_input_dim",
            "encoder_hid_dim", "encoder_hid_dim_type", "addition_embed_type", "addition_time_embed_dim")
    cfg = {k: unet_config[k] for k in keep if k in unet_config}
    cfg.update(down_block_types=down_types, transformer_layers_per_block=tuple(layers),
               mid_block_type="UNetMidBlock2DCrossAttn" if mid else "UNetMidBlock2D")
    if cond:
        cfg["conditioning_embedding_out_channels"] = tuple(cond)
    if cin is not None:
        cfg["conditioning_channels"] = int(cin.shape[1])
    return cfg


def _load_user_xl(kind, name, path, layout, unet, dtype, emit, family="sdxl"):
    """Your own ControlNet (SD 1.5 or SDXL): built at the file's own size (full / mid / small) and filled with its
    weights. Nothing is downloaded. The model is made empty and the file is read straight into half precision, so a
    big ControlNet never needs two or three copies of itself in memory while loading (on an 8 GB Mac that pushed
    the next pictures into swap: 30–60 s a step instead of a few)."""
    import gc
    import diffusers
    import torch
    fam = "SDXL" if family == "sdxl" else "SD 1.5"
    emit({"type": "status", "msg": f"Loading your {fam} ControlNet {name}…"})
    state = _xl_state(path, layout, int(unet.config.layers_per_block), dtype)
    cfg = xl_config(state, dict(unet.config))
    try:
        from accelerate import init_empty_weights
        with init_empty_weights():
            cn = diffusers.ControlNetModel(**cfg)
        empty = True
    except ImportError:
        cn = diffusers.ControlNetModel(**cfg)
        empty = False
    want = set(cn.state_dict().keys())
    missing = sorted(want - set(state))
    if missing:
        print(f"[controlnet] {name}: {len(missing)} missing, e.g. {missing[:6]}", flush=True)
        if len(missing) > 5:
            raise ValueError(f"“{name}” doesn't match an {fam} ControlNet's layout ({len(missing)} parts missing)")
        # a few parts missing (some older SD 1.5 files): start from the UNet's own weights for those, as before
        del cn
        gc.collect()
        cn = clean_from_unet(unet).to(dtype=dtype)
        empty = False
    state = {k: v.to(dtype) for k, v in state.items() if k in want}
    try:
        cn.load_state_dict(state, strict=not missing, assign=empty)
    except RuntimeError as e:
        print(f"[controlnet] {name}: {e}", flush=True)
        raise ValueError(f"“{name}” has parts of a different size than this app expected, so it can't be used")
    if any(not torch.isfinite(p).all() for p in cn.parameters()):
        raise ValueError(f"“{name}” has broken weights")
    print(f"[controlnet] {fam} {name}: {len(state)} weights, layers {cfg['transformer_layers_per_block']}, "
          f"mid {cfg['mid_block_type']}", flush=True)
    LAST_SOURCE[kind] = "user"
    del state
    gc.collect()
    return cn.to(dtype=dtype)


def _dbee_items():
    try:
        import diffusionbee
        return diffusionbee.items(force=True)
    except Exception:
        return []


def _dbee_file(hint, found=None):
    try:
        for i in (found if found is not None else _dbee_items()):
            if i["kind"] == "controlnet" and hint in Path(i["file"]).name.lower() and "inpaint" not in i["file"].lower():
                return i["file"]
    except Exception:
        pass
    return None


def is_cached(kind):
    if _dbee_file(TYPES[kind][2]):
        return True
    try:
        from huggingface_hub import snapshot_download
        sub = SUBFOLDER.get(kind)
        pats = [f"{sub}/*.json", f"{sub}/diffusion_pytorch_model*.safetensors"] if sub else ["*.json", "*.safetensors"]
        snapshot_download(TYPES[kind][1], local_files_only=True, allow_patterns=pats)
        return True
    except Exception:
        return False


def clean_from_unet(unet):
    """A ControlNet started from the model's own UNet, like diffusers' from_unet, but without any LoRA in it. With a
    LoRA switched on the UNet's layers carry extra LoRA parts (".base_layer", "lora_A"…), and copying them broke every
    DiffusionBee ControlNet ("Missing key(s) … Unexpected key(s) … lora_A"): the LoRA parts are left out and the
    base weights used."""
    import diffusers
    cn = diffusers.ControlNetModel.from_unet(unet, load_weights_from_unet=False)
    cn.load_state_dict(unet_base_state(unet.state_dict(), cn.state_dict().keys()), strict=False)
    return cn


def unet_base_state(unet_state, want):
    """The UNet's weights without LoRA parts, keyed as the ControlNet names them (only the ones it has)."""
    want, out = set(want), {}
    for k, v in unet_state.items():
        if ".lora_" in k or "lora_magnitude" in k or "lora_embedding" in k:
            continue
        k = k.replace(".base_layer.", ".")
        if k in want:
            out[k] = v
    return out


def load_union(dtype, emit=lambda m: None):
    """Xinsir Union ProMax as a diffusers ControlNetUnionModel. The repo keeps the ProMax weights beside the
    original ones under other names, so they are arranged into a small folder of links the loader understands."""
    import diffusers
    from huggingface_hub import hf_hub_download, try_to_load_from_cache
    if not all(isinstance(try_to_load_from_cache(UNION_REPO, f), str) for f in UNION_FILES):
        emit({"type": "status", "msg": f"Downloading ControlNet Union ProMax (first time only, ~{UNION_GB} GB)…"})
    cfg, weights = (hf_hub_download(UNION_REPO, f) for f in UNION_FILES)
    import paths
    folder = Path(paths.HOME) / "controlnets" / ".union-promax"
    folder.mkdir(parents=True, exist_ok=True)
    for name, target in (("config.json", cfg), ("diffusion_pytorch_model.safetensors", weights)):
        link = folder / name
        if link.is_symlink() or link.exists():
            if os.path.realpath(link) == os.path.realpath(target):
                continue
            link.unlink()
        os.symlink(target, link)
    emit({"type": "status", "msg": "Loading ControlNet Union ProMax…"})
    LAST_SOURCE["union"] = "official"
    return diffusers.ControlNetUnionModel.from_pretrained(str(folder), torch_dtype=dtype)


FAST_OK = "fast_controlnet_ok.json"  # written by check_fast_controlnet.py: the kinds whose outputs matched diffusers'


def fast_checked():
    """The kinds of ControlNet ("union", "sdxl", "sd15") checked on this Mac (Check fast ControlNet.command)."""
    import json
    import paths
    if os.environ.get("PROTOART_FAST_CONTROLNET") == "1":
        return {"union", "sdxl", "sd15"}
    try:
        return set(json.loads((Path(paths.HOME) / FAST_OK).read_text()).get("ok") or [])
    except (OSError, ValueError, AttributeError):
        return set()


def fast_kind(kind):
    if is_union(kind):
        return "union"
    if str(kind).startswith("user:"):
        return family_of(kind)
    return "sd15" if kind in TYPES else None


def mlx_file(kind, checked=None):
    """The ControlNet's weights as one diffusers-named .safetensors file already on this Mac, for the fast engine
    (sdxl_mlx_worker), or None (then it's made with PyTorch as before: downloads, DiffusionBee and older-layout files,
    .bin-only models like Tile). Only once that kind has been checked on this Mac (checked=False: don't ask)."""
    if checked is not False and fast_kind(kind) not in (checked if checked is not None else fast_checked()):
        return None
    try:
        from huggingface_hub import try_to_load_from_cache
        if is_union(kind):
            f = try_to_load_from_cache(UNION_REPO, UNION_FILES[1])
            return f if isinstance(f, str) and os.path.exists(f) else None
        if str(kind).startswith("user:"):
            u = next((u for u in user_files() if "user:" + u["name"] == kind), None)
            return u["file"] if u and not u["problem"] and u["layout"] == "diffusers" else None
        if kind in TYPES:
            repo, sub = TYPES[kind][1], SUBFOLDER.get(kind)
            for name in ("diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.fp16.safetensors"):
                f = try_to_load_from_cache(repo, f"{sub}/{name}" if sub else name)
                if isinstance(f, str) and os.path.exists(f):
                    return f
    except Exception:  # noqa: BLE001
        return None
    return None


def _official_cached(repo, sub=None):
    """Is the official ControlNet already on this Mac (then it's used: it loads in seconds)?"""
    try:
        from huggingface_hub import try_to_load_from_cache
        p = (lambda f: f"{sub}/{f}") if sub else (lambda f: f)
        return all(isinstance(try_to_load_from_cache(repo, p(f)), str) for f in ("config.json",)) and any(
            isinstance(try_to_load_from_cache(repo, p(f)), str)
            for f in ("diffusion_pytorch_model.safetensors", "diffusion_pytorch_model.fp16.safetensors", "diffusion_pytorch_model.bin"))
    except Exception:  # noqa: BLE001
        return False


def _dbee_failed(add=None):
    """The ControlNet kinds whose DiffusionBee file didn't load once: remembered so they're skipped next time."""
    import json
    import paths
    f = Path(paths.HOME) / "controlnet_dbee_failed.json"
    try:
        kinds = set(json.loads(f.read_text())) if f.exists() else set()
    except Exception:  # noqa: BLE001
        kinds = set()
    if add and add not in kinds:
        kinds.add(add)
        try:
            f.write_text(json.dumps(sorted(kinds)))
        except OSError:
            pass
    return kinds


def load(kind, unet, dtype, emit=lambda m: None):
    """Return a diffusers ControlNetModel for this kind (SD 1.5)."""
    import diffusers
    if is_union(kind):
        return load_union(dtype, emit)
    if str(kind).startswith("user:"):
        return _load_user(kind, unet, dtype, emit)
    label, repo, hint, _ = TYPES[kind]
    sub = SUBFOLDER.get(kind)
    dbee = None if sub or kind in SKIP_DBEE or _official_cached(repo, sub) or kind in _dbee_failed() else _dbee_file(hint)
    if dbee:  # (the official one, once downloaded, loads in seconds: DiffusionBee's file is converted each time)
        try:
            import torch
            cn = clean_from_unet(unet)  # first: with some models' extras this fails at once (no point reading 1.4 GB)
            import tdict_reader
            from diffusers.loaders.single_file_utils import convert_controlnet_checkpoint
            emit({"type": "status", "msg": f"Loading ControlNet {kind} from DiffusionBee…"})
            td = tdict_reader.TDict(dbee)
            ckpt = {k: td.tensor(k) for k in td.keys
                    if "_split_" not in k and not k.endswith(".bias_by_weight")
                    and not k.startswith(("zeros_", "ones_", "temb_coefficients", "causal_mask", "aux_output_conv",
                                          "alphas_cumprod"))}
            state = convert_controlnet_checkpoint(ckpt, cn.config)
            missing, unexpected = cn.load_state_dict(state, strict=False)
            print(f"[controlnet] DiffusionBee {kind}: {len(state)} weights, {len(missing)} missing, "
                  f"{len(unexpected)} unexpected", flush=True)
            if len(missing) > 5:
                raise ValueError(f"{len(missing)} weights missing")
            # from_unet starts the ControlNet's output layers at zero: if they're still zero, the file's
            # weights didn't map and the ControlNet would do nothing useful (or wreck the picture)
            zero_out = all(float(p.detach().abs().sum()) == 0 for n, p in cn.named_parameters()
                           if n.startswith("controlnet_down_blocks.0") or n.startswith("controlnet_mid_block"))
            bad = any(not torch.isfinite(p).all() for p in cn.parameters())
            if zero_out or bad:
                raise ValueError("weights didn't load correctly")
            LAST_SOURCE[kind] = "diffusionbee"
            return cn.to(dtype=dtype)
        except Exception as e:
            print(f"[controlnet] DiffusionBee {kind} model didn't load ({e}); using the official one", flush=True)
            _dbee_failed(add=kind)  # not tried again (it cost a minute or more each time)
            import gc
            gc.collect()  # the file's 1.4 GB of weights, read for nothing
    emit({"type": "status", "msg": f"Loading ControlNet {kind}…"})
    LAST_SOURCE[kind] = "official"
    # .safetensors where the publisher has one; some official ControlNets (Tile) only come as .bin
    if sub:
        return diffusers.ControlNetModel.from_pretrained(repo, subfolder=sub, torch_dtype=dtype, use_safetensors=True)
    return diffusers.ControlNetModel.from_pretrained(repo, torch_dtype=dtype, use_safetensors=None)


# ------------------------------------------------------------------ control maps
def make_map(kind, image, width, height, depth_estimator=None, already_map=False, pose_detector=None):
    """PIL image -> control map (PIL, RGB, width x height)."""
    import cv2
    from PIL import Image, ImageFilter, ImageOps
    img = image.convert("RGB").resize((width, height), Image.LANCZOS)
    kind = map_kind(kind)
    if str(kind).startswith("user:"):  # your own ControlNets get the map their name asks for (else the picture)
        kind = guess_map(kind[len("user:"):]) or "tile"
    if already_map or kind in ("tile", "qrcode"):  # (a QR code goes in as it is: its sharp squares are the point)
        return image.convert("RGB").resize((width, height), Image.NEAREST) if kind == "qrcode" else img
    arr = np.asarray(img)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    if kind == "canny":
        edges = cv2.Canny(gray, 100, 200)
        return Image.fromarray(edges).convert("RGB")
    if kind == "softedge":
        blur = cv2.GaussianBlur(gray, (0, 0), 1.6)
        gx, gy = cv2.Sobel(blur, cv2.CV_32F, 1, 0), cv2.Sobel(blur, cv2.CV_32F, 0, 1)
        mag = cv2.magnitude(gx, gy)
        mag = (255 * np.clip(mag / (np.percentile(mag, 99) + 1e-6), 0, 1)).astype(np.uint8)
        return Image.fromarray(mag).filter(ImageFilter.GaussianBlur(1)).convert("RGB")
    if kind == "lineart":
        # white lines on black, from a light edge-preserving pass (good for drawings and clear photos)
        smooth = cv2.bilateralFilter(gray, 7, 50, 50)
        lines = cv2.adaptiveThreshold(smooth, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 7)
        return ImageOps.invert(Image.fromarray(lines)).convert("RGB")
    if kind == "scribble":
        # dark strokes on a light background -> white strokes on black, thickened a little
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
        return Image.fromarray(mask).convert("RGB")
    if kind == "openpose":
        if pose_detector is None:
            raise ValueError("pose model not loaded")
        import pose
        people = pose_detector.keypoints(image.convert("RGB"))
        if not people:
            raise ValueError("no people found in the picture to copy a pose from")
        return pose.draw(people, width, height, src_size=image.size)
    if kind == "depth":
        if depth_estimator is None:
            raise ValueError("depth model not loaded")
        out = depth_estimator(img)["depth"]
        return out.convert("RGB").resize((width, height))
    raise ValueError(f"Unknown control type {kind}")


def canny_image(image, low=100, high=200):
    """✏️ Canny edges of a picture at its own size (white lines on black), as ComfyUI's Canny node. Thresholds 0–255;
    ComfyUI's own (0.01–0.99) are scaled up."""
    import cv2
    from PIL import Image
    low, high = float(low), float(high)
    if high <= 1:
        low, high = low * 255, high * 255
    gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    return Image.fromarray(cv2.Canny(gray, int(low), int(max(high, low + 1)))).convert("RGB")


def depth_size(size):
    return size if size in DEPTH_MODELS else "small"


def depth_is_big(size):
    """A depth reader that needs the picture model out of memory on an 8 GB Mac."""
    return depth_size(size) in ("large", "da3_large", "marigold", "marigold_fine")


def load_depth_estimator(device, size="small"):
    from transformers import pipeline
    size = depth_size(size)
    if size.startswith("da3_"):  # Depth Anything 3: lined up with V2 Small's answer (depth_models.orient)
        import depth_models
        guide = pipeline("depth-estimation", model=DEPTH_MODELS["small"][0], device="cpu")
        return depth_models.DA3(size, guide)
    if size.startswith("marigold"):
        import depth_models
        return depth_models.Marigold(device, depth_models.MARIGOLD_RUNS[size])
    return pipeline("depth-estimation", model=DEPTH_MODELS[size][0], device=device)


def depth_levels(depth, threshold=0.0, near=1.0):
    """Depth map levels (a PIL 'L' picture): everything farther than `threshold` (0..1 of the depth range) turns
    black, and the rest is stretched to fill the range up to `near` (lower = the nearest things reach white sooner).
    Clears a busy background out of a depth map for ControlNet, or makes a mask of what's in front."""
    from PIL import Image
    t = float(np.clip(threshold or 0.0, 0.0, 0.98))
    n = float(np.clip(near if near is not None else 1.0, t + 0.02, 1.0))
    if t <= 0 and n >= 1:
        return depth
    a = np.asarray(depth, np.float32) / 255.0
    a = np.clip((a - t) / (n - t), 0.0, 1.0)
    return Image.fromarray((a * 255 + 0.5).astype(np.uint8), "L")


# 🎨 depth map looks besides grey (easier to read by eye; not for ControlNet): "color" is the heat one it always was
DEPTH_COLORMAPS = {"color": "COLORMAP_INFERNO", "turbo": "COLORMAP_TURBO", "viridis": "COLORMAP_VIRIDIS",
                   "magma": "COLORMAP_MAGMA", "plasma": "COLORMAP_PLASMA"}


def depth_image(estimator, image, style="gray", threshold=0.0, near=1.0):
    """Depth Anything V2 on a PIL image -> depth map at the image's own size (near = bright).
    style "color" maps it to a heat palette that's easier to read by eye. threshold / near: see depth_levels."""
    from PIL import Image
    depth = estimator(image.convert("RGB"))["depth"].convert("L")
    if depth.size != image.size:
        depth = depth.resize(image.size, Image.BICUBIC)
    depth = depth_levels(depth, threshold, near)
    if style not in DEPTH_COLORMAPS:
        return depth.convert("RGB")
    import cv2
    colored = cv2.applyColorMap(np.asarray(depth), getattr(cv2, DEPTH_COLORMAPS[style]))
    return Image.fromarray(cv2.cvtColor(colored, cv2.COLOR_BGR2RGB))

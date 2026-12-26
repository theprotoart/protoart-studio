"""🖥 Protoart Studio PC: which models the PC lists, and how.

The PC keeps the Mac's model ids (so presets, chains, Edit with words, Add detail, Expand… all refer to the same
models), but every "fast engine" model runs on the NVIDIA card through pc_worker.py (diffusers), from the model makers'
own files instead of the Mac's MLX copies. for_edition() rewrites the list for the PC:
  - a fast-engine model whose base diffusers can run: kept, its download pointed at the original repo, labelled "NVIDIA"
  - the Mac's size variants of one model (3-bit / 4-bit / 8-bit copies, Krea 2's small copy): one entry on the PC
  - MiniMax-H3-Image: routed to its own PC module (pc_h3.py); MOSS-Image (its own MLX engine): hidden for now
SD 1.5, SDXL, ERNIE (PyTorch) and Anima already run on PyTorch and are unchanged.
"""
import pc_worker

# rough download sizes of the original (bf16) repos, GB (shown before a download; the real size comes from the files)
SIZES = {"schnell": 34, "dev": 34, "krea-dev": 34, "flux2-klein-4b": 16, "flux2-klein-9b": 30, "flux2-klein-9b-kv": 30,
         "flux2-klein-base-4b": 16, "flux2-klein-base-9b": 30, "flux3-image-klein": 20, "flux3-image-klein-base": 20,
         "z-image-turbo": 21, "z-image": 21, "ernie-image-turbo": 22, "ernie-image": 22, "qwen-image-2.1": 33,
         "qwen-image-2.1-turbo": 33, "krea-2": 40, "krea-2-raw": 40, "fibo2": 26, "fibo2-edit-turbo": 26,
         "ideogram-4-fp8": 18}
# video memory (GB) each wants on the card before model offloading kicks in; under it, it still runs (offloaded)
VRAM = {"flux": 24, "flux2": 13, "flux3": 16, "zimage": 16, "ernie": 16, "qwen21": 24, "krea2": 24, "fibo2": 20,
        "ideogram4": 16}
# Mac-only size variants of one model: on the PC they're the same original files, so they're listed once (the others
# stay usable by their id, for saved presets and chains, but aren't shown: `kept_as` hides them from the list)
DUPLICATES = {"flux_schnell_mlx_q3": "flux_schnell_mlx_q4", "flux_schnell_mlx_q8": "flux_schnell_mlx_q4",
              "flux_dev_mlx_q4": "flux_dev_mlx_q8", "ideogram4_mlx_q3": "ideogram4_mlx_q4",
              "krea2_turbo_mlx_mixed": "krea2_turbo_mlx_q4", "zimage_turbo_mlx_q8": "zimage_turbo_mlx_q4"}
LABEL_TAILS = (" · 4-bit · ⚡ fast engine", " · 4-bit · fast engine", " · ⚡ fast engine", " · fast engine", " · 4-bit",
               " · 3-bit", " · 8-bit")


def _pc_label(label):
    """"FLUX.2 Klein 4B (newest, for 8 GB Macs) · 4-bit · ⚡ fast engine" -> "FLUX.2 Klein 4B (newest) · NVIDIA"."""
    import re
    out = str(label)
    for t in LABEL_TAILS:
        out = out.replace(t, "")
    out = re.sub(r"(,|;)?\s*(for )?\d+ GB(\+| Macs)(,|;)?", lambda m: "," if m.group(1) and m.group(4) else "", out)
    out = re.sub(r"\(\s*[,;]?\s*", "(", out)
    out = re.sub(r"\s*[,;]?\s*\)", ")", out).replace(" ()", "").replace("()", "")
    return out.strip() + " · NVIDIA"


MOSS = {"moss_mlx": ("moss-image-sft", 24), "moss_base_mlx": ("moss-image-base", 24)}  # id -> (PC base, download GB)
MOSS_TWINS = {"moss_turbo_mlx": "moss_mlx"}  # (the Mac's Turbo adapters are MLX files: on the PC, the SFT model)


def mac_only(spec):
    """Models the PC can't run yet: Kromoss (one MLX-converted file), and your own files the Mac converts with MLX."""
    return bool((spec.get("moss") and spec.get("moss_file_hf")) or spec.get("klein_file") or spec.get("qwen21_file")
                or spec.get("klein_te")
                or (spec.get("engine") == "mlx" and spec.get("mlx_base") not in pc_worker.BASES
                    and not spec.get("flux_fill") and not spec.get("moss")))


def to_pc(mid, spec):
    """One Mac model as the PC runs it (None: not on the PC)."""
    if mac_only(spec):
        return None
    if spec.get("moss"):  # MOSS-Image: OpenMOSS's own pipeline through the PC's fast engine (pc_worker)
        own = MOSS.get(mid) or MOSS.get(MOSS_TWINS.get(mid, ""))
        if not own:
            return None
        out = dict(spec, label=_pc_label(spec["label"]), pc=True, moss=False, moss_turbo=False, moss_base=False,
                   engine="mlx", mlx_base=own[0], mlx_repo=pc_worker.BASES[own[0]][1], mlx_revision=None,
                   download_gb=own[1], vram_gb=16, min_ram_gb=16)
        if mid in MOSS_TWINS:
            out["kept_as"] = MOSS_TWINS[mid]
        return out
    if spec.get("h3"):  # MiniMax-H3-Image: diffusers' own pipeline (pc_h3.py)
        return dict(spec, label=_pc_label(spec["label"]), pc=True, pc_h3=True)
    if spec.get("engine") != "mlx":
        return spec
    base = spec.get("mlx_base")
    fam, repo, _cls = pc_worker.FILL if spec.get("flux_fill") else pc_worker.BASES[base]
    out = dict(spec, label=_pc_label(spec["label"]), pc=True, mlx_repo=repo, mlx_revision=None, mlx_quantize=None,
               mlx_patterns=None, mlx_save_copy=False, krea2_mixed=False,
               download_gb=SIZES.get(base, spec.get("download_gb")), engine_gb=0, vram_gb=VRAM.get(fam, 16),
               min_ram_gb=max(16, int(spec.get("min_ram_gb") or 16)))
    if mid in DUPLICATES:
        out["kept_as"] = DUPLICATES[mid]
    return out


def for_edition(models, is_pc):
    """The model table this edition shows: the Mac's unchanged; the PC's rewritten as above."""
    if not is_pc:
        return models
    out = {}
    for k, v in models.items():
        p = to_pc(k, v)
        if p is not None:
            out[k] = p
    return out

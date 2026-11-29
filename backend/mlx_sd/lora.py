"""Reading LoRA files for the MLX SD engine: kohya files (lora_unet_* / lora_te1_* / lora_te2_*, with lora_down /
lora_up / alpha, under either the original or the diffusers layer names) and diffusers/PEFT ones (unet.*.lora_A ...).
Other kinds (LoHa, LoKr, DoRA) raise Unsupported: those keep using the PyTorch engine."""
from . import convert

ROLES = [(".lora_down.weight", "down"), (".lora_up.weight", "up"), (".lora_A.weight", "down"), (".lora_B.weight", "up"),
         (".lora.down.weight", "down"), (".lora.up.weight", "up"), (".alpha", "alpha")]


class Unsupported(Exception):
    pass


def targets(parts, unet_cfg):
    """parts: {"unet": module names, "te1": ..., "te2": ...} (diffusers / transformers names) ->
    {name as a LoRA file writes it: (part, module)}."""
    table = convert.unet_prefixes(unet_cfg)
    out = {}
    for m in parts.get("unet", ()):
        out["lora_unet_" + m.replace(".", "_")] = ("unet", m)
        out["unet." + m] = ("unet", m)
        ldm = convert._map(m, table, 1, 0)
        if ldm:
            out["lora_unet_" + ldm.replace(".", "_")] = ("unet", m)
    for part, kohya, peft in (("te1", "lora_te1_", "text_encoder."), ("te2", "lora_te2_", "text_encoder_2.")):
        for m in parts.get(part, ()):
            out[kohya + m.replace(".", "_")] = (part, m)
            out[peft + m] = (part, m)
            if part == "te1":  # SD 1.5's kohya LoRAs have one text reader: lora_te_
                out["lora_te_" + m.replace(".", "_")] = (part, m)
    return out


def read(sd, weight, where):
    """sd: a LoRA file's {key: array}; weight: its strength; where: targets(...).
    -> {part: {module: [(down, up, scale)]}}"""
    groups = {}
    for k, v in sd.items():
        for suffix, role in ROLES:
            if k.endswith(suffix):
                groups.setdefault(k[: -len(suffix)], {})[role] = v
                break
        else:
            raise Unsupported(f"this kind of LoRA ({k.rsplit('.', 1)[-1]} layers) isn't supported by the fast engine yet")
    out, missed = {}, []
    for base, g in groups.items():
        if "down" not in g or "up" not in g:
            raise Unsupported(f"incomplete LoRA layer {base}")
        hit = where.get(base)
        if hit is None:  # (diffusers skips these too)
            missed.append(base)
            continue
        rank = g["down"].shape[0]
        alpha = float(g["alpha"].item()) if "alpha" in g else float(rank)
        part, mod = hit
        out.setdefault(part, {}).setdefault(mod, []).append((g["down"], g["up"], weight * alpha / rank))
    if missed and not out:
        raise Unsupported(f"the LoRA doesn't fit this model (e.g. {missed[0]})")
    if missed:
        import sys
        print(f"[sdxl-mlx] LoRA: {len(missed)} of {len(groups)} layers aren't in this model (skipped), e.g. {missed[0]}",
              file=sys.stderr, flush=True)
    return out


def merge(dicts):
    out = {}
    for d in dicts:
        for part, mods in d.items():
            for m, items in mods.items():
                out.setdefault(part, {}).setdefault(m, []).extend(items)
    return out

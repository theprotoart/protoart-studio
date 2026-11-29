"""Single-file SD 1.5 / SDXL checkpoints (the original "LDM" names, as Civitai files use) -> diffusers names, with no
PyTorch: plain renames, plus splitting OpenCLIP's joined q/k/v. Rules follow diffusers' single_file_utils
(Apache-2.0). Works on any arrays with .shape, slicing and .T (MLX arrays from mx.load, or numpy in the tests).

The same prefix table also turns diffusers module names into the original names, which is how kohya-style LoRAs
(lora_unet_input_blocks_4_1_...) find the layers they change."""

RES_INNER = [("in_layers.0", "norm1"), ("in_layers.2", "conv1"), ("out_layers.0", "norm2"), ("out_layers.3", "conv2"),
             ("emb_layers.1", "time_emb_proj"), ("skip_connection", "conv_shortcut")]


def unet_prefixes(cfg):
    """[(ldm prefix, diffusers prefix, is_resnet)] for this UNet config."""
    nb = len(cfg["block_out_channels"])
    lpb = cfg.get("layers_per_block", 2)
    lpb = lpb if isinstance(lpb, int) else lpb[0]
    down, up = cfg["down_block_types"], cfg["up_block_types"]
    out = [("time_embed.0", "time_embedding.linear_1", False), ("time_embed.2", "time_embedding.linear_2", False),
           ("label_emb.0.0", "add_embedding.linear_1", False), ("label_emb.0.2", "add_embedding.linear_2", False),
           ("input_blocks.0.0", "conv_in", False), ("out.0", "conv_norm_out", False), ("out.2", "conv_out", False),
           ("middle_block.0", "mid_block.resnets.0", True), ("middle_block.1", "mid_block.attentions.0", False),
           ("middle_block.2", "mid_block.resnets.1", True)]
    i = 0
    for b in range(nb):
        for l in range(lpb):
            i += 1
            out.append((f"input_blocks.{i}.0", f"down_blocks.{b}.resnets.{l}", True))
            if "CrossAttn" in down[b]:
                out.append((f"input_blocks.{i}.1", f"down_blocks.{b}.attentions.{l}", False))
        if b < nb - 1:
            i += 1
            out.append((f"input_blocks.{i}.0.op", f"down_blocks.{b}.downsamplers.0.conv", False))
    i = 0
    for b in range(nb):
        attn = "CrossAttn" in up[b]
        for l in range(lpb + 1):
            out.append((f"output_blocks.{i}.0", f"up_blocks.{b}.resnets.{l}", True))
            if attn:
                out.append((f"output_blocks.{i}.1", f"up_blocks.{b}.attentions.{l}", False))
            if l == lpb and b < nb - 1:
                out.append((f"output_blocks.{i}.{2 if attn else 1}.conv", f"up_blocks.{b}.upsamplers.0.conv", False))
            i += 1
    return out


def _map(name, table, src, dst):
    """Longest matching prefix of `name` (as a whole dotted part) in column src -> the same name in column dst."""
    best = None
    for row in table:
        p = row[src]
        if (name == p or name.startswith(p + ".")) and (best is None or len(p) > len(best[src])):
            best = row
    if best is None:
        return None
    rest = name[len(best[src]):]
    if best[2]:
        for a, b in RES_INNER:
            x, y = (a, b) if src == 0 else (b, a)
            if rest == "." + x or rest.startswith("." + x + "."):
                rest = "." + y + rest[len(x) + 1:]
                break
    return best[dst] + rest


def ldm_to_diffusers_unet(name, cfg, table=None):
    return _map(name, table or unet_prefixes(cfg), 0, 1)


def diffusers_to_ldm_unet(name, cfg, table=None):
    return _map(name, table or unet_prefixes(cfg), 1, 0)


def split(sd):
    """A single-file checkpoint -> {"unet", "vae", "te1", "te2"} dicts in diffusers / transformers names."""
    parts = {"unet": {}, "vae": {}, "te1": {}, "te2": {}}
    for k in list(sd):
        if k.startswith("model.diffusion_model."):
            parts["unet"][k[len("model.diffusion_model."):]] = sd[k]
        elif k.startswith(("first_stage_model.", "vae.")):
            parts["vae"][k.split(".", 1)[1]] = sd[k]
        elif k.startswith(("cond_stage_model.transformer.", "conditioner.embedders.0.transformer.")):
            parts["te1"][k.split("transformer.", 1)[1]] = sd[k]
        elif k.startswith("conditioner.embedders.1.model."):
            parts["te2"][k[len("conditioner.embedders.1.model."):]] = sd[k]
    return parts


def unet(sd, cfg):
    table = unet_prefixes(cfg)
    out = {}
    for k, v in sd.items():
        mod, param = k.rsplit(".", 1)
        d = _map(mod, table, 0, 1)
        if d is not None:
            out[d + "." + param] = v
    return out


VAE_TOP = {"encoder.norm_out": "encoder.conv_norm_out", "decoder.norm_out": "decoder.conv_norm_out"}


def vae(sd, cfg):
    """LDM VAE names -> diffusers (attention 1x1 convs are squeezed by vae.VAE)."""
    if any(k.startswith(("encoder.down_blocks.", "decoder.up_blocks.")) for k in sd):
        return dict(sd)  # already diffusers names
    nb = len(cfg.get("block_out_channels") or (128, 256, 512, 512))
    out = {}
    for k, v in sd.items():
        mod, param = k.rsplit(".", 1)
        for a, b in VAE_TOP.items():
            if mod == a:
                mod = b
        p = mod.split(".")
        if p[0] == "encoder" and len(p) > 2 and p[1] == "down":
            i = p[2]
            if p[3] == "block":
                mod = f"encoder.down_blocks.{i}.resnets.{p[4]}." + ".".join(p[5:])
            else:  # downsample.conv
                mod = f"encoder.down_blocks.{i}.downsamplers.0.conv"
        elif p[0] == "decoder" and len(p) > 2 and p[1] == "up":
            i = nb - 1 - int(p[2])
            if p[3] == "block":
                mod = f"decoder.up_blocks.{i}.resnets.{p[4]}." + ".".join(p[5:])
            else:
                mod = f"decoder.up_blocks.{i}.upsamplers.0.conv"
        elif len(p) > 2 and p[1] == "mid":
            if p[2].startswith("block_"):
                mod = f"{p[0]}.mid_block.resnets.{int(p[2][6:]) - 1}." + ".".join(p[3:])
            else:  # attn_1
                inner = {"norm": "group_norm", "q": "to_q", "k": "to_k", "v": "to_v", "proj_out": "to_out.0"}[p[3]]
                mod = f"{p[0]}.mid_block.attentions.0.{inner}"
        mod = mod.replace("nin_shortcut", "conv_shortcut").rstrip(".")
        out[mod + "." + param] = v
    return out


def open_clip(sd):
    """OpenCLIP bigG (SDXL's second text encoder) -> transformers CLIPTextModelWithProjection names."""
    if any(k.startswith("text_model.") for k in sd):
        return dict(sd)  # some files already store it with transformers names
    out = {}
    dim = None
    for k, v in sd.items():
        if k == "positional_embedding":
            out["text_model.embeddings.position_embedding.weight"] = v
        elif k == "token_embedding.weight":
            out["text_model.embeddings.token_embedding.weight"] = v
        elif k.startswith("ln_final."):
            out["text_model.final_layer_norm." + k.split(".", 1)[1]] = v
        elif k == "text_projection":
            out["text_projection.weight"] = v.T
        elif k.startswith("transformer.resblocks."):
            rest = k[len("transformer.resblocks."):]
            n, sub = rest.split(".", 1)
            base = f"text_model.encoder.layers.{n}."
            if sub in ("attn.in_proj_weight", "attn.in_proj_bias"):
                dim = v.shape[0] // 3
                kind = "weight" if sub.endswith("weight") else "bias"
                for j, p in enumerate("qkv"):
                    out[f"{base}self_attn.{p}_proj.{kind}"] = v[j * dim:(j + 1) * dim]
                continue
            sub = (sub.replace("ln_1", "layer_norm1").replace("ln_2", "layer_norm2").replace("mlp.c_fc", "mlp.fc1")
                   .replace("mlp.c_proj", "mlp.fc2").replace("attn.out_proj", "self_attn.out_proj"))
            out[base + sub] = v
    return out

"""✏️ Krea 2 editing on the fast engine: Krea 2 (Turbo) changes a picture as described, with the community edit LoRAs
(conradlocke's Krea 2 Identity Edit / General Edit, Hugging Face) that were trained with "dual conditioning":

  1. appearance: each picture goes in as clean VAE latent tokens beside the noisy picture being drawn, told apart only
     by the first axis of the 3-axis RoPE position (picture 1 = frame 1, picture 2 = frame 2, the drawing = frame 0);
     the sequence is [text | picture 1 | picture 2 | drawing] and only the drawing's tokens come out;
  2. meaning: the instruction is read by Krea 2's Qwen3-VL text reader *together with the pictures* (its vision tower
     on, the pictures as <|vision_start|><|image_pad|><|vision_end|> blocks ahead of the words), at most
     `grounding_px` on the long side (768: the LoRAs' trained range).

How it's put together follows lbouaraba's ComfyUI-Krea2Edit node pack (Apache-2.0), which mirrors the trainer
(ai-toolkit's predict_velocity_edit): reference geometry ("fit": the picture resampled to the drawing's grid at a
centred offset), reference placement (aligned / beside) and the reference-fidelity dial ref_boost (a log-bias on the
drawing's attention to a picture). Rewritten here for MLX / mflux; no code copied verbatim.

The LoRAs: krea2_identity_edit_v2 (restage / keep a person) and krea2_general_edit_v2 (instruction edits), rank-64
copies (457 MB each). Their licence: personal and non-commercial use (Krea 2 Identity Edit V2 License) on top of the
Krea 2 Community License; fetched on this Mac when asked, never shipped with the app.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

LORA_REPO = "conradlocke/krea2-identity-edit"
LORAS = {"identity": "krea2_identity_edit_v2_r64.safetensors", "general": "krea2_general_edit_v2_r64.safetensors"}
GROUNDING_PX = 768
IMAGE_TOKEN = 151655  # <|image_pad|>
SYSTEM = ("Describe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of "
          "the objects and background:")
# Qwen3-VL-4B's vision tower, as Krea 2's text reader carries it (text_encoder/config.json) — used when no config.json
# is beside the weights
VISION_CONFIG = {"depth": 24, "hidden_size": 1024, "intermediate_size": 4096, "num_heads": 16, "in_channels": 3,
                 "out_hidden_size": 2560, "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2,
                 "num_position_embeddings": 2304, "deepstack_visual_indexes": [5, 11, 17], "hidden_act": "gelu_pytorch_tanh"}
MROPE_SECTION = [24, 20, 20]
ROPE_THETA = 5_000_000.0
PLACES = ("aligned", "beside")


# ---------------------------------------------------------------------------------------------------- the settings
def settings(kind="identity", two=False):
    """The LoRA authors' settings (V2): -> {lora, ref_boost (last picture), ref_boost_a (first), place (last),
    place_a (first), grounding_px, steps}. kind: identity (a person: restage, face-locked, into a scene) or general
    (instruction edits). two: a second picture (identity: picture 1 the scene, picture 2 the person, put in beside)."""
    if kind == "general":
        return {"lora": LORAS["general"], "ref_boost": 4.0, "ref_boost_a": 4.0 if two else 1.0, "place": "aligned",
                "place_a": "aligned", "grounding_px": GROUNDING_PX, "steps": 8}
    if two:  # add the person to the scene: scene aligned (boost 1), person beside (boost 2-3)
        return {"lora": LORAS["identity"], "ref_boost": 2.5, "ref_boost_a": 1.0, "place": "beside", "place_a": "aligned",
                "grounding_px": GROUNDING_PX, "steps": 8}
    return {"lora": LORAS["identity"], "ref_boost": 2.0, "ref_boost_a": 1.0, "place": "aligned", "place_a": "aligned",
            "grounding_px": GROUNDING_PX, "steps": 8}


# ------------------------------------------------------------------------------------------- reference geometry
def fit_reference(image, width, height, crop_tol=0.08):
    """A picture fitted to the drawing's pixel grid the way the V2 LoRAs were trained ("fit"): about the same shape ->
    a small centre crop to exactly width x height; another shape -> resampled to fit inside (sides on the 16-pixel
    grid, cut exactly onto it, never squashed), to be placed at a centred offset. -> (PIL image, its size)."""
    from PIL import Image
    image = image.convert("RGB")
    iw, ih = image.size
    sc = min(width / iw, height / ih)
    if iw * sc >= width * (1 - crop_tol) and ih * sc >= height * (1 - crop_tol):
        s = max(width / iw, height / ih)
        cw, ch = min(iw, int(round(width / s))), min(ih, int(round(height / s)))
        x0, y0 = (iw - cw) // 2, (ih - ch) // 2
        return image.crop((x0, y0, x0 + cw, y0 + ch)).resize((width, height), Image.BICUBIC), (width, height)
    nw = min(max(16, int(iw * sc) // 16 * 16), max(16, width // 16 * 16))
    nh = min(max(16, int(ih * sc) // 16 * 16), max(16, height // 16 * 16))
    cw, ch = min(iw, max(1, int(round(nw / sc)))), min(ih, max(1, int(round(nh / sc))))
    x0, y0 = (iw - cw) // 2, (ih - ch) // 2
    return image.crop((x0, y0, x0 + cw, y0 + ch)).resize((nw, nh), Image.BICUBIC), (nw, nh)


def ref_positions(frame, gh, gw, th, tw):
    """RoPE positions (frame, row, column) of a picture's gh x gw tokens, centred on the drawing's th x tw grid
    (fractional offsets are exact: RoPE is continuous). -> nested list [gh*gw][3]."""
    off_h, off_w = max(0.0, (th - gh) / 2), max(0.0, (tw - gw) / 2)
    return [[float(frame), r + off_h, c + off_w] for r in range(gh) for c in range(gw)]


def place(ids, mode, th, tw, x0):
    """Reference placement on the row / column axes: aligned = on top of the drawing (how the LoRAs were trained);
    beside = moved to the right of the drawing (and of earlier pictures): identity flows, the layout pin is gone.
    ids: list of [frame, row, col]. -> (ids, the next free column)."""
    if not mode.startswith("beside"):
        return ids, x0
    lo = min(p[2] for p in ids)
    out = [[f, r, c - lo + x0] for f, r, c in ids]
    return out, max(p[2] for p in out) + 1.0


def boost_cols(boosts, txtlen, lens):
    """-> [(start, end, log-bias)] of the picture tokens whose attention from the drawing is boosted."""
    out, off = [], txtlen
    for b, n in zip(boosts, lens):
        if b and abs(b - 1.0) > 1e-6:
            out.append((off, off + n, math.log(max(b, 1e-4))))
        off += n
    return out


# ------------------------------------------------------------------------------------- the transformer, with pictures
def install():
    """Teach mflux's Krea2Transformer to take pictures: set `transformer.edit_refs` (a list of dicts: latent
    (1, 16, h, w) in the same latent space as the drawing, place, boost) and it draws with them; unset, unchanged."""
    import mlx.core as mx
    from mflux.models.krea2.model.krea2_transformer.transformer import Krea2Transformer as T
    if getattr(T, "_protoart_edit", False):
        return
    plain = T.__call__

    def call(self, hidden_states, timestep, context, attention_mask=None, control=None):
        refs = getattr(self, "edit_refs", None)
        if not refs:
            return plain(self, hidden_states, timestep, context, attention_mask, control)
        bs, _, H_orig, W_orig = hidden_states.shape
        patch = self.patch
        x = T._pad_to_multiple(hidden_states, patch)
        H, W = x.shape[-2], x.shape[-1]
        th, tw = H // patch, W // patch
        context = self._unpack_context(context)
        tgt = self.first(T._patchify(x, patch))
        if control is not None:
            tgt = tgt + self.control_first(T._patchify(T._pad_to_multiple(control, patch), patch))
        imgs, ids, lens, boosts = [], [], [], []
        x0 = float(tw)
        for i, r in enumerate(refs):
            lat = T._pad_to_multiple(r["latent"].astype(x.dtype), patch)
            if lat.shape[0] != bs:
                lat = mx.broadcast_to(lat[:1], (bs, *lat.shape[1:]))
            gh, gw = lat.shape[-2] // patch, lat.shape[-1] // patch
            imgs.append(self.first(T._patchify(lat, patch)))
            p, x0 = place(ref_positions(i + 1, gh, gw, th, tw), r.get("place") or "aligned", th, tw, x0)
            ids.append(p)
            lens.append(gh * gw)
            boosts.append(float(r.get("boost") or 1.0))
        t = self.tmlp(_timestep(self, timestep, tgt))
        tvec = self.tproj(t)
        context = self.txtfusion(context, mask=None)
        context = self.txtmlp(context)
        txtlen, tgtlen = context.shape[1], tgt.shape[1]
        combined = mx.concatenate([context, *imgs, tgt], axis=1)
        rows = [[0.0, 0.0, 0.0]] * txtlen
        for p in ids:
            rows += p
        rows += [[0.0, float(r), float(c)] for r in range(th) for c in range(tw)]
        pos = mx.broadcast_to(mx.array(rows, dtype=mx.float32)[None], (bs, len(rows), 3))
        freqs = self.pe_embedder(pos)
        mask = attention_mask
        cols = boost_cols(boosts, txtlen, lens)
        if cols:  # the drawing's attention to a picture, pulled harder (or loosened)
            L = combined.shape[1]
            bias = mx.zeros((L,), dtype=mx.float32)
            for a, b, v in cols:
                bias[a:b] = v
            row_is_tgt = (mx.arange(L) >= L - tgtlen)[:, None]
            mask = mx.where(row_is_tgt, bias[None, :], 0.0).astype(combined.dtype)[None, None]
        for block in self.blocks:
            combined = block(combined, tvec, freqs, mask)
        final = self.last(combined, t)
        srclen = sum(lens)
        out = final[:, txtlen + srclen: txtlen + srclen + tgtlen, :]
        out = out.reshape(bs, th, tw, self.channels, patch, patch).transpose(0, 3, 1, 4, 2, 5)
        out = out.reshape(bs, self.channels, H, W)
        return out[:, :, :H_orig, :W_orig]

    T.__call__ = call
    T._protoart_edit = True


def _timestep(model, timestep, like):
    from mflux.models.krea2.model.krea2_transformer.timestep_embedder import Krea2TimestepMLP
    return Krea2TimestepMLP.timestep_embedding(timestep, model.tdim)[:, None, :].astype(like.dtype)


def encode_refs(vae, images, width, height, tiling_config=None):
    """The pictures as clean latents in the drawing's latent space, fitted to its grid. -> [latent (1, 16, h, w)]."""
    import mlx.core as mx
    from mflux.models.common.vae.vae_util import VAEUtil
    from mflux.utils.image_util import ImageUtil
    out = []
    for im in images:
        fitted, _ = fit_reference(im, width, height)
        arr = ImageUtil.to_array(fitted)
        lat = VAEUtil.encode(vae=vae, image=arr, tiling_config=tiling_config)
        if lat.ndim == 5:
            lat = lat[:, :, 0]
        mx.eval(lat)
        out.append(lat)
    return out


# ------------------------------------------------------------------------------------ reading words with pictures
def find_vision(candidates):
    """The first of these folders (or files) holding Qwen3-VL's vision tower (keys visual.* / model.visual.*).
    -> (safetensors file, config dict, key prefix) or None."""
    import struct
    for c in candidates:
        if not c:
            continue
        c = Path(c)
        files = sorted(c.glob("*.safetensors")) if c.is_dir() else [c]
        for f in files:
            try:
                with open(f, "rb") as fh:
                    n = struct.unpack("<Q", fh.read(8))[0]
                    keys = json.loads(fh.read(n)).keys()
            except Exception:  # noqa: BLE001
                continue
            pre = next((p for p in ("visual.", "model.visual.") if any(k.startswith(p + "blocks.") for k in keys)), None)
            if pre:
                cfg = dict(VISION_CONFIG)
                try:
                    vc = json.loads((f.parent / "config.json").read_text()).get("vision_config") or {}
                    cfg.update({k: v for k, v in vc.items() if k in VISION_CONFIG})
                except Exception:  # noqa: BLE001
                    pass
                return f, cfg, pre
    return None


def load_vision(found):
    """Qwen3-VL's vision tower from (file, config, prefix) (find_vision), as transformers runs it."""
    import inspect
    import mlx.core as mx
    from mflux.models.common_models.qwen3_vl.qwen3_vl_multimodal import Qwen3VLMultimodal
    from mflux.models.common_models.qwen3_vl.qwen3_vl_vision_model import Qwen3VLVisionModel
    f, cfg, pre = found
    args = {k: v for k, v in cfg.items() if k in inspect.signature(Qwen3VLVisionModel).parameters}
    try:
        vis = Qwen3VLVisionModel(**args, preserve_input_dtype=True)
    except TypeError:
        vis = Qwen3VLVisionModel(**args)
    Qwen3VLMultimodal.use_reference_activations(vis)
    raw = mx.load(str(f))
    weights = [(k[len(pre):], Qwen3VLMultimodal.vision_weight(k, v).astype(mx.bfloat16)) for k, v in raw.items() if k.startswith(pre)]
    del raw
    vis.load_weights(weights, strict=False)
    mx.eval(vis.parameters())
    return vis


def image_processor(merge=2, patch=16):
    """Qwen3-VL's picture preparation (Qwen2-VL's processor with Qwen3-VL's numbers: 16-pixel patches, 2 x 2 merge,
    pixels scaled to -1..1)."""
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
    return Qwen2VLImageProcessorPil(patch_size=patch, temporal_patch_size=2, merge_size=merge,
                                    image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5],
                                    size={"shortest_edge": 65536, "longest_edge": 16777216})


def grounding_images(images, grounding_px=GROUNDING_PX):
    """The pictures as the reader sees them: at most grounding_px on the long side (box-averaged), RGB."""
    from PIL import Image
    out = []
    for im in images:
        im = im.convert("RGB")
        if grounding_px and max(im.size) > grounding_px:
            s = grounding_px / max(im.size)
            im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.BOX)
        out.append(im)
    return out


def template(n, prompt, system=SYSTEM):
    vis = "<|vision_start|><|image_pad|><|vision_end|>" * n
    return (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{vis}{prompt or ' '}<|im_end|>\n"
            "<|im_start|>assistant\n")


def expand_pads(text, grids, merge=2):
    """Each <|image_pad|> -> as many as the picture has merged patches."""
    for g in grids:
        count = int(g[0] * g[1] * g[2]) // (merge * merge)
        text = text.replace("<|image_pad|>", "<|placeholder|>" * count, 1)
    return text.replace("<|placeholder|>", "<|image_pad|>")


def encode_grounded(reader, vision, tokenizer, prompt, images, grounding_px=GROUNDING_PX):
    """The instruction read with the pictures (Krea 2's 12 tapped layers), as Krea2PromptEncoder gives the words alone.
    reader: mflux's Krea2TextEncoder (its own layers, full or 8-bit); vision: load_vision(); tokenizer: the HF tokenizer
    Krea 2 loads. -> (1, seq, 12 * 2560)."""
    import mlx.core as mx
    import numpy as np
    from mflux.models.common_models.qwen3_vl.qwen3_vl_multimodal import Qwen3VLMultimodal
    from mflux.models.common_models.qwen3_vl.qwen3_vl_rope import Qwen3VLRotaryEmbedding
    from mflux.models.krea2.model.krea2_text_encoder.text_encoder import KREA2_TAP_LAYERS, Krea2TextEncoder
    pics = grounding_images(images, grounding_px)
    proc = image_processor()
    inputs = proc(images=pics, return_tensors="np")
    grids = inputs["image_grid_thw"]
    text = expand_pads(template(len(pics), prompt), grids.tolist())
    ids = mx.array(np.asarray(tokenizer(text, return_tensors="np")["input_ids"], dtype=np.int32).reshape(1, -1))
    hidden = reader.embed_tokens(ids)
    where = mx.array(np.flatnonzero(np.asarray(ids[0]) == IMAGE_TOKEN), dtype=mx.int32)
    feats, deep = vision(mx.array(inputs["pixel_values"]).astype(hidden.dtype), mx.array(grids), return_deepstack=True)
    if feats.shape[0] != where.size:
        raise ValueError("the pictures' pieces don't match their places in the prompt")
    hidden[:, where] = feats.astype(hidden.dtype)[None]
    positions = Qwen3VLMultimodal.mrope_positions(ids, mx.array(grids), IMAGE_TOKEN, 2)
    head_dim = int(getattr(reader.layers[0].self_attn, "head_dim", 128))
    rope = Qwen3VLRotaryEmbedding(dim=head_dim, base=ROPE_THETA, mrope_section=MROPE_SECTION)(hidden, positions)
    L = ids.shape[1]
    idx = mx.arange(L)
    mask = mx.where(idx[None, :] > idx[:, None], -float("inf"), 0.0).astype(hidden.dtype)[None, None]
    taps = set(KREA2_TAP_LAYERS)
    kept = {0: hidden} if 0 in taps else {}
    for i, layer in enumerate(reader.layers):
        hidden, _ = layer(hidden, mask, rope, past_key_value=None)
        if deep is not None and i < len(deep):
            hidden[:, where] += deep[i].astype(hidden.dtype)[None]
        if i + 1 in taps:
            kept[i + 1] = hidden
            mx.eval(hidden)
    stacked = mx.stack([kept[k] for k in KREA2_TAP_LAYERS], axis=2)
    b, s, n, h = stacked.shape
    embeds = stacked.reshape(b, s, n * h)
    end = Krea2TextEncoder._template_end(ids)
    out = embeds[:, end:, :]
    mx.eval(out)
    return out


def cache_key(prompt, paths, grounding_px):
    """The words and pictures read together: the same edit again reads nothing."""
    h = hashlib.sha1()
    for p in paths:
        try:
            st = Path(p).stat()
            h.update(f"{p}:{st.st_size}:{int(st.st_mtime)}".encode())
        except OSError:
            h.update(str(p).encode())
    return f"{prompt} [krea2 edit {grounding_px} {h.hexdigest()[:16]}]"

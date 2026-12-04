"""MiniMax-H3 video decoder (the ViT half of its VAE), streamed for small Macs.

Adapted from PipeNetwork/minimax-h3-mlx's video_vae.py (Apache-2.0): the same clip chunking (17-frame clips, 3
trailing latent frames dropped per encoded chunk, so decoded chunks overlap and are cross-faded) and the same
256-pixel spatial tiles. What changes is the order of the work: the reference decodes tile after tile, each through
all 36 blocks; here every tile of every chunk is first collected, then each block is read from the drive once and
applied to all of them, then the tiles are put back together exactly as the reference does. Same numbers, but only
one block (~134 MB) of the 2.4B-parameter decoder is ever in memory.

Layout (from the checkpoint): ``decoder.transformer_blocks.{i}.attn.to_qkv`` is per-head interleaved
(``[h0: q, k, v][h1: …]``), ``ff.w1`` is a fused ``[gate; up]``, both norms of a block are affine RMSNorms run in
float32, the q/k norms are unaffine RMSNorms, and the output of each half-block is scaled per channel (scale1/2).
"""
import json
import math

import mlx.core as mx
import numpy as np

PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)


class Config:
    latent_channels = 24
    patch = 16          # spatial compression
    patch_t = 4         # temporal compression
    heads, dim_head = 32, 64
    layers = 36
    registers = 4
    rope_theta, rope_ratio = 100.0, 0.75
    eps = 1e-5
    clip_length, token_drop = 17, 3
    tile, tile_overlap = 256, 64


def _rms(x, weight=None, eps=1e-5):
    x32 = x.astype(mx.float32)
    out = x32 * mx.rsqrt(mx.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    return out * weight.astype(mx.float32) if weight is not None else out


def _layer_norm(x, weight, bias, eps=1e-5):
    x32 = x.astype(mx.float32)
    mean = mx.mean(x32, axis=-1, keepdims=True)
    var = mx.mean(mx.square(x32 - mean), axis=-1, keepdims=True)
    return (x32 - mean) * mx.rsqrt(var + eps) * weight.astype(mx.float32) + bias.astype(mx.float32)


def _rope_tables(d, h, w, n_suffix, cfg):
    """cos / sin (tokens, rotary_dim) for a (d, h, w) latent grid plus the register / zero tokens (all at 0)."""
    dim = int(cfg.dim_head * cfg.rope_ratio)
    step = 2 * 3 / dim
    inv = 1.0 / (cfg.rope_theta ** np.array([i * step for i in range(int(math.ceil(1.0 / step)))], np.float64))
    grids = [2.0 * ((np.arange(n) + 0.5) / n) - 1.0 for n in (d, h, w)]
    tt, hh, ww = np.meshgrid(*grids, indexing="ij")
    pos = np.concatenate([np.stack([tt, hh, ww], -1).reshape(-1, 3), np.zeros((n_suffix, 3))])
    ang = (2 * math.pi * pos[:, :, None] * inv[None, None, :]).reshape(len(pos), -1)
    ang = np.concatenate([ang, ang], -1).astype(np.float32)
    return mx.array(np.cos(ang)), mx.array(np.sin(ang))


def _rotate(x, cos, sin):
    """x (tokens, heads, dim_head): rotate-half rope on the first rotary_dim channels of every head."""
    r = cos.shape[-1]
    half = r // 2
    xr, xp = x[..., :r], x[..., r:]
    rot = mx.concatenate([-xr[..., half:], xr[..., :half]], axis=-1)
    out = xr * cos[:, None, :] + rot * sin[:, None, :]
    return mx.concatenate([out, xp], axis=-1)


class StreamedDecoder:
    """decode(z (C, F, H, W) normalized latents) -> pixels (F', H', W', 3) in [0, 1]."""

    def __init__(self, weights, cfg=Config, progress=lambda done, total: None):
        self.w, self.cfg, self.progress = weights, cfg, progress
        meta = (weights.header.get("__metadata__") or {}).get("minimax_h3_video_vae")
        if "latents_mean" in weights.header:
            self.mean = np.asarray(weights["latents_mean"].astype(mx.float32))
            self.std = np.asarray(weights["latents_std"].astype(mx.float32))
        else:
            m = json.loads(meta)
            self.mean, self.std = np.array(m["latents_mean"], np.float32), np.array(m["latents_std"], np.float32)
        ratio_t = cfg.patch_t
        self.frame_pre_padding = (-cfg.clip_length) % ratio_t
        self.tokens_chunk = math.ceil(cfg.clip_length / ratio_t)
        self.token_overlap = (-cfg.token_drop) % self.tokens_chunk
        self.frame_overlap = max(self.token_overlap * ratio_t - self.frame_pre_padding, 0)

    # ----------------------------------------------------------------- tiles (as the reference lays them out)
    def _split_tiles(self, length):
        tile, min_overlap, ratio = self.cfg.tile, self.cfg.tile_overlap, self.cfg.patch
        if tile >= length:
            return [0], [length], []
        n = math.ceil(length / tile)
        while tile * n - min_overlap * (n - 1) - length < 0:
            n += 1
        overlaps = [min_overlap] * (n - 1)
        remaining = tile * n - sum(overlaps) - length
        for i in range(remaining // ratio):
            overlaps[i % (n - 1)] += ratio
        starts = [0]
        for i in range(n - 1):
            starts.append(starts[-1] + tile - overlaps[i])
        return starts, [tile] * n, overlaps

    @staticmethod
    def _blend(a, b, extent, axis):
        extent = min(a.shape[axis], b.shape[axis], extent)
        if extent <= 0:
            return b
        shape = [1] * a.ndim
        shape[axis] = extent
        pos = np.arange(extent, dtype=np.float32).reshape(shape)
        a_tail = np.take(a, np.arange(a.shape[axis] - extent, a.shape[axis]), axis=axis)
        b_head = np.take(b, np.arange(extent), axis=axis)
        blended = a_tail * (1.0 - pos / extent) + b_head * (pos / extent)
        if extent == b.shape[axis]:
            return blended
        return np.concatenate([blended, np.take(b, np.arange(extent, b.shape[axis]), axis=axis)], axis=axis)

    def _stitch(self, tiles, h_overlaps, w_overlaps, h_axis, w_axis):
        rows = []
        for i, row in enumerate(tiles):
            out = []
            for j, tile in enumerate(row):
                if i > 0:
                    tile = self._blend(tiles[i - 1][j], tile, h_overlaps[i - 1], h_axis)
                if j > 0:
                    tile = self._blend(row[j - 1], tile, w_overlaps[j - 1], w_axis)
                if i < len(tiles) - 1:
                    tile = np.take(tile, np.arange(tile.shape[h_axis] - h_overlaps[i]), axis=h_axis)
                if j < len(row) - 1:
                    tile = np.take(tile, np.arange(tile.shape[w_axis] - w_overlaps[j]), axis=w_axis)
                out.append(tile)
            rows.append(np.concatenate(out, axis=w_axis))
        return np.concatenate(rows, axis=h_axis)

    # ----------------------------------------------------------------- the ViT, block-major over many sequences
    def _vit(self, seqs):
        """seqs: list of latent grids (d, h, w, C) -> list of pixel blocks (d*4, h*16, w*16, 3)."""
        cfg, w = self.cfg, self.w
        dim = cfg.heads * cfg.dim_head
        n_suffix = cfg.registers + 1
        emb_w, emb_b = w["decoder.x_embedder.weight"].astype(mx.float32), w["decoder.x_embedder.bias"].astype(mx.float32)
        regs = w["decoder.register_tokens"].astype(mx.float32).reshape(cfg.registers, dim)
        xs, ropes, sizes = [], [], []
        for z in seqs:
            d, h, wd, _ = z.shape
            t = mx.array(z.reshape(-1, cfg.latent_channels)) @ emb_w.T + emb_b
            xs.append(mx.concatenate([t, regs, mx.zeros((1, dim))]))
            ropes.append(_rope_tables(d, h, wd, n_suffix, cfg))
            sizes.append((d, h, wd))
        mx.eval(xs)
        for i in range(cfg.layers):
            p = f"decoder.transformer_blocks.{i}."
            g = {k: w[p + k].astype(mx.float32) for k in (
                "norm1.weight", "attn.to_qkv.weight", "attn.to_qkv.bias", "attn.to_out.weight", "attn.to_out.bias",
                "scale1", "norm2.weight", "ff.w1.weight", "ff.w1.bias", "ff.w2.weight", "ff.w2.bias", "scale2")}
            inner = g["ff.w2.weight"].shape[1]
            for s, x in enumerate(xs):
                n = x.shape[0]
                h = _rms(x, g["norm1.weight"], cfg.eps)
                qkv = (h @ g["attn.to_qkv.weight"].T + g["attn.to_qkv.bias"]).reshape(n, cfg.heads, 3, cfg.dim_head)
                q, k, v = _rms(qkv[:, :, 0], None, cfg.eps), _rms(qkv[:, :, 1], None, cfg.eps), qkv[:, :, 2]
                cos, sin = ropes[s]
                q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
                q, k, v = (t.transpose(1, 0, 2)[None] for t in (q, k, v))
                a = mx.fast.scaled_dot_product_attention(q, k, v, scale=cfg.dim_head ** -0.5)
                a = a[0].transpose(1, 0, 2).reshape(n, dim)
                x = x + (a @ g["attn.to_out.weight"].T + g["attn.to_out.bias"]) * g["scale1"]
                h = _rms(x, g["norm2.weight"], cfg.eps)
                parts = []
                for r in range(0, n, 2048):  # rows are independent: keep the 16384-wide middle small
                    f = h[r:r + 2048] @ g["ff.w1.weight"].T + g["ff.w1.bias"]
                    gate, up = f[:, :inner], f[:, inner:]
                    parts.append((gate * mx.sigmoid(gate) * up) @ g["ff.w2.weight"].T + g["ff.w2.bias"])
                x = x + mx.concatenate(parts) * g["scale2"]
                mx.eval(x)
                xs[s] = x
            del g
            w.release()
            mx.clear_cache()
            self.progress(i + 1, cfg.layers)
        nw, nb = w["decoder.norm_out.weight"], w["decoder.norm_out.bias"]
        pw, pb = w["decoder.proj_out.weight"].astype(mx.float32), w["decoder.proj_out.bias"].astype(mx.float32)
        out = []
        for x, (d, h, wd) in zip(xs, sizes):
            t = (_layer_norm(x, nw, nb, cfg.eps) @ pw.T + pb)[: d * h * wd]
            p, pt = cfg.patch, cfg.patch_t
            t = np.asarray(t).reshape(d, h, wd, 3, pt, p, p).transpose(0, 4, 1, 5, 2, 6, 3)
            out.append(t.reshape(d * pt, h * p, wd * p, 3))
        return out

    # ----------------------------------------------------------------- whole clip
    def decode(self, z):
        """z: (C, F, H, W) normalized latents (as the picture model gives them) -> (frames, H*16, W*16, 3) in [0, 1]."""
        cfg, w = self.cfg, self.w
        z = z * self.std[:, None, None, None] + self.mean[:, None, None, None]
        pq = np.asarray(w["post_quant_conv.weight"].astype(mx.float32)).reshape(cfg.latent_channels, -1)
        pqb = np.asarray(w["post_quant_conv.bias"].astype(mx.float32))
        z = np.einsum("oc,cfhw->fhwo", pq, z) + pqb  # the 1x1x1 conv, channels-last (F, H, W, C)
        chunk, drop, ratio_t = self.tokens_chunk, cfg.token_drop, cfg.patch_t
        chunk_frames = chunk * ratio_t
        num_tokens = z.shape[0] + drop
        pad = (-num_tokens) % chunk
        n_chunks = (num_tokens + pad) // chunk - int(drop > 0)
        if n_chunks < 1:
            raise ValueError(f"too few latent frames to decode ({z.shape[0]})")
        if pad:
            z = np.concatenate([z, np.repeat(z[-1:], pad, axis=0)])
        ratio = cfg.patch
        hp, wp = z.shape[1] * ratio, z.shape[2] * ratio
        ys, yl, yo = self._split_tiles(hp)
        xs_, xl, xo = self._split_tiles(wp)
        # 1. every (chunk, tile) latent grid
        plan, seqs = [], []
        for c in range(n_chunks):
            clip = z[c * chunk: c * chunk + chunk + self.token_overlap]
            for i, (y0, ylen) in enumerate(zip(ys, yl)):
                for j, (x0, xlen) in enumerate(zip(xs_, xl)):
                    plan.append((c, i, j))
                    seqs.append(clip[:, y0 // ratio: (y0 + ylen) // ratio, x0 // ratio: (x0 + xlen) // ratio])
        # 2. the ViT over all of them
        pix = dict(zip(plan, self._vit(seqs)))
        # 3. tiles back into each chunk, then chunks back into the clip (the reference's decode())
        decoded, overlap = [], None
        for c in range(n_chunks):
            tiles = [[pix[(c, i, j)] for j in range(len(xs_))] for i in range(len(ys))]
            clip = self._stitch(tiles, yo, xo, 1, 2)
            for k in range(int(drop > 0) + 1):
                part = clip[k * chunk_frames: (k + 1) * chunk_frames][self.frame_pre_padding:]
                if k == 0:
                    if overlap is not None:
                        part = self._blend(overlap, part, self.frame_overlap, 0)
                    decoded.append(part)
                else:
                    overlap = part
        if overlap is not None:
            decoded.append(overlap)
        out = np.concatenate(decoded)
        if pad:
            tail = cfg.clip_length % ratio_t
            before = z.shape[0] - pad
            cut = sum(tail if tail and (before + k) % chunk == 0 else ratio_t for k in range(pad))
            out = out[:-cut]
        mean = np.array(PIXEL_MEAN, np.float32)
        std = np.array(PIXEL_STD, np.float32)
        return np.clip(out * std + mean, 0.0, 1.0)

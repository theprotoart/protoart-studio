"""🔤 Your own text reader for FLUX.2 Klein (e.g. an "uncensored" / abliterated Qwen3).

FLUX.2 Klein reads the prompt with Qwen3 (4B: Qwen3-4B, 9B: Qwen3-8B). People share changed copies of that reader,
as a .safetensors file (Hugging Face's layer names) or a .gguf file (llama.cpp's). This file:
  * tells whether a file is such a reader, and for which Klein (detect / detect_file);
  * makes a fast-engine copy of a ready-made Klein with that reader swapped in (convert): the picture model, picture
    decoder and tokenizer are the ready-made Klein's (linked, no copy), the reader is written in the ready-made
    reader's own layout (its layer names, files and 4-bit packing).

It reads GGUF itself (numpy only: the formats below, from llama.cpp's ggml-common.h, MIT), so nothing extra is
installed. Run in the fast engine's Python:  klein_te.py convert <reader file> <ready-made Klein folder> <out folder>
"""
import json
import os
import re
import shutil
import struct
import sys
import time
from pathlib import Path

import numpy as np

HIDDEN = {2560: "4b", 4096: "9b"}  # Qwen3-4B (Klein 4B), Qwen3-8B (Klein 9B)
READER_NAME = {"4b": "Qwen3-4B", "9b": "Qwen3-8B"}


# ------------------------------------------------------------------------------------------ GGUF
GGUF_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K",
              14: "Q6_K", 30: "BF16"}
# (values in a block, bytes in a block)
BLOCK = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22),
         "Q5_1": (32, 24), "Q8_0": (32, 34), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210)}
_KV = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class GGUF:
    """A .gguf file: its settings (meta) and its tensors (name -> (numpy shape, type name, byte offset))."""

    def __init__(self, path):
        self.path = str(path)
        self.meta, self.tensors = {}, {}
        with open(self.path, "rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError("not a GGUF file")
            version, = struct.unpack("<I", f.read(4))
            if version < 2:
                raise ValueError("an old GGUF version (1): convert it again with a newer llama.cpp")
            n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
            if n_tensors > 100_000 or n_kv > 100_000:
                raise ValueError("not a GGUF file")
            for _ in range(n_kv):
                key = self._str(f)
                vtype, = struct.unpack("<I", f.read(4))
                self.meta[key] = self._val(f, vtype)
            infos = []
            for _ in range(n_tensors):
                name = self._str(f)
                nd, = struct.unpack("<I", f.read(4))
                dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                ttype, = struct.unpack("<I", f.read(4))
                off, = struct.unpack("<Q", f.read(8))
                infos.append((name, tuple(reversed(dims)), ttype, off))  # (llama.cpp lists the fastest dim first)
            align = int(self.meta.get("general.alignment") or 32)
            start = (f.tell() + align - 1) // align * align
        for name, shape, ttype, off in infos:
            self.tensors[name] = (shape, GGUF_TYPES.get(ttype, f"type {ttype}"), start + off)

    @staticmethod
    def _str(f):
        n, = struct.unpack("<Q", f.read(8))
        if n > 10_000_000:
            raise ValueError("not a GGUF file")
        return f.read(n).decode("utf-8", "replace")

    def _val(self, f, vtype):
        if vtype == 8:
            return self._str(f)
        if vtype == 9:
            etype, n = struct.unpack("<IQ", f.read(12))
            if etype == 8:  # (the tokenizer's long word lists are read past, not kept)
                items = [self._str(f) for _ in range(n)]
                return items if n < 1000 else None
            if etype == 9:
                raise ValueError("nested GGUF lists aren't read")
            fmt = _KV[etype]
            size = struct.calcsize(fmt)
            data = f.read(size * n)
            return list(struct.unpack(f"<{n}{fmt[1]}", data)) if n < 1000 else None
        fmt = _KV.get(vtype)
        if not fmt:
            raise ValueError(f"unknown GGUF value type {vtype}")
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

    def arch(self):
        return str(self.meta.get("general.architecture") or "")

    def tensor(self, name):
        """The tensor as float32, shaped like Hugging Face's [out, in]."""
        shape, kind, off = self.tensors[name]
        if kind not in BLOCK:
            raise ValueError(f"{name} is stored as {kind}, which this app can't read yet (Q4_0, Q4_1, Q5_0, Q5_1, "
                             "Q8_0, Q4_K, Q5_K, Q6_K, F16, BF16 and F32 can be read)")
        n = int(np.prod(shape))
        per, nbytes = BLOCK[kind]
        raw = np.memmap(self.path, dtype=np.uint8, mode="r", offset=off, shape=(n // per * nbytes,))
        return dequantize(np.asarray(raw), kind, n).reshape(shape)


def _f16(b):
    return b.copy().view(np.float16).astype(np.float32)


def dequantize(raw, kind, n):
    """llama.cpp's storage -> float32 values (n of them)."""
    if kind == "F32":
        return raw.view(np.float32).astype(np.float32)[:n]
    if kind == "F16":
        return raw.view(np.float16).astype(np.float32)[:n]
    if kind == "BF16":
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)[:n]
    per, nbytes = BLOCK[kind]
    b = raw.reshape(-1, nbytes)
    if kind == "Q8_0":
        d = _f16(b[:, :2])
        q = b[:, 2:].view(np.int8).astype(np.float32)
        return (q * d).reshape(-1)
    if kind in ("Q4_0", "Q4_1"):
        d = _f16(b[:, :2])
        m = _f16(b[:, 2:4]) if kind == "Q4_1" else None
        qs = b[:, 4 if m is not None else 2:]
        lo, hi = (qs & 0x0F).astype(np.float32), (qs >> 4).astype(np.float32)
        q = np.concatenate([lo, hi], 1)
        return (q * d + m if m is not None else (q - 8) * d).reshape(-1)
    if kind in ("Q5_0", "Q5_1"):
        d = _f16(b[:, :2])
        m = _f16(b[:, 2:4]) if kind == "Q5_1" else None
        o = 4 if m is not None else 2
        qh = b[:, o:o + 4].copy().view(np.uint32)  # (blocks, 1)
        qs = b[:, o + 4:]
        j = np.arange(16, dtype=np.uint32)
        h0 = ((qh >> j) << 4) & 0x10
        h1 = (qh >> (j + 12)) & 0x10
        lo = ((qs & 0x0F).astype(np.uint32) | h0).astype(np.float32)
        hi = ((qs >> 4).astype(np.uint32) | h1).astype(np.float32)
        q = np.concatenate([lo, hi], 1)
        return (q * d + m if m is not None else (q - 16) * d).reshape(-1)
    if kind in ("Q4_K", "Q5_K"):
        d, dmin = _f16(b[:, 0:2]), _f16(b[:, 2:4])
        sc, mn = _k4_scales(b[:, 4:16])  # (blocks, 8) each
        if kind == "Q4_K":
            qh, ql = None, b[:, 16:144]
        else:
            qh, ql = b[:, 16:48], b[:, 48:176]
        out = np.empty((b.shape[0], 256), np.float32)
        for c in range(4):  # four runs of 64 values: low nibbles (32), then high nibbles (32)
            q = ql[:, c * 32:(c + 1) * 32]
            lo, hi = (q & 0x0F).astype(np.float32), (q >> 4).astype(np.float32)
            if qh is not None:
                lo += ((qh >> (2 * c)) & 1).astype(np.float32) * 16
                hi += ((qh >> (2 * c + 1)) & 1).astype(np.float32) * 16
            out[:, c * 64:c * 64 + 32] = d * sc[:, 2 * c:2 * c + 1] * lo - dmin * mn[:, 2 * c:2 * c + 1]
            out[:, c * 64 + 32:c * 64 + 64] = d * sc[:, 2 * c + 1:2 * c + 2] * hi - dmin * mn[:, 2 * c + 1:2 * c + 2]
        return out.reshape(-1)
    if kind == "Q6_K":
        ql, qh = b[:, :128], b[:, 128:192]
        sc = b[:, 192:208].view(np.int8).astype(np.float32)
        d = _f16(b[:, 208:210])
        out = np.empty((b.shape[0], 256), np.float32)
        for half in range(2):  # two runs of 128
            L, H, S = ql[:, half * 64:(half + 1) * 64], qh[:, half * 32:(half + 1) * 32], sc[:, half * 8:(half + 1) * 8]
            a, bb = L[:, :32], L[:, 32:64]
            q1 = ((a & 0x0F) | (((H >> 0) & 3) << 4)).astype(np.float32) - 32
            q2 = ((bb & 0x0F) | (((H >> 2) & 3) << 4)).astype(np.float32) - 32
            q3 = ((a >> 4) | (((H >> 4) & 3) << 4)).astype(np.float32) - 32
            q4 = ((bb >> 4) | (((H >> 6) & 3) << 4)).astype(np.float32) - 32
            is_ = np.arange(32) // 16  # (0 for the first 16 values, 1 for the next 16)
            base = half * 128
            out[:, base:base + 32] = d * S[:, is_ + 0] * q1
            out[:, base + 32:base + 64] = d * S[:, is_ + 2] * q2
            out[:, base + 64:base + 96] = d * S[:, is_ + 4] * q3
            out[:, base + 96:base + 128] = d * S[:, is_ + 6] * q4
        return out.reshape(-1)
    raise ValueError(f"can't read {kind}")


def _k4_scales(s):
    """Q4_K / Q5_K: 12 bytes -> 8 scales and 8 mins (6 bits each), as llama.cpp's get_scale_min_k4."""
    s = s.astype(np.uint8)
    sc = np.empty((s.shape[0], 8), np.float32)
    mn = np.empty((s.shape[0], 8), np.float32)
    for j in range(8):
        if j < 4:
            sc[:, j] = s[:, j] & 63
            mn[:, j] = s[:, j + 4] & 63
        else:
            sc[:, j] = (s[:, j + 4] & 0x0F) | ((s[:, j - 4] >> 6) << 4)
            mn[:, j] = (s[:, j + 4] >> 4) | ((s[:, j] >> 6) << 4)
    return sc, mn


# llama.cpp's layer names -> Hugging Face's (Qwen2 / Qwen3)
_GGUF_NAMES = [(r"token_embd", "model.embed_tokens"), (r"output_norm", "model.norm"), (r"output", "lm_head"),
               (r"blk\.(\d+)\.attn_norm", "model.layers.{0}.input_layernorm"),
               (r"blk\.(\d+)\.ffn_norm", "model.layers.{0}.post_attention_layernorm"),
               (r"blk\.(\d+)\.attn_q_norm", "model.layers.{0}.self_attn.q_norm"),
               (r"blk\.(\d+)\.attn_k_norm", "model.layers.{0}.self_attn.k_norm"),
               (r"blk\.(\d+)\.attn_q", "model.layers.{0}.self_attn.q_proj"),
               (r"blk\.(\d+)\.attn_k", "model.layers.{0}.self_attn.k_proj"),
               (r"blk\.(\d+)\.attn_v", "model.layers.{0}.self_attn.v_proj"),
               (r"blk\.(\d+)\.attn_output", "model.layers.{0}.self_attn.o_proj"),
               (r"blk\.(\d+)\.ffn_gate", "model.layers.{0}.mlp.gate_proj"),
               (r"blk\.(\d+)\.ffn_up", "model.layers.{0}.mlp.up_proj"),
               (r"blk\.(\d+)\.ffn_down", "model.layers.{0}.mlp.down_proj")]


def hf_name(gguf_name):
    base, _, suffix = gguf_name.rpartition(".")
    for pat, hf in _GGUF_NAMES:
        m = re.fullmatch(pat, base)
        if m:
            return hf.format(*m.groups()) + "." + suffix
    return gguf_name


# ------------------------------------------------------------------------------------------ what a layer is
_ROLES = [  # (words in the last part of a layer name, role)
    (("q_norm", "query_norm", "norm_q", "attn_q_norm"), "qn"), (("k_norm", "key_norm", "norm_k", "attn_k_norm"), "kn"),
    (("q_proj", "to_q", "wq", "query", "attn_q"), "q"), (("k_proj", "to_k", "wk", "key", "attn_k"), "k"),
    (("v_proj", "to_v", "wv", "value", "attn_v"), "v"),
    (("o_proj", "out_proj", "to_out", "wo", "attn_output", "dense"), "o"),
    (("post_attention_layernorm", "ffn_norm", "ln_2", "norm2", "post_attn_norm"), "n2"),
    (("input_layernorm", "attn_norm", "ln_1", "norm1", "attention_norm"), "n1"),
    (("gate_proj", "w1", "ffn_gate"), "gate"), (("up_proj", "w3", "ffn_up"), "up"), (("down_proj", "w2", "ffn_down"), "down"),
    (("embed_tokens", "tok_embeddings", "wte", "token_embd", "embedding", "embeddings"), "emb"),
    (("lm_head", "output"), "head"), (("norm", "ln_f", "final_norm", "final_layernorm", "output_norm"), "fnorm"),
]


def role(name):
    """A reader layer's name (without .weight etc.) -> (layer number or None, role) or None."""
    m = re.search(r"(?:^|\.)(?:layers|blk|h|block|blocks)\.(\d+)\.(.+)$", name)
    layer, rest = (int(m.group(1)), m.group(2)) if m else (None, name)
    leaf = rest.split(".")[-1]
    if leaf in ("weight", "scales", "biases", "bias"):
        leaf = rest.split(".")[-2] if "." in rest else leaf
    for words, r in _ROLES:
        if leaf in words:
            if (layer is None) != (r in ("emb", "head", "fnorm")):
                continue
            return layer, r
    return None


# ------------------------------------------------------------------------------------------ is it a Klein reader?
def _from_header(keys_shapes):
    """{name: shape} -> {"size", "layers", "hidden"} or None."""
    emb = next((s for k, s in keys_shapes.items() if role(k.rsplit(".", 1)[0]) == (None, "emb")), None)
    if not emb or len(emb) != 2:
        return None
    roles = [r for k in keys_shapes for r in [role(k.rsplit(".", 1)[0])] if r and r[0] is not None]
    layers = {r[0] for r in roles}
    with_q = {r[0] for r in roles if r[1] == "q"}
    if not layers or with_q != layers:
        return None  # (every layer reads with full attention in Qwen3; newer mixes like Qwen3.5 don't fit Klein)
    hidden = int(min(emb))  # (vocabulary × hidden, either way round)
    return {"size": HIDDEN.get(hidden), "layers": len(layers), "hidden": hidden}


def detect_file(path):
    """{"size": "4b"|"9b"|None, "fmt": "gguf"|"safetensors", "layers", "hidden", "arch"} for a Qwen-style text reader
    file, else None. size None: a reader of another width (it fits neither Klein)."""
    p = Path(path)
    try:
        if p.suffix.lower() == ".gguf":
            g = GGUF(p)
            if g.arch() not in ("qwen3", "qwen2"):
                return None
            info = _from_header({hf_name(n): s for n, (s, _k, _o) in g.tensors.items()})
            if info:
                info.update(fmt="gguf", arch=g.arch(),
                            kinds=sorted({k for _s, k, _o in g.tensors.values()}))
            return info
        with open(p, "rb") as f:
            n, = struct.unpack("<Q", f.read(8))
            if n <= 0 or n > 100_000_000:
                return None
            h = json.loads(f.read(n))
        h.pop("__metadata__", None)
        if any(re.search(r"lora_|lokr_|hada_|double_blocks|transformer_blocks|diffusion_model", k) for k in h):
            return None
        info = _from_header({k: v.get("shape") or [] for k, v in h.items()})
        if info:
            info.update(fmt="safetensors", arch="qwen")
        return info
    except (OSError, ValueError, struct.error, UnicodeDecodeError):
        return None


# ------------------------------------------------------------------------------------------ where it goes
def _home():
    return Path(os.environ.get("PROTOART_HOME") or (Path.home() / ".protoartstudio"))


def out_dir(path, size):
    p = Path(path)
    try:
        tag = f"{p.stat().st_size:x}"
    except OSError:
        tag = "0"
    slug = re.sub(r"[^\w.-]+", "_", p.stem)[:60] + "-" + tag
    return _home() / "fast-copies" / f"klein-{size}-reader--{slug}"


def ready(path, size):
    return (out_dir(path, size) / ".protoart-done").exists()


# ------------------------------------------------------------------------------------------ making the copy
class _Source:
    """The reader file's layers by role: (layer, role) -> a loader of its float32 weight."""

    def __init__(self, path):
        self.path = Path(path)
        self.by_role = {}
        if self.path.suffix.lower() == ".gguf":
            self.g = GGUF(self.path)
            for n, (shape, _k, _o) in self.g.tensors.items():
                base, _, suffix = n.rpartition(".")
                r = role(hf_name(n).rsplit(".", 1)[0])
                if r and suffix == "weight":
                    self.by_role[r] = (n, tuple(shape))
        else:
            self.g = None
            with open(self.path, "rb") as f:
                hn, = struct.unpack("<Q", f.read(8))
                self.header = json.loads(f.read(hn))
                self.data_start = 8 + hn
            for n, v in self.header.items():
                if n == "__metadata__" or not n.endswith(".weight"):
                    continue
                r = role(n.rsplit(".", 1)[0])
                if r:
                    self.by_role[r] = (n, tuple(v["shape"]))

    def shape(self, r):
        return self.by_role[r][1]

    def weight(self, r):
        n, shape = self.by_role[r]
        if self.g is not None:
            return self.g.tensor(n)
        v = self.header[n]
        a, b = v["data_offsets"]
        raw = np.memmap(self.path, dtype=np.uint8, mode="r", offset=self.data_start + a, shape=(b - a,))
        dt = v["dtype"]
        if dt == "BF16":
            return dequantize(np.asarray(raw), "BF16", int(np.prod(shape))).reshape(shape)
        np_dt = {"F16": np.float16, "F32": np.float32}.get(dt)
        if np_dt is None:
            raise ValueError(f"{n} is stored as {dt}: only BF16, F16 and F32 .safetensors readers can be used")
        return np.asarray(raw).view(np_dt).astype(np.float32).reshape(shape)


def _read_header(path):
    with open(path, "rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        return json.loads(f.read(n))


COPY_AS_IS = re.compile(r"(?:^|\.)(?:rotary_emb|inv_freq)(?:\.|$)")  # e.g. rotary_emb.inv_freq (F32 [64])


def _ref_tensor(fp, key):
    """One tensor of the ready-made reader's file, as it is: (numpy float32, its dtype name)."""
    with open(fp, "rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        h = json.loads(f.read(n))
        v = h[key]
        a, b = v["data_offsets"]
        f.seek(8 + n + a)
        raw = np.frombuffer(f.read(b - a), np.uint8)
    count = int(np.prod(v["shape"])) if v["shape"] else 1
    kind = {"F32": "F32", "F16": "F16", "BF16": "BF16"}.get(v["dtype"])
    if not kind:
        raise ValueError(f"{key} is stored as {v['dtype']} in the ready-made reader")
    return dequantize(raw, kind, count).reshape(v["shape"]), v["dtype"]


def plan(src, ref_te):
    """Which of the reader file's layers makes each of the ready-made reader's layers.
    -> (files: {file name: ([layer names], metadata)}, ref_shapes, source). Raises ValueError when they don't fit."""
    ref_te = Path(ref_te)
    files = sorted(ref_te.glob("*.safetensors"))
    if not files:
        raise ValueError(f"the ready-made Klein's text reader isn't in {ref_te}")
    by_file, shapes = {}, {}
    for fp in files:
        h = _read_header(fp)
        meta = h.pop("__metadata__", {}) or {}
        by_file[fp.name] = (sorted({k.rsplit(".", 1)[0] for k in h}), meta)
        for k, v in h.items():
            shapes[k] = (v["dtype"], v["shape"])
    src = _Source(src)
    missing = []
    for fn, (names, _m) in by_file.items():
        for name in names:
            if COPY_AS_IS.search(name):
                continue  # (a fixed table, not learned: the ready-made reader's own is kept)
            r = role(name)
            if r is None or (r not in src.by_role and not (r[1] == "head" and (None, "emb") in src.by_role)):
                missing.append(name)
    if missing:
        raise ValueError(f"your reader file has nothing for {len(missing)} of the ready-made reader's layers "
                         f"(e.g. {missing[0]}): it isn't the same kind of reader")
    return by_file, shapes, src


def convert(src, ref, out, say=print):
    """Write the ready-made Klein `ref` (a folder) with the text reader `src` swapped in, into `out`."""
    import mlx.core as mx
    ref, out = Path(ref), Path(out)
    te = (ref / "text_encoder").resolve()
    by_file, shapes, source = plan(src, te)
    total = sum(len(n) for n, _m in by_file.values())
    part = out.with_name(out.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    (part / "text_encoder").mkdir(parents=True)
    done, started = 0, time.time()
    for fn, (names, meta) in by_file.items():
        arrays = {}
        for name in names:
            if COPY_AS_IS.search(name):
                for key in [k for k in shapes if k.rsplit(".", 1)[0] == name or k == name]:
                    a, dt = _ref_tensor(te / fn, key)
                    arrays[key] = mx.array(a).astype({"F32": mx.float32, "F16": mx.float16}.get(dt, mx.bfloat16))
                done += 1
                continue
            r = role(name)
            w = source.weight(r if r in source.by_role else (None, "emb"))
            wkey = f"{name}.weight"
            dt, shape = shapes[wkey]
            if f"{name}.scales" in shapes:  # a packed (4-bit / 8-bit) layer: packed the same way
                _, sshape = shapes[f"{name}.scales"]
                group = w.shape[-1] // sshape[-1] if sshape[-1] else 0
                bits = shape[-1] * 32 // w.shape[-1] if w.shape[-1] else 0
                if group <= 0 or bits not in (2, 3, 4, 6, 8) or w.shape[0] != shape[0]:
                    raise ValueError(f"{name}: your reader's layer is {list(w.shape)}; the ready-made one needs "
                                     f"{shape[0]}×{sshape[-1] * max(group, 1)}: it's for another Klein size")
                q, s, b = mx.quantize(mx.array(w).astype(mx.bfloat16), group_size=group, bits=bits)
                if list(q.shape) != list(shape) or list(s.shape) != list(sshape):
                    raise ValueError(f"{name} doesn't fit ({list(q.shape)} vs {shape})")
                arrays[wkey], arrays[f"{name}.scales"], arrays[f"{name}.biases"] = q, s, b
            else:
                if list(w.shape) != list(shape):
                    raise ValueError(f"{name}: your reader's layer is {list(w.shape)}, the ready-made one is {shape}: "
                                     "it's for another Klein size")
                mxdt = {"F32": mx.float32, "F16": mx.float16}.get(dt, mx.bfloat16)
                arrays[wkey] = mx.array(w).astype(mxdt)
            if f"{name}.bias" in shapes:
                raise ValueError(f"{name} has a bias in the ready-made reader: this kind of reader isn't supported")
            mx.eval(*[arrays[k] for k in arrays if k.startswith(name + ".")])
            done += 1
            if done % 16 == 0 or done == total:
                say({"type": "progress", "done": done, "total": total, "seconds": round(time.time() - started)})
        mx.save_safetensors(str(part / "text_encoder" / fn), arrays, metadata={k: str(v) for k, v in meta.items()})
        del arrays
        mx.clear_cache()
    for item in te.iterdir():  # its settings files (config, index), as they are
        if not item.name.endswith(".safetensors") and item.is_file():
            shutil.copyfile(item, part / "text_encoder" / item.name)
    for item in ref.iterdir():  # the picture model, decoder and tokenizer: the ready-made Klein's (linked)
        if item.name in ("text_encoder", ".protoart-done") or item.name.startswith("."):
            continue
        os.symlink(item.resolve(), part / item.name)
    info = detect_file(src) or {}
    (part / ".protoart-done").write_text(json.dumps({"reader": str(src), "reference": str(ref), **info}))
    shutil.rmtree(out, ignore_errors=True)
    part.rename(out)
    return {"layers": done, **{k: v for k, v in info.items() if k != "kinds"}}


def main():
    if sys.argv[1] == "convert":
        def say(m):
            print(json.dumps(m), flush=True)
        try:
            r = convert(sys.argv[2], sys.argv[3], sys.argv[4], say)
            say({"type": "done", **r})
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            say({"type": "error", "msg": str(e)})
    elif sys.argv[1] == "detect":
        print(json.dumps(detect_file(sys.argv[2])))


if __name__ == "__main__":
    main()

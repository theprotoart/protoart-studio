"""🔤 Your own Klein text reader (klein_te.py): GGUF reading, every storage kind against a plain re-telling of
llama.cpp's loops, layer names, and telling which Klein a reader is for."""
import json
import os
import struct
import tempfile

import numpy as np

import klein_te as K


def _h(x):
    return np.float16(x).tobytes()


# plain loops, written as llama.cpp's dequantize_row_* functions are (one value at a time)
def _slow(block, kind):
    b = bytes(block)
    f16 = lambda o: float(np.frombuffer(b[o:o + 2], np.float16)[0])  # noqa: E731
    y = [0.0] * K.BLOCK[kind][0]
    if kind == "Q4_0":
        d = f16(0)
        for j in range(16):
            y[j] = ((b[2 + j] & 0x0F) - 8) * d
            y[j + 16] = ((b[2 + j] >> 4) - 8) * d
    elif kind == "Q4_1":
        d, m = f16(0), f16(2)
        for j in range(16):
            y[j] = (b[4 + j] & 0x0F) * d + m
            y[j + 16] = (b[4 + j] >> 4) * d + m
    elif kind in ("Q5_0", "Q5_1"):
        o = 4 if kind == "Q5_1" else 2
        d = f16(0)
        m = f16(2) if kind == "Q5_1" else 0.0
        qh = struct.unpack("<I", b[o:o + 4])[0]
        for j in range(16):
            xh0 = ((qh >> j) << 4) & 0x10
            xh1 = (qh >> (j + 12)) & 0x10
            x0 = (b[o + 4 + j] & 0x0F) | xh0
            x1 = (b[o + 4 + j] >> 4) | xh1
            if kind == "Q5_0":
                y[j], y[j + 16] = (x0 - 16) * d, (x1 - 16) * d
            else:
                y[j], y[j + 16] = x0 * d + m, x1 * d + m
    elif kind == "Q8_0":
        d = f16(0)
        for j in range(32):
            y[j] = struct.unpack("b", b[2 + j:3 + j])[0] * d
    elif kind in ("Q4_K", "Q5_K"):
        d, dmin = f16(0), f16(2)
        q = b[4:16]

        def sm(j):
            if j < 4:
                return q[j] & 63, q[j + 4] & 63
            return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)
        qh = b[16:48] if kind == "Q5_K" else None
        ql = b[48:176] if kind == "Q5_K" else b[16:144]
        i, is_, u1, u2, p = 0, 0, 1, 2, 0
        for _ in range(4):
            sc, mn = sm(is_)
            d1, m1 = d * sc, dmin * mn
            sc, mn = sm(is_ + 1)
            d2, m2 = d * sc, dmin * mn
            for l in range(32):
                h = (16 if qh[l] & u1 else 0) if qh else 0
                y[i] = d1 * ((ql[p + l] & 0xF) + h) - m1
                i += 1
            for l in range(32):
                h = (16 if qh[l] & u2 else 0) if qh else 0
                y[i] = d2 * ((ql[p + l] >> 4) + h) - m2
                i += 1
            p += 32
            is_ += 2
            u1 <<= 2
            u2 <<= 2
    elif kind == "Q6_K":
        d = f16(208)
        ql, qh, sc = 0, 128, 192
        out = 0
        for _ in range(2):
            for l in range(32):
                is_ = l // 16
                s = lambda k: struct.unpack("b", b[sc + is_ + k:sc + is_ + k + 1])[0]  # noqa: E731
                q1 = ((b[ql + l] & 0xF) | (((b[qh + l] >> 0) & 3) << 4)) - 32
                q2 = ((b[ql + l + 32] & 0xF) | (((b[qh + l] >> 2) & 3) << 4)) - 32
                q3 = ((b[ql + l] >> 4) | (((b[qh + l] >> 4) & 3) << 4)) - 32
                q4 = ((b[ql + l + 32] >> 4) | (((b[qh + l] >> 6) & 3) << 4)) - 32
                y[out + l] = d * s(0) * q1
                y[out + l + 32] = d * s(2) * q2
                y[out + l + 64] = d * s(4) * q3
                y[out + l + 96] = d * s(6) * q4
            out += 128
            ql += 64
            qh += 32
            sc += 8
    return np.array(y, np.float32)


def _random_blocks(kind, n, rng):
    per, nbytes = K.BLOCK[kind]
    raw = rng.integers(0, 256, size=(n, nbytes), dtype=np.uint8)
    # sensible (finite) half-floats for d / dmin
    halves = {"Q4_0": [0], "Q4_1": [0, 2], "Q5_0": [0], "Q5_1": [0, 2], "Q8_0": [0], "Q4_K": [0, 2],
              "Q5_K": [0, 2], "Q6_K": [208]}[kind]
    for i in range(n):
        for o in halves:
            raw[i, o:o + 2] = np.frombuffer(_h(rng.uniform(-0.5, 0.5)), np.uint8)
    return raw


def test_every_storage_kind_matches_llama_cpp_loops():
    rng = np.random.default_rng(3)
    for kind in ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q4_K", "Q5_K", "Q6_K"):
        per, _ = K.BLOCK[kind]
        raw = _random_blocks(kind, 3, rng)
        fast = K.dequantize(raw.reshape(-1), kind, per * 3)
        slow = np.concatenate([_slow(raw[i], kind) for i in range(3)])
        assert np.allclose(fast, slow, atol=1e-4), (kind, np.abs(fast - slow).max())


def test_plain_kinds():
    a = np.array([1.5, -2.25, 3.0], np.float32)
    assert np.allclose(K.dequantize(a.view(np.uint8), "F32", 3), a)
    assert np.allclose(K.dequantize(a.astype(np.float16).view(np.uint8), "F16", 3), a)
    bf = (a.view(np.uint32) >> 16).astype(np.uint16)
    assert np.allclose(K.dequantize(bf.view(np.uint8), "BF16", 3), a)


# a small GGUF file, written as llama.cpp writes them
def _gstr(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _write_gguf(path, arch, tensors, extra_kv=()):
    """tensors: [(name, numpy shape, type id, raw bytes)]"""
    kv = [("general.architecture", 8, _gstr(arch)), ("general.alignment", 4, struct.pack("<I", 32))] + list(extra_kv)
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, t, v in kv:
        out += _gstr(k) + struct.pack("<I", t) + v
    off, datas = 0, []
    for name, shape, tid, raw in tensors:
        out += _gstr(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *reversed(shape))
        out += struct.pack("<IQ", tid, off)
        pad = (-len(raw)) % 32
        datas.append(raw + b"\0" * pad)
        off += len(raw) + pad
    out += b"\0" * ((-len(out)) % 32)
    with open(path, "wb") as f:
        f.write(out + b"".join(datas))


def _q8(x):
    """float32 [rows, cols] -> Q8_0 bytes (for the test file)."""
    blocks = x.reshape(-1, 32)
    out = bytearray()
    for bl in blocks:
        d = float(np.abs(bl).max()) / 127 or 1.0
        out += _h(d) + np.clip(np.round(bl / d), -127, 127).astype(np.int8).tobytes()
    return bytes(out)


def _tiny_reader(path, hidden=64, layers=2, vocab=96, arch="qwen3"):
    rng = np.random.default_rng(0)
    ts, ref = [], {}

    def add(name, shape, q8=True):
        x = rng.standard_normal(shape).astype(np.float32)
        if q8 and shape[-1] % 32 == 0 and len(shape) == 2:
            ts.append((name, shape, 8, _q8(x)))
            ref[name] = K.dequantize(np.frombuffer(_q8(x), np.uint8), "Q8_0", x.size).reshape(shape)
        else:
            ts.append((name, shape, 0, x.tobytes()))
            ref[name] = x
    add("token_embd.weight", (vocab, hidden))
    add("output_norm.weight", (hidden,), q8=False)
    for i in range(layers):
        for n, shp in (("attn_q", (hidden, hidden)), ("attn_k", (32, hidden)), ("attn_v", (32, hidden)),
                       ("attn_output", (hidden, hidden)), ("ffn_gate", (128, hidden)), ("ffn_up", (128, hidden)),
                       ("ffn_down", (hidden, 128))):
            add(f"blk.{i}.{n}.weight", shp)
        for n in ("attn_norm", "ffn_norm"):
            add(f"blk.{i}.{n}.weight", (hidden,), q8=False)
        for n in ("attn_q_norm", "attn_k_norm"):
            add(f"blk.{i}.{n}.weight", (16,), q8=False)
    _write_gguf(path, arch, ts, extra_kv=[("tokenizer.ggml.tokens", 9,
                                           struct.pack("<IQ", 8, 1200) + b"".join(_gstr(f"t{i}") for i in range(1200)))])
    return ref


def test_gguf_file_is_read_with_hugging_face_shapes_and_names():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "reader.gguf")
        ref = _tiny_reader(p)
        g = K.GGUF(p)
        assert g.arch() == "qwen3" and g.meta["tokenizer.ggml.tokens"] is None  # (a long list: read past)
        assert g.tensors["blk.0.attn_k.weight"][0] == (32, 64)
        for n, x in ref.items():
            assert np.allclose(g.tensor(n), x, atol=1e-6), n
        assert K.hf_name("blk.3.attn_output.weight") == "model.layers.3.self_attn.o_proj.weight"
        assert K.hf_name("blk.3.attn_q_norm.weight") == "model.layers.3.self_attn.q_norm.weight"
        assert K.hf_name("token_embd.weight") == "model.embed_tokens.weight"
        assert K.hf_name("output.weight") == "lm_head.weight"
        src = K._Source(p)
        assert np.allclose(src.weight((1, "down")), ref["blk.1.ffn_down.weight"], atol=1e-6)
        assert np.allclose(src.weight((None, "fnorm")), ref["output_norm.weight"])


def test_detect_klein_size_from_width():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "x.gguf")
        _tiny_reader(p)
        info = K.detect_file(p)
        assert info["fmt"] == "gguf" and info["layers"] == 2 and info["hidden"] == 64 and info["size"] is None
        # a .safetensors reader, Hugging Face names, Qwen3-4B's width
        h = {"model.embed_tokens.weight": {"dtype": "BF16", "shape": [151936, 2560], "data_offsets": [0, 0]},
             "model.layers.0.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [4096, 2560], "data_offsets": [0, 0]},
             "model.norm.weight": {"dtype": "BF16", "shape": [2560], "data_offsets": [0, 0]}}
        s = os.path.join(d, "qwen3-4b-abliterated.safetensors")
        hb = json.dumps(h).encode()
        with open(s, "wb") as f:
            f.write(struct.pack("<Q", len(hb)) + hb)
        assert K.detect_file(s)["size"] == "4b"
        h["model.embed_tokens.weight"]["shape"] = [151936, 4096]
        hb = json.dumps(h).encode()
        with open(s, "wb") as f:
            f.write(struct.pack("<Q", len(hb)) + hb)
        assert K.detect_file(s)["size"] == "9b"
        # a LoRA isn't a reader
        lh = {"diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight": {"dtype": "BF16", "shape": [4, 8], "data_offsets": [0, 0]}}
        hb = json.dumps(lh).encode()
        with open(s, "wb") as f:
            f.write(struct.pack("<Q", len(hb)) + hb)
        assert K.detect_file(s) is None
        # another model's GGUF isn't either
        g = os.path.join(d, "unet.gguf")
        _write_gguf(g, "flux", [("img_in.weight", (4, 32), 0, np.zeros((4, 32), np.float32).tobytes())])
        assert K.detect_file(g) is None


def test_roles_match_other_layouts():
    assert K.role("model.layers.5.self_attn.q_proj") == (5, "q")
    assert K.role("encoder.layers.5.attention.wq") == (5, "q")
    assert K.role("layers.0.mlp.down_proj") == (0, "down")
    assert K.role("model.layers.2.self_attn.q_norm") == (2, "qn")
    assert K.role("model.layers.2.post_attention_layernorm") == (2, "n2")
    assert K.role("model.norm") == (None, "fnorm")
    assert K.role("model.embed_tokens") == (None, "emb")
    assert K.role("lm_head") == (None, "head")
    assert K.role("model.layers.2.norm") is None  # (a final-norm word inside a layer: not taken)


def test_plan_matches_every_layer_or_says_why():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "reader.gguf")
        _tiny_reader(p)
        te = os.path.join(d, "ref", "text_encoder")
        os.makedirs(te)
        hdr = {"__metadata__": {"format": "mlx"}}
        for n, shp in (("model.embed_tokens", [96, 64]), ("model.layers.0.self_attn.q_proj", [64, 8]),
                       ("model.layers.1.mlp.down_proj", [64, 16]), ("model.norm", [64]), ("lm_head", [96, 64])):
            hdr[n + ".weight"] = {"dtype": "U32" if len(shp) == 2 else "BF16", "shape": shp, "data_offsets": [0, 0]}
        hb = json.dumps(hdr).encode()
        with open(os.path.join(te, "model.safetensors"), "wb") as f:
            f.write(struct.pack("<Q", len(hb)) + hb)
        hdr["rotary_emb.inv_freq"] = {"dtype": "F32", "shape": [8], "data_offsets": [0, 0]}  # (kept as it is)
        hb = json.dumps(hdr).encode()
        with open(os.path.join(te, "model.safetensors"), "wb") as f:
            f.write(struct.pack("<Q", len(hb)) + hb)
        by_file, shapes, src = K.plan(p, te)
        assert "lm_head" in by_file["model.safetensors"][0]  # (no output.weight in the reader: the embedding is used)
        hdr["model.layers.0.self_attn.qkv_fused.weight"] = {"dtype": "U32", "shape": [8, 8], "data_offsets": [0, 0]}
        hb = json.dumps(hdr).encode()
        with open(os.path.join(te, "model.safetensors"), "wb") as f:
            f.write(struct.pack("<Q", len(hb)) + hb)
        try:
            K.plan(p, te)
            raise AssertionError("should have said it doesn't fit")
        except ValueError as e:
            assert "qkv_fused" in str(e)


def test_out_dir_is_per_file_and_size():
    with tempfile.TemporaryDirectory() as d:
        os.environ["PROTOART_HOME"] = d
        try:
            a = K.out_dir("/x/qwen3-4b-abl-q4_0.gguf", "4b")
            assert a.parent.name == "fast-copies" and "klein-4b-reader--qwen3-4b-abl-q4_0" in a.name
            assert not K.ready("/x/qwen3-4b-abl-q4_0.gguf", "4b")
        finally:
            os.environ.pop("PROTOART_HOME", None)


def test_ready_made_tables_are_read_as_they_are():
    with tempfile.TemporaryDirectory() as d:
        a = np.arange(8, dtype=np.float32) / 7
        b = np.array([1.5, -2.0], np.float32)
        bb = (b.view(np.uint32) >> 16).astype(np.uint16).tobytes()
        hdr = {"rotary_emb.inv_freq": {"dtype": "F32", "shape": [8], "data_offsets": [0, 32]},
               "norm.weight": {"dtype": "BF16", "shape": [2], "data_offsets": [32, 36]}}
        hb = json.dumps(hdr).encode()
        fp = os.path.join(d, "1.safetensors")
        with open(fp, "wb") as f:
            f.write(struct.pack("<Q", len(hb)) + hb + a.tobytes() + bb)
        got, dt = K._ref_tensor(fp, "rotary_emb.inv_freq")
        assert dt == "F32" and np.array_equal(got, a)
        got, dt = K._ref_tensor(fp, "norm.weight")
        assert dt == "BF16" and np.array_equal(got, b)
        assert K.COPY_AS_IS.search("rotary_emb") and not K.COPY_AS_IS.search("layers.0.self_attn.q_proj")


def test_the_apps_own_klein_4b_is_a_reference():
    import klein_ckpt
    with tempfile.TemporaryDirectory() as d:
        os.environ["PROTOART_HOME"] = d
        try:
            c = os.path.join(d, "fast-copies", "models--ar9av--FLUX.2-klein-4B-mflux-4bit--86214a1c")
            os.makedirs(os.path.join(c, "transformer"))
            open(os.path.join(c, ".protoart-done"), "w").close()
            assert str(klein_ckpt.reference_dir("4b")) == c
            assert klein_ckpt.reference_dir("9b") is None or "9b" in str(klein_ckpt.reference_dir("9b"))
        finally:
            os.environ.pop("PROTOART_HOME", None)

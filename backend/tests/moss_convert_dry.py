"""Dry run of moss_worker.convert on a tiny MOSS-shaped ComfyUI checkpoint (fp8 + scale_weight, fused qkv,
model.diffusion_model. prefix), with a numpy stand-in for MLX that writes real .safetensors."""
import json, struct, sys, types, os, tempfile, shutil
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# ---- numpy MLX stand-in
mx = types.ModuleType("mlx.core")
mx.bfloat16 = np.float32; mx.float32 = np.float32; mx.cpu = "cpu"
mx.array = lambda x, dtype=None: np.asarray(x, dtype=dtype)
mx.eval = lambda *a: None; mx.clear_cache = lambda: None
mx.default_device = lambda: "gpu"; mx.set_default_device = lambda d: None
def quantize(w, group_size=64, bits=8):
    g = w.reshape(w.shape[0], -1, group_size)
    lo, hi = g.min(-1), g.max(-1); sc = (hi - lo) / (2**bits - 1); sc[sc == 0] = 1
    q = np.round((g - lo[..., None]) / sc[..., None]).astype(np.uint32)
    return q.reshape(w.shape[0], -1)[:, : w.shape[1] * bits // 32], sc.astype(np.float32), lo.astype(np.float32)
mx.quantize = quantize
SAVED = {}
def save_safetensors(path, d, metadata=None):
    head, off, blobs = {}, 0, []
    for k, v in d.items():
        b = np.ascontiguousarray(v).tobytes(); dt = {np.dtype(np.float32): "F32", np.dtype(np.uint32): "U32"}[v.dtype]
        head[k] = {"dtype": dt, "shape": list(v.shape), "data_offsets": [off, off + len(b)]}; off += len(b); blobs.append(b)
    h = json.dumps(head).encode(); open(path, "wb").write(struct.pack("<Q", len(h)) + h + b"".join(blobs))
    SAVED[path] = {k: v.shape for k, v in d.items()}
mx.save_safetensors = save_safetensors
mlx = types.ModuleType("mlx"); mlx.core = mx; sys.modules["mlx"] = mlx; sys.modules["mlx.core"] = mx
DIT_SKIP = ["video_embedder", "time_embedding", "shared_block_modulation", "video_head_modulation", "final_linear_video", "text_embedder.proj"]
q = types.ModuleType("moss_image_mlx.quantize"); q.DIT_SKIP = DIT_SKIP
D, F, L, T, C = 256, 512, 2, 128, 16
def expected():
    n = {"video_embedder": (D, C, True), "text_embedder.proj": (D, T, True), "time_embedding.0": (D, 256, True),
         "time_embedding.1": (D, D, True), "shared_block_modulation": (6 * D, D, True), "video_head_modulation": (2 * D, D, True),
         "final_linear_video": (C, D, False)}
    for b in range(2):
        p = f"text_embedder.blocks.{b}."
        n.update({p + "qkv": (3 * D, D, True), p + "proj": (D, D, True), p + "ffn_gate": (F, D, True), p + "ffn_up": (F, D, True), p + "ffn_down": (D, F, True)})
    for l in range(L):
        p = f"layers.{l}.proj."
        n.update({p + x: (D, D, False) for x in "qkvo"}); n[p + "ffn_up_gate"] = (2 * F, D, False); n[p + "ffn_down"] = (D, F, False)
    norms = ["final_norm_video"] + [f"text_embedder.blocks.{b}.{x}" for b in range(2) for x in ("norm1", "norm2", "q_norm", "k_norm")] \
        + [f"layers.{l}.{x}" for l in range(L) for x in ("norm1", "norm2", "q_norm", "k_norm")]
    return n, norms
def load_transformer(path):
    cfg = json.loads((Path(path) / "config.json").read_text()); spec = cfg["moss_image_mlx"]["quantization"]
    got = {}
    for f in Path(path).glob("*.safetensors"):
        h, _, _ = __import__("moss_ckpt").read_header(f); got.update({k: v["shape"] for k, v in h.items()})
    n, norms = expected(); want = {}
    for name, (o, i, bias) in n.items():
        quant = not any(s in name for s in spec["skip"]) and i % spec["group_size"] == 0
        if quant:
            bits = __import__("moss_small").bits_for(spec, name)
            want[name + ".weight"] = [o, i * bits // 32]; want[name + ".scales"] = [o, i // spec["group_size"]]; want[name + ".biases"] = [o, i // spec["group_size"]]
        else:
            want[name + ".weight"] = [o, i]
        if bias: want[name + ".bias"] = [o]
    for nm in norms: want[nm + ".weight"] = [D if not ("q_norm" in nm or "k_norm" in nm) else 128]
    missing = set(want) - set(got); extra = set(got) - set(want)
    bad = [k for k in want if k in got and got[k] != want[k]]
    assert not missing and not extra and not bad, (sorted(missing)[:5], sorted(extra)[:5], bad[:5])
    return object()
dit = types.ModuleType("moss_image_mlx.dit"); dit.load_transformer = load_transformer
pkg = types.ModuleType("moss_image_mlx"); sys.modules["moss_image_mlx"] = pkg; sys.modules["moss_image_mlx.dit"] = dit; sys.modules["moss_image_mlx.quantize"] = q
# ---- a ComfyUI-style fp8 checkpoint
import moss_ckpt
inv = {float(v): i for i, v in enumerate(moss_ckpt.F8_E4M3) if np.isfinite(v)}
vals = np.array(sorted(inv)); 
def to_f8(a):
    idx = np.abs(vals[None, :] - a.reshape(-1, 1)).argmin(1); return np.array([inv[vals[i]] for i in idx], np.uint8).reshape(a.shape)
rng = np.random.default_rng(0); tensors = {}; truth = {}
n, norms = expected()
P = "model.diffusion_model."
for name, (o, i, bias) in n.items():
    fname = name.replace("time_embedding.1", "time_embedding.2")
    w = rng.normal(0, 0.05, (o, i)).astype(np.float32)
    if name.startswith("layers.") and name.endswith(("proj.q", "proj.k", "proj.v")): continue
    s = np.float32(0.05 / 2)
    tensors[P + fname + ".weight"] = ("F8_E4M3", to_f8(w / s)); tensors[P + fname + ".scale_weight"] = ("F32", np.array([s], np.float32))
    truth[name] = moss_ckpt.F8_E4M3[to_f8(w / s)] * s
    if bias: tensors[P + fname + ".bias"] = ("F32", rng.normal(0, .01, (o,)).astype(np.float32))
for l in range(L):  # fused qkv
    w = rng.normal(0, 0.05, (3 * D, D)).astype(np.float32); s = np.float32(0.025)
    tensors[P + f"layers.{l}.proj.qkv.weight"] = ("F8_E4M3", to_f8(w / s)); tensors[P + f"layers.{l}.proj.qkv.scale_weight"] = ("F32", np.array([s], np.float32))
    full = moss_ckpt.F8_E4M3[to_f8(w / s)] * s
    for j, x in enumerate("qkv"): truth[f"layers.{l}.proj.{x}"] = full[j * D:(j + 1) * D]
for nm in norms:
    tensors[P + nm + ".weight"] = ("BF16", (np.ones(128 if ("q_norm" in nm or "k_norm" in nm) else D, np.float32).view(np.uint32) >> 16).astype(np.uint16))
tensors["scaled_fp8"] = ("F8_E4M3", np.zeros(0, np.uint8)); tensors[P + "rope.bands"] = ("F32", np.zeros(4, np.float32))
tensors["vae.decoder.conv_in.weight"] = ("F32", np.zeros((2, 2), np.float32))  # a bundled extra: left out
tmp = Path(tempfile.mkdtemp()); ck = tmp / "juggernaut_moss_turbo_v1_fp8_scaled.safetensors"
head, off, blobs = {}, 0, []
for k, (dt, a) in tensors.items():
    b = a.tobytes(); head[k] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}; off += len(b); blobs.append(b)
h = json.dumps(head).encode(); ck.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))
assert moss_ckpt.is_moss_keys(head)
# ---- the base copy (8 GB Macs' small mix)
import moss_small
base = tmp / "base"; (base / "transformer").mkdir(parents=True); (base / "text_encoder").mkdir(); (base / "vae").mkdir(); (base / "model_index.json").write_text("{}")
spec = moss_small.small_spec(64, DIT_SKIP, L)
(base / "transformer" / "config.json").write_text(json.dumps({"dim": D, "ffn_dim": F, "num_heads": 2, "num_layers": L, "text_dim": T, "latent_channels": C,
                                                             "moss_image_mlx": {"format": "x", "quantization": spec}}))
import moss_worker
moss_worker.send = lambda m: None
out = tmp / "out"
p = moss_worker.Worker().convert({"file": str(ck), "base": str(base), "out": str(out)})
print("converted:", p, sorted(x.name for x in Path(p).iterdir()))
# the values: dequantize one layer and compare with the fp8 truth
r = moss_ckpt.Reader(next(Path(p, "transformer").glob("*.safetensors")))
w8 = moss_ckpt.weight(moss_ckpt.Reader(ck), *moss_ckpt.plan(moss_ckpt.Reader(ck).keys())["layers.1.proj.v.weight"])
assert np.allclose(w8, truth["layers.1.proj.v"]), "the v part of the fused qkv isn't the original's"
assert np.allclose(moss_ckpt.weight(moss_ckpt.Reader(ck), *moss_ckpt.plan(moss_ckpt.Reader(ck).keys())["time_embedding.1.weight"]), truth["time_embedding.1"])
links = {x.name: x.is_symlink() for x in Path(p).iterdir()}
assert links["text_encoder"] and links["vae"] and not links["transformer"]
print("ok: every layer there with the right shapes and bits; extras left out;", len(SAVED), "part file(s)")
shutil.rmtree(tmp)

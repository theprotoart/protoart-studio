"""🧪 Plato's Key test, MLX side (run with the fast engine's Python by labs_platos.py, like h3_worker.py).

  python h3_platos_worker.py states <weights> <tokenizer> <prompts.json> <layers> <out folder> [chunk]
      the hidden states of a Qwen3 / Qwen3-VL language model for every prompt, at the given layers ("12,24,36";
      i = the input of layer i, the number of layers = the last layer's output before the final norm, which is what
      MiniMax-H3-Image reads from its 32B prompt reader). Streams the model one layer at a time and pushes a whole
      chunk of prompts through each layer, so one pass over the model serves many prompts. Saves chunk_NNN.npz
      (float16, one row per token, position 0 left out) and first_NNN.npz (position 0, by token id).
  python h3_platos_worker.py check <weights> <tokenizer> <prompt>
      this pass against h3-image-mlx's own encode() on one prompt (relative difference).
  python h3_platos_worker.py embed <weights> <tokenizer> <map.npz> <first.npz> <prompt> <out .safetensors>
      a prompt read by the small model and mapped into the 32B's space: H3-Image's embedding.safetensors.

Progress is JSON lines on stdout."""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "vendor"))
sys.path.insert(0, str(HERE))


def out(**kw):
    print(json.dumps(kw), flush=True)


def model(path):
    import h3_worker
    core = h3_worker.patch()  # also reads the app's 4-bit copy of the 32B reader
    core.backend.set("portable")
    w = core.Weights(path, resident=True)  # one layer kept while every prompt goes through it; release() after
    lm = "model.language_model." if any(k.startswith("model.language_model.layers.") for k in w.header) else "model."
    layers = sum(k.startswith(lm + "layers.") and k.endswith(".input_layernorm.weight") for k in w.header)
    return core, w, lm, layers


def layer(core, w, lm, i, x):
    """One Qwen3 decoder layer on one prompt (text only), as h3-image-mlx's text.encode does it."""
    import mlx.core as mx
    p = f"{lm}layers.{i}."
    h = core.norm(x, w[p + "input_layernorm.weight"], 1e-6)
    att = p + "self_attn."
    q, k, v = (core.heads(w.linear(att + n + "_proj", h), 128) for n in ("q", "k", "v"))
    q, k = (core.norm(t, w[att + n + "_norm.weight"], 1e-6) for t, n in ((q, "q"), (k, "k")))
    q, k = (mx.fast.rope(t, 128, traditional=False, base=5_000_000, scale=1.0, offset=0) for t in (q, k))
    x = x + w.linear(att + "o_proj", core.attention(q, k, v, mask="causal"))
    h = core.norm(x, w[p + "post_attention_layernorm.weight"], 1e-6)
    g = w.linear(p + "mlp.gate_proj", h)
    return x + w.linear(p + "mlp.down_proj", (g * mx.sigmoid(g)) * w.linear(p + "mlp.up_proj", h))


def states(core, w, lm, layers, ids_list, want, on_layer=lambda i: None):
    """{layer index: [array (tokens, dim) per prompt]} for a list of token-id lists."""
    import mlx.core as mx
    from h3_image_mlx.text import embed
    xs = [embed(w, lm + "embed_tokens.weight", ids) for ids in ids_list]
    got = {i: [] for i in want}
    for i in range(layers + 1):
        if i in got:
            got[i] = [np.array(x.astype(mx.float32)) for x in xs]
        if i == layers or i >= max(want):  # nothing past the last layer asked for is needed
            break
        nxt = []
        for x in xs:
            y = layer(core, w, lm, i, x)
            mx.eval(y)
            nxt.append(y)
        xs = nxt
        w.release()
        on_layer(i + 1)
    return got


def tokenize(tokenizer, prompts):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer))
    return [tok.encode(p, add_special_tokens=False).ids[:512] or [0] for p in prompts]


def cmd_states(weights, tokenizer, prompts_file, layers_arg, out_dir, chunk=200):
    import mlx.core as mx
    mx.set_cache_limit(96 << 20)
    prompts = json.loads(Path(prompts_file).read_text())
    core, w, lm, n_layers = model(weights)
    # "final", a layer number, or a share of the depth ("0.5" = the middle layer)
    want = sorted({n_layers if x == "final" else round(float(x) * n_layers) if "." in x else int(x)
                   for x in str(layers_arg).split(",") if x})
    if any(i < 0 or i > n_layers for i in want):
        raise SystemExit(f"layers must be 0…{n_layers}")
    ids = tokenize(tokenizer, prompts)
    vocab = w.header[lm + "embed_tokens.weight"]["shape"][0]
    if max(max(x) for x in ids) >= vocab:
        raise SystemExit(f"the tokenizer gives ids past this model's {vocab}-word vocabulary: not the same tokenizer")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks = [range(a, min(a + chunk, len(ids))) for a in range(0, len(ids), chunk)]
    out(type="start", layers=n_layers, want=want, prompts=len(ids), chunks=len(chunks), tokens=sum(map(len, ids)))
    for c, r in enumerate(chunks):
        dest = out_dir / f"chunk_{c:03d}.npz"
        if dest.exists():
            continue  # done in an earlier run (the test can be stopped and carried on)
        t = time.time()
        got = states(core, w, lm, n_layers, [ids[j] for j in r], want,
                     on_layer=lambda i, c=c: out(type="progress", chunk=c + 1, chunks=len(chunks), layer=i, layers=n_layers))
        lengths = np.array([len(ids[j]) for j in r])
        np.savez(out_dir / f"first_{c:03d}.npz", ids=np.array([ids[j][0] for j in r]),
                 **{f"L{i}": np.stack([s[0] for s in got[i]]).astype(np.float16) for i in want})
        tmp = out_dir / f"chunk_{c:03d}.tmp.npz"
        np.savez(tmp, lengths=lengths, prompts=np.array(list(r)),
                 **{f"L{i}": np.concatenate([s[1:] for s in got[i]]).astype(np.float16) for i in want})
        tmp.replace(dest)
        out(type="chunk", chunk=c + 1, chunks=len(chunks), seconds=round(time.time() - t, 1))
    out(type="done", layers=n_layers, want=want)


def cmd_embed(weights, tokenizer, map_file, first_file, prompt, dest):
    import mlx.core as mx
    import platos_key
    m = platos_key.load(map_file)
    layer_i = int(m["layer"])
    core, w, lm, n_layers = model(weights)
    ids = tokenize(tokenizer, [prompt])[0]
    a = states(core, w, lm, n_layers, [ids], [layer_i])[layer_i][0]
    b = platos_key.apply(m, a)
    first = np.load(first_file)  # the 32B's own state for the first token, when that token was seen while fitting
    hit = np.nonzero(first["ids"] == ids[0])[0]
    if hit.size:
        b[0] = first["states"][hit[0]].astype(np.float64)
    mx.save_safetensors(str(dest), {"embedding": mx.array(b.astype(np.float32)).astype(mx.bfloat16),
                                    "tags": mx.ones((len(ids),), dtype=mx.int32)})
    out(type="done", tokens=len(ids), first_known=bool(hit.size))


def cmd_check(weights, tokenizer, prompt):
    """This worker's pass against h3-image-mlx's own encode(), on one prompt: they must agree (else the fit would be
    aimed at the wrong states and the test would blame Plato's Key for it)."""
    import mlx.core as mx
    from h3_image_mlx.text import encode
    core, w, lm, n_layers = model(weights)
    mine = states(core, w, lm, n_layers, tokenize(tokenizer, [prompt]), [n_layers])[n_layers][0]
    theirs = np.array(encode(weights, tokenizer, prompt)[0].astype(mx.float32))
    rel = float(np.linalg.norm(mine - theirs) / (np.linalg.norm(theirs) + 1e-9))
    out(type="done", rel=rel, tokens=int(mine.shape[0]))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "states":
        cmd_states(a[1], a[2], a[3], a[4], a[5], int(a[6]) if len(a) > 6 else 200)
    elif a[0] == "embed":
        cmd_embed(*a[1:7])
    elif a[0] == "check":
        cmd_check(a[1], a[2], a[3])
    else:
        raise SystemExit(f"unknown command {a[0]}")

"""SDXL / Pony / Illustrious on the Apple GPU with MLX (the fast engine's own Python, venv-mlx): Create and Change it.

Like DiffusionBee's engine: weights read lazily from the files already on the Mac (your checkpoint, or the 8-bit
copies Protoart made), the big layers kept 8-bit on Macs under 16 GB, fused attention, half precision, and the
prompt's cross-attention worked out once per picture. JSON lines over stdin/stdout, like mlx_worker.py:

  in : {"cmd": "load", "key", "file", "unet_sdnq", "dirs": {part: folder}, "recipe": folder, "vae_file", "bits",
        "te_bits", "attn_mb"}
       {"cmd": "generate", "prompt", "negative_prompt", "width", "height", "steps", "cfg", "seed", "sampler",
        "clip_skip", "loras": [[path, weight]], "init_image", "strength", "cfg_rescale", "preview", "out"}
       {"cmd": "cancel"} / {"cmd": "quit"}
  out: {"type": "ready"|"status"|"progress"|"preview"|"loaded"|"done"|"error", ...}
"""
import glob
import json
import math
import os
import sys
import threading
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_out_lock = threading.Lock()
cancel = threading.Event()


def send(msg):
    with _out_lock:
        sys.stdout.write(json.dumps(msg) + "\n")
        sys.stdout.flush()


class Cancelled(Exception):
    pass


class Tok:
    """The few tokenizer calls prompt_weights needs: the plain `tokenizers` library (tokenizer.json), or transformers'
    CLIPTokenizer for folders with only vocab.json + merges.txt (SD 1.5's)."""

    class _Out:
        def __init__(self, ids):
            self.input_ids = ids

    def __init__(self, folder):
        self.extra, self._pat = {}, None  # embeddings: name -> their new token ids
        if not os.path.exists(os.path.join(folder, "tokenizer.json")):
            from transformers import CLIPTokenizer
            h = CLIPTokenizer.from_pretrained(folder)
            self._enc = lambda t: list(h(t, add_special_tokens=False).input_ids)
            self._tid = h.convert_tokens_to_ids
            self.bos_token_id, self.eos_token_id = h.bos_token_id, h.eos_token_id
            self.pad_token_id = h.pad_token_id if h.pad_token_id is not None else h.eos_token_id
            return
        from tokenizers import Tokenizer
        self.t = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
        self._enc = lambda t: self.t.encode(t, add_special_tokens=False).ids
        self._tid = self.t.token_to_id
        try:
            conf = json.load(open(os.path.join(folder, "tokenizer_config.json")))
        except OSError:
            conf = {}

        def tok_id(name, default):
            v = conf.get(name)
            v = v.get("content") if isinstance(v, dict) else v
            i = self.t.token_to_id(v) if v else None
            return i if i is not None else default
        self.bos_token_id = tok_id("bos_token", self.t.token_to_id("<|startoftext|>"))
        self.eos_token_id = tok_id("eos_token", self.t.token_to_id("<|endoftext|>"))
        self.pad_token_id = tok_id("pad_token", self.eos_token_id)

    def set_extra(self, extra):
        import re
        self.extra = {k.lower(): v for k, v in extra.items()}
        self._pat = re.compile("|".join(r"(?<![\w-])" + re.escape(k) + r"(?![\w-])" for k in extra), re.I) if extra else None

    def __call__(self, text, add_special_tokens=False, truncation=False):
        if self._pat is None:
            return self._Out(self._enc(text))
        ids, at = [], 0
        for m in self._pat.finditer(text):  # an embedding's name becomes its own vectors
            ids += self._enc(text[at:m.start()]) + self.extra[m.group(0).lower()]
            at = m.end()
        return self._Out(ids + self._enc(text[at:]))

    def convert_tokens_to_ids(self, tok):
        return self._tid(tok)


TOKENS = "text_model.embeddings.token_embedding.weight"


def _mac_memory():
    """Free memory and swap in use (macOS), for the log: a slow picture is usually a Mac short of memory."""
    try:
        import subprocess
        sw = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=3).stdout
        used = sw.split("used =")[1].split()[0] if "used =" in sw else "?"
        vm = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=3).stdout
        page = 16384 if "16384" in vm.splitlines()[0] else 4096
        val = {l.split(":")[0]: int(l.split(":")[1].strip().rstrip(".")) for l in vm.splitlines()[1:] if ":" in l
               and l.split(":")[1].strip().rstrip(".").isdigit()}
        free = (val.get("Pages free", 0) + val.get("Pages inactive", 0)) * page / 2**30
        return f"Mac free {free:.1f} GB, swap used {used}"
    except Exception:  # noqa: BLE001
        return "Mac memory unknown"


def _sdnq(raw):
    """{name: array} from a file that may hold SDNQ 8-bit layers (int8 weight + its .scale) -> names with those as
    ("sdnq", int8, scale) for ops.Weights to unpack."""
    import mlx.core as mx
    out = {}
    for k, v in raw.items():
        if k.endswith(".scale") and k[: -len(".scale")] + ".weight" in raw:
            continue
        s = raw.get(k[: -len(".weight")] + ".scale") if k.endswith(".weight") else None
        out[k] = ("sdnq", v, s) if s is not None and v.dtype == mx.int8 else v
    return out


def _load_some(path, skip=()):
    """The tensors of a .safetensors file whose names don't start with `skip`, read one by one (not the whole file)."""
    import mlx.core as mx
    try:
        from safetensors import safe_open
        out = {}
        with safe_open(path, framework="mlx") as f:
            for k in f.keys():
                if not k.startswith(skip):
                    out[k] = f.get_tensor(k)
        return out
    except Exception as e:  # noqa: BLE001  (e.g. a bfloat16 file): the whole file, as before
        print(f"[sdxl-mlx] reading parts of the file didn't work ({e}); reading all of it", file=sys.stderr, flush=True)
        return {k: v for k, v in mx.load(path).items() if not k.startswith(skip)}


def _load_from(m, skip):
    """A checkpoint's parts. On an external drive (slow to read, and it may sleep) the parts are read there once and
    kept on this Mac (m["local_copy"], half precision), then read from that copy."""
    import mlx.core as mx
    lc = m.get("local_copy")
    if lc:  # (one copy per set of parts read: with or without the picture model / the image decoder)
        tag = "".join(sorted(p[0] for p in skip)) or "all"
        lc = lc[: -len(".safetensors")] + f"-{tag}.safetensors"
    if lc and os.path.exists(lc):
        try:
            got = _load_some(lc, skip)
            if got:
                print(f"[sdxl-mlx] read from the copy on this Mac ({os.path.basename(lc)})", file=sys.stderr, flush=True)
                return got
        except Exception as e:  # noqa: BLE001  (a damaged copy: read the original, and make the copy again)
            print(f"[sdxl-mlx] the copy on this Mac didn't read ({e})", file=sys.stderr, flush=True)
    got = _load_some(m["file"], skip)
    if lc:
        try:
            import shutil
            half = {k: (v.astype(mx.float16) if v.dtype in (mx.float32, mx.bfloat16) else v) for k, v in got.items()}
            need = sum(v.nbytes for v in half.values())
            folder = os.path.dirname(lc)
            os.makedirs(folder, exist_ok=True)
            if shutil.disk_usage(folder).free - need > 10 * 2**30:  # (only with room to spare on this Mac)
                import re
                base = os.path.basename(m["local_copy"])[: -len(".safetensors")]
                stem, version = base.rsplit("_", 2)[0], "_".join(base.rsplit("_", 2)[1:])
                for old in glob.glob(os.path.join(folder, stem + "_*.safetensors")):  # an earlier version of the file
                    hit = re.fullmatch(r"(\d+_\d+)(-\w+)?\.safetensors", os.path.basename(old)[len(stem) + 1:])
                    if hit and hit.group(1) != version:
                        os.remove(old)
                tmp = lc + ".part.safetensors"
                mx.save_safetensors(tmp, half)
                os.replace(tmp, lc)
                print(f"[sdxl-mlx] kept a copy on this Mac ({need / 2**30:.1f} GB): the next load is quicker",
                      file=sys.stderr, flush=True)
                got = half
        except Exception as e:  # noqa: BLE001  (no copy: still loads from the drive)
            print(f"[sdxl-mlx] couldn't keep a copy on this Mac ({e})", file=sys.stderr, flush=True)
    return got


def _one_file(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.safetensors")))
    fp16 = [f for f in files if ".fp16." in f]
    if not files:
        raise FileNotFoundError(f"no weights in {folder}")
    return (fp16 or files)[0]


def _cfg(folder):
    return json.load(open(os.path.join(folder, "config.json")))


class Engine:
    def __init__(self):
        self.key = None
        self.unet = self.te1 = self.te2 = self.vae = None
        self.lora_key = None
        self.emb_key = None
        self.writer = None  # the prompt writer's small model (mlx_text), kept once used
        self.cn, self.cn_key = None, None  # the ControlNet in use (one at a time)
        self.ipa, self.ipa_key = None, None  # 🖼 the image prompt adapter in use
        self.enc_cache = {}
        self.sd15 = False

    # ------------------------------------------------------------------ load
    def load(self, m):
        import mlx.core as mx
        from mlx_sd import convert
        from mlx_sd.clip import CLIPText
        from mlx_sd.unet import UNet
        from mlx_sd.vae import VAE
        if m.get("key") == self.key and self.unet is not None:
            return
        self.unet = self.te1 = self.te2 = self.vae = None
        self.cn, self.cn_key = None, None
        self.ipa, self.ipa_key = None, None
        self.key, self.lora_key, self.emb_key, self.enc_cache = None, None, None, {}
        mx.clear_cache()
        if m.get("cache_gb"):
            mx.set_cache_limit(int(float(m["cache_gb"]) * 2**30))
        rec, dirs = m["recipe"], m.get("dirs") or {}
        self.sd15 = m.get("family") == "sd15"
        self.ucfg = _cfg(os.path.join(rec, "unet"))
        vcfg = _cfg(os.path.join(rec, "vae"))
        try:
            self.zeros_for_empty = bool(json.load(open(os.path.join(rec, "model_index.json"))).get(
                "force_zeros_for_empty_prompt", False))  # (SDXL's says true; SD 1.5 encodes an empty negative)
        except OSError:
            self.zeros_for_empty = not self.sd15
        started = time.time()
        # a single-file checkpoint: read only the parts used (not the picture model when its 8-bit copy is used,
        # which was ~5 GB more to read from the drive)
        skip = ("model.diffusion_model.",) if m.get("unet_sdnq") else ()
        if m.get("vae_file"):
            skip += ("first_stage_model.", "vae.")
        parts = convert.split(_load_from(m, skip)) if m.get("file") else {}

        send({"type": "status", "msg": "Loading the text readers…"})
        te1 = _sdnq(mx.load(_one_file(dirs["text_encoder"]))) if dirs.get("text_encoder") else parts["te1"]
        self.te1 = CLIPText(dict(te1), _cfg(os.path.join(rec, "text_encoder")))
        self.tok1 = Tok(os.path.join(rec, "tokenizer"))
        if self.sd15:
            self.te2 = self.tok2 = None
        else:
            te2 = _sdnq(mx.load(_one_file(dirs["text_encoder_2"]))) if dirs.get("text_encoder_2") \
                else convert.open_clip(parts["te2"])
            self.te2 = CLIPText(dict(te2), _cfg(os.path.join(rec, "text_encoder_2")), bits=m.get("te_bits"))
            self.tok2 = Tok(os.path.join(rec, "tokenizer_2"))
            del te2
        mx.eval(list(self.te1.w.values()), list(self.te2.w.values()) if self.te2 else [])
        del te1
        parts.pop("te1", None), parts.pop("te2", None)
        self.vocab = {1: self.te1.w[TOKENS]}  # (embeddings add rows after these)
        if self.te2:
            self.vocab[2] = self.te2.w[TOKENS]

        send({"type": "status", "msg": "Loading the image decoder…"})
        if m.get("vae_file"):
            v = mx.load(m["vae_file"])
            vw = convert.split(v)["vae"] or v
        else:
            vw = _sdnq(mx.load(_one_file(dirs["vae"]))) if dirs.get("vae") else parts["vae"]
        self.vae = VAE(convert.vae(dict(vw), vcfg), vcfg)
        mx.eval(list(self.vae.w.values()))
        del vw
        parts.pop("vae", None)

        send({"type": "status", "msg": "Loading the picture model" + (" (8-bit)…" if m.get("bits") else "…")})
        if m.get("unet_sdnq"):
            uw = _sdnq(mx.load(m["unet_sdnq"]))  # (each layer's 8-bit original goes as soon as it's converted)
        elif dirs.get("unet"):
            uw = _sdnq(mx.load(_one_file(dirs["unet"])))  # (an 8-bit folder is read the same way)
        else:
            uw = convert.unet(parts["unet"], self.ucfg)
        parts = None
        self.unet = UNet(uw, self.ucfg, bits=m.get("bits"), attn_mb=m.get("attn_mb") or 0)
        mx.eval(list(self.unet.w.values()))
        del uw
        import gc
        gc.collect()
        mx.clear_cache()
        self.key = m.get("key")
        print(f"[sdxl-mlx] loaded in {time.time() - started:.1f}s; memory {mx.get_active_memory() / 2**30:.1f} GB "
              f"(peak while loading {mx.get_peak_memory() / 2**30:.1f} GB)", file=sys.stderr, flush=True)
        mx.reset_peak_memory()  # (the picture's own peak is reported after it)

    # ------------------------------------------------------------------ the prompt writer
    def write(self, a):
        import mlx_text
        if self.writer is None or self.writer.folder != a["folder"]:
            import mlx.core as mx
            self.writer = None
            mx.clear_cache()  # (memory the picture model's last picture left for reuse)
            started = time.time()
            self.writer = mlx_text.Writer(a["folder"], bits=a.get("bits"), block_file=a.get("block_file"))
            print(f"[writer] loaded {os.path.basename(a['folder'].rstrip('/'))} in {time.time() - started:.1f}s",
                  file=sys.stderr, flush=True)
        started = time.time()
        text = self.writer.write(a["messages"], max_tokens=int(a.get("max_tokens") or 150),
                                 temperature=float(a.get("temperature") or 0.8), top_p=float(a.get("top_p") or 0.92),
                                 rep=float(a.get("rep") or 1.0), ngram=int(a.get("ngram") or 0),
                                 progress=lambda n, m: send({"type": "progress", "step": n, "steps": m}),
                                 cancelled=cancel.is_set)
        if cancel.is_set():
            raise Cancelled()
        print(f"[writer] {len(text.split())} words in {time.time() - started:.1f}s", file=sys.stderr, flush=True)
        return text

    # ------------------------------------------------------------------ LoRAs
    def set_controlnet(self, c):
        """c: {"file", "bits"?} -> the ControlNet loaded (kept for the next picture), or None (let go: its memory
        goes back). diffusers-named weights: SD 1.5 / SDXL ControlNets and Union ProMax."""
        import mlx.core as mx
        from mlx_sd.controlnet import ControlNet
        key = (c["file"], c.get("bits")) if c else None
        if key == self.cn_key:
            return
        self.cn, self.cn_key = None, None
        mx.clear_cache()
        if not c:
            return
        t0 = time.time()
        send({"type": "status", "msg": "Loading the ControlNet" + (" (8-bit)…" if c.get("bits") else "…")})
        w = dict(mx.load(c["file"]))
        if "conv_in.weight" not in w or "controlnet_mid_block.weight" not in w:
            raise RuntimeError("that ControlNet file isn't in the layout the fast engine reads")
        self.cn = ControlNet(w, self.ucfg, bits=c.get("bits"), attn_mb=self.unet.attn_mb)
        del w
        mx.eval(list(self.cn.w.values()) + [t for q in self.cn.q.values() for t in q])
        self.cn_key = key
        print(f"[sdxl-mlx] ControlNet {os.path.basename(c['file'])}{' (Union)' if self.cn.union else ''} loaded in "
              f"{time.time() - t0:.1f}s; in use {mx.get_active_memory() / 2**30:.1f} GB", file=sys.stderr, flush=True)

    def load_image_prompts(self, ips):
        """🖼 ips: [{"file": the adapter (.safetensors), "embeds": .npz with cond / uncond (and for 👤 FaceID, clip /
        clip_uncond: the face picture's), "scale", "take": all / style / layout, "bits"?}, …] (a dict for one), or
        None (no image prompt: the adapters' memory goes back). Adapters are kept by file for the next picture."""
        import mlx.core as mx
        from mlx_sd import ip_adapter
        ips = [ips] if isinstance(ips, dict) else list(ips or [])
        keys = [(ip["file"], ip.get("bits")) for ip in ips]
        if self.ipa_key != keys:  # (adapters no longer used go)
            have = dict(zip(self.ipa_key or [], self.ipa or []))
            self.ipa, self.ipa_key = None, None
            mx.clear_cache()
            loaded = []
            for ip, k in zip(ips, keys):
                if k not in have:
                    send({"type": "status", "msg": "Loading the image prompt adapter…"})
                    have[k] = ip_adapter.IPAdapter(dict(mx.load(ip["file"])), bits=ip.get("bits"))
                loaded.append(have[k])
            have = None
            self.ipa, self.ipa_key = (loaded, keys) if ips else (None, None)

    def _ip_loras(self):
        """👤 FaceID's built-in LoRA (weight 1), with the adapter in use: (a key, {UNet module: [(down, up, s)]})."""
        from mlx_sd import ip_adapter
        extra = {}
        for ipa in self.ipa or []:
            if ipa.lora_raw:
                for k, v in ipa.unet_loras(ip_adapter.attn_names(self.unet.w)).items():
                    extra.setdefault(k, []).extend(v)
        return (tuple(self.ipa_key or ()), extra) if extra else None

    def set_image_prompt(self, ips, use_cfg):
        import mlx.core as mx
        import numpy as np
        from mlx_sd import ip_adapter
        ips = [ips] if isinstance(ips, dict) else list(ips or [])
        if not ips:
            self.unet.clear_ip()
            return
        names = ip_adapter.attn2_names(self.unet.w)
        sets = []
        for ip, ipa in zip(ips, self.ipa):
            e = np.load(ip["embeds"])
            pair = (lambda c, u: mx.array(np.concatenate([u, c]) if use_cfg else c))
            emb = pair(e["cond"], e["uncond"])
            clip = pair(e["clip"], e["clip_uncond"]) if "clip" in e.files else None
            tokens = ipa.tokens(emb, clip=clip)
            scales = ip_adapter.layer_scales(names, float(ip.get("scale", 0.6)), ip.get("take"),
                                             "sd15" if self.sd15 else "sdxl")
            sets.append((ipa, tokens, scales))
        self.unet.set_ip(sets)

    def set_loras(self, loras, extra=None):
        """loras: [(file, weight)]; extra: (key, {UNet module: [(down, up, s)]}) from 👤 FaceID, added to the UNet's."""
        import mlx.core as mx
        from mlx_sd import lora as L
        key = (tuple((p, round(float(w), 4)) for p, w in loras or []), extra[0] if extra else None)
        if key == self.lora_key:
            return
        where = L.targets({"unet": [k[:-7] for k in self.unet.w if k.endswith(".weight")],
                           "te1": [k[:-7] for k in self.te1.w if k.endswith(".weight")],
                           "te2": [k[:-7] for k in self.te2.w if k.endswith(".weight")] if self.te2 else []}, self.ucfg)
        got = []
        for path, w in loras or []:
            send({"type": "status", "msg": f"Loading LoRA {os.path.basename(path).rsplit('.', 1)[0]}…"})
            got.append(L.read(mx.load(path), float(w), where))
            layers = [it for part in got[-1].values() for items in part.values() for it in items]
            conv = sum(1 for d, _u, _s in layers if d.ndim == 4 and d.shape[2] > 1)
            ranks = sorted({int(d.shape[0]) for d, _u, _s in layers})
            print(f"[sdxl-mlx] LoRA {os.path.basename(path)}: {len(layers)} layers, {conv} 3x3 conv, rank {ranks}",
                  file=sys.stderr, flush=True)
        allp = L.merge(got)
        unet_l = dict(allp.get("unet", {}))
        for k, v in (extra[1] if extra else {}).items():
            unet_l[k] = list(unet_l.get(k, [])) + list(v)
        self.unet.set_loras(unet_l)
        self.te1.set_loras(allp.get("te1", {}))
        if self.te2:
            self.te2.set_loras(allp.get("te2", {}))
        mx.eval([t for mod in (self.unet, self.te1, self.te2) if mod for items in mod.lora.values() for d, u, _ in items
                 for t in (d, u)])
        self.lora_key, self.enc_cache = key, {}

    # ------------------------------------------------------------------ embeddings
    def set_embeddings(self, embs):
        """embs: [{"name", "file"}] (SDXL .safetensors: clip_l (n, 768) and clip_g (n, 1280)). Each name gets n new
        tokens whose vectors are the file's, in both text readers."""
        import mlx.core as mx
        key = tuple((e["name"], e["file"]) for e in embs or [])
        if key == self.emb_key:
            return
        rows = {i: [v] for i, v in self.vocab.items()}
        extra, nxt = {}, self.vocab[1].shape[0]
        for e in embs or []:
            d = mx.load(e["file"])
            if self.sd15:  # SD 1.5: one 768-wide table (usually "emb_params")
                l = d.get("emb_params")
                if l is None:
                    l = next(v for v in d.values() if v.ndim in (1, 2) and v.shape[-1] == 768)
                g = None
            else:
                l, g = d["clip_l"], d["clip_g"]
            l = l if l.ndim == 2 else l[None]
            extra[e["name"]] = list(range(nxt, nxt + l.shape[0]))
            nxt += l.shape[0]
            rows[1].append(l.astype(self.vocab[1].dtype))
            if g is not None:
                rows[2].append((g if g.ndim == 2 else g[None]).astype(self.vocab[2].dtype))
        self.te1.w[TOKENS] = mx.concatenate(rows[1]) if len(rows[1]) > 1 else self.vocab[1]
        self.tok1.set_extra(extra)
        if self.te2:
            self.te2.w[TOKENS] = mx.concatenate(rows[2]) if len(rows[2]) > 1 else self.vocab[2]
            self.tok2.set_extra(extra)
        self.emb_key, self.enc_cache = key, {}

    # ------------------------------------------------------------------ prompts
    def _run(self, c1, c2, layer):
        import mlx.core as mx

        def enc(te, chunks):
            ids = mx.array([c[0] for c in chunks])
            outs, pooled = te(ids, eos=self.tok1.eos_token_id)
            z = outs[-layer]
            if self.sd15:  # SD 1.5 reads the last layer (or an earlier one with CLIP skip) after the final norm
                z = te._ln(z, "text_model.final_layer_norm")
            w = mx.array([c[1] for c in chunks], dtype=mx.float32)[..., None]
            zf = z.astype(mx.float32)
            if any(x != 1.0 for c in chunks for x in c[1]):  # A1111: weight the words, keep the chunk's average
                orig = zf.mean(axis=(1, 2), keepdims=True)
                zf = zf * w
                new = zf.mean(axis=(1, 2), keepdims=True)
                zf = zf * mx.where(new != 0, orig / new, 1.0)
            return zf.reshape(1, -1, z.shape[-1]), pooled
        a, _ = enc(self.te1, c1)
        if self.sd15:
            return a, None
        b, pooled = enc(self.te2, c2)
        return mx.concatenate([a, b], axis=-1), pooled[:1].astype(mx.float32)

    def encode(self, prompt, negative, clip_skip, use_cfg):
        import mlx.core as mx
        import prompt_weights as pw
        key = (prompt, negative, clip_skip, use_cfg)
        if key in self.enc_cache:
            return self.enc_cache[key]
        # A1111 numbering: SDXL always reads the second-to-last layer (its "2"); SD 1.5's 1 is the last layer
        layer = max(1, int(clip_skip or 1)) if self.sd15 else 2 + max(0, int(clip_skip or 2) - 2)
        tok2 = self.tok2 or self.tok1  # (SD 1.5: one tokenizer; the second set of chunks isn't used)
        p1, p2 = pw.tokenize_chunks(None, self.tok1, prompt), pw.tokenize_chunks(None, tok2, prompt)
        n1, n2 = pw.tokenize_chunks(None, self.tok1, negative), pw.tokenize_chunks(None, tok2, negative)
        n = max(len(p1), len(p2), len(n1), len(n2)) if use_cfg else max(len(p1), len(p2))
        e1, e2 = pw.tokenize_chunks(None, self.tok1, "")[0], pw.tokenize_chunks(None, tok2, "")[0]
        pe, pp = self._run(pw._pad_to(p1, n, e1), pw._pad_to(p2, n, e2), layer)
        out = {"pe": pe, "pp": pp}
        if use_cfg:
            if not (negative or "").strip() and self.zeros_for_empty:
                ne, npool = mx.zeros_like(pe), (mx.zeros_like(pp) if pp is not None else None)
            else:
                ne, npool = self._run(pw._pad_to(n1, n, e1), pw._pad_to(n2, n, e2), layer)
            out.update(ne=ne, np=npool)
        mx.eval([v for v in out.values() if v is not None])
        self.enc_cache = {key: out}
        return out

    # ------------------------------------------------------------------ pictures
    def generate(self, a):
        import numpy as np
        import mlx.core as mx
        from PIL import Image
        from mlx_sd import sampling
        for part in (self.unet, self.vae, getattr(self, "cn", None)):  # 🧱 Seamless: the picture tiles
            if part is not None:
                part.circular = bool(a.get("seamless"))
        ips = a.get("ips") or a.get("ip")
        self.load_image_prompts(ips)
        self.set_loras(a.get("loras"), extra=self._ip_loras())
        self.set_embeddings(a.get("embeddings"))
        w, h = int(a["width"]) // 8 * 8, int(a["height"]) // 8 * 8
        cfg = float(a.get("cfg") or 0)
        use_cfg = cfg > 1
        enc = self.encode(a.get("prompt") or "", a.get("negative_prompt") or "", a.get("clip_skip"), use_cfg)
        ctx = mx.concatenate([enc["ne"], enc["pe"]]) if use_cfg else enc["pe"]
        self.unet.prepare(ctx)
        self.unet.freeu = a.get("freeu") or None
        self.set_image_prompt(ips, use_cfg)
        ctl = a.get("control")
        if ctl or a.get("drop_controlnet"):
            self.set_controlnet(ctl)
        cmap = None
        if ctl:  # the map at the picture's size, 0..1 RGB, once per row of the batch
            self.cn.prepare(ctx)
            im = Image.open(ctl["map"]).convert("RGB").resize((w, h), Image.LANCZOS)
            cmap = mx.array(np.asarray(im, dtype=np.float32) / 255.0)[None]
            cmap = mx.broadcast_to(cmap, (ctx.shape[0],) + cmap.shape[1:]).astype(mx.float16)
            c_scale, c_start, c_end = float(ctl.get("scale", 1.0)), float(ctl.get("start", 0.0)), float(ctl.get("end", 1.0))
            c_mode = ctl.get("mode")
        added = None
        if not self.sd15:  # SDXL: the pooled prompt and the size it's made at
            pooled = mx.concatenate([enc["np"], enc["pp"]]) if use_cfg else enc["pp"]
            tids = mx.array([[h, w, 0, 0, h, w]] * ctx.shape[0], dtype=mx.float32)
            added = (pooled.astype(mx.float16), tids)
        method, karras = sampling.SUPPORTED[a.get("sampler") or "dpmpp_2m_karras"]
        steps = max(1, int(a["steps"]))
        lcm = method == "lcm"  # ⚡ Fast mode (with the LCM LoRA): its own schedule and steps
        if lcm:
            ts, sigmas = sampling.lcm_timesteps(steps), None
            ac = sampling.train_alphas()
        else:
            sigmas, ts = sampling.schedule(steps, karras)
        key = mx.random.key(int(a["seed"]) % 2**32)
        k_init, key = mx.random.split(key)
        shape = (1, h // 8, w // 8, 4)
        start = 0
        n0 = mx.random.normal(shape, key=k_init)
        vs = float(a.get("var_strength") or 0)
        if vs > 0:  # 🎲 Small change: this seed's noise, nudged towards another seed's (engine.variation_noise)
            k_var, _ = mx.random.split(mx.random.key(int(a.get("var_seed") or 0) % 2**32))
            n0 = slerp(min(1.0, vs), n0, mx.random.normal(shape, key=k_var))
        mlat, x0 = None, None
        if a.get("mask") and a.get("init_image"):  # 🖌 inpaint / ↔ expand with an ordinary model, as diffusers'
            # inpaint pipelines do for a 4-channel UNet: the mask at the picture's size, made 0 / 1, then every 8th pixel
            mk = Image.open(a["mask"]).convert("L").resize((w, h), Image.LANCZOS)
            mb = (np.asarray(mk, dtype=np.float32) / 255.0 >= 0.5).astype(np.float32)[::8, ::8]
            mlat = mx.array(mb)[None, :, :, None]
        if a.get("init_image"):
            img = Image.open(a["init_image"]).convert("RGB").resize((w, h), Image.LANCZOS)
            arr = mx.array(np.asarray(img, dtype=np.float32) / 127.5 - 1.0)[None]
            x0 = self.vae.encode(arr)
            strength = max(0.01, min(1.0, float(a.get("strength", 0.6))))
            start = steps - min(steps, int(steps * strength))
            start = min(start, steps - 1)
            if mlat is not None and strength >= 1.0:  # (all new: diffusers starts from pure noise then)
                x = n0 if lcm else n0 * sigmas[0]
            elif lcm:  # (the DDPM way: √ᾱ·picture + √(1-ᾱ)·noise)
                at = float(ac[ts[start]])
                x = x0 * math.sqrt(at) + n0 * math.sqrt(1 - at)
            else:
                x = x0 + n0 * sigmas[start]
        else:
            x = n0 if lcm else n0 * sigmas[0]
        x = x.astype(mx.float32)
        tsl = ts[start:]
        sig = sigmas[start:] if not lcm else None
        total = len(tsl) if lcm else len(sig) - 1
        rescale = max(0.0, min(1.0, float(a.get("cfg_rescale") or 0)))
        keys = list(mx.random.split(key, total + 1))
        st = {"last": 0.0, "t0": time.time()}
        print(f"[sdxl-mlx] starting {w}x{h}, {total} steps; in use {mx.get_active_memory() / 2**30:.1f} GB, "
              f"{_mac_memory()}", file=sys.stderr, flush=True)

        def eps_at(xt, i):
            if cancel.is_set():
                raise Cancelled()
            xin = (xt if lcm else xt / math.sqrt(sig[i] * sig[i] + 1)).astype(mx.float16)
            if use_cfg:
                xin = mx.concatenate([xin, xin])
            control = None
            if cmap is not None:  # diffusers' controlnet_keep: on for the steps between start and end
                on = not (i / total < c_start or (i + 1) / total > c_end)
                if on and c_scale > 0:
                    control = self.cn(xin, tsl[i], added, cond=cmap, scale=c_scale, mode=c_mode)
            eps = self.unet(xin, tsl[i], added, control=control).astype(mx.float32)
            if use_cfg:
                eu, ec = eps[:1], eps[1:]
                eps = eu + cfg * (ec - eu)
                if rescale > 0:  # CFG rescale (Lin et al. 2023), as diffusers' guidance_rescale
                    fixed = eps * (ec.std() / eps.std())
                    eps = rescale * fixed + (1 - rescale) * eps
            mx.eval(eps)
            return eps

        def model(xt, i):
            den = xt - eps_at(xt, i) * sig[i]
            mx.eval(den)
            return den

        def noise(xt):
            return mx.random.normal(xt.shape, key=keys.pop()).astype(xt.dtype)

        def on_step(i, xt, den):
            mx.eval(xt)
            send({"type": "progress", "step": i + 1, "steps": total})
            now = time.time()
            if a.get("preview") and i + 1 < total and now - st["last"] > 1.5:
                try:
                    import preview
                    lat = np.array(den[0].astype(mx.float32)).transpose(2, 0, 1)
                    send({"type": "preview", "src": preview.latent_to_data_url(lat, "sd15" if self.sd15 else "sdxl")})
                except Exception as e:  # noqa: BLE001
                    print("[sdxl-mlx] preview failed:", e, file=sys.stderr, flush=True)
                st["last"] = now
            if i == 0:
                print(f"[sdxl-mlx] first step {now - st['t0']:.1f}s", file=sys.stderr, flush=True)
            if mlat is not None:  # the unpainted part goes back to the picture, noised to the next step's level
                if i + 1 >= total:
                    keep = x0
                elif lcm:
                    ap = float(ac[tsl[i + 1]])
                    keep = x0 * math.sqrt(ap) + n0 * math.sqrt(1 - ap)
                else:
                    keep = x0 + n0 * sig[i + 1]
                return (1 - mlat) * keep + mlat * xt
            return None

        if lcm:
            x = sampling.lcm_sample(eps_at, x, tsl, noise, callback=on_step, ac=ac)
        else:
            x = sampling.sample(method, model, x, sig, noise=noise, callback=on_step)
        send({"type": "status", "msg": "Finishing the picture…"})
        img = self.vae.decode(x)
        mx.eval(img)
        arr = np.array(img[0])
        if not np.isfinite(arr).all():
            raise RuntimeError("the picture came out empty (numbers overflowed)")
        Image.fromarray((arr * 255).round().astype(np.uint8)).save(a["out"])
        print(f"[sdxl-mlx] {total} steps at {w}x{h} in {time.time() - st['t0']:.1f}s; peak memory "
              f"{mx.get_peak_memory() / 2**30:.1f} GB", file=sys.stderr, flush=True)
        mx.reset_peak_memory()
        return a["out"]



def _peak_gb(reset=False):
    """⏱ The most memory the Apple GPU held for this picture (GB), for the app's "where the time went"."""
    try:
        import mlx.core as mx
        if reset:
            mx.reset_peak_memory()
            return None
        return round(mx.get_peak_memory() / 2**30, 2)
    except Exception:  # noqa: BLE001
        return None


def slerp(t, a, b):
    """Spherical blend of two noise arrays (keeps the noise's strength, unlike a straight mix): engine._slerp."""
    import numpy as np
    import mlx.core as mx
    af, bf = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    dot = float(np.clip((af / np.linalg.norm(af)) @ (bf / np.linalg.norm(bf)), -1.0, 1.0))
    if abs(dot) > 0.9995:
        return ((1 - t) * a + t * b).astype(a.dtype)
    om = float(np.arccos(dot))
    so = np.sin(om)
    return (float(np.sin((1 - t) * om) / so) * a + float(np.sin(t * om) / so) * b).astype(a.dtype)

def main():
    eng = Engine()
    jobs, cv = [], threading.Condition()

    def reader():
        for line in sys.stdin:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if msg.get("cmd") == "cancel":
                cancel.set()
                continue
            with cv:
                jobs.append(msg)
                cv.notify()
        with cv:
            jobs.append({"cmd": "quit"})
            cv.notify()
        threading.Timer(5.0, lambda: os._exit(0)).start()  # the app went away: don't keep the memory

    threading.Thread(target=reader, daemon=True).start()
    send({"type": "ready"})
    while True:
        with cv:
            while not jobs:
                cv.wait()
            msg = jobs.pop(0)
        cmd = msg.get("cmd")
        if cmd == "quit":
            break
        cancel.clear()
        try:
            if cmd == "load":
                eng.load(msg)
                send({"type": "loaded"})
            elif cmd == "generate":
                _peak_gb(reset=True)
                out = eng.generate(msg)
                send({"type": "done", "path": out, "peak_gb": _peak_gb()})
            elif cmd == "write":  # ⇄ Convert / ✨ Enhance with the small writer, on the Apple GPU
                send({"type": "done", "text": eng.write(msg)})
        except Cancelled:
            send({"type": "error", "cancelled": True, "msg": "Stopped"})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            send({"type": "error", "msg": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()

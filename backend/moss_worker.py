"""MOSS-Image worker: runs in its own Python (~/.protoartstudio/venv-moss) with moss-image-mlx. JSON lines in and out,
like the fast engine's worker:

  in : {"cmd": "load", "dir": <weights folder>, "turbo": bool, "adapters": [student, destripe], "cache": <folder>,
        "student_bf16": bool}
       {"cmd": "shrink", "src": <weights folder>, "out": <folder>}   (8 GB Macs, once: see moss_small.py)
       {"cmd": "convert", "file": <a single-file checkpoint>, "base": <weights folder>, "out": <folder>}  (moss_ckpt.py)
       {"cmd": "generate", "prompt", "negative_prompt", "width", "height", "steps", "cfg", "seed", "out": "/tmp/x.png"}
       {"cmd": "cancel"}  {"cmd": "quit"}
  out: {"type": "ready"|"status"|"progress"|"done"|"loaded"|"error", ...}

The pipeline loads each part when it's needed and frees it after (text encoder, then transformer, then the picture
decoder), so the most memory in use at once is about one part's worth. Encoded prompts are kept on disk, so making
another picture of the same prompt skips the 9B text encoder.
"""
from pathlib import Path
import json
import os
import sys
import threading
import time
import numpy as np
import traceback

_out_lock = threading.Lock()
cancel = threading.Event()


def send(msg):
    with _out_lock:
        sys.stdout.write(json.dumps(msg) + "\n")
        sys.stdout.flush()


class Cancelled(Exception):
    pass


class _EvalEach:
    """Wraps one text-encoder layer for streaming (see generate): run it, finish its GPU work, then let its weights go.
    The encoder's weights are loaded lazily from disk, so only the layer being run is in memory."""

    def __init__(self, layer, i, n):
        self._layer, self._i, self._n = layer, i, n
        self.is_linear = getattr(layer, "is_linear", False)  # read by the model before each layer runs

    def __call__(self, *args, **kwargs):
        import mlx.core as mx
        if cancel.is_set():
            raise Cancelled()
        out = self._layer(*args, **kwargs)
        mx.eval(out)
        self._layer = None  # done with this layer: its weights leave memory
        mx.clear_cache()
        if self._i % 4 == 0:
            send({"type": "progress", "step": self._i + 1, "steps": self._n})
        return out

    def __getattr__(self, name):
        layer = self.__dict__.get("_layer")
        if layer is None:
            raise AttributeError(name)
        return getattr(layer, name)


class Worker:
    def __init__(self):
        self.pipe = None
        self.key = None

    def load(self, a):
        user = [(str(p), float(w)) for p, w in a.get("loras") or []]  # your LoRAs: [path, strength]
        light = a.get("light") or None  # ⚡ {"qwen": Qwen3.5-2B folder, "key": the Plato's Key} (moss_light.py)
        key = (a["dir"], bool(a.get("turbo")), tuple(a.get("adapters") or ()), bool(a.get("student_bf16")), tuple(user),
               json.dumps(light, sort_keys=True))
        if self.pipe is not None and self.key == key:
            return
        import mlx.core as mx
        from moss_image_mlx import MOSSImagePipeline
        self.pipe = None
        loras = []
        if a.get("turbo"):
            student, destripe = a["adapters"]
            # destripe first (always on), then the student wrapped around it (switched per step), as the port does
            # the student is kept in float32 for precision; on small Macs bf16 halves its ~0.5 GB
            loras = [(destripe, float(a.get("destripe_strength", 1.5)), mx.bfloat16, "destripe"),
                     (student, 1.0, mx.bfloat16 if a.get("student_bf16") else mx.float32, "student")]
        if user:
            # your LoRAs go on after the app's own adapters, in their own group so the turbo schedule (which switches
            # the "student" group per step) and per-step strengths ("default") leave them at the strength you set;
            # moss_lora reads the LoRA / PEFT / LoKr formats moss-image-mlx doesn't
            import moss_image_mlx.lora as mlora
            import moss_lora
            moss_lora.wrapper_weight(mlora.LoRALinear)  # (a LoRA on the time embedding: .weight still answers)
            if not getattr(mlora, "_protoart_any", False):
                plain = mlora.apply_lora

                def apply_any(model, path, strength=1.0, dtype=mx.bfloat16, group="default"):
                    if group == "user":
                        done = moss_lora.apply(model, path, strength, dtype, group)
                        print(f"[moss] LoRA {Path(path).name}: {done} layers at {strength}", file=sys.stderr, flush=True)
                        return done
                    return plain(model, path, strength, dtype, group)

                mlora.apply_lora = apply_any
                mlora._protoart_any = True
            loras += [(p, w, mx.bfloat16, "user") for p, w in user]
        self.pipe = MOSSImagePipeline(a["dir"], low_memory=True, cache_dir=a.get("cache") or None, loras=loras)
        if light:  # ⚡ the light prompt reader stands in for the 9B (its own prompt cache)
            import moss_light
            from moss_image_mlx.cache import PromptCache
            pipe = self.pipe
            if a.get("cache"):
                pipe.cache = PromptCache(light["qwen"], a["cache"], tag=moss_light.TAG)

            def load_light():
                if pipe.text_encoder is None:
                    send({"type": "status", "msg": "Reading the prompt (⚡ light reader)…"})
                    pipe.text_encoder = moss_light.LightReader(light["qwen"], light["key"])
            pipe._load_text_encoder = load_light
        self.key = key
        self.cpu_encode = bool(a.get("cpu_encode")) and not light  # (the 2B fits: no reading in pieces)

    def convert(self, a):
        """🧩 A single-file MOSS-Image checkpoint (ComfyUI's format, often fp8) -> the app's format: its picture model
        stored exactly like the MOSS-Image copy on this Mac (8-bit, or the 8 GB Macs' smaller mix), one layer at a
        time on the CPU (the file is never in memory whole), next to links to that copy's prompt reader, tokenizer,
        scheduler and picture decoder. Saved as it goes, in parts of about 1 GB, then checked by loading it."""
        import gc
        import os
        import shutil
        import time
        from pathlib import Path

        import mlx.core as mx
        from moss_image_mlx.dit import load_transformer
        from moss_image_mlx.quantize import DIT_SKIP

        import moss_ckpt
        from moss_small import bits_for

        self.pipe, self.key = None, None
        gc.collect()
        mx.clear_cache()
        base, out = Path(a["base"]), Path(a["out"])
        part = out.with_name(out.name + ".part")
        shutil.rmtree(part, ignore_errors=True)
        (part / "transformer").mkdir(parents=True)
        cfg = json.loads((base / "transformer" / "config.json").read_text())
        spec = (cfg.get("moss_image_mlx") or {}).get("quantization")
        if not spec or spec.get("mode", "affine") != "affine":
            raise RuntimeError("the MOSS-Image copy on this Mac isn't in the expected format, so the checkpoint can't "
                               "be made to match it")
        reader = moss_ckpt.Reader(a["file"])
        todo = moss_ckpt.plan(reader.keys())
        if not todo or "shared_block_modulation.weight" not in todo:
            raise RuntimeError("this file isn't a MOSS-Image checkpoint")
        size = moss_ckpt.config_from(reader, list(todo))
        for k in ("dim", "ffn_dim", "num_layers", "text_dim", "latent_channels"):
            if k in cfg and cfg[k] != size[k]:
                raise RuntimeError(f"this checkpoint is a differently sized MOSS-Image ({k} {size[k]}, not {cfg[k]})")
        skip, group = list(spec.get("skip", DIT_SKIP)), int(spec["group_size"])
        started = time.time()
        previous = mx.default_device()
        mx.set_default_device(mx.cpu)
        shard, shard_bytes, n_shard, total = {}, 0, 0, 0

        def flush():
            nonlocal shard, shard_bytes, n_shard
            if shard:
                n_shard += 1
                mx.save_safetensors(str(part / "transformer" / f"model-{n_shard:05d}.safetensors"), shard,
                                    metadata={"format": "mlx"})
                shard, shard_bytes = {}, 0
                gc.collect()
                mx.clear_cache()

        try:
            names = sorted(todo)
            for i, name in enumerate(names):
                if cancel.is_set():
                    raise Cancelled()
                w = moss_ckpt.weight(reader, *todo[name])
                path = name[:-len(".weight")] if name.endswith(".weight") else None
                bits = bits_for(spec, path) if path else 16
                if path and w.ndim == 2 and not any(s in path for s in skip) and w.shape[-1] % group == 0 and bits != 16:
                    wq, scales, biases = mx.quantize(mx.array(w).astype(mx.bfloat16), group_size=group, bits=bits)
                    new = {name: wq, path + ".scales": scales, path + ".biases": biases}
                else:
                    new = {name: mx.array(w).astype(mx.bfloat16)}
                mx.eval(list(new.values()))
                for k, v in new.items():
                    shard[k] = v
                    shard_bytes += v.nbytes
                    total += v.nbytes
                del w, new
                if shard_bytes > 1 << 30:
                    flush()
                if i % 16 == 0 or i == len(names) - 1:
                    send({"type": "progress", "step": i + 1, "steps": len(names), "elapsed": round(time.time() - started, 1)})
            flush()
        finally:
            mx.set_default_device(previous)
        (part / "transformer" / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        model = load_transformer(part / "transformer")  # every layer there, with the right shape (strict)
        del model
        gc.collect()
        for f in base.iterdir():  # the prompt reader, tokenizer, scheduler and picture decoder: MOSS-Image's own
            if f.name not in ("transformer", ".protoart-done") and not f.name.startswith("."):
                os.symlink(f.resolve() if f.is_file() else f, part / f.name)
        (part / ".protoart-done").write_text(json.dumps({"source": str(a["file"]), "base": str(base),
                                                          "transformer_gb": round(total / 2**30, 2), "spec": spec}))
        shutil.rmtree(out, ignore_errors=True)
        part.rename(out)
        print(f"[moss] checkpoint converted in {time.time() - started:.0f}s: {total / 2**30:.2f} GB", file=sys.stderr,
              flush=True)
        return str(out)

    def shrink(self, a):
        """Make the small copy for 8 GB Macs: the picture model re-stored with 4-bit feed-forward layers (8-bit
        attention and end blocks, see moss_small.py). One layer at a time on the CPU, so the 8-bit original is never
        in memory whole; the text encoder, tokenizer, scheduler and picture decoder are linked, not copied."""
        import gc
        import shutil
        from pathlib import Path

        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten
        from moss_image_mlx.dit import load_transformer
        from moss_image_mlx.export import _save_sharded
        from moss_image_mlx.quantize import DIT_SKIP

        from moss_small import bits_for, small_spec

        self.pipe, self.key = None, None
        gc.collect()
        mx.clear_cache()
        src, out = Path(a["src"]), Path(a["out"])
        part = out.with_name(out.name + ".part")
        shutil.rmtree(part, ignore_errors=True)
        part.mkdir(parents=True)
        cfg = json.loads((src / "transformer" / "config.json").read_text())
        old = (cfg.get("moss_image_mlx") or {}).get("quantization")
        if not old or old.get("mode", "affine") != "affine":
            raise RuntimeError("this MOSS-Image download isn't the expected 8-bit format, so it can't be made smaller")
        started = time.time()
        previous = mx.default_device()
        mx.set_default_device(mx.cpu)
        try:
            model = load_transformer(src / "transformer")
            spec = small_spec(old["group_size"], old.get("skip", DIT_SKIP), len(model.layers))
            todo = [(p, m) for p, m in model.named_modules() if isinstance(m, nn.QuantizedLinear)]
            checked = False
            for i, (path, m) in enumerate(todo):
                if cancel.is_set():
                    raise Cancelled()
                bits = bits_for(spec, path)
                if bits != m.bits:
                    w = mx.dequantize(m.weight, m.scales, m.biases, group_size=m.group_size, bits=m.bits)
                    wq, scales, biases = mx.quantize(w, group_size=spec["group_size"], bits=bits)
                    mx.eval(wq, scales, biases)
                    if not checked:  # the first converted layer must come back close to the original
                        back = mx.dequantize(wq, scales, biases, group_size=spec["group_size"], bits=bits)
                        err = (mx.linalg.norm((back - w).astype(mx.float32)) /
                               (mx.linalg.norm(w.astype(mx.float32)) + 1e-12)).item()
                        if not err < 0.25:
                            raise RuntimeError(f"self-check failed: layer {path} changed too much ({err:.2f})")
                        print(f"[moss] small copy self-check {path}: {err:.3f} relative error", file=sys.stderr,
                              flush=True)
                        checked = True
                    m.weight, m.scales, m.biases, m.bits, m.group_size = wq, scales, biases, bits, spec["group_size"]
                    del w
                else:
                    mx.eval(m.weight, m.scales, m.biases)
                if i % 8 == 0 or i == len(todo) - 1:
                    send({"type": "progress", "step": i + 1, "steps": len(todo), "elapsed": round(time.time() - started, 1)})
            params = dict(tree_flatten(model.parameters()))
            mx.eval(list(params.values()))
            size = sum(v.nbytes for v in params.values())
            _save_sharded(params, part / "transformer")
            del params, model
            gc.collect()
            mx.clear_cache()
        finally:
            mx.set_default_device(previous)
        cfg["moss_image_mlx"] = {**cfg["moss_image_mlx"], "quantization": spec}
        (part / "transformer" / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        for f in src.iterdir():  # everything else is shared with the download
            if f.name != "transformer":
                os.symlink(f.resolve() if f.is_file() else f, part / f.name)
        (part / ".protoart-done").write_text(json.dumps({"source": str(src), "transformer_gb": round(size / 2**30, 2),
                                                          "spec": spec}))
        shutil.rmtree(out, ignore_errors=True)
        part.rename(out)
        print(f"[moss] small copy made in {time.time() - started:.0f}s: transformer {size / 2**30:.2f} GB", file=sys.stderr,
              flush=True)
        return str(out)

    def generate(self, a):
        from PIL import Image
        from moss_image_mlx import Request
        if self.pipe is None:
            raise RuntimeError("model not loaded")
        turbo = self.key[1]
        import moss_weights
        prompt, weighted = a["prompt"], None
        if moss_weights.has_weights(prompt) and not a.get("refs"):  # ⚖️ (words:1.3): read without the numbers,
            prompt, spans = moss_weights.parse(prompt)               # weighted in the picture model's attention
            prompt = prompt.strip()
            weighted = spans or None
        negative = moss_weights.parse(a.get("negative_prompt") or "")[0].strip()  # (the negative: words only)
        init = a.get("init")  # 🖼 image to image: always the sampler loop below (a turbo copy: its original model)
        steps_ = int(a.get("steps") or 50)
        cfg_ = float(a.get("cfg") or 3.0)
        if init and turbo:
            steps_, cfg_ = max(steps_, 24), (cfg_ if cfg_ > 1.0 else 3.0)
        req = Request(prompt=prompt, negative_prompt=negative,
                      width=int(a["width"]), height=int(a["height"]), steps=steps_,
                      guidance=cfg_, seed=int(a["seed"]) % 2**31, turbo=turbo and not init)
        started = time.time()
        send({"type": "status", "msg": "Reading the prompt (MOSS-Image's text encoder)…"})

        live = _LivePreview(req) if a.get("preview") else None

        def on_step(i, n):
            if cancel.is_set():
                raise Cancelled()
            if i == 0:
                send({"type": "status", "msg": "Drawing the picture…"})
            send({"type": "progress", "step": i + 1, "steps": n, "elapsed": round(time.time() - started, 1)})
            if live:
                live.step(i, n)

        if getattr(self, "cpu_encode", False):
            # 8 GB Macs: the 9B text encoder (~7 GB) doesn't fit beside the system: held whole, it swaps, the GPU
            # stalls and macOS's GPU watchdog stops it ("GPU Timeout Error"); on the CPU it thrashes for many minutes.
            # So it's streamed: its weights load lazily from disk, and each layer is run on the GPU and dropped before
            # the next (~1 GB in memory instead of ~7). The result is kept on disk, so this is once per prompt.
            texts = [req.prompt] + ([req.negative_prompt] if req.uses_cfg() else [])
            cached = self.pipe.cache is not None and all(self.pipe.cache.get(t, req.max_sequence_length) is not None
                                                         for t in texts)
            if not cached:
                send({"type": "status", "msg": "Reading the prompt (8 GB Macs: once per prompt)…"})
                for t in texts:  # each prompt streams the encoder from disk once (its layers are dropped as they run)
                    if self.pipe.cache.get(t, req.max_sequence_length) is not None:
                        continue
                    self.pipe.text_encoder = None
                    self.pipe._load_text_encoder()
                    model = self.pipe.text_encoder.model
                    n = len(model.layers)
                    model.layers = [_EvalEach(layer, i, n) for i, layer in enumerate(model.layers)]
                    self.pipe.encode([t], req.max_sequence_length, keep=True)  # saved to the prompt cache
                    self.pipe.free_text_encoder()
                    if cancel.is_set():
                        raise Cancelled()
        refs = a.get("refs") or []
        if refs:  # ✏️ the pictures to edit from, encoded once (moss_edit.py); the picture model sees them every step
            import moss_edit
            send({"type": "status", "msg": f"Reading your picture{'s' if len(refs) > 1 else ''} (FLUX.2's encoder)…"})
            moss_edit.install()
            moss_edit.clear()
            moss_edit.REFS.extend(moss_edit.encode_refs(a["vae_encoder"], refs, int(a.get("ref_edge") or 512),
                                                            a.get("ref_size") or None))
            try:  # 🔍 (log) the encoded picture, and decoded back to a file: it should look like your picture
                import mlx.core as mx
                r0 = moss_edit.REFS[0]
                print(f"[moss] edit refs: {len(refs)} {tuple(r0.shape)} mean {float(mx.mean(r0).item()):.3f} "
                      f"std {float(mx.std(r0).item()):.3f}", file=sys.stderr, flush=True)
                Image.fromarray(self.pipe.decode(r0, keep=False)).save(str(Path(a["out"]).with_name("moss_refcheck.png")))
            except Exception as e:  # noqa: BLE001
                print(f"[moss] edit refs check skipped: {e}", file=sys.stderr, flush=True)
            if cancel.is_set():
                moss_edit.clear()
                raise Cancelled()
        _INIT.clear()
        if init:
            import mlx.core as mx
            import moss_edit
            send({"type": "status", "msg": "Reading your picture (FLUX.2's encoder)…"})
            enc = moss_edit.load_encoder(a["vae_encoder"])
            im = Image.open(init).convert("RGB").resize((req.width, req.height), Image.LANCZOS)
            x0 = enc.encode_packed(mx.array((np.asarray(im, np.float32) / 127.5 - 1.0)[None]))
            mx.eval(x0)
            del enc
            mx.clear_cache()
            _INIT.update(x0=x0, strength=float(a.get("strength") or 0.6), student_off=turbo)
            if a.get("mask"):
                from PIL import ImageFilter
                m = Image.open(a["mask"]).convert("L").resize((req.width // 16, req.height // 16), Image.BOX)
                m = m.filter(ImageFilter.MaxFilter(3))  # (a touch wider on the latent grid, so the edge blends)
                _INIT["mask"] = mx.array((np.asarray(m, np.float32) / 255.0)[None, None])
        decode = getattr(self.pipe, "decode", None)
        st = a.get("steppe") if decode is not None else None
        if st:  # 📐 drawn at half the size: 🌾 Steppe doubles the latents before the decoder (MOSS-Image's are FLUX.2's)
            def decode_bigger(latents, keep=False):
                send({"type": "status", "msg": "🌾 Making it twice as big (Steppe)…"})
                return decode(steppe_double(latents, st), keep=keep)
            self.pipe.decode = decode_bigger
        import flow_samplers as _fs
        samp = _fs.resolve(a.get("sampler"))  # (Draw Things' names: "DPM++ 2M AYS" is DPM++ 2M on a flow model…)
        czs = bool(a.get("cfg_zero")) and not turbo  # 🎯 CFG-Zero* (only with guidance on: turbo has none)
        er = ((samp in MOSS_KINDS or czs) and not turbo) or bool(init)
        if er:  # 🎛 er_sde / DPM++ SDE (as ComfyUI and Civitai run them) or Draw Things' flow set, in place of Euler for this picture
            import moss_image_mlx.pipeline as _P
            _euler = _P._sample
            kind = samp if samp in MOSS_KINDS else "euler"
            _P._sample = (lambda *x, _k=kind, _z=czs: _flow_sample(*x, _k, cfg_zero=_z))
        if weighted:
            try:
                tok = getattr(self, "_tok", None)
                if tok is None:
                    from transformers import AutoTokenizer
                    tok = self._tok = AutoTokenizer.from_pretrained(str(Path(self.pipe.model_dir) / "tokenizer"))
                w = moss_weights.token_weights(tok, req.prompt, weighted, req.max_sequence_length)
                neg_len = None
                if req.uses_cfg():
                    neg_len = len(moss_weights.token_weights(tok, req.negative_prompt, [], req.max_sequence_length))
                moss_weights.install()
                if moss_weights.arm(w, neg_len):
                    n_w = sum(1 for x in w if x != 1.0)
                    send({"type": "status", "msg": f"⚖️ Word weights on {n_w} word piece{'s' if n_w != 1 else ''} of the prompt"})
                else:
                    send({"type": "status", "msg": "⚖️ Word weights left off for this one (the prompt and the negative "
                                                   "prompt are the same length): add or remove a word in either"})
            except Exception as e:  # noqa: BLE001 (weights are a nicety: the picture is still made without them)
                moss_weights.disarm()
                print(f"[moss] word weights skipped: {e}", file=sys.stderr, flush=True)
        try:
            image = self.pipe(req, on_step=on_step)
        finally:
            if weighted:
                moss_weights.disarm()
            if er:
                _P._sample = _euler
            if st:
                self.pipe.decode = decode
            if live:
                live.close()
            if refs:
                import moss_edit
                print(f"[moss] edit probe: {moss_edit.PROBE}", file=sys.stderr, flush=True)
                moss_edit.clear()
            if init:
                _INIT.clear()
                if turbo:
                    import moss_image_mlx.pipeline as _P2
                    _P2.set_strength(self.pipe.transformer, 1.0, "student") if getattr(self.pipe, "transformer", None) is not None else None
        if cancel.is_set():
            raise Cancelled()
        Image.fromarray(image).save(a["out"])
        print(f"[moss] {req.width}x{req.height} turbo={turbo} in {time.time() - started:.1f}s "
              f"{json.dumps(self.pipe.timings)}", file=sys.stderr, flush=True)
        return a["out"]


def _er_sde_sample(model, req, positive, negative, latents, on_step):
    return _flow_sample(model, req, positive, negative, latents, on_step, "er_sde")


def _dpmpp_sde_sample(model, req, positive, negative, latents, on_step):
    return _flow_sample(model, req, positive, negative, latents, on_step, "dpmpp_sde")


# the samplers this loop runs besides MOSS's own Euler: er_sde, DPM++ SDE, and Draw Things' flow set
# (flow_samplers.FlowMultistep: Euler A, DPM++ 2M, UniPC; "_substep" = its 999, 899… steps for under 10 steps)
MOSS_KINDS = ("er_sde", "dpmpp_sde", "euler_a", "dpmpp_2m", "unipc", "lcm", "tcd", "plms", "euler_substep", "euler_a_substep",
              "dpmpp_2m_substep", "dpmpp_sde_substep", "euler")


def _moss_substep(steps, shift):
    """Draw Things' Substep nodes shifted as MOSS shifts its own (σ' = shift·σ / (1 + (shift - 1)·σ)), on the
    1000-step grid; None for 10 or more steps."""
    import flow_samplers
    raw = flow_samplers.substep_sigmas(steps)
    if raw is None:
        return None
    sh = float(shift or 1.0)
    return [round(sh * v / (1.0 + (sh - 1.0) * v) * 1000.0) / 1000.0 if v > 0 else 0.0 for v in raw]


def _flow_sample(model, req, positive, negative, latents, on_step, kind, cfg_zero=False):
    """moss_image_mlx.pipeline._sample with the er_sde sampler (flow_samplers.ErSde) in place of Euler: the same
    model calls, CFG, skipped layers and schedule; each step's picture guess (latents - σ·velocity) goes to ER-SDE,
    with fresh noise from the seed. (The turbo schedule keeps its own sampler.)"""
    import mlx.core as mx
    import flow_samplers
    import moss_image_mlx.pipeline as P
    req.validate(len(model.layers))
    P.set_strength(model, 1.0, "default")
    if latents is None:
        latents = mx.array(P.randn((1, model.config["latent_channels"], req.height // 16, req.width // 16), req.seed))
    sigmas = np.array(req.sigmas, dtype=np.float32) if req.sigmas else P.sigmas_for(req.steps, req.shift)
    if kind.endswith("_substep") and not req.sigmas:
        sub = _moss_substep(req.steps, req.shift)
        if sub is not None:
            sigmas = np.array(sub, dtype=np.float32)
        kind = kind[: -len("_substep")]
    timesteps = P.timesteps_for(sigmas)
    n = len(timesteps)
    start, x0, keep, noise0 = 0, None, None, None
    if _INIT:  # 🖼 image to image: start part-way down from your picture (strength = how much of the way is redrawn)
        x0 = _INIT["x0"].astype(mx.float32)
        start = min(n - 1, max(0, int(round(n * (1.0 - float(_INIT["strength"]))))))
        noise0 = mx.array(P.randn(tuple(x0.shape), req.seed)).astype(mx.float32)
        latents = (1.0 - float(sigmas[start])) * x0 + float(sigmas[start]) * noise0
        keep = _INIT.get("mask")  # 🖌 1 = redraw, 0 = keep (on the latent grid)
        if _INIT.get("student_off"):
            P.set_strength(model, 0.0, "student")  # (a turbo copy: its original model does the redraw, with guidance)
    if kind == "dpmpp_sde":
        solver = flow_samplers.DpmppSde(sigmas)
    elif kind == "er_sde":
        solver = flow_samplers.ErSde(sigmas)
    else:
        solver = flow_samplers.FlowMultistep([float(v) for v in sigmas], kind)
    key = [mx.random.key((int(req.seed) * 7919 + 17) % 2**31)]

    def fresh(shape):
        key[0], sub = mx.random.split(key[0])
        return mx.random.normal(shape, key=sub)

    def guess(lat, sigma, i, t=None):  # the model's picture guess at σ (CFG and skipped layers as the pipeline does them)
        t = float(sigma) * 1000.0 if t is None else float(t)  # (moss_image_mlx.scheduler.timesteps_for)
        skip_active = req.slg_start <= i / n < req.slg_stop
        guidance = req.step_guidance[i] if req.step_guidance else req.guidance
        do_cfg = guidance != 1.0 and negative is not None
        cond = model(lat, t, positive).astype(mx.float32)
        prediction = cond
        if do_cfg:
            skip = req.uncond_skip_layers if (req.uncond_skip_layers and skip_active) else ()
            uncond = model(lat, t, negative, skip).astype(mx.float32)
            if cfg_zero:  # 🎯 CFG-Zero*: the unconditioned guess scaled to fit before mixing (flow_samplers.cfg_zero_star)
                prediction = flow_samplers.cfg_zero_star(cond, uncond, guidance)
            else:
                prediction = uncond + guidance * (cond - uncond)
        if req.slg_layers and req.slg_scale > 0 and skip_active:
            skipped = model(lat, t, positive, req.slg_layers).astype(mx.float32)
            if not do_cfg:
                prediction = skipped
            prediction = prediction + req.slg_scale * (cond - skipped)
        if cfg_zero and i < flow_samplers.ZERO_INIT_STEPS:  # (CFG-Zero*'s zero start: no move on the first step)
            return lat.astype(mx.float32)
        return lat.astype(mx.float32) - float(sigma) * prediction

    for i in range(start, n):
        if req.step_lora:
            P.set_strength(model, req.step_lora[i], "default")
        x = latents.astype(mx.float32)
        denoised = guess(x, sigmas[i], i, timesteps[i])  # (the step's own timestep, as before)
        if kind == "dpmpp_sde":  # (a second model call at the step's midpoint)
            latents = solver.step(i, x, denoised, lambda lat, s: guess(lat, s, i), lambda: fresh(x.shape))
        elif kind == "er_sde":
            latents = solver.step(i, x, denoised, fresh(x.shape))
        else:
            latents = solver.step(i, x, denoised, lambda: fresh(x.shape))
        if keep is not None:  # 🖌 outside the painted part: your picture, noised to where the next step is
            nxt = float(sigmas[i + 1]) if i + 1 < len(sigmas) else 0.0
            latents = keep * latents + (1.0 - keep) * ((1.0 - nxt) * x0 + nxt * noise0)
        mx.eval(latents)
        _GUESS[0] = denoised  # 👁 the step's picture guess, for the live preview (the sampler's own mx.eval isn't watched)
        if on_step:
            on_step(i - start, n - start)
    return latents


_INIT = {}  # 🖼 image to image for this picture: {"x0", "strength", "mask", "student_off"} (set by Worker.generate)
_GUESS = [None]  # the last picture guess from _flow_sample (ER-SDE, UniPC, DPM++ 2M, Euler A, Substep…)


class _LivePreview:
    """A small live preview after each step, without changing moss-image-mlx: the sampler's `mx.eval(latents)` after
    each step and its starting noise are watched, and the preview is the finished picture's guess (preview.x0_guess)
    in the FLUX.2 autoencoder's colours (MOSS-Image uses the same 128-channel latents)."""

    def __init__(self, req):
        import mlx.core as mx
        from moss_image_mlx import pipeline, turbo
        self.mods, self.mx, self.lat, self.prev, self.last = (pipeline, turbo), mx, None, None, 0.0
        _GUESS[0] = None
        if req.turbo:
            prefix, finish = turbo.schedule()
            self.sigmas = [float(v) for v in prefix][:len(turbo.ACTORS) + 1] + [float(v) for v in finish[1:]]
        else:
            self.sigmas = [float(v) for v in (req.sigmas or pipeline.sigmas_for(req.steps, req.shift))]
        spy, saved = self, []

        class Mx:
            def __getattr__(self, name):
                return getattr(mx, name)

            def eval(self, *a):
                mx.eval(*a)
                if len(a) == 1 and len(getattr(a[0], "shape", ())) == 4:
                    spy.lat = a[0]

        for m in self.mods:
            saved.append((m, getattr(m, "mx", None), getattr(m, "randn", None)))
            if getattr(m, "mx", None) is mx:
                m.mx = Mx()
            if getattr(m, "randn", None):
                def rn(*args, _f=m.randn, **kw):
                    r = _f(*args, **kw)
                    try:
                        spy.prev = np.array(r, dtype=np.float32)[0]
                    except Exception:  # noqa: BLE001
                        pass
                    return r
                m.randn = rn
        self.saved = saved

    def step(self, i, n):
        g = _GUESS[0]
        if g is not None:  # 👁 our own samplers hand over the picture guess itself: no need to work it out
            _GUESS[0] = None
            if i + 1 >= n or time.time() - self.last < 1.5:
                return
            try:
                import preview
                send({"type": "preview", "src": preview.latent_to_data_url(np.array(g.astype(self.mx.float32))[0], "ernie")})
                self.last = time.time()
            except Exception as e:  # noqa: BLE001
                print("[moss] preview failed:", e, file=sys.stderr, flush=True)
            return
        if self.lat is None or i + 1 >= n or time.time() - self.last < 1.5:
            if self.lat is not None:
                self.prev = np.array(self.lat.astype(self.mx.float32))[0]
            return
        try:
            import preview
            cur = np.array(self.lat.astype(self.mx.float32))[0]
            s = self.sigmas
            guess = preview.x0_guess(self.prev, cur, *(s[i:i + 2] if len(s) > i + 1 else (None, None)))
            self.prev = cur
            send({"type": "preview", "src": preview.latent_to_data_url(guess, "ernie")})
            self.last = time.time()
        except Exception as e:  # noqa: BLE001
            print("[moss] preview failed:", e, file=sys.stderr, flush=True)

    def close(self):
        for m, mx_, rn in self.saved:
            if mx_ is not None:
                m.mx = mx_
            if rn is not None:
                m.randn = rn



_STEPPE = {}


def unpack(latents):
    """MOSS-Image's packed latents (1, 128, h, w), channel c*4 + dy*2 + dx -> Steppe's (1, 2h, 2w, 32)."""
    b, c4, h, w = latents.shape
    return latents.reshape(b, c4 // 4, 2, 2, h, w).transpose(0, 4, 2, 5, 3, 1).reshape(b, 2 * h, 2 * w, c4 // 4)


def pack(z):
    """The inverse of unpack: (1, H, W, 32) -> (1, 128, H/2, W/2)."""
    b, hh, ww, c = z.shape
    return z.reshape(b, hh // 2, 2, ww // 2, 2, c).transpose(0, 5, 2, 4, 1, 3).reshape(b, c * 4, hh // 2, ww // 2)


def steppe_double(latents, st):
    """🌾 Steppe-Flux.2 (steppe_mlx.py) on MOSS-Image's latents: twice as wide and tall, the same normalized space."""
    import mlx.core as mx
    import steppe_mlx
    if _STEPPE.get("file") != st["file"]:
        _STEPPE.update(file=st["file"], model=steppe_mlx.Steppe(st["file"]))
    z = _STEPPE["model"].upscale(unpack(latents.astype(mx.float32)), seed=int(st.get("seed") or 0),
                                 hff=st.get("hff", 0.9))
    out = pack(z)
    mx.eval(out)
    return out

def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the weights are downloaded by the app beforehand
    worker = Worker()
    jobs = []
    jobs_cv = threading.Condition()

    def reader():
        for line in sys.stdin:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if msg.get("cmd") == "cancel":
                cancel.set()
                continue
            if msg.get("cmd") == "quit":
                _exit_soon()
            with jobs_cv:
                jobs.append(msg)
                jobs_cv.notify()
        # The app closed (or crashed): finish up and stop, even in the middle of a long step. A worker left running
        # on its own keeps gigabytes of memory, and on 8 GB Macs that starved everything after it ("GPU Timeout Error").
        with jobs_cv:
            jobs.append({"cmd": "quit"})
            jobs_cv.notify()
        _exit_soon(stop_work=False)

    def _exit_soon(stop_work=True):
        if stop_work:
            cancel.set()
        t = threading.Timer(5.0, lambda: os._exit(0))  # a quit the busy main loop can't get to in time
        t.daemon = True
        t.start()

    threading.Thread(target=reader, daemon=True).start()
    send({"type": "ready"})
    while True:
        with jobs_cv:
            while not jobs:
                jobs_cv.wait()
            msg = jobs.pop(0)
        cmd = msg.get("cmd")
        if cmd == "quit":
            break
        cancel.clear()
        try:
            if cmd == "load":
                worker.load(msg)
                send({"type": "loaded"})
            elif cmd == "shrink":
                send({"type": "done", "path": worker.shrink(msg)})
            elif cmd == "convert":
                send({"type": "done", "path": worker.convert(msg)})
            elif cmd == "generate":
                send({"type": "done", "path": worker.generate(msg)})
        except Cancelled:
            send({"type": "error", "cancelled": True, "msg": "Stopped"})
        except Exception as e:
            traceback.print_exc()
            send({"type": "error", "msg": f"{type(e).__name__}: {e}"})


if __name__ == "__main__":
    main()

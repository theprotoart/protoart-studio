"""🖥 Protoart Studio PC: the "fast engine" on an NVIDIA card. Speaks the same JSON-lines protocol as mlx_worker.py (the
Mac's MLX engine), so everything in the app that asks the fast engine for a picture, an edit, an image-to-image, a
filled area or a reference-picture look works on the PC unchanged, with Hugging Face diffusers doing the work.

  in : {"cmd": "load", "repo", "base", "variant", "loras": [[file, scale], …], "low_ram", "label", …}
       {"cmd": "generate", "prompt", "negative_prompt", "width", "height", "steps", "cfg", "seed", "out",
        "init_image"/"image_strength", "image_paths", "mask_path", "fill_image"/"fill_mask", "redux_images", …}
       {"cmd": "control_generate", …}   {"cmd": "cancel"}   {"cmd": "quit"}
  out: {"type": "status"|"progress"|"done"|"error"|"loaded", …}

The Mac's model ids stay the same on the PC; `base` (the mflux name) picks the original diffusers model here (BASES).
Models diffusers can't run yet answer with a plain error, so the app says so instead of failing oddly.
"""
import gc
import json
import os
import sys
import threading
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:  # (PyTorch for the card, installed on first run: pc_setup.py)
    import pc_setup
    pc_setup.add_to_path()
except Exception:  # noqa: BLE001
    pass

_out_lock = threading.Lock()
cancel = threading.Event()


def send(msg):
    with _out_lock:
        sys.stdout.write(json.dumps(msg) + "\n")
        sys.stdout.flush()


class Cancelled(Exception):
    pass


# mflux name -> (family, diffusers repo, pipeline class). Edit / inpaint / image-to-image classes per family below.
# (Repos from each model's own page; gated ones need the licence accepted on Hugging Face and a token in Settings.)
BASES = {
    "schnell": ("flux", "black-forest-labs/FLUX.1-schnell", "FluxPipeline"),
    "dev": ("flux", "black-forest-labs/FLUX.1-dev", "FluxPipeline"),
    "krea-dev": ("flux", "black-forest-labs/FLUX.1-Krea-dev", "FluxPipeline"),
    "flux2-klein-4b": ("flux2", "black-forest-labs/FLUX.2-klein-4B", "Flux2KleinPipeline"),
    "flux2-klein-9b": ("flux2", "black-forest-labs/FLUX.2-klein-9B", "Flux2KleinPipeline"),
    "flux2-klein-9b-kv": ("flux2", "black-forest-labs/FLUX.2-klein-9B", "Flux2KleinPipeline"),
    "flux2-klein-base-4b": ("flux2", "black-forest-labs/FLUX.2-klein-base-4B", "Flux2KleinPipeline"),
    "flux2-klein-base-9b": ("flux2", "black-forest-labs/FLUX.2-klein-base-9B", "Flux2KleinPipeline"),
    "flux3-image-klein": ("flux3", "black-forest-labs/flux-3-image-klein", "Flux3DistilledModularPipeline"),
    "flux3-image-klein-base": ("flux3", "black-forest-labs/flux-3-image-klein-base", "Flux3ModularPipeline"),
    "z-image-turbo": ("zimage", "Tongyi-MAI/Z-Image-Turbo", "ZImagePipeline"),
    "z-image": ("zimage", "Tongyi-MAI/Z-Image", "ZImagePipeline"),
    "ernie-image-turbo": ("ernie", "baidu/ERNIE-Image-Turbo", "ErnieImagePipeline"),
    "ernie-image": ("ernie", "baidu/ERNIE-Image", "ErnieImagePipeline"),
    "qwen-image-2.1": ("qwen21", "Qwen/Qwen-Image-2.1", "QwenImage21Pipeline"),
    "qwen-image-2.1-turbo": ("qwen21", "Qwen/Qwen-Image-2.1-Turbo", "QwenImage21Pipeline"),
    "krea-2": ("krea2", "krea/Krea-2-Turbo", "Krea2Pipeline"),
    "krea-2-raw": ("krea2", "krea/Krea-2-Raw", "Krea2Pipeline"),
    "fibo2": ("fibo2", "briaai/Fibo-2.0-dev", "BriaFiboPipeline"),
    "fibo2-edit-turbo": ("fibo2", "briaai/Fibo-2.0-edit-turbo", "BriaFiboEditPipeline"),
    "ideogram-4-fp8": ("ideogram4", "ideogram-ai/ideogram-4-fp8", "Ideogram4Pipeline"),
    # MOSS-Image: OpenMOSS's own diffusers pipeline, bundled in its repos (pipeline_moss_image.py, Apache-2.0)
    "moss-image-sft": ("moss", "OpenMOSS-Team/MOSS-Image-SFT", "custom:pipeline_moss_image"),
    "moss-image-base": ("moss", "OpenMOSS-Team/MOSS-Image-Base", "custom:pipeline_moss_image"),
}
FILL = ("flux", "black-forest-labs/FLUX.1-Fill-dev", "FluxFillPipeline")
REDUX = "black-forest-labs/FLUX.1-Redux-dev"
IMG2IMG = {"flux": "FluxImg2ImgPipeline", "zimage": "ZImageImg2ImgPipeline"}
INPAINT = {"flux": "FluxInpaintPipeline", "flux2": "Flux2KleinInpaintPipeline", "zimage": "ZImageInpaintPipeline"}
EDITS = {"flux2", "flux3", "qwen21", "fibo2"}  # pass the pictures as `image`
NO_NEGATIVE = {"flux", "flux2", "flux3"}


def modular_pipeline(repo, dt, dev, **kw):
    """A diffusers modular pipeline (FLUX 3, MiniMax-H3) with automatic offloading to the computer's memory on the
    NVIDIA card: only what each step needs is on the card."""
    import diffusers
    cm = diffusers.ComponentsManager()
    if dev == "cuda":
        cm.enable_auto_cpu_offload(device="cuda")
    pipe = diffusers.ModularPipeline.from_pretrained(repo, components_manager=cm, **kw)
    pipe.load_components(dtype=dt)
    if dev != "cuda":
        pipe.to(dev)
    return pipe


def _dtype(torch):
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def _device(torch):
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def _vram_gb(torch):
    try:
        return torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0
    except Exception:  # noqa: BLE001
        return 0


class Worker:
    def __init__(self):
        self.pipe = None
        self.key = None
        self.family = None
        self.repo = None
        self.cls = None
        self.extra = {}  # pipelines made from the loaded one (img2img, inpaint), by class name

    # ------------------------------------------------------------------------------------------------- load
    def load(self, msg):
        import torch
        import diffusers
        base, variant = msg.get("base"), msg.get("variant")
        if variant == "fill":
            fam, repo, cls = FILL
        elif base in BASES:
            fam, repo, cls = BASES[base]
        else:
            raise RuntimeError(f"{msg.get('label') or base} doesn't run on the PC yet (no diffusers version of it).")
        loras = [list(x) for x in msg.get("loras") or []]
        key = (repo, cls, json.dumps(loras), variant == "redux")
        if key == self.key and self.pipe is not None:
            return
        self.unload()
        import net  # downloads only when the app allows them (offline otherwise: the files already here)
        net.set_online(bool(msg.get("allow_download")))
        dt, dev = _dtype(torch), _device(torch)
        send({"type": "status", "msg": f"Loading {msg.get('label') or repo} on the graphics card…"})
        modular = cls.endswith("ModularPipeline")
        if modular:  # (FLUX 3: diffusers' modular pipeline; its own offloading, ComponentsManager)
            pipe = modular_pipeline(repo, dt, dev)
        elif cls.startswith("custom:"):  # (MOSS-Image: the pipeline its makers ship in the repo)
            pipe = diffusers.DiffusionPipeline.from_pretrained(repo, custom_pipeline=cls.split(":", 1)[1],
                                                               trust_remote_code=True, torch_dtype=dt)
        else:
            pipe = getattr(diffusers, cls).from_pretrained(repo, torch_dtype=dt)
        for i, (f, scale) in enumerate(loras):  # 🎚 your LoRAs, each at its weight
            name = f"lora{i}"
            pipe.load_lora_weights(f, adapter_name=name)
        if loras:
            pipe.set_adapters([f"lora{i}" for i in range(len(loras))], adapter_weights=[float(s) for _, s in loras])
        vram = _vram_gb(torch)
        if modular:
            pass
        elif dev == "cuda" and (msg.get("low_ram") or vram < 16) and hasattr(pipe, "enable_model_cpu_offload"):
            pipe.enable_model_cpu_offload()  # only the working part on the card
        else:
            pipe.to(dev)
        self.pipe, self.key, self.family, self.repo, self.cls = pipe, key, fam, repo, cls
        self.redux = None
        if variant == "redux":
            self.redux = diffusers.FluxPriorReduxPipeline.from_pretrained(REDUX, torch_dtype=dt).to(dev)

    def unload(self):
        import torch
        self.pipe = self.key = self.redux = None
        self.extra = {}
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _from_pipe(self, cls_name):
        import diffusers
        if cls_name not in self.extra:
            self.extra[cls_name] = getattr(diffusers, cls_name).from_pipe(self.pipe)
        return self.extra[cls_name]

    # --------------------------------------------------------------------------------------------- generate
    def generate(self, a):
        import torch
        from PIL import Image
        if self.pipe is None:
            raise RuntimeError("model not loaded")
        steps = int(a["steps"])
        dev = _device(torch)
        gen = torch.Generator(device="cpu").manual_seed(int(a["seed"]) % 2**32)

        def cb(p, i, t, kw):
            if cancel.is_set():
                raise Cancelled()
            send({"type": "progress", "step": i + 1, "steps": steps})
            return kw

        kw = dict(prompt=a["prompt"], width=int(a["width"]), height=int(a["height"]), num_inference_steps=steps,
                  generator=gen)
        cfg = float(a.get("cfg") or 1.0)
        if self.family == "zimage":
            kw["guidance_scale"] = cfg if cfg > 1.0 else 0.0
        else:
            kw["guidance_scale"] = cfg
        if a.get("negative_prompt") and self.family not in NO_NEGATIVE and cfg > 1.0:
            kw["negative_prompt"] = a["negative_prompt"]
        pipe = self.pipe
        if a.get("fill_image"):  # 🖌 FLUX.1 Fill: the picture and what to fill (white)
            kw.update(image=Image.open(a["fill_image"]).convert("RGB"), mask_image=Image.open(a["fill_mask"]).convert("L"))
        elif a.get("image_paths") and self.family in EDITS:  # ✏️ edit with words: the pictures to change / follow
            pics = [Image.open(p).convert("RGB") for p in a["image_paths"]]
            kw["image"] = pics if len(pics) > 1 else pics[0]
            if a.get("mask_path") and self.family == "fibo2":
                kw["mask"] = Image.open(a["mask_path"]).convert("L")
        elif a.get("init_image"):  # 🖼 start from a picture (mflux keeps `image_strength` of it; diffusers adds noise)
            keep = float(a.get("image_strength") or 0.4)
            init = Image.open(a["init_image"]).convert("RGB").resize((int(a["width"]), int(a["height"])))
            if a.get("mask_path") and self.family in INPAINT:
                pipe = self._from_pipe(INPAINT[self.family])
                kw.update(image=init, mask_image=Image.open(a["mask_path"]).convert("L"), strength=max(0.05, 1 - keep))
            elif self.family in IMG2IMG:
                pipe = self._from_pipe(IMG2IMG[self.family])
                kw.update(image=init, strength=max(0.05, 1 - keep))
            elif self.family in EDITS:  # (no image-to-image pipeline: the picture as the edit's reference)
                kw["image"] = init
            else:
                raise RuntimeError("this model can't start from a picture on the PC yet")
        if a.get("redux_images") and self.redux is not None:  # 🧲 FLUX.1 Redux: the pictures' look beside the words
            outs = [self.redux(Image.open(p).convert("RGB")) for p in a["redux_images"]]
            kw["prompt_embeds"] = torch.cat([o.prompt_embeds for o in outs], 1)
            kw["pooled_prompt_embeds"] = outs[0].pooled_prompt_embeds
            kw.pop("prompt", None)
        t0 = time.time()
        if a.get("rgba") and self.family == "flux2":  # ✂️ see-through: the final latents through the alpha branch
            lat = pipe(**kw, callback_on_step_end=cb, output_type="latent").images
            img = self._rgba(a["rgba"], lat)
            img.save(a["out"])
            return a["out"]
        if self.cls and self.cls.endswith("ModularPipeline"):
            img = pipe(**kw, output="images")
            img = img[0] if isinstance(img, (list, tuple)) else img
        else:
            plan = None
            if ((a.get("ref_weights") or a.get("ref_regions")) and kw.get("image") is not None and self.family == "flux2"
                    and getattr(pipe, "transformer", None) is not None):
                import refweights  # 💪 Likeness per extra picture and 📍 where it acts (diffusers' FLUX.2 Klein)
                if refweights.needed_any(a.get("ref_weights"), a.get("ref_regions")):
                    refweights.torch_install()
                    refweights.torch_watch(pipe.transformer)
                    n = len(kw["image"]) if isinstance(kw["image"], list) else 1
                    plan = refweights.make_plan("tail", refweights.clean_weights(a.get("ref_weights") or [], n),
                                                a.get("ref_regions"), (int(a["width"]), int(a["height"])))
            if plan is not None:
                import refweights
                with refweights.active(plan):
                    img = pipe(**kw, callback_on_step_end=cb).images[0]
                print(f"[pc] 💪 likeness {plan['weights']} on {plan['applied']} attention calls", file=sys.stderr, flush=True)
            else:
                img = pipe(**kw, callback_on_step_end=cb).images[0]
        print(f"[pc] {self.repo}: {time.time() - t0:.1f}s for {steps} steps at {a['width']}x{a['height']}", file=sys.stderr,
              flush=True)
        img.save(a["out"])
        return a["out"]

    def _rgba(self, rgba, latents):
        """✂️ AlphaAnything's alpha branch beside the FLUX.2 decoder (alpha_torch.py) -> an RGBA picture."""
        import json as _json
        import numpy as np
        import torch
        from PIL import Image
        from safetensors.torch import load_file
        import alpha_torch
        dev = _device(torch)
        if getattr(self, "_alpha_key", None) != rgba["alpha"]:
            cfg = _json.loads(open(rgba["config"]).read())
            self._alpha, self._alpha_key = alpha_torch.AlphaBranch(load_file(rgba["alpha"]), cfg, dev), rgba["alpha"]
        vae = self.pipe.vae
        rgb, alpha = alpha_torch.decode_rgba(vae, latents.to(next(vae.parameters()).device), self._alpha)
        rgb = ((rgb[0].permute(1, 2, 0) + 1.0) * 127.5).round().clamp(0, 255).byte().cpu().numpy()
        al = (alpha[0, 0] * 255.0).round().clamp(0, 255).byte().cpu().numpy()
        return Image.fromarray(np.dstack([rgb, al]), "RGBA")

    def control_generate(self, a):
        """🧱 Z-Image Tile / depth and the FLUX.1 upscaler (the Mac's ControlNet steps for Add detail and Fix hands): on the
        PC the tile is drawn again from the picture itself (image to image at the same strength) with Z-Image Turbo or
        FLUX.1, without the ControlNet for now."""
        kind = str(a.get("kind") or "")
        base = "dev" if kind == "flux_upscale" else "z-image-turbo"
        if self.pipe is None or self.key is None or BASES[base][1] != self.repo:
            self.load({"base": base, "label": "Z-Image Turbo" if base != "dev" else "FLUX.1 Dev", "low_ram": a.get("low_ram")})
        g = dict(a, init_image=a.get("image"), image_strength=a.get("image_strength") or max(0.3, 1 - float(a.get("scale") or 0.6)),
                 cfg=a.get("cfg") or (3.5 if base == "dev" else 1.0), negative_prompt=None)
        g.pop("image_paths", None)
        g.pop("mask_path", None)
        return self.generate(g)


FIBO_VLM = "briaai/FIBO-vlm"  # ✍️ the Mac's caption writer (mflux's FiboVLM loads the same model): a Qwen3-VL fine-tune


def fibo_caption(a):
    """✍️ FIBO 2.0's JSON caption of plain words (or of a picture, 🔁 Remix), by Bria's FIBO-vlm with transformers.
    The message layout ("<generate>" / "<inspire>" before the words) and sampling (top-p 0.9, temperature 0.2) follow
    mflux's FiboVLM (MIT), as the Mac uses it."""
    import torch
    import net
    from transformers import AutoModelForImageTextToText, AutoProcessor
    net.set_online(bool(a.get("allow_download")))
    send({"type": "status", "msg": "✍️ Loading FIBO-vlm, the caption writer (the first time it downloads ~8 GB)…"})
    dt = _dtype(torch)
    proc = AutoProcessor.from_pretrained(FIBO_VLM)
    model = AutoModelForImageTextToText.from_pretrained(FIBO_VLM, torch_dtype=dt,
                                                        device_map="auto" if torch.cuda.is_available() else None)
    words = str(a.get("prompt") or "").strip()
    if a.get("image"):
        from PIL import Image
        im = Image.open(a["image"]).convert("RGB")
        im.thumbnail((1024, 1024))
        content = [{"type": "image", "image": im}, {"type": "text", "text": "<inspire>" + (f"\n{words}" if words else "")}]
    else:
        content = [{"type": "text", "text": f"<generate>\n{words}"}]
    msgs = [{"role": "user", "content": content}]
    inputs = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    inputs = {k: (v.to(model.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    torch.manual_seed(int(a.get("seed") or 42))
    send({"type": "status", "msg": "✍️ FIBO-vlm is writing the caption…"})
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=4096, do_sample=True, top_p=0.9, temperature=0.2)
    text = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        return "\n" + json.dumps(json.loads(text), indent=2, ensure_ascii=False) + "\n"
    except ValueError:
        return text


def steppe(worker, a):
    """🌾 2× (or 4×) bigger with Steppe in FLUX.2's latent space, with TensorForger's own PyTorch code (vendor/steppe,
    MIT): FLUX.2 VAE encode -> 2×2 packed, batch-norm normalized (as diffusers' Klein pipeline does) -> Steppe ->
    back -> decode."""
    import numpy as np
    import torch
    import diffusers
    from PIL import Image
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
    import steppe as st
    dev, dt = _device(torch), _dtype(torch)
    vae = getattr(worker.pipe, "vae", None) if worker.family == "flux2" else None
    if vae is None or not hasattr(vae, "bn"):
        key = a.get("vae_repo")
        if getattr(worker, "_vae_key", None) != key:
            send({"type": "status", "msg": "Loading the picture decoder…"})
            worker._vae = diffusers.AutoencoderKLFlux2.from_pretrained(a.get("vae_repo") or BASES["flux2-klein-4b"][1],
                                                                       subfolder="vae", torch_dtype=dt).to(dev)
            worker._vae_key = key
        vae = worker._vae
    if getattr(worker, "_steppe_file", None) != a["file"]:
        send({"type": "status", "msg": "Loading Steppe…"})
        worker._steppe, worker._steppe_file = st.load_upscaler_file(a["file"], dtype=dt), a["file"]
        worker._steppe.model.to(dev)
    img = Image.open(a["image"]).convert("RGB")
    w0, h0 = img.size
    w16, h16 = max(16, round(w0 / 16) * 16), max(16, round(h0 / 16) * 16)
    src = img if (w16, h16) == (w0, h0) else img.resize((w16, h16), Image.LANCZOS)
    x = torch.from_numpy(np.asarray(src, dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1)[None].to(dev, vae.dtype)
    times = max(1, min(2, int(a.get("times") or 1)))
    send({"type": "progress", "image": 1, "images": 1, "step": 0, "steps": times + 2})
    pipe_cls = diffusers.Flux2KleinPipeline
    with torch.no_grad():
        lat = vae.encode(x).latent_dist.mode()
        lat = pipe_cls._patchify_latents(lat)
        mean = vae.bn.running_mean.view(1, -1, 1, 1).to(lat.device, lat.dtype)
        std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(lat.device, lat.dtype)
        z = ((lat - mean) / std).float()
        send({"type": "progress", "image": 1, "images": 1, "step": 1, "steps": times + 2})
        for i in range(times):
            if cancel.is_set():
                raise Cancelled()
            settings = st.UpscaleSettings(hff=float(a.get("hff", 0.9)))
            torch.manual_seed(int(a.get("seed") or 0) + i)
            z = worker._steppe.upscale(z.to(dt), settings, device=dev).float()
            send({"type": "progress", "image": 1, "images": 1, "step": 2 + i, "steps": times + 2})
        z = z.to(dev, vae.dtype) * std + mean
        z = pipe_cls._unpatchify_latents(z)
        out = vae.decode(z, return_dict=False)[0]
    pic = ((out[0].float().clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).round().byte().cpu().numpy()
    Image.fromarray(pic).save(a["out"])
    return a["out"]


def _peak_gb():
    try:
        import torch
        if torch.cuda.is_available():
            g = torch.cuda.max_memory_allocated() / 1e9
            torch.cuda.reset_peak_memory_stats()
            return round(g, 2)
    except Exception:  # noqa: BLE001
        pass
    return None


def main():
    worker = Worker()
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
                worker.load(msg)
                send({"type": "loaded"})
            elif cmd == "unload":
                worker.unload()
                send({"type": "done"})
            elif cmd == "generate":
                send({"type": "done", "path": worker.generate(msg), "peak_gb": _peak_gb()})
            elif cmd == "control_generate":
                send({"type": "done", "path": worker.control_generate(msg), "peak_gb": _peak_gb()})
            elif cmd == "fibo_caption":  # ✍️ FIBO 2.0's caption writer
                send({"type": "done", "caption": fibo_caption(msg)})
            elif cmd == "steppe":  # 🌾 2× / 4× bigger in FLUX.2's latent space
                send({"type": "done", "path": steppe(worker, msg), "peak_gb": _peak_gb()})
            elif cmd == "ping":
                send({"type": "done"})
            else:  # 🌱 SeedVR2 (Mac-only for now)
                send({"type": "error", "msg": f"This step ({cmd}) isn't on Protoart Studio PC yet."})
        except Cancelled:
            send({"type": "error", "cancelled": True, "msg": "Stopped"})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            text = f"{type(e).__name__}: {e}"
            if "out of memory" in text.lower():
                text = ("The graphics card ran out of memory. Try a smaller size, or close other apps that use the "
                        "graphics card. (" + text + ")")
            elif "gated repo" in text.lower() or "401" in text:
                text = ("This model is gated on Hugging Face: accept its licence on its page and add your Hugging Face "
                        "token in Settings, then try again. (" + text[:200] + ")")
            send({"type": "error", "msg": text})


if __name__ == "__main__":
    main()

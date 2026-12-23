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
        if self.cls and self.cls.endswith("ModularPipeline"):
            img = pipe(**kw, output="images")
            img = img[0] if isinstance(img, (list, tuple)) else img
        else:
            img = pipe(**kw, callback_on_step_end=cb).images[0]
        print(f"[pc] {self.repo}: {time.time() - t0:.1f}s for {steps} steps at {a['width']}x{a['height']}", file=sys.stderr,
              flush=True)
        img.save(a["out"])
        return a["out"]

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
            elif cmd == "ping":
                send({"type": "done"})
            else:  # 🌱 SeedVR2, 🌾 Steppe, ✍️ FIBO captions… (Mac-only steps for now)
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

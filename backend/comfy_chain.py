"""🔗 A ComfyUI workflow → Chain steps. Reads a workflow (the API format {"3": {"class_type": …}} or a saved workflow
with "nodes" and "links", from a .json or a picture with the workflow inside) and turns what the app can do into
steps: every sampler becomes ✨ Make (it starts from an empty latent) or 🔄 Redraw (it starts from a picture: a
VAE-encoded image, a hires-fix latent upscale, or another sampler's latent), pictures loaded into it become 🖼 Picture,
and upscale / face / background-removal nodes become 🧰 Tool steps. Each step keeps its model name, LoRAs, prompt,
negative, steps, CFG, seed, denoise and size. Nodes with no counterpart are listed as skipped. Nothing is run: the
workflow is only read."""
import json
from pathlib import Path

SAMPLERS = ("KSampler", "KSamplerAdvanced", "SamplerCustom", "SamplerCustomAdvanced")
EMPTY_LATENTS = ("EmptyLatentImage", "EmptySD3LatentImage", "EmptyFlux2LatentImage", "EmptyHunyuanLatentVideo",
                 "EmptyChromaRadianceLatentImage", "EmptyQwenImageLayeredLatentImage")
MODEL_LOADERS = ("CheckpointLoaderSimple", "CheckpointLoader", "UNETLoader", "UnetLoaderGGUF", "CheckpointLoaderNF4")
PASS_THROUGH = ("Reroute", "ImageScale", "ImageScaleBy", "ImageScaleToTotalPixels", "ImageScaleToMaxDimension", "image_scale_pixel_v2",
                "ImageResize+", "ImageResizeKJ",
                "ImageResizeKJv2", "ImageSharpen", "ImageBlur", "ImageCompositeMasked",
                # where a picture is shown or saved: Chain shows every step's picture anyway
                "PreviewImage", "Preview Image", "SaveImage", "Image Save", "SaveImageWebsocket", "Image Comparer (rgthree)",
                "ImageCompare", "PreviewAny")
OUTPUTS = ("SaveImage", "PreviewImage", "Image Save", "SaveImageWebsocket", "Preview Image")
# node type (or part of it) → Chain tool
TOOLS = [("ultimatesdupscale", "tiled"), ("tiledupscal", "tiled"), ("imageupscalewithmodel", "enhance"),
         ("upscalemodel", "enhance"), ("facedetailer", "faces"), ("facerestore", "faces"), ("codeformer", "faces"),
         ("gfpgan", "faces"), ("rembg", "cutout"), ("removebackground", "cutout"), ("birefnet", "cutout"),
         ("rmbg", "cutout"), ("backgroundremov", "cutout"), ("filmgrain", "film"), ("film", "film"),
         # control maps (comfyui_controlnet_aux and ComfyUI's own Canny): for FLUX.2 Klein workflows that hand them to
         # the model as a reference picture
         ("depthanything", "depth"), ("depth_anything", "depth"), ("midas", "depth"), ("zoe", "depth"),
         ("depthmap", "depth"), ("canny", "canny"),
         ("seedvr2", "seedvr2"),
         # ReActor's own face fixers (its swap itself becomes a 🔁 Face swap step, below)
         ("reactorrestoreface", "faces"), ("reactorfaceboost", "faces"), ("restoreface", "faces")]
# 🔁 face-swap nodes (ReActor, and the roop / inswapper ones it grew from): the app's own Face swap step. Their inputs:
# the picture to change, and whose face goes in
SWAP_NODES = ("reactorfaceswap", "reactorfaceswapopt", "faceswap", "roop", "inswapper")
SWAP_TARGET = ("input_image", "image", "target_image", "target")
SWAP_SOURCE = ("source_image", "face_image", "source", "reference_image")  # SeedVR2VideoUpscaler (numz): 🌱 SeedVR2 3B, the app's own Mac copy
# saved-workflow widget names, in order (the API format names them itself)
WIDGETS = {
    "KSampler": ["seed", "control_after_generate", "steps", "cfg", "sampler_name", "scheduler", "denoise"],
    "KSamplerAdvanced": ["add_noise", "noise_seed", "control_after_generate", "steps", "cfg", "sampler_name",
                         "scheduler", "start_at_step", "end_at_step", "return_with_leftover_noise"],
    "CheckpointLoaderSimple": ["ckpt_name"], "CheckpointLoader": ["config_name", "ckpt_name"],
    "UNETLoader": ["unet_name", "weight_dtype"], "UnetLoaderGGUF": ["unet_name"],
    "LoraLoader": ["lora_name", "strength_model", "strength_clip"], "LoraLoaderModelOnly": ["lora_name", "strength_model"],
    "CLIPTextEncode": ["text"], "LoadImage": ["image", "upload"],
    "EmptyLatentImage": ["width", "height", "batch_size"], "EmptySD3LatentImage": ["width", "height", "batch_size"],
    "EmptyFlux2LatentImage": ["width", "height", "batch_size"],
    "LatentUpscaleBy": ["upscale_method", "scale_by"], "LatentUpscale": ["upscale_method", "width", "height", "crop"],
    "FluxGuidance": ["guidance"], "CFGGuider": ["cfg"], "RandomNoise": ["noise_seed", "control_after_generate"],
    "BasicScheduler": ["scheduler", "steps", "denoise"], "KSamplerSelect": ["sampler_name"],
    "Flux2Scheduler": ["steps", "width", "height"],  # FLUX.2 (Klein) workflows: steps, and the size it's made for
    "ControlNetLoader": ["control_net_name"], "ControlNetApply": ["strength"],
    "ControlNetApplyAdvanced": ["strength", "start_percent", "end_percent"],
    "Canny": ["low_threshold", "high_threshold"], "CannyEdgePreprocessor": ["low_threshold", "high_threshold", "resolution"],
    "DepthAnythingV2Preprocessor": ["ckpt_name", "resolution"], "DepthAnything_V2": ["ckpt_name", "resolution"],
    "PrimitiveNode": ["value"], "PrimitiveString": ["value"], "PrimitiveStringMultiline": ["value"],
}


# a node switched off in ComfyUI: 2 = muted (never), 4 = bypassed (Ctrl+B): ComfyUI doesn't run it
def off(n):
    return n.get("mode") in (2, 4)


# a bypassed node hands on its input of the same kind
THROUGH = ("model", "image", "images", "pixels", "samples", "latent", "latent_image", "conditioning", "clip", "vae")


class Graph:
    """Both formats as {id: {"type", "in": {name: value | ("link", source id)}}}."""

    def __init__(self, d):
        self.nodes = {}
        if isinstance(d, dict) and isinstance(d.get("nodes"), list):
            self._from_ui(d)
        elif isinstance(d, dict):
            for k, v in d.items():
                if isinstance(v, dict) and "class_type" in v:
                    ins = {}
                    for name, val in (v.get("inputs") or {}).items():
                        ins[name] = ("link", str(val[0])) if isinstance(val, list) and len(val) == 2 and isinstance(val[1], int) else val
                    self.nodes[str(k)] = {"type": v["class_type"], "in": ins, "title": (v.get("_meta") or {}).get("title", "")}

    def _from_ui(self, wf):
        links = {}
        for l in wf.get("links") or []:
            if isinstance(l, list) and len(l) >= 5:
                links[l[0]] = str(l[1])
            elif isinstance(l, dict) and "id" in l:
                links[l["id"]] = str(l.get("origin_id"))
        for n in wf["nodes"]:
            if not isinstance(n, dict):
                continue
            t = n.get("type", "")
            ins = {}
            for i in n.get("inputs") or []:
                if isinstance(i, dict) and i.get("link") in links:
                    ins[i.get("name")] = ("link", links[i["link"]])
            wv = n.get("widgets_values")
            if isinstance(wv, dict):
                for k, v in wv.items():
                    ins.setdefault(k, v)
            elif isinstance(wv, list):
                names = WIDGETS.get(t) or [f"w{i}" for i in range(len(wv))]
                for name, v in zip(names, wv):
                    ins.setdefault(name, v)
            self.nodes[str(n.get("id"))] = {"type": t, "in": ins, "title": n.get("title") or "", "mode": n.get("mode") or 0}

    def get(self, ref):
        """The node a link points at, through reroutes."""
        seen = 0
        while isinstance(ref, tuple) and ref[0] == "link" and seen < 50:
            n = self.nodes.get(ref[1])
            if not n:
                return None
            if n["type"] == "Reroute" or n["type"].startswith("Anything Everywhere") or off(n):
                # (a bypassed / muted node, e.g. a LoRA switched off with Ctrl+B: what goes into it comes out)
                ref = next((n["in"][k] for k in THROUGH if isinstance(n["in"].get(k), tuple)), None) \
                    or next((v for v in n["in"].values() if isinstance(v, tuple)), None)
                seen += 1
                continue
            return ref[1], n
        return None

    def value(self, v):
        """A widget value, or the value of the primitive / string node it's linked to."""
        if isinstance(v, tuple):
            got = self.get(v)
            if not got:
                return None
            _, n = got
            for k in ("value", "text", "string", "w0"):
                if k in n["in"] and not isinstance(n["in"][k], tuple):
                    return n["in"][k]
            return None
        return v


def _seedvr2_target(ins):
    """SeedVR2VideoUpscaler's resolution (the short side it makes, default 1080) and max_resolution (0 = none), by name
    (API format) or from its widget values in order (seed, [control], resolution, max_resolution, batch size…)."""
    res, cap = _num(ins.get("resolution"), int), _num(ins.get("max_resolution"), int)
    if res is None:
        ints = [v for k, v in sorted(ins.items(), key=lambda kv: int(kv[0][1:]) if kv[0][1:].isdigit() else 99)
                if k.startswith("w") and k[1:].isdigit() and isinstance(v, int) and not isinstance(v, bool)]
        res = ints[1] if len(ints) > 1 else None
        cap = ints[2] if len(ints) > 2 else None
    out = {}
    if res and 256 <= res <= 8192:
        out["short_side"] = res
    if cap and 256 <= cap <= 16384:
        out["max_side"] = cap
    return out


def _num(v, cast=float):
    try:
        return cast(v)
    except (TypeError, ValueError):
        return None


def _tool_of(t):
    low = t.lower().replace(" ", "").replace("_", "")
    return next((tool for key, tool in TOOLS if key in low), None)


def to_chain(d):
    """-> {"steps": [...], "skipped": [node types], "notes": [...]} or None when it isn't a ComfyUI workflow."""
    g = Graph(d)
    if not g.nodes:
        return None
    steps, memo, skipped, notes = [], {}, [], []

    def text(ref, side="positive"):
        """side: for nodes that carry both (ControlNetApplyAdvanced…), which of their two outputs this is"""
        got = g.get(ref)
        while got:
            nid, n = got
            if n["type"] in ("CLIPTextEncode", "CLIPTextEncodeSDXL", "CLIPTextEncodeFlux", "TextEncodeQwenImageEdit",
                             "CLIPTextEncodeHiDream", "TextEncodeQwenImageEditPlus"):
                for k in ("text", "text_g", "t5xxl", "clip_l", "prompt"):
                    if k in n["in"]:
                        v = g.value(n["in"][k])
                        if isinstance(v, str):
                            return v
                return ""
            if n["type"] == "ConditioningZeroOut":  # (FLUX.2 / Klein's empty negative: the positive, zeroed)
                return ""
            nxt = (n["in"].get(side) if isinstance(n["in"].get(side), tuple) else None) \
                or n["in"].get("conditioning") or n["in"].get("conditioning_1") or n["in"].get("positive")
            got = g.get(nxt) if isinstance(nxt, tuple) else None
        return ""

    def model_of(ref):
        loras, name, got = [], None, g.get(ref)
        for _ in range(40):
            if not got:
                break
            _, n = got
            if n["type"] in MODEL_LOADERS:
                name = g.value(n["in"].get("ckpt_name") or n["in"].get("unet_name"))
                break
            if "LoraLoader" in n["type"] and n["in"].get("lora_name"):
                loras.append({"name": Path(str(g.value(n["in"]["lora_name"]))).stem,
                              "weight": _num(g.value(n["in"].get("strength_model"))) or 1.0})
            nxt = n["in"].get("model")
            got = g.get(nxt) if isinstance(nxt, tuple) else None
        return (Path(str(name)).name if name else None), list(reversed(loras))

    def reference_pictures(ref):
        """The pictures FLUX.2 Klein is given beside its prompt: ReferenceLatent nodes on the conditioning path, each
        with a VAE-encoded picture -> their step ids, first first."""
        out, got = [], g.get(ref) if isinstance(ref, tuple) else None
        for _ in range(40):
            if not got:
                break
            _, rn = got
            if rn["type"] == "ReferenceLatent":
                lat = g.get(rn["in"].get("latent")) if isinstance(rn["in"].get("latent"), tuple) else None
                if lat and lat[1]["type"].startswith("VAEEncode"):
                    sid = for_image(lat[1]["in"].get("pixels"))
                    if sid:
                        out.insert(0, sid)
            nxt = rn["in"].get("conditioning") or rn["in"].get("conditioning_1") or rn["in"].get("positive")
            got = g.get(nxt) if isinstance(nxt, tuple) else None
        return out

    def controlnet_of(ref):
        """A ControlNet applied to the prompt (Apply ControlNet / ControlNetApplyAdvanced…) -> {"guide": the step id
        of its picture, "guide_type": depth / canny / openpose / lineart / scribble / tile / softedge, "guide_scale"}."""
        got = g.get(ref) if isinstance(ref, tuple) else None
        for _ in range(40):
            if not got:
                return None
            _, cn = got
            if "controlnetapply" in cn["type"].lower().replace(" ", "") or cn["type"] in ("Apply ControlNet", "ACN_AdvancedControlNetApply"):
                ins = cn["in"]
                loader = g.get(ins.get("control_net")) if isinstance(ins.get("control_net"), tuple) else None
                name = str(g.value(loader[1]["in"].get("control_net_name") or loader[1]["in"].get("w0")) or "") if loader else ""
                low = name.lower()
                kind = next((k for k, keys in (("depth", ("depth", "zoe", "midas")), ("canny", ("canny",)),
                                              ("openpose", ("openpose", "pose", "dwpose")), ("lineart", ("lineart",)),
                                              ("scribble", ("scribble",)), ("softedge", ("softedge", "hed", "pidi")),
                                              ("tile", ("tile",))) if any(x in low for x in keys)), None)
                pic = ins.get("image")
                scale = _num(g.value(ins.get("strength")))
                if scale is None:  # (saved-workflow widgets: strength, then start / end)
                    nums = [v for k, v in ins.items() if k.startswith("w") and isinstance(v, (int, float)) and not isinstance(v, bool)]
                    scale = nums[0] if nums else None
                sid = for_image(pic) if isinstance(pic, tuple) else None
                if not sid:
                    return None
                out = {"guide": sid, "guide_type": kind or "depth", "guide_scale": round(min(1.5, max(0.2, scale)), 2) if scale else 0.8}
                if name:
                    out["controlnet"] = Path(name).name
                return out
            nxt = cn["in"].get("conditioning") or cn["in"].get("positive") or cn["in"].get("conditioning_1")
            got = g.get(nxt) if isinstance(nxt, tuple) else None
        return None

    def add(step):
        step["id"] = f"c{len(steps) + 1}"
        steps.append(step)
        return step["id"]

    def for_image(ref):
        got = g.get(ref) if isinstance(ref, tuple) else None
        if not got:
            return None
        nid, n = got
        if nid in memo:
            return memo[nid]
        t = n["type"]
        if t.startswith("VAEDecode"):
            sid = for_sampler(n["in"].get("samples"))
        elif t in ("LoadImage", "LoadImageOutput", "Load Image"):
            sid = add({"type": "pic", "picture": str(g.value(n["in"].get("image")) or ""), "from": None})
        elif "pixeldiffusion" in t.lower().replace(" ", "") or ("pid" in t.lower() and "decod" in t.lower()):
            # ⬆ PiD (Pixel Diffusion Decoder, FLUX.2 2K→4K): decodes a latent 4× bigger with its own diffusion pass
            # (and Gemma 2 2B), too heavy for an 8 GB Mac. Here: the picture as it is, then the app's ⬆ Upscale
            lat = next((n["in"][k] for k in ("samples", "latent", "latents", "latent_image") if isinstance(n["in"].get(k), tuple)), None)
            first = for_sampler(lat) if lat else None
            notes.append(f"{t} (a 4× diffusion decoder) became ⬆ Upscale, the app's own enlarger")
            sid = add({"type": "tool", "tool": "enhance", "comfy": t, "from": first, "scale": 4})
        elif any(k in t.lower().replace(" ", "") for k in SWAP_NODES) and not _tool_of(t):
            target = next((n["in"][k] for k in SWAP_TARGET if isinstance(n["in"].get(k), tuple)), None)
            source = next((n["in"][k] for k in SWAP_SOURCE if isinstance(n["in"].get(k), tuple)), None)
            step = {"type": "faceswap", "comfy": t, "from": for_image(target), "face": for_image(source) if source else None}
            if not source:
                notes.append(f"{t} uses a saved face model: cable a photo of the face into the 🔁 Face swap step's Face")
            sid = add(step)
        elif _tool_of(t):
            src = next((v for k, v in n["in"].items() if k in ("image", "images", "pixels") and isinstance(v, tuple)), None)
            step = {"type": "tool", "tool": _tool_of(t), "comfy": t, "from": for_image(src)}
            if step["tool"] == "seedvr2":  # its target: the short side in pixels (and a cap on the long side)
                step.update(_seedvr2_target(n["in"]))
            if step["tool"] == "canny":
                lo, hi = _num(g.value(n["in"].get("low_threshold"))), _num(g.value(n["in"].get("high_threshold")))
                if lo is not None and hi is not None:
                    step.update(low=lo, high=hi)
            sid = add(step)
        else:
            src = next((v for k, v in n["in"].items() if k in ("image", "images", "pixels") and isinstance(v, tuple)), None)
            if t not in PASS_THROUGH:
                skipped.append(t)
            sid = for_image(src) if src else None
        memo[nid] = sid
        return sid

    def for_sampler(ref):
        got = g.get(ref) if isinstance(ref, tuple) else None
        if not got:
            return None
        nid, n = got
        if nid in memo:
            return memo[nid]
        if n["type"] not in SAMPLERS:  # a latent from something else
            if n["type"] in ("LatentUpscale", "LatentUpscaleBy"):
                memo[nid] = for_sampler(n["in"].get("samples"))
            else:
                skipped.append(n["type"])
                memo[nid] = None
            return memo[nid]
        ins = n["in"]
        step = {"type": "make", "from": None}
        guider = g.get(ins.get("guider")) if isinstance(ins.get("guider"), tuple) else None
        gin = guider[1]["in"] if guider else ins
        refs = reference_pictures(gin.get("positive") or gin.get("conditioning"))
        guide = controlnet_of(gin.get("positive") or gin.get("conditioning"))
        step["model_name"], step["loras"] = model_of(gin.get("model"))
        step["prompt"] = text(gin.get("positive") or gin.get("conditioning"))
        step["negative_prompt"] = text(gin.get("negative"), "negative") if gin.get("negative") else ""
        step["cfg"] = _num(g.value(gin.get("cfg") if "cfg" in gin else ins.get("cfg")))
        step["steps"] = _num(g.value(ins.get("steps")), int)
        step["seed"] = _num(g.value(ins.get("seed", ins.get("noise_seed"))), int)
        step["sampler"] = g.value(ins.get("sampler_name"))
        step["scheduler"] = g.value(ins.get("scheduler"))
        denoise = _num(g.value(ins.get("denoise")))
        for key, kind in (("noise", "RandomNoise"), ("sigmas", "BasicScheduler"), ("sampler", "KSamplerSelect")):
            part = g.get(ins.get(key)) if isinstance(ins.get(key), tuple) else None
            if part and key == "sigmas" and part[1]["type"] == "Flux2Scheduler":
                pin = part[1]["in"]
                step["steps"] = _num(g.value(pin.get("steps")), int)
                fw, fh = _num(g.value(pin.get("width")), int), _num(g.value(pin.get("height")), int)
                if fw and fh:
                    step.setdefault("width", fw)
                    step.setdefault("height", fh)
            elif part and part[1]["type"] == kind:
                pin = part[1]["in"]
                if kind == "RandomNoise":
                    step["seed"] = _num(g.value(pin.get("noise_seed")), int)
                elif kind == "BasicScheduler":
                    step["steps"] = _num(g.value(pin.get("steps")), int)
                    denoise = _num(g.value(pin.get("denoise"))) if pin.get("denoise") is not None else denoise
                    step["scheduler"] = g.value(pin.get("scheduler"))
                else:
                    step["sampler"] = g.value(pin.get("sampler_name"))
        start = _num(g.value(ins.get("start_at_step")), int)
        if start and step["steps"]:  # KSamplerAdvanced starting part-way: a refiner pass
            denoise = max(0.05, 1 - start / step["steps"])
        lat = g.get(ins.get("latent_image")) if isinstance(ins.get("latent_image"), tuple) else None
        if lat:
            lid, ln = lat
            if ln["type"] in EMPTY_LATENTS:
                step["width"], step["height"] = _num(g.value(ln["in"].get("width")), int), _num(g.value(ln["in"].get("height")), int)
            elif ln["type"].startswith("VAEEncode"):
                step["type"], step["from"] = "redraw", for_image(ln["in"].get("pixels"))
            elif ln["type"] in ("LatentUpscale", "LatentUpscaleBy"):  # a hires fix: bigger, then a light redraw
                step["type"], step["from"] = "hires", for_sampler(ln["in"].get("samples"))
                by = _num(g.value(ln["in"].get("scale_by")))
                if by is None:  # LatentUpscale to a size: how much bigger than the picture it starts from
                    src = next((s for s in steps if s["id"] == step["from"]), None) if step["from"] else None
                    w = _num(g.value(ln["in"].get("width")), int)
                    by = w / src["width"] if src and src.get("width") and w else 1.5
                step["scale"] = 2 if by >= 1.75 else 1.5
            elif ln["type"] in SAMPLERS:
                step["type"], step["from"] = "redraw", for_sampler(ins.get("latent_image"))
            else:
                skipped.append(ln["type"])
        if guide:  # 🦴 a ControlNet on the prompt: the step's guide picture (SD 1.5 / SDXL)
            step.update(guide)
        if refs and step["type"] == "make":
            # FLUX.2 Klein with reference pictures (ReferenceLatent): an edit that starts from the first one (a depth
            # or edge map keeps the layout, a person keeps the likeness); more pictures become its extra pictures
            step["type"], step["from"] = "edit", refs[0]
            if len(refs) > 1:
                step["refs"] = refs[1:4]
        if step["type"] in ("redraw", "hires"):
            step["strength"] = round(denoise, 2) if denoise is not None and denoise < 1 else 0.5
        elif denoise is not None and denoise < 1:
            notes.append("a sampler with denoise below 1 but no picture going in became a Make step")
        memo[nid] = add(step)
        return memo[nid]

    # from what's saved / previewed back to where it starts; then any sampler not reached that way
    outs = [(nid, n) for nid, n in g.nodes.items() if n["type"] in OUTPUTS and not off(n)]
    for nid, n in outs:
        for_image(n["in"].get("images") or n["in"].get("image"))
    for nid, n in g.nodes.items():
        if n["type"] in SAMPLERS and nid not in memo and not off(n):
            for_sampler(("link", nid))
    # 🔁 ZenID / InstantID face swap (ApplyZenID, ApplyInstantID): an identity adapter on the sampler, so it isn't on the
    # picture's path. The app does it with its own Face swap: the face picture given to the adapter goes into a 🔁 Face
    # swap step after the picture that's made (or the picture it redraws)
    for nid, n in g.nodes.items():
        if n["type"] not in ("ApplyZenID", "ApplyInstantID", "ApplyInstantIDAdvanced", "ZenIDCombineFace"):
            continue
        pics = [(k, v) for k, v in n["in"].items() if isinstance(v, tuple) and g.get(v)
                and g.get(v)[1]["type"] in ("LoadImage", "LoadImageOutput", "Load Image")]
        face = next((v for k, v in pics if "kps" not in k.lower() and "target" not in k.lower()), None)
        made = [s for s in steps if s["type"] in ("make", "redraw", "edit")]
        if face is None or not made:
            notes.append(f"{n['type']}: add a 🔁 Face swap step after the picture and cable the face photo into its Face")
            continue
        last = made[-1]
        after = [s for s in steps if s.get("from") == last["id"]]
        sw = {"type": "faceswap", "comfy": n["type"], "from": last["id"], "face": for_image(face)}
        sid = add(sw)
        for s_ in after:  # what came after the picture now comes after the swap
            s_["from"] = sid
        notes.append(f"{n['type']} (an identity face swap) became a 🔁 Face swap step")
        break
    if not any(s["type"] != "pic" for s in steps):  # (a workflow of tools only, e.g. a ReActor face swap, counts too)
        return None
    # prompts sent without wires (cg-use-everywhere): the settings reader knows those
    if any(s["type"] in ("make", "redraw", "edit") and not s.get("prompt") for s in steps):
        try:
            import settings_import
            found = settings_import.parse_comfy(d) or {}
        except Exception:  # noqa: BLE001
            found = {}
        for s in steps:
            if s["type"] in ("make", "redraw", "edit") and not s.get("prompt") and found.get("prompt"):
                s["prompt"] = found["prompt"]
                s["negative_prompt"] = s.get("negative_prompt") or found.get("negative_prompt", "")
    seen, uniq = set(), []
    for t in skipped:
        if t and t not in seen and t not in PASS_THROUGH:
            seen.add(t)
            uniq.append(t)
    return {"steps": steps, "skipped": uniq, "notes": list(dict.fromkeys(notes))}


def read(path=None, text=None):
    """From a .json, or a picture holding a ComfyUI workflow (PNG text chunks "workflow" / "prompt")."""
    candidates = []
    if text is not None:
        candidates.append(text)
    elif path:
        p = Path(path)
        if p.suffix.lower() == ".json":
            if p.stat().st_size > 20 * 1024 * 1024:
                raise ValueError("That .json file is too big to be a workflow.")
            candidates.append(p.read_text(encoding="utf-8", errors="replace"))
        else:
            from PIL import Image
            with Image.open(p) as im:
                info = dict(im.info or {})
            candidates += [info[k] for k in ("workflow", "prompt") if isinstance(info.get(k), str)]
    for c in candidates:
        try:
            d = json.loads(c)
        except (ValueError, TypeError):
            continue
        res = to_chain(d)
        if res:
            return res
    raise ValueError("No ComfyUI workflow with a sampler in that file (a workflow .json, or a picture ComfyUI saved "
                     "with its workflow inside).")

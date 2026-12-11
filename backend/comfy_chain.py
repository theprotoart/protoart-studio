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
LOADERS = ("LoadImage", "LoadImageOutput", "Load Image", "LoadImageWithFilename", "Image Load", "LoadImage //Inspire")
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
         ("openpose", "pose"), ("dwpose", "pose"), ("dwpreprocessor", "pose"), ("posepreprocessor", "pose"),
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
    "CLIPTextEncode": ["text"], "LoadImage": ["image", "upload"], "LoadImageWithFilename": ["image", "upload"],
    "MiniMaxH3ImageConditioning": ["prompt", "width", "height"], "MiniMaxH3ImageToVideo": ["prompt"],
    "TextEncodeQwenImageEditPlus": ["prompt"], "TextEncodeQwenImageEdit": ["prompt"],
    "easy sam3ImageSegmentation": ["prompt", "threshold"], "GroundingDinoSAMSegment (segment anything)": ["prompt", "threshold"],
    "CLIPSeg": ["text"], "SAM3Segment": ["prompt"],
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
    "ImagePadForOutpaint": ["left", "top", "right", "bottom", "feathering"],
    "IPAdapterApply": ["weight", "noise", "weight_type", "start_at", "end_at", "unfold_batch"],
    "IPAdapterAdvanced": ["weight", "weight_type", "combine_embeds", "start_at", "end_at", "embeds_scaling"],
    "IPAdapter": ["weight", "start_at", "end_at", "weight_type"],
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

    def value(self, v, depth=0):
        """A widget value, or the value of the primitive / string node it's linked to."""
        if isinstance(v, tuple):
            got = self.get(v)
            if not got:
                return None
            _, n = got
            if n["type"] in ("StringReplace", "RegexReplace") and isinstance(n["in"].get("string"), tuple) and depth < 12:
                # (prompts put together in the workflow: its words with the parts filled in)
                base = self.value(n["in"]["string"], depth + 1) or ""
                find = n["in"].get("find", n["in"].get("w1"))
                rep = n["in"].get("replace", n["in"].get("w2"))
                rep = self.value(rep, depth + 1) if isinstance(rep, tuple) else rep
                if isinstance(base, str) and isinstance(find, str) and find:
                    if n["type"] == "StringReplace":
                        return base.replace(find, rep if isinstance(rep, str) else "")
                    import re
                    try:
                        return re.sub(find, rep if isinstance(rep, str) else "", base)
                    except re.error:
                        return base
                return base
            if "on_true" in n["in"] or "on_false" in n["in"]:  # an if / else switch: the side it's set to
                side = n["in"].get("on_true" if n["in"].get("switch", n["in"].get("w0")) else "on_false")
                return self.value(side, depth + 1) if depth < 12 else None
            keys = ("value", "text", "string", "w0")
            plain = [n["in"][k] for k in keys if k in n["in"] and not isinstance(n["in"][k], tuple)]
            if any(x not in ("", None) for x in plain):
                return next(x for x in plain if x not in ("", None))
            for k in keys:  # (text passed through a node: String Replace, a switch…)
                if isinstance(n["in"].get(k), tuple) and depth < 8:
                    got = self.value(n["in"][k], depth + 1)
                    if got not in ("", None):
                        return got
            return plain[0] if plain else None
        return v


def _power_loras(n):
    """rgthree's Power Lora Loader: its LoRAs are widgets {"on", "lora", "strength"} (switched-off ones left out)."""
    if "power lora" not in n["type"].lower():
        return []
    out = []
    for v in n["in"].values():
        if isinstance(v, dict) and v.get("lora") and v.get("on", True):
            out.append({"name": Path(str(v["lora"])).stem, "weight": _num(v.get("strength")) or 1.0})
    return out


VIDEO_NODES = ("imagetovideo", "texttovideo", "videocombine", "createvideo", "img2vid", "i2v", "savevideo", "savewebm",
               "saveanimated")


def video_of(d):
    """A video workflow -> {"kind": "h3" | "other", "prompt", "first", "last", "seconds", "steps", "loras", "nodes"}, else
    None. MiniMax-H3 ones (MiniMaxH3ImageToVideo…) open in 🎬 Video with their prompt, start / end picture and LoRAs;
    others (Wan, LTX, Hunyuan…) aren't models this app runs."""
    g = Graph(flatten(d))
    vid = [(nid, n) for nid, n in g.nodes.items() if not off(n)
           and any(k in n["type"].lower().replace(" ", "").replace("_", "") for k in VIDEO_NODES)]
    if not vid:
        return None
    h3 = next(((nid, n) for nid, n in vid if "minimaxh3" in n["type"].lower() and "video" in n["type"].lower()), None)
    if not h3:
        return {"kind": "other", "nodes": sorted({n["type"] for _, n in vid})}
    _, n = h3
    ins = n["in"]
    pic = lambda k: (lambda got: str(g.value(got[1]["in"].get("image")) or "") if got and got[1]["type"] in LOADERS else None)(
        g.get(ins.get(k)) if isinstance(ins.get(k), tuple) else None)
    prompt = g.value(ins.get("prompt")) if isinstance(ins.get("prompt"), tuple) else ins.get("prompt")
    secs = None
    for _, m in g.nodes.items():
        if m["type"].startswith("Primitive") and "duration" in (m.get("title") or "").lower():
            secs = _num(m["in"].get("value", m["in"].get("w0")))
    loras = []
    for _, m in g.nodes.items():
        if off(m):
            continue
        if "LoraLoader" in m["type"] and m["in"].get("lora_name") and not isinstance(m["in"]["lora_name"], tuple):
            loras.append({"name": Path(str(m["in"]["lora_name"])).stem, "weight": _num(m["in"].get("strength_model")) or 1.0})
        loras += _power_loras(m)
    return {"kind": "h3", "prompt": prompt if isinstance(prompt, str) else "", "first": pic("first_frame") or pic("start_image"),
            "last": pic("last_frame") or pic("end_image"), "seconds": secs, "loras": loras, "nodes": [n["type"]]}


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


def flatten(d):
    """ComfyUI's subgraphs (newer workflows: a node whose type is the id of a graph kept in definitions.subgraphs,
    e.g. the "Image Edit (Flux.2 Klein 9B)" templates) opened up into their own nodes, nested ones too, so a chain
    can be read from them. A link into the subgraph's input comes from what feeds that input outside; a link out of
    its output from the node inside that feeds it. A bypassed subgraph's nodes are bypassed."""
    if not isinstance(d, dict) or not isinstance(d.get("nodes"), list):
        return d
    subs = {s.get("id"): s for s in ((d.get("definitions") or {}).get("subgraphs") or []) if isinstance(s, dict)}
    if not subs:
        return d

    def norm(l):
        if isinstance(l, list) and len(l) >= 5:
            return [l[0], l[1], l[2], l[3], l[4], l[5] if len(l) > 5 else ""]
        if isinstance(l, dict) and "id" in l:
            return [l["id"], l.get("origin_id"), l.get("origin_slot", 0), l.get("target_id"), l.get("target_slot", 0), l.get("type", "")]
        return None

    nodes = [dict(n) for n in d["nodes"] if isinstance(n, dict)]
    links = [x for x in (norm(l) for l in d.get("links") or []) if x]
    fresh = iter(range(10 ** 7, 10 ** 8))
    for _ in range(12):  # (nested subgraphs: one level a pass)
        inst = next((n for n in nodes if n.get("type") in subs), None)
        if not inst:
            break
        sg = subs[inst["type"]]
        iid = inst.get("id")
        idmap = {n.get("id"): next(fresh) for n in sg.get("nodes") or [] if isinstance(n, dict)}
        by_id = {l[0]: l for l in links}
        feeds = {}  # the instance's input name -> (origin node, slot) outside
        for i in inst.get("inputs") or []:
            l = by_id.get(i.get("link")) if isinstance(i, dict) else None
            if l:
                feeds[i.get("name")] = (l[1], l[2])
        in_names = [i.get("name") for i in sg.get("inputs") or []]
        out_src, linkmap, new_links = {}, {}, []
        for l in (norm(x) for x in sg.get("links") or []):
            if not l:
                continue
            o, os_, t, ts = l[1], l[2], l[3], l[4]
            if o == -10:
                src = feeds.get(in_names[os_] if 0 <= os_ < len(in_names) else None)
                if not src:
                    continue
                o, os_ = src
            else:
                o = idmap.get(o, o)
            if t == -20:
                out_src[ts] = (o, os_)
                continue
            nid = next(fresh)
            linkmap[l[0]] = nid
            new_links.append([nid, o, os_, idmap.get(t, t), ts, l[5]])
        inner = []
        for n in sg.get("nodes") or []:
            if not isinstance(n, dict):
                continue
            m = dict(n, id=idmap[n.get("id")])
            m["inputs"] = [dict(i, link=linkmap.get(i.get("link"))) if isinstance(i, dict) else i for i in n.get("inputs") or []]
            if inst.get("mode") in (2, 4):
                m["mode"] = inst["mode"]
            inner.append(m)
        kept = []
        for l in links:
            if l[3] == iid:
                continue  # (into the subgraph: replaced by the links inside)
            if l[1] == iid:
                src = out_src.get(l[2])
                if not src:
                    continue
                l = [l[0], src[0], src[1], l[3], l[4], l[5]]
            kept.append(l)
        links = kept + new_links
        nodes = [n for n in nodes if n is not inst] + inner
    return {**d, "nodes": nodes, "links": links}


def to_chain(d):
    """-> {"steps": [...], "skipped": [node types], "notes": [...]} or None when it isn't a ComfyUI workflow."""
    g = Graph(flatten(d))
    if not g.nodes:
        return None
    steps, memo, skipped, notes = [], {}, [], []

    def text(ref, side="positive"):
        """side: for nodes that carry both (ControlNetApplyAdvanced…), which of their two outputs this is"""
        got = g.get(ref)
        while got:
            nid, n = got
            if n["type"] in ("CLIPTextEncode", "CLIPTextEncodeSDXL", "CLIPTextEncodeFlux", "TextEncodeQwenImageEdit",
                             "CLIPTextEncodeHiDream", "TextEncodeQwenImageEditPlus", "MiniMaxH3ImageConditioning"):
                for k in ("text", "text_g", "t5xxl", "clip_l", "prompt"):
                    if k in n["in"]:
                        v = g.value(n["in"][k])
                        if isinstance(v, str):
                            return v
                return ""
            if n["type"] == "ConditioningZeroOut":  # (FLUX.2 / Klein's empty negative: the positive, zeroed)
                return ""
            if "text" in n["in"] and "clip" in n["in"]:  # (a prompt box of another make: a group node, a custom encoder)
                v = g.value(n["in"]["text"])
                if isinstance(v, str):
                    return v
            nxt = (n["in"].get(side) if isinstance(n["in"].get(side), tuple) else None) \
                or n["in"].get("conditioning") or n["in"].get("conditioning_1") or n["in"].get("positive")
            got = g.get(nxt) if isinstance(nxt, tuple) else None
        return ""

    def model_of(ref, ipa=None):
        """ipa: a dict that gets the IP-Adapter on the model path (its picture's step id and weight), if any"""
        loras, name, got = [], None, g.get(ref)
        for _ in range(40):
            if not got:
                break
            _, n = got
            if ipa is not None and "ipadapter" in n["type"].lower().replace(" ", "") and "ref" not in ipa \
                    and isinstance(n["in"].get("image"), tuple):
                # 🖼 IP-Adapter (IPAdapter Apply / Advanced / plus…): the step's reference picture (SD 1.5 / SDXL)
                w = _num(g.value(n["in"].get("weight")))
                ipa.update(ref=n["in"]["image"], ref_scale=round(min(1.5, max(0.1, w)), 2) if w is not None else 0.6)
            if n["type"] in MODEL_LOADERS:
                name = g.value(n["in"].get("ckpt_name") or n["in"].get("unet_name"))
                break
            if "LoraLoader" in n["type"] and n["in"].get("lora_name"):
                loras.append({"name": Path(str(g.value(n["in"]["lora_name"]))).stem,
                              "weight": _num(g.value(n["in"].get("strength_model"))) or 1.0})
            loras += [x for x in reversed(_power_loras(n))]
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
            if rn["type"].startswith("MiniMaxH3Image") and "Conditioning" in rn["type"]:
                # MiniMax-H3 image editing: <Picture 1>, <Picture 2>… go in as images.image_1, images.image_2…
                keys = sorted((k for k in rn["in"] if k.startswith("images.image_") and isinstance(rn["in"][k], tuple)),
                              key=lambda k: int(k.rsplit("_", 1)[-1]) if k.rsplit("_", 1)[-1].isdigit() else 99)
                return [x for x in (for_image(rn["in"][k]) for k in keys) if x]
            if rn["type"].startswith("TextEncodeQwenImageEdit"):  # Qwen Image Edit (Plus): image1, image2, image3
                keys = [k for k in ("image1", "image2", "image3", "image") if isinstance(rn["in"].get(k), tuple)]
                got_ = [x for x in (for_image(rn["in"][k]) for k in keys) if x]
                if got_:
                    return got_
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
                if "inpaint" in low:  # (an inpainting ControlNet only helps fill a masked area: the step does that itself)
                    nxt = cn["in"].get("conditioning") or cn["in"].get("positive")
                    got = g.get(nxt) if isinstance(nxt, tuple) else None
                    continue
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
        elif t in LOADERS:
            sid = add({"type": "pic", "picture": str(g.value(n["in"].get("image")) or ""), "from": None})
        elif t in ("ImagePadForOutpaint", "Pad Image for Outpainting", "ImagePadForOutpaintMasked", "ImagePadForOutpaintTargetSize") \
                or ("outpaint" in t.lower() and "pad" in t.lower()):
            # ↔ outpainting: the picture made bigger on some sides, and the new part filled in. The app's ↔ Expand
            # step does both (FLUX.2 Klein's outpaint LoRA); the sampler that filled it in joins it (below)
            pads = {k: _num(g.value(n["in"].get(k)), int) or 0 for k in ("left", "top", "right", "bottom")}
            sid = add({"type": "expand", "comfy": t, "from": for_image(n["in"].get("image")), "pads": pads})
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
        elif isinstance(n["in"].get("image"), str) and not any(isinstance(v, tuple) for k, v in n["in"].items()
                                                               if k in ("image", "images", "pixels")):
            # a picture loader of its own (e.g. a crop / rotate / pad node you upload a picture into)
            sid = add({"type": "pic", "picture": n["in"]["image"], "from": None})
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
        noise = g.get(ins.get("noise")) if isinstance(ins.get("noise"), tuple) else None
        no_noise = (noise and noise[1]["type"] == "DisableNoise") or ins.get("add_noise") in (False, "disable") \
            or (n["type"] == "SamplerCustom" and ins.get("w0") is False)
        prev = g.get(ins.get("latent_image")) if isinstance(ins.get("latent_image"), tuple) else None
        if no_noise and prev and prev[1]["type"] in SAMPLERS:
            # (split steps: a later part of the same picture, e.g. SplitSigmas' cleanup steps)
            memo[nid] = for_sampler(ins.get("latent_image"))
            return memo[nid]
        step = {"type": "make", "from": None}
        guider = g.get(ins.get("guider")) if isinstance(ins.get("guider"), tuple) else None
        gin = guider[1]["in"] if guider else ins
        refs = reference_pictures(gin.get("positive") or gin.get("conditioning"))
        guide = controlnet_of(gin.get("positive") or gin.get("conditioning"))
        ipa = {}
        step["model_name"], step["loras"] = model_of(gin.get("model"), ipa)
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
            elif ln["type"] in ("InpaintModelConditioning", "VAEEncodeForInpaint", "INPAINT_VAEEncodeInpaintConditioning"):
                # 🖌 inpainting (FLUX Fill…): the picture changed only in an area; here an ✏️ Edit with words of the
                # area marked on its 🖼 step (▭ Mark an area), or after a 🎯 Select
                step["type"], step["from"], step["area"] = "edit", for_image(ln["in"].get("pixels")), True
                notes.append("its inpainting became ✏️ Edit with words: drag ▭ Mark an area on the 🖼 Picture step "
                             "(or add a 🎯 Select) to say where")
            elif ln["type"].startswith("MiniMaxH3Image"):
                pass  # (MiniMax-H3's own latent: its pictures are the step's, below)
            else:
                skipped.append(ln["type"])
        grow = next((s_ for s_ in steps if s_["id"] == step["from"] and s_["type"] == "expand"), None) \
            if step["type"] in ("redraw", "edit") and step["from"] else None
        if grow:
            # the sampler that fills in the padded picture: ↔ Expand does that itself, so its words go there
            grow["prompt"] = grow.get("prompt") or step["prompt"]
            if step.pop("area", None) and notes and notes[-1].startswith("its inpainting became"):
                notes.pop()
            notes.append("its outpainting became a ↔ Expand step (FLUX.2 Klein fills in the new part)")
            memo[nid] = grow["id"]
            return memo[nid]
        if guide:  # 🦴 a ControlNet on the prompt: the step's guide picture (SD 1.5 / SDXL)
            step.update(guide)
        if ipa.get("ref") and step["type"] in ("make", "redraw", "hires"):
            sid = for_image(ipa["ref"])
            if sid:
                step.update(ref=sid, ref_scale=ipa["ref_scale"])
        if refs and (step["type"] == "make" or (step["type"] == "redraw" and step["from"] == refs[0]
                                                 and (denoise is None or denoise >= 0.99))):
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
                and g.get(v)[1]["type"] in LOADERS]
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
    seg = []
    for nid, n in g.nodes.items():
        low = n["type"].lower()
        if off(n) or not any(k in low for k in ("sam3", "segment", "clipseg")) or "loader" in low:
            continue
        w = g.value(n["in"].get("prompt") if "prompt" in n["in"] else n["in"].get("text"))
        if isinstance(w, str) and w.strip():
            seg.append(w.strip())
    edits = [s_ for s_ in steps if s_["type"] == "edit"]
    if seg and edits:
        e = edits[0]
        sel = {"type": "select", "words": " and ".join(dict.fromkeys(seg)), "from": e["from"]}
        e["from"] = add(sel)
        steps.remove(sel)
        steps.insert(steps.index(e), sel)  # (before the edit, so it's laid out first)
        e.pop("area", None)
        notes.append(f"its segmenting by words became a 🎯 Select of “{sel['words']}”")
        if not e.get("prompt") and e.get("refs"):
            e["prompt"] = ("Replace the selected part of picture 1 with the same part from picture 2, matching the skin "
                           "tone, lighting and angle of picture 1")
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
    same, kept = {}, []
    for s_ in steps:
        s_["from"] = same.get(s_.get("from"), s_.get("from"))
        s_["refs"] = [same.get(r, r) for r in s_.get("refs", [])] or s_.pop("refs", None) or []
        if not s_["refs"]:
            s_.pop("refs")
        key = json.dumps({k: v for k, v in s_.items() if k not in ("id", "seed")}, sort_keys=True, default=str)
        twin = next((k for k in kept if k[0] == key), None)
        if twin and s_["type"] != "pic":
            same[s_["id"]] = twin[1]
            continue
        kept.append((key, s_["id"]))
    if same:  # (one of each: e.g. a switch between a fast and a slow way of making the same picture)
        steps[:] = [s_ for s_ in steps if s_["id"] not in same]
        for s_ in steps:
            s_["from"] = same.get(s_.get("from"), s_.get("from"))
            if s_.get("face"):
                s_["face"] = same.get(s_["face"], s_["face"])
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
        v = video_of(d)
        if v and v["kind"] == "h3":
            return {"video": v, "steps": [], "skipped": [], "notes": []}
        if v:
            raise ValueError("That's a video workflow (" + ", ".join(v["nodes"][:3]) + ") for a video model this app doesn't "
                             "run. 🎬 Video makes clips with MiniMax-H3: its workflows open there.")
        res = to_chain(d)
        if res:
            return res
    raise ValueError("No ComfyUI workflow with a sampler in that file (a workflow .json, or a picture ComfyUI saved "
                     "with its workflow inside).")

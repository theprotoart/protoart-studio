"""Read the settings a picture was made with (or a .json of settings) so Create can load them.

Understands:
  * A1111 / Forge / SD.Next / Fooocus-style PNG "parameters" text (also in JPEG / WebP EXIF user comments)
  * ComfyUI: the "prompt" (API) graph in a PNG, or a ComfyUI .json (API format or a saved workflow)
  * Protoart Studio's own settings (PNG "protoart" text, or a .json exported from the app)
  * InvokeAI ("invokeai_metadata") and DiffusionBee-style plain JSON with prompt / seed / steps keys
Everything is read only: nothing in the file is run.
"""
import json
import re
from pathlib import Path

FIELDS = ("prompt", "negative_prompt", "steps", "cfg", "sampler", "seed", "width", "height", "model_name", "loras",
          "clip_skip", "strength", "source")


def _num(v, cast=float):
    try:
        return cast(v)
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------ A1111 text
_LORA_TAG = re.compile(r"<lora:([^:>]+):([0-9.]+)>")


def parse_a1111(text):
    """'prompt\\nNegative prompt: …\\nSteps: 20, Sampler: Euler a, CFG scale: 7, Seed: 1, Size: 512x768, Model: x'"""
    text = (text or "").strip()
    if not text:
        return None
    lines = text.split("\n")
    params_line = ""
    if lines and re.match(r"^\s*Steps:\s*\d+", lines[-1]):
        params_line = lines.pop()
    prompt_lines, neg_lines, in_neg = [], [], False
    for ln in lines:
        if ln.startswith("Negative prompt:"):
            in_neg = True
            ln = ln[len("Negative prompt:"):].strip()
        (neg_lines if in_neg else prompt_lines).append(ln)
    out = {"prompt": "\n".join(prompt_lines).strip(), "negative_prompt": "\n".join(neg_lines).strip(), "source": "A1111"}
    params = {}
    for m in re.finditer(r'\s*([\w \-/]+):\s*("(?:\\.|[^"\\])*"|[^,]*)(?:,|$)', params_line):
        params[m.group(1).strip().lower()] = m.group(2).strip().strip('"')
    out["steps"] = _num(params.get("steps"), int)
    out["cfg"] = _num(params.get("cfg scale"))
    out["seed"] = _num(params.get("seed"), int)
    out["sampler"] = params.get("sampler")
    if params.get("schedule type"):
        out["scheduler"] = params["schedule type"]
    if params.get("size") and "x" in params["size"]:
        w, h = params["size"].lower().split("x", 1)
        out["width"], out["height"] = _num(w, int), _num(h, int)
    out["model_name"] = params.get("model")
    out["clip_skip"] = _num(params.get("clip skip"), int)
    out["strength"] = _num(params.get("denoising strength"))
    loras = [{"name": n, "weight": float(w)} for n, w in _LORA_TAG.findall(out["prompt"])]
    if loras:
        out["loras"] = loras
        out["prompt"] = _LORA_TAG.sub("", out["prompt"]).replace(" ,", ",").strip(" ,")
    return out


# ------------------------------------------------------------------ ComfyUI
def parse_comfy(graph):
    """ComfyUI API graph {"3": {"class_type": "KSampler", "inputs": {...}}, …} (or a saved workflow)."""
    if isinstance(graph, dict) and "nodes" in graph and isinstance(graph["nodes"], list):
        try:  # (newer workflows keep their nodes inside subgraphs: opened up first)
            import comfy_chain
            graph = comfy_chain.flatten(graph)
        except Exception:  # noqa: BLE001
            pass
        return _parse_comfy_workflow(graph)
    if not isinstance(graph, dict):
        return None
    nodes = {k: v for k, v in graph.items() if isinstance(v, dict) and "class_type" in v}
    if not nodes:
        return None

    def node(ref):
        return nodes.get(str(ref[0])) if isinstance(ref, list) and ref else None

    def text_of(ref):
        n = node(ref)
        if not n:
            return ""
        inp = n.get("inputs", {})
        for key in ("text", "text_g", "prompt", "string"):
            if isinstance(inp.get(key), str):
                return inp[key]
            if isinstance(inp.get(key), list):
                return text_of(inp[key])
        return ""

    out = {"source": "ComfyUI", "loras": []}
    sampler = next((n for n in nodes.values() if "KSampler" in n["class_type"] or n["class_type"].startswith("SamplerCustom")), None)
    if sampler:
        inp = sampler.get("inputs", {})
        out["seed"] = _num(inp.get("seed", inp.get("noise_seed")), int)
        out["steps"] = _num(inp.get("steps"), int)
        out["cfg"] = _num(inp.get("cfg"))
        out["sampler"] = inp.get("sampler_name")
        out["scheduler"] = inp.get("scheduler")
        out["strength"] = _num(inp.get("denoise"))
        out["prompt"] = text_of(inp.get("positive"))
        out["negative_prompt"] = text_of(inp.get("negative"))
    for n in nodes.values():
        ct, inp = n["class_type"], n.get("inputs", {})
        if ct in ("CheckpointLoaderSimple", "CheckpointLoader", "UNETLoader", "UnetLoaderGGUF") and not out.get("model_name"):
            out["model_name"] = inp.get("ckpt_name") or inp.get("unet_name")
        elif "LoraLoader" in ct and inp.get("lora_name"):
            out["loras"].append({"name": Path(str(inp["lora_name"])).stem, "weight": _num(inp.get("strength_model")) or 1.0})
        elif ct in ("EmptyLatentImage", "EmptySD3LatentImage", "EmptyFlux2LatentImage", "EmptyHunyuanLatentVideo",
                    "EmptyChromaRadianceLatentImage") and not out.get("width"):
            out["width"], out["height"] = _num(inp.get("width"), int), _num(inp.get("height"), int)
        # newer workflows (FLUX, Klein, Qwen) split the sampler into parts: steps, sampler, guidance and seed nodes
        elif ct in ("BasicScheduler", "Flux2Scheduler", "SDTurboScheduler", "AlignYourStepsScheduler") and out.get("steps") is None:
            out["steps"] = _num(inp.get("steps"), int)
        elif ct == "KSamplerSelect" and not out.get("sampler"):
            out["sampler"] = inp.get("sampler_name")
        elif ct == "FluxGuidance" and out.get("cfg") is None:
            out["cfg"] = _num(inp.get("guidance"))
        elif ct in ("CFGGuider", "DualCFGGuider") and out.get("cfg") is None:
            out["cfg"] = _num(inp.get("cfg"))
        elif ct == "RandomNoise" and out.get("seed") is None:
            out["seed"] = _num(inp.get("noise_seed"), int)
        elif ct == "CLIPSetLastLayer" and inp.get("stop_at_clip_layer") is not None:
            out["clip_skip"] = abs(_num(inp.get("stop_at_clip_layer"), int) or 1)
    if not out.get("prompt"):  # no sampler hooked up the usual way: take the longest text box
        texts = sorted((n.get("inputs", {}).get("text") for n in nodes.values()
                        if isinstance(n.get("inputs", {}).get("text"), str)), key=len, reverse=True)
        if texts:
            out["prompt"] = texts[0]
    return out if (out.get("prompt") or out.get("seed") is not None) else None


# cg-use-everywhere (Apache-2.0): nodes that send what's plugged into them to every matching unplugged input, with no
# wires drawn. A saved workflow then has no link from the prompt boxes to the sampler: read their intent instead.
UE_NODES = {"Anything Everywhere", "Anything Everywhere3", "Anything Everywhere?", "Prompts Everywhere",
            "Seed Everywhere", "Simple String", "Combo Clone"}


def _parse_comfy_workflow(wf):
    """A saved ComfyUI workflow (the UI format): widgets_values instead of named inputs. Positive / negative come from
    where each prompt box is plugged in (a sampler's positive / negative, or a Prompts Everywhere's +ve / -ve), else
    from the box's title."""
    out = {"source": "ComfyUI workflow", "loras": []}
    nodes = {n.get("id"): n for n in wf.get("nodes", []) if isinstance(n, dict)}
    links = {}  # link id -> (from node, to node, to input name)
    for l in wf.get("links") or []:
        if isinstance(l, list) and len(l) >= 5:
            to = nodes.get(l[3]) or {}
            ins = to.get("inputs") or []
            name = ins[l[4]].get("name") if isinstance(l[4], int) and l[4] < len(ins) and isinstance(ins[l[4]], dict) else None
            links[l[0]] = (l[1], l[3], str(name or ""))

    def regex_role(props):
        """cg-use-everywhere 7: a node (or the UE node) that sends only to inputs whose name matches input_regex."""
        rx = ((props or {}).get("ue_properties") or {}).get("input_regex")
        if not rx:
            return None
        try:
            hits = [r for r in ("positive", "negative") if re.search(str(rx), r, re.I)]
        except re.error:
            return None
        return hits[0] if len(hits) == 1 else None

    def role_of(n):
        """"positive" / "negative" from where this node's output goes, or None."""
        own = regex_role(n.get("properties"))
        if own:
            return own
        for o in n.get("outputs") or []:
            for lid in (o or {}).get("links") or []:
                _f, to, name = links.get(lid, (None, None, ""))
                tn = nodes.get(to) or {}
                if name in ("positive", "negative"):
                    return name
                if tn.get("type") in UE_NODES and regex_role(tn.get("properties")):
                    return regex_role(tn.get("properties"))
                if tn.get("type") in UE_NODES:  # (Prompts Everywhere: first +ve, then -ve)
                    ins = [i.get("name") for i in tn.get("inputs") or [] if isinstance(i, dict)]
                    if name in ins and tn.get("type") == "Prompts Everywhere":
                        return "positive" if ins.index(name) == 0 else "negative"
                    title = str(tn.get("title") or "").lower()
                    if "neg" in title:
                        return "negative"
                    if "pos" in title or "+" in title:
                        return "positive"
        return None

    def text_of(n):
        wv = n.get("widgets_values") or []
        if wv and isinstance(wv[0], str):
            return wv[0]
        for i in n.get("inputs") or []:  # the text plugged in from a string node (Simple String, a primitive…)
            if isinstance(i, dict) and i.get("name") in ("text", "text_g") and i.get("link") in links:
                src = nodes.get(links[i["link"]][0]) or {}
                sv = src.get("widgets_values") or []
                if sv and isinstance(sv[0], str):
                    return sv[0]
        return None

    texts = []
    for n in nodes.values():
        t, wv = n.get("type", ""), n.get("widgets_values") or []
        if t.startswith("KSampler") and len(wv) >= 6:
            # [seed, control_after_generate, steps, cfg, sampler, scheduler, denoise]
            out["seed"], out["steps"], out["cfg"] = _num(wv[0], int), _num(wv[2], int), _num(wv[3])
            out["sampler"], out["scheduler"] = wv[4], wv[5]
            if len(wv) > 6:
                out["strength"] = _num(wv[6])
        elif t in ("CLIPTextEncode", "CLIPTextEncodeSDXL"):
            txt = text_of(n)
            if isinstance(txt, str):
                texts.append((role_of(n), n.get("title") or "", txt))
        elif t.startswith("CheckpointLoader") and wv:
            out["model_name"] = wv[0]
        elif "LoraLoader" in t and wv:
            out["loras"].append({"name": Path(str(wv[0])).stem, "weight": _num(wv[1]) if len(wv) > 1 else 1.0})
        elif t == "EmptyLatentImage" and len(wv) >= 2:
            out["width"], out["height"] = _num(wv[0], int), _num(wv[1], int)
        elif t == "Seed Everywhere" and wv and out.get("seed") is None:
            out["seed"] = _num(wv[0], int)
    pos = [x for role, title, x in texts if role == "positive"]
    neg = [x for role, title, x in texts if role == "negative"]
    rest = [(title, x) for role, title, x in texts if role is None]
    pos += [x for title, x in rest if "neg" not in title.lower()]
    neg += [x for title, x in rest if "neg" in title.lower()]
    if pos:
        out["prompt"] = pos[0]
    if neg:
        out["negative_prompt"] = neg[0]
    elif len(pos) > 1:
        out["negative_prompt"] = pos[1]
    return out if (out.get("prompt") or out.get("seed") is not None) else None


# ------------------------------------------------------------------ plain JSON (Protoart, InvokeAI, others)
_KEYS = {"prompt": ("prompt", "positive_prompt", "positive"), "negative_prompt": ("negative_prompt", "negative", "negativePrompt"),
         "steps": ("steps", "num_inference_steps"), "cfg": ("cfg", "cfg_scale", "guidance_scale", "scale"),
         "seed": ("seed",), "width": ("width",), "height": ("height",), "sampler": ("sampler", "sampler_name", "scheduler"),
         "model_name": ("model", "model_name", "ckpt_name"), "clip_skip": ("clip_skip",), "strength": ("strength", "denoise")}


def parse_plain(d):
    if not isinstance(d, dict):
        return None
    if isinstance(d.get("settings"), dict):  # a Protoart picture record
        d = {**d, **d["settings"]}
    out = {"source": "settings"}
    for field, keys in _KEYS.items():
        for k in keys:
            v = d.get(k)
            if isinstance(v, dict):  # InvokeAI {"model": {"name": …}}
                v = v.get("name") or v.get("model_name")
            if v not in (None, ""):
                out[field] = v
                break
    if isinstance(d.get("loras"), list):
        out["loras"] = [{"name": str(l.get("name") or l.get("model", {}).get("name") or ""), "weight": _num(l.get("weight")) or 1.0}
                        for l in d["loras"] if isinstance(l, dict)]
    for f, c in (("steps", int), ("seed", int), ("width", int), ("height", int), ("cfg", float), ("clip_skip", int), ("strength", float)):
        if f in out:
            out[f] = _num(out[f], c)
    return out if isinstance(out.get("prompt"), str) and out["prompt"].strip() else None


def from_json_text(text):
    try:
        d = json.loads(text)
    except Exception:
        return None
    if isinstance(d, dict) and d.get("app") == "Protoart Studio" and d.get("kind") == "settings":
        d = d.get("settings") or {}
    elif isinstance(d, dict) and d.get("app") == "Protoart Studio" and d.get("kind") == "settings_list":
        items = [x for x in d.get("items") or [] if isinstance(x, dict)]
        d = items[0] if items else {}  # several pictures exported together: the first one's settings
    return parse_comfy(d) or parse_plain(d) or (parse_plain(d.get("invokeai_metadata")) if isinstance(d, dict) else None)


# ------------------------------------------------------------------ files
def read(path):
    """-> dict of the FIELDS found (missing ones left out), or raises ValueError."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        if p.stat().st_size > 20 * 1024 * 1024:
            raise ValueError("That .json file is too big to be settings.")
        res = from_json_text(p.read_text(encoding="utf-8", errors="replace"))
        if not res:
            raise ValueError("No picture settings found in that .json (expected a ComfyUI workflow, A1111 / InvokeAI "
                             "settings, or one exported from Protoart Studio).")
        return _clean(res)
    from PIL import Image
    with Image.open(p) as im:
        info = dict(im.info or {})
        exif = im.getexif() if hasattr(im, "getexif") else {}
    for key in ("beestudio", "protoart", "Protoart", "settings"):
        if isinstance(info.get(key), str):
            r = from_json_text(info[key])
            if r:
                return _clean(dict(r, source="Protoart Studio"))
    if isinstance(info.get("parameters"), str):
        r = parse_a1111(info["parameters"])
        if r:
            return _clean(r)
    for key in ("prompt", "workflow"):
        if isinstance(info.get(key), str):
            r = from_json_text(info[key])
            if r:
                return _clean(r)
    if isinstance(info.get("invokeai_metadata"), str):
        r = from_json_text(info["invokeai_metadata"])
        if r:
            return _clean(dict(r, source="InvokeAI"))
    comment = exif.get(0x9286) if exif else None  # JPEG / WebP: EXIF UserComment (A1111 writes it there)
    if comment is not None:
        raw = comment if isinstance(comment, bytes) else str(comment).encode("utf-8", "ignore")
        txt = raw[8:].decode("utf-16-be", "ignore") if raw[:8] == b"UNICODE\x00" else raw.decode("utf-8", "ignore")
        r = parse_a1111(txt.strip("\x00 ")) or from_json_text(txt)
        if r:
            return _clean(r)
    for v in info.values():  # any other text chunk holding JSON or A1111 text
        if isinstance(v, str) and len(v) > 10:
            r = from_json_text(v) or (parse_a1111(v) if "Steps:" in v else None)
            if r:
                return _clean(r)
    raise ValueError("No settings found in that picture (it may have been saved without them, or by an app that "
                     "doesn't write them).")


def _clean(d):
    out = {k: v for k, v in d.items() if v not in (None, "", [])}
    for k in ("prompt", "negative_prompt"):
        if k in out:
            out[k] = str(out[k])[:8000]
    return out

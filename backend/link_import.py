"""📥 Add from link (Models): one box for any link.

  * a ComfyUI workflow (.json, or a picture with its workflow inside) on GitHub, Hugging Face, Civitai or anywhere:
    read (never run), turned into Create's settings, with a report of the models and LoRAs it uses (found on this
    Mac / missing, with an Install button when the workflow says where to get them) and the ComfyUI-only custom
    nodes it needs;
  * a Civitai or Hugging Face model page: handed to those panels;
  * a GitHub or Codeberg repository: a Protoart add-on (addons.py), or a ComfyUI custom-node pack (named, can't run here).
"""
import json
import os
import re
from pathlib import Path
from urllib.parse import urlparse

import settings_import

MAX_MB = 20
# ComfyUI's own nodes (newer workflows also say so: properties.cnr_id == "comfy-core"); anything else is a custom node
CORE = set("""KSampler KSamplerAdvanced CheckpointLoaderSimple CheckpointLoader CLIPTextEncode CLIPTextEncodeSDXL
CLIPTextEncodeSDXLRefiner CLIPTextEncodeFlux EmptyLatentImage EmptySD3LatentImage EmptyFlux2LatentImage VAEDecode
VAEEncode VAEDecodeTiled VAEEncodeTiled SaveImage PreviewImage LoadImage LoadImageMask LoraLoader LoraLoaderModelOnly
UNETLoader DualCLIPLoader TripleCLIPLoader CLIPLoader VAELoader FluxGuidance ControlNetLoader DiffControlNetLoader
ControlNetApply ControlNetApplyAdvanced ControlNetApplySD3 SetUnionControlNetType ImageScale ImageScaleBy
ImageScaleToTotalPixels LatentUpscale LatentUpscaleBy UpscaleModelLoader ImageUpscaleWithModel CLIPSetLastLayer
ConditioningCombine ConditioningSetArea ConditioningConcat ConditioningZeroOut ConditioningAverage ModelSamplingFlux
ModelSamplingSD3 ModelSamplingAuraFlow ModelSamplingDiscrete SamplerCustom SamplerCustomAdvanced BasicGuider CFGGuider
DualCFGGuider BasicScheduler KarrasScheduler KSamplerSelect RandomNoise DisableNoise SplitSigmas Note MarkdownNote
Reroute PrimitiveNode PrimitiveString PrimitiveInt PrimitiveFloat CLIPVisionLoader CLIPVisionEncode unCLIPConditioning
StyleModelLoader StyleModelApply InpaintModelConditioning SetLatentNoiseMask VAEEncodeForInpaint ImageInvert
ImagePadForOutpaint ReferenceLatent TextEncodeQwenImageEdit TextEncodeQwenImageEditPlus Flux2Scheduler ImageStitch
FluxKontextImageScale GetImageSize ImageBatch ImageCrop LatentBatch RepeatLatentBatch EmptyImage SolidMask
MaskToImage ImageToMask GrowMask FeatherMask InvertMask CropMask ImageCompositeMasked LatentComposite
SaveAnimatedWEBP SaveLatent LoadLatent PerturbedAttentionGuidance FreeU FreeU_V2 HypernetworkLoader
CLIPMergeSimple ModelMergeSimple LoraModelLoader EmptyHunyuanLatentVideo EmptyQwenImageLayeredLatentImage Canny
InstructPixToPixConditioning DifferentialDiffusion SamplerEulerAncestral SamplerDPMPP_2M_SDE SamplerDPMPP_SDE
SamplerDPMPP_3M_SDE SDTurboScheduler AlignYourStepsScheduler ExponentialScheduler PolyexponentialScheduler VPScheduler
BetaSamplingScheduler ModelSamplingContinuousEDM ImageQuantize ImageBlur ImageSharpen Morphology ImageFromBatch
LoadImageOutput ConditioningSetTimestepRange ConditioningSetMask ThresholdMask CLIPTextEncodeHunyuanDiT
TextEncodeHunyuanVideo_ImageToVideo PatchModelAddDownscale RescaleCFG SelfAttentionGuidance TomePatchModel
UpscaleModelLoader ImageScaleToMaxDimension ResizeAndPadImage EmptyChromaRadianceLatentImage""".split())
DIRS = {"checkpoints": "models", "loras": "loras", "vae": "vaes", "controlnet": "controlnets"}  # (paths.STORE names)
# also installable when you pick the file yourself (📥 a Hugging Face link to files): not offered for a workflow's
# parts, where these are usually the standard ones the app already has its own version of
PICKED_DIRS = {**DIRS, "text_encoders": "text_encoders", "embeddings": "embeddings"}
SAFE_HOSTS = ("huggingface.co", "civitai.com", "civitai.red")
# where code repositories can come from: host -> its API for a repository ({o}/{r}). Codeberg runs Forgejo (Gitea's API)
FORGES = {"github.com": "https://api.github.com/repos/{o}/{r}", "codeberg.org": "https://codeberg.org/api/v1/repos/{o}/{r}"}


# ------------------------------------------------------------------ links
def kind_of(url):
    """civitai | huggingface | github_repo | file (a .json / picture to read) | unknown"""
    u = urlparse(url.strip())
    host, path = (u.netloc or "").lower().removeprefix("www."), u.path
    if u.scheme not in ("http", "https") or not host:
        return "unknown"
    if re.search(r"\.(json|png|webp|jpe?g)$", path, re.I) or host == "raw.githubusercontent.com" \
            or (host == "gist.githubusercontent.com"):
        return "file"
    if host in ("civitai.com", "civitai.red", "civitai.green", "civarchive.com"):
        return "civitai"
    if host == "huggingface.co":
        return "huggingface"
    if host in FORGES and len([p for p in path.split("/") if p]) >= 2:
        return "github_repo"  # (GitHub or Codeberg)
    return "unknown"


def direct_url(url):
    """The link to the file itself: GitHub 'blob' pages -> raw, Hugging Face 'blob' -> 'resolve'."""
    u = urlparse(url.strip())
    host, parts = u.netloc.lower().removeprefix("www."), [p for p in u.path.split("/") if p]
    if host == "github.com" and len(parts) > 4 and parts[2] in ("blob", "raw"):
        return f"https://raw.githubusercontent.com/{parts[0]}/{parts[1]}/{'/'.join(parts[3:])}"
    if host == "codeberg.org" and len(parts) > 4 and parts[2] in ("src", "raw"):  # /src/branch/main/x.json -> /raw/…
        return f"https://codeberg.org/{parts[0]}/{parts[1]}/raw/{'/'.join(parts[3:])}"
    if host == "huggingface.co" and "blob" in parts:
        i = parts.index("blob")
        return "https://huggingface.co/" + "/".join(parts[:i] + ["resolve"] + parts[i + 1:])
    return url.strip()


def fetch(url, dest_dir, headers=None):
    """Download a workflow file (at most MAX_MB) with curl; -> its path. A name with no extension (Civitai's
    /api/download/models/<id>) is given one from what the file turns out to be (.json, .zip or a picture)."""
    import subprocess
    import net
    name = re.sub(r"[^\w.\-]+", "_", os.path.basename(urlparse(url).path) or "workflow.json")[:80] or "workflow.json"
    dest = Path(dest_dir) / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    extra = []
    for k, v in (headers or {}).items():  # (Civitai's key, only ever for Civitai's own addresses: see the caller)
        extra += ["-H", f"{k}: {v}"]
    r = subprocess.run([net.CURL, "-sS", "-L", "--fail", "--proto", "=https", "--proto-redir", "=https",
                        "--max-filesize", str(MAX_MB * 1024 * 1024), "--max-time", "120", "-A", "ProtoartStudio",
                        *extra, "-o", str(dest), direct_url(url)], capture_output=True, text=True)
    if r.returncode != 0:
        msg = (r.stderr or "").strip().splitlines()[-1:] or [""]
        if "maximum file size" in msg[0].lower():
            raise ValueError(f"That file is over {MAX_MB} MB: too big to be a workflow.")
        raise ConnectionError(f"Couldn't download it ({msg[0][:160] or 'error ' + str(r.returncode)}).")
    return str(_named(dest))


def _named(path):
    """A downloaded file without a usable extension gets the one its first bytes say."""
    p = Path(path)
    if p.suffix.lower() in (".json", ".zip", ".png", ".webp", ".jpg", ".jpeg"):
        return p
    head = p.read_bytes()[:16]
    ext = (".zip" if head.startswith(b"PK\x03\x04") else ".png" if head.startswith(b"\x89PNG")
           else ".webp" if head[:4] == b"RIFF" else ".jpg" if head.startswith(b"\xff\xd8")
           else ".json" if head.lstrip()[:1] in (b"{", b"[") else "")
    if not ext:
        return p
    q = p.with_name(p.name + ext)
    p.replace(q)
    return q


ZIP_MAX_FILES = 60


def workflow_files(path):
    """The workflow files a download holds: itself, or the .json and pictures inside a .zip (Civitai packs workflows
    that way). Only those are unpacked, flat, by their own base name: nothing can land outside the folder, and
    nothing in the zip is run."""
    import zipfile
    p = Path(path)
    if p.suffix.lower() != ".zip":
        return [str(p)]
    out_dir = p.with_suffix("")  # (this download's own folder, beside it: emptied first, so a re-check starts clean)
    import shutil
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    found = []
    with zipfile.ZipFile(p) as z:
        for info in z.infolist()[:2000]:
            name = os.path.basename(info.filename.replace("\\", "/"))
            if info.is_dir() or not name or name.startswith(".") or "__MACOSX" in info.filename:
                continue
            if not name.lower().endswith((".json", ".png")) or info.file_size > MAX_MB * 1024 * 1024:
                continue
            safe = re.sub(r"[^\w.\- ]+", "_", name)[:100]
            dest = out_dir / safe
            n = 2
            while dest.exists():
                dest = out_dir / f"{Path(safe).stem}~{n}{Path(safe).suffix}"
                n += 1
            with z.open(info) as src, open(dest, "wb") as f:
                f.write(src.read(MAX_MB * 1024 * 1024 + 1)[:MAX_MB * 1024 * 1024])
            found.append(str(dest))
            if len(found) >= ZIP_MAX_FILES:
                break
    return found


def _size(graph):
    if not isinstance(graph, dict):
        return 0
    return len(graph.get("nodes") or []) if "nodes" in graph else len(graph)


# ------------------------------------------------------------------ what a ComfyUI workflow uses
def graph_from_file(path):
    """The workflow inside a .json or a ComfyUI picture: the UI format ({"nodes": …}) or the API one."""
    p = Path(path)
    if p.suffix.lower() == ".json" or p.read_bytes()[:64].lstrip()[:1] in (b"{", b"["):
        return json.loads(p.read_text(encoding="utf-8", errors="replace"))
    from PIL import Image
    with Image.open(p) as im:
        info = dict(im.info or {})
    for key in ("workflow", "prompt"):
        if isinstance(info.get(key), str):
            try:
                return json.loads(info[key])
            except ValueError:
                pass
    return None


def _nodes(graph):
    """-> [(type, values dict-or-list, properties)] for both formats."""
    if isinstance(graph, dict) and isinstance(graph.get("nodes"), list):
        out = []
        for n in graph["nodes"]:
            out.append((str(n.get("type") or ""), n.get("widgets_values") or [], n.get("properties") or {}))
        for sg in (graph.get("definitions") or {}).get("subgraphs") or []:  # newer workflows: nodes inside subgraphs
            out += _nodes(sg)
        return out
    if isinstance(graph, dict):
        return [(str(v.get("class_type")), v.get("inputs") or {}, (v.get("_meta") or {}))
                for v in graph.values() if isinstance(v, dict) and "class_type" in v]
    return []


FILE_KEYS = {"ckpt_name": "checkpoints", "unet_name": "diffusion_models", "lora_name": "loras", "vae_name": "vae",
             "control_net_name": "controlnet", "clip_name": "text_encoders", "clip_name1": "text_encoders",
             "clip_name2": "text_encoders", "clip_name3": "text_encoders", "model_name": "upscale_models",
             "style_model_name": "style_models"}
TYPE_DIR = {"CheckpointLoaderSimple": "checkpoints", "CheckpointLoader": "checkpoints", "UNETLoader": "diffusion_models",
            "LoraLoader": "loras", "LoraLoaderModelOnly": "loras", "VAELoader": "vae", "ControlNetLoader": "controlnet",
            "DiffControlNetLoader": "controlnet", "CLIPLoader": "text_encoders", "DualCLIPLoader": "text_encoders",
            "TripleCLIPLoader": "text_encoders", "UpscaleModelLoader": "upscale_models", "CLIPVisionLoader": "clip_vision",
            "StyleModelLoader": "style_models"}


# ComfyUI custom nodes the app has its own version of (Chain turns them into its steps), and their model files
OWN_NODES = {"SeedVR2VideoUpscaler": "🌱 SeedVR2 upscale", "SeedVR2LoadDiTModel": "🌱 SeedVR2 upscale",
             "SeedVR2LoadVAEModel": "🌱 SeedVR2 upscale", "DepthAnything_V2": "🌊 Depth map",
             "DepthAnythingV2Preprocessor": "🌊 Depth map", "DownloadAndLoadDepthAnythingV2Model": "🌊 Depth map",
             "CannyEdgePreprocessor": "✏️ Edge map (Canny)",
             # ReActor (Gourieff's ComfyUI-ReActor): the app's own face swap and face restore do these
             "ReActorFaceSwap": "🔁 Face swap", "ReActorFaceSwapOpt": "🔁 Face swap", "ReActorOptions": "🔁 Face swap",
             "ReActorLoadFaceModel": "🔁 Face swap", "ReActorBuildFaceModel": "🔁 Face swap",
             "ReActorRestoreFace": "🙂 Restore faces", "ReActorFaceBoost": "🙂 Restore faces",
             "ReActorMaskHelper": "🔁 Face swap",
             # ZenID (vuongminh1907/ComfyUI_ZenID, InstantID-based face swap): the app's own face swap does it
             "ApplyZenID": "🔁 Face swap", "ZenIDCombineFace": "🔁 Face swap", "InstantIDModelLoader": "🔁 Face swap",
             "InstantIDFaceAnalysis": "🔁 Face swap", "ApplyInstantID": "🔁 Face swap"}
OWN_FILES = (("seedvr2", "🌱 SeedVR2 upscale"), ("depth_anything", "🌊 Depth map"), ("depthanything", "🌊 Depth map"),
             ("inswapper", "🔁 Face swap"), ("reswapper", "🔁 Face swap"), ("hyperswap", "🔁 Face swap"),
             ("codeformer", "🙂 Restore faces"), ("gfpgan", "🙂 Restore faces"), ("gpen", "🙂 Restore faces"),
             ("retinaface", "🔁 Face swap"), ("buffalo_l", "🔁 Face swap"), ("antelopev2", "🔁 Face swap"),
             ("instantid", "🔁 Face swap"), ("ip-adapter.bin", "🔁 Face swap"))


def analyse(graph):
    """-> {"files": [{"name", "directory", "url"?}], "custom": [{"type", "pack"?}], "family": hint or None}"""
    files, custom, seen, own = [], {}, set(), set()
    models_listed = {}
    for m in (graph.get("models") or []) if isinstance(graph, dict) else []:  # top-level "models" (with download links)
        if isinstance(m, dict) and m.get("name"):
            models_listed[str(m["name"])] = m
    for t, vals, props in _nodes(graph):
        for m in props.get("models") or []:  # per node (ComfyUI's template workflows)
            if isinstance(m, dict) and m.get("name"):
                models_listed.setdefault(str(m["name"]), m)
        pack = props.get("cnr_id") or props.get("aux_id")
        if t in settings_import.UE_NODES or "use-everywhere" in str(pack):
            continue  # (cg-use-everywhere only draws wires invisibly: nothing to run, its links are read in their place)
        if t in OWN_NODES:
            own.add(OWN_NODES[t])
        elif (pack and pack != "comfy-core") or (not pack and t not in CORE and t):
            custom[t] = pack or ""
        names = []
        if isinstance(vals, dict):  # API format: named inputs
            names = [(v, FILE_KEYS[k]) for k, v in vals.items() if k in FILE_KEYS and isinstance(v, str)]
        elif t in TYPE_DIR:  # UI format: file names are the text values ending in a model extension
            names = [(v, TYPE_DIR[t]) for v in vals if isinstance(v, str) and re.search(r"\.(safetensors|ckpt|pt|pth|bin|gguf|sft)$", v, re.I)]
        for name, d in names:
            key = (os.path.basename(name), d)
            if key in seen:
                continue
            seen.add(key)
            files.append({"name": os.path.basename(name), "directory": d})
    for f in files:
        m = models_listed.get(f["name"])
        if m and isinstance(m.get("url"), str):
            f["url"] = m["url"]
    for name, m in models_listed.items():  # listed but not found in a node (e.g. inside a subgraph we don't read)
        if not any(f["name"] == name for f in files):
            files.append({"name": name, "directory": str(m.get("directory") or ""), **({"url": m["url"]} if m.get("url") else {})})
    kept = []
    for f in files:  # model files of the parts the app does its own way: not needed
        hit = next((label for key, label in OWN_FILES if key in f["name"].lower()), None)
        if hit:
            own.add(hit)
        else:
            kept.append(f)
    files = kept
    return {"own": sorted(own), "files": files, "custom": [{"type": k, "pack": v} for k, v in sorted(custom.items())],
            "family": family_hint([f["name"] for f in files])}


FAMILY_WORDS = [("flux2", r"flux[._-]?2|klein"), ("flux3", r"flux[._-]?3"), ("flux", r"flux1|flux[._-]?dev|flux[._-]?schnell|flux"),
                ("zimage", r"z[._-]?image"), ("qwen21", r"qwen[._-]?image"), ("krea2", r"krea"),
                ("sdxl", r"sdxl|pony|illustrious|noob|xl[._-]"), ("sd15", r"sd[._-]?1[._-]?5|v1-5|sd15")]


def family_hint(names):
    text = " ".join(names).lower()
    for fam, pat in FAMILY_WORDS:
        if re.search(pat, text):
            return fam
    return None


RECIPES = [(r"bfs_head", "head_swap", "🧑 Head swap (Image to image → ✨ Edit with words → 🧩 Two pictures → one)"),
           (r"refcontrol.*depth", "depth_ref", "🌊 Character into a depth map (Image to image → ✨ Edit with words → recipes)")]


def recipe_for(files):
    for pat, rid, label in RECIPES:
        if any(re.search(pat, f["name"], re.I) for f in files):
            return {"id": rid, "label": label}
    return None


def install_target(f, picked=False):
    """Where a missing file can go (Protoart folder name) and from where, or None with why not.
    picked: you chose this file yourself (a Hugging Face link to files), so text readers and embeddings can go too."""
    url = f.get("url") or ""
    store = (PICKED_DIRS if picked else DIRS).get(f.get("directory"))
    if not store:
        return None, ("a part in ComfyUI's own format: not needed, the app uses its own version of this kind of model "
                      "(pick it in Create, or get it in Models)")
    if not url:
        return None, "the workflow doesn't say where to download it: search for its name on Civitai or Hugging Face"
    host = urlparse(url).netloc.lower().removeprefix("www.")
    if host not in SAFE_HOSTS:
        return None, f"it's on {host}: only Hugging Face and Civitai links are installed from the app"
    if host == "huggingface.co" and not re.search(r"\.safetensors(\?|$)", url, re.I) and \
            not (store == "text_encoders" and re.search(r"\.gguf(\?|$)", url, re.I)):
        return None, "only .safetensors files are installed (other kinds can hold hidden code)"
    return store, None


# ------------------------------------------------------------------ a GitHub repository
# programs of their own that do something the app already has built in: where to find it instead
BUILT_IN = [(("roop", "facefusion", "face-swap", "faceswap", "face_swap", "deep-live-cam", "rope", "inswapper", "reactor",
              "swapper"),
             "For face swapping, use the app's own 🔁 Face swap (Image to image → 🔁 Face swap)."),
            (("real-esrgan", "realesrgan", "upscal", "gfpgan", "codeformer"),
             "For upscaling and fixing faces, use Tools → Enhance & upscale and Restore faces."),
            (("rembg", "background-remov", "birefnet"), "To cut out a background, use Tools → Cut out."),
            (("lama", "inpaint"), "To remove things from a picture, use Tools → Remove.")]


def standalone_note(owner, repo, names):
    """A repository that's a program of its own (its own setup and window, not made for this app): say so plainly,
    and where the app does the same thing, say where."""
    low = {n.lower() for n in names}
    if not (low & {"requirements.txt", "setup.py", "pyproject.toml", "run.py", "app.py", "main.py", "launch.py",
                   "webui.py", "package.json", "cargo.toml"}):
        return None
    msg = (f"{owner}/{repo} is a program of its own (it runs by itself, with its own setup), not an add-on for "
           "Protoart Studio, so there's nothing here the app can install.")
    name = repo.lower()
    parts = [t for t in re.split(r"[-_.\s]+", name) if t]
    for words, where in BUILT_IN:  # (whole words or their starts: "rope" isn't "europe", "lama" isn't "llama")
        if any(("-" in w and w in name) or any(t.startswith(w) for t in parts) for w in words):
            return msg + " " + where
    return msg + " If its author makes a Protoart add-on version (docs/ADDONS.md), its link will install here."


def github_repo(url):
    parts = [p for p in urlparse(url).path.split("/") if p]
    return parts[0], parts[1].removesuffix(".git")


def forge_of(url):
    """github.com | codeberg.org"""
    return urlparse(url.strip()).netloc.lower().removeprefix("www.")


def repo_api(host, owner, repo):
    return FORGES[host].format(o=owner, r=repo)


def comfy_pack_note(owner, repo, files):
    """files: the repo's top-level names. A ComfyUI custom-node pack can't run here: say so plainly."""
    names = {f.lower() for f in files}
    if "__init__.py" in names or ("pyproject.toml" in names and "comfy" in repo.lower()) or "nodes.py" in names:
        return (f"{owner}/{repo} is a ComfyUI custom-node pack: it adds nodes to ComfyUI and needs ComfyUI itself to run, "
                "so it can't be installed here. If a workflow you want uses it, paste the workflow's link instead: the "
                "app takes what it can (model, prompt, LoRAs, settings) and tells you which parts need these nodes.")
    return None


class RateLimited(ConnectionError):
    """GitHub's API answers only about 60 checks an hour from one computer without signing in."""


def curl_json(url):
    import subprocess
    import net
    r = subprocess.run([net.CURL, "-sS", "-L", "--proto", "=https", "--max-time", "60", "-A", "ProtoartStudio",
                        "-H", "Accept: application/vnd.github+json", "-w", "\n%{http_code}", url],
                       capture_output=True, text=True)
    body, _, code = (r.stdout or "").rpartition("\n")
    if r.returncode != 0:
        raise ConnectionError(f"Couldn't reach {urlparse(url).netloc} ({(r.stderr or '').strip()[:120]}).")
    if code in ("403", "429") and ("rate limit" in body.lower() or urlparse(url).netloc == "api.github.com"):
        raise RateLimited("GitHub's limit of checks per hour was reached")
    if code == "404":
        raise LookupError("not found")
    if not code.startswith("2"):
        raise ConnectionError(f"{urlparse(url).netloc} answered with error {code}.")
    return json.loads(body)


def curl_text(url, limit=2_000_000):
    """A small public file's text (raw.githubusercontent.com, github.com pages): -> text, or None if it isn't there."""
    import subprocess
    import net
    r = subprocess.run([net.CURL, "-sS", "-L", "--proto", "=https", "--max-time", "60", "-A", "ProtoartStudio",
                        "--max-filesize", str(limit), "-w", "\n%{http_code}", url], capture_output=True, text=True)
    body, _, code = (r.stdout or "").rpartition("\n")
    if r.returncode != 0:
        raise ConnectionError(f"Couldn't reach {urlparse(url).netloc} ({(r.stderr or '').strip()[:120]}).")
    return body if code.startswith("2") else None


def _github_without_api(owner, repo, get_text):
    """When GitHub's API limit is reached: look for the files that matter on raw.githubusercontent.com (no limit)."""
    raw = f"https://raw.githubusercontent.com/{owner}/{repo}/HEAD/"
    if get_text(raw + "protoart-addon.json") is not None:
        return {"kind": "addon", "host": "github.com", "owner": owner, "repo": repo}
    names = [n for n in ("__init__.py", "nodes.py", "pyproject.toml") if get_text(raw + n) is not None]
    note = comfy_pack_note(owner, repo, names)
    if note:
        return {"kind": "comfy_pack", "note": note}
    return {"kind": "unknown", "note": f"GitHub's limit of checks per hour was reached, so {owner}/{repo} couldn't be "
                                       "listed. Paste the link of the workflow file itself (it opens straight away), "
                                       "or try again in an hour."}


def check(url, tmp_dir, have, read_settings, get_json=curl_json, get_file=fetch, get_text=curl_text, as_file=False):
    """What a link is and what installing it means. have(directory, file name) -> True if it's on this Mac;
    read_settings(path) -> Create's settings from a workflow file (settings_import.read). Nothing is installed here."""
    kind = "file" if as_file else kind_of(url)  # as_file: a Civitai workflow's download link (its page sent it here)
    if kind in ("civitai", "huggingface"):
        return {"kind": kind}
    if kind == "github_repo":
        owner, repo = github_repo(url)
        host = forge_of(url)
        api = repo_api(host, owner, repo)
        try:
            items = get_json(f"{api}/contents")
        except RateLimited:
            if host != "github.com":
                raise
            return _github_without_api(owner, repo, get_text)
        except LookupError:
            return {"kind": "unknown", "note": f"{owner}/{repo} wasn't found on {host} (or it's private)."}
        names = [i.get("name", "") for i in items if isinstance(i, dict)]
        if "protoart-addon.json" in names:
            return {"kind": "addon", "host": host, "owner": owner, "repo": repo}
        found = [i.get("html_url") for i in items if isinstance(i, dict) and str(i.get("name", "")).lower().endswith(".json")
                 and i.get("type") == "file" and "package" not in str(i.get("name")).lower()]
        for folder in ("workflows", "workflow", "example_workflows", "examples"):
            if any(n.lower() == folder for n in names):
                sub = get_json(f"{api}/contents/{folder}")
                found += [i.get("html_url") for i in sub if isinstance(i, dict) and i.get("type") == "file"
                          and str(i.get("name", "")).lower().endswith((".json", ".png"))]
        note = comfy_pack_note(owner, repo, names)
        if found:
            return {"kind": "workflow_list", "owner": owner, "repo": repo, "workflows": found[:40],
                    **({"note": note} if note else {})}
        if note:
            return {"kind": "comfy_pack", "note": note}
        return {"kind": "unknown", "note": standalone_note(owner, repo, names) or
                f"Nothing to install was found in {owner}/{repo}: no Protoart add-on (protoart-addon.json) and no workflows."}
    if kind != "file":
        return {"kind": "unknown", "note": "That link isn't one the app can use: paste a link to a ComfyUI workflow "
                                           "(.json or a picture), a Civitai or Hugging Face model page, or a GitHub or Codeberg repository."}
    got = get_file(url, tmp_dir)
    graphs = []
    for c in workflow_files(got):  # one file, or each workflow in a .zip: the biggest is the one opened
        try:
            g = graph_from_file(c)
        except Exception:  # noqa: BLE001
            g = None
        graphs.append((c, g))
    if not graphs:
        return {"kind": "unknown", "note": "That download has no workflow in it (no .json or picture)."}
    graphs.sort(key=lambda cg: -_size(cg[1]))
    path, graph = graphs[0]
    also = [os.path.basename(c) for c, g in graphs[1:] if g]
    try:
        settings = read_settings(path)
    except Exception:  # noqa: BLE001
        settings = {}
    if not graph and not settings:
        return {"kind": "unknown", "note": "No ComfyUI workflow or picture settings were found in that file."}
    info = analyse(graph) if graph else {"own": [], "files": [], "custom": [], "family": None}
    for f in info["files"]:
        f["have"] = bool(have(f["directory"], f["name"]))
        if not f["have"]:
            f["store"], f["why"] = install_target(f)
    return {"kind": "workflow", "name": os.path.basename(path), "settings": settings, **info,
            "recipe": recipe_for(info["files"]), "path": path, "also": also,
            "others": [c for c, g in graphs[1:] if g]}

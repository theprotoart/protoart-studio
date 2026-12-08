"""🌊 Depth map and ✏️ Edge map (Canny) as Chain tool steps, and FLUX.2 Klein control workflows from ComfyUI:
LoadImage → DepthAnything_V2 / Canny → VAEEncode → ReferenceLatent → the sampler becomes 🖼 Picture → 🧰 Tool (depth /
canny, with the workflow's thresholds) → ✏️ Edit with words (Klein, the prompt), extra reference pictures on its
picture inputs. Canny is the picture's own size, ComfyUI's 0–1 thresholds scaled to 0–255."""
from pathlib import Path

import numpy as np
from PIL import Image

import comfy_chain
import controlnet


def _wf(pre_type, pre_inputs, second_ref=False):
    w = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux-2-klein-9b.safetensors"}},
        "2": {"class_type": "LoadImage", "inputs": {"image": "room.png"}},
        "3": {"class_type": pre_type, "inputs": {"image": ["2", 0], **pre_inputs}},
        "4": {"class_type": "VAEEncode", "inputs": {"pixels": ["3", 0], "vae": ["9", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "a cosy cabin interior at dusk", "clip": ["10", 0]}},
        "6": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["5", 0], "latent": ["4", 0]}},
        "7": {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": ["6", 0], "negative": ["5", 0], "cfg": 1}},
        "8": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["11", 0], "guider": ["7", 0], "sampler": ["12", 0],
                                                                "sigmas": ["13", 0], "latent_image": ["14", 0]}},
        "11": {"class_type": "RandomNoise", "inputs": {"noise_seed": 5}},
        "12": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "13": {"class_type": "Flux2Scheduler", "inputs": {"steps": 4, "width": 1024, "height": 1024}},
        "14": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
        "15": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["9", 0]}},
        "16": {"class_type": "SaveImage", "inputs": {"images": ["15", 0]}},
    }
    if second_ref:
        w["20"] = {"class_type": "LoadImage", "inputs": {"image": "person.png"}}
        w["21"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["20", 0], "vae": ["9", 0]}}
        w["22"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["6", 0], "latent": ["21", 0]}}
        w["7"]["inputs"]["positive"] = ["22", 0]
    return w


def test_depth_workflow_becomes_picture_tool_edit():
    r = comfy_chain.to_chain(_wf("DepthAnything_V2", {"ckpt_name": "depth_anything_v2_vitl.pth"}, second_ref=True))
    kinds = [(s["type"], s.get("tool")) for s in r["steps"]]
    assert ("tool", "depth") in kinds and kinds[-1] == ("edit", None)
    edit = r["steps"][-1]
    tool = next(s for s in r["steps"] if s.get("tool") == "depth")
    assert edit["from"] == tool["id"] and edit["prompt"] == "a cosy cabin interior at dusk"
    pics = [s for s in r["steps"] if s["type"] == "pic"]
    assert len(edit["refs"]) == 1 and edit["refs"][0] in [p["id"] for p in pics]
    assert "DepthAnything_V2" not in r["skipped"] and "ReferenceLatent" not in r["skipped"]


def test_canny_workflow_keeps_thresholds():
    r = comfy_chain.to_chain(_wf("Canny", {"low_threshold": 0.4, "high_threshold": 0.8}))
    tool = next(s for s in r["steps"] if s.get("tool") == "canny")
    assert (tool["low"], tool["high"]) == (0.4, 0.8)
    assert r["steps"][-1]["type"] == "edit" and "refs" not in r["steps"][-1]


def test_canny_image():
    im = Image.new("RGB", (120, 80), "black")
    im.paste((255, 255, 255), (30, 20, 90, 60))
    out = controlnet.canny_image(im, 0.4, 0.8)  # ComfyUI's 0-1 thresholds
    a = np.asarray(out)
    assert out.size == (120, 80) and a.max() == 255 and a[40, 60].max() == 0 and a[20:61, 30].max() == 255


def test_chain_has_the_tools():
    js = (Path(__file__).resolve().parents[2] / "app/renderer/flow.js").read_text()
    assert 'id: "depth"' in js and 'id: "canny"' in js and 'action: "canny"' in js and 'port: ["p2", "p3", "p4"][i]' in js


def test_seedvr2_and_preview_nodes():
    w = _wf("Canny", {"low_threshold": 0.4, "high_threshold": 0.8})
    w["16"] = {"class_type": "PreviewImage", "inputs": {"images": ["15", 0]}}  # only previewed, never saved
    w["30"] = {"class_type": "SeedVR2LoadDiTModel", "inputs": {"model": "seedvr2_ema_3b_fp16.safetensors"}}
    w["31"] = {"class_type": "SeedVR2VideoUpscaler", "inputs": {"image": ["15", 0], "dit": ["30", 0], "seed": 42,
                                                                "resolution": 2048, "max_resolution": 3000}}
    w["32"] = {"class_type": "PreviewImage", "inputs": {"images": ["31", 0]}}
    r = comfy_chain.to_chain(w)
    up = next(s for s in r["steps"] if s.get("tool") == "seedvr2")
    assert up["short_side"] == 2048 and up["max_side"] == 3000
    edit = next(s for s in r["steps"] if s["type"] == "edit")
    assert up["from"] == edit["id"]
    assert "PreviewImage" not in r["skipped"] and "SeedVR2VideoUpscaler" not in r["skipped"]
    # the saved-workflow form: widget values in order (seed, control, resolution, max_resolution, batch size…)
    assert comfy_chain._seedvr2_target({"w0": 42, "w1": "fixed", "w2": 1080, "w3": 0, "w4": 5}) == {"short_side": 1080}


def test_workflow_card_says_the_app_does_these():
    import link_import
    w = {"nodes": [
        {"id": 1, "type": "SeedVR2LoadDiTModel", "widgets_values": ["seedvr2_ema_3b_fp16.safetensors"],
         "properties": {"cnr_id": "seedvr2_videoupscaler"}},
        {"id": 2, "type": "SeedVR2VideoUpscaler", "widgets_values": [42, "fixed", 2048, 0, 5],
         "properties": {"cnr_id": "seedvr2_videoupscaler"}},
        {"id": 3, "type": "DepthAnything_V2", "widgets_values": ["depth_anything_v2_vitl.pth", 1024],
         "properties": {"cnr_id": "comfyui_controlnet_aux"}},
        {"id": 4, "type": "PreviewImage", "widgets_values": [], "properties": {"cnr_id": "comfy-core"}}], "links": []}
    info = link_import.analyse(w)
    assert info["custom"] == [] and "🌱 SeedVR2 upscale" in info["own"] and "🌊 Depth map" in info["own"]
    assert not any("seedvr2" in f["name"] for f in info["files"])


def test_reactor_face_swap_becomes_the_apps_face_swap():
    """ReActor's ReActorFaceSwap (input_image, source_image) -> 🔁 Face swap with its Face cabled; ReActorRestoreFace ->
    the faces tool; its nodes and files are 'done the app's own way' in the link check."""
    import comfy_chain
    import link_import
    api = {
        "1": {"class_type": "LoadImage", "inputs": {"image": "target.png"}},
        "2": {"class_type": "LoadImage", "inputs": {"image": "face.png"}},
        "3": {"class_type": "ReActorFaceSwap", "inputs": {"enabled": True, "input_image": ["1", 0], "source_image": ["2", 0],
                                                          "swap_model": "inswapper_128.onnx", "facedetection": "retinaface_resnet50"}},
        "4": {"class_type": "ReActorRestoreFace", "inputs": {"image": ["3", 0], "model": "codeformer-v0.1.0.pth"}},
        "5": {"class_type": "SaveImage", "inputs": {"images": ["4", 0]}},
    }
    r = comfy_chain.to_chain(api)
    types = [s["type"] for s in r["steps"]]
    assert types.count("pic") == 2 and "faceswap" in types
    sw = next(s for s in r["steps"] if s["type"] == "faceswap")
    pics = {s["id"]: s["picture"] for s in r["steps"] if s["type"] == "pic"}
    assert pics[sw["from"]] == "target.png" and pics[sw["face"]] == "face.png"
    fx = next(s for s in r["steps"] if s["type"] == "tool")
    assert fx["tool"] == "faces" and fx["from"] == sw["id"]
    assert "ReActorFaceSwap" in link_import.OWN_NODES and any(k == "inswapper" for k, _ in link_import.OWN_FILES)


def test_zenid_becomes_a_face_swap_after_the_picture():
    import comfy_chain
    import link_import
    api = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "juggernautXL.safetensors"}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "a portrait", "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["1", 1]}},
        "4": {"class_type": "LoadImage", "inputs": {"image": "face.png"}},
        "5": {"class_type": "LoadImage", "inputs": {"image": "target.png"}},
        "6": {"class_type": "ApplyZenID", "inputs": {"image": ["4", 0], "image_kps": ["5", 0], "model": ["1", 0],
                                                     "positive": ["2", 0], "negative": ["3", 0]}},
        "7": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["6", 0], "positive": ["6", 1], "negative": ["6", 2],
                                                   "latent_image": ["7", 0], "seed": 1, "steps": 20, "cfg": 5,
                                                   "sampler_name": "euler", "scheduler": "normal", "denoise": 1}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["1", 2]}},
        "10": {"class_type": "SaveImage", "inputs": {"images": ["9", 0]}},
    }
    r = comfy_chain.to_chain(api)
    sw = next(s for s in r["steps"] if s["type"] == "faceswap")
    pics = {s["id"]: s["picture"] for s in r["steps"] if s["type"] == "pic"}
    made = next(s for s in r["steps"] if s["type"] == "make")
    assert sw["from"] == made["id"] and pics[sw["face"]] == "face.png"
    assert "ApplyZenID" in link_import.OWN_NODES

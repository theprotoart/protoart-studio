"""🔗 A ComfyUI workflow opened in the Chain tab: samplers become Make / Redraw steps, loaded pictures become Picture
steps, upscale / face / background nodes become Tool steps, each with its own model, LoRAs, prompt and settings, in
both of ComfyUI's formats (API and saved workflow). Nodes the app can't do are listed, not silently dropped."""
import json

import comfy_chain

# API format: SDXL with a LoRA → hires fix (latent upscale + second sampler) → model upscale → face detailer → save
API = {
    "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sdxl/juggernautXL_v9.safetensors"}},
    "10": {"class_type": "LoraLoader", "inputs": {"lora_name": "styles/inkwash.safetensors", "strength_model": 0.8,
                                                  "strength_clip": 0.8, "model": ["4", 0], "clip": ["4", 1]}},
    "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "a samurai in the rain", "clip": ["10", 1]}},
    "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry", "clip": ["10", 1]}},
    "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 832, "height": 1216, "batch_size": 1}},
    "3": {"class_type": "KSampler", "inputs": {"seed": 42, "steps": 30, "cfg": 6.5, "sampler_name": "dpmpp_2m",
                                               "scheduler": "karras", "denoise": 1.0, "model": ["10", 0],
                                               "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0]}},
    "11": {"class_type": "LatentUpscaleBy", "inputs": {"upscale_method": "nearest-exact", "scale_by": 1.5, "samples": ["3", 0]}},
    "12": {"class_type": "KSampler", "inputs": {"seed": 42, "steps": 20, "cfg": 6.5, "sampler_name": "dpmpp_2m",
                                                "scheduler": "karras", "denoise": 0.45, "model": ["10", 0],
                                                "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["11", 0]}},
    "8": {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["4", 2]}},
    "20": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": "4x-UltraSharp.pth"}},
    "21": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["20", 0], "image": ["8", 0]}},
    "22": {"class_type": "FaceDetailer", "inputs": {"image": ["21", 0], "model": ["10", 0]}},
    "23": {"class_type": "SomeCustomColorGrade", "inputs": {"image": ["22", 0]}},
    "9": {"class_type": "SaveImage", "inputs": {"images": ["23", 0]}},
}


def test_api_format_hires_fix_and_tools():
    r = comfy_chain.to_chain(API)
    steps = {s["id"]: s for s in r["steps"]}
    kinds = [s["type"] for s in r["steps"]]
    assert kinds == ["make", "hires", "tool", "tool"], kinds  # the latent upscale + second sampler = a Hi-res fix step
    make, redraw, up, face = r["steps"]
    assert redraw["scale"] == 1.5
    assert make["model_name"] == "juggernautXL_v9.safetensors" and make["loras"] == [{"name": "inkwash", "weight": 0.8}]
    assert make["prompt"] == "a samurai in the rain" and make["negative_prompt"] == "blurry"
    assert (make["width"], make["height"], make["steps"], make["cfg"], make["seed"]) == (832, 1216, 30, 6.5, 42)
    assert redraw["from"] == make["id"] and redraw["strength"] == 0.45 and redraw["steps"] == 20
    assert up["tool"] == "enhance" and up["from"] == redraw["id"]
    assert face["tool"] == "faces" and face["from"] == up["id"]
    assert r["skipped"] == ["SomeCustomColorGrade"]
    assert all(s["from"] in steps or s["from"] is None for s in r["steps"])


def test_saved_workflow_img2img_and_cutout(tmp_path):
    """The UI format (nodes + links, widgets by position): a loaded picture redrawn with FLUX (a UNET loader),
    then the background taken away."""
    wf = {"nodes": [
        {"id": 1, "type": "LoadImage", "inputs": [], "widgets_values": ["portrait.png", "image"]},
        {"id": 2, "type": "UNETLoader", "inputs": [], "widgets_values": ["flux1-dev-fp8.safetensors", "default"]},
        {"id": 3, "type": "VAEEncode", "inputs": [{"name": "pixels", "link": 11}, {"name": "vae", "link": None}]},
        {"id": 4, "type": "CLIPTextEncode", "inputs": [{"name": "clip", "link": None}], "widgets_values": ["oil painting of her"]},
        {"id": 5, "type": "KSampler", "inputs": [{"name": "model", "link": 12}, {"name": "positive", "link": 13},
                                                 {"name": "negative", "link": None}, {"name": "latent_image", "link": 14}],
         "widgets_values": [7, "fixed", 25, 3.5, "euler", "simple", 0.6]},
        {"id": 6, "type": "VAEDecode", "inputs": [{"name": "samples", "link": 15}, {"name": "vae", "link": None}]},
        {"id": 9, "type": "Reroute", "inputs": [{"name": "", "link": 16}]},
        {"id": 7, "type": "Image Remove Background (rembg)", "inputs": [{"name": "image", "link": 17}]},
        {"id": 8, "type": "SaveImage", "inputs": [{"name": "images", "link": 18}], "widgets_values": ["out"]},
    ], "links": [[11, 1, 0, 3, 0, "IMAGE"], [12, 2, 0, 5, 0, "MODEL"], [13, 4, 0, 5, 1, "CONDITIONING"],
                 [14, 3, 0, 5, 3, "LATENT"], [15, 5, 0, 6, 0, "LATENT"], [16, 6, 0, 9, 0, "IMAGE"],
                 [17, 9, 0, 7, 0, "IMAGE"], [18, 7, 0, 8, 0, "IMAGE"]]}
    r = comfy_chain.to_chain(wf)
    assert [s["type"] for s in r["steps"]] == ["pic", "redraw", "tool"], r
    pic, red, cut = r["steps"]
    assert pic["picture"] == "portrait.png"
    assert red["from"] == pic["id"] and red["model_name"] == "flux1-dev-fp8.safetensors" and red["strength"] == 0.6
    assert red["prompt"] == "oil painting of her" and (red["steps"], red["cfg"], red["seed"]) == (25, 3.5, 7)
    assert cut["tool"] == "cutout" and cut["from"] == red["id"] and r["skipped"] == []
    # the same workflow inside a picture (as ComfyUI saves it)
    from PIL import Image, PngImagePlugin
    meta = PngImagePlugin.PngInfo()
    meta.add_text("workflow", json.dumps(wf))
    Image.new("RGB", (8, 8)).save(tmp_path / "w.png", pnginfo=meta)
    assert [s["type"] for s in comfy_chain.read(path=tmp_path / "w.png")["steps"]] == ["pic", "redraw", "tool"]


def test_flux_custom_sampler_parts():
    """SamplerCustomAdvanced: model and prompt through a guider, steps from BasicScheduler, seed from RandomNoise."""
    g = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux2-klein-4b.safetensors"}},
         "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "a red fox"}},
         "3": {"class_type": "FluxGuidance", "inputs": {"guidance": 3.5, "conditioning": ["2", 0]}},
         "4": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["3", 0]}},
         "5": {"class_type": "RandomNoise", "inputs": {"noise_seed": 99}},
         "6": {"class_type": "BasicScheduler", "inputs": {"scheduler": "simple", "steps": 4, "denoise": 1.0, "model": ["1", 0]}},
         "7": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
         "8": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": 1024, "height": 1024}},
         "9": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["5", 0], "guider": ["4", 0], "sampler": ["7", 0],
                                                                 "sigmas": ["6", 0], "latent_image": ["8", 0]}},
         "10": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0]}},
         "11": {"class_type": "SaveImage", "inputs": {"images": ["10", 0]}}}
    r = comfy_chain.to_chain(g)
    (s,) = r["steps"]
    assert s["type"] == "make" and s["model_name"] == "flux2-klein-4b.safetensors" and s["prompt"] == "a red fox"
    assert (s["steps"], s["seed"], s["sampler"], s["width"]) == (4, 99, "euler", 1024)


def test_not_a_workflow():
    assert comfy_chain.to_chain({"hello": 1}) is None
    assert comfy_chain.to_chain({"1": {"class_type": "LoadImage", "inputs": {"image": "a.png"}}}) is None  # no sampler
    try:
        comfy_chain.read(text="{}")
        raise AssertionError("an empty file was taken as a workflow")
    except ValueError:
        pass

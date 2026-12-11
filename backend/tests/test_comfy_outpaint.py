"""ComfyUI outpainting workflows (Pad Image for Outpainting → an inpainting sampler) open in Chain as a ↔ Expand step,
and IP-Adapter's picture becomes a step's 🖼 reference; an inpainting ControlNet isn't taken for a guide."""
import comfy_chain
from tests.test_comfy_workflows2 import node, wf


def outpaint(ipa=True, cn=False):
    nodes = [node(1, "CheckpointLoaderSimple", widgets=["sd15_inpaint.safetensors"]),
             node(2, "LoadImage", widgets=["photo.png", "image"]),
             node(3, "ImagePadForOutpaint", [("image", 2)], [128, 0, 256, 64, 40]),
             node(4, "CLIPTextEncode", [("clip", 1)], ["a wide sunny beach"]),
             node(5, "CLIPTextEncode", [("clip", 1)], ["blurry"]),
             node(6, "VAEEncodeForInpaint", [("pixels", 3), ("vae", 1), ("mask", 3)], [6]),
             node(9, "KSampler", [("model", 8 if ipa else 1), ("positive", 13 if cn else 4), ("negative", 5),
                                  ("latent_image", 6)], [1, "fixed", 25, 7, "euler", "normal", 1]),
             node(10, "VAEDecode", [("samples", 9), ("vae", 1)]),
             node(11, "SaveImage", [("images", 10)], ["out"])]
    if ipa:
        nodes += [node(7, "LoadImage", widgets=["style.png", "image"]),
                  node(8, "IPAdapterAdvanced", [("model", 1), ("image", 7)], [0.8, "linear", "concat", 0, 1, "V only"])]
    if cn:
        nodes += [node(12, "ControlNetLoader", widgets=["control_v11p_sd15_inpaint.pth"]),
                  node(13, "ControlNetApply", [("conditioning", 4), ("control_net", 12), ("image", 3)], [1.0])]
    return wf(nodes)


def test_outpaint_becomes_expand():
    r = comfy_chain.to_chain(outpaint(cn=True))
    kinds = [s["type"] for s in r["steps"]]
    assert kinds == ["pic", "expand"], r["steps"]
    e = r["steps"][1]
    assert e["pads"] == {"left": 128, "top": 0, "right": 256, "bottom": 64}
    assert e["prompt"] == "a wide sunny beach" and e["from"] == r["steps"][0]["id"]
    assert any("Expand" in n for n in r["notes"]) and not any("inpainting became" in n for n in r["notes"])
    assert "style.png" not in str(r["steps"])  # (the IP-Adapter of a sampler that joined the Expand: no loose picture)


def test_ipadapter_becomes_reference():
    d = outpaint()
    for n in d["nodes"]:  # a plain picture-to-picture redraw instead of outpainting
        if n["id"] == 6:
            n["type"] = "VAEEncode"
        if n["id"] == 9:
            n["widgets_values"][-1] = 0.6
    d["nodes"] = [n for n in d["nodes"] if n["id"] != 3]
    for n in d["nodes"]:
        for i in n["inputs"]:
            if i.get("link") and any(l[0] == i["link"] and l[1] == 3 for l in d["links"]):
                i["link"] = next(l[0] for l in d["links"] if l[1] == 2)
    r = comfy_chain.to_chain(d)
    red = next(s for s in r["steps"] if s["type"] == "redraw")
    ref = next(s for s in r["steps"] if s["id"] == red["ref"])
    assert ref["picture"] == "style.png" and red["ref_scale"] == 0.8 and red["strength"] == 0.6
    assert "guide" not in red


def test_inpaint_controlnet_is_not_a_guide():
    r = comfy_chain.to_chain(outpaint(ipa=False, cn=True))
    assert not any(s.get("guide") for s in r["steps"])

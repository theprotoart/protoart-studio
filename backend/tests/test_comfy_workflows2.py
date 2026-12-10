"""ComfyUI workflows of the newer kinds read as Chain steps: subgraphs, MiniMax-H3 image editing (and its video
workflows), Qwen Image Edit Plus with a pose map, FLUX Fill inpainting, segmenting by words, and split-step samplers."""
import comfy_chain


def node(i, t, inputs=(), widgets=None, mode=0, title=""):
    """inputs: (name, the node it comes from); wf() turns those into links"""
    return {"id": i, "type": t, "mode": mode, "title": title,
            "inputs": [{"name": n, "src": src} for n, src in inputs], "widgets_values": widgets or []}


def wf(nodes, **extra):
    links, k = [], 1000
    for n in nodes:
        for slot, i in enumerate(n["inputs"]):
            src = i.pop("src")
            if src is None:
                i["link"] = None
                continue
            k += 1
            links.append([k, src, 0, n["id"], slot, "X"])
            i["link"] = k
    return {"nodes": nodes, "links": links, **extra}


def test_subgraph_is_opened_up():
    sub = {"id": "SG", "name": "Image Edit", "inputs": [{"name": "text"}, {"name": "image"}], "outputs": [{"name": "IMAGE"}],
           "nodes": [node(1, "UNETLoader", widgets=["klein-9b.safetensors", "default"]),
                     node(2, "CLIPTextEncode", [("text", 101)], ["make it blue"]),
                     node(3, "VAEEncode", [("pixels", 102)]),
                     node(4, "ReferenceLatent", [("conditioning", 103), ("latent", 104)]),
                     node(5, "CFGGuider", [("model", 105), ("positive", 106)], [1]),
                     node(6, "EmptyFlux2LatentImage", widgets=[1024, 1024, 1]),
                     node(7, "SamplerCustomAdvanced", [("guider", 107), ("latent_image", 108)]),
                     node(8, "VAEDecode", [("samples", 109)])],
           "links": [{"id": 101, "origin_id": -10, "origin_slot": 0, "target_id": 2, "target_slot": 0},
                     {"id": 102, "origin_id": -10, "origin_slot": 1, "target_id": 3, "target_slot": 0},
                     {"id": 103, "origin_id": 2, "origin_slot": 0, "target_id": 4, "target_slot": 0},
                     {"id": 104, "origin_id": 3, "origin_slot": 0, "target_id": 4, "target_slot": 1},
                     {"id": 105, "origin_id": 1, "origin_slot": 0, "target_id": 5, "target_slot": 0},
                     {"id": 106, "origin_id": 4, "origin_slot": 0, "target_id": 5, "target_slot": 1},
                     {"id": 107, "origin_id": 5, "origin_slot": 0, "target_id": 7, "target_slot": 1},
                     {"id": 108, "origin_id": 6, "origin_slot": 0, "target_id": 7, "target_slot": 4},
                     {"id": 109, "origin_id": 7, "origin_slot": 0, "target_id": 8, "target_slot": 0},
                     {"id": 110, "origin_id": 8, "origin_slot": 0, "target_id": -20, "target_slot": 0}]}
    for n in sub["nodes"]:  # (inside the subgraph the inputs name their link ids)
        for i in n["inputs"]:
            i["link"] = i.pop("src")
    g = wf([node(10, "LoadImage", widgets=["car.png", "image"]),
            node(11, "SG", [("text", None), ("image", 10)]),
            node(12, "SaveImage", [("images", 11)])], definitions={"subgraphs": [sub]})
    r = comfy_chain.to_chain(g)
    assert r, r
    kinds = [s["type"] for s in r["steps"]]
    assert kinds == ["pic", "edit"], kinds
    assert r["steps"][1]["prompt"] == "make it blue"
    assert r["steps"][1]["model_name"] == "klein-9b.safetensors"


def test_h3_conditioning_pictures_and_assembled_prompt():
    g = wf([node(1, "LoadImage", widgets=["me.png", "image"]),
                    node(2, "UNETLoader", widgets=["minimax_h3_image.safetensors", "default"]),
                    node(3, "Text", widgets=["Make <Picture 1> a {look}."]),
                    node(4, "StringReplace", [("string", 3)], ["", "{look}", "clay figure"]),
                    node(5, "MiniMaxH3ImageConditioning", [("images.image_1", 1), ("prompt", 4)], ["", 0, 0]),
                    node(6, "BasicGuider", [("model", 2), ("conditioning", 5)]),
                    node(7, "RandomNoise", widgets=[5, "fixed"]),
                    node(8, "SamplerCustomAdvanced", [("noise", 7), ("guider", 6), ("latent_image", 5)]),
                    # a second part of the same picture (no new noise): not a step of its own
                    node(9, "DisableNoise"),
                    node(10, "SamplerCustomAdvanced", [("noise", 9), ("guider", 6), ("latent_image", 8)]),
                    node(11, "VAEDecode", [("samples", 10)]),
                    node(12, "SaveImage", [("images", 11)])])
    r = comfy_chain.to_chain(g)
    assert [s["type"] for s in r["steps"]] == ["pic", "edit"], r["steps"]
    assert r["steps"][1]["prompt"] == "Make <Picture 1> a clay figure."


def test_qwen_edit_plus_pose_outfit():
    g = wf([node(1, "LoadImage", widgets=["person.png", "image"]),
                    node(2, "LoadImage", widgets=["pose.png", "image"]),
                    node(3, "LoadImage", widgets=["outfit.png", "image"]),
                    node(4, "OpenposePreprocessor", [("image", 2)]),
                    node(5, "UNETLoader", widgets=["qwen_image_edit_2509.safetensors", "default"]),
                    node(6, "TextEncodeQwenImageEditPlus", [("image1", 1), ("image2", 3), ("image3", 4)], ["wearing it, in that pose"]),
                    node(7, "VAEEncode", [("pixels", 1)]),
                    node(8, "KSampler", [("model", 5), ("positive", 6), ("negative", 6), ("latent_image", 7)],
                         [1, "fixed", 8, 1, "euler", "simple", 1]),
                    node(9, "VAEDecode", [("samples", 8)]),
                    node(10, "SaveImage", [("images", 9)])])
    r = comfy_chain.to_chain(g)
    st = {s["id"]: s for s in r["steps"]}
    edit = next(s for s in r["steps"] if s["type"] == "edit")
    assert st[edit["from"]].get("picture") == "person.png"
    assert len(edit["refs"]) == 2
    assert any(s["type"] == "tool" and s["tool"] == "pose" for s in r["steps"])
    assert edit["prompt"] == "wearing it, in that pose"


def test_inpaint_becomes_edit_of_an_area_and_sam_words_a_select():
    base = [node(1, "LoadImage", widgets=["room.png", "image"]),
            node(2, "UNETLoader", widgets=["flux1-fill-dev.safetensors", "default"]),
            node(3, "CLIPTextEncode", widgets=["a red sofa"]),
            node(4, "InpaintModelConditioning", [("positive", 3), ("negative", 3), ("pixels", 1)]),
            node(5, "KSampler", [("model", 2), ("positive", 4), ("negative", 4), ("latent_image", 4)],
                 [1, "fixed", 20, 1, "euler", "normal", 1]),
            node(6, "VAEDecode", [("samples", 5)]), node(7, "SaveImage", [("images", 6)])]
    import copy
    r = comfy_chain.to_chain(wf(copy.deepcopy(base)))
    e = next(s for s in r["steps"] if s["type"] == "edit")
    assert e.get("area") and e["prompt"] == "a red sofa"
    seg = node(8, "easy sam3ImageSegmentation", [("images", 1)], ["the sofa", 0.4])
    r = comfy_chain.to_chain(wf(copy.deepcopy(base) + [seg]))
    kinds = [s["type"] for s in r["steps"]]
    assert kinds == ["pic", "select", "edit"], kinds
    sel = r["steps"][1]
    assert sel["words"] == "the sofa" and r["steps"][2]["from"] == sel["id"]


def test_h3_video_workflow_goes_to_video():
    g = wf([node(1, "LoadImage", widgets=["start.png", "image"]),
                    node(2, "MiniMaxH3ImageToVideo", [("first_frame", 1)], ["A slow push in."]),
                    node(3, "LoraLoaderModelOnly", widgets=["minimax_h3_fl2v_turbo_8step.safetensors", 1]),
                    node(4, "PrimitiveFloat", widgets=[6], title="Duration (seconds)")])
    v = comfy_chain.video_of(g)
    assert v["kind"] == "h3" and v["prompt"] == "A slow push in." and v["first"] == "start.png"
    assert v["seconds"] == 6 and v["loras"][0]["name"].startswith("minimax_h3_fl2v_turbo")
    other = wf([node(1, "WanImageToVideo")])
    assert comfy_chain.video_of(other)["kind"] == "other"


def test_power_lora_loader():
    n = {"type": "Power Lora Loader (rgthree)", "in": {"w2": {"on": True, "lora": "x/style.safetensors", "strength": 0.7},
                                                       "w3": {"on": False, "lora": "off.safetensors", "strength": 1}}}
    assert comfy_chain._power_loras(n) == [{"name": "style", "weight": 0.7}]

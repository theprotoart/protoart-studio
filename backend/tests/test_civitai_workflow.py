"""📥 Civitai "Workflows" pages: the workflow file is picked (a .json, else a .zip of them), read like any workflow link
(never run), a .zip is unpacked safely (only .json and pictures, flat, nothing outside its folder), the biggest
workflow is the one opened and the others are listed, and a FLUX.2 Klein workflow (SamplerCustomAdvanced, CFGGuider,
Flux2Scheduler, EmptyFlux2LatentImage) becomes a Chain step with its steps, size, seed and prompt."""
import json
import tempfile
import zipfile
from pathlib import Path

import civitai
import comfy_chain
import link_import

KLEIN = {
    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux-2-klein-9b.safetensors", "weight_dtype": "default"}},
    "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "a red fox in snow", "clip": ["9", 0]}},
    "3": {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": ["2", 0], "negative": ["2", 0], "cfg": 1.0}},
    "4": {"class_type": "RandomNoise", "inputs": {"noise_seed": 1234}},
    "5": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
    "6": {"class_type": "Flux2Scheduler", "inputs": {"steps": 4, "width": 1024, "height": 768}},
    "7": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": 1024, "height": 768, "batch_size": 1}},
    "8": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["4", 0], "guider": ["3", 0], "sampler": ["5", 0],
                                                            "sigmas": ["6", 0], "latent_image": ["7", 0]}},
    "9": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_8b.safetensors", "type": "flux2"}},
}


def test_civitai_workflow_page_is_a_workflow():
    model = {"id": 5, "name": "Klein 9B workflow", "type": "Workflows"}
    version = {"id": 9, "baseModel": "Flux.2 Klein 9B", "files": [
        {"name": "preview.png", "type": "Training Data", "downloadUrl": "https://civitai.com/api/download/models/9?type=x"},
        {"name": "klein_wf.zip", "type": "Archive", "downloadUrl": "https://civitai.com/api/download/models/9"}]}
    d = civitai.describe(model, version)
    assert d["kind"] == "workflow" and d["ok"] and d["file"]["name"] == "klein_wf.zip"
    assert not any("isn't supported" in n for n in d["notes"])
    d = civitai.describe(model, {"id": 9, "files": []})
    assert not d["ok"] and "no workflow file" in d["notes"][0]


def test_zip_unpacked_safely_and_biggest_opened():
    with tempfile.TemporaryDirectory() as tmp:
        z = Path(tmp) / "123"  # Civitai's download name: no extension
        with zipfile.ZipFile(z, "w") as f:
            f.writestr("../../evil.json", json.dumps({"1": {"class_type": "Note", "inputs": {}}}))
            f.writestr("sub/klein.json", json.dumps(KLEIN))
            f.writestr("__MACOSX/._klein.json", "x")
            f.writestr("run.sh", "rm -rf /")
        named = link_import._named(z)
        assert named.suffix == ".zip"
        files = link_import.workflow_files(named)
        assert sorted(Path(p).name for p in files) == ["evil.json", "klein.json"]
        assert all(Path(p).parent == named.with_suffix("") for p in files)

        def get_file(url, d):
            return str(named)

        r = link_import.check("https://civitai.com/api/download/models/9", tmp, lambda d, n: False,
                              lambda p: {}, get_file=get_file, as_file=True)
        assert r["kind"] == "workflow" and Path(r["path"]).name == "klein.json" and r["also"] == ["evil.json"]
        assert link_import.check("https://civitai.com/models/9", tmp, lambda d, n: False, lambda p: {})["kind"] == "civitai"


def test_extensionless_json_is_read():
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "456"
        p.write_text(json.dumps(KLEIN))
        q = link_import._named(p)
        assert q.suffix == ".json" and link_import.graph_from_file(q)["8"]["class_type"] == "SamplerCustomAdvanced"


def test_klein_workflow_becomes_a_chain_step():
    r = comfy_chain.to_chain(KLEIN)
    step = r["steps"][0]
    assert step["type"] == "make" and step["model_name"] == "flux-2-klein-9b.safetensors"
    assert step["steps"] == 4 and step["seed"] == 1234 and (step["width"], step["height"]) == (1024, 768)
    assert step["prompt"] == "a red fox in snow" and step["cfg"] == 1.0


def test_ui_opens_in_chain():
    root = Path(__file__).resolve().parents[2]
    html = (root / "app/renderer/index.html").read_text()
    js = (root / "app/renderer/app.js").read_text()
    assert 'linkOpenInChain()' in html and 'f.kind === "workflow"' in js and "as_file: true" in js

"""📥 Add from link: what a link is, what a ComfyUI workflow uses, and what can be installed (no network here)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

UI_WORKFLOW = {
    "nodes": [
        {"type": "CheckpointLoaderSimple", "widgets_values": ["ponyDiffusionV6XL.safetensors"], "properties": {"cnr_id": "comfy-core"}},
        {"type": "LoraLoader", "widgets_values": ["styles/pencil_pony_2.0.safetensors", 0.8, 1.0], "properties": {}},
        {"type": "LoraLoaderModelOnly", "widgets_values": ["bfs_head_v1_flux-klein_4b.safetensors", 1.0]},
        {"type": "UNETLoader", "widgets_values": ["flux-2-klein-4b.safetensors", "default"]},
        {"type": "CLIPTextEncode", "title": "Positive", "widgets_values": ["a fox in the snow"]},
        {"type": "KSampler", "widgets_values": [42, "fixed", 25, 6.0, "dpmpp_2m", "karras", 1.0]},
        {"type": "ReActorFaceSwap", "widgets_values": [], "properties": {"cnr_id": "comfyui-reactor"}},
        {"type": "SomeOldCustomNode", "widgets_values": []},
    ],
    "models": [{"name": "pencil_pony_2.0.safetensors", "url": "https://huggingface.co/x/y/resolve/main/pencil_pony_2.0.safetensors",
                "directory": "loras"},
               {"name": "flux-2-klein-4b.safetensors", "url": "https://huggingface.co/a/b/resolve/main/k.safetensors",
                "directory": "diffusion_models"}],
}


def test_kinds_and_direct_links():
    import link_import as L
    assert L.kind_of("https://civitai.com/models/148131/x?modelVersionId=1") == "civitai"
    assert L.kind_of("https://huggingface.co/Alissonerdx/BFS-Best-Face-Swap") == "huggingface"
    assert L.kind_of("https://huggingface.co/a/b/blob/main/workflows/Head%20Swap.json") == "file"
    assert L.kind_of("https://github.com/someone/some-workflows") == "github_repo"
    assert L.kind_of("https://github.com/o/r/blob/main/flow.json") == "file"
    assert L.kind_of("ftp://x/y.json") == "unknown" and L.kind_of("not a link") == "unknown"
    assert L.direct_url("https://github.com/o/r/blob/main/w/flow.json") == "https://raw.githubusercontent.com/o/r/main/w/flow.json"
    assert L.direct_url("https://huggingface.co/a/b/blob/main/x.json") == "https://huggingface.co/a/b/resolve/main/x.json"


def test_what_a_workflow_uses():
    import link_import as L
    info = L.analyse(UI_WORKFLOW)
    files = {f["name"]: f for f in info["files"]}
    assert files["ponyDiffusionV6XL.safetensors"]["directory"] == "checkpoints"
    assert files["pencil_pony_2.0.safetensors"]["url"].endswith("pencil_pony_2.0.safetensors")  # from "models"
    assert files["flux-2-klein-4b.safetensors"]["directory"] == "diffusion_models"
    assert {c["type"] for c in info["custom"]} == {"SomeOldCustomNode"}  # core nodes aren't listed, ReActor is the app's own
    assert any("Face swap" in str(o) for o in info["own"])
    assert L.recipe_for(info["files"])["id"] == "head_swap"                                # BFS → the app's Head swap
    api = {"4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sd_xl_base_1.0.safetensors"}},
           "9": {"class_type": "LoraLoader", "inputs": {"lora_name": "detail.safetensors", "strength_model": 0.7}}}
    a = L.analyse(api)
    assert [(f["name"], f["directory"]) for f in a["files"]] == [("sd_xl_base_1.0.safetensors", "checkpoints"),
                                                                  ("detail.safetensors", "loras")]
    assert a["family"] == "sdxl" and L.family_hint(["flux-2-klein-4b.safetensors"]) == "flux2"


def test_only_safe_installs():
    import link_import as L
    ok = {"name": "a.safetensors", "directory": "loras", "url": "https://huggingface.co/x/y/resolve/main/a.safetensors"}
    assert L.install_target(ok) == ("loras", None)
    assert L.install_target(dict(ok, url="https://example.com/a.safetensors"))[0] is None          # other sites: no
    assert L.install_target(dict(ok, url="https://huggingface.co/x/y/resolve/main/a.ckpt"))[0] is None  # pickles: no
    assert L.install_target(dict(ok, url=""))[0] is None                                             # no link given
    assert L.install_target(dict(ok, directory="diffusion_models"))[0] is None                       # ComfyUI parts
    assert L.install_target(dict(ok, directory="checkpoints", url="https://civitai.com/api/download/models/1"))[0] == "models"


def test_check_a_link(tmp_path):
    import link_import as L
    wf = tmp_path / "flow.json"
    wf.write_text(json.dumps(UI_WORKFLOW))
    have = lambda d, n: n == "ponyDiffusionV6XL.safetensors"
    r = L.check("https://github.com/o/r/blob/main/flow.json", str(tmp_path), have, lambda p: {"prompt": "a fox in the snow"},
                get_file=lambda url, d: str(wf))
    assert r["kind"] == "workflow" and r["settings"]["prompt"] == "a fox in the snow" and r["recipe"]["id"] == "head_swap"
    files = {f["name"]: f for f in r["files"]}
    assert files["ponyDiffusionV6XL.safetensors"]["have"] and files["pencil_pony_2.0.safetensors"]["store"] == "loras"
    assert files["bfs_head_v1_flux-klein_4b.safetensors"]["store"] is None  # (no link in the workflow: says where to look)
    listing = {"https://api.github.com/repos/o/packs/contents": [{"name": "__init__.py", "type": "file"}, {"name": "nodes.py", "type": "file"}],
               "https://api.github.com/repos/o/flows/contents": [{"name": "workflows", "type": "dir"}],
               "https://api.github.com/repos/o/flows/contents/workflows": [{"name": "a.json", "type": "file", "html_url": "https://github.com/o/flows/blob/main/workflows/a.json"}],
               "https://api.github.com/repos/o/addon/contents": [{"name": "protoart-addon.json", "type": "file"}]}
    g = lambda url: listing[url]
    assert L.check("https://github.com/o/packs", str(tmp_path), have, dict, get_json=g)["kind"] == "comfy_pack"
    assert L.check("https://github.com/o/flows", str(tmp_path), have, dict, get_json=g)["workflows"] == \
        ["https://github.com/o/flows/blob/main/workflows/a.json"]
    assert L.check("https://github.com/o/addon", str(tmp_path), have, dict, get_json=g)["kind"] == "addon"
    assert L.check("https://civitai.com/models/1", str(tmp_path), have, dict)["kind"] == "civitai"


def test_codeberg_links():
    import link_import as L
    assert L.kind_of("https://codeberg.org/someone/flows") == "github_repo"
    assert L.direct_url("https://codeberg.org/o/r/src/branch/main/w/flow.json") == "https://codeberg.org/o/r/raw/branch/main/w/flow.json"
    api = "https://codeberg.org/api/v1/repos/o"
    listing = {api + "/addon/contents": [{"name": "protoart-addon.json", "type": "file"}],
               api + "/flows/contents": [{"name": "workflows", "type": "dir"}],
               api + "/flows/contents/workflows": [{"name": "a.json", "type": "file",
                                                     "html_url": "https://codeberg.org/o/flows/src/branch/main/workflows/a.json"}]}
    r = L.check("https://codeberg.org/o/addon", "/tmp", lambda d, n: False, dict, get_json=listing.__getitem__)
    assert r == {"kind": "addon", "host": "codeberg.org", "owner": "o", "repo": "addon"}
    assert L.check("https://codeberg.org/o/flows", "/tmp", lambda d, n: False, dict, get_json=listing.__getitem__)["workflows"] == \
        ["https://codeberg.org/o/flows/src/branch/main/workflows/a.json"]


def test_github_limit_falls_back_to_raw_files():
    import link_import as L

    def limited(url):
        raise L.RateLimited("GitHub's limit of checks per hour was reached")
    raw = "https://raw.githubusercontent.com/o/{}/HEAD/"
    files = {raw.format("pack") + "__init__.py": "x", raw.format("pack") + "nodes.py": "x", raw.format("ad") + "protoart-addon.json": "{}"}
    r = L.check("https://github.com/o/pack", "/tmp", lambda d, n: False, dict, get_json=limited, get_text=files.get)
    assert r["kind"] == "comfy_pack" and "custom-node pack" in r["note"]
    r = L.check("https://github.com/o/ad", "/tmp", lambda d, n: False, dict, get_json=limited, get_text=files.get)
    assert r["kind"] == "addon"
    r = L.check("https://github.com/o/none", "/tmp", lambda d, n: False, dict, get_json=limited, get_text=files.get)
    assert r["kind"] == "unknown" and "limit" in r["note"]


def test_link_check_errors_are_not_called_hugging_face_problems():
    src = (Path(__file__).resolve().parents[1] / "bee_backend.py").read_text()
    i = src.index('if cmd == "link_check"')
    block = src[i:i + 2500]
    assert "raise ValueError(problem)" in block and "except link_import.RateLimited" in block


def test_program_of_its_own():
    """A standalone program's repository (like roop): said plainly, and pointed at the app's own tool for it."""
    import link_import as L
    api = "https://api.github.com/repos/s0md3v/roop"
    listing = {api + "/contents": [{"name": n, "type": "file"} for n in ("run.py", "requirements.txt", "README.md")]
               + [{"name": "roop", "type": "dir"}]}
    r = L.check("https://github.com/s0md3v/roop?ref=devmandan.com", "/tmp", lambda d, n: False, dict,
                get_json=listing.__getitem__)
    assert r["kind"] == "unknown" and "program of its own" in r["note"] and "🔁 Face swap" in r["note"]
    assert L.standalone_note("o", "notes", ["README.md"]) is None  # (not a program: the plain message)
    assert "Face swap" not in L.standalone_note("o", "europe-maps", ["run.py"])
    assert "Remove" not in L.standalone_note("o", "llama-chat", ["requirements.txt"])
    assert "Face swap" in L.standalone_note("o", "FaceFusion", ["run.py"])
    assert "Face swap" in L.standalone_note("Gourieff", "ReActor-UI", ["run.py", "requirements.txt"])


def _clip(nid, text, links_out=(), props=None, title=None):
    n = {"id": nid, "type": "CLIPTextEncode", "inputs": [{"name": "clip", "link": None}, {"name": "text", "link": None}],
         "outputs": [{"name": "CONDITIONING", "links": list(links_out)}], "widgets_values": [text],
         "properties": props or {}}
    if title:
        n["title"] = title
    return n


def test_use_everywhere_workflows():
    """cg-use-everywhere: no wires to the sampler. Its nodes aren't flagged as missing, and the prompts land right."""
    import link_import as L
    import settings_import as S
    ks = {"id": 3, "type": "KSampler", "inputs": [{"name": "positive", "link": None}, {"name": "negative", "link": None}],
          "widgets_values": [7, "fixed", 20, 6, "euler", "normal", 1.0], "properties": {}}
    # version 7: each prompt box says where it goes (input_regex), boxes listed negative first
    wf = {"nodes": [ks, _clip(7, "ugly, blurry", props={"ue_properties": {"input_regex": "negative"}}),
                    _clip(6, "a lighthouse at dusk", props={"ue_properties": {"input_regex": "positive"}}),
                    {"id": 10, "type": "Anything Everywhere", "inputs": [], "properties": {"cnr_id": "cg-use-everywhere"}}],
          "links": []}
    r = S.parse_comfy(wf)
    assert r["prompt"] == "a lighthouse at dusk" and r["negative_prompt"] == "ugly, blurry"
    assert L.analyse(wf)["custom"] == []
    # older: a Prompts Everywhere node, +ve then -ve
    pe = {"id": 20, "type": "Prompts Everywhere", "inputs": [{"name": "positive", "link": 31}, {"name": "negative", "link": 30}]}
    wf2 = {"nodes": [ks, _clip(7, "ugly", [30]), _clip(6, "a fox", [31]), pe],
           "links": [[30, 7, 0, 20, 1, "CONDITIONING"], [31, 6, 0, 20, 0, "CONDITIONING"]]}
    r2 = S.parse_comfy(wf2)
    assert r2["prompt"] == "a fox" and r2["negative_prompt"] == "ugly"
    # ordinary wires: the sampler's own positive / negative (whatever the boxes are titled)
    ks3 = dict(ks, inputs=[{"name": "positive", "link": 41}, {"name": "negative", "link": 40}])
    wf3 = {"nodes": [ks3, _clip(7, "bad hands", [40], title="Prompt"), _clip(6, "a cat", [41], title="Negative?")],
           "links": [[40, 7, 0, 3, 1, "CONDITIONING"], [41, 6, 0, 3, 0, "CONDITIONING"]]}
    r3 = S.parse_comfy(wf3)
    assert r3["prompt"] == "a cat" and r3["negative_prompt"] == "bad hands"

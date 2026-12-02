"""📂 Prompt from a file, where you look for it (Create → Saved, and Image to image's 📒 My prompts): a picture's
settings .json puts its prompt (and negative) in the boxes; a prompt list (.json exported here, or .txt) is added to
your saved prompts, and a list of one also goes in the box. Before, only Saved → manage… → Import… did this."""
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = (ROOT / "app" / "renderer" / "app.js").read_text()


def _method(name):
    start = APP.index(f"    {name}(")
    return (APP[start:APP.index("\n    },", start)].strip() + "\n}").replace(f"{name}(", f"{name}: function(", 1)


def _run(text):
    js = ("let saved = null; const saveJSON = (k, v) => { saved = v; };\n"
          "const o = { form: {prompt: 'old', negative_prompt: 'oldneg'}, promptPresets: [{name: 'a', prompt: 'x', negative: ''}], status: '', promptIoMsg: '',\n"
          + _method("importPromptText") + ",\n" + _method("promptFromText") + " };\n"
          f"o.promptFromText({json.dumps(text)});\n"
          "console.log(JSON.stringify({form: o.form, n: o.promptPresets.length, status: o.status}));")
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr[-800:]
    return json.loads(r.stdout)


def test_settings_json_goes_in_the_box():
    if not shutil.which("node"):
        return
    out = _run(json.dumps({"prompt": "a cat in a hat", "negative_prompt": "blurry", "seed": 5, "model": "sd15"}))
    assert out["form"] == {"prompt": "a cat in a hat", "negative_prompt": "blurry"} and out["n"] == 1
    app = _run(json.dumps({"app": "Protoart Studio", "kind": "settings", "version": 1,
                           "settings": {"prompt": "a fox", "negative_prompt": "lowres"}}))
    assert app["form"] == {"prompt": "a fox", "negative_prompt": "lowres"}
    many = _run(json.dumps({"kind": "settings_list", "items": [{"prompt": "red car"}, {"prompt": "blue boat"}]}))
    assert many["n"] == 3 and many["form"]["prompt"] == "old"


def test_list_is_saved_and_one_goes_in_the_box():
    if not shutil.which("node"):
        return
    two = _run(json.dumps({"prompts": [{"name": "p1", "prompt": "one"}, {"name": "p2", "prompt": "two"}]}))
    assert two["n"] == 3 and two["form"]["prompt"] == "old" and "saved prompts" in two["status"]
    one = _run(json.dumps([{"name": "p1", "prompt": "only one", "negative": "n1"}]))
    assert one["n"] == 2 and one["form"] == {"prompt": "only one", "negative_prompt": "n1"}
    txt = _run("a single line prompt")
    assert txt["form"]["prompt"] == "a single line prompt"


def test_the_button_is_where_you_look():
    h = (ROOT / "app" / "renderer" / "index.html").read_text()
    assert h.count('@click="$refs.promptFile.click()"') >= 1 and h.count("📂 From file…") == 2
    assert 'ref="promptFile"' in h and '@change="loadPromptFile"' in h

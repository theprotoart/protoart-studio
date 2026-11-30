"""A run of 🎭 looks keeps queueing edits after you move to Create: they stay Image to image's (not Create's queue)."""
import re
import subprocess
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "app" / "renderer" / "app.js"


def test_edits_are_filed_under_image_to_image():
    src = APP.read_text()
    m = re.search(r"function call\(cmd, args = \{\}\) \{(.*?)\n\}", src, re.S)
    body = m.group(1)
    assert 'const edit = ["edit_words", "heal", "peel"].includes(cmd) && plainArgs.init_image;' in body
    js = """
let currentTab = "create"; const jobTab = new Map(); const HEAVY = new Set(); const jobArgs = new Map();
function file(cmd, args) {
  const id = 1; const plainArgs = args;
""" + body.split("const plainArgs = JSON.parse(JSON.stringify(args ?? {}));")[1].split("return new Promise")[0] + """
  return jobTab.get(id);
}
console.log([file("edit_words", {init_image: "a.png"}), file("edit_words", {init_image: "a.png", from_tools: true}),
             file("generate", {init_image: "a.png"}), file("edit_words", {path: "x"})].join(","));
"""
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True)
    assert out.stdout.strip() == "i2i,tools,create,create", out.stderr

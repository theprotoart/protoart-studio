"""🎨 Style transfer: the 3D (clay) line only for a 3D style; a flat style gets a keep-it-flat line instead.
(Always saying "if the style is three-dimensional (stop-motion clay…)" made flat illustrations come out as clay.)"""
import json
import re
import shutil
import subprocess
from pathlib import Path

APP = (Path(__file__).resolve().parents[2] / "app/renderer/app.js").read_text()


def test_no_clay_in_the_base_prompt():
    i = APP.index('{ id: "tf_style_transfer",')
    rec = APP[i:APP.index("licence:", i)]
    assert "stop-motion clay" not in rec and "plasticine" not in rec
    assert "STYLE_3D_LINE" in APP and "STYLE_2D_LINE" in APP


def test_which_line():
    if not shutil.which("node"):
        return
    re3 = re.search(r"const STYLE_3D_RE = (/.*?/i);", APP).group(1)
    re2 = re.search(r"const STYLE_2D_RE = (/.*?/i);", APP).group(1)
    js = f"""const R3 = {re3}, R2 = {re2};
const t = (s) => R3.test(s) ? "3d" : R2.test(s) ? "2d" : "-";
console.log(JSON.stringify([
  t("Digital illustration with semi-realistic shading and soft, blended colors, rendered in a clean, stylized manner."),
  t("Stop-motion clay animation with visible fingerprints"), t("A glossy 3D render with soft studio light"),
  t("Anime cel shading with clean line art"), t("vintage photo with grain")]));"""
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert out == ["2d", "3d", "3d", "2d", "-"]

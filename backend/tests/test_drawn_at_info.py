"""📐 A quick big picture's info opens: "drawn at" is saved as [w, h] (FLUX, MOSS-Image) or "WxH" (MiniMax-H3's best
quality), and the picture info read only the text form, so opening a quick big picture blanked the window."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[2]


def _picked(settings):
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    start = app.index("    pickedInfo(d) {")
    end = app.index("\n    },", start)
    body = app[start:end].strip()[len("pickedInfo"):] + "\n}"
    js = ("const EDIT_RECIPES = [], FILM_LAB = [];\nconst o = { pickedInfo: function" + body + " };\n"
          f"console.log(JSON.stringify(o.pickedInfo({{ settings: {json.dumps(settings)} }})));")
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr[-800:]
    return json.loads(r.stdout)


def test_drawn_at_both_forms():
    if not shutil.which("node"):
        return
    assert any("512 × 512" in x for x in _picked({"drawn_at": [512, 512]}))
    assert any("768 × 1024" in x for x in _picked({"drawn_at": "768x1024"}))


def test_steppe_seed_any_number():
    """Tools' Steppe sends seed -1 (random) and MLX's key() takes only 0…2⁶⁴-1: a crash before."""
    s = (ROOT / "backend" / "steppe_mlx.py").read_text()
    assert re.search(r"mx\.random\.key\(int\(seed\) % 2 \*\* 32\)", s)

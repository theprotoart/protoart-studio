"""🕺 Image to image → Swap a character: two jobs (this person in that picture / copy a pose), each with its ways
(Edit with words' recipes, the first picked for you), and the matching simple Chain templates."""
import json
import subprocess
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "app" / "renderer"


def _char():
    js = (R / "i2i_canvas.js").read_text()
    out = subprocess.run(["node", "-e", js + "\nconst C = globalThis.CHAR_SWAP; console.log(JSON.stringify({swap: C.swap, pose: C.pose,"
                          " k1: C.kindOf('replace_subject'), k2: C.kindOf('pose_transfer'), k3: C.kindOf('head_swap')}));"],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_two_jobs_and_their_ways():
    c = _char()
    assert [m["id"] for m in c["swap"]["methods"]] == ["into_pose", "replace_subject", "character_swap", "swap_anything"]
    assert [m["id"] for m in c["pose"]["methods"]] == ["copy_pose", "pose_transfer"]
    assert c["swap"]["p1"] == "who goes out" and c["swap"]["p2"] == "who goes in"
    assert (c["k1"], c["k2"], c["k3"]) == ("swap", "pose", None)
    app = (R / "app.js").read_text()
    for kind in ("swap", "pose"):  # every way is a real recipe
        for m in c[kind]["methods"]:
            assert f'{{ id: "{m["id"]}", label:' in app


def test_card_and_templates():
    html = (R / "index.html").read_text()
    assert 'class="char-swap"' in html and "charSwapPictures" in html and "pickCharMethod(m.id)" in html
    flow = (R / "flow.js").read_text()
    assert 'id: "swapperson"' in flow and 'id: "copyposesimple"' in flow

"""🎭 3D pose stage (app/renderer/poser3d: 3D Poser, Apache-2.0, with Protoart's changes): only the adult CC0 bodies,
the licence files and the change notes ship, the ComfyUI server isn't asked for anything, and the passes it hands over
are saved as pictures with the poses' points beside them for Krea 2's pose control."""
import base64
import io
import json
import tempfile
from pathlib import Path

from PIL import Image

import poser3d_save

ROOT = Path(__file__).resolve().parents[2]
STAGE = ROOT / "app" / "renderer" / "poser3d"
APP = (ROOT / "app" / "renderer" / "app.js").read_text()
HTML = (ROOT / "app" / "renderer" / "index.html").read_text()
ENG = (ROOT / "backend" / "engine.py").read_text()
NOTICES = (ROOT / "THIRD_PARTY_NOTICES.md").read_text()


def _png(color=(0, 0, 0)):
    b = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def test_only_the_adult_cc0_bodies_and_the_licences_ship():
    glb = (STAGE / "protoart_glb.js").read_text()
    for name in ("body_female.glb", "body_male.glb", "body_female_realistic.glb", "body_male_realistic.glb"):
        assert f'"assets/characters/{name}"' in glb
    assert "body_child" not in glb and "body_child" not in (STAGE / "app.js").read_text()
    assert 'value="child"' not in (STAGE / "index.html").read_text()
    assert not list(STAGE.rglob("*.glb"))  # (the bodies are inside protoart_glb.js)
    for f in ("LICENSE", "NOTICE", "PROTOART-CHANGES.txt", "assets/BODIES-README.md", "vendor/THREE-LICENSE.txt"):
        assert (STAGE / f).is_file(), f
    assert "Apache License" in (STAGE / "LICENSE").read_text() and "CC0" in (STAGE / "NOTICE").read_text()
    assert "3D Poser" in NOTICES


def test_no_comfyui_server_and_the_apps_buttons():
    html = (STAGE / "index.html").read_text()
    assert '<script src="protoart_glb.js"></script>' in html and '<script src="protoart_bridge.js"></script>' in html
    assert html.index("protoart_glb.js") < html.index('src="app.js')  # (the bodies' loader before the editor)
    glb = (STAGE / "protoart_glb.js").read_text()
    assert 'startsWith("/Poser3D")' in glb and "THREE.GLTFLoader.prototype.load" in glb
    bridge = (STAGE / "protoart_bridge.js").read_text()
    assert "autoSyncEnabled = false" in bridge and "Use for Pose" in bridge and "protoart:poser3d" in bridge
    assert "openStage3d" in APP and 'call("poser3d_save"' in APP and 'src="poser3d/index.html"' in HTML


def test_passes_saved_with_the_points_beside_them():
    d = Path(tempfile.mkdtemp())
    flat = []
    for i in range(18):
        flat += [10.0 + i, 20.0 + i, 1 if i != 3 else 0]
    r = poser3d_save.save({"kind": "pose", "width": 640, "height": 480, "people": [flat],
                           "passes": {"openpose": _png(), "depth": _png((90, 90, 90)), "mannequin": _png((50, 50, 50))}}, d)
    assert r["people"] == 1 and Path(r["openpose"]).is_file() and Path(r["depth"]).is_file()
    people, size = poser3d_save.read_points(r["openpose"])
    assert size == (640, 480) and people[0][0] == (10.0, 20.0, 1.0) and people[0][3][2] == 0.0
    assert poser3d_save.read_points(r["depth"]) is None  # (no points beside the depth map)
    try:
        poser3d_save.save({"passes": {"openpose": "data:text/html;base64,PGI+"}}, d)
        raise AssertionError("only PNG pictures are written")
    except ValueError:
        pass


def test_krea2_reads_the_stage_points():
    assert "poser3d_save.read_points(pictures.prepare(args[\"pose_image\"]))" in ENG

"""🌊 Depth effects: lens blur keeps the focus sharp and blurs the rest, fog thickens with distance, the near / far mask
splits subject and background, normals face the right way, stereo and Magic Eye pictures come out the right size, and
the camera move gives the frames asked for. Plus the wiring: Chain's steps, the guide fix and the depth recipe."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from postprocess import depth_fx as fx  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def _scene(h=240, w=320):
    rgb = np.random.default_rng(0).integers(0, 256, (h, w, 3)).astype(np.uint8)
    d = np.full((h, w), 0.15, np.float32)
    d[60:180, 100:220] = 0.9  # a near square in front of a far wall
    return rgb, d


def test_lens_blur_sharp_at_focus():
    rgb, d = _scene()
    out = fx.lens_blur(rgb, d, 0.8, "near")
    assert np.array_equal(out[100:140, 140:180], rgb[100:140, 140:180])  # the subject untouched
    assert out[:40, :60].std() < rgb[:40, :60].std() * 0.3  # the background blurred
    back = fx.lens_blur(rgb, d, 0.8, "far")
    assert np.array_equal(back[:40, :60], rgb[:40, :60]) and back[100:140, 140:180].std() < rgb[100:140, 140:180].std() * 0.5
    assert np.array_equal(fx.lens_blur(rgb, d, 0.0), rgb)
    assert abs(fx.focus_value(d, point=(0.5, 0.5)) - 0.9) < 1e-6


def test_fog_thickens_with_distance():
    rgb, d = _scene()
    out = fx.fog(rgb, d, 0.9, 0.1, cool=False)
    near = np.abs(out[120, 160].astype(int) - rgb[120, 160]).max()
    far = np.abs(out[:30, :30].astype(int) - np.array([214, 219, 226])).mean()
    assert near <= 2 and far < 60


def test_mask_and_auto_split():
    _, d = _scene()
    t = fx.auto_threshold(d)
    near, far = fx.mask(d, "near", t), fx.mask(d, "far", t)
    assert near[120, 160] == 255 and near[10, 10] == 0 and far[10, 10] == 255 and far[120, 160] == 0


def test_normals_and_stereo_and_magic_eye():
    rgb, d = _scene()
    n = fx.normal_map(d)
    assert tuple(n[10, 10]) == (128, 128, 255)  # flat: facing the camera
    assert n[120, 99, 0] < 100 and n[120, 221, 0] > 156  # the square's left and right edges face apart
    assert fx.normal_map(d, directx=True)[59, 160, 1] != n[59, 160, 1]  # DirectX flips green
    assert fx.stereo(rgb, d, 0.5, "sbs").shape == (240, 640, 3)
    ana = fx.stereo(rgb, d, 0.5, "anaglyph")
    assert ana.shape == rgb.shape
    magic = fx.stereo(rgb, d, 0.5, "magic")
    assert magic.shape == rgb.shape and magic.std() > 10


def test_camera_frames():
    rgb, d = _scene()
    for motion in fx.MOTIONS:
        frames = list(fx.camera_frames(rgb, d, motion, seconds=1, amount=0.6, fps=12))
        assert len(frames) == 12 and frames[0].shape == rgb.shape, motion
        assert np.abs(frames[0].astype(int) - frames[-1].astype(int)).mean() > 1 or motion == "orbit", motion


def test_guide_map_logic():
    js = r"""
    global.window = {};
    require(process.argv[1]);
    const L = globalThis.FlowLogic;
    console.log(JSON.stringify([L.isMapFor('/x/120000_a_0_depth.png', 'depth'), L.isMapFor('/x/a_depth.png', 'union:depth'),
      L.isMapFor('/x/a_canny.png', 'canny'), L.isMapFor('/x/photo.png', 'depth'), L.isMapFor('/x/a_depth.png', 'openpose')]));
    """
    r = subprocess.run(["node", "-e", js, str(ROOT / "app" / "renderer" / "flow.js")], capture_output=True, text=True)
    assert json.loads(r.stdout.strip().splitlines()[-1]) == [True, True, True, False, False], r.stderr


def test_wired_up():
    eng = (ROOT / "backend" / "engine.py").read_text()
    bee = (ROOT / "backend" / "bee_backend.py").read_text()
    flow = (ROOT / "app" / "renderer" / "flow.js").read_text()
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    for a in ("lens_blur", "fog", "normal", "stereo"):
        assert f'"{a}": ["depthfx"]' in eng, a
    assert "def depth_mask(self, args)" in eng and "def depth_video(self, args)" in eng
    assert 'if kind == "depth_mask":' in bee and 'if kind == "depth_video":' in bee
    assert 'args.get("recipe") == "depth_ref" and not _looks_grey(image)' in eng
    assert 'depth = args.get("pose_kind") == "depth"' in eng and "DEPTH_PROMPT" in eng
    assert "already_map: Logic.isMapFor(ins.guide.path, gtype)" in flow
    for t in ("depthchar", "depthlayout", "portraitmode", "newbackground", "moodfog", "parallax"):
        assert f'id: "{t}", cat: "depth"' in flow, t
    assert 'id: "depth_ref"' in app and 'args.pose_kind = "depth"' in app
    assert 'id="rack-dfx"' in html and "toolDepthFx" in html
    assert ('("thedeoxen/refcontrol-FLUX.2-klein-4B-reference-depth-lora", "flux2_klein_4b_refcontrol_depth.safetensors"): "flux2"' in bee)

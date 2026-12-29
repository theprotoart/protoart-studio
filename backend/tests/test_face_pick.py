"""🙂 Restore faces → Choose faces (only the ticked faces are restored) and 🎞 Match the picture (grain and softness on
the restored faces only)."""
from pathlib import Path

import numpy as np
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from postprocess.face_restore import blend_in, pick_indices  # noqa: E402

R = Path(__file__).resolve().parents[2]


def test_pick_indices_matches_faces_by_centre():
    det = [[100, 100, 200, 220, 0.99], [500, 120, 580, 210, 0.98]]
    assert pick_indices(det, [[0.5, 0.12, 0.58, 0.21]], 1000, 1000) == [1]
    assert pick_indices(det, [[0.1, 0.1, 0.2, 0.22], [0.5, 0.12, 0.58, 0.21]], 1000, 1000) == [0, 1]
    assert pick_indices(det, [[0.8, 0.8, 0.9, 0.9]], 1000, 1000) == []


def test_blend_in_changes_only_the_restored_area():
    rng = np.random.default_rng(1)
    a = (rng.random((300, 400, 3)) * 40 + 100).astype(np.uint8)
    b = a.copy()
    b[100:180, 150:230] = 200  # "the restored face"
    out = np.asarray(blend_in(Image.fromarray(a), Image.fromarray(b), grain=0.8, grain_size=2, soft=0.5, seed=3)).astype(int)
    assert np.abs(out[:40, :40] - a[:40, :40]).max() <= 1      # far from the face: untouched
    face = out[120:160, 170:210]
    assert face.std() > 2                                       # grain on the face
    assert blend_in(Image.fromarray(a), Image.fromarray(b)) is not None
    same = blend_in(Image.fromarray(a), Image.fromarray(b), grain=0, soft=0)
    assert np.array_equal(np.asarray(same), b)                   # off: the restored picture as it was


def test_ui_and_args():
    app = (R / "app/renderer/app.js").read_text()
    html = (R / "app/renderer/index.html").read_text()
    eng = (R / "backend/engine.py").read_text()
    assert "facePickMode('choose')" in html and "facePickToggle(i)" in html and "post.face_grain_size" in html and "post.face_soft" in html
    assert "face_pick: boxes" in app and 'call("faceswap_faces", { path: src, init_image: src })' in app
    assert '"face_grain", "face_grain_size", "face_soft", "do_faces"' in app
    assert 'restore(image, fs, model=key, fidelity=fid, pick=pick)' in eng and "blend_in(before, image" in eng
    assert '"face_pick": args.get("face_pick")' in eng


def test_chain_select_face_parts():
    root = Path(__file__).resolve().parents[2]
    flow = (root / "app" / "renderer" / "flow.js").read_text()
    assert "async flowFaceMask(path, part)" in flow and 'call("face_outlines", { path, boxes })' in flow
    assert 'if (n.facePart) return { path, mask: await this.flowFaceMask(path, n.facePart), keep: !!n.keep };' in flow
    assert '"face:" + n.facePart' in flow  # (part of the step's signature: a new part re-runs it)
    html = (root / "app" / "renderer" / "index.html").read_text()
    assert 'class="fn-faceparts"' in html

"""🧲 SnapBack (a Chain step after any model): a local edit gets every unchanged pixel back exactly; a whole-picture
change keeps its new colours and gets the original's fine detail back."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from postprocess.pixel_perfect import snap_back  # noqa: E402

R = Path(__file__).resolve().parents[2]


def _picture():
    rng = np.random.default_rng(0)
    return Image.fromarray((rng.random((240, 320, 3)) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3))


def test_local_edit_puts_the_rest_back_exactly():
    a = _picture()
    rng = np.random.default_rng(1)
    b = np.asarray(a).astype(int) + rng.integers(-3, 4, (240, 320, 3))  # a model's drift everywhere
    b[80:140, 100:180] = [220, 30, 30]                                    # the real change
    out, how, share = snap_back(a, Image.fromarray(np.clip(b, 0, 255).astype(np.uint8)))
    o = np.asarray(out).astype(int)
    assert how == "kept" and 0.8 < share < 0.99
    assert np.abs(o[:60, :60] - np.asarray(a)[:60, :60].astype(int)).max() == 0  # exactly the original
    assert list(o[110, 140]) == [220, 30, 30]                                    # the change kept


def test_whole_change_keeps_colours_and_brings_detail_back():
    rng = np.random.default_rng(2)
    a = Image.fromarray((rng.random((240, 320, 3)) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1))  # (fine detail to lose)
    soft = np.asarray(a.filter(ImageFilter.GaussianBlur(2))).astype(float)
    e = np.clip(soft * [1.15, 1.0, 0.75] + 25, 0, 255).astype(np.uint8)
    out, how, share = snap_back(a, Image.fromarray(e))
    o = np.asarray(out).astype(float)
    sharp = lambda x: np.abs(np.diff(x.mean(2), axis=1)).mean()  # noqa: E731
    assert how == "detail" and share > 0.5
    assert abs(o.mean() - e.mean()) < 3                          # the new colours stay
    assert sharp(o) > sharp(e.astype(float)) * 1.3              # the detail comes back
    out2, how2, _ = snap_back(a, Image.fromarray(e), whole_detail=False)
    assert how2 == "whole" and np.array_equal(np.asarray(out2), e)


def test_wiring():
    flow = (R / "app/renderer/flow.js").read_text()
    eng = (R / "backend/engine.py").read_text()
    bee = (R / "backend/bee_backend.py").read_text()
    assert '{ id: "snapback", icon: "🧲", label: "SnapBack (keep unchanged pixels)"' in flow
    assert 'run("snapback", { path, original: orig, whole_detail: n.wholeDetail !== false })' in flow and "flowBeforeOf(n)" in flow
    assert '{ id: "snapback", cat: "fix"' in flow
    assert "def snapback(self, args):" in eng and 'if kind == "snapback":' in bee


def test_what_changed_view():
    from postprocess.pixel_perfect import changes_view
    a = _picture()
    b = np.asarray(a).copy()
    b[80:140, 100:180] = [220, 30, 30]
    out, how, share, m = snap_back(a, Image.fromarray(b), with_map=True)
    v = np.asarray(changes_view(a, out, m)).astype(int)
    assert m.shape == (240, 320) and m[10, 10] == 1 and m[110, 140] == 0
    assert list(v[110, 140]) == [220, 30, 30]               # the model's change: in full colour
    assert v[10, 10].max() - v[10, 10].min() <= 2          # put back: grey
    flow = (R / "app/renderer/flow.js").read_text()
    assert "n.snapMap = (sb && sb.map)" in flow and 'settings["snapback"]["map"]' in (R / "backend/engine.py").read_text()

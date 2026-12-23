"""🔍 Hi-res fix's refiner LoRAs: swapped in for the redraw only (with or without the picture's own), then put back."""
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = Path(__file__).resolve().parents[2] / "app" / "renderer"


class _Fake:
    family = "sdxl"

    def __init__(self, fail=False):
        self.calls, self.events, self.fail = [], [], fail

    def emit(self, e):
        self.events.append(e)

    def apply_loras(self, requested, extra=None):
        self.calls.append(([(l["name"], l.get("weight")) for l in requested], extra))

    def _hires_pass(self, up, *a):
        if self.fail:
            raise RuntimeError("boom")
        return up


def _run(opts, fail=False):
    import engine
    from PIL import Image
    f = _Fake(fail)
    out, info = engine.Engine._hires_fix(f, Image.new("RGB", (512, 512)), opts, {}, None, 1, None, 20, 7, None)
    return f, out, info


def test_refiner_lora_swaps_in_and_back():
    main = [{"name": "style_xl", "weight": 0.9}]
    f, out, info = _run({"on": True, "scale": 1.5, "strength": 0.35, "steps": 10, "_main": (main, None),
                         "loras": [{"name": "detail_xl", "weight": 0.6}], "keep_main": True})
    assert f.calls[0][0] == [("style_xl", 0.9), ("detail_xl", 0.6)]
    assert f.calls[-1][0] == [("style_xl", 0.9)]
    assert info["loras"] == ["detail_xl"] and out.size == (768, 768)


def test_refiner_only_and_same_lora_reweighted():
    main = [{"name": "style_xl", "weight": 0.9}, {"name": "detail_xl", "weight": 1.0}]
    f, _, _ = _run({"on": True, "scale": 1.5, "strength": 0.35, "_main": (main, [("fast", "f", 1.0, "Fast")]),
                    "loras": [{"name": "detail_xl", "weight": 0.5}], "keep_main": True})
    assert f.calls[0] == ([("style_xl", 0.9), ("detail_xl", 0.5)], [("fast", "f", 1.0, "Fast")])
    f, _, _ = _run({"on": True, "scale": 1.5, "strength": 0.35, "_main": (main, None),
                    "loras": [{"name": "detail_xl", "weight": 0.5}], "keep_main": False})
    assert f.calls[0][0] == [("detail_xl", 0.5)] and f.calls[-1][0] == [("style_xl", 0.9), ("detail_xl", 1.0)]


def test_no_refiner_no_swap_and_restored_on_error():
    f, _, info = _run({"on": True, "scale": 1.5, "strength": 0.35, "_main": ([], None)})
    assert f.calls == [] and "loras" not in info
    import engine
    from PIL import Image
    f = _Fake(fail=True)
    try:
        engine.Engine._hires_fix(f, Image.new("RGB", (512, 512)), {"on": True, "scale": 1.5, "strength": 0.35,
                                 "_main": ([{"name": "a", "weight": 1}], None), "loras": [{"name": "b", "weight": 0.6}]},
                                 {}, None, 1, None, 20, 7, None)
    except RuntimeError:
        pass
    assert f.calls[-1][0] == [("a", 1)]  # the picture's own LoRAs back even when the redraw failed


def test_ui_wired():
    js, html = (R / "app.js").read_text(), (R / "index.html").read_text()
    assert "hiresLoraAdd(name)" in js and "hiresLoraChoices()" in js and "keep_main: args.hires.keep_main !== false" in js
    assert 'class="hires-loras"' in html and "＋ Refiner LoRA…" in html
    eng = (Path(__file__).resolve().parents[1] / "engine.py").read_text()
    assert "hires = dict(hires, _main=(args.get(\"loras\") or [], extra))" in eng

"""🎬 🚀 3 steps, 🔊 one loudness, 🛡 prompt guards.
The 3-step schedule is TaoMate's distillation points (video 1, .96117, .85333, 0 at shift 12; audio 1, .86087, .59259,
0 at shift 3), the adapter is pinned and checked, loudness is measured the BS.1770 way and set to -16 LUFS without
lifting near silence or passing the ceiling, and the guards only add what the prompt needs."""
import json
from pathlib import Path

import numpy as np

import h3_guards
import h3_loudness
import h3_video as hv
import h3_video_engine as hve

ROOT = Path(__file__).resolve().parents[2]


def test_three_step_schedule():
    steps, sub = hv.schedule("fast3", 8)
    assert steps == 3
    v, a = hv.sigmas(steps, hv.SHIFT_VIDEO, sub), hv.sigmas(steps, hv.SHIFT_AUDIO, sub)
    assert np.allclose(v, [1, 0.96117, 0.85333, 0], atol=2e-4)
    assert np.allclose(a, [1, 0.86087, 0.59259, 0], atol=2e-4)
    assert hv.schedule(None, 8) == (8, None)
    assert np.allclose(hv.sigmas(8, 12.0), hv.sigmas(8, 12.0, None))


def test_adapter_is_pinned():
    f = hve.FAST3
    assert len(f["revision"]) == 40 and len(f["sha256"]) == 64 and f["bytes"] == 181697688 and f["steps"] == 3
    assert f["file"].endswith(".safetensors")


def test_clip_uses_the_adapter_and_schedule():
    import tempfile
    seen = {}

    def run(py, args, on_event, cancel, worker=None):
        seen["req"] = json.loads((Path(args[2]) / "request.json").read_text())
        return {"seconds": 1, "frames": 53, "levelled": {"action": "levelled"}}

    with tempfile.TemporaryDirectory() as tmp:
        patches = [(hve, "ready", lambda: True), (hve, "fast3_ready", lambda: True), (hve, "four_ready", lambda: False),
                   (hve, "fast3_path", lambda: Path(tmp) / "fast3.safetensors"), (hve.h3_engine, "ready", lambda: True),
                   (hve.h3_engine, "files", lambda: {"text": "t", "tokenizer": "k"}), (hve.h3_engine, "_run", run)]
        saved = [(m, n, getattr(m, n)) for m, n, _ in patches]
        for m, n, v in patches:
            setattr(m, n, v)
        try:
            res = hve.clip("py", 'She says "Well... hello" and waves her hand', 480, 480, 2, 1, quick3=True)
            req = seen["req"]
            assert req["steps"] == 3 and req["schedule"] == "fast3" and req["paths"]["lora"].endswith("fast3.safetensors")
            assert "Well, hello" in req["prompt"] and h3_guards.SPOKEN in req["prompt"] and h3_guards.HANDS in req["prompt"]
            assert res["guards"] == ["ellipsis", "spoken", "hands"] and res["timings"]["sound"] == {"action": "levelled"}
            import shutil
            shutil.rmtree(res["dir"], ignore_errors=True)
            res = hve.clip("py", "a cat", 480, 480, 2, 1)
            shutil.rmtree(res["dir"], ignore_errors=True)
            assert seen["req"]["steps"] == hve.STEPS and seen["req"]["schedule"] is None
        finally:
            for m, n, v in saved:
                setattr(m, n, v)


def test_loudness_and_levelling():
    r = 32000
    t = np.arange(r * 3) / r
    tone = np.stack([0.1 * np.sin(2 * np.pi * 1000 * t)] * 2).astype(np.float32)
    assert abs(h3_loudness.loudness(tone, r) - (-20.0)) < 0.2  # 1 kHz, -20 dBFS peak, two channels
    out, info = h3_loudness.level(tone, r)
    assert info["action"] == "levelled" and abs(h3_loudness.loudness(out, r) - h3_loudness.TARGET_LUFS) < 0.1
    loud = (tone * 9.5).astype(np.float32)  # peaks near 0.95: held under the ceiling
    out, info = h3_loudness.level(loud, r)
    assert 20 * np.log10(np.abs(out).max()) <= h3_loudness.CEILING_DBFS + 0.01
    hush = (tone * 0.001).astype(np.float32)
    out, info = h3_loudness.level(hush, r)
    assert info["action"].startswith("quiet") and np.array_equal(out, hush)
    near, info = h3_loudness.level((tone * 10 ** (3.8 / 20)).astype(np.float32), r)
    assert info["action"] == "kept"


def test_guards_only_when_needed():
    p, used = h3_guards.apply('A neon sign reads "OPEN" over a wet street')
    assert used == [] and p == 'A neon sign reads "OPEN" over a wet street'
    p, used = h3_guards.apply('A singer on stage says "thank you", hands raised')
    assert "spoken" not in used and "hands" in used
    p, used = h3_guards.apply('He whispers "I know…" and slips a gold ring on her hand')
    assert used == ["ellipsis", "spoken"] and "I know." in p
    p, used = h3_guards.apply("A handheld shot of a busy market")
    assert used == []
    once, _ = h3_guards.apply(h3_guards.apply('She asks "ready?" with her hands up')[0])
    assert once.count(h3_guards.SPOKEN) == 1 and once.count(h3_guards.HANDS) == 1


def test_ui_has_three_steps():
    html = (ROOT / "app/renderer/index.html").read_text()
    js = (ROOT / "app/renderer/video.js").read_text()
    assert "vidQuality('fast3')" in html and "FAST3_STEPS = 3" in js and 'quality === "fast3"' in js

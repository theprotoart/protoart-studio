"""📋 One table of what the fast engine can do: Create's 🔥 / 🐌 line and the engine give the same reasons."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import capabilities  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_blockers_from_a_request():
    f = capabilities.quick_flags({"prompt": "a cat", "seamless": True, "var_strength": 0.3,
                                  "regions": {"on": True, "prompts": ["a", "b"]}}, {}, "sdxl")
    assert [i for i, _ in capabilities.sd_blockers(f)] == ["regions"]  # 🎲 Small change and 🧱 Seamless run fast now
    f = capabilities.quick_flags({"prompt": "[cat:dog:0.5]"}, {}, "sdxl")
    assert [i for i, _ in capabilities.sd_blockers(f)] == ["prompt_editing"]
    assert capabilities.sd_blockers(capabilities.quick_flags({"prompt": "a cat"}, {}, "sd15")) == []
    f = capabilities.quick_flags({"instant_id": {"image": "x.png"}}, {}, "sdxl")
    assert [i for i, _ in capabilities.sd_blockers(f)] == ["keep_face"]


def test_the_engine_reads_the_same_words():
    used = capabilities.sd_used({"layout": True})
    assert used["layout boxes"] is True and sum(used.values()) == 1
    assert len(used) == len(capabilities.SD_FAST)
    e = (ROOT / "engine.py").read_text()
    assert "sdxl_mlx.why_not(args, capabilities.sd_used({" in e
    assert '"a ControlNet the fast engine can\'t read yet": control and not cn_file' not in e  # the old copy is gone


def test_create_asks_the_backend():
    b = (ROOT / "bee_backend.py").read_text()
    assert 'cmd == "fast_check"' in b and "capabilities.sd_blockers(flags)" in b
    a = (ROOT.parent / "app" / "renderer" / "app.js").read_text()
    assert 'call("fast_check", args)' in a and "this.fastCheck.blockers" in a


def test_small_change_on_the_fast_engine():
    e = (ROOT / "engine.py").read_text()
    assert "var=(var_seed, var_strength) if var_on else None" in e and "req.update(var_seed=(var[0] + i) % 2**32" in e
    w = (ROOT / "sdxl_mlx_worker.py").read_text()
    assert "n0 = slerp(min(1.0, vs), n0, mx.random.normal(shape, key=k_var))" in w


def test_seamless_on_the_fast_engine():
    e = (ROOT / "engine.py").read_text()
    assert '"seamless": bool(args.get("seamless"))}' in e
    w = (ROOT / "sdxl_mlx_worker.py").read_text()
    assert 'part.circular = bool(a.get("seamless"))' in w
    o = (ROOT / "mlx_sd" / "ops.py").read_text()
    assert "return mx.conv2d(wrap_pad(inp, p), k, stride=st, padding=0)" in o

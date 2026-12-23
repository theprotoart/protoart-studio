"""🎬 LTX and Wan on Macs with more memory (video_more.py): menu, memory gating, command lines, frames, licence."""
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import video_more as vm  # noqa: E402

R = Path(__file__).resolve().parents[2]


def test_memory_gating():
    by = {c["id"]: c for c in vm.choices(ram=8)}
    assert not any(c["fits"] for c in by.values())  # an 8 GB Mac: MiniMax H3 only
    assert "16 GB" in by["ltx23_q4"]["why"]
    by = {c["id"]: c for c in vm.choices(ram=16)}
    assert by["ltx23_q4"]["fits"] and by["ltx23_q4"]["streams"] and not by["ltx23_q8"]["fits"] and not by["wan22_5b"]["fits"]
    by = {c["id"]: c for c in vm.choices(ram=36)}
    assert by["ltx23_q8"]["fits"] and by["wan22_5b"]["fits"] and not by["ltx25_q4"]["fits"] and not by["ltx23_q4"]["streams"]
    by = {c["id"]: c for c in vm.choices(ram=128)}
    assert all(c["fits"] for c in by.values()) and not any(c["streams"] for c in by.values())


def test_frames_and_sizes():
    assert vm.frames_for("ltx23_q4", 5) == 121 and (vm.frames_for("ltx23_q4", 2) - 1) % 8 == 0
    assert vm.frames_for("wan22_5b", 5) == 121 and vm.frames_for("wan22_5b", 10) == 121 and (vm.frames_for("wan22_5b", 3) - 1) % 4 == 0
    assert vm.fit_size("wan22_5b", 480, 480) in [tuple(s) for s in vm.WAN_SIZES]
    assert vm.fit_size("ltx23_q4", 576, 1024) == (576, 1024)
    assert all(w % 64 == 0 and h % 64 == 0 for w, h in vm.LTX_SIZES)  # (the distilled pipeline halves them)


def test_ltx_command(tmp_path):
    old = vm.paths.HOME
    vm.paths.HOME = tmp_path
    try:
        _ltx(tmp_path)
    finally:
        vm.paths.HOME = old


def _ltx(tmp_path):
    cmd = vm.command("ltx23_q4", "a cat", 768, 512, 5, 42, tmp_path / "o.mp4", "fast", first="/a.png", last="/b.png", ram=16)
    j = " ".join(cmd)
    assert cmd[1:4] == ["-m", "ltx_pipelines_mlx", "generate"] and "--distilled" in cmd and "--low-ram" in cmd
    assert "--frames 121" in j and "--frame-rate 24" in j and "--image /a.png 0 1.0" in j and "--image /b.png 120 1.0" in j
    assert "--gemma mlx-community/gemma-3-12b-it-4bit" in j and "--model dgrauet/ltx-2.3-mlx-q4" in j
    cmd = vm.command("ltx25_q8", "a cat", 768, 512, 5, 42, tmp_path / "o.mp4", "best", ram=192)
    assert "--two-stage" in cmd and "--low-ram" not in cmd and "--gemma" not in cmd


def test_wan_command(tmp_path):
    old = vm.paths.HOME
    vm.paths.HOME = tmp_path
    try:
        _wan(tmp_path)
    finally:
        vm.paths.HOME = old


def _wan(tmp_path):
    cmd = vm.command("wan22_5b", "a cat", 1280, 704, 5, 7, tmp_path / "o.mp4", "fast", first="/a.png")
    j = " ".join(cmd)
    assert cmd[1:3] == ["-m", "mlx_video.models.wan_2.generate"] and "--num-frames 121" in j and "--image /a.png" in j
    assert "--steps 30" in j and "--output-path" in j


def test_pinned_code_and_licences():
    for e in vm.ENGINES.values():
        assert len(e["commit"]) == 40 and "(MIT)" in e["code"]
        assert all(e["commit"] in p for p in vm.pip_specs(next(k for k, v in vm.ENGINES.items() if v is e)) if "@" in p)
    assert vm.MODELS["wan22_5b"]["licence"]["name"] == "Apache-2.0"
    assert vm.MODELS["ltx23_q4"]["licence"]["name"] == "LTX-2 Community License"


def test_licence_and_ffmpeg(tmp_path):
    old = vm.paths.HOME
    vm.paths.HOME = tmp_path
    try:
        _lic(tmp_path)
    finally:
        vm.paths.HOME = old


def _lic(tmp_path):
    assert not vm.licence_accepted("ltx23_q4") and vm.licence_accepted("wan22_5b")
    vm.accept_licence(True)
    assert vm.licence_accepted("ltx23_q4")
    ff = tmp_path / "ffmpeg"
    ff.write_text("#!/bin/sh\n")
    ff.chmod(0o755)
    assert vm.set_ffmpeg(str(ff)) == str(ff) and vm.ffmpeg() == str(ff)
    bad = tmp_path / "notit"
    bad.write_text("x")
    try:
        vm.set_ffmpeg(str(bad))
        raise AssertionError("expected a refusal")
    except vm.VideoError:
        pass
    st = vm.status()
    assert st["ltx_accepted"] and len(st["models"]) == 5


def test_progress_parsing(tmp_path):
    script = tmp_path / "p.py"
    script.write_text("import sys,time\nprint('[Gemma encode] ...', file=sys.stderr, flush=True)\n"
                      "for i in range(1,4):\n    sys.stderr.write(f'\\rDenoising: {i*33}%|###| {i}/3 [00:01<00:01, 1.0it/s]'); sys.stderr.flush()\n"
                      "print()\n")
    seen = []
    vm._run([sys.executable, str(script)], {}, seen.append)
    assert {"type": "phase", "label": "Gemma encode"} in seen
    assert [e["step"] for e in seen if e["type"] == "step"] == [1, 2, 3]


def test_wired_in():
    eng = (R / "backend" / "engine.py").read_text()
    assert "return self._make_video_more(args, prompt)" in eng and "def _make_video_more" in eng
    assert '"more": video_more.status()' in (R / "backend" / "bee_backend.py").read_text()
    js, html = (R / "app" / "renderer" / "video.js").read_text(), (R / "app" / "renderer" / "index.html").read_text()
    assert "vidPickModel(id)" in js and "makeVideoMore(m)" in js and "vid-model-row" in html and "vidAcceptLtx" in html

"""🎬 ⚡ Sol-H3-VAE / ✨ CrispVAE for MiniMax H3 video (h3_fast_vae.py): pinned code, RAM gate, request, the worker's
hand-off, and that the GPL decoder code is never part of the app."""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import h3_fast_vae as fv  # noqa: E402

R = Path(__file__).resolve().parents[2]


def _home(tmp_path):
    old = fv.paths.HOME
    fv.paths.HOME = tmp_path
    return old


def test_pinned_and_gated():
    assert len(fv.CODE["commit"]) == 40 and set(fv.CODE["files"]) == {"crispvae.py", "LICENSE"}
    assert all(len(s) == 64 for s in fv.CODE["files"].values())
    assert fv.DECODERS["crisp"]["bytes"] == 1671838006 and fv.DECODERS["sol"]["file"] == "sol_h3_vae.safetensors"
    assert fv.MIN_RAM == 16
    assert not fv.status(8)["fits"] and fv.status(16)["fits"]


def test_the_gpl_code_is_not_in_the_app():
    for p in R.rglob("crispvae.py"):
        assert "node_modules" in p.parts or ".git" in p.parts, f"crispvae.py must not be shipped: {p}"
    run = (R / "backend" / "h3_fast_vae_run.py").read_text()
    assert "import crispvae" in run and "sys.path.insert(0, code_dir)" in run


def test_ready_needs_checked_code_and_recorded_weights(tmp_path):
    old = _home(tmp_path)
    try:
        assert not fv.ready("sol") and fv.request("") is None
        try:
            fv.request("sol")
            raise AssertionError("asked for a decoder that isn't here")
        except fv.DecoderError:
            pass
        d = fv.code_dir()
        d.mkdir(parents=True)
        (d / "crispvae.py").write_text("tampered")
        (d / "LICENSE").write_text("x")
        assert not fv.code_ready()  # wrong checksums: not used
        # the right bytes (checked against the pinned SHA-256s) count; here faked by pinning what's written
        real = dict(fv.CODE["files"])
        fv.CODE["files"] = {n: hashlib.sha256((d / n).read_bytes()).hexdigest() for n in real}
        try:
            w = fv.weights("sol")
            w.parent.mkdir(parents=True)
            w.write_bytes(b"0" * 1000)
            assert not fv.ready("sol")  # no record of a finished download
            fv._record_file().write_text(json.dumps({"sol": {"bytes": 1000, "commit": "a" * 40}}))
            assert fv.ready("sol")
            r = fv.request("sol")
            assert r["kind"] == "sol" and r["runner"].endswith("h3_fast_vae_run.py") and Path(r["code"]) == d
        finally:
            fv.CODE["files"] = real
    finally:
        fv.paths.HOME = old


def test_the_worker_and_engine_use_it():
    worker = (R / "backend" / "h3_video_worker.py").read_text()
    assert 'dec = req.get("decoder")' in worker and "frames = fast_decode(dec, zfile, work)" in worker
    eng = (R / "backend" / "engine.py").read_text()
    assert 'args.get("h3_decoder")' in eng and "h3_fast_vae.download(dec_kind" in eng and "decoder=decoder)" in eng
    assert '"decoder": decoder or None' in (R / "backend" / "h3_video_engine.py").read_text()
    html = (R / "app" / "renderer" / "index.html").read_text()
    assert "vid.h3dec = 'crisp'" in html and "vid.h3dec = 'sol'" in html
    assert 'h3_decoder: (this.sys.ram_gb || 0) >= 16' in (R / "app" / "renderer" / "video.js").read_text()

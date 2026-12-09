"""Hugging Face's “429 Too Many Requests” gets its own plain message (wait, or save a free token), not “check the
internet connection”."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_rate_limit_message():
    src = (ROOT / "backend" / "bee_backend.py").read_text()
    ns = {"os": __import__("os")}
    i, j = src.index("def RATE_LIMITED(text):"), src.index("def download_problem(e):")
    exec(src[i:j], ns)
    assert ns["RATE_LIMITED"]("HTTP Error 429 thrown while requesting GET https://huggingface.co/facefusion/x.onnx")
    assert ns["RATE_LIMITED"]("429 Client Error: Too Many Requests for url")
    assert not ns["RATE_LIMITED"]("Could not resolve host: huggingface.co")
    assert "Too many requests" not in ns["rate_limit_message"]() and "429" in ns["rate_limit_message"]()
    eng = (ROOT / "backend" / "engine.py").read_text()
    assert "Hugging Face is limiting downloads right now" in eng


def test_faceswap_download_progress_and_online_retry():
    import faceswap
    import net
    seen = []

    class P:
        def __init__(self, repo, label, mb, emit):
            seen.append((repo, label, mb))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    import sys
    import types
    fake = types.ModuleType("huggingface_hub")
    fake.hf_hub_download = lambda repo, file: f"/cache/{file}"
    old_mod, old_p = sys.modules.get("huggingface_hub"), net.hf_progress
    sys.modules["huggingface_hub"], net.hf_progress = fake, P
    try:
        assert faceswap._fetch("facefusion/models-3.0.0", "ghost_3_256.onnx", "GhostFace v3", 856, print) == "/cache/ghost_3_256.onnx"
    finally:
        net.hf_progress = old_p
        if old_mod is None:
            sys.modules.pop("huggingface_hub", None)
        else:
            sys.modules["huggingface_hub"] = old_mod
    assert seen == [("facefusion/models-3.0.0", "GhostFace v3", 856)]
    # an extra that isn't downloaded while the app is offline: raised (the job retries online), not skipped
    sw = faceswap.FaceSwapper.__new__(faceswap.FaceSwapper)
    sw.emit = lambda m: None
    was = net.is_online()
    net._online = False
    try:
        def boom():
            raise net.NeedsDownload("LocalEntryNotFoundError: cannot find the requested files in the local cache")
        try:
            sw._try("occlusion", boom)
            raised = False
        except net.NeedsDownload:
            raised = True
        assert raised
        assert sw._try("occlusion", lambda: (_ for _ in ()).throw(ValueError("bad shape"))) is None
    finally:
        net._online = was


def test_expression_result_is_not_tested_for_truth():
    src = (ROOT / "backend" / "faceswap.py").read_text()
    assert "float(expression)) or bgr" not in src and "if kept is not None:" in src


def test_dmg_built_from_the_folder():
    sh = (ROOT / "packaging" / "make_dmg.sh").read_text()
    assert '-srcfolder "$STAGE"' in sh and "the disk image was ejected while the app was copied" in sh

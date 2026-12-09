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

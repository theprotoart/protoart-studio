"""✨ More prompt writers for Macs with the memory: Qwen3.5 9B Defiant Fable (16 GB+, DavidAU's original shrunk to a
4-bit MLX copy here) and Qwen3.6 27B Fable Fusion (32 GB+, a ready 4-bit MLX copy), both pinned and Apache-2.0;
any model you run in Ollama on this Mac (e.g. eriktonon/qwen3.8-uncensored); and an H3 Image writing style. The
general writers get the same brief as the built-in writer (so Z-Image prompts keep its 6-part rules)."""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ollama_writer  # noqa: E402
import zengineer  # noqa: E402
from postprocess import prompt_enhance as pe  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def test_the_big_writers():
    m9, m27 = zengineer.MODELS["fable_9b"], zengineer.MODELS["fable_27b"]
    assert m9["min_ram"] == 16 and m27["min_ram"] == 32 and m27["ready_made"] and not m9.get("ready_made")
    assert len(m9["revision"]) == 40 and len(m27["revision"]) == 40 and m9["general"] and m27["general"]
    st = {s["id"]: s for s in zengineer.status()}
    assert st["fable_27b"]["keep_gb"] > 15 and "enough_ram" in st["fable_9b"]
    # a general writer gets the built-in brief; Z-Engineer keeps its own
    src = Path(zengineer.__file__).read_text()
    assert 'brief = system if (system and MODELS[mid].get("general")) else SYSTEM' in src
    assert 'repo_dir.name == "models--" + m["repo"].replace("/", "--")' in src  # only its own download is deleted


class _Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps({"models": [{"name": "eriktonon/qwen3.8-uncensored:latest", "size": 5.2e9}]}).encode()
        self.send_response(200); self.end_headers(); self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers["Content-Length"]); req = json.loads(self.rfile.read(n))
        assert req["messages"][0]["role"] == "system" and req["stream"] is False
        body = json.dumps({"message": {"content": "<think>hmm</think> A red fox stands in snow."}}).encode()
        self.send_response(200); self.end_headers(); self.wfile.write(body)


def test_ollama():
    srv = HTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    old = ollama_writer.URL
    ollama_writer.URL = f"http://127.0.0.1:{srv.server_port}"
    try:
        ms = ollama_writer.models()
        assert ms == [{"id": "ollama:eriktonon/qwen3.8-uncensored:latest", "name": "eriktonon/qwen3.8-uncensored:latest", "gb": 5.2}]
        assert ollama_writer.write(ms[0]["id"], pe.SYSTEM["zimage"], "a fox") == "A red fox stands in snow."
    finally:
        ollama_writer.URL = old
        srv.shutdown()
    ollama_writer.URL = "http://127.0.0.1:9"  # nothing there: no models, no error
    try:
        assert ollama_writer.models() == []
    finally:
        ollama_writer.URL = old


def test_h3_style_and_wiring():
    assert pe.style_for("h3") == "h3" and "original language" in pe.SYSTEM["h3"]
    e = (ROOT / "backend" / "engine.py").read_text()
    assert "elif writer.startswith(ollama_writer.PREFIX) and style in GENERAL:" in e and "system=pe.SYSTEM.get(style)" in e
    h = (ROOT / "app" / "renderer" / "index.html").read_text()
    assert "ollama pull eriktonon/qwen3.8-uncensored" in h and ':disabled="!z.enough_ram"' in h

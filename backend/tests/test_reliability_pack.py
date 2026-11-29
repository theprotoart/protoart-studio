"""1.6.34 reliability: the engine keeps listening after a bad message, errors in plain words, helpers stopped with it."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))


def test_reader_survives_a_bad_message():
    src = (ROOT / "backend" / "bee_backend.py").read_text()
    i = src.index("def reader():")
    body = src[i:i + 900]
    assert "_handle_line(line)" in body and "except Exception" in body and "friendly_error(e)" in body


def test_friendly_errors():
    import bee_backend as b
    assert "ran out of memory" in b.friendly_error(RuntimeError("MPS backend out of memory (MPS allocated: 9 GB)"))
    assert "drive is full" in b.friendly_error(OSError(28, "No space left on device"))
    assert "Backend log" in b.friendly_error(RuntimeError("weird thing"))
    assert "RuntimeError" not in b.friendly_error(RuntimeError("weird thing"))
    e = FileNotFoundError(2, "No such file or directory")
    e.filename = "/Volumes/X/model.safetensors"
    assert "model.safetensors" in b.friendly_error(e)


def test_engine_group_and_held_jobs():
    main = (ROOT / "app" / "main.js").read_text()
    assert "detached: true" in main and 'process.kill(-proc.pid, "SIGCONT")' in main
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    assert "const held = this.holdJobs();" in app and "${tail}" not in app
    i = app.index("async restartBackend()")
    assert "this.holdJobs()" in app[i:i + 300]

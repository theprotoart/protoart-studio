"""🌀 A picture stopped by macOS's GPU watchdog ("GPU Timeout Error") is tried once more in a fresh fast-engine worker,
with the same model loaded again; a second timeout is reported. Uses a stand-in worker (no MLX needed)."""
import json
import sys
import tempfile
import threading
from pathlib import Path

import mlx_engine

FAKE = r'''
import json, sys
from pathlib import Path
count = Path(sys.argv[1]) if len(sys.argv) > 1 else None
print(json.dumps({"type": "ready"}), flush=True)
for line in sys.stdin:
    m = json.loads(line)
    log = Path(COUNT)
    log.write_text(log.read_text() + m["cmd"] + "\n" if log.exists() else m["cmd"] + "\n")
    if m["cmd"] == "quit":
        break
    if m["cmd"] == "load":
        print(json.dumps({"type": "loaded"}), flush=True)
    elif m["cmd"] == "generate":
        fails = log.read_text().split().count("generate") <= FAILS
        if fails:
            print(json.dumps({"type": "error", "msg": "RuntimeError: [METAL] Command buffer execution failed: Caused GPU Timeout Error (00000002:kIOGPUCommandBufferCallbackErrorTimeout)."}), flush=True)
        else:
            print(json.dumps({"type": "done", "peak_gb": 1.0}), flush=True)
'''


def _engine(tmp, fails):
    log = Path(tmp) / "cmds.txt"
    script = Path(tmp) / "fake_worker.py"
    script.write_text(FAKE.replace("COUNT", repr(str(log))).replace("FAILS", str(fails)))
    events = []
    e = mlx_engine.MlxEngine(events.append, threading.Event(), threading.Event())
    e.python, e.worker_script = Path(sys.executable), script
    return e, log, events


def test_retried_once_after_a_gpu_timeout():
    with tempfile.TemporaryDirectory() as tmp:
        e, log, events = _engine(tmp, 1)
        e.request({"cmd": "load", "repo": "x"})
        ev = e.request({"cmd": "generate", "prompt": "p"})
        e.stop()
        assert ev.get("type") == "done"
        assert log.read_text().split() == ["load", "generate", "load", "generate", "quit"]
        assert any("GPU timeout" in str(x.get("msg", "")) for x in events)


def test_a_second_timeout_is_reported():
    with tempfile.TemporaryDirectory() as tmp:
        e, log, _ = _engine(tmp, 2)
        e.request({"cmd": "load", "repo": "x"})
        try:
            e.request({"cmd": "generate", "prompt": "p"})
            raise AssertionError("no error")
        except mlx_engine.GpuTimeout:
            pass
        finally:
            e.stop()


def test_hidden_picture_recipe():
    root = Path(__file__).resolve().parents[2]
    app = (root / "app" / "renderer" / "app.js").read_text()
    html = (root / "app" / "renderer" / "index.html").read_text()
    i = app.index('id: "tf_illusion"')
    rec = app[i:app.index("licence:", i)]
    assert "turn the image into [SCENE] while preserving the outlines and shapes of the original image" in rec  # its trigger words
    assert '"9b"' in rec and '"4b"' not in rec and "QRCodeMonster_000002750" in rec
    assert "illusionStrength()" in html and "form.tf.words.scene" in html
    assert 'files["4b"] || files["9b"]' in app  # a 9B-only LoRA (its 9B file when there's no 4B)
    assert 'rec.id === "tf_shape" && this.shp.exact' in app  # ✂ two steps are Fill a shape's only


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")

"""🖼 The Library's reads don't wait behind slow start-up commands (models, LoRAs… on external drives)."""
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_library_query_not_blocked():
    import bee_backend as bb
    out, done = [], threading.Event()
    real_quick, real_emit = bb.handle_quick, bb.emit

    def fake_quick(cmd, a):
        if cmd == "list_models":
            time.sleep(1.0)  # (a slow folder scan)
        return {"cmd": cmd}

    def fake_emit(m):
        out.append((time.time(), m))
        if m.get("id") == "q":
            done.set()
    bb.handle_quick, bb.emit = fake_quick, fake_emit
    try:
        t0 = time.time()  # (one reader thread, as in the app: the lines one after another)
        bb._handle_line(json.dumps({"id": "m", "cmd": "list_models"}))
        bb._handle_line(json.dumps({"id": "q", "cmd": "library_query", "args": {}}))
        assert done.wait(0.5), "library_query waited behind list_models"
        assert time.time() - t0 < 0.9
        for _ in range(30):
            if any(m.get("id") == "m" for _, m in out):
                break
            time.sleep(0.1)
        assert any(m.get("id") == "m" and m.get("data") == {"cmd": "list_models"} for _, m in out)
    finally:
        bb.handle_quick, bb.emit = real_quick, real_emit


def test_lane_members():
    import bee_backend as bb
    assert {"library_query", "thumbs_for_paths"} <= bb.LIB_QUICK
    assert {"list_models", "list_loras", "diffusionbee_info"} <= bb.SCAN_QUICK

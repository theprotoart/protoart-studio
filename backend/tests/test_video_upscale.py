"""🔍 Make a video bigger: frames out, through 🌱 SeedVR2 (here a stand-in worker that doubles each frame), back into a
video of the same length with its frame rate, saved to the Library as a video; and the length / memory limits."""
import os
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class _Lib:
    def __init__(self):
        self.added = []

    def add_image(self, path, settings, kind="generated", **kw):
        self.added.append((path, settings, kind))
        return {"id": 1, "path": path, "settings": settings, "kind": kind}


class _FakeMlx:
    def __init__(self):
        self.reqs = []

    def install(self):
        pass

    def stop(self):
        pass

    def request(self, msg, on_event=None, finish=None):
        import cv2
        self.reqs.append(msg)
        out = Path(msg["out_dir"])
        out.mkdir(parents=True, exist_ok=True)
        fs = sorted(Path(msg["frames_dir"]).glob("*.png"))
        for i, f in enumerate(fs):
            im = cv2.imread(str(f))
            cv2.imwrite(str(out / f.name), cv2.resize(im, (im.shape[1] * 2, im.shape[0] * 2)))
            on_event and on_event({"type": "progress", "step": i + 1, "steps": len(fs)})
        return {"type": "done"}


def _video(path, n=12, size=(64, 48), fps=12):
    import cv2
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not vw.isOpened():
        return False
    for i in range(n):
        f = np.zeros((size[1], size[0], 3), np.uint8)
        f[:, : (i * 5) % size[0]] = (40, 160, 220)
        vw.write(f)
    vw.release()
    return True


def test_seedvr2_video_roundtrip():
    import engine
    import paths
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        src = d / "clip.mp4"
        if not _video(src):
            return  # (no mp4 writer in this OpenCV)
        old = paths.IMAGES_DIR, paths.HOME
        paths.IMAGES_DIR, paths.HOME = d / "images", d
        (d / "tmp").mkdir()
        try:
            eng = engine.Engine.__new__(engine.Engine)
            events = []
            eng.emit = events.append
            eng.cancel_event, eng.pause_event = threading.Event(), threading.Event()
            eng.mlx = _FakeMlx()
            eng.library = _Lib()
            eng.unload = lambda: None
            eng.loaded_key = None
            rec = eng.video_upscale({"video": str(src), "upscaler": "seedvr2", "factor": 2})
            path, st, kind = eng.library.added[0]
            assert kind == "video" and st["width"] == 128 and st["height"] == 96 and st["frames"] == 12
            assert os.path.exists(st["video"]) and abs(st["fps"] - 12) < 0.5
            assert eng.mlx.reqs[0]["cmd"] == "seedvr2_frames" and eng.mlx.reqs[0]["size"] == "3b"
            assert any(e.get("type") == "progress" for e in events)
            assert not list((d / "tmp").glob("vidup_*"))  # (cleaned up)
            try:
                eng.video_upscale({"video": str(d / "missing.mp4"), "upscaler": "seedvr2"})
                assert False
            except engine.UserError:
                pass
            if 0 < engine.total_ram_gb() < 32:
                try:
                    eng.video_upscale({"video": str(src), "upscaler": "seedvr2_7b"})
                    assert False
                except engine.UserError as e:
                    assert "32 GB" in str(e)
        finally:
            paths.IMAGES_DIR, paths.HOME = old

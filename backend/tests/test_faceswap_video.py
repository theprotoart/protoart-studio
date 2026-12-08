"""🔁 Face swap on videos and many files at once (the NexFace idea, the app's own code): files sorted into pictures
and videos, frames made smaller when huge, checked every few seconds, a frame without a face kept, an explicit result
deleted, the sound kept beside the video."""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import faceswap_video as fv  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def _video(path, frames=12, size=(64, 48), fps=6):
    import cv2
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not vw.isOpened():
        return False
    for i in range(frames):
        vw.write(np.full((size[1], size[0], 3), i * 20, np.uint8))
    vw.release()
    return Path(path).exists() and Path(path).stat().st_size > 0


def test_sort_files():
    pics, vids, skipped = fv.sort_files(["a.JPG", "b.mov", "c.txt", "a.JPG", "d.mp4", "e.heic"])
    assert pics == ["a.JPG", "e.heic"] and vids == ["b.mov", "d.mp4"] and skipped == ["c.txt"]
    many = fv.sort_files([f"{i}.png" for i in range(fv.MAX_FILES + 3)])
    assert len(many[0]) == fv.MAX_FILES and len(many[2]) == 3


def test_sizes_and_checks():
    assert fv.work_size(1280, 720) == (1280, 720)
    w, h = fv.work_size(3840, 2160)
    assert (w, h) == (1920, 1080) and w % 2 == 0 and h % 2 == 0
    c = fv.check_frames(30, 200)
    assert 0 in c and 60 in c and 30 not in c and max(c) < 200


def test_swap_video_round_trip():
    from PIL import Image
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d) / "in.mp4", Path(d) / "out.mp4"
        if not _video(src):
            return  # (no video writer in this environment)
        seen, checked, prog = [], [], []

        def swap(pic):
            seen.append(pic.size)
            k = len(seen)
            return Image.new("RGB", pic.size, (255, 0, 0)), (0 if k % 3 == 0 else 1)  # every third frame: no face
        res = fv.swap_video(src, dst, swap, check=checked.append, on_frame=lambda a, b, f: prog.append(a))
        assert res["frames"] == 12 and res["swapped"] == 8 and dst.exists()
        assert seen[0] == (64, 48) and len(checked) == 1 and prog[-1] == 12  # 2 s at 6 fps: checked on frame 0 only

        def explicit(_pic):
            raise ValueError("explicit")
        try:
            fv.swap_video(src, dst, swap, check=explicit)
            assert False, "should stop"
        except ValueError:
            pass
        assert not dst.exists()  # an explicit result is deleted, never kept
        try:
            fv.swap_video(src, dst, swap, cancelled=lambda: True)
            assert False, "should stop"
        except KeyboardInterrupt:
            pass
        assert not dst.exists()


def test_too_long_or_unreadable():
    with tempfile.TemporaryDirectory() as d:
        bad = Path(d) / "x.mp4"
        bad.write_bytes(b"not a video")
        try:
            fv.probe(bad)
            assert False
        except fv.VideoSwapError:
            pass
        src = Path(d) / "in.mp4"
        if not _video(src):
            return
        old = fv.MAX_SECONDS
        fv.MAX_SECONDS = 1
        try:
            fv.swap_video(src, Path(d) / "o.mp4", lambda p: (p, 1))
            assert False
        except fv.VideoSwapError as e:
            assert "minutes" in str(e)
        finally:
            fv.MAX_SECONDS = old


def test_wired_up():
    eng = (ROOT / "backend" / "engine.py").read_text()
    bee = (ROOT / "backend" / "bee_backend.py").read_text()
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    assert "def faceswap_files(self, args)" in eng and "def _faceswap_video(" in eng
    assert 'check=lambda im: self._swap_safeguard(im, "Face swap")' in eng and 'if not args.get("consent")' in eng
    assert 'if kind == "faceswap_files":' in bee and '"faceswap_files",' in bee
    assert 'runJob("faceswap_files"' in app and "swapFilesRun" in html and "onSwapFiles" in html

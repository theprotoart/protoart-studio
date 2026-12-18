"""🔬 Compare with fast-engine models keeps their pictures; 📂 a recent folder scan is given at once."""
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_keep_from_records():
    from PIL import Image
    import engine
    d = Path(tempfile.mkdtemp())
    p = d / "a.png"
    Image.new("RGB", (8, 8), "red").save(p)
    keep = []
    recs = [{"path": str(p)}, {"path": str(d / "gone.png")}, {"path": str(d / "clip.mp4")}]
    assert engine.Engine._keep_from(keep, recs) is recs
    assert len(keep) == 1 and keep[0].size == (8, 8)
    assert engine.Engine._keep_from(None, recs) is recs


def test_fast_paths_keep():
    src = (Path(__file__).resolve().parents[1] / "engine.py").read_text()
    for f in ("_generate_mlx", "_generate_moss", "_generate_h3", "_generate_anima"):
        assert f"self._keep_from(keep, self.{f}(" in src


def test_stale_scan_given_at_once():
    import model_hub as mh
    calls = []

    def slow():
        calls.append(1)
        time.sleep(0.5)
        return [{"id": "x"}]
    real, dirs, res = mh._scan_dirs, list(mh.MODEL_DIRS), dict(mh._dirs_result)
    try:
        mh._scan_dirs = slow
        key = tuple(mh.MODEL_DIRS)
        mh._dirs_result.update(key=key, at=time.time() - 60, found=[{"id": "old"}])
        t0 = time.time()
        assert mh.scan_model_dirs() == [{"id": "old"}]
        assert time.time() - t0 < 0.2
        for _ in range(20):
            if mh._dirs_result["found"] == [{"id": "x"}]:
                break
            time.sleep(0.1)
        assert mh._dirs_result["found"] == [{"id": "x"}] and len(calls) == 1
        mh._dirs_result["at"] = 0  # (reset: a full scan, waited for)
        assert mh.scan_model_dirs() == [{"id": "x"}] and len(calls) == 2
    finally:
        mh._scan_dirs = real
        mh._dirs_result.clear()
        mh._dirs_result.update(res)

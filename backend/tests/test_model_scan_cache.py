"""⚡ The model folder scan keeps what it found on disk: an unchanged checkpoint isn't opened again next run."""
import importlib
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_round_trip():
    old = os.environ.get("PROTOART_HOME")
    os.environ["PROTOART_HOME"] = tempfile.mkdtemp()
    try:
        import paths
        importlib.reload(paths)
        import model_hub
        mh = importlib.reload(model_hub)
        mh._scan_cache[("/x/model.safetensors", 12.5, 4_000_000_000)] = {"id": "local:/x/model.safetensors", "family": "sdxl"}
        mh._SCAN_DISK.update(loaded=True, dirty=True)
        mh._scan_disk_save()
        assert (Path(paths.HOME) / "model_scan_cache.json").is_file()
        mh = importlib.reload(model_hub)  # (a new run)
        assert not mh._scan_cache
        mh._scan_disk_load()
        assert mh._scan_cache[("/x/model.safetensors", 12.5, 4_000_000_000)]["family"] == "sdxl"
    finally:
        if old is None:
            os.environ.pop("PROTOART_HOME", None)
        else:
            os.environ["PROTOART_HOME"] = old
        import paths as p2
        importlib.reload(p2)
        import model_hub as m2
        importlib.reload(m2)


def test_friendly_shape_error():
    import bee_backend
    m = bee_backend.friendly_error(RuntimeError("mat1 and mat2 shapes cannot be multiplied (4096x3072 and 4096x4096)"))
    assert "doesn't fit this model" in m

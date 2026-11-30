"""🧠 memory.make_room: a Tools job on a small Mac stops the engines it doesn't use, only when memory is short."""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import memory  # noqa: E402


class Worker:
    def __init__(self):
        self.proc = types.SimpleNamespace(poll=lambda: None)
        self.stopped = False

    def stop(self):
        self.stopped = True
        self.proc = None


class Eng:
    def __init__(self):
        self.mlx, self.sdxl_mlx, self.moss = Worker(), None, Worker()
        self.pipe = object()
        self.unloaded = False

    def unload(self, keep_mlx=False, keep_sdxl=False):
        self.unloaded = True
        self.pipe = None


def test_stops_the_biggest_first_until_there_is_room():
    e = Eng()
    frees = iter([3.0])  # after stopping the fast engine: 3 GB free
    out = memory.make_room(e, "heal", free_gb=lambda: next(frees, 3.0) if e.mlx.stopped else 0.8, total_gb=8, settle=0)
    assert out == ["the fast engine's model"] and e.mlx.stopped and not e.moss.stopped and not e.unloaded


def test_nothing_when_there_is_room_or_a_big_mac_or_not_a_tools_job():
    for kw in (dict(free_gb=lambda: 5.0, total_gb=8), dict(free_gb=lambda: 0.5, total_gb=32)):
        e = Eng()
        assert memory.make_room(e, "heal", settle=0, **kw) == [] and not e.mlx.stopped
    e = Eng()
    assert memory.make_room(e, "generate", free_gb=lambda: 0.1, total_gb=8, settle=0) == []  # engines decide there


def test_the_image_model_goes_only_for_jobs_that_never_use_it():
    e = Eng()
    out = memory.make_room(e, "heal", free_gb=lambda: 0.5, total_gb=8, settle=0)
    assert e.mlx.stopped and e.moss.stopped and e.unloaded and out[-1] == "the Create image model"
    e = Eng()
    memory.make_room(e, "postprocess", free_gb=lambda: 0.5, total_gb=8, settle=0)
    assert not e.unloaded  # upscaling can use the image model


def test_report_says_so():
    import jobclock
    r = {"total": 30, "draw": 20, "load": 0, "other": 10, "per_step": 1, "engine": "mlx", "swap_mb": 0,
         "freed": ["the fast engine's model"]}
    assert "Made room first: stopped the fast engine's model" in jobclock.summary(r)


def test_the_size_that_fits():
    r = lambda w, h, swap: {"model": "m", "kind": "generate", "width": w, "height": h, "swap_mb": swap}  # noqa: E731
    assert memory.fits_px("m", ram=8, history=[]) == 1_100_000                      # nothing measured: the default
    assert memory.fits_px("m", "edit_words", ram=8, history=[]) == 600_000
    assert memory.fits_px("m", ram=64, history=[]) == 16_800_000
    hist = [r(1024, 1024, 0), r(1152, 1344, 2000), r(896, 896, 10)]
    assert memory.fits_px("m", ram=8, history=hist) == 1024 * 1024                # biggest that didn't swap
    assert memory.fits_px("m", ram=8, history=[r(1024, 1024, 900)]) == int(1024 * 1024 * 0.6)
    assert memory.fits_px("m", ram=8, history=[r(1536, 1024, 0)]) == 1536 * 1024  # learned: bigger is fine here
    assert memory.fits_px("other", ram=8, history=hist) == 1_100_000

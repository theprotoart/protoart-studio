"""A getting-ready (preload) load never holds up a real job on a small Mac."""
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bee_backend as bb  # noqa: E402


class _Eng:
    def __init__(self):
        self.cancel_event = threading.Event()


def _run(ram, model, preload=False, running_model="sdxl_int8"):
    q = bb.JobQueue()
    q.running = {"id": "p", "cmd": "preload", "model": running_model, "args": {}, "label": "getting ready"}
    q._broadcast = lambda: None
    eng, old_eng, old_ram = _Eng(), bb._engine, bb._ram_gb
    bb._engine, bb._ram_gb = eng, (lambda: ram)
    try:
        q.make_way(model, preload=preload)
    finally:
        bb._engine, bb._ram_gb = old_eng, old_ram
    return eng.cancel_event.is_set()


def test_job_without_a_model_stops_a_preload_on_8gb():
    assert _run(8.0, None)


def test_job_without_a_model_lets_it_finish_on_big_macs():
    assert not _run(32.0, None)


def test_other_model_stops_it_same_model_doesnt():
    assert _run(32.0, "flux2_klein9b_mlx_q4")
    assert not _run(8.0, "sdxl_int8")


def test_a_new_preload_never_stops_the_running_one():
    assert not _run(8.0, None, preload=True)
    assert not _run(8.0, "other", preload=True)


def test_failed_fast_preload_does_not_fall_back_to_pytorch():
    src = (Path(__file__).resolve().parents[1] / "engine.py").read_text()
    assert 'return "failed"' in src
    assert 'if fast == "failed":' in src

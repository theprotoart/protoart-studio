"""⏱ Where a job's time went (jobclock): loading vs drawing vs the rest, memory running out, the 🐌 reason."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jobclock  # noqa: E402
import paths  # noqa: E402

VM = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               12345.
Swapins:                                 100000.
Swapouts:                                 {}.
"""


def _run(home):
    old = paths.HOME
    paths.HOME = Path(home)
    try:
        jobclock.start(7, "generate", {"model": "flux3_klein_mlx_q4", "width": 1024, "height": 1024}, now=0.0,
                       vm=jobclock.parse_vm_stat(VM.format(1000)))
        jobclock.note({"type": "job_engine", "engine": "mlx"}, now=1)
        jobclock.loading(20.0, "flux3")                      # 20 s loading
        for i in range(1, 17):                               # 16 steps, 10 s each, first one reported at 32 s
            jobclock.note({"type": "progress", "step": i, "steps": 16}, now=22 + 10 * i)
        jobclock.note({"type": "image", "record": {"id": 42}}, now=185)
        rep = jobclock.finish(now=190.0, vm=jobclock.parse_vm_stat(VM.format(1000 + 64 * 1024)))  # 1 GB swapped
        line = json.loads((Path(home) / "logs" / "speed.jsonl").read_text().splitlines()[-1])
        found = jobclock.for_record(42)
    finally:
        paths.HOME = old
    return rep, line, found


def test_report():
    with tempfile.TemporaryDirectory() as home:
        rep, line, found = _run(home)
    assert rep["total"] == 190 and rep["load"] == 20
    assert rep["per_step"] == 10 and rep["steps"] == 16 and rep["draw"] == 160   # the untimed first step guessed
    assert rep["other"] == 10 and rep["swap_mb"] == 1024 and rep["engine"] == "mlx"
    s = rep["summary"]
    assert s.startswith("Done in 3 min 10 s · drawing 2 min 40 s, 10 s a step · loading 20 s")
    assert "Memory was full" in s and "1.0 GB" in s
    assert line["records"] == [42] and "summary" not in line
    assert found and found["job"] == 7 and found["summary"] == s


def test_slow_engine_says_why_and_nothing_runs_without_a_job():
    jobclock.note({"type": "progress", "step": 1, "steps": 4})     # no job: ignored
    assert jobclock.finish() is None
    r = {"total": 100, "draw": 90, "load": 0, "other": 10, "per_step": 3, "engine": "torch",
         "why_slow": "uses regions", "swap_mb": 0}
    assert jobclock.summary(r).endswith("🐌 Standard engine: uses regions")
    assert jobclock.parse_vm_stat("nothing") is None


def test_wired_in():
    root = Path(__file__).resolve().parents[1]
    b = (root / "bee_backend.py").read_text()
    assert "jobclock.start(mid, kind, a)" in b and 'type="job_report"' in b and 'cmd == "speed_report"' in b
    e = (root / "engine.py").read_text()
    assert "jobclock.note(msg)" in e and e.count("jobclock.loading(") >= 2 and '"why": why' in e
    assert "jobclock.loading(" in (root / "mlx_engine.py").read_text()
    for w in ("mlx_worker.py", "sdxl_mlx_worker.py"):
        assert '"peak_gb": _peak_gb()' in (root / w).read_text()
    h = (root.parent / "app" / "renderer" / "index.html").read_text()
    assert "detailSpeed?.summary" in h


def test_only_picture_jobs():
    jobclock.start(1, "model_download", {}, now=0, vm=None)
    jobclock.note({"type": "progress", "step": 5, "steps": 100}, now=1)
    assert jobclock.finish(now=50) is None


def test_estimate_before_it_starts():
    h = [{"model": "m", "kind": "generate", "width": 1024, "height": 1024, "total": t, "swap_mb": sw}
         for t, sw in ((100, 0), (120, 0), (300, 900))]
    e = jobclock.estimate("m", "generate", 1024, 1024, history=h)
    assert e["seconds"] == 120 and e["runs"] == 3 and not e["swapped"] and e["text"] == "about 2 min on this Mac last time"
    assert jobclock.estimate("m", "generate", 512, 512, history=h) is None        # nothing that size yet
    h2 = h + [dict(h[2]), dict(h[2])]
    assert jobclock.estimate("m", "generate", 1024, 1024, history=h2)["swapped"]


def test_create_says_it_before():
    root = Path(__file__).resolve().parents[1]
    assert 'cmd == "estimate"' in (root / "bee_backend.py").read_text()
    assert "createEta.text" in (root.parent / "app" / "renderer" / "index.html").read_text()


def test_time_left_never_sits_frozen():
    """A step taking longer than the ones before (MOSS-Image's quick first steps) raises the time left instead of the
    clock sitting near zero for minutes."""
    a = (Path(__file__).resolve().parents[2] / "app" / "renderer" / "app.js").read_text()
    assert "const pace = Math.max(perStep, since / every);" in a and "stepsLeft * pace - since" in a


def test_steps_reported_in_jumps_are_timed_one_by_one():
    """Some work reports every few steps (a file conversion every 16 parts): the time of one step is the time between
    reports divided by how many steps it moved, so 462 parts reported 16 at a time aren't counted as 462 reports
    ("37 min left" for a conversion that took about 3)."""
    a = (Path(__file__).resolve().parents[2] / "app" / "renderer" / "app.js").read_text()
    assert "const moved = Math.max(1, (m.step || 0) - (t.lastStep || 0));" in a
    assert "t.stepTimes.push((nowMs - t.lastAt) / moved);" in a

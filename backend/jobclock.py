"""⏱ Where a job's time went: loading, drawing, the rest, and whether the Mac ran out of memory.

One heavy job runs at a time (the queue), so there is one clock. The engine feeds it the events it already sends
(progress, job_engine, image) and the load times it already measures; at the end it makes a short report in plain
words for the app (job_report) and keeps a line per job in logs/speed.jsonl, so slow spots can be found from facts.
"""
import json
import subprocess
import sys
import threading
import time

import paths

_lock = threading.Lock()
_cur = None
KEEP_LINES = 2000
# the jobs that make pictures (a download's or a training's progress isn't "drawing")
PICTURE_KINDS = {"steppe_upscale", "generate", "edit_words", "heal", "peel", "postprocess", "faceswap", "tiled_upscale",
                 "detail_upscale", "relight", "harmonize", "interrogate", "enhance_prompt"}


def _vm():
    """macOS's count of pages written to swap so far, and the page size (None elsewhere or on failure)."""
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=3).stdout
    except Exception:  # noqa: BLE001
        return None
    return parse_vm_stat(out)


def parse_vm_stat(out):
    page = 4096
    swapouts = None
    for line in (out or "").splitlines():
        if "page size of" in line:
            try:
                page = int(line.split("page size of")[1].split()[0])
            except (ValueError, IndexError):
                pass
        elif line.startswith("Swapouts:"):
            try:
                swapouts = int(line.split(":")[1].strip().rstrip("."))
            except ValueError:
                pass
    return None if swapouts is None else (swapouts, page)


def start(job_id, kind, args=None, now=None, vm=None):
    global _cur
    a = args or {}
    if kind not in PICTURE_KINDS:
        with _lock:
            _cur = None
        return
    with _lock:
        _cur = {"job": job_id, "kind": kind, "model": a.get("model") or a.get("edit_model"),
                "width": a.get("width"), "height": a.get("height"),
                "t0": now if now is not None else time.time(), "vm0": vm if vm is not None else _vm(),
                "load": 0.0, "loads": [], "draw": 0.0, "steps": 0, "phases": 0, "last": None,
                "engine": None, "why_slow": None, "records": [], "peak_gb": None, "freed": []}


def note(msg, now=None):
    """Called with every event the engine sends while a job runs."""
    c = _cur
    if c is None or not isinstance(msg, dict):
        return
    t = now if now is not None else time.time()
    typ = msg.get("type")
    with _lock:
        if typ == "progress" and msg.get("step") is not None:
            step = int(msg.get("step") or 0)
            last = c["last"]
            if last is not None and step > last[1] and (msg.get("steps") == last[2]):
                c["draw"] += t - last[0]
                c["steps"] += step - last[1]
            else:
                c["phases"] += 1  # a new run of steps (the first step of it isn't timed: guessed at the end)
            c["last"] = (t, step, msg.get("steps"))
        elif typ == "job_engine":
            c["engine"] = msg.get("engine") or c["engine"]
            if msg.get("why"):
                c["why_slow"] = msg["why"]
        elif typ == "image":
            rec = msg.get("record") or {}
            if isinstance(rec, dict) and rec.get("id") is not None:
                c["records"].append(rec["id"])
        elif typ == "job_model" and msg.get("model"):  # the model that really drew it (Edit with words picks its own)
            c["model"] = msg["model"]
        elif typ == "drawn_size" and msg.get("width"):  # 📐 drawn smaller than asked (then made bigger)
            c["width"], c["height"] = int(msg["width"]), int(msg["height"])
        elif typ == "memory" and msg.get("freed"):
            c["freed"] += list(msg["freed"])
        elif typ == "peak_memory" and msg.get("gb"):
            c["peak_gb"] = max(c["peak_gb"] or 0.0, float(msg["gb"]))


def loading(seconds, what=""):
    """A model (or part of one) was loaded for this job."""
    c = _cur
    if c is None:
        return
    with _lock:
        c["load"] += max(0.0, float(seconds))
        c["loads"].append([str(what)[:80], round(float(seconds), 1)])


def finish(ok=True, now=None, vm=None):
    """End the job's clock: the report (or None when nothing was timed)."""
    global _cur
    with _lock:
        c, _cur = _cur, None
    if c is None:
        return None
    t = now if now is not None else time.time()
    total = t - c["t0"]
    per_step = c["draw"] / c["steps"] if c["steps"] else None
    draw = c["draw"] + (per_step or 0.0) * c["phases"]  # each run's untimed first step, at the usual pace
    draw = min(draw, max(0.0, total - c["load"]))
    swap_mb = None
    v0, v1 = c["vm0"], (vm if vm is not None else _vm())
    if v0 and v1:
        swap_mb = round(max(0, v1[0] - v0[0]) * v1[1] / 2**20)
    rep = {"job": c["job"], "kind": c["kind"], "model": c["model"], "ok": bool(ok),
           "total": round(total, 1), "load": round(c["load"], 1), "draw": round(draw, 1),
           "other": round(max(0.0, total - c["load"] - draw), 1),
           "steps": c["steps"] + c["phases"], "per_step": round(per_step, 2) if per_step else None,
           "engine": c["engine"], "why_slow": c["why_slow"], "swap_mb": swap_mb, "peak_gb": c["peak_gb"],
           "width": c["width"], "height": c["height"], "records": c["records"], "loads": c["loads"],
           "freed": c["freed"],
           "at": round(t)}
    rep["summary"] = summary(rep)
    _save(rep)
    return rep


def _dur(s):
    s = int(round(s or 0))
    if s < 60:
        return f"{s} s"
    m, s = divmod(s, 60)
    return f"{m} min {s} s" if s else f"{m} min"


def summary(r):
    """The report in a few plain words."""
    if not r.get("total"):
        return ""
    parts = [f"Done in {_dur(r['total'])}"]
    if r.get("draw") and r["draw"] >= 1:
        each = f", {r['per_step']:.0f} s a step" if r.get("per_step") and r["per_step"] >= 2 else ""
        parts.append(f"drawing {_dur(r['draw'])}{each}")
    if r.get("load") and r["load"] >= 3:
        parts.append(f"loading {_dur(r['load'])}")
    if r.get("other") and r["other"] >= 5 and r["other"] > 0.15 * r["total"]:
        parts.append(f"other work {_dur(r['other'])}")
    out = " · ".join(parts)
    if (r.get("swap_mb") or 0) >= 500:
        out += (f". Memory was full: macOS moved {r['swap_mb'] / 1024:.1f} GB to disk, which slows every step "
                "(a smaller size, or closing other apps, helps)")
    if r.get("freed"):
        out += ". Made room first: stopped " + ", ".join(r["freed"])
    if r.get("engine") == "torch":
        out += ". 🐌 Standard engine" + (f": {r['why_slow']}" if r.get("why_slow") else "")
    return out


def _save(rep):
    try:
        f = paths.HOME / "logs" / "speed.jsonl"
        f.parent.mkdir(parents=True, exist_ok=True)
        with open(f, "a") as fh:
            fh.write(json.dumps({k: v for k, v in rep.items() if k != "summary"}) + "\n")
        if f.stat().st_size > 1_500_000:  # keep the newest lines
            lines = f.read_text().splitlines()[-KEEP_LINES:]
            f.write_text("\n".join(lines) + "\n")
    except Exception as e:  # noqa: BLE001  never let the clock break a job
        print("[jobclock] couldn't save:", e, file=sys.stderr, flush=True)


def for_record(record_id):
    """The report of the job that made this picture (newest first), or None."""
    try:
        lines = (paths.HOME / "logs" / "speed.jsonl").read_text().splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if record_id in (r.get("records") or []):
            r["summary"] = summary(r)
            return r
    return None


def estimate(model, kind, width, height, history=None):
    """⏱ How long a picture like this took on this Mac before: the middle of the last (up to 5) similar jobs (same
    model and kind, within a quarter of the size), with whether memory ran out. None when there's nothing like it."""
    import statistics
    if history is None:
        try:
            lines = (paths.HOME / "logs" / "speed.jsonl").read_text().splitlines()[-KEEP_LINES:]
        except OSError:
            return None
        history = []
        for line in lines:
            try:
                history.append(json.loads(line))
            except ValueError:
                pass
    px = int(width or 0) * int(height or 0)
    if not px:
        return None
    like = [r for r in history if r.get("model") == model and r.get("kind") == kind and r.get("ok", True)
            and r.get("width") and r.get("height") and r.get("total")
            and abs(int(r["width"]) * int(r["height"]) - px) <= 0.25 * px]
    if not like:
        return None
    like = like[-5:]
    secs = statistics.median(r["total"] for r in like)
    swapped = sum(1 for r in like if (r.get("swap_mb") or 0) >= 500) * 2 > len(like)
    return {"seconds": round(secs), "runs": len(like), "swapped": swapped,
            "text": f"about {_dur(secs)} on this Mac last time" + (" (memory ran out: a smaller size is much quicker)" if swapped else "")}

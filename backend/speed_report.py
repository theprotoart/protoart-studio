"""📊 My speeds: this Mac's typical time per picture, by model and size, from the line the app keeps for every job
(logs/speed.jsonl, jobclock.py), as a table for the app and as text to paste on Discord."""
import json
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

KINDS = {"generate": "", "edit_words": "Edit "}
MIN_IMAGES = 2


def chip():
    """'Apple M1', 'Apple M5 Pro'… ('' elsewhere or on failure)."""
    if sys.platform != "darwin":
        return ""
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                              timeout=3).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def model_name(model, labels):
    """A model's short name: the app's own label up to its first ' · ', or a file's name without its folder."""
    m = str(model or "")
    if m in labels:
        return labels[m].split(" · ")[0].strip()
    if ":" in m:
        return re.sub(r"\.(safetensors|ckpt|gguf)$", "", Path(m.split(":", 1)[1]).name, flags=re.I)
    return m


def report(lines, labels=None, ram_gb=0, chip_name=""):
    """{"mac", "models": [{"name", "rows": [{"use", "minutes", "images"}]}], "text"} from speed.jsonl's lines."""
    labels = labels or {}
    per = defaultdict(list)
    for line in lines:
        try:
            r = json.loads(line)
        except ValueError:
            continue
        kind, model = r.get("kind"), str(r.get("model") or "")
        if kind not in KINDS or not r.get("ok", True) or not r.get("total") or not r.get("width") or model.startswith("reader:"):
            continue
        n = len(r.get("records") or [])  # pictures it made (a job stopped before its first picture made none)
        if not n:
            continue
        per[(model_name(model, labels), f"{KINDS[kind]}{r['width']}×{r['height']}")] += [float(r["total"]) / n] * n
    models = defaultdict(list)
    for (name, use), secs in per.items():
        if len(secs) >= MIN_IMAGES:
            models[name].append({"use": use, "minutes": round(statistics.median(secs) / 60, 1), "images": len(secs)})
    out = []
    for name, rows in models.items():
        rows.sort(key=lambda x: -x["images"])
        out.append({"name": name, "rows": rows[:8], "images": sum(x["images"] for x in rows)})
    out.sort(key=lambda m: -m["images"])
    out = out[:12]
    mac = ", ".join(x for x in (chip_name, f"{ram_gb:g} GB" if ram_gb else "") if x)
    return {"mac": mac, "models": out, "text": text(mac, out)}


def text(mac, models):
    """The table as a Discord message (a code block keeps the columns straight)."""
    lines = ["**Protoart Studio: typical time per image**", f"Mac {mac}" if mac else "", "```",
             f"{'MODEL / SIZE':<34}{'MIN':>6}{'IMAGES':>9}", "-" * 49]
    for m in models:
        lines.append(m["name"][:49])
        for r in m["rows"]:
            lines.append(f"  {r['use']:<32}{r['minutes']:>6.1f}{r['images']:>9}")
        lines.append("")
    if lines[-1] == "":
        lines.pop()
    lines.append("```")
    return "\n".join(l for l in lines if l is not None)


def mine(labels=None, ram_gb=0):
    import paths
    try:
        lines = (paths.HOME / "logs" / "speed.jsonl").read_text().splitlines()[-2000:]
    except OSError:
        lines = []
    return report(lines, labels, ram_gb, chip())

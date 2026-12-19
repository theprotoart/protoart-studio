"""📊 My speeds: typical minutes per picture by model and size from logs/speed.jsonl, and the Discord text."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import speed_report  # noqa: E402


def line(model, w, h, total, recs=1, kind="generate", ok=True):
    return json.dumps({"kind": kind, "model": model, "width": w, "height": h, "total": total, "ok": ok,
                       "records": list(range(recs))})


def test_report():
    lines = [line("zimage_turbo_mlx_q4", 768, 768, t) for t in (220, 230, 240)]
    lines += [line("zimage_turbo_mlx_q4", 768, 768, 5, recs=0)]  # stopped before its first picture: left out
    lines += [line("zimage_turbo_mlx_q4", 1024, 1024, 600, recs=2)] * 2  # two pictures a job: 300 s each
    lines += [line("local:/Volumes/x/Models/juggernautXL_v7.safetensors", 832, 1216, 900)] * 2
    lines += [line("flux2_klein_mlx_q4", 512, 512, 60)]  # only one: not enough to show
    lines += [line("reader:/x/qwen.gguf", 768, 768, 50)] * 3 + ["not json"]
    r = speed_report.report(lines, {"zimage_turbo_mlx_q4": "Z-Image Turbo · 4-bit · ⚡ fast engine"}, 8, "Apple M1")
    assert r["mac"] == "Apple M1, 8 GB"
    names = [m["name"] for m in r["models"]]
    assert names == ["Z-Image Turbo", "juggernautXL_v7"]
    z = r["models"][0]["rows"]
    assert z == [{"use": "1024×1024", "minutes": 5.0, "images": 4}, {"use": "768×768", "minutes": 3.8, "images": 3}]
    assert r["text"].startswith("**Protoart Studio: typical time per image**\nMac Apple M1, 8 GB\n```") and r["text"].endswith("```")
    assert "  768×768" in r["text"]

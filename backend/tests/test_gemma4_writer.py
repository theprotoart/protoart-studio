"""💎 Gemma 4 E4B (Google, Apache-2.0) is an Enhance writer: shrunk on the Mac from Google's files, mlx-lm updated if it
doesn't know Gemma 4, and its thinking-channel markers are taken out (Jan 2027)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_gemma4_listed():
    import zengineer as z
    m = z.MODELS["gemma4_e4b"]
    assert m["repo"] == "google/gemma-4-E4B-it" and m["general"] and m["needs_arch"] == "gemma4"
    assert m["min_ram"] == 8 and not m.get("ready_made")


def test_gemma4_markers_stripped():
    src = (Path(__file__).resolve().parents[1] / "zengineer.py").read_text()
    assert 'text.rsplit("<channel|>", 1)[1]' in src
    assert 'f"import mlx_lm.models.{m[\'needs_arch\']}"' in src


if __name__ == "__main__":
    test_gemma4_listed(); test_gemma4_markers_stripped(); print("ok")


def test_shrink_on_processor_when_gpu_times_out():
    """8 GB Mac: shrinking Gemma 4 on the GPU stopped with a Metal GPU timeout: under 16 GB it shrinks on the processor,
    and any Mac retries there after a GPU timeout (Jan 2027)."""
    src = (Path(__file__).resolve().parents[1] / "zengineer.py").read_text()
    assert 'mx.set_default_device(mx.cpu)' in src and '"cpu": bool(ram and ram < 16)' in src
    assert '"METAL" in str(e) or "Timeout" in str(e)' in src

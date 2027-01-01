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


def test_gemma_runs_as_gguf_under_16gb():
    """8 GB Mac: Gemma 4 E4B's 5.6 GB per-layer embedding is over Metal's 4 GB buffer limit ("[metal::malloc]"), so
    under 16 GB it runs through llama.cpp from ggml-org's own GGUF (picked from the repo's file list, SHA-256 checked),
    and can't learn a style there (Jan 2027)."""
    import dory_llama as dl
    import zengineer as z
    entries = [{"type": "file", "path": "gemma-4-E4B-it-BF16.gguf", "lfs": {"oid": "a" * 64, "size": 15}},
               {"type": "file", "path": "mmproj-gemma-4-E4B-it-Q4_0.gguf", "lfs": {"oid": "b" * 64, "size": 1}},
               {"type": "file", "path": "gemma-4-E4B-it-MTP-Q4_0.gguf", "lfs": {"oid": "c" * 64, "size": 1}},
               {"type": "file", "path": "gemma-4-E4B-it-Q4_0.gguf", "lfs": {"oid": "d" * 64, "size": 4590000000}}]
    assert dl._gemma_pick(entries) == {"file": "gemma-4-E4B-it-Q4_0.gguf", "size": 4590000000, "sha256": "d" * 64}
    old = z._ram_gb
    try:
        z._ram_gb = lambda: 8.6
        assert z._llama("gemma4_e4b") and z._gemma_gguf("gemma4_e4b") and z._sizes("gemma4_e4b") == (4.6, 4.6)
        st = {x["id"]: x for x in z.status()}
        assert not st["gemma4_e4b"]["style_ok"] and z._llama("dory_4b") and not z._gemma_gguf("dory_4b")
        z._ram_gb = lambda: 17.2
        assert not z._llama("gemma4_e4b") and {x["id"]: x for x in z.status()}["gemma4_e4b"]["style_ok"]
    finally:
        z._ram_gb = old

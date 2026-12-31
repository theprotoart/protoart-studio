"""✨ Enhance → Dory 1.0 4B (experimental): listed with the other writers, NVIDIA's pinned files, a server only on this
Mac, and only the paragraph kept."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_listed_as_a_writer():
    import zengineer
    m = zengineer.MODELS["dory_4b"]
    assert m["runtime"] == "llama" and m["general"] and m["min_ram"] == 8
    assert any(r["id"] == "dory_4b" for r in zengineer.status())


def test_pinned_and_checked():
    import dory_llama as d
    assert len(d.COMMIT) == 40 and len(d.GGUF_SHA256) == 64 and d.GGUF_SIZE == 3_673_288_864
    src = Path(d.__file__).read_text()
    assert '"--host", "127.0.0.1"' in src and "-DLLAMA_CURL=OFF" in src and 'f"dory.num_loops=int:{LOOPS}"' in src
    assert '".." in Path(m.name).parts' in src  # (the source archive can't write outside its folder)


def test_only_the_paragraph():
    import dory_llama as d
    assert d.clean("<think>plan</think>\n  A red fox   in snow. ") == "A red fox in snow."
    assert d.clean('"A lighthouse at dusk."') == "A lighthouse at dusk."


def test_not_set_up_says_so():
    import zengineer
    if zengineer.ready("dory_4b"):
        return
    try:
        zengineer.write("dory_4b", "a fox", "square")
        assert False
    except zengineer.ZengError as e:
        assert "isn't set up" in str(e)


def test_writer_picker_in_the_enhance_panel():
    """Create's ✨ Enhance panel says which model writes and lets you pick one there, Dory included (Mac: "I don't see
    Dory under enhance"); its text keeps clear of the panel's corner screws."""
    r = Path(__file__).resolve().parents[2] / "app" / "renderer"
    html = (r / "index.html").read_text()
    assert 'class="enh-writer"' in html and '@change="enhWriterPick($event.target.value)"' in html
    assert "padding: 10px 22px 12px" in (r / "style.css").read_text()

"""Picture reader (Qwen3.5 through mlx-vlm): pinned model, answer clean-up, and the face model default."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vlm  # noqa: E402


class VlmTests(unittest.TestCase):
    def test_pinned(self):
        self.assertEqual(len(vlm.REVISION), 40)
        self.assertTrue(vlm.SPEC.startswith("mlx-vlm=="))

    def test_clean(self):
        self.assertEqual(vlm.clean('<think>\n\n</think>\n\n"A red fox\nin snow."'), "A red fox in snow.")
        self.assertEqual(vlm.clean("Prompt: A cat on a sofa."), "A cat on a sofa.")

    def test_prompts(self):
        self.assertIn("natural", vlm.STYLES)
        self.assertIn("short", vlm.STYLES)


class FaceDefaultTests(unittest.TestCase):
    def test_codeformer_default(self):
        try:
            from postprocess.face_restore import model_key
        except Exception as e:
            self.skipTest(str(e))
        self.assertEqual(model_key(None), "codeformer")
        self.assertEqual(model_key("restoreformer"), "restoreformer")
        self.assertEqual(model_key("CodeFormer"), "codeformer")



class EnhanceStyleTests(unittest.TestCase):
    def test_styles(self):
        from postprocess.prompt_enhance import style_for, SYSTEM, EXAMPLES
        self.assertEqual(style_for("sd15"), "tags")
        self.assertEqual(style_for("sdxl"), "tags")
        self.assertEqual(style_for("flux2"), "natural")
        self.assertEqual(style_for("edit"), "edit")
        for s in ("tags", "natural", "edit"):
            self.assertIn(s, SYSTEM)
            self.assertIn(s, EXAMPLES)


if __name__ == "__main__":
    unittest.main()


def test_bigger_reader_is_picked_by_memory_and_choice(tmp_path=None):
    """🧠 Inkling 2 Mini: only on 16 GB+ Macs (2-bit under 32 GB, 4-bit from 32), in its own environment; Qwen otherwise."""
    import tempfile
    from pathlib import Path
    import vlm
    old_file, old_ram = vlm.CHOICE_FILE, vlm._ram_gb
    vlm.CHOICE_FILE = Path(tmp_path or tempfile.mkdtemp()) / "picture_reader.json"
    try:
        assert vlm.big_variant(8) is None and vlm.big_variant(15.9)[0].endswith("2bit")  # a "16 GB" Mac reports 15.9
        assert vlm.big_variant(24)[0].endswith("2bit") and vlm.big_variant(32)[0].endswith("4bit")
        for _, repo, rev, gb in vlm.BIG["variants"]:  # pinned: the files can't change under us
            assert len(rev) == 40 and int(rev, 16) >= 0 and gb > 5
        assert vlm.BIG["spec"] == "mlx-vlm==0.8.2" and vlm.SPEC == "mlx-vlm==0.7.4"  # Qwen's environment untouched
        assert vlm.BIG["venv"] != vlm.VENV
        assert vlm.choice(64) == "qwen"                                   # nothing picked: Qwen
        vlm._ram_gb = lambda: 8.0
        try:
            vlm.set_choice("inkling")
            raise AssertionError("an 8 GB Mac can't pick Inkling")
        except vlm.VlmError:
            pass
        vlm._ram_gb = lambda: 24.0
        vlm.set_choice("inkling")
        assert vlm.choice() == "inkling" and vlm.label() == "Inkling 2 Mini" and vlm.needs_room()
        assert vlm.choice(8) == "qwen"                                    # the same settings on an 8 GB Mac: Qwen
        r = vlm._current()
        assert r["py"] == vlm.BIG["venv"] / "bin" / "python" and r["repo"].endswith("2bit")
        req = vlm._request(r, "/x.png", "describe", 300)
        assert req["template_kw"] == {"reasoning_effort": "none"} and req["gen_kw"]["prefill_step_size"] == 256
        vlm._ram_gb = lambda: 64.0
        assert not vlm.needs_room() and vlm._current()["repo"].endswith("4bit")
        vlm.set_choice("qwen")
        assert vlm.label() == "Qwen3.5 4B" and not vlm.needs_room() and "template_kw" not in vlm._request(vlm._current(), None, "x", 9)
    finally:
        vlm.CHOICE_FILE, vlm._ram_gb = old_file, old_ram


def test_worker_passes_the_readers_own_options():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "vlm_worker.py").read_text()
    assert '**req["template_kw"]' in src and 'req.get("gen_kw")' in src

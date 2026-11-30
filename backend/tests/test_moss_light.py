"""⚡ MOSS-Image's light prompt reader (Qwen3.5-2B through a Plato's Key): key layout, checks and wiring."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import moss_light  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_qwen_keys_to_the_moss_layout():
    w = {"model.language_model.layers.0.mlp.up_proj.weight": 1, "model.visual.blocks.0.x": 2, "lm_head.weight": 3,
         "language_model.model.norm.weight": 4}
    out = moss_light.remap(w)
    assert out["language_model.layers.0.mlp.up_proj.weight"] == 1 and out["language_model.norm.weight"] == 4
    assert "model.visual.blocks.0.x" in out  # (sanitize leaves out everything that isn't the language model)


def test_key_must_fit():
    assert moss_light.check_meta({"plato.target_preset": "moss_image", "plato.source_layer": "last"})
    assert moss_light.check_meta({})
    for bad in ({"plato.target_preset": "krea2"}, {"plato.source_layer": "-2"}, {"plato.num_layers": "12"},
                {"plato.source_layer_norm": "false"}):
        try:
            moss_light.check_meta(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted a key it can't use: {bad}")


def test_wired_in():
    w = (ROOT / "moss_worker.py").read_text()
    assert "pipe._load_text_encoder = load_light" in w and "PromptCache(light[\"qwen\"], a[\"cache\"], tag=moss_light.TAG)" in w
    assert 'self.cpu_encode = bool(a.get("cpu_encode")) and not light' in w
    e = (ROOT / "engine.py").read_text()
    assert 'light = self._moss_light() if args.get("moss_light") else None' in e and '"light": light' in e
    h = (ROOT.parent / "app" / "renderer" / "index.html").read_text()
    assert 'v-model="form.moss_light"' in h
    assert (ROOT.parent / "Check light prompt reader.command").exists()

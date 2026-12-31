"""MOSS-Image LoRAs trained on the reference model name the time embedding's second layer "time_embedding.2" (Mac:
mossMODE_OmniTurbo_8step… "doesn't match MOSS-Image's layers (time_embedding.2)"); the MLX port calls it
"time_embedding.1", so it's found under that name."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class _M:
    def __init__(self):
        self.layers = {"time_embedding.0": "lin0", "time_embedding.1": "lin1", "layers.0.proj.o": "o"}


def _resolve(model, name):
    if name not in model.layers:
        raise KeyError(name)
    return model, name


def _get(parent, key):
    return parent.layers[key]


def test_time_embedding_2_is_1():
    import moss_lora
    m = _M()
    assert moss_lora.split_targets(m, "time_embedding.2", _resolve, _get) == [(m, "time_embedding.1", "lin1")]
    assert moss_lora.split_targets(m, "time_embedding.0", _resolve, _get) == [(m, "time_embedding.0", "lin0")]
    assert moss_lora.split_targets(m, "nothing.here", _resolve, _get) == []


def test_wrapped_layer_still_has_weight():
    """OmniTurbo also changes time_embedding.0, and moss-image-mlx reads time_embedding[0].weight.dtype: a wrapped
    layer must still answer .weight (Mac: "'LoRALinear' object has no attribute 'weight'")."""
    import moss_lora

    class Lin:
        weight = "w"

    class Wrap:
        def __init__(self, base):
            self.base = base

    moss_lora.wrapper_weight(Wrap)
    assert Wrap(Wrap(Lin())).weight == "w"
    src = (Path(__file__).resolve().parents[1] / "moss_worker.py").read_text()
    assert "moss_lora.wrapper_weight(mlora.LoRALinear)" in src

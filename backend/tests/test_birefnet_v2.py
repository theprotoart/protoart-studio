"""✂ BiRefNet-V2 finders: which file each downloads, and that its output (logits) becomes a 0..1 matte."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from postprocess import cutout as cut  # noqa: E402


def test_files():
    assert cut.v2_file("birefnet_v2", 8) == ("ZhengPeng7/BiRefNet-V2-DIS5K", "onnx/model_quantized.onnx")
    assert cut.v2_file("birefnet_v2", 32) == ("ZhengPeng7/BiRefNet-V2-DIS5K", "onnx/model.onnx")
    assert cut.v2_file("birefnet_v2_lite", 8) == ("ZhengPeng7/BiRefNet-V2_lite-DIS5K", "onnx/model.onnx")
    for k in cut.V2:
        assert k in cut.FINDERS and cut.FINDERS[k]["mb"] > 0


def test_matte_from_logits():
    from PIL import Image

    class Inp:
        name = "input_image"

    class Sess:
        def get_inputs(self):
            return [Inp()]

        def run(self, _o, feed):
            x = feed["input_image"]
            assert x.shape == (1, 3, 1024, 1024)
            out = np.full((1, 1, 1024, 1024), -8.0, np.float32)
            out[..., 300:700, 300:700] = 8.0
            return [out]
    m = cut.matte(Image.new("RGB", (200, 100), "white"), Sess(), "birefnet_v2")
    assert m.shape == (100, 200) and m.max() > 0.99 and m.min() < 0.01

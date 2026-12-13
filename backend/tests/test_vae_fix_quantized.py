"""A 4-bit model whose VAE is quantized too (Z-Image q4): the texture-fix / UltraFlux VAE weights need plain layers,
or decoding fails ("[quantized_matmul] The weight matrix should be uint32 but received bfloat16") after every step."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_unquantize_makes_plain_layers():
    try:
        import mlx.core as mx
        import mlx.nn as nn
    except Exception:
        return  # (no MLX here: the Mac's own run covers it)
    from qwen21_vae_fix import unquantize

    class Att(nn.Module):
        def __init__(self):
            super().__init__()
            self.to_q = nn.Linear(128, 128)
            self.to_out = [nn.Linear(128, 128)]

    class Vae(nn.Module):
        def __init__(self):
            super().__init__()
            self.mid = [Att(), Att()]
            self.conv = nn.Conv2d(3, 4, 3)

    v = Vae()
    x = mx.random.normal((2, 128))
    ref = v.mid[0].to_q(x)
    nn.quantize(v, 64, 4)
    assert isinstance(v.mid[0].to_q, nn.QuantizedLinear)
    assert unquantize(v) == 4
    assert all(type(m) is nn.Linear for m in (v.mid[0].to_q, v.mid[1].to_q, v.mid[0].to_out[0], v.mid[1].to_out[0]))
    assert float(mx.abs(v.mid[0].to_q(x) - ref).max()) < 0.5  # (the same layer, within 4-bit rounding)
    v.mid[0].to_q.update({"weight": mx.zeros((128, 128), dtype=mx.bfloat16)})  # full-precision weights now load and run
    assert v.mid[0].to_q(x.astype(mx.bfloat16)).shape == (2, 128)
    assert unquantize(v) == 0


def test_apply_to_unquantizes_first():
    src = (Path(__file__).resolve().parents[1] / "qwen21_vae_fix.py").read_text()
    i = src.index("def apply_to(")
    assert src.index("unquantize(model.vae)", i) < src.index("WeightApplier.apply_and_quantize", i)


if __name__ == "__main__":
    test_unquantize_makes_plain_layers()
    test_apply_to_unquantizes_first()
    print("ok")

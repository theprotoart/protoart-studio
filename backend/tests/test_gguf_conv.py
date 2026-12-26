"""ERNIE-Image Turbo 6-bit (GGUF): a quantized weight outside a Linear layer (the patch-embedding Conv2d) is unpacked
at load, so the first step doesn't fail with "Input type (MPSBFloat16Type) and weight type (MPSByteType)"."""
import sys
import types


def test_conv_weight_unpacked():
    try:
        import torch
    except ImportError:
        return
    import engine

    class GGUFParameter(torch.nn.Parameter):  # (stands in for diffusers' packed GGUF weight)
        def __new__(cls, data, quant_type=14):
            p = super().__new__(cls, data, requires_grad=False)
            p.quant_type = quant_type
            return p

    class GGUFLinear(torch.nn.Linear):
        pass

    fake = types.ModuleType("diffusers.quantizers.gguf.utils")
    fake.dequantize_gguf_tensor = lambda p: torch.ones(4, 3, 2, 2, dtype=torch.float32) * 0.5
    old = sys.modules.get("diffusers.quantizers.gguf.utils")
    sys.modules["diffusers.quantizers.gguf.utils"] = fake
    try:
        _check(torch, engine, GGUFParameter, GGUFLinear)
    finally:
        if old is None:
            sys.modules.pop("diffusers.quantizers.gguf.utils", None)
        else:
            sys.modules["diffusers.quantizers.gguf.utils"] = old


def _check(torch, engine, GGUFParameter, GGUFLinear):

    m = torch.nn.Module()
    m.proj = torch.nn.Conv2d(3, 4, 2)
    m.proj.weight = GGUFParameter(torch.zeros(10, dtype=torch.uint8))
    m.lin = GGUFLinear(3, 3)
    m.lin.weight = GGUFParameter(torch.zeros(5, dtype=torch.uint8))
    m.norm = torch.nn.LayerNorm(3)
    assert engine._gguf_unpack_others(m, torch.bfloat16) == 1
    assert m.proj.weight.dtype == torch.bfloat16 and tuple(m.proj.weight.shape) == (4, 3, 2, 2)
    assert m.lin.weight.dtype == torch.uint8                 # Linear layers unpack themselves at each step
    assert m.norm.weight.dtype == torch.float32              # ordinary weights untouched
    src = open(engine.__file__).read()
    assert '_gguf_unpack_others(extra["transformer"], t.bfloat16)' in src

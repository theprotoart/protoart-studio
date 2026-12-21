"""FLUX.2 Klein LoKr files (ai-toolkit, BFL names, like SNOFS for Klein 9B): lokr_mlx maps their layer names onto the
fast engine's FLUX.2 layers (the fused q/k/v to q, k and v, each keeping its third of the whole change: exact); a Klein
LoRA made for the other size (4B / 9B) stops with a plain message; and such a file is listed as a FLUX.2 LoRA."""
import json
import struct
import tempfile
from pathlib import Path

import loras
import mlx_worker


def _file(d, name, meta, keys=("diffusion_model.double_blocks.0.img_attn.qkv.lokr_w1",)):
    head = {k: {"dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 32]} for k in keys}
    head["__metadata__"] = meta
    raw = json.dumps(head).encode()
    p = Path(d) / name
    p.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 32)
    return str(p)


def test_size_check():
    with tempfile.TemporaryDirectory() as d:
        nine = _file(d, "SNOFS_Flux2klein9B.safetensors", {"ss_base_model_version": "flux2_klein_9b"})
        four = _file(d, "pose.safetensors", {"ss_base_model_version": "flux2_klein_4b"})
        plain = _file(d, "style.safetensors", {})
        mlx_worker._klein_size_check([(nine, 1.0), (plain, 1.0)], "flux2-klein-9b")
        mlx_worker._klein_size_check([(four, 1.0)], "flux2-klein-4b")
        try:
            mlx_worker._klein_size_check([(nine, 1.0)], "flux2-klein-4b")
        except ValueError as e:
            assert "Klein 9B" in str(e) and "SNOFS_Flux2klein9B" in str(e)
        else:
            raise AssertionError("expected a size message")
        # the engine leaves a LoRA of the other size out (and says so) instead of stopping the whole job
        import engine
        kept, skipped = engine.klein_size_fit([[nine, 1.0], [plain, 1.0], [four, 0.5]], "flux2-klein-4b")
        assert [k[0] for k in kept] == [plain, four] and skipped == ["SNOFS_Flux2klein9B"]
        kept, skipped = engine.klein_size_fit([[nine, 1.0], [four, 1.0]], "flux2-klein-9b")
        assert [k[0] for k in kept] == [nine] and skipped == ["pose"]
        assert engine.klein_lora_size(_file(d, "KLEIN_QualityFixer-klein9b.safetensors", {})) == "9b"


def test_listed_as_flux2():
    assert loras.detect_family({"__metadata__": {"ss_base_model_version": "flux2_klein_9b"},
                                "diffusion_model.double_blocks.0.img_attn.qkv.lokr_w1": {}}) == "flux2"


def test_bfl_names_mapped():
    import lokr_mlx
    assert lokr_mlx.targets("double_blocks.3.img_attn.qkv") == [
        ("transformer_blocks.3.attn.to_q", 0), ("transformer_blocks.3.attn.to_k", 1), ("transformer_blocks.3.attn.to_v", 2)]
    assert lokr_mlx.targets("double_blocks.0.txt_attn.qkv")[2] == ("transformer_blocks.0.attn.add_v_proj", 2)
    assert lokr_mlx.targets("double_blocks.7.txt_mlp.2") == [("transformer_blocks.7.ff_context.linear_out", None)]
    assert lokr_mlx.targets("single_blocks.23.linear1") == [("single_transformer_blocks.23.attn.to_qkv_mlp_proj", None)]
    assert lokr_mlx.targets("layers.3.attention.to_q") == [("layers.3.attention.to_q", None)]  # Z-Image: as is
    src = (Path(__file__).resolve().parents[1] / "mlx_worker.py").read_text()
    assert "_klein_size_check(loras, base)" in src


def test_third_of_a_kronecker_product_is_exact():
    import numpy as np
    rng = np.random.default_rng(0)
    w1, w2 = rng.standard_normal((4, 4)), rng.standard_normal((768, 256))  # (3072 × 1024) fused q/k/v
    x = rng.standard_normal((2, 1024))
    full = x @ np.kron(w1, w2).T
    t = (w1 @ (x.reshape(2, 4, 256) @ w2.T)).reshape(2, -1)  # the wrapper's factor product
    n = 3072 // 3
    for third in range(3):
        assert np.allclose(t[:, third * n:(third + 1) * n], full[:, third * n:(third + 1) * n])


def test_klein_size_from_the_layers_when_unnamed():
    """A 4B LoRA with no notes and no size in its name, on 9B: its layers (3072 wide) say 4B, so it's left out
    instead of stopping the job with "[matmul] … (1,7614,4096) … (3072,32)"."""
    import json as _j
    import os
    import struct
    import tempfile
    import engine

    def mk(shapes, name):
        d = tempfile.mkdtemp()
        p = os.path.join(d, name)
        head = _j.dumps({k: {"dtype": "F16", "shape": s, "data_offsets": [0, 0]} for k, s in shapes.items()}).encode()
        with open(p, "wb") as f:
            f.write(struct.pack("<Q", len(head)) + head)
        return p
    four = mk({"t.single_transformer_blocks.0.attn.to_q.lora_A.weight": [32, 3072], "t.single_transformer_blocks.0.attn.to_q.lora_B.weight": [3072, 32]}, "face.safetensors")
    nine = mk({"t.x.lora_A.weight": [32, 4096], "t.x.lora_B.weight": [4096, 32]}, "pose.safetensors")
    assert engine.klein_lora_size(four) == "4b" and engine.klein_lora_size(nine) == "9b"
    kept, skipped = engine.klein_size_fit([[four, 0.4], [nine, 0.6]], "flux2-klein-9b")
    assert [k[0] for k in kept] == [nine] and skipped == ["face"]

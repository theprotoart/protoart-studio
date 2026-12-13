"""🧬 MOSS-Image Base (a folder of .safetensors parts read like one checkpoint) and 🎛 the er_sde sampler."""
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import flow_samplers  # noqa: E402
import moss_ckpt  # noqa: E402


def _write(path, tensors):
    head, blob = {}, b""
    for k, a in tensors.items():
        a = np.ascontiguousarray(a, np.float32)
        head[k] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [len(blob), len(blob) + a.nbytes]}
        blob += a.tobytes()
    h = json.dumps(head).encode()
    Path(path).write_bytes(struct.pack("<Q", len(h)) + h + blob)


def test_folder_of_parts_reads_as_one(tmp_path):
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    _write(tmp_path / "diffusion_pytorch_model-00001-of-00002.safetensors",
           {"shared_block_modulation.weight": np.ones((12, 2)), "layers.0.proj.ffn_up_gate.weight": a})
    _write(tmp_path / "diffusion_pytorch_model-00002-of-00002.safetensors",
           {"time_embedding.2.weight": np.full((2, 2), 3.0)})
    r = moss_ckpt.Reader(tmp_path)
    assert set(r.keys()) == {"shared_block_modulation.weight", "layers.0.proj.ffn_up_gate.weight", "time_embedding.2.weight"}
    assert moss_ckpt.is_moss_keys(r.keys())
    assert np.array_equal(r.tensor("layers.0.proj.ffn_up_gate.weight"), a)
    assert r.tensor("time_embedding.2.weight")[0, 0] == 3.0
    assert "time_embedding.1.weight" in moss_ckpt.plan(r.keys())  # (moss-image-mlx's names)


def test_er_sde_lands_on_the_data():
    rng = np.random.default_rng(1)
    sig = np.concatenate([np.linspace(1, 0.01, 25), [0]])
    v = 0.25  # data ~ N(0, 0.25): the exact denoiser is a scaling; ER-SDE's samples keep that spread
    x = rng.normal(size=100000)
    s = flow_samplers.ErSde(sig)
    for i in range(len(sig) - 1):
        sg = max(sig[i], 1e-4)
        a = 1 - sg
        x = s.step(i, x, a * v / (a * a * v + sg * sg) * x, rng.normal(size=x.shape))
    assert abs(x.var() - v) < 0.02 and np.isfinite(x).all()
    plan = flow_samplers.er_sde_plan(sig)
    assert plan[-1]["last"] and plan[0]["stage"] == 1 and plan[2]["stage"] == 3
    assert all(isinstance(p.get("a", 0.0), float) for p in plan)  # (plain floats: MLX arrays stay MLX)


def test_moss_samplers_and_base_model():
    import engine
    import samplers
    assert [s["id"] for s in samplers.list_for("moss")] == ["flow_euler", "er_sde"]
    assert [s["id"] for s in samplers.list_for("zimage")] == ["flow_euler"]
    b = engine.MODELS["moss_base_mlx"]
    assert b["moss_base"] and b["defaults"]["sampler"] == "er_sde" and b["license"] == "Apache-2.0"

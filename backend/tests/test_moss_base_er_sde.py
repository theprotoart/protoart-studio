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
    assert [s["id"] for s in samplers.list_for("moss")] == ["flow_euler", "er_sde", "dpmpp_sde"] + ["euler_a", "dpmpp_2m", "unipc", "euler_substep", "euler_a_substep", "dpmpp_2m_substep"]
    assert [s["id"] for s in samplers.list_for("zimage")] == ["flow_euler"] + ["euler_a", "dpmpp_2m", "unipc", "euler_substep", "euler_a_substep", "dpmpp_2m_substep"]  # (Draw Things' flow set)
    assert [s["id"] for s in samplers.list_for("krea2")] == ["flow_euler"]  # (its own sampler)
    b = engine.MODELS["moss_base_mlx"]
    assert b["moss_base"] and b["defaults"]["sampler"] == "er_sde" and b["license"] == "Apache-2.0"


def test_downloaded_parts_are_not_listed_as_your_models(tmp_path, monkeypatch=None):
    """MOSS-Image Base's downloaded parts (in the Hugging Face cache inside the downloads folder) aren't "your
    MOSS-Image file": the model scan skips the app's own downloads and split parts."""
    import model_hub
    cache = tmp_path / "hub" / "models--OpenMOSS-Team--MOSS-Image-Base" / "snapshots" / "x" / "transformer"
    cache.mkdir(parents=True)
    mine = tmp_path / "my_moss.safetensors"
    for f in (cache / "diffusion_pytorch_model-00001-of-00003.safetensors", tmp_path / "loose-00002-of-00003.safetensors", mine):
        with open(f, "wb") as h:
            h.truncate(int(1.6e9))  # (sparse: big enough to be looked at, takes no room)
    seen = []
    saved = (model_hub.MODEL_DIRS, model_hub.inspect_local, model_hub._klein_in_lora_dirs, model_hub.klein_readers)
    model_hub.MODEL_DIRS = [str(tmp_path)]
    model_hub.inspect_local = lambda f: seen.append(str(f)) or None
    # (this Mac's own LoRA and text-reader folders aren't part of this test)
    model_hub._klein_in_lora_dirs = lambda seen_paths: []
    model_hub.klein_readers = lambda: []
    try:
        model_hub._scan_cache.clear()
        model_hub._scan_dirs()
    finally:
        model_hub.MODEL_DIRS, model_hub.inspect_local, model_hub._klein_in_lora_dirs, model_hub.klein_readers = saved
    assert seen == [str(mine)], seen


def test_dpmpp_sde_lands_on_the_data_with_the_right_noise():
    """🎛 DPM++ SDE for flow models: a perfect picture guess lands on the picture (with or without its noise), and part
    way the noise is the schedule's σ and the picture (1 - σ) of itself."""
    import numpy as np
    import flow_samplers
    rng = np.random.default_rng(0)
    x0 = rng.normal(size=(4,))
    sig = np.concatenate([np.linspace(1, 0, 11)[:-1], [0.0]])
    for eta in (0.0, 1.0):
        s = flow_samplers.DpmppSde(sig, eta=eta)
        x = 1e-4 * x0 + 0.9999 * rng.normal(size=(4,))
        for i in range(len(sig) - 1):
            x = s.step(i, x, x0, lambda xx, ss: x0, lambda: rng.normal(size=(4,)))
        assert np.abs(x - x0).max() < 1e-9
    s = flow_samplers.DpmppSde(sig)
    X = 1e-4 * x0[None] + 0.9999 * rng.normal(size=(40000, 4))
    for i in range(5):
        X = s.step(i, X, np.broadcast_to(x0, X.shape), lambda xx, ss: np.broadcast_to(x0, xx.shape), lambda: rng.normal(size=X.shape))
    assert np.allclose(X.std(0), sig[5], atol=0.02) and np.allclose(X.mean(0), (1 - sig[5]) * x0, atol=0.02)
    assert all(0 < m < 1 for m in s.midpoints() if m is not None)


def test_fast_engine_ernie_offers_only_what_it_runs():
    import samplers
    assert [s["id"] for s in samplers.list_for("ernie", "mlx")] == ["flow_euler"] + ["euler_a", "dpmpp_2m", "unipc", "euler_substep", "euler_a_substep", "dpmpp_2m_substep"]  # (mflux_samplers)
    assert len(samplers.list_for("ernie")) == 4  # (the standard engine's ERNIE: all four flow samplers)

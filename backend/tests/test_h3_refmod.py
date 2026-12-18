"""🧬 RefMods for 🎬 Video: reading the file, strength (blur mix, as the node), copies, and the worker's wiring."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import h3_refmod  # noqa: E402


def _write(path, latent, meta):
    from safetensors.numpy import save_file
    save_file({"latent": latent}, str(path), metadata={"refmod_meta": json.dumps(meta)})


def test_describe_and_check(tmp_path):
    f = tmp_path / "minimaxh3_cat_v1_refmod.safetensors"
    _write(f, np.random.rand(1, 24, 1, 12, 10).astype(np.float32),
           {"name": "minimaxh3_cat_v1_refmod", "kind": "image", "latent_h": 12, "latent_w": 10, "concept_type": "identity"})
    d = h3_refmod.describe(f)
    assert d["ok"] and d["name"] == "cat" and d["size"] == [12, 10] and d["concept"] == "identity"
    got = h3_refmod.check([{"path": str(f), "strength": 3, "copies": 50}])
    assert got == [{"path": str(f), "strength": 1.0, "copies": 10}]


def test_refuses_other_kinds(tmp_path):
    f = tmp_path / "v.safetensors"
    _write(f, np.zeros((1, 24, 3, 4, 4), np.float32), {"name": "v", "kind": "video"})
    assert not h3_refmod.describe(f)["ok"]
    g = tmp_path / "plain.safetensors"
    from safetensors.numpy import save_file
    save_file({"w": np.zeros(3, np.float32)}, str(g))
    assert not h3_refmod.describe(g)["ok"]
    try:
        h3_refmod.check([{"path": str(f)}])
        assert False
    except ValueError:
        pass


def test_blur_matches_the_node():
    import torch
    import torch.nn.functional as F
    z = np.random.rand(24, 18, 14).astype(np.float32)
    t = torch.from_numpy(z)[None, :, None]
    down = F.adaptive_avg_pool3d(t, (1, 18 // 8, 14 // 8))
    ref = F.interpolate(down, size=(1, 18, 14), mode="trilinear", align_corners=False)[0, :, 0].numpy()
    assert np.allclose(h3_refmod.blur(z), ref, atol=1e-5)


def test_blocks_strength_and_copies():
    z = np.random.rand(1, 24, 1, 8, 8).astype(np.float32)
    out = h3_refmod.blocks([{"path": "a", "strength": 1, "copies": 3}, {"path": "b", "strength": 0}], lambda p: z)
    assert len(out) == 3 and out[0].shape == (24, 8, 8) and np.allclose(out[0], z[0, :, 0])
    half = h3_refmod.block(z, 0.5)
    assert np.allclose(half, 0.5 * z[0, :, 0] + 0.5 * h3_refmod.blur(z[0, :, 0]), atol=1e-6)
    odd = h3_refmod.block(np.zeros((24, 7, 9), np.float32))
    assert odd.shape == (24, 6, 8)


def test_wired_through():
    root = Path(__file__).resolve().parents[1]
    w = (root / "h3_video_worker.py").read_text()
    assert "h3_refmod.blocks(mods" in w and 'req.get("refmods")' in w
    e = (root / "h3_video_engine.py").read_text()
    assert '"refmods": list(refmods or [])' in e and "or refmods else" in e
    g = (root / "engine.py").read_text()
    assert "h3_refmod.check(args.get(\"refmods\"))" in g and "refs or refmods or first" in g

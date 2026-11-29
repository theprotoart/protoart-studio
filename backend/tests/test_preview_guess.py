"""Live preview on the fast engine shows the finished picture's guess (latents - sigma * v), not the noisy step."""
import ast
import types
from pathlib import Path

import numpy as np

SRC = (Path(__file__).resolve().parents[1] / "mlx_worker.py").read_text()


def _fn():
    tree = ast.parse(SRC)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_finished_guess")
    ns = {}
    exec(compile(ast.Module([node], []), "mlx_worker", "exec"), ns)
    return ns["_finished_guess"]


def test_guess_recovers_the_picture():
    g = _fn()
    rng = np.random.default_rng(1)
    x0, noise = rng.normal(size=(30, 128)), rng.normal(size=(30, 128))
    sig = [1.0, 0.8, 0.5, 0.2, 0.0]
    at = lambda s: (1 - s) * x0 + s * noise  # straight flow: v = noise - x0
    cfg = types.SimpleNamespace(scheduler=types.SimpleNamespace(sigmas=sig))
    out = g({"prev": at(sig[0])}, at(sig[1]), cfg, 0, "flux2")
    assert np.allclose(out, x0, atol=1e-5)
    raw = at(sig[1])
    assert g({"prev": None}, raw, cfg, 0, "flux2") is raw  # nothing kept yet: the step itself
    assert g({"prev": at(sig[0])}, raw, cfg, 0, "sd15") is raw  # other models: unchanged


def test_hooks_keep_latents():
    assert SRC.count("_keep_latents(") >= 3 and "lat = _finished_guess(st, lat, config, t, fam)" in SRC

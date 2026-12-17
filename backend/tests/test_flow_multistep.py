"""The flow samplers Draw Things offers (Euler A, DPM++ 2M, UniPC, the Substep schedule), checked against diffusers'
own DPM-Solver++ and UniPC on a made-up model where diffusers is installed."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import flow_samplers as F  # noqa: E402


def _guess(x, s):  # a made-up "model": its picture guess at σ
    return 0.6 * np.tanh(1.3 * x) + 0.05 * s


def _run(kind, sigmas, x, seed=0):
    rng = np.random.default_rng(seed)
    solver = F.FlowMultistep(sigmas, kind)
    for i in range(len(sigmas) - 1):
        x = solver.step(i, x, _guess(x, sigmas[i]), lambda: rng.standard_normal(x.shape))
    return x


def _sig(n, shift=3.0):
    t = np.linspace(1.0, 1.0 / n, n)
    s = shift * t / (1 + (shift - 1) * t)
    return list(s) + [0.0]


def test_substep_schedule():
    assert F.substep_sigmas(4) == [0.999, 0.899, 0.799, 0.699, 0.0]
    assert F.substep_sigmas(12) is None


def test_all_kinds_finish_clean():
    x0 = np.random.default_rng(1).standard_normal((2, 8))
    for kind in F.FLOW_KINDS:
        out = _run(kind, _sig(12), x0.copy())
        assert np.isfinite(out).all() and np.abs(out).max() < 2.0, kind


def test_deterministic_ones_agree_with_many_euler_steps():
    x0 = np.random.default_rng(2).standard_normal((3, 5))
    ref = _run("euler", _sig(400), x0.copy())
    err = lambda kind: np.abs(_run(kind, _sig(20), x0.copy()) - ref).max()  # noqa: E731
    for kind in ("dpmpp_2m", "unipc"):  # (no worse than Euler at the same steps)
        assert err(kind) <= err("euler") + 1e-9, kind


def _diffusers(cls_name, sigmas, x, **kw):
    import diffusers
    import torch
    S = getattr(diffusers, cls_name)(use_flow_sigmas=True, prediction_type="flow_prediction", flow_shift=1.0, **kw)
    S.set_timesteps(sigmas=np.array(sigmas[:-1], dtype=np.float64)) if cls_name == "UniPCMultistepScheduler" else None
    if cls_name != "UniPCMultistepScheduler":
        S.set_timesteps(num_inference_steps=len(sigmas) - 1)
    sig = [float(v) for v in S.sigmas]
    xt = torch.tensor(x, dtype=torch.float64)
    for i, ts in enumerate(S.timesteps):
        den = _guess(xt.numpy(), sig[i])
        v = (xt.numpy() - den) / sig[i]
        xt = S.step(torch.tensor(v, dtype=torch.float64), ts, xt).prev_sample
    return xt.numpy(), sig


def test_match_diffusers():
    try:
        import diffusers  # noqa: F401
        import torch  # noqa: F401
    except Exception:
        return  # (not installed: the agreement test above still runs)
    x0 = np.random.default_rng(3).standard_normal((2, 6))
    ref, sig = _diffusers("UniPCMultistepScheduler", _sig(10), x0.copy(), solver_order=2, final_sigmas_type="zero")
    mine = _run("unipc", sig, x0.copy())
    assert np.abs(mine - ref).max() < 1e-4, np.abs(mine - ref).max()
    ref, sig = _diffusers("DPMSolverMultistepScheduler", None or _sig(10), x0.copy(), solver_order=2,
                          algorithm_type="dpmsolver++", final_sigmas_type="zero")
    mine = _run("dpmpp_2m", sig, x0.copy())
    assert np.abs(mine - ref).max() < 1e-4, np.abs(mine - ref).max()


def test_cfg_zero_star():
    """🎯 CFG-Zero*: s* = <cond, uncond> / |uncond|² per picture; with s* = 1 it is plain CFG."""
    rng = np.random.default_rng(5)
    u = rng.standard_normal((2, 3, 4, 4))
    c = 1.6 * u + 0.05 * rng.standard_normal(u.shape)
    out = F.cfg_zero_star(c, u, 4.0)
    s = (c.reshape(2, -1) * u.reshape(2, -1)).sum(1) / (u.reshape(2, -1) ** 2).sum(1)
    want = u * s[:, None, None, None] + 4.0 * (c - u * s[:, None, None, None])
    assert np.allclose(out, want) and abs(s[0] - 1.6) < 0.05
    plain = F.cfg_zero_star(u, u, 3.0)
    assert np.allclose(plain, u)  # (cond = uncond: s* = 1, the result is the guess itself)
    assert F.ZERO_INIT_STEPS == 1

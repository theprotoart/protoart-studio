"""🎛 ER-SDE (Cui et al. 2023; reference code MIT) on SD 1.5 / SDXL (diffusers, VE form) and on the fast engine's flow
models, not only MOSS-Image: listed, and it lands on the picture."""
import numpy as np

import flow_samplers
import samplers


def test_listed_everywhere():
    for fam in ("sd15", "sdxl", "flux2", "zimage", "moss"):
        assert "er_sde" in samplers.table_for(fam), fam
    assert samplers.label("er_sde") == "ER-SDE"


def test_ve_plan_reaches_the_picture():
    rng = np.random.default_rng(1)
    x0 = rng.normal(size=(3, 3))
    sig = [14.6, 8.0, 4.0, 2.0, 1.0, 0.5, 0.2, 0.0]
    x = x0 + sig[0] * rng.normal(size=(3, 3))
    er = flow_samplers.ErSde(sig, space="ve")
    for i in range(len(sig) - 1):
        x = er.step(i, x, x0, rng.normal(size=(3, 3)))
    assert np.allclose(x, x0)


def test_diffusers_scheduler_runs():
    import torch
    from diffusers import EulerDiscreteScheduler
    base = EulerDiscreteScheduler(num_train_timesteps=1000, beta_schedule="scaled_linear", beta_start=0.00085, beta_end=0.012).config
    sch, sid = samplers.build_scheduler("sdxl", "er_sde", dict(base))
    assert sid == "er_sde" and type(sch).__name__ == "ERSDEScheduler" and sch.config.use_karras_sigmas
    sch.set_timesteps(12)
    g = torch.Generator().manual_seed(0)
    x0 = torch.randn(1, 4, 8, 8, generator=g)
    x = x0 + sch.init_noise_sigma * torch.randn(1, 4, 8, 8, generator=g)
    for t in sch.timesteps:
        sigma = sch.sigmas[sch.step_index or 0] if sch.step_index is not None else sch.sigmas[0]
        eps = (x - x0) / sigma  # a perfect noise prediction
        x = sch.step(eps, t, x, generator=g).prev_sample
    assert torch.allclose(x, x0, atol=1e-4)

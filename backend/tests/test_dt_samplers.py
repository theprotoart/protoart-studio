"""Draw Things' samplers for SD 1.5 / SDXL (Trailing, AYS, Substep, PLMS, TCD Trailing): every one builds, its steps go
the right way, and a short run on a made-up model ends clean (where diffusers is installed)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import dt_schedules  # noqa: E402
import samplers  # noqa: E402

CFG = {"_class_name": "EulerDiscreteScheduler", "num_train_timesteps": 1000, "beta_start": 0.00085, "beta_end": 0.012,
       "beta_schedule": "scaled_linear", "prediction_type": "epsilon", "steps_offset": 1, "timestep_spacing": "leading"}
DT = ["euler_a", "euler_a_trailing", "euler_a_ays", "euler_a_substep", "dpmpp_2m_karras", "dpmpp_2m_trailing",
      "dpmpp_2m_ays", "dpmpp_sde_karras", "dpmpp_sde_trailing", "dpmpp_sde_ays", "dpmpp_sde_substep", "ddim",
      "ddim_trailing", "pndm", "unipc", "unipc_trailing", "unipc_ays", "lcm", "tcd", "tcd_trailing"]


def test_draw_things_set_is_listed():
    ids = {x["id"] for x in samplers.list_for("sdxl")}
    assert set(DT) <= ids
    flow = {x["id"] for x in samplers.list_for("zimage")}
    assert {"flow_euler", "euler_a", "dpmpp_2m", "unipc", "euler_a_substep"} <= flow
    assert {x["id"] for x in samplers.list_for("krea2")} == {"flow_euler"}  # (its own sampler)
    assert "unipc" in {x["id"] for x in samplers.list_for("moss")}
    assert "dpmpp_2m" in {x["id"] for x in samplers.list_for("ernie", "mlx")}


def test_ays_lists():
    sig = dt_schedules.train_sigmas(np.cumprod(1 - np.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000) ** 2))
    ten = dt_schedules.ays_sigmas("sd15", 10, sig)
    assert len(ten) == 10 and abs(ten[0] - sig[999]) < 1e-6 and abs(ten[-1] - sig[24]) < 1e-6
    for n in (6, 20, 30):
        out = dt_schedules.ays_sigmas("sdxl", n, sig)
        assert len(out) == n and np.all(np.diff(out) < 0)
    assert len(dt_schedules.substep_sigmas(4, sig)) == 4 and dt_schedules.substep_sigmas(10, sig) is None


def test_build_and_run():
    try:
        import diffusers  # noqa: F401
        import torch
    except Exception:
        return
    for fam in ("sd15", "sdxl"):
        for sid in DT:
            for steps in (4, 10, 20):
                sch, used = samplers.build_scheduler(fam, sid, CFG)
                assert used == sid, (sid, used)
                sch.set_timesteps(steps)
                ts = sch.timesteps
                assert len(ts) >= steps, (sid, len(ts))
                x = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(0)) * sch.init_noise_sigma
                for t in ts:
                    xi = sch.scale_model_input(x, t)
                    eps = 0.9 * xi / (1 + xi.abs())  # (a made-up noise prediction)
                    x = sch.step(eps, t, x, **({"generator": torch.Generator().manual_seed(1)} if "tcd" in sid or sid == "lcm" else {})).prev_sample
                assert torch.isfinite(x).all(), (fam, sid, steps)  # (a made-up model doesn't take noise away: only "finite" means anything)
            if sid.endswith("_ays") and hasattr(sch, "sigmas"):
                sch.set_timesteps(10)
                want = dt_schedules.ays_sigmas(fam, 10, dt_schedules.train_sigmas(sch.alphas_cumprod))
                got = np.array(sch.sigmas[: 10 if "sde" not in sid else 1], dtype=np.float64)
                assert np.allclose(got, want[: len(got)], rtol=1e-3), (sid, got[:3], want[:3])

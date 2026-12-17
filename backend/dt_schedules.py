"""Draw Things' step lists for SD 1.5 / SDXL on diffusers' schedulers: "AYS" (NVIDIA's Align Your Steps, the
10-step timestep lists from the paper, stretched to other step counts in log-σ as Draw Things and ComfyUI do) and
"Substep" (fixed 999, 899, 799… timesteps for under 10 steps). Written here from the published numbers; numpy only.

with_schedule(cls, kind, family) gives a scheduler class that does its usual maths on those steps. Schedulers that
make their steps through _convert_to_karras (Euler, DPM++ 2M, DPM++ SDE, UniPC) get the list there; Euler A gets it
after its own set_timesteps."""
import inspect

import numpy as np

AYS_TIMESTEPS = {  # Align Your Steps (Sabour et al., NVIDIA 2024): 10 steps, then 0
    "sd15": [999, 850, 736, 645, 545, 455, 343, 233, 124, 24, 0],
    "sdxl": [999, 845, 730, 587, 443, 310, 193, 116, 53, 13, 0],
}


def train_sigmas(alphas_cumprod):
    ac = np.asarray(alphas_cumprod, dtype=np.float64)
    return np.sqrt((1.0 - ac) / ac)


def ays_sigmas(family, steps, sig):
    """steps σ values, largest first (the scheduler adds the final 0)."""
    ts = AYS_TIMESTEPS["sdxl" if family == "sdxl" else "sd15"][:-1]
    logs = np.log(np.interp(ts[::-1], np.arange(len(sig)), sig))  # smallest σ first
    steps = int(steps)
    if steps == len(ts):
        out = np.exp(logs)
    else:
        pos = np.linspace(0, len(logs) - 1, max(1, steps))
        out = np.exp(np.interp(pos, np.arange(len(logs)), logs))
    return out[::-1].copy()


def substep_sigmas(steps, sig):
    steps = int(steps)
    if not 1 <= steps <= 9:
        return None
    return np.interp([999 - 100 * k for k in range(steps)], np.arange(len(sig)), sig)


def sigmas_for(kind, family, steps, alphas_cumprod):
    sig = train_sigmas(alphas_cumprod)
    return ays_sigmas(family, steps, sig) if kind == "ays" else substep_sigmas(steps, sig)


def _sigma_to_t(sigmas, sig):
    ls = np.log(sig)
    return np.interp(np.log(np.maximum(sigmas, 1e-10)), ls, np.arange(len(sig)))


def with_schedule(cls, kind, family):
    if "_convert_to_karras(" in inspect.getsource(cls.set_timesteps):

        class Scheduled(cls):
            _pa_karras_hook = True

            def _convert_to_karras(self, in_sigmas, num_inference_steps=None):
                n = int(num_inference_steps or len(in_sigmas))
                out = sigmas_for(kind, family, n, self.alphas_cumprod)
                if out is None:  # (Substep at 10 steps or more: the plain steps)
                    return np.asarray(in_sigmas, dtype=np.float64)
                return out
    else:  # Euler A: its own steps first, then replaced

        class Scheduled(cls):
            def set_timesteps(self, num_inference_steps, device=None, **kw):
                super().set_timesteps(num_inference_steps, device=device, **kw)
                out = sigmas_for(kind, family, num_inference_steps, self.alphas_cumprod)
                if out is None:
                    return
                import torch
                ts = _sigma_to_t(out, train_sigmas(self.alphas_cumprod))
                self.sigmas = torch.from_numpy(np.concatenate([out, [0.0]]).astype(np.float32))
                self.timesteps = torch.from_numpy(ts.astype(np.float32)).to(device=device)
                self._step_index = None
                self._begin_index = None

    Scheduled.__name__ = f"{cls.__name__}_{kind}"
    return Scheduled

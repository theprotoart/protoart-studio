"""🎛 ER-SDE for SD 1.5 / SDXL (diffusers): the Extended Reverse-time SDE solver (Cui et al., "Elucidating the solution
space of extended reverse-time SDE for diffusion models", 2023; reference code MIT, Copyright (c) 2023 Qinpeng Cui),
in its VE form on Euler's σ schedule (Karras spacing by default), up to its 3rd stage, with fresh noise each step
(flow_samplers.ErSde does the maths). Built on diffusers' EulerDiscreteScheduler, so the model's own schedule,
prediction type (ε or v) and input scaling stay as they are; only the update differs."""
import torch
from diffusers import EulerDiscreteScheduler
from diffusers.schedulers.scheduling_euler_discrete import EulerDiscreteSchedulerOutput
from diffusers.utils.torch_utils import randn_tensor

import flow_samplers


class ERSDEScheduler(EulerDiscreteScheduler):
    _pa_er_sde = True

    def set_timesteps(self, *a, **kw):
        out = super().set_timesteps(*a, **kw)
        self._er = None
        return out

    def step(self, model_output, timestep, sample, s_churn=0.0, s_tmin=0.0, s_tmax=float("inf"), s_noise=1.0,
             generator=None, return_dict=True, **kw):
        if self.step_index is None:
            self._init_step_index(timestep)
        i = self.step_index
        if i == 0 or getattr(self, "_er", None) is None:
            self._er = flow_samplers.ErSde([float(v) for v in self.sigmas.cpu()], s_noise=s_noise, space="ve")
        sigma = self.sigmas[i].to(sample.device)
        x = sample.to(torch.float32)
        out = model_output.to(torch.float32)
        pt = self.config.prediction_type
        if pt == "epsilon":
            den = x - sigma * out
        elif pt == "v_prediction":
            den = out * (-sigma / (sigma ** 2 + 1) ** 0.5) + x / (sigma ** 2 + 1)
        else:
            den = out
        noise = randn_tensor(x.shape, dtype=x.dtype, device=x.device, generator=generator)
        prev = self._er.step(i, x, den, noise).to(model_output.dtype)
        self._step_index += 1
        if not return_dict:
            return (prev, den.to(model_output.dtype))
        return EulerDiscreteSchedulerOutput(prev_sample=prev, pred_original_sample=den.to(model_output.dtype))

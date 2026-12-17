"""Samplers for flow-matching models (x_t = (1 - σ)·x0 + σ·noise, the model predicting the velocity noise - x0).

er_sde: the Extended Reverse-time SDE solver (Cui et al., "Elucidating the solution space of extended reverse-time
SDEs for diffusion models", 2023; the er_sde sampler ComfyUI and Civitai's generator offer), up to its 3rd stage, for
flow models as ComfyUI runs it on them: σ-space with α = 1 - σ, λ = σ / α, the noise scaler λ·(e^(λ^0.3) + 10), and
fresh noise at each step. Written from the paper's update rule; the scalars are worked out once per schedule in
float64 (numpy), the update itself runs on whatever array type the model gives (MLX or numpy).
"""
import math

import numpy as np

STAGES = 3
POINTS = 200  # the numerical integrals of 1/scaler over each step


def _scaler(x):
    return x * (np.exp(x ** 0.3) + 10.0)


def er_sde_plan(sigmas, max_stage=STAGES):
    """Per step: the numbers its update needs. sigmas: decreasing, ending at 0. → list of dicts."""
    s = np.asarray(sigmas, np.float64).copy()
    if s[0] >= 1.0:  # α = 0 at σ = 1 (λ infinite): ComfyUI moves the first σ a hair below 1 the same way
        s[0] = 1.0 - 1e-4
    lam = np.where(s > 0, s / np.maximum(1.0 - s, 1e-12), 0.0)
    plan = []
    for i in range(len(s) - 1):
        if s[i + 1] <= 0:
            plan.append({"last": True})
            continue
        ls, lt = lam[i], lam[i + 1]
        a_s, a_t = 1.0 - s[i], 1.0 - s[i + 1]
        r = _scaler(lt) / _scaler(ls)
        step = {"last": False, "a": (a_t / a_s) * r, "b": a_t * (1.0 - r), "stage": min(max_stage, i + 1),
                "noise": a_t * math.sqrt(max(0.0, lt ** 2 - (ls ** 2) * r ** 2)), "lam_s": ls, "lam_t": lt}
        if step["stage"] >= 2:
            dt = lt - ls
            h = -dt / POINTS
            pos = lt + np.arange(POINTS) * h
            sc = _scaler(pos)
            s1 = float(np.sum(1.0 / sc) * h)
            step["c2"] = a_t * (dt + s1 * _scaler(lt))
            step["d2"] = ls - lam[i - 1]
            if step["stage"] >= 3:
                su = float(np.sum((pos - ls) / sc) * h)
                step["c3"] = a_t * (dt ** 2 / 2 + su * _scaler(lt))
                step["d3"] = (ls - lam[i - 2]) / 2
        # (plain Python floats: a numpy scalar times an MLX array would turn the result into numpy)
        plan.append({k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in step.items()})
    return plan


class ErSde:
    """One sampling run: call step(i, x, denoised, noise) for each step, in order; it keeps the history it needs."""

    def __init__(self, sigmas, s_noise=1.0, max_stage=STAGES):
        self.plan = er_sde_plan(sigmas, max_stage)
        self.s_noise = float(s_noise)
        self.old = None
        self.old_d = None

    def step(self, i, x, denoised, noise=None):
        p = self.plan[i]
        if p["last"]:
            self.old = denoised
            return denoised
        out = p["a"] * x + p["b"] * denoised
        if p["stage"] >= 2 and self.old is not None:
            d = (denoised - self.old) / p["d2"]
            out = out + p["c2"] * d
            if p["stage"] >= 3 and self.old_d is not None:
                out = out + p["c3"] * ((d - self.old_d) / p["d3"])
            self.old_d = d
        if self.s_noise > 0 and noise is not None:
            out = out + (p["noise"] * self.s_noise) * noise
        self.old = denoised
        return out


# ---------------------------------------------------------------------------------------------------------------------
# DPM++ SDE (Lu et al., DPM-Solver++; k-diffusion's sample_dpmpp_sde, as ComfyUI runs it on flow models): two model
# calls a step (a midpoint at r = ½ in half-log-SNR), each sub-step an ancestral step with fresh noise (η = 1). For a
# flow model α = 1 - σ, so λ = log(α / σ) and σ(λ) = 1 / (1 + e^λ). Written from the k-diffusion update; ComfyUI
# draws its noise from a Brownian tree, here it's fresh Gaussian noise from the seed (the same distribution).

def _lam(s):
    return math.log((1.0 - s) / s)


def _sig(lam):
    return 1.0 / (1.0 + math.exp(lam))


def _ancestral(sigma_from, sigma_to, eta):
    """k-diffusion's get_ancestral_step on e^(-λ) values: (σ_down, σ_up)."""
    if not eta:
        return sigma_to, 0.0
    up = min(sigma_to, eta * math.sqrt(max(0.0, sigma_to ** 2 * (sigma_from ** 2 - sigma_to ** 2) / sigma_from ** 2)))
    return math.sqrt(max(0.0, sigma_to ** 2 - up ** 2)), up


def dpmpp_sde_plan(sigmas, eta=1.0, r=0.5):
    """Per step the scalars of its two sub-steps (plain floats). sigmas: decreasing flow σ, ending at 0."""
    s = [float(v) for v in sigmas]
    if s[0] >= 1.0:
        s[0] = 1.0 - 1e-4  # (λ is -∞ at σ = 1, as for er_sde)
    plan = []
    for i in range(len(s) - 1):
        if s[i + 1] <= 0:
            plan.append({"last": True})
            continue
        ls, lt = _lam(s[i]), _lam(s[i + 1])
        h = lt - ls
        ls1 = ls + r * h
        s1 = _sig(ls1)
        a_s, a_s1, a_t = 1.0 - s[i], 1.0 - s1, 1.0 - s[i + 1]
        d1, u1 = _ancestral(math.exp(-ls), math.exp(-ls1), eta)
        h1 = -math.log(d1) - ls
        d2, u2 = _ancestral(math.exp(-ls), math.exp(-lt), eta)
        h2 = -math.log(d2) - ls
        plan.append({"last": False, "sigma_mid": s1, "fac": 1.0 / (2.0 * r),
                     "x1": (a_s1 / a_s) * math.exp(-h1), "d1": -a_s1 * math.expm1(-h1), "n1": a_s1 * u1,
                     "x2": (a_t / a_s) * math.exp(-h2), "d2": -a_t * math.expm1(-h2), "n2": a_t * u2})
    return plan


class DpmppSde:
    """step(i, x, denoised, predict, noise): predict(x, σ) gives the model's picture guess at σ (the midpoint call);
    noise() gives fresh unit noise shaped like x."""

    def __init__(self, sigmas, eta=1.0, s_noise=1.0, r=0.5):
        self.plan = dpmpp_sde_plan(sigmas, eta, r)
        self.s_noise = float(s_noise)

    def midpoints(self):
        return [p.get("sigma_mid") for p in self.plan]

    def step(self, i, x, denoised, predict, noise=None):
        p = self.plan[i]
        if p["last"]:
            return denoised
        x2 = p["x1"] * x + p["d1"] * denoised
        if noise is not None and self.s_noise > 0 and p["n1"]:
            x2 = x2 + (p["n1"] * self.s_noise) * noise()
        den2 = predict(x2, p["sigma_mid"])
        dd = (1.0 - p["fac"]) * denoised + p["fac"] * den2
        out = p["x2"] * x + p["d2"] * dd
        if noise is not None and self.s_noise > 0 and p["n2"]:
            out = out + (p["n2"] * self.s_noise) * noise()
        return out

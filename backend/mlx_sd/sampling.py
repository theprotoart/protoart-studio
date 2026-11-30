"""Noise schedule and samplers for SD 1.5 / SDXL (noise-prediction models), in the k-diffusion form diffusers' Euler /
DPM++ schedulers also use. Written with plain arithmetic, so it runs on MLX arrays (the engine) and numpy (the tests).

  x:        the noisy latents, scaled as x0 + sigma * noise
  model(x, sigma) -> denoised (the guess of the finished latents)
"""
import math

import numpy as np

# app sampler id -> (method, karras sigmas)
SUPPORTED = {"euler": ("euler", False), "euler_karras": ("euler", True), "euler_a": ("euler_a", False),
             "dpmpp_2m": ("dpmpp_2m", False), "dpmpp_2m_karras": ("dpmpp_2m", True),
             "dpmpp_2m_sde_karras": ("dpmpp_2m_sde", True), "lcm": ("lcm", False)}


def train_sigmas(beta_start=0.00085, beta_end=0.012, n=1000):
    betas = np.linspace(beta_start ** 0.5, beta_end ** 0.5, n, dtype=np.float64) ** 2  # scaled_linear
    ac = np.cumprod(1.0 - betas)
    return np.sqrt((1 - ac) / ac)


def sigma_to_t(sigma, sig):
    """Fractional timestep for a sigma (log-sigma interpolation, as diffusers does)."""
    ls = np.log(sig)
    return float(np.interp(math.log(max(sigma, 1e-10)), ls, np.arange(len(sig))))


def schedule(steps, karras=False, sig=None, offset=1):
    """-> (sigmas [steps + 1, last 0.0], timesteps [steps]) with diffusers' "leading" spacing (SD's own setting)."""
    sig = train_sigmas() if sig is None else sig
    n = len(sig)
    ratio = n // steps
    ts = (np.arange(steps) * ratio).round()[::-1].astype(np.float64) + offset
    sigmas = np.interp(ts, np.arange(n), sig)
    if karras:
        lo, hi, rho = float(sigmas[-1]), float(sigmas[0]), 7.0
        r = np.linspace(0, 1, steps)
        sigmas = (hi ** (1 / rho) + r * (lo ** (1 / rho) - hi ** (1 / rho))) ** rho
        ts = np.array([sigma_to_t(s, sig) for s in sigmas])
    return [float(s) for s in sigmas] + [0.0], [float(t) for t in ts]


def sample(method, model, x, sigmas, noise=None, callback=None):
    """Run the steps. noise(shape_like_x) gives fresh noise (ancestral / SDE samplers). callback(i, x, denoised) -> None,
    or the x to carry on with."""
    old = None
    h_last = None
    for i in range(len(sigmas) - 1):
        s, sn = sigmas[i], sigmas[i + 1]
        den = model(x, i)
        if method == "euler":
            x = x + (x - den) / s * (sn - s)
        elif method == "euler_a":
            up = min(sn, math.sqrt(max(0.0, sn ** 2 * (s ** 2 - sn ** 2) / s ** 2)))
            down = math.sqrt(max(0.0, sn ** 2 - up ** 2))
            x = x + (x - den) / s * (down - s)
            if sn > 0 and up > 0:
                x = x + noise(x) * up
        elif method == "dpmpp_2m":
            if sn == 0:
                x = den
            else:
                t, tn = -math.log(s), -math.log(sn)
                h = tn - t
                if old is None or h_last is None:
                    d = den
                else:
                    r = h_last / h
                    d = den * (1 + 1 / (2 * r)) - old * (1 / (2 * r))
                x = x * (sn / s) - d * math.expm1(-h)
                h_last = h
        elif method == "dpmpp_2m_sde":
            if sn == 0:
                x = den
            else:
                t, tn = -math.log(s), -math.log(sn)
                h = tn - t
                eh = h  # eta 1
                x = x * (sn / s * math.exp(-eh)) + den * (-math.expm1(-h - eh))
                if old is not None and h_last is not None:
                    r = h_last / h
                    x = x + (den - old) * (0.5 * (-math.expm1(-h - eh)) / r)
                x = x + noise(x) * (sn * math.sqrt(-math.expm1(-2 * eh)))
                h_last = h
        else:
            raise ValueError(method)
        old = den
        if callback:  # (it may hand back a changed x: inpainting puts the unpainted part back each step)
            r = callback(i, x, den)
            if r is not None:
                x = r
    return x


# ---- LCM (⚡ Fast mode, with the LCM LoRA): diffusers' LCMScheduler, which works in the "VP" form x = √ᾱ·x0 + √(1-ᾱ)·ε
def train_alphas(beta_start=0.00085, beta_end=0.012, n=1000):
    betas = np.linspace(beta_start ** 0.5, beta_end ** 0.5, n, dtype=np.float64) ** 2
    return np.cumprod(1.0 - betas)


def lcm_timesteps(steps, original=50, n=1000):
    """LCMScheduler.set_timesteps: evenly spaced picks from the distillation schedule (k·i - 1), largest first."""
    origin = (np.arange(1, original + 1) * (n // original) - 1)[::-1]
    idx = np.floor(np.linspace(0, len(origin), num=steps, endpoint=False)).astype(np.int64)
    return [int(t) for t in origin[idx]]


def lcm_scalings(t, sigma_data=0.5, timestep_scaling=10.0):
    s = t * timestep_scaling
    return sigma_data ** 2 / (s ** 2 + sigma_data ** 2), s / math.sqrt(s ** 2 + sigma_data ** 2)


def lcm_sample(model_eps, x, timesteps, noise, callback=None, ac=None):
    """model_eps(x, i) -> predicted noise at timesteps[i]. Each step: the consistency guess of the picture, then (except
    the last) noise added back to the next timestep's level."""
    ac = train_alphas() if ac is None else ac
    for i, t in enumerate(timesteps):
        a = float(ac[t])
        eps = model_eps(x, i)
        x0 = (x - eps * math.sqrt(1 - a)) / math.sqrt(a)
        c_skip, c_out = lcm_scalings(t)
        den = x0 * c_out + x * c_skip
        if i < len(timesteps) - 1:
            ap = float(ac[timesteps[i + 1]])
            x = den * math.sqrt(ap) + noise(den) * math.sqrt(1 - ap)
        else:
            x = den
        if callback:  # (it may hand back a changed x: inpainting puts the unpainted part back each step)
            r = callback(i, x, den)
            if r is not None:
                x = r
    return x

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
             "dpmpp_2m_sde_karras": ("dpmpp_2m_sde", True)}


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
    """Run the steps. noise(shape_like_x) gives fresh noise (ancestral / SDE samplers). callback(i, x, denoised)."""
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
        if callback:
            callback(i, x, den)
    return x

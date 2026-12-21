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


def er_sde_plan(sigmas, max_stage=STAGES, space="flow"):
    """Per step: the numbers its update needs. sigmas: decreasing, ending at 0. → list of dicts.
    space "flow": x = (1 - σ)·x0 + σ·noise (α = 1 - σ, λ = σ / α); "ve": x = x0 + σ·noise, the σ of SD 1.5 / SDXL's
    Euler-type schedulers (α = 1, λ = σ), as in the paper's VE form (its reference code is MIT, Qinpeng Cui)."""
    s = np.asarray(sigmas, np.float64).copy()
    ve = space == "ve"
    if not ve and s[0] >= 1.0:  # α = 0 at σ = 1 (λ infinite): ComfyUI moves the first σ a hair below 1 the same way
        s[0] = 1.0 - 1e-4
    lam = s.copy() if ve else np.where(s > 0, s / np.maximum(1.0 - s, 1e-12), 0.0)
    plan = []
    for i in range(len(s) - 1):
        if s[i + 1] <= 0:
            plan.append({"last": True})
            continue
        ls, lt = lam[i], lam[i + 1]
        a_s, a_t = (1.0, 1.0) if ve else (1.0 - s[i], 1.0 - s[i + 1])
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

    def __init__(self, sigmas, s_noise=1.0, max_stage=STAGES, space="flow"):
        self.plan = er_sde_plan(sigmas, max_stage, space)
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


# ---------------------------------------------------------------------------------------------------------------------
# One-call-a-step samplers for flow models, the set Draw Things offers on them (Euler A, DPM++ 2M, UniPC; DDIM there
# is plain Euler on a flow model): written from the maths, in data-prediction form with α = 1 - σ and
# λ = log(α / σ). Each takes the step's picture guess (denoised = x - σ·velocity) and keeps the history it needs, so
# MOSS's loop, mflux's scheduler hook and anything else can drive them. UniPC follows diffusers' UniPCMultistep
# (bh2, order 2 with the corrector, lower order on the last step; Apache-2.0) and is checked against it in the tests.

FLOW_KINDS = ("euler", "euler_a", "dpmpp_2m", "unipc", "lcm", "tcd", "plms")
ONE_CALL_KINDS = FLOW_KINDS + ("er_sde",)  # (what the fast engine's one-call steps can run: ER-SDE too)
TCD_GAMMA = 0.3  # TCD's "gamma" (stochasticity), its default

# 🎛 Draw Things' names on a flow model: Trailing and AYS are the model's own schedule there (AYS has no flow version:
# Draw Things uses Trailing), Karras spacing is a noise-prediction idea (the flow model keeps its schedule), DDIM is
# plain Euler and PLMS is the linear multistep sampler. So every name in its list runs, as Draw Things runs it.
ALIASES = {
    "ddim": "euler", "ddim_trailing": "euler", "pndm": "plms",
    "euler_a_trailing": "euler_a", "euler_a_ays": "euler_a",
    "dpmpp_2m_karras": "dpmpp_2m", "dpmpp_2m_trailing": "dpmpp_2m", "dpmpp_2m_ays": "dpmpp_2m",
    "unipc_trailing": "unipc", "unipc_ays": "unipc", "unipc_karras": "unipc", "tcd_trailing": "tcd",
    "dpmpp_sde_karras": "dpmpp_sde", "dpmpp_sde_trailing": "dpmpp_sde", "dpmpp_sde_ays": "dpmpp_sde",
}


def resolve(sampler_id):
    """A sampler name from the app → the flow sampler that runs it (its "_substep" kept)."""
    sid = str(sampler_id or "")
    return ALIASES.get(sid, sid)


def _lam_flow(s):
    if s <= 0:
        return math.inf
    s = min(s, 1.0 - 1e-4)  # (λ is -∞ at σ = 1)
    return math.log((1.0 - s) / s)


def substep_sigmas(steps):
    """Draw Things' "Substep" schedule: for under 10 steps, fixed nodes 999, 899, 799… (÷1000) then 0, the spacing
    distilled few-step models (Lightning, Hyper) were made with; None for 10 or more (the model's own schedule)."""
    if not 1 <= int(steps) <= 9:
        return None
    return [(999 - 100 * k) / 1000.0 for k in range(int(steps))] + [0.0]


class FlowMultistep:
    """step(i, x, denoised, noise=None) → the sample at sigmas[i + 1]. noise: a function giving fresh unit noise shaped
    like x (Euler A only). Steps can start past 0 (picture-to-picture); they must then go in order."""

    def __init__(self, sigmas, kind="dpmpp_2m", eta=1.0):
        if kind not in FLOW_KINDS:
            raise ValueError(f"unknown flow sampler {kind!r}")
        self.s = [float(v) for v in sigmas]
        self.kind, self.eta = kind, float(eta)
        self.n = len(self.s) - 1
        self.hist = []  # [(step index, picture guess)]
        self.last_x, self.last_order = None, 0

    # -- the samplers ------------------------------------------------------------------------------------------------
    def step(self, i, x, denoised, noise=None):
        s, t = self.s[i], self.s[i + 1]
        if self.kind == "euler":
            return denoised if t <= 0 else (t / s) * x + (1.0 - t / s) * denoised
        if self.kind == "euler_a":
            return self._euler_a(s, t, x, denoised, noise)
        if self.kind == "dpmpp_2m":
            return self._dpmpp_2m(i, x, denoised)
        if self.kind == "lcm":  # the picture guess, noised again to the next level with fresh noise
            if t <= 0:
                return denoised
            eps = noise() if noise is not None else (x - (1.0 - s) * denoised) / s
            return (1.0 - t) * denoised + t * eps
        if self.kind == "tcd":
            return self._tcd(s, t, x, denoised, noise)
        if self.kind == "plms":
            return self._plms(i, s, t, x, denoised)
        return self._unipc(i, x, denoised)

    def _tcd(self, s, t, x, den, noise):
        """TCD (Zheng et al. 2024): a deterministic move to (1 - γ)·σ_next, then fresh noise up to σ_next."""
        if t <= 0:
            return den
        eps = (x - (1.0 - s) * den) / s
        mid = (1.0 - TCD_GAMMA) * t
        x = (1.0 - mid) * den + mid * eps
        if noise is None or mid >= t:
            return x
        a = (1.0 - t) / (1.0 - mid)
        return a * x + math.sqrt(max(0.0, t * t - (a * mid) ** 2)) * noise()

    def _plms(self, i, s, t, x, den):
        """PLMS / PNDM: the linear multistep (Adams-Bashforth, up to 4 steps back) on the flow's velocity."""
        v = (x - den) / s
        hist = [h for h in self.hist if h[0] >= i - 3 and h[0] < i]
        if len(hist) != len(self.hist) or (hist and hist[-1][0] != i - 1):
            hist = []
        vs = [v] + [h[1] for h in reversed(hist)]
        self.hist = (hist + [(i, v)])[-3:]
        if t <= 0:
            return den
        if len(vs) == 1:
            ve = vs[0]
        elif len(vs) == 2:
            ve = (3 * vs[0] - vs[1]) / 2
        elif len(vs) == 3:
            ve = (23 * vs[0] - 16 * vs[1] + 5 * vs[2]) / 12
        else:
            ve = (55 * vs[0] - 59 * vs[1] + 37 * vs[2] - 9 * vs[3]) / 24
        return x + (t - s) * ve

    def _euler_a(self, s, t, x, den, noise):
        if t <= 0:
            return den
        down = t * (1.0 + (t / s - 1.0) * self.eta)  # σ_down (η = 1: t² / s)
        a_t, a_d = 1.0 - t, 1.0 - down
        x = (down / s) * x + (1.0 - down / s) * den  # Euler down to σ_down…
        renoise = math.sqrt(max(0.0, t * t - (down * a_t / a_d) ** 2))
        x = (a_t / a_d) * x  # …then rescaled to σ_t's signal level, with fresh noise for the rest
        return x + renoise * noise() if (noise is not None and renoise > 0) else x

    def _dpmpp_2m(self, i, x, den):
        s, t = self.s[i], self.s[i + 1]
        prev = self.hist[-1] if self.hist and self.hist[-1][0] == i - 1 else None
        self.hist = [(i, den)]
        if t <= 0:
            return den
        ls, lt = _lam_flow(s), _lam_flow(t)
        h = lt - ls
        d = den
        if prev is not None:
            r = (ls - _lam_flow(self.s[i - 1])) / h
            d = (1.0 + 1.0 / (2.0 * r)) * den - (1.0 / (2.0 * r)) * prev[1]
        return (t / s) * x - (1.0 - t) * math.expm1(-h) * d

    # UniPC (predictor UniP and corrector UniC, bh2)
    def _coeffs(self, h):
        hh = -h
        h_phi_1 = math.expm1(hh)
        return hh, h_phi_1, h_phi_1  # (B(h) = e^hh - 1 for bh2)

    def _unipc(self, i, x, den):
        if self.last_x is not None and self.hist and self.hist[-1][0] == i - 1:
            x = self._unic(i, x, den)
        elif self.hist and self.hist[-1][0] != i - 1:
            self.hist = []
        self.hist = (self.hist + [(i, den)])[-2:]
        order = min(2, len(self.hist), self.n - i)
        self.last_x, self.last_order = x, order
        return self._unip(i, x, order)

    def _unip(self, i, x, order):
        s0, t = self.s[i], self.s[i + 1]
        m0 = self.hist[-1][1]
        ls0, lt = _lam_flow(s0), _lam_flow(t)
        h = lt - ls0
        hh, h_phi_1, b_h = self._coeffs(h)
        out = (t / s0) * x - (1.0 - t) * h_phi_1 * m0
        if order == 2:
            j, m1 = self.hist[-2]
            rk = (_lam_flow(self.s[j]) - ls0) / h
            out = out - (1.0 - t) * b_h * 0.5 * ((m1 - m0) / rk)
        return out

    def _unic(self, i, x_t, model_t):
        s0, t = self.s[i - 1], self.s[i]
        m0 = self.hist[-1][1]
        ls0, lt = _lam_flow(s0), _lam_flow(t)
        h = lt - ls0
        hh, h_phi_1, b_h = self._coeffs(h)
        order = self.last_order
        out = (t / s0) * self.last_x - (1.0 - t) * h_phi_1 * m0
        if order == 2 and len(self.hist) >= 2:
            j, m1 = self.hist[-2]
            rk = (_lam_flow(self.s[j]) - ls0) / h
            hpk = h_phi_1 / hh - 1.0
            b1 = hpk / b_h
            hpk = hpk / hh - 0.5
            b2 = hpk * 2.0 / b_h
            det = 1.0 - rk  # R = [[1, 1], [rk, 1]]
            rho0, rho1 = (b1 - b2) / det, (b2 - rk * b1) / det
            return out - (1.0 - t) * b_h * (rho0 * ((m1 - m0) / rk) + rho1 * (model_t - m0))
        return out - (1.0 - t) * b_h * (0.5 * (model_t - m0))


# ---------------------------------------------------------------------------------------------------------------------
# CFG-Zero* (Fan et al., "CFG-Zero*: Improved Classifier-Free Guidance for Flow Matching Models", 2025; as Draw Things
# and ComfyUI's CFGZeroStar offer it): the unconditioned guess is scaled by s* = <cond, uncond> / |uncond|² before the
# usual mix, and the first step's velocity is zero (its guess is still too poor to follow). Arrays: MLX or numpy.

ZERO_INIT_STEPS = 1


def cfg_zero_star(cond, uncond, guidance):
    """The guided velocity: uncond·s* + guidance·(cond - uncond·s*), s* per picture in the batch."""
    n = cond.shape[0]
    c, u = cond.reshape(n, -1), uncond.reshape(n, -1)
    s = (c * u).sum(axis=1) / ((u * u).sum(axis=1) + 1e-8)
    s = s.reshape((n,) + (1,) * (cond.ndim - 1))
    return uncond * s + guidance * (cond - uncond * s)

"""Draw Things' samplers on the fast engine's flow models (FLUX.1, FLUX.2 Klein, Qwen-Image, Z-Image, ERNIE, FIBO):
mflux schedulers that keep the model's own noise schedule (its "linear" or "flow_match_euler_discrete" one, so
Trailing is what they already do) and do the update with flow_samplers.FlowMultistep (Euler A, DPM++ 2M, UniPC), or
use Draw Things' Substep nodes (999, 899… for under 10 steps) shifted the way the model shifts its own.

mflux builds a scheduler from its name; register() adds names "protoart:<kind>[:substep]:<base>", which
mlx_worker passes as generate_image(scheduler=…). Runs in the fast engine's Python (MLX)."""
import math

import mlx.core as mx
import numpy as np

import flow_samplers

KINDS = ("euler", "euler_a", "dpmpp_2m", "unipc", "lcm", "tcd", "plms", "er_sde")
BASES = ("linear", "flow_match_euler_discrete")


def name_for(kind, substep, base):
    return f"protoart:{kind}{':substep' if substep else ''}:{base}"


def _base_class(base):
    from mflux.models.common.schedulers.flow_match_euler_discrete_scheduler import FlowMatchEulerDiscreteScheduler
    from mflux.models.common.schedulers.linear_scheduler import LinearScheduler
    return FlowMatchEulerDiscreteScheduler if base == "flow_match_euler_discrete" else LinearScheduler


def _make(kind, substep, base):
    from mflux.models.common.schedulers.base_scheduler import BaseScheduler

    class ProtoartFlowScheduler(BaseScheduler):
        KIND, SUBSTEP, BASE = kind, substep, base

        def __init__(self, config):
            self.config = config
            self.base = _base_class(base)(config)
            self._mu = None
            self._seq = None
            self._build()

        # (mflux calls these on its own schedulers; the base does the work, then the Substep nodes are redone)
        def set_image_seq_len(self, image_seq_len):
            self._seq = int(image_seq_len)
            if hasattr(self.base, "set_image_seq_len"):
                self.base.set_image_seq_len(image_seq_len)
            self._build()

        def set_mu(self, mu):
            self._mu = float(mu)
            if hasattr(self.base, "set_mu"):
                self.base.set_mu(mu)
            self._build()

        def _build(self):
            n = int(self.config.num_inference_steps)
            raw = flow_samplers.substep_sigmas(n) if self.SUBSTEP else None
            if raw is None:
                self._sigmas = self.base.sigmas
                self._timesteps = getattr(self.base, "timesteps", mx.arange(n, dtype=mx.float32))
            else:
                self._sigmas = self._shift(np.array(raw[:-1], np.float64))
                base_ts = getattr(self.base, "timesteps", None)
                real = base_ts is not None and float(mx.max(base_ts)) > n  # (σ·1000, not step numbers)
                self._timesteps = self._sigmas[:-1] * 1000.0 if real else mx.arange(n, dtype=mx.float32)
            self._sig = [float(v) for v in np.array(self._sigmas, dtype=np.float64).reshape(-1)]
            self._solver, self._last = None, None

        def _shift(self, raw):
            """Draw Things shifts its manual nodes as each model shifts its own schedule."""
            from mflux.models.common.schedulers.flow_match_euler_discrete_scheduler import FlowMatchEulerDiscreteScheduler as FM
            from mflux.models.common.schedulers.linear_scheduler import LinearScheduler as LS
            mc = self.config.model_config
            if self.BASE == "linear":
                if getattr(mc, "requires_sigma_shift", False):
                    return LS.shift_sigmas(mx.array(raw, dtype=mx.float32), self.config)
                return mx.array(list(raw) + [0.0], dtype=mx.float32)
            mu = self._mu
            if mu is None and self._seq is not None:
                mu = FM._compute_empirical_mu(image_seq_len=self._seq, num_steps=len(raw))
            s = raw if mu is None else np.array([FM._time_shift_exponential(mu, 1.0, float(t)) for t in raw])
            return mx.array(list(s) + [0.0], dtype=mx.float32)

        @property
        def sigmas(self):
            return self._sigmas

        @property
        def timesteps(self):
            return self._timesteps

        def scale_model_input(self, latents, t):
            return self.base.scale_model_input(latents, t)

        def step(self, noise, timestep, latents, **kwargs):
            i = int(timestep)
            if self._solver is None or self._last is None or i <= self._last:  # (a new picture: start over)
                if self.KIND == "er_sde":  # 🎛 ER-SDE (Cui et al. 2023; as ComfyUI and Civitai run it on flow models)
                    er = flow_samplers.ErSde(self._sig)
                    self._solver = type("ErSdeSteps", (), {"step": staticmethod(lambda j, x, d, f: er.step(j, x, d, f()))})()
                else:
                    self._solver = flow_samplers.FlowMultistep(self._sig, self.KIND)
                self._key = [mx.random.key(1000003 + i)]
            self._last = i
            x = latents.astype(mx.float32)
            den = x - self._sig[i] * noise.astype(mx.float32)

            def fresh():
                self._key[0], sub = mx.random.split(self._key[0])
                return mx.random.normal(x.shape, key=sub)

            return self._solver.step(i, x, den, fresh).astype(latents.dtype)

    ProtoartFlowScheduler.__name__ = f"Protoart_{kind}_{'substep_' if substep else ''}{base}"
    return ProtoartFlowScheduler


def register():
    """Add every protoart:… name to mflux's scheduler registry (safe to call again)."""
    from mflux.models.common.schedulers import SCHEDULER_REGISTRY
    for kind in KINDS:
        for sub in (False, True):
            for base in BASES:
                nm = name_for(kind, sub, base)
                if nm not in SCHEDULER_REGISTRY:
                    SCHEDULER_REGISTRY[nm] = _make(kind, sub, base)


def default_base(model, model_config=None):
    """The schedule the model uses by itself: generate_image's own default, or (Z-Image) its rule."""
    import inspect
    try:
        p = inspect.signature(model.generate_image).parameters.get("scheduler")
    except (TypeError, ValueError):
        p = None
    if p is not None and isinstance(p.default, str):
        return p.default if p.default in BASES else None
    try:  # "if scheduler is None: scheduler = …" in the model's own code (ERNIE: "linear"; Z-Image: a rule)
        import re
        src = inspect.getsource(type(model).generate_image)
        m = re.search(r'if scheduler is None:\s*\n\s*scheduler = "(\w+)"\s*\n', src)
        if m:
            return m.group(1) if m.group(1) in BASES else None
    except (OSError, TypeError):
        pass
    mc = model_config or getattr(model, "model_config", None)
    return "flow_match_euler_discrete" if mc is not None and getattr(mc, "supports_guidance", False) else "linear"


def scheduler_for(model, sampler_id):
    """sampler id from the app (e.g. "dpmpp_2m", "euler_a_substep") → the scheduler name for generate_image, or None
    to leave the model's own sampler (Euler)."""
    sid = flow_samplers.resolve(sampler_id)  # (Draw Things' names: "UniPC Trailing" is UniPC here…)
    substep = sid.endswith("_substep")
    kind = sid[: -len("_substep")] if substep else sid
    if kind in ("flow_euler", "", "default"):
        kind = "euler"
    if kind not in KINDS or (kind == "euler" and not substep):
        return None
    base = default_base(model)
    if base is None:
        return None
    register()
    return name_for(kind, substep, base)

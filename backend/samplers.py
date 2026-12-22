"""Sampler catalogue.

Each entry maps a friendly sampler id to a diffusers scheduler class plus config overrides.
The scheduler is always built from the loaded model's own scheduler config, so things
like beta schedules and prediction type stay correct for that model.

SD 1.5 / SDXL are noise-prediction models and support the full classic set.
ERNIE-Image is a flow-matching model, so only flow-matching samplers apply.
"""

# id: (label, scheduler class name, overrides, needs)
UNET_SAMPLERS = {
    "euler":              ("Euler", "EulerDiscreteScheduler", {}, None),
    "euler_karras":       ("Euler Karras", "EulerDiscreteScheduler", {"use_karras_sigmas": True}, None),
    "euler_a":            ("Euler A (Euler Ancestral)", "EulerAncestralDiscreteScheduler", {}, None),
    "heun":               ("Heun", "HeunDiscreteScheduler", {}, None),
    "dpm2_karras":        ("DPM2 Karras", "KDPM2DiscreteScheduler", {"use_karras_sigmas": True}, None),
    "dpm2_a_karras":      ("DPM2 Ancestral Karras", "KDPM2AncestralDiscreteScheduler", {"use_karras_sigmas": True}, None),
    "dpmpp_2m":           ("DPM++ 2M", "DPMSolverMultistepScheduler", {"algorithm_type": "dpmsolver++", "solver_order": 2}, None),
    "dpmpp_2m_karras":    ("DPM++ 2M Karras", "DPMSolverMultistepScheduler", {"algorithm_type": "dpmsolver++", "solver_order": 2, "use_karras_sigmas": True}, None),
    "dpmpp_2m_beta":      ("DPM++ 2M Beta", "DPMSolverMultistepScheduler", {"algorithm_type": "dpmsolver++", "solver_order": 2, "use_beta_sigmas": True}, "scipy"),
    "dpmpp_2m_sde_karras": ("DPM++ 2M SDE Karras", "DPMSolverMultistepScheduler", {"algorithm_type": "sde-dpmsolver++", "solver_order": 2, "use_karras_sigmas": True}, None),
    "dpmpp_3m_sde_karras": ("DPM++ 3M SDE Karras", "DPMSolverMultistepScheduler", {"algorithm_type": "sde-dpmsolver++", "solver_order": 3, "use_karras_sigmas": True}, None),
    "dpmpp_sde_karras":   ("DPM++ SDE Karras", "DPMSolverSDEScheduler", {"use_karras_sigmas": True}, "torchsde"),
    "dpmpp_2s_karras":    ("DPM++ 2S Karras", "DPMSolverSinglestepScheduler", {"use_karras_sigmas": True}, None),
    # newer ones (as in Forge / ComfyUI): exponential and Lu noise schedules, Beta for Euler, SA-Solver
    "dpmpp_2m_sde_exp":   ("DPM++ 2M SDE Exponential", "DPMSolverMultistepScheduler", {"algorithm_type": "sde-dpmsolver++", "solver_order": 2, "use_exponential_sigmas": True}, None),
    "dpmpp_3m_sde_exp":   ("DPM++ 3M SDE Exponential", "DPMSolverMultistepScheduler", {"algorithm_type": "sde-dpmsolver++", "solver_order": 3, "use_exponential_sigmas": True}, None),
    "dpmpp_2m_lu":        ("DPM++ 2M Lu (good at few steps)", "DPMSolverMultistepScheduler", {"algorithm_type": "dpmsolver++", "solver_order": 2, "use_lu_lambdas": True}, None),
    "euler_beta":         ("Euler Beta", "EulerDiscreteScheduler", {"use_beta_sigmas": True}, "scipy"),
    "sa_solver":          ("SA-Solver", "SASolverScheduler", {}, None),
    "unipc":              ("UniPC", "UniPCMultistepScheduler", {}, None),
    "unipc_karras":       ("UniPC Karras", "UniPCMultistepScheduler", {"use_karras_sigmas": True}, None),
    "deis":               ("DEIS", "DEISMultistepScheduler", {}, None),
    "lms_karras":         ("LMS Karras", "LMSDiscreteScheduler", {"use_karras_sigmas": True}, "scipy"),
    "ddim":               ("DDIM", "DDIMScheduler", {}, None),
    "pndm":               ("PLMS (PNDM)", "PNDMScheduler", {}, None),
    "lcm":                ("LCM (use with an LCM LoRA)", "LCMScheduler", {}, None),
    "tcd":                ("TCD (use with a TCD LoRA)", "TCDScheduler", {}, None),
    # 🎛 the rest of Draw Things' set: "Trailing" spacing (the last step lands at the very end of the noise, which
    # few-step and v-prediction models want), "AYS" (NVIDIA's Align Your Steps schedules for SD 1.5 / SDXL) and
    # "Substep" (fixed 999, 899, 799… steps for under 10 steps, what Lightning / Hyper models were distilled on)
    "euler_a_trailing":   ("Euler A Trailing", "EulerAncestralDiscreteScheduler", {"timestep_spacing": "trailing"}, None),
    "euler_a_ays":        ("Euler A AYS", "EulerAncestralDiscreteScheduler", {"_sched": "ays"}, None),
    "euler_a_substep":    ("Euler A Substep (under 10 steps)", "EulerAncestralDiscreteScheduler", {"_sched": "substep"}, None),
    "dpmpp_2m_trailing":  ("DPM++ 2M Trailing", "DPMSolverMultistepScheduler", {"algorithm_type": "dpmsolver++", "solver_order": 2, "timestep_spacing": "trailing"}, None),
    "dpmpp_2m_ays":       ("DPM++ 2M AYS", "DPMSolverMultistepScheduler", {"algorithm_type": "dpmsolver++", "solver_order": 2, "_sched": "ays"}, None),
    "dpmpp_sde_trailing": ("DPM++ SDE Trailing", "DPMSolverSDEScheduler", {"timestep_spacing": "trailing"}, "torchsde"),
    "dpmpp_sde_ays":      ("DPM++ SDE AYS", "DPMSolverSDEScheduler", {"_sched": "ays"}, "torchsde"),
    "dpmpp_sde_substep":  ("DPM++ SDE Substep (under 10 steps)", "DPMSolverSDEScheduler", {"_sched": "substep"}, "torchsde"),
    "ddim_trailing":      ("DDIM Trailing", "DDIMScheduler", {"timestep_spacing": "trailing"}, None),
    "unipc_trailing":     ("UniPC Trailing", "UniPCMultistepScheduler", {"timestep_spacing": "trailing"}, None),
    "unipc_ays":          ("UniPC AYS", "UniPCMultistepScheduler", {"_sched": "ays"}, None),
    "tcd_trailing":       ("TCD Trailing (use with a TCD LoRA)", "TCDScheduler", {"timestep_spacing": "trailing"}, None),
    # 🎛 ER-SDE (Cui et al. 2023, MIT reference code; ComfyUI's and Civitai's er_sde): er_sde_sched.py
    "er_sde":             ("ER-SDE", "ERSDEScheduler", {"use_karras_sigmas": True}, None),
}

# The flow samplers the fast engine's models can use (mflux_samplers.py) and MOSS-Image (moss_worker.py): Draw Things'
# set as it runs on flow models. "Trailing" and "AYS" are these models' own schedule already (AYS has no flow
# schedules: Draw Things uses Trailing for them), so they aren't listed twice; DDIM on a flow model is plain Euler.
FLOW_DT = {
    "euler_a":          ("Euler A (Euler Ancestral)", None, {}, None),
    "dpmpp_2m":         ("DPM++ 2M", None, {}, None),
    "unipc":            ("UniPC", None, {}, None),
    "euler_substep":    ("Euler Substep (under 10 steps)", None, {}, None),
    "euler_a_substep":  ("Euler A Substep (under 10 steps)", None, {}, None),
    "dpmpp_2m_substep": ("DPM++ 2M Substep (under 10 steps)", None, {}, None),
    "er_sde":           ("ER-SDE", None, {}, None),  # (Cui et al. 2023; flow_samplers.ErSde, as ComfyUI runs it)
    # 🎛 the rest of Draw Things' list, as it runs them on a flow model (flow_samplers.resolve): Trailing / AYS /
    # Karras are the model's own schedule there, DDIM is Euler, PLMS the linear multistep; LCM and TCD (for LCM / TCD
    # LoRAs and few steps) noise the guess again each step
    "dpmpp_2m_karras":  ("DPM++ 2M Karras", None, {}, None),
    "pndm":             ("PLMS", None, {}, None),
    "ddim":             ("DDIM", None, {}, None),
    "lcm":              ("LCM", None, {}, None),
    "tcd":              ("TCD", None, {}, None),
    "tcd_trailing":     ("TCD Trailing", None, {}, None),
    "dpmpp_2m_trailing": ("DPM++ 2M Trailing", None, {}, None),
    "euler_a_trailing": ("Euler A Trailing", None, {}, None),
    "ddim_trailing":    ("DDIM Trailing", None, {}, None),
    "unipc_trailing":   ("UniPC Trailing", None, {}, None),
    "dpmpp_2m_ays":     ("DPM++ 2M AYS", None, {}, None),
    "euler_a_ays":      ("Euler A AYS", None, {}, None),
    "unipc_ays":        ("UniPC AYS", None, {}, None),
}
# (MOSS-Image also runs DPM++ SDE: two model calls a step, which the fast engine's one-call steps can't do)
MOSS_SDE = {
    "dpmpp_sde_karras":  ("DPM++ SDE Karras (2 model calls a step)", None, {}, None),
    "dpmpp_sde_substep": ("DPM++ SDE Substep (under 10 steps)", None, {}, None),
    "dpmpp_sde_trailing": ("DPM++ SDE Trailing (2 model calls a step)", None, {}, None),
    "dpmpp_sde_ays":     ("DPM++ SDE AYS (2 model calls a step)", None, {}, None),
}
# The fast engine's models whose sampler can be changed (Krea 2, FLUX 3, Ideogram 4, FIBO 2, MiniMax-H3 sample their
# own way); mlx_worker.MFLUX_SAMPLER_FAMILIES is the same list on the worker's side.
MFLUX_FLOW = ("flux", "flux2", "zimage", "qwen", "qwen21", "ernie", "fibo")

FLOW_SAMPLERS = {
    "flow_euler":            ("Flow Euler (default)", "FlowMatchEulerDiscreteScheduler", {}, None),
    "flow_euler_stochastic": ("Flow Euler Stochastic", "FlowMatchEulerDiscreteScheduler", {"stochastic_sampling": True}, None),
    "flow_euler_karras":     ("Flow Euler Karras", "FlowMatchEulerDiscreteScheduler", {"use_karras_sigmas": True}, None),
    "flow_euler_beta":       ("Flow Euler Beta", "FlowMatchEulerDiscreteScheduler", {"use_beta_sigmas": True}, "scipy"),
}

# model types that run one flow sampler (Euler, as each was made): the fast engine, MOSS-Image and MiniMax-H3
ONE_FLOW = ("flux", "flux2", "flux3", "zimage", "qwen21", "krea2", "fibo2", "ideogram4", "moss", "h3")
DEFAULTS = {"sd15": "dpmpp_2m_karras", "sdxl": "dpmpp_2m_karras", "ernie": "flow_euler", **{f: "flow_euler" for f in ONE_FLOW},
            "other": "default"}

# Recommended step counts (common community guidance for SD 1.5 / SDXL). Each value is
# (recommended, low end of the useful range, high end). Fast converging solvers need fewer steps;
# ancestral/SDE samplers keep changing the image, so they benefit from a few more.
RECOMMENDED_STEPS = {
    "euler": (30, 20, 40), "euler_karras": (30, 20, 40), "euler_a": (30, 20, 40),
    "heun": (20, 15, 30),  # two model evaluations per step: slower, so fewer steps
    "dpm2_karras": (20, 15, 30), "dpm2_a_karras": (25, 20, 35),
    "dpmpp_2m": (25, 20, 30), "dpmpp_2m_karras": (25, 20, 30), "dpmpp_2m_beta": (25, 20, 30),
    "dpmpp_2m_sde_karras": (25, 20, 35), "dpmpp_3m_sde_karras": (30, 25, 40),
    "dpmpp_sde_karras": (18, 12, 25), "dpmpp_2s_karras": (20, 15, 25),
    "dpmpp_2m_sde_exp": (25, 20, 35), "dpmpp_3m_sde_exp": (30, 25, 40), "dpmpp_2m_lu": (16, 12, 22),
    "euler_beta": (28, 20, 40), "sa_solver": (25, 20, 35),
    "unipc": (18, 12, 25), "unipc_karras": (18, 12, 25), "deis": (20, 15, 25),
    "lms_karras": (30, 25, 40), "ddim": (45, 30, 50), "pndm": (50, 40, 60),
    "lcm": (6, 4, 8), "tcd": (6, 4, 8),
    "euler_a_trailing": (30, 20, 40), "euler_a_ays": (10, 8, 20), "euler_a_substep": (4, 1, 9),
    "dpmpp_2m_trailing": (25, 20, 30), "dpmpp_2m_ays": (10, 8, 20), "dpmpp_sde_trailing": (18, 12, 25),
    "dpmpp_sde_ays": (10, 8, 20), "dpmpp_sde_substep": (4, 1, 9), "ddim_trailing": (30, 20, 50),
    "unipc_trailing": (18, 12, 25), "unipc_ays": (10, 8, 20), "tcd_trailing": (6, 4, 8), "er_sde": (20, 15, 30),
}
# Flow samplers (ERNIE): the right count depends on the model (Turbo 8, base 50), so the
# model's own default is used; these are multipliers on it.
FLOW_STEP_FACTOR = {"flow_euler": 1.0, "flow_euler_stochastic": 1.0, "flow_euler_karras": 1.0, "flow_euler_beta": 1.0,
                    "dpmpp_2m": 0.75, "unipc": 0.75,  # (the multistep ones get there in fewer steps)
                    # 🎛 Draw Things' names on a flow model (1.6.50): each as the sampler it runs (flow_samplers.resolve)
                    "dpmpp_2m_karras": 0.75, "dpmpp_2m_trailing": 0.75, "dpmpp_2m_ays": 0.75,
                    "unipc_trailing": 0.75, "unipc_ays": 0.75, "plms": 1.0, "pndm": 1.0, "ddim": 1.0, "ddim_trailing": 1.0,
                    "euler_a": 1.0, "euler_a_trailing": 1.0, "euler_a_ays": 1.0, "lcm": 1.0, "tcd": 1.0, "tcd_trailing": 1.0,
                    "er_sde": 1.0, "dpmpp_sde": 0.5, "dpmpp_sde_karras": 0.5, "dpmpp_sde_trailing": 0.5, "dpmpp_sde_ays": 0.5}
# (DPM++ SDE makes two model calls a step: half the steps take the same time)

# 🎛 guidance that suits a sampler on SD 1.5 / SDXL when it isn't the model's own (LCM and TCD are made for a
# consistency LoRA, which wants guidance near 1); and a one-line note for each new one, shown with ★ Recommended
SAMPLER_CFG = {"lcm": 1.5, "tcd": 1.5, "tcd_trailing": 1.5}
SAMPLER_NOTE = {
    "lcm": "for an LCM LoRA: 4–8 steps, guidance 1–2",
    "tcd": "for a TCD LoRA (or Hyper-SD): 4–8 steps, guidance 1–2", "tcd_trailing": "for a TCD LoRA: 4–8 steps, guidance 1–2",
    "euler_a_ays": "Align Your Steps: as good in 10 steps as most in 25", "dpmpp_2m_ays": "Align Your Steps: as good in 10 steps as most in 25",
    "dpmpp_sde_ays": "Align Your Steps: 10 steps", "unipc_ays": "Align Your Steps: 10 steps",
    "euler_a_substep": "for Lightning / Hyper models", "dpmpp_sde_substep": "for Lightning / Hyper models",
    "euler_a_trailing": "trailing spacing: for v-prediction models and few steps", "dpmpp_2m_trailing": "trailing spacing: for v-prediction models",
    "dpmpp_sde_trailing": "trailing spacing", "ddim_trailing": "trailing spacing: for v-prediction models", "unipc_trailing": "trailing spacing",
    "pndm": "PLMS: smooth but needs more steps (40–60)", "ddim": "steady and repeatable; 30–50 steps",
    "er_sde": "crisp detail in about 20 steps (as on Civitai)", "plms": "the linear multistep sampler",
    # (the main picks: what each is best at)
    "dpmpp_2m_karras": "the all-rounder: fast and clean", "unipc": "quick: good in few steps", "euler_a": "soft and varied (Pony, Illustrious)",
    "dpmpp_2m_sde_karras": "best detail", "dpmpp_sde_karras": "best detail (2 model calls a step: slower)",
    "dpmpp_3m_sde_exp": "fine detail at 30+ steps", "dpmpp_2m_sde_exp": "fine detail",
}
FLOW_NOTE = {"lcm": "for an LCM-style LoRA or a few-step model; noises again each step", "tcd": "for a TCD-style LoRA or a few-step model",
             "tcd_trailing": "for a TCD-style LoRA or a few-step model", "pndm": "the linear multistep sampler",
             "ddim": "on this model: Euler", "ddim_trailing": "on this model: Euler",
             "er_sde": "crisp detail, a little noise each step (as on Civitai)",
             # (the main picks: fastest → best quality)
             "euler_substep": "the fastest", "flow_euler": "the model's own: fast", "unipc": "quick and clean",
             "dpmpp_2m": "best detail", "euler_a": "livelier skin and texture", "euler_a_substep": "livelier",
             "dpmpp_2m_substep": "more detail", "dpmpp_sde": "best detail (2 model calls a step: slower)"}


def recommended_steps(family, sampler_id, model_default=None):
    """Return (recommended, low, high) for a sampler; None if unknown."""
    if str(sampler_id).endswith("_substep") and (family == "ernie" or family in ONE_FLOW):
        n = min(9, int(model_default or 8))
        return (n, 1, 9)
    if family == "ernie" or family in ONE_FLOW:
        if not model_default:
            return None
        n = max(1, round(model_default * FLOW_STEP_FACTOR.get(sampler_id, 1.0)))
        return (n, max(1, round(n * 0.75)), round(n * 1.5))
    return RECOMMENDED_STEPS.get(sampler_id)


OTHER_SAMPLERS = {"default": ("Model default", None, {}, None)}  # models added from Hugging Face


def label(sampler_id):
    """🎛 A sampler's name for the queue ("Euler A", "DPM++ 2M Karras"…) from any table; "" when unknown or not set."""
    if not sampler_id:
        return ""
    sid = str(sampler_id)
    if sid == "er_sde":
        return "ER-SDE"  # (every table)
    if sid == "dpmpp_sde":
        return "DPM++ SDE"
    for t in (UNET_SAMPLERS, FLOW_SAMPLERS, FLOW_DT, MOSS_SDE, OTHER_SAMPLERS):
        if sid in t:
            return t[sid][0].split(" (")[0]
    return sid.replace("_", " ")


def table_for(family):
    if family == "ernie":
        return FLOW_SAMPLERS
    if family == "moss":  # MOSS-Image: its Euler, or 🎛 er_sde (flow_samplers.py; what Civitai's generator uses), DPM++ SDE, and Draw Things' flow set
        return {"flow_euler": FLOW_SAMPLERS["flow_euler"], "er_sde": ("ER-SDE (as Civitai)", None, {}, None),
                "dpmpp_sde": ("DPM++ SDE (2 model calls a step: about twice as slow)", None, {}, None), **FLOW_DT, **MOSS_SDE}
    if family in MFLUX_FLOW:  # the fast engine's flow models: their Euler, and Draw Things' flow set (mflux_samplers.py)
        return {"flow_euler": FLOW_SAMPLERS["flow_euler"], **FLOW_DT}
    if family in ONE_FLOW:
        return {"flow_euler": FLOW_SAMPLERS["flow_euler"]}  # these use their own flow sampler
    if family in ("sd15", "sdxl"):
        return UNET_SAMPLERS
    return OTHER_SAMPLERS


def list_for(family, engine=""):
    """The samplers a model can really use: a fast-engine (MLX) ERNIE runs its own flow Euler only (the scheduler
    table is for the standard engine), so it isn't offered samplers that would be ignored."""
    if engine == "mlx" and family == "ernie":  # (the fast engine's ERNIE: the flow set, not the standard engine's table)
        return [{"id": k, "label": v[0], "default": k == "flow_euler", "steps": None}
                for k, v in {"flow_euler": FLOW_SAMPLERS["flow_euler"], **FLOW_DT}.items()]
    flow = family == "ernie" or family in ONE_FLOW  # (a flow model's step count is its own: 4 for Klein, 8 for Turbo…)
    out = []
    for k, v in table_for(family).items():
        row = {"id": k, "label": v[0], "default": k == DEFAULTS.get(family),
               "steps": list(RECOMMENDED_STEPS[k]) if k in RECOMMENDED_STEPS and not flow else None}
        if flow:  # ★ recommended: the model's own step count times this (Substep: under 10), worked out in the app
            row["factor"] = FLOW_STEP_FACTOR.get(k, 1.0)
            if k.endswith("_substep"):
                row["max_steps"] = 9
            if FLOW_NOTE.get(k):
                row["note"] = FLOW_NOTE[k]
        else:
            if k in SAMPLER_CFG:
                row["cfg"] = SAMPLER_CFG[k]
            if SAMPLER_NOTE.get(k):
                row["note"] = SAMPLER_NOTE[k]
        out.append(row)
    return out


def build_scheduler(family, sampler_id, base_config):
    """Create a diffusers scheduler instance for the given sampler id."""
    import diffusers  # imported lazily so the catalogue can be tested without torch

    table = table_for(family)
    if sampler_id not in table:
        sampler_id = DEFAULTS.get(family, next(iter(table)))
    _, cls_name, overrides, _ = table[sampler_id]
    sched = overrides.get("_sched")
    overrides = {k: v for k, v in overrides.items() if not k.startswith("_")}
    if cls_name is None:  # keep the model's own scheduler (rebuilt fresh from its config)
        import importlib
        cls = getattr(diffusers, base_config.get("_class_name", ""), None)
        return (cls.from_config(base_config) if cls else None), sampler_id
    if cls_name == "ERSDEScheduler":  # (our own: er_sde_sched.py)
        import er_sde_sched
        cls = er_sde_sched.ERSDEScheduler
    else:
        cls = getattr(diffusers, cls_name, None)
    if cls is None:  # an older diffusers without this scheduler: the model type's default instead
        sampler_id = DEFAULTS.get(family, next(iter(table)))
        _, cls_name, overrides, _ = table[sampler_id]
        cls = getattr(diffusers, cls_name)
        sched = None
    if sched:  # 🎛 AYS / Substep: the scheduler's own maths on Draw Things' step list (dt_schedules.py)
        import dt_schedules
        cls = dt_schedules.with_schedule(cls, sched, "sdxl" if family == "sdxl" else "sd15")
        if getattr(cls, "_pa_karras_hook", False):  # (it makes its steps through the Karras hook)
            overrides = {**overrides, "use_karras_sigmas": True}
    return cls.from_config(base_config, **overrides), sampler_id

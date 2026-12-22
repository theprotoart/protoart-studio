"""🎛 Every sampler in Draw Things' list is offered (SD 1.5 / SDXL all of them; flow models run each name the way
Draw Things does), and the new flow samplers (LCM, TCD, PLMS) land on the picture."""
import numpy as np

import flow_samplers
import samplers

DT = ["UniPC", "DPM++ 2M Karras", "Euler A", "DPM++ SDE Karras", "PLMS", "DDIM", "LCM", "Euler A Substep", "DPM++ SDE Substep",
      "TCD", "TCD Trailing", "DPM++ 2M Trailing", "Euler A Trailing", "DPM++ SDE Trailing", "DDIM Trailing", "UniPC Trailing",
      "DPM++ 2M AYS", "Euler A AYS", "DPM++ SDE AYS", "UniPC AYS"]


def _labels(family):
    return [x["label"] for x in samplers.list_for(family)]


def test_all_draw_things_names_on_sd_and_moss():
    for fam in ("sd15", "sdxl", "moss"):
        labs = _labels(fam)
        missing = [n for n in DT if not any(l == n or l.startswith(n + " ") for l in labs)]
        assert not missing, (fam, missing)


def test_flow_models_get_all_but_two_call_sde():
    labs = _labels("flux2")
    missing = [n for n in DT if not any(l == n or l.startswith(n + " ") for l in labs)]
    assert all("SDE" in n for n in missing), missing
    assert all(x["steps"] is None for x in samplers.list_for("flux2"))  # (the model's own step count)


def test_every_flow_name_resolves_to_a_kind():
    for sid in samplers.table_for("flux2"):
        if sid == "flow_euler":
            continue
        k = flow_samplers.resolve(sid)
        k = k[: -len("_substep")] if k.endswith("_substep") else k
        assert k in flow_samplers.ONE_CALL_KINDS, sid


def test_new_kinds_reach_the_picture():
    rng = np.random.default_rng(0)
    target = rng.normal(size=(4, 4))
    sig = list(np.linspace(1.0, 0.0, 9))
    for kind in ("lcm", "tcd", "plms"):
        x = rng.normal(size=(4, 4))
        fs = flow_samplers.FlowMultistep(sig, kind)
        for i in range(len(sig) - 1):
            x = fs.step(i, x, target, lambda: rng.normal(size=(4, 4)))
        assert np.allclose(x, target, atol=1e-6), kind


def test_recommended_settings_for_each():
    sd = {x["id"]: x for x in samplers.list_for("sdxl")}
    for sid in ("lcm", "tcd", "tcd_trailing", "euler_a_ays", "dpmpp_2m_ays", "unipc_ays", "dpmpp_sde_ays", "euler_a_substep",
                "dpmpp_sde_substep", "er_sde", "ddim_trailing", "unipc_trailing", "pndm"):
        assert sd[sid]["steps"], sid
        assert sd[sid].get("note"), sid
    assert sd["lcm"]["cfg"] == 1.5 and sd["tcd"]["cfg"] == 1.5
    fl = {x["id"]: x for x in samplers.list_for("flux2")}
    assert all("factor" in x for x in fl.values())
    assert fl["dpmpp_2m_ays"]["factor"] == 0.75 and fl["euler_substep"]["max_steps"] == 9 and fl["er_sde"]["factor"] == 1.0
    ms = {x["id"]: x for x in samplers.list_for("moss")}
    assert ms["dpmpp_sde_karras"]["factor"] == 0.5  # (two model calls a step)


def test_menu_recommends_and_groups():
    from pathlib import Path
    js = (Path(__file__).resolve().parents[2] / "app" / "renderer" / "app.js").read_text()
    assert 'flux2: { fast: ["euler_substep", "flow_euler", "unipc"], quality: ["dpmpp_2m", "er_sde", "euler_a"] }' in js
    assert "restGroups" in js and "📐 Align Your Steps" in js and "🧪 With an LCM or TCD LoRA" in js and "samplerOpt(sm)" in js
    notes = {x["id"]: x.get("note") for x in samplers.list_for("zimage")}
    assert notes["dpmpp_2m"] == "best detail" and notes["euler_substep"] == "the fastest" and notes["er_sde"]

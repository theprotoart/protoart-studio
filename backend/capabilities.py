"""📋 What the fast engine can do (plan step 4): one table, read by Create's 🔥 / 🐌 line before a picture starts
(the `fast_check` command) and by the engine when it makes the picture (engine.generate → sdxl_mlx.why_not), so the
two always give the same reasons. A new feature on the fast engine is one line here.

SD 1.5 / SDXL / Pony on the fast engine: each entry is (id, the words shown, does this picture use it in a way the
fast engine can't do yet). `flags` are worked out by the caller: the engine from what it has prepared, `fast_check`
from the request alone (cheap checks only: no model is loaded).
"""
import re

SD_FAST = (
    ("controlnet", "a ControlNet the fast engine can't read yet", lambda f: f.get("control") and not f.get("control_fast")),
    ("image_prompt", "an image prompt (not on this Mac yet, or not checked)", lambda f: f.get("ip") and not f.get("ip_fast")),
    ("keep_face", "Keep the face (InstantID, or FaceID not on this Mac yet / not checked)",
     lambda f: f.get("instant_id") or (f.get("face_id") and not f.get("face_fast"))),
    ("only_masked", "painting only the painted area (Only the painted part)",
     lambda f: f.get("mask") and f.get("only_masked") and not f.get("outpaint")),
    ("inpaint_model", "an inpainting model", lambda f: f.get("mask") and f.get("inpaint_model")),
    ("small_change", "Small change", lambda f: f.get("small_change")),
    ("regions", "regions", lambda f: f.get("regions")),
    ("seamless", "Seamless", lambda f: f.get("seamless")),
    ("prompt_editing", "prompt editing", lambda f: f.get("prompt_editing")),
    ("layout", "layout boxes", lambda f: f.get("layout")),
    ("pt_embedding", "a .pt embedding", lambda f: f.get("pt_embedding")),
)


def sd_blockers(flags):
    """[(id, words)] of what keeps this picture off the fast engine."""
    return [(i, words) for i, words, test in SD_FAST if test(flags)]


def sd_used(flags):
    """{words: True/False}: the form sdxl_mlx.why_not reads."""
    return {words: bool(test(flags)) for _, words, test in SD_FAST}


def region_prompts_on(rg):
    return bool(rg and rg.get("on", True) and len([x for x in rg.get("prompts") or [] if isinstance(x, str) and x.strip()]) >= 2)


_PT = re.compile(r"<?embedding:([^>,\s]+)", re.I)


def quick_flags(args, spec, family):
    """The flags from a Create request alone, for the 🔥 / 🐌 line (no picture, model or face is opened)."""
    import prompt_edit
    cc = args.get("cc") if isinstance(args.get("cc"), dict) else args.get("control") if isinstance(args.get("control"), dict) else None
    control = bool(cc and (cc.get("image") or cc.get("src")) and cc.get("type"))
    control_fast = False
    if control:
        try:
            import controlnet as cnet
            control_fast = cnet.mlx_file(cc["type"]) is not None
        except Exception:  # noqa: BLE001
            control_fast = False
    ip = isinstance(args.get("ip_adapter"), dict) and bool(args["ip_adapter"].get("image"))
    ip_fast = False
    if ip:
        try:
            import engine
            ip_fast = bool(engine.fast_ip_checked())
        except Exception:  # noqa: BLE001
            ip_fast = False
    fid = isinstance(args.get("face_id"), dict) and bool(args["face_id"].get("image"))
    face_fast = False
    if fid and family == "sd15":
        try:
            import engine
            face_fast = bool(engine.fast_ip_checked())
        except Exception:  # noqa: BLE001
            face_fast = False
    prompt = args.get("prompt") or ""
    return {
        "control": control, "control_fast": control_fast, "ip": ip, "ip_fast": ip_fast,
        "instant_id": isinstance(args.get("instant_id"), dict) and bool(args["instant_id"].get("image")),
        "face_id": fid, "face_fast": face_fast,
        "mask": bool(args.get("mask")), "only_masked": bool(args.get("only_masked")), "outpaint": bool(args.get("outpaint")),
        "inpaint_model": bool((spec or {}).get("inpaint")),
        "small_change": float(args.get("var_strength") or 0) > 0,
        "regions": region_prompts_on(args.get("regions") if isinstance(args.get("regions"), dict) else None),
        "seamless": bool(args.get("seamless")),
        "prompt_editing": prompt_edit.has_edits(prompt),
        "layout": bool(args.get("layout")),
        "pt_embedding": False,  # (known once the embeddings are read; the engine says so in the ⏱ report)
    }

"""✍️ FIBO 2.0 captions: FIBO was trained on long JSON captions (Bria's VGL: short_description, objects, background,
lighting, aesthetics, camera, style). A caption naming each person, where they are and what they look at fixed the
jazz-club test (plain words gave three men instead of a couple, facing the wrong way). Two writers:

* quick: the app's own small prompt writer (Qwen2.5 1.5B / 3B, Apache-2.0, seconds). Small models write broken JSON,
  so it fills in a short form of labelled lines and the JSON is built here from them (`build`).
* detailed: Bria's FIBO-vlm (a Qwen3-VL model trained to write these captions; mflux's FiboVLM, shrunk to 4-bit while
  loading). On an 8 GB M1: ~9 minutes a caption, peak 8.5 GB; run before FIBO 2 loads.

Protoart Studio's own (Apache-2.0); the field names follow mflux's FIBO 2 caption check (bria-vgl 0.10.0)."""
import json
import re

SYSTEM = """You plan photos and pictures for an image model. Read the request and fill in this form, one line per field,
in English, nothing else. Keep every person, thing and detail the request asks for; add only what makes the picture
clear. Each SUBJECT line is one person or main thing: what it is and looks like | where it is in the picture | what it
is doing and where it looks. Up to 4 SUBJECT lines.

SUMMARY: one or two sentences: the whole picture
SUBJECT: description | position (e.g. center, left foreground, background right) | action and where it looks
SETTING: the place and what is around
LIGHT: the light | where it comes from
MOOD: the feeling and the main colours
CAMERA: angle | lens | depth of field
STYLE: photograph, oil painting, 3D render, anime illustration…
TEXT: words that must appear in the picture, or none"""

EXAMPLE_IN = "a grandmother teaching her grandson to bake bread in a sunny farmhouse kitchen, photo"
EXAMPLE_OUT = """SUMMARY: A warm documentary photo of a grandmother teaching her young grandson to knead bread dough at a wooden table in a sunny farmhouse kitchen.
SUBJECT: an elderly woman with silver hair in a bun, floral apron, flour on her hands | center left, behind the table | kneading dough, smiling and looking at the boy
SUBJECT: a boy about seven years old in a striped t-shirt, flour on his cheek | center right, standing on a stool | pressing the dough with both small hands, looking down at it in concentration
SETTING: a farmhouse kitchen with a big wooden table dusted with flour, a bowl, a rolling pin, shelves of jars, a window behind
LIGHT: soft morning sunlight | from the window on the left
MOOD: warm, tender and homely; cream, honey and soft greens
CAMERA: eye level | 35mm | shallow depth of field, both faces sharp
STYLE: photograph
TEXT: none"""

FIELDS = ("SUMMARY", "SUBJECT", "SETTING", "LIGHT", "MOOD", "CAMERA", "STYLE", "TEXT")


def messages(prompt):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": EXAMPLE_IN},
            {"role": "assistant", "content": EXAMPLE_OUT},
            {"role": "user", "content": f"{prompt}\n(Fill in the form in English, one line per field.)"}]


def _parts(v, n):
    p = [x.strip(" .;") for x in str(v).split("|")]
    return (p + [""] * n)[:n]


def parse(text):
    """The form's lines -> {"SUMMARY": str, "SUBJECT": [str, ...], ...}."""
    out = {"SUBJECT": []}
    for line in str(text or "").splitlines():
        m = re.match(r"\s*\**\s*([A-Z]+)\s*\**\s*:\s*(.+)$", line.strip())
        if not m or m.group(1) not in FIELDS:
            continue
        key, val = m.group(1), m.group(2).strip()
        if key == "SUBJECT":
            if len(out["SUBJECT"]) < 4:
                out["SUBJECT"].append(val)
        elif key not in out:
            out[key] = val
    return out


def build(form, prompt):
    """A FIBO caption (dict) from the parsed form; the user's own words stay in the description. Missing fields are
    left out (FIBO drops empty values anyway)."""
    summary = (form.get("SUMMARY") or "").strip() or prompt.strip()
    cap = {"short_description": summary}
    objs = []
    for s in form.get("SUBJECT") or []:
        desc, where, action = _parts(s, 3)
        if not desc:
            continue
        o = {"description": desc}
        if where:
            o["location"] = where
        if action:
            o["action"] = action
        objs.append(o)
    if objs:
        cap["objects"] = objs
    if form.get("SETTING"):
        cap["background_setting"] = form["SETTING"].strip()
    if form.get("LIGHT"):
        cond, direction = _parts(form["LIGHT"], 2)
        cap["lighting"] = {k: v for k, v in (("conditions", cond), ("direction", direction)) if v}
    if form.get("MOOD"):
        mood, *colours = [x.strip() for x in form["MOOD"].split(";")]
        cap["aesthetics"] = {k: v for k, v in (("mood_atmosphere", mood), ("color_scheme", "; ".join(colours))) if v}
    if form.get("CAMERA"):
        angle, lens, dof = _parts(form["CAMERA"], 3)
        cap["photographic_characteristics"] = {k: v for k, v in (("camera_angle", angle), ("lens_focal_length", lens),
                                                                  ("depth_of_field", dof)) if v}
    if form.get("STYLE"):
        cap["style_medium"] = form["STYLE"].strip()
    text = (form.get("TEXT") or "").strip()
    if text and text.lower().strip(". ") not in ("none", "no", "no text", "-"):
        cap["text_render"] = [{"text": t.strip(" \"'“”")} for t in re.split(r'"\s*,\s*"|;', text) if t.strip(" \"'“”")][:4]
    quoted = [a or b for a, b in re.findall(r'"([^"]{1,80})"|“([^”]{1,80})”', prompt)]
    if quoted:  # 🔤 words you put in quotes are what the picture must say, exactly (FIBO draws text_render)
        have = {t["text"] for t in cap.get("text_render") or []}
        cap["text_render"] = [*(cap.get("text_render") or []), *({"text": q} for q in quoted if q not in have)][:6]
    # (the request itself, kept word for word as the context, so nothing asked for is lost)
    cap["context"] = prompt.strip()[:600]
    return cap


def quick(prompt, write):
    """✍️ The quick caption: write(messages, max_tokens) -> the small writer's text. -> (caption JSON string, ok)."""
    text = write(messages(prompt), 360)
    form = parse(text)
    ok = bool(form.get("SUMMARY") or form.get("SUBJECT"))
    cap = build(form, prompt) if ok else {"short_description": prompt.strip()}
    return json.dumps(cap, ensure_ascii=False, indent=1), ok


def is_caption(text):
    """The prompt is already a FIBO caption (a JSON object): used as it is."""
    t = str(text or "").strip()
    if not t.startswith("{"):
        return False
    try:
        return isinstance(json.loads(t), dict)
    except ValueError:
        return False

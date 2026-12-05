"""📋 Character sheet (MiniMax-H3-Image): the H3 Character Sheet Designer's prompt builder (vendor/h3_character_sheet,
MIT, by ukr8b3g-cmyk) turns a choice of views into the prompt and sheet shape MiniMax-H3-Image follows; your
character picture is <Picture 1>. Only its prompt-only mode is used (its Layout Image guide is drawn from artwork that
isn't MIT, so it isn't included).

The designer sizes sheets for big graphics cards (a 5-view sheet is 3168 x 1280, 4 megapixels). MiniMax-H3's time
grows with the size, so smaller Macs get the same shape at fewer pixels: about 2 MP under 12 GB of memory, 4 MP from
there; "full" keeps the designer's own size."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE / "vendor") not in sys.path:
    sys.path.insert(0, str(HERE / "vendor"))

# what the Image to image card offers: id -> (label, views, expression sheet)
SHEETS = {
    "five": ("Standard · 5 views", ("face_front", "face_left", "body_front", "body_left", "body_back"), False),
    "basic": ("Basic · 4 views", ("face_front", "body_front", "body_left", "body_back"), False),
    "turnaround": ("Turnaround · 3 full-body", ("body_front", "body_left", "body_back"), False),
    "head": ("Head · 6 views", ("face_front", "face_left", "face_right", "face_3q_left", "face_3q_right", "face_back"),
             False),
    "expressions": ("Expressions · 6 faces", ("face_front", "face_left", "face_right", "face_3q_left", "face_3q_right",
                                             "face_back"), True),
    "all": ("All · 13 views", ("face_front", "face_left", "face_right", "face_3q_left", "face_3q_right", "face_back",
                               "body_front", "body_left", "body_back", "clothing_front", "clothing_back", "hands",
                               "feet"), False),
}
STYLES = ("none", "anime", "photo", "realistic_painting", "semi_realistic_anime", "oil_painting", "watercolor",
          "gouache", "colored_pencil", "3d")


class SheetError(ValueError):
    pass


def target_megapixels(ram_gb):
    return 2.0 if 0 < ram_gb < 12 else 4.0


def fit(width, height, megapixels):
    """The same shape at about this many megapixels (never bigger than asked), sides multiples of 32."""
    k = min(1.0, (megapixels * 1e6 / (width * height)) ** 0.5)
    return max(256, int(width * k) // 32 * 32), max(256, int(height * k) // 32 * 32)


def plan(sheet="five", style="none", size="auto", ram_gb=8.0, extra=""):
    """-> {prompt, width, height, full_width, full_height, label, views}. extra: your own words, added at the end."""
    from h3_character_sheet.compiler import StateValidationError
    from h3_character_sheet.minimax_image_compiler import compile_minimax_image_state
    from h3_character_sheet.state_13 import DEFAULT_STATE
    if sheet not in SHEETS:
        raise SheetError(f"Unknown character sheet: {sheet}")
    if style not in STYLES:
        raise SheetError(f"Unknown style: {style}")
    label, views, expressions = SHEETS[sheet]
    state = {**DEFAULT_STATE, "views": list(views), "resolution_profile": "current"}
    if expressions:
        state["expression_sheet"] = True
    try:
        r = compile_minimax_image_state(json.dumps(state), use_layout_image=False, style=style, max_resolution=16384,
                                        reference_presence={})
    except StateValidationError as e:
        raise SheetError(str(e))
    full_w, full_h = int(r["width"]), int(r["height"])
    w, h = (full_w, full_h) if size == "full" else fit(full_w, full_h, target_megapixels(ram_gb))
    prompt = r["prompt"].strip()
    if (extra or "").strip():
        prompt += "\n" + extra.strip()
    return {"prompt": prompt, "width": w, "height": h, "full_width": full_w, "full_height": full_h, "label": label,
            "views": len(views)}

"""🌈 Gradient map (Tools, Image to image → Restyle, Chain): recolour a person or a thing by its light and shade.

Each pixel's brightness picks a colour along a gradient (its darkest end for the shadows, its lightest for the
highlights), like Photoshop's Gradient Map adjustment layer: a black dress becomes a red one with its folds, shine
and sequins kept. Only the selected part changes (a painted / selected / ▭ boxed mask, soft-edged); no mask = the
whole picture.
  stops:   [[pos 0..1, "#rrggbb"], …] (2 to 8), or `colour`: one colour, made into a dark → colour → light gradient
  lift:    -1..1, a Levels midpoint for the brightness first (the dress was black: lift it so the colour shows)
  contrast:-1..1, the brightness's contrast first
  blend:   how the new colour goes onto the picture (like a layer's blending mode): "map" (Normal: the gradient's colour
           as it is), "colour" (only its hue and saturation; the picture's own light), "multiply", "screen", "overlay",
           "soft_light" (the gradient's colour on the picture, by those formulas)
  amount:  0..1, how much of it
  reverse: the gradient the other way round
No model: numpy, quick.
"""
import numpy as np

BLENDS = ("map", "colour", "multiply", "screen", "overlay", "soft_light")

PRESETS = {  # [pos, colour] stops; shown as swatches in the app (app.js GRADMAP_PRESETS keeps the same ids)
    "red": [[0, "#1a0004"], [0.45, "#8e0d18"], [0.8, "#d8323c"], [1, "#ffc2c2"]],
    "wine": [[0, "#12000a"], [0.5, "#5e0b2c"], [1, "#e08aa6"]],
    "gold": [[0, "#2a1a00"], [0.45, "#a9761b"], [0.8, "#f2cd6b"], [1, "#fff6d8"]],
    "emerald": [[0, "#001a10"], [0.5, "#0b6b45"], [1, "#a9f2cf"]],
    "royal": [[0, "#03081f"], [0.5, "#1f3fa8"], [1, "#bcd0ff"]],
    "white": [[0, "#3c3a38"], [0.5, "#bdb8b1"], [1, "#ffffff"]],
    "black": [[0, "#000000"], [0.6, "#2a2a2c"], [1, "#9a9aa0"]],
    "pink": [[0, "#2a0618"], [0.5, "#d4478a"], [1, "#ffd3ea"]],
    "teal_orange": [[0, "#062b33"], [0.5, "#4c7d7a"], [1, "#ffb066"]],
    "sepia": [[0, "#1c1208"], [0.5, "#8a6a45"], [1, "#f4e6cc"]],
    "neon": [[0, "#12002e"], [0.5, "#e0119a"], [1, "#35f2ff"]],
    "bw": [[0, "#000000"], [1, "#ffffff"]],
}


def _hex(c):
    c = str(c or "").strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    try:
        return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255.0
    except ValueError:
        raise ValueError("A colour must look like #aa3344.")


def one_colour(colour):
    """A dark → colour → light gradient around one colour (its shadows keep its hue, its highlights go pale)."""
    c = _hex(colour)
    dark = c * 0.12
    light = c + (1 - c) * 0.72
    return [[0, dark], [0.5, c], [1, light]]


def stops_of(stops=None, colour=None, preset=None):
    if preset in PRESETS and not stops and not colour:
        stops = PRESETS[preset]
    if not stops:
        return one_colour(colour or "#b0151f")
    out = []
    for s in list(stops)[:8]:
        pos, col = float(s[0]), s[1]
        out.append([min(1.0, max(0.0, pos)), col if isinstance(col, np.ndarray) else _hex(col)])
    out.sort(key=lambda s: s[0])
    if len(out) < 2:
        raise ValueError("A gradient needs at least two colours.")
    return out


def lut(stops, n=256, reverse=False):
    xs = np.array([s[0] for s in stops], np.float32)
    cs = np.stack([s[1] for s in stops]).astype(np.float32)
    t = np.linspace(0, 1, n, dtype=np.float32)
    if reverse:
        t = 1 - t
    return np.stack([np.interp(t, xs, cs[:, k]) for k in range(3)], axis=1)  # n×3, 0..1


def apply(rgb, mask=None, stops=None, colour=None, preset=None, lift=0.0, contrast=0.0, blend="map", amount=1.0, reverse=False):
    """rgb: uint8 H×W×3; mask: float H×W 0..1 or None (the whole picture). -> uint8 H×W×3."""
    import cv2
    img = rgb.astype(np.float32) / 255.0
    lum = img @ np.float32([0.2126, 0.7152, 0.0722])
    c = float(np.clip(contrast, -1, 1))
    if c:
        lum = np.clip((lum - 0.5) * (1 + c) + 0.5, 0, 1)
    g = 2.0 ** (-float(np.clip(lift, -1, 1)) * 1.6)  # Levels' grey slider: lift > 0 brightens the mid-tones
    lum = np.power(np.clip(lum, 0, 1), g)
    table = lut(stops_of(stops, colour, preset), reverse=reverse)
    idx = np.clip(lum * 255 + 0.5, 0, 255).astype(np.int32)
    mapped = table[idx]
    if blend == "colour":  # the gradient's hue and saturation on the picture's own (lifted) light, in LAB
        lab_m = cv2.cvtColor(mapped.astype(np.float32), cv2.COLOR_RGB2LAB)
        lab_l = cv2.cvtColor(np.repeat(lum[..., None], 3, 2).astype(np.float32), cv2.COLOR_RGB2LAB)[..., 0]
        mapped = np.clip(cv2.cvtColor(np.dstack([lab_l, lab_m[..., 1], lab_m[..., 2]]).astype(np.float32), cv2.COLOR_LAB2RGB), 0, 1)
    if blend in ("multiply", "screen", "overlay", "soft_light"):
        mapped = blend_with(img, mapped, blend)
    a = float(np.clip(amount, 0, 1))
    if mask is None:
        w = np.full(lum.shape, a, np.float32)
    else:
        m = np.asarray(mask, np.float32)
        if m.max() > 1.5:
            m = m / 255.0
        if m.shape != lum.shape:
            m = cv2.resize(m, (lum.shape[1], lum.shape[0]), interpolation=cv2.INTER_LINEAR)
        w = np.clip(m, 0, 1) * a
    out = img * (1 - w[..., None]) + mapped * w[..., None]
    return np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)


def blend_with(b, s, mode):
    """A layer's blending mode: the picture b, the new colour s (both 0..1) -> the blended colour (W3C formulas)."""
    if mode == "multiply":
        return b * s
    if mode == "screen":
        return b + s - b * s
    if mode == "overlay":
        return np.where(b <= 0.5, 2 * b * s, 1 - 2 * (1 - b) * (1 - s))
    if mode == "soft_light":
        d = np.where(b <= 0.25, ((16 * b - 12) * b + 4) * b, np.sqrt(b))
        return np.where(s <= 0.5, b - (1 - 2 * s) * b * (1 - b), b + (2 * s - 1) * (d - b))
    return s


def opts_of(args):
    """The settings from a job's args, checked."""
    num = lambda k, d, lo, hi: max(lo, min(hi, float(args.get(k) if args.get(k) is not None else d)))  # noqa: E731
    o = {"lift": num("lift", 0, -1, 1), "contrast": num("contrast", 0, -1, 1), "amount": num("amount", 1, 0, 1),
         "blend": args.get("blend") if args.get("blend") in BLENDS else "map", "reverse": bool(args.get("reverse"))}
    if args.get("stops"):
        o["stops"] = args["stops"]
    elif args.get("preset") in PRESETS:
        o["preset"] = args["preset"]
    else:
        o["colour"] = str(args.get("colour") or "#b0151f")
    stops_of(o.get("stops"), o.get("colour"), o.get("preset"))  # (a bad colour is caught here)
    return o

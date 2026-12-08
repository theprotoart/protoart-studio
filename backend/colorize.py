"""🎨 Colourise (Tools): colour for a black-and-white or faded photo, with DDColor (Kang et al., ICCV 2023).

DDColor looks at the picture's brightness only and answers with the two colour channels (a and b of Lab); the picture's
own brightness is kept at full size, so the result is as sharp as the original however small the model works.
Run as FaceFusion's frame_colorizer runs it (processors/modules/frame_colorizer/core.py), with this app's own code:
the picture made grey, its Lab lightness as an RGB picture 0..1 at the working size (NCHW) in; ab (2 × size × size) out,
enlarged to the picture and joined with its own lightness.

Models (FaceFusion's ONNX exports on Hugging Face, downloaded the first time): ddcolor.onnx (natural colours) and
ddcolor_artistic.onnx (bolder colours). DDColor is Apache-2.0 (piddnad/DDColor). ONNX files can't run code.
"""
import numpy as np

MODELS = {
    "ddcolor": {"repo": "facefusion/models-3.0.0", "file": "ddcolor.onnx", "label": "DDColor"},
    "artistic": {"repo": "facefusion/models-3.0.0", "file": "ddcolor_artistic.onnx", "label": "DDColor artistic"},
}
DEFAULT = "ddcolor"
SIZES = (256, 384, 512)   # the working size: bigger finds colour for smaller things, and is slower
LICENCE = "DDColor (piddnad): Apache-2.0"


def model_of(name):
    return name if name in MODELS else DEFAULT


def size_of(value):
    try:
        v = int(value)
    except (TypeError, ValueError):
        return 256
    return min(SIZES, key=lambda s: abs(s - v))


def is_cached(model=DEFAULT):
    from huggingface_hub import try_to_load_from_cache
    m = MODELS[model_of(model)]
    return isinstance(try_to_load_from_cache(m["repo"], m["file"]), str)


def load(model=DEFAULT, emit=None):
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    m = MODELS[model_of(model)]
    if emit and not is_cached(model):
        emit({"type": "status", "msg": f"Downloading {m['label']} (first time only)…"})
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(hf_hub_download(m["repo"], m["file"]), sess_options=opts, providers=["CPUExecutionProvider"])


def prepare(bgr, size):
    """The picture (BGR uint8) -> DDColor's input: its Lab lightness alone, as RGB 0..1, size × size, NCHW."""
    import cv2
    grey = cv2.cvtColor(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2RGB).astype(np.float32) / 255.0
    L = cv2.cvtColor(grey, cv2.COLOR_RGB2LAB)[:, :, :1]
    lab = np.concatenate([L, np.zeros_like(L), np.zeros_like(L)], axis=-1)
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return rgb.transpose(2, 0, 1)[None].astype(np.float32)


def merge(bgr, ab):
    """The model's ab (2 × h × w) enlarged to the picture and joined with the picture's own lightness -> BGR uint8."""
    import cv2
    h, w = bgr.shape[:2]
    ab = cv2.resize(np.asarray(ab, np.float32).transpose(1, 2, 0), (w, h), interpolation=cv2.INTER_CUBIC)
    L = cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)[:, :, :1]
    out = cv2.cvtColor(np.concatenate([L, ab], axis=-1), cv2.COLOR_LAB2BGR)
    return np.clip(out * 255.0, 0, 255).round().astype(np.uint8)


def colorize(net, image, size=256, amount=1.0):
    """PIL picture -> (PIL picture in colour). amount 0..1: how much of the new colour (1 = all of it; lower keeps some
    of the old tint, as with a faded photo)."""
    import cv2
    from PIL import Image
    bgr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    fixed = net.get_inputs()[0].shape  # a model exported at one size only works at that size
    size = fixed[2] if len(fixed) == 4 and isinstance(fixed[2], int) else size_of(size)
    x = prepare(bgr, size)
    ab = net.run(None, {net.get_inputs()[0].name: x})[0][0]
    out = merge(bgr, ab)
    a = float(max(0.0, min(1.0, amount)))
    if a < 1:
        out = (out.astype(np.float32) * a + bgr.astype(np.float32) * (1 - a)).round().astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))

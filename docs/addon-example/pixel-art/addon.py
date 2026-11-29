"""Pixel art: an example Protoart add-on (see docs/ADDONS.md). MIT licence."""
import os

from PIL import Image


def run(inputs, ctx):
    ctx.progress(0.1, "Reading the picture")
    img = Image.open(inputs["image"]).convert("RGB")
    size = max(2, int(inputs.get("size") or 8))
    colours = int(inputs.get("colours") or 16)
    small = img.resize((max(1, img.width // size), max(1, img.height // size)), Image.BOX)
    ctx.progress(0.5, "Choosing the colours")
    dither = Image.Dither.FLOYDSTEINBERG if inputs.get("dither") else Image.Dither.NONE
    small = small.quantize(colors=colours, method=Image.Quantize.MEDIANCUT, dither=dither).convert("RGB")
    out = small.resize((small.width * size, small.height * size), Image.NEAREST)
    path = os.path.join(ctx.out_dir, "pixel-art.png")
    out.save(path)
    ctx.progress(1.0, "Done")
    return {"images": [path], "text": f"{small.width} × {small.height} pixels, {colours} colours"}

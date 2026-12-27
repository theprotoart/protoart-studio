"""🌀 Hidden picture from a photo: turned into a bold black-and-white stencil first (the LoRA hides shapes, not photos);
a picture that's already black and white goes in as it is."""
import numpy as np
from PIL import Image


def test_stencil():
    import engine
    rng = np.random.default_rng(0)
    photo = np.full((300, 400, 3), 180, np.uint8)
    photo[60:240, 120:280] = (70, 60, 50)                      # a dark subject on a light sky
    photo = np.clip(photo.astype(int) + rng.integers(-25, 25, photo.shape), 0, 255).astype(np.uint8)
    im = Image.fromarray(photo)
    assert not engine.is_black_and_white(im)
    st = engine.illusion_stencil(im)
    a = np.asarray(st.convert("L"))
    assert st.size == im.size and set(np.unique(a)) <= {0, 255}
    assert a[150, 200] == 0 and a[20, 20] == 255                # subject black, sky white
    assert engine.is_black_and_white(st)
    logo = Image.new("RGB", (200, 200), "white")
    logo.paste((0, 0, 0), (50, 50, 150, 150))
    assert engine.is_black_and_white(logo)
    src = open(engine.__file__).read()
    assert 'args.get("recipe") == "tf_illusion" and args.get("illusion_bw", True) is not False' in src


def test_soft_guide_for_klein():
    """🌀 A hard black-and-white picture is softened for FLUX.2 Klein (it inked it instead of hiding it); How
    visible sets how soft; the soft guide isn't softened again."""
    import engine
    from pathlib import Path
    from PIL import Image
    a = np.full((256, 256), 255, np.uint8); a[64:192, 64:192] = 0
    im = Image.fromarray(a).convert("RGB")
    assert engine.has_true_black(im)
    lo, hi = engine.illusion_guide(im, 0.45), engine.illusion_guide(im, 2.0)
    cl, ch = np.asarray(lo.convert("L"))[128, 128], np.asarray(hi.convert("L"))[128, 128]
    assert cl > ch > 40 and not engine.has_true_black(lo)  # (lower: lighter grey)
    assert engine.illusion_visible({"loras": [{"name": "QRCodeMonster_000002750", "weight": 0.45}]}) == 0.45
    assert engine.illusion_visible({}) == 1.25
    src = (Path(engine.__file__)).read_text()
    assert 'spec.get("family") == "flux2" and is_black_and_white(image) and has_true_black(image)' in src

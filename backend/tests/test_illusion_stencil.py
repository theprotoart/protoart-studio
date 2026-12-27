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



def test_hidden_picture_skips_pixel_keep():
    """🌀 Pixel keep pasted the black-and-white shape back over the hidden picture (an ink drawing of it): the
    whole-picture shape recipes skip it, and the shape goes in as it is (no softening)."""
    import engine
    from pathlib import Path
    src = Path(engine.__file__).read_text()
    i = src.index("whole_recipes = (")
    line = src[i:src.index("\n", i)]
    assert all(r in line for r in ('"tf_illusion"', '"tf_shape"', '"tf_pattern"'))
    assert "illusion_guide(" not in src and "soft_guide" not in src

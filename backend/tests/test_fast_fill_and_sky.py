"""⚡ Fast fill (MI-GAN) plumbing with a stand-in model, and ☁ the sky mask for Adjust (smart_mask.sky)."""
import numpy as np
from PIL import Image

from postprocess import heal
import smart_mask


class _In:
    def __init__(self, name, shape):
        self.name, self.shape = name, shape


class Generator:  # the bare MI-GAN generator: 1×4×512×512 in, 1×3×512×512 out (−1..1)
    def __init__(self):
        self.seen = None

    def get_inputs(self):
        return [_In("input", [1, 4, 512, 512])]

    def run(self, _out, feed):
        x = feed["input"]
        self.seen = x
        return [np.zeros((1, 3, 512, 512), np.float32)]  # mid grey everywhere


class Pipeline:  # the authors' pipeline: uint8 picture and mask (255 = known)
    def get_inputs(self):
        return [_In("image", [1, 3, "h", "w"]), _In("mask", [1, 1, "h", "w"])]

    def run(self, _out, feed):
        img, known = feed["image"], feed["mask"]
        out = img.copy()
        out[:, :, known[0, 0] == 0] = 77
        return [out]


def _pic():
    a = np.zeros((300, 400, 3), np.uint8)
    a[..., 0] = 200
    m = np.zeros((300, 400), np.uint8)
    m[100:160, 150:230] = 255
    return Image.fromarray(a), Image.fromarray(m)


def test_generator_fills_only_the_hole():
    img, mask = _pic()
    g = Generator()
    out = np.asarray(heal.heal(img, mask, method="fast", session=g))
    assert g.seen.shape == (1, 4, 512, 512)
    ch0 = g.seen[0, 0]
    assert set(np.unique(ch0)) <= {-0.5, 0.5}  # known − 0.5
    assert abs(int(out[130, 190, 0]) - 127) < 12  # the hole: the model's grey
    assert int(out[10, 10, 0]) == 200  # outside: untouched


def test_pipeline_export():
    img, mask = _pic()
    out = np.asarray(heal.heal(img, mask, method="fast", session=Pipeline()))
    assert abs(int(out[130, 190, 1]) - 77) < 12
    assert int(out[10, 10, 0]) == 200


def test_sky_found_on_a_simple_landscape():
    a = np.zeros((300, 450, 3), np.uint8)
    for y in range(170):  # a blue sky fading to pale at the horizon
        t = y / 170
        a[y] = (70 + 150 * t, 120 + 110 * t, 210 + 35 * t)
    rng = np.random.default_rng(0)
    a[170:] = np.clip(rng.normal((60, 90, 40), 30, (130, 450, 3)), 0, 255)  # grass: textured
    m = smart_mask.sky(a)
    assert m is not None
    assert m[40, 200] > 0.8 and m[150, 300] > 0.6
    assert m[250, 200] < 0.1


def test_no_sky_indoors():
    rng = np.random.default_rng(1)
    a = np.clip(rng.normal(90, 45, (300, 400, 3)), 0, 255).astype(np.uint8)  # busy all over
    assert smart_mask.sky(a) is None


def test_mask_png():
    url = smart_mask.to_png_data_url(np.ones((10, 20), np.float32), (40, 20))
    assert url.startswith("data:image/png;base64,")

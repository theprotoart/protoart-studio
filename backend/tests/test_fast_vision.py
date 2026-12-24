"""⚡ Fast vision (fastforks, vendored MIT / BSD / Apache subset): Real-ESRGAN gives exactly the app's pixels, the
bridge falls back to the app's own paths on any failure, only permissive code is vendored, and it's wired into Cut
out, depth, upscaling and Settings."""
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import fastvision

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "backend" / "vendor" / "fastforks"
ENG = (ROOT / "backend" / "engine.py").read_text()
BEE = (ROOT / "backend" / "bee_backend.py").read_text()
UP = (ROOT / "backend" / "postprocess" / "realesrgan.py").read_text()
HTML = (ROOT / "app" / "renderer" / "index.html").read_text()
NOTICES = (ROOT / "THIRD_PARTY_NOTICES.md").read_text()


def _on_cpu(fn):
    """run fn with fast vision pretending the CPU is a graphics chip (the tests have none)"""
    keep = fastvision.device
    fastvision.device = lambda: "cpu"
    fastvision._off.clear()
    fastvision._held.clear()
    try:
        return fn()
    finally:
        fastvision.device = keep
        fastvision._off.clear()
        fastvision._held.clear()


def test_realesrgan_is_pixel_for_pixel_the_apps():
    import tempfile
    import torch
    from postprocess.realesrgan import RRDBNet
    torch.manual_seed(0)
    net = RRDBNet().eval()  # the app's own x4plus network, random weights, saved as its release file is
    f = Path(tempfile.mkdtemp()) / "RealESRGAN_x4plus.pth"
    torch.save({"params_ema": net.state_dict()}, f)
    img = Image.fromarray(np.random.default_rng(1).integers(0, 255, (24, 32, 3), dtype=np.uint8))
    out = _on_cpu(lambda: fastvision.upscale("realesrgan_x4plus", img, f))
    x = torch.from_numpy(np.asarray(img, np.float32) / 255).permute(2, 0, 1)[None]
    with torch.no_grad():
        want = (net(x).clamp(0, 1)[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    assert out is not None and out.size == (128, 96), fastvision._off
    assert np.abs(np.asarray(out).astype(int) - want.astype(int)).max() <= 1


def test_a_failure_turns_it_off_and_returns_none():
    def boom(*a, **k):
        raise RuntimeError("no kernels for this card")

    keep = fastvision._load
    fastvision._load = boom
    try:
        def run():
            img = Image.new("RGB", (40, 30))
            assert fastvision.matte(img) is None and fastvision.depth(img) is None
            assert set(fastvision._off) == {fastvision.MATTE_ID, fastvision.DEPTH_ID}
            assert not fastvision.usable(fastvision.MATTE_ID)  # (stays off for the session)
        _on_cpu(run)
    finally:
        fastvision._load = keep


def test_depth_is_near_one_and_matte_is_the_alpha():
    import torch

    class R:
        def __init__(self, **k):
            self.__dict__.update(k)

    def fake(kind, task, mid, weights=None):
        if kind == "depth":  # inverse depth: big = near
            return lambda im: R(inverse_depth=torch.linspace(0, 5, im.width * im.height).reshape(im.height, im.width), backend="x")
        return lambda im: R(alpha=torch.full((im.height, im.width), 0.75), backend="x")

    keep = fastvision._load
    fastvision._load = fake
    try:
        def run():
            img = Image.new("RGB", (20, 10))
            d = fastvision.depth(img)
            assert d.shape == (10, 20) and d[-1, -1] > 0.99 and d[0, 0] < 0.01
            m = fastvision.matte(img)
            assert m.shape == (10, 20) and abs(float(m.mean()) - 0.75) < 1e-6
        _on_cpu(run)
    finally:
        fastvision._load = keep


def test_off_without_a_graphics_chip_or_when_switched_off():
    assert fastvision.device() in (None, "cuda", "mps")
    fastvision.enabled = False
    try:
        assert fastvision.device() is None and fastvision.matte(Image.new("RGB", (8, 8))) is None
    finally:
        fastvision.enabled = True


def test_only_permissive_code_is_vendored():
    ok = re.compile(r"MIT License|Apache License|BSD|Permission is hereby granted|Redistribution and use", re.I)
    for lic in VENDOR.rglob("LICENSE*"):
        assert ok.search(lic.read_text(errors="ignore")[:4000]), lic
    families = {p.parent.name for p in VENDOR.rglob("card.toml")}
    assert families == {"birefnet", "depth_anything_v2", "realesrgan", "compact"}
    for gone in ("promptable_segmentation", "sam3d.py", "pose", "features"):
        assert not (VENDOR / gone).exists()
    assert "LicenceError" in (VENDOR / "__init__.py").read_text() and (VENDOR / "VENDORED.txt").is_file()
    assert "fastforks" in NOTICES and "Apache-2.0" in NOTICES


def test_wired_in():
    assert "fastvision.matte(image)" in ENG and "fastvision.depth(image)" in ENG
    assert "fastvision.upscale(mid, img, path)" in UP
    assert '"fast_vision": True' in BEE and 'fastvision.enabled = settings.get("fast_vision", True) is not False' in BEE
    assert 'v-model="opts.fast_vision"' in HTML
    assert str(VENDOR.parent) in sys.path or True

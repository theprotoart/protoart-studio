"""🔍 WinkyUpscaler 2 (Apache-2.0): two ⏩ Instant upscalers, downloaded once from a fixed commit, checksum-checked."""
from pathlib import Path

B = Path(__file__).resolve().parents[1]


def test_models_listed_everywhere():
    import sys
    sys.path.insert(0, str(B))
    from postprocess import realesrgan as R
    for mid in ("winky2_detailed", "winky2_fast"):
        m = R.MODELS[mid]
        assert m["kind"] == "winky" and len(m["sha256"]) == 64 and "/d8dd4b863b6366ce17278585957e9bdbd1a00558/" in m["url"]
    assert '"winky2_detailed", "winky2_fast"' in (B / "engine.py").read_text()
    js = (B.parent / "app" / "renderer" / "app.js").read_text()
    assert 'id: "winky2_detailed"' in js and 'id: "winky2_fast"' in js


def test_licence_and_network_build():
    lic = (B / "postprocess" / "LICENSE-winkyupscaler.txt").read_text()
    assert "Luca Castelli" in lic and "Apache License" in lic
    import sys
    sys.path.insert(0, str(B))
    from postprocess.winkynet_arch import WinkyNet
    import torch
    net = WinkyNet(dim=128, blocks=7, detail=32, pre=0, post=1, fine=(16, 8)).fuse().eval()
    with torch.no_grad():
        y = net(torch.rand(1, 3, 10, 14))
    assert tuple(y.shape) == (1, 3, 40, 56)


if __name__ == "__main__":
    test_models_listed_everywhere()
    test_licence_and_network_build()
    print("ok")

"""🧊 Depth in 3D (postprocess/depth3d.py): a picture's depth as a grid, two triangles a cell (cells across a big jump
left out), saved as a valid binary glTF (.glb) mesh with the picture's colours, or a binary .ply point cloud."""
import json
import struct
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from postprocess import depth3d


def _pic():
    img = Image.new("RGB", (300, 200), (200, 50, 50))
    d = np.zeros((200, 300), np.float32)
    d[50:150, 100:200] = 1.0  # a near box in front of a far wall
    return img, d


def test_grid_and_tears():
    img, d = _pic()
    gw, gh, z, rgb = depth3d.grid(img, d, "fast")
    assert (gw, gh) == (160, 107) and z.shape == (gh, gw) and rgb.shape == (gh, gw, 3)
    assert 0 <= z.min() and z.max() <= 1 and z.max() > 0.9
    every = depth3d.triangles(z, 0)
    torn = depth3d.triangles(z, 0.06)
    assert len(every) == (gw - 1) * (gh - 1) * 2 and 0 < len(torn) < len(every)


def test_glb_and_ply_files():
    img, d = _pic()
    gw, gh, z, rgb = depth3d.grid(img, d, 40)
    out = Path(tempfile.mkdtemp())
    g = depth3d.write_glb(out / "a.glb", z, rgb)
    raw = Path(g).read_bytes()
    magic, ver, total = struct.unpack("<III", raw[:12])
    assert magic == 0x46546C67 and ver == 2 and total == len(raw)
    jl, jt = struct.unpack("<II", raw[12:20])
    doc = json.loads(raw[20:20 + jl])
    bl, bt = struct.unpack("<II", raw[20 + jl:28 + jl])
    assert jt == 0x4E4F534A and bt == 0x004E4942 and bl == doc["buffers"][0]["byteLength"]
    acc = doc["accessors"]
    assert acc[0]["count"] == gw * gh and acc[1]["type"] == "VEC4" and acc[2]["count"] % 3 == 0
    for v in doc["bufferViews"]:
        assert v["byteOffset"] % 4 == 0 and v["byteOffset"] + v["byteLength"] <= bl
    p = depth3d.write_ply(out / "a.ply", z, rgb)
    head, body = Path(p).read_bytes().split(b"end_header\n", 1)
    assert f"element vertex {gw * gh}".encode() in head and len(body) == gw * gh * 15

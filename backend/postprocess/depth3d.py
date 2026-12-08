"""🧊 A picture in 3D from its depth: a grid of points pushed out by the depth (near = towards you), coloured by the
picture. For the app's own 3D viewer (orbit, zoom, how far it's pushed out) and to save as a 3D file:
- .glb (glTF 2.0, binary): a mesh with the picture's colours, for Blender, Unity, Godot, online viewers, AR;
- .ply: a point cloud (one coloured point per grid cell), for MeshLab, CloudCompare, Blender.

Written from scratch here (numpy and the standard library only). The idea of seeing a depth map as a displaced mesh
and saving it as GLB / PLY comes from ComfyUI-Depth-Visualization (gokayfem); its code is GPL-3.0 and none is used.
Cables between a near and a far point (an edge where the depth jumps) are left out so the subject doesn't melt into
the background ("tears")."""
import json
import struct

import numpy as np

DETAIL = {"fast": 160, "balanced": 256, "high": 400}  # grid points along the long side


def grid(image, depth, detail="balanced"):
    """image: PIL RGB; depth: H × W float 0..1 (near = 1). -> (gw, gh, z float32 gh × gw, rgb uint8 gh × gw × 3)."""
    from PIL import Image
    n = DETAIL.get(detail, DETAIL["balanced"]) if isinstance(detail, str) else int(detail)
    w, h = image.size
    k = n / max(w, h)
    gw, gh = max(2, round(w * k)), max(2, round(h * k))
    rgb = np.asarray(image.convert("RGB").resize((gw, gh), Image.BOX), np.uint8)
    d = Image.fromarray((np.clip(np.asarray(depth, np.float32), 0, 1) * 65535).astype(np.uint16).astype(np.int32), "I")
    z = np.asarray(d.resize((gw, gh), Image.BILINEAR), np.float32) / 65535.0
    return gw, gh, z, rgb


def triangles(z, tear=0.06):
    """Two triangles per grid cell, as vertex indices (uint32, N × 3); a cell is left out where the depth inside it
    jumps by more than `tear` (0 keeps every cell)."""
    gh, gw = z.shape
    i = np.arange(gh * gw, dtype=np.uint32).reshape(gh, gw)
    a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, :-1], i[1:, 1:]
    za, zb, zc, zd = z[:-1, :-1], z[:-1, 1:], z[1:, :-1], z[1:, 1:]
    keep = np.ones(a.shape, bool)
    if tear and tear > 0:
        hi = np.maximum(np.maximum(za, zb), np.maximum(zc, zd))
        lo = np.minimum(np.minimum(za, zb), np.minimum(zc, zd))
        keep = (hi - lo) <= tear
    t1 = np.stack([a[keep], c[keep], b[keep]], 1)
    t2 = np.stack([b[keep], c[keep], d[keep]], 1)
    return np.concatenate([t1, t2]).astype(np.uint32)


def positions(z, push=0.35):
    """The grid's points: x across (−aspect/2 … aspect/2), y up (−0.5 … 0.5), z towards you by depth × push."""
    gh, gw = z.shape
    asp = gw / gh
    xs = np.linspace(-asp / 2, asp / 2, gw, dtype=np.float32)
    ys = np.linspace(0.5, -0.5, gh, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)
    Z = (np.asarray(z, np.float32) - 0.5) * float(push)
    return np.stack([X, Y, Z], -1).reshape(-1, 3).astype(np.float32)


def write_glb(path, z, rgb, push=0.35, tear=0.06):
    """A binary glTF 2.0 mesh: POSITION (float), COLOR_0 (unsigned byte RGBA, normalised), triangles (uint32)."""
    pos = positions(z, push)
    col = np.concatenate([rgb.reshape(-1, 3), np.full((pos.shape[0], 1), 255, np.uint8)], 1)
    idx = triangles(z, tear).reshape(-1)
    parts, views, off = [], [], 0
    for arr, target in ((pos, 34962), (col, 34962), (idx, 34963)):
        b = np.ascontiguousarray(arr).tobytes()
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(b), "target": target})
        pad = (-len(b)) % 4
        parts.append(b + b"\0" * pad)
        off += len(b) + pad
    binary = b"".join(parts)
    doc = {
        "asset": {"version": "2.0", "generator": "Protoart Studio depth 3D"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "name": "depth"}],
        "meshes": [{"name": "depth", "primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1}, "indices": 2,
                                                     "material": 0, "mode": 4}]}],
        "materials": [{"name": "picture", "doubleSided": True,
                       "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "metallicFactor": 0, "roughnessFactor": 1}}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": views,
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": int(pos.shape[0]), "type": "VEC3",
             "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
            {"bufferView": 1, "componentType": 5121, "normalized": True, "count": int(col.shape[0]), "type": "VEC4"},
            {"bufferView": 2, "componentType": 5125, "count": int(idx.shape[0]), "type": "SCALAR"}],
    }
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    total = 12 + 8 + len(js) + 8 + len(binary)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(binary), 0x004E4942) + binary)
    return path


def write_ply(path, z, rgb, push=0.35):
    """A binary point cloud: x y z (float) and red green blue (uchar) per point."""
    pos = positions(z, push)
    col = rgb.reshape(-1, 3)
    rec = np.empty(pos.shape[0], dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = pos[:, 0], pos[:, 1], pos[:, 2]
    rec["r"], rec["g"], rec["b"] = col[:, 0], col[:, 1], col[:, 2]
    head = ("ply\nformat binary_little_endian 1.0\ncomment Protoart Studio depth 3D\n"
            f"element vertex {pos.shape[0]}\nproperty float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode()
    with open(path, "wb") as f:
        f.write(head)
        f.write(rec.tobytes())
    return path

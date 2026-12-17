"""🧥 Your own 3D models in the 3D Mockup: GLB, OBJ, STL (binary and text), PLY (binary and text) and 3MF read with
numpy alone, made into the app's garment format; a dense sculpt is thinned; stored, listed, redone and removed."""
import base64
import json
import struct
import zipfile

import numpy as np


def _box():
    V = np.array([[x, y, z] for x in (0, 1) for y in (0, 2) for z in (0, 0.5)], float)
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
                  [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return V, F


def _write_all(d):
    V, F = _box()
    (d / "b.obj").write_text("".join(f"v {a} {b} {c}\n" for a, b, c in V) + "".join(f"f {a+1} {b+1} {c+1}\n" for a, b, c in F))
    stl = bytearray(80) + struct.pack("<I", len(F))
    for t in F:
        stl += struct.pack("<3f", 0, 0, 0) + b"".join(struct.pack("<3f", *V[i]) for i in t) + b"\0\0"
    (d / "b.stl").write_bytes(bytes(stl))
    (d / "a.stl").write_text("solid x\n" + "".join("facet normal 0 0 0\nouter loop\n" + "".join(f"vertex {V[i][0]} {V[i][1]} {V[i][2]}\n" for i in t) + "endloop\nendfacet\n" for t in F) + "endsolid x\n")
    head = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n".encode()
    body = V.astype("<f4").tobytes() + b"".join(struct.pack("<B3i", 3, *t) for t in F)
    (d / "b.ply").write_bytes(head + body)
    (d / "a.ply").write_text(f"ply\nformat ascii 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n"
                             + "".join(f"{a} {b} {c}\n" for a, b, c in V) + "".join(f"3 {a} {b} {c}\n" for a, b, c in F))
    xml = ('<?xml version="1.0"?><model xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources><object id="1"><mesh><vertices>'
           + "".join(f'<vertex x="{a}" y="{b}" z="{c}"/>' for a, b, c in V) + "</vertices><triangles>"
           + "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in F) + '</triangles></mesh></object></resources><build><item objectid="1"/></build></model>')
    with zipfile.ZipFile(d / "b.3mf", "w") as z:
        z.writestr("3D/3dmodel.model", xml)
    pos = V.astype("<f4").tobytes(); idx = F.astype("<u2").tobytes()
    js = {"asset": {"version": "2.0", "extras": {"author": "someone", "license": "CC-BY-4.0", "title": "box"}}, "scene": 0,
          "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0, "translation": [5, 0, 0]}],
          "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
          "buffers": [{"byteLength": len(pos) + len(idx)}],
          "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)}, {"buffer": 0, "byteOffset": len(pos), "byteLength": len(idx)}],
          "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(V), "type": "VEC3"},
                        {"bufferView": 1, "componentType": 5123, "count": F.size, "type": "SCALAR"}]}
    jb = json.dumps(js).encode(); jb += b" " * (-len(jb) % 4)
    bb = pos + idx; bb += b"\0" * (-len(bb) % 4)
    glb = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bb)) + struct.pack("<I4s", len(jb), b"JSON") + jb + struct.pack("<I4s", len(bb), b"BIN\x00") + bb
    (d / "b.glb").write_bytes(glb)


def test_every_kind_reads_and_converts(tmp_path):
    import model3d_import as M
    _write_all(tmp_path)
    for name in ("b.obj", "b.stl", "a.stl", "b.ply", "a.ply", "b.3mf", "b.glb"):
        g = M.convert(str(tmp_path / name), up="y")
        assert g["triangles"] == 12, name
        n = len(base64.b64decode(g["positions"])) // 6
        assert n == g["vertices"] and g["half_units"][1] == 1.0, name  # (stood up, one unit tall)
        uv = np.frombuffer(base64.b64decode(g["uvs"]), np.uint16).reshape(-1, 2) / 65535
        assert (uv[:, 0] <= 1).all() and (uv[:, 0] < 0.5).any() and (uv[:, 0] > 0.5).any(), name  # front and back halves
    assert M.convert(str(tmp_path / "b.glb"))["credit"]["license"] == "CC-BY-4.0"
    lying = M.convert(str(tmp_path / "b.stl"))  # (an STL is taken as z-up: this tall box lies down)
    assert lying["half_units"][1] < 1.0 or lying["half_units"][0] > 1.0


def test_dense_sculpt_is_thinned(tmp_path):
    import model3d_import as M
    n = 200  # a 200×200 bumpy sheet: 79 202 triangles
    x, y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    V = np.stack([x.ravel(), y.ravel(), 0.05 * np.sin(x.ravel() * 20)], 1)
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()
    F = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
    (tmp_path / "s.obj").write_text("".join(f"v {p} {q} {r}\n" for p, q, r in V) + "".join(f"f {p+1} {q+1} {r+1}\n" for p, q, r in F))
    g = M.convert(str(tmp_path / "s.obj"))
    assert len(F) > M.MAX_TRIANGLES >= g["triangles"] > 2000


def test_store_list_redo_remove(tmp_path):
    import model3d_import as M
    import paths
    old = paths.HOME
    try:
        paths.HOME = tmp_path
        _write_all(tmp_path)
        s = M.import_file(str(tmp_path / "b.glb"), "My box")
        assert s["label"] == "My box" and [x["id"] for x in M.listing()] == [s["id"]]
        assert M.get(s["id"])["triangles"] == 12
        r = M.redo(s["id"], up="z", turn=90)
        assert r["id"] == s["id"] and r["turn"] == 90
        M.remove(s["id"])
        assert M.listing() == []
        try:
            M.get("../../etc/passwd")
            raise AssertionError("a path got through")
        except M.ImportError3D:
            pass
    finally:
        paths.HOME = old

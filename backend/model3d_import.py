"""🧥 3D Mockup: your own 3D model (from Nomad Sculpt, Shapr3D, uMake, Blender, Sketchfab…) made into a mockup garment.

Reads GLB / glTF, OBJ, STL (binary or text), PLY (binary or text) and 3MF with numpy alone (no extra download), then
does what packaging/garments/import_garments.py does for the app's own garments, more simply: joins the pieces, welds
seams, thins a very dense sculpt (vertex clustering), stands it up and turns its widest side to the front, sizes it,
gives it smooth normals and the app's print mapping (the front and the back seen flat, a 2:1 picture), and stores it in
the same small format (assets/garments/*.js), in ~/.protoartstudio/models3d/<id>.json.
USDZ isn't read: export GLB, OBJ or STL from the app instead (all three apps can).
"""
import base64
import json
import os
import re
import struct
import time
import uuid
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

import paths

KINDS = (".glb", ".gltf", ".obj", ".stl", ".ply", ".3mf")
MAX_TRIANGLES = 60000  # more is thinned (a phone-sculpt can have millions)
MAX_BYTES = 600 * 1024 * 1024


class ImportError3D(Exception):
    pass


def folder():
    d = paths.HOME / "models3d"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- readers: → list of (vertices N×3, triangles M×3)
def _tri(polys):
    """Fan polygons (lists of vertex indices) into triangles."""
    out = []
    for p in polys:
        for k in range(1, len(p) - 1):
            out.append((p[0], p[k], p[k + 1]))
    return np.asarray(out, np.int64).reshape(-1, 3)


def read_obj(path):
    V, polys = [], []
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = []
                for tok in line.split()[1:]:
                    i = int(tok.split("/")[0])
                    idx.append(i - 1 if i > 0 else len(V) + i)
                if len(idx) >= 3:
                    polys.append(idx)
    return [(np.asarray(V, np.float64).reshape(-1, 3), _tri(polys))]


def read_stl(path):
    raw = Path(path).read_bytes()
    if len(raw) >= 84:
        n = struct.unpack_from("<I", raw, 80)[0]
        if 84 + 50 * n == len(raw):  # binary
            rec = np.frombuffer(raw, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
            P = rec["v"].reshape(-1, 3).astype(np.float64)
            return [(P, np.arange(len(P)).reshape(-1, 3))]
    txt = raw.decode("utf-8", "replace")
    P = np.array([[float(a), float(b), float(c)] for a, b, c in re.findall(r"vertex\s+(\S+)\s+(\S+)\s+(\S+)", txt)], np.float64)
    if not len(P) or len(P) % 3:
        raise ImportError3D("That STL file couldn't be read.")
    return [(P, np.arange(len(P)).reshape(-1, 3))]


_PLY_T = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
          "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4", "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def read_ply(path):
    with open(path, "rb") as fh:
        if fh.readline().strip() != b"ply":
            raise ImportError3D("That PLY file couldn't be read.")
        fmt, elems = "ascii", []
        while True:
            line = fh.readline()
            if not line:
                raise ImportError3D("That PLY file is cut short.")
            t = line.decode("ascii", "replace").split()
            if not t:
                continue
            if t[0] == "format":
                fmt = t[1]
            elif t[0] == "element":
                elems.append({"name": t[1], "count": int(t[2]), "props": []})
            elif t[0] == "property":
                elems[-1]["props"].append(("list", t[2], t[3], t[4]) if t[1] == "list" else (t[1], t[2]))
            elif t[0] == "end_header":
                break
        end = "<" if fmt == "binary_little_endian" else ">"
        V, polys = None, []
        if fmt == "ascii":
            words = fh.read().split()
            pos = 0
            for e in elems:
                rows = []
                for _ in range(e["count"]):
                    row = []
                    for p in e["props"]:
                        if p[0] == "list":
                            n = int(words[pos]); pos += 1
                            row.append([int(w) for w in words[pos:pos + n]]); pos += n
                        else:
                            row.append(float(words[pos])); pos += 1
                    rows.append(row)
                names = [p[-1] for p in e["props"]]
                if e["name"] == "vertex":
                    V = np.array([[r[names.index(k)] for k in ("x", "y", "z")] for r in rows], np.float64)
                elif e["name"] == "face":
                    polys = [r[0] for r in rows]
        else:
            for e in elems:
                if all(p[0] != "list" for p in e["props"]):
                    dt = np.dtype([(p[1], end + _PLY_T[p[0]]) for p in e["props"]])
                    arr = np.frombuffer(fh.read(dt.itemsize * e["count"]), dt)
                    if e["name"] == "vertex":
                        V = np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float64)
                    continue
                for _ in range(e["count"]):
                    row = None
                    for p in e["props"]:
                        if p[0] == "list":
                            ct = np.dtype(end + _PLY_T[p[1]]); it = np.dtype(end + _PLY_T[p[2]])
                            n = int(np.frombuffer(fh.read(ct.itemsize), ct)[0])
                            vals = np.frombuffer(fh.read(it.itemsize * n), it).tolist()
                            if row is None:
                                row = vals
                        else:
                            fh.read(np.dtype(_PLY_T[p[0]]).itemsize)
                    if e["name"] == "face" and row is not None:
                        polys.append(row)
        if V is None:
            raise ImportError3D("That PLY file has no points.")
        return [(V, _tri(polys))]


def read_3mf(path):
    with zipfile.ZipFile(path) as z:
        name = next((n for n in z.namelist() if n.lower().endswith(".model")), None)
        if not name:
            raise ImportError3D("That 3MF file has no model in it.")
        root = ET.fromstring(z.read(name))
    ns = {"m": root.tag.split("}")[0].strip("{")} if root.tag.startswith("{") else {"m": ""}
    q = (lambda t: f"m:{t}") if ns["m"] else (lambda t: t)
    objs = {}
    for o in root.iter(("{%s}object" % ns["m"]) if ns["m"] else "object"):
        mesh = o.find(q("mesh"), ns)
        if mesh is None:
            continue
        V = np.array([[float(v.get("x")), float(v.get("y")), float(v.get("z"))] for v in mesh.find(q("vertices"), ns)], np.float64)
        F = np.array([[int(t.get("v1")), int(t.get("v2")), int(t.get("v3"))] for t in mesh.find(q("triangles"), ns)], np.int64)
        objs[o.get("id")] = (V, F)
    parts = []
    build = root.find(q("build"), ns)
    items = list(build) if build is not None else []
    for it in items or [None]:
        oid = it.get("objectid") if it is not None else next(iter(objs), None)
        if oid not in objs:
            continue
        V, F = objs[oid]
        tr = it.get("transform") if it is not None else None
        if tr:  # 3MF: a 3×4 matrix, 12 numbers, row vectors
            m = np.array([float(x) for x in tr.split()]).reshape(4, 3)
            V = V @ m[:3] + m[3]
        parts.append((V, F))
    return parts


def _gltf_parts(js, buffers):
    def accessor(i):
        a = js["accessors"][i]
        bv = js["bufferViews"][a["bufferView"]]
        buf = buffers[bv.get("buffer", 0)]
        comp = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
        n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
        dt = np.dtype(comp)
        stride = bv.get("byteStride") or dt.itemsize * n
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        raw = np.frombuffer(buf, np.uint8, count=stride * (a["count"] - 1) + dt.itemsize * n, offset=off)
        out = np.lib.stride_tricks.as_strided(raw, shape=(a["count"], n * dt.itemsize), strides=(stride, 1)).copy()
        return out.view(dt).reshape(a["count"], n)

    def local(node):
        if "matrix" in node:
            return np.array(node["matrix"], np.float64).reshape(4, 4).T
        M = np.eye(4)
        if "scale" in node:
            M = np.diag(list(node["scale"]) + [1.0]) @ M
        if "rotation" in node:
            x, y, z, w = node["rotation"]
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            Rm = np.eye(4); Rm[:3, :3] = R
            M = Rm @ M
        if "translation" in node:
            Tm = np.eye(4); Tm[:3, 3] = node["translation"]
            M = Tm @ M
        return M

    parts = []
    nodes = js.get("nodes", [])
    scene = js.get("scenes", [{}])[js.get("scene", 0)] if js.get("scenes") else {"nodes": list(range(len(nodes)))}

    def walk(i, parent):
        node = nodes[i]
        M = parent @ local(node)
        if "mesh" in node:
            for prim in js["meshes"][node["mesh"]].get("primitives", []):
                if prim.get("mode", 4) != 4 or "POSITION" not in prim.get("attributes", {}):
                    continue
                P = accessor(prim["attributes"]["POSITION"]).astype(np.float64)
                F = (accessor(prim["indices"]).astype(np.int64).reshape(-1, 3) if "indices" in prim
                     else np.arange(len(P)).reshape(-1, 3))
                P = P @ M[:3, :3].T + M[:3, 3]
                parts.append((P, F))
        for c in node.get("children", []):
            walk(c, M)

    for i in scene.get("nodes", []):
        walk(i, np.eye(4))
    return parts


def read_gltf(path):
    raw = Path(path).read_bytes()
    if raw[:4] == b"glTF":  # .glb: a JSON chunk, then the binary chunk
        _, _, total = struct.unpack_from("<4sII", raw, 0)
        off, js, bins = 12, None, []
        while off < min(total, len(raw)):
            ln, kind = struct.unpack_from("<I4s", raw, off)
            data = raw[off + 8: off + 8 + ln]
            if kind == b"JSON":
                js = json.loads(data.decode("utf-8"))
            elif kind == b"BIN\x00":
                bins.append(data)
            off += 8 + ln
        if js is None:
            raise ImportError3D("That GLB file couldn't be read.")
        buffers = []
        for b in js.get("buffers", []):
            buffers.append(bins[0] if "uri" not in b and bins else _uri(b.get("uri"), Path(path).parent))
        return _gltf_parts(js, buffers), js.get("asset") or {}
    js = json.loads(raw.decode("utf-8"))
    buffers = [_uri(b.get("uri"), Path(path).parent) for b in js.get("buffers", [])]
    return _gltf_parts(js, buffers), js.get("asset") or {}


def _uri(uri, base):
    if not uri:
        raise ImportError3D("The glTF file's data is missing.")
    if uri.startswith("data:"):
        return base64.b64decode(uri.split(",", 1)[1])
    p = (base / uri).resolve()
    if not str(p).startswith(str(base.resolve())) or not p.is_file():  # (only next to the .gltf file)
        raise ImportError3D(f"The glTF file's data ({uri}) wasn't found next to it.")
    return p.read_bytes()


def read_any(path):
    """→ (list of (V, F), credit dict from a glTF's asset, the file's 'up' axis guess: 'y' or 'z')."""
    ext = Path(path).suffix.lower()
    if ext in (".glb", ".gltf"):
        parts, asset = read_gltf(path)
        extras = asset.get("extras") if isinstance(asset.get("extras"), dict) else {}
        return parts, extras, "y"  # glTF is y-up by definition
    if ext == ".obj":
        return read_obj(path), {}, "y"  # (OBJ from Nomad, uMake, Blender: y-up)
    if ext == ".stl":
        return read_stl(path), {}, "z"  # STL and 3MF come from CAD and 3D printing: z-up
    if ext == ".ply":
        return read_ply(path), {}, "y"
    if ext == ".3mf":
        return read_3mf(path), {}, "z"
    raise ImportError3D("Use a GLB, glTF, OBJ, STL, PLY or 3MF file (USDZ: export GLB, OBJ or STL from the app instead).")


# ---------------------------------------------------------------- shaping
def weld(V, F, tol):
    """Join vertices closer than tol; drop flat triangles."""
    key = np.round(V / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    V2 = V[first]
    F2 = inv[F]
    ok = (F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 0] != F2[:, 2])
    return V2, F2[ok]


def thin(V, F, target):
    """Vertex clustering on a grid that grows until the triangles fit (keeps the shape, loses fine detail)."""
    span = float(np.linalg.norm(V.max(0) - V.min(0))) or 1.0
    cell = span / 600
    while len(F) > target and cell < span:
        V2, F2 = weld(V, F, cell)
        if len(F2) <= target:
            return V2, F2
        cell *= 1.35
    return V, F


def normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)


def outward(V, F):
    """Turn the whole model's triangles to face out when most face in (a mesh wound the other way round)."""
    c = V.mean(0)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    out = ((V[F].mean(1) - c) * fn).sum(1)
    if out.sum() < 0:
        F = F[:, ::-1].copy()
    return F


def convert(path, label=None, up=None, turn=0):
    """→ the garment dict (the app's format). up: 'y' / 'z' (None: as the file says); turn: degrees about the up axis
    after the automatic turn (90° steps, to choose which side is the front)."""
    if os.path.getsize(path) > MAX_BYTES:
        raise ImportError3D("That file is too big (over 600 MB): export a lighter version from the app.")
    parts, credit, file_up = read_any(path)
    parts = [(V, F) for V, F in parts if len(V) and len(F)]
    if not parts:
        raise ImportError3D("No surface was found in that file (it may hold only lines or points).")
    off, Vs, Fs = 0, [], []
    for V, F in parts:
        Vs.append(V); Fs.append(F + off); off += len(V)
    V, F = np.concatenate(Vs), np.concatenate(Fs)
    F = F[(F >= 0).all(1) & (F < len(V)).all(1)]
    if (up or file_up) == "z":  # z-up (CAD) → y-up
        V = V[:, [0, 2, 1]] * np.array([1, 1, -1])
    span = float(np.linalg.norm(V.max(0) - V.min(0))) or 1.0
    V, F = weld(V, F, span * 2e-6)
    V, F = thin(V, F, MAX_TRIANGLES)
    used = np.unique(F)
    remap = np.full(len(V), -1); remap[used] = np.arange(len(used))
    V, F = V[used], remap[F]
    # its widest side to the front (as the app's garments: widest along x), then your turn
    xz = V[:, [0, 2]] - V[:, [0, 2]].mean(0)
    w, ev = np.linalg.eigh(xz.T @ xz)
    ax = ev[:, np.argmax(w)]
    a = -np.arctan2(ax[1], ax[0]) + np.radians(float(turn or 0))
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    V = V @ R.T
    lo, hi = V.min(0), V.max(0)
    k = 1.0 / max(1e-9, max(hi[1] - lo[1], 0.6 * max(hi[0] - lo[0], hi[2] - lo[2])))  # about 1 unit tall, as the T-shirt
    V = (V - [(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2]) * k
    F = outward(V, F)
    N = normals(V, F)
    P = V.astype(np.float32)
    lo, hi = P.min(0), P.max(0)
    W, H = float(hi[0] - lo[0]) or 1.0, float(hi[1] - lo[1]) or 1.0
    c = P[F].mean(1)
    front = c[:, 2] > (lo[2] + hi[2]) / 2
    ux_f = (P[:, 0] - lo[0]) / W
    ux_b = 1 - ux_f
    vy = (P[:, 1] - lo[1]) / H
    keys = np.where(front[:, None], F, F + len(P))
    usedk, inv = np.unique(keys.ravel(), return_inverse=True)
    src = usedk % len(P)
    back = usedk >= len(P)
    UV = np.stack([np.where(back, 0.5 + 0.5 * ux_b[src], 0.5 * ux_f[src]), vy[src]], 1)
    P2, N2 = P[src], N[src]
    F2 = inv.reshape(-1, 3)
    A2 = np.ones(len(P2), np.float32)
    areas = {"front": [0.125, 0.3, 0.375, 0.8], "back": [0.625, 0.3, 0.875, 0.8]}
    b64 = lambda x: base64.b64encode(np.ascontiguousarray(x).tobytes()).decode()  # noqa: E731
    plo, phi = P2.min(0), P2.max(0)
    sp = np.maximum(phi - plo, 1e-6)
    big = len(P2) > 65535
    name = label or Path(path).stem
    return {"name": name, "label": name[:40], "own": True,
            "positions": b64(np.round((P2 - plo) / sp * 65535).astype(np.uint16)),
            "uvs": b64(np.round(np.clip(UV, 0, 1) * 65535).astype(np.uint16)),
            "normals": b64(np.round(np.clip(N2, -1, 1) * 127).astype(np.int8)),
            "ao": b64(np.round(A2 * 255).astype(np.uint8)),
            "indices": b64(F2.astype(np.uint32 if big else np.uint16)),
            "format": {"pos": "u16", "pos_min": [round(float(v), 6) for v in plo], "pos_span": [round(float(v), 6) for v in sp],
                       "uv": "u16", "normal": "i8", "ao": "u8", "index": "u32" if big else "u16"},
            "vertices": int(len(P2)), "triangles": int(len(F2)), "print_areas": areas, "texture": [2, 1],
            "half_units": [round(W, 4), round(H, 4)],
            "credit": ({"title": str(credit.get("title", "")), "author": str(credit.get("author", "")),
                        "source": str(credit.get("source", "")), "license": str(credit.get("license", ""))}
                       if credit.get("author") or credit.get("license") else None)}


# ---------------------------------------------------------------- your models
def import_file(path, label=None, up=None, turn=0):
    p = Path(path)
    if p.suffix.lower() not in KINDS:
        raise ImportError3D("Use a GLB, glTF, OBJ, STL, PLY or 3MF file (USDZ: export GLB, OBJ or STL from the app instead).")
    if not p.is_file():
        raise ImportError3D("That file wasn't found.")
    g = convert(str(p), label, up, turn)
    mid = "own_" + uuid.uuid4().hex[:10]
    g.update(id=mid, source_file=str(p), up=up, turn=turn, added=time.time())
    (folder() / f"{mid}.json").write_text(json.dumps(g, separators=(",", ":")))
    return summary(g)


def redo(mid, up=None, turn=0):
    """Make it again from its file with another up axis or turn (the same id)."""
    g = get(mid)
    src = g.get("source_file")
    if not src or not os.path.isfile(src):
        raise ImportError3D("The model's own file isn't where it was any more: import it again.")
    g2 = convert(src, g.get("label"), up, turn)
    g2.update(id=mid, source_file=src, up=up, turn=turn, added=g.get("added"))
    (folder() / f"{mid}.json").write_text(json.dumps(g2, separators=(",", ":")))
    return summary(g2)


def summary(g):
    return {"id": g["id"], "label": g["label"], "triangles": g["triangles"], "credit": g.get("credit"), "up": g.get("up"), "turn": g.get("turn", 0)}


def _safe(mid):
    if not re.fullmatch(r"own_[0-9a-f]{10}", str(mid or "")):
        raise ImportError3D("That model wasn't found.")
    return folder() / f"{mid}.json"


def get(mid):
    f = _safe(mid)
    if not f.is_file():
        raise ImportError3D("That model wasn't found.")
    return json.loads(f.read_text())


def listing():
    out = []
    for f in sorted(folder().glob("own_*.json"), key=lambda x: x.stat().st_mtime):
        try:
            out.append(summary(json.loads(f.read_text())))
        except Exception:  # noqa: BLE001 (a damaged one is left out)
            continue
    return out


def remove(mid):
    f = _safe(mid)
    if f.is_file():
        f.unlink()
    return True

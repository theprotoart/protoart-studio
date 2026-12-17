"""Turn the downloaded garment models (Sketchfab, CC BY 4.0; see THIRD_PARTY_NOTICES.md) into the 3D Mockup's small
garment files (app/renderer/assets/garments/<name>.js).

What it does to each model (the changes CC BY asks us to say we made):
  * keeps only the garment (the shorts come on a body, which is dropped), turns it to face the camera, scales it to
    its real size (1 unit = 0.72 m, as the app's own garments);
  * simplifies the mesh (fast-simplification, quadric) to about `faces` triangles;
  * bakes soft shadow in the folds (ambient occlusion, our ao_bake.c) and keeps the smooth normals;
  * gives it new texture coordinates for the app's prints: the front and the back seen flat (a 2:1 picture, front half
    and back half), with the vertices split at the side seams;
  * stores it in 16-bit numbers (positions, texture coordinates), 8-bit normals and shadow.

Run (with the six .glb files in a folder):  python3 packaging/garments/import_garments.py ~/Desktop
Needs: numpy, trimesh, pygltflib, fast-simplification, gcc (for ao_bake.c).
"""
import base64
import json
import math
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "app", "renderer", "assets", "garments")
UNIT_M = 0.72  # metres per unit (the app's T-shirt is one unit tall)

# file, the parts to keep (geometry names; None = all), turn about the up axis (degrees, so the front faces +z),
# real height in metres, triangles to keep, print areas as fractions of the garment's box (x0, y0, x1, y1 seen from
# that side), how front and back are told apart ("mid": in front of / behind the middle of the cloth at that place;
# "centre": in front of / behind the garment's middle)
GARMENTS = {
    "tee": dict(panels={"front": ["Object_2", "Object_3"], "back": ["Object_5", "Object_6"]},
                file="t_shirt.glb", label="T-shirt", keep=["Object_0", "Object_1", "Object_2", "Object_3", "Object_5", "Object_6", "Object_8", "Object_9"], yaw=27.8, height=0.72, faces=70000,
                front=(0.32, 0.30, 0.68, 0.80), back=(0.30, 0.30, 0.70, 0.85), split="mid"),
    "hoodie": dict(file="hoodie.glb", label="Hoodie", keep=None, yaw=0, height=0.86, faces=60000,
                   front=(0.30, 0.38, 0.70, 0.68), back=(0.28, 0.25, 0.72, 0.66), split="mid"),
    "pants": dict(cull=0.02, file="sweatpants.glb", label="Pants", keep=None, yaw=0, height=1.04, faces=70000,
                  front=(0.54, 0.56, 0.82, 0.84), back=(0.22, 0.70, 0.46, 0.90), split="mid"),
    "shorts": dict(cull=0.02, file="male_tshirt_and_shorts_-_plain_texture.glb", label="Shorts", keep=["Object_4"], yaw=0,
                   height=0.46, faces=40000, front=(0.58, 0.40, 0.80, 0.78), back=(0.22, 0.56, 0.44, 0.86), split="mid"),
    "tote": dict(file="songket_denim_tote_bag.glb", label="Tote bag", keep=None, yaw=-90, height=0.66, faces=20000,
                 front=(0.14, 0.06, 0.86, 0.56), back=(0.14, 0.06, 0.86, 0.56), split="mid"),
    # (the tracksuit's Sketchfab title names a brand: the app calls it "Tracksuit"; the credit keeps the title, as CC BY asks)
    "tracksuit": dict(file="tracksuit.glb", label="Tracksuit", keep=None, yaw=0, height=1.48, faces=30000,
                      front=(0.36, 0.74, 0.64, 0.92), back=(0.32, 0.72, 0.68, 0.95), split="mid"),
    # (a pair, turned a quarter from its widest side so the outer side of each shoe faces the camera: front and back prints)
    "shoe": dict(file="shoe.glb", label="Sneakers", keep=None, yaw="auto+90", height=0.12, faces=20000,
                 front=(0.12, 0.18, 0.88, 0.78), back=(0.12, 0.18, 0.88, 0.78), split="centre"),
    "cap": dict(file="baseball_cap.glb", label="Cap", keep=None, yaw=0, height=0.15, faces=50000, map="dome",
                front_deg=(-38, 6, 38, 62), back_deg=(-30, 30, 30, 62), split="centre"),
}


def load(path, keep, panels=None):
    """-> (mesh, credit, face labels or None). With panels ({"front": [names], "back": [names]}) each pattern piece is
    simplified on its own, its edges kept, and the pieces welded after: the faces keep which panel they came from, so
    front and back split at the garment's real side seams (a print ends there, as on a printed shirt)."""
    s = trimesh.load(path, force="scene")
    parts, names, credit = [], [], {}
    for node in s.graph.nodes_geometry:
        T, gname = s.graph[node]
        if keep and gname not in keep:
            continue
        m = s.geometry[gname].copy()
        m.apply_transform(T)
        m.merge_vertices(merge_tex=True, merge_norm=True)
        parts.append(trimesh.Trimesh(m.vertices, m.faces, process=False))
        names.append(gname)
    import pygltflib
    g = pygltflib.GLTF2().load(path)
    credit = (g.asset.extras or {}) if g.asset else {}
    kept = drop_inner_copies(parts)
    names = [names[i] for i, p in enumerate(parts) if any(p is k for k in kept)]
    parts = kept
    if panels:
        return parts, names, credit
    m = trimesh.util.concatenate(parts)
    # weld across the pieces (an exporter's split meshes, a cloth's panels): simplifying a mesh in pieces opens gaps
    weld(m)
    return m, credit


def weld(m, labels=None):
    """Join the vertices that sit at the same place (a seam between two pieces), dropping flat triangles."""
    span = float(np.linalg.norm(m.bounds[1] - m.bounds[0]))
    m.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=max(3, int(-math.log10(span * 2e-5))))
    keep = m.nondegenerate_faces()
    m.update_faces(keep)
    m.remove_unreferenced_vertices()
    return labels[keep] if labels is not None else None


def drop_inner_copies(parts):
    """A cloth exported with thickness has each panel twice (outside and inside, the same shape a hair apart): keep
    the outer one (the farther from the garment's middle line)."""
    allv = np.concatenate([p.vertices for p in parts])
    axis = allv.mean(0)
    far = lambda p: float(np.mean(np.linalg.norm((p.vertices - axis)[:, [0, 2]], axis=1)))  # noqa: E731
    drop = set()
    for i, a in enumerate(parts):
        for j in range(i + 1, len(parts)):
            b = parts[j]
            if i in drop or j in drop or len(a.faces) != len(b.faces) or len(a.faces) < 500:
                continue
            ext = float(np.linalg.norm(a.bounds[1] - a.bounds[0]))
            if np.abs(a.bounds - b.bounds).max() < 0.02 * ext:
                drop.add(j if far(a) >= far(b) else i)
    return [p for k, p in enumerate(parts) if k not in drop]


def auto_yaw(m):
    """The turn that makes the garment's widest direction run along x (a T-shirt turned on its stand)."""
    xz = m.vertices[:, [0, 2]] - m.vertices[:, [0, 2]].mean(0)
    w, v = np.linalg.eigh(xz.T @ xz)
    ax = v[:, np.argmax(w)]
    return -math.degrees(math.atan2(ax[1], ax[0]))


def visibility(P, N, F, dirs=160, res=1024, one_side=False):
    """Per vertex: the share of directions it is seen from (0 = never: an inner layer); one_side: only from in front
    of its normal (how much its front side is seen)."""
    exe = os.path.join(tempfile.gettempdir(), "protoart_ao_bake")
    if not os.path.exists(exe):
        subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-o", exe, os.path.join(HERE, "ao_bake.c"), "-lm"], check=True)
    span = float(np.linalg.norm(P.max(0) - P.min(0)))
    inp = struct.pack("<ii", len(P), len(F)) + P.astype("<f4").tobytes() + N.astype("<f4").tobytes() + F.astype("<i4").tobytes()
    inp += struct.pack("<iif", dirs, res, -span * 0.004 if one_side else span * 0.004)
    out = subprocess.run([exe], input=inp, capture_output=True, check=True).stdout
    return np.frombuffer(out, "<f4").astype(np.float32)


def drop_hidden(m, keep_below=0.02):
    """Drop the triangles no one can see (all three corners hidden from every direction: the inner layer of a
    two-layer cloth), so simplifying the outer layer can't let the inner one show through it."""
    P = m.vertices.astype(np.float32)
    F = m.faces.astype(np.int64)
    vis = visibility(P, m.vertex_normals.astype(np.float32), F, dirs=96, res=1536)
    seen = (vis[F] > keep_below).any(1)
    out = trimesh.Trimesh(m.vertices, m.faces[seen], process=False)
    out.remove_unreferenced_vertices()
    return out


def bake_ao(P, N, F):
    exe = os.path.join(tempfile.gettempdir(), "protoart_ao_bake")
    if not os.path.exists(exe):
        subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-o", exe, os.path.join(HERE, "ao_bake.c"), "-lm"], check=True)
    span = float(np.linalg.norm(P.max(0) - P.min(0)))
    inp = struct.pack("<ii", len(P), len(F)) + P.astype("<f4").tobytes() + N.astype("<f4").tobytes() + F.astype("<i4").tobytes()
    inp += struct.pack("<iif", 160, 1024, span * 0.004)
    out = subprocess.run([exe], input=inp, capture_output=True, check=True).stdout
    ao = np.frombuffer(out, "<f4").astype(np.float32)
    ao = ao / max(1e-3, float(np.percentile(ao, 95)))  # the most open cloth is 1 (open sheets see both sides)
    # a few passes of neighbour averaging: shadow in folds is soft, so lone dark vertices (specks) go
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    deg = np.bincount(e[:, 0], minlength=len(P)).astype(np.float32) + 1
    for _ in range(4):
        acc = ao.copy()
        np.add.at(acc, e[:, 0], ao[e[:, 1]])
        ao = 0.5 * ao + 0.5 * acc / deg
    return np.clip(ao, 0, 1)


def sides(P, F, how):
    """True for front faces."""
    c = P[F].mean(1)
    if how == "centre":
        return c[:, 2] > (P[:, 2].min() + P[:, 2].max()) / 2
    # the middle of the cloth at each place: halfway between its nearest and farthest surface, on a coarse x/y grid
    # (surface points: the vertices and the triangles' middles); a cell with one layer only takes its neighbours' middle
    lo, hi = P.min(0), P.max(0)
    n = 24
    S = np.concatenate([P, c])
    cell = lambda X: (np.clip(((X[:, 1] - lo[1]) / (hi[1] - lo[1] + 1e-9) * n).astype(int), 0, n - 1),  # noqa: E731
                      np.clip(((X[:, 0] - lo[0]) / (hi[0] - lo[0] + 1e-9) * n).astype(int), 0, n - 1))
    zmin = np.full((n, n), np.inf); zmax = np.full((n, n), -np.inf)
    np.minimum.at(zmin, cell(S), S[:, 2]); np.maximum.at(zmax, cell(S), S[:, 2])
    depth = hi[2] - lo[2]
    ok = np.isfinite(zmin) & (zmax - zmin > 0.12 * depth)
    mid = np.where(ok, (zmin + zmax) / 2, np.nan)
    for _ in range(n):  # fill the one-layer cells from their neighbours
        if not np.isnan(mid).any():
            break
        pad = np.pad(mid, 1, constant_values=np.nan)
        nb = np.stack([pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]])
        fill = np.nanmean(np.where(np.isnan(nb), np.nan, nb), 0) if (~np.isnan(nb)).any() else nb[0]
        mid = np.where(np.isnan(mid), fill, mid)
    mid = np.where(np.isnan(mid), (lo[2] + hi[2]) / 2, mid)
    fy, fx = cell(c)
    return c[:, 2] > mid[fy, fx]


def outward(m):
    """Every triangle's front to the outside. Pieces made by different tools (or a kept inside copy) wind their
    triangles different ways: at a seam their smooth normals cancel (dark dashes along it), and the viewer can't tell
    the cloth's outside from its inside. Wind each connected piece one way, then turn the whole piece to the side
    that more light from outside reaches (an outside surface is seen from far more directions than its inside: a
    pocket, a cuff or a sleeve too, which the middle line of the garment can't tell)."""
    trimesh.repair.fix_winding(m)
    P = m.vertices.astype(np.float32)
    F = m.faces.astype(np.int64)
    N = m.vertex_normals.astype(np.float32)
    front_lit = visibility(P, N, F, dirs=96, res=1024, one_side=True)
    back_lit = visibility(P, -N, F, dirs=96, res=1024, one_side=True)
    comp = trimesh.graph.connected_components(m.face_adjacency, nodes=np.arange(len(m.faces)), min_len=1)
    diff = (front_lit - back_lit)[F].mean(1)
    score = diff * m.area_faces
    flip = np.zeros(len(m.faces), bool)
    for part in comp:
        part = np.asarray(part)
        if float(score[part].sum()) < 0:
            flip[part] = True
    # where the light test is clear, each triangle on its own (a pocket stitched on: the edges where pieces join
    # leave the winding mixed); where it isn't (hidden folds), the piece's majority
    clear = np.abs(diff) > 0.25
    flip[clear] = diff[clear] < 0
    if flip.any():
        f = m.faces.copy()
        f[flip] = f[flip][:, ::-1]
        m.faces = f
    return m


def simplify(m, faces):
    import fast_simplification
    if len(m.faces) <= faces:
        return m
    v, f = fast_simplification.simplify(m.vertices.astype(np.float32), m.faces.astype(np.int32),
                                        target_reduction=1 - faces / len(m.faces), agg=2.0, preserve_border=True)
    return trimesh.Trimesh(v, f, process=False)


def build(name, spec, src):
    labels = None
    if spec.get("panels"):  # pieces simplified one by one, edges kept, then welded: faces know their panel
        parts, names, credit = load(os.path.join(src, spec["file"]), spec["keep"], spec["panels"])
        total = sum(len(p.faces) for p in parts)
        done, lab = [], []
        for p, nm in zip(parts, names):
            q = simplify(p, max(200, int(spec["faces"] * len(p.faces) / total)))
            done.append(q)
            lab.append(np.full(len(q.faces), 1 if nm in spec["panels"]["front"] else 2 if nm in spec["panels"]["back"] else 0, np.int8))
        m, labels = trimesh.util.concatenate(done), np.concatenate(lab)
        labels = weld(m, labels)
        spec = dict(spec, faces=10 ** 9)  # (already simplified)
    else:
        m, credit = load(os.path.join(src, spec["file"]), spec["keep"])
    yaw = auto_yaw(m) if spec["yaw"] is None else auto_yaw(m) + 90 if spec["yaw"] == "auto+90" else spec["yaw"]
    m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(yaw), [0, 1, 0]))
    lo, hi = m.bounds
    k = (spec["height"] / UNIT_M) / (hi[1] - lo[1])
    m.apply_translation([-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2])
    m.apply_scale(k)
    if spec.get("cull"):
        n0 = len(m.faces)
        m = drop_hidden(m, spec["cull"])
        print(f"  {name}: {n0 - len(m.faces)} hidden triangles dropped of {n0}")
    m = simplify(m, spec["faces"])
    m.remove_unreferenced_vertices()
    outward(m)
    P = m.vertices.astype(np.float32)
    F = m.faces.astype(np.int64)
    N = m.vertex_normals.astype(np.float32)
    ao = bake_ao(P, N, F)
    lo, hi = P.min(0), P.max(0)
    W, H = float(hi[0] - lo[0]), float(hi[1] - lo[1])
    if spec.get("map") == "dome":
        # 🧢 a dome (a cap's crown): around it by angle, up it by elevation, so a print follows the curve with no
        # smearing on the sides; front and back meet at the sides. ux/vy as for the flat way: 0..1 across a half, up
        top = P[:, 1] > lo[1] + 0.7 * H
        cx, cz = float(P[top, 0].mean()), float(P[top, 2].mean())
        base = lo[1] + 0.12 * H
        dx, dy, dz = P[:, 0] - cx, P[:, 1] - base, P[:, 2] - cz
        r = np.hypot(dx, dz)
        ang = np.arctan2(dx, dz)
        phi = np.arctan2(dy, r)
        c = P[F].mean(1)
        front = np.abs(np.arctan2(c[:, 0] - cx, c[:, 2] - cz)) < np.pi / 2
        beta = np.arctan2(-dx, -dz)  # (the back, seen from behind: its middle at 0)
        lo_phi, hi_phi = float(phi.min()), float(np.radians(80))
        vy = np.clip((phi - lo_phi) / (hi_phi - lo_phi), 0, 1)
        R = float(np.percentile(r[(phi > 0) & (phi < 0.5)], 90)) if ((phi > 0) & (phi < 0.5)).any() else W / 2
        ux_f = np.clip((ang + np.pi / 2) / np.pi, 0, 1)
        ux_b = np.clip((beta + np.pi / 2) / np.pi, 0, 1)
        W, H = np.pi * R, (hi_phi - lo_phi) * R  # (half_units: the texture's half in units, across and up)
        to_v = lambda deg: round(float((np.radians(deg) - lo_phi) / (hi_phi - lo_phi)), 4)  # noqa: E731
        fa, ba = spec["front_deg"], spec["back_deg"]
        spec = dict(spec, front=((fa[0] + 90) / 180, to_v(fa[1]), (fa[2] + 90) / 180, to_v(fa[3])),
                    back=((ba[0] + 90) / 180, to_v(ba[1]), (ba[2] + 90) / 180, to_v(ba[3])))
    else:
        front = sides(P, F, spec["split"])
        if labels is not None and len(labels) == len(F):  # the garment's own panels decide where they are
            front = np.where(labels == 1, True, np.where(labels == 2, False, front))
        ux_f = (P[:, 0] - lo[0]) / W
        ux_b = 1 - ux_f  # (the back is seen from behind: mirrored)
        vy = (P[:, 1] - lo[1]) / H
    # split the vertices the front and the back share; each side gets its own texture coordinates
    keys = np.where(front[:, None], F, F + len(P))  # vertex i on the front = i, on the back = i + nv
    used, inv = np.unique(keys.ravel(), return_inverse=True)
    src_i = used % len(P)
    is_back = used >= len(P)
    U = np.where(is_back, 0.5 + 0.5 * ux_b[src_i], 0.5 * ux_f[src_i])
    UV = np.stack([U, vy[src_i]], 1)
    P2, N2, A2 = P[src_i], N[src_i], ao[src_i]
    F2 = inv.reshape(-1, 3)

    def area(r, back):
        x0, y0, x1, y1 = r
        return [round(0.5 + 0.5 * x0, 4) if back else round(0.5 * x0, 4), y0, round(0.5 + 0.5 * x1, 4) if back else round(0.5 * x1, 4), y1]
    return pack(P2, UV, N2, A2, F2, {"front": area(spec["front"], False), "back": area(spec["back"], True)},
                name, spec["label"], [round(W, 4), round(H, 4)], credit)


def pack(P, UV, N, A, F, areas, name, label, half_units, credit):
    b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()  # noqa: E731
    lo, hi = P.min(0), P.max(0)
    span = np.maximum(hi - lo, 1e-6)
    q = np.round((P - lo) / span * 65535).astype(np.uint16)
    quv = np.round(np.clip(UV, 0, 1) * 65535).astype(np.uint16)
    qn = np.round(np.clip(N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-9), -1, 1) * 127).astype(np.int8)
    qa = np.round(np.clip(A, 0, 1) * 255).astype(np.uint8)
    big = len(P) > 65535
    return {"name": name, "label": label, "positions": b64(q), "uvs": b64(quv), "normals": b64(qn), "ao": b64(qa),
            "indices": b64(F.astype(np.uint32 if big else np.uint16)),
            "format": {"pos": "u16", "pos_min": [round(float(v), 6) for v in lo], "pos_span": [round(float(v), 6) for v in span],
                       "uv": "u16", "normal": "i8", "ao": "u8", "index": "u32" if big else "u16"},
            "vertices": int(len(P)), "triangles": int(len(F)), "print_areas": areas, "texture": [2, 1], "half_units": half_units,
            "made_by": f"\"{credit.get('title', '')}\" by {credit.get('author', '')}, {credit.get('license', 'CC-BY-4.0')}, "
                       f"{credit.get('source', '')}; simplified, re-mapped and shaded by packaging/garments/import_garments.py",
            "credit": {"title": credit.get("title", ""), "author": credit.get("author", ""), "source": credit.get("source", ""),
                       "license": "CC BY 4.0"}}


if __name__ == "__main__":
    src = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/Desktop")
    only = sys.argv[2:] or list(GARMENTS)
    for name in only:
        g = build(name, GARMENTS[name], src)
        path = os.path.join(OUT, name + ".js")
        with open(path, "w") as f:
            f.write("// " + g["made_by"] + "\nwindow.PROTOART_GARMENTS = window.PROTOART_GARMENTS || {};\n"
                    f"window.PROTOART_GARMENTS[{json.dumps(name)}] = " + json.dumps(g, separators=(",", ":")) + ";\n")
        print(f"{name}: {g['vertices']} vertices, {g['triangles']} triangles, {os.path.getsize(path) / 1e6:.2f} MB")

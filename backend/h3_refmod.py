"""🧬 RefMods for 🎬 Video (MiniMax-H3): a person or a thing as a small ready-made file, in place of a ⭐ Reference picture.

A RefMod (Luisacaotica/ComfyUI-MiniMaxH3Mod, MIT; files such as malcolmrey's minimaxh3_<name>_v1_refmod.safetensors,
1-2 MB, WTFPL) is a reference picture already turned into the video VAE's latents (normalized, (1, 24, 1, h, w)) and
stored with its metadata in the safetensors header ("refmod_meta"). It goes in beside the clip exactly where a ⭐
Reference picture's latents go (Ref2VA's reference rows), but with no vision block in the prompt: you name the person
<Subject 1>, <Subject 2>… in the words instead of <Picture 1>.

Strength below 1 mixes the latents toward a heavily blurred copy of themselves (the node's `_blur_latent`: a blurred
copy stays a plausible latent, where scaling toward zero reads as grey and noise as a wrong texture). Copies repeat
the same reference (2-3 = a noticeably stronger likeness, each copy costs its rows). Written from core.py / nodes.py
of ComfyUI-MiniMaxH3Mod @ main (H3RefMod.ref_block, _blur_latent, _ref_blocks).
"""
import json
import struct
from pathlib import Path

import numpy as np

META_KEY = "refmod_meta"
CHANNELS = 24  # MiniMax-H3's video VAE latent channels
MAX_COPIES = 10


def folder():
    import paths
    d = paths.HOME / "refmods"
    d.mkdir(parents=True, exist_ok=True)
    return d


def header(path):
    """The safetensors header of `path`: {"__metadata__": {...}, tensor name: {dtype, shape, data_offsets}}."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if not 0 < n < 50_000_000:
            raise ValueError(f"{Path(path).name} isn't a .safetensors file")
        return json.loads(f.read(n))


def meta(path):
    """The RefMod's metadata (name, kind, latent_h, latent_w, description, concept_type…), or None if `path` isn't one."""
    try:
        h = header(path)
    except (OSError, ValueError, struct.error):
        return None
    m = (h.get("__metadata__") or {}).get(META_KEY)
    if m:
        try:
            m = json.loads(m)
        except ValueError:
            m = None
    if not isinstance(m, dict):
        side = Path(path).with_suffix(".json")  # (older files: the metadata beside it)
        try:
            m = json.loads(side.read_text()) if side.is_file() else None
        except (OSError, ValueError):
            m = None
    if not isinstance(m, dict) or "latent" not in h:
        return None
    m = dict(m)
    m["shape"] = list(h["latent"].get("shape") or [])
    return m


def describe(path):
    """One row for the app's list: what the file is, and whether 🎬 Video can use it."""
    m = meta(path)
    p = Path(path)
    if m is None:
        return {"path": str(p), "name": p.stem, "ok": False, "why": "not a RefMod (no refmod_meta in the file)"}
    kind = m.get("kind", "image")
    shape = m.get("shape") or []
    ok, why = True, ""
    if m.get("kind") == "bundle":
        ok, why = False, "a RefMod bundle (several in one file): not supported yet"
    elif kind != "image":
        ok, why = False, f"a {kind} RefMod: only picture RefMods (identity, clothing, style…) are supported for now"
    elif len(shape) != 5 or shape[1] != CHANNELS:
        ok, why = False, f"latents shaped {shape}, not MiniMax-H3's (1, {CHANNELS}, 1, h, w)"
    name = str(m.get("name") or p.stem)
    for pre, suf in (("minimaxh3_", ""), ("", "_v1_refmod"), ("", "_refmod")):
        if pre and name.startswith(pre):
            name = name[len(pre):]
        if suf and name.endswith(suf):
            name = name[: -len(suf)]
    return {"path": str(p), "name": name, "ok": ok, "why": why, "kind": kind,
            "concept": m.get("concept_type") or "generic", "description": m.get("description") or "",
            "size": [int(shape[3]), int(shape[4])] if len(shape) == 5 else None,
            "config": m.get("refmod_config") or None}


def listing():
    return [describe(p) for p in sorted(folder().glob("*.safetensors"))]


def _pool_edges(n, out):
    """PyTorch's adaptive average pooling bins: [floor(i*n/out), ceil((i+1)*n/out))."""
    return [(i * n // out, -(-(i + 1) * n // out)) for i in range(out)]


def _resize_linear(a, n, axis):
    """Linear interpolation along `axis` to `n` samples, align_corners=False (PyTorch's 'trilinear' per axis)."""
    m = a.shape[axis]
    if m == n:
        return a
    x = (np.arange(n) + 0.5) * (m / n) - 0.5
    x = np.clip(x, 0, m - 1)
    lo = np.floor(x).astype(int)
    hi = np.minimum(lo + 1, m - 1)
    w = (x - lo).reshape([-1 if i == axis else 1 for i in range(a.ndim)])
    return np.take(a, lo, axis=axis) * (1 - w) + np.take(a, hi, axis=axis) * w


def blur(z, factor=8):
    """`_blur_latent` for one picture's latents (C, H, W): average-pooled to H//factor × W//factor, then stretched back."""
    c, h, w = z.shape
    sh, sw = max(1, h // factor), max(1, w // factor)
    down = np.empty((c, sh, sw), np.float32)
    for i, (a, b) in enumerate(_pool_edges(h, sh)):
        for j, (p, q) in enumerate(_pool_edges(w, sw)):
            down[:, i, j] = z[:, a:b, p:q].mean(axis=(1, 2))
    return _resize_linear(_resize_linear(down, h, 1), w, 2).astype(np.float32)


def block(latent, strength=1.0):
    """The reference rows' latents (24, h, w) for one RefMod at `strength` (0-1), or None when 0."""
    z = np.asarray(latent, np.float32)
    if z.ndim == 5:
        z = z[0, :, 0]
    if z.ndim != 3 or z.shape[0] != CHANNELS:
        raise ValueError(f"RefMod latents shaped {list(np.shape(latent))}: not MiniMax-H3's (1, 24, 1, h, w)")
    if z.shape[1] % 2 or z.shape[2] % 2:  # (2×2 patches: an odd edge loses its last row / column)
        z = z[:, : z.shape[1] // 2 * 2, : z.shape[2] // 2 * 2]
    s = max(0.0, min(1.0, float(strength)))
    if s <= 0:
        return None
    if s < 1:
        z = s * z + (1 - s) * blur(z)
    return z.astype(np.float32)


def blocks(mods, load):
    """[{path, strength, copies}] -> the latents to add as reference rows, each copy its own. `load(path)` returns
    the file's "latent" tensor as numpy (the worker reads it with MLX)."""
    out = []
    for m in mods or []:
        z = block(load(m["path"]), m.get("strength", 1.0))
        if z is not None:
            out += [z] * max(1, min(MAX_COPIES, int(m.get("copies") or 1)))
    return out


def check(mods):
    """The RefMods a clip asks for, checked before it starts -> [{path, strength, copies}]."""
    out = []
    for m in mods or []:
        if not isinstance(m, dict) or not m.get("path"):
            continue
        d = describe(m["path"]) if Path(m["path"]).is_file() else {"ok": False, "why": "the file isn't there any more",
                                                                  "name": Path(m["path"]).stem}
        if not d["ok"]:
            raise ValueError(f"🧬 RefMod {d['name']}: {d['why']}.")
        out.append({"path": str(m["path"]), "strength": max(0.0, min(1.0, float(m.get("strength", 1.0)))),
                    "copies": max(1, min(MAX_COPIES, int(m.get("copies") or 1)))})
    return out[:8]

"""💪 Likeness: how strongly an edit follows each extra picture (a weight per picture, 1 = as the model does it).

Edit models (FLUX.2 Klein, FLUX 3, FIBO 2.0, Krea 2 …) put every reference picture into the same attention as the
picture being drawn, as extra tokens. Each of the drawing's tokens shares out its attention over all the tokens it can
see (a softmax). Adding log(w) to the scores of one picture's tokens multiplies that picture's share by w before the
softmax renormalises: w = 2 makes the drawing look at that picture about twice as much (a stronger likeness), w = 0.5
half as much, w = 0 ignores it. Only the drawing's rows are changed; the pictures still read themselves as before.

This module is written from scratch for Protoart Studio (no code from any node pack). It holds the bookkeeping that
is the same for every model and for both engines; the MLX side (the Mac) patches MLX's scaled_dot_product_attention,
the torch side (the PC) diffusers' dispatch_attention_fn, and both are active only while the model's transformer runs.

Where the pictures' tokens sit in each model's attention ("layout"):
  tail         [text | drawing | picture 1 | picture 2 …]   FLUX.2 Klein (both engines), FIBO 2.0 ([gist | …])
  after_draw   [drawing | picture 1 | picture 2 … | text]   FLUX 3's single stream
"""
from __future__ import annotations

import math
import threading

LOWEST, HIGHEST = 0.0, 2.0
STATE = {"plan": None, "inside": 0}
_LOCK = threading.Lock()
LAYOUTS = ("tail", "after_draw")
FAMILIES = {"flux2": "tail", "flux3": "after_draw", "fibo2": "tail"}  # (Krea 2 uses its own boosts: krea2_edit)


def clean_weights(weights, n=None):
    """The weights from the app -> floats in 0..2 (anything unreadable is 1), padded / cut to n pictures."""
    out = []
    for w in list(weights or []):
        try:
            v = float(w)
        except (TypeError, ValueError):
            v = 1.0
        if not math.isfinite(v):
            v = 1.0
        out.append(min(HIGHEST, max(LOWEST, v)))
    if n is not None:
        out = (out + [1.0] * n)[:n]
    return out


def needed(weights):
    """True when any picture's weight isn't 1 (otherwise nothing is changed at all)."""
    return any(abs(w - 1.0) > 1e-3 for w in clean_weights(weights))


OUTSIDE = 0.08  # 📍 a picture kept to an area: how much the rest of the drawing still looks at it


def make_plan(layout, weights, regions=None, size=None):
    """regions: per picture None (anywhere) or a box (x0, y0, x1, y1) in 0..1 of the drawing where it acts;
    size: the drawing's (width, height) in pixels (to lay its tokens out in rows)."""
    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout {layout}")
    return {"layout": layout, "weights": clean_weights(weights), "lens": None, "draw": None, "applied": 0,
            "regions": list(regions or []), "size": tuple(size) if size else None}


def clean_box(b):
    try:
        x0, y0, x1, y1 = (min(1.0, max(0.0, float(v))) for v in b)
    except (TypeError, ValueError):
        return None
    return (x0, y0, x1, y1) if x1 - x0 > 0.01 and y1 - y0 > 0.01 else None


def grid(draw, size):
    """The drawing's tokens as rows × columns (row-major), from its token count and its pixel size; None if unsure."""
    if not draw or not size or not size[0] or not size[1]:
        return None
    th = max(1, round(math.sqrt(draw * size[1] / size[0])))
    for h in (th, th - 1, th + 1):
        if h > 0 and draw % h == 0:
            return h, draw // h
    return None


def region_rows(box, draw, size):
    """📍 Which of the drawing's tokens lie inside the box -> list of 0/1, or None."""
    g, box = grid(draw, size), clean_box(box) if box is not None else None
    if g is None or box is None:
        return None
    th, tw = g
    x0, y0, x1, y1 = box
    out = []
    for r in range(th):
        cy = (r + 0.5) / th
        for c in range(tw):
            cx = (c + 0.5) / tw
            out.append(1 if (x0 <= cx <= x1 and y0 <= cy <= y1) else 0)
    return out


def needed_any(weights, regions):
    return needed(weights) or any(clean_box(b) is not None for b in (regions or []) if b is not None)


def log_bias(w):
    return math.log(max(w, 1e-4))  # (0 -> a large negative score: that picture is all but ignored)


def placement(lq, lk, plan):
    """Where the bias goes for one attention call of query length lq and key length lk.
    -> (row_start, row_end, [(col_start, col_end, log-bias), …]) in that call's own indices, or None (leave it)."""
    lens, draw = plan.get("lens"), plan.get("draw")
    if not lens or not draw:
        return None
    n = sum(lens)
    if lk < draw + n or lq < 1:
        return None
    if plan["layout"] == "tail":  # keys end with the pictures; the drawing sits just before them
        ref0 = lk - n
        r0, r1 = ref0 - draw, ref0
        if r1 > lq or r0 < 0:  # (a query of only the pictures, or something else: not ours)
            return None
    else:  # "after_draw": the drawing first, then the pictures, then the words
        if lq != lk:
            return None
        ref0, r0, r1 = draw, 0, draw
    cols, off = [], ref0
    regions = plan.get("regions") or []
    for j, (ln, w) in enumerate(zip(lens, plan["weights"])):
        rows = None
        if j < len(regions) and regions[j] is not None:
            rows = plan.setdefault("_rows", {}).get(j)
            if rows is None:
                rows = region_rows(regions[j], draw, plan.get("size"))
                plan["_rows"][j] = rows
        if rows is not None and len(rows) == r1 - r0:  # 📍 inside its area at its weight, elsewhere only a little
            cols.append((off, off + ln, log_bias(w), tuple(rows), log_bias(w * OUTSIDE)))
        elif abs(w - 1.0) > 1e-3:
            cols.append((off, off + ln, log_bias(w)))
        off += ln
    return (r0, r1, cols) if cols else None


def lens_from_t(t_values):
    """FLUX.2: the drawing's tokens have time coordinate 0, picture i's 10 + 10·i. -> (drawing tokens, [tokens per
    picture in order]) or (drawing, None) when the pictures aren't in this call (a cached step)."""
    draw, order, counts = 0, [], {}
    for t in t_values:
        t = float(t)
        if t == 0:
            draw += 1
            continue
        if t not in counts:
            order.append(t)
            counts[t] = 0
        counts[t] += 1
    return draw, ([counts[t] for t in order] if order else None)


def lens_from_layers(layer_values):
    """FLUX 3: picture i's tokens carry layer −(1+i). -> [tokens per picture in order]."""
    order, counts = [], {}
    for v in layer_values:
        v = float(v)
        if v not in counts:
            order.append(v)
            counts[v] = 0
        counts[v] += 1
    return [counts[v] for v in order]


class active:
    """`with active(plan):` the plan is used by every attention call inside the model's transformer."""

    def __init__(self, plan):
        self.plan = plan

    def __enter__(self):
        _LOCK.acquire()
        STATE["plan"], STATE["inside"] = self.plan, 0
        return self.plan

    def __exit__(self, *exc):
        STATE["plan"], STATE["inside"] = None, 0
        _LOCK.release()
        return False


# ------------------------------------------------------------------------------------------- MLX (the Mac)
_MLX = {"orig": None, "wrapped": None, "cache": {}}


def _mlx_mask(lq, lk, dtype, plan):
    import mlx.core as mx
    where = placement(lq, lk, plan)
    if where is None:
        return None
    key = (lq, lk, str(dtype), where[0], where[1], tuple(c[:3] + (hash(c[3]),) if len(c) > 3 else c for c in where[2]))
    m = _MLX["cache"].get(key)
    if m is None:
        import numpy as np
        r0, r1, cols = where
        m = mx.zeros((lq, lk), dtype=mx.float32)
        for c in cols:
            a, b, v = c[:3]
            colind = np.zeros((lk,), np.float32)
            colind[a:b] = 1.0
            rowv = np.zeros((lq,), np.float32)
            if len(c) > 3:  # 📍 per row: inside the area v, outside the smaller one
                rowv[r0:r1] = np.where(np.array(c[3], bool), v, c[4])
            else:
                rowv[r0:r1] = v
            m = m + mx.array(rowv)[:, None] * mx.array(colind)[None, :]
        m = m.astype(dtype)
        if len(_MLX["cache"]) > 8:
            _MLX["cache"].clear()
        _MLX["cache"][key] = m
    return m


def mlx_install():
    """Route MLX's scaled_dot_product_attention (and every mflux module that imported it by name) through the
    likeness bias. Safe to call again after more modules are loaded; does nothing without a plan."""
    import sys
    import mlx.core.fast as fast
    if _MLX["orig"] is None:
        orig = fast.scaled_dot_product_attention

        def sdpa(q, k, v, *a, **kw):
            plan = STATE["plan"]
            if plan is not None and STATE["inside"] > 0 and not a and q.ndim == 4:
                mask = kw.get("mask")
                if mask is None or not isinstance(mask, str):
                    extra = _mlx_mask(q.shape[2], k.shape[2], q.dtype, plan)
                    if extra is not None:
                        kw["mask"] = extra if mask is None else mask + extra
                        plan["applied"] += 1
            return orig(q, k, v, *a, **kw)

        _MLX["orig"], _MLX["wrapped"] = orig, sdpa
        fast.scaled_dot_product_attention = sdpa
    orig, sdpa = _MLX["orig"], _MLX["wrapped"]
    for name, mod in list(sys.modules.items()):
        if (name.startswith("mflux.") or name.startswith("krea2_")) and getattr(mod, "scaled_dot_product_attention", None) is orig:
            mod.scaled_dot_product_attention = sdpa
    return sdpa


def mlx_watch(transformer, family):
    """Mark the transformer's runs (the bias applies only inside them) and read where the pictures are from its
    inputs on the first call that has them."""
    cls = type(transformer)
    if getattr(cls, "_protoart_likeness", False):
        return
    plain = cls.__call__

    def call(self, *a, **kw):
        plan = STATE["plan"]
        if plan is None:
            return plain(self, *a, **kw)
        try:
            _locate(plan, family, self, a, kw)
        except Exception as e:  # noqa: BLE001  (the edit still runs, just without the weights)
            print("[likeness] couldn't find the pictures:", e, flush=True)
        STATE["inside"] += 1
        try:
            return plain(self, *a, **kw)
        finally:
            STATE["inside"] -= 1

    cls.__call__ = call
    cls._protoart_likeness = True


def _arg(a, kw, name, index):
    if name in kw:
        return kw[name]
    return a[index] if len(a) > index else None


def _locate(plan, family, model, a, kw):
    import numpy as np
    if family == "flux2":  # (hidden_states, encoder_hidden_states, timestep, img_ids, txt_ids, …)
        ids = _arg(a, kw, "img_ids", 3)
        if ids is None:
            return
        t = np.array(ids[0, :, 0] if ids.ndim == 3 else ids[:, 0]).reshape(-1)
        draw, lens = lens_from_t(t)
        if lens:
            plan["draw"], plan["lens"] = draw, lens
    elif family == "flux3":  # (hidden_states, img_ids, encoder_hidden_states, txt_ids, timestep, …, cond_ids)
        hs, cond = _arg(a, kw, "hidden_states", 0), kw.get("cond_ids")
        if cond is None and len(a) > 7:
            cond = a[7]
        if hs is not None and cond is not None and cond.shape[0] > 0:
            plan["draw"] = int(hs.shape[1])
            plan["lens"] = lens_from_layers(np.array(cond[:, 3]).reshape(-1))
    elif family == "fibo2":  # (latents (B, C, H, W), sigma, encoder_hidden_states, context_latents)
        lat, ctx = _arg(a, kw, "latents", 0), _arg(a, kw, "context_latents", 3)
        if lat is not None and ctx:
            p = int(getattr(model, "patch_size", 2))
            plan["draw"] = int(lat.shape[2] // p) * int(lat.shape[3] // p)
            plan["lens"] = [int(c.shape[2] // p) * int(c.shape[3] // p) for c in ctx]


# ------------------------------------------------------------------------------------------- torch (the PC)
_TORCH = {"orig": None, "mod": None}


def torch_install():
    """The PC's FLUX.2 Klein (diffusers): its attention calls go through the likeness bias while a plan is set."""
    from diffusers.models.transformers import transformer_flux2 as tf
    if _TORCH["orig"] is None:
        orig = tf.dispatch_attention_fn

        def dispatch(query, key, value, *a, **kw):
            plan = STATE["plan"]
            if plan is not None and STATE["inside"] > 0 and query.ndim == 4 and not a and kw.get("attn_mask") is None:
                where = placement(query.shape[1], key.shape[1], plan)  # (diffusers: (batch, tokens, heads, dim))
                if where is not None:
                    import torch
                    r0, r1, cols = where
                    m = torch.zeros((query.shape[1], key.shape[1]), dtype=query.dtype, device=query.device)
                    for c in cols:
                        c0, c1, v = c[:3]
                        if len(c) > 3:  # 📍 per row: inside the area v, outside the smaller one
                            rv = torch.tensor([v if x else c[4] for x in c[3]], dtype=query.dtype, device=query.device)
                            m[r0:r1, c0:c1] = rv[:, None]
                        else:
                            m[r0:r1, c0:c1] = v
                    kw["attn_mask"] = m[None, None]
                    plan["applied"] += 1
            return orig(query, key, value, *a, **kw)

        _TORCH["orig"], _TORCH["mod"] = orig, tf
        tf.dispatch_attention_fn = dispatch


def torch_watch(transformer):
    if getattr(transformer, "_protoart_likeness", False):
        return

    def pre(module, args, kwargs):
        plan = STATE["plan"]
        if plan is not None:
            ids = kwargs.get("img_ids")
            if ids is not None:
                t = (ids[0, :, 0] if ids.ndim == 3 else ids[:, 0]).float().cpu().numpy().reshape(-1)
                draw, lens = lens_from_t(t)
                if lens:
                    plan["draw"], plan["lens"] = draw, lens
            STATE["inside"] += 1

    def post(module, args, kwargs, out):
        if STATE["plan"] is not None:
            STATE["inside"] = max(0, STATE["inside"] - 1)

    transformer.register_forward_pre_hook(pre, with_kwargs=True)
    transformer.register_forward_hook(post, with_kwargs=True)
    transformer._protoart_likeness = True

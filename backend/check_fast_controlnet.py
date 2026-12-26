"""Checks the fast engine's ControlNet (mlx_sd/controlnet.py) against diffusers' own, on this Mac: the same random
inputs through both, then how far apart their outputs are. Run by “Check fast ControlNet.command” (app closed).

  python check_fast_controlnet.py torch   (the app's Python: diffusers / PyTorch; saves inputs and outputs)
  python check_fast_controlnet.py mlx     (venv-mlx: the fast engine; compares)
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paths  # noqa: E402

paths.apply_hub_cache()  # (the downloads folder you chose, e.g. on an external drive: where Union ProMax is)
OUT = Path.home() / ".protoartstudio" / "tmp" / "cncheck"
CFG = json.loads((HERE / "mlx_sd" / "unet_configs.json").read_text())
SIZE = 512


def cases():
    import controlnet as cnet
    out = []
    f = cnet.mlx_file("union:canny", checked=False)
    if f:
        out.append({"id": "union", "label": "Union ProMax (SDXL)", "kind": "union:canny", "file": f, "family": "sdxl", "mode": 3, "group": "union"})
    for u in cnet.user_files():
        if not u["problem"] and u["layout"] == "diffusers" and u["family"] in ("sdxl", "sd15"):
            out.append({"id": "user_" + u["name"][:30], "label": u["name"], "kind": "user:" + u["name"], "file": u["file"],
                        "family": u["family"], "group": u["family"]})
    for k in cnet.TYPES:
        if k in getattr(cnet, "SUBFOLDER", {}):
            continue  # (its weights sit in a folder of the repo: one of the others is checked instead)
        f = cnet.mlx_file(k, checked=False)
        if f:
            out.append({"id": "sd15_" + k, "label": f"SD 1.5 {k}", "kind": k, "file": f, "family": "sd15", "group": "sd15"})
            break
    return out


def inputs(family):
    import numpy as np
    rng = np.random.default_rng(0)
    d = 2048 if family == "sdxl" else 768
    lat = SIZE // 8
    x = {"x": rng.standard_normal((2, lat, lat, 4)).astype(np.float32),
         "ctx": rng.standard_normal((2, 77, d)).astype(np.float32),
         "cond": rng.random((2, SIZE, SIZE, 3)).astype(np.float32)}
    if family == "sdxl":
        x["text_embeds"] = rng.standard_normal((2, 1280)).astype(np.float32)
        x["time_ids"] = np.array([[SIZE, SIZE, 0, 0, SIZE, SIZE]] * 2, np.float32)
    return x


def run_torch(c):
    import numpy as np
    import torch
    import diffusers
    import controlnet as cnet
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    dt = torch.float16 if dev in ("mps", "cuda") else torch.float32
    if c["kind"].startswith("union:"):
        model = cnet.load_union(dt)
    elif c["kind"].startswith("user:"):
        class Cfg(dict):
            __getattr__ = dict.__getitem__

        class U:
            config = Cfg(CFG[c["family"]])
        model = cnet._load_user_xl(c["kind"], c["label"], c["file"], "diffusers", U, dt, lambda m: None, family=c["family"])
    else:
        model = diffusers.ControlNetModel.from_pretrained(cnet.TYPES[c["kind"]][1], torch_dtype=dt, local_files_only=True)
    model = model.to(dev).eval()
    x = inputs(c["family"])
    t = lambda a: torch.from_numpy(a).to(dev, dt)  # noqa: E731
    kw = dict(encoder_hidden_states=t(x["ctx"]), conditioning_scale=0.7, return_dict=False)
    if c["family"] == "sdxl":
        kw["added_cond_kwargs"] = {"text_embeds": t(x["text_embeds"]), "time_ids": t(x["time_ids"])}
    cond = t(x["cond"]).permute(0, 3, 1, 2)
    if c["kind"].startswith("union:"):
        onehot = torch.zeros(2, model.config.num_control_type, device=dev, dtype=dt)
        onehot[:, c["mode"]] = 1
        kw.update(controlnet_cond=[cond], control_type=onehot, control_type_idx=[c["mode"]])
    else:
        kw["controlnet_cond"] = cond
    with torch.no_grad():
        downs, mid = model(t(x["x"]).permute(0, 3, 1, 2), torch.tensor(500, device=dev), **kw)
    res = {f"d{i}": d.float().permute(0, 2, 3, 1).cpu().numpy() for i, d in enumerate(downs)}
    res["mid"] = mid.float().permute(0, 2, 3, 1).cpu().numpy()
    np.savez(OUT / f"{c['id']}.npz", **res)
    print(f"  PyTorch {c['label']}: {len(downs)} outputs saved", flush=True)


def run_mlx(c):
    import numpy as np
    import mlx.core as mx
    from mlx_sd.controlnet import ControlNet
    ref = np.load(OUT / f"{c['id']}.npz")
    passed = []
    x = inputs(c["family"])
    for bits in (None, 8):
        w = dict(mx.load(c["file"]))
        cn = ControlNet(w, CFG[c["family"]], bits=bits)
        cn.prepare(mx.array(x["ctx"]).astype(mx.float16))
        added = (mx.array(x["text_embeds"]), mx.array(x["time_ids"])) if c["family"] == "sdxl" else None
        downs, mid = cn(mx.array(x["x"]), 500, added, cond=mx.array(x["cond"]).astype(mx.float16), scale=0.7, mode=c.get("mode"))
        outs = [np.array(d.astype(mx.float32)) for d in downs] + [np.array(mid.astype(mx.float32))]
        names = [f"d{i}" for i in range(len(downs))] + ["mid"]
        worst = 0.0
        for n, o in zip(names, outs):
            r = ref[n]
            if o.shape != r.shape:
                print(f"  ✗ {c['label']}: {n} has shape {o.shape}, PyTorch {r.shape}", flush=True)
                worst = 9
                continue
            worst = max(worst, float(np.linalg.norm(o - r) / (np.linalg.norm(r) + 1e-6)))
        ok = worst < (0.02 if bits is None else 0.08)
        passed.append(ok)
        print(f"  {'✓' if ok else '✗'} {c['label']} ({'8-bit' if bits else 'full'}): largest difference "
              f"{worst * 100:.2f}% ({'matches' if ok else 'DOES NOT MATCH'})", flush=True)
        del cn, w
        mx.clear_cache()
    return all(passed)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1]
    if which == "torch":
        if paths.HUB_CACHE_MISSING:
            print(f"(Your downloads folder {paths.HUB_CACHE_MISSING} isn't connected: plug its drive in to check Union ProMax.)")
        cs = cases()
        (OUT / "cases.json").write_text(json.dumps(cs))
        print(f"ControlNets to check: {', '.join(c['label'] for c in cs) or 'none found'}", flush=True)
        for c in cs:
            try:
                run_torch(c)
            except Exception as e:  # noqa: BLE001
                print(f"  (PyTorch couldn't run {c['label']}: {e})", flush=True)
    else:
        good, bad = set(), set()
        for c in json.loads((OUT / "cases.json").read_text()):
            if (OUT / f"{c['id']}.npz").exists():
                try:
                    (good if run_mlx(c) else bad).add(c["group"])
                except Exception as e:  # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    print(f"  ✗ {c['label']}: the fast engine failed ({e})", flush=True)
                    bad.add(c["group"])
        import controlnet as cnet
        f = Path.home() / ".protoartstudio" / cnet.FAST_OK
        try:  # (kinds checked on an earlier run stay on, unless this run found a problem with them)
            had = set(json.loads(f.read_text()).get("ok") or [])
        except (OSError, ValueError):
            had = set()
        ok = sorted((had | good) - bad)
        f.write_text(json.dumps({"ok": ok}))
        print(f"\nThe app will use the fast engine for: {', '.join(ok) or 'none of them (the standard engine stays)'}", flush=True)

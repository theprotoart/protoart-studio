"""Checks the fast engine's 🖼 image prompt (mlx_sd/ip_adapter.py) against diffusers' own on this Mac: the picture's
embeddings, the adapter's image tokens (SD 1.5 and SDXL, basic and Plus) and a whole SD 1.5 UNet step with it.
Run by “Check fast image prompt.command” (app closed).

  python check_fast_ipadapter.py torch   (the app's Python: diffusers / PyTorch; saves inputs and outputs)
  python check_fast_ipadapter.py mlx     (venv-mlx: the fast engine; compares)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paths  # noqa: E402

paths.apply_hub_cache()
OUT = Path.home() / ".protoartstudio" / "tmp" / "ipcheck"
IP_REPO = "h94/IP-Adapter"
SD15 = "stable-diffusion-v1-5/stable-diffusion-v1-5"
FILES = {("sd15", "style"): "models/ip-adapter_sd15.safetensors", ("sd15", "plus"): "models/ip-adapter-plus_sd15.safetensors",
         ("sdxl", "style"): "sdxl_models/ip-adapter_sdxl_vit-h.safetensors",
         ("sdxl", "plus"): "sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors"}


def cached(repo, name):
    from huggingface_hub import try_to_load_from_cache
    f = try_to_load_from_cache(repo, name)
    return f if isinstance(f, str) and Path(f).exists() else None


def picture():
    import numpy as np
    from PIL import Image
    rng = np.random.default_rng(0)
    a = (np.linspace(0, 255, 320)[None, :, None] * np.ones((300, 1, 3)) * 0.6 + rng.random((300, 320, 3)) * 100)
    return Image.fromarray(a.clip(0, 255).astype("uint8"))


def my_embeds(enc, plus, torch, dev, dt):
    """The same as engine._ip_embeds."""
    from transformers import CLIPImageProcessor
    px = CLIPImageProcessor()(images=picture(), return_tensors="pt").pixel_values.to(dev, dt)
    with torch.no_grad():
        if plus:
            return enc(px, output_hidden_states=True).hidden_states[-2], enc(torch.zeros_like(px), output_hidden_states=True).hidden_states[-2]
        c = enc(px).image_embeds
        return c, torch.zeros_like(c)


def run_torch():
    import numpy as np
    import torch
    import diffusers
    from diffusers import UNet2DConditionModel
    from safetensors.torch import load_file
    from transformers import CLIPVisionModelWithProjection
    torch.set_grad_enabled(False)  # (only working things out: nothing here is trained)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    dt = torch.float16 if dev in ("mps", "cuda") else torch.float32
    if not cached(IP_REPO, "models/image_encoder/model.safetensors"):
        print("The image prompt's picture reader isn't downloaded yet: use 🖼 Instant look once in the app, then run this again.")
        return []
    enc = CLIPVisionModelWithProjection.from_pretrained(IP_REPO, subfolder="models/image_encoder", torch_dtype=dt,
                                                        local_files_only=True).to(dev)
    done = []
    emb = {}
    for plus in (False, True):
        c, u = my_embeds(enc, plus, torch, dev, dt)
        emb[plus] = (c.float().cpu().numpy(), u.float().cpu().numpy())
    # whole SD 1.5 UNet steps with diffusers' own pipeline (its embeddings compared with ours too)
    sd = cached(SD15, "unet/config.json")
    if sd:
        pipe = diffusers.StableDiffusionPipeline.from_pretrained(SD15, torch_dtype=dt, variant="fp16", safety_checker=None,
                                                                 requires_safety_checker=False, local_files_only=True,
                                                                 image_encoder=enc).to(dev)
        rng = np.random.default_rng(1)
        x = rng.standard_normal((2, 64, 64, 4)).astype(np.float32)
        ctx = rng.standard_normal((2, 77, 768)).astype(np.float32)
        for kind in ("style", "plus"):
            name = FILES[("sd15", kind)]
            if not cached(IP_REPO, name):
                continue
            from transformers import CLIPImageProcessor  # (unload_ip_adapter takes the picture reader off the pipeline)
            pipe.register_modules(image_encoder=enc, feature_extractor=getattr(pipe, "feature_extractor", None) or CLIPImageProcessor())
            pipe.load_ip_adapter(IP_REPO, subfolder="models", weight_name=name.split("/")[-1], image_encoder_folder=None)
            pipe.set_ip_adapter_scale(0.7)
            e = pipe.prepare_ip_adapter_image_embeds(ip_adapter_image=picture(), ip_adapter_image_embeds=None, device=dev,
                                                     num_images_per_prompt=1, do_classifier_free_guidance=True)
            mine = np.concatenate([emb[kind == "plus"][1], emb[kind == "plus"][0]])
            theirs = e[0].detach().float().cpu().numpy().reshape(mine.shape)
            d = float(np.linalg.norm(mine - theirs) / (np.linalg.norm(theirs) + 1e-6))
            print(f"  {'✓' if d < 0.02 else '✗'} picture embeddings ({kind}): difference {d * 100:.2f}%", flush=True)
            with torch.no_grad():
                out = pipe.unet(torch.from_numpy(x).to(dev, dt).permute(0, 3, 1, 2), torch.tensor(500, device=dev),
                                encoder_hidden_states=torch.from_numpy(ctx).to(dev, dt),
                                added_cond_kwargs={"image_embeds": e}).sample
            np.savez(OUT / f"sd15_{kind}.npz", x=x, ctx=ctx, emb=theirs.reshape(mine.shape),
                     out=out.float().permute(0, 2, 3, 1).cpu().numpy())
            done.append({"id": f"sd15_{kind}", "kind": kind, "file": cached(IP_REPO, name),
                         "unet": str(Path(sd).parent), "family": "sd15"})
            pipe.unload_ip_adapter()
        # 👤 Keep the face (FaceID Plus v2): the identity and the face picture's features, a whole step
        import face_id as _fid
        ff = _fid.mlx_file()
        if ff:
            pipe.load_ip_adapter(_fid.REPO, subfolder=None, weight_name=_fid.WEIGHT, image_encoder_folder=None)
            pipe.set_ip_adapter_scale(0.8)
            ident = np.random.default_rng(2).standard_normal((1, 512)).astype(np.float32)
            ident /= np.linalg.norm(ident)
            c, u = emb[True]  # (the face picture's features: our test picture stands in for the face)
            layer = pipe.unet.encoder_hid_proj.image_projection_layers[0]
            layer.clip_embeds = torch.from_numpy(np.concatenate([u, c])[:, None]).to(dev, dt)
            layer.shortcut = True
            ids = torch.from_numpy(np.concatenate([np.zeros_like(ident), ident])[:, None]).to(dev, dt)
            with torch.no_grad():
                out = pipe.unet(torch.from_numpy(x).to(dev, dt).permute(0, 3, 1, 2), torch.tensor(500, device=dev),
                                encoder_hidden_states=torch.from_numpy(ctx).to(dev, dt),
                                added_cond_kwargs={"image_embeds": [ids]}).sample
            np.savez(OUT / "sd15_faceid.npz", x=x, ctx=ctx, emb=np.concatenate([np.zeros_like(ident), ident]),
                     clip=np.concatenate([u, c]), out=out.float().permute(0, 2, 3, 1).cpu().numpy())
            done.append({"id": "sd15_faceid", "kind": "faceid", "file": ff, "unet": str(Path(sd).parent),
                         "family": "sd15", "scale": 0.8})
            pipe.unload_ip_adapter()
        del pipe
    else:
        print("(SD 1.5 from Hugging Face isn't downloaded: the whole-step check is skipped, the token checks still run)")
    # the adapter's image tokens alone (SDXL: its UNet is too big to check whole next to PyTorch on an 8 GB Mac)
    for (fam, kind), name in FILES.items():
        f = cached(IP_REPO, name)
        if not f:
            continue
        sdict = load_file(f)
        proj_sd = {k[len("image_proj."):]: v for k, v in sdict.items() if k.startswith("image_proj.")}
        proj = UNet2DConditionModel._convert_ip_adapter_image_proj_to_diffusers(None, proj_sd, low_cpu_mem_usage=False)
        proj = proj.to(dev, dt).eval()
        c, u = emb[kind == "plus"]
        inp = np.concatenate([u, c])
        with torch.no_grad():
            tok = proj(torch.from_numpy(inp).to(dev, dt)).float().cpu().numpy()
        np.savez(OUT / f"tok_{fam}_{kind}.npz", emb=inp, tok=tok)
        done.append({"id": f"tok_{fam}_{kind}", "kind": kind, "file": f, "family": fam, "tokens_only": True})
        del proj, sdict
    print(f"  PyTorch: {len(done)} checks saved", flush=True)
    return done


def run_mlx(c):
    import numpy as np
    import mlx.core as mx
    from mlx_sd.ip_adapter import IPAdapter, attn2_names, layer_scales
    ref = np.load(OUT / f"{c['id']}.npz")
    ok = True
    for bits in (None, 8):
        ipa = IPAdapter(dict(mx.load(c["file"])), bits=bits)
        if c.get("tokens_only"):
            got = np.array(ipa.tokens(mx.array(ref["emb"])).astype(mx.float32))
            want = ref["tok"]
            what = f"{c['family'].upper()} {c['kind']} image tokens"
        else:
            from mlx_sd.unet import UNet
            folder = Path(c["unet"])
            cfg = json.loads((folder / "config.json").read_text())
            wf = next((folder / n for n in ("diffusion_pytorch_model.fp16.safetensors", "diffusion_pytorch_model.safetensors")
                       if (folder / n).exists()))
            unet = UNet(dict(mx.load(str(wf))), cfg)
            names = attn2_names(unet.w)
            clip = mx.array(ref["clip"]) if "clip" in ref.files else None
            if ipa.lora_raw:  # 👤 FaceID's own LoRA on the picture model's attention, as diffusers loads it
                from mlx_sd.ip_adapter import attn_names
                unet.set_loras(ipa.unet_loras(attn_names(unet.w)))
            unet.prepare(mx.array(ref["ctx"]))  # (after the LoRA: the prompt's keys and values go through it)
            unet.set_ip(ipa, ipa.tokens(mx.array(ref["emb"]), clip=clip), layer_scales(names, c.get("scale", 0.7), None, "sd15"))
            got = np.array(unet(mx.array(ref["x"]), 500).astype(mx.float32))
            want = ref["out"]
            what = f"SD 1.5 step with {c['kind']} image prompt"
            del unet
        d = float(np.linalg.norm(got - want) / (np.linalg.norm(want) + 1e-6)) if got.shape == want.shape else 9.0
        good = d < (0.02 if bits is None else 0.06)
        ok = ok and good
        print(f"  {'✓' if good else '✗'} {what} ({'8-bit' if bits else 'full'}): difference {d * 100:.2f}%"
              f" ({'matches' if good else 'DOES NOT MATCH'})", flush=True)
        del ipa
        mx.clear_cache()
    return ok


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "torch":
        (OUT / "cases.json").write_text(json.dumps(run_torch()))
    else:
        if not (OUT / "cases.json").exists():
            print("The standard engine's part didn't finish (see above), so there's nothing to compare yet.")
            sys.exit(1)
        cases = json.loads((OUT / "cases.json").read_text())
        results = []
        for c in cases:
            try:
                results.append(run_mlx(c))
            except Exception as e:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                print(f"  ✗ {c['id']}: the fast engine failed ({e})", flush=True)
                results.append(False)
        whole = any(not c.get("tokens_only") for c in cases)
        ok = bool(results) and all(results) and whole
        (Path.home() / ".protoartstudio" / "fast_ip_ok.json").write_text(json.dumps({"ok": ok}))
        print("\nThe app will use the fast engine for image prompts." if ok else
              "\nImage prompts stay on the standard engine" + ("" if whole else " (the whole-step check needs SD 1.5 "
              "from Hugging Face: Models → stable-diffusion-v1-5)") + ".", flush=True)

"""⚡ SDXL / Pony on the Apple GPU (MLX): the parts that don't need MLX itself (MLX only runs on a Mac): reading
single-file checkpoints, LoRA names, the samplers, and when the fast engine is used."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SDXL = {"block_out_channels": [320, 640, 1280], "layers_per_block": 2,
        "down_block_types": ["DownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D"],
        "up_block_types": ["CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "UpBlock2D"]}
SD15 = {"block_out_channels": [320, 640, 1280, 1280], "layers_per_block": 2,
        "down_block_types": ["CrossAttnDownBlock2D"] * 3 + ["DownBlock2D"],
        "up_block_types": ["UpBlock2D"] + ["CrossAttnUpBlock2D"] * 3}


def test_checkpoint_names_to_diffusers():
    from mlx_sd import convert as C
    want = {  # (original name, diffusers name), as diffusers' own converter gives them
        "input_blocks.1.0.in_layers.2": "down_blocks.0.resnets.0.conv1",
        "input_blocks.3.0.op": "down_blocks.0.downsamplers.0.conv",
        "input_blocks.4.0.skip_connection": "down_blocks.1.resnets.0.conv_shortcut",
        "input_blocks.8.1.transformer_blocks.9.attn2.to_k": "down_blocks.2.attentions.1.transformer_blocks.9.attn2.to_k",
        "middle_block.1.proj_in": "mid_block.attentions.0.proj_in",
        "middle_block.2.emb_layers.1": "mid_block.resnets.1.time_emb_proj",
        "output_blocks.2.2.conv": "up_blocks.0.upsamplers.0.conv",
        "output_blocks.5.2.conv": "up_blocks.1.upsamplers.0.conv",
        "output_blocks.8.0.out_layers.3": "up_blocks.2.resnets.2.conv2",
        "label_emb.0.2": "add_embedding.linear_2", "time_embed.0": "time_embedding.linear_1", "out.2": "conv_out",
    }
    t = C.unet_prefixes(SDXL)
    for ldm, diff in want.items():
        assert C._map(ldm, t, 0, 1) == diff, ldm
        assert C._map(diff, t, 1, 0) == ldm, diff
    assert C._map("output_blocks.2.1.conv", C.unet_prefixes(SD15), 0, 1) == "up_blocks.0.upsamplers.0.conv"
    sd = {"model.diffusion_model.out.2.weight": np.zeros((4, 320, 3, 3)), "first_stage_model.decoder.up.0.block.1.nin_shortcut.bias": np.zeros(3),
          "conditioner.embedders.0.transformer.text_model.final_layer_norm.weight": np.zeros(768),
          "conditioner.embedders.1.model.ln_final.bias": np.zeros(1280)}
    parts = C.split(sd)
    assert list(C.unet(parts["unet"], SDXL)) == ["conv_out.weight"]
    assert list(C.vae(parts["vae"], {"block_out_channels": [128, 256, 512, 512]})) == ["decoder.up_blocks.3.resnets.1.conv_shortcut.bias"]
    assert list(parts["te1"]) == ["text_model.final_layer_norm.weight"]


def test_open_clip_split_and_vae_attention():
    from mlx_sd import convert as C
    qkv = np.arange(12 * 4, dtype=np.float32).reshape(12, 4)
    proj = np.arange(4 * 3, dtype=np.float32).reshape(4, 3)
    out = C.open_clip({"transformer.resblocks.0.attn.in_proj_weight": qkv, "text_projection": proj,
                       "transformer.resblocks.0.mlp.c_fc.weight": np.zeros(1), "transformer.resblocks.0.ln_2.bias": np.zeros(1)})
    assert (out["text_model.encoder.layers.0.self_attn.k_proj.weight"] == qkv[4:8]).all()
    assert (out["text_projection.weight"] == proj.T).all()
    assert "text_model.encoder.layers.0.mlp.fc1.weight" in out and "text_model.encoder.layers.0.layer_norm2.bias" in out
    v = C.vae({"encoder.mid.attn_1.proj_out.weight": 0, "decoder.mid.block_2.conv1.bias": 0, "encoder.norm_out.weight": 0,
               "encoder.down.1.downsample.conv.weight": 0}, {"block_out_channels": [1, 2, 3, 4]})
    assert set(v) == {"encoder.mid_block.attentions.0.to_out.0.weight", "decoder.mid_block.resnets.1.conv1.bias",
                      "encoder.conv_norm_out.weight", "encoder.down_blocks.1.downsamplers.0.conv.weight"}


def test_kohya_loras_find_their_layers():
    from mlx_sd import lora as L
    mods = {"unet": ["down_blocks.2.attentions.1.transformer_blocks.9.attn2.to_k", "up_blocks.0.resnets.0.conv1"],
            "te2": ["text_model.encoder.layers.3.self_attn.q_proj"]}
    where = L.targets(mods, SDXL)
    d, u = np.zeros((4, 8)), np.zeros((8, 4))
    sd = {"lora_unet_input_blocks_8_1_transformer_blocks_9_attn2_to_k.lora_down.weight": d,       # original names
          "lora_unet_input_blocks_8_1_transformer_blocks_9_attn2_to_k.lora_up.weight": u,
          "lora_unet_input_blocks_8_1_transformer_blocks_9_attn2_to_k.alpha": np.array(2.0),
          "lora_unet_up_blocks_0_resnets_0_conv1.lora_down.weight": d,                             # diffusers names
          "lora_unet_up_blocks_0_resnets_0_conv1.lora_up.weight": u,
          "lora_te2_text_model_encoder_layers_3_self_attn_q_proj.lora_down.weight": d,
          "lora_te2_text_model_encoder_layers_3_self_attn_q_proj.lora_up.weight": u}
    got = L.read(sd, 0.5, where)
    assert got["unet"]["down_blocks.2.attentions.1.transformer_blocks.9.attn2.to_k"][0][2] == 0.5 * 2.0 / 4
    assert got["unet"]["up_blocks.0.resnets.0.conv1"][0][2] == 0.5  # no alpha: alpha = rank
    assert "text_model.encoder.layers.3.self_attn.q_proj" in got["te2"]
    extra = dict(sd, **{"lora_unet_nothere.lora_down.weight": d, "lora_unet_nothere.lora_up.weight": u})
    assert len(L.read(extra, 1.0, where)["unet"]) == 2  # a layer the model doesn't have is skipped, as diffusers does
    for bad in ({"lora_unet_x.hada_w1_a": d}, {"lora_unet_nothere.lora_down.weight": d, "lora_unet_nothere.lora_up.weight": u}):
        try:
            L.read(bad, 1.0, where)
            raise AssertionError("should be refused")
        except L.Unsupported:
            pass


def test_samplers_reach_the_picture():
    from mlx_sd import sampling as S
    x0 = np.full((1, 4, 4, 4), 0.3)
    for sid, (method, karras) in S.SUPPORTED.items():
        if method == "lcm":
            continue  # (its own schedule: test_fast_mode_lcm_sampler)
        sig, ts = S.schedule(20, karras)
        assert len(sig) == 21 and sig[-1] == 0.0 and len(ts) == 20 and sig[0] > 10 and ts[0] > 900
        assert all(a > b for a, b in zip(sig, sig[1:]))
        rng = np.random.default_rng(0)
        x = x0 + rng.standard_normal(x0.shape) * sig[0]
        out = S.sample(method, lambda xt, i: x0, x, sig, noise=lambda xt: rng.standard_normal(xt.shape))
        assert np.allclose(out, x0, atol=1e-6), sid  # a perfect denoiser ends at the picture
    assert S.schedule(25)[1][-1] == 1.0  # "leading" spacing with SD's step offset


def test_when_the_fast_engine_is_used(monkeypatch=None):
    import mlx_engine
    import sdxl_mlx
    old = mlx_engine.supported, mlx_engine.installed
    mlx_engine.supported = mlx_engine.installed = lambda: True
    try:
        assert sdxl_mlx.why_not({}, {"ControlNet": None}) is None
        assert sdxl_mlx.why_not({"sampler": "euler_a"}, {}) is None
        assert "sampler" in sdxl_mlx.why_not({"sampler": "unipc"}, {})
        assert sdxl_mlx.why_not({}, {"Hi-res fix": {"on": True}, "FreeU": False}) == "uses Hi-res fix"
    finally:
        mlx_engine.supported, mlx_engine.installed = old
    mlx_engine.installed = lambda: False
    try:
        assert "installed" in sdxl_mlx.why_not({}, {})
    finally:
        mlx_engine.installed = old[1]


def test_where_the_weights_come_from(tmp_path):
    import paths
    import sdxl_mlx
    old = paths.QUANT_DIR
    paths.QUANT_DIR = tmp_path
    try:
        base = tmp_path / "sdxl_base_1.0_int8"
        for p in ("unet", "text_encoder", "text_encoder_2", "vae", "tokenizer", "tokenizer_2"):
            (base / p).mkdir(parents=True)
        (base / "unet" / "diffusion_pytorch_model.safetensors").write_bytes(b"")
        (base / "unet" / "quantization_config.json").write_text('{"quant_method": "sdnq", "weights_dtype": "int8"}')
        spec = {"family": "sdxl", "quantize_unet": "int8", "local_name": "sdxl_base_1.0_int8"}
        m = sdxl_mlx.load_msg(spec, str, 8)
        assert m["unet_sdnq"].endswith("unet/diffusion_pytorch_model.safetensors") and m["bits"] == 8 and m["recipe"] == str(base)
        assert sdxl_mlx.load_msg(spec, str, 32)["bits"] is None
        # newer saves put the 8-bit settings inside unet/config.json (the Mac's copy): still read as 8-bit,
        # not handed over as ordinary weights ("Only real floating types can be quantized but w has type int8")
        (base / "unet" / "quantization_config.json").unlink()
        (base / "unet" / "config.json").write_text(json.dumps(
            {"_class_name": "UNet2DConditionModel", "quantization_config": {"quant_method": "sdnq", "weights_dtype": "int8"}}))
        m = sdxl_mlx.load_msg(spec, str, 8)
        assert m["unet_sdnq"].endswith("diffusion_pytorch_model.safetensors") and "unet" not in m["dirs"]
        (base / "unet" / "config.json").write_text('{"_class_name": "UNet2DConditionModel"}')
        assert "unet_sdnq" not in sdxl_mlx.load_msg(spec, str, 8)  # an ordinary folder: plain weights
        # SD 1.5: a Quantize copy (SDNQ 8-bit) read as it is, kept in half precision on 8 GB too
        sd = tmp_path / "Stable_Diffusion_1_5_8bit"
        for p in ("unet", "text_encoder", "vae", "tokenizer"):
            (sd / p).mkdir(parents=True)
        (sd / "unet" / "diffusion_pytorch_model.safetensors").write_bytes(b"")
        (sd / "unet" / "quantization_config.json").write_text('{"quant_method": "sdnq", "weights_dtype": "int8"}')
        m = sdxl_mlx.load_msg({"family": "sd15", "local_dir": str(sd)}, str, 8)
        assert m["family"] == "sd15" and m["bits"] is None and "text_encoder_2" not in m["dirs"] and m["unet_sdnq"]
        (sd / "unet" / "quantization_config.json").write_text('{"quant_method": "sdnq", "weights_dtype": "uint4"}')
        assert sdxl_mlx.load_msg({"family": "sd15", "local_dir": str(sd)}, str, 8) is None  # another compression: PyTorch
        hdr = json.dumps({"v_pred": {"dtype": "F32", "shape": [], "data_offsets": [0, 0]}}).encode()
        vp = tmp_path / "noob_vpred.safetensors"
        vp.write_bytes(len(hdr).to_bytes(8, "little") + hdr)
        assert sdxl_mlx.load_msg({"family": "sdxl", "file": str(vp)}, str, 8) is None   # v-prediction: PyTorch
        assert sdxl_mlx.load_msg({"family": "sdxl", "tdict": "x.tdict"}, str, 8) is None  # DiffusionBee files: PyTorch
        assert sdxl_mlx.load_msg({"family": "flux", "file": str(vp)}, str, 8) is None    # other model types
    finally:
        paths.QUANT_DIR = old


def test_engine_falls_back_and_frees_memory():
    src = (Path(__file__).resolve().parents[1] / "engine.py").read_text()
    assert "res = self._generate_sdxl_mlx(" in src and "if res is not None:\n                    return res" in src
    assert "self.sdxl_mlx.stop()  # only one copy of a big model in memory" in src
    assert "self._sdxl_mlx_failed.add(tried)" in src


def test_preload_readies_the_fast_engine_not_pytorch():
    src = (Path(__file__).resolve().parents[1] / "engine.py").read_text()
    pre = src[src.index("    def preload(self"):src.index("    def _sdxl_mlx_preload(")]
    assert pre.index('spec.get("family") in ("sd15", "sdxl") and (fast := self._sdxl_mlx_preload(') < pre.index("self.load(model_id, force=force")


def test_freeu_runs_on_the_fast_engine():
    src = (Path(__file__).resolve().parents[1] / "engine.py").read_text()
    gen = src[src.index('why = sdxl_mlx.why_not(args, capabilities.sd_used({'):src.index('if why is None:', src.index('why = sdxl_mlx.why_not(args, capabilities.sd_used({'))]
    gen += (Path(__file__).resolve().parents[1] / "capabilities.py").read_text()
    assert "FreeU" not in gen                                   # no longer a reason for PyTorch
    assert '**({"freeu": FREEU[spec["family"]]} if args.get("freeu") else {})' in src
    unet = (Path(__file__).resolve().parents[1] / "mlx_sd" / "unet.py").read_text()
    assert "if self.freeu and i < 2:" in unet and "np.fft.ifftshift(m)" in unet


def test_fast_mode_lcm_sampler():
    """⚡ Fast mode on the fast engine: diffusers' LCMScheduler timesteps, and a perfect noise guess ends at the picture."""
    import math
    from mlx_sd import sampling as S
    assert S.lcm_timesteps(6) == [999, 839, 679, 499, 339, 179] and S.lcm_timesteps(4) == [999, 759, 499, 259]
    ac = S.train_alphas()
    x0 = np.full((1, 4, 4, 4), 0.3)
    rng = np.random.default_rng(1)
    ts = S.lcm_timesteps(6)
    x = rng.standard_normal(x0.shape)

    def eps(xt, i):
        a = ac[ts[i]]
        return (xt - math.sqrt(a) * x0) / math.sqrt(1 - a)
    out = S.lcm_sample(eps, x, ts, lambda d: rng.standard_normal(d.shape), ac=ac)
    assert np.allclose(out, x0, atol=1e-4)
    src = (Path(__file__).resolve().parents[1] / "engine.py").read_text()
    assert '"Fast mode": args.get("fast")' not in src and 'sampler_id = "lcm" if fast else' in src


def test_controlnet_on_the_fast_engine_wiring():
    """🕹 ControlNet (SD 1.5 / SDXL files in diffusers' layout, Union ProMax) runs in the MLX worker; others: PyTorch."""
    root = Path(__file__).resolve().parents[1]
    eng = (root / "engine.py").read_text()
    cap = (Path(__file__).resolve().parents[1] / "capabilities.py").read_text()
    assert '"a ControlNet the fast engine can\'t read yet", lambda f: f.get("control") and not f.get("control_fast")' in cap
    assert '"control": control, "control_fast": cn_file' in eng
    assert 'req["control"] = ctl_req' in eng and 'req["drop_controlnet"] = True' in eng
    w = (root / "sdxl_mlx_worker.py").read_text()
    assert "on = not (i / total < c_start or (i + 1) / total > c_end)" in w  # diffusers' controlnet_keep
    assert "self.unet(xin, tsl[i], added, control=control)" in w
    cn = (root / "mlx_sd" / "controlnet.py").read_text()
    for s in ("stride=2 if i % 2 else 1", "self.task[mode]", "1.702 * y", "xt = x.transpose(1, 0, 2)"):
        assert s in cn, s
    u = (root / "mlx_sd" / "unet.py").read_text()
    assert "skips = [s + c.astype(s.dtype) for s, c in zip(skips, downs)]" in u


def test_controlnet_fast_file(tmp_path):
    import types
    import controlnet as cnet
    f = tmp_path / "w.safetensors"
    f.write_bytes(b"x")
    fake = types.ModuleType("huggingface_hub")
    fake.try_to_load_from_cache = lambda repo, name: str(f) if name in (cnet.UNION_FILES[1], "diffusion_pytorch_model.safetensors") else None
    old = sys.modules.get("huggingface_hub")
    sys.modules["huggingface_hub"] = fake
    try:
        assert cnet.mlx_file("union:depth", checked={"union"}) == str(f)
        assert cnet.mlx_file("canny", checked={"sd15"}) == str(f)
        assert cnet.mlx_file("canny", checked={"union"}) is None  # (not checked on this Mac yet: PyTorch)
        assert cnet.mlx_file("canny", checked=False) == str(f)
        assert cnet.mlx_file("nonsense", checked=False) is None
    finally:
        if old is None:
            sys.modules.pop("huggingface_hub", None)
        else:
            sys.modules["huggingface_hub"] = old


def test_unet_configs_have_no_paths():
    """mlx_sd/unet_configs.json ships in the app: no "_name_or_path" (it held the Mac's home folder)."""
    text = (Path(__file__).resolve().parents[1] / "mlx_sd" / "unet_configs.json").read_text()
    assert "/Users/" not in text and "_name_or_path" not in text
    cfg = json.loads(text)
    assert cfg["sdxl"]["cross_attention_dim"] == 2048 and cfg["sd15"]["cross_attention_dim"] == 768


def test_image_prompt_on_the_fast_engine_wiring():
    """🖼 Instant look (IP-Adapter) on MLX: embeddings in the app, tokens + attention in the worker, only once checked."""
    root = Path(__file__).resolve().parents[1]
    eng = (root / "engine.py").read_text()
    cap = (Path(__file__).resolve().parents[1] / "capabilities.py").read_text()
    assert '"an image prompt (not on this Mac yet, or not checked)", lambda f: f.get("ip") and not f.get("ip_fast")' in cap
    assert '"ip": ip, "ip_fast": ip_fast' in eng
    assert "if not fast_ip_checked():" in eng and 'req["ips"] = [x for x in (ip_req, face_req) if x]' in eng
    assert "hidden_states[-2]" in eng and "t.zeros_like(px)" in eng  # (Plus: the encoder's output for a blank picture)
    ipa = (root / "mlx_sd" / "ip_adapter.py").read_text()
    assert 'part = {"down_blocks": 0, "up_blocks": 1, "mid_block": 2}[p[0]]' in ipa  # diffusers' attn_processors order
    assert "kid = 2 * n + 1" in ipa
    u = (root / "mlx_sd" / "unet.py").read_text()
    assert "o = o + s * self._sdpa(q, ik, iv)" in u
    w = (root / "sdxl_mlx_worker.py").read_text()
    assert 'np.concatenate([u, c]) if use_cfg else c' in w  # (the same order as the prompt: negative first)
    assert (root.parent / "Check fast image prompt.command").exists()


def test_fast_ip_checked(tmp_path):
    import os
    import engine
    import paths
    old, env = paths.HOME, os.environ.pop("PROTOART_FAST_IP", None)
    paths.HOME = tmp_path
    try:
        assert engine.fast_ip_checked() is False
        (tmp_path / "fast_ip_ok.json").write_text('{"ok": true}')
        assert engine.fast_ip_checked() is True
    finally:
        paths.HOME = old
        if env is not None:
            os.environ["PROTOART_FAST_IP"] = env


def test_inpaint_on_the_fast_engine_wiring():
    """🖌 Inpaint / ↔ Expand with an ordinary SD 1.5 / SDXL model on MLX: diffusers' 4-channel inpaint blending."""
    root = Path(__file__).resolve().parents[1]
    w = (root / "sdxl_mlx_worker.py").read_text()
    assert ">= 0.5).astype(np.float32)[::8, ::8]" in w  # (binarised, nearest down to the latent size)
    assert "return (1 - mlat) * keep + mlat * xt" in w and "keep = x0" in w
    s = (root / "mlx_sd" / "sampling.py").read_text()
    assert s.count("r = callback(i, x, den)") == 2
    eng = (root / "engine.py").read_text()
    cap = (Path(__file__).resolve().parents[1] / "capabilities.py").read_text()
    assert '"an inpainting model", lambda f: f.get("mask") and f.get("inpaint_model")' in cap
    assert '"inpaint_model": spec.get("inpaint")' in eng
    assert 'req["mask"] = str(mask_path)' in eng
    assert "kind = (\"outpaint\" if outpaint else \"inpaint\") if mask is not None else" in eng


def test_external_drive_copy():
    """💾 A checkpoint on an external drive: the parts used are kept on this Mac after the first load."""
    import sdxl_mlx
    root = Path(__file__).resolve().parents[1]
    src = (root / "sdxl_mlx.py").read_text()
    assert 'if str(src).startswith("/Volumes/"):' in src and 'm["local_copy"]' in src
    w = (root / "sdxl_mlx_worker.py").read_text()
    assert "parts = convert.split(_load_from(m, skip))" in w
    assert "> 10 * 2**30" in w  # (only with room to spare)
    assert "hit.group(1) != version" in w  # (only earlier versions of the same file go)


def test_keep_the_face_on_the_fast_engine_wiring():
    """👤 Keep the face (FaceID Plus v2, SD 1.5) on MLX: the identity + the face picture's features, after the style."""
    root = Path(__file__).resolve().parents[1]
    eng = (root / "engine.py").read_text()
    cap = (Path(__file__).resolve().parents[1] / "capabilities.py").read_text()
    assert 'lambda f: f.get("instant_id") or (f.get("face_id") and not f.get("face_fast"))' in cap
    assert '"instant_id": iid, "face_id": fid, "face_fast": face_fast' in eng
    assert "np.savez(fe, cond=emb, uncond=np.zeros_like(emb), clip=clip[\"cond\"], clip_uncond=clip[\"uncond\"])" in eng
    ipa = (root / "mlx_sd" / "ip_adapter.py").read_text()
    assert "return ide + 1.0 * out" in ipa  # (Plus v2's shortcut)
    fid = (root / "face_id.py").read_text()
    assert "def mlx_file(convert=True):" in fid and "weights_only=True" in fid
    assert "sd15_faceid" in (root / "check_fast_ipadapter.py").read_text()


def test_faceid_lora():
    """👤 FaceID Plus v2's file carries a LoRA for every attention layer (diffusers loads it at weight 1): applied too."""
    root = Path(__file__).resolve().parents[1]
    ipa = (root / "mlx_sd" / "ip_adapter.py").read_text()
    assert 'self.lora_raw = {k: weights.pop(k) for k in list(weights) if "_lora." in k}' in ipa
    assert 'return (part, *nums, int(p[-1][-1]))' in ipa  # (attn1 before attn2 in each block)
    w = (root / "sdxl_mlx_worker.py").read_text()
    assert 'self.set_loras(a.get("loras"), extra=self._ip_loras())' in w
    i, j = w.index('self.set_loras(a.get("loras"), extra=self._ip_loras())'), w.index("self.unet.prepare(ctx)")
    assert i < j  # (the LoRA is in place before the prompt's keys and values are worked out)


def test_face_detailer_on_the_fast_engine_wiring():
    """👤 Face detailer on MLX: each face's crop redrawn as a masked redraw (the same crops, masks, strength and steps)."""
    root = Path(__file__).resolve().parents[1]
    eng = (root / "engine.py").read_text()
    assert "def _face_detail_mlx(" in eng and '"the face detailer": det' not in eng
    i = eng.index("def _face_detail_mlx(")
    body = eng[i:eng.index("def _face_detail(", i)]
    for s in ("detailer.face_crop(", "mask=str(mask_p)", "steps=int(math.ceil(dsteps / strength))",
              "seed=img_seed + k + 1", "detailer.paste_back(image, new, region, m)"):
        assert s in body, s
    assert '"the face detailer"' not in (root.parent / "app" / "renderer" / "app.js").read_text().split("fastEngineBlockers()")[1][:2000]

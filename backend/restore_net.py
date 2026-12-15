"""🧹 Photo repair (Tools): 🔇 Denoise, 🫨 Fix blur (NAFNet), 🌙 Brighten a dark photo (Retinexformer), and
🧱 Fix JPEG blocks plus a SwinIR choice for Denoise (SwinIR, Apache-2.0; its network is postprocess/swinir_arch.py,
its models are in postprocess/realesrgan.py MODELS: the authors' release, downloaded once).

NAFNet: "Simple Baselines for Image Restoration" (Chen, Chu, Zhang, Sun, ECCV 2022), megvii-research/NAFNet, MIT,
© 2022 megvii-model. The network below is its NAFNet_arch.py (NAFBlock, SimpleGate, simplified channel attention,
LayerNorm2d) written out for inference only; the authors' own checkpoints are downloaded on first use from the
NAFNet authors' Hugging Face Space (chuxiaojie/NAFNet, a pinned revision):
  * NAFNet-SIDD-width64 (464 MB): real phone-camera noise (SIDD)
  * NAFNet-REDS-width64 (272 MB): motion and focus blur with JPEG blocking (REDS); run on ~384 px tiles, which is
    what the authors' TLC test-time trick amounts to
Retinexformer: "One-stage Retinex-based Transformer for Low-light Image Enhancement" (Cai et al., ICCV 2023),
caiyuanhao1998/Retinexformer, MIT, © 2023 Yuanhao Cai. Its RetinexFormer_arch.py written out without einops; the
authors' LOL-v2-real checkpoint (6.5 MB, real dark/bright photo pairs) from CaiYuanhao/Retinexformer (pinned). The
authors give no separate licence for the checkpoint files (the code is MIT). It runs on a copy no bigger than
LOWLIGHT_SIDE, and the brightening it found is carried over to the full-size picture as a smooth gain, so the full
picture's detail is kept.
"""
from __future__ import annotations

import os

import numpy as np

NAF = {
    "denoise": {"repo": "chuxiaojie/NAFNet", "type": "space", "rev": "5964ed4955416df99210106b708e4a2df9e9eca0",
                "file": "NAFNet-SIDD-width64.pth", "mb": 464, "enc": [2, 2, 4, 8], "mid": 12, "dec": [2, 2, 2, 2], "tile": 512,
                "label": "NAFNet (SIDD)"},
    "deblur": {"repo": "chuxiaojie/NAFNet", "type": "space", "rev": "5964ed4955416df99210106b708e4a2df9e9eca0",
               "file": "NAFNet-REDS-width64.pth", "mb": 272, "enc": [1, 1, 1, 28], "mid": 1, "dec": [1, 1, 1, 1], "tile": 384,
               "label": "NAFNet (REDS)"},
}
RETINEX = {"repo": "CaiYuanhao/Retinexformer", "rev": "7983bc70dca2cf043000f1efe793d51172d2f83b", "file": "LOL_v2_real.pth",
           "mb": 7, "label": "Retinexformer (LOL-v2 real)"}
LOWLIGHT_SIDE = 1280
KINDS = ("denoise", "deblur", "lowlight", "jpeg")
LICENCE = "NAFNet and Retinexformer: MIT code (megvii-model; Yuanhao Cai); SwinIR: Apache-2.0 (Jingyun Liang); the authors' own checkpoints"


def swin_id(kind, args):
    """The SwinIR model for 🧱 JPEG fix (by how bad the blocks are: quality 10…40) or for Denoise with SwinIR picked
    (noise level 15 / 25 / 50); None when NAFNet / Retinexformer do it. (postprocess/realesrgan.py MODELS)"""
    if kind == "jpeg":
        q = int(args.get("jpeg") or 20)
        return f"swinir_jpeg{min((10, 20, 30, 40), key=lambda v: abs(v - q))}"
    if kind == "denoise" and args.get("engine") == "swinir":
        n = int(args.get("level") or 25)
        return f"swinir_dn{min((15, 25, 50), key=lambda v: abs(v - n))}"
    return None


def swin_load(mid, emit=None):
    """A SwinIR model (downloaded once from its authors' release), on the GPU if there is one."""
    if mid in _cache:
        return _cache[mid]
    _cache.clear()
    import torch
    from postprocess import realesrgan
    path = realesrgan.fetch(mid, emit)
    state = torch.load(path, weights_only=True, map_location="cpu")
    state = state.get("params_ema") or state.get("params") or state
    net = realesrgan.swinir_net(realesrgan.MODELS[mid]["cfg"])
    net.load_state_dict(state, strict=True)
    net.eval().to(_device())
    _cache[mid] = net
    return net


def _nets():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class LayerNorm2d(nn.Module):
        def __init__(self, c, eps=1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(c))
            self.bias = nn.Parameter(torch.zeros(c))
            self.eps = eps

        def forward(self, x):
            mu = x.mean(1, keepdim=True)
            var = (x - mu).pow(2).mean(1, keepdim=True)
            y = (x - mu) / (var + self.eps).sqrt()
            return self.weight.view(1, -1, 1, 1) * y + self.bias.view(1, -1, 1, 1)

    class NAFBlock(nn.Module):
        def __init__(self, c):
            super().__init__()
            dw = c * 2
            self.conv1 = nn.Conv2d(c, dw, 1)
            self.conv2 = nn.Conv2d(dw, dw, 3, padding=1, groups=dw)
            self.conv3 = nn.Conv2d(dw // 2, c, 1)
            self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dw // 2, dw // 2, 1))
            self.conv4 = nn.Conv2d(c, c * 2, 1)
            self.conv5 = nn.Conv2d(c, c, 1)
            self.norm1 = LayerNorm2d(c)
            self.norm2 = LayerNorm2d(c)
            self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)))
            self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)))

        def forward(self, inp):
            x = self.conv2(self.conv1(self.norm1(inp)))
            a, b = x.chunk(2, dim=1)
            x = a * b
            x = self.conv3(x * self.sca(x))
            y = inp + x * self.beta
            a, b = self.conv4(self.norm2(y)).chunk(2, dim=1)
            return y + self.conv5(a * b) * self.gamma

    class NAFNet(nn.Module):
        def __init__(self, width, enc, mid, dec):
            super().__init__()
            self.intro = nn.Conv2d(3, width, 3, padding=1)
            self.ending = nn.Conv2d(width, 3, 3, padding=1)
            self.encoders, self.decoders, self.ups, self.downs = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
            ch = width
            for n in enc:
                self.encoders.append(nn.Sequential(*[NAFBlock(ch) for _ in range(n)]))
                self.downs.append(nn.Conv2d(ch, ch * 2, 2, 2))
                ch *= 2
            self.middle_blks = nn.Sequential(*[NAFBlock(ch) for _ in range(mid)])
            for n in dec:
                self.ups.append(nn.Sequential(nn.Conv2d(ch, ch * 2, 1, bias=False), nn.PixelShuffle(2)))
                ch //= 2
                self.decoders.append(nn.Sequential(*[NAFBlock(ch) for _ in range(n)]))
            self.pad = 2 ** len(enc)

        def forward(self, inp):
            _, _, H, W = inp.shape
            ph, pw = (self.pad - H % self.pad) % self.pad, (self.pad - W % self.pad) % self.pad
            inp = F.pad(inp, (0, pw, 0, ph))
            x = self.intro(inp)
            skips = []
            for enc, down in zip(self.encoders, self.downs):
                x = enc(x)
                skips.append(x)
                x = down(x)
            x = self.middle_blks(x)
            for dec, up, s in zip(self.decoders, self.ups, skips[::-1]):
                x = dec(up(x) + s)
            return (self.ending(x) + inp)[:, :, :H, :W]

    # ---- Retinexformer (inference) ----
    class IlluminationEstimator(nn.Module):
        def __init__(self, n_mid, n_in=4, n_out=3):
            super().__init__()
            self.conv1 = nn.Conv2d(n_in, n_mid, 1)
            self.depth_conv = nn.Conv2d(n_mid, n_mid, 5, padding=2, groups=n_in)
            self.conv2 = nn.Conv2d(n_mid, n_out, 1)

        def forward(self, img):
            fea = self.depth_conv(self.conv1(torch.cat([img, img.mean(dim=1, keepdim=True)], dim=1)))
            return fea, self.conv2(fea)

    class IGMSA(nn.Module):
        def __init__(self, dim, dim_head, heads):
            super().__init__()
            self.num_heads, self.dim_head = heads, dim_head
            self.to_q = nn.Linear(dim, dim_head * heads, bias=False)
            self.to_k = nn.Linear(dim, dim_head * heads, bias=False)
            self.to_v = nn.Linear(dim, dim_head * heads, bias=False)
            self.rescale = nn.Parameter(torch.ones(heads, 1, 1))
            self.proj = nn.Linear(dim_head * heads, dim)
            self.pos_emb = nn.Sequential(nn.Conv2d(dim, dim, 3, 1, 1, bias=False, groups=dim), nn.GELU(),
                                         nn.Conv2d(dim, dim, 3, 1, 1, bias=False, groups=dim))

        def forward(self, x_in, illu):
            b, h, w, c = x_in.shape
            x = x_in.reshape(b, h * w, c)
            q_inp, k_inp, v_inp = self.to_q(x), self.to_k(x), self.to_v(x)
            split = lambda t: t.reshape(b, h * w, self.num_heads, self.dim_head).permute(0, 2, 1, 3)  # noqa: E731
            q, k, v, ia = split(q_inp), split(k_inp), split(v_inp), split(illu.reshape(b, h * w, c))
            v = v * ia
            q, k, v = q.transpose(-2, -1), k.transpose(-2, -1), v.transpose(-2, -1)
            q, k = F.normalize(q, dim=-1, p=2), F.normalize(k, dim=-1, p=2)
            attn = ((k @ q.transpose(-2, -1)) * self.rescale).softmax(dim=-1)
            x = (attn @ v).permute(0, 3, 1, 2).reshape(b, h * w, self.num_heads * self.dim_head)
            out_c = self.proj(x).view(b, h, w, c)
            out_p = self.pos_emb(v_inp.reshape(b, h, w, c).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            return out_c + out_p

    class PreNorm(nn.Module):
        def __init__(self, dim, fn):
            super().__init__()
            self.fn, self.norm = fn, nn.LayerNorm(dim)

        def forward(self, x):
            return self.fn(self.norm(x))

    class FeedForward(nn.Module):
        def __init__(self, dim, mult=4):
            super().__init__()
            self.net = nn.Sequential(nn.Conv2d(dim, dim * mult, 1, 1, bias=False), nn.GELU(),
                                     nn.Conv2d(dim * mult, dim * mult, 3, 1, 1, bias=False, groups=dim * mult), nn.GELU(),
                                     nn.Conv2d(dim * mult, dim, 1, 1, bias=False))

        def forward(self, x):
            return self.net(x.permute(0, 3, 1, 2).contiguous()).permute(0, 2, 3, 1)

    class IGAB(nn.Module):
        def __init__(self, dim, dim_head, heads, num_blocks):
            super().__init__()
            self.blocks = nn.ModuleList([nn.ModuleList([IGMSA(dim, dim_head, heads), PreNorm(dim, FeedForward(dim))])
                                         for _ in range(num_blocks)])

        def forward(self, x, illu):
            x, illu = x.permute(0, 2, 3, 1), illu.permute(0, 2, 3, 1)
            for attn, ff in self.blocks:
                x = attn(x, illu) + x
                x = ff(x) + x
            return x.permute(0, 3, 1, 2)

    class Denoiser(nn.Module):
        def __init__(self, dim, level=2, num_blocks=(1, 2, 2)):
            super().__init__()
            self.level = level
            self.embedding = nn.Conv2d(3, dim, 3, 1, 1, bias=False)
            self.encoder_layers = nn.ModuleList()
            d = dim
            for i in range(level):
                self.encoder_layers.append(nn.ModuleList([IGAB(d, dim, d // dim, num_blocks[i]),
                                                          nn.Conv2d(d, d * 2, 4, 2, 1, bias=False),
                                                          nn.Conv2d(d, d * 2, 4, 2, 1, bias=False)]))
                d *= 2
            self.bottleneck = IGAB(d, dim, d // dim, num_blocks[-1])
            self.decoder_layers = nn.ModuleList()
            for i in range(level):
                self.decoder_layers.append(nn.ModuleList([nn.ConvTranspose2d(d, d // 2, stride=2, kernel_size=2),
                                                          nn.Conv2d(d, d // 2, 1, 1, bias=False),
                                                          IGAB(d // 2, dim, (d // 2) // dim, num_blocks[level - 1 - i])]))
                d //= 2
            self.mapping = nn.Conv2d(dim, 3, 3, 1, 1, bias=False)

        def forward(self, x, illu):
            fea = self.embedding(x)
            encs, illus = [], []
            for igab, down, idown in self.encoder_layers:
                fea = igab(fea, illu)
                illus.append(illu)
                encs.append(fea)
                fea, illu = down(fea), idown(illu)
            fea = self.bottleneck(fea, illu)
            for i, (up, fuse, igab) in enumerate(self.decoder_layers):
                fea = fuse(torch.cat([up(fea), encs[self.level - 1 - i]], dim=1))
                fea = igab(fea, illus[self.level - 1 - i])
            return self.mapping(fea) + x

    class SingleStage(nn.Module):
        def __init__(self, n_feat, num_blocks):
            super().__init__()
            self.estimator = IlluminationEstimator(n_feat)
            self.denoiser = Denoiser(n_feat, 2, num_blocks)

        def forward(self, img):
            fea, illu_map = self.estimator(img)
            return self.denoiser(img * illu_map + img, fea)

    class RetinexFormer(nn.Module):
        def __init__(self, n_feat=40, stage=1, num_blocks=(1, 2, 2)):
            super().__init__()
            self.body = nn.Sequential(*[SingleStage(n_feat, num_blocks) for _ in range(stage)])

        def forward(self, x):
            return self.body(x)

    return NAFNet, RetinexFormer


_cache = {}


def _dev_of(net):
    """The device the network's weights are on (the GPU once load() moved it; the CPU for a network made in a test)."""
    try:
        return next(net.parameters()).device
    except (AttributeError, StopIteration):
        return _device()


def _device():
    import torch
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def _download(spec, download=True):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(spec["repo"], spec["file"], revision=spec["rev"], repo_type=spec.get("type", "model"),
                           local_files_only=not download)


def is_cached(kind):
    try:
        _download(RETINEX if kind == "lowlight" else NAF[kind], download=False)
        return True
    except Exception:  # noqa: BLE001
        return False


def download_mb(kind):
    return (RETINEX if kind == "lowlight" else NAF[kind])["mb"]


def _state(path):
    import torch
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict):
        for k in ("params_ema", "params", "state_dict"):
            if k in sd and isinstance(sd[k], dict):
                sd = sd[k]
                break
    return {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}


def load(kind, download=True):
    """The network for `kind`, loaded once (kept until another kind is asked for, to keep memory low)."""
    if kind in _cache:
        return _cache[kind]
    _cache.clear()
    NAFNet, RetinexFormer = _nets()
    if kind == "lowlight":
        net = RetinexFormer(40, 1, (1, 2, 2))
        spec = RETINEX
    else:
        spec = NAF[kind]
        net = NAFNet(64, spec["enc"], spec["mid"], spec["dec"])
    net.load_state_dict(_state(_download(spec, download)), strict=True)
    net.eval().to(_device())
    _cache[kind] = net
    return net


def _to_t(a):
    import torch
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))[None].float()


def _tiles(net, img, tile, overlap=32, progress=None):
    """img float32 H×W×3 0..1 -> the network's result, worked in overlapping tiles blended with a soft ramp."""
    import torch
    H, W = img.shape[:2]
    if max(H, W) <= tile:
        with torch.no_grad():
            return net(_to_t(img).to(_dev_of(net))).clamp(0, 1)[0].cpu().numpy().transpose(1, 2, 0)
    out = np.zeros_like(img)
    wsum = np.zeros((H, W, 1), np.float32)
    step = tile - overlap
    ys = list(range(0, max(1, H - tile), step)) + [max(0, H - tile)]
    xs = list(range(0, max(1, W - tile), step)) + [max(0, W - tile)]
    ramp = np.minimum(np.arange(tile) + 1, overlap) / overlap
    n, done = len(set(ys)) * len(set(xs)), 0
    for y in sorted(set(ys)):
        for x in sorted(set(xs)):
            crop = img[y:y + tile, x:x + tile]
            with torch.no_grad():
                r = net(_to_t(crop).to(_dev_of(net))).clamp(0, 1)[0].cpu().numpy().transpose(1, 2, 0)
            h, w = crop.shape[:2]
            wy = np.minimum(ramp[:h], ramp[:h][::-1])[:, None]
            wx = np.minimum(ramp[:w], ramp[:w][::-1])[None, :]
            wgt = (wy * wx)[..., None].astype(np.float32)
            out[y:y + h, x:x + w] += r * wgt
            wsum[y:y + h, x:x + w] += wgt
            done += 1
            if progress:
                progress(done, n)
    return out / np.maximum(wsum, 1e-6)


def _lowlight(net, img):
    """Retinexformer on a copy of at most LOWLIGHT_SIDE px; its brightening carried to the full picture as a gain."""
    import cv2
    import torch
    H, W = img.shape[:2]
    k = min(1.0, LOWLIGHT_SIDE / max(H, W))
    small = cv2.resize(img, (max(8, round(W * k)), max(8, round(H * k))), interpolation=cv2.INTER_AREA) if k < 1 else img
    h, w = small.shape[:2]
    ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
    pad = np.pad(small, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    with torch.no_grad():
        out = net(_to_t(pad).to(_dev_of(net))).clamp(0, 1)[0].cpu().numpy().transpose(1, 2, 0)[:h, :w]
    if k >= 1:
        return out
    # the brightening as a smooth per-pixel gain (luminance, plus a colour shift), applied at full size
    eps = 0.02
    lum_in = small @ np.float32([0.299, 0.587, 0.114])
    lum_out = out @ np.float32([0.299, 0.587, 0.114])
    gain = cv2.GaussianBlur((lum_out + eps) / (lum_in + eps), (0, 0), 1.5)
    tint = cv2.GaussianBlur(out - small * gain[..., None], (0, 0), 3)
    gain = cv2.resize(gain, (W, H), interpolation=cv2.INTER_CUBIC)
    tint = cv2.resize(tint, (W, H), interpolation=cv2.INTER_CUBIC)
    return np.clip(img * gain[..., None] + tint, 0, 1)


def run(kind, rgb, amount=1.0, net=None, progress=None, tile=None):
    """rgb: uint8 H×W×3 -> uint8 H×W×3. amount 0..1 mixes the result with the original. tile: the tile size (SwinIR
    models are run in smaller tiles)."""
    if kind not in KINDS:
        raise ValueError(f"Unknown repair: {kind}")
    if kind == "jpeg" and net is None:
        raise ValueError("The JPEG fix needs its SwinIR model (swin_load)")
    net = net or load(kind)
    img = rgb.astype(np.float32) / 255.0
    if kind == "lowlight":
        out = _lowlight(net, img)
    else:
        out = _tiles(net, img, tile or NAF.get(kind, NAF["denoise"])["tile"], progress=progress)
    a = float(np.clip(amount, 0, 1))
    res = img * (1 - a) + out * a
    return np.clip(res * 255 + 0.5, 0, 255).astype(np.uint8)


def free():
    _cache.clear()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:  # noqa: BLE001
        pass


os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

"""Extra upscalers for ⏩ Instant, each downloaded on first use from its author's own release (nothing ships with the app):
  Real-ESRGAN (xinntao/Real-ESRGAN, BSD-3-Clause, from its GitHub releases):
  * RealESRGAN_x4plus            photos and general pictures (RRDBNet, 23 blocks)
  * RealESRGAN_x2plus            the same at 2× (RRDBNet; the picture is folded into 12 channels first)
  * realesr-general-x4v3         general, small and fast (SRVGGNetCompact, 32 convs)
  * RealESRGAN_x4plus_anime_6B   anime and drawings (RRDBNet, 6 blocks: smaller, sharper lines)
  * realesr-animevideov3         anime, very fast (SRVGGNetCompact, 16 convs)
  Community ESRGAN models (the older "model.N" layout, the app's ESRGAN4x):
  * 4x-AnimeSharp by Kim2091      anime and text (CC BY-NC-SA 4.0: non-commercial; huggingface.co/Kim2091/AnimeSharp)
  * 4xNomos8kSC by Philip Hofmann photos, natural detail (CC BY 4.0; github.com/Phhofm/models)
  Newer networks (sr_arch.py, from spandrel), run in full precision:
  * 4x-UltraSharpV2 by Kim2091       DAT2 transformer: best quality, slow (CC BY-NC-SA 4.0: non-commercial)
  * 4x-UltraSharpV2 Lite by Kim2091  RealPLKSR: most of V2's quality, fast (CC BY-NC-SA 4.0: non-commercial)
  * 4xNomosWebPhoto RealPLKSR        photos from the web/phones: noise, lens blur, JPEG/WebP (CC BY 4.0)
  WinkyUpscaler 2 by Luca Castelli (zyromay/WinkyUpscaler-2, Apache-2.0; winkynet_arch.py), trained from scratch on
  public-domain photos (PD12M) and text:
  * Detailed (10 M parameters)  sharp, faithful 4×: faces, hair, text; best on AI-made and clean pictures
  * Fast (1.6 M parameters)     almost as good, a few times faster
Our own small re-implementation of the network shapes (the same layer names as the checkpoints, so they load
unchanged); the tiling is the app's ESRGAN one.
"""
import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .esrgan_model import UpscalerESRGAN

_REL = "https://github.com/xinntao/Real-ESRGAN/releases/download/"
_SWIN = "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/"
_WINKY = "https://raw.githubusercontent.com/zyromay/WinkyUpscaler-2/d8dd4b863b6366ce17278585957e9bdbd1a00558/weights/"
_SWIN_SHA = {
    "jpeg10": "0005b707e0e6f75b4d13c7447e2f184858ddbdcec95aa7eb8c07e8afa1d26bd9",
    "jpeg20": "1b47fa32f358630e3de3430c91296535a0011b16f0518dacd5b847f123023d45",
    "jpeg30": "3b906265f869a90793e91f4532f7b3aa4de8146195acd156464bbe9b473a482d",
    "jpeg40": "265c18d8809aaca0cd97a6283bee0ed1883ab88395e456381264cac2bb7b5867",
    "dn15": "917cd972f7ba80786871add249ad43e4477ce2db59b4ad63e2fa446f7221d013",
    "dn25": "39e264322ba762682de5acee4705aaeda7077b947204b9ce1899519ebd540724",
    "dn50": "096fcdda50704292ea3dd3ecc25ddaf5e3d17252fc76df955f9521e1339aea05",
}
MODELS = {
    "realesrgan_x2plus": {"label": "Real-ESRGAN x2plus", "kind": "rrdb", "blocks": 23, "scale": 2,
                          "file": "RealESRGAN_x2plus.pth", "url": _REL + "v0.2.1/RealESRGAN_x2plus.pth", "mb": 64,
                          "sha256": "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb"},
    "realesr_general_x4v3": {"label": "Real-ESRGAN general x4v3", "kind": "vgg", "convs": 32,
                             "file": "realesr-general-x4v3.pth", "url": _REL + "v0.2.5.0/realesr-general-x4v3.pth",
                             "mb": 5, "sha256": "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292"},
    "animesharp": {"label": "4x-AnimeSharp", "kind": "esrgan", "file": "4x-AnimeSharp.safetensors", "mb": 34,
                   "url": "https://huggingface.co/Kim2091/AnimeSharp/resolve/main/4x-AnimeSharp.safetensors",
                   "sha256": "7fc60054d291579acac4fb537efd91c80611cbd281ef8b90f434048cc1313b39",
                   "license": "CC BY-NC-SA 4.0 (non-commercial)"},
    "nomos8ksc": {"label": "4xNomos8kSC", "kind": "esrgan", "file": "4xNomos8kSC.pth", "mb": 64,
                  "url": "https://github.com/Phhofm/models/releases/download/4xNomos8kSC/4xNomos8kSC.pth",
                  "sha256": "d73b89267320411c7eb0ec7ab56ab17f1044f2408fed211588cee845bee48407",
                  "license": "CC BY 4.0"},
    "ultrasharpv2": {"label": "4x-UltraSharpV2", "kind": "dat", "file": "4x-UltraSharpV2.safetensors", "mb": 140,
                     "url": "https://huggingface.co/Kim2091/UltraSharpV2/resolve/main/4x-UltraSharpV2.safetensors",
                     "sha256": "2b5db674aa8f3864a696dccd1d07d7cc0500fbf220f35044cd30eee9a7f971a7", "fp32": True,
                     "tile": 128, "license": "CC BY-NC-SA 4.0 (non-commercial)"},
    "ultrasharpv2_lite": {"label": "4x-UltraSharpV2 Lite", "kind": "plksr", "file": "4x-UltraSharpV2_Lite.safetensors",
                          "url": "https://huggingface.co/Kim2091/UltraSharpV2/resolve/main/4x-UltraSharpV2_Lite.safetensors",
                          "sha256": "7a330ef6b7c632477d311ac03499c91c350e35c5986d4a6c295f0628cb871a09", "mb": 30,
                          "fp32": True, "license": "CC BY-NC-SA 4.0 (non-commercial)"},
    "nomos_webphoto": {"label": "4xNomosWebPhoto", "kind": "plksr", "file": "4xNomosWebPhoto_RealPLKSR.safetensors",
                       "url": "https://github.com/Phhofm/models/releases/download/4xNomosWebPhoto_RealPLKSR/"
                              "4xNomosWebPhoto_RealPLKSR.safetensors",
                       "sha256": "9be0228f98156a100d6636d99b373ed2785b999723f9adc4cca504329ab157f2", "mb": 30,
                       "fp32": True, "license": "CC BY 4.0"},
    "realesrgan_x4plus": {"label": "Real-ESRGAN x4plus", "kind": "rrdb", "blocks": 23, "file": "RealESRGAN_x4plus.pth",
                          "url": _REL + "v0.1.0/RealESRGAN_x4plus.pth", "mb": 64,
                          "sha256": "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"},
    "realesrgan_anime6b": {"label": "Real-ESRGAN x4plus Anime 6B", "kind": "rrdb", "blocks": 6,
                           "file": "RealESRGAN_x4plus_anime_6B.pth", "url": _REL + "v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
                           "mb": 18, "sha256": "f872d837d3c90ed2e05227bed711af5671a6fd1c9f7d7e91c911a61f155e99da"},
    # SwinIR (JingyunLiang/SwinIR, Apache-2.0; the authors' release v0.0; checksums of those release files, and
    # loaded with weights_only and a strict key check). Real-world 4× (BSRGAN-trained GAN), and the 🧹 Photo repair models.
    "swinir_real_m": {"label": "SwinIR real-world x4", "kind": "swinir", "cfg": "real_m", "mb": 67, "fp32": True,
                      "sha256": "b9afb61e65e04eb7f8aba5095d070bbe9af28df76acd0c9405aeb33b814bcfc6",
                      "file": "003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth", "url": _SWIN + "003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth"},
    "swinir_real_l": {"label": "SwinIR-L real-world x4", "kind": "swinir", "cfg": "real_l", "mb": 142, "fp32": True, "tile": 192,
                      "sha256": "99adfa91350a84c99e946c1eb3d8fce34bc28f57d807b09dc8fe40a316328c0a",
                      "file": "003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth",
                      "url": _SWIN + "003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth"},
    **{f"swinir_jpeg{q}": {"label": f"SwinIR JPEG fix (quality {q})", "kind": "swinir", "cfg": "jpeg", "mb": 103, "fp32": True, "sha256": _SWIN_SHA[f"jpeg{q}"],
                           "file": f"006_colorCAR_DFWB_s126w7_SwinIR-M_jpeg{q}.pth", "url": _SWIN + f"006_colorCAR_DFWB_s126w7_SwinIR-M_jpeg{q}.pth"}
       for q in (10, 20, 30, 40)},
    **{f"swinir_dn{n}": {"label": f"SwinIR denoise (level {n})", "kind": "swinir", "cfg": "dn", "mb": 123, "fp32": True, "sha256": _SWIN_SHA[f"dn{n}"],
                         "file": f"005_colorDN_DFWB_s128w8_SwinIR-M_noise{n}.pth", "url": _SWIN + f"005_colorDN_DFWB_s128w8_SwinIR-M_noise{n}.pth"}
       for n in (15, 25, 50)},
    # WinkyUpscaler 2 (zyromay/WinkyUpscaler-2, Apache-2.0, trained on public-domain photos; the files at a fixed commit)
    "winky2_detailed": {"label": "WinkyUpscaler 2 Detailed", "kind": "winky", "mb": 39, "fp32": True,
                        "cfg": dict(dim=192, blocks=20, detail=64, fine=(32, 16)), "file": "WinkyUpscaler2-Detailed_x4.safetensors",
                        "url": _WINKY + "WinkyUpscaler2-Detailed_x4.safetensors", "license": "Apache-2.0",
                        "sha256": "fca51d75519d6b6650bdc26cc549805d29e6c6a1a63ad9909a53a052c814b231"},
    "winky2_fast": {"label": "WinkyUpscaler 2 Fast", "kind": "winky", "mb": 7, "fp32": True,
                    "cfg": dict(dim=128, blocks=7, detail=32, pre=0, post=1, fine=(16, 8)), "file": "WinkyUpscaler2-Fast_x4.safetensors",
                    "url": _WINKY + "WinkyUpscaler2-Fast_x4.safetensors", "license": "Apache-2.0",
                    "sha256": "880dd0468dc697d01b96ba21b0956f4e19c5cf4b700640b698bdfc35bb89689f"},
    "realesr_animevideov3": {"label": "Real-ESRGAN AnimeVideo v3", "kind": "vgg", "convs": 16,
                             "file": "realesr-animevideov3.pth", "url": _REL + "v0.2.5.0/realesr-animevideov3.pth",
                             "mb": 3, "sha256": "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d"},
}


def swinir_net(cfg):
    """SwinIR built the way its authors' test script builds each model (main_test_swinir.py define_model)."""
    from .swinir_arch import SwinIR
    six = dict(depths=[6] * 6, embed_dim=180, num_heads=[6] * 6, mlp_ratio=2)
    if cfg == "real_m":
        return SwinIR(upscale=4, in_chans=3, img_size=64, window_size=8, img_range=1.0, upsampler="nearest+conv", resi_connection="1conv", **six)
    if cfg == "real_l":
        return SwinIR(upscale=4, in_chans=3, img_size=64, window_size=8, img_range=1.0, depths=[6] * 9, embed_dim=240,
                      num_heads=[8] * 9, mlp_ratio=2, upsampler="nearest+conv", resi_connection="3conv")
    if cfg == "jpeg":  # (window 7: JPEG works in 8×8 blocks; its pictures range 0..255 inside)
        return SwinIR(upscale=1, in_chans=3, img_size=126, window_size=7, img_range=255.0, upsampler="", resi_connection="1conv", **six)
    if cfg == "dn":
        return SwinIR(upscale=1, in_chans=3, img_size=128, window_size=8, img_range=1.0, upsampler="", resi_connection="1conv", **six)
    raise ValueError(cfg)


def _lrelu(x):
    return F.leaky_relu(x, 0.2, inplace=True)


class _RDB(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)

    def forward(self, x):
        x1 = _lrelu(self.conv1(x))
        x2 = _lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = _lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = _lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class _RRDB(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = _RDB(nf, gc), _RDB(nf, gc), _RDB(nf, gc)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    """Real-ESRGAN's RRDBNet (layer names as in basicsr). At scale 2 the picture is first folded into 12 channels at
    half size (pixel_unshuffle), so the same 4× body gives 2×."""

    def __init__(self, blocks=23, nf=64, gc=32, scale=4):
        super().__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(3 * (4 // scale) ** 2, nf, 3, 1, 1)
        self.body = nn.Sequential(*[_RRDB(nf, gc) for _ in range(blocks)])
        self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        if self.scale == 2:
            if h % 2 or w % 2:  # an even size to fold
                x = F.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
            x = F.pixel_unshuffle(x, 2)
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = _lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = _lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        out = self.conv_last(_lrelu(self.conv_hr(feat)))
        return out[..., :h * self.scale, :w * self.scale]


class SRVGGNetCompact(nn.Module):
    """Real-ESRGAN's compact 4× network (AnimeVideo v3, general x4v3)."""

    def __init__(self, convs=16, nf=64, scale=4):
        super().__init__()
        self.scale = scale
        layers = [nn.Conv2d(3, nf, 3, 1, 1), nn.PReLU(num_parameters=nf)]
        for _ in range(convs):
            layers += [nn.Conv2d(nf, nf, 3, 1, 1), nn.PReLU(num_parameters=nf)]
        layers.append(nn.Conv2d(nf, 3 * scale * scale, 3, 1, 1))
        self.body = nn.ModuleList(layers)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        out = F.pixel_shuffle(out, self.scale)
        return out + F.interpolate(x, scale_factor=self.scale, mode="nearest")


def _dir():
    import paths
    d = paths.HOME / "weights" / "realesrgan"
    d.mkdir(parents=True, exist_ok=True)
    return d


def downloaded(mid):
    m = MODELS.get(mid)
    return bool(m) and (_dir() / m["file"]).exists()


def fetch(mid, emit=None):
    """The model's file on this Mac (downloaded once from its author's release, curl first)."""
    m = MODELS[mid]
    dest = _dir() / m["file"]
    if dest.exists():
        return dest
    import net
    if net.strict:
        raise RuntimeError(f"{m['label']} needs a one-time download (~{m['mb']} MB), and Strict offline mode is on.")
    if not net.is_online():
        # the job's first, offline pass: say so, and the job is run again with the connection open (bee_backend)
        raise RuntimeError(f"offline: {m['label']} isn't on this Mac yet (a one-time ~{m['mb']} MB download)")
    if emit:
        emit({"type": "status", "msg": f"Downloading {m['label']} (~{m['mb']} MB, first time only)…"})
    tmp = dest.with_name(dest.name + ".download")  # checked before it becomes the model file
    ok = False
    if net.CURL and os.path.exists(net.CURL):  # resumes a part already downloaded (tmp + ".part"), with progress
        try:
            net.curl_download(m["url"], tmp, m["label"], m["mb"], emit)
            ok = tmp.exists()
        except ConnectionError as e:
            print(f"[realesrgan] curl: {e}", flush=True)
    if not ok:
        import urllib.error
        import urllib.request
        try:
            with urllib.request.urlopen(urllib.request.Request(m["url"], headers={"User-Agent": "ProtoartStudio"}), timeout=60) as r, \
                    open(tmp, "wb") as f:
                f.write(r.read())
        except (urllib.error.URLError, OSError) as e:
            tmp.unlink(missing_ok=True)
            print(f"[realesrgan] download failed: {e}", flush=True)
            others = [x["label"] for k, x in MODELS.items() if k != mid and (_dir() / x["file"]).exists()]
            raise RuntimeError(f"Couldn't download {m['label']} (~{m['mb']} MB, needed once): this Mac couldn't reach "
                               "huggingface.co. Check the internet connection (or the VPN), then press Enhance again"
                               + (f"; or pick an upscaler that's already here ({', '.join(others[:3])})." if others else ".")) from None
    if m.get("sha256") and hashlib.sha256(tmp.read_bytes()).hexdigest() != m["sha256"]:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"The {m['label']} download was damaged; try again.")
    tmp.replace(dest)
    return dest


class RealESRGAN(UpscalerESRGAN):
    """One of MODELS with the app's tiled upscaling, in RGB (as Real-ESRGAN and the trainers of these models use)."""

    def __init__(self, mid, device, dtype, emit=None):
        self.mid = mid
        if MODELS[mid].get("fp32"):  # DAT and RealPLKSR give wrong colours / NaNs in half precision
            dtype = torch.float32
        super().__init__(fetch(mid, emit), device, dtype)

    def _load(self, path):
        m = MODELS[self.mid]
        if str(path).endswith(".safetensors"):
            from safetensors.torch import load_file
            state = load_file(str(path))
        else:
            state = torch.load(path, weights_only=True, map_location="cpu")
        state = state.get("params_ema") or state.get("params") or state
        state = {k: v.float() if v.is_floating_point() else v for k, v in state.items()}
        if m["kind"] == "rrdb":
            net = RRDBNet(m["blocks"], scale=m.get("scale", 4))
        elif m["kind"] == "vgg":
            net = SRVGGNetCompact(m["convs"])
        elif m["kind"] == "swinir":
            net = swinir_net(m["cfg"])
        elif m["kind"] == "winky":  # the files hold the fused network (WinkyNet(...).fuse(), as its upscale.py loads it)
            from .winkynet_arch import WinkyNet
            net = WinkyNet(**m["cfg"]).fuse()
        elif m["kind"] in ("dat", "plksr"):
            from . import sr_arch
            if sr_arch.is_dat(state):
                net, _ = sr_arch.dat_from_state(state)
            elif sr_arch.is_realplksr(state):
                net, _ = sr_arch.realplksr_from_state(state)
            else:
                raise RuntimeError(f"{m['label']}: this file isn't a DAT or RealPLKSR model.")
        elif "conv_first.weight" in state:  # a community model saved in basicsr's layout
            blocks = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("body."))
            net = RRDBNet(blocks)
        else:
            from .esrgan_model import ESRGAN4x, checkpoint_shape
            net = ESRGAN4x(*checkpoint_shape(state))
        net.load_state_dict(state, strict=True)
        return net.eval()

    def _run(self, arr):
        x = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).float().div_(255)
        x = x.unsqueeze(0).to(device=self.device, dtype=self.dtype)
        with torch.no_grad():
            y = self.model(x)
        y = y.squeeze(0).float().clamp_(0, 1).mul_(255).round_().byte().cpu().numpy()
        return y.transpose(1, 2, 0)


def upscale(mid, img, factor, device, dtype, emit=None, tile=256, overlap=16):
    """img (PIL) upscaled factor× (the model works at its own scale, 2× or 4×; other factors are resized from that)."""
    m = MODELS[mid]
    path = fetch(mid, emit)
    if emit:
        emit({"type": "status", "msg": f"Upscaling with {m['label']}…" + (" (a slower, high-quality one)" if m["kind"] == "dat" else "")})
    alpha = img.getchannel("A") if img.mode in ("RGBA", "LA") else None
    tile = min(tile, m.get("tile", tile))
    out = None
    try:  # ⚡ Fast vision (fastforks): the same network and file, faster on the graphics chip (exactly the same pixels)
        import fastvision
        if mid in fastvision.UPSCALERS and fastvision.usable(fastvision.UPSCALERS[mid]):
            out = fastvision.upscale(mid, img, path)
    except Exception as e:  # noqa: BLE001
        print("[upscale] fast vision skipped:", e, flush=True)
    if out is None:
        up = RealESRGAN(mid, device, dtype, emit)
        try:
            out = up.upscale_with_tiling(img.convert("RGB"), tile=tile, overlap=overlap)
        except RuntimeError as e:  # an operation the Mac's GPU can't do (or out of GPU memory): the CPU is slower but works
            if getattr(device, "type", str(device)) == "cpu":
                raise
            print(f"[upscale] {m['label']} on {device} failed ({str(e)[:200]}); trying on the CPU", flush=True)
            if emit:
                emit({"type": "status", "msg": f"Upscaling with {m['label']} on the CPU (slower)…"})
            up.to(torch.device("cpu"), torch.float32)
            out = up.upscale_with_tiling(img.convert("RGB"), tile=tile, overlap=overlap)
    w, h = round(img.width * factor), round(img.height * factor)
    if out.size != (w, h):
        out = out.resize((w, h), Image.LANCZOS)
    if alpha is not None:
        out.putalpha(alpha.resize((w, h), Image.LANCZOS))
    return out

"""Face restoration with CodeFormer (default), RestoreFormer or GPEN-BFR (512 / 1024).

Pipeline: detect faces (RetinaFace, via facexlib) -> align each face to 512x512 ->
restore it with the chosen model -> blend with the original by `strength` -> paste back
using a face-parsing mask so edges are seamless.

Detection and parsing run on the CPU (small models, and more reliable than MPS);
the restoration model itself runs on the Apple GPU when available.

CodeFormer and RestoreFormer are official release downloads, checked against pinned SHA-256 hashes before
they are loaded (with torch's weights_only loader, so they can't run code). GPEN-BFR (Yang et al., CVPR 2021) comes as
FaceFusion's ONNX files from Hugging Face (ONNX can't run code either); it works at 512 or 1024 px, so the faces are
cut out at that size, and it's fed as FaceFusion's face_enhancer feeds it: RGB in -1..1, out -1..1. Its weights are for
non-commercial use (FaceFusion lists it so).
"""
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

MODELS = {
    # TencentARC/GFPGAN v1.3.4 release (Apache-2.0 code; RestoreFormer by Wang et al., CVPR 2022)
    "restoreformer": {
        "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/RestoreFormer.pth",
        "file": "RestoreFormer.pth",
        "sha256": "07404d446d62ca3d5ed38b1de09a947a1e77d46dbccec961a74d713a8f24ace0",
        "label": "RestoreFormer",
        "mb": 278,
    },
    # sczhou/CodeFormer v0.1.0 release (S-Lab License 1.0: non-commercial use only)
    "codeformer": {
        "url": "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
        "file": "codeformer.pth",
        "sha256": "1009e537e0c2a07d4cabce6355f53cb66767cd4b4297ec7a4a64ca4b8a5684b7",
        "label": "CodeFormer",
        "mb": 360,
    },
    # GPEN-BFR (yangxy/GPEN), FaceFusion's ONNX exports: non-commercial
    "gpen512": {"repo": "facefusion/models-3.0.0", "file": "gpen_bfr_512.onnx", "onnx": True, "size": 512,
                "label": "GPEN-BFR 512", "mb": 284},
    "gpen1024": {"repo": "facefusion/models-3.0.0", "file": "gpen_bfr_1024.onnx", "onnx": True, "size": 1024,
                 "label": "GPEN-BFR 1024", "mb": 290},
}

# Kept for anything that imported the old name.
RESTOREFORMER_URL = MODELS["restoreformer"]["url"]


def model_key(name) -> str:
    key = str(name or "").lower()
    return key if key in MODELS else "codeformer"  # CodeFormer is the default


def face_size(name) -> int:
    """The size each face is cut out at for this model (512, or 1024 for GPEN-BFR 1024)."""
    return int(MODELS[model_key(name)].get("size", 512))


def model_label(name) -> str:
    return MODELS[model_key(name)]["label"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url, dest: Path, emit=None, sha256=None, label=None, mb=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if sha256 is None or _sha256(dest) == sha256:
            return dest
        dest.unlink()  # damaged or tampered: fetch a fresh copy
    if emit:
        size = f" (~{mb} MB)" if mb else ""
        emit({"type": "status", "msg": f"Downloading {label or dest.name}{size}, first time only…"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    if sha256 is not None and _sha256(tmp) != sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"The downloaded {label or dest.name} failed its security check (SHA-256 mismatch) "
                           "and was deleted. Check your connection and try again.")
    tmp.rename(dest)
    return dest




def blend_in(original, restored, grain=0.0, grain_size=1.5, soft=0.0, seed=0):
    """🎞 Match the picture: soften and add film grain to the restored faces only, so a clean, sharp face sits in a
    soft or grainy picture. Where the face changed is found from the difference to the original (grown and
    feathered). grain 0-1 (amount), grain_size 1-4 px (clump size), soft 0-1. -> PIL image"""
    import numpy as np
    from PIL import Image, ImageFilter
    grain, soft = max(0.0, min(1.0, float(grain or 0))), max(0.0, min(1.0, float(soft or 0)))
    if grain <= 0 and soft <= 0:
        return restored
    a = np.asarray(original.convert("RGB"), np.float32)
    b = np.asarray(restored.convert("RGB"), np.float32)
    if a.shape != b.shape:
        return restored
    h, w = b.shape[:2]
    scale = max(1.0, min(h, w) / 700.0)
    changed = (np.abs(a - b).max(axis=2) > 3).astype(np.uint8) * 255
    m = Image.fromarray(changed, "L").filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(6 * scale))
    mask = np.asarray(m, np.float32)[..., None] / 255.0
    out = b
    if soft > 0:
        out = np.asarray(Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(soft * 2.5 * scale)), np.float32)
    if grain > 0:
        rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
        size = max(1.0, min(4.0, float(grain_size or 1.5))) * scale
        gh, gw = max(1, int(h / size)), max(1, int(w / size))
        lum = rng.normal(0, 1, (gh, gw)).astype(np.float32)
        col = rng.normal(0, 1, (gh, gw, 3)).astype(np.float32)
        lum = np.asarray(Image.fromarray(lum, "F").resize((w, h), Image.BICUBIC), np.float32)[..., None]
        col = np.stack([np.asarray(Image.fromarray(col[..., c], "F").resize((w, h), Image.BICUBIC), np.float32) for c in range(3)], -1)
        tone = out.mean(axis=2, keepdims=True) / 255.0
        amp = grain * 22.0 * (0.55 + 0.9 * tone * (1 - tone) * 4 / 1.0) / 1.45  # (most visible in the mid-tones, like film)
        out = out + (lum * 0.85 + col * 0.15) * amp
    res = b * (1 - mask) + out * mask
    return Image.fromarray(np.clip(res, 0, 255).astype(np.uint8))

def pick_indices(det_faces, pick, w, h):
    """🙂 Choose faces: which found faces (pixel boxes from the detector) are the picked ones: a face whose centre is
    inside a picked box (0..1 of the picture, grown a little, since two finders don't draw identical boxes)."""
    keep = []
    for i, b in enumerate(det_faces):
        cx, cy = (b[0] + b[2]) / 2 / w, (b[1] + b[3]) / 2 / h
        for x0, y0, x1, y1 in pick:
            gx, gy = (x1 - x0) * 0.25, (y1 - y0) * 0.25
            if x0 - gx <= cx <= x1 + gx and y0 - gy <= cy <= y1 + gy:
                keep.append(i)
                break
    return keep

class FaceRestorer:
    def __init__(self, weights_dir: Path, device: str, emit=None):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.weights_dir = Path(weights_dir)
        self.emit = emit
        self.models = {}   # one restoration model kept loaded at a time
        self.helpers = {}  # face size -> facexlib's helper (512; 1024 for GPEN-BFR 1024)

    @property
    def helper(self):  # (older code read .helper)
        return self.helpers.get(512)

    def _get_helper(self, size=512):
        if size not in self.helpers:
            from facexlib.utils.face_restoration_helper import FaceRestoreHelper
            if self.emit and not self.helpers:
                self.emit({"type": "status", "msg": "Preparing face detector (first time downloads ~150 MB)…"})
            self.helpers[size] = FaceRestoreHelper(
                upscale_factor=1, face_size=size, crop_ratio=(1, 1), det_model="retinaface_resnet50",
                save_ext="png", use_parse=True, device=self.torch.device("cpu"),
                model_rootpath=str(self.weights_dir / "facexlib"),
            )
        return self.helpers[size]

    def _get_model(self, key: str):
        if key in self.models:
            return self.models[key]
        torch = self.torch
        info = MODELS[key]
        if info.get("onnx"):  # GPEN-BFR: an ONNX file from Hugging Face, run on the processor
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download, try_to_load_from_cache
            if self.emit and not isinstance(try_to_load_from_cache(info["repo"], info["file"]), str):
                self.emit({"type": "status", "msg": f"Downloading {info['label']} (~{info['mb']} MB), first time only…"})
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            net = ort.InferenceSession(hf_hub_download(info["repo"], info["file"]), sess_options=opts,
                                       providers=["CPUExecutionProvider"])
            self.models.clear()
            self.models[key] = net
            return net
        ckpt = _download(info["url"], self.weights_dir / info["file"], self.emit,
                         sha256=info["sha256"], label=info["label"], mb=info["mb"])
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        state = state.get("params_ema", state.get("params", state))
        if key == "codeformer":
            from .codeformer_arch import CodeFormer
            net = CodeFormer(dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
                             connect_list=["32", "64", "128", "256"])
        else:
            from .restoreformer_arch import RestoreFormer
            net = RestoreFormer()
        net.load_state_dict(state, strict=True)
        del state
        net.eval().to(self.device)
        self.models.clear()  # keep memory low on 8 GB Macs
        self.models[key] = net
        return net

    def restore(self, pil_image, strength=0.8, model="restoreformer", fidelity=0.5, pick=None):
        """Return (new PIL image, number of faces restored).

        model: "codeformer", "restoreformer", "gpen512" or "gpen1024". fidelity (CodeFormer only, 0-1): higher keeps
        more of the person's own features, lower gives a cleaner face. pick: only the faces inside these boxes
        ([x0, y0, x1, y1] as 0..1 of the picture, from 🙂 Choose faces); None = every face.
        """
        import time
        import cv2
        from PIL import Image

        started = time.time()
        torch = self.torch
        key = model_key(model)
        strength = float(max(0.0, min(1.0, strength)))
        fidelity = float(max(0.0, min(1.0, fidelity)))
        bgr = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)

        h = self._get_helper(face_size(key))
        h.clean_all()
        h.read_image(bgr)
        # finding the faces is the slow part on big pictures (RetinaFace on the processor): look on a copy whose short
        # side is 800 px, then restore at full quality (each face is still cut from the full picture at 512 px)
        short = min(bgr.shape[:2])
        h.get_face_landmarks_5(only_center_face=False, eye_dist_threshold=5, resize=800 if short > 1000 else None)
        if pick:
            keep = pick_indices(h.det_faces, pick, bgr.shape[1], bgr.shape[0])
            h.det_faces = [h.det_faces[i] for i in keep]
            h.all_landmarks_5 = [h.all_landmarks_5[i] for i in keep]
        h.align_warp_face()
        if not h.cropped_faces:
            return pil_image, 0

        net = self._get_model(key)
        onnx = bool(MODELS[key].get("onnx"))
        for face in h.cropped_faces:
            if onnx:
                out = self._run_onnx(net, face)
                blended = (strength * out.astype(np.float32) + (1 - strength) * face.astype(np.float32))
                h.add_restored_face(np.clip(blended, 0, 255).astype(np.uint8))
                continue
            x = torch.from_numpy(face[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255.0  # BGR->RGB, CHW
            x = (x - 0.5) / 0.5
            with torch.no_grad():
                if key == "codeformer":
                    out = net(x.unsqueeze(0).to(self.device), w=fidelity, adain=True)[0]
                else:
                    out = net(x.unsqueeze(0).to(self.device))[0]
            out = out.squeeze(0).float().clamp(-1, 1).cpu()
            out = ((out + 1) / 2 * 255.0).round().byte().permute(1, 2, 0).numpy()[:, :, ::-1]  # RGB->BGR
            blended = (strength * out.astype(np.float32) + (1 - strength) * face.astype(np.float32))
            h.add_restored_face(np.clip(blended, 0, 255).astype(np.uint8))

        h.get_inverse_affine(None)
        result = h.paste_faces_to_input_image()
        if self.device.type == "mps":
            torch.mps.empty_cache()
        print(f"[timing] face restore ({key}): {len(h.cropped_faces)} face(s) in {time.time() - started:.1f}s", flush=True)
        return Image.fromarray(cv2.cvtColor(result.astype(np.uint8), cv2.COLOR_BGR2RGB)), len(h.cropped_faces)

    @staticmethod
    def _run_onnx(net, face_bgr):
        """GPEN-BFR on one aligned face (BGR uint8) -> the restored face (BGR uint8), fed as FaceFusion's face_enhancer
        feeds it: RGB, -1..1, NCHW; a "weight" input (some exports have one) gets 1."""
        x = (face_bgr[:, :, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5
        feed = {}
        for i in net.get_inputs():
            if i.name == "weight":
                feed[i.name] = np.array([1.0], dtype=np.float64 if "double" in i.type else np.float32)
            else:
                feed[i.name] = x.transpose(2, 0, 1)[None].astype(np.float32)
        out = np.asarray(net.run(None, feed)[0][0], np.float32)
        out = (np.clip(out, -1, 1) + 1) / 2
        return (out.transpose(1, 2, 0) * 255.0).round().astype(np.uint8)[:, :, ::-1]

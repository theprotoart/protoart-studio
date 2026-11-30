"""👤 Keep the face: IP-Adapter FaceID Plus v2 for SD 1.5 (Style transfer → Made with → 👤 Keep the face, on Macs under
16 GB; 16 GB+ Macs use InstantID with SDXL).

How it works:
  1. RetinaFace (the face finder Face swap and Restore faces use) finds the biggest face and its 5 points.
  2. ArcFace w600k_r50 (the same file Face swap downloads; InsightFace's buffalo_l recognizer, which FaceID was
     trained with) turns it into a 512-number identity, normalised.
  3. The face, lined up to the ArcFace template at 224 px, goes to the CLIP image encoder too (Plus v2 uses both:
     the identity for who it is, the CLIP picture for the face's shape).
  4. diffusers' IP-Adapter FaceID Plus v2 (h94/IP-Adapter-FaceID, ip-adapter-faceid-plusv2_sd15.bin, ~156 MB) draws the
     picture with that identity; the Style picture can go in at the same time through IP-Adapter Plus.

Licence: the FaceID weights and InsightFace's ArcFace are for non-commercial research use only.
"""
import numpy as np

REPO = "h94/IP-Adapter-FaceID"
WEIGHT = "ip-adapter-faceid-plusv2_sd15.bin"
MB = 156
LICENCE = "IP-Adapter FaceID (h94) with InsightFace's ArcFace: non-commercial research use only"


def is_cached():
    from huggingface_hub import try_to_load_from_cache
    import faceswap
    return isinstance(try_to_load_from_cache(REPO, WEIGHT), str) and \
        isinstance(try_to_load_from_cache(faceswap.REPO, faceswap.ARCFACE), str)


def identity(face_net, image, emit=None):
    """-> (512-number normalised identity, the face lined up at 224 px as a PIL picture, the face's box)."""
    import cv2
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    from PIL import Image
    import faceswap
    faces = faceswap.find_faces(face_net, image)
    if not faces:
        raise ValueError("No face found in your picture: 👤 Keep the face needs a clear face (or pick ✨ Edit model).")
    face = faces[0]  # the biggest
    if emit and not isinstance(_cached(faceswap.REPO, faceswap.ARCFACE), str):
        emit({"type": "status", "msg": f"Downloading the face reader (first time only, ~{faceswap.ARCFACE_MB} MB)…"})
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    arc = ort.InferenceSession(hf_hub_download(faceswap.REPO, faceswap.ARCFACE), sess_options=opts,
                               providers=["CPUExecutionProvider"])
    bgr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    crop112, _ = faceswap.align(bgr, face["landmarks"], 112)
    blob = cv2.dnn.blobFromImage(crop112, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
    emb = arc.run(None, {arc.get_inputs()[0].name: blob})[0].reshape(-1).astype(np.float32)
    emb = emb / (np.linalg.norm(emb) + 1e-8)
    crop224, _ = faceswap.align(bgr, face["landmarks"], 224)  # insightface's norm_crop(image_size=224)
    return emb, Image.fromarray(cv2.cvtColor(crop224, cv2.COLOR_BGR2RGB)), face["box"]


def _cached(repo, name):
    from huggingface_hub import try_to_load_from_cache
    return try_to_load_from_cache(repo, name)


def id_embeds(torch, emb, cfg_on, device, dtype):
    """The identity as the pipeline wants it: (2, 1, 512) with an all-zero "no face" first when CFG is on."""
    ref = torch.from_numpy(np.asarray(emb, np.float32)).reshape(1, 1, -1)
    if cfg_on:
        ref = torch.cat([torch.zeros_like(ref), ref])
    return ref.to(device=device, dtype=dtype)


def mlx_file(convert=True):
    """⚡ FaceID Plus v2 for the fast engine: h94's .bin (a PyTorch file) kept once as .safetensors beside the app's
    other converted files, the same weights under the same names. -> its path, or None (not downloaded, or no PyTorch)."""
    import paths
    out = paths.QUANT_DIR / "ip-adapter-faceid-plusv2_sd15.safetensors"
    if out.exists():
        return str(out)
    src = _cached(REPO, WEIGHT)
    if not isinstance(src, str) or not convert:
        return None
    import torch
    from safetensors.torch import save_file
    sd = torch.load(src, map_location="cpu", weights_only=True)
    flat = {f"{part}.{k}": v.contiguous() for part in ("image_proj", "ip_adapter") for k, v in sd[part].items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    save_file(flat, str(tmp))
    tmp.rename(out)
    return str(out)

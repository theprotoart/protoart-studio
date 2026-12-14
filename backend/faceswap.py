"""Face swap (Image to image → 🔁 Face swap): put the face from one picture onto a person in another.

How it works (the same method as FaceFusion / roop, written for this app):
  1. RetinaFace (facexlib, already used by Restore faces) finds the faces and their 5 landmarks.
  2. ArcFace w600k_r50 turns the source face into an identity vector.
  3. The swapper redraws each chosen target face with that identity: ★ HyperSwap 1c (FaceFusion, 2025; the
     default), AlphaFace (2026) or GhostFace v1 / v2 / v3 (ai-forever, 2022) at 256 px, or InsightFace's inswapper_128
     at 128 px. "Pixel boost" doubles that, as 2 × 2 tiles.
  4. The new face is warped back and blended in with a soft mask; Restore faces (CodeFormer) can tidy it.

Models (downloaded once from Hugging Face): arcface_w600k_r50.onnx (~170 MB) and the swapper: hyperswap_1c_256.onnx
(~400 MB, FaceFusion's ResearchRAIL licence: research use) or inswapper_128_fp16.onnx (~280 MB, InsightFace:
non-commercial research use only), alphaface_256.onnx (non-commercial, as FaceFusion lists it) or ghost_N_256.onnx
(515 / 739 / 856 MB, Apache-2.0; with FaceFusion's 22 MB crossface_ghost.onnx converter). Results are labelled with
the swapper's licence. The models are the ones VisoMaster-Fusion also uses; none of its (GPL) code is.
HyperSwap is fed as FaceFusion feeds it (processors/modules/face_swapper/core.py): the normalised ArcFace identity as
"source", the face aligned to the arcface_128 template at 256 px, RGB scaled to -1..1 as "target"; it answers in -1..1.
Only swap faces you have permission to use.
"""
import numpy as np


def _fetch(repo, file, label, mb, emit):
    """A model file from Hugging Face, with "Downloading GhostFace v3: 312 of 856 MB…" and the progress bar while it
    comes the first time (a ~1 GB download that only said "Downloading…" for minutes looked stopped)."""
    from huggingface_hub import hf_hub_download
    try:
        import net
        with net.hf_progress(repo, label, mb, emit):
            return hf_hub_download(repo, file)
    except ImportError:
        return hf_hub_download(repo, file)


def _offline_miss(e):
    try:
        import net
        return not net.is_online() and net.looks_like_missing_download(e)
    except Exception:  # noqa: BLE001
        return False

REPO = "facefusion/models-3.0.0"  # ArcFace and inswapper
ARCFACE = "arcface_w600k_r50.onnx"
# kind: how the model is fed (FaceFusion's processors/modules/face_swapper/core.py); tpl: the face template it was trained on
GHOST_LICENCE = "GhostFace (ai-forever, 2022): Apache-2.0"
MODELS = {
    "hyperswap": {"label": "HyperSwap 1c", "repo": "facefusion/models-3.3.0", "file": "hyperswap_1c_256.onnx",
                  "size": 256, "mb": 403, "kind": "hyperswap", "tpl": "arcface_128",
                  "licence": "HyperSwap 1c (FaceFusion): ResearchRAIL, research use"},
    "alphaface": {"label": "AlphaFace", "repo": "facefusion/models-3.9.0", "file": "alphaface_256.onnx",
                  "size": 256, "mb": 0, "kind": "alphaface", "tpl": "arcface_128",
                  "licence": "AlphaFace (Yu et al., 2026): non-commercial, as FaceFusion lists it"},
    "ghost1": {"label": "GhostFace v1", "repo": REPO, "file": "ghost_1_256.onnx", "size": 256, "mb": 515,
               "kind": "ghost", "tpl": "arcface_112_v1", "licence": GHOST_LICENCE},
    "ghost2": {"label": "GhostFace v2", "repo": REPO, "file": "ghost_2_256.onnx", "size": 256, "mb": 739,
               "kind": "ghost", "tpl": "arcface_112_v1", "licence": GHOST_LICENCE},
    "ghost3": {"label": "GhostFace v3", "repo": REPO, "file": "ghost_3_256.onnx", "size": 256, "mb": 856,
               "kind": "ghost", "tpl": "arcface_112_v1", "licence": GHOST_LICENCE},
    # 🧩 no AI model: the source photo's own face lined up, colour-matched and blended in (face_blend.py, like
    # Photoshop's Free Transform + Match Color + Auto-Blend Layers); nothing to download
    "blend": {"label": "Photo blend (no AI)", "repo": None, "file": "photo_blend", "size": 512, "mb": 0,
              "kind": "blend", "tpl": "arcface_128", "licence": "Photo blend (Protoart Studio's own, no AI model)"},
    "inswapper": {"label": "inswapper 128", "repo": REPO, "file": "inswapper_128_fp16.onnx",
                  "size": 128, "mb": 280, "kind": "inswapper", "tpl": "arcface_128",
                  "licence": "inswapper_128 (InsightFace): non-commercial research use only"},
}
# GhostFace takes ArcFace's identity through FaceFusion's converter (CrossFace) first
GHOST_CONVERTER = {"repo": "facefusion/models-3.4.0", "file": "crossface_ghost.onnx", "mb": 22}
# saved with each picture (settings "model")
MODEL_FILES = {k: v["file"].rsplit(".", 1)[0].replace("_fp16", "") for k, v in MODELS.items()}
DEFAULT = "hyperswap"
ARCFACE_MB = 170
SWAPPER = MODELS["inswapper"]["file"]  # (older code and tests)
DOWNLOAD_MB = ARCFACE_MB + MODELS[DEFAULT]["mb"]
LICENCE = MODELS[DEFAULT]["licence"]


# ✨ Extras (FaceFusion's models, downloaded on first use; run the way FaceFusion's documentation describes them, with
# this app's own code). Licences as FaceFusion publishes its models.
EXTRAS = {
    "occluder": {"repo": "facefusion/models-3.1.0", "file": "xseg_1.onnx", "mb": 70,
                 "label": "the occlusion finder (XSeg)"},
    # 🔍 Thorough: two more XSeg finders, trained differently; a pixel is kept only if all three see the face there
    "occluder2": {"repo": "facefusion/models-3.1.0", "file": "xseg_2.onnx", "mb": 70,
                  "label": "the second occlusion finder (XSeg 2)"},
    "occluder3": {"repo": "facefusion/models-3.2.0", "file": "xseg_3.onnx", "mb": 70,
                  "label": "the third occlusion finder (XSeg 3)"},
    "parser": {"repo": "facefusion/models-3.0.0", "file": "bisenet_resnet_34.onnx", "mb": 90,
               "label": "the face parser (BiSeNet)"},
    "lp_feature": {"repo": "facefusion/models-3.0.0", "file": "live_portrait_feature_extractor.onnx", "mb": 3,
                   "label": "LivePortrait"},
    "lp_motion": {"repo": "facefusion/models-3.0.0", "file": "live_portrait_motion_extractor.onnx", "mb": 110,
                  "label": "LivePortrait"},
    "lp_generator": {"repo": "facefusion/models-3.0.0", "file": "live_portrait_generator.onnx", "mb": 220,
                     "label": "LivePortrait"},
}
# the face parser's classes kept by "Only the face itself": skin, eyebrows, eyes, glasses, nose, mouth and lips
# (not hair, ears, neck or the background)
FACE_PARTS = (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)
EXPRESSION_MODELS = ("lp_feature", "lp_motion", "lp_generator")
OCCLUDERS = {"one": ("occluder",), "many": ("occluder", "occluder2", "occluder3")}


def occlusion_mode(value):
    """The swap's 'Keep what's in front' setting -> None (off), "one" (XSeg) or "many" (🔍 thorough: XSeg 1, 2 and 3)."""
    if value in (None, False, 0, "", "off"):
        return None
    return "many" if str(value) == "many" else "one"


def _soft(mask, sigma=5):
    """A 0..1 mask with its edge softened the way FaceFusion's are: blurred, then only the inner half kept."""
    import cv2
    m = cv2.GaussianBlur(np.clip(mask, 0, 1).astype(np.float32), (0, 0), sigma)
    return (np.clip(m, 0.5, 1) - 0.5) * 2


def _rotation(pitch, yaw, roll):
    """Degrees -> 3×3 rotation, x then y then z about fixed axes (R = Rz · Ry · Rx)."""
    p, y, r = np.radians([pitch, yaw, roll])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return (rz @ ry @ rx).astype(np.float32)


def model_of(name):
    return name if name in MODELS else DEFAULT

# ArcFace's five-point face template at 112 px (left eye, right eye, nose, left / right mouth corner)
ARCFACE_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                        [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


# FaceFusion's arcface_112_v1 template (GhostFace was trained on it), as fractions of the face's size
ARCFACE_112_V1 = np.array([[0.35473214, 0.45658929], [0.64526786, 0.45658929], [0.50000000, 0.61154464],
                           [0.37913393, 0.77687500], [0.62086607, 0.77687500]], dtype=np.float32)


def template(size, tpl=None):
    """InsightFace's estimate_norm: the template scaled to `size` (128 / 256 get a small sideways shift).
    tpl "arcface_112_v1": GhostFace's template instead."""
    if tpl == "arcface_112_v1":
        return ARCFACE_112_V1 * float(size)
    if size % 112 == 0:
        ratio, dx = size / 112.0, 0.0
    else:
        ratio = size / 128.0
        dx = 8.0 * ratio
    dst = ARCFACE_DST * ratio
    dst[:, 0] += dx
    return dst


def align(bgr, landmarks, size, tpl=None):
    """Warp the face to the template. -> (aligned BGR image, 2×3 matrix)"""
    import cv2
    M, _ = cv2.estimateAffinePartial2D(np.asarray(landmarks, np.float32), template(size, tpl), method=cv2.LMEDS)
    if M is None:
        raise ValueError("couldn't line up that face")
    return cv2.warpAffine(bgr, M, (size, size), borderValue=0.0), M


def needs(model=DEFAULT):
    """The (repo, file) pairs a swapper needs: ArcFace, the swapper, and GhostFace's converter."""
    m = MODELS[model_of(model)]
    if m["kind"] == "blend":  # (no model files)
        return []
    out = [(REPO, ARCFACE), (m["repo"], m["file"])]
    if m["kind"] == "ghost":
        out.append((GHOST_CONVERTER["repo"], GHOST_CONVERTER["file"]))
    return out


def download_mb(model=DEFAULT):
    """About how much the first swap with this model downloads (0 = not known)."""
    m = MODELS[model_of(model)]
    if not m["mb"]:
        return 0
    return ARCFACE_MB + m["mb"] + (GHOST_CONVERTER["mb"] if m["kind"] == "ghost" else 0)


def is_cached(model=DEFAULT):
    if not needs(model):  # (🧩 Photo blend: nothing to download)
        return True
    from huggingface_hub import try_to_load_from_cache
    return all(isinstance(try_to_load_from_cache(r, f), str) for r, f in needs(model))


def find_faces(face_net, image, min_score=0.6):
    """RetinaFace on a PIL picture -> list of {box, score, landmarks (5×2)}, biggest first."""
    import cv2
    import torch
    bgr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    import sys
    import time
    import detailer
    t0 = time.time()
    with torch.no_grad():
        dets = detailer.detect_scaled(face_net, bgr, min_score)  # (a big photo: found on a smaller copy)
    print(f"[faceswap] faces found in {time.time() - t0:.1f}s on a {bgr.shape[1]}x{bgr.shape[0]} picture: "
          f"{0 if dets is None else len(dets)}", file=sys.stderr, flush=True)
    out = []
    for d in dets if dets is not None else []:
        d = [float(v) for v in d]
        box = d[:4]
        if min(box[2] - box[0], box[3] - box[1]) < 16:
            continue
        out.append({"box": box, "score": d[4], "landmarks": np.array(d[5:15], np.float32).reshape(5, 2)})
    out.sort(key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]), reverse=True)
    return out


def refine_in_box(face_net, image, box, min_score=0.3):
    """▭ A face boxed by hand: look for it inside the box (cut out with room round it and enlarged, so a small or
    stylised face is found more easily) -> its 5 landmarks in the picture's pixels, or None to keep the box's guess."""
    x0, y0, x1, y1 = [float(v) for v in box]
    w, h = x1 - x0, y1 - y0
    if w < 8 or h < 8:
        return None
    pad = 0.35
    L, T = max(0, int(x0 - w * pad)), max(0, int(y0 - h * pad))
    R, B = min(image.width, int(x1 + w * pad)), min(image.height, int(y1 + h * pad))
    crop = image.crop((L, T, R, B))
    k = max(1.0, 512 / max(crop.size))
    if k > 1:
        crop = crop.resize((int(crop.width * k), int(crop.height * k)))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    for f in find_faces(face_net, crop, min_score=min_score):
        fx0, fy0, fx1, fy1 = [v / k for v in f["box"]]
        if L + fx0 <= cx <= L + fx1 and T + fy0 <= cy <= T + fy1:  # (the face the box is round)
            lm = f["landmarks"] / k
            lm[:, 0] += L
            lm[:, 1] += T
            return lm.tolist()
    return None



def _centre(face, w, h):
    """Where a face sits in its picture, 0..1 across and down (the middle of its box)."""
    b = face["box"]
    return ((b[0] + b[2]) / 2 / max(1, w), (b[1] + b[3]) / 2 / max(1, h))


def same_place(latent, face, size):
    """🙂 The source photo's face that sat where `face` sits in the picture being changed (size: its w, h), for
    putting each person's own face back after an edit. None when the photo's faces are too far from it (more than a
    quarter of the picture away: not the same person)."""
    every = latent.get("faces") or []
    if not every:
        return None
    x, y = _centre(face, *size)
    best = min(every, key=lambda g: (g["at"][0] - x) ** 2 + (g["at"][1] - y) ** 2)
    if ((best["at"][0] - x) ** 2 + (best["at"][1] - y) ** 2) ** 0.5 > 0.25:
        return None
    return best


def faces_in_box(faces, which, size):
    """which = "box:x0,y0,x1,y1" (0–1 of the picture's width / height) -> the faces whose centre is in that area; when
    none is, the one that overlaps it most (none: [])."""
    try:
        x0, y0, x1, y1 = (float(v) for v in which.split(":", 1)[1].split(","))
    except ValueError:
        return []
    w, h = size
    bx = (min(x0, x1) * w, min(y0, y1) * h, max(x0, x1) * w, max(y0, y1) * h)
    inside = [f for f in faces if bx[0] <= (f["box"][0] + f["box"][2]) / 2 <= bx[2] and bx[1] <= (f["box"][1] + f["box"][3]) / 2 <= bx[3]]
    if inside:
        return inside

    def overlap(f):
        ix = max(0.0, min(bx[2], f["box"][2]) - max(bx[0], f["box"][0]))
        iy = max(0.0, min(bx[3], f["box"][3]) - max(bx[1], f["box"][1]))
        return ix * iy
    best = max(faces, key=overlap, default=None)
    return [best] if best is not None and overlap(best) > 0 else []

class FaceSwapper:
    def __init__(self, face_net, emit=None, model=DEFAULT):
        """face_net: facexlib's RetinaFace (detailer.FaceFinder(...).net). model: a key of MODELS ("hyperswap", the
        default, "alphaface", "ghost1"/"ghost2"/"ghost3" or "inswapper")."""
        self.emit = emit or (lambda m: None)
        self.face_net = face_net
        self.model = model_of(model)
        spec = MODELS[self.model]
        self.size, self.licence, self.label = spec["size"], spec["licence"], spec["label"]
        self._extra = {}  # extra models, loaded on first use
        if spec["kind"] == "blend":  # 🧩 Photo blend: OpenCV only, no model to load
            self.swapper = self.arcface = self.emap = self.converter = None
            self.in_names, self.in_types = [], {}
            return
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        if not is_cached(self.model):
            mb = download_mb(self.model)
            self.emit({"type": "status", "msg": f"Downloading the face swap model {spec['label']} (first time only"
                                                + (f", ~{mb} MB" if mb else "") + ")…"})
        swapper_path = _fetch(spec["repo"], spec["file"], spec["label"], spec.get("mb", 0), self.emit)
        arcface_path = _fetch(REPO, ARCFACE, "the face reader (ArcFace)", ARCFACE_MB, self.emit)
        prov = ["CPUExecutionProvider"]  # CoreML gives no gain for these small models and can fail to compile
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.swapper = ort.InferenceSession(swapper_path, sess_options=opts, providers=prov)
        self.arcface = ort.InferenceSession(arcface_path, sess_options=opts, providers=prov)
        self.emap = self._emap(swapper_path) if self.kind == "inswapper" else None  # the others take ArcFace as it is
        self.converter = None
        if self.kind == "ghost":
            self.converter = ort.InferenceSession(_fetch(GHOST_CONVERTER["repo"], GHOST_CONVERTER["file"], "GhostFace's converter",
                                                         GHOST_CONVERTER["mb"], self.emit),
                                                  sess_options=opts, providers=prov)
        self.in_names = [i.name for i in self.swapper.get_inputs()]
        self.in_types = {i.name: i.type for i in self.swapper.get_inputs()}
        self._extra = {}  # extra models, loaded on first use

    @property
    def kind(self):  # how the model is fed: "hyperswap", "alphaface", "ghost" or "inswapper"
        return MODELS[model_of(self.model)]["kind"]

    @property
    def tpl(self):  # the face template it was trained on
        return MODELS[model_of(self.model)]["tpl"]

    @staticmethod
    def _emap(path):
        """The swapper's identity mapping matrix (the model file's last stored weight)."""
        import onnx
        from onnx import numpy_helper
        model = onnx.load(path)
        return numpy_helper.to_array(model.graph.initializer[-1]).astype(np.float32)

    # ---------------------------------------------------------------- faces
    def faces(self, image, min_score=0.6):
        """-> list of {box, score, landmarks (5×2)} biggest first."""
        return find_faces(self.face_net, image, min_score)

    def identity_of(self, pictures, index=0):
        """🔁 Likeness from one or more photos of the same person: each photo's ArcFace identity, averaged
        (several photos from different angles give a steadier likeness than one). -> (latent, photos used)"""
        if self.kind == "blend":  # 🧩 the face photo itself (its biggest / picked face and its 5 landmarks)
            import cv2
            fs = self.faces(pictures[0])
            if not fs:
                raise ValueError("no face found in the face picture (use a clear, front-facing photo)")
            f = fs[min(int(index or 0), len(fs) - 1)]
            w, h = pictures[0].size
            # (every face, with where it sits in the picture 0..1: 🙂 Original face back puts each face back on the
            # face in the same place)
            every = [{"lm": g["landmarks"], "at": _centre(g, w, h)} for g in fs]
            return {"bgr": cv2.cvtColor(np.asarray(pictures[0].convert("RGB")), cv2.COLOR_RGB2BGR), "lm": f["landmarks"], "faces": every}, 1
        embs = []
        for k, pic in enumerate(pictures):
            fs = self.faces(pic)
            if not fs:
                if k == 0:
                    raise ValueError("no face found in the face picture (use a clear, front-facing photo)")
                continue  # an extra photo without a clear face is skipped
            f = fs[min(int(index or 0), len(fs) - 1)] if k == 0 else fs[0]
            embs.append(self._arc(pic, f, raw=self.kind in ("alphaface", "ghost")))
        return self._latent(np.mean(embs, axis=0)), len(embs)

    def _latent(self, emb):
        """An ArcFace identity (averaged over the photos) -> what this swapper takes as "source"
        (as FaceFusion's prepare_source_embedding feeds each kind)."""
        emb = np.asarray(emb, np.float32).reshape(1, -1)
        if self.kind == "alphaface":  # ArcFace as it comes out (not normalised)
            return emb.astype(np.float32)
        if self.kind == "ghost":  # through the CrossFace converter, not normalised afterwards
            net = self.converter
            out = net.run(None, {net.get_inputs()[0].name: emb.reshape(-1, 512).astype(np.float32)})[0]
            return np.asarray(out, np.float32).reshape(1, -1)
        emb = emb / (np.linalg.norm(emb) + 1e-8)
        if getattr(self, "emap", None) is None:  # HyperSwap: the normalised ArcFace identity
            return emb.astype(np.float32)
        latent = emb @ self.emap  # inswapper: mapped by the model's own matrix
        return (latent / (np.linalg.norm(latent) + 1e-8)).astype(np.float32)

    def _arc(self, image, face, raw=False):
        """ArcFace identity of one face: normalised, or (raw=True) as the network gives it."""
        import cv2
        bgr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        crop, _ = align(bgr, face["landmarks"], 112)
        blob = cv2.dnn.blobFromImage(crop, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        emb = self.arcface.run(None, {self.arcface.get_inputs()[0].name: blob})[0].reshape(-1).astype(np.float32)
        return emb if raw else emb / (np.linalg.norm(emb) + 1e-8)

    def identity(self, image, face):
        """ArcFace identity of one face, made ready for the swapper."""
        return self._latent(self._arc(image, face, raw=self.kind in ("alphaface", "ghost")))

    # ---------------------------------------------------------------- extras
    def _net(self, key):
        """One of the extra models (EXTRAS), downloaded the first time it's needed."""
        if key not in self._extra:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download, try_to_load_from_cache
            spec = EXTRAS[key]
            if not isinstance(try_to_load_from_cache(spec["repo"], spec["file"]), str):
                self.emit({"type": "status", "msg": f"Downloading {spec['label']} (first time only, ~{spec['mb']} MB)…"})
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            self._extra[key] = ort.InferenceSession(_fetch(spec["repo"], spec["file"], spec["label"], spec["mb"], self.emit), sess_options=opts,
                                                    providers=["CPUExecutionProvider"])
        return self._extra[key]

    def _try(self, what, fn, *a):
        """An extra that fails (a download that didn't happen, a model file that answers differently) is left out: the
        swap still finishes, and the picture's details say what was skipped."""
        try:
            return fn(*a)
        except Exception as e:  # noqa: BLE001
            if _offline_miss(e):  # not on this Mac yet and the app was offline: the job is retried online (not skipped)
                raise
            print(f"[faceswap] {what} skipped: {e}", flush=True)
            self.skipped = sorted(set(getattr(self, "skipped", [])) | {what})
            self.emit({"type": "status", "msg": f"Face swap: {what} was skipped ({str(e)[:80]})"})
            return None

    def occlusion_mask(self, crop_bgr, mode="one"):
        """1 where the face shows, 0 where something is in front of it (hair, a hand, glasses, a microphone), on the
        aligned face before it's swapped: XSeg, BGR 0..1 at 256 px (NHWC). mode "many" (🔍 thorough): XSeg 1, 2 and 3,
        keeping a pixel only where all of them see the face (FaceFusion's "many" occluder)."""
        import cv2
        n = crop_bgr.shape[0]
        x = cv2.resize(crop_bgr, (256, 256)).astype(np.float32)[None] / 255.0
        masks = []
        for key in OCCLUDERS.get(mode, OCCLUDERS["one"]):
            net = self._net(key)
            m = np.asarray(net.run(None, {net.get_inputs()[0].name: x})[0][0], np.float32).squeeze()
            masks.append(cv2.resize(np.clip(m, 0, 1), (n, n)))
        return _soft(np.minimum.reduce(masks))

    def region_mask(self, crop_bgr):
        """1 on the face itself (skin, eyebrows, eyes, glasses, nose, mouth, lips), 0 on hair, ears, neck and the
        background, on the swapped face: BiSeNet, RGB normalised like ImageNet at 512 px (NCHW), 19 classes."""
        import cv2
        n = crop_bgr.shape[0]
        net = self._net("parser")
        x = cv2.resize(crop_bgr, (512, 512))[:, :, ::-1].astype(np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        logits = net.run(None, {net.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0]
        keep = np.isin(np.argmax(logits, 0), FACE_PARTS).astype(np.float32)
        return _soft(cv2.resize(keep, (n, n)))

    def restore_expression(self, original_bgr, swapped_bgr, face, amount=0.8):
        """😊 The person's own expression back on the swapped face (LivePortrait): both faces lined up at 512 px; the
        swapped face is redrawn with its keypoints moved by `amount` of the way to the original's expression.
        -> the swapped picture with the face redrawn."""
        import cv2
        if amount <= 0:
            return swapped_bgr
        orig, _ = align(original_bgr, face["landmarks"], 512)
        swp, M = align(swapped_bgr, face["landmarks"], 512)

        def prep(c):  # RGB 0..1 at 256 px, NCHW
            return (cv2.resize(c, (256, 256), interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255.0) \
                .transpose(2, 0, 1)[None]
        fe, mo, ge = (self._net(k) for k in EXPRESSION_MODELS)
        a, b = prep(orig), prep(swp)
        volume = fe.run(None, {fe.get_inputs()[0].name: b})[0]
        exp_orig = mo.run(None, {mo.get_inputs()[0].name: a})[5]
        pitch, yaw, roll, scale, trans, exp_swp, points = mo.run(None, {mo.get_inputs()[0].name: b})
        rot = _rotation(float(np.ravel(pitch)[0]), float(np.ravel(yaw)[0]), float(np.ravel(roll)[0]))
        exp = exp_orig * amount + exp_swp * (1 - amount)
        trans = np.asarray(trans, np.float32).reshape(1, 1, -1)
        if trans.shape[-1] == 2:
            trans = np.concatenate([trans, np.zeros_like(trans[..., :1])], -1)
        scale = np.asarray(scale, np.float32).reshape(1, 1, 1)
        drive = (scale * (points @ rot.T + exp) + trans).astype(np.float32)
        still = (scale * (points @ rot.T + exp_swp) + trans).astype(np.float32)
        names = [i.name for i in ge.get_inputs()]
        feed = {names[0]: volume, names[1]: drive, names[2]: still}
        if set(names) >= {"feature_volume", "source", "target"}:
            feed = {"feature_volume": volume, "source": drive, "target": still}
        out = np.asarray(ge.run(None, feed)[0][0], np.float32).transpose(1, 2, 0).clip(0, 1)
        new = (cv2.resize(out, (512, 512)) * 255).astype(np.uint8)[:, :, ::-1]
        # paste it back with a soft square edge
        h, w = swapped_bgr.shape[:2]
        IM = cv2.invertAffineTransform(M)
        warped = cv2.warpAffine(new, IM, (w, h), borderValue=0.0)
        m = np.zeros((512, 512), np.float32)
        m[24:-24, 24:-24] = 1
        m = cv2.warpAffine(cv2.GaussianBlur(m, (0, 0), 12), IM, (w, h), borderValue=0.0)[:, :, None]
        return (m * warped + (1 - m) * swapped_bgr.astype(np.float32)).clip(0, 255).astype(np.uint8)

    # ---------------------------------------------------------------- swap
    def _run(self, crop_bgr, latent):
        """One aligned face (BGR, the model's size) -> the swapped face (BGR uint8)."""
        import cv2
        n = self.size
        signed = self.kind in ("hyperswap", "ghost")
        if signed:  # HyperSwap, GhostFace: RGB in -1..1 in, -1..1 out
            blob = cv2.dnn.blobFromImage(crop_bgr, 1.0 / 127.5, (n, n), (127.5, 127.5, 127.5), swapRB=True)
        else:  # inswapper, AlphaFace: RGB 0..1 in and out
            blob = cv2.dnn.blobFromImage(crop_bgr, 1.0 / 255.0, (n, n), (0, 0, 0), swapRB=True)
        feeds = {}
        for name in self.in_names:
            arr = blob if name == "target" else latent
            if "float16" in self.in_types[name]:
                arr = arr.astype(np.float16)
            feeds[name] = arr
        out = self.swapper.run(None, feeds)[0][0].astype(np.float32).transpose(1, 2, 0)  # RGB
        if signed:
            out = out * 0.5 + 0.5
        out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
        return out[:, :, ::-1]  # → BGR

    def swap_face(self, bgr, face, latent, boost=1, occlusion=False, region=False, amount=1.0):
        """Swap one face in a BGR image (in place copy). boost 1 = the model's size (256 / 128 px), 2 = twice that (4 tiles).
        occlusion: keep what's in front of the face (True / "one": XSeg; "many": 🔍 thorough, XSeg 1 + 2 + 3);
        region: only the face itself (not hair, ears or neck)."""
        import cv2
        if self.kind == "blend":  # 🧩 the photo's own face, lined up, colour-matched and blended in
            import face_blend
            out = face_blend.blend_face(latent["bgr"], latent["lm"], bgr, face["landmarks"], amount=float(amount))
            if occlusion_mode(occlusion):  # (what's in front of the face: kept from the target, as with the AI swappers)
                crop, M = align(bgr, face["landmarks"], 256, self.tpl)
                keep = self._try("occlusion", self.occlusion_mask, crop, occlusion_mode(occlusion))
                if keep is not None:
                    h, w = bgr.shape[:2]
                    k = cv2.warpAffine(keep.astype(np.float32), cv2.invertAffineTransform(M), (w, h), borderValue=1.0)[..., None]
                    out = (k * out + (1 - k) * bgr).clip(0, 255).astype(np.uint8)
            return out
        size = self.size * boost
        crop, M = align(bgr, face["landmarks"], size, self.tpl)
        occ = occlusion_mode(occlusion)
        keep = self._try("occlusion", self.occlusion_mask, crop, occ) if occ else None
        if boost == 1:
            fake = self._run(crop, latent)
        else:
            fake = np.zeros_like(crop)
            for y in range(boost):  # the swapper works at its own size: do the face as tiles, every tile the same identity
                for x in range(boost):
                    tile = crop[y::boost, x::boost]
                    fake[y::boost, x::boost] = self._run(np.ascontiguousarray(tile), latent)
        if region:
            r = self._try("region", self.region_mask, fake)
            if r is not None:
                keep = r if keep is None else np.minimum(keep, r)
        h, w = bgr.shape[:2]
        IM = cv2.invertAffineTransform(M)
        warped = cv2.warpAffine(fake, IM, (w, h), borderValue=0.0)
        # soft mask: the aligned square, shrunk and feathered so the edge never shows
        mask = np.full((size, size), 255, np.float32)
        pad = int(size * 0.04)
        mask[:pad, :] = mask[-pad:, :] = 0
        mask[:, :pad] = mask[:, -pad:] = 0
        mask = cv2.warpAffine(mask, IM, (w, h), borderValue=0.0)
        ys, xs = np.where(mask > 20)
        if len(ys) == 0:
            return bgr
        msize = int(np.sqrt((ys.max() - ys.min()) * (xs.max() - xs.min())))
        k = max(msize // 10, 10)
        mask = cv2.erode(mask, np.ones((k, k), np.uint8), iterations=1)
        k = max(msize // 20, 5)
        mask = cv2.GaussianBlur(mask, (2 * k + 1, 2 * k + 1), 0)[:, :, None] / 255.0
        if keep is not None:  # (the occlusion / face-region mask, from the aligned face back onto the picture)
            mask = mask * cv2.warpAffine(keep.astype(np.float32), IM, (w, h), borderValue=0.0)[:, :, None]
        return (mask * warped.astype(np.float32) + (1 - mask) * bgr.astype(np.float32)).clip(0, 255).astype(np.uint8)

    def balanced(self, latent, target_image, face, strength):
        """🎚 Swap strength 0..1 (0.5 = as the model makes it): FaceFusion's “face swapper weight”. Below 0.5 the
        identity leans toward the person already in the picture, above it away from them (a stronger likeness)."""
        if abs(strength - 0.5) < 1e-3:
            return latent
        x = float(np.interp(strength, [0, 1], [0.35, -0.35]))
        tgt = self._arc(target_image, face, raw=self.kind == "ghost").reshape(1, -1)  # (normalised, but GhostFace's raw)
        return (latent * (1 - x) + tgt * x).astype(np.float32)

    def swap(self, source_image, target_image, which="all", source_index=0, boost=1, extra_faces=(), marks=None,
             occlusion=False, region=False, strength=0.5, expression=0.0, prepared=None, quiet=False, by_place=False,
             amount=1.0):
        """Swap the source picture's face onto the target picture.
        which: "all" faces, "biggest", an index (0 = biggest), "left:N" (the Nth face from the left, 0 = leftmost)
        or a list of indexes (the faces you picked).
        extra_faces: more photos of the same person (their likeness is averaged in).
        marks: faces you marked by hand (for faces the finder misses, like a creature's): a list of 5 points each
        (left eye, right eye, nose, left and right mouth corner) in the target's pixels.
        by_place (🧩 Photo blend only): each face gets the source photo's face that sat in the same place (🙂 Original
        face back: the picture before an edit, its people's own faces back); a face with none near it is left as it is.
        amount (Photo blend): how much of the source face, 0..1.
        -> (PIL image, number of faces swapped)"""
        import cv2
        from PIL import Image
        # prepared: (latent, photos used) from identity_of, worked out once for a whole video; quiet: no status per face
        latent, self.photos_used = prepared or self.identity_of([source_image, *extra_faces], source_index)
        self.skipped = []
        self.left_alone = 0  # (🙂 by_place: faces with no face of the photo near them)
        if marks:
            chosen = []
            for pts in marks:
                pts = np.array(pts, np.float32).reshape(5, 2)
                chosen.append({"box": [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()),
                                       float(pts[:, 1].max())], "score": 1.0, "landmarks": pts})
        else:
            tgt_faces = self.faces(target_image)
            if not tgt_faces:
                raise ValueError("no face found in the picture to change. Mark the face by hand (✚ Mark a face) "
                                 "if it's a creature, a cartoon or a face seen from the side")
            if which == "biggest":
                chosen = tgt_faces[:1]
            elif isinstance(which, str) and which.startswith("left:"):  # 👥 the Nth face from the left (Chain)
                order = sorted(tgt_faces, key=lambda f: (f["box"][0] + f["box"][2]) / 2)
                i = int(which.split(":", 1)[1] or 0)
                if i >= len(order):
                    raise ValueError(f"there are only {len(order)} face(s) in the picture, not a face number {i + 1} from the left")
                chosen = [order[i]]
            elif isinstance(which, str) and which.startswith("box:"):  # ▭ the face(s) in an area marked by hand (Chain)
                chosen = faces_in_box(tgt_faces, which, target_image.size)
                if not chosen:
                    raise ValueError("no face was found in the area you marked: drag ▭ a bit wider around the face")
            elif isinstance(which, (list, tuple)):
                chosen = [tgt_faces[int(i)] for i in which if 0 <= int(i) < len(tgt_faces)]
                if not chosen:
                    raise ValueError("the faces you picked weren't found again: press Find faces once more")
            elif isinstance(which, int) or (isinstance(which, str) and which.isdigit()):
                i = int(which)
                chosen = [tgt_faces[min(i, len(tgt_faces) - 1)]]
            else:
                chosen = tgt_faces
        bgr = cv2.cvtColor(np.asarray(target_image.convert("RGB")), cv2.COLOR_RGB2BGR)
        original = bgr.copy()
        for n, f in enumerate(chosen):
            if not quiet:
                self.emit({"type": "status", "msg": f"Swapping face {n + 1} of {len(chosen)}…"})
                self.emit({"type": "progress", "image": 1, "images": 1, "step": n, "steps": len(chosen)})
            lat = self.balanced(latent, target_image, f, float(strength)) if not marks and self.kind != "blend" else latent
            if by_place and self.kind == "blend":
                own = same_place(latent, f, target_image.size)
                if own is None:
                    self.left_alone += 1
                    continue
                lat = {**latent, "lm": own["lm"]}
            bgr = self.swap_face(bgr, f, lat, boost=max(1, min(2, int(boost or 1))), occlusion=occlusion, region=region,
                                 amount=amount)
            if expression > 0 and self.kind != "blend":  # (Photo blend keeps the source photo's own expression)
                if not quiet:
                    self.emit({"type": "status", "msg": f"Bringing back the expression on face {n + 1}…"})
                kept = self._try("expression", self.restore_expression, original, bgr, f, float(expression))
                if kept is not None:  # (a picture: `kept or bgr` asked numpy whether a whole array was true, and failed)
                    bgr = kept
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), len(chosen) - self.left_alone

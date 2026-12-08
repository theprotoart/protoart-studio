"""🌊 More depth readers beside Depth Anything V2: Depth Anything 3 (ByteDance-Seed, 2025) and Marigold v1.1 (ETH Zurich).

Each is a callable like transformers' depth pipeline: estimator(PIL picture) -> {"depth": PIL "L" picture, near = white}.

Depth Anything 3: only the sizes released under Apache-2.0 (Small, Base, Mono-Large; Large, Giant and Nested are
CC BY-NC and left out), as ONNX exports of the official weights (SpatialHub/depth-anything-3-onnx), run with ONNX Runtime
(no new packages, and ONNX can't run code). The exports don't document whether they answer with depth (far = big) or
inverse depth (near = big), so the answer is lined up with Depth Anything V2 Small on the same picture: whichever way
agrees with it is used. That also turns metric depth into the near-is-white map every tool here expects.

Marigold v1.1: a Stable Diffusion 2 picture model taught to draw depth (diffusers' MarigoldDepthPipeline); the finest
edges and the slowest (each "run" is a few denoising steps; several runs are averaged). Its answer is 0 = near, 1 = far.
Licence: CreativeML Open RAIL++-M (free to use, with its use restrictions).
"""
import numpy as np

DA3_REPO = "SpatialHub/depth-anything-3-onnx"
DA3_FILES = {"da3_small": "da3_small.onnx", "da3_base": "da3_base.onnx", "da3_large": "da3mono_large.onnx"}
DA3_SIDE = 504  # 36 × 14 (the ViT's patch)
MARIGOLD_REPO = "prs-eth/marigold-depth-v1-1"
MARIGOLD_RUNS = {"marigold": 1, "marigold_fine": 4}


def _norm(a):
    a = np.asarray(a, np.float32)
    lo, hi = np.percentile(a, 0.5), np.percentile(a, 99.5)
    return np.clip((a - lo) / max(1e-6, hi - lo), 0, 1)


def orient(raw, guide):
    """raw: the model's answer (H × W, either way round, depth or inverse depth); guide: a near = 1 map of the same
    picture. -> raw as 0..1 with near = 1: as it is, or inverted (1 / depth), whichever agrees with the guide."""
    import cv2
    raw = np.asarray(raw, np.float32)
    g = cv2.resize(np.asarray(guide, np.float32), (raw.shape[1], raw.shape[0]))
    pos = raw - raw.min()
    a = _norm(raw)
    b = _norm(1.0 / (pos + max(1e-6, float(np.percentile(pos, 50)) * 0.05)))  # 1 / depth (a little offset: no infinities)

    def corr(x):
        x, y = x.ravel() - x.mean(), g.ravel() - g.mean()
        return float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-9))
    return a if corr(a) >= corr(b) else b


def camera_input(name, shape, w, h):
    """A camera input the multi-view Depth Anything 3 exports ask for beside the picture (extrinsics_in, intrinsics_in)
    for one picture: the camera at the origin looking ahead (identity), and a plain lens (focal length ≈ the picture's
    width, the centre in the middle). Shaped as the model says, with 1 for the batch / views."""
    low = str(name).lower()
    shape = list(shape or [])
    last = [d if isinstance(d, int) and d > 0 else None for d in shape[-2:]]
    if "intrinsic" in low:
        rows, cols = last[0] or 3, last[1] or 3
        m = np.zeros((rows, cols), np.float32)
        m[0, 0] = m[1, 1] = float(w)
        m[0, cols - 1 if cols < 4 else 2], m[1, cols - 1 if cols < 4 else 2] = w / 2.0, h / 2.0
        if rows > 2:
            m[2, 2] = 1.0
    else:  # extrinsics (world to camera), and anything else: identity
        rows, cols = last[0] or 4, last[1] or 4
        m = np.eye(rows, cols, dtype=np.float32)
    lead = len(shape) - 2
    return m.reshape([1] * max(0, lead) + [rows, cols]) if lead > 0 else m


class DA3:
    """Depth Anything 3 (Apache-2.0 sizes) on ONNX Runtime; `guide` gives a near = 1 map to line its answer up with."""

    def __init__(self, size, guide, emit=None):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download, list_repo_files
        name = DA3_FILES[size]
        try:  # the file and any external-weights file beside it ("…onnx.data"), wherever they sit in the repo
            files = [f for f in list_repo_files(DA3_REPO) if f.rsplit("/", 1)[-1].startswith(name)]
        except Exception:  # noqa: BLE001  (offline: whatever is in the cache)
            files = [name]
        files = files or [name]
        main = next((f for f in files if f.endswith(".onnx")), name)
        model_path = None
        for f in files:
            path = hf_hub_download(DA3_REPO, f)
            if f == main:
                model_path = path
        model_path = model_path or hf_hub_download(DA3_REPO, main)
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.net = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.inp = self.net.get_inputs()[0]
        self.guide = guide

    def _size(self):
        shape = list(self.inp.shape)
        h, w = shape[-2], shape[-1]
        return (h if isinstance(h, int) else DA3_SIDE), (w if isinstance(w, int) else DA3_SIDE)

    def raw(self, image):
        """-> the model's answer at the picture's size (float32, either way round)."""
        import cv2
        rgb = np.asarray(image.convert("RGB"), np.float32) / 255.0
        h, w = self._size()
        x = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        x = x.transpose(2, 0, 1)[None]
        if len(self.inp.shape) == 5:  # (batch, views, 3, H, W): one view
            x = x[:, None]
        feed = {self.inp.name: x.astype(np.float32)}
        for i in self.net.get_inputs()[1:]:  # the Small / Base exports also want the camera: one plain view
            feed[i.name] = camera_input(i.name, i.shape, w, h)
        outs = self.net.run(None, feed)
        names = [o.name.lower() for o in self.net.get_outputs()]
        pick = None
        for o, n in zip(outs, names):  # the depth answer: named so, else the first H × W one
            a = np.asarray(o).squeeze()
            if a.ndim == 2 and ("depth" in n or pick is None) and "conf" not in n and "sky" not in n:
                pick = a
                if "depth" in n:
                    break
        if pick is None:
            raise RuntimeError("Depth Anything 3 gave no depth map")
        return cv2.resize(pick.astype(np.float32), (image.width, image.height), interpolation=cv2.INTER_CUBIC)

    def __call__(self, image):
        from PIL import Image
        raw = self.raw(image)
        guide = np.asarray(self.guide(image.convert("RGB"))["depth"].convert("L").resize((128, 128)), np.float32)
        d = orient(raw, guide)
        return {"depth": Image.fromarray((d * 255).round().astype(np.uint8))}


class Marigold:
    """Marigold Depth v1.1 (diffusers) on the Apple GPU when there is one; runs: how many answers are averaged."""

    def __init__(self, device, runs=1):
        import torch
        from diffusers import MarigoldDepthPipeline
        dtype = torch.float16 if str(device) in ("mps", "cuda") else torch.float32
        try:
            self.pipe = MarigoldDepthPipeline.from_pretrained(MARIGOLD_REPO, variant="fp16", torch_dtype=dtype)
        except Exception:  # noqa: BLE001  (no fp16 copy in the cache: the full one)
            self.pipe = MarigoldDepthPipeline.from_pretrained(MARIGOLD_REPO, torch_dtype=dtype)
        self.pipe.to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.runs = max(1, int(runs))

    def __call__(self, image):
        from PIL import Image
        out = self.pipe(image.convert("RGB"), ensemble_size=self.runs, processing_resolution=768,
                        match_input_resolution=True)
        pred = np.asarray(out.prediction, np.float32).squeeze()  # 0 = near, 1 = far
        d = 1.0 - _norm(pred)
        return {"depth": Image.fromarray((d * 255).round().astype(np.uint8))}

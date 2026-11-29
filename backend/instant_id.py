"""👤 Keep the face on 16 GB+ Macs: InstantID (InstantX, SDXL) — Style transfer → Made with → 👤 Keep the face.

The style is made first with SDXL · InstantStyle (the Style picture, and the outlines for Exact layout); then InstantID
redraws that picture lightly (image to image) with the person's identity, so their face comes back in the new style.

InstantID's parts, loaded with plain diffusers (no copied pipeline, so diffusers updates don't break it):
  · the face identity: antelopev2's glintr100 recognizer (InsightFace), raw 512 numbers, from the face lined up at 112 px
    (the 5 points come from RetinaFace, the finder Face swap uses);
  · its face adapter (ip-adapter.bin): diffusers' load_ip_adapter reads it as an IP-Adapter Plus (a Resampler, 512 → 16
    tokens of 2048), fed the identity through ip_adapter_image_embeds;
  · IdentityNet (a ControlNet on the 5 face points drawn as InstantID draws them, draw_kps). It was trained to look at
    the 16 face tokens instead of the prompt, so its forward is wrapped to be given those (as InstantID's pipeline does).
Files: InstantX/InstantID (ip-adapter.bin 1.7 GB, ControlNetModel 2.5 GB) and glintr100.onnx (261 MB) from InstantX's
own InstantID space. draw_kps is from InstantID (Apache-2.0).
Licence: InstantID's code is Apache-2.0; its checkpoints are released for research, and InsightFace's antelopev2 is for
non-commercial research use only.
"""
import math

import numpy as np

REPO = "InstantX/InstantID"
ADAPTER = "ip-adapter.bin"
CN_SUB = "ControlNetModel"
GLINT_REPO, GLINT_TYPE = "InstantX/InstantID", "space"
GLINT_FILE = "models/antelopev2/glintr100.onnx"
GLINT_REV = "0ba2339762abf635dc05b9aca232dea0bcb778bf"
DOWNLOAD_GB = 4.5
LICENCE = ("InstantID (InstantX): research release; InsightFace antelopev2 (face identity): non-commercial research "
           "use only")


def is_cached():
    from huggingface_hub import try_to_load_from_cache
    return all(isinstance(x, str) for x in (
        try_to_load_from_cache(REPO, ADAPTER),
        try_to_load_from_cache(REPO, f"{CN_SUB}/diffusion_pytorch_model.safetensors"),
        try_to_load_from_cache(GLINT_REPO, GLINT_FILE, revision=GLINT_REV, repo_type=GLINT_TYPE)))


def face_info(face_net, image, emit=None):
    """-> (raw glintr100 identity (512), the 5 face points in the picture's pixels) for the biggest face."""
    import cv2
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    import faceswap
    faces = faceswap.find_faces(face_net, image)
    if not faces:
        raise ValueError("No face found in your picture: 👤 Keep the face needs a clear face (or pick ✨ Edit model).")
    face = faces[0]
    if emit:
        emit({"type": "status", "msg": "Reading the face (InstantID; the first time it downloads its files, ~4.5 GB)…"})
    path = hf_hub_download(GLINT_REPO, GLINT_FILE, revision=GLINT_REV, repo_type=GLINT_TYPE)
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    net = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
    bgr = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    crop, _ = faceswap.align(bgr, face["landmarks"], 112)
    blob = cv2.dnn.blobFromImage(crop, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
    emb = net.run(None, {net.get_inputs()[0].name: blob})[0].reshape(-1).astype(np.float32)
    return emb, np.asarray(face["landmarks"], np.float32)


def draw_kps(size, kps, color_list=((255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255))):
    """InstantID's face-points picture (from its pipeline, Apache-2.0): eyes and mouth joined to the nose."""
    import cv2
    from PIL import Image
    stickwidth = 4
    limb_seq = np.array([[0, 2], [1, 2], [3, 2], [4, 2]])
    kps = np.array(kps)
    w, h = size
    out = np.zeros([h, w, 3])
    for i in range(len(limb_seq)):
        index = limb_seq[i]
        color = color_list[index[0]]
        x = kps[index][:, 0]
        y = kps[index][:, 1]
        length = ((x[0] - x[1]) ** 2 + (y[0] - y[1]) ** 2) ** 0.5
        angle = math.degrees(math.atan2(y[0] - y[1], x[0] - x[1]))
        polygon = cv2.ellipse2Poly((int(np.mean(x)), int(np.mean(y))), (int(length / 2), stickwidth), int(angle), 0, 360, 1)
        out = cv2.fillConvexPoly(out.copy(), polygon, color)
    out = (out * 0.6).astype(np.uint8)
    for idx_kp, kp in enumerate(kps):
        color = color_list[idx_kp]
        x, y = kp
        out = cv2.circle(out.copy(), (int(x), int(y)), 10, color, -1)
    return Image.fromarray(out.astype(np.uint8))


def load_identitynet(dtype, device):
    from diffusers import ControlNetModel
    return ControlNetModel.from_pretrained(REPO, subfolder=CN_SUB, torch_dtype=dtype).to(device)


def feed_face_tokens(controlnet, holder):
    """IdentityNet looks at the face tokens, not the prompt (as InstantID's own pipeline gives it): its forward is
    wrapped once; controlnet._iid_holder["tokens"] is set for each picture (None: the prompt goes through as usual)."""
    controlnet._iid_holder = holder
    if getattr(controlnet, "_iid_wrapped", False):
        return
    orig = controlnet.forward

    def forward(*a, encoder_hidden_states=None, **kw):
        tok = (getattr(controlnet, "_iid_holder", None) or {}).get("tokens")
        if tok is not None and encoder_hidden_states is not None:
            n = encoder_hidden_states.shape[0]
            encoder_hidden_states = (tok if tok.shape[0] == n else tok[-n:]).to(encoder_hidden_states.dtype)
        return orig(*a, encoder_hidden_states=encoder_hidden_states, **kw)

    controlnet.forward = forward
    controlnet._iid_wrapped = True


def id_embeds(torch, emb, cfg_on, device, dtype):
    """(2, 1, 1, 512) — "no face" zeros first when CFG is on — as ip_adapter_image_embeds for the Resampler."""
    ref = torch.from_numpy(np.asarray(emb, np.float32)).reshape(1, 1, 1, -1)
    if cfg_on:
        ref = torch.cat([torch.zeros_like(ref), ref])
    return ref.to(device=device, dtype=dtype)

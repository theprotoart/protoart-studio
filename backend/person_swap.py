"""🧍 Person swap (keeps the pose): the whole person (face, hair, clothes, build) from Picture 2 in place of the person
in Picture 1, in exactly their pose, with Picture 1's background, light and everything else untouched.

How (as in the "old person out, skeleton in" ComfyUI workflow):
  1. 🎭 SAM 3.1 finds the person from a few words ("person", "the man on the left"…) and gives their exact outline.
  2. The person is painted black (so the edit model can't copy their face, hair or clothes) and the coloured
     OpenPose skeleton (pose.py) is drawn on the black, so it still knows the pose.
  3. The picture reader (vlm.py, Qwen) describes the pose and the expression in words: a skeleton alone can't say
     that someone is smiling or looking down.
  4. The edit model draws the new person into the black shape; only that area is kept (the rest of the picture is
     the original, pixel for pixel).

SAM 3.1: Meta's weights under the SAM License (commercial use allowed; its terms ship with the download), run with
transformers' own Sam3Model (Apache-2.0). Nothing of SAM's code is part of the app; the weights download the first
time (~1.7 GB) from a pinned Hugging Face revision.
"""
import numpy as np
from pathlib import Path

SAM_REPO = "unsloth/sam3.1"  # SAM 3.1 in transformers' Sam3Model format (ungated; Meta's SAM License inside)
SAM_REVISION = "cd3538905f98152ba184d2791fc5aa5d06e2ae45"
SAM_FILES = ["config.json", "processor_config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
             "special_tokens_map.json", "vocab.json", "merges.txt", "LICENSE", "README.md"]
SAM_GB = 1.7
SAM_LICENCE = "SAM License (Meta): commercial use allowed; no military, weapons or surveillance use"

PROMPT = ("Fill the black silhouette in Picture 1 with the person from Picture 2: their face, hairstyle, their skin "
          "exactly as it is (its colours and any patches or markings), body shape and exactly their clothes and "
          "accessories. {marks}The coloured lines inside the silhouette are a pose "
          "skeleton: put the new person in exactly that pose, with the head, arms, hands and legs where the skeleton "
          "shows them. {how}Match Picture 1's lighting, colour, camera angle, perspective and focus so the person "
          "looks photographed there, with natural contact shadows. Keep everything outside the silhouette exactly as "
          "it is. No black areas and no coloured lines in the result.")



def read_marks(text):
    """🕶 The picture reader's 'marks' answer about the NEW person -> {"glasses": True/False/None, "glasses_look": str,
    "skin": str ("" = none seen)}, or None when it can't be read."""
    import re
    t = " ".join(str(text or "").split())
    g = re.search(r"glasses\s*:\s*(yes|no)\b[\s,;:-]*(.*?)(?=\bskin\s*:|$)", t, re.I)
    s = re.search(r"\bskin\s*:\s*(.*)$", t, re.I)
    if not g and not s:
        return None
    look = (g.group(2) if g else "").strip(" .,;-")
    skin = (s.group(1) if s else "").strip(" .,;-")
    if re.fullmatch(r"(none|no|nothing|n/?a|no (visible )?markings?)( visible| seen)?", skin, re.I):
        skin = ""
    return {"glasses": (g.group(1).lower() == "yes") if g else None, "glasses_look": look[:120], "skin": skin[:300]}


def marks_words(marks):
    """🕶 The face and skin sentence for a person swap. With the reader's answer it names only what the new person
    really has (glasses aren't even mentioned when they wear none: the word alone made models add them); without it,
    a general rule that still never mentions glasses."""
    if not marks:
        return ("Everything on their face and skin comes from Picture 2, in the same place, size and pattern: "
                "patches of lighter or darker skin, birthmarks, moles, freckles, scars, tattoos, makeup, piercings, "
                "facial hair, and the area around the eyes exactly as it is there. Don't even out or smooth the skin. ")
    w = []
    if marks.get("glasses") is True:
        look = marks.get("glasses_look") or ""
        w.append(f"They wear the same glasses as in Picture 2{' (' + look + ')' if look else ''}.")
    elif marks.get("glasses") is False:
        w.append("Their eyes are bare with nothing in front of them, exactly as in Picture 2.")
    if marks.get("skin"):
        w.append(f"Their skin markings come from Picture 2 in exactly the same pattern and places: {marks['skin']}. "
                 "Keep every patch and marking as it is, on the face, neck, arms and hands; don't even out, blend "
                 "or smooth the skin tone.")
    else:
        w.append("Their skin, makeup and facial hair come from Picture 2.")
    w.append("Nothing on the face comes from the original person.")
    return " ".join(w) + " "


def prompt_for(user_words="", how="", marks=None):
    """The edit's instruction: the swap, the new person's face and skin, the pose words from the picture reader,
    then anything the user added."""
    how = " ".join(str(how or "").split()).strip()
    if how:
        how = how.rstrip(".") + ". "
    p = PROMPT.format(marks=marks_words(marks), how=f"The pose and expression: {how}" if how else "")
    extra = " ".join(str(user_words or "").split()).strip()
    return f"{p} {extra}" if extra else p


class SamMasker:
    """SAM 3.1 text-prompted segmentation: masks(image, "person") -> [(score, bool mask H×W, (x1, y1, x2, y2))]."""

    def __init__(self, device="cpu", dtype=None, local_dir=None):
        import torch
        from transformers import Sam3Model, Sam3Processor
        self.torch = torch
        path = local_dir or download()
        self.processor = Sam3Processor.from_pretrained(path)
        self.device = device
        self.dtype = dtype or torch.float32
        self.model = Sam3Model.from_pretrained(path, dtype=self.dtype).to(device).eval()

    def masks(self, image, text="person", threshold=0.4):
        torch = self.torch
        image = image.convert("RGB")
        inputs = self.processor(images=image, text=text or "person", return_tensors="pt")
        inputs = {k: (v.to(self.device, self.dtype) if hasattr(v, "dtype") and v.dtype.is_floating_point else
                      v.to(self.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        with torch.inference_mode():
            out = self.model(**inputs)
        res = self.processor.post_process_instance_segmentation(
            out, threshold=threshold, mask_threshold=0.5, target_sizes=[(image.height, image.width)])[0]
        found = []
        for s, m, b in zip(res["scores"], res["masks"], res["boxes"]):
            mask = m.detach().to("cpu").numpy().astype(bool)
            if mask.any():
                found.append((float(s), mask, tuple(float(v) for v in b.detach().to("cpu").tolist())))
        return sorted(found, key=lambda f: -f[0])


def _remembered():
    """the folder SAM 3.1 was downloaded to (kept beside the app's settings: the Hugging Face cache can move, e.g. to a
    models drive, and the files would look missing from the other place) -> path or None"""
    try:
        import paths
        f = paths.HOME / "sam3.1_folder.txt"
        d = Path(f.read_text().strip()) if f.is_file() else None
        return str(d) if d and (d / "model.safetensors").is_file() and (d / "config.json").is_file() else None
    except Exception:  # noqa: BLE001
        return None


def _remember(folder):
    try:
        import paths
        (paths.HOME / "sam3.1_folder.txt").write_text(str(folder))
    except Exception:  # noqa: BLE001
        pass


def download(emit=None, allow_download=True):
    """SAM 3.1's files (the pinned revision only, the BF16 weights, not the other 3 GB of variants) -> local folder.
    Already on this Mac: no network at all (and no "Downloading" message)."""
    from huggingface_hub import snapshot_download
    have = _remembered()
    if have:
        return have
    try:
        d = snapshot_download(SAM_REPO, revision=SAM_REVISION, allow_patterns=SAM_FILES, local_files_only=True)
        if (Path(d) / "model.safetensors").is_file():
            _remember(d)
            return d
    except Exception:  # noqa: BLE001
        if not allow_download:
            raise
    if not allow_download:
        raise FileNotFoundError("SAM 3.1 isn't on this Mac yet")
    if emit:
        emit({"type": "status", "msg": f"Downloading SAM 3.1 (~{SAM_GB:.1f} GB, first time only)…"})
    d = snapshot_download(SAM_REPO, revision=SAM_REVISION, allow_patterns=SAM_FILES)
    _remember(d)
    return d


def downloaded():
    try:
        return bool(download(allow_download=False))
    except Exception:  # noqa: BLE001
        return False


def pick(found, hint=None):
    """The person to replace: of SAM's finds, the one covering most of a painted / boxed area (hint, bool H×W), else
    the biggest. -> bool mask or None"""
    if not found:
        return None
    if hint is not None and hint.any():
        best = max(found, key=lambda f: (np.logical_and(f[1], hint).sum() / max(1, f[1].sum()) + np.logical_and(f[1], hint).sum() / max(1, hint.sum())))
        if np.logical_and(best[1], hint).any():
            return best[1]
    return max(found, key=lambda f: f[1].sum())[1]


def grow(mask, image_size, frac=0.02):
    """A little room around the outline (hair wisps, a loose sleeve; the new person may be a bit bigger)"""
    import cv2
    r = max(3, int(round(min(image_size) * frac)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    out = cv2.dilate(mask.astype(np.uint8), k)
    # fill holes (the gap between an arm and the body stays the person's area too)
    cnts, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, 1, thickness=-1)
    return out.astype(bool)


def person_keypoints(people, mask):
    """Of pose.py's skeletons (OpenPose-18 points), the one lying in the mask -> [that one] or []"""
    best, best_in = None, 0
    h, w = mask.shape
    for person in people or []:
        pts = [(x, y) for x, y, s in person if s > 0.3]
        inside = sum(1 for x, y in pts if 0 <= int(y) < h and 0 <= int(x) < w and mask[int(y), int(x)])
        if pts and inside > best_in and inside >= max(2, len(pts) // 2):
            best, best_in = person, inside
    return [best] if best else []


def blackout(image, mask, people):
    """Picture 1 for the edit: the person's area black, their skeleton drawn on it -> PIL RGB"""
    import pose
    from PIL import Image
    arr = np.array(image.convert("RGB"))
    arr[mask] = 0
    if people:
        sk = np.array(pose.draw(people, image.width, image.height))
        lines = sk.any(axis=2) & mask
        arr[lines] = sk[lines]
    return Image.fromarray(arr)


def mask_image(mask):
    from PIL import Image
    return Image.fromarray((mask.astype(np.uint8) * 255), "L")

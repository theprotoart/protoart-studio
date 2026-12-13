"""🖌 FLUX.1 Fill, made to keep what it drew (engine._flux_fill_edit).

  * describe(): Fill is an inpainting model: it draws what the words DESCRIBE, it doesn't follow instructions. "change
    the jersey number to 34" is read as "the jersey number 34" (the result, in words); "add a red hat" as "a red hat".
  * grow(): the painted area made bigger by a few pixels (the 🖌 Grow slider), so a brush stroke that stopped short of
    the edge of a letter or a number still covers it.
  * paste_area(): where the new picture goes back over the original. The painted area, and also whatever the model
    clearly changed just around it and joined to it: a new "3" that spills past the paint is kept whole, so the result
    matches the live preview (before, only the painted pixels went back and the old "2" came back beside them).
Pure numpy / OpenCV.
"""
import re

import numpy as np

_ASK = re.compile(r"^\s*(?:please\s+)?(?:can you\s+|could you\s+)?"
                  r"(change|replace|turn|make|set|switch|swap|convert|update|edit)\s+(.+?)\s+(?:to|into|with|for)\s+(.+?)\s*[.!]?\s*$",
                  re.I)
_ADD = re.compile(r"^\s*(?:please\s+)?(add|put|draw|paint|give it|give (?:him|her|them))\s+(.+?)\s*[.!]?\s*$", re.I)
_MAKE = re.compile(r"^\s*(?:please\s+)?(make|turn)\s+(.+?)\s*[.!]?\s*$", re.I)


def describe(prompt):
    """An instruction -> the result in words (None when it already describes something, or can't be read)."""
    p = (prompt or "").strip()
    m = _ASK.match(p)
    if m:
        what, new = m.group(2).strip(), m.group(3).strip()
        what = re.sub(r"^(?:the|a|an|this|that|his|her|their|its)\s+", "", what, flags=re.I)
        if re.fullmatch(r"[\"“”'‘’]?[\w\s#.-]{1,12}[\"“”'‘’]?", new) and re.search(r"\d|[\"“”]", new):
            return f"the {what} {new.strip(chr(39))}, clearly printed".replace("  ", " ")  # (a number or a word: "the jersey number "34"")
        return f"{new} {what}" if len(new.split()) <= 2 and not re.search(r"\d", new) else new
    m = _ADD.match(p)
    if m and not re.match(r"^\s*(?:more|less)\b", m.group(2), re.I):
        return re.sub(r"\s+(?:to|on|onto|in)\s+(?:the|this)\s+(?:picture|photo|image)$", "", m.group(2), flags=re.I)
    m = _MAKE.match(p)
    if m:
        rest = re.sub(r"^(?:it|this|the (?:picture|photo|image))\s+", "", m.group(2), flags=re.I)
        words = rest.split()
        if 2 <= len(words) <= 5 and words[-1].isalpha():  # "the jacket red" -> "red jacket"
            thing = re.sub(r"^(?:the|a|an|his|her|their|its)\s+", "", " ".join(words[:-1]), flags=re.I)
            return f"{words[-1]} {thing}"
        return rest
    return None


def grow(mask, px):
    """mask: PIL 'L'. -> the painted area px pixels bigger all round (0: as it is)."""
    import cv2
    from PIL import Image
    px = int(px or 0)
    if px <= 0:
        return mask
    k = 2 * px + 1
    a = cv2.dilate(np.asarray(mask.convert("L")), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return Image.fromarray(a)


def paste_area(original, drawn, mask, soft=4):
    """original, drawn: PIL RGB of the same size; mask: PIL 'L' (the painted area). -> PIL 'L': where `drawn` goes back
    (softened edge). The painted area, plus parts the model clearly changed within a band around it that touch it."""
    import cv2
    from PIL import Image
    m = np.asarray(mask.convert("L")) > 24
    if not m.any():
        return mask.convert("L")
    h, w = m.shape
    side = max(h, w)
    a = cv2.GaussianBlur(np.asarray(original.convert("L")), (5, 5), 0).astype(np.int16)
    b = cv2.GaussianBlur(np.asarray(drawn.convert("L")), (5, 5), 0).astype(np.int16)
    ca = cv2.GaussianBlur(np.asarray(original.convert("RGB")), (5, 5), 0).astype(np.int16)
    cb = cv2.GaussianBlur(np.asarray(drawn.convert("RGB")), (5, 5), 0).astype(np.int16)
    diff = np.maximum(np.abs(a - b), np.abs(ca - cb).max(axis=2))
    reach = max(8, int(0.06 * side))
    band = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)) > 0
    changed = (diff > 40) & band
    k = max(3, int(0.006 * side)) | 1
    changed = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)) > 0
    both = (changed | m).astype(np.uint8)
    n, labels = cv2.connectedComponents(both, connectivity=8)
    if n > 1:
        touching = np.unique(labels[m])
        keep = np.isin(labels, touching[touching > 0])
    else:
        keep = m
    keep = cv2.dilate(keep.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    if soft:
        keep = cv2.GaussianBlur(keep, (0, 0), soft / 2)
    return Image.fromarray(keep)


def area_share(mask):
    """How much of the picture the painted area is (0..1)."""
    a = np.asarray(mask.convert("L")) > 24
    return float(a.mean()) if a.size else 0.0

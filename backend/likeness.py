"""🎯 Likeness: how close a face is to the faces a character LoRA was trained on (ArcFace identities, normalised).

ArcFace's cosine for two photos of the same person is usually 0.4-0.8, for different people under 0.25. The score
maps 0.15 -> 0 and 0.65 -> 100, so "about the same person" reads as 70+ and a stranger as near 0."""
import numpy as np

LOW, HIGH = 0.15, 0.65


def score(refs, emb):
    """refs: the training faces' identities; emb: the sample's (None: no face) -> {"score", "cosine"}."""
    if emb is None:
        return {"score": None, "cosine": None}
    centre = np.mean(np.stack(refs), axis=0)
    centre = centre / (np.linalg.norm(centre) + 1e-8)
    e = np.asarray(emb, np.float32)
    e = e / (np.linalg.norm(e) + 1e-8)
    cos = float(np.dot(centre, e))
    return {"score": int(round(100 * min(1.0, max(0.0, (cos - LOW) / (HIGH - LOW))))), "cosine": round(cos, 3)}

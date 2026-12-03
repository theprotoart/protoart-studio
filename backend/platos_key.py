"""🧪 Plato's Key (Hazy Research, "Plato's Key", 25 Nov 2026; MIT reimplementations awdemos/platos-key and
apalkk/platos-key-link): one model's hidden states become another's with one rotation and one scale,
    ẑ_B = μ_B + s · R (z_A − μ_A),   R = U Vᵀ from the SVD U Σ Vᵀ = Z̃_Bᵀ Z̃_A,   s = ‖Z̃_B‖_F / ‖Z̃_A‖_F
fitted once on states of the same tokens in both models (no training).

Here it's a test: can a small Qwen3-VL prompt reader stand in for MiniMax-H3's 32B one? Next to the rotation, a plain
least-squares linear map (ridge) is fitted as a yardstick. Everything is numpy and works from running sums, so the
states never have to fit in memory at once."""
import numpy as np


class Sums:
    """Running sums over paired rows a (donor, dA) and b (recipient, dB) — all a fit needs."""

    def __init__(self, da, db, gram=True):
        self.n = 0
        self.sa, self.sb = np.zeros(da), np.zeros(db)
        self.qa = self.qb = 0.0  # Σ‖a‖², Σ‖b‖²
        self.ba = np.zeros((db, da))  # Σ b aᵀ
        self.aa = np.zeros((da, da)) if gram else None  # Σ a aᵀ (for the least-squares map)

    def add(self, a, b):
        a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
        if a.shape[0] != b.shape[0]:
            raise ValueError(f"{a.shape[0]} donor rows but {b.shape[0]} recipient rows: the tokens must match")
        self.n += a.shape[0]
        self.sa += a.sum(0)
        self.sb += b.sum(0)
        self.qa += float((a * a).sum())
        self.qb += float((b * b).sum())
        self.ba += b.T @ a
        if self.aa is not None:
            self.aa += a.T @ a
        return self


def fit_rotation(s):
    """Plato's Key: centre, orthogonal Procrustes rotation (dB × dA, semi-orthogonal when the sizes differ), one scale."""
    ma, mb = s.sa / s.n, s.sb / s.n
    cross = s.ba - s.n * np.outer(mb, ma)  # Z̃_Bᵀ Z̃_A
    u, _, vt = np.linalg.svd(cross, full_matrices=False)
    rot = u @ vt
    fa = s.qa - s.n * float(ma @ ma)
    fb = s.qb - s.n * float(mb @ mb)
    scale = float(np.sqrt(max(fb, 0.0) / max(fa, 1e-30)))
    return {"kind": "rotation", "ma": ma, "mb": mb, "w": rot * scale}


def fit_linear(s, ridge=1e-3):
    """The yardstick: the best linear map in the least-squares sense (ridge-regularised), ẑ_B = μ_B + W (z_A − μ_A)."""
    ma, mb = s.sa / s.n, s.sb / s.n
    caa = s.aa - s.n * np.outer(ma, ma)
    cba = s.ba - s.n * np.outer(mb, ma)
    lam = ridge * np.trace(caa) / caa.shape[0]
    w = np.linalg.solve(caa + lam * np.eye(caa.shape[0]), cba.T).T  # (dB × dA)
    return {"kind": "linear", "ma": ma, "mb": mb, "w": w}


def apply(m, a):
    a = np.asarray(a, np.float64)
    return m["mb"] + (a - m["ma"]) @ m["w"].T


def score(m, a, b):
    """How close the mapped states are to the real ones on rows the map wasn't fitted on: mean cosine similarity
    (of the centred rows) and R² (share of the recipient's variation explained)."""
    b = np.asarray(b, np.float64)
    p = apply(m, a)
    bc, pc = b - m["mb"], p - m["mb"]
    cos = (bc * pc).sum(1) / (np.linalg.norm(bc, axis=1) * np.linalg.norm(pc, axis=1) + 1e-12)
    r2 = 1.0 - float(((b - p) ** 2).sum()) / max(float((bc ** 2).sum()), 1e-30)
    return {"cos": float(cos.mean()), "r2": r2}


def save(path, m, **extra):
    np.savez(path, kind=m["kind"], ma=m["ma"].astype(np.float32), mb=m["mb"].astype(np.float32),
             w=m["w"].astype(np.float32), **{k: np.asarray(v) for k, v in extra.items()})


def load(path):
    z = np.load(path, allow_pickle=False)
    return {"kind": str(z["kind"]), "ma": z["ma"].astype(np.float64), "mb": z["mb"].astype(np.float64),
            "w": z["w"].astype(np.float64), **{k: z[k] for k in z.files if k not in ("kind", "ma", "mb", "w")}}

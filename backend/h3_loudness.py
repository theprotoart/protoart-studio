"""🔊 One loudness for every 🎬 video clip.

MiniMax-H3 makes the sound together with the picture, and how loud it comes out is whatever the model lands on for
that clip: one clip can play several decibels quieter or louder than the next (Phosphene measured +5.5 to -3.1 LU
between settings on the same prompt and seed). After the sound is decoded, this measures its loudness the way
broadcasters do (ITU-R BS.1770: K-weighting, 400 ms blocks, the -70 LUFS and -10 LU gates) and sets it to one target
with a plain gain: no compression. The gain is held back where it would push the loudest sample past the ceiling.

Left as made: near silence (an ambience or a quiet shot is quiet on purpose; lifting it only lifts hiss) and clips
already within half a decibel of the target.

The idea, target and limits follow Phosphene's h3_loudness.py (MIT, github.com/mrbizarro/phosphene); this is the
app's own numpy version, on the decoded sound before it's written (no extra encode).
"""
import math

import numpy as np

TARGET_LUFS = -16.0
CEILING_DBFS = -1.5       # the loudest sample after the gain
SILENT_BELOW_LUFS = -40.0
TOLERANCE_LU = 0.5
MAX_BOOST_DB = 18.0
MAX_CUT_DB = 18.0


def _biquad(b, a, x):
    """One second-order filter over each channel (scipy when it's there; numpy otherwise)."""
    b, a = np.asarray(b, np.float64) / a[0], np.asarray(a, np.float64) / a[0]
    try:
        from scipy.signal import lfilter
        return lfilter(b, a, x, axis=-1)
    except Exception:  # noqa: BLE001
        y = np.zeros_like(x, dtype=np.float64)
        for c in range(x.shape[0]):
            x1 = x2 = y1 = y2 = 0.0
            xc, yc = x[c].astype(np.float64), y[c]
            b0, b1, b2, a1, a2 = b[0], b[1], b[2], a[1], a[2]
            for i in range(xc.shape[0]):
                v = b0 * xc[i] + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
                x2, x1, y2, y1 = x1, xc[i], y1, v
                yc[i] = v
        return y


def k_weight(x, rate):
    """BS.1770's K-weighting (a high shelf, then a high pass) for any sample rate."""
    q, fc, gain = 1 / math.sqrt(2), 1500.0, 4.0  # the shelf
    big_a, w0 = 10 ** (gain / 40), 2 * math.pi * fc / rate
    cw, sa = math.cos(w0), 2 * math.sqrt(big_a) * math.sin(w0) / (2 * q)
    b = [big_a * ((big_a + 1) + (big_a - 1) * cw + sa), -2 * big_a * ((big_a - 1) + (big_a + 1) * cw),
         big_a * ((big_a + 1) + (big_a - 1) * cw - sa)]
    a = [(big_a + 1) - (big_a - 1) * cw + sa, 2 * ((big_a - 1) - (big_a + 1) * cw), (big_a + 1) - (big_a - 1) * cw - sa]
    y = _biquad(b, a, x)
    q, fc = 0.5, 38.0  # the high pass
    w0 = 2 * math.pi * fc / rate
    alpha, cw = math.sin(w0) / (2 * q), math.cos(w0)
    return _biquad([1, -2, 1], [1 + alpha, -2 * cw, 1 - alpha], y)


def loudness(stereo, rate):
    """Integrated loudness in LUFS of (channels, samples) in [-1, 1]; -inf for silence or under 0.4 s."""
    x = np.atleast_2d(np.asarray(stereo, np.float64))
    block, hop = int(0.4 * rate), int(0.1 * rate)
    if x.shape[1] < block:
        return float("-inf")
    y = k_weight(x, rate) ** 2
    c = np.concatenate([[0.0], np.cumsum(y.sum(0))])
    starts = np.arange(0, x.shape[1] - block + 1, hop)
    z = (c[starts + block] - c[starts]) / block  # mean square per block, channels summed (weights 1)
    with np.errstate(divide="ignore"):
        lk = -0.691 + 10 * np.log10(z)
    z = z[lk > -70]
    if not len(z):
        return float("-inf")
    rel = -0.691 + 10 * math.log10(z.mean()) - 10
    with np.errstate(divide="ignore"):
        z = z[-0.691 + 10 * np.log10(z) > rel]
    return float(-0.691 + 10 * math.log10(z.mean())) if len(z) else float("-inf")


def level(stereo, rate, target=TARGET_LUFS):
    """-> (the sound at the target loudness, {"lufs", "gain_db", "after", "action"})."""
    x = np.asarray(stereo, np.float32)
    lufs = loudness(x, rate)
    info = {"lufs": None if math.isinf(lufs) else round(lufs, 1), "gain_db": 0.0, "action": "kept"}
    if math.isinf(lufs) or lufs < SILENT_BELOW_LUFS:
        info["action"] = "quiet on purpose: kept"
        return x, info
    gain = max(-MAX_CUT_DB, min(MAX_BOOST_DB, target - lufs))
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 0:
        gain = min(gain, CEILING_DBFS - 20 * math.log10(peak))  # never past the ceiling (no limiter: a plain gain)
    if abs(gain) < TOLERANCE_LU:
        return x, info
    out = (x * np.float32(10 ** (gain / 20))).astype(np.float32)
    info.update(gain_db=round(gain, 1), after=round(lufs + gain, 1), action="levelled")
    return out, info

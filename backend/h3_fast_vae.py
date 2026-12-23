"""🎬 Other video decoders for MiniMax H3 (the last stage of a clip: latents → frames), on Macs with 16 GB+.

⚡ Faster: NVIDIA's Sol-H3-VAE (Efficient-Large-Model/Sol-H3-VAE; code Apache-2.0, weights distilled from the
   MiniMax-H3 VAE under the MiniMax H3 Community License): a 24-layer decoder close to the stock 36-layer one.
✨ Crisp: indhic-ai's MiniMax-H3 CrispVAE (Sol fine-tuned with a clip-wide content anchor and a detail head; weights a
   MiniMax H3 Model Derivative under the MiniMax H3 Community License): crisper skin, hair and fabric, not closer to stock.

Both run with the CrispVAE authors' plain-PyTorch decoder (dheeai/ComfyUI-H3-CrispVAE, crispvae.py, which loads Sol's
file as well). That code is GPL-3.0, so it is never shipped with the app: it is downloaded on this Mac the first time,
pinned to a commit and checked by SHA-256 (with its LICENSE beside it), and run in a separate process
(h3_fast_vae_run.py) on the Mac's GPU. The weights are downloaded the same way, pinned to the commit they were first
fetched at (recorded in ~/.protoartstudio/h3_fast_vae.json), never re-hosted. The audio decoder is unchanged.
"""
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import h3_engine
import paths

CODE = {"repo": "dheeai/ComfyUI-H3-CrispVAE", "commit": "c9650886b64bee3e5005bb4636ef1526f20c8f45",
        "files": {"crispvae.py": "ee1424268a508825d038f9038372722a859f18a86f5b19108610f25de6d93e6e",
                  "LICENSE": "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986"}}
DECODERS = {
    "sol": {"label": "⚡ Faster (Sol-H3-VAE)", "repo": "Efficient-Large-Model/Sol-H3-VAE", "file": "sol_h3_vae.safetensors",
            "gb": 3.3, "by": "NVIDIA (Efficient-Large-Model)"},
    "crisp": {"label": "✨ Crisp (CrispVAE)", "repo": "indhic-ai/MiniMax-H3-CrispVAE",
              "file": "minimax_h3_crispvae_int8_convrot.safetensors", "bytes": 1671838006, "gb": 1.7, "by": "indhic-ai"},
}
MIN_RAM = 16  # the decoder (~3.3 GB in bf16) and a whole clip's tokens at once


class DecoderError(Exception):
    pass


def folder():
    return paths.HOME / "h3-fast-vae"


def code_dir():
    return folder() / "code"


def _record_file():
    return paths.HOME / "h3_fast_vae.json"


def _record():
    try:
        return json.loads(_record_file().read_text())
    except (OSError, ValueError):
        return {}


def weights(kind):
    return folder() / kind / DECODERS[kind]["file"]


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(16 << 20), b""):
            h.update(b)
    return h.hexdigest()


def code_ready():
    d = code_dir()
    try:
        return all((d / n).exists() and _sha(d / n) == s for n, s in CODE["files"].items())
    except OSError:
        return False


def ready(kind):
    if kind not in DECODERS or not code_ready():
        return False
    w = weights(kind)
    rec = _record().get(kind) or {}
    return w.exists() and rec.get("bytes") == w.stat().st_size


def status(ram_gb=None):
    import os
    if ram_gb is None:
        try:
            ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
        except (ValueError, OSError, AttributeError):
            ram_gb = 0
    ram = ram_gb
    return {"min_ram": MIN_RAM, "fits": ram >= MIN_RAM, "code_ready": code_ready(),
            "decoders": {k: {"label": d["label"], "ready": ready(k), "gb": d["gb"]} for k, d in DECODERS.items()}}


def _download_code():
    d = code_dir()
    d.mkdir(parents=True, exist_ok=True)
    for name, sha in CODE["files"].items():
        dest = d / name
        if dest.exists() and _sha(dest) == sha:
            continue
        url = f"https://raw.githubusercontent.com/{CODE['repo']}/{CODE['commit']}/{name}"
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ProtoartStudio"}), timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise DecoderError(f"The decoder code ({name}) didn't match its checksum, so it isn't used.")
        dest.write_bytes(data)


def _probe(repo, revision, file):
    """(size, commit) of a Hugging Face file, from a 1-byte request."""
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{file}"
    req = urllib.request.Request(url, headers={"User-Agent": "ProtoartStudio", "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        size = int((r.headers.get("Content-Range") or "/0").rsplit("/", 1)[-1] or 0)
        commit = r.headers.get("X-Repo-Commit") or ""
    return size, commit


def download(kind, on_event=lambda ev: None, cancel_event=None):
    """The decoder code (once) and this decoder's weights, resumable; the commit they came from is recorded."""
    if kind not in DECODERS:
        raise DecoderError(f"Unknown video decoder: {kind}")
    if not h3_engine.licence_accepted() and not _video_licence():
        raise DecoderError("Accept the MiniMax H3 Community License first (🎬 Video).")
    _download_code()
    if ready(kind):
        return
    d, rec = DECODERS[kind], _record()
    pin = (rec.get(kind) or {}).get("commit") or "main"
    size, commit = _probe(d["repo"], pin, d["file"])
    commit = commit if len(commit) == 40 else pin
    if d.get("bytes") and size != d["bytes"]:
        raise DecoderError(f"{d['label']}: the file on Hugging Face isn't the one this app knows ({size} bytes); "
                           "it isn't used.")
    if size < 100e6:
        raise DecoderError(f"Couldn't find the size of {d['file']}; try again later.")
    dest = weights(kind)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if h3_engine.free_gb(dest.parent) < size / 2**30 + 1:
        raise DecoderError(f"{d['label']} needs about {size / 1e9:.1f} GB free on {dest.parent}.")
    got, last = [0], [0.0]

    def tick(n):
        got[0] += n
        if time.time() - last[0] > 1.5:
            last[0] = time.time()
            on_event({"type": "download", "done": got[0], "total": size})

    url = f"https://huggingface.co/{d['repo']}/resolve/{commit}/{d['file']}"
    h3_engine._fetch(url, dest, size, tick, cancel_event)
    rec[kind] = {"commit": commit, "bytes": size, "sha256": _sha(dest), "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    _record_file().write_text(json.dumps(rec, indent=1))
    on_event({"type": "download", "done": size, "total": size})


def _video_licence():
    try:
        import h3_video_engine
        return h3_video_engine.licence_accepted()
    except Exception:  # noqa: BLE001
        return False


def request(kind):
    """What the video worker's last stage needs to decode with this decoder (None: the stock decoder)."""
    if not kind or kind not in DECODERS:
        return None
    if not ready(kind):
        raise DecoderError(f"{DECODERS[kind]['label']} isn't on this Mac yet.")
    return {"kind": kind, "code": str(code_dir()), "weights": str(weights(kind)),
            "runner": str(Path(__file__).resolve().parent / "h3_fast_vae_run.py")}

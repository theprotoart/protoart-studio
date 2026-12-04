"""⚡ H3-Tiny for 🎬 Video (test stage): MiniMax-H3 pruned to 17B / 42 blocks, the few-step file (6 steps, no LoRA).

H3-Tiny is by fuyi25 (github.com/fuyi25/minimax-h3-tiny, code Apache-2.0; not affiliated with MiniMax). Its weights
are Model Derivatives of MiniMax H3 under the MiniMax H3 Community License, the licence the Video tab already asks
for, so nothing is downloaded before it's accepted there. Its ComfyUI files use Comfy-Org's keys and INT8 ConvRot
format; h3_video.denoise reads them (42 blocks, few-step modulation).

The file is found from the repository's listing (Hugging Face API) and pinned to that revision: name, size and
revision go in h3-tiny/file.json beside it, so the size check and later runs work offline.

  python h3_tiny.py licence           exit 0 if the MiniMax H3 licence is accepted (else says what it is, exit 3)
  python h3_tiny.py accept            records that the person accepted it (the test script asks first)
  python h3_tiny.py download          the file, resumable (prints progress lines)
  python h3_tiny.py four <python>     its 4-bit copy (h3_worker.py convert, as for the video model)
  python h3_tiny.py dit               prints the file to draw with (the 4-bit copy when made)"""
import json
import sys
import time
import urllib.request
from pathlib import Path

import h3_engine
import h3_video_engine as hve
import paths

REPO = "H3-Tiny/MiniMax-H3-Tiny-ComfyUI"
STEPS = 6  # the few-step file's default (4 or more work)
FOUR_RATIO = 0.6  # the 4-bit copy is ~0.6x the INT8 file (21 GB -> 12.6 GB for the video model)


class TinyError(Exception):
    pass


def folder():
    return paths.hub_cache() / "h3-tiny"


def pick(listing):
    """The few-step INT8 file from a Hugging Face tree listing -> {"path", "size"}."""
    found = []
    for e in listing:
        p = str(e.get("path", ""))
        low = Path(p).name.lower()
        if e.get("type", "file") != "file" or not low.endswith(".safetensors"):
            continue
        if "fewstep" in low and "int8" in low:
            size = (e.get("lfs") or {}).get("size") or e.get("size")
            if size:
                found.append({"path": p, "size": int(size)})
    if not found:
        raise TinyError(f"Couldn't find H3-Tiny's few-step INT8 file in {REPO}: it may have been renamed. Tell Claude.")
    found.sort(key=lambda f: ("14b" not in f["path"].lower(), f["path"]))  # the 14B few-step, once it's out, else 17B
    return found[0]


def _get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "ProtoartStudio"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def listing():
    """(revision, file entries) of the repository, from the Hugging Face API."""
    sha = _get_json(f"https://huggingface.co/api/models/{REPO}")["sha"]
    return sha, _get_json(f"https://huggingface.co/api/models/{REPO}/tree/{sha}?recursive=true")


def info():
    try:
        return json.loads((folder() / "file.json").read_text())
    except (OSError, ValueError):
        return None


def dit():
    i = info()
    return folder() / Path(i["path"]).name if i else None


def ready():
    i = info()
    try:
        return bool(i) and dit().stat().st_size == i["size"]
    except OSError:
        return False


def download(on_event=lambda ev: None, cancel_event=None):
    if not hve.licence_accepted():
        raise TinyError(f"Accept the {hve.LICENCE_NAME} first (the card at the top of the Video tab).")
    if ready():
        return dit()
    i = info()
    if not i:
        sha, entries = listing()
        i = {**pick(entries), "revision": sha, "repo": REPO, "at": time.time()}
        folder().mkdir(parents=True, exist_ok=True)
        (folder() / "file.json").write_text(json.dumps(i, indent=1))
    have = (dit().with_name(dit().name + ".part")).stat().st_size if dit().with_name(dit().name + ".part").exists() else 0
    if h3_engine.free_gb(folder()) < (i["size"] - have) / 2**30 + 2:
        raise TinyError(f"H3-Tiny needs about {(i['size'] - have) / 1e9:.0f} GB free on {folder().parent}; only "
                        f"{h3_engine.free_gb(folder()):.0f} GB is free.")
    got, last = [have], [0.0]

    def tick(n):
        got[0] += n
        if time.time() - last[0] > 1.5:
            last[0] = time.time()
            on_event({"type": "download", "done": got[0], "total": i["size"]})

    url = f"https://huggingface.co/{REPO}/resolve/{i['revision']}/{i['path']}"
    h3_engine._fetch(url, dit(), i["size"], tick, cancel_event)
    on_event({"type": "download", "done": i["size"], "total": i["size"]})
    return dit()


def four_path():
    """The 4-bit copy: this Mac's drive if 8 GB stay free after it (an existing copy wins), else beside the download."""
    spots = [paths.HOME / "h3-tiny-4bit" / "dit-4bit.safetensors", folder() / "dit-4bit.safetensors"]
    for p in spots:
        if p.exists():
            return p
    need = (info() or {}).get("size", 17e9) * FOUR_RATIO / 2**30
    probe = spots[0].parent if spots[0].parent.exists() else spots[0].parent.parent
    return spots[0] if h3_engine.free_gb(probe) >= need + 2 + 8 else spots[1]


def make_four(python, on_event=lambda ev: None, cancel_event=None):
    if not ready():
        raise TinyError("Download H3-Tiny first.")
    dst = four_path()
    if dst.exists():
        return dst
    need = info()["size"] * FOUR_RATIO / 2**30 + 2
    if h3_engine.free_gb(dst.parent) < need:
        raise TinyError(f"The 4-bit copy needs about {need:.0f} GB free on {dst.parent}; only "
                        f"{h3_engine.free_gb(dst.parent):.0f} GB is free.")
    dst.parent.mkdir(parents=True, exist_ok=True)
    h3_engine._run(python, ["convert", dit(), dst],
                   lambda ev: ev.get("type") == "progress" and on_event(
                       {"type": "convert", "done": ev["done"], "total": ev["total"]}), cancel_event)
    return dst


def best():
    """The file to draw with: the 4-bit copy when it's made, else the INT8 download."""
    p = four_path()
    return p if p.exists() else dit()


def _cli(argv):
    def show(ev):
        print(json.dumps(ev), flush=True)

    if argv[:1] == ["licence"]:  # exit 0 when accepted; else what it is, exit 3
        if not hve.licence_accepted():
            print(f"H3-Tiny's weights are a derivative of MiniMax H3, under the {hve.LICENCE_NAME}:\n  {hve.LICENCE_URL}\n"
                  f"It has a territorial scope and an acceptable-use policy: read it before accepting. It's the same "
                  f"licence the Video tab asks for, and accepting here counts there too (withdraw it there any time).")
            raise SystemExit(3)
    elif argv[:1] == ["accept"]:  # the person typed y in the test script
        hve.accept_licence(True)
        print("Accepted.")
    elif argv[:1] == ["download"]:
        print(json.dumps({"type": "file", "path": str(download(show))}), flush=True)
    elif argv[:1] == ["four"]:
        print(json.dumps({"type": "file", "path": str(make_four(argv[1], show))}), flush=True)
    elif argv[:1] == ["dit"]:
        if not ready():
            raise SystemExit("H3-Tiny isn't downloaded yet")
        print(best())
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    try:
        _cli(sys.argv[1:])
    except (TinyError, hve.VideoError, h3_engine.H3Error) as e:
        raise SystemExit(str(e))

"""⭐ My chains: Chain layouts you saved (your own, and ComfyUI workflows you opened), kept on this Mac in
~/.protoartstudio/chains/<name>.json and listed in Chain → 📚 Templates → ⭐ My chains."""
import json
import os
import re
import time
from pathlib import Path

MAX_BYTES = 2_000_000


def folder():
    import paths
    return Path(paths.HOME) / "chains"


def clean_name(name):
    n = re.sub(r"[^\w\-\s().,&+']+", " ", str(name or "")).strip()
    n = re.sub(r"\s+", " ", n)[:80].strip(" .")
    return n or "My chain"


def _file(name):
    return folder() / (clean_name(name) + ".json")


def _check(chain):
    if not isinstance(chain, dict) or chain.get("kind") != "protoart_chain" or not isinstance(chain.get("nodes"), list) \
            or not isinstance(chain.get("links"), list):
        raise ValueError("That isn't a chain.")
    if not chain["nodes"]:
        raise ValueError("The chain has no steps to save.")
    text = json.dumps(chain)
    if len(text) > MAX_BYTES:
        raise ValueError("That chain is too big to save.")
    return text


def save(name, chain, source=""):
    """-> {"name"} (an existing chain of the same name is replaced)."""
    chain = dict(chain, name=clean_name(name), saved=time.time(), source=str(source or "")[:200])
    text = _check(chain)
    folder().mkdir(parents=True, exist_ok=True)
    f = _file(name)
    part = f.with_suffix(".part")
    part.write_text(text)
    os.replace(part, f)
    return {"name": clean_name(name)}


def listing():
    out = []
    d = folder()
    if not d.is_dir():
        return out
    for f in d.glob("*.json"):
        try:
            j = json.loads(f.read_text())
            out.append({"name": f.stem, "saved": j.get("saved") or f.stat().st_mtime, "steps": len(j.get("nodes") or []),
                        "source": j.get("source") or ""})
        except (OSError, ValueError):
            continue
    return sorted(out, key=lambda x: -x["saved"])


def get(name):
    f = _file(name)
    if not f.is_file():
        raise ValueError(f"“{clean_name(name)}” isn't in My chains any more.")
    j = json.loads(f.read_text())
    _check(j)
    return j


def delete(name):
    f = _file(name)
    if f.is_file() and f.parent == folder():
        f.unlink()
    return {"deleted": clean_name(name)}


def rename(name, new):
    """-> {"name"}: the chain kept under a new name (a chain already called that isn't overwritten)."""
    src, new_name = _file(name), clean_name(new)
    if not src.is_file() or src.parent != folder():
        raise ValueError(f"“{clean_name(name)}” isn't in My chains any more.")
    if new_name == clean_name(name):
        return {"name": new_name}
    dst = _file(new_name)
    if dst.exists():
        raise ValueError(f"There's already a chain called “{new_name}”: pick another name.")
    j = json.loads(src.read_text())
    j["name"] = new_name
    part = dst.with_suffix(".part")
    part.write_text(json.dumps(j))
    os.replace(part, dst)
    src.unlink()
    return {"name": new_name}


def duplicate(name):
    """-> {"name"}: a copy (“… copy”, “… copy 2”…)."""
    j = get(name)
    base = clean_name(name) + " copy"
    new, k = base, 2
    while _file(new).exists():
        new, k = f"{base} {k}", k + 1
    return save(new, j, j.get("source", ""))

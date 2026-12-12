"""✔ Download check: is every file of a downloaded model exactly what Hugging Face published?

Hugging Face's download cache names each file by its own fingerprint: a large (LFS) file is kept as
``blobs/<sha256 of the file>``, a small one as ``blobs/<git sha1 of the file>``. So a model's files can be checked
offline, with nothing to ask the internet: work out each file's fingerprint and compare it with its name. A broken
download (a dropped connection, a full disk, a bad sector) or a file that was swapped is found before it's loaded.

A file that passed is remembered (by its size and modified time) so it isn't read again. Nothing is changed or deleted
here: ``mark_damaged`` only renames a damaged file (``<name>.damaged``) when you press ⟲ Download again, so the
download replaces it, and ``drop_damaged`` removes those renamed copies once the new file has passed.
"""
import hashlib
import json
import os
import re
import time
from pathlib import Path

import paths

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SHA1 = re.compile(r"^[0-9a-f]{40}$")
CHUNK = 8 << 20


def _record_path():
    return paths.HOME / "verified.json"


def _load():
    try:
        return json.loads(_record_path().read_text())
    except Exception:
        return {}


def _save(rec):
    try:
        p = _record_path()
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(p)
    except Exception as e:
        print("[verify] couldn't save the record:", e, flush=True)


def repo_dir(repo, cache=None):
    """The cache folder of a Hugging Face model repo (models--org--name)."""
    return Path(cache or paths.hub_cache()) / ("models--" + str(repo).replace("/", "--"))


def fingerprint(path, kind, cancelled=lambda: False, on_bytes=None):
    """sha256 of the file (kind "sha256"), or its git blob sha1 (kind "sha1": sha1 of b"blob <size>\\0" + the file)."""
    size = os.path.getsize(path)
    h = hashlib.sha256() if kind == "sha256" else hashlib.sha1(b"blob %d\0" % size)
    with open(path, "rb") as f:
        while True:
            if cancelled():
                raise InterruptedError("cancelled")
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
            if on_bytes:
                on_bytes(len(b))
    return h.hexdigest()


def _names_by_blob(rdir):
    """blob name -> the file names (in snapshots/) that point to it, for the message."""
    out = {}
    snaps = rdir / "snapshots"
    if not snaps.is_dir():
        return out
    for root, _dirs, files in os.walk(snaps):
        for f in files:
            p = Path(root) / f
            try:
                if p.is_symlink():
                    out.setdefault(Path(os.readlink(p)).name, set()).add(str(p.relative_to(snaps)).split(os.sep, 1)[-1])
            except OSError:
                pass
    return {k: sorted(v) for k, v in out.items()}


def blobs(repo, cache=None):
    """The checkable files of a repo: [(path, kind)] (kind "sha256" or "sha1"); others (no fingerprint name) are skipped."""
    bdir = repo_dir(repo, cache) / "blobs"
    if not bdir.is_dir():
        return []
    out = []
    for p in sorted(bdir.iterdir()):
        if not p.is_file() or p.suffix in (".incomplete", ".lock", ".damaged"):
            continue
        kind = "sha256" if _SHA256.match(p.name) else "sha1" if _SHA1.match(p.name) else None
        if kind:
            out.append((p, kind))
    return out


def check_repos(repos, cancelled=lambda: False, on_progress=None, cache=None, force=False):
    """Check every file of these repos. Returns {"checked": n, "skipped": n (already checked), "bytes": total read,
    "bad": [{"repo", "blob", "files", "size"}], "none": True when there was nothing that could be checked}."""
    rec = _load()
    todo, skipped, total = [], 0, 0
    for repo in dict.fromkeys(r for r in repos if r):
        for p, kind in blobs(repo, cache):
            st = p.stat()
            key = str(p)
            if not force and rec.get(key) == [st.st_size, int(st.st_mtime)]:
                skipped += 1
                continue
            todo.append((repo, p, kind, st))
            total += st.st_size
    got = [0]
    last = [0.0]

    def tick(n):
        got[0] += n
        if on_progress and time.time() - last[0] > 1.0:
            last[0] = time.time()
            on_progress(got[0], total)

    bad = []
    names = {}
    for repo, p, kind, st in todo:
        if fingerprint(p, kind, cancelled, tick) == p.name:
            rec[str(p)] = [st.st_size, int(st.st_mtime)]
        else:
            rec.pop(str(p), None)
            if repo not in names:
                names[repo] = _names_by_blob(repo_dir(repo, cache))
            bad.append({"repo": repo, "blob": str(p), "files": names[repo].get(p.name, [p.name]), "size": st.st_size})
        _save(rec)  # (after each file: a long check that's stopped keeps what it learned)
    if on_progress:
        on_progress(total, total)
    return {"checked": len(todo), "skipped": skipped, "bytes": total, "bad": bad,
            "none": not todo and not skipped}


def mark_damaged(blob_paths):
    """⟲ Download again: rename each damaged file to <name>.damaged, so the download sees it's missing and fetches it
    again (its file names in snapshots/ point to the old name). Only files named by a fingerprint in a blobs folder of
    the download cache are touched."""
    cache = os.path.realpath(str(paths.hub_cache()))
    done = []
    for b in blob_paths:
        p = Path(b)
        real = os.path.realpath(str(p))
        if (p.parent.name != "blobs" or not real.startswith(cache + os.sep)
                or not (_SHA256.match(p.name) or _SHA1.match(p.name)) or not p.is_file()):
            continue
        p.replace(p.with_name(p.name + ".damaged"))
        done.append(str(p))
    rec = _load()
    for d in done:
        rec.pop(d, None)
    _save(rec)
    return done


def drop_damaged(repos, cache=None):
    """After the new download passed: remove the renamed damaged copies (<name>.damaged) of these repos."""
    freed = 0
    for repo in repos:
        bdir = repo_dir(repo, cache) / "blobs"
        if not bdir.is_dir():
            continue
        for p in bdir.glob("*.damaged"):
            try:
                freed += p.stat().st_size
                p.unlink()
            except OSError:
                pass
    return freed

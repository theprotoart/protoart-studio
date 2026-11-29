"""🧩 Protoart add-ons: small tools other people write, installed from a GitHub or Codeberg link (Models → 📥 Add from link) and
shown as cards in Tools. Format: docs/ADDONS.md. An add-on is a folder with protoart-addon.json:

  {"id": "pixel-art", "name": "Pixel art", "version": "1.0.0", "author": "…", "description": "…", "licence": "MIT",
   "entry": "addon.py", "requirements": ["pillow==11.0.0"], "network": false,
   "inputs": [{"id": "image", "type": "image", "label": "Picture"},
              {"id": "size", "type": "number", "label": "Pixel size", "min": 2, "max": 64, "step": 1, "default": 8},
              {"id": "palette", "type": "choice", "label": "Colours", "options": ["16", "32", "64"], "default": "32"},
              {"id": "note", "type": "text", "label": "…"}, {"id": "dither", "type": "toggle", "label": "…"}]}

entry defines run(inputs, ctx) -> {"images": [paths in ctx.out_dir], "text": "…"}; ctx.progress(0..1, "message").

Safety: installed at one exact commit (what you saw is what runs), into ~/.protoartstudio/addons/<id>, with its own
Python (its packages can't break the app), and run under macOS's sandbox: no internet (unless it says it needs it,
shown before you install) and no writing outside its own folders. Removing it deletes only its folder.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import paths

MANIFEST = "protoart-addon.json"
MAX_MB = 200
TYPES = ("image", "number", "choice", "text", "toggle")


def root():
    return paths.HOME / "addons"


# ------------------------------------------------------------------ the manifest
def check_manifest(m):
    """-> the manifest, cleaned; raises ValueError with a plain reason."""
    if not isinstance(m, dict):
        raise ValueError("its protoart-addon.json isn't readable")
    aid = str(m.get("id") or "")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,40}", aid):
        raise ValueError("its id must be 2–41 lowercase letters, digits or dashes")
    entry = str(m.get("entry") or "addon.py")
    if not re.fullmatch(r"[\w\-/]+\.py", entry) or ".." in entry or entry.startswith("/"):
        raise ValueError("its entry must be a .py file inside the add-on")
    reqs = [str(r) for r in m.get("requirements") or []]
    if any(not re.fullmatch(r"[A-Za-z0-9_.\-\[\]]+(==|>=|~=)?[A-Za-z0-9_.\-*]*", r) for r in reqs):
        raise ValueError("its requirements must be plain package names (like pillow==11.0.0), not links or files")
    inputs = []
    for i in m.get("inputs") or []:
        if not isinstance(i, dict) or i.get("type") not in TYPES or not re.fullmatch(r"\w{1,40}", str(i.get("id") or "")):
            raise ValueError(f"an input isn't one the app can show (types: {', '.join(TYPES)})")
        inputs.append({k: i[k] for k in ("id", "type", "label", "min", "max", "step", "default", "options", "hint") if k in i})
    return {"id": aid, "name": str(m.get("name") or aid)[:60], "version": str(m.get("version") or "")[:20],
            "author": str(m.get("author") or "")[:80], "description": str(m.get("description") or "")[:600],
            "licence": str(m.get("licence") or m.get("license") or "not given")[:80], "entry": entry,
            "requirements": reqs[:40], "network": bool(m.get("network")), "inputs": inputs[:20]}


# ------------------------------------------------------------------ from GitHub
FORGES = ("github.com", "codeberg.org")


def _api(host, owner, repo):
    return (f"https://api.github.com/repos/{owner}/{repo}" if host == "github.com"
            else f"https://codeberg.org/api/v1/repos/{owner}/{repo}")


def archive_url(host, owner, repo, sha):
    if host == "github.com":
        return f"https://codeload.github.com/{owner}/{repo}/tar.gz/{sha}"
    return f"https://codeberg.org/{owner}/{repo}/archive/{sha}.tar.gz"


def inspect(owner, repo, get_json, host="github.com", get_text=None):
    """The add-on at the repo's newest commit: its manifest and what installing it means (nothing downloaded yet).
    GitHub, or Codeberg (Forgejo: the same contents API; the newest commit comes from the branch)."""
    if host not in FORGES:
        raise ValueError("add-ons install from GitHub or Codeberg")
    api = _api(host, owner, repo)
    try:
        info = get_json(api)
        branch = info.get("default_branch") or "main"
        if host == "github.com":
            sha = get_json(f"{api}/commits/{branch}")["sha"]
        else:
            sha = get_json(f"{api}/branches/{branch}")["commit"]["id"]
        meta = get_json(f"{api}/contents/{MANIFEST}?ref={sha}")
        import base64
        text = base64.b64decode(meta.get("content") or "").decode("utf-8")
    except ConnectionError as e:  # GitHub's API limit (60 an hour): its public pages say the same
        if host != "github.com" or get_text is None or "limit" not in str(e):
            raise
        info, sha, text = _github_public(owner, repo, get_text)
    m = check_manifest(json.loads(text))
    have = installed().get(m["id"])
    return {"kind": "addon", "host": host, "owner": owner, "repo": repo, "sha": sha, "manifest": m,
            "size_mb": round(float(info.get("size") or 0) / 1024, 1),
            "stars": info.get("stargazers_count", info.get("stars_count")),
            "updated": info.get("pushed_at") or info.get("updated_at"), "url": f"https://{host}/{owner}/{repo}",
            **({"installed": have.get("sha"), "update": have.get("sha") != sha} if have else {})}


def _github_public(owner, repo, get_text):
    """The newest commit (from the repo's public commits feed) and its manifest (raw.githubusercontent.com), when
    GitHub's API has said no for the hour."""
    feed = get_text(f"https://github.com/{owner}/{repo}/commits.atom") or ""
    found = re.search(r"Commit/([0-9a-f]{40})", feed)
    if not found:
        raise ValueError("GitHub's limit of checks per hour was reached; try again in an hour")
    sha = found.group(1)
    text = get_text(f"https://raw.githubusercontent.com/{owner}/{repo}/{sha}/{MANIFEST}")
    if text is None:
        raise ValueError("its protoart-addon.json couldn't be read")
    return {}, sha, text


def _safe_extract(tar_path, dest):
    """Unpack a GitHub tarball: only plain files and folders, all inside dest (no links, no ../)."""
    dest = Path(dest).resolve()
    with tarfile.open(tar_path, "r:gz") as t:
        for m in t.getmembers():
            parts = Path(m.name).parts[1:]  # (GitHub puts everything in "<repo>-<sha>/", Codeberg in "<repo>/")
            if not parts:
                continue
            target = (dest / Path(*parts)).resolve()
            if not str(target).startswith(str(dest) + os.sep):
                raise ValueError("the download holds a file outside its folder")
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif m.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                with t.extractfile(m) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out)
            # links, devices and the rest are left out


def install(owner, repo, sha, emit=lambda m: None, curl="curl", folder=None, base_python=None, host="github.com"):
    """Download that exact commit (or copy a local folder: for add-on authors), make its own Python, install its
    packages. -> the installed record."""
    if host not in FORGES:
        raise ValueError("add-ons install from GitHub or Codeberg")
    root().mkdir(parents=True, exist_ok=True)
    work = root() / f".installing-{int(time.time())}"
    shutil.rmtree(work, ignore_errors=True)
    src = work / "src"
    try:
        if folder:
            shutil.copytree(folder, src, symlinks=False, ignore=shutil.ignore_patterns(".git", "__pycache__", "venv"))
        else:
            emit({"type": "status", "msg": f"Downloading the add-on {owner}/{repo}…"})
            src.mkdir(parents=True)
            tar = work / "src.tar.gz"
            r = subprocess.run([curl, "-sS", "-L", "--fail", "--proto", "=https", "--proto-redir", "=https",
                                "--max-filesize", str(MAX_MB * 2**20), "--max-time", "600", "-A", "ProtoartStudio",
                                "-o", str(tar), archive_url(host, owner, repo, sha)],
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise ConnectionError(f"Couldn't download the add-on ({(r.stderr or '').strip()[:160]}).")
            _safe_extract(tar, src)
            tar.unlink()
        m = check_manifest(json.loads((src / MANIFEST).read_text(encoding="utf-8")))
        if not (src / m["entry"]).is_file():
            raise ValueError(f"its entry file {m['entry']} is missing")
        emit({"type": "status", "msg": f"Making {m['name']}'s own Python…"})
        py = base_python or getattr(sys, "_base_executable", None) or sys.executable
        _run([py, "-m", "venv", str(work / "venv")], "making its Python")
        if m["requirements"]:
            emit({"type": "status", "msg": f"Installing what {m['name']} needs: {', '.join(m['requirements'][:6])}…"})
            _run([str(work / "venv" / "bin" / "python"), "-m", "pip", "install", "--disable-pip-version-check",
                  "--only-binary", ":all:", *m["requirements"]], "installing its packages")
        record = {"id": m["id"], "manifest": m, "host": host, "owner": owner, "repo": repo, "sha": sha,
                  "from": folder or f"https://{host}/{owner}/{repo}", "installed_at": time.time()}
        (work / "installed.json").write_text(json.dumps(record, indent=1))
        dest = root() / m["id"]
        old = root() / f".old-{m['id']}-{int(time.time())}"
        if dest.exists():
            dest.rename(old)  # (an update: the old version goes only once the new one is ready)
        work.rename(dest)
        shutil.rmtree(old, ignore_errors=True)
        return record
    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise


def _run(cmd, what):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        tail = "\n".join((r.stdout + r.stderr).strip().splitlines()[-4:])
        raise RuntimeError(f"Installing stopped while {what}:\n{tail}")


# ------------------------------------------------------------------ installed ones
def installed():
    out = {}
    if root().is_dir():
        for d in sorted(root().iterdir()):
            f = d / "installed.json"
            if d.name.startswith(".") or not f.is_file():
                continue
            try:
                rec = json.loads(f.read_text())
                out[rec["id"]] = rec
            except (OSError, ValueError, KeyError):
                continue
    return out


def remove(aid):
    d = root() / aid
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,40}", str(aid)) or not (d / "installed.json").is_file():
        raise ValueError("That add-on isn't installed.")
    shutil.rmtree(d)


# ------------------------------------------------------------------ running one
def sandbox_profile(addon_dir, out_dir, network):
    """macOS sandbox rules: reading is allowed (its Python and packages), writing only in its own folder, the job's
    output folder and the temporary folder; no internet unless its manifest says it needs it."""
    rules = ["(version 1)", "(allow default)", "(deny file-write*)",
             f'(allow file-write* (subpath "{addon_dir}") (subpath "{out_dir}") (subpath "/private/var/folders") '
             '(subpath "/private/tmp") (literal "/dev/null"))']
    if not network:
        rules.append("(deny network*)")
    return "\n".join(rules)


def run(aid, inputs, out_dir, emit=lambda m: None, cancel_event=None, sandbox="/usr/bin/sandbox-exec"):
    """Run an installed add-on on inputs (pictures already copied into out_dir/in). -> its result dict."""
    rec = installed().get(aid)
    if not rec:
        raise ValueError("That add-on isn't installed.")
    d = root() / aid
    m = rec["manifest"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(d / "venv" / "bin" / "python"), "-I", str(Path(__file__).with_name("addon_runner.py"))]
    sandboxed = os.path.exists(sandbox)
    if sandboxed:
        cmd = [sandbox, "-p", sandbox_profile(str(d.resolve()), str(out_dir.resolve()), m["network"]), *cmd]
    job = {"src": str(d / "src"), "entry": m["entry"], "inputs": inputs, "out_dir": str(out_dir)}
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         cwd=str(out_dir), env={"PATH": "/usr/bin:/bin", "HOME": str(out_dir), "PYTHONNOUSERSITE": "1"})
    p.stdin.write(json.dumps(job))
    p.stdin.close()
    result, err = None, []
    import threading
    threading.Thread(target=lambda: err.extend(p.stderr.readlines()), daemon=True).start()
    for line in p.stdout:
        if cancel_event is not None and cancel_event.is_set():
            p.kill()
            raise InterruptedError()
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if msg.get("type") == "progress":
            emit({"type": "progress", "image": 1, "images": 1, "step": int(100 * float(msg.get("value") or 0)), "steps": 100})
            if msg.get("msg"):
                emit({"type": "status", "msg": f"{m['name']}: {str(msg['msg'])[:120]}"})
        elif msg.get("type") == "result":
            result = msg.get("result") or {}
        elif msg.get("type") == "error":
            raise RuntimeError(f"{m['name']} stopped: {str(msg.get('msg'))[:300]}")
    p.wait()
    if result is None:
        tail = "".join(err[-5:]).strip()[-400:]
        raise RuntimeError(f"{m['name']} stopped without a result." + (f"\n{tail}" if tail else ""))
    found = [(out_dir / str(x)).resolve() for x in result.get("images") or []]  # (a relative path is in out_dir)
    images = [str(x) for x in found if str(x).startswith(str(out_dir.resolve()) + os.sep) and x.is_file()]
    return {"images": images, "text": str(result.get("text") or "")[:4000], "sandboxed": sandboxed}

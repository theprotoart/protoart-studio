"""✨ Enhance with NVIDIA's Dory 1.0 4B (Nemotron Labs, OpenMDW-1.1: commercial use allowed), an experimental prompt
writer. Dory is a "looped" model (its middle layers run 1-4 times per word) that released llama.cpp can't run yet,
so the one-time set-up builds llama-server on this Mac from the exact commit of the Dory branch that NVIDIA's model
card pins (llama.cpp is MIT), then downloads NVIDIA's own 4-bit file (Q5_K_M, 3.7 GB; its size and SHA-256 checked).
Downloads use the system's curl (this Mac may block Python's network). Nothing is bundled with the app.
"""
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import paths

FORK = "brianchmielNV/llama.cpp"
COMMIT = "98a74c97ea09ac72f6ceda1559808fc0a2f447ce"  # (the commit NVIDIA's model card pins; ggml-org PR #30306)
GGUF_REPO = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF"
GGUF_REV = "df53755cb8741843af8e019e088819fbef17e29b"
GGUF_FILE = "NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf"
GGUF_SIZE = 3_673_288_864
GGUF_SHA256 = "96080be49ffd67b916018b7bdef8c484762576fb52780e10ab98ac4978a660e0"
LOOPS = 2  # (how many times the shared block runs per word: 2 is NVIDIA's sweet spot, 1 is faster)


class DoryError(Exception):
    pass


def folder():
    return paths.hub_cache() / "protoart-llama" / "dory1-4b"


def server_bin():
    return folder() / "llama.cpp" / "build" / "bin" / "llama-server"


def model_file():
    return folder() / GGUF_FILE


def ready():
    return server_bin().exists() and model_file().exists() and (folder() / ".model-ok").exists()


def _cmake():
    """cmake from Homebrew or the system, else a copy pip installs into the picture reader's Python (one time)."""
    for c in (shutil.which("cmake"), "/opt/homebrew/bin/cmake", "/usr/local/bin/cmake"):
        if c and os.path.exists(c):
            return c
    try:
        import vlm
        if vlm.installed():
            subprocess.run([str(vlm.PY), "-m", "pip", "install", "-q", "cmake"], capture_output=True, timeout=600)
            c = Path(vlm.PY).parent / "cmake"
            if c.exists():
                return str(c)
    except Exception:  # noqa: BLE001
        pass
    return None


def _run(cmd, emit, what, cwd=None, cancel_event=None, timeout=3600):
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail, start = [], time.time()
    for line in p.stdout:
        tail.append(line.rstrip())
        del tail[:-20]
        if cancel_event is not None and cancel_event.is_set():
            p.kill()
            from engine import Cancelled
            raise Cancelled()
        if time.time() - start > timeout:
            p.kill()
            raise DoryError(f"{what} took too long")
    p.wait()
    if p.returncode != 0:
        print(f"[dory] {what} failed:\n" + "\n".join(tail), file=sys.stderr, flush=True)
        raise DoryError(f"{what} didn't work: " + (tail[-1] if tail else f"exit {p.returncode}"))


def _curl(url, dest, emit, what, cancel_event=None):
    """The system's curl (resumes a part-downloaded file)."""
    _run(["curl", "-fL", "--retry", "3", "-C", "-", "-o", str(dest), url], emit, what, cancel_event=cancel_event,
         timeout=6 * 3600)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ensure_server(emit, cancel_event=None):
    """llama-server built on this Mac from the pinned Dory branch commit (one time; MIT). Also runs Gemma 4 (its
    vocabulary and chat templates are in this llama.cpp)."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise DoryError("This set-up builds for Macs with Apple Silicon (M1 or newer).")
    d = folder()
    d.mkdir(parents=True, exist_ok=True)
    if server_bin().exists():
        return
    if subprocess.run(["xcode-select", "-p"], capture_output=True).returncode != 0:
        raise DoryError("Dory's set-up builds a small program on this Mac and needs Apple's command line tools: "
                        "open Terminal, run  xcode-select --install , then press Set up again.")
    cmake = _cmake()
    if not cmake:
        raise DoryError("Dory's set-up needs cmake: install it (in Terminal:  brew install cmake ) and press "
                        "Set up again.")
    emit({"type": "status", "msg": "Dory: downloading NVIDIA's llama.cpp branch (one time, ~30 MB)…"})
    tgz = d / "llama.cpp.tar.gz"
    _curl(f"https://codeload.github.com/{FORK}/tar.gz/{COMMIT}", tgz, emit, "Downloading llama.cpp", cancel_event)
    src = d / "llama.cpp"
    shutil.rmtree(src, ignore_errors=True)
    with tarfile.open(tgz) as t:
        top = t.getnames()[0].split("/")[0]
        for m in t.getmembers():  # (only inside its own folder: no absolute paths or ../)
            if m.name.startswith("/") or ".." in Path(m.name).parts or not (m.isfile() or m.isdir()):
                continue
            t.extract(m, d)
    (d / top).rename(src)
    tgz.unlink(missing_ok=True)
    emit({"type": "status", "msg": "Dory: building llama-server on this Mac (one time, a few minutes)…"})
    _run([cmake, "-S", ".", "-B", "build", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_METAL=ON", "-DLLAMA_CURL=OFF",
          "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF"], emit,
         "Preparing the build", cwd=src, cancel_event=cancel_event)
    _run([cmake, "--build", "build", "--config", "Release", "-j", str(max(2, (os.cpu_count() or 4) - 1)),
          "--target", "llama-server"], emit, "Building llama-server", cwd=src, cancel_event=cancel_event)
    if not server_bin().exists():
        raise DoryError("The build finished but llama-server isn't there.")


def setup(emit, cancel_event=None):
    """One time: llama-server built from the Dory branch, then the 3.7 GB model downloaded and checked."""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise DoryError("Dory's set-up builds for Macs with Apple Silicon (M1 or newer).")
    if ready():
        return {"ready": True}
    d = folder()
    d.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(d).free / 2**30
    if free < 6:
        raise DoryError(f"Setting up Dory needs about 6 GB free; only {free:.1f} GB is free.")
    ensure_server(emit, cancel_event)
    if not (d / ".model-ok").exists():
        emit({"type": "status", "msg": "Dory: downloading the model (one time, 3.7 GB)…"})
        _curl(f"https://huggingface.co/{GGUF_REPO}/resolve/{GGUF_REV}/{GGUF_FILE}", model_file(), emit,
              "Downloading Dory", cancel_event)
        if model_file().stat().st_size != GGUF_SIZE:
            raise DoryError("Dory's download is the wrong size: press Set up again to finish it.")
        emit({"type": "status", "msg": "Dory: checking the download…"})
        if _sha256(model_file()) != GGUF_SHA256:
            model_file().unlink(missing_ok=True)
            raise DoryError("Dory's download didn't match NVIDIA's fingerprint, so it was deleted: press Set up again.")
        (d / ".model-ok").write_text(GGUF_SHA256)
    emit({"type": "status", "msg": "Dory 4B is ready for ✨ Enhance"})
    return {"ready": ready()}


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _post(port, path, body, timeout):
    import urllib.request
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except OSError:  # (Python's network blocked: the system's curl, to this Mac only)
        out = subprocess.run(["curl", "-s", "-m", str(int(timeout)), "-H", "Content-Type: application/json",
                              "--data-binary", "@-", f"http://127.0.0.1:{port}{path}"],
                             input=json.dumps(body), capture_output=True, text=True)
        return json.loads(out.stdout or "{}")


def _healthy(port):
    try:
        import urllib.request
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        out = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "-m", "2",
                              f"http://127.0.0.1:{port}/health"], capture_output=True, text=True)
        return out.stdout.strip() == "200"


def clean(text):
    """The paragraph only: no thinking, no tags."""
    text = str(text or "")
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return " ".join(text.replace("<think>", "").split()).strip().strip('"')


def write(system, prompt, emit=None, cancel_event=None, temperature=0.8, model=None, extra_args=None, name="Dory"):
    """One prompt: llama-server started on this Mac only (127.0.0.1), asked once, then stopped (its memory freed).
    model / extra_args: another GGUF (Gemma 4); the default is Dory with its loop count."""
    if model is None:
        if not ready():
            raise DoryError("Dory 4B isn't set up")
        model, extra_args = model_file(), ["--override-kv", f"dory.num_loops=int:{LOOPS}"]
    emit = emit or (lambda m: None)
    port = _free_port()
    base = [str(server_bin()), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "-c", "4096",
            "-ngl", "99", "--jinja"] + list(extra_args or [])
    for extra in (["--reasoning-budget", "0"], []):  # (thinking off where this build knows the switch)
        log = open(folder() / "server.log", "w")  # (to a file: a full pipe would stall the server)
        p = subprocess.Popen(base + extra, stdout=subprocess.DEVNULL, stderr=log, text=True)
        try:
            t0 = time.time()
            while time.time() - t0 < 180:
                if cancel_event is not None and cancel_event.is_set():
                    from engine import Cancelled
                    raise Cancelled()
                if p.poll() is not None:
                    break
                if _healthy(port):
                    r = _post(port, "/v1/chat/completions", {
                        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                        "temperature": temperature, "top_p": 0.95, "max_tokens": 700,
                        "chat_template_kwargs": {"enable_thinking": False}}, timeout=300)
                    msg = ((r.get("choices") or [{}])[0].get("message") or {})
                    return clean(msg.get("content") or "")
                time.sleep(0.5)
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(10)
                except subprocess.TimeoutExpired:
                    p.kill()
            log.close()
        if p.returncode not in (None, 0) and not extra:
            err = (folder() / "server.log").read_text(errors="replace")[-300:]
            raise DoryError(f"{name}'s llama-server stopped: " + (err.strip().splitlines() or ["no message"])[-1])
    raise DoryError(f"{name}'s llama-server didn't start in time")


def remove():
    shutil.rmtree(folder(), ignore_errors=True)


# ----------------------------------------------------------------------------------- 💎 Gemma 4 E4B (GGUF)
# On Macs under 16 GB, Metal allows no single buffer over 4 GB, and Gemma 4 E4B's per-layer embedding table is 5.6 GB
# in one piece (MLX's 4-bit conversion leaves it in bf16: "[metal::malloc] Attempting to allocate 5637144576 bytes").
# llama.cpp splits the model into buffers, so there it runs from the llama.cpp team's own GGUF (ggml-org, Apache-2.0,
# Q4_0 ~4.6 GB). The file's name, size and SHA-256 come from Hugging Face's file list and are checked.
GEMMA_REPO = "ggml-org/gemma-4-E4B-it-GGUF"
GEMMA_QUANTS = ("Q4_0", "Q4_K_M", "Q4_K_S")  # (the first one the repo has)


def gemma_folder():
    return paths.hub_cache() / "protoart-llama" / "gemma4-e4b"


def _gemma_ok():
    try:
        return json.loads((gemma_folder() / ".model-ok").read_text())
    except Exception:
        return None


def gemma_model_file():
    ok = _gemma_ok()
    return gemma_folder() / ok["file"] if ok else None


def gemma_ready():
    f = gemma_model_file()
    return server_bin().exists() and bool(f) and f.exists()


def _gemma_pick(entries):
    """The main 4-bit GGUF in the repo's file list (not the vision projector or the MTP draft)."""
    files = [e for e in entries if e.get("type") == "file" and str(e.get("path", "")).endswith(".gguf")
             and not any(w in e["path"].lower() for w in ("mmproj", "mtp", "draft"))]
    for q in GEMMA_QUANTS:
        for e in files:
            if e["path"].endswith(f"-{q}.gguf") or e["path"].endswith(f".{q}.gguf"):
                lfs = e.get("lfs") or {}
                return {"file": e["path"], "size": int(lfs.get("size") or e.get("size") or 0), "sha256": lfs.get("oid") or ""}
    return None


def gemma_setup(emit, cancel_event=None):
    if gemma_ready():
        return {"ready": True}
    d = gemma_folder()
    d.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(d).free / 2**30
    if free < 6:
        raise DoryError(f"Setting up Gemma 4 needs about 6 GB free; only {free:.1f} GB is free.")
    ensure_server(emit, cancel_event)
    out = subprocess.run(["curl", "-fsL", "-m", "60", f"https://huggingface.co/api/models/{GEMMA_REPO}/tree/main"],
                         capture_output=True, text=True)
    try:
        pick = _gemma_pick(json.loads(out.stdout or "[]"))
    except ValueError:
        pick = None
    if not pick or not pick["sha256"]:
        raise DoryError("Couldn't read Gemma 4's file list from Hugging Face: check the internet connection and press Set up again.")
    dest = d / pick["file"]
    emit({"type": "status", "msg": f"Gemma 4 E4B: downloading {pick['file']} (one time, {pick['size'] / 1e9:.1f} GB)…"})
    _curl(f"https://huggingface.co/{GEMMA_REPO}/resolve/main/{pick['file']}", dest, emit, "Downloading Gemma 4", cancel_event)
    if pick["size"] and dest.stat().st_size != pick["size"]:
        raise DoryError("Gemma 4's download is the wrong size: press Set up again to finish it.")
    emit({"type": "status", "msg": "Gemma 4 E4B: checking the download…"})
    if _sha256(dest) != pick["sha256"]:
        dest.unlink(missing_ok=True)
        raise DoryError("Gemma 4's download didn't match Hugging Face's fingerprint, so it was deleted: press Set up again.")
    (d / ".model-ok").write_text(json.dumps(pick))
    emit({"type": "status", "msg": "Gemma 4 E4B is ready for ✨ Enhance"})
    return {"ready": gemma_ready()}


def gemma_write(system, prompt, emit=None, cancel_event=None, temperature=0.8):
    if not gemma_ready():
        raise DoryError("Gemma 4 E4B isn't set up")
    return write(system, prompt, emit, cancel_event, temperature, model=gemma_model_file(), extra_args=[], name="Gemma 4")


def gemma_remove():
    shutil.rmtree(gemma_folder(), ignore_errors=True)  # (llama-server stays: Dory uses it too)

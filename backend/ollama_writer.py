"""✨ Enhance with a model you run in Ollama (ollama.com): any model you've pulled there, e.g.
`ollama pull eriktonon/qwen3.8-uncensored`. Ollama runs its own models (GGUF included) on this Mac; the app only talks
to it on this Mac (127.0.0.1:11434), never over the internet, and only when you pick an Ollama model as the writer.
The model gets the same brief as the built-in writer for the picture model (e.g. Z-Image's 6-part rules)."""
import json
import re
import urllib.request

URL = "http://127.0.0.1:11434"
PREFIX = "ollama:"


def _get(path, timeout=1.5):
    with urllib.request.urlopen(URL + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def models():
    """The models pulled in Ollama, or [] when Ollama isn't running."""
    try:
        tags = _get("/api/tags")
    except Exception:  # noqa: BLE001  (not installed, not running)
        return []
    out = []
    for m in tags.get("models") or []:
        name = str(m.get("name") or m.get("model") or "").strip()
        if name:
            out.append({"id": PREFIX + name, "name": name, "gb": round((m.get("size") or 0) / 1e9, 1)})
    return out


def strip_thinking(text):
    t = str(text or "")
    if "</think>" in t:
        t = t.split("</think>", 1)[1]
    t = re.sub(r"<think>.*", "", t, flags=re.S)
    return " ".join(t.split()).strip()


def write(writer_id, system, user, temperature=0.8, timeout=300, cancel_event=None):
    name = writer_id[len(PREFIX):] if writer_id.startswith(PREFIX) else writer_id
    if not re.fullmatch(r"[\w.:/@-]{1,200}", name):
        raise ValueError("That isn't an Ollama model name.")
    body = json.dumps({"model": name, "stream": False, "think": False,
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                       "options": {"temperature": float(temperature), "top_p": 0.92, "num_predict": 420}}).encode()
    req = urllib.request.Request(URL + "/api/chat", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            ans = json.loads(r.read().decode("utf-8"))
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Ollama didn't answer ({e}). Is Ollama open, with {name} pulled?")
    return strip_thinking((ans.get("message") or {}).get("content"))

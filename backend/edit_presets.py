"""💾 Edit presets: saved setups for ✨ Edit with words (Image to image and Chain's Edit steps), like Create's presets:
the edit model, recipe, words, your LoRAs with their strengths and the face options. Kept on this Mac in
<data folder>/edit_presets.json."""
import json
from pathlib import Path

import paths

KEYS = ("edit_model", "recipe", "prompt", "loras", "keep_faces", "match_colors", "face_refs", "h3_side", "h3_speed",
        "h3_sampler")


def _file():
    return Path(paths.HOME) / "edit_presets.json"


def _read():
    try:
        data = json.loads(_file().read_text())
        return data if isinstance(data, list) else []
    except Exception:  # noqa: BLE001  (none yet, or unreadable: start empty)
        return []


def _write(rows):
    f = _file()
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".json.part")
    tmp.write_text(json.dumps(rows, indent=1))
    tmp.replace(f)


def listing():
    return sorted(_read(), key=lambda r: str(r.get("name", "")).lower())


def save(name, settings):
    name = str(name or "").strip()[:80]
    if not name:
        raise ValueError("Give the preset a name.")
    s = settings if isinstance(settings, dict) else {}
    clean = {k: s[k] for k in KEYS if k in s}
    clean["loras"] = [{"name": str(l.get("name")), "weight": float(l.get("weight", 1.0))}
                      for l in (clean.get("loras") or []) if isinstance(l, dict) and l.get("name")]
    rows = [r for r in _read() if r.get("name") != name] + [{"name": name, "settings": clean}]
    _write(rows)
    return listing()


def delete(name):
    _write([r for r in _read() if r.get("name") != name])
    return listing()

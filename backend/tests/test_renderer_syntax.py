"""Every script the window loads must parse: one missing comma in app.js stopped the whole window from starting
(it stayed on “Starting the engine…” for ever, and the engine was never asked for anything)."""
import shutil
import subprocess
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "app"


def test_window_scripts_parse():
    node = shutil.which("node")
    if not node:
        return
    bad = []
    for f in sorted([*(R / "renderer").glob("*.js"), R / "main.js", R / "preload.js"]):
        if not f.exists():
            continue
        r = subprocess.run([node, "--check", str(f)], capture_output=True, text=True)
        if r.returncode != 0:
            bad.append(f"{f.name}: {(r.stderr or '').strip().splitlines()[-1:]}")
    assert not bad, bad

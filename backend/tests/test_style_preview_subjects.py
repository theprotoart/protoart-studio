"""🐶 Style previews: the styles whose corgi got lost have a subject of their own, each one a style that exists, and
Ancient Cave Painting no longer wraps the subject in a comment mark."""
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_subjects_name_real_styles():
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    block = app[app.index("const STYLE_PREVIEW_SUBJECTS = {"):]
    block = block[:block.index("};")]
    ids = re.findall(r'^\s*"([a-z0-9-]+)":', block, re.M)
    assert len(ids) == 6 and all("corgi" in line for line in block.splitlines()[1:] if line.strip().startswith('"'))
    js = ("globalThis.window = {}; require(%s); const S = window.Z_STYLES;"
          "console.log(JSON.stringify(S.map((s) => [(s.cat + '-' + s.name).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, ''), s.pre, s.post])))"
          % json.dumps(str(ROOT / "app" / "renderer" / "zimage_styles.js")))
    styles = {i: (pre, post) for i, pre, post in json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)}
    assert all(i in styles for i in ids), [i for i in ids if i not in styles]
    pre, post = styles["wild-ancient-cave-painting"]
    assert "<!--" not in pre and "-->" not in (post or "")

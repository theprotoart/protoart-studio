"""The page's raw template stays hidden until the app has started (Mac: a flickering window at launch, with
"{{ d3.title }}" showing and "tile memory limits exceeded" in the Terminal): #app's own display rule must not
outrank [v-cloak]."""
import re
from pathlib import Path

CSS = (Path(__file__).resolve().parents[2] / "app" / "renderer" / "style.css").read_text()


def test_app_is_hidden_until_vue_starts():
    assert re.search(r"#app\[v-cloak\]\s*\{\s*display:\s*none", CSS)

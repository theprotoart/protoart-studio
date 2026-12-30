"""📚 Chain → Templates: one row of kinds, and the big kinds under headings (every template in exactly one group)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_every_template_of_a_grouped_kind_is_in_one_group():
    s = (ROOT / "app" / "renderer" / "flow.js").read_text()
    g = s[s.index("const TPL_GROUPS"):s.index("  };", s.index("const TPL_GROUPS"))]
    for cat in ("faces", "fix", "style"):
        ids = re.findall(r'\{ id: "([a-z0-9_]+)", cat: "' + cat + '"', s)
        block = g.split(cat + ": [", 1)[1].split("]]],", 1)[0]
        listed = re.findall(r'"([a-z0-9_]+)"', block)
        assert sorted(set(ids)) == sorted(listed), cat  # (each once, none missing, none from another kind)


def test_kinds_merged():
    s = (ROOT / "app" / "renderer" / "flow.js").read_text()
    cats = s[s.index("const TPL_CATS"):s.index("  ];", s.index("const TPL_CATS"))]
    assert 'id: "expand"' not in cats and 'id: "layers"' not in cats
    assert 'cat: "expand"' not in s and 'cat: "layers"' not in s
    assert '{ expand: "bigger", layers: "mockup" }[this.flow.tplCat]' in s  # (a kind remembered from before still opens)
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    assert 'class="flow-tpl-tabs" role="tablist"' in html and "flowTplGrouped()" in html
    assert '<template v-if="!flow.tpl">' in html  # (the empty canvas doesn't show the kinds twice)


def test_model_table_in_by_model_and_grouped():
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    i = html.index('class="flow-tpl-models"')
    assert html.count('class="flow-caps"') == 1 and i < html.index('class="flow-caps"') < html.index("flowTplGrouped()", i)
    s = (ROOT / "app" / "renderer" / "flow.js").read_text()
    assert '/^(file|tdict):/.test(String(m.id))' in s and 'inpaint: !!m.inpaint' in s
    assert "transform: 'scale(' + (1 / (flow.zoom || 1)) + ')'" in html  # (the welcome readable zoomed out)

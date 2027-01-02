"""▶ Tutorials: a button on the rack opens every video (the tab's first); new parts are coming soon until they have a link."""
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "app" / "renderer"


def test_rack_button_and_window():
    html = (R / "index.html").read_text()
    assert 'class="rack-tut" @click="tutOpen = true"' in html
    assert 'v-if="tutOpen" class="modal"' in html and "coming soon" in html
    assert "tutOpen = 'i2i'" in html and "tutOpen = 'tools'" in html


def test_every_tutorial_has_a_link_entry():
    import re
    js = (R / "app.js").read_text()
    keys = re.findall(r'\{ key: "(tut_[a-z_0-9]+)", part: (\d+)', js)
    assert len(keys) >= 6
    links = js[js.index("const LINKS"):js.index("const TUTORIALS")]
    for k, _ in keys:
        assert f"{k}:" in links, k
    assert sorted(int(p) for _, p in keys) == list(range(1, len(keys) + 1))


if __name__ == "__main__":
    test_rack_button_and_window()
    test_every_tutorial_has_a_link_entry()
    print("ok")

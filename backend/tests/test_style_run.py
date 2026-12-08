"""🎨 Run styles (Create) and job_tab: a long run's jobs stay with the tab they belong to."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_wired_up():
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    assert "jobTab.set(id, forced ||" in app and "delete plainArgs.job_tab;" in app
    assert 'style_preview: true, job_tab: "create"' in app
    assert "async runStyles(which" in app and 'job_tab: "create",' in app
    assert "runStyles(styleRun.which)" in html and "styleRunList(w[0])" in html

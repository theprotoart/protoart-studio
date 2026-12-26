"""A Create job re-sent (⤵ Run the others first, ▶ Now, or after an engine restart) while you're in Image to image stays
in Create's queue; a picture from words alone sent from Image to image is Create's."""
from pathlib import Path

APP = (Path(__file__).resolve().parents[2] / "app" / "renderer" / "app.js").read_text()


def test_tab_kept():
    send_back = APP.split("    sendBack(id, at) {")[1].split("\n    },")[0]
    assert "args.job_tab = jobTabOf({ id });" in send_back
    hold = APP.split("    holdJobs(keepWaiting = true) {")[1].split("\n    },")[0]
    assert "job_tab: jobTabOf(j)" in hold
    assert 'const fromWords = cmd === "generate" && !plainArgs.init_image && currentTab === "i2i";' in APP

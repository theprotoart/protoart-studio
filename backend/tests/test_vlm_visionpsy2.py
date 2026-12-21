"""🔬 VisionPsy2 as the picture reader: chosen, run by the Qwen reader's environment, non-thinking."""
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_choice_and_current():
    import os
    import tempfile
    tmp_path = tempfile.mkdtemp()
    old = os.environ.get("PROTOART_HOME")
    os.environ["PROTOART_HOME"] = tmp_path
    import vlm
    vlm = importlib.reload(vlm)
    vlm.CHOICE_FILE.parent.mkdir(parents=True, exist_ok=True)
    vlm.set_choice("visionpsy2_490")
    assert json.loads(vlm.CHOICE_FILE.read_text())["reader"] == "visionpsy2_490"
    assert vlm.choice() == "visionpsy2_490" and vlm.label() == "VisionPsy2 490M"
    r = vlm._current()
    assert r["repo"] == "qvac/VisionPsy2-490M" and r["revision"] == "main" and r["py"] == vlm.PY
    assert r["template_kw"] == {"enable_thinking": False}
    req = vlm._request(r, "/x.png", "Describe.", 100)
    assert req["template_kw"] == {"enable_thinking": False} and req["repo"] == "qvac/VisionPsy2-490M"
    st = vlm.status()
    assert st["visionpsy2"]["label"] == "VisionPsy2 850M" and "ready" in st["visionpsy2_490"]
    vlm.set_choice("nonsense")
    assert vlm.choice() == "qwen"
    if old is None:
        os.environ.pop("PROTOART_HOME")
    else:
        os.environ["PROTOART_HOME"] = old
    importlib.reload(vlm)


def test_moondream2_reader():
    import os
    import tempfile
    old = os.environ.get("PROTOART_HOME")
    os.environ["PROTOART_HOME"] = tempfile.mkdtemp()
    try:
        import vlm
        vlm = importlib.reload(vlm)
        vlm.CHOICE_FILE.parent.mkdir(parents=True, exist_ok=True)
        vlm.set_choice("moondream2")
        assert vlm.choice() == "moondream2" and vlm.label() == "Moondream 2"
        cur = vlm._current()
        assert cur["repo"] == "vikhyatk/moondream2" and cur["revision"] == "2025-06-21" and cur["template_kw"] == {}
        assert "moondream2" in vlm.status()
    finally:
        if old is None:
            os.environ.pop("PROTOART_HOME", None)
        else:
            os.environ["PROTOART_HOME"] = old
        import vlm as v2
        importlib.reload(v2)

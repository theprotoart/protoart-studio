"""8 GB Macs, ControlNet depth with the Large depth model: making the map unloads the image model to make room, and
the ControlNet then found no model ('NoneType' object has no attribute 'unet'). The map is now made first."""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_map_made_before_the_model_loads():
    src = (Path(__file__).resolve().parents[1] / "engine.py").read_text()
    pre = src.index('control = dict(control, _map=self.control_map(control["type"], control_src, width, height, False,')  # (any big depth model)
    load = src.index("self.load(model_id, force=force, low_memory=low_memory)", pre)
    assert pre < load


def test_controlnet_pipe_uses_the_map_made_first():
    import engine
    e = engine.Engine.__new__(engine.Engine)
    made = []
    e.control_map = lambda *a, **k: made.append(a) or "fresh"
    e.depth_estimator = e.pose_detector = None
    e.controlnets, e.cn_pipes = {"depth": object()}, {}
    e.pipe = None

    class Stop(Exception):
        pass

    def stop(*a, **k):
        raise Stop()
    e.release_memory = stop
    e._from_pipe = stop
    e.device = lambda: "cpu"
    try:
        e._controlnet_pipe({"type": "depth", "_map": "premade"}, None, False, 64, 64)
    except Stop:
        pass
    except Exception:  # noqa: BLE001  (the rest of building the pipeline isn't tested here)
        pass
    assert made == []  # the map wasn't made again (that's what unloaded the model)

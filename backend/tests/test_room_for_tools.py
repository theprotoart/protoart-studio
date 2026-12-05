"""On a small Mac, Cut out puts the picture models away first (they and BiRefNet together ran it out of memory)."""
import engine


class _Proc:
    def __init__(self, running):
        self.running = running

    def poll(self):
        return None if self.running else 0


class _Worker:
    def __init__(self, running):
        self.proc = _Proc(running) if running is not None else None


def _eng(pipe=None, mlx=None):
    e = engine.Engine.__new__(engine.Engine)
    e.pipe = pipe
    e.i2i_pipe = e.inp_pipe = None
    e.mlx, e.sdxl_mlx, e.moss = mlx, None, None
    e.said, e.unloaded = [], 0
    e.emit = lambda m: e.said.append(m)
    e.unload = lambda: setattr(e, "unloaded", e.unloaded + 1)
    e.drop_helpers = lambda: None
    return e


def test_small_mac_puts_the_picture_model_away():
    old = engine.total_ram_gb
    try:
        engine.total_ram_gb = lambda: 8.0
        e = _eng(mlx=_Worker(True))
        e._room_for_tool("Cut out")
        assert e.unloaded == 1 and "put away" in e.said[0]["msg"]
        e = _eng(pipe=object())
        e._room_for_tool("Cut out")
        assert e.unloaded == 1
        e = _eng(mlx=_Worker(None))  # nothing loaded: nothing to do, nothing said
        e._room_for_tool("Cut out")
        assert e.unloaded == 0 and not e.said
        engine.total_ram_gb = lambda: 16.0  # room enough: the model stays
        e = _eng(pipe=object())
        e._room_for_tool("Cut out")
        assert e.unloaded == 0
    finally:
        engine.total_ram_gb = old

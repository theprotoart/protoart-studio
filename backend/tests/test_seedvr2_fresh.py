"""🌱 SeedVR2 (and FIBO-vlm captions) as the first fast-engine job after the app starts: the fast engine is made on
demand (it was None, so a Chain's SeedVR2 upscale step failed with "'NoneType' object has no attribute 'install'")."""
import sys
import types


def test_mlx_ready_makes_the_engine():
    import engine
    made = []

    class Fake:
        def __init__(self, *a):
            made.append(a)
            self.installed = 0

        def install(self):
            self.installed += 1

    fake = types.ModuleType("mlx_engine")
    fake.MlxEngine = Fake
    old = sys.modules.get("mlx_engine")
    sys.modules["mlx_engine"] = fake
    try:
        e = engine.Engine.__new__(engine.Engine)
        e.mlx, e.emit, e.cancel_event, e.pause_event = None, (lambda ev: None), None, None
        m = e._mlx_ready()
        assert isinstance(m, Fake) and m.installed == 1 and len(made) == 1
        assert e._mlx_ready() is m and m.installed == 2 and len(made) == 1   # made once, reused
    finally:
        if old is None:
            sys.modules.pop("mlx_engine", None)
        else:
            sys.modules["mlx_engine"] = old
    src = open(engine.__file__).read()
    body = src.split("def seedvr2_upscale")[1].split("\n    def ")[0]
    assert "self._mlx_ready()" in body and "self.mlx.install()" not in body

"""♻️ Step reuse on the fast engine (FLUX-type models) and VAE tiles in low memory (the FLUX 3 8 GB fix)."""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mlx_worker  # noqa: E402


def test_which_steps_are_reused():
    assert mlx_worker.reuse_steps(0, 4) == frozenset()       # Klein / Schnell: 4 steps, nothing reused
    assert mlx_worker.reuse_steps(0, 9) == frozenset()
    assert mlx_worker.reuse_steps(0, 16, 0) == frozenset()   # switched off
    s16 = mlx_worker.reuse_steps(0, 16)                       # FLUX 3 Klein's 16 steps
    assert s16 == frozenset({2, 6, 9, 13})
    for n in (10, 12, 16, 20, 28, 50):
        s = sorted(mlx_worker.reuse_steps(0, n))
        assert len(s) == round(n * 0.25), n
        assert all(b - a >= 2 for a, b in zip(s, s[1:])), n          # never two in a row
        assert s[0] >= max(1, int(n * 0.1)) and s[-1] < n - max(1, int(n * 0.1)), n  # not the first or last tenth
    assert min(mlx_worker.reuse_steps(8, 28)) >= 9            # starting from a picture: only the steps that run


def test_predict_reuses_the_last_answer():
    w = types.SimpleNamespace(reuse={"skip": frozenset({2, 4}), "next": 0, "prev": None, "reused": 0})
    calls = []

    def make(transformer):
        def predict(latents, step):
            calls.append(step)
            return f"v{step}"
        return predict

    run = mlx_worker._reusing_predict(w, make)("the transformer")
    out = [run(None, step=i) for i in range(6)]
    assert calls == [0, 1, 3, 5]
    assert out == ["v0", "v1", "v1", "v3", "v3", "v5"]
    assert w.reuse["reused"] == 2
    # nothing planned: nothing held between steps
    w.reuse = {"skip": frozenset(), "next": 0, "prev": None, "reused": 0}
    run(None, step=0)
    assert w.reuse["prev"] is None


def test_vae_tiles_in_low_memory():
    class TilingConfig:
        @staticmethod
        def may_tile_implicitly(model):
            return getattr(getattr(model, "vae", None), "supports_implicit_tiling", True)
    mod = types.ModuleType("mflux.models.common.vae.tiling_config")
    mod.TilingConfig = TilingConfig
    names = ("mflux", "mflux.models", "mflux.models.common", "mflux.models.common.vae")
    saved = {n: sys.modules.get(n) for n in names + (mod.__name__,)}
    sys.modules.update({n: types.ModuleType(n) for n in names})
    sys.modules[mod.__name__] = mod
    try:
        _check_tiles(TilingConfig)
    finally:
        for n, v in saved.items():
            if v is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = v


def _check_tiles(TilingConfig):

    m = types.SimpleNamespace(tiling_config=None, vae=types.SimpleNamespace())
    assert mlx_worker._vae_tiles(m) and isinstance(m.tiling_config, TilingConfig)
    assert not mlx_worker._vae_tiles(m)                                        # already set
    assert not mlx_worker._vae_tiles(types.SimpleNamespace())                  # a model without the setting
    shy = types.SimpleNamespace(tiling_config=None, vae=types.SimpleNamespace(supports_implicit_tiling=False))
    assert not mlx_worker._vae_tiles(shy) and shy.tiling_config is None        # a decoder that opts out


def test_engine_sends_it():
    import engine
    assert engine.step_reuse({}) == 0.25 and engine.step_reuse({}, 16) == 0.25
    assert engine.step_reuse({}, 4) == 0.0                                    # too short
    assert engine.step_reuse({"step_reuse": False}, 16) == 0.0               # ⚡ Fast mode switched off
    src = (Path(__file__).resolve().parents[1] / "engine.py").read_text()
    assert src.count('"step_reuse": step_reuse(args, steps)') >= 4           # Create + Edit with words
    w = (Path(__file__).resolve().parents[1] / "mlx_worker.py").read_text()
    assert "_vae_tiles(self.model)" in w and "install_reuse(self, self.model)" in w and "type(self.model)._predict" not in w


def test_fast_mode_switch_follows_you():
    a = (Path(__file__).resolve().parents[2] / "app" / "renderer" / "app.js").read_text()
    assert 'loadJSON("protoart.fastDefault", true) === false)\n    plainArgs.step_reuse = false, plainArgs.fit_memory = false;' in a
    h = (Path(__file__).resolve().parents[2] / "app" / "renderer" / "index.html").read_text()
    assert 'v-if="stepReuseOk()"' in h


def test_wrapper_fits_both_kinds_of_model():
    """FLUX.2 Klein text-to-picture has a static _predict(transformer); its photo-edit model a normal method
    _predict(self, transformer): wrapping the class's function lost `self` ("missing 1 required positional argument")."""
    import mlx_worker

    class Static:
        @staticmethod
        def _predict(transformer):
            return lambda x: (transformer, x)

    class Method:
        def __init__(self):
            self.me = "edit"

        def _predict(self, transformer):
            return lambda x: (self.me, transformer, x)

    class W:
        reuse = {"next": 0, "skip": frozenset(), "prev": None, "reused": 0}

    for cls, want in ((Static, ("T", 1)), (Method, ("edit", "T", 1))):
        m = cls()
        mlx_worker.install_reuse(W(), m)
        assert m._predict("T")(1) == want, cls.__name__

"""🧽 Texture-fix VAEs for Qwen-Image 2.1 and Krea 2 (qwen21_vae_fix.py): the folder mflux reads it from, when the engine asks for it,
and that the fast engine's reloads keep it. (That its weights decode exactly as diffusers' AutoencoderKLQwenImage21 does
was checked with MLX on the CPU: max difference 4e-6 for both the txt2img and edit VAEs; Krea 2's against
AutoencoderKLQwenImage: 1.7e-6. Dec 2026.)"""
import os
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import qwen21_vae_fix as fix  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def test_folder_links_the_downloaded_files():
    with tempfile.TemporaryDirectory() as d:
        snap = Path(d) / "models--madebyollin--x" / "snapshots" / "abc"
        snap.mkdir(parents=True)
        for f in fix.FILES:
            (snap / f).write_text(f)
        root = Path(fix.folder_for(snap))
        assert (root / "vae" / "config.json").read_text() == "config.json"
        assert (root / "vae" / "diffusion_pytorch_model.safetensors").exists()
        assert Path(fix.folder_for(snap)) == root  # again: nothing changes
        (snap / "vae").mkdir()
        for f in fix.FILES:
            (snap / "vae" / f).write_text(f)
        assert Path(fix.folder_for(snap, "vae")) == snap  # UltraFlux: its own vae/ folder is read as it is
        os.remove(snap / "config.json")
        try:
            fix.folder_for(snap)
            raise AssertionError("a missing file should be said")
        except FileNotFoundError:
            pass


def test_engine_asks_only_for_qwen21_and_when_on():
    import engine
    e = engine.Engine.__new__(engine.Engine)
    e.texture_vae = True
    assert e._texture_vae_root({"family": "ernie"}) is None
    e.ultraflux_vae = False  # 🔬 UltraFlux is off unless switched on
    assert e._texture_vae_root({"family": "zimage"}) is None and e._texture_vae_root({"family": "flux"}) is None
    e.texture_vae = False
    assert e._texture_vae_root({"family": "krea2"}) is None
    assert e._texture_vae_root({"family": "qwen21"}) is None


def test_engine_offline_without_download_uses_own_vae(monkeypatch=None):
    import engine
    import net
    huggingface_hub = sys.modules.get("huggingface_hub") or types.ModuleType("huggingface_hub")
    sys.modules.setdefault("huggingface_hub", huggingface_hub)
    e = engine.Engine.__new__(engine.Engine)
    e.texture_vae = True
    old = getattr(huggingface_hub, "snapshot_download", None)

    def missing(*a, **k):
        raise FileNotFoundError("not here")

    huggingface_hub.snapshot_download = missing
    try:
        assert e._texture_vae_root({"family": "qwen21"}, allow_download=False) is None
        was = net.is_online()
        net._online = False
        try:
            e._texture_vae_root({"family": "qwen21"}, allow_download=True)
            raise AssertionError("offline with downloads allowed: retried online")
        except engine.UserError as err:
            assert "offline" in str(err)
        finally:
            net._online = was
    finally:
        if old is None:
            del huggingface_hub.snapshot_download
        else:
            huggingface_hub.snapshot_download = old


def test_worker_and_app_wiring():
    html = (ROOT / "app" / "renderer" / "index.html").read_text()
    w = (ROOT / "backend" / "mlx_worker.py").read_text()
    assert 'vae_fix=msg.get("vae_fix")' in w
    assert "qwen21_vae_fix.apply_to(self.model, vae_fix" in w and 'family=self.family' in w
    assert 'self.family in ("qwen21", "krea2", "zimage", "flux")' in w
    assert set(fix.FIXES) == {"qwen21", "krea2", "zimage", "flux"} and "Apache" in fix.FIXES["krea2"]["licence"]
    assert fix.FIXES["zimage"] is fix.ULTRAFLUX and fix.files_of(fix.ULTRAFLUX) == ["vae/config.json", "vae/diffusion_pytorch_model.safetensors"]
    assert 'v-model="opts.ultraflux_vae"' in html
    assert "self.key[:5]" in w and "repo, base, loras, variant, q = self.key\n" not in w  # reloads keep the VAE
    e = (ROOT / "backend" / "engine.py").read_text()
    assert '"vae_fix": vae_fix' in e
    assert 'v-model="opts.texture_vae"' in html


def test_asked_at_the_models_download():
    import engine
    e = engine.Engine.__new__(engine.Engine)
    assert engine.Engine.vae_fix_info("ernie") is None
    info = engine.Engine.vae_fix_info("krea2")
    assert info and info["kind"] == "texture" and info["mb"] == 254 and info["setting"] == "texture_vae"
    assert engine.Engine.vae_fix_info("zimage")["kind"] == "ultraflux"
    try:
        e.download_vae_fix("ernie")
        raise AssertionError("no decoder for ERNIE")
    except engine.UserError:
        pass
    src = (ROOT / "backend" / "engine.py").read_text()
    assert '"vae_fix": fixes.get(v["family"])' in src
    b = (ROOT / "backend" / "bee_backend.py").read_text()
    assert 'kind == "vae_fix_get"' in b and '"vae_fix_get"' in b.split("HEAVY = (")[1].split(")")[0]
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    assert "const fixAsk = await this.vaeFixAsk(m);" in app and 'runJob("vae_fix_get"' in app

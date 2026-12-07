"""✂️ AlphaAnything smart cut-out (16 GB Macs): the LoRA weight, the Endpoint-Aware alpha and the wiring."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import alpha_mlx  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_lora_weight_matches_the_configured_alpha():
    cfg = {"lora": {"rank": 64, "alpha": 128}}
    assert alpha_mlx.lora_scale(cfg, {}) == 2.0                                  # no metadata: mflux uses alpha = rank
    meta = {"lora_adapter_metadata": json.dumps({"transformer.r": 64, "transformer.lora_alpha": 128})}
    assert alpha_mlx.lora_scale(cfg, meta) == 1.0                                # the file says it already
    meta = {"lora_adapter_metadata": json.dumps({"r": 64, "lora_alpha": 64})}
    assert alpha_mlx.lora_scale(cfg, meta) == 2.0
    assert alpha_mlx.group_count(96) == 32 and alpha_mlx.group_count(24) == 24


def test_wired_in():
    e = (ROOT / "engine.py").read_text()
    assert 'if finder == "alphaanything":' in e and "def alpha_anything(self, image, describe" in e
    assert '"rgba": {"alpha": files[alpha_mlx.ALPHA_FILE]' in e and "ALPHA_MIN_RAM = 7.5" in e  # (8 GB Macs since 1.6.43)
    w = (ROOT / "mlx_worker.py").read_text()
    assert "def _rgba(self, rgba):" in w and "alpha_mlx.decode_rgba(self.model.vae, packed, self._alpha)" in w
    assert 'self.w.final = (latents, int(config.height), int(config.width))' in w
    b = (ROOT / "bee_backend.py").read_text()
    assert 'a.get("finder") != "alphaanything"' in b and 'eng._cut_describe = a.get("describe")' in b
    a = (ROOT.parent / "app" / "renderer" / "app.js").read_text()
    assert 'id: "alphaanything"' in a and "(this.sys.ram_gb || 0) >= 7.5" in a
    h = (ROOT.parent / "app" / "renderer" / "index.html").read_text()
    assert 'v-model="post.cut.describe"' in h


def test_cross_attention_in_slices():
    """A 1024 picture's 16,384 tokens in one attention asked Metal for an 8 GB buffer (its limit is 4 GB) on the
    8 GB Mac: the queries go in slices, each slice's scores well under that."""
    src = (Path(__file__).resolve().parents[1] / "alpha_mlx.py").read_text()
    assert "for i in range(0, qt.shape[2], step)" in src and "2 ** 27" in src
    heads, tokens = 8, 128 * 128
    step = max(256, int(2 ** 27 // (heads * tokens)))
    assert heads * step * tokens * 4 < 2 ** 32 // 4  # each slice's float32 scores: under a quarter of the limit

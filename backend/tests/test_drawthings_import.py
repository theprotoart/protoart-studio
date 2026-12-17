"""🎨 From Draw Things: its models folder read (custom.json, custom_lora.json, catalogue names), each file sorted."""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import drawthings_import as D  # noqa: E402


def test_scan():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for n in ("flux_2_klein_4b_q8p.ckpt", "sd_xl_base_1.0_q6p_q8p.ckpt", "my_merge_q6p_q8p.ckpt", "cool_style_lora_f16.ckpt",
                  "clip_vit_l14_f16.ckpt", "flux_1_vae_f16.ckpt", "wan_v2.1_14b_q8p.ckpt", "z_image_1.0_q8p.ckpt"):
            (d / n).write_bytes(b"x" * 100)
        (d / "custom.json").write_text(json.dumps([{"name": "My Merge", "file": "my_merge_q6p_q8p.ckpt", "version": "sdxl_base_v0.9"}]))
        (d / "custom_lora.json").write_text(json.dumps([{"name": "Cool style", "file": "cool_style_lora_f16.ckpt", "version": "flux2_4b"}]))
        r = D.scan([str(d)], {"flux2_klein_mlx_q4": "FLUX.2 Klein 4B"})
        by = {Path(i["file"]).name: i for i in r["items"]}
        assert by["flux_2_klein_4b_q8p.ckpt"]["action"] == "download" and by["flux_2_klein_4b_q8p.ckpt"]["app_model"] == "flux2_klein_mlx_q4"
        assert "FLUX.2 Klein 4B" in by["flux_2_klein_4b_q8p.ckpt"]["note"]
        assert by["sd_xl_base_1.0_q6p_q8p.ckpt"]["app_model"] == "sdxl_int8"
        m = by["my_merge_q6p_q8p.ckpt"]
        assert m["name"] == "My Merge" and m["imported"] and m["action"] == "original" and m["family"] == "sdxl"
        l = by["cool_style_lora_f16.ckpt"]
        assert l["kind"] == "lora" and l["family"] == "flux2" and l["action"] == "export" and l["name"] == "Cool style"
        assert by["clip_vit_l14_f16.ckpt"]["kind"] == "helper" and by["flux_1_vae_f16.ckpt"]["kind"] == "helper"
        assert by["wan_v2.1_14b_q8p.ckpt"]["action"] == "none"
        assert by["z_image_1.0_q8p.ckpt"]["action"] == "original" and by["z_image_1.0_q8p.ckpt"]["app_model"] is None

"""⚡ Few-step (turbo) LoRAs: their step count found from the name or the file's notes, and MOSS-Image set to it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_few_steps_of():
    import loras
    assert loras.few_steps_of("moss_image_sft_4step_v2.0_rank1_bf16") == 4
    assert loras.few_steps_of("HaDeS-MOSS-Turbo-8steps-v1.0") == 8
    assert loras.few_steps_of("MOSS-Image-SFT-8-steps-dmd") == 8
    assert loras.few_steps_of("MOSS-Image SFT 4-step LoRA v2.0 (akhaliq/MOSS-Image-SFT-4-steps)") == 4
    for no in ("pixel_art_v3", "dress_50steps", "stepmom", "", None):
        assert loras.few_steps_of(no) is None


def test_wired():
    root = Path(__file__).resolve().parents[2]
    lo = (root / "backend" / "loras.py").read_text()
    assert '"nsfw_auto", "few_steps")' in lo and 'facts["few_steps"] = few' in lo
    js = (root / "app" / "renderer" / "app.js").read_text()
    assert "loraTurboApply(name) {" in js and 'm.family !== "moss" || row.family !== "moss"' in js
    assert "Object.assign(this.form, { steps: row.few_steps, cfg: 1, sampler: \"er_sde\" })" in js
    assert js.count("this.loraTurboApply(") >= 2  # (both ways of adding a LoRA)

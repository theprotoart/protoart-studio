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
    assert "Object.assign(this.form, { steps: row.few_steps, cfg: 1, sampler: smp })" in js
    assert 'const smp = dt ? dt.sampler : /dmd/i.test(name) ? "flow_euler" : "er_sde";' in js  # (DMD: plain Euler)
    assert js.count("this.loraTurboApply(") >= 2  # (both ways of adding a LoRA)


def test_moss_best_quality_loads_its_mini_turbo():
    root = Path(__file__).resolve().parents[2]
    js = (root / "app" / "renderer" / "app.js").read_text()
    assert 'url: "https://civitai.com/models/3077665?modelVersionId=3507917"' in js  # (Apache-2.0, fetched on first use)
    assert "this.defaultTurboApply();" in js and "if (!t || loadJSON(t.off, false)) return;" in js
    assert 'off: "protoart.mossMiniOff"' in js and "saveJSON(t.off, true)" in js and "saveJSON(t.off, false)" in js
    html = (root / "app" / "renderer" / "index.html").read_text()
    assert '@click="form.loras.splice(i,1)"' not in html and '@click="loraRemove(i)"' in html
    import engine
    assert "4 steps" in engine.MODELS["moss_mlx"]["label"]


def test_moss_base_turbo_and_sdxl_dmd2():
    root = Path(__file__).resolve().parents[2]
    js = (root / "app" / "renderer" / "app.js").read_text()
    # MOSS-Image · Base: lodestones' 8-step DMD2 LoRA (Kromoss repo, Apache-2.0) on by default
    assert 'moss_base_mlx: { name: "moss_base_8steps_dmd2_lora"' in js and 'file: "*8-steps-dmd2-lora.safetensors|lora_dmd2.safetensors|8-steps-dmd-lora.safetensors"' in js
    # SDXL DMD2: offered (non-commercial), never on by default
    assert 'const SDXL_DMD2 = { name: "dmd2_sdxl_4step_lora_fp16"' in js and "DEFAULT_TURBO" in js
    i = js.index("const DEFAULT_TURBO"); assert "dmd2_sdxl" not in js[i:js.index("};", i)]
    assert "m.fast_mode && this.fastDefault && !this.sdxlDmd2On()" in js
    bb = (root / "backend" / "bee_backend.py").read_text()
    assert '("lodestones/Kromoss", "*8-steps-dmd2-lora.safetensors|lora_dmd2.safetensors|8-steps-dmd-lora.safetensors"): "moss"' in bb
    assert '("tianweiy/DMD2", "dmd2_sdxl_4step_lora_fp16.safetensors"): "sdxl"' in bb
    assert "HfApi().list_repo_files(repo)" in bb
    import loras
    assert loras.few_steps_of("moss_base_8steps_dmd2_lora") == 8 and loras.few_steps_of("dmd2_sdxl_4step_lora_fp16") == 4


def test_default_turbo_at_start_too():
    js = (Path(__file__).resolve().parents[2] / "app" / "renderer" / "app.js").read_text()
    # the model open when the app starts gets its turbo too (Mac: MOSS-Image · Base was open, nothing was fetched)
    assert "await this.refreshLoras();\n        this.defaultTurboApply();" in js

"""🖥 Protoart Studio PC (one codebase with the Mac app): the edition switch, the PC's model list, device and dtype
choices, and the PC models' generate call (with a stand-in pipeline)."""
import os
import subprocess
import sys
import threading
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pc_models  # noqa: E402
import platform_info  # noqa: E402

R = Path(__file__).resolve().parents[2]


def _edition(value):
    env = dict(os.environ, PROTOART_EDITION=value)
    out = subprocess.run([sys.executable, "-c", "import platform_info as p; print(p.EDITION, p.NAME, p.IS_PC)"],
                         cwd=str(R / "backend"), env=env, capture_output=True, text=True, check=True).stdout.split()
    return out


def test_edition_switch():
    assert _edition("pc") == ["pc", "Protoart", "Studio", "PC", "True"]
    assert _edition("mac") == ["mac", "Protoart", "Studio", "Mac", "False"]


def test_pc_list_keeps_the_mac_ids_on_diffusers():
    import engine
    import pc_worker
    mac = pc_models.for_edition(engine.MODELS, False)
    assert mac is engine.MODELS  # the Mac app is unchanged
    pc = pc_models.for_edition(engine.MODELS, True)
    for kept in ("sd15", "sdxl_int8", "anima_turbo", "zimage_turbo_mlx_q4", "flux2_klein_mlx_q4", "flux2_klein9b_mlx_q4",
                 "flux3_klein_mlx_q4", "qwen21_turbo_mlx_q4", "krea2_turbo_mlx_q4", "fibo2_turbo_mlx_q4",
                 "ideogram4_mlx_q4", "ernie_turbo_mlx_q4", "flux_fill_mlx", "flux_schnell_mlx_q4", "h3_image"):
        assert kept in pc, kept
    assert "kromoss_mlx" not in pc
    assert pc["moss_mlx"]["mlx_repo"] == "OpenMOSS-Team/MOSS-Image-SFT" and not pc["moss_mlx"]["moss"]
    assert pc["moss_base_mlx"]["mlx_base"] == "moss-image-base" and pc["moss_turbo_mlx"]["kept_as"] == "moss_mlx"
    for twin in ("flux_schnell_mlx_q3", "krea2_turbo_mlx_mixed", "ideogram4_mlx_q3", "flux_dev_mlx_q4"):
        assert pc[twin]["kept_as"] in pc and not pc[pc[twin]["kept_as"]].get("kept_as")  # usable, listed once
    assert "flux_dev_mlx_q8" in pc and not pc["flux_dev_mlx_q8"].get("kept_as")  # (Add detail's FLUX.1 upscaler model)
    z = pc["zimage_turbo_mlx_q4"]
    assert z["mlx_repo"] == "Tongyi-MAI/Z-Image-Turbo" and z["label"].endswith("· NVIDIA") and z["pc"]
    assert "4-bit" not in z["label"] and not z.get("mlx_quantize") and not z.get("mlx_patterns")
    assert pc["flux_fill_mlx"]["mlx_repo"] == "black-forest-labs/FLUX.1-Fill-dev"
    assert pc["h3_image"].get("pc_h3")
    for v in pc.values():  # every fast-engine model on the PC has a diffusers route
        if v.get("engine") == "mlx" and not v.get("flux_fill"):
            assert v["mlx_base"] in pc_worker.BASES


def test_the_pc_runs_the_fast_engine_protocol_with_pc_worker():
    env = dict(os.environ, PROTOART_EDITION="pc")
    out = subprocess.run([sys.executable, "-c", "import mlx_engine as m, sys; e = m.MlxEngine(None, None); "
                          "print(m.supported(), m.installed(), e.worker_script.name, str(m.PY) == sys.executable, "
                          "e.mflux_version()[0])"],
                         cwd=str(R / "backend"), env=env, capture_output=True, text=True, check=True).stdout.split()
    assert out == ["True", "True", "pc_worker.py", "True", "99"]


def test_all_models_follows_the_edition():
    import engine
    old = platform_info.IS_PC
    try:
        platform_info.IS_PC = True
        m = engine.all_models()
        assert m["zimage_turbo_mlx_q4"]["mlx_repo"] == "Tongyi-MAI/Z-Image-Turbo" and "kromoss_mlx" not in m
        platform_info.IS_PC = False
        m = engine.all_models()
        assert m["zimage_turbo_mlx_q4"]["mlx_repo"].startswith("mflux-community/") and "moss_turbo_mlx" in m
    finally:
        platform_info.IS_PC = old


def test_dtypes_and_device():
    import torch
    assert platform_info.half_dtype(torch, "cpu") == torch.float32
    assert platform_info.half_dtype(torch, "mps") == torch.bfloat16
    assert platform_info.torch_device(torch) in ("cpu", "cuda", "mps")
    assert platform_info.ram_gb() >= 0
    src = (R / "backend" / "engine.py").read_text()
    assert 'if device in ("mps", "cuda") else t.float32' in src  # CUDA gets half precision like the Mac's GPU
    assert "platform_info.has_mlx()" in src  # SD on MLX only on a Mac


class _FakePipe:
    def __init__(self):
        self.calls = []

    def __call__(self, **kw):
        from PIL import Image
        self.calls.append(kw)
        for i in range(kw["num_inference_steps"]):
            if "callback_on_step_end" in kw:
                kw["callback_on_step_end"](self, i, 0, {})
        return type("O", (), {"images": [Image.new("RGB", (kw["width"], kw["height"]))]})()


def test_pc_worker_turns_the_mac_requests_into_diffusers_calls(tmp_path):
    import pc_worker
    from PIL import Image
    w = pc_worker.Worker()
    sent = []
    old = pc_worker.send
    pc_worker.send = sent.append
    try:
        w.pipe, w.family, w.cls, w.repo, w.key = _FakePipe(), "zimage", "ZImagePipeline", "Tongyi-MAI/Z-Image-Turbo", ("k",)
        pic = tmp_path / "a.png"
        Image.new("RGB", (64, 64)).save(pic)
        base = {"prompt": "a fox", "width": 64, "height": 32, "steps": 3, "cfg": 1.0, "seed": 7}
        w.generate(dict(base, out=str(tmp_path / "o1.png")))
        c = w.pipe.calls[-1]
        assert c["guidance_scale"] == 0.0 and c["num_inference_steps"] == 3 and (tmp_path / "o1.png").exists()
        assert [m["step"] for m in sent if m.get("type") == "progress"] == [1, 2, 3]
        # 🖼 image to image: the Mac keeps `image_strength` of the picture, diffusers adds `strength` of noise
        made = {}
        w._from_pipe = lambda name: made.setdefault(name, _FakePipe())
        w.generate(dict(base, out=str(tmp_path / "o2.png"), init_image=str(pic), image_strength=0.7))
        c = made["ZImageImg2ImgPipeline"].calls[-1]
        assert abs(c["strength"] - 0.3) < 1e-9 and c["image"].size == (64, 32)
        # ✏️ edit with words on Klein: the pictures go in as `image`
        w.family = "flux2"
        w.generate(dict(base, out=str(tmp_path / "o3.png"), image_paths=[str(pic), str(pic)], negative_prompt="x", cfg=4))
        c = w.pipe.calls[-1]
        assert isinstance(c["image"], list) and len(c["image"]) == 2 and "negative_prompt" not in c
        # 🖌 inpaint: the painted area on Klein's inpaint pipeline
        w.generate(dict(base, out=str(tmp_path / "o4.png"), init_image=str(pic), mask_path=str(pic), image_strength=0.2))
        assert "mask_image" in made["Flux2KleinInpaintPipeline"].calls[-1]
        # a model diffusers can't run says so plainly
        try:
            w.load({"base": "moss-image", "label": "MOSS-Image"})
            raise AssertionError("loaded a model with no PC route")
        except RuntimeError as e:
            assert "doesn't run on the PC yet" in str(e)
    finally:
        pc_worker.send = old


def test_pc_video_and_h3_are_wired():
    src = (R / "backend" / "engine.py").read_text()
    assert "pc_h3.clip(prompt" in src and "pc_h3.picture(p_run" in src and "pc_video.clip(mid" in src
    import pc_video
    assert set(pc_video.PC_MODELS) == {"ltx23_q4", "wan22_5b", "ltx25_q4"}
    import video_more
    old = platform_info.IS_PC
    try:
        platform_info.IS_PC = True
        by = {c["id"]: c for c in video_more.choices(48)}
        assert set(by) == {"ltx23_q4", "wan22_5b", "ltx25_q4"} and not by["ltx25_q4"]["fits"] and by["wan22_5b"]["fits"]
        assert True and video_more.ready("ltx23_q4") and not video_more.needs_ffmpeg("ltx23_q4")
    finally:
        platform_info.IS_PC = old


def test_pc_h3_continue_joins_the_clips(tmp_path):
    import wave
    import numpy as np
    import pc_h3
    from PIL import Image
    frames = [Image.new("RGB", (64, 32), (i * 20, 0, 0)) for i in range(5)]
    pc_h3._write_mp4(frames, tmp_path / "a.mp4")
    pc_h3._write_mp4(frames[::-1], tmp_path / "b.mp4")
    last = pc_h3._last_frame(tmp_path / "a.mp4")
    assert last.size == (64, 32)
    n = pc_h3._join(tmp_path / "a.mp4", tmp_path / "b.mp4", tmp_path / "ab.mp4")
    assert n == 9  # 5 + 5, less the new part's first frame (the same picture as the clip's last)
    pc_h3._write_wav(np.zeros((2, 4800), np.float32), 48000, tmp_path / "a.wav")
    pc_h3._write_wav(np.zeros((2, 4800), np.float32), 48000, tmp_path / "b.wav")
    pc_h3._join_wav(tmp_path / "a.wav", tmp_path / "b.wav", tmp_path / "ab.wav")
    with wave.open(str(tmp_path / "ab.wav")) as w:
        assert w.getnframes() == 4800 + 4800 - 2000 and w.getnchannels() == 2


def test_pc_training_uses_ai_toolkit(tmp_path):
    import json
    import pc_train
    assert len(pc_train.AITK["commit"]) == 40
    assert pc_train.arch_for({"family": "flux2", "mlx_base": "flux2-klein-9b"})[0] == "flux2_klein_9b"
    assert pc_train.arch_for({"family": "flux2", "mlx_base": "flux2-klein-4b"})[0] == "flux2_klein_4b"
    assert pc_train.arch_for({"family": "zimage"})[0] == "zimage" and pc_train.arch_for({"family": "moss"})[0] == "moss_image"
    assert pc_train.arch_for({"family": "sd15"}) is None  # (SD 1.5 / SDXL: the app's own PyTorch trainer)
    (tmp_path / "requirements_base.txt").write_text(
        "torch==2.6\ntorchao==0.10.0\ngit+https://github.com/huggingface/diffusers.git@c943837899b16cbae2f619b8dd4f7bb6f07dd81a\n"
        "#comment\npeft==0.18.1\n")
    (tmp_path / "requirements.txt").write_text("-r requirements_base.txt\nscipy==1.12.0\n")
    r = pc_train._requirements(tmp_path)
    assert "torch==2.6" not in r and "torchao==0.10.0" in r and "scipy==1.12.0" in r and "peft==0.18.1" in r
    assert "diffusers @ https://github.com/huggingface/diffusers/archive/c943837899b16cbae2f619b8dd4f7bb6f07dd81a.zip" in r
    cfg = pc_train.job_config("me", "zimage", "Tongyi-MAI/Z-Image-Turbo", tmp_path / "d", tmp_path / "o", 800, 1e-4, 16,
                              1024, "ohwx")
    p = cfg["config"]["process"][0]
    assert p["model"]["arch"] == "zimage" and p["train"]["steps"] == 800 and p["network"]["linear"] == 16
    assert p["datasets"][0]["caption_ext"] == "txt" and p["train"]["disable_sampling"]
    json.dumps(cfg)  # (written as JSON, which AI Toolkit's YAML reader reads)
    src = (R / "backend" / "trainer.py").read_text()
    assert "pc_train.train(spec, items, _caption_for" in src
    m = pc_train.STEP_RE.search("training:  12%|█▏        | 96/800 [01:02<07:40,  1.53it/s, lr: 1.0e-04 loss: 3.1e-01]")
    assert m and m.group(1) == "96" and m.group(2) == "800"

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


def test_pc_list_drops_mac_only_models_and_adds_its_own():
    import engine
    mac = pc_models.for_edition(engine.MODELS, False)
    assert mac is engine.MODELS and "flux2_klein_pc" not in mac  # the Mac app is unchanged
    pc = pc_models.for_edition(engine.MODELS, True)
    assert {"sd15", "sdxl_int8", "anima_turbo", "flux2_klein_pc", "zimage_turbo_pc"} <= set(pc)
    for gone in ("zimage_turbo_mlx_q4", "flux2_klein_mlx_q4", "h3_image", "moss_turbo_mlx", "flux_fill_mlx"):
        assert gone not in pc
    assert all(v.get("engine") not in ("mlx", "h3") for v in pc.values())
    for k, v in pc_models.SPECS.items():
        assert v["license"] == "Apache-2.0" and v["repo"] and v["family"] in ("flux2", "zimage")


def test_all_models_follows_the_edition():
    import engine
    old = platform_info.IS_PC
    try:
        platform_info.IS_PC = True
        ids = set(engine.all_models())
        assert "zimage_turbo_pc" in ids and "zimage_turbo_mlx_q4" not in ids
        platform_info.IS_PC = False
        ids = set(engine.all_models())
        assert "zimage_turbo_mlx_q4" in ids and "zimage_turbo_pc" not in ids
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
            kw["callback_on_step_end"](self, i, 0, {})
        return type("O", (), {"images": [Image.new("RGB", (kw["width"], kw["height"]))]})()


def test_generate_calls_the_pipeline_the_way_each_model_wants():
    steps = []
    p = _FakePipe()
    img = pc_models.generate(p, pc_models.SPECS["zimage_turbo_pc"], "a fox", 64, 32, 3, 1.0, 7, "cpu",
                             on_step=lambda i, n: steps.append(i))
    assert img.size == (64, 32) and steps == [1, 2, 3]
    assert p.calls[0]["guidance_scale"] == 0.0 and p.calls[0]["num_inference_steps"] == 3
    pc_models.generate(p, pc_models.SPECS["flux2_klein_pc"], "a fox", 64, 64, 4, 1.0, 7, "cpu")
    assert p.calls[1]["guidance_scale"] == 1.0
    stop = threading.Event()
    stop.set()
    pc_models.generate(p, pc_models.SPECS["flux2_klein_pc"], "a fox", 64, 64, 2, 1.0, 7, "cpu", cancel=stop)
    assert getattr(p, "_interrupt", False)  # Stop interrupts diffusers at the next step

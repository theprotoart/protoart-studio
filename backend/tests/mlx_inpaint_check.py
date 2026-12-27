"""🖌 (Not a test the runner picks up: needs MLX + mflux.) Each fast family: painted half drawn, the rest kept, with
mflux's real schedulers / Krea 2 steppers and a stand-in model. Run: python backend/tests/mlx_inpaint_check.py"""
import sys; import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import mlx.core as mx, numpy as np
from PIL import Image, ImageDraw
from mflux.models.common.config.config import Config
from mflux.models.common.config.model_config import ModelConfig
from mflux.models.common.latent_creator.latent_creator import LatentCreator
import mlx_inpaint
W = H = 256
Image.new("RGB", (W, H), (120, 60, 30)).save("/tmp/pic.png")
m = Image.new("L", (W, H), 0); ImageDraw.Draw(m).rectangle((0, 0, 127, 255), fill=255); m.save("/tmp/mask.png")
ENC = {"flux2": (1, 32, H // 8, W // 8), "zimage": (1, 16, H // 8, W // 8), "krea2": (1, 16, H // 8, W // 8), "flux": (1, 16, H // 8, W // 8), "ernie": (1, 32, H // 8, W // 8)}
class BN:
    running_mean = mx.zeros(128); running_var = mx.ones(128); eps = 0.0
class VAE: bn = BN()
class Model: vae = VAE(); tiling_config = None
for fam, shp in ENC.items():
    CLEAN = mx.full(shp, -2.0)
    LatentCreator.encode_image = staticmethod(lambda vae, image_path, height, width, tiling_config=None, C=CLEAN: C)
    lc = mlx_inpaint.latent_creator(fam)
    try:
        with mlx_inpaint.masked_steps(Model(), fam, "/tmp/pic.png", "/tmp/mask.png", 7, W, H, blur=0.0):
            lat = (lc.prepare_packed_latents(seed=7, height=H, width=W, batch_size=1)[0] if fam == "flux2" else lc.create_noise(7, H, W)).astype(mx.float32)
            sig = mx.array(np.linspace(1, 0, 9, dtype=np.float32))
            if fam == "krea2":
                from mflux.models.krea2.model.krea2_sampler import EulerStepper
                st = EulerStepper(sig)
                for i in range(8):
                    v = (lat - 5.0) / mx.maximum(sig[i], 1e-3); lat = st.step(i, lat, v, lat - sig[i] * v)
            else:
                cfg = Config(width=W, height=H, guidance=0.0, scheduler="linear", model_config=ModelConfig.z_image_turbo(), num_inference_steps=8)
                for t in cfg.time_steps:
                    s = cfg.scheduler.sigmas[t]; v = (lat - 5.0) / mx.maximum(s, 1e-3)
                    lat = cfg.scheduler.step(noise=v, timestep=t, latents=lat)
        a = np.array(lat).astype(np.float32)
        # inside: 5; outside: the clean -2 (packed): look at value range
        vals = np.unique(np.round(a, 2))
        print(fam, lat.shape, "values", vals[:4], vals[-2:])
    except Exception as e:
        print(fam, "ERROR", type(e).__name__, e)

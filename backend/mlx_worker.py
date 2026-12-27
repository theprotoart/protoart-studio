"""Fast engine: runs ERNIE-Image, FLUX.1 and FLUX.2 [klein] natively on the Apple GPU with MLX (via the open-source
mflux library), the same kind of engine Draw Things uses, instead of PyTorch.

Runs as its own process with its own Python environment (backend/.venv-mlx), because mflux
needs different library versions than the main engine. Talks JSON lines over stdin/stdout:

  in : {"cmd": "load", "repo": ..., "revision": None, "base": "ernie-image-turbo", "loras": [[path, scale], ...],
        "low_ram": bool}
       {"cmd": "generate", "prompt", "negative_prompt", "width", "height", "steps", "cfg", "seed",
        "out": "/tmp/x.png", "preview": bool}
       {"cmd": "cancel"}        (stops the current image)
       {"cmd": "quit"}
  out: {"type": "status"|"progress"|"preview"|"done"|"error"|"loaded", ...}
"""
import gc
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_out_lock = threading.Lock()
cancel = threading.Event()


def send(msg):
    with _out_lock:
        sys.stdout.write(json.dumps(msg) + "\n")
        sys.stdout.flush()


class Cancelled(Exception):
    pass


FLUX_BASES = ("schnell", "dev", "krea-dev")
FLUX2_BASES = ("flux2-klein-4b", "flux2-klein-9b", "flux2-klein-9b-kv", "flux2-klein-base-4b", "flux2-klein-base-9b")

# The models whose generate_image takes a scheduler, so they get the flow samplers in samplers.MFLUX_FLOW (Krea 2,
# FLUX 3, Ideogram 4 and FIBO 2 sample their own way)
MFLUX_SAMPLER_FAMILIES = frozenset({"flux", "flux2", "zimage", "qwen", "qwen21", "ernie", "fibo"})

# Every other model mflux can run is built and used the same way: its class, made with the model's config (found by
# its mflux name, e.g. "z-image-turbo"), a folder of weights and LoRAs, then generate_image(...). So a newer model is
# a catalog entry (its mflux name and, if mflux names its class differently, "module:Class"), not new code here.
GENERIC = {
    "zimage": "mflux.models.z_image.variants.z_image:ZImage",
    "qwen21": "mflux.models.qwen21.variants.txt2img.qwen_image_21:QwenImage21",
    "krea2": "mflux.models.krea2.variants.txt2img.krea2:Krea2",
    "fibo2": "mflux.models.fibo2.variants.txt2img.fibo2:Fibo2",
    "ideogram4": "mflux.models.ideogram4.variants.txt2img.ideogram4:Ideogram4",
}
GENERIC_BASES = (("z-image", "zimage"), ("qwen-image-2.1", "qwen21"), ("krea-2", "krea2"), ("fibo2", "fibo2"), ("ideogram-4", "ideogram4"))


IDEOGRAM_PRESETS = {12: "V4_TURBO_12", 20: "V4_DEFAULT_20", 48: "V4_QUALITY_48"}


def _family(base, cls=None):
    if cls:
        return "generic"
    if base in FLUX_BASES:
        return "flux"
    if base in FLUX2_BASES or str(base).startswith("flux2-klein"):
        return "flux2"
    if str(base).startswith("flux3"):
        return "flux3"
    for prefix, fam in GENERIC_BASES:
        if str(base).startswith(prefix):
            return fam
    return "ernie"


def _preview_key(w):
    """🖼 What a model's preview colours are learned and kept under: its family, or its model class / base for one
    the app doesn't know by name (a model added to fast_models.json)."""
    fam = getattr(w, "family", "") or "generic"
    if fam == "generic":
        return "cls:" + str(getattr(w, "cls_path", "") or getattr(w, "base", "") or "unknown")
    return fam


def _learn_preview(w, out):
    """🖼 After a picture: learn how this model's latents map to colours (preview.learn), for its next live previews."""
    st = getattr(w, "hooks_state", {}) or {}
    grid, key = st.get("final_grid"), st.get("final_key")
    if grid is None or not key or not out:
        return
    try:
        import preview
        from PIL import Image
        with Image.open(out) as im:
            preview.learn(key, grid, im.convert("RGB"))
    except Exception as e:  # noqa: BLE001
        print("[mlx] preview colours not learned:", e, file=sys.stderr, flush=True)
    finally:
        st["final_grid"] = None


# 🖼 the generic-class models with a live preview: Z-Image (FLUX.1's autoencoder; it showed "the live preview shows
# here after the first steps…" all the way to the end). Qwen-Image 2.1, Krea 2, FIBO 2 and Ideogram 4: not yet.
PREVIEW_GENERIC = ("zimage",)

FAMILY_NAME = {"flux": "FLUX", "flux2": "FLUX.2", "flux3": "FLUX 3", "ernie": "ERNIE", "zimage": "Z-Image", "qwen21": "Qwen-Image 2.1",
               "krea2": "Krea 2", "fibo2": "FIBO 2", "ideogram4": "Ideogram 4", "generic": "the model"}


# ♻️ Step reuse (TeaCache-style, as mflux's own StepCache): on some steps the model's last answer is used again
# instead of running the model, and the sampler still takes its normal step with it. A quarter of the steps,
# never two in a row, never the first or last tenth, and only in runs of 10 steps or more (FLUX 3's 16, a base
# model's 30-50): about a quarter quicker, with small changes in fine detail. 4-step models (Klein, Schnell) skip nothing.
STEP_REUSE = 0.25
REUSE_MIN_STEPS = 10


def reuse_steps(first, total, ratio=STEP_REUSE):
    """Which steps (of first..total-1) reuse the last answer: evenly spread, never two in a row."""
    steps = list(range(int(first or 0), int(total)))
    n = len(steps)
    if not ratio or ratio <= 0 or n < REUSE_MIN_STEPS:
        return frozenset()
    keep = max(1, int(n * 0.1))
    eligible = steps[keep:n - keep]
    count = min(round(ratio * n), (len(eligible) + 1) // 2)
    if count <= 0:
        return frozenset()
    gap = len(eligible) / count
    return frozenset(eligible[int(k * gap + gap / 2)] for k in range(count))


def _reusing_predict(worker, make):
    """Wrap a FLUX.2 / FLUX 3 model's _predict (one call per step, after guidance) so planned steps reuse the last answer."""
    def wrapped(transformer):
        predict = make(transformer)

        def run(*args, **kw):
            st = worker.reuse
            i = st["next"]
            st["next"] = i + 1
            if i in st["skip"] and st["prev"] is not None:
                st["reused"] += 1
                return st["prev"]
            out = predict(*args, **kw)
            st["prev"] = out if st["skip"] else None
            return out
        return run
    return wrapped


def install_reuse(worker, model):
    """♻️ on a FLUX.2 / FLUX 3 model: its own _predict, bound (a static one in text-to-picture, a method that needs
    the model in FLUX.2 Klein's photo edit), so both keep working."""
    own = getattr(model, "_predict", None)
    if callable(own) and not getattr(own, "reusing", False):
        model._predict = _reusing_predict(worker, own)
        model._predict.reusing = True


def _vae_tiles(model):
    """Low memory: the picture decoder / encoder works in tiles, as mflux's own --low-ram does (where the VAE allows it: the FLUX.2 VAE opts out and decodes in strips instead), so a
    big picture never becomes one buffer over Metal's limit ([metal::malloc] … greater than the maximum allowed buffer size)."""
    try:
        if getattr(model, "tiling_config", 0) is not None:
            return False  # no such setting, or already set
        from mflux.models.common.vae.tiling_config import TilingConfig
        if not TilingConfig.may_tile_implicitly(model):
            return False
        model.tiling_config = TilingConfig()
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[mlx] VAE tiling not set ({e})", file=sys.stderr, flush=True)
        return False


def _klein_size_check(loras, base):
    """A FLUX.2 Klein LoRA made for the other size (4B / 9B) can't fit: say so plainly instead of mflux's shape error.
    The size is read from the file's training notes (ss_base_model_version, e.g. "flux2_klein_9b") or its name."""
    import re
    import struct
    want = "9b" if "9b" in str(base) else "4b"
    for p, _ in loras:
        try:
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                meta = (json.loads(f.read(n)) if n < 100_000_000 else {}).get("__metadata__") or {}
        except (OSError, ValueError, struct.error):
            meta = {}
        text = " ".join(str(meta.get(k) or "") for k in ("ss_base_model_version", "modelspec.architecture")).lower()
        m = re.search(r"klein[^a-z0-9]?(4|9)b", text) or re.search(r"klein[^a-z0-9]?(4|9)b", Path(str(p)).name.lower())
        if m and f"{m.group(1)}b" != want:
            raise ValueError(f"{Path(str(p)).stem} is made for FLUX.2 Klein {m.group(1)}B: pick Klein {m.group(1)}B "
                             f"to use it (it can't fit Klein {want.upper()}).")


def _krea2_mixed_copy(path):
    """Is this folder 🪶 Krea 2's small copy for 8 GB Macs (made by krea2_mixed.py)?"""
    try:
        return bool(path) and os.path.exists(os.path.join(str(path), "protoart_quant.json"))
    except (TypeError, OSError):
        return False


def total_ram_gb():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        return 0.0


def bake_loras():
    """Fold LoRAs into the model's weights only on Macs with room for the bigger result (24 GB or more), unless
    PROTOART_BAKE_LORA says otherwise ("1" always, "0" never)."""
    env = os.environ.get("PROTOART_BAKE_LORA")
    if env in ("0", "1"):
        return env == "1"
    return total_ram_gb() >= 24


REDUX_REPO = "black-forest-labs/FLUX.1-Redux-dev"
REDUX_PATTERNS = ["image_encoder/*.safetensors", "image_encoder/config.json", "image_embedder/*.safetensors",
                  "image_embedder/config.json"]


def _redux_files(allow_download):
    """FLUX.1 Redux's picture reader and adapter in the Hugging Face cache (mflux reads them from there). It's gated:
    a clear message when the licence isn't accepted or no token is saved."""
    from huggingface_hub import snapshot_download
    # the exact version and files mflux loads (it pins each repo to one commit): anything else isn't found offline
    rev, pats = None, REDUX_PATTERNS
    try:
        from mflux.models.common.resolution.model_revisions import ModelRevisions
        rev = ModelRevisions.get(REDUX_REPO)
    except Exception:  # noqa: BLE001
        pass
    try:
        from mflux.models.flux.weights.flux_weight_definition import FluxReduxWeightDefinition
        pats = list(FluxReduxWeightDefinition.get_download_patterns()) or pats
    except Exception:  # noqa: BLE001
        pass
    try:
        return snapshot_download(REDUX_REPO, local_files_only=True, allow_patterns=pats, revision=rev)
    except Exception:
        if not allow_download:
            raise RuntimeError("offline: FLUX.1 Redux isn't downloaded yet")
    import huggingface_hub.constants as hc
    hc.HF_HUB_OFFLINE = False
    os.environ["HF_HUB_OFFLINE"] = "0"
    send({"type": "status", "msg": "Downloading FLUX.1 Redux (first time only, ~1 GB)…"})
    try:
        return snapshot_download(REDUX_REPO, allow_patterns=pats, revision=rev)
    except Exception as e:
        t = f"{type(e).__name__} {e}"
        if any(k in t for k in ("401", "403", "Gated", "gated", "Unauthorized")):
            raise RuntimeError("FLUX.1 Redux is gated: open huggingface.co/black-forest-labs/FLUX.1-Redux-dev, accept "
                               "its licence (FLUX.1 [dev] Non-Commercial), and save a Hugging Face token in Settings → "
                               "Models; then try again") from None
        raise
    finally:
        hc.HF_HUB_OFFLINE = True
        os.environ["HF_HUB_OFFLINE"] = "1"


def _make(cls, **kw):
    """Build an mflux model; an mflux without the bake_lora option gets the call without it."""
    try:
        return cls(**kw)
    except TypeError as e:
        if "bake_lora" in kw and "bake_lora" in str(e):
            kw.pop("bake_lora")
            return cls(**kw)
        raise


def _saved_copy(repo, bits):
    """Where a model shrunk on this Mac is kept (fast-copies/<org>--<name>-q<bits>), so it's shrunk only once."""
    from pathlib import Path
    home = Path(os.environ.get("PROTOART_HOME") or (Path.home() / ".protoartstudio"))
    return home / "fast-copies" / f"{repo.replace('/', '--')}-q{int(bits)}"


def _save_copy(model, dest, name):
    """Save the just-shrunk model (mflux's own format) for next time. Best effort: skipped without the space."""
    import shutil
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(dest.parent).free < (12 << 30):
            print(f"[mlx] not enough space to keep a shrunk copy of {name}; it's shrunk again next time", file=sys.stderr, flush=True)
            return
        part = dest.with_name(dest.name + ".part")
        shutil.rmtree(part, ignore_errors=True)
        send({"type": "status", "msg": f"Saving the shrunk {name} for next time…"})
        model.save_model(str(part))
        (part / ".protoart-done").write_text("ok")
        shutil.rmtree(dest, ignore_errors=True)
        part.rename(dest)
    except Exception as e:  # noqa: BLE001  (the picture still gets made; it's just shrunk again next time)
        print(f"[mlx] couldn't save a shrunk copy of {name}: {e}", file=sys.stderr, flush=True)


def _read_in_first(load, module):  # module: a function giving the loaded part
    """Load a part's weights and read them all into memory on the CPU before the GPU runs it. Weights are read from
    disk lazily, the first time the GPU needs them; from a slow or external drive (a model kept on another drive, as
    8 GB Macs often do) the text reader's ~4 GB then arrive inside one GPU step and macOS stops it: "GPU Timeout
    Error" (Qwen-Image 2.1's prompt reading, Dec 2026). Read on the CPU first, the GPU step has nothing to wait for."""
    import mlx.core as mx
    if not hasattr(mx, "set_default_device"):  # (a stand-in MLX in the tests)
        load()
        return
    was = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        load()
        mx.eval(module().parameters())
    finally:
        mx.set_default_device(was)


KEEP_FREE = 15 << 30  # bytes left free on this Mac's drive after a model copy (_internal_copy)


def _internal_copy(path, name, auto=True):
    """Small Macs: use a copy on this Mac's own drive of a model kept on an external drive (once).

    The fast engine reads a model's weights from disk while the graphics chip waits for them. From a slow external
    drive (37 MB/s measured) the first step of a freshly downloaded model waited so long that macOS's GPU watchdog
    stopped it ("GPU Timeout Error"). On Macs with 14 GB or more, or without the free space, the original is used."""
    import shutil
    from pathlib import Path
    src = Path(path)
    try:
        real = str(src.resolve())
    except OSError:
        return path
    if not real.startswith("/Volumes/") or not 0 < total_ram_gb() < 14:
        return path
    home = Path(os.environ.get("PROTOART_HOME") or (Path.home() / ".protoartstudio"))
    dest = home / "fast-copies" / f"{src.parent.parent.name}--{src.name}"  # models--org--name--<revision>
    if (dest / ".protoart-done").exists():
        try:  # made before the original was made again (🩹 Krea 2's remake): out of date, so the original is used
            newest = max((f.stat().st_mtime for f in src.rglob("*") if f.is_file()), default=0)
            if newest > (dest / ".protoart-done").stat().st_mtime + 60:
                print(f"[mlx] the copy of {name} on this Mac is older than the original: reading the original",
                      file=sys.stderr, flush=True)
                return path
        except OSError:
            pass
        return str(dest)
    if not auto:  # Settings → Models kept on this Mac: copying automatically is off (copies are made from there)
        return path
    files = [f for f in src.rglob("*") if f.is_file()]
    need = sum(f.stat().st_size for f in files)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # at least 15 GB left free afterwards: an 8 GB Mac runs big models with macOS swapping memory to this drive
    # (3 GB was the old margin: Krea 2's 9.3 GB copy left a Mac with 2 GB, Dec 2026)
    if shutil.disk_usage(dest.parent).free < need + KEEP_FREE:
        print(f"[mlx] not enough space to copy {name} off the external drive; reading it from there", file=sys.stderr,
              flush=True)
        return path
    part = dest.with_name(dest.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    done = 0
    for f in files:
        out = part / f.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        send({"type": "status", "msg": f"Copying {name} from the external drive to this Mac (one time): "
                                       f"{done / 2**30:.1f} of {need / 2**30:.1f} GB…"})
        shutil.copyfile(f.resolve(), out)
        done += out.stat().st_size
    (part / ".protoart-done").write_text(real)
    shutil.rmtree(dest, ignore_errors=True)
    part.rename(dest)
    return str(dest)


class Worker:
    def __init__(self):
        self.model = None
        self.key = None
        self.low_ram = False
        self.family = "ernie"
        self.revision = None
        self.quantize = None
        self.patterns = None
        self.cls_path = None
        self.f2_cache = {}   # FLUX.2: encoded prompts, so the text encoder can be dropped between prompts
        self.zi_cache = {}   # Z-Image: the same
        self.k2_cache = {}   # Krea 2 on 16 GB Macs: read prompts, kept while the picture model is loaded again
        self.k2_repo = None
        self.k2_tok = None
        self.q21_cache = {}  # Qwen-Image 2.1 on Macs under 20 GB: read prompts, kept while the picture model reloads
        self.q21_repo = None
        self.q21_tok = None
        self.q21_parted = False
        self.q21e_parted = False  # its edit model (QwenImage21Edit) on Macs under 20 GB: read with the pictures apart
        self.q21e_cache = {}
        self.path = None
        self.reuse = {"skip": frozenset(), "next": 0, "prev": None, "reused": 0, "ratio": 0.0}

    SEEDVR2_REPO = "AbstractFramework/seedvr2-3b-4bit"  # SeedVR2 3B (ByteDance, Apache-2.0), 4-bit, mflux's layout
    # 🌱 SeedVR2 7B for Macs with 32 GB or more: 8-bit (4-bit hurts the 7B badly, as its makers note), ~8 GB once
    SEEDVR2_7B_REPO = "AbstractFramework/seedvr2-7b-8bit"
    SEEDVR2_7B_MIN_RAM = 32

    def _seedvr2_path(self, a, big):
        from huggingface_hub import snapshot_download
        repo = self.SEEDVR2_7B_REPO if big else self.SEEDVR2_REPO
        try:
            return snapshot_download(repo, local_files_only=True)
        except Exception:
            if not a.get("allow_download"):
                raise RuntimeError(f"offline: SeedVR2 {'7B' if big else '3B'} isn't downloaded yet")
            import huggingface_hub.constants as hc
            hc.HF_HUB_OFFLINE = False
            os.environ["HF_HUB_OFFLINE"] = "0"
            send({"type": "status", "msg": f"🌱 Downloading SeedVR2 {'7B (first time only, ~8 GB)' if big else '3B (first time only, ~2 GB)'}…"})
            try:
                return snapshot_download(repo)
            finally:
                hc.HF_HUB_OFFLINE = True
                os.environ["HF_HUB_OFFLINE"] = "1"

    def seedvr2_frames(self, a):
        """🎞 SeedVR2 on every frame of a video (frames_dir/*.png -> out_dir, same names), one seed for all, so a still
        part stays the same from frame to frame. The model is loaded once and kept on 16 GB+ Macs; on smaller ones it's
        loaded again for each frame (its transformer is let go before each decode, as for one picture)."""
        import mlx.core as mx
        from mflux.models.common.config import ModelConfig
        from mflux.models.common.vae.tiling_config import TilingConfig
        from mflux.models.seedvr2 import SeedVR2
        import mflux.models.seedvr2.variants.upscale.seedvr2 as sv
        from mflux.utils.scale_factor import ScaleFactor
        big = a.get("size") == "7b"
        if big and 0 < total_ram_gb() < self.SEEDVR2_7B_MIN_RAM:
            raise RuntimeError(f"SeedVR2 7B needs a Mac with {self.SEEDVR2_7B_MIN_RAM} GB or more: use 3B")
        self.model, self.key = None, None
        gc.collect()
        mx.clear_cache()
        path = self._seedvr2_path(a, big)
        cfg = ModelConfig.seedvr2_7b() if big else ModelConfig.seedvr2_3b()
        keep = total_ram_gb() >= 16
        frames = sorted(Path(a["frames_dir"]).glob("*.png"))
        out_dir = Path(a["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        factor = float(a.get("factor") or 2)
        res = ScaleFactor(int(factor) if factor.is_integer() else factor)
        seed = int(a.get("seed") or 42)
        orig = sv.VAEUtil.decode
        m = None
        started = time.time()

        def build():
            mm = SeedVR2(model_path=path, model_config=cfg)
            mm.tiling_config = TilingConfig(vae_decode_tile_size=256 if not keep else 512, vae_encode_tile_size=256,
                                            vae_encode_tile_overlap=32)
            return mm

        def decode(*args, **kw):  # (small Macs: the transformer goes before decoding, as for one picture)
            if not keep and m is not None:
                m.transformer = None
                gc.collect()
                mx.clear_cache()
            return orig(*args, **kw)
        sv.VAEUtil.decode = decode
        try:
            for i, f in enumerate(frames):
                if (out_dir / f.name).exists():
                    continue  # (a run picked up again)
                if m is None or (not keep):
                    m = None
                    gc.collect()
                    mx.clear_cache()
                    m = build()
                img = m.generate_image(seed=seed, image_path=str(f), resolution=res, softness=float(a.get("softness") or 0.0))
                img.save(str(out_dir / f.name))
                each = (time.time() - started) / (i + 1)
                send({"type": "progress", "step": i + 1, "steps": len(frames)})
                send({"type": "status", "msg": f"🌱 SeedVR2 {'7B' if big else '3B'}: frame {i + 1} of {len(frames)} · about "
                                               f"{max(1, round(each * (len(frames) - i - 1) / 60))} min to go"})
        finally:
            sv.VAEUtil.decode = orig
            m = None
            gc.collect()
            mx.clear_cache()
        return str(out_dir)

    def seedvr2(self, a):
        """🌱 SeedVR2 (ByteDance, Apache-2.0): a one-step diffusion upscaler that makes up real detail (skin, hair,
        fabric). On an 8 GB M1: 768 -> 1536 in ~4 minutes, peak 5.4 GB, once the 3B transformer is let go before the
        picture is decoded and the decoder works in 256-pixel tiles (with both loaded it ran out of graphics memory)."""
        import mlx.core as mx
        from huggingface_hub import snapshot_download
        from mflux.models.common.config import ModelConfig
        from mflux.models.common.vae.tiling_config import TilingConfig
        from mflux.models.seedvr2 import SeedVR2
        import mflux.models.seedvr2.variants.upscale.seedvr2 as sv
        from mflux.utils.scale_factor import ScaleFactor
        self.model, self.key = None, None
        gc.collect()
        mx.clear_cache()
        mx.set_cache_limit(1 << 30)
        big = a.get("size") == "7b"  # 🌱 SeedVR2 7B (32 GB+ Macs)
        if big and 0 < total_ram_gb() < self.SEEDVR2_7B_MIN_RAM:
            raise RuntimeError(f"SeedVR2 7B needs a Mac with {self.SEEDVR2_7B_MIN_RAM} GB or more: use 3B")
        path = self._seedvr2_path(a, big)
        send({"type": "status", "msg": f"🌱 SeedVR2 {'7B ' if big else ''}is adding detail…"})
        m = SeedVR2(model_path=path, model_config=ModelConfig.seedvr2_7b() if big else ModelConfig.seedvr2_3b())
        m.tiling_config = TilingConfig(vae_decode_tile_size=256, vae_encode_tile_size=256, vae_encode_tile_overlap=32)
        orig = sv.VAEUtil.decode

        def decode(*args, **kw):  # the transformer is done after its one step: let it go before decoding
            m.transformer = None
            gc.collect()
            mx.clear_cache()
            send({"type": "status", "msg": "🌱 SeedVR2: putting the bigger picture together…"})
            return orig(*args, **kw)
        sv.VAEUtil.decode = decode
        try:
            factor = float(a.get("factor") or 2)
            img = m.generate_image(seed=int(a.get("seed") or 42), image_path=a["image"],
                                   resolution=ScaleFactor(int(factor) if factor.is_integer() else factor),
                                   softness=float(a.get("softness") or 0.0))
            img.save(a["out"])
        finally:
            sv.VAEUtil.decode = orig
            m = None
            gc.collect()
            mx.clear_cache()
        return a["out"]

    def fibo_caption(self, a):
        """✍️ Bria's FIBO-vlm (mflux's FiboVLM; a Qwen3-VL model trained to write FIBO's JSON captions, ~8 GB, shrunk to
        4-bit while loading) turns plain words into a FIBO 2.0 caption. The picture model is let go first and FIBO-vlm
        afterwards: on an 8 GB Mac it peaks at ~8.5 GB and takes ~9 minutes a caption."""
        import mlx.core as mx
        self.model, self.key = None, None
        gc.collect()
        mx.clear_cache()
        import huggingface_hub.constants as hc
        was = hc.HF_HUB_OFFLINE, os.environ.get("HF_HUB_OFFLINE")
        if a.get("allow_download"):
            hc.HF_HUB_OFFLINE = False
            os.environ["HF_HUB_OFFLINE"] = "0"
        try:
            from mflux.models.fibo_vlm.model.fibo_vlm import FiboVLM
            send({"type": "status", "msg": "✍️ Loading FIBO-vlm, the caption writer (the first time it downloads ~8 GB)…"})
            vlm = FiboVLM(quantize=4)
            send({"type": "status", "msg": "✍️ FIBO-vlm is writing the caption (several minutes on an 8 GB Mac)…"})
            if a.get("image"):  # 🔁 Remix: a caption of this picture (with what to change, if anything was typed)
                from PIL import Image
                im = Image.open(a["image"]).convert("RGB")
                im.thumbnail((1024, 1024))
                cap = vlm.inspire(image=im, prompt=str(a.get("prompt") or "") or None, seed=int(a.get("seed") or 42))
            else:
                cap = vlm.generate(prompt=str(a.get("prompt") or ""), seed=int(a.get("seed") or 42))
        finally:
            hc.HF_HUB_OFFLINE = was[0]
            if was[1] is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = was[1]
            vlm = None
            gc.collect()
            mx.clear_cache()
        return cap

    def load(self, repo, base="ernie-image-turbo", loras=None, low_ram=False, force=False, allow_download=False,
             label=None, size_gb=None, revision=None, variant=None, quantize=None, patterns=None, cls=None, save_copy=False,
             vae_fix=None):
        loras = [tuple(x) for x in (loras or [])]
        variant = variant or None
        if force and vae_fix is None:  # reloaded after reading a prompt: the same VAE as before
            vae_fix = getattr(self, "vae_fix", None)
        self.vae_fix = vae_fix or None
        key = (repo, base, tuple(loras), variant, quantize, vae_fix or None)
        if revision is not None or not force:
            self.revision = revision
        if not force:
            self.quantize, self.patterns = quantize, patterns
        if self.model is not None and self.key == key and not force:
            return
        import mlx.core as mx
        from mflux.models.common.config import ModelConfig
        self.family = _family(base, cls)
        self.cls_path = cls or GENERIC.get(self.family)
        name = label or FAMILY_NAME[self.family]
        if not (self.key and (self.key[0], self.key[1], self.key[3]) == (key[0], key[1], key[3])):
            # another model (or its edit / plain variant, which reads prompts differently): its read prompts don't apply
            self.f2_cache = {}
            self.zi_cache = {}

        self.model = None
        gc.collect()
        mx.clear_cache()
        path = repo
        if "/" in repo and not os.path.exists(repo):
            from huggingface_hub import snapshot_download
            try:
                path = snapshot_download(repo, local_files_only=True, revision=self.revision,
                                         allow_patterns=getattr(self, "patterns", None))
            except Exception:
                if not allow_download:
                    raise RuntimeError(f"offline: {name} isn't downloaded yet")
                import huggingface_hub.constants as hc
                hc.HF_HUB_OFFLINE = False
                os.environ["HF_HUB_OFFLINE"] = "0"
                send({"type": "status", "msg": f"Downloading {name} (first time only, ~{size_gb or '?'} GB)…"})
                try:
                    path = snapshot_download(repo, revision=self.revision, allow_patterns=getattr(self, "patterns", None))
                finally:
                    hc.HF_HUB_OFFLINE = True
                    os.environ["HF_HUB_OFFLINE"] = "1"
        path = _internal_copy(path, name, getattr(self, "auto_copy", True))
        send({"type": "status", "msg": f"Loading {name} (fast engine)…"})
        t0 = time.time()
        import lokr_mlx  # LoKr files (Flow-DPO…) aren't mflux's: attached after the model is built
        if self.family == "flux2":
            _klein_size_check(loras, base)
        # LoKr files (Flow-DPO, FLUX.2 Klein ones from ai-toolkit with BFL names…) are attached by lokr_mlx, exactly
        lokrs = [(p, s) for p, s in loras if str(p).endswith(".safetensors") and lokr_mlx.is_lokr(p)]
        plain = [(p, s) for p, s in loras if (p, s) not in lokrs]
        lora_kw = dict(lora_paths=[p for p, _ in plain] or None, lora_scales=[float(s) for _, s in plain] or None)
        if plain and not bake_loras():
            # Keep LoRAs as small add-ons beside the 4-bit model instead of folding them in: folding re-saves every
            # touched layer at 8 bits (a 4-bit step is too coarse for the LoRA's change), which doubles the model's
            # size. On an 8 GB Mac that pushed ERNIE into swap (80–110 s a step instead of ~10–20). Unfolded, the
            # whole LoRA is applied too (folding kept only part of it), for a little extra work per step.
            lora_kw["bake_lora"] = False
        if self.family == "flux":
            from mflux.models.flux.variants.txt2img.flux import Flux1
            config = {"schnell": ModelConfig.schnell, "dev": ModelConfig.dev, "krea-dev": ModelConfig.krea_dev}[base]()
            q = getattr(self, "quantize", None)  # official full-size files: shrink while loading (FLUX.1 Dev)
            klass = Flux1
            if variant == "redux":  # 🧲 FLUX.1 Redux: reference pictures as extra prompt tokens (its ~1 GB first)
                from mflux.models.flux.variants.redux.flux_redux import Flux1Redux
                _redux_files(allow_download)
                klass = Flux1Redux
            elif variant == "fill":  # 🖌 FLUX.1 Fill: its shrunk copy (flux_fill_copy.py), already rounded
                from mflux.models.flux.variants.fill.flux_fill import Flux1Fill
                klass, config, q = Flux1Fill, ModelConfig.dev_fill(), None
            self.model = _make(klass, model_path=path, model_config=config, **({"quantize": int(q)} if q else {}), **lora_kw)
        elif self.family == "flux2":
            # "edit": the same weights, but it also looks at reference pictures (Image to image → Edit with words)
            from mflux.models.flux2.variants import Flux2Klein, Flux2KleinEdit
            cls = Flux2KleinEdit if variant == "edit" else Flux2Klein
            config = ModelConfig.flux2_klein_4b() if base == "flux2-klein-4b" else ModelConfig.from_name(base)
            self.f2_parted = bool(low_ram and str(base).startswith("flux2-klein-9b") and 0 < total_ram_gb() < 14)
            if self.f2_parted:
                # 🪶 Klein 9B on an 8 GB Mac: the picture model without its Qwen3-8B text reader (read on its own: see
                # generate), so the two (~4.6 + ~5 GB at 4-bit) are never in memory together
                self.model = self._flux2_without_reader(cls, path, config, lora_kw)
            else:
                self.model = _make(cls, model_path=path, model_config=config, **lora_kw)
            self._cache_flux2_prompts(self.model)
        elif self.family == "flux3":
            # FLUX 3 Image Klein (5.6B, Qwen3-VL-4B text encoder): "edit" also reads up to 10 reference pictures.
            # It keeps its own prompt cache, so on small Macs the text encoder can go while it draws (see _Hooks).
            from mflux.models.flux3.variants import Flux3Klein, Flux3KleinEdit
            cls = Flux3KleinEdit if variant == "edit" else Flux3Klein
            self.model = _make(cls, model_path=path, model_config=ModelConfig.from_name(base), **lora_kw)
        elif self.cls_path:
            import importlib
            mod, _, name = self.cls_path.partition(":")
            if not (mod == "mflux" or mod.startswith("mflux.")) or not name.isidentifier():
                raise ValueError(f"{self.cls_path} isn't a fast-engine model class")
            klass = getattr(importlib.import_module(mod), name)
            q = getattr(self, "quantize", None)  # full-size files: shrink while loading
            saved = _saved_copy(repo, q) if q and save_copy else None
            if saved and (saved / ".protoart-done").exists():  # shrunk once already: read the saved copy
                path, q = str(saved), None
                send({"type": "status", "msg": f"Loading {name} (its {self.quantize}-bit copy on this Mac)…"})
            elif saved:
                send({"type": "status", "msg": f"Shrinking {name} to {q}-bit (first time only; it's saved for next time)…"})
            self.q21_parted = bool(self.family == "qwen21" and low_ram and variant != "edit")
            self.q21e_parted = bool(low_ram and variant == "edit" and ".qwen21." in str(self.cls_path))
            if self.q21e_parted:
                # ✏️ Qwen-Image 2.1 editing on an 8-16 GB Mac: the picture model alone; the prompt is read together
                # with the pictures by the Qwen3-VL reader on its own first (see generate)
                if self.q21_repo != repo:
                    self.q21e_cache, self.q21_repo = {}, repo
                self.model = self._qwen21_edit_without_reader(klass, path, base, lora_kw)
            elif self.q21_parted:
                # 🪶 Qwen-Image 2.1 on an 8-16 GB Mac: the picture model (~4.8 GB at 4-bit) without its Qwen3-VL-8B
                # text reader (~5 GB at 4-bit), which reads each new prompt on its own (see generate)
                if self.q21_repo != repo:
                    self.q21_cache, self.q21_repo = {}, repo
                self.model = self._qwen21_without_reader(klass, path, base, lora_kw)
            elif self.family == "krea2" and str(variant or "").startswith("control:"):
                # 🦴 / 🌊 Krea 2 with a Control-LoRA (a pose or depth checkpoint: a wider input projection plus deltas,
                # mflux's Krea2Controlnet), the control picture's latent beside the image latent at every step.
                # variant = "control:<checkpoint file>|<strength>". Needs the whole model with its reader (24 GB+).
                from mflux.models.krea2.variants.controlnet.krea2_controlnet import Krea2Controlnet
                cfile, _, strength = str(variant)[len("control:"):].rpartition("|")
                send({"type": "status", "msg": "Loading Krea 2 with its " + ("pose" if "pose" in cfile.lower() else "depth")
                                               + " control (fast engine)…"})
                self.model = _make(Krea2Controlnet, model_path=path, model_config=ModelConfig.krea2_controlnet_depth(),
                                   controlnet_path=cfile, controlnet_strength=float(strength or 1.0),
                                   **({"quantize": int(q)} if q else {}), **lora_kw)
                saved = None  # (never saved as the plain shrunk copy: the control is merged into it)
            elif self.family == "krea2" and _krea2_mixed_copy(path):
                # 🪶 Krea 2's small copy for 8 GB Macs (krea2_mixed.py): its picture model alone, the reader read apart
                if self.k2_repo != repo:
                    self.k2_cache, self.k2_repo = {}, repo
                self.model = self._krea2_mixed_build(klass, path, base, lora_kw)
            elif self.family == "krea2" and low_ram:
                # 🪶 Krea 2 on a 16 GB Mac: the picture model without its 8 GB text reader (read on its own: see generate)
                if self.k2_repo != repo:
                    self.k2_cache, self.k2_repo = {}, repo
                self.model = self._krea2_without_reader(klass, path, base, int(q) if q else None, lora_kw)
            else:
                self.model = _make(klass, model_path=path, model_config=ModelConfig.from_name(base),
                                   **({"quantize": int(q)} if q else {}), **lora_kw)
            if saved and q and not loras:
                _save_copy(self.model, saved, name)
            if self.family == "zimage":
                self._cache_zimage_prompts(self.model)
        else:
            from mflux.models.ernie_image import ErnieImage
            config = ModelConfig.ernie_image_turbo() if base == "ernie-image-turbo" else ModelConfig.ernie_image()
            self.model = _make(ErnieImage, model_path=path, model_config=config, **lora_kw)
        if vae_fix and self.family in ("qwen21", "krea2", "zimage", "flux") and getattr(self.model, "vae", None) is not None:
            # 🧽 the texture-fix VAE (Qwen-Image 2.1, Krea 2) or 🔬 UltraFlux's (Z-Image, FLUX.1) in place of the
            # model's own (qwen21_vae_fix.py): finer texture
            import qwen21_vae_fix
            try:
                n = qwen21_vae_fix.apply_to(self.model, vae_fix, edit=variant == "edit", family=self.family)
                print(f"[mlx] texture-fix VAE: {n} weights", file=sys.stderr, flush=True)
            except Exception as e:  # noqa: BLE001  (the model's own VAE is kept)
                print(f"[mlx] texture-fix VAE not used: {e}", file=sys.stderr, flush=True)
        for p, sc in lokrs:
            n = lokr_mlx.apply(self.model, p, float(sc))
            print(f"[mlx] LoKr {os.path.basename(str(p))}: {n} layers at {float(sc):g}", file=sys.stderr, flush=True)
        self.key = key
        self.path = path
        self.low_ram = bool(low_ram)
        if self.low_ram:
            mx.set_cache_limit(1 << 30)
            _vae_tiles(self.model)
        if self.family in ("flux2", "flux3"):
            install_reuse(self, self.model)
        self.model.callbacks.register(_Hooks(self))
        send({"type": "status", "msg": f"{name} ready ({time.time() - t0:.0f}s)"})
        print(f"[mlx] loaded {repo} in {time.time() - t0:.1f}s low_ram={self.low_ram}", file=sys.stderr, flush=True)

    @staticmethod
    def _krea2_defs():
        """Krea 2's weight list split in two: (the text reader alone, everything else)."""
        from mflux.models.krea2.weights.krea2_weight_definition import Krea2WeightDefinition as D
        comps = D.get_components()
        reader = [c for c in comps if c.name == "text_encoder"]
        rest = [c for c in comps if c.name != "text_encoder"]
        ReaderOnly = type("Krea2ReaderOnly", (D,), {"get_components": staticmethod(lambda: reader)})
        NoReader = type("Krea2NoReader", (D,), {"get_components": staticmethod(lambda: rest)})
        return D, ReaderOnly, NoReader

    def _krea2_without_reader(self, klass, path, base, q, lora_kw):
        """Krea 2 built as mflux builds it (Krea2Initializer.init), minus the Qwen3-VL-4B text reader: it's kept at full
        precision (~8 GB; shrinking it makes pictures follow the prompt less well), so on a 16 GB Mac it's loaded on its
        own to read the prompt and freed before the ~6.5 GB picture model loads. Peak ~9 GB instead of ~16."""
        import mlx.core as mx
        from mflux.models.common.config import ModelConfig
        from mflux.models.common.weights.loading.weight_applier import WeightApplier
        from mflux.models.common.weights.loading.weight_loader import WeightLoader
        from mflux.models.krea2.krea2_initializer import Krea2Initializer as I
        from mflux.models.krea2.model.krea2_transformer.transformer import Krea2Transformer
        from mflux.models.qwen.model.qwen_vae.qwen_vae import QwenVAE
        from mlx import nn
        D, _, NoReader = self._krea2_defs()
        cfg = ModelConfig.from_name(base)
        m = klass.__new__(klass)
        nn.Module.__init__(m)
        I._init_config(m, cfg)
        weights = WeightLoader.load(weight_definition=NoReader, model_path=path,
                                    download_patterns=D.get_download_patterns(cfg.model_name))
        I._init_tokenizers(m, path)
        m.vae = QwenVAE()
        m.transformer = Krea2Transformer(**(cfg.transformer_overrides or {}))
        m.bits = WeightApplier.apply_and_quantize(weights=weights, quantize_arg=q, weight_definition=NoReader,
                                                  models={"vae": m.vae, "transformer": m.transformer})
        I._apply_lora(m, lora_kw.get("lora_paths"), lora_kw.get("lora_scales"), lora_kw.get("bake_lora", True), weights)
        del weights
        mx.eval(m.vae.parameters(), m.transformer.parameters())
        m.text_encoder = None
        self.k2_tok = m.tokenizers
        gc.collect()
        mx.clear_cache()
        return m

    def _krea2_mixed_build(self, klass, path, base, lora_kw):
        """🪶 Krea 2's small copy: built as Krea2Initializer builds Krea 2, with the copy's unevenly shrunk picture model
        and decoder (krea2_mixed.load_picture_parts) and no text reader (read apart: _krea2_read_prompt). LoRAs stay
        live adapters on its shrunk layers (nothing to fold them into)."""
        import types as _types
        import krea2_mixed
        import mlx.core as mx
        from mflux.models.common.config import ModelConfig
        from mflux.models.krea2.krea2_initializer import Krea2Initializer as I
        from mlx import nn
        m = klass.__new__(klass)
        nn.Module.__init__(m)
        I._init_config(m, ModelConfig.from_name(base))
        I._init_tokenizers(m, path)
        m.transformer, m.vae = krea2_mixed.load_picture_parts(path)
        m.bits = 2
        I._apply_lora(m, lora_kw.get("lora_paths"), lora_kw.get("lora_scales"), False,
                      _types.SimpleNamespace(dense_component=lambda name: None))
        n = krea2_mixed.attach_detail_fix(m.transformer, path)  # 🩹 after the LoRAs: it wraps whatever is there
        if n:
            print(f"[mlx] Krea 2 detail fix: {n} layers", file=sys.stderr, flush=True)
        m.text_encoder = None
        self.k2_tok = m.tokenizers
        gc.collect()
        mx.clear_cache()
        return m

    def _krea2_read_prompt(self, prompt, negative_prompt, guidance):
        """Krea 2 (16 GB Macs): load only the text reader, read the prompt into self.k2_cache, free the reader.
        (Its small copy for 8 GB Macs has an 8-bit reader of its own: krea2_mixed.load_reader.)"""
        import mlx.core as mx
        from mflux.models.common.weights.loading.weight_applier import WeightApplier
        from mflux.models.common.weights.loading.weight_loader import WeightLoader
        from mflux.models.krea2.model.krea2_text_encoder.prompt_encoder import Krea2PromptEncoder
        from mflux.models.krea2.model.krea2_text_encoder.text_encoder import Krea2TextEncoder
        if _krea2_mixed_copy(self.path):
            import krea2_mixed
            reader = krea2_mixed.load_reader(self.path)
        else:
            _, ReaderOnly, _ = self._krea2_defs()
            weights = WeightLoader.load(weight_definition=ReaderOnly, model_path=self.path)
            reader = Krea2TextEncoder()
            WeightApplier.apply_and_quantize(weights=weights, quantize_arg=None, weight_definition=ReaderOnly,
                                             models={"text_encoder": reader})
            del weights
        if len(self.k2_cache) > 16:
            self.k2_cache.clear()
        Krea2PromptEncoder.encode_prompt_pair(prompt=prompt, negative_prompt=negative_prompt, guidance=guidance,
                                              tokenizer=self.k2_tok["qwen3vl"], text_encoder=reader,
                                              prompt_cache=self.k2_cache)
        del reader
        gc.collect()
        mx.clear_cache()

    def _krea2_vision_places(self, given=None):
        """Where Qwen3-VL's vision tower may be: Krea's own text reader download has it (text_encoder/*.safetensors,
        keys visual.*); else the same reader from Qwen (Qwen3-VL-4B-Instruct) if it's on this Mac."""
        out = [given] if given else []
        if self.path:
            p = Path(self.path)
            out += [p / "text_encoder", p.parent / "Krea-2-Turbo (original files)" / "text_encoder"]
        try:
            from huggingface_hub import snapshot_download
            out.append(snapshot_download("Qwen/Qwen3-VL-4B-Instruct", local_files_only=True,
                                         allow_patterns=["*.safetensors", "config.json"]))
        except Exception:  # noqa: BLE001
            pass
        return out

    def _krea2_edit_read(self, prompt, pictures, grounding_px, given=None):
        """✏️ Krea 2 editing: the instruction read together with the pictures (Qwen3-VL's vision tower beside Krea 2's
        text reader), kept in self.k2_cache under krea2_edit.cache_key. The picture model is out of memory meanwhile
        unless its own reader is loaded (big Macs)."""
        import krea2_edit
        import mlx.core as mx
        from PIL import Image
        found = krea2_edit.find_vision(self._krea2_vision_places(given))
        if not found:
            raise RuntimeError("Krea 2 editing needs Krea 2's original text reader (text_encoder from Krea's download, "
                               "which also reads pictures) or Qwen3-VL-4B-Instruct on this Mac")
        m = self.model
        reader = getattr(m, "text_encoder", None) if m is not None else None
        own = reader is None
        if own:
            if _krea2_mixed_copy(self.path):
                import krea2_mixed
                reader = krea2_mixed.load_reader(self.path)
            else:
                from mflux.models.common.weights.loading.weight_applier import WeightApplier
                from mflux.models.common.weights.loading.weight_loader import WeightLoader
                from mflux.models.krea2.model.krea2_text_encoder.text_encoder import Krea2TextEncoder
                _, ReaderOnly, _ = self._krea2_defs()
                weights = WeightLoader.load(weight_definition=ReaderOnly, model_path=self.path)
                reader = Krea2TextEncoder()
                WeightApplier.apply_and_quantize(weights=weights, quantize_arg=None, weight_definition=ReaderOnly,
                                                 models={"text_encoder": reader})
                del weights
        vision = krea2_edit.load_vision(found)
        try:
            pics = [Image.open(p).convert("RGB") for p in pictures]
            tok = (self.k2_tok or getattr(m, "tokenizers", None) or {})["qwen3vl"]
            emb = krea2_edit.encode_grounded(reader, vision, getattr(tok, "tokenizer", tok), prompt, pics, grounding_px)
        finally:
            del vision
            if own:
                del reader
            gc.collect()
            mx.clear_cache()
        if len(self.k2_cache) > 16:
            self.k2_cache.clear()
        self.k2_cache[(krea2_edit.cache_key(prompt, pictures, grounding_px), None, 1.0)] = (emb, None)
        print(f"[mlx] Krea 2 edit: read the words with {len(pictures)} picture(s), {emb.shape[1]} tokens "
              f"(vision from {found[0]})", file=sys.stderr, flush=True)

    @staticmethod
    def _qwen21_defs():
        """Qwen-Image 2.1's weight list split in two: (the whole list, the text reader alone, everything else)."""
        from mflux.models.qwen21.weights.qwen21_weight_definition import (
            Qwen21NoTextEncoderWeightDefinition as NoReader, Qwen21WeightDefinition as D)
        reader = [c for c in D.get_components() if c.name == "text_encoder"]
        ReaderOnly = type("Qwen21ReaderOnly", (D,), {"get_components": staticmethod(lambda: reader)})
        return D, ReaderOnly, NoReader

    def _qwen21_without_reader(self, klass, path, base, lora_kw):
        """Qwen-Image 2.1 built as mflux builds it (Qwen21Initializer.init), minus its Qwen3-VL-8B text reader, so the
        two halves of the 4-bit download (~4.8 GB picture model, ~5 GB reader) are never in memory together on an 8 GB
        Mac. The prompt is read beforehand by _qwen21_read_prompt into the shared prompt cache: the same pictures."""
        import mlx.core as mx
        from mflux.models.common.compute_precision import ComputePrecision
        from mflux.models.common.config import ModelConfig
        from mflux.models.common.resolution.path_resolution import PathResolution
        from mflux.models.qwen21.model.qwen21_transformer.qwen21_transformer import Qwen21Transformer
        from mflux.models.qwen21.model.qwen21_vae.qwen21_vae import Qwen21VAE
        from mflux.models.qwen21.qwen21_initializer import Qwen21Initializer as I
        from mlx import nn
        _, _, NoReader = self._qwen21_defs()
        root = PathResolution.resolve(path, NoReader.get_download_patterns())
        if root is None:
            raise ValueError("Qwen-Image 2.1's files weren't found")
        m = klass.__new__(klass)
        nn.Module.__init__(m)
        I.init_config(m, ModelConfig.from_name(base))
        m.small_text_encoder = False
        I._init_tokenizers(m, str(root))
        m.vae = Qwen21VAE()
        m.transformer = Qwen21Transformer()
        I.load_components(m, Path(root), NoReader, None, validate=True)
        I.apply_lora(m, lora_kw.get("lora_paths"), lora_kw.get("lora_scales"), lora_kw.get("bake_lora", True))
        m.compute_precision = ComputePrecision(None)
        m.text_encoder = None
        m.prompt_cache = self.q21_cache
        self.q21_tok = m.tokenizers
        self.q21_root = Path(root)
        gc.collect()
        mx.clear_cache()
        return m

    @staticmethod
    def _q21e_key(prompt, images):
        """Qwen-Image 2.1 edit: what a read prompt is kept under (the words and the very pictures it was read with)."""
        import hashlib
        return (prompt or "",) + tuple(hashlib.sha1(im.tobytes()).hexdigest() + f"{im.size}{im.mode}" for im in images)

    @staticmethod
    def _q21e_pictures(image_paths, resolution=1024):
        """The reference pictures exactly as QwenImage21Edit.generate_image hands them to its prompt reader."""
        from PIL import Image
        from mflux.models.qwen21.latent_creator.qwen_image21_latent_creator import QwenImage21LatentCreator as L
        from mflux.utils.exif_orientation import open_oriented
        out = []
        for p in image_paths:
            im = open_oriented(p).convert("RGBA")
            out.append(im.resize(L.dimensions(resolution, im.width / im.height), Image.Resampling.LANCZOS))
        return out

    def _qwen21_edit_without_reader(self, klass, path, base, lora_kw):
        """QwenImage21Edit built as QwenImage21Initializer.init builds it, minus its Qwen3-VL-8B reader (~5 GB at
        4-bit), which reads the prompt together with the pictures on its own first (_qwen21_edit_read). The model's
        prompt reading is pointed at those read prompts: the same edits as with everything loaded."""
        import json as _json
        import mlx.core as mx
        from mflux.models.common.compute_precision import ComputePrecision
        from mflux.models.common.config import ModelConfig
        from mflux.models.common.resolution.path_resolution import PathResolution
        from mflux.models.common.tokenizer import TokenizerLoader
        from mflux.models.common.weights.loading.safetensors_reader import SafetensorsReader
        from mflux.models.qwen21.model.qwen21_text_encoder.processor import QwenImage21Processor
        from mflux.models.qwen21.model.qwen21_transformer.qwen_image21_transformer import QwenImage21Transformer
        from mflux.models.qwen21.model.qwen21_vae.vae import QwenImage21VAE
        from mflux.models.qwen21.qwen21_initializer import Qwen21Initializer as I
        from mflux.models.qwen21.weights.qwen_image21_weight_definition import (
            QwenImage21NoTextEncoderWeightDefinition as NoReader, QwenImage21WeightDefinition as D)
        from mlx import nn
        root = PathResolution.resolve(path, D.get_download_patterns())
        if root is None:
            raise ValueError("Qwen-Image 2.1's files weren't found")
        root = Path(root)
        m = klass.__new__(klass)
        nn.Module.__init__(m)
        I.init_config(m, ModelConfig.from_name(base))
        m._checkpoint_path = str(root)
        m.small_text_encoder = False
        cfgs = {n: _json.loads((root / n / "config.json").read_text()) for n in ("vae", "transformer", "text_encoder")}
        m._component_configs = {n: cfgs[n] for n in ("vae", "transformer")}
        m.tokenizers = TokenizerLoader.load_all(D.get_tokenizers(), str(root))
        m.processor = QwenImage21Processor(root / "processor", m.tokenizers["qwen21"].tokenizer)
        m.text_encoder = None
        m.vae = QwenImage21VAE(cfgs["vae"])
        m._vae_stored_dtype = SafetensorsReader.stored_float_dtype(root / "vae")
        m.transformer = QwenImage21Transformer(cfgs["transformer"])
        I.load_components(m, root, NoReader, None, validate=True)
        I.apply_lora(m, lora_kw.get("lora_paths"), lora_kw.get("lora_scales"), lora_kw.get("bake_lora", True))
        m.compute_precision = ComputePrecision(None)
        self.q21e_root, self.q21e_cfg, self.q21e_proc = root, cfgs["text_encoder"], m.processor
        cache, key = self.q21e_cache, self._q21e_key

        def encode(prompt, images):  # (in place of the model's own: the prompts were read beforehand)
            k = key(prompt, images)
            if k not in cache:
                raise RuntimeError("Qwen-Image 2.1's edit prompt wasn't read first (its text reader is loaded apart)")
            return cache[k]

        m._encode_prompt = encode
        gc.collect()
        mx.clear_cache()
        return m

    def _qwen21_edit_read(self, prompts, images):
        """Qwen-Image 2.1 edit (Macs under 20 GB): load only the Qwen3-VL reader, read each prompt with the pictures
        into self.q21e_cache, free it."""
        import types as _types
        import mlx.core as mx
        from mflux.models.qwen21.model.qwen21_text_encoder.prompt_encoder import QwenImage21PromptEncoder
        from mflux.models.qwen21.model.qwen21_text_encoder.text_encoder import QwenImage21TextEncoder
        from mflux.models.qwen21.qwen21_initializer import Qwen21Initializer as I
        from mflux.models.qwen21.weights.qwen_image21_weight_definition import QwenImage21WeightDefinition as D
        reader = [c for c in D.get_components() if c.name == "text_encoder"]
        ReaderOnly = type("QwenImage21ReaderOnly", (D,), {"get_components": staticmethod(lambda: reader)})
        holder = _types.SimpleNamespace(text_encoder=QwenImage21TextEncoder(self.q21e_cfg), bits=None)
        _read_in_first(lambda: I.load_components(holder, self.q21e_root, ReaderOnly, None, validate=True), lambda: holder.text_encoder)
        if len(self.q21e_cache) > 8:
            self.q21e_cache.clear()
        for p in prompts:
            k = self._q21e_key(p, images)
            if k in self.q21e_cache:
                continue
            emb, slots = QwenImage21PromptEncoder.encode(p, images, self.q21e_proc, holder.text_encoder)
            mx.eval(emb, slots)
            self.q21e_cache[k] = (emb, slots)
        holder.text_encoder = None
        del holder
        gc.collect()
        mx.clear_cache()

    def _qwen21_read_prompt(self, prompts):
        """Qwen-Image 2.1 (Macs under 20 GB): load only the text reader, read the prompts into self.q21_cache, free it."""
        import types as _types
        import mlx.core as mx
        from mflux.models.qwen21.model.qwen21_text_encoder.qwen21_prompt_encoder import Qwen21PromptEncoder
        from mflux.models.qwen21.model.qwen21_text_encoder.qwen21_text_encoder import Qwen21TextEncoder
        from mflux.models.qwen21.qwen21_initializer import Qwen21Initializer as I
        _, ReaderOnly, _ = self._qwen21_defs()
        holder = _types.SimpleNamespace(text_encoder=Qwen21TextEncoder(), bits=None)
        _read_in_first(lambda: I.load_components(holder, self.q21_root, ReaderOnly, None, validate=True), lambda: holder.text_encoder)
        if len(self.q21_cache) > 16:
            self.q21_cache.clear()
        for p in prompts:
            if p in self.q21_cache:
                continue
            emb, mask = Qwen21PromptEncoder.encode_prompt(prompt=p, prompt_cache={}, tokenizer=self.q21_tok["qwen21"],
                                                          text_encoder=holder.text_encoder)
            mx.eval(emb, mask)
            self.q21_cache[p] = (emb, mask)  # (under the prompt as given: an empty one too)
        holder.text_encoder = None
        del holder
        gc.collect()
        mx.clear_cache()

    @staticmethod
    def _flux2_reader_def():
        """FLUX.2 Klein's weight list with only the text reader in it."""
        from mflux.models.flux2.weights.flux2_weight_definition import Flux2KleinWeightDefinition as D
        reader = [c for c in D.get_components() if c.name == "text_encoder"]
        return type("Flux2ReaderOnly", (D,), {"get_components": staticmethod(lambda: reader)})

    def _flux2_without_reader(self, klass, path, config, lora_kw):
        """FLUX.2 Klein built as mflux builds it (Flux2Initializer.init), minus the Qwen3 text reader: mflux's own
        small-text-encoder road skips the reader's weights, and no small encoder is put in its place."""
        import mlx.core as mx
        from mflux.models.common.compute_precision import ComputePrecision
        from mflux.models.flux2.flux2_initializer import Flux2Initializer as I
        from mlx import nn
        m = klass.__new__(klass)
        nn.Module.__init__(m)
        I._init_config(m, config)
        m.small_text_encoder = True  # mflux's flag for "no Qwen3 reader": its loader and weight list leave it out
        weights = I._load_weights_without_text_encoder(path)
        I._init_tokenizers(m, path)
        I._init_models(m)
        I._apply_weights(m, weights, None)
        m.small_decoder = False
        I._apply_lora(m, lora_kw.get("lora_paths"), lora_kw.get("lora_scales"), lora_kw.get("bake_lora", True), weights)
        m.compute_precision = ComputePrecision(None)
        del weights
        m.small_text_encoder = False
        m.text_encoder = None
        self.f2_tok = m.tokenizers
        gc.collect()
        mx.clear_cache()
        return m

    def _flux2_read_prompt(self, klass, config, prompt, guidance):
        """Klein 9B (8 GB Macs): load only the text reader, read the prompt into the FLUX.2 prompt cache, free it."""
        import types as _types
        import mlx.core as mx
        from mflux.models.common.weights.loading.weight_applier import WeightApplier
        from mflux.models.common.weights.loading.weight_loader import WeightLoader
        from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder
        ReaderOnly = self._flux2_reader_def()
        weights = WeightLoader.load(weight_definition=ReaderOnly, model_path=self.path)
        te = Qwen3TextEncoder(**(config.text_encoder_overrides or {}))
        WeightApplier.apply_and_quantize(weights=weights, quantize_arg=None, weight_definition=ReaderOnly,
                                         models={"text_encoder": te})
        del weights
        reader = _types.SimpleNamespace(tokenizers=self.f2_tok, text_encoder=te)
        if len(self.f2_cache) > 16:
            self.f2_cache.clear()
        self.f2_cache[(prompt, bool(guidance is not None and guidance > 1.0))] = klass._encode_prompt_pair(
            reader, prompt=prompt, negative_prompt=None, guidance=guidance)
        del reader, te
        gc.collect()
        mx.clear_cache()

    def _cache_flux2_prompts(self, m):
        """FLUX.2 encodes the prompt on every picture and has no prompt cache of its own: keep the encoded prompts
        here, so on small Macs the ~2 GB text encoder can be dropped while the picture is made (see _Hooks)."""
        orig = m._encode_prompt_pair
        cache = self.f2_cache

        def encode(*, prompt, negative_prompt, guidance):
            k = (prompt, bool(guidance is not None and guidance > 1.0))
            if k not in cache:
                if len(cache) > 16:
                    cache.clear()
                cache[k] = orig(prompt=prompt, negative_prompt=negative_prompt, guidance=guidance)
            return cache[k]

        m._encode_prompt_pair = encode   # a plain function: MLX keeps it as an attribute, not a weight

    def _cache_zimage_prompts(self, m):
        """Z-Image: keep encoded prompts, so on small Macs its Qwen3 text encoder (~2.2 GB at 4-bit) can be dropped
        while the picture is made and the 6B picture model has the memory to itself (see _Hooks)."""
        orig = m._encode_prompts
        cache = self.zi_cache

        def encode(*, prompt, negative_prompt, guidance):
            k = (prompt, (negative_prompt or "") if guidance and guidance > 1.0 else "", bool(guidance and guidance > 1.0))
            if k not in cache:
                if len(cache) > 16:
                    cache.clear()
                cache[k] = orig(prompt=prompt, negative_prompt=negative_prompt, guidance=guidance)
            return cache[k]

        m._encode_prompts = encode

    def _reload_zimage_text_encoder(self):
        """Bring back only Z-Image's text encoder for a new prompt (instead of reloading the whole model)."""
        from mflux.models.common.weights.loading.weight_applier import WeightApplier
        from mflux.models.common.weights.loading.weight_loader import WeightLoader
        from mflux.models.z_image.model.z_image_text_encoder.text_encoder import TextEncoder
        from mflux.models.z_image.weights.z_image_weight_definition import ZImageWeightDefinition
        weights = WeightLoader.load(weight_definition=ZImageWeightDefinition, model_path=self.path)
        comp = next(c for c in ZImageWeightDefinition.get_components() if c.name == "text_encoder")
        te = TextEncoder()
        WeightApplier.apply_and_quantize_single(weights=weights, model=te, component=comp, quantize_arg=None)
        del weights
        self.model.text_encoder = te

    def _reload_flux2_text_encoder(self):
        """Bring back only FLUX.2 Klein's text encoder (Qwen3, ~2 GB at 4-bit) for a new prompt: on 8 GB Macs low-memory
        mode drops it while drawing, and reloading the whole model for each new prompt re-read 4 GB or more."""
        from mflux.models.common.weights.loading.weight_applier import WeightApplier
        from mflux.models.common.weights.loading.weight_loader import WeightLoader
        from mflux.models.flux2.model.flux2_text_encoder.qwen3_text_encoder import Qwen3TextEncoder
        from mflux.models.flux2.weights.flux2_weight_definition import Flux2KleinWeightDefinition
        m = self.model
        if getattr(m, "small_text_encoder", False):
            raise RuntimeError("small text encoder")
        weights = WeightLoader.load(weight_definition=Flux2KleinWeightDefinition, model_path=self.path)
        comp = next(c for c in Flux2KleinWeightDefinition.get_components() if c.name == "text_encoder")
        te = Qwen3TextEncoder(**m.model_config.text_encoder_overrides)
        q = getattr(self, "quantize", None)
        WeightApplier.apply_and_quantize_single(weights=weights, model=te, component=comp,
                                                quantize_arg=int(q) if q else None)
        del weights
        m.text_encoder = te

    def _rgba(self, rgba):
        """✂️ The final latents through the FLUX.2 decoder with AlphaAnything's alpha branch -> an RGBA picture."""
        import json as _json
        import numpy as np
        import mlx.core as mx
        from PIL import Image
        import alpha_mlx
        key = rgba["alpha"]
        if getattr(self, "_alpha_key", None) != key:
            cfg = _json.loads(open(rgba["config"]).read())
            self._alpha, self._alpha_key = alpha_mlx.AlphaBranch(mx.load(key), cfg), key
        lat, h, w = self.final
        packed = lat.reshape(lat.shape[0], h // 16, w // 16, lat.shape[-1]).transpose(0, 3, 1, 2)
        mx.clear_cache()
        rgb, alpha = alpha_mlx.decode_rgba(self.model.vae, packed, self._alpha)
        rgb = np.asarray(((rgb[0] + 1.0) * 127.5)).round().clip(0, 255).astype(np.uint8)
        al = np.asarray(alpha[0, :, :, 0] * 255.0).round().clip(0, 255).astype(np.uint8)
        return Image.fromarray(np.dstack([rgb, al]), "RGBA")

    def steppe(self, a):
        """🌾 Make a picture 2× (or 4×) bigger with Steppe: FLUX.2 VAE latents -> Steppe -> FLUX.2 VAE.
        a: image, out, times (1 or 2 doublings), file (the Steppe model), hff (sharpness 0-1), seed, and when no
        FLUX.2 Klein / FLUX 3 model is in memory: vae_repo + vae_family (only its VAE is loaded)."""
        import numpy as np
        import mlx.core as mx
        from PIL import Image
        import steppe_mlx
        from mflux.models.flux2.latent_creator.flux2_latent_creator import Flux2LatentCreator
        vae = getattr(self.model, "vae", None) if self.family in ("flux2", "flux3") else None
        if vae is None:
            key = (a.get("vae_repo"), a.get("vae_family"), a.get("vae_revision"))
            if getattr(self, "_vae_key", None) != key or getattr(self, "_vae", None) is None:
                self._vae, self._vae_key = None, None
                path = a["vae_repo"]
                if "/" in path and not os.path.exists(path):
                    from huggingface_hub import snapshot_download
                    path = snapshot_download(path, local_files_only=True, revision=a.get("vae_revision"),
                                             allow_patterns=["vae/*"])
                send({"type": "status", "msg": "Loading the picture decoder…"})
                self._vae, self._vae_key = _flux2_vae_only(path, a.get("vae_family") or "flux2"), key
            vae = self._vae
        if getattr(self, "_steppe_file", None) != a["file"]:
            send({"type": "status", "msg": "Loading Steppe…"})
            self._steppe, self._steppe_file = steppe_mlx.Steppe(a["file"]), a["file"]
        img = Image.open(a["image"]).convert("RGB")
        w0, h0 = img.size
        w16, h16 = max(16, round(w0 / 16) * 16), max(16, round(h0 / 16) * 16)  # the VAE + 2×2 packing want 16s
        src = img if (w16, h16) == (w0, h0) else img.resize((w16, h16), Image.LANCZOS)
        x = mx.array(np.asarray(src, dtype=np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None]
        times = max(1, min(2, int(a.get("times") or 1)))
        send({"type": "progress", "image": 1, "images": 1, "step": 0, "steps": times + 2})
        lat = vae.normalize_latents(vae.encode(x))  # (1, 32, h, w), Steppe's space
        mx.eval(lat)
        send({"type": "progress", "image": 1, "images": 1, "step": 1, "steps": times + 2})
        z = lat.transpose(0, 2, 3, 1)
        for i in range(times):
            if cancel.is_set():
                raise Cancelled()
            z = self._steppe.upscale(z, seed=int(a.get("seed") or 0) + i, hff=a.get("hff", 0.9))
            mx.eval(z)
            send({"type": "progress", "image": 1, "images": 1, "step": 2 + i, "steps": times + 2})
        packed = Flux2LatentCreator.patchify_latents(z.transpose(0, 3, 1, 2))
        mx.clear_cache()
        out = vae.decode_packed_latents(packed)
        pic = np.asarray(((mx.clip(out[0].astype(mx.float32), -1, 1) + 1) * 127.5).transpose(1, 2, 0)).round().astype(np.uint8)
        res = Image.fromarray(pic)
        W, H = w0 * 2 ** times, h0 * 2 ** times
        if res.size != (W, H):
            res = res.resize((W, H), Image.LANCZOS)
        res.save(a["out"])
        send({"type": "progress", "image": 1, "images": 1, "step": times + 2, "steps": times + 2})
        return a["out"]

    # ------------------------------------------------------------ 🧱 Tile / upscaler ControlNets (mflux's own classes)
    @staticmethod
    def _tile_root(base_path, cn_file, cn_config):
        """Z-Image Fun Tile: mflux reads a ControlNet from <model folder>/controlnet/ (as an mflux-saved model has it).
        A folder of links: the Z-Image model's own parts, and controlnet/ with the Tile file and its layout."""
        import hashlib
        key = hashlib.sha1(f"{base_path}|{cn_file}|{json.dumps(cn_config, sort_keys=True)}".encode()).hexdigest()[:12]
        root = Path(os.environ.get("PROTOART_HOME") or (Path.home() / ".protoartstudio")) / "tmp" / f"zimage_tile_{key}"
        cn = root / "controlnet"
        if not (cn / "config.json").exists():
            cn.mkdir(parents=True, exist_ok=True)
            for item in Path(base_path).iterdir():
                link = root / item.name
                if item.name != "controlnet" and not link.exists():
                    link.symlink_to(item.resolve())
            f = cn / Path(cn_file).name
            if not f.exists():
                f.symlink_to(Path(cn_file).resolve())
            (cn / "config.json").write_text(json.dumps(cn_config))
        return str(root)

    def control_generate(self, a):
        """a: kind ("zimage_tile" | "flux_upscale"), base_path (the model's folder), cn_file / cn_config (Z-Image Tile),
        quantize, image (the picture to follow), prompt, width, height, steps, scale (ControlNet strength), seed, out,
        low_ram. The ControlNet model is kept loaded for the next tile; any other model is let go first."""
        import mlx.core as mx
        kind = a["kind"]
        if not a.get("base_path"):  # (the model loaded just before: Z-Image Turbo / FLUX.1 Dev, wherever it's kept)
            a = {**a, "base_path": self.path if self.key and self.key[0] != "control" else (self.key or [None] * 3)[2]}
        if not a.get("base_path"):
            raise RuntimeError("load the picture model first")
        key = ("control", kind, a.get("base_path"), a.get("cn_file"), a.get("quantize"))
        if self.key != key or self.model is None:
            self.model = None
            self.f2_cache, self.zi_cache = {}, {}
            gc.collect()
            mx.clear_cache()
            from mflux.models.common.config import ModelConfig
            t0 = time.time()
            q = int(a["quantize"]) if a.get("quantize") else None
            if kind in ("zimage_tile", "zimage_depth"):
                from mflux.models.z_image.variants.controlnet.z_image_turbo_controlnet import ZImageTurboControlnet
                send({"type": "status", "msg": "Loading Z-Image Turbo with its " + ("Tile" if kind == "zimage_tile" else "Union (depth)")
                                               + " ControlNet (fast engine)…"})
                root = self._tile_root(a["base_path"], a["cn_file"], a.get("cn_config") or {})
                self.model = ZImageTurboControlnet(quantize=q, model_path=root,
                                                   model_config=ModelConfig.z_image_turbo_controlnet_union_2_1())
                self.family = "zimage"
                self._cache_zimage_tile_prompts()
            elif kind == "flux_upscale":
                from mflux.models.flux.variants.controlnet.flux_controlnet import Flux1Controlnet
                send({"type": "status", "msg": "Loading FLUX.1 Dev with the upscaler ControlNet (fast engine)…"})
                self.model = Flux1Controlnet(model_config=ModelConfig.dev_controlnet_upscaler(), quantize=q,
                                             model_path=a["base_path"])
                self.family = "flux"
            else:
                raise ValueError(f"unknown ControlNet job {kind}")
            # read every weight in now, a layer at a time: left lazy, the first step had to read and shrink them all
            # inside one GPU command, which on an 8 GB Mac ran past macOS's GPU time limit ("GPU Timeout Error")
            from mlx.utils import tree_flatten
            for _k, v in tree_flatten(self.model.parameters()):
                mx.eval(v)
            gc.collect()
            mx.clear_cache()
            self.key, self.path, self.cls_path = key, a.get("base_path"), None
            self.low_ram = bool(a.get("low_ram"))
            if self.low_ram:
                mx.set_cache_limit(1 << 30)
                _vae_tiles(self.model)
            self.model.callbacks.register(_Hooks(self))
            print(f"[mlx] loaded {kind} in {time.time() - t0:.1f}s", file=sys.stderr, flush=True)
        m = self.model
        self.hooks_state = {"steps": int(a.get("steps") or 8), "preview": False}
        if kind in ("zimage_tile", "zimage_depth"):
            if getattr(m, "text_encoder", None) is None and a["prompt"] not in self.zi_cache:
                self.key = None  # a new prompt after the text encoder was let go: load again (rare: one prompt per job)
                return self.control_generate(a)
            from mflux.models.z_image.variants.controlnet.control_types import ControlSpec, ControlType
            from mflux.models.z_image.variants.controlnet.controlnet_util import ZImageControlnetUtil
            ZImageControlnetUtil._preprocess = staticmethod(lambda img, control_type: img)  # Tile: the picture as it is
            # Tile: the picture itself; 🖐 depth (Fix hands): the hand-shape map drawn by hand_shape (already a map)
            controls = [ControlSpec(type=ControlType.canny if kind == "zimage_tile" else ControlType.depth,
                                    image_path=a.get("control_image") or a["image"], strength=1.0)]
            if a.get("image_strength") is not None:  # starts from the picture itself: it stays the same subject
                out = self._ztile_from_picture(m, a, controls)
                out.save(a["out"])
                return a["out"]
            img = m.generate_image(seed=int(a.get("seed") or 0), prompt=a["prompt"], controls=controls,
                                   num_inference_steps=int(a.get("steps") or 8), height=int(a["height"]),
                                   width=int(a["width"]), controlnet_strength=float(a.get("scale") or 0.85))
        else:
            img = m.generate_image(seed=int(a.get("seed") or 0), prompt=a["prompt"], controlnet_image_path=a["image"],
                                   num_inference_steps=int(a.get("steps") or 20), height=int(a["height"]),
                                   width=int(a["width"]), guidance=float(a.get("cfg") or 3.5),
                                   controlnet_strength=float(a.get("scale") or 0.6))
        img.image.save(a["out"])
        return a["out"]

    @staticmethod
    def _ztile_from_picture(m, a, controls):
        """Z-Image Tile from the picture itself, not from noise (mflux's ZImageTurboControlnet.generate_image starts from
        noise only: the tile then followed the picture's shapes but not always what it shows, a fox drawn as a cat).
        The same steps, the picture's own latents noised to `image_strength` (how much of it is kept) as Z-Image's
        image to image does, and only the remaining steps run. -> a PIL picture."""
        import mlx.core as mx
        from mflux.models.common.config.config import Config
        from mflux.models.common.latent_creator.latent_creator import Img2Img, LatentCreator
        from mflux.models.common.vae.vae_util import VAEUtil
        from mflux.models.z_image.latent_creator import ZImageLatentCreator
        import mflux.models.z_image.variants.controlnet.z_image_turbo_controlnet as zc
        from mflux.models.z_image.variants.controlnet.controlnet_util import ZImageControlnetUtil
        from mflux.utils.image_util import ImageUtil
        W, H, seed = int(a["width"]), int(a["height"]), int(a.get("seed") or 0)
        config = Config(width=W, height=H, guidance=0.0, scheduler="linear", image_path=a["image"],
                        image_strength=float(a["image_strength"]), model_config=m.model_config,
                        num_inference_steps=int(a.get("steps") or 8),
                        controlnet_strength=float(a.get("scale") or 0.85))
        latents = LatentCreator.create_for_txt2img_or_img2img(
            seed=seed, width=config.width, height=config.height,
            img2img=Img2Img(vae=m.vae, latent_creator=ZImageLatentCreator, image_path=config.image_path,
                            sigmas=config.scheduler.sigmas, init_time_step=config.init_time_step,
                            tiling_config=getattr(m, "tiling_config", None)))
        text = zc.PromptEncoder.encode_prompt(prompt=a["prompt"], tokenizer=m.tokenizers["z_image"], text_encoder=m.text_encoder)
        enc = ZImageControlnetUtil.encode_controls(vae=m.vae, width=config.width, height=config.height, controls=controls,
                                                   control_in_dim=m.controlnet.config.control_in_dim)
        ctx = m.callbacks.start(seed=seed, prompt=a["prompt"], config=config)
        ctx.before_loop(latents, control_images=enc.images)
        for t in config.time_steps:
            merged = {}
            for lat, sc in zip(enc.control_latents, enc.strengths):
                for k, v in m.controlnet(x=latents, t=t, sigmas=config.scheduler.sigmas, cap_feats=text, control_context=lat,
                                         conditioning_scale=float(config.controlnet_strength) * float(sc)).items():
                    merged[k] = merged[k] + v if k in merged else v
            noise = m.transformer(timestep=t, x=latents, cap_feats=text, sigmas=config.scheduler.sigmas,
                                  controlnet_block_samples=merged)
            latents = config.scheduler.step(noise=noise, timestep=t, latents=latents)
            ctx.in_loop(t, latents)
            mx.eval(latents)
        ctx.after_loop(latents)
        latents = ZImageLatentCreator.unpack_latents(latents, config.height, config.width)
        decoded = VAEUtil.decode(vae=m.vae, latent=latents, tiling_config=getattr(m, "tiling_config", None))
        return ImageUtil.to_image(decoded_latents=decoded, config=config, seed=seed, prompt=a["prompt"], quantization=None,
                                  lora_paths=None, lora_scales=None, generation_time=0).image

    def _cache_zimage_tile_prompts(self):
        """The Tile model encodes the prompt inside generate_image: the same prompt for every tile is encoded once and
        kept, so on small Macs its text encoder can go while drawing (_Hooks drops it for "zimage")."""
        import mflux.models.z_image.variants.controlnet.z_image_turbo_controlnet as zc
        cache, orig = self.zi_cache, getattr(zc.PromptEncoder, "_protoart_orig", zc.PromptEncoder.encode_prompt)

        def encode_prompt(prompt, tokenizer, text_encoder):
            if prompt not in cache:
                if text_encoder is None:
                    raise RuntimeError("the text encoder was let go")
                cache.clear()
                cache[prompt] = orig(prompt=prompt, tokenizer=tokenizer, text_encoder=text_encoder)
            return cache[prompt]

        class _Enc:
            _protoart_orig = staticmethod(orig)

        _Enc.encode_prompt = staticmethod(encode_prompt)
        zc.PromptEncoder = _Enc

    def generate(self, a):
        import mlx.core as mx
        m = self.model
        if m is None:
            raise RuntimeError("model not loaded")
        cfg = float(a.get("cfg") or 1.0)
        neg = a.get("negative_prompt") or None
        if self.family == "flux":
            neg = None  # FLUX Schnell has no negative prompt
            cache_key = a["prompt"]
            missing = getattr(m, "t5_text_encoder", None) is None
        elif self.family == "flux2":
            neg = None  # FLUX.2 [klein] is distilled: no negative prompt, guidance stays at 1
            cache_key = (a["prompt"], cfg > 1.0)
            missing = getattr(m, "text_encoder", None) is None
        elif self.family == "flux3":
            neg = None  # FLUX 3 Image Klein is distilled: no negative prompt or guidance (mflux ignores it)
            cfg = cfg if cfg > 1.0 and "base" in str((self.key or (None, ""))[1] or "") else None  # (its Base: real guidance)
            cache_key = a["prompt"]  # its own prompt_cache is keyed by the prompt
            missing = getattr(m, "text_encoder", None) is None
        elif self.family == "zimage":
            g = cfg if cfg > 1.0 and getattr(getattr(m, "model_config", None), "supports_guidance", False) else 0.0
            cache_key = (a["prompt"], (neg or "") if g > 1.0 else "", g > 1.0)
            missing = getattr(m, "text_encoder", None) is None
        elif self.cls_path:
            cache_key, missing = None, False  # these keep their text encoder (see _Hooks)
        else:
            cache_key = (a["prompt"], neg, cfg)
            missing = m.text_encoder is None
        prompt_cache = self.f2_cache if self.family == "flux2" else self.zi_cache if self.family == "zimage" \
            else getattr(m, "prompt_cache", {})
        if missing and cache_key not in prompt_cache and self.family == "zimage":
            try:
                send({"type": "status", "msg": "Loading Z-Image's text reader for the new prompt…"})
                self._reload_zimage_text_encoder()
                missing = False
            except Exception as e:  # mflux changed inside: reload the whole model instead
                print(f"[mlx] Z-Image text encoder reload failed ({e}); reloading the model", file=sys.stderr, flush=True)
        if missing and cache_key not in prompt_cache and self.family == "flux2" and getattr(self, "f2_parted", False):
            # 🪶 Klein 9B on an 8 GB Mac: a new prompt is read with the picture model out of memory, then it's loaded
            # again (the same prompt again, e.g. more seeds, starts at once)
            send({"type": "status", "msg": "FLUX.2 Klein 9B: reading the prompt (its text reader on its own, to fit this Mac's memory)…"})
            klass, config = type(m), m.model_config
            repo, base, loras, variant, q = self.key[:5]
            self.model = m = None
            gc.collect()
            mx.clear_cache()
            self._flux2_read_prompt(klass, config, a["prompt"], cfg)
            self.load(repo, base, list(loras), self.low_ram, force=True, revision=self.revision, variant=variant, quantize=q)
            m = self.model
            missing = False
        if missing and cache_key not in prompt_cache and self.family == "flux2":
            try:
                send({"type": "status", "msg": "Loading FLUX.2's text reader for the new prompt…"})
                self._reload_flux2_text_encoder()
                missing = False
            except Exception as e:  # mflux changed inside: reload the whole model instead
                print(f"[mlx] FLUX.2 text encoder reload failed ({e}); reloading the model", file=sys.stderr, flush=True)
        k2edit = None
        if self.family == "krea2" and a.get("image_paths"):
            # ✏️ Krea 2 editing (identity / general edit LoRAs): the words are read with the pictures, which also go
            # into the drawing as clean reference latents beside it (krea2_edit)
            import krea2_edit
            k2edit = dict(a.get("krea2_edit") or {})
            pics = list(a["image_paths"])
            gp = int(k2edit.get("grounding_px") or krea2_edit.GROUNDING_PX)
            key = krea2_edit.cache_key(a["prompt"], pics, gp)
            if (key, None, 1.0) not in self.k2_cache:
                send({"type": "status", "msg": "Krea 2: reading the instruction with the pictures…"})
                inside = getattr(m, "text_encoder", None) is not None
                if not inside:
                    repo, base, loras, variant, q = self.key[:5]
                    self.model = m = None
                    gc.collect()
                    mx.clear_cache()
                self._krea2_edit_read(a["prompt"], pics, gp, a.get("krea2_te"))
                if not inside:
                    self.load(repo, base, list(loras), self.low_ram, force=True, revision=self.revision,
                              variant=variant, quantize=q)
                    m = self.model
            m.prompt_cache = self.k2_cache
            a = dict(a, prompt=key, cfg=1.0, negative_prompt=None)
            cfg, neg, missing = 1.0, None, False
        elif self.family == "krea2" and getattr(m, "text_encoder", 1) is None:
            # 🪶 Krea 2 on a 16 GB Mac: a new prompt is read with the picture model out of memory, then it's loaded again
            # (the same prompt again, e.g. more seeds, starts at once)
            k2neg = neg if neg and cfg > 1.0 else None
            if (a["prompt"], k2neg, cfg) not in self.k2_cache:
                send({"type": "status", "msg": "Krea 2: reading the prompt (its text reader on its own, to fit this Mac's memory)…"})
                repo, base, loras, variant, q = self.key[:5]
                self.model = m = None
                gc.collect()
                mx.clear_cache()
                self._krea2_read_prompt(a["prompt"], k2neg, cfg)
                self.load(repo, base, list(loras), self.low_ram, force=True, revision=self.revision, variant=variant, quantize=q)
                m = self.model
            m.prompt_cache = self.k2_cache
        if self.q21e_parted and a.get("image_paths") and getattr(m, "text_encoder", 1) is None:
            # ✏️ Qwen-Image 2.1 editing on an 8-16 GB Mac: the prompt is read with the pictures, the picture model out
            # of memory, then it's loaded again (the same edit again, e.g. more seeds, starts at once)
            pics = self._q21e_pictures(a["image_paths"])
            need = [a["prompt"]] + ([neg or ""] if cfg > 1.0 else [])
            if any(self._q21e_key(p, pics) not in self.q21e_cache for p in need):
                send({"type": "status", "msg": "Qwen-Image 2.1: reading the prompt and pictures (its reader on its own, to fit this Mac's memory)…"})
                repo, base, loras, variant, q = self.key[:5]
                self.model = m = None
                gc.collect()
                mx.clear_cache()
                self._qwen21_edit_read(need, pics)
                self.load(repo, base, list(loras), self.low_ram, force=True, revision=self.revision, variant=variant,
                          quantize=q, cls=self.cls_path)
                m = self.model
        if self.family == "qwen21" and self.q21_parted and getattr(m, "text_encoder", 1) is None:
            # 🪶 Qwen-Image 2.1 on an 8-16 GB Mac: a new prompt is read with the picture model out of memory, then it's
            # loaded again (the same prompt again, e.g. more seeds, starts at once)
            need = [a["prompt"]] + ([neg] if neg and cfg > 1.0 else [])
            if any(p not in self.q21_cache for p in need):
                send({"type": "status", "msg": "Qwen-Image 2.1: reading the prompt (its text reader on its own, to fit this Mac's memory)…"})
                repo, base, loras, variant, q = self.key[:5]
                self.model = m = None
                gc.collect()
                mx.clear_cache()
                self._qwen21_read_prompt(need)
                self.load(repo, base, list(loras), self.low_ram, force=True, revision=self.revision, variant=variant, quantize=q)
                m = self.model
            m.prompt_cache = self.q21_cache
        if missing and cache_key not in prompt_cache:
            # Low-memory mode dropped the text encoder after the last prompt: reload to encode this one.
            repo, base, loras, variant, q = self.key[:5]
            self.load(repo, base, list(loras), self.low_ram, force=True, revision=self.revision, variant=variant, quantize=q)
            m = self.model
        self.hooks_state = {"steps": int(a["steps"]), "preview": bool(a.get("preview")), "last": 0.0,
                            "started": time.time(), "width": int(a["width"]), "height": int(a["height"])}
        kw = dict(seed=int(a["seed"]), prompt=a["prompt"], num_inference_steps=int(a["steps"]),
                  width=int(a["width"]), height=int(a["height"]), guidance=cfg)
        samp = str(a.get("sampler") or "")
        if a.get("inpaint_mask"):  # 🖌 (mlx_inpaint wraps mflux's own schedulers: the model's flow sampler)
            samp = ""
        if samp not in ("", "flow_euler", "default") and self.family in MFLUX_SAMPLER_FAMILIES:
            # 🎛 Draw Things' samplers (Euler A, DPM++ 2M, UniPC, Substep) on the model's own schedule (mflux_samplers)
            import inspect
            if "scheduler" in inspect.signature(m.generate_image).parameters:
                import mflux_samplers
                nm = mflux_samplers.scheduler_for(m, samp)
                if nm:
                    kw["scheduler"] = nm
        if self.family == "ernie":
            kw["negative_prompt"] = neg
        elif self.cls_path:
            import inspect
            params = inspect.signature(m.generate_image).parameters
            if neg and cfg > 1.0 and "negative_prompt" in params:
                kw["negative_prompt"] = neg
            preset = IDEOGRAM_PRESETS.get(int(a["steps"])) if "preset" in params else None
            if preset:  # Ideogram 4: its own sampler for 12 / 20 / 48 steps (guidance changes along the way)
                kw.update(preset=preset, num_inference_steps=None, guidance=None)
        ratio = float(a.get("step_reuse") or 0.0)
        self.reuse = {"skip": frozenset(), "next": 0, "prev": None, "reused": 0, "ratio": ratio}
        if ratio > 0 and self.family not in ("flux2", "flux3") and int(a["steps"]) >= REUSE_MIN_STEPS:
            import inspect
            if "step_cache_ratio" in inspect.signature(m.generate_image).parameters:  # mflux's own (Qwen 2.1, FIBO 2)
                kw["step_cache_ratio"] = ratio
        if a.get("fill_image"):  # 🖌 FLUX.1 Fill: the picture and the mask of what to fill (white = fill)
            if self.family != "flux" or not (self.key and self.key[3] == "fill"):
                raise RuntimeError("filling a painted area needs FLUX.1 Fill loaded")
            kw["image_path"], kw["masked_image_path"] = a["fill_image"], a["fill_mask"]
        inpaint = None
        if a.get("inpaint_mask"):  # 🖌 a painted area redrawn by a model not made for inpainting (mlx_inpaint)
            import mlx_inpaint
            if not a.get("init_image"):
                raise RuntimeError("inpainting needs the picture")
            inpaint = mlx_inpaint.masked_steps(m, self.family, a["init_image"], a["inpaint_mask"], int(a.get("seed") or 0),
                                               int(a["width"]), int(a["height"]), float(a.get("inpaint_blur", 1.0)))
            if float(a.get("image_strength") or 0.0) <= 0.02:  # (redraw it all: start from noise, the rest is kept by the steps)
                a = {**a, "init_image": None}
        if a.get("init_image"):  # start from a picture: how much of it to keep (mflux image strength)
            import inspect
            if "image_path" not in inspect.signature(m.generate_image).parameters:
                raise RuntimeError("this model can't start from a picture on the fast engine")
            kw["image_path"] = a["init_image"]
            kw["image_strength"] = float(a.get("image_strength") or 0.4)
        if k2edit is not None:
            import krea2_edit
            from PIL import Image
            krea2_edit.install()
            n = len(a["image_paths"])
            places = k2edit.get("places") or ["aligned"] * n
            boosts = k2edit.get("boosts") or [1.0] * n
            if a.get("ref_weights"):  # 💪 Likeness: your weight per picture on top of the LoRA authors' boost
                import refweights
                lw = refweights.clean_weights(a["ref_weights"], n)
                boosts = [float(boosts[min(i, len(boosts) - 1)]) * lw[i] for i in range(n)]
            refs = krea2_edit.encode_refs(m.vae, [Image.open(p).convert("RGB") for p in a["image_paths"]],
                                          int(a["width"]), int(a["height"]))
            m.transformer.edit_refs = [{"latent": lat, "place": places[min(i, len(places) - 1)],
                                        "boost": float(boosts[min(i, len(boosts) - 1)])} for i, lat in enumerate(refs)]
        elif a.get("image_paths"):
            import inspect
            generic_edit = bool(self.cls_path) and "image_paths" in inspect.signature(m.generate_image).parameters  # (FIBO 2.0's edit model)
            if not generic_edit and (self.family not in ("flux2", "flux3") or (self.key and self.key[3] != "edit")):
                raise RuntimeError("reference pictures need FLUX.2, FLUX 3 or FIBO 2.0 loaded for editing")
            kw["image_paths"] = list(a["image_paths"])
            if generic_edit and a.get("mask_path"):  # FIBO 2.0: only the painted area changes
                kw["mask_path"] = a["mask_path"]
        if a.get("control_image"):  # 🦴 / 🌊 Krea 2 Control-LoRA: the pose (or depth) picture, VAE-encoded at the size drawn
            if not (self.family == "krea2" and self.key and str(self.key[3] or "").startswith("control:")):
                raise RuntimeError("a control picture needs Krea 2 loaded with its control")
            kw["depth_image_path"] = a["control_image"]
        if a.get("redux_images"):  # 🧲 FLUX.1 Redux: the reference pictures' look beside the words
            if self.family != "flux" or not (self.key and self.key[3] == "redux"):
                raise RuntimeError("Redux reference pictures need FLUX.1 loaded with Redux")
            kw["redux_image_paths"] = list(a["redux_images"])
            kw["redux_image_strengths"] = [float(x) for x in (a.get("redux_strengths") or [])] or None
        rgba = a.get("rgba") if self.family == "flux2" else None
        self.keep_final, self.final = bool(rgba), None
        likeness = None
        if (a.get("ref_weights") or a.get("ref_regions")) and kw.get("image_paths") and k2edit is None:
            import refweights  # 💪 Likeness: how strongly each extra picture is followed; 📍 and where it acts
            fam = self.family
            if fam in refweights.FAMILIES and refweights.needed_any(a.get("ref_weights"), a.get("ref_regions")):
                refweights.mlx_install()
                refweights.mlx_watch(m.transformer, fam)
                likeness = refweights.make_plan(refweights.FAMILIES[fam],
                                                refweights.clean_weights(a.get("ref_weights") or [], len(kw["image_paths"])),
                                                a.get("ref_regions"), (int(a["width"]), int(a["height"])))
        try:
            if likeness is not None:
                import refweights
                with refweights.active(likeness):
                    res = m.generate_image(**kw)
                print(f"[mlx] 💪 likeness {likeness['weights']} on {likeness['applied']} attention calls "
                      f"(pictures {likeness['lens']} tokens, drawing {likeness['draw']})", file=sys.stderr, flush=True)
            elif inpaint is not None:
                with inpaint:
                    res = m.generate_image(**kw)
            else:
                res = m.generate_image(**kw)
        finally:
            if k2edit is not None:
                m.transformer.edit_refs = None
        if rgba and self.final is not None:  # ✂️ see-through result: the alpha branch beside the decoder
            res.image = self._rgba(rgba)
        self.keep_final, self.final = False, None
        if self.reuse["reused"]:
            print(f"[mlx] ♻️ reused {self.reuse['reused']} of {int(a['steps'])} steps", file=sys.stderr, flush=True)
        self.reuse["prev"] = None
        res.image.save(a["out"])
        pc = getattr(m, "prompt_cache", None)
        if self.family != "flux2" and isinstance(pc, dict) and len(pc) > 16:
            pc.clear()
        gc.collect()
        mx.clear_cache()
        return a["out"]


def _keep_latents(st, latents):
    """Keep this step's latents (about 1 MB) so the next live preview can show the finished picture's guess."""
    if not st or not st.get("preview"):
        return
    try:
        import numpy as np
        import mlx.core as mx
        if st.get("zimage"):  # (Z-Image: (16, 1, h, w), kept as (16, h, w) like the preview's own)
            import preview
            st["prev"] = preview.zimage_latents(np.array(latents.astype(mx.float32)))
        else:
            st["prev"] = np.array(latents[0].astype(mx.float32))
    except Exception:  # noqa: BLE001
        st["prev"] = None


def _finished_guess(st, lat, config, t, fam):
    """The live preview shows where the picture is heading, not the half-noisy step itself.
    FLUX / FLUX.2 / ERNIE step with Euler: latents(t+1) = latents(t) + (sigma(t+1) - sigma(t)) * v, so v comes from two
    steps in a row and the finished picture is about latents - sigma * v. With only 4 steps the raw step is mostly
    noise until the end; this guess shows the picture from the first step."""
    prev = st.get("prev")
    if fam not in ("flux", "flux2", "ernie") or prev is None or prev.shape != lat.shape:
        return lat
    try:
        import numpy as np
        sig = np.array(config.scheduler.sigmas, dtype=np.float32).reshape(-1)
        s0, s1 = float(sig[t]), float(sig[t + 1])
        if abs(s1 - s0) < 1e-6:
            return lat
        v = (lat - prev) / (s1 - s0)
        guess = lat - s1 * v
        return guess if np.isfinite(guess).all() else lat
    except Exception:  # noqa: BLE001
        return lat


class _Hooks:
    """mflux callbacks: progress, live preview, Stop, and freeing the text encoder on small Macs."""

    def __init__(self, worker):
        self.w = worker

    def call_before_loop(self, seed, prompt, latents, config, **kw):
        _keep_latents(getattr(self.w, "hooks_state", None), latents)
        st = getattr(self.w, "reuse", None)
        if st is not None:  # ♻️ plan this picture's reused steps (FLUX.2 / FLUX 3: see _reusing_predict)
            first = getattr(config, "init_time_step", 0) or 0
            st.update(next=first, prev=None, reused=0,
                      skip=reuse_steps(first, getattr(config, "num_inference_steps", 0) or 0, st.get("ratio") or 0.0))
        if self.w.low_ram and self.w.model is not None:
            import mlx.core as mx
            # The prompt is encoded and cached: drop the text encoder(s) while the picture is made, so the
            # image model has the memory to itself (on 8 GB Macs this avoids swapping, the main slowdown).
            fam = getattr(self.w, "family", "ernie")
            if fam == "zimage":
                self.w.model.text_encoder = None      # Qwen3-4B, ~2.2 GB at 4-bit (the prompt is cached)
                gc.collect()
                mx.clear_cache()
                return
            if getattr(self.w, "cls_path", None):
                return  # newer models: their text encoder stays (each is built differently; mflux frees what it can)
            if fam == "flux":
                self.w.model.t5_text_encoder = None   # ~2-5 GB
                self.w.model.clip_text_encoder = None
            elif fam == "flux2":
                self.w.model.text_encoder = None      # Qwen3, ~2 GB at 4-bit
            elif fam == "flux3":
                self.w.model.text_encoder = None      # Qwen3-VL-4B, ~2.5 GB at 4-bit (its prompt_cache keeps the prompt)
            else:
                self.w.model.text_encoder = None  # ~2 GB
            gc.collect()
            mx.clear_cache()

    def call_in_loop(self, t, seed, prompt, latents, config, time_steps, denoised=None):
        # (denoised: the model's guess of the finished picture, where the model gives it (Krea 2): the best preview)
        st = getattr(self.w, "hooks_state", {})
        if cancel.is_set():
            raise Cancelled()
        first = getattr(config, "init_time_step", 0) or 0
        # starting from a picture, only the last steps run: count those, so the time left is right
        steps = max(1, (st.get("steps") or config.num_inference_steps) - first)
        done = (t - first) + 1
        send({"type": "progress", "step": min(done, steps), "steps": steps})
        now = time.time()
        fam_ = getattr(self.w, "family", "")
        known = fam_ in ("flux", "flux2", "ernie") and not getattr(self.w, "cls_path", None) or fam_ in PREVIEW_GENERIC
        if st.get("preview") and done < steps and now - st.get("last", 0) > 1.5 and not known:
            # 🖼 every other model (Qwen-Image 2.1, Krea 2, FLUX 3, Ideogram 4, FIBO 2, and any the fast engine adds
            # later): its latents laid out as a grid whatever their shape, coloured by what was learned from its last
            # finished picture (or, the first time, by their main directions): preview.any_model_preview
            try:
                import numpy as np
                import mlx.core as mx
                import preview
                h, w = int(getattr(config, "height", 0) or st.get("height") or 1024), \
                    int(getattr(config, "width", 0) or st.get("width") or 1024)
                key = _preview_key(self.w)
                cur = preview.to_grid(np.array((denoised if denoised is not None else latents).astype(mx.float32)), h, w)
                if denoised is None:
                    try:
                        sig = np.array(config.scheduler.sigmas, dtype=np.float32).reshape(-1)
                        cur = preview.x0_guess(st.get("prev_grid"), cur, sig[t], sig[t + 1])
                    except Exception:  # noqa: BLE001  (no sigmas: the step as it is)
                        pass
                send({"type": "preview", "src": preview.any_model_preview(cur, key, st)})
                st["last"] = now
            except Exception as e:  # noqa: BLE001
                print("[mlx] preview failed:", e, file=sys.stderr, flush=True)
        if st.get("preview") and not known:
            try:
                import numpy as np
                import mlx.core as mx
                import preview
                st["prev_grid"] = preview.to_grid(np.array(latents.astype(mx.float32)),
                                                  int(getattr(config, "height", 0) or 1024), int(getattr(config, "width", 0) or 1024))
            except Exception:  # noqa: BLE001
                st["prev_grid"] = None
        if st.get("preview") and done < steps and now - st.get("last", 0) > 1.5 and known:
            try:
                import numpy as np
                import mlx.core as mx
                import preview
                fam = fam_ or "ernie"
                if fam == "zimage":  # 🖼 Z-Image's latents are (16, 1, h, w): the FLUX.1 autoencoder's 16 channels
                    st["zimage"] = True
                    lat = preview.zimage_latents(np.array(latents.astype(mx.float32)))
                    fam = "flux"
                else:
                    lat = np.array(latents[0].astype(mx.float32))
                lat = _finished_guess(st, lat, config, t, fam)
                if fam == "flux" and lat.ndim != 3:  # (FLUX.1's packed tokens; Z-Image's are already a picture's grid)
                    lat = preview.unpack_flux_tokens(lat, st.get("height", 1024), st.get("width", 1024))
                elif fam == "flux2":
                    lat = preview.unpack_flux2_tokens(lat, st.get("height", 1024), st.get("width", 1024))
                send({"type": "preview", "src": preview.latent_to_data_url(lat, fam)})
                st["last"] = now
            except Exception as e:
                print("[mlx] preview failed:", e, file=sys.stderr, flush=True)
        _keep_latents(st, latents)

    def call_after_loop(self, seed, prompt, latents, config):
        if getattr(self.w, "keep_final", False):  # ✂️ AlphaAnything: the final latents, for the alpha branch
            self.w.final = (latents, int(config.height), int(config.width))
        st = getattr(self.w, "hooks_state", {})
        fam_ = getattr(self.w, "family", "")
        known = fam_ in ("flux", "flux2", "ernie") and not getattr(self.w, "cls_path", None) or fam_ in PREVIEW_GENERIC
        if st.get("preview") and not known:  # 🖼 the finished latents: the preview's colours are learned from them and the picture
            try:
                import numpy as np
                import mlx.core as mx
                import preview
                st["final_grid"] = preview.to_grid(np.array(latents.astype(mx.float32)), int(config.height), int(config.width))
                st["final_key"] = _preview_key(self.w)
            except Exception:  # noqa: BLE001
                st["final_grid"] = None



def _peak_gb(reset=False):
    """⏱ The most memory the Apple GPU held for this picture (GB), for the app's "where the time went"."""
    try:
        import mlx.core as mx
        if reset:
            mx.reset_peak_memory()
            return None
        return round(mx.get_peak_memory() / 2**30, 2)
    except Exception:  # noqa: BLE001
        return None


def _flux2_vae_only(path, family):
    """Only the FLUX.2 VAE of a FLUX.2 Klein / FLUX 3 model folder (~170 MB instead of the whole model)."""
    from mflux.models.common.vae.block_decoder import VAEBlockDecoder
    from mflux.models.common.weights.loading.weight_applier import WeightApplier
    from mflux.models.common.weights.loading.weight_loader import WeightLoader
    from mflux.models.flux2.model.flux2_vae.vae import Flux2VAE
    if family == "flux3":
        from mflux.models.flux3.weights.flux3_weight_definition import Flux3KleinWeightDefinition as Full
    else:
        from mflux.models.flux2.weights.flux2_weight_definition import Flux2KleinWeightDefinition as Full
    comp = [c for c in Full.get_components() if c.name == "vae"]

    class VaeOnly:
        @staticmethod
        def get_components():
            return comp

        @staticmethod
        def get_tokenizers():
            return []

        @staticmethod
        def get_download_patterns():
            return ["vae/*.safetensors", "vae/*.json"]

        quantization_predicate = staticmethod(Full.quantization_predicate)

    weights = WeightLoader.load(weight_definition=VaeOnly, model_path=path)
    vae = Flux2VAE()
    vae.decode_mode = VAEBlockDecoder.LOW_MEMORY
    # the same way the whole model applies its weights (a 4-bit folder may keep parts of the VAE quantized)
    WeightApplier.apply_and_quantize(weights=weights, models={"vae": vae}, quantize_arg=None, weight_definition=VaeOnly)
    return vae

def main():
    worker = Worker()
    jobs = []
    jobs_cv = threading.Condition()

    def reader():
        for line in sys.stdin:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if msg.get("cmd") == "cancel":
                cancel.set()
                continue
            if msg.get("cmd") == "quit":
                _exit_soon()
            with jobs_cv:
                jobs.append(msg)
                jobs_cv.notify()
        # The app closed (or crashed): finish up and stop, even in the middle of a long step. A worker left running
        # on its own keeps gigabytes of memory, and on 8 GB Macs that starved everything after it ("GPU Timeout Error").
        with jobs_cv:
            jobs.append({"cmd": "quit"})
            jobs_cv.notify()
        _exit_soon(stop_work=False)

    def _exit_soon(stop_work=True):
        if stop_work:
            cancel.set()
        t = threading.Timer(5.0, lambda: os._exit(0))  # a quit the busy main loop can't get to in time
        t.daemon = True
        t.start()

    threading.Thread(target=reader, daemon=True).start()
    send({"type": "ready"})
    while True:
        with jobs_cv:
            while not jobs:
                jobs_cv.wait()
            msg = jobs.pop(0)
        cmd = msg.get("cmd")
        if cmd == "quit":
            break
        cancel.clear()
        try:
            if cmd == "load":
                worker.auto_copy = msg.get("auto_copy", True) is not False
                worker.load(msg["repo"], msg.get("base", "ernie-image-turbo"), msg.get("loras"), msg.get("low_ram"),
                            allow_download=bool(msg.get("allow_download")), label=msg.get("label"),
                            size_gb=msg.get("size_gb"), revision=msg.get("revision"), variant=msg.get("variant"),
                            quantize=msg.get("quantize"), patterns=msg.get("patterns"), cls=msg.get("cls"),
                            save_copy=bool(msg.get("save_copy")), vae_fix=msg.get("vae_fix"))
                send({"type": "loaded"})
            elif cmd == "generate":
                _peak_gb(reset=True)
                out = worker.generate(msg)
                send({"type": "done", "path": out, "peak_gb": _peak_gb()})
                _learn_preview(worker, out)
            elif cmd == "seedvr2":  # 🌱 SeedVR2 3B (4-bit) upscale, nothing else kept loaded
                _peak_gb(reset=True)
                out = worker.seedvr2(msg)
                send({"type": "done", "path": out, "peak_gb": _peak_gb()})
            elif cmd == "seedvr2_frames":  # 🎞 SeedVR2 on a video's frames (loaded once where memory allows)
                _peak_gb(reset=True)
                out = worker.seedvr2_frames(msg)
                send({"type": "done", "path": out, "peak_gb": _peak_gb()})
            elif cmd == "fibo_caption":  # ✍️ FIBO-vlm writes a FIBO 2.0 caption (nothing else is kept loaded)
                send({"type": "done", "caption": worker.fibo_caption(msg)})
            elif cmd == "control_generate":  # 🧱 Z-Image Tile / FLUX.1 upscaler ControlNet
                _peak_gb(reset=True)
                out = worker.control_generate(msg)
                send({"type": "done", "path": out, "peak_gb": _peak_gb()})
            elif cmd == "steppe":  # 🌾 2× / 4× bigger in the FLUX.2 VAE's latent space
                _peak_gb(reset=True)
                out = worker.steppe(msg)
                send({"type": "done", "path": out, "peak_gb": _peak_gb()})
        except Cancelled:
            send({"type": "error", "cancelled": True, "msg": "Stopped"})
        except Exception as e:
            traceback.print_exc()
            text = f"{type(e).__name__}: {e}"
            gpu_lost = "kIOGPUCommandBuffer" in text or "Command buffer execution failed" in text
            if gpu_lost:  # macOS refuses this process's GPU work after a GPU error: start the next job in a fresh one
                text = ("The graphics chip stopped this step (macOS's GPU time limit), usually while a model is read "
                        "from a slow or external drive. Try again: the fast engine starts fresh. (" + text + ")")
            send({"type": "error", "msg": text})
            if gpu_lost:
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(3)  # (the app starts a new fast engine for the next job)


if __name__ == "__main__":
    main()

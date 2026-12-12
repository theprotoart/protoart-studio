"""🖌 FLUX.1 Fill [dev] for the fast engine: a shrunk copy made once on this Mac from Black Forest Labs' own files.

FLUX.1 Fill fills a painted area (inpainting) or a widened canvas (Expand) so it matches what's around it. It's the full
12-billion-weight FLUX.1 model; at full size it's ~33 GB, so the fast engine keeps a copy shrunk to the bits the Mac can
hold: 3-bit for 8-12 GB Macs (~6.5 GB, the size FLUX.1 Schnell's 3-bit copy runs at), 4-bit up to 28 GB, 8-bit above.
Its licence is FLUX.1 [dev] Non-Commercial (gated: agree to it on Hugging Face first); the copy stays on this Mac.

  python flux_fill_copy.py convert <BFL's download folder> <copy folder> <bits>

The copy is mflux's own saved format (the fast engine reads it as it is, no shrinking at load). Worked out on the CPU,
as krea2_mixed.py is: the weights are read from disk as they're rounded, and a GPU step waiting on a slow drive can run
past macOS's GPU time limit. Progress and the result are JSON lines on stdout (engine._fast_convert)."""
import json
import shutil
import sys
import time
from pathlib import Path

REPO = "black-forest-labs/FLUX.1-Fill-dev"
PATTERNS = ["model_index.json", "transformer/*", "text_encoder/*", "text_encoder_2/*", "tokenizer/*", "tokenizer_2/*",
            "vae/*", "scheduler/*"]
DONE = ".protoart-done"


def bits_for_ram(ram_gb):
    """3-bit below 14 GB (8-12 GB Macs), 4-bit below 30 GB, 8-bit above."""
    if 0 < ram_gb < 14:
        return 3
    return 4 if 0 < ram_gb < 30 else 8


def copy_dir(hub_cache, bits):
    """Where the copy is kept: beside the downloaded models (the downloads location), one folder per size."""
    return Path(hub_cache).parent / "Protoart FLUX Fill" / f"FLUX.1-Fill-dev q{int(bits)}"


def is_copy(folder):
    try:
        return (Path(folder) / DONE).exists() and (Path(folder) / "transformer").is_dir()
    except OSError:
        return False


def _emit(**ev):
    print(json.dumps(ev), flush=True)


def convert(src, out, bits):
    import mlx.core as mx
    from mflux.models.common.config import ModelConfig
    from mflux.models.flux.variants.fill.flux_fill import Flux1Fill
    mx.set_default_device(mx.cpu)
    src, out, bits = Path(src), Path(out), int(bits)
    if not (src / "transformer").is_dir():
        raise ValueError(f"FLUX.1 Fill's transformer/ folder isn't in {src}")
    part = out.with_name(out.name + ".part")
    shutil.rmtree(part, ignore_errors=True)
    part.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    _emit(type="progress", done=0, total=2, what="reading and shrinking FLUX.1 Fill")
    model = Flux1Fill(quantize=bits, model_path=str(src), model_config=ModelConfig.dev_fill())
    _emit(type="progress", done=1, total=2, what="saving the copy")
    model.save_model(str(part))
    del model
    (part / DONE).write_text(json.dumps({"from": REPO, "bits": bits, "made": int(time.time())}))
    shutil.rmtree(out, ignore_errors=True)
    part.rename(out)
    _emit(type="progress", done=2, total=2, what="saving the copy")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9
    return {"seconds": round(time.time() - started), "gb": round(size, 2), "bits": bits}


def main():
    if len(sys.argv) >= 5 and sys.argv[1] == "convert":
        try:
            _emit(type="done", **convert(sys.argv[2], sys.argv[3], sys.argv[4]))
        except Exception as e:  # (the app shows it; the details go to the log)
            import traceback
            traceback.print_exc()
            _emit(type="error", msg=str(e))
            sys.exit(1)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()

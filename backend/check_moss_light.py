"""Checks MOSS-Image's ⚡ light prompt reader (moss_light.py: Qwen3.5-2B through a Plato's Key) against MOSS-Image's own
9B reader on this Mac: the same tokens, and how close each token's reading is. Run by “Check light prompt reader.command”
(app closed; downloads Qwen3.5-2B, 4.6 GB, and the key once; the 9B is read in pieces, a few minutes on 8 GB Macs).

  venv-moss/bin/python check_moss_light.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paths  # noqa: E402

paths.apply_hub_cache()
PROMPTS = ["A red fox sitting in fresh snow at the edge of a pine forest, soft morning light",
           "A vintage travel poster with the words SUMMER IN LISBON in bold yellow letters"]


def main():
    import mlx.core as mx
    import numpy as np
    from huggingface_hub import hf_hub_download, snapshot_download
    import moss_engine
    import moss_light
    import moss_worker
    d = moss_engine.small_dir() if moss_engine.small_ready() else moss_engine.weights_dir()
    if not d:
        print("✗ MOSS-Image isn't on this Mac (download it in Create first)")
        return
    print("Getting Qwen3.5-2B and the key (first time only, ~4.6 GB)…", flush=True)
    key = hf_hub_download(moss_light.KEY_REPO, moss_light.KEY_FILE)
    qwen = snapshot_download(moss_light.REPO_2B, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt",
                                                                 "tokenizer*", "vocab*", "merges*"])
    light = moss_light.LightReader(qwen, key)
    lite = [np.asarray(light.encode(p).astype(mx.float32))[0] for p in PROMPTS]
    ids_light = [light.token_ids(p) for p in PROMPTS]
    del light
    mx.clear_cache()
    print("✓ light reader ran", flush=True)
    from moss_image_mlx import MOSSImagePipeline
    moss_worker.send = lambda m: None
    pipe = MOSSImagePipeline(str(d), low_memory=True, cache_dir=False)
    worst = 1.0
    ok = True
    for p, a, ids in zip(PROMPTS, lite, ids_light):
        pipe.text_encoder = None
        pipe._load_text_encoder()
        model = pipe.text_encoder.model
        n = len(model.layers)
        model.layers = [moss_worker._EvalEach(layer, i, n) for i, layer in enumerate(model.layers)]
        same_tokens = pipe.text_encoder.token_ids(p) == ids
        full = np.asarray(pipe.text_encoder.encode(p).astype(mx.float32))[0]
        pipe.free_text_encoder()
        if a.shape != full.shape:
            print(f"✗ “{p[:30]}…”: shapes differ {a.shape} vs {full.shape}")
            ok = False
            continue
        cos = (a * full).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(full, axis=-1) + 1e-8)
        rms = float(np.sqrt((a ** 2).mean()) / np.sqrt((full ** 2).mean()))
        worst = min(worst, float(cos.mean()))
        good = same_tokens and cos.mean() > 0.8 and 0.7 < rms < 1.3
        ok = ok and good
        print(f"{'✓' if good else '✗'} “{p[:30]}…”: {len(cos)} tokens{'' if same_tokens else ' (tokens differ!)'}, "
              f"closeness {cos.mean():.3f} (lowest {cos.min():.3f}), strength {rms:.2f}×", flush=True)
    if ok:
        (Path.home() / ".protoartstudio" / "moss_light_ok.json").write_text(json.dumps({"ok": True, "closeness": worst}))
        print("The light prompt reader works on this Mac.")


if __name__ == "__main__":
    main()

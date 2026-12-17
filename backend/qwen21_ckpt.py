"""🧩 Your own Qwen-Image 2.1 picture model (a fine-tune or a merge, e.g. an "uncensored" build: one .safetensors from
ComfyUI's folder or Civitai, or a diffusers "transformer" folder of several files) on the fast engine, made the way
klein_ckpt.py makes Klein's: once per file, layer by layer (an 8 GB Mac copes), turned back into full numbers
(bf16, fp16, fp8 / fp8_scaled, ComfyUI int8 with its scales), renamed to the fast engine's names (the same as
Hugging Face's, except the shared modulation layer), shrunk to 4-bit exactly as the ready-made Qwen-Image 2.1 copy
is, and written in its files and order. Its text reader, picture decoder and tokenizer are the ready-made copy's
(linked, not copied): a fine-tune like this doesn't change them.

Not readable: GGUF files and bitsandbytes NF4 (4-bit) files; use the bf16, fp8 or int8 file of the same model.
The original file is only read, never changed or moved."""
import json
import re
import struct
import sys
from pathlib import Path

import klein_ckpt

REF_REPO = ("mflux-community/qwen-image-2-1-mflux-q4", "b6c0fc76350650482d13aea89b316c28cd487f7f")
BLOCKS = 32


# ------------------------------------------------------------------------------------------ which files
def files_of(path):
    """A file, or a folder (a diffusers "transformer" folder, or a model folder with one): its .safetensors files."""
    p = Path(path)
    if p.is_dir():
        sub = p / "transformer" if (p / "transformer").is_dir() else p
        return sorted(f for f in sub.glob("*.safetensors") if not f.name.startswith("._"))
    if p.suffix.lower() == ".safetensors":
        # a part of a split model (…-00001-of-00004.safetensors): all its parts
        m = re.match(r"(.*)-\d{5}-of-(\d{5})\.safetensors$", p.name)
        if m:
            return sorted(p.parent.glob(f"{m.group(1)}-*-of-{m.group(2)}.safetensors"))
        return [p]
    return []


def detect(header):
    """{"size": "2.1", "fmt": "qwen21", "dtype": …, "blocks": n} for a Qwen-Image 2.1 picture model, else None.
    {"unreadable": why} for one stored in a way the app can't read."""
    keys = {klein_ckpt._strip(k) for k in header if k != "__metadata__"}
    if not keys or any(m in k for k in keys for m in ("lora_", "lokr_", ".hada_")):
        return None
    if any(k.endswith((".scales", ".biases")) for k in keys) or (header.get("__metadata__") or {}).get("mflux_version"):
        return None  # (a fast-engine copy's own files)
    # Qwen-Image 2.1's own layers (the older Qwen-Image has txt_in.weight and img_mlp.net.*, and two streams)
    if "img_in.weight" not in keys or "txt_in.in_layer.weight" not in keys \
            or not any(k.endswith("img_mlp.gate_layer.weight") for k in keys):
        return None
    if any(k.endswith((".absmax", ".quant_map", ".nested_absmax")) or "quant_state" in k for k in keys):
        return {"unreadable": "it's stored as bitsandbytes NF4 (4-bit), which the app can't read: use the model's "
                              "bf16, fp8 or int8 file"}
    blocks = {int(m.group(1)) for k in keys for m in [re.match(r"transformer_blocks\.(\d+)\.", k)] if m}
    dtypes = {str((v or {}).get("dtype")) for k, v in header.items() if k != "__metadata__"}
    return {"size": "2.1", "fmt": "qwen21", "dtype": "/".join(sorted(dtypes)), "blocks": (max(blocks) + 1) if blocks else 0}


def detect_path(path):
    """detect() over every file of a model (a split one is read as one)."""
    fs = files_of(path)
    if not fs:
        return None
    if str(path).lower().endswith(".gguf"):
        return {"unreadable": "it's a GGUF file, which the fast engine can't read: use the model's .safetensors file"}
    merged = {}
    try:
        for f in fs:
            h, _ = klein_ckpt.read_header(f)
            merged.update(h)
    except (OSError, ValueError, struct.error):
        return None
    return detect(merged)


def gguf_note(path):
    p = str(path).lower()
    if p.endswith(".gguf") and re.search(r"qwen[-_ ]?image[-_ ]?2", p):
        return "A Qwen-Image 2.1 GGUF file: the fast engine can't read GGUF. Use the same model's .safetensors file (bf16, fp8 or int8)."
    return None


# ------------------------------------------------------------------------------------------ names
def source_of(name, fmt="qwen21"):
    """The fast engine's layer `name` -> (the file's layer, its key suffix, part)."""
    return name.replace("modulation.layers.", "modulation."), "weight", None


class MultiReader:
    """klein_ckpt.Reader over several files (a split model) as one."""

    def __init__(self, paths):
        self.parts = [klein_ckpt.Reader(str(p)) for p in paths]
        self.header = {}
        for r in self.parts:
            self.header.update(r.header)

    def _of(self, key):
        for r in self.parts:
            if r.has(key):
                return r
        return None

    def has(self, key):
        return self._of(key) is not None

    def weight(self, base, suffix="weight"):
        r = self._of(f"{base}.{suffix}")
        if r is None:
            raise KeyError(f"{base}.{suffix}")
        return r.weight(base, suffix)

    def raw(self, key):
        return self._of(key).raw(key)

    def close(self):
        for r in self.parts:
            r.close()


# ------------------------------------------------------------------------------------------ where things go
def out_dir(path, hub=None):
    name = f"qwen21-own--{klein_ckpt._slug(path)}-q4"
    inner = klein_ckpt._home() / "fast-copies" / name
    if (inner / ".protoart-done").exists() or not hub:
        return inner
    outer = Path(hub) / "protoart-mlx" / name
    return outer if (outer / ".protoart-done").exists() else inner


def ready(path, hub=None):
    return (out_dir(path, hub) / ".protoart-done").exists()


def reference_dir(hub=None):
    """The ready-made Qwen-Image 2.1 4-bit copy on this Mac (a fast-copies copy first, else the download)."""
    repo, rev = REF_REPO
    tag = "models--" + repo.replace("/", "--")
    fast = klein_ckpt._home() / "fast-copies"
    cands = sorted(fast.glob(tag + "--*")) if fast.is_dir() else []
    if hub:
        snaps = Path(hub) / tag / "snapshots"
        if snaps.is_dir():
            cands += [snaps / rev] + sorted(d for d in snaps.iterdir() if d.name != rev)
    for d in cands:
        if (d / "transformer" / "model.safetensors.index.json").exists():
            return d
    return None


def looks_turbo(path):
    n = Path(path).name.lower()
    return bool(re.search(r"turbo|lightning|distill|\b[48][-_ ]?step", n))


# ------------------------------------------------------------------------------------------ the conversion
def convert(src, ref, out, say=print):
    fs = files_of(src)
    if not fs:
        raise ValueError("no .safetensors files there")
    rd = MultiReader(fs)
    info = detect({**rd.header})
    if not info:
        raise ValueError("this isn't a Qwen-Image 2.1 picture model")
    if info.get("unreadable"):
        raise ValueError(info["unreadable"])
    idx = json.loads((Path(ref) / "transformer" / "model.safetensors.index.json").read_text())
    want = {int(m.group(1)) for k in idx["weight_map"] for m in [re.match(r"transformer_blocks\.(\d+)\.", k)] if m}
    want = (max(want) + 1) if want else BLOCKS
    if info["blocks"] and info["blocks"] != want:
        raise ValueError(f"it has {info['blocks']} blocks; Qwen-Image 2.1 has {want}: it's another model")
    return klein_ckpt.convert(src, ref, out, say, rd=rd, info=info, source_fn=source_of, what="Qwen-Image 2.1")


def main():
    if sys.argv[1] == "convert":
        def say(m):
            print(json.dumps(m), flush=True)
        try:
            r = convert(sys.argv[2], sys.argv[3], sys.argv[4], say)
            say({"type": "done", **r})
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            say({"type": "error", "msg": str(e)})


if __name__ == "__main__":
    main()

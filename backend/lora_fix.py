"""🩹 LoRA files that hold the same layers twice under two naming styles (e.g. a Z-Image LoRA with both
"transformer.layers.5.attention.to_out.0.lora_down.weight" and "diffusion_model.layers.5.attention.out.lora_A.weight").
The fast engine refuses those ("both map to …"), so a copy with each layer once is made in the app's cache and used
instead. Your file is never changed. Pure Python: reads the header, copies the kept tensors' bytes as they are."""
import json
import re
import struct
from pathlib import Path

PREFIXES = ("base_model.model.", "diffusion_model.", "transformer.", "model.diffusion_model.", "lora_unet_")


def target(key):
    """One layer's name whichever style it's written in (prefix, to_out.0/out, lora_down/lora_A, lora_up/lora_B)."""
    k = key
    for p in PREFIXES:
        if k.startswith(p):
            k = k[len(p):]
            break
    k = k.replace(".to_out.0.", ".out.").replace(".to_out.", ".out.")
    k = re.sub(r"\.lora[._]down\b", ".lora_A", k)
    k = re.sub(r"\.lora[._]up\b", ".lora_B", k)
    return k


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 100_000_000:
            raise ValueError("not a .safetensors file")
        head = json.loads(f.read(n))
    return head, 8 + n


def duplicates(keys):
    """{key to drop: key kept}: for every layer written twice, the second naming style is dropped. The style kept is
    the one with more keys (ComfyUI's "diffusion_model." when it's a tie)."""
    keys = [k for k in keys if k != "__metadata__"]
    style = lambda k: next((p for p in PREFIXES if k.startswith(p)), "")  # noqa: E731
    count = {}
    for k in keys:
        count[style(k)] = count.get(style(k), 0) + 1
    order = sorted(keys, key=lambda k: (-count[style(k)], 0 if style(k) == "diffusion_model." else 1, k))
    seen, drop = {}, {}
    for k in order:
        t = target(k)
        if t in seen:
            drop[k] = seen[t]
        else:
            seen[t] = k
    return drop


def fixed(path, cache_dir):
    """The path to use for this LoRA: the file itself, or a cached copy without the doubled layers."""
    path = Path(path)
    try:
        head, start = read_header(path)
    except Exception:  # noqa: BLE001  (not readable here: the engine says what's wrong)
        return str(path)
    drop = duplicates(head)
    if not drop:
        return str(path)
    st = path.stat()
    out = Path(cache_dir) / f"{path.stem}-once-{int(st.st_mtime)}-{st.st_size}.safetensors"
    if out.exists():
        return str(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    keep = [k for k in head if k != "__metadata__" and k not in drop]
    new, off = {}, 0
    if "__metadata__" in head:
        new["__metadata__"] = head["__metadata__"]
    for k in keep:
        a, b = head[k]["data_offsets"]
        new[k] = dict(head[k], data_offsets=[off, off + (b - a)])
        off += b - a
    raw = json.dumps(new, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    tmp = out.with_suffix(".part")
    with open(path, "rb") as src, open(tmp, "wb") as dst:
        dst.write(struct.pack("<Q", len(raw)))
        dst.write(raw)
        for k in keep:
            a, b = head[k]["data_offsets"]
            src.seek(start + a)
            left = b - a
            while left:
                chunk = src.read(min(left, 8 << 20))
                if not chunk:
                    raise ValueError(f"{path.name} ends early: the file may be damaged")
                dst.write(chunk)
                left -= len(chunk)
    tmp.replace(out)
    print(f"[loras] {path.name}: {len(drop)} doubled layers left out (a copy is used: {out.name})", flush=True)
    return str(out)

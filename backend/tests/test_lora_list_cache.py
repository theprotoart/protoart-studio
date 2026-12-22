"""⚡ The LoRA list remembers what each file is between runs: an unchanged file isn't read again."""
import json
import os
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _lora(path, keys):
    head = json.dumps({k: {"dtype": "F16", "shape": [4, 4], "data_offsets": [0, 32]} for k in keys}).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)) + head + b"\0" * 32)


def test_second_run_reads_no_headers():
    import importlib
    home = tempfile.mkdtemp()
    old = os.environ.get("PROTOART_HOME")
    os.environ["PROTOART_HOME"] = home
    try:
        import paths
        importlib.reload(paths)
        import loras
        importlib.reload(loras)
        d = Path(tempfile.mkdtemp())
        _lora(d / "style.safetensors", ["lora_unet_down_blocks_0_attentions_0_proj_in.lora_down.weight"])
        # (scan + save_row_cache, as all_loras does: all_loras also lists your own LoRA folders and DiffusionBee's,
        # which on a real Mac are read too and broke the counts here)
        first = loras.scan(d)
        loras.save_row_cache()
        assert [r["name"] for r in first] == ["style"]
        assert (Path(paths.HOME) / "lora_list_cache.json").is_file()
        loras = importlib.reload(loras)  # (a new run: nothing in memory)
        calls = []
        real = loras._file_info
        loras._file_info = lambda p: calls.append(p) or real(p)
        again = loras.scan(d)
        assert calls == [] and again[0]["family"] == first[0]["family"]
        os.utime(d / "style.safetensors", (1, 1))  # a changed file is read again
        loras.scan(d)
        assert len(calls) == 1
    finally:
        if old is None:
            os.environ.pop("PROTOART_HOME", None)
        else:
            os.environ["PROTOART_HOME"] = old
        import paths as p2
        importlib.reload(p2)

"""LoRA problems from a tester's log (8 GB Mac, fast engine):
- an ERNIE LoRA ("Oxona-training-ernie-epoch-05", diffusion_model.layers.N.mlp.gate_proj…) in a folder set to
  Z-Image crashed Z-Image with "No LoRA layers were applied": now a clear message says it's for ERNIE;
- a Z-Image LoRA holding its layers twice (transformer.…to_out.0.lora_down and diffusion_model.…out.lora_A) crashed
  with "both map to": now a copy with each layer once is used (the file itself is never changed);
- a Civitai download already in the folder stopped the queue with "is already in": now that file is used;
- the strength a Civitai page recommends (Usage Tips · Strength 1.5) is kept and used when the LoRA is added."""
import json
import struct
import types
from pathlib import Path

import civitai
import loras as lora_scan
import lora_fix

ERNIE_KEYS = [f"diffusion_model.layers.{i}.mlp.{m}.lora_{ab}.weight" for i in range(2)
              for m in ("gate_proj", "up_proj", "linear_fc2") for ab in "AB"]
ZIT_A = [f"transformer.layers.{i}.attention.to_out.0.lora_{d}.weight" for i in range(3) for d in ("down", "up")]
ZIT_B = [f"diffusion_model.layers.{i}.attention.out.lora_{ab}.weight" for i in range(3) for ab in "AB"] + \
        [f"diffusion_model.layers.{i}.feed_forward.w1.lora_{ab}.weight" for i in range(3) for ab in "AB"]


def _write(path, keys, meta=None):
    head, blobs, off = {}, [], 0
    for n, k in enumerate(keys):
        data = struct.pack("<4f", n, n + 0.5, -n, 7)
        head[k] = {"dtype": "F32", "shape": [2, 2], "data_offsets": [off, off + len(data)]}
        blobs.append(data)
        off += len(data)
    if meta:
        head["__metadata__"] = meta
    raw = json.dumps(head).encode()
    Path(path).write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))
    return str(path)


def _tensor(path, key):
    head, start = lora_fix.read_header(path)
    a, b = head[key]["data_offsets"]
    with open(path, "rb") as f:
        f.seek(start + a)
        return f.read(b - a)


def test_layer_names_tell_ernie_from_zimage(tmp_path):
    assert lora_scan.structure_family("\n".join(ERNIE_KEYS)) == "ernie"
    assert lora_scan.structure_family("\n".join(ZIT_B)) == "zimage"
    assert lora_scan.structure_family("lora_unet_down_blocks_0") is None
    oxona = _write(tmp_path / "Oxona-training-ernie-epoch-05.safetensors", ERNIE_KEYS)
    assert lora_scan.detect_family(lora_scan.read_safetensors_header(oxona), "Oxona-training-ernie-epoch-05") == "ernie"
    # a Z-Image LoRA whose name doesn't say so was read as ERNIE before (the "diffusion_model." default)
    plain = _write(tmp_path / "amanda-epoch-10.safetensors", ZIT_B)
    assert lora_scan.detect_family(lora_scan.read_safetensors_header(plain), "amanda-epoch-10") == "zimage"


def test_doubled_layers_are_used_once(tmp_path):
    src = _write(tmp_path / "famegrid_spice_v2_z_image_fp32.safetensors", ZIT_A + ZIT_B, {"format": "pt"})
    before = Path(src).read_bytes()
    out = lora_fix.fixed(src, tmp_path / "cache")
    assert out != src and Path(src).read_bytes() == before  # your file isn't touched
    head, _ = lora_fix.read_header(out)
    keys = [k for k in head if k != "__metadata__"]
    assert sorted(keys) == sorted(ZIT_B), keys  # the fuller naming style is kept, each layer once
    assert head["__metadata__"] == {"format": "pt"}
    for k in ZIT_B:
        assert _tensor(out, k) == _tensor(src, k)
    assert not lora_fix.duplicates(head)
    assert lora_fix.fixed(src, tmp_path / "cache") == out  # made once
    one = _write(tmp_path / "plain.safetensors", ZIT_B)
    assert lora_fix.fixed(one, tmp_path / "cache") == one  # nothing doubled: the file itself


def test_ernie_lora_on_zimage_says_so(tmp_path):
    import engine
    oxona = _write(tmp_path / "Oxona-training-ernie-epoch-05.safetensors", ERNIE_KEYS)
    row = {"name": "Oxona-training-ernie-epoch-05", "file": oxona, "family": "zimage", "detected_family": "ernie"}
    was = lora_scan.all_loras
    lora_scan.all_loras = lambda d: [row]
    fake = types.SimpleNamespace(pipe=None, enhancer=None, sdxl_mlx=None, mlx=object(), drop_helpers=lambda: None,
                                 spec_cached=lambda s: True, emit=lambda e: None, unload=lambda **k: None)
    try:
        engine.Engine._mlx_load(fake, {"family": "zimage", "label": "Z-Image Turbo"}, [{"name": row["name"], "weight": 1}])
        raise AssertionError("an ERNIE LoRA was passed to Z-Image")
    except engine.UserError as e:
        assert "made for ERNIE" in str(e) and "Fix a type" in str(e), e
    finally:
        lora_scan.all_loras = was


def test_civitai_recommended_strength(tmp_path):
    assert civitai.recommended_strength({"settings": {"strength": 1.5}}) == 1.5
    assert civitai.recommended_strength({"settings": {"minStrength": 0.6, "maxStrength": 1.0}}) == 0.8
    assert civitai.recommended_strength({"description": "<p>Use it at <b>strength 0.7</b> for skin.</p>"}) == 0.7
    assert civitai.recommended_strength({"description": "LoRA weight: 0.6-0.8"}) == 0.7
    assert civitai.recommended_strength({"description": "Over 2 it may start to darken the image."}) is None
    assert civitai.recommended_strength({}, {"description": "nothing here"}) is None
    lora = _write(tmp_path / "Z-Detail-Slider.safetensors", ZIT_B)
    (tmp_path / "Z-Detail-Slider.civitai.info").write_text(json.dumps({"trainedWords": [], "strength": 1.5}))
    assert lora_scan.sidecar_strength(lora) == 1.5
    assert lora_scan.sidecar_strength(_write(tmp_path / "other.safetensors", ZIT_B)) is None


def test_civitai_file_already_there_is_used(tmp_path):
    import bee_backend
    have = tmp_path / "famegrid_spice_v2_z_image_fp32.safetensors"
    have.write_bytes(b"x")
    info = {"ok": True, "kind": "lora", "family": "zimage", "name": "Famegrid", "strength": 1.2, "trained_words": ["fg"],
            "file": {"name": have.name, "url": "https://civitai.com/api/download/models/1"}}
    saved = {k: getattr(bee_backend.civitai, k) for k in ("inspect", "download")}
    saved_dest = bee_backend.civitai_destinations
    bee_backend.civitai.inspect = lambda url, token=None: info
    bee_backend.civitai.download = lambda *a, **k: (_ for _ in ()).throw(ValueError(f"{have.name} is already in {tmp_path}."))
    bee_backend.civitai_destinations = lambda i: [{"path": str(tmp_path)}]
    eng = types.SimpleNamespace(emit=lambda e: None, cancel_event=types.SimpleNamespace(is_set=lambda: False))
    try:
        res = bee_backend.civitai_job({"url": "https://civitai.com/models/1"}, eng)
    finally:
        for k, v in saved.items():
            setattr(bee_backend.civitai, k, v)
        bee_backend.civitai_destinations = saved_dest
    assert res["path"] == str(have) and res["had"] and res["strength"] == 1.2


def test_trained_lora_keeps_its_type_in_a_typed_folder(tmp_path):
    """A LoRA made in Train (Z-Image) saved into a LoRA folder set to another type was listed as that type, so Create
    (Z-Image) didn't show it. The type the app wrote into the file wins over the folder's."""
    d = tmp_path / "loras"
    d.mkdir()
    _write(d / "oksana_zit.safetensors", ZIT_B, {"beestudio_family": "zimage"})
    _write(d / "someone-elses.safetensors", ZIT_B)
    was = dict(lora_scan.FOLDER_FAMILY)
    lora_scan.FOLDER_FAMILY.clear()
    lora_scan.FOLDER_FAMILY[str(d)] = "sdxl"
    try:
        rows = {r["name"]: r for r in lora_scan.all_loras(str(d))}
    finally:
        lora_scan.FOLDER_FAMILY.clear()
        lora_scan.FOLDER_FAMILY.update(was)
    assert rows["oksana_zit"]["family"] == "zimage", rows["oksana_zit"]
    assert rows["someone-elses"]["family"] == "sdxl"  # your folder's type still counts for the others

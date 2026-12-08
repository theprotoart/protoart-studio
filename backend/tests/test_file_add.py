"""📥 Adding files: what a dropped / linked file is (file_add), copying into the app's folder, Hugging Face lists of
files, CivArchive links, Klein text readers in the model list, and the 8 GB window fix in main.js."""
import json
import os
import struct
import tempfile
from pathlib import Path

import file_add
import paths


def _st(path, header):
    hb = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb)


def _t(shape, dtype="BF16"):
    return {"dtype": dtype, "shape": shape, "data_offsets": [0, 0]}


def test_classify_kinds():
    lora = {"diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight": _t([4, 3072]),
            "diffusion_model.double_blocks.0.img_attn.qkv.lora_B.weight": _t([9216, 4]),
            "diffusion_model.single_blocks.0.linear1.lora_A.weight": _t([4, 3072])}
    r = file_add.classify(lora, "klein-detail-slider")
    assert r["kind"] == "lora" and r["store"] == "loras"
    lokr = {"lycoris_double_blocks_0_img_attn_qkv.lokr_w1": _t([4, 4]), "lycoris_double_blocks_0_img_attn_qkv.lokr_w2": _t([4, 4])}
    assert file_add.classify(lokr, "snofs")["kind"] == "lora"
    sdxl = {"model.diffusion_model.input_blocks.0.0.weight": _t([320, 4, 3, 3]),
            "conditioner.embedders.1.model.ln_final.weight": _t([1280])}
    r = file_add.classify(sdxl, "x")
    assert r["kind"] == "model" and r["store"] == "models" and r["family"] == "sdxl"
    vae = {"encoder.conv_in.weight": _t([128, 3, 3, 3]), "decoder.conv_in.weight": _t([512, 4, 3, 3])}
    r = file_add.classify(vae, "sdxl_vae")
    assert r["kind"] == "vae" and r["store"] == "vaes"
    f2vae = {"encoder.conv_in.weight": _t([128, 3, 3, 3]), "decoder.conv_in.weight": _t([512, 32, 3, 3])}
    r = file_add.classify(f2vae, "flux2-vae")
    assert r["kind"] == "vae" and r["store"] is None and "already" in r["note"]
    cn = {"control_model.input_hint_block.0.weight": _t([16, 3, 3, 3])}
    assert file_add.classify(cn, "qr")["store"] == "controlnets"
    reader = {"model.embed_tokens.weight": _t([151936, 2560]), "model.norm.weight": _t([2560])}
    for i in range(2):
        reader[f"model.layers.{i}.self_attn.q_proj.weight"] = _t([4096, 2560])
        reader[f"model.layers.{i}.mlp.down_proj.weight"] = _t([2560, 9728])
    r = file_add.classify(reader, "qwen3-4b-abliterated")
    assert r["kind"] == "text_encoder" and r["store"] == "text_encoders" and r["klein"] == "4b"
    # Qwen3.5 mixes layers without full attention: not a Klein reader
    r35 = dict(reader)
    r35["model.layers.2.linear_attn.in_proj_qkvz.weight"] = _t([8192, 4096])
    r35["model.layers.2.mlp.down_proj.weight"] = _t([4096, 12288])
    for k in [k for k in r35 if "embed_tokens" in k]:
        r35[k] = _t([248320, 4096])
    assert file_add.classify(r35, "qwen3.5_9b")["kind"] != "text_encoder"
    junk = {"some.layer.weight": _t([3, 3])}
    assert file_add.classify(junk, "x")["store"] is None


def test_klein_checkpoint_and_moss_int8():
    klein = {}
    for i in range(8):
        klein[f"double_blocks.{i}.img_attn.qkv.weight"] = _t([12288, 4096])
    for i in range(24):
        klein[f"single_blocks.{i}.linear1.weight"] = _t([36864, 4096])
    klein["double_stream_modulation_img.lin.weight"] = _t([24576, 4096])
    r = file_add.classify(klein, "SNOFS Merged Klein 9b")
    assert r["kind"] == "model" and r["klein"] == "9b" and r["store"] == "models"
    moss = {"model.diffusion_model.shared_block_modulation.weight": _t([6, 4096], "I8"),
            "model.diffusion_model.layers.0.proj.ffn_up_gate.weight": _t([8, 8], "I8")}
    r = file_add.classify(moss, "moss_image_sft_int8_convrot")
    assert r["family"] == "moss" and r["store"] is None and "bf16" in r["note"]
    moss16 = {k: _t(v["shape"]) for k, v in moss.items()}
    assert file_add.classify(moss16, "moss_image_sft_bf16")["store"] == "models"


def _with_home(fn):
    with tempfile.TemporaryDirectory() as d:
        saved = {a: getattr(paths, a) for a in paths.STORE.values()}
        try:
            for name, attr in paths.STORE.items():
                setattr(paths, attr, Path(d) / "home" / name)
            fn(Path(d))
        finally:
            for a, v in saved.items():
                setattr(paths, a, v)


def test_check_and_add_copy_without_touching_the_original():
    def run(d):
        src = d / "downloads" / "Flux Klein - NSFW v2.safetensors"
        src.parent.mkdir()
        _st(src, {"diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight": _t([4, 3072])})
        before = src.read_bytes()
        r = file_add.check(src)
        assert r["kind"] == "lora" and r["store"] == "loras" and not r.get("already")
        out = file_add.add(src)
        assert Path(out["path"]).parent == paths.LORAS_DIR and Path(out["path"]).read_bytes() == before
        assert src.read_bytes() == before  # (yours, as it was)
        assert file_add.add(src)["had"]  # the same file again: nothing more
        again = file_add.check(out["path"])
        assert again["already"] == "loras"
        # a text reader saved into a LoRA folder can still be added (the LoRA list doesn't use it)
        import klein_te
        real = klein_te.detect_file
        klein_te.detect_file = lambda p: {"size": "4b", "hidden": 2560, "layers": 36, "fmt": "gguf", "arch": "qwen3"}
        try:
            g = paths.LORAS_DIR / "qwen3-4b-abl-q4_0.gguf"
            g.write_bytes(b"GGUF")
            r = file_add.check(g)
            assert r["store"] == "text_encoders" and not r.get("already")
        finally:
            klein_te.detect_file = real
        wf = d / "downloads" / "workflow.json"
        wf.write_text("{}")
        assert file_add.check(wf)["kind"] == "workflow"
        ck = d / "downloads" / "old.ckpt"
        ck.write_bytes(b"x")
        assert file_add.check(ck)["store"] is None
        try:
            file_add.add(ck)
            raise AssertionError("a .ckpt must not be added")
        except ValueError as e:
            assert "Convert" in str(e)
    _with_home(run)


def test_gguf_reader_goes_to_text_encoders_and_is_listed_as_a_klein_model():
    import klein_te
    import model_hub
    from tests.test_klein_te import _tiny_reader

    def run(d):
        g = d / "qwen3-4b-abl-q4_0.gguf"
        _tiny_reader(str(g), hidden=64)
        r = file_add.check(g)
        assert r["kind"] == "text_encoder" and r["store"] is None  # (64 wide: fits neither Klein)
        real = klein_te.detect_file
        klein_te.detect_file = lambda p: {"size": "4b", "hidden": 2560, "layers": 36, "fmt": "gguf", "arch": "qwen3"}
        try:
            r = file_add.check(g)
            assert r["store"] == "text_encoders" and r["klein"] == "4b"
            out = file_add.add(g)
            assert Path(out["path"]).parent == paths.TEXT_ENCODERS_DIR
            big = Path(out["path"])
            with open(big, "ab") as f:  # (readers under 0.5 GB aren't listed; this one is "big")
                f.truncate(600_000_000)
            model_hub._scan_cache.clear()
            found = model_hub.klein_readers()
            assert len(found) == 1 and found[0]["klein_te"] == str(big)
            spec = model_hub.local_to_spec(found[0])
            assert spec["klein_te"] == str(big) and spec["klein_size"] == "4b" and spec["mlx_base"] == "flux2-klein-4b"
            assert spec["engine"] == "mlx" and "with reader" in spec["label"] and not spec.get("klein_file")
        finally:
            klein_te.detect_file = real
            model_hub._scan_cache.clear()
    _with_home(run)


def test_hugging_face_files_rows():
    files = {"Flux Klein - NSFW v2.safetensors": 300_000_000, "README.md": 10, "qwen3-4b-abl-q4_0.gguf": 2_370_000_000,
             "unet-Q4_K.gguf": 5_000_000_000}
    heads = {"Flux Klein - NSFW v2.safetensors": {"diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight": _t([4, 3072])}}
    rows, more = file_add.hf_files("AntiLeecher/Flux-Klein-NSFW-Lora", files, lambda n: heads[n])
    by = {r["name"]: r for r in rows}
    assert more == 0 and "README.md" not in by
    lo = by["Flux Klein - NSFW v2.safetensors"]
    assert lo["kind"] == "lora" and lo["directory"] == "loras"
    assert lo["url"] == "https://huggingface.co/AntiLeecher/Flux-Klein-NSFW-Lora/resolve/main/Flux%20Klein%20-%20NSFW%20v2.safetensors"
    te = by["qwen3-4b-abl-q4_0.gguf"]
    assert te["kind"] == "text_encoder" and te["directory"] == "text_encoders" and te["klein"] == "4b"
    assert by["unet-Q4_K.gguf"]["store"] is None


def test_model_hub_inspect_lists_files_for_lora_links():
    import model_hub
    real = model_hub._hf_header
    model_hub._hf_header = lambda repo, n: {"x.lora_A.weight": _t([4, 8]), "__metadata__": {}}
    try:
        class Info:
            gated = True
        r = model_hub._files_found("diroverflo/FLux_Klein_9B_NSFW", {"a.safetensors": 1e8}, Info())
        assert r["kind"] == "files" and r["files"][0]["kind"] == "lora" and any("gated" in n for n in r["notes"])
    finally:
        model_hub._hf_header = real


def test_link_install_targets():
    import link_import
    f = {"name": "qwen3-4b-abl-q4_0.gguf", "directory": "text_encoders",
         "url": "https://huggingface.co/Cordux/flux2-klein-4B-uncensored-text-encoder/resolve/main/qwen3-4b-abl-q4_0.gguf"}
    assert link_import.install_target(f)[0] is None  # (a workflow's text encoder: the app has its own)
    assert link_import.install_target(f, picked=True)[0] == "text_encoders"
    bad = dict(f, directory="loras", url=f["url"].replace(".gguf", ".bin"))
    assert link_import.install_target(bad, picked=True)[0] is None
    gg = dict(f, directory="loras")
    assert link_import.install_target(gg, picked=True)[0] is None  # (.gguf only as a text reader)
    assert file_add.dest_dir("text_encoders") == paths.TEXT_ENCODERS_DIR


def test_civarchive_links():
    import civitai
    import link_import
    assert civitai.parse_ref("https://civarchive.com/models/2581155?modelVersionId=2914766") == (2581155, 2914766)
    assert link_import.kind_of("https://civarchive.com/models/2581155?modelVersionId=2914766") == "civitai"
    assert link_import.kind_of("https://civitai.green/models/1") == "civitai"

    def gone(url, token=None):
        raise ValueError("Civitai doesn't have that model (or it was removed).")
    try:
        civitai.inspect("https://civarchive.com/models/2581155", get=gone)
        raise AssertionError
    except ValueError as e:
        assert "drop it on the app's window" in str(e)
    try:
        civitai.inspect("https://civitai.com/models/2581155", get=gone)
        raise AssertionError
    except ValueError as e:
        assert "CivArchive" not in str(e)


def test_small_macs_draw_the_window_without_the_graphics_chip():
    main = (Path(__file__).resolve().parents[2] / "app" / "main.js").read_text()
    assert "disableHardwareAcceleration" in main and "SMALL_MAC" in main
    assert "render-process-gone" in main and "child-process-gone" in main


def test_a_fast_engine_part_isnt_a_klein_checkpoint():
    import klein_ckpt
    h = {"__metadata__": {"mflux_version": "0.18.0", "quantization_level": "4"}}
    for i in range(5):
        h[f"transformer_blocks.{i}.attn.to_q.weight"] = _t([3072, 384], "U32")
        h[f"transformer_blocks.{i}.attn.to_q.scales"] = _t([3072, 48])
    for i in range(20):
        h[f"single_transformer_blocks.{i}.attn.to_qkv_mlp_proj.weight"] = _t([27648, 384], "U32")
    h["double_stream_modulation_img.linear.weight"] = _t([18432, 384], "U32")
    assert klein_ckpt.detect(h) is None


def test_hugging_face_links_with_spaces():
    import model_hub
    r = model_hub.parse_source("https://huggingface.co/AntiLeecher/Flux-Klein-NSFW-Lora/blob/main/Flux%20Klein%20-%20NSFW%20v2.safetensors")
    assert r == ("AntiLeecher/Flux-Klein-NSFW-Lora", "Flux Klein - NSFW v2.safetensors")
    assert model_hub.parse_source("huggingface.co/a/b/resolve/main/x.safetensors?download=true") == ("a/b", "x.safetensors")


def test_hf_header_reads_one_files_header():
    import sys
    import types
    import model_hub

    class T:
        def __init__(self, dtype, shape):
            self.dtype, self.shape = dtype, shape

    class FM:
        metadata = {"format": "pt"}
        tensors = {"x.lora_A.weight": T("BF16", [4, 8])}

    class Api:
        def parse_safetensors_file_metadata(self, repo, filename):
            assert (repo, filename) == ("a/b", "Flux Klein - NSFW v2.safetensors")
            return FM()
    fake = types.ModuleType("huggingface_hub")
    fake.HfApi = Api
    real = sys.modules.get("huggingface_hub")
    sys.modules["huggingface_hub"] = fake
    try:
        h = model_hub._hf_header("a/b", "Flux Klein - NSFW v2.safetensors")
        assert h["x.lora_A.weight"] == {"dtype": "BF16", "shape": [4, 8]} and h["__metadata__"]["format"] == "pt"
    finally:
        if real is not None:
            sys.modules["huggingface_hub"] = real
        else:
            del sys.modules["huggingface_hub"]

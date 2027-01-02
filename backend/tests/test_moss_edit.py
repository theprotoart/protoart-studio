"""✏️ MOSS-Image edits (moss_edit.py, run in the MOSS worker): the references packed exactly as the inverse of
moss-image-mlx's unpacking, their RoPE positions (reference i at r = i + 1, t = 0, centred rows and columns) with the
same bands as its rope_table, their sizes (long edge 512, multiples of 16), and the wiring: Edit with words on
MOSS-Image goes to _moss_edit with the edit LoRA and FLUX.2's encoder, the worker encodes the references, Chain
offers MOSS-Image in Edit with words, and a ComfyUI PiD 4× decoder becomes ⬆ Upscale 4×."""
from pathlib import Path

import numpy as np

import comfy_chain
import moss_edit

ROOT = Path(__file__).resolve().parents[2]


def test_pack_is_the_inverse_of_mlx_unpacking():
    z = np.random.default_rng(0).standard_normal((1, 128, 5, 7)).astype(np.float32)
    nhwc = moss_edit.unpack(z)
    assert nhwc.shape == (1, 10, 14, 32)
    assert np.array_equal(moss_edit.pack(nhwc), z)


def test_reference_positions_and_bands():
    c = moss_edit.ref_coords([(2, 3), (1, 2)])
    assert c.shape == (8, 4)
    assert list(c[:6, 0]) == [1] * 6 and list(c[6:, 0]) == [2, 2] and not c[:, 1].any()
    assert list(c[:3, 3]) == [-1, 0, 1] and list(c[:6:3, 2]) == [-0.5, 0.5] and list(c[6:, 3]) == [-0.5, 0.5]
    s, co = moss_edit.phases(c, 128, 10000.0)
    assert s.shape == (8, 128) and np.allclose(s[:, :64], s[:, 64:])
    # the r axis is the first band group: reference 1's first phase is sin(1 * 1) at band 0
    assert np.isclose(s[0, 0], np.sin(1.0)) and np.isclose(co[6, 0], np.cos(2.0))


def test_reference_sizes():
    assert moss_edit.ref_size(1024, 768) == (512, 384)
    assert moss_edit.ref_size(300, 200) == (304, 192)  # (round to the nearest 16)
    assert all(v % 16 == 0 for v in moss_edit.ref_size(1000, 333))


def test_engine_worker_and_ui_wiring():
    eng = (ROOT / "backend" / "engine.py").read_text()
    assert 'if spec and spec.get("moss"):  # ✏️ MOSS-Image with its edit LoRA' in eng and "def _moss_edit" in eng
    assert 'req.update({"refs": args["moss_refs"], "vae_encoder": args["moss_vae"]' in eng
    worker = (ROOT / "backend" / "moss_worker.py").read_text()
    assert "moss_edit.encode_refs(a[\"vae_encoder\"]" in worker and "moss_edit.clear()" in worker
    import moss_engine
    assert moss_engine.EDIT_LORA["repo"] == "chinoll/Moss-Image-Edit" and moss_engine.VAE_REPO == "OpenMOSS-Team/MOSS-Image-SFT"
    assert (moss_engine.EDIT_STEPS, moss_engine.EDIT_CFG, moss_engine.EDIT_REF_EDGE) == (30, 5.0, 1024)
    app = (ROOT / "app" / "renderer" / "app.js").read_text()
    assert 'this.form.edit_model === "moss_mlx" && this.editModelMoss()' in app
    flow = (ROOT / "app" / "renderer" / "flow.js").read_text()
    assert '"h3_image", "moss_mlx"' in flow and 'id: "mossedit"' in flow


def test_has_vae_encoder_reads_headers(tmp_path=None):
    import json
    import struct
    import tempfile
    import moss_engine
    d = Path(tempfile.mkdtemp())
    head = json.dumps({"encoder.conv_in.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    (d / "a.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + b"\0\0\0\0")
    assert moss_engine.has_vae_encoder(d)
    head = json.dumps({"decoder.conv_in.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
    (d / "a.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + b"\0\0\0\0")
    assert not moss_engine.has_vae_encoder(d) and not moss_engine.has_vae_encoder(None)


def test_pid_decoder_becomes_upscale():
    wf = {"1": {"class_type": "UNETLoader", "inputs": {"unet_name": "moss_image_sft_bf16.safetensors"}},
          "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "a red bus"}},
          "3": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 1024, "height": 1024}},
          "4": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0], "negative": ["2", 0],
                                                     "latent_image": ["3", 0], "steps": 4, "cfg": 1.0, "denoise": 1.0}},
          "5": {"class_type": "PiDDecode", "inputs": {"samples": ["4", 0]}},
          "6": {"class_type": "SaveImage", "inputs": {"images": ["5", 0]}}}
    r = comfy_chain.to_chain(wf)
    kinds = [(s["type"], s.get("tool"), s.get("scale")) for s in r["steps"]]
    assert kinds == [("make", None, None), ("tool", "enhance", 4)], kinds
    assert any("Upscale" in n for n in r["notes"])


def test_edit_turbo_menu():
    """⚡ Edit with words on a MOSS-Image model has its own turbo menu (best tested first, or none): it no longer follows
    Create's ✕ on the turbo, which made an edit run 30 steps at 43 s each (Jan 2027)."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[2] / "app" / "renderer"
    js = (root / "app.js").read_text()
    assert "editTurboPick(id)" in js and 'loadJSON("protoart.editTurbo." + id, null)' in js
    assert "const name = this.editTurboPick(id)" in js
    assert 'class="model-sort small edit-turbo"' in (root / "index.html").read_text()


def test_turbo_edits_use_the_full_model():
    """Chain: Edit with words on MOSS-Image · Turbo ignored the picture (its built-in turbo schedule doesn't use the
    edit LoRA's conditioning): edits on Turbo run on the full MOSS-Image with a few-step LoRA (Jan 2027)."""
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "engine.py").read_text()
    assert 'and spec.get("moss") and not turbo_spec:' in src
    assert "if turbo_spec and not t:" in src and '"moss_image_sft_4step" in l["name"].lower()' in src


def test_chain_edit_shows_the_turbo_and_times_it():
    """Chain's Edit with words on a MOSS-Image model shows the ⚡ Turbo menu (not 23 steps), and a turbo edit is timed on
    its own (the 30-step edit's 20 minutes scaled to its steps until it's measured) (Jan 2027)."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[2] / "app" / "renderer"
    html = (root / "index.html").read_text()
    js = (root / "app.js").read_text()
    assert "editTurboRows(n.model).length" in html and 'class="fn-turbo"' in html
    assert '"@t" + j.moss_turbo.steps' in js and "0.15 + 0.85 * j.moss_turbo.steps / 30" in js


def test_queue_tells_the_turbo_steps():
    """The queue's job list carries a MOSS edit's turbo steps, so its time estimate isn't the 30-step edit's (Jan 2027)."""
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "bee_backend.py").read_text()
    assert 'info["moss_turbo"] = {"steps": int(t["steps"])}' in src


def test_picture_read_at_the_drawn_size():
    """chinoll's edit LoRA was trained with the picture and the result the same size: a 512 px reading of the picture
    under a 768/1024 px result kept only its style (Jan 2027)."""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    assert '"ref_size": [draw_w, draw_h]' in (root / "engine.py").read_text()
    assert 'a.get("ref_size")' in (root / "moss_worker.py").read_text()
    assert "first_size" in (root / "moss_edit.py").read_text()


def test_image_to_image_sends_the_edit_turbo():
    """Every Edit with words run carries the MOSS turbo (it's in h3EditArgs, which every edit sends)."""
    from pathlib import Path
    src = (Path(__file__).resolve().parents[2] / "app" / "renderer" / "app.js").read_text()
    i = src.index("    h3EditArgs() {")
    assert "...this.mossTurboArgs(this.editModelId())" in src[i:i + 1200]


def test_moss_edit_describes_the_picture():
    """MOSS-Image's prompt reader can't see the picture: the edit adds a visible description of it (Jan 2027)."""
    import types
    import engine
    e = engine.Engine.__new__(engine.Engine)
    said = []
    e.emit = said.append
    e.interrogate = lambda a: {"prompt": "The image shows a muscular man with spiky blond hair."}
    from PIL import Image
    import tempfile
    from pathlib import Path
    im = Image.new("RGB", (32, 32), (10, 200, 30))
    out = e._moss_describe(im, "make it a photo", Path(tempfile.mkdtemp()))
    assert out == "make it a photo\n\nIn the picture: A muscular man with spiky blond hair."
    e.interrogate = lambda a: (_ for _ in ()).throw(AssertionError("described twice"))
    assert e._moss_describe(im, "again", Path(tempfile.mkdtemp())).endswith("spiky blond hair.")
    assert any("Added to the prompt" in m.get("msg", "") for m in said)


def test_face_fix_looks_again_at_twice_the_size():
    """A small face (640 px MOSS edit) wasn't found by Face fix: it looks again at twice the size (Jan 2027)."""
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "engine.py").read_text()
    assert "looking again at twice the size" in src and "r2.resize(out.size, Image.LANCZOS)" in src

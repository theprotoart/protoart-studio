"""🔍 Add detail (Image to image), 👥 a different face for each person (face swap), Chain's extra face photos and
template downloads, and PyTorch pictures making room on small Macs."""
import json
import subprocess
import threading
from pathlib import Path

from PIL import Image

import engine

ROOT = Path(__file__).resolve().parents[2]


def _js(file, expr):
    js = "globalThis.window = undefined;\n" + (ROOT / "app" / "renderer" / file).read_text() + \
         f"\nconsole.log(JSON.stringify({expr}));"
    r = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr[-800:]
    return json.loads(r.stdout)


def test_add_detail_jobs():
    d = "{how: 'fast', size: 1, amount: 'medium', prompt: ' detailed fur '}"
    cmd, args = _js("i2i_canvas.js", f"DetailLogic.fastJob({d}, '/p.png', 5)")
    assert cmd == "detail_upscale" and args["scale"] == 1 and args["strength"] == 0.3 and args["prompt"] == "detailed fur"
    assert args["path"] == "/p.png" and args["flow_dpo"] is True
    assert _js("i2i_canvas.js", "DetailLogic.fastJob({size: 2, amount: 'strong'}, '/p.png', 1)[1].scale") == 2
    t = _js("i2i_canvas.js", "[DetailLogic.tileSettings({amount: 'light'}, 8), DetailLogic.tileSettings({amount: 'light'}, 32)]")
    assert t[0]["control"]["type"] == "tile" and abs(t[0]["strength"] - 0.3) < 1e-9 and t[0]["side"] == 640 and t[1]["side"] == 896
    assert "detail" in _js("i2i_canvas.js", "DetailLogic.PROMPT")
    z = _js("i2i_canvas.js", "DetailLogic.fastJob({how: 'ztile', size: 1, amount: 'medium'}, '/p.png', 1)[1]")
    assert z["engine"] == "ztile" and z["flow_dpo"] is False
    assert _js("i2i_canvas.js", "DetailLogic.fastJob({how: 'fluxup', size: 2}, '/p.png', 1)[1].engine") == "fluxup"
    assert "engine" not in _js("i2i_canvas.js", "DetailLogic.fastJob({how: 'fast'}, '/p.png', 1)[1]")
    types = "[{id: 'tile', family: 'sd15'}, {id: 'union:tile', family: 'sdxl'}, {id: 'user:TTPLANET_Controlnet_Tile_realistic_v2_fp16', family: 'sdxl'}]"
    assert _js("i2i_canvas.js", f"[DetailLogic.tileFor({types}, 'sdxl').id, DetailLogic.tileFor({types}, 'sd15').id, DetailLogic.tileFor({types}, 'flux')]") == \
        ["user:TTPLANET_Controlnet_Tile_realistic_v2_fp16", "tile", None]
    assert _js("i2i_canvas.js", "DetailLogic.tileFor([{id: 'union:tile', family: 'sdxl'}], 'sdxl').id") == "union:tile"
    groups = _js("i2i_canvas.js", "I2I_GROUPS")
    assert next(g for g in groups if g["id"] == "detail")["modes"] == ["detail"]  # (its own tile, Jan 2027)
    assert "detail" not in next(g for g in groups if g["id"] == "fix")["modes"]


def test_each_person_gets_their_own_photos():
    ok = _js("i2i_canvas.js", "SwapPeople.list({picks: [2, 0], people: {0: {face: 'a'}, 2: {face: 'b', more: ['c', 'd', 'e', 'f', 'g']}}})")
    assert ok["list"] == [{"which": [0], "face": "a", "more": []}, {"which": [2], "face": "b", "more": ["c", "d", "e", "f"]}]
    assert "face 2" in _js("i2i_canvas.js", "SwapPeople.list({picks: [1], people: {}})")["error"]
    assert "Find faces" in _js("i2i_canvas.js", "SwapPeople.list({picks: []})")["error"]


def test_face_swap_one_person_after_another(tmp_path):
    e = engine.Engine.__new__(engine.Engine)
    e.emit = lambda m: None
    pics = {}
    for name, c in (("group", (50, 50, 50)), ("anna", (200, 0, 0)), ("anna2", (190, 0, 0)), ("ben", (0, 0, 200))):
        pics[name] = Image.new("RGB", (64, 64), c)
    e._source_picture = lambda a, what="picture": ({"path": a.get("path") or a.get("init_image"), "id": 1}, pics[Path(a.get("path") or a.get("init_image") or "group").stem])
    calls = []

    class _Swapper:
        model, licence, label = "hyperswap", "test", "test"

        def swap(self, face, target, which, extra_faces=(), **k):
            calls.append((face.getpixel((0, 0)), which, len(extra_faces)))
            self.photos_used = 1 + len(extra_faces)
            out = target.copy()
            out.putpixel((len(calls), 0), face.getpixel((0, 0)))
            return out, 1

    e.face_swapper = _Swapper()
    e.face_finder = object()
    e._restore_faces = lambda im, a: (im, {})
    e._swap_safeguard = lambda im, what: 0.0
    saved = {}

    def _save(im, settings, suffix=""):
        saved.update(settings=settings, image=im)
        p = tmp_path / "out.png"
        im.save(p)
        return p

    e._save = _save

    class _Lib:
        def add_image(self, path, settings, **k):
            return {"id": 9, "path": str(path), "settings": settings}

        def set_nsfw_score(self, i, s):
            pass

    e.library = _Lib()
    e._content_check = lambda rec, im: rec
    import thumbs
    old = thumbs.make
    thumbs.make = lambda *a, **k: None
    try:
        rec = e.faceswap({"consent": True, "init_image": "group", "swapper": "hyperswap",
                          "people": [{"which": [0], "face": "anna", "more": ["anna2"]}, {"which": "left:1", "face": "ben"}]})
    finally:
        thumbs.make = old
    assert calls == [((200, 0, 0), [0], 1), ((0, 0, 200), "left:1", 0)]  # each person, with their own photos
    out = saved["image"]
    assert out.getpixel((1, 0)) == (200, 0, 0) and out.getpixel((2, 0)) == (0, 0, 200)  # the second swap built on the first
    assert saved["settings"]["faceswap"]["people"] == 2 and saved["settings"]["faceswap"]["likeness_photos"] == [2, 1]
    assert rec["id"] == 9


def test_chain_face_swap_takes_more_photos_of_the_same_face():
    ports = _js("flow.js", "FlowLogic.ports({type: 'faceswap', facePics: 2}).map((p) => p.key)")
    assert ports == ["in", "face", "f2", "f3"]
    assert _js("flow.js", "FlowLogic.ports({type: 'faceswap'}).map((p) => p.key)") == ["in", "face"]


def test_templates_offer_the_better_model_to_download():
    have = "[{id: 'sdxl_a', family: 'sdxl'}, {id: 'sd15_a', family: 'sd15'}]"
    can = "[{id: 'zimage_turbo_mlx_q4', family: 'zimage', download_gb: 6}, {id: 'zimage_big', family: 'zimage', download_gb: 20}, {id: 'h3_image', family: 'h3', download_gb: 28}]"
    pick = lambda prefer: _js("flow.js", f"(FlowLogic.pickModel({prefer}, {have}, {can}) || {{}}).id")
    assert pick("['zimage', 'sdxl', 'sd15']") == "zimage_turbo_mlx_q4"  # not on this Mac: offered (▶ Run asks first)
    assert pick("['sdxl', 'sd15']") == "sdxl_a"
    assert pick("['h3_image', 'sdxl']") == "sdxl_a"  # a giant download is never picked for you
    assert pick("['ernie', 'sd15']") == "sd15_a"  # no recommended download for that family: the next one installed
    have2 = "[{id: 'zimage_mine', family: 'zimage'}]"
    assert _js("flow.js", f"FlowLogic.pickModel(['zimage'], {have2}, {can}).id") == "zimage_mine"  # installed wins


class _Patch:
    def __init__(self):
        self.undo = []

    def setattr(self, obj, name, value):
        self.undo.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def close(self):
        for obj, name, value in reversed(self.undo):
            setattr(obj, name, value)


def test_pytorch_picture_makes_room_on_small_macs():
    monkeypatch = _Patch()
    try:
        _room(monkeypatch)
    finally:
        monkeypatch.close()


def _room(monkeypatch):
    e = engine.Engine.__new__(engine.Engine)
    said = []
    e.emit = said.append
    stopped = []

    class _W:
        def __init__(self, name):
            self.name = name
            self.proc = type("P", (), {"poll": lambda s: None})()

        def stop(self):
            stopped.append(self.name)

    e.mlx, e.sdxl_mlx, e.moss = _W("klein"), None, _W("moss")
    e.prompt_enhancer = object()
    e.interrogator = e.face_restorer = e.enhancer = None
    dropped = []
    e.drop_helpers = lambda: dropped.append(1)
    e.release_memory = lambda: None
    free = iter([0.9, 3.5])
    monkeypatch.setattr(engine, "total_ram_gb", lambda: 8.0)
    monkeypatch.setattr(engine, "_free_ram_gb", lambda: next(free))
    monkeypatch.setattr(engine, "_swap_used_gb", lambda: 7.0)
    monkeypatch.setattr(engine.time, "sleep", lambda s: None)
    e._warn_if_short_of_memory("sd15")
    assert stopped == ["klein", "moss"] and dropped
    assert not any(m.get("type") == "memory_low" for m in said)  # room was made: no warning
    stopped.clear()
    monkeypatch.setattr(engine, "total_ram_gb", lambda: 32.0)
    e._warn_if_short_of_memory("sd15")
    assert stopped == []  # big Macs: nothing stopped


def _detail_engine(tmp_path, ram=8.0):
    e = engine.Engine.__new__(engine.Engine)
    e.said = []
    e.emit = e.said.append
    src = tmp_path / "in.png"
    stripes = Image.new("RGB", (512, 512), (90, 90, 90))
    for x in range(0, 512, 16):
        stripes.paste((240, 240, 240), (x, 0, x + 8, 512))
    stripes.save(src)
    e._source_picture = lambda a: ({"path": str(src), "id": 3}, Image.open(src))
    e._mlx_load = lambda spec, loras, **k: e.said.append({"loaded": spec["family"]})
    sent = []

    class _Mlx:
        def request(self, req, on_event=None):
            sent.append(req)
            Image.open(req.get("image") or req.get("init_image")).save(req["out"])

    e.mlx = _Mlx()
    e.wait_if_paused = lambda: None
    e.cancel_event = threading.Event()
    e._ztile_file = lambda: "/hf/tile.safetensors"
    e._fluxup_files = lambda: "/hf/jasper"
    e.spec_cached = lambda spec: True
    saved = {}
    e._save = lambda im, settings, suffix="": (saved.update(settings=settings), tmp_path / "o.png")[1]

    class _Lib:
        def add_image(self, path, settings, **k):
            return {"id": 1, "settings": settings}

    e.library = _Lib()
    e._content_check = lambda rec, im: rec
    return e, sent, saved


def test_add_detail_with_zimage_tile(tmp_path):
    e, sent, saved = _detail_engine(tmp_path)
    import thumbs
    old = thumbs.make, engine.total_ram_gb
    thumbs.make, engine.total_ram_gb = (lambda *a, **k: None), (lambda: 8.0)
    try:
        e.detail_upscale({"path": "x", "scale": 1, "strength": 0.3, "engine": "ztile", "seed": 5})
        rec = saved["settings"]
        assert rec["width"] == 512 and rec["controlnet"].endswith("lite-2601-8steps.safetensors")
        assert sent and all(r["cmd"] == "control_generate" and r["kind"] == "zimage_tile" for r in sent)
        r = sent[0]
        assert r["cn_file"] == "/hf/tile.safetensors" and r["cn_config"]["control_layers_places"] == [0, 10, 20]
        assert r["steps"] == 8 and r["quantize"] == 4 and abs(r["scale"] - 0.85) < 1e-9 and r["low_ram"] is True
        assert abs(r["image_strength"] - 0.575) < 1e-9  # from the picture itself (Medium keeps ~57%), not from noise
        sent.clear()
        try:
            e.detail_upscale({"path": "x", "scale": 2, "engine": "fluxup"})
            assert False
        except engine.UserError as err:  # 8 GB: FLUX.1 Dev can't run here
            assert "32 GB" in str(err)
        engine.total_ram_gb = lambda: 64.0
        e.detail_upscale({"path": "x", "scale": 1, "strength": 0.3, "engine": "fluxup", "seed": 1})
        assert sent[0]["kind"] == "flux_upscale" and saved["settings"]["licence"].startswith("FLUX.1 [dev] Non-Commercial")
    finally:
        thumbs.make, engine.total_ram_gb = old


def test_worker_tile_folder_links_the_model_and_the_tile(tmp_path):
    import os
    import mlx_worker
    base = tmp_path / "zimage"
    for d in ("transformer", "vae", "text_encoder", "tokenizer"):
        (base / d).mkdir(parents=True)
    tile = tmp_path / "tile.safetensors"
    tile.write_bytes(b"x")
    old = os.environ.get("PROTOART_HOME")
    os.environ["PROTOART_HOME"] = str(tmp_path / "home")
    try:
        root = Path(mlx_worker.Worker._tile_root(str(base), str(tile), {"control_layers_places": [0, 10, 20]}))
    finally:
        if old is None:
            os.environ.pop("PROTOART_HOME")
        else:
            os.environ["PROTOART_HOME"] = old
    assert (root / "transformer").resolve() == (base / "transformer").resolve()
    assert (root / "controlnet" / "tile.safetensors").resolve() == tile.resolve()
    assert json.loads((root / "controlnet" / "config.json").read_text())["control_layers_places"] == [0, 10, 20]


def test_zimage_tile_falls_back_to_the_redraw(tmp_path):
    e, sent, saved = _detail_engine(tmp_path)
    ok_request = e.mlx.request

    def request(req, on_event=None):
        if req["cmd"] == "control_generate":
            raise RuntimeError("an older fast engine")
        return ok_request(req, on_event)

    e.mlx.request = request
    import thumbs
    old = thumbs.make, engine.total_ram_gb
    thumbs.make, engine.total_ram_gb = (lambda *a, **k: None), (lambda: 8.0)
    try:
        e.detail_upscale({"path": "x", "scale": 1, "strength": 0.3, "engine": "ztile", "seed": 5})
    finally:
        thumbs.make, engine.total_ram_gb = old
    assert sent and all(r["cmd"] == "generate" for r in sent)  # the Z-Image redraw did it
    assert saved["settings"]["fell_back_from"] == "Z-Image Tile" and "controlnet" not in saved["settings"]


def test_fix_hands_with_picked_boxes(tmp_path):
    """🖐 Picked or drawn hand boxes (0..1) are used as they are: the hand finder isn't run."""
    e = engine.Engine.__new__(engine.Engine)
    e.emit = lambda m: None
    asked = []
    e.hand_boxes = lambda im: asked.append(1) or [(0, 0, 10, 10)]
    src = tmp_path / "p.png"
    Image.new("RGB", (400, 200), (90, 90, 90)).save(src)
    e._source_picture = lambda a: ({"path": str(src), "id": 1}, Image.open(src))
    r = e.find_hands({"path": str(src)})
    assert r["boxes"] == [[0.0, 0.0, 0.025, 0.05]] and asked == [1]

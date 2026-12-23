"""🎬 MiniMax-H3 video: the packing geometry and the streamed video decoder's tiling / chunking, without MLX."""
import importlib
import sys
import types
from pathlib import Path

import numpy as np

import h3_video as hv


def test_frames_snap_to_the_decoders_grid():
    assert hv.frames_for(5) == (124, 37)  # 17*7+5 frames, 5*7+2 latent frames
    assert hv.frames_for(2) == (56, 17)
    assert hv.frames_for(15)[0] % 17 == 5
    assert hv.audio_latents(124) == 207  # 40 a second


def test_positions_layout():
    ntext, lat, rows, cols, audio = 10, 7, 3, 4, 12
    p = hv.positions(ntext, lat, rows, cols, audio)
    assert p.shape == (ntext + 2 * audio + lat * rows * cols, 3)
    assert list(p[:ntext, 0]) == list(range(ntext))
    a = p[ntext:ntext + 2 * audio]
    assert list(a[:audio, 0]) == list(a[audio:, 0])  # both stereo channels on the same clock
    assert (a[:, 1] == 0).all() and a[0, 2] < a[-1, 2]  # no height, pinned to the two width extremes
    v = p[ntext + 2 * audio:].reshape(lat, rows * cols, 3)
    steps = np.diff(v[:, 0, 0])
    assert np.allclose(steps[:5], [5 / 3, 20 / 3, 20 / 3, 20 / 3, 20 / 3])  # latent frames span 1,4,4,4,4 frames
    assert np.allclose(v[0, :, 1:], v[-1, :, 1:])  # same spatial grid on every frame


def test_patchify_round_trip_and_order():
    z = np.random.default_rng(0).random((24, 3, 6, 8), dtype=np.float32)
    r = hv.patchify(z)
    assert r.shape == (3 * 3 * 4, 96)
    assert np.array_equal(hv.unpatchify(r, 3, 6, 8), z)
    assert np.array_equal(r[0, :4], z[0, 0, :2, :2].ravel())  # one row = channel-major 2x2 patch


def test_schedules_end_at_zero_and_shift():
    v, a = hv.sigmas(8, 12.0), hv.sigmas(8, 3.0)
    assert len(v) == 9 and v[0] == 1 and v[-1] == 0
    assert (np.diff(v) < 0).all() and (v[1:-1] > a[1:-1]).all()  # the video schedule stays noisier longer


def _decoder():
    """video_vae with a numpy stand-in for mlx.core and a fake ViT that paints each voxel's latent values."""
    fake = types.ModuleType("mlx.core")
    fake.float32 = np.float32
    saved = {k: sys.modules.get(k) for k in ("mlx", "mlx.core")}
    pkg = types.ModuleType("mlx")
    pkg.core = fake
    sys.modules.update({"mlx": pkg, "mlx.core": fake})
    sys.modules.pop("h3_video_mlx.video_vae", None)
    try:
        sys.path.insert(0, str(hv.Path(hv.__file__).resolve().parent / "vendor"))
        vv = importlib.import_module("h3_video_mlx.video_vae")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    vv.PIXEL_MEAN, vv.PIXEL_STD = (0, 0, 0), (1, 1, 1)

    class A(np.ndarray):
        def astype(self, t):
            return np.asarray(self, np.float32)

    class W:
        header = {"latents_mean": 1}

        def __getitem__(self, k):
            return {"latents_mean": np.zeros(24), "latents_std": np.ones(24), "post_quant_conv.bias": np.zeros(24),
                    "post_quant_conv.weight": np.eye(24).reshape(24, 24, 1, 1, 1)}[k].view(A)

    d = vv.StreamedDecoder(W())
    seen = []

    def vit(seqs):
        seen.extend(z.shape for z in seqs)
        return [np.repeat(np.repeat(np.repeat(z[..., :3], 4, 0), 16, 1), 16, 2) for z in seqs]

    d._vit = vit
    return d, seen


def test_decoder_frames_and_tiles_line_up():
    for seconds, size in ((2, 480), (5, 640), (5, 256)):
        nframes, lat = hv.frames_for(seconds)
        h = size // 16
        z = np.zeros((24, lat, h, h), np.float32)
        z[1] = (np.arange(h) / h)[None, :, None]
        z[2] = (np.arange(h) / h)[None, None, :]
        d, seen = _decoder()
        out = d.decode(z)
        assert out.shape == (nframes, size, size, 3)
        want = np.arange(size) // 16 / h
        assert np.allclose(out[nframes // 2, :, 7, 1], want, atol=1e-6)  # rows land where they belong
        assert np.allclose(out[nframes // 2, 7, :, 2], want, atol=1e-6)  # and columns
        assert all(s[1] <= 16 and s[2] <= 16 for s in seen)  # 256-pixel tiles


def _vjs(expr):
    import json
    import subprocess
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    js = "globalThis.window = undefined;\n" + (root / "app" / "renderer" / "video.js").read_text() + \
         f"\nconst L = globalThis.VideoLogic;\nconsole.log(JSON.stringify({expr}));"
    r = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr[-800:]
    return json.loads(r.stdout)


def test_video_tab_matches_the_backend_geometry():
    for w, h, s in ((480, 480, 2), (640, 640, 5), (768, 1344, 10)):
        nframes, lat = hv.frames_for(s)
        assert _vjs(f"L.frames({s})") == {"frames": nframes, "latent": lat}
        assert _vjs(f"L.rows({w}, {h}, {s}, 80)") == 80 + 2 * hv.audio_latents(nframes) + lat * (w // 32) * (h // 32)


def test_video_tab_sizes_and_estimates():
    import h3_video_engine as hve
    assert [[z["w"], z["h"]] for z in _vjs("L.SIZES")] == [list(z) for z in hve.SIZES]
    assert [l["s"] for l in _vjs("L.LENGTHS")] == hve.LENGTHS
    # an 8 GB Mac: up to 768 x 768 for 5 s; not 1344 x 768
    assert _vjs("[L.fits(768, 768, 5, 8), L.fits(1344, 768, 5, 8), L.fits(1344, 768, 5, 64)]") == [True, False, True]
    # measured on an 8 GB M1 with the 4-bit copy on the Mac's drive: the puppy (2 s at 480) 27 min, H3-Tiny's 21;
    # the bear (5 s at 480x320, its picture, enlarged 2x) about 52 min after reading the prompt
    assert 22 <= _vjs("L.minutes(480, 480, 2, 0, 8)") <= 38
    assert 17 <= _vjs("L.minutes(480, 480, 2, 0, 8, {fast: true})") <= 30
    assert 45 <= _vjs("L.minutes(480, 320, 5, 0, 8, {enlarge: true, picture: true})") <= 62
    assert _vjs("L.FAST_STEPS") == 6


def test_video_engine_files_and_licence(tmp_path):
    import h3_video_engine as hve
    import paths
    old_home, old_hub = paths.HOME, paths.hub_cache
    paths.HOME, paths.hub_cache = tmp_path, (lambda: tmp_path / "hub")
    try:
        st = hve.status()
        assert not st["accepted"] and not st["ready"] and st["download_gb"] == round(sum(b for _, b in hve.FILES) / 1e9, 1)
        try:
            hve.download(lambda ev: None)
            raise AssertionError("downloaded without the licence")
        except hve.VideoError:
            pass
        assert hve.accept_licence(True) and hve.status()["accepted"]
        for p, b in hve.FILES:  # sparse files of the right sizes count as downloaded
            f = hve.downloads() / p
            f.parent.mkdir(parents=True, exist_ok=True)
            with open(f, "wb") as fh:
                fh.truncate(b)
        assert hve.ready() and hve.status()["download_gb"] == 0
        assert set(hve.files()) == {"dit", "vae", "audio_vae", "lora", "dit_bf16"}  # (🧱🧱 the BF16 one: only when asked)
    finally:
        paths.HOME, paths.hub_cache = old_home, old_hub


def test_video_speedup_copy_goes_where_there_is_room(tmp_path):
    import h3_engine
    import h3_video_engine as hve
    import paths
    old = paths.HOME, paths.hub_cache, h3_engine.free_gb, h3_engine._run, hve.FILES
    paths.HOME, paths.hub_cache = tmp_path / "home", (lambda: tmp_path / "hub")
    hve.FILES = [(p, 10) for p, _ in hve.FILES]  # tiny stand-ins
    try:
        h3_engine.free_gb = lambda p: 15  # this Mac's drive would be left with under 8 GB: beside the downloads
        assert hve.four_dir() == hve.downloads() / "4bit"
        h3_engine.free_gb = lambda p: 40
        assert hve.four_dir() == paths.HOME / "h3-video-4bit"
        for p, b in hve.FILES:
            f = hve.downloads() / p
            f.parent.mkdir(parents=True, exist_ok=True)
            with open(f, "wb") as fh:
                fh.truncate(b)
        made = []

        def fake_run(python, args, on_line, cancel_event=None, worker=None):
            assert args[0] == "convert" and worker is None  # h3_worker.py's convert, as for MiniMax-H3-Image
            made.append(args)
            on_line({"type": "progress", "done": 1, "total": 2})
            Path(args[2]).write_bytes(b"4bit")

        h3_engine._run = fake_run
        seen = []
        assert not hve.four_ready()
        hve.make_four("py", seen.append)
        assert hve.four_ready() and len(made) == 1 and seen[0]["type"] == "convert"
        hve.make_four("py", seen.append)  # once only
        assert len(made) == 1
        assert hve.four_dir() == paths.HOME / "h3-video-4bit"  # an existing copy wins, whatever the free space
        h3_engine.free_gb = lambda p: 1
        assert hve.four_dir() == paths.HOME / "h3-video-4bit"
    finally:
        paths.HOME, paths.hub_cache, h3_engine.free_gb, h3_engine._run, hve.FILES = old


def test_video_choices_reach_the_worker(tmp_path):
    """🎯 Best / ⚡ Fast, ⭐ Star of the video / 🖼 Start from this picture and 🔍 Enlarge 2x make the right request."""
    import json
    import h3_engine
    import h3_tiny
    import h3_video_engine as hve
    import paths
    old = paths.HOME, paths.hub_cache, h3_engine._run, h3_engine.ready, h3_engine.files, hve._enlarge, hve.FILES, \
        h3_tiny.ready, h3_tiny.best
    paths.HOME, paths.hub_cache = tmp_path / "home", (lambda: tmp_path / "hub")
    (paths.HOME / "tmp").mkdir(parents=True)
    hve.FILES = [(p, 10) for p, _ in hve.FILES]
    for p, b in hve.FILES:
        f = hve.downloads() / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * b)
    pic = tmp_path / "bear.png"
    pic.write_bytes(b"png")
    h3_engine.ready = lambda: True
    h3_engine.files = lambda: {"text": "t", "tokenizer": "k"}
    h3_tiny.ready, h3_tiny.best = (lambda: True), (lambda: Path("/tiny-4bit.safetensors"))
    seen, enlarged = [], []

    def fake_run(python, args, on_line, cancel_event=None, worker=None):
        seen.append((args[1], json.loads((Path(args[2]) / "request.json").read_text())))
        return {"seconds": 1}

    h3_engine._run = fake_run
    hve._enlarge = lambda py, work, ev, c=None: enlarged.append(work)
    try:
        hve.clip("py", "a bear drinks", 480, 320, 5, 7, refs=[str(pic)], enlarge=True)
        stages = [s for s, _ in seen]
        req = seen[0][1]
        assert stages == ["text", "refs", "dit", "vae"] and len(enlarged) == 1
        assert req["refs"] == [str(pic)] and req["first"] is None and req["steps"] == hve.STEPS
        assert req["prompt"].startswith("The subject of <Picture 1>") and req["paths"]["lora"]  # Best: the LoRA
        seen.clear()
        res = hve.clip("py", "the bear gets up", 480, 320, 5, 7, first=str(pic), fast=True)
        req = seen[0][1]
        assert [s for s, _ in seen] == ["text", "refs", "dit", "vae"] and "enlarge" not in res["timings"]
        assert req["first"] == str(pic) and req["refs"] == [] and req["prompt"] == "the bear gets up"
        assert req["paths"]["dit"] == "/tiny-4bit.safetensors" and req["paths"]["lora"] == "" and req["steps"] == h3_tiny.STEPS
        seen.clear()
        end = tmp_path / "pond.png"
        end.write_bytes(b"png")
        hve.clip("py", "the bear gets up and walks to the pond", 480, 320, 5, 7, first=str(pic), last=str(end))
        req = seen[0][1]                                   # 🖼 + 🏁: the motion from one picture to the other
        assert req["first"] == str(pic) and req["last"] == str(end) and [s for s, _ in seen][:2] == ["text", "refs"]
        seen.clear()
        hve.clip("py", "the bear lands on the pond", 480, 320, 5, 7, last=str(end))
        assert seen[0][1]["last"] == str(end) and seen[0][1]["first"] is None
        seen.clear()
        hve.clip("py", "a puppy runs", 480, 480, 2, 7)
        assert [s for s, _ in seen] == ["text", "dit", "vae"]  # no picture: no picture stage
        assert hve.star_prompt("<Picture 1> runs", ["x"]) == "<Picture 1> runs"
        seen.clear()
        hve.clip("py", "the bear from Picture 1 gets up", 480, 320, 2, 7, refs=[str(pic)], first=str(pic))  # ⭐ + 🖼 together
        req = seen[0][1]
        assert req["refs"] == [str(pic)] and req["first"] == str(pic) and "refs" in [st for st, _ in seen]
        for bad in ({"first": str(tmp_path / "gone.png")}, {"last": str(tmp_path / "gone.png")},
                    {"refs": [str(pic)], "first": str(tmp_path / "gone.png")}):
            try:
                hve.clip("py", "x", 480, 480, 2, 7, **bad)
                raise AssertionError(bad)
            except hve.VideoError:
                pass
    finally:
        paths.HOME, paths.hub_cache, h3_engine._run, h3_engine.ready, h3_engine.files, hve._enlarge, hve.FILES, \
            h3_tiny.ready, h3_tiny.best = old


def test_start_picture_picks_its_own_size():
    """🖼 Start from this picture: the Size is set to the picture's shape; a small size stays small."""
    m = lambda w, h, cw, ch: _vjs(f"(() => {{ const z = L.matchSize({w}, {h}, {{w: {cw}, h: {ch}}}); return z.w + 'x' + z.h; }})()")
    assert m(6000, 4000, 480, 480) == "480x320"        # a landscape photo (3:2), small
    assert m(6000, 4000, 768, 768) == "672x448"        # …bigger when a bigger size was picked
    assert m(3000, 4500, 480, 480) == "320x480"        # upright
    assert m(4032, 3024, 480, 480) == "480x320"        # 4:3: the nearest shape there is
    assert m(1920, 1080, 480, 480) == "864x480"        # 16:9: its smallest size
    assert m(1080, 1920, 768, 768) == "576x1024"
    assert m(1000, 1000, 672, 448) == "480x480"        # square
    assert _vjs("L.matchSize(0, 0, null)") is None
    assert _vjs("(() => { const z = L.matchSize(6000, 4000, {w: 768, h: 768}, (w, h) => w * h < 200000); return z.w + 'x' + z.h; })()") == "480x320"


def test_references_and_start_picture_together():
    """⭐ a reference (its own size) + 🖼 a start frame and 🏁 an end frame: the reference takes slot 0 after the text,
    the clip (audio and video) starts one slot later, and the keyframes sit at the clip's first / last frame."""
    import numpy as np
    import h3_video as hv
    ntext, lat, rows, cols, audio = 10, 7, 4, 6, 20
    p = hv.positions(ntext, lat, rows, cols, audio, [(5, 5), (rows, cols), (rows, cols)], [None, "first", "last"])
    ref = p[ntext:ntext + 25]
    first = p[ntext + 25:ntext + 25 + rows * cols]
    last = p[ntext + 25 + rows * cols:ntext + 25 + 2 * rows * cols]
    sound = p[ntext + 25 + 2 * rows * cols:ntext + 25 + 2 * rows * cols + 2 * audio]
    video = p[-lat * rows * cols:].reshape(lat, rows * cols, 3)
    assert np.all(ref[:, 0] == ntext)
    assert np.all(sound[:audio, 0] == ntext + 1 + np.arange(audio))
    assert np.all(first[:, 0] == video[0, :, 0]) and np.all(first[:, 1:] == video[0, :, 1:])
    keys_only = hv.positions(ntext, lat, rows, cols, audio, [(rows, cols)] * 2, ["first", "last"])
    alone_last = keys_only[ntext + rows * cols:ntext + 2 * rows * cols]
    assert np.allclose(last[:, 0], alone_last[:, 0] + 1)  # (the same place in the clip, one slot later)
    # one kind alone is as before
    only_keys = hv.positions(ntext, lat, rows, cols, audio, [(rows, cols)], ["first"])
    assert np.all(only_keys[ntext:ntext + rows * cols, 0] == ntext)


def test_continue_holds_the_end_of_the_clip_so_far():
    """➕ the hold's rhythm, the wav round trip, and the joined .mp4 (old frames first, then the new part)."""
    import os
    import tempfile
    import numpy as np
    import h3_video as hv
    rf = hv.ROPE_FRAMES
    n, lat = hv.frames_for(5)
    # the previous clip's last 7 latent frames and the new clip's first 7 have the same 1/4-frame rhythm: 22 frames
    tail = [rf[i % 5] for i in range(lat - hv.HOLD_LATENTS, lat)]
    head = [rf[i % 5] for i in range(hv.HOLD_LATENTS)]
    assert tail == head and sum(head) == hv.HOLD_FRAMES == 22
    assert hv.HOLD_AUDIO == round(22 / 24 * hv.AUDIO_PER_S)
    with tempfile.TemporaryDirectory() as d:
        st = np.stack([np.sin(np.linspace(0, 50, 3200)), np.cos(np.linspace(0, 50, 3200))]) * 0.5
        hv.write_wav(os.path.join(d, "a.wav"), st)
        back = hv.read_wav(os.path.join(d, "a.wav"))
        assert back.shape == st.shape and np.abs(back - st).max() < 1e-3
        try:
            import cv2  # noqa: F401
        except ImportError:
            return  # (the joined .mp4 needs OpenCV: the fast engine's Python has it)
        first = np.zeros((10, 32, 48, 3), np.float32)
        hv.write_video(os.path.join(d, "a.mp4"), first)
        n = hv.write_joined(os.path.join(d, "b.mp4"), os.path.join(d, "a.mp4"), np.ones((5, 32, 48, 3), np.float32))
        assert n == 15


def test_continue_request_and_checks():
    import h3_video_engine as hve
    assert abs(hve.HOLD_SECONDS - 22 / 24) < 1e-9
    assert "Start from this picture" in hve.CONT_FIRST

"""⚡ H3-Tiny for 🎬 Video: 42 blocks and the few-step modulation (numpy parts, no MLX), and the download helper."""
import json

import numpy as np

import h3_video as hv


def _fake(seed=0, hidden=4, tdim=6, freq=8, rank=3, modalities=3, parts=6):
    """A tiny checkpoint: time embedders and one low-rank block."""
    rng = np.random.default_rng(seed)
    t = {}
    for p in ("time_embedder", "r_time_embedder"):
        t[p + ".proj_in.weight"] = rng.normal(size=(5, freq))
        t[p + ".proj_in.bias"] = rng.normal(size=5)
        t[p + ".proj_out.weight"] = rng.normal(size=(tdim, 5))
        t[p + ".proj_out.bias"] = rng.normal(size=tdim)
    t["blocks.0.adaln_proj.linear_1.weight"] = rng.normal(size=(rank, tdim))
    t["blocks.0.adaln_proj.linear_1.bias"] = np.zeros(rank)
    t["blocks.0.adaln_proj.linear_2.weight"] = rng.normal(size=(modalities * parts * hidden, rank))
    t["blocks.0.adaln_proj.linear_2.bias"] = rng.normal(size=modalities * parts * hidden)
    return t


def test_block_count_comes_from_the_file():
    keys = [f"blocks.{i}.attn.qkv_proj.weight" for i in range(42)] + ["blocks.3.mlp.fc1.weight", "final_layer.x"]
    assert hv.block_names(keys) == [f"blocks.{i}" for i in range(42)]
    assert len(hv.block_names([f"blocks.{i}.norm1.weight" for i in range(50)])) == 50
    try:
        hv.block_names(["blocks.0.a", "blocks.2.a"])
        raise AssertionError("a gap in the numbering went through")
    except ValueError:
        pass


def test_fewstep_endpoints_are_the_next_grid_point():
    sv, sa = hv.sigmas(6, hv.SHIFT_VIDEO), hv.sigmas(6, hv.SHIFT_AUDIO)
    tv, rv, ta, ra = hv.fewstep_times(sv, sa)
    assert len(tv) == 6 and tv[0] == 0 and abs(rv[-1] - 1) < 1e-7
    assert np.allclose(rv[:-1], tv[1:]) and np.allclose(ra[:-1], ta[1:])
    assert (rv > tv).all() and (ra > ta).all()  # r is dataward of t (r >= t)
    assert (tv[1:] < ta[1:]).all()  # audio runs ahead of video (shift 3 against 12)
    assert hv.is_fewstep(["r_time_embedder.proj_in.weight"]) and not hv.is_fewstep(["adaln_t_table"])


def test_time_embedding_matches_the_curve_the_converter_tabulates():
    """H3-Tiny's converter writes adaln_t_table from silu(time_embedder(t)) on linspace(0, 1); with no interval
    (r = t and a zero interval embedder) the few-step modulation must equal what the table form gives."""
    t = _fake()
    for k in ("proj_out.weight", "proj_out.bias"):
        t["r_time_embedder." + k] = np.zeros_like(t["r_time_embedder." + k])
    t["r_time_embedder.proj_in.bias"] = np.zeros(5)
    get = t.__getitem__
    # the converter's time_curve (scripts/convert_comfyui.py), re-typed: sinusoid [cos | sin], SiLU between
    grid = np.linspace(0, 1, 1025)
    half = t["time_embedder.proj_in.weight"].shape[1] // 2
    freqs = np.exp(-np.log(10000.0) * np.arange(half) / half)
    emb = np.concatenate([np.cos(grid[:, None] * freqs), np.sin(grid[:, None] * freqs)], -1)
    h = emb @ t["time_embedder.proj_in.weight"].T + t["time_embedder.proj_in.bias"]
    s = h / (1 + np.exp(-h)) @ t["time_embedder.proj_out.weight"].T + t["time_embedder.proj_out.bias"]
    s = s / (1 + np.exp(-s))
    mean = s.mean(0)
    _, _, vt = np.linalg.svd(s - mean, full_matrices=False)
    basis = vt[:6]
    table = (s - mean) @ basis.T
    w = t["blocks.0.adaln_proj.linear_2.weight"] @ t["blocks.0.adaln_proj.linear_1.weight"]
    b = t["blocks.0.adaln_proj.linear_2.bias"]
    wc, bc = w @ basis.T, w @ mean + b
    times = np.array([0.0, 0.31, 0.77, 0.999])
    pos = times * (len(table) - 1)  # h3_image_mlx curve_coordinates: linear interpolation on the grid
    i = np.minimum(pos.astype(int), len(table) - 2)
    coords = table[i] + (table[i + 1] - table[i]) * (pos - i)[:, None]
    want = (coords @ wc.T + bc).reshape(len(times), 3, 6, -1)
    got = hv.adaln_mods(get, t.keys(), "blocks.0", hv.fewstep_acts(get, times, times), 3, 6)
    assert np.allclose(got, want, atol=1e-4), np.abs(got - want).max()


def test_interval_embedding_changes_the_modulation():
    t = _fake(1)
    get = t.__getitem__
    a = hv.fewstep_acts(get, [0.2], [0.2])
    b = hv.fewstep_acts(get, [0.2], [0.6])
    assert not np.allclose(a, b)
    # emb(t) + emb_r(r - t), then SiLU
    e = hv.time_embedding(get, "time_embedder", [0.2]) + hv.time_embedding(get, "r_time_embedder", [0.4])
    assert np.allclose(b, e / (1 + np.exp(-e)))


def test_dense_and_low_rank_projections_agree():
    t = _fake(2)
    acts = np.random.default_rng(3).normal(size=(5, 6))
    lr = hv.adaln_mods(t.__getitem__, t.keys(), "blocks.0", acts, 3, 6)
    w = t["blocks.0.adaln_proj.linear_2.weight"] @ t["blocks.0.adaln_proj.linear_1.weight"]
    d = {"blocks.0.adaln_proj.linear.weight": w, "blocks.0.adaln_proj.linear.bias": t["blocks.0.adaln_proj.linear_2.bias"]}
    dense = hv.adaln_mods(d.__getitem__, d.keys(), "blocks.0", acts, 3, 6)
    assert lr.shape == (5, 3, 6, 4) and np.allclose(lr, dense)
    # modality-major then parts, as ComfyUI's LowRankAdalnProj views it
    flat = acts @ w.T + t["blocks.0.adaln_proj.linear_2.bias"]
    assert np.allclose(lr[2, 1, 4], flat[2, (1 * 6 + 4) * 4:(1 * 6 + 5) * 4])


def _home(tmp_path):
    import paths
    old = paths.HOME, paths.hub_cache
    paths.HOME, paths.hub_cache = tmp_path / "home", (lambda: tmp_path / "hub")
    (tmp_path / "home").mkdir()
    return old


def test_pick_finds_the_fewstep_int8_file():
    import h3_tiny
    listing = [
        {"type": "directory", "path": "split_files"},
        {"type": "file", "path": "minimax_h3_tiny_17b_ref2va_int8_convrot.safetensors", "size": 1, "lfs": {"size": 17}},
        {"type": "file", "path": "minimax_h3_tiny_17b_fewstep_ref2va_bf16.safetensors", "lfs": {"size": 34}},
        {"type": "file", "path": "split_files/minimax_h3_tiny_17b_fewstep_ref2va_int8_convrot.safetensors",
         "size": 134, "lfs": {"size": 17_400_000_000}},
        {"type": "file", "path": "README.md", "size": 10},
    ]
    got = h3_tiny.pick(listing)
    assert got == {"path": "split_files/minimax_h3_tiny_17b_fewstep_ref2va_int8_convrot.safetensors",
                   "size": 17_400_000_000}
    later = listing + [{"type": "file", "path": "minimax_h3_tiny_14b_fewstep_ref2va_int8_convrot.safetensors",
                        "lfs": {"size": 15}}]
    assert "14b" in h3_tiny.pick(later)["path"]  # the smaller one wins once it's out
    try:
        h3_tiny.pick(listing[:3])
        raise AssertionError("picked a file that isn't the few-step INT8")
    except h3_tiny.TinyError:
        pass


def test_download_is_pinned_resumable_and_licence_gated(tmp_path):
    import h3_engine
    import h3_tiny
    import h3_video_engine as hve
    import paths
    old = _home(tmp_path)
    old_fetch, old_list, old_free = h3_engine._fetch, h3_tiny.listing, h3_engine.free_gb
    calls = []
    try:
        h3_tiny.listing = lambda: ("abc123", [{"type": "file", "path": "x_17b_fewstep_ref2va_int8.safetensors",
                                               "lfs": {"size": 10}}])
        h3_engine.free_gb = lambda p: 100

        def fetch(url, dest, size, tick, cancel):
            calls.append(url)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"0" * size)
            tick(size)

        h3_engine._fetch = fetch
        try:
            h3_tiny.download()
            raise AssertionError("downloaded without the licence")
        except h3_tiny.TinyError:
            pass
        hve.accept_licence(True)
        seen = []
        p = h3_tiny.download(seen.append)
        assert calls == ["https://huggingface.co/H3-Tiny/MiniMax-H3-Tiny-ComfyUI/resolve/abc123/"
                         "x_17b_fewstep_ref2va_int8.safetensors"]
        assert p == paths.hub_cache() / "h3-tiny" / "x_17b_fewstep_ref2va_int8.safetensors" and h3_tiny.ready()
        assert json.loads((p.parent / "file.json").read_text())["revision"] == "abc123"
        h3_tiny.listing = lambda: 1 / 0  # offline from now on: file.json is enough
        assert h3_tiny.download() == p and len(calls) == 1
        assert h3_tiny.best() == p  # no 4-bit copy yet
    finally:
        h3_engine._fetch, h3_tiny.listing, h3_engine.free_gb = old_fetch, old_list, old_free
        paths.HOME, paths.hub_cache = old


def test_four_bit_copy_goes_where_there_is_room(tmp_path):
    import h3_engine
    import h3_tiny
    import paths
    old = _home(tmp_path)
    old_free, old_run = h3_engine.free_gb, h3_engine._run
    try:
        d = paths.hub_cache() / "h3-tiny"
        d.mkdir(parents=True)
        (d / "file.json").write_text(json.dumps({"path": "a_fewstep_int8.safetensors", "size": 17_000_000_000,
                                                 "revision": "r"}))
        h3_engine.free_gb = lambda p: 17  # this 8 GB Mac's drive: 10 GB + 2 + 8 don't fit
        assert h3_tiny.four_path() == d / "dit-4bit.safetensors"
        h3_engine.free_gb = lambda p: 40
        assert h3_tiny.four_path() == paths.HOME / "h3-tiny-4bit" / "dit-4bit.safetensors"
        with open(d / "a_fewstep_int8.safetensors", "wb") as f:
            f.truncate(17_000_000_000)
        made = []

        def run(python, args, on_line, cancel_event=None, worker=None):
            assert args[0] == "convert" and worker is None
            made.append(args)
            on_line({"type": "progress", "done": 1, "total": 2})
            args[2].write_bytes(b"4")

        h3_engine._run = run
        seen = []
        out = h3_tiny.make_four("py", seen.append)
        assert out == paths.HOME / "h3-tiny-4bit" / "dit-4bit.safetensors" and h3_tiny.best() == out
        assert seen == [{"type": "convert", "done": 1, "total": 2}]
        h3_tiny.make_four("py")
        assert len(made) == 1  # once only
        h3_engine.free_gb = lambda p: 1
        assert h3_tiny.four_path() == out  # an existing copy wins
    finally:
        h3_engine.free_gb, h3_engine._run = old_free, old_run
        paths.HOME, paths.hub_cache = old


def _diffusers_ref2va_positions(ntext, ref_grids, lat, rows, cols, audio):
    """diffusers' build_ref2va_packed_sequence for image references, re-typed in numpy (positions only)."""
    def spatial(dim, sqrt_area):
        ratio = dim / sqrt_area
        left = (1.0 - ratio) / 2.0
        return np.linspace(left, left + ratio, dim, endpoint=False) * 32

    def frame(h, w):
        s = np.sqrt(h * w)
        hh, ww = np.meshgrid(spatial(h, s), spatial(w, s), indexing="ij")
        return np.stack([hh.ravel(), ww.ravel()], -1), spatial(w, s)

    nref = sum(h * w for h, w in ref_grids)
    pos = np.zeros((ntext + nref + 2 * audio + lat * rows * cols, 3))
    pos[:ntext, 0] = np.arange(ntext)
    cursor, clock = ntext, float(ntext)
    for h, w in ref_grids:
        g, _ = frame(h, w)
        pos[cursor:cursor + h * w, 0] = clock
        pos[cursor:cursor + h * w, 1:] = g
        cursor += h * w
        clock += 1.0
    g, wg = frame(rows, cols)
    a = slice(cursor, cursor + 2 * audio)
    pos[a, 0] = np.tile(clock + np.arange(audio), 2)
    pos[a, 2] = np.r_[np.full(audio, wg[0]), np.full(audio, wg[-1])]
    spans = [5 / 3 * (1, 4, 4, 4, 4)[i % 5] for i in range(lat)]
    t = clock + np.r_[0, np.cumsum(spans[:-1])]
    v = pos[cursor + 2 * audio:]
    v[:, 0] = np.repeat(t, rows * cols)
    v[:, 1:] = np.tile(g, (lat, 1))
    return pos


def test_reference_layout_matches_diffusers():
    for refs in ([], [(32, 32)], [(32, 24), (20, 40)]):
        got = hv.positions(30, 7, 15, 15, 80, refs)
        want = _diffusers_ref2va_positions(30, refs, 7, 15, 15, 80)
        assert got.shape == want.shape and np.allclose(got, want, atol=1e-4), refs
    # with no references the layout is what text-to-video always used
    assert np.array_equal(hv.positions(30, 7, 15, 15, 80, ()), hv.positions(30, 7, 15, 15, 80))


def test_segments_follow_tags_then_references():
    tags = [1, 1, 0, 0, 0, 1, 1]  # "<Picture 1>: " | vision block | prompt
    segs = hv.segments(tags, [12], 5, 40)
    assert segs == [(0, 2, 1), (2, 5, 0), (5, 7, 1), (7, 19, 3), (19, 29, 2), (29, 69, 0)]
    assert hv.segments([1, 1, 1], [], 2, 6) == [(0, 3, 1), (3, 7, 2), (7, 13, 0)]


def test_reference_labels_follow_ref2va():
    assert hv.ref_label("Picture 1: ") == "<Picture 1>: "
    assert hv.ref_label("Picture 12: ") == "<Picture 12>: "
    assert hv.ref_label("a cat on a sofa") == "a cat on a sofa"


def _diffusers_fl2va_positions(ntext, anchors, lat, rows, cols, audio):
    """diffusers' build_packed_sequence (t2va / fl2va), re-typed in numpy (positions only)."""
    s = np.sqrt(rows * cols)

    def spatial(dim):
        ratio = dim / s
        left = (1.0 - ratio) / 2.0
        return np.linspace(left, left + ratio, dim, endpoint=False) * 32

    hh, ww = np.meshgrid(spatial(rows), spatial(cols), indexing="ij")
    g, wg = np.stack([hh.ravel(), ww.ravel()], -1), spatial(cols)
    per = rows * cols
    pos = np.zeros((ntext + len(anchors) * per + 2 * audio + lat * per, 3))
    pos[:ntext, 0] = np.arange(ntext)
    spans = np.ones(lat) * 5 / 3
    for o in range(5):
        spans[o::5] *= (1, 4, 4, 4, 4)[o]
    for i, a in enumerate(anchors):
        r = slice(ntext + i * per, ntext + (i + 1) * per)
        pos[r, 0] = ntext if a == "first" else ntext + spans.sum() - 5 / 3
        pos[r, 1:] = g
    a0 = ntext + len(anchors) * per
    pos[a0:a0 + 2 * audio, 0] = np.tile(ntext + np.arange(audio), 2)
    pos[a0:a0 + 2 * audio, 2] = np.r_[np.full(audio, wg[0]), np.full(audio, wg[-1])]
    t = ntext + np.r_[0, np.cumsum([5 / 3 * (1, 4, 4, 4, 4)[i % 5] for i in range(lat - 1)])]
    v = pos[a0 + 2 * audio:]
    v[:, 0] = np.repeat(t, per)
    v[:, 1:] = np.tile(g, (lat, 1))
    return pos


def test_keyframe_layout_matches_diffusers():
    for anchors in (["first"], ["last"], ["first", "last"]):
        got = hv.positions(40, 17, 15, 15, 80, [(15, 15)] * len(anchors), anchors)
        want = _diffusers_fl2va_positions(40, anchors, 17, 15, 15, 80)
        assert np.allclose(got, want, atol=1e-3), anchors
    try:
        hv.positions(40, 7, 15, 15, 80, [(16, 16)], ["first"])
        raise AssertionError("a keyframe of another size went through")
    except ValueError:
        pass


def test_keyframe_is_stretched_onto_the_canvas(tmp_path):
    from PIL import Image
    src = tmp_path / "wide.png"
    Image.new("RGB", (300, 120), (200, 10, 10)).save(src)
    out = hv.fit_keyframe(src, 480, 480, tmp_path / "k.png")
    with Image.open(out) as im:
        assert im.size == (480, 480) and im.getpixel((240, 240)) == (200, 10, 10)

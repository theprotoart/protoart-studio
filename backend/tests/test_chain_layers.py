"""🔗🧅🧩 Chain's layer steps: 🧅 Peel layer lifts a part off (the layer, or the rest filled in behind it) and 🧩 Stack
layers puts layers back over a bottom picture. A layer that went through a step which made it solid gets its peeled
outline back; each layer can be moved, sized and faded; a layered .psd can be saved too."""
import json
import shutil
import subprocess
import threading
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _js(expr):
    js = "globalThis.window = undefined;\n" + (ROOT / "app" / "renderer" / "flow.js").read_text() + \
         f"\nconst L = globalThis.FlowLogic;\nconsole.log(JSON.stringify({expr}));"
    r = subprocess.run(["node"], input=js, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr[-800:]
    return json.loads(r.stdout)


def test_ports_problems_and_outline_lookup():
    if not shutil.which("node"):
        return
    got = _js("""(() => {
      const peel = { id: 2, type: "peel", describe: "", peelOut: "layer" }, sel = { id: 1, type: "select", words: "the car" };
      const edit = { id: 3, type: "edit" }, stack = { id: 4, type: "stack", layerCount: 3 }, pic = { id: 0, type: "pic", path: "/a.png" };
      const nodes = [pic, sel, peel, edit, stack];
      const links = [{ from: 0, to: 1 }, { from: 1, to: 2 }, { from: 2, to: 3 }, { from: 0, to: 4 }, { from: 3, to: 4, port: "l1" }];
      return { ports: L.ports(stack).map((p) => p.key + (p.optional ? "?" : "")),
               peelOk: L.need(peel, links, null, { nodes }), peelBare: L.need({ id: 9, type: "peel" }, [{ from: 0, to: 9 }], null, { nodes }),
               stackNeeds: L.need(stack, links.slice(0, 4), null, { nodes }),
               outline: (L.peelOf(nodes, links, 3) || {}).id, restNone: L.peelOf([{ id: 5, type: "peel", peelOut: "rest" }], [], 5),
               simple: L.type("peel").group + "," + L.type("stack").group };
    })()""")
    assert got["ports"] == ["in", "l1", "l2?", "l3?"]
    assert got["peelOk"] is None  # a 🎯 Select comes in: nothing to name
    assert "peel off" in got["peelBare"]
    assert "layer 1" in got["stackNeeds"]
    assert got["outline"] == 2 and got["restNone"] is None
    flow = (ROOT / "app" / "renderer" / "flow.js").read_text()
    assert '"peel", "stack", "wrap"]' in flow  # in Simple view's ＋ Add a step
    assert 'run("chain_peel"' in flow and 'run("chain_stack"' in flow and 'id: "peellayers"' in flow


def _engine(tmp):
    import engine
    e = engine.Engine.__new__(engine.Engine)
    e.emit = lambda ev: None
    e.cancel_event = threading.Event()
    saved = []

    def save(im, st, suffix=""):
        p = Path(tmp) / f"out_{len(saved)}_{suffix}.png"
        im.save(p)
        saved.append(p)
        return str(p)

    e._save = save
    e.library = types.SimpleNamespace(add_image=lambda path, st, parent_id=None, kind="": {"id": len(saved), "path": path, "kind": kind})
    e._external_source = lambda p: {"path": str(p), "settings": {}}
    return e, saved


def test_stack_puts_the_outline_back_and_moves(tmp_path):
    import engine
    from PIL import Image, ImageDraw
    bottom = Image.new("RGB", (200, 100), (0, 0, 255))
    bottom.save(tmp_path / "bottom.png")
    # the peeled layer: the whole picture's colours (green), see-through except a square
    peel = Image.new("RGBA", (200, 100), (0, 255, 0, 0))
    ImageDraw.Draw(peel).rectangle([20, 20, 59, 59], fill=(0, 255, 0, 255))
    peel.save(tmp_path / "peel.png")
    # the same layer after an edit: solid red everywhere (the edit made it solid)
    Image.new("RGB", (200, 100), (255, 0, 0)).save(tmp_path / "edited.png")
    e, saved = _engine(tmp_path)
    old = engine.thumbs.make
    engine.thumbs.make = lambda *a, **k: None
    try:
        rec = e.chain_stack({"init_image": str(tmp_path / "bottom.png"), "psd": True,
                             "layers": [{"path": str(tmp_path / "edited.png"), "matte": str(tmp_path / "peel.png"),
                                         "dx": 0.5, "dy": 0, "opacity": 1}]})
    finally:
        engine.thumbs.make = old
    out = Image.open(rec["path"]).convert("RGB")
    assert out.getpixel((40, 40)) == (0, 0, 255)       # moved away: the bottom shows where it was
    assert out.getpixel((140, 40)) == (255, 0, 0)      # moved right by half the width: the edited part, cut by its outline
    assert out.getpixel((180, 90)) == (0, 0, 255)      # outside the outline: the bottom
    assert Path(rec["psd"]).exists() and Path(rec["psd"]).read_bytes()[:4] == b"8BPS"


def test_stack_fades_and_needs_a_layer(tmp_path):
    import engine
    from PIL import Image
    Image.new("RGB", (64, 64), (0, 0, 0)).save(tmp_path / "b.png")
    Image.new("RGBA", (64, 64), (255, 255, 255, 255)).save(tmp_path / "w.png")
    e, _ = _engine(tmp_path)
    old = engine.thumbs.make
    engine.thumbs.make = lambda *a, **k: None
    try:
        rec = e.chain_stack({"init_image": str(tmp_path / "b.png"), "layers": [{"path": str(tmp_path / "w.png"), "opacity": 0.5}]})
        try:
            e.chain_stack({"init_image": str(tmp_path / "b.png"), "layers": []})
            raise AssertionError("a stack with no layers should say so")
        except engine.UserError:
            pass
    finally:
        engine.thumbs.make = old
    v = Image.open(rec["path"]).convert("RGB").getpixel((10, 10))[0]
    assert 120 <= v <= 135  # half see-through white over black


def test_peel_saves_both_parts(tmp_path):
    import engine
    from PIL import Image
    Image.new("RGB", (32, 32), (9, 9, 9)).save(tmp_path / "src.png")
    lp, rp = tmp_path / "l.png", tmp_path / "r.png"
    Image.new("RGBA", (32, 32), (9, 9, 9, 128)).save(lp)
    Image.new("RGB", (32, 32), (1, 2, 3)).save(rp)
    e, saved = _engine(tmp_path)
    asked = []
    e.peel = lambda args, emit=None: asked.append(args) or {"layer": str(lp), "background": str(rp)}
    e.find_words = lambda a: {"mask": "data:image/png;base64,QUJD", "found": True}  # (⚡ Quick find: Florence-2)
    old = engine.thumbs.make
    engine.thumbs.make = lambda *a, **k: None
    try:
        got = e.chain_peel({"init_image": str(tmp_path / "src.png"), "describe": "the cup"})
    finally:
        engine.thumbs.make = old
    assert set(got) == {"layer", "rest"} and got["layer"]["kind"] == "layer"
    assert Image.open(got["layer"]["path"]).mode == "RGBA"    # see-through kept
    assert not lp.exists() and not rp.exists()               # the working files go
    assert asked[0].get("mask") and not asked[0].get("describe")  # found the quick way, not with AlphaAnything


def test_peel_all_into_layers(tmp_path):
    """🧅 All into layers: each named part peeled in turn from what's left, then one .psd (top first = the last peeled)."""
    import engine
    from PIL import Image
    Image.new("RGB", (32, 32), (9, 9, 9)).save(tmp_path / "src.png")
    e, _ = _engine(tmp_path)
    peeled, found, saved_args = [], [], {}

    def peel(args, emit=None):
        i = len(peeled)
        lp, bp = tmp_path / f"layer{i}.png", tmp_path / f"rest{i}.png"
        Image.new("RGBA", (32, 32), (i, 0, 0, 255)).save(lp)
        Image.new("RGB", (32, 32), (0, i, 0)).save(bp)
        peeled.append(args)
        return {"layer": str(lp), "background": str(bp)}

    def peel_save(a, emit=None):
        saved_args.update(a)
        return {"records": [{"id": 0, "path": "bg"}, {"id": 1, "path": "l1"}, {"id": 2, "path": "l2"}], "psd": "x_layers.psd"}

    e.peel, e.peel_save = peel, peel_save
    e.find_words = lambda a: found.append((a["path"], a["words"])) or {"mask": "data:image/png;base64,QUJD", "found": True}
    got = e.chain_peel_layers({"init_image": str(tmp_path / "src.png"), "describe": "the bottle, the table"})
    assert [w for _, w in found] == ["the bottle", "the table"]
    assert found[1][0].endswith("rest0.png")                           # the 2nd part is found in what's left
    assert peeled[1]["init_image"].endswith("rest0.png")
    assert saved_args["background"].endswith("rest1.png")
    assert [l["name"] for l in saved_args["layers"]] == ["the table", "the bottle"]  # top first
    assert got["psd"] == "x_layers.psd" and got["rest"]["id"] == 0 and len(got["layers"]) == 2
    assert not (tmp_path / "layer0.png").exists()                     # working files tidied
    try:
        e.chain_peel_layers({"init_image": str(tmp_path / "src.png")})
        raise AssertionError("nothing to peel should say so")
    except engine.UserError:
        pass

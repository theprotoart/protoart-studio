"""🎚 A LoRA per 🗺 region: each area's redraw gets the whole picture's LoRAs plus its own; areas without one, just
the whole picture's; switched-off LoRAs are left out."""
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_area_loras_in_redraws():
    import engine as E
    from PIL import Image
    eng = object.__new__(E.Engine)
    eng.cancel_event = threading.Event()
    eng.emit = lambda *_: None
    calls = []

    def gen(args, force=False):
        calls.append(args)
        return [{"image": Image.new("RGB", (args.get("width") or 768, args.get("height") or 512)), "settings": {}}]
    eng.generate = gen
    eng._save = lambda img, st: "/tmp/x.png"
    eng.library = type("L", (), {"add_image": lambda self, p, st, kind: {"id": 1}})()
    real_make = E.thumbs.make
    E.thumbs.make = lambda *a, **k: ""  # (put back at the end: other tests make real thumbnails)
    eng._people_check = lambda r, i: r
    eng._content_check = lambda r, i: r
    model = next(k for k, v in E.all_models().items() if v["family"] == "zimage")
    args = {"model": model, "prompt": "three friends at a bar", "seed": 5, "loras": [{"name": "real.safetensors", "weight": 0.6}],
            "regions": {"layout": "cols", "ratios": "1,1,1", "prompts": ["a woman in green", "a woman in black", "a woman in gold"],
                        "refine": 0.3, "loras": [[{"name": "anna.safetensors", "weight": 0.9}], [],
                                                  [{"name": "cleo.safetensors", "weight": 1.0}, {"name": "off.safetensors", "on": False}]]}}
    try:
        eng.regions_by_parts(args)
    finally:
        E.thumbs.make = real_make
    assert len(calls) == 4  # the whole picture, then the three areas
    names = [[l["name"] for l in c.get("loras") or []] for c in calls]
    assert names == [["real.safetensors"], ["real.safetensors", "anna.safetensors"], ["real.safetensors"],
                     ["real.safetensors", "cleo.safetensors"]]
    assert calls[1]["strength"] == 0.5 and calls[2]["strength"] == 0.3  # an area with its own LoRA: redrawn enough to show it

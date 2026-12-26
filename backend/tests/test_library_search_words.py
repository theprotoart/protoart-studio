"""🔍 Library search: whole words in the prompt only; 🎛 the queue shows each job's sampler."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import library  # noqa: E402


def _lib():
    d = Path(tempfile.mkdtemp())
    lib = library.Library(d / "l.sqlite")
    for i, (p, n) in enumerate([("a red car on a road", "cartoon"), ("two cars racing", ""), ("cartoon cat in a scarf", ""),
                                ("mascara close-up", "car"), ("carved wooden sports car", ""), ("a vintage sports car", "")]):
        lib.add_image(str(d / f"{i}.png"), {"prompt": p, "negative_prompt": n, "seed": 1000 + i})
    return lib


def _q(lib, text):
    return sorted(r["prompt"] for r in lib.query(text=text, limit=100))


def test_whole_words_prompt_only():
    lib = _lib()
    assert _q(lib, "car") == ["a red car on a road", "a vintage sports car", "carved wooden sports car", "two cars racing"]
    assert _q(lib, "CAR red") == ["a red car on a road"]
    assert _q(lib, '"sports car"') == ["a vintage sports car", "carved wooden sports car"]
    assert _q(lib, "car*") == ["a red car on a road", "a vintage sports car", "cartoon cat in a scarf",
                               "carved wooden sports car", "two cars racing"]
    assert _q(lib, "scarf") == ["cartoon cat in a scarf"]
    assert _q(lib, "1003") == ["mascara close-up"]  # (a number: the seed too)
    assert library.search_terms('car "Red dress" neon*,') == ["car", "red dress", "neon*"]


def test_queue_sampler():
    import samplers
    assert samplers.label("euler_a") == "Euler A"
    assert samplers.label("dpmpp_2m_substep") == "DPM++ 2M Substep"
    assert samplers.label("") == "" and samplers.label("er_sde") == "ER-SDE"
    src = (Path(__file__).resolve().parents[1] / "bee_backend.py").read_text()
    assert src.count('sampler=samplers.label(') == 2


def test_edit_sampler_passed():
    import engine
    assert {"euler_a", "dpmpp_2m", "unipc"} <= engine.EDIT_FLOW_SAMPLERS
    src = (Path(__file__).resolve().parents[1] / "engine.py").read_text()
    assert '**({"sampler": args["sampler"]} if args.get("sampler") in EDIT_FLOW_SAMPLERS else {})' in src


def test_chain_tab_jobs_are_create_unless_chain_sent():
    js = (Path(__file__).resolve().parents[2] / "app" / "renderer" / "app.js").read_text()
    assert ': currentTab === "flow" || fromWords ? "create" : currentTab));' in js
    flow = (Path(__file__).resolve().parents[2] / "app" / "renderer" / "flow.js").read_text()
    assert "{ ...args, from_chain: true }" in flow and "this.jobIsChain && this.jobIsChain(j)" in flow

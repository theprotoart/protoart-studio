"""🏷 Colour tags on Library pictures: set, change, take off, and search by colour."""
import library as L


def test_colour_tags(tmp_path):
    lib = L.Library(tmp_path / "lib.db")
    ids = []
    for n in range(3):
        rec = lib.add_image(str(tmp_path / f"{n}.png"), {"prompt": f"p{n}", "model": "m", "seed": n, "width": 8, "height": 8})
        ids.append(rec["id"] if isinstance(rec, dict) else rec)
    got = lib.set_color(ids[:2], "red")
    assert [r["color"] for r in got] == ["red", "red"]
    lib.set_color(ids[1], "blue")
    assert {r["id"] for r in lib.query(color="red")} == {ids[0]}
    assert {r["id"] for r in lib.query(color="any")} == {ids[0], ids[1]}
    lib.set_color([ids[0]], "")  # off
    lib.set_color([ids[2]], "not-a-colour")  # (ignored: no tag)
    assert {r["id"] for r in lib.query(color="any")} == {ids[1]}

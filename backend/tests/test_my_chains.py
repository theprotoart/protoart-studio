"""⭐ My chains: saved on this Mac, listed newest first, opened, replaced by name, deleted."""
import tempfile
from pathlib import Path

import my_chains
import paths


def test_save_list_get_delete():
    old = paths.HOME
    with tempfile.TemporaryDirectory() as d:
        paths.HOME = Path(d)
        try:
            ch = {"kind": "protoart_chain", "version": 1, "nodes": [{"id": "n1", "type": "make"}], "links": []}
            assert my_chains.save("Klein / edit: depth?", ch, "workflow.json")["name"] == "Klein edit depth"
            my_chains.save("Second", ch)
            names = [c["name"] for c in my_chains.listing()]
            assert names[0] == "Second" and "Klein edit depth" in names
            assert my_chains.get("Klein edit depth")["nodes"][0]["type"] == "make"
            my_chains.save("Second", dict(ch, nodes=ch["nodes"] * 2))
            assert [c["steps"] for c in my_chains.listing() if c["name"] == "Second"] == [2]
            my_chains.delete("Second")
            assert [c["name"] for c in my_chains.listing()] == ["Klein edit depth"]
            for bad in ({"kind": "x"}, dict(ch, nodes=[])):
                try:
                    my_chains.save("bad", bad)
                    raise AssertionError(bad)
                except ValueError:
                    pass
            assert my_chains.clean_name("../../etc") == "etc"
        finally:
            paths.HOME = old

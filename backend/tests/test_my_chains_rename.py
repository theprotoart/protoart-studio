"""⭐ My chains: rename and duplicate."""
import tempfile
from pathlib import Path

import my_chains
import paths

CH = {"kind": "protoart_chain", "nodes": [{"id": "n1", "type": "pic"}], "links": []}


def _in_tmp(fn):
    old = paths.HOME
    with tempfile.TemporaryDirectory() as d:
        paths.HOME = Path(d)
        try:
            fn()
        finally:
            paths.HOME = old


def test_rename_and_duplicate():
    def body():
        my_chains.save("First", CH)
        assert my_chains.rename("First", "Better name")["name"] == "Better name"
        names = [c["name"] for c in my_chains.listing()]
        assert names == ["Better name"]
        assert my_chains.get("Better name")["name"] == "Better name"
        assert my_chains.duplicate("Better name")["name"] == "Better name copy"
        assert my_chains.duplicate("Better name")["name"] == "Better name copy 2"
        my_chains.save("Other", CH)
        try:
            my_chains.rename("Other", "Better name")
            raise AssertionError("renamed onto another chain")
        except ValueError:
            pass
    _in_tmp(body)

"""The Mac's self-tests (Rebuild installer) run without pytest: no test may import it (1.6.36's build stopped on one)."""
from pathlib import Path


def test_no_test_imports_pytest():
    here = Path(__file__).resolve().parent
    bad = [p.name for p in here.glob("test_*.py") if p.name != "test_no_pytest.py"
           and ("import pytest" in p.read_text() or "pytest." in p.read_text())]
    assert not bad, f"these use pytest, which the Mac's test run doesn't have: {bad}"

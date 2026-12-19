"""👥 Select the k-th of n people from the left: the strip between neighbouring faces, else an even split."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine import person_column  # noqa: E402


def test_by_faces():
    a, b = person_column([0.8, 0.2, 0.5], 2, 3)
    assert abs(a - 0.31) < 1e-6 and abs(b - 0.69) < 1e-6


def test_even_when_faces_dont_match():
    assert person_column([0.5], 1, 3) == (0.0, 1 / 3 + 0.04)
    a, b = person_column([], 3, 3)
    assert abs(a - (2 / 3 - 0.04)) < 1e-6 and b == 1.0

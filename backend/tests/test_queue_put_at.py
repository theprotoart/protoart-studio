"""▶ Run it now: the stopped job is put back in the waiting list at a place (0 = next), not at the end."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_put_at():
    import bee_backend as B
    q = object.__new__(B.JobQueue)
    import threading
    q._cv = threading.Condition()
    q._waiting = [{"id": 1}, {"id": 2}]
    q._broadcast = lambda: None
    q.put_at({"id": 9}, 0)
    q.put_at({"id": 8}, 99)
    assert [j["id"] for j in q._waiting] == [9, 1, 2, 8]

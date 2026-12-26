"""Simultaneous first callers must see the complete implicit signature."""
import threading
from concurrent.futures import ThreadPoolExecutor, wait

from scramjit import _dispatch, scram


SCALE = 17


@scram(fallback=False)
def scale(x):
    return x * SCALE


@scram(fallback=False)
def outer(x):
    return scale(x) + 1


def test_first_global_discovery_is_atomic(monkeypatch):
    # Pause discovery after it has started, before collecting callees.
    # A competing reader used to see zero hidden inputs in this window.
    inside = threading.Event()
    resume = threading.Event()
    second = threading.Event()
    scan = _dispatch._lift.local_names

    def pause(tree):
        if tree is outer._tree:
            inside.set()
            assert resume.wait(5)
        return scan(tree)

    def other():
        second.set()
        return outer._with_globals((2,))

    monkeypatch.setattr(_dispatch._lift, "local_names", pause)
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            a = pool.submit(outer._with_globals, (1,))
            assert inside.wait(5)
            b = pool.submit(other)
            assert second.wait(5)
            wait([b], timeout=0.1)
        finally:
            resume.set()
        assert SCALE in a.result()[1:]
        assert b.result() == (2, *a.result()[1:])
        assert list(pool.map(outer, (1, 2))) == [18, 35]

"""The bisect module compiled: bisect_left, bisect_right, insort_left and insort_right, as CPython's _bisect does them, on
lists passed in, lists that grow and numpy arrays, called through the module or by imported names."""

import bisect
import bisect as bs
import random
import warnings
from bisect import bisect_left, bisect_right, insort, insort_left

import numpy as np
import pytest

from scramjit import FallbackWarning, scram

from util import outcome


def same(f, *args, compiled=True):
    """f compiled and as Python on copies of args: the same result or exception (type, message, line), and the same
    arguments after (lists and arrays). compiled: whether the call must have compiled."""
    copy = lambda: [list(a) if isinstance(a, list) else a.copy() if isinstance(a, np.ndarray) else a for a in args]
    g = scram(cache=False)(f)
    plain, native = copy(), copy()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FallbackWarning)
        want, got = outcome(f, plain), outcome(g, native)
    assert got == want, (f.__name__, args, got, want)
    for p, c in zip(plain, native):
        if isinstance(p, np.ndarray):
            assert p.tobytes() == c.tobytes()
        else:
            assert p == c
    assert bool(g.signatures) == compiled, (f.__name__, g._why)


def searches(a, xs):
    out = 0
    for x in xs:
        out = (out * 7 + bisect.bisect_left(a, x) * 3 + bisect.bisect_right(a, x) + bisect.bisect(a, x)) % 1000003
    return out


def by_names(a, xs):
    out = 0
    for x in xs:
        out = (out * 5 + bisect_left(a, x) - bisect_right(a, x) * 2 + bs.bisect_right(a, x)) % 1000003
    return out


def bounded(a, x, lo, hi):
    return bisect.bisect_left(a, x, lo, hi) * 1000 + bisect.bisect_right(a, x, lo=lo, hi=hi)


def low_only(a, x, lo):
    return bisect.bisect_right(a, x, lo) + bisect_left(a, x, lo=lo)


def hi_none(a, x):
    return bisect.bisect_left(a, x, 0, None) + bisect.bisect_right(a, x, hi=None)


def in_expressions(a, x):
    k = bisect_right(a, x) - 1
    if bisect_left(a, x) < len(a):
        k += 100
    total = 0
    for i in range(bisect_left(a, x), bisect_right(a, x + 1)):
        total += i
    return k + total * 1000 + bisect_left(a, a[bisect_right(a, x) - 1])


def sorted_by_insort(xs):
    out = []
    for x in xs:
        insort(out, x)
    return out


def insorts(a, xs):
    for x in xs:
        insort_left(a, x)
        bisect.insort_right(a, x + 1)
    return len(a)


def insort_bounded(a, x, lo, hi):
    bisect.insort(a, x, lo, hi)
    return a[0]


def taken(firsts, sizes):
    """streams.Taken's record of what is brought already, as runs: 'all', 'some' or 'none' (taken)."""
    starts = [0]
    ends = [0]
    starts.pop()
    ends.pop()
    got = 0
    for i in range(len(firsts)):
        first, end = firsts[i], firsts[i] + sizes[i]
        k = bisect_right(starts, first) - 1
        covered, j = 0, k if k > 0 else 0
        while j < len(starts) and starts[j] < end:
            lo = starts[j] if starts[j] > first else first
            hi = ends[j] if ends[j] < end else end
            covered += hi - lo if hi > lo else 0
            j += 1
        if covered == sizes[i]:
            got = got * 3 % 1000003
        elif covered:
            got = got * 3 % 1000003 + 1
        else:
            starts.insert(k + 1, first)
            ends.insert(k + 1, end)
            got = got * 3 % 1000003 + 2
    return got


RNG = random.Random(5)
INTS = sorted(RNG.randrange(-20, 20) for _ in range(40))
FLOATS = sorted(RNG.uniform(-5, 5) for _ in range(30)) + [float('inf')]
TUPLES = sorted((RNG.randrange(4), RNG.randrange(4)) for _ in range(25))


@pytest.mark.parametrize('a', [INTS, [3], [1, 1, 1], np.array(INTS), np.array(INTS, np.int32)], ids=lambda a: f'{type(a).__name__}{len(a)}')
def test_searches(a):
    xs = list(range(-22, 22))
    same(searches, a, xs)
    same(by_names, a, xs)
    same(in_expressions, a, 3) if len(a) else None


def test_floats_and_tuples():
    same(searches, FLOATS, [-6.0, -0.0, 0.0, 1.5, float('inf'), float('nan')])
    same(searches, np.array(FLOATS), [-6.0, 0.0, 2.5])
    same(searches, TUPLES, [(0, 0), (1, 2), (3, 3), (9, 0)])


@pytest.mark.parametrize('lo, hi', [(0, 40), (5, 10), (10, 5), (0, 0), (39, 40), (3, -1), (0, 41), (0, 100), (-1, 10), (-5, -1)])
def test_bounds(lo, hi):
    """CPython's rules: lo < 0 is a ValueError, hi = -1 is len(a), and a hi past the end reads past it (an IndexError)."""
    same(bounded, INTS, 2, lo, hi)
    same(bounded, np.array(INTS), 2, lo, hi)
    same(low_only, INTS, 2, min(lo, 45))
    same(hi_none, INTS, 2)


def test_insort():
    xs = [RNG.randrange(-9, 9) for _ in range(60)]
    same(sorted_by_insort, xs)
    same(sorted_by_insort, [float(x) for x in xs])
    same(insorts, sorted(xs[:10]), xs)
    for lo, hi in ((0, 10), (2, 5), (-1, 3), (0, -1)):
        same(insort_bounded, sorted(xs[:10]), 4, lo, hi)


def test_taken():
    r = random.Random(1)
    firsts = [r.randrange(0, 2000) // 8 * 8 for _ in range(800)]
    same(taken, firsts, [8] * 800)
    same(taken, firsts, [r.choice((8, 16)) for _ in range(800)])


def conditional(a, x):
    return bisect_left(a, x) if x > 0 else -1


def keyed(a, x):
    return bisect_left(a, x, key=abs)


def rebound(a, x):
    bisect_left = len
    return bisect_left(a)


def test_left_as_python():
    """Where moving the search before its statement could change what Python does, or with key=, the call stays as it
    is: the function runs as Python, with the same result."""
    same(conditional, INTS, 3, compiled=False)
    same(keyed, sorted(INTS, key=abs), 3, compiled=False)
    same(rebound, INTS, 3, compiled=False)


@scram(cache=False)
def where(a, x):
    return bisect_right(a, x)


def calls_one(a, xs):
    out = 0
    for x in xs:
        out += where(a, x)
    return out


def test_in_a_called_function():
    same(calls_one, np.array(INTS), list(range(-5, 5)))

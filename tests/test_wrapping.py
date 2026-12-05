"""Arguments that need no wrapping (issue #6): a call with and without float(), int() or np.ascontiguousarray()
around an argument gives the same result, and where it can, the same compiled code and the same fast call."""

import warnings

import numpy as np
import pytest

from scramjit import scram

np.seterr(all='ignore')


def weighted(x, k):
    acc = 0.0
    for i in range(len(x)):
        acc += x[i] * k
    return acc


def scale(x, k):
    for i in range(len(x)):
        x[i] = x[i] / k


def repeat(n, k):
    t = 0.0
    for i in range(n):
        t += k
    return t


def add(a, b):
    return a + b


def total(m):
    t = 0.0
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            t += m[i, j] * (i + 1)
    return t


def same(a, b):
    return type(a) is type(b) and (a == b or (a != a and b != b))


@pytest.mark.parametrize('fn, plain, wrapped', [
    (weighted, (np.arange(6.), 2.5), (np.arange(6.), np.float64(2.5))),
    (scale, (np.arange(6.), 2.0), (np.arange(6.), np.float64(2.0))),
    (repeat, (5, 1.5), (np.int64(5), 1.5)),
    (weighted, (np.arange(6.), 2), (np.arange(6.), np.int64(2))),
])
@pytest.mark.parametrize('first', ['plain', 'numpy'])
def test_a_numpy_scalar_shares_the_compiled_code(fn, plain, wrapped, first):
    f = scram(fn, cache=False, fallback=False)
    calls = (plain, wrapped) if first == 'plain' else (wrapped, plain)
    for args in calls + calls:
        copy = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
        got = f(*copy)
        assert same(got, fn(*args)), (fn.__name__, args)
        assert all(a.tolist() == b.tolist() for a, b in zip(copy, args) if isinstance(a, np.ndarray))
        assert len(f.signatures) == 1, f.signatures
    assert len(f._cache) == 2           # the second signature is the first's code


def test_a_numpy_scalar_that_changes_the_result_compiles_again():
    f = scram(add, cache=False, fallback=False)
    assert same(f(1.5, 2.25), 3.75)
    assert same(f(np.float64(1.5), 2.25), np.float64(3.75))         # numpy's type, as Python gives it
    assert same(f(1, 2), 3) and same(f(np.int64(2**62), np.int64(2**62)), np.int64(2**62) + np.int64(2**62))
    assert len(f.signatures) == 4


def store(d, k):
    d['v'] = k * 2.0


def keep(xs, k):
    xs[0] = k
    return xs


@pytest.mark.parametrize('fn, make', [(store, lambda: {'v': 0.0}), (keep, lambda: [0.0, 1.0])])
def test_a_numpy_scalar_written_back_keeps_its_type(fn, make):
    f = scram(fn, cache=False)
    for k in (1.5, np.float64(1.5), 1.5, np.float64(1.5)):
        a, b = make(), make()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            f(a, k)
        fn(b, k)
        assert list(map(type, a.values() if type(a) is dict else a)) == list(map(type, b.values() if type(b) is dict else b)) and a == b


def test_an_int_for_a_float_is_a_signature_of_its_own():
    f = scram(repeat, cache=False, fallback=False)
    assert same(f(3, 0.5), 1.5) and same(f(3, 2), 6.0)
    assert len(f.signatures) == 2


VIEWS = [
    lambda: np.arange(20.)[::2],
    lambda: np.arange(20.)[::-3],
    lambda: np.arange(20, dtype=np.float32)[1::2],
    lambda: np.arange(20, dtype=np.int64)[::4],
    lambda: np.asfortranarray(np.arange(20.).reshape(4, 5))[1],
    lambda: np.broadcast_to(np.float64(3.0), (7,)),
]


@pytest.mark.parametrize('make', VIEWS)
def test_a_view_with_gaps_reads_through_the_fast_call(make):
    f = scram(weighted, cache=False, fallback=False)
    for _ in range(3):                  # the first call compiles, the others take the plan
        x = make()
        assert same(f(x, 2.0), weighted(x, 2.0))
    plan = f._plans[(np.ndarray, float)]
    assert any(e.types[0].strided for e in plan.sj_entries)


def test_writes_through_a_view_with_gaps_reach_the_array():
    f = scram(scale, cache=False, fallback=False)
    for step in (2, 3, -1, -2):
        a, b = np.arange(1., 13.), np.arange(1., 13.)
        f(a[::step], 2.0)
        scale(b[::step], 2.0)
        assert a.tolist() == b.tolist()


def test_two_dimensional_views_with_gaps():
    f = scram(total, cache=False, fallback=False)
    m = np.arange(30.).reshape(5, 6)
    for v in (m, m.T, m[::2, ::3], m[:, 1:][::-1], m.T[1:]):
        for _ in range(2):
            assert same(f(v), total(v))


def test_each_dtype_and_layout_keeps_its_fast_call():
    f = scram(weighted, cache=False, fallback=False)
    x = np.arange(16.)
    arrays = [x, x[::2], x.astype(np.float32), np.arange(16), x[::-1]]
    for _ in range(3):                  # interleaved: each is turned down by the others' plans, not recompiled
        for a in arrays:
            assert same(f(a, 2.0), weighted(a, 2.0))
    assert len(f.signatures) == 4       # x[::-1] is a view with gaps too, as x[::2]
    entries = f._plans[(np.ndarray, float)].sj_entries
    assert len(entries) == 4 and len(set(map(id, entries))) == 4


def test_a_plan_still_turns_down_what_it_cant_take():
    f = scram(weighted, cache=False)
    x = np.arange(16.)
    f(x[::2], 2.0)
    for a in (x, x[::2].copy(), np.empty(0)[::2], x.astype('>f8')[::2], np.frombuffer(x.tobytes())[::2]):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            assert same(f(a, 2.0), weighted(a, 2.0))

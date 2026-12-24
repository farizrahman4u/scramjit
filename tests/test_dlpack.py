"""Tensors of other libraries (torch, JAX, CuPy) through __dlpack__: passed as numpy arrays sharing their memory
(issue #7). The torch tests skip without torch: it's never a dependency."""

import warnings

import numpy as np
import pytest

from scramjit import FallbackWarning, scram

try:
    import torch
except ImportError:
    torch = None

needs_torch = pytest.mark.skipif(torch is None, reason='torch is not installed')
WRITABLE = np.from_dlpack(np.zeros(1)).flags.writeable     # before numpy 2.1 (Pyodide's) from_dlpack is read-only


class Tensor:
    """The least a library's tensor has: __dlpack__ and __dlpack_device__, here over a numpy array."""

    def __init__(self, a, device=1):
        self.a, self.device = a, device

    def __dlpack__(self, **kw):
        return self.a.__dlpack__(**kw)

    def __dlpack_device__(self):
        return (self.device, 0)

    def __len__(self):
        return len(self.a)


def double(x):
    for i in range(len(x)):
        x[i] *= 2
    return x


def total(x):
    s = x[0] * 0
    for i in range(len(x)):
        s += x[i]
    return s


def corner(m):
    t = 0.0
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            t += m[i, j] * (i + 2 * j)
    return t


@pytest.mark.skipif(not WRITABLE, reason="this numpy's from_dlpack gives read-only arrays")
def test_writes_reach_the_tensor_and_it_comes_back():
    f = scram(double, cache=False, fallback=False)
    a = np.arange(5.)
    t = Tensor(a)
    assert f(t) is t
    assert a.tolist() == [0.0, 2.0, 4.0, 6.0, 8.0]
    assert f.signatures == [f.signatures[0]] and f.signatures[0][0].name == 'float64[:]'


def test_a_tensor_shares_the_signature_of_its_array():
    f = scram(total, cache=False, fallback=False)
    a = np.arange(6.)
    assert f(a) == f(Tensor(a)) == 15.0
    assert len(f.signatures) == (1 if WRITABLE else 2)       # a read-only array is a signature of its own


def test_a_tensor_not_on_the_cpu_runs_as_python():
    f = scram(total, cache=False)
    with pytest.warns(FallbackWarning, match='on a CUDA GPU, not the CPU'):
        with pytest.raises(TypeError):     # Python indexes the stand-in, which has no __getitem__
            f(Tensor(np.arange(3.), device=2))
    assert not f.signatures


DTYPES = ['float64', 'float32', 'int64', 'int32', 'int16', 'uint8']


@needs_torch
@pytest.mark.parametrize('dtype', DTYPES)
def test_torch_writes_are_seen_by_torch(dtype):
    f = scram(double, cache=False, fallback=False)
    t = torch.arange(6, dtype=getattr(torch, dtype))
    assert f(t) is t
    assert t.tolist() == [0, 2, 4, 6, 8, 10]


@needs_torch
@pytest.mark.parametrize('dtype', DTYPES)
def test_torch_dtypes_as_numpy_gives(dtype):
    f = scram(total, cache=False, fallback=False)
    t = torch.arange(1, 9, dtype=getattr(torch, dtype))
    got, want = f(t), total(t.numpy())
    assert type(got) is type(want) and got == want


@needs_torch
@pytest.mark.parametrize('view', [lambda t: t[::2], lambda t: t[1:], lambda t: t.reshape(3, 4)[:, 1]])
def test_torch_one_dimensional_views(view):
    f = scram(double, cache=False, fallback=False)
    t, a = torch.arange(12.), np.arange(12.)
    f(view(t))
    double(view(a))
    assert t.tolist() == a.tolist()


@needs_torch
@pytest.mark.parametrize('view', [lambda m: m, lambda m: m.T, lambda m: m[::2, 1:], lambda m: m[:, ::3]])
def test_torch_strides_as_numpy(view):
    f = scram(corner, cache=False, fallback=False)
    m = torch.arange(30.).reshape(5, 6)
    assert f(view(m)) == corner(view(m.numpy()))


@needs_torch
def test_a_tensor_that_requires_grad_runs_as_python():
    f = scram(total, cache=False)
    t = torch.arange(4., requires_grad=True)
    with pytest.warns(FallbackWarning, match="can't be shared with numpy"):
        r = f(t)
    assert torch.is_tensor(r) and r.item() == 6.0        # torch's own result, from Python


@pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason='no CUDA GPU')
def test_a_gpu_tensor_runs_as_python():
    f = scram(total, cache=False)
    t = torch.arange(4., device='cuda')
    with pytest.warns(FallbackWarning, match='CUDA GPU, not the CPU'):
        assert f(t).item() == 6.0


@needs_torch
def test_torch_through_the_plan():
    f = scram(double, cache=False, fallback=False)
    ts = [torch.arange(4.), torch.arange(4, dtype=torch.float32), torch.arange(8.)[::2], torch.arange(4)]
    for _ in range(3):                  # after the first call each goes through the plan, or is turned down by it
        for t in ts:
            assert f(t) is t
    assert [t.tolist() for t in ts] == [[0, 8, 16, 24]] * 2 + [[0, 16, 32, 48], [0, 8, 16, 24]]
    assert (torch.Tensor,) in f._plans


@needs_torch
def test_torch_refused_after_the_plan_is_made():
    f = scram(total, cache=False)
    f(torch.arange(4.))
    f(torch.arange(4.))
    with pytest.warns(FallbackWarning, match="can't be shared with numpy"):
        assert f(torch.arange(4., requires_grad=True)).item() == 6.0
    with pytest.warns(FallbackWarning, match='on a CUDA GPU'):
        with pytest.raises(TypeError):
            f(Tensor(np.arange(3.), device=2))
    assert f(torch.arange(5.)) == 10.0


def _power_then_tensor(x, k):
    n = int(x[0])
    return n ** k + x[1]          # n ** -1 reruns the call as Python, which adds the tensor's element


def test_rerun_preserves_protocol_objects_on_first_and_cached_calls():
    class OffsetTensor(Tensor):
        def __getitem__(self, i):
            return self.a[i] + 10 if i == 1 else self.a[i]

    f = scram(_power_then_tensor, cache=False)
    t = OffsetTensor(np.array([2.0, 3.0]))
    for _ in range(2):
        assert f(t, -1) == 13.5
    assert f(t.a, -1) == 3.5


@needs_torch
def test_a_rerun_as_python_gets_the_tensor():
    f = scram(_power_then_tensor, cache=False)
    t = torch.tensor([2.0, 3.0], dtype=torch.float64)
    assert type(f(t, 2)) is np.float64           # compiled: x[1] is numpy's
    for _ in range(2):                           # the general path, then the plan
        r = f(t, -1)
        assert type(r) is torch.Tensor and r.item() == 3.5, r
    assert type(f(np.array([2.0, 3.0]), -1)) is np.float64     # an array is still an array

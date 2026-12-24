"""scramjit: a JIT for Python's hot loops, written in pure Python. Compiles through cimo.

    from scramjit import scram

    @scram
    def ema(x, y, a: float):
        y[0] = x[0]
        for i in range(1, len(x)):
            y[i] = a * x[i] + (1 - a) * y[i - 1]
"""

from ._dispatch import Function
from ._errors import CompileError, FallbackWarning

__version__ = '0.0.11'
__all__ = ['scram', 'device', 'CompileError', 'FallbackWarning']


def device(kind=None):
    """A device for @scram(device=...): 'webgpu' (a GPU), 'cpu', or None for the GPU when there is one and the CPU
    otherwise. In a browser tab, pass the page's GPUDevice. See docs/docs/content/devices.md."""
    from ._device import device as _device
    return _device(kind)


def scram(fn=None, *, boundscheck=True, cache=True, fallback=True, parity=True, counts=False, device=None):
    """Compile fn on its first call for each combination of argument types.

    boundscheck: check every index and raise IndexError, as Python does (default True).
    cache: keep compiled code on disk, so other processes reuse it (default True; False writes nothing).
    fallback: run what can't be compiled as Python, with a FallbackWarning (default True); with
        False, raise CompileError instead.
    parity: give results identical to CPython, bit for bit (default True). False trades that
        for speed where parity costs it: float / // % by zero and math functions give IEEE inf
        and nan instead of raising, math functions are cimo's C library, int / int and int-float
        comparisons use plain double arithmetic.
    counts: count how often each line runs, for f.line_counts() and f.preflight() (default False). It
        takes a second compile and slows the function, by 3% to 45% on our benchmarks; results don't change.
    device: run the function's top-level loop in parallel on this device (scramjit.device()): a GPU, or the CPU
        with the same 32-bit arithmetic. The function is then a device function, a smaller language (numbers,
        arithmetic, control flow, arrays); the other options don't apply to it.
    """
    if device is not None:
        from ._device import DeviceFunction
        if fn is None:
            return lambda f: DeviceFunction(f, device)
        return DeviceFunction(fn, device)
    if fn is None:
        return lambda f: Function(f, boundscheck=boundscheck, cache=cache, fallback=fallback, parity=parity, counts=counts)
    return Function(fn, boundscheck=boundscheck, cache=cache, fallback=fallback, parity=parity, counts=counts)

"""tests/device_cases.py under Pyodide: on the page's WebGPU device with arrays kept on the device (their contents
come back through an awaited read, which every browser has), and on the CPU device, which is WebAssembly here."""

import json
import time
import traceback

import numpy as np

import scramjit
from scramjit import scram

import device_cases as DC


async def run(dev, kind, out):
    for name, fn, args, expected, tol in DC.cases():
        r = {'name': name, 'device': kind, 'ok': False}
        out.append(r)
        try:
            t = time.perf_counter()
            f = scram(fn, device=dev)
            if kind == 'cpu':
                held = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
                f(*held)
                got = {i: held[i] for i in expected}
            else:
                held = [dev.array(a) if isinstance(a, np.ndarray) else a for a in args]
                f(*held)
                got = {i: await held[i].read_async() for i in expected}
            r['ms'] = round((time.perf_counter() - t) * 1000)
            bads = []
            for i, ref in expected.items():
                ok, bad = DC.close(got[i], ref, tol)
                if not ok:
                    bads.append(bad)
            r['ok'] = not bads
            if bads:
                r['bad'] = bads
        except Exception as e:
            r['error'] = '%s: %s' % (type(e).__name__, e)
            r['trace'] = traceback.format_exc()[-1500:]


async def run_textures(dev, kind, out):
    """DC.texture_case: textures made on the device, sampled, loaded and written; read back awaited."""
    r = {'name': 'textures', 'device': kind, 'ok': False}
    out.append(r)
    try:
        t = time.perf_counter()
        name, fn, args, expected, tol = DC.texture_case(dev)
        held = [dev.array(a) if isinstance(a, np.ndarray) else a for a in args]
        scram(fn, device=dev)(*held)
        bads = []
        for i, ref in expected.items():
            got = await held[i].read_async()
            if got.dtype == np.uint8:
                if got.shape != ref.shape or np.abs(got.astype(int) - ref).max() > tol[i]:
                    bads.append('argument %d: off by %d' % (i, np.abs(got.astype(int) - ref).max()))
            else:
                ok, bad = DC.close(got, ref, tol[i])
                if not ok:
                    bads.append(bad)
        r['ms'] = round((time.perf_counter() - t) * 1000)
        r['ok'] = not bads
        if bads:
            r['bad'] = bads
    except Exception as e:
        r['error'] = '%s: %s' % (type(e).__name__, e)
        r['trace'] = traceback.format_exc()[-1500:]


async def main(js_device):
    from pyodide.ffi import can_run_sync
    out = {'cases': [], 'can_run_sync': bool(can_run_sync())}
    if js_device is not None:
        dev = scramjit.device(js_device)
        out['device'] = repr(dev)
        await run(dev, 'webgpu', out['cases'])
        await run_textures(dev, 'webgpu', out['cases'])
        if out['can_run_sync']:   # host arrays, copied in and back: the call waits for the GPU
            name, fn, args, expected, tol = DC.pixels_case()
            args = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
            r = {'name': 'pixels with host arrays', 'device': 'webgpu', 'ok': False, 'ms': 0}
            out['cases'].append(r)
            try:
                scram(fn, device=dev)(*args)
                r['ok'], r['bad'] = DC.close(args[0], expected[0], tol)
            except Exception as e:
                r['error'] = '%s: %s' % (type(e).__name__, e)
    await run(scramjit.device('cpu'), 'cpu', out['cases'])
    await run_textures(scramjit.device('cpu'), 'cpu', out['cases'])
    return json.dumps(out)

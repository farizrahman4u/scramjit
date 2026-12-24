"""@scram(device=...): device functions on the CPU device and, when wgpu is installed and finds an adapter, on WebGPU
(tests/webgpu runs the same cases in a browser tab)."""

import numpy as np
import pytest

import scramjit
from scramjit import CompileError, scram

import device_cases as DC


def _devices():
    devs = ['cpu']
    try:
        scramjit.device('webgpu')
        devs.append('webgpu')
    except RuntimeError:
        pass
    return devs


@pytest.fixture(params=_devices())
def dev(request):
    return scramjit.device(request.param)


@pytest.mark.parametrize('case', DC.cases(), ids=lambda c: c[0])
def test_host_arrays(dev, case):
    name, fn, args, expected, tol = case
    args = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
    scram(fn, device=dev)(*args)
    for i, ref in expected.items():
        ok, bad = DC.close(args[i], ref, tol)
        assert ok, (name, bad)


@pytest.mark.parametrize('case', DC.cases(), ids=lambda c: c[0])
def test_device_arrays(dev, case):
    name, fn, args, expected, tol = case
    held = [dev.array(a) if isinstance(a, np.ndarray) else a for a in args]
    f = scram(device=dev)(fn)
    f(*held)
    f(*held) if name == 'pixels' else None  # a second launch reuses the pipeline and the bind group
    for i, ref in expected.items():
        ok, bad = DC.close(held[i].read(), ref, tol)
        assert ok, (name, bad)
        assert held[i].shape == ref.shape and held[i].dtype == str(ref.dtype)


def fill(out, k):
    for i in range(out.shape[0]):
        out[i] = i * k


def test_a_loop_of_more_threads_than_one_row_of_workgroups(dev):
    # a long loop is laid out over two grid dimensions: here the device is said to allow 4 workgroups a row
    f = scram(fill, device=dev)
    if dev.gpu is None:
        pytest.skip('the CPU device has no workgroups')
    lim = dev.gpu.limits
    old = lim.get('max_compute_workgroups_per_dimension')
    lim['max_compute_workgroups_per_dimension'] = 4
    try:
        out = np.zeros(3001, dtype=np.int32)   # 12 workgroups of 256: 4 by 3
        f(out, 3)
        with pytest.raises(ValueError, match='more iterations than the device'):
            f(np.zeros(5001, dtype=np.int32), 3)
    finally:
        lim['max_compute_workgroups_per_dimension'] = old
    assert np.array_equal(out, np.arange(3001, dtype=np.int32) * 3)


def test_device_array(dev):
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    d = dev.array(a)
    assert d.shape == (3, 4) and d.dtype == 'float32' and d.size == 12 and d.nbytes == 48 and len(d) == 3
    assert np.array_equal(d.read(), a)
    d.write(a * 2)
    assert np.array_equal(d.read(), a * 2)
    z = dev.array(shape=(5,), dtype='uint32')
    assert z.read().tolist() == [0] * 5 and z.read().dtype == np.uint32
    with pytest.raises(ValueError):
        d.write(np.zeros(3, dtype=np.float32))
    other = scramjit.device('cpu' if dev.kind != 'cpu' else None)
    if other is not dev:
        with pytest.raises(ValueError, match='another device'):
            scram(fill, device=other)(z, 1)


def add_arrays(a, b, out):
    for i in range(len(out)):
        out[i] = a[i] + b[i]


def test_launch_storage(dev):
    f = scram(add_arrays, device=dev)
    a = np.arange(8, dtype=np.int32)
    out = np.empty_like(a)
    f(a, a, out)
    assert np.array_equal(out, a * 2)
    with pytest.raises(ValueError, match='overlap'):
        f(a[1:], a[1:], a[:-1])
    d = dev.array(a)
    with pytest.raises(ValueError, match='overlap'):
        f(d, d, d)
    with pytest.raises(ValueError, match='empty array'):
        f(a[:0], a, out)
    out.flags.writeable = False
    with pytest.raises(ValueError, match='read-only'):
        f(a, a, out)
    with pytest.raises(ValueError, match='nonnegative'):
        dev.array(shape=(-1, -1))
    with pytest.raises(OverflowError, match='32-bit'):
        dev.array(shape=(1 << 30,), dtype='float32')


def test_auto_device_does_not_hide_unexpected_errors(monkeypatch):
    from scramjit import _device
    from cimo.gpu import webgpu

    def unavailable():
        raise webgpu.GpuError('no adapter')

    def broken():
        raise AttributeError('broken device')

    monkeypatch.setattr(_device, '_devices', {})
    monkeypatch.setattr(webgpu, 'device', unavailable)
    assert scramjit.device().kind == 'cpu'
    monkeypatch.setattr(_device, '_devices', {})
    monkeypatch.setattr(webgpu, 'device', broken)
    with pytest.raises(AttributeError, match='broken device'):
        scramjit.device()


def test_source_and_repr(dev):
    f = scram(fill, device=dev)
    out = np.zeros(4, dtype=np.int32)
    src = f.source(out, 2)
    assert 'sj_kernel' in src and ('__gpu_kernel' in src) == (dev.kind != 'cpu')
    assert f.__name__ == 'fill' and 'fill' in repr(f)
    if dev.kind == 'webgpu':
        assert '@compute' in f.wgsl(out, 2)


def test_empty_loop_and_types(dev):
    f = scram(fill, device=dev)
    f(np.zeros(0, dtype=np.int32), 1)
    out = np.zeros(4, dtype=np.float32)   # the same function for other types: another kernel
    f(out, 0.5)
    assert out.tolist() == [0.0, 0.5, 1.0, 1.5]
    with pytest.raises(TypeError, match='float64'):
        f(np.zeros(4), 1)
    with pytest.raises(TypeError, match='numbers and arrays'):
        f([0, 0], 1)
    with pytest.raises(OverflowError):
        f(np.zeros(4, dtype=np.int32), 1 << 40)


# ---- what is refused, and what it says

def e_carry(a, out):
    s = 0.0
    for i in range(len(a)):
        s += a[i]
        out[i] = s


def e_store(a, out):
    for i in range(len(a)):
        out[0] = a[i]


def e_neighbour(a):
    for i in range(1, len(a)):
        a[i] = a[i - 1] + 1.0


def e_break(a, out):
    for i in range(len(a)):
        if a[i] < 0:
            break
        out[i] = a[i]


def e_noloop(a):
    return a[0]


def e_list(a, out):
    for i in range(len(a)):
        v = [1, 2]
        out[i] = a[i]


def e_row(a, out):
    for i in range(a.shape[0]):
        out[i] = a[i]


def e_numpy(a, out):
    for i in range(len(a)):
        out[i] = np.sum(a)


def e_setup_store(a, out):
    out[0] = 1.0
    for i in range(len(a)):
        out[i] = a[i]


def e_return(a, out):
    for i in range(len(a)):
        if a[i] < 0:
            return
        out[i] = a[i]


def e_big(a, out):
    for i in range(len(a)):
        out[i] = a[i] + 5000000000


def helper_stores(out, i):
    out[i] = 1.0


def e_helper_store(a, out):
    for i in range(len(a)):
        helper_stores(out, i)


def recur(n):
    return recur(n - 1) if n > 0 else 0


def e_recursion(a, out):
    for i in range(len(a)):
        out[i] = recur(3)


def e_byte_store(a, b):
    for i in range(len(a)):
        b[i] = 1


def e_string(a, out):
    for i in range(len(a)):
        out[i] = len('abc')


FA = np.zeros(8, dtype=np.float32)
F2 = np.zeros((8, 2), dtype=np.float32)
U8 = np.zeros(8, dtype=np.uint8)


@pytest.mark.parametrize('fn, args, says', [
    (e_carry, (FA, FA.copy()), 'carries a value from one iteration to the next'),
    (e_store, (FA, FA.copy()), 'two iterations could make to the same element'),
    (e_neighbour, (FA.copy(),), 'stored to by other iterations'),
    (e_break, (FA, FA.copy()), 'break out of the parallel loop'),
    (e_noloop, (FA,), r'ends with a `for ... in range'),
    (e_list, (FA, FA.copy()), 'List'),
    (e_row, (F2, FA.copy()), 'give every dimension'),
    (e_numpy, (FA, FA.copy()), r'numpy.sum\(\) is not available'),
    (e_setup_store, (FA, FA.copy()), 'before the parallel loop'),
    (e_return, (FA, FA.copy()), 'return inside the parallel loop'),
    (e_big, (FA, FA.copy()), 'does not fit 32 bits'),
    (e_helper_store, (FA, FA.copy()), 'only the device function itself stores'),
    (e_recursion, (FA, FA.copy()), 'recursion'),
    (e_byte_store, (FA, U8.copy()), 'an element that is stored is 32 bits'),
    (e_string, (FA, FA.copy()), 'not a number|not an array'),
], ids=lambda v: getattr(v, '__name__', None))
def test_refused(fn, args, says):
    with pytest.raises(CompileError, match=says) as e:
        scram(fn, device='cpu')(*args)
    assert ', line ' in str(e.value)   # the function the fault is in (a helper's, in a helper), and its line


def test_device_names():
    assert scramjit.device('cpu') is scramjit.device('cpu')
    assert scramjit.device(scramjit.device('cpu')).kind == 'cpu'
    assert scramjit.device().kind in ('cpu', 'webgpu')
    with pytest.raises(ValueError):
        scramjit.device('cuda')


# ---- textures

def test_textures(dev):
    name, fn, args, expected, tol = DC.texture_case(dev)
    f = scram(fn, device=dev)
    f(*args)
    f(*args)  # again: the same pipeline and bind group
    for i, ref in expected.items():
        got = args[i].read() if hasattr(args[i], 'read') else args[i]
        if got.dtype == np.uint8:
            assert got.shape == ref.shape and np.abs(got.astype(int) - ref).max() <= tol[i]
        else:
            ok, bad = DC.close(got, ref, tol[i])
            assert ok, bad


def t_sizes(t, arr, depth, out):
    for y in range(4):
        for x in range(3):
            w, h = t.size()
            aw, ah, n = arr.size()
            d = depth.load(x, y, 1)
            out[y, x] = w * 1000000 + h * 10000 + n * 1000 + t.levels() * 100 + arr.levels() * 10 + d


def t_write_then_read(src, out):
    for y in range(4):
        for x in range(4):
            out.store(x, y, src.load(x, y) * 2 + 1)


def t_read_back(src, out):
    for y in range(4):
        for x in range(4):
            out[y, x] = src.load(x, y)


def test_texture_sizes_levels_and_one_channel(dev):
    t = dev.texture(np.zeros((16, 32, 4), np.uint8))
    arr = dev.texture(np.zeros((3, 8, 4, 4), np.float16), mips=2)
    depth = dev.texture(np.arange(16 * 8, dtype=np.float32).reshape(8, 16) % 7)  # r32float: loaded, not filtered
    out = np.zeros((4, 3), np.float32)
    scram(t_sizes, device=dev)(t, arr, depth, out)
    lv1 = np.arange(16 * 8, dtype=np.float32).reshape(8, 16) % 7
    lv1 = lv1.reshape(4, 2, 8, 2).mean(axis=(1, 3))
    assert t.size() == (32, 16) and arr.size() == (4, 8, 3) and t.levels() == 6 and depth.levels() == 5
    assert np.allclose(out, 32160000 + 3000 + 600 + 20 + lv1[:, :3], rtol=1e-7)
    assert t.read().shape == (16, 32, 4) and arr.read(1).shape == (3, 4, 2, 4) and depth.read().shape == (8, 16)
    # an integer storage texture written by one function, read by the next
    src = dev.texture(np.arange(16, dtype=np.uint32).reshape(4, 4))
    out = dev.texture(width=4, height=4, format='r32uint', storage=True)
    scram(t_write_then_read, device=dev)(src, out)
    assert np.array_equal(out.read(), np.arange(16, dtype=np.uint32).reshape(4, 4) * 2 + 1)
    back = np.zeros((4, 4), np.int32)
    scram(t_read_back, device=dev)(out, back)
    assert np.array_equal(back, np.arange(16).reshape(4, 4) * 2 + 1)
    out.write(np.full((4, 4), 7, np.uint32))
    assert (out.read() == 7).all()
    out.free()


def test_texture_on_another_device_and_wrap():
    a = scramjit.device('cpu')
    t = a.texture(np.zeros((4, 4), np.uint32))
    with pytest.raises(TypeError, match='no GPU textures'):
        a.wrap_texture(object())
    try:
        g = scramjit.device('webgpu')
    except RuntimeError:
        pytest.skip('no WebGPU device')
    with pytest.raises(ValueError, match='another device'):
        scram(t_read_back, device=g)(t, np.zeros((4, 4), np.int32))
    import wgpu
    assert a.gpu_device is None
    d = g.gpu_device
    assert isinstance(d, wgpu.GPUDevice)
    raw = d.create_texture(size=(4, 4, 1), format='r32uint',
                           usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
    d.queue.write_texture({'texture': raw}, np.arange(16, dtype=np.uint32) + 5, {'bytes_per_row': 16,
                                                                               'rows_per_image': 4}, (4, 4, 1))
    back = np.zeros((4, 4), np.int32)
    scram(t_read_back, device=g)(g.wrap_texture(raw), back)
    assert np.array_equal(back, np.arange(16).reshape(4, 4) + 5)


def e_sample_ints(ids, out):
    for i in range(4):
        r, g, b, a = ids.sample(0.5, 0.5)
        out[i] = r


def e_store_sampled(img, out):
    for i in range(4):
        img.store(i, 0, 1.0, 1.0, 1.0, 1.0)


def e_index_texture(img, out):
    for i in range(4):
        out[i] = img[i, 0]


def e_array_as_texture(a, out):
    for i in range(4):
        r, g, b, c = a.sample(0.5, 0.5)
        out[i] = r


def e_read_written(st, out):
    for y in range(4):
        for x in range(4):
            r, g, b, a = st.load(x, y)
            st.store(x, y, r, g, b, a)


def e_texel_race(img, st):
    for y in range(4):
        for x in range(4):
            st.store(0, y, 1.0, 0.0, 0.0, 1.0)


def e_unpacked(img, out):
    for i in range(4):
        out[i] = img.sample(0.5, 0.5)


def e_float_coords(img, out):
    for i in range(4):
        r, g, b, a = img.load(i * 0.5, 0)
        out[i] = r


def e_float_into_ints(img, st):
    for y in range(4):
        for x in range(4):
            st.store(x, y, 0.5)


def e_assign_texture(img, out):
    for i in range(4):
        t = img
        out[i] = 0


def e_store_before(img, st):
    st.store(0, 0, 1.0, 1.0, 1.0, 1.0)
    for i in range(4):
        st.store(i, 0, 1.0, 1.0, 1.0, 1.0)


def e_layer_missing(arr, out):
    for i in range(4):
        r, g, b, a = arr.sample(0.5, 0.5)
        out[i] = r


def e_attribute(img, out):
    for i in range(4):
        out[i] = img.width


@pytest.mark.parametrize('fn, make, says', [
    (e_sample_ints, lambda d: d.texture(np.zeros((4, 4), np.uint32)), 'not filtered: read its texels with'),
    (e_store_sampled, lambda d: d.texture(np.zeros((4, 4, 4), np.uint8)), 'not a storage texture'),
    (e_index_texture, lambda d: d.texture(np.zeros((4, 4, 4), np.uint8)), 'is a texture, not an array'),
    (e_array_as_texture, lambda d: np.zeros((4, 4, 4), np.uint8), 'is an array, not a texture'),
    (e_read_written, lambda d: d.texture(width=4, height=4, format='rgba8unorm', storage=True),
     'written or read in one launch'),
    (e_texel_race, lambda d: d.texture(width=4, height=4, format='rgba8unorm', storage=True),
     'two iterations could make to the same texel'),
    (e_unpacked, lambda d: d.texture(np.zeros((4, 4, 4), np.uint8)), r'gives 4 values \(r, g, b, a\)'),
    (e_float_coords, lambda d: d.texture(np.zeros((4, 4, 4), np.uint8)), 'integers: write int'),
    (e_float_into_ints, lambda d: d.texture(width=4, height=4, format='r32uint', storage=True), 'holds integers'),
    (e_assign_texture, lambda d: d.texture(np.zeros((4, 4, 4), np.uint8)), 'texture variable cannot be assigned'),
    (e_store_before, lambda d: d.texture(width=4, height=4, format='rgba8unorm', storage=True),
     'before the parallel loop'),
    (e_layer_missing, lambda d: d.texture(np.zeros((2, 4, 4, 4), np.uint8)), 'takes layer, u, v'),
    (e_attribute, lambda d: d.texture(np.zeros((4, 4, 4), np.uint8)), r'sample\(\), load\(\), store\(\)'),
], ids=lambda v: getattr(v, '__name__', None))
def test_texture_refused(dev, fn, make, says):
    t = make(dev)
    other = t if fn in (e_texel_race, e_float_into_ints, e_store_before) else np.zeros(4, np.float32)
    first = dev.texture(np.zeros((4, 4, 4), np.uint8)) if fn in (e_texel_race, e_float_into_ints, e_store_before) \
        else t
    with pytest.raises(CompileError, match=says) as e:
        scram(fn, device=dev)(first, other)
    assert ', line ' in str(e.value)


def test_texture_made_wrong(dev):
    with pytest.raises(ValueError, match='cannot be filtered'):
        dev.texture(np.zeros((4, 4), np.float32), filter='linear')
    with pytest.raises(ValueError, match='3 channels'):
        dev.texture(np.zeros((4, 4, 3), np.uint8))
    with pytest.raises(ValueError, match='a storage texture is one of'):
        dev.texture(width=4, height=4, format='rgba8unorm-srgb', storage=True)

"""Device functions and what they must give: for tests/test_device.py (the CPU device, and WebGPU through wgpu) and
for tests/webgpu (a browser tab under Pyodide). A case is (name, function, arguments, {argument index: expected},
tolerance): the expected values come from plain Python and numpy in 32-bit arithmetic."""

import math

import numpy as np

f32 = np.float32


def w32(v):
    """v as a 32-bit int that wraps."""
    return ((int(v) + (1 << 31)) % (1 << 32)) - (1 << 31)


def sat(v):
    return max(-2 ** 31, min(2 ** 31 - 1, int(v)))


# ---- integers: floor division, modulo, shifts, wrapping, bit operations, comparisons

def ints(a, b, out):
    for i in range(len(a)):
        x = a[i]
        y = b[i]
        out[i, 0] = x // y
        out[i, 1] = x % y
        out[i, 2] = x * y + 7
        out[i, 3] = (x << 3) ^ (y >> 1)
        out[i, 4] = -x & 0xff
        out[i, 5] = abs(x) + min(x, y, 3) - max(x, y)
        out[i, 6] = x ** 3
        out[i, 7] = ~x | (y & 12)
        out[i, 8] = 1 if 0 < x <= y else (2 if x == y or not y > 3 else 0)
        out[i, 9] = int(x / y * 10.0) if y != 0 else -1
        out[i, 10] = (x and y) + (x or 9) * 2
        out[i, 11] = a[-1] + a.size + b.shape[0] + a.ndim


def ints_case():
    a = np.array([7, -7, 7, -7, 0, 2147483647, -2147483648, 123456, -5, 9, 3, 100000], dtype=np.int32)
    b = np.array([2, 2, -2, -2, 5, 2, 3, 654321, 5, 9, 4, 100000], dtype=np.int32)
    ref = np.zeros((len(a), 12), dtype=np.int32)
    for i, (x, y) in enumerate(zip(a.tolist(), b.tolist())):
        ref[i] = [w32(x // y), w32(x % y), w32(x * y + 7), w32(w32(x << 3) ^ (y >> 1)), w32(-x & 0xff),
                  w32(abs(x) + min(x, y, 3) - max(x, y)), w32(x ** 3), w32(~x | (y & 12)),
                  1 if 0 < x <= y else (2 if x == y or not y > 3 else 0), sat(f32(f32(x) / f32(y)) * f32(10.0)),
                  w32((x and y) + (x or 9) * 2), w32(int(a[-1]) + a.size + b.shape[0] + 1)]
    return 'ints', ints, [a, b, np.zeros_like(ref)], {2: ref}, 0


# ---- floats: math, conversions, mixed types, a variable that starts as an int and becomes a float

def floats(a, out):
    n = a.shape[0]
    for i in range(n):
        x = a[i]
        s = 0
        for k in range(1, 5):
            s = s + x / k
        out[i, 0] = math.sin(x) + math.cos(x) * math.sqrt(abs(x))
        out[i, 1] = x // 0.7
        out[i, 2] = x % 0.7
        out[i, 3] = math.floor(x) + math.ceil(x) * 10 + round(x) * 100
        out[i, 4] = s
        out[i, 5] = math.atan2(x, 2.0) + math.exp(-abs(x)) + math.log(abs(x) + 1.0)
        out[i, 6] = x ** 2 + x ** 0.5 if x > 0 else math.pi
        out[i, 7] = float(int(x)) + (x > 1.0) + math.hypot(x, 3.0)
        out[i, 8] = min(x, 1.5) * max(x, -1, 0.25) + (1.0 if 0.0 <= x < 2.5 else -1.0)
        out[i, 9] += x * 2.0


def floats_case():
    a = np.array([0.0, 0.5, -0.5, 1.5, 2.5, -2.5, 3.3, -3.3, 10.25, -0.0, 1e3, 7.0], dtype=np.float32)
    ref = np.zeros((len(a), 10), dtype=np.float32)
    start = np.zeros_like(ref)
    start[:, 9] = 3.0
    for i, x in enumerate(a):
        s = f32(0)
        for k in range(1, 5):
            s = f32(s + x / f32(k))
        fx = float(x)
        ref[i, 0] = f32(math.sin(x)) + f32(math.cos(x)) * np.sqrt(abs(x))
        ref[i, 1] = np.floor(x / f32(0.7))
        ref[i, 2] = fx % float(f32(0.7))
        ref[i, 3] = math.floor(x) + math.ceil(x) * 10 + round(fx) * 100
        ref[i, 4] = s
        ref[i, 5] = math.atan2(x, 2.0) + math.exp(-abs(x)) + math.log(abs(x) + 1.0)
        ref[i, 6] = x * x + np.sqrt(x) if x > 0 else math.pi
        ref[i, 7] = float(int(x)) + (x > 1.0) + math.hypot(x, 3.0)
        ref[i, 8] = min(fx, 1.5) * max(fx, -1, 0.25) + (1.0 if 0.0 <= x < 2.5 else -1.0)
        ref[i, 9] = 3.0 + fx * 2.0
    return 'floats', floats, [a, start], {1: ref}, 3e-5


# ---- three loops (three grid dimensions), a negative step, helpers that return several values, while, a table

TAB = np.arange(12, dtype=np.float32).reshape(3, 4) * 0.5
LIM = 40


def split(v, k):
    if v < 0:
        return -v, k + 1
    return v, k


def collatz(n):
    c = 0
    while n != 1 and c < LIM:
        if n % 2 == 0:
            n //= 2
        else:
            n = 3 * n + 1
        c += 1
    return c


def vol(out, src, bias):
    d, h, w = out.shape
    for z in range(d):
        zz = z * 2
        for y in range(h - 1, -1, -1):
            for x in range(0, w, 2):
                a, k = split(src[z, y, x] - bias, x)
                if k > 5:
                    continue
                out[z, y, x] = a + TAB[z % 3, (x + y) % 4] + collatz(zz + y + 1)


def vol_case():
    src = (np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6) % 7) - 3
    ref = np.full((4, 5, 6), -1, dtype=np.float32)
    for z in range(4):
        for y in range(5):
            for x in range(0, 6, 2):
                a, k = split(float(src[z, y, x]) - 0.25, x)
                if k > 5:
                    continue
                ref[z, y, x] = a + TAB[z % 3, (x + y) % 4] + collatz(z * 2 + y + 1)
    return 'vol', vol, [np.full((4, 5, 6), -1, dtype=np.float32), src, 0.25], {0: ref}, 0


# ---- an inner loop whose range depends on the outer variable (it runs inside each thread); uint8 in; 600 threads

def tri(out, img):
    n = out.shape[0]
    for i in range(n):
        s = 0
        for j in range(i + 1):
            s += img[j]
        out[i] = s


def tri_case():
    img = (np.arange(600) % 251).astype(np.uint8)
    return 'tri', tri, [np.zeros(600, dtype=np.int32), img], {0: np.cumsum(img.astype(np.int64)).astype(np.int32)}, 0


# ---- pixels: two loops, uint32 colours, a helper that takes an array, `while True`, scalars of both kinds

PAL = np.array([0x101820, 0x2a4d69, 0x4b86b4, 0xadcbe3, 0xe7eff6], dtype=np.uint32)
K = 0.75


def wave(x, y, t):
    return math.sin(x * 0.07 + t) * math.cos(y * 0.05 - t * K)


def column(grid, y, x):
    acc = 0.0
    k = 0
    while True:
        acc += grid[(y + k) % grid.shape[0], x % grid.shape[1]]
        k += 1
        if k == 4:
            break
    return acc


def pixels(fb, grid, t, tint):
    h, w = fb.shape
    n = len(PAL)
    for y in range(h):
        for x in range(w):
            v = wave(x, y, t) * 0.5 + 0.5
            c = PAL[min(int(v * n), n - 1)]
            if column(grid, y, x) > 2.0 and (x ^ y) & 1 == 0:
                c = c | tint
            fb[y, x] = 0xff000000 | c


def pixels_case():
    h, w = 96, 160
    grid = np.random.default_rng(1).random((7, 13), dtype=np.float32)
    ys, xs = np.mgrid[0:h, 0:w]
    t = f32(0.5)
    v = np.sin(xs.astype(f32) * f32(0.07) + t) * np.cos(ys.astype(f32) * f32(0.05) - t * f32(K))
    v = (v * f32(0.5) + f32(0.5)).astype(f32)
    acc = np.zeros((h, w), dtype=f32)
    for k in range(4):
        acc = acc + grid[(ys + k) % 7, xs % 13]
    c = PAL[np.minimum((v * f32(5)).astype(np.int32), 4)]
    c = np.where((acc > 2.0) & (((xs ^ ys) & 1) == 0), c | 0xff0000, c)
    return 'pixels', pixels, [np.zeros((h, w), dtype=np.uint32), grid, 0.5, 0xff0000], \
        {0: (0xff000000 | c).astype(np.uint32)}, 0


def cases():
    return [ints_case(), floats_case(), vol_case(), tri_case(), pixels_case()]


def close(got, ref, tol):
    """Whether got is ref (tol 0) or within tol of it, and the first few elements that are not."""
    got, ref = np.asarray(got), np.asarray(ref)
    if got.shape != ref.shape:
        return False, 'shape %s, expected %s' % (got.shape, ref.shape)
    ok = np.isclose(got, ref, rtol=tol, atol=tol, equal_nan=True) if tol else got == ref
    bad = np.argwhere(~ok)[:4]
    return not len(bad), [(tuple(int(k) for k in b), got[tuple(b)].item(), ref[tuple(b)].item()) for b in bad]


# ---- textures: sampled (filtered between texels and between mip levels, repeat at the edge), an array's layers,
# integer texels loaded, a helper that takes a texture, a storage texture written; on any device. A case of its own:
# its textures are made on the device, texture_case(dev), and what it writes is read back with read()

def texel_sum(t, x, y):
    r, g, b, a = t.load(x, y)
    return r + g + b + a


def tex_shade(img, ids, layers, out, fo):
    w, h = out.size()
    for y in range(h):
        for x in range(w):
            u = (x + 0.5) / w
            v = (y + 0.5) / h
            r, g, b, a = img.sample(u + 0.5 / w, v)        # halfway to the next texel (the last: to the first)
            r1, g1, b1, a1 = img.sample(u, v, 1.5)          # between mip levels 1 and 2
            k = ids.load(x, y)                              # one channel: one value
            lr, lg, lb, la = layers.sample(k % 2, u, v)
            out.store(x, y, r, g1, lb, a)
            fo[y, x, 0] = r
            fo[y, x, 1] = g1
            fo[y, x, 2] = lb
            fo[y, x, 3] = k + texel_sum(ids, x, y) * 0.5 + img.levels() * 1000


def _wrap(i, n, mode):
    return i % n if mode == 'repeat' else min(max(i, 0), n - 1)


def _bilinear(img, u, v, mode):
    h, w = img.shape[:2]
    x, y = u * w - 0.5, v * h - 0.5
    x0, y0 = math.floor(x), math.floor(y)
    fx, fy = x - x0, y - y0
    xs, ys = (_wrap(x0, w, mode), _wrap(x0 + 1, w, mode)), (_wrap(y0, h, mode), _wrap(y0 + 1, h, mode))
    return ((img[ys[0], xs[0]] * (1 - fx) + img[ys[0], xs[1]] * fx) * (1 - fy)
            + (img[ys[1], xs[0]] * (1 - fx) + img[ys[1], xs[1]] * fx) * fy)


def _mips_u8(img):
    out = [img]
    while out[-1].shape[0] > 1:
        p = out[-1].astype(np.float64)
        h, w = p.shape[0] // 2, p.shape[1] // 2
        out.append(np.round(p.reshape(h, 2, w, 2, -1).mean(axis=(1, 3))).astype(np.uint8))
    return out


def texture_case(dev):
    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, (8, 8, 4), dtype=np.uint8)
    ids = rng.integers(0, 1000, (8, 8), dtype=np.uint32)
    layers = rng.random((2, 8, 8, 4)).astype(np.float16)
    w = h = 8
    out = dev.texture(width=w, height=h, format='rgba8unorm', storage=True)
    args = [dev.texture(img, address='repeat'), dev.texture(ids), dev.texture(layers), out,
            np.zeros((h, w, 4), dtype=np.float32)]
    lv = [m.astype(np.float64) / 255 for m in _mips_u8(img)]
    lay = layers.astype(np.float64)
    fo = np.zeros((h, w, 4))
    for y in range(h):
        for x in range(w):
            u, v = (x + 0.5) / w, (y + 0.5) / h
            k = int(ids[y, x])
            c0 = _bilinear(lv[0], u + 0.5 / w, v, 'repeat')
            c1 = _bilinear(lv[1], u, v, 'repeat') * 0.5 + _bilinear(lv[2], u, v, 'repeat') * 0.5
            fo[y, x] = c0[0], c1[1], _bilinear(lay[k % 2], u, v, 'clamp')[2], k + (k + 1) * 0.5 + 4000
    st = np.round(np.clip(np.stack([fo[..., 0], fo[..., 1], fo[..., 2],
                                    np.array([[_bilinear(lv[0], (x + 1.0) / w, (y + 0.5) / h, 'repeat')[3]
                                               for x in range(w)] for y in range(h)])], axis=-1), 0, 1) * 255)
    return 'textures', tex_shade, args, {3: st.astype(np.uint8), 4: fo.astype(np.float32)}, {3: 1, 4: 2e-3}

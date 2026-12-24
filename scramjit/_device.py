"""Device functions: @scram(device=dev) runs a function's top-level loop in parallel on a GPU (WebGPU), or as plain C on
the CPU with the same arithmetic.

    dev = scramjit.device()              # a GPU when there is one, else the CPU

    @scram(device=dev)
    def shade(fb, t):
        h, w = fb.shape
        for y in range(h):               # each (y, x) is one GPU thread
            for x in range(w):
                fb[y, x] = ...

A device function is Python's numbers, arithmetic, control flow, arrays and calls of other functions, and nothing else:
no lists, objects, strings or exceptions. On a device a float is 32 bits and an int is 32 bits and wraps, whatever the
device; that is the one place its results differ from Python's. Integer results are the same on the GPU and on the CPU;
floats can differ in their last bits (a GPU's division and sin are not exactly rounded). Nothing is checked at run
time: an index out of range reads or writes some element of the array, and a division by zero gives 0 (integers) or,
on the CPU, inf/nan (floats).

Textures (dev.texture()) are read with r, g, b, a = tex.sample(u, v, lod) (filtered, through the texture's sampler) or
tex.load(x, y) (a texel), and those made with storage=True are written with out.store(x, y, r, g, b, a); w, h =
tex.size(). On the CPU device the same filtering is done in C.

The function is translated to GPU kernel C (source()) and compiled by cimo: to WGSL for WebGPU, or to machine code or
WebAssembly for the CPU device. The iterations of the last statement, a `for` over range() (and of `for` loops nested
directly in it, up to three), run in parallel, so they must not depend on each other: check_parallel() says how that
is decided.
"""

import ast
import builtins as _builtins
import inspect
import math
import operator
import struct
import textwrap

from ._errors import CompileError

I, F, B = 'int', 'float', 'bool'
_UNSET = object()
_MISSING = object()

# element types: numpy typestr -> (C type, the scalar a load gives, storable)
_ELEM = {'<f4': ('float', F, True), '<i4': ('int', I, True), '<u4': ('unsigned', I, True),
         '|u1': ('unsigned char', I, False), '|i1': ('signed char', I, False), '<u2': ('unsigned short', I, False),
         '<i2': ('short', I, False), '|b1': ('unsigned char', I, False)}
_CT = {I: 'int', F: 'float', B: 'int'}

_MATH1 = {'sin': 'sinf', 'cos': 'cosf', 'tan': 'tanf', 'asin': 'asinf', 'acos': 'acosf', 'atan': 'atanf',
          'sinh': 'sinhf', 'cosh': 'coshf', 'tanh': 'tanhf', 'asinh': 'asinhf', 'acosh': 'acoshf', 'atanh': 'atanhf',
          'exp': 'expf', 'exp2': 'exp2f', 'log2': 'log2f', 'log10': 'log10f', 'sqrt': 'sqrtf', 'fabs': 'fabsf',
          'cbrt': 'cbrtf'}
_MATH2 = {'atan2': 'atan2f', 'pow': 'powf', 'fmod': 'fmodf', 'copysign': 'copysignf'}
_MATHFN = {}
for _n in list(_MATH1) + list(_MATH2) + ['log', 'floor', 'ceil', 'trunc', 'isnan', 'isinf', 'isfinite', 'hypot',
                                         'radians', 'degrees']:
    if hasattr(math, _n):
        _MATHFN[getattr(math, _n)] = _n

PRELUDE = r'''#include <math.h>
#define SJ_ADD(a, b) ((int)((unsigned)(a) + (unsigned)(b)))
#define SJ_SUB(a, b) ((int)((unsigned)(a) - (unsigned)(b)))
#define SJ_MUL(a, b) ((int)((unsigned)(a) * (unsigned)(b)))
#define SJ_NEG(a) ((int)(0u - (unsigned)(a)))
#define SJ_SHL(a, b) ((int)((unsigned)(a) << ((b) & 31)))
#define SJ_SHR(a, b) ((a) >> ((b) & 31))
static int sj_idiv(int a, int b) {
    if (b == 0) return 0;
    if (b == -1) return SJ_NEG(a);
    int q = a / b;
    if (a % b != 0 && ((a < 0) != (b < 0))) q -= 1;
    return q;
}
static int sj_imod(int a, int b) {
    if (b == 0 || b == -1) return 0;
    int r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) r += b;
    return r;
}
static float sj_fmod(float a, float b) {
    float r = fmodf(a, b);
    if (r != 0.0f && ((r < 0.0f) != (b < 0.0f))) r += b;
    return r;
}
static int sj_f2i(float x) {
    if (x != x) return 0;
    if (x >= 2147483648.0f) return 2147483647;
    if (x <= -2147483648.0f) return -2147483647 - 1;
    return (int)x;
}
static int sj_ipow(int a, int n) {
    int r = 1;
    while (n > 0) { if (n & 1) r = SJ_MUL(r, a); a = SJ_MUL(a, a); n >>= 1; }
    return r;
}
'''
# an index on the CPU is clamped into the array: a kernel must not be able to touch other memory. On a GPU the
# shader compiler's own bounds handling does that.
PRELUDE_CPU = PRELUDE + r'''static int sj_ix(int i, int n) { return i < 0 ? 0 : i >= n ? n - 1 : i; }
#define SJ_IX(i, n) sj_ix(i, n)
'''
PRELUDE_GPU = '#include <cimo/gpu.h>\n' + PRELUDE + '#define SJ_IX(i, n) (i)\n'
# textures on the CPU (DeviceTexture._pack): the texels of every level, four channels each (those a format lacks are
# 0, 0 and 1 for alpha, as a GPU reads them), floats as a kernel reads them; and a header h: width, height, layers,
# levels, filter and mipmap filter (1 linear), address mode u and v (0 clamp, 1 repeat, 2 mirror), channels, how a
# store rounds (1 unorm8, 2 snorm8), then from h[16] each level's (offset, width, height). What WebGPU leaves to the
# GPU (a load outside the texture, a layer out of range) is clamped here; a store outside it is dropped.
PRELUDE_CPU_TEX = r'''static int sj_twrap(int i, int n, int m) {
    if (m == 1) { i %= n; return i < 0 ? i + n : i; }
    if (m == 2) { int p = i % (2 * n); if (p < 0) p += 2 * n; return p < n ? p : 2 * n - 1 - p; }
    return i < 0 ? 0 : i >= n ? n - 1 : i;
}
static int sj_tclamp(int i, int n) { return i < 0 ? 0 : i >= n ? n - 1 : i; }
static float sj_tcoord(float x) {
    return x != x ? 0.0f : x < -16777216.0f ? -16777216.0f : x > 16777216.0f ? 16777216.0f : x;
}
static void sj_tex_level(const float *d, const int *h, int l, int layer, float u, float v, float wt, float *o) {
    int w = h[17 + 3 * l], hh = h[18 + 3 * l], mu = h[6], mv = h[7];
    const float *base = d + h[16 + 3 * l] + layer * w * hh * 4;
    if (h[4] == 0) {
        const float *p = base + (sj_twrap((int)floorf(sj_tcoord(u * w)), w, mu)
                                 + sj_twrap((int)floorf(sj_tcoord(v * hh)), hh, mv) * w) * 4;
        for (int k = 0; k < 4; k++) o[k] += wt * p[k];
        return;
    }
    float x = sj_tcoord(u * w - 0.5f), y = sj_tcoord(v * hh - 0.5f), x0 = floorf(x), y0 = floorf(y);
    float fx = x - x0, fy = y - y0;
    int xa = sj_twrap((int)x0, w, mu), xb = sj_twrap((int)x0 + 1, w, mu);
    int ya = sj_twrap((int)y0, hh, mv) * w, yb = sj_twrap((int)y0 + 1, hh, mv) * w;
    const float *p00 = base + (ya + xa) * 4, *p01 = base + (ya + xb) * 4;
    const float *p10 = base + (yb + xa) * 4, *p11 = base + (yb + xb) * 4;
    for (int k = 0; k < 4; k++)
        o[k] += wt * ((p00[k] * (1.0f - fx) + p01[k] * fx) * (1.0f - fy) + (p10[k] * (1.0f - fx) + p11[k] * fx) * fy);
}
static void sj_tex_sample(const float *d, const int *h, int layer, float u, float v, float lod, float *o) {
    int n = h[3];
    o[0] = o[1] = o[2] = o[3] = 0.0f;
    layer = sj_tclamp(layer, h[2]);
    if (!(lod > 0.0f)) lod = 0.0f;
    if (lod > (float)(n - 1)) lod = (float)(n - 1);
    if (h[5] == 0) { sj_tex_level(d, h, (int)floorf(lod + 0.5f), layer, u, v, 1.0f, o); return; }
    int l0 = (int)floorf(lod);
    float f = lod - (float)l0;
    sj_tex_level(d, h, l0, layer, u, v, 1.0f - f, o);
    if (f > 0.0f) sj_tex_level(d, h, l0 + 1, layer, u, v, f, o);
}
#define SJ_TEXLOAD(name, T) static void name(const T *d, const int *h, int layer, int x, int y, int l, T *o) { \
    l = sj_tclamp(l, h[3]); \
    int w = h[17 + 3 * l], hh = h[18 + 3 * l]; \
    const T *p = d + h[16 + 3 * l] + ((sj_tclamp(layer, h[2]) * hh + sj_tclamp(y, hh)) * w + sj_tclamp(x, w)) * 4; \
    o[0] = p[0]; o[1] = p[1]; o[2] = p[2]; o[3] = p[3]; }
SJ_TEXLOAD(sj_tex_load, float)
SJ_TEXLOAD(sj_tex_loadu, unsigned)
SJ_TEXLOAD(sj_tex_loadi, int)
static float sj_tq(float v, int q) {
    if (q == 1) { v = v != v ? 0.0f : v < 0.0f ? 0.0f : v > 1.0f ? 1.0f : v; return rintf(v * 255.0f) / 255.0f; }
    if (q == 2) { v = v != v ? 0.0f : v < -1.0f ? -1.0f : v > 1.0f ? 1.0f : v; return rintf(v * 127.0f) / 127.0f; }
    return v;
}
static void sj_tex_store(float *d, const int *h, int x, int y, float r, float g, float b, float a) {
    if (x < 0 || y < 0 || x >= h[0] || y >= h[1]) return;
    float *p = d + h[16] + (y * h[0] + x) * 4;
    int c = h[8], q = h[9];
    p[0] = sj_tq(r, q); p[1] = c > 1 ? sj_tq(g, q) : 0.0f; p[2] = c > 2 ? sj_tq(b, q) : 0.0f;
    p[3] = c > 3 ? sj_tq(a, q) : 1.0f;
}
#define SJ_TEXSTORE(name, T) static void name(T *d, const int *h, int x, int y, T r, T g, T b, T a) { \
    if (x < 0 || y < 0 || x >= h[0] || y >= h[1]) return; \
    T *p = d + h[16] + (y * h[0] + x) * 4; \
    int c = h[8]; \
    p[0] = r; p[1] = c > 1 ? g : 0; p[2] = c > 2 ? b : 0; p[3] = c > 3 ? a : 1; }
SJ_TEXSTORE(sj_tex_storeu, unsigned)
SJ_TEXSTORE(sj_tex_storei, int)
'''


class _Bad(Exception):
    def __init__(self, node, msg):
        super().__init__(msg)
        self.node, self.msg = node, msg


class Arr:
    """An array's type: element type and dimensions; dims and cname for a module-level constant."""
    __slots__ = ('dtype', 'ndim', 'dims', 'cname')

    def __init__(self, dtype, ndim, dims=None, cname=None):
        self.dtype, self.ndim, self.dims, self.cname = dtype, ndim, dims, cname

    def _key(self):
        return (self.dtype, self.ndim, self.dims, self.cname)

    def __eq__(self, o):
        return isinstance(o, Arr) and self._key() == o._key()

    def __hash__(self):
        return hash(self._key())

    def __repr__(self):
        return '%s[%s]' % ({'<f4': 'float32', '<i4': 'int32', '<u4': 'uint32'}.get(self.dtype, self.dtype),
                           ', '.join(':' * self.ndim))


class Tex:
    """A texture's type: its format, array (of layers) and storage (made with storage=True, so a function can write
    it). Whether a function writes it or reads it is the function's: it calls store(), or sample() and load()."""
    __slots__ = ('format', 'array', 'storage')

    def __init__(self, format, array, storage):
        self.format, self.array, self.storage = format, bool(array), bool(storage)

    @property
    def ct(self):
        """The channel type: 'f' floats, 'u' or 'i' integers."""
        return _texformats()[self.format][0]

    @property
    def channels(self):
        return _texformats()[self.format][1]

    def _key(self):
        return (self.format, self.array, self.storage)

    def __eq__(self, o):
        return isinstance(o, Tex) and self._key() == o._key()

    def __hash__(self):
        return hash(self._key())

    def __repr__(self):
        return 'texture%s<%s>%s' % ('2d_array' if self.array else '2d', self.format,
                                     ' (storage)' if self.storage else '')


def _texformats():
    from cimo.gpu import webgpu
    return webgpu.TEXTURE_FORMATS


_TEXMETHODS = ('sample', 'load', 'store', 'size', 'levels')
_CTEX = {'f': 'float', 'u': 'unsigned', 'i': 'int'}


def _join(a, b):
    """The type of a variable that is given both a and b, or None when there is none."""
    if a is None or a is _UNSET:
        return b
    if a == b:
        return a
    if a in (I, F, B) and b in (I, F, B):
        return F if F in (a, b) else I
    if isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b):
        t = tuple(_join(x, y) for x, y in zip(a, b))
        return None if None in t else t
    return None


def _flit(v):
    """A C float constant with exactly the value v rounds to as a float32."""
    try:
        f = struct.unpack('<f', struct.pack('<f', v))[0]
    except OverflowError:
        f = math.inf if v > 0 else -math.inf
    if f != f:
        return '(0.0f / 0.0f)'
    if math.isinf(f):
        return '(1.0f / 0.0f)' if f > 0 else '(-1.0f / 0.0f)'
    s = f.hex() + 'f'
    return '(%s)' % s if s[0] == '-' else s


def _ilit(v):
    if not -(1 << 31) <= v < (1 << 32):
        return None
    if v >= 1 << 31:
        return '((int)%du)' % v
    if v == -(1 << 31):
        return '(-2147483647 - 1)'
    return str(v) if v >= 0 else '(%d)' % v


def _pyfunc(f):
    """The Python function behind f: itself, or what a @scram wrapper holds."""
    for _ in range(4):
        if inspect.isfunction(f):
            return f
        g = getattr(f, '_fn', None) or getattr(f, '__wrapped__', None)
        if g is None:
            return None
        f = g
    return None


def _isrange(n):
    return (isinstance(n, ast.For) and isinstance(n.iter, ast.Call) and isinstance(n.iter.func, ast.Name)
            and n.iter.func.id == 'range' and not n.iter.keywords and 1 <= len(n.iter.args) <= 3)


class _Unit:
    """One device function and the functions it calls, for one target ('gpu' or 'cpu')."""

    def __init__(self, target):
        self.target = target
        self.helpers = {}
        self.order = []
        self.tables = {}
        self.tablesrc = []
        self.stack = []
        self.textures = False  # a function takes a texture: the CPU's texture functions go in

    def table(self, a, node):
        hit = self.tables.get(id(a))
        if hit is not None:
            return hit[1]
        ai = a.__array_interface__
        ts, shape = ai['typestr'], tuple(ai['shape'])
        if ts not in _ELEM:
            raise _Bad(node, 'a module-level %s array: a device has 32-bit numbers (use float32, int32 or uint32)' % ts)
        n = 1
        for d in shape:
            n *= d
        if not shape or n == 0 or n > 65536:
            raise _Bad(node, 'a module-level array of %d elements cannot be a constant of the kernel (1 to 65536): '
                             'pass it as an argument' % n)
        flat = a.reshape(-1).tolist()
        ct = _ELEM[ts][0]
        vals = ', '.join(_flit(v) if ts == '<f4' else ('%du' % (v & 0xffffffff) if ts == '<u4' else str(int(v)))
                         for v in flat)
        t = Arr(ts, len(shape), shape, 'g_tab%d' % len(self.tables))
        self.tablesrc.append('static const %s %s[%d] = {%s};' % (ct, t.cname, n, vals))
        self.tables[id(a)] = (a, t)  # keeps a alive, so its id stays its own
        return t

    def source(self, kernel):
        used = [h for h in self.order if h.used]
        cpu = PRELUDE_CPU + (PRELUDE_CPU_TEX if self.textures else '')
        return '\n'.join([PRELUDE_GPU if self.target == 'gpu' else cpu] + self.tablesrc
                         + [h.text for h in used] + [kernel.text]) + '\n'


class _Fn:
    """One Python function translated to C for one set of argument types."""

    def __init__(self, unit, pyfn, argtypes, kernel=False, cname='sj_kernel'):
        self.unit, self.pyfn, self.kernel, self.cname = unit, pyfn, kernel, cname
        self.used = False
        self.ret = _UNSET
        try:
            src = textwrap.dedent(inspect.getsource(pyfn))
            tree = ast.parse(src)
        except (OSError, TypeError, SyntaxError):
            raise CompileError('%s: the source code is not available' % getattr(pyfn, '__qualname__', pyfn)) from None
        self.node = next((n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
        if not isinstance(self.node, ast.FunctionDef):
            raise CompileError('%s: not a plain function' % pyfn.__qualname__)
        self.src = src.splitlines()
        self.line0 = pyfn.__code__.co_firstlineno
        try:
            a = self.node.args
            if a.vararg or a.kwarg or a.kwonlyargs:
                raise _Bad(self.node, '*args, **kwargs and keyword-only parameters are not supported in a device '
                                      'function')
            if pyfn.__closure__:
                raise _Bad(self.node, 'it reads variables of an enclosing function (a closure): define it at module '
                                      'level')
            self.params = [x.arg for x in a.posonlyargs + a.args]
            if len(self.params) != len(argtypes):
                raise _Bad(self.node, 'takes %d arguments, %d given (defaults are not used on a device)'
                           % (len(self.params), len(argtypes)))
            self.vars = dict(zip(self.params, argtypes))
            self.entry = dict(self.vars)
            self.locals = set(self.params)
            for n in ast.walk(self.node):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    self.locals.add(n.id)
            self.written = set()
            self.texwritten = {c.func.value.id for c in ast.walk(self.node) if isinstance(c, ast.Call)
                               and isinstance(c.func, ast.Attribute) and c.func.attr == 'store'
                               and isinstance(c.func.value, ast.Name) and isinstance(self.vars.get(c.func.value.id),
                                                                                     Tex)}
            body = list(self.node.body)
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                body = body[1:]
            self.body = body
            if kernel:
                self.shape_kernel()
            for _ in range(12):  # types to a fixed point: a variable given an int, then a float, is a float
                self.changed = False
                self.run(False)
                if not self.changed:
                    break
            else:
                raise _Bad(self.node, 'its types do not settle')
            self.run(True)
        except _Bad as e:
            raise CompileError(self.where(e.node, e.msg)) from None

    def where(self, node, msg):
        ln = getattr(node, 'lineno', None)
        name = self.pyfn.__qualname__
        if ln is None:
            return '%s: %s' % (name, msg)
        line = self.src[ln - 1].strip() if 0 < ln <= len(self.src) else ''
        return '%s, line %d: %s\n    %s' % (name, self.line0 + ln - 1, msg, line)

    # ---- the kernel's shape: setup statements, then the parallel loops

    def shape_kernel(self):
        body = list(self.body)
        if body and isinstance(body[-1], ast.Return) and body[-1].value is None:
            body.pop()
        if not body or not _isrange(body[-1]):
            raise _Bad(body[-1] if body else self.node,
                       'a device function ends with a `for ... in range(...)` loop: its iterations are what runs in '
                       'parallel')
        self.setup, self.loops, self.prefix = body[:-1], [body[-1]], []
        for s in self.setup:
            for n in ast.walk(s):
                if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) or self.texstore(n):
                    raise _Bad(n, 'a store into an array before the parallel loop: every thread would do it; move it '
                                  'into the loop or do it before the call')
        while len(self.loops) < 3:  # a loop directly inside becomes another dimension of the grid
            lp = self.loops[-1]
            inner = lp.body[-1]
            if lp.orelse or not _isrange(inner) or inner.orelse:
                break
            pre = lp.body[:-1]
            assigned = {lp.target.id if isinstance(lp.target, ast.Name) else None}
            for l2, p2 in zip(self.loops, self.prefix):
                assigned.add(l2.target.id if isinstance(l2.target, ast.Name) else None)
            simple = True
            for s in pre:
                for n in ast.walk(s):
                    if isinstance(n, (ast.Break, ast.Continue, ast.Return)) or \
                            (isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store)):
                        simple = False
                    elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                        assigned.add(n.id)
            used = {n.id for a in inner.iter.args for n in ast.walk(a) if isinstance(n, ast.Name)}
            if not simple or used & assigned:
                break  # the inner loop's range depends on the outer iteration: it runs inside each thread
            self.prefix.append(pre)
            self.loops.append(inner)
        for lp in self.loops:
            if lp.orelse:
                raise _Bad(lp, 'for ... else is not supported on the parallel loop')
            if not isinstance(lp.target, ast.Name):
                raise _Bad(lp, 'the loop variable must be a name')
        self.inner = self.loops[-1].body
        self.check_parallel()

    def texstore(self, n):
        """Whether n is tex.store(...) of a texture."""
        return (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == 'store'
                and isinstance(n.func.value, ast.Name) and n.func.value.id in self.texwritten)

    def check_parallel(self):
        """The iterations must not depend on each other. What is accepted, conservatively:
        - a store into an array indexes it with every parallel loop variable, each alone in one position, the same
          positions at every store to that array: so no two iterations store to one element (and so for the x, y of
          a texture's store());
        - an array that is stored to is read only at such an index too (an iteration reads what it alone writes);
        - a variable assigned in the loop is assigned before it is read in the same iteration (nothing is carried
          from one iteration to the next: no running sums);
        - the loop variables are not assigned, and there is no break or return out of the loop."""
        pv = [lp.target.id for lp in self.loops]
        region = [s for pre in self.prefix for s in pre] + list(self.inner)
        own = {}

        def pattern(sub):
            ix = sub.slice.elts if isinstance(sub.slice, ast.Tuple) else [sub.slice]
            return positions(ix)

        def positions(ix):
            pos = {}
            for k, e in enumerate(ix):
                if isinstance(e, ast.Name) and e.id in pv and e.id not in pos:
                    pos[e.id] = k
            return tuple(pos.get(v) for v in pv)

        for s in region:
            for n in ast.walk(s):
                if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name):
                    p = pattern(n)
                    if None in p:
                        raise _Bad(n, 'a store that two iterations could make to the same element: index %s with %s '
                                      '(each loop variable alone in one position)'
                                   % (n.value.id, ' and '.join(pv)))
                    if own.setdefault(n.value.id, p) != p:
                        raise _Bad(n, '%s is stored to with the loop variables in different positions' % n.value.id)
                elif self.texstore(n):
                    name = n.func.value.id
                    p = positions(n.args[:2])
                    if None in p:
                        raise _Bad(n, 'a store that two iterations could make to the same texel: give %s.store() x and '
                                      'y made of %s (each loop variable alone in one of them)'
                                   % (name, ' and '.join(pv)))
                    if own.setdefault(name, p) != p:
                        raise _Bad(n, '%s is stored to with the loop variables in different positions' % name)
                elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id in pv:
                    raise _Bad(n, 'the loop variable %s is assigned in the loop' % n.id)
        for s in region:
            for n in ast.walk(s):
                if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Load) and isinstance(n.value, ast.Name) \
                        and n.value.id in own and pattern(n) != own[n.value.id]:
                    raise _Bad(n, '%s is stored to by other iterations: an iteration can read only its own element '
                                  '(%s[%s]); read from a second array instead'
                               % (n.value.id, n.value.id, ', '.join(pv)))
                elif isinstance(n, ast.Call):
                    for a in n.args:
                        if isinstance(a, ast.Name) and a.id in own:
                            raise _Bad(n, '%s is stored to in the loop and passed to a function, which could read '
                                          'what other iterations write' % a.id)
        # a variable assigned in the loop must be assigned before it is read, in the same iteration
        inloop = {n.id for s in region for n in ast.walk(s) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}

        def reads(e, have):
            for n in ast.walk(e):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in inloop and n.id not in have:
                    raise _Bad(n, '%s carries a value from one iteration to the next (it is read before this '
                                  'iteration assigns it): iterations run in parallel, so a running total needs its '
                                  'own loop inside one iteration' % n.id)

        def targets(t, have):
            if isinstance(t, ast.Name):
                have.add(t.id)
            elif isinstance(t, (ast.Tuple, ast.List)):
                for e in t.elts:
                    targets(e, have)
            else:
                reads(t, have)

        def flow(stmts, have):
            have = set(have)
            for s in stmts:
                if isinstance(s, ast.Assign):
                    reads(s.value, have)
                    for t in s.targets:
                        targets(t, have)
                elif isinstance(s, ast.AugAssign):
                    reads(s.value, have)
                    reads(s.target, have) if not isinstance(s.target, ast.Name) else reads(
                        ast.Name(id=s.target.id, ctx=ast.Load(), lineno=s.lineno), have)
                elif isinstance(s, ast.AnnAssign):
                    if s.value is not None:
                        reads(s.value, have)
                        targets(s.target, have)
                elif isinstance(s, ast.If):
                    reads(s.test, have)
                    have = flow(s.body, have) & flow(s.orelse, have)
                elif isinstance(s, ast.While):
                    reads(s.test, have)
                    flow(s.body, have)
                elif isinstance(s, ast.For):
                    reads(s.iter, have)
                    h2 = set(have)
                    targets(s.target, h2)
                    flow(s.body, h2)
                else:
                    reads(s, have)
            return have

        have = set(pv)
        for d, pre in enumerate(self.prefix):
            have = flow(pre, have)
        flow(self.inner, have)

    # ---- one pass over the function: types (emit False), then C (emit True)

    def run(self, emit):
        self.emit = emit
        self.out = []
        self.depth = 1
        self.ntmp = 0
        self.tmps = []
        self.arrtmps = []
        self.loopstack = []
        if self.kernel:
            self.run_kernel()
        else:
            self.block(self.body)
            if self.ret is _UNSET:
                self.ret = None
            if self.ret is not None and not self.ends(self.body):
                raise _Bad(self.node, 'it returns a value on some paths and nothing on others')
        if emit:
            self.finish()

    def w(self, s):
        if self.emit:
            self.out.append('    ' * self.depth + s)

    def tmp(self, t):
        self.ntmp += 1
        name = 'sj_t%d' % self.ntmp
        self.tmps.append((name, t))
        return name

    def finish(self):
        decl = []
        for name in sorted(self.vars):
            t = self.vars[name]
            if name not in self.params and t in (I, F, B):
                decl.append('    %s v_%s = 0;' % (_CT[t], name))
        for name, t in self.tmps:
            decl.append('    %s %s = 0;' % (_CT[t], name))
        for name, ct in self.arrtmps:
            decl.append('    %s %s[4];' % (ct, name))
        ps = []
        for p in self.params:
            t = self.entry[p]
            if isinstance(t, Tex):
                ps.append(self.texparam(p, t))
            elif isinstance(t, Arr):
                const = '' if p in self.written else 'const '
                ps.append('%s%s *v_%s' % (const, _ELEM[t.dtype][0], p))
                ps += ['int v_%s__n%d' % (p, k) for k in range(t.ndim)]
            else:
                ps.append('%s p_%s' % (_CT[t], p))
                decl.insert(0, '    %s v_%s = p_%s;' % (_CT[self.vars[p]], p, p))
        if self.kernel:
            head = ('__gpu_kernel void' if self.unit.target == 'gpu' else 'void') + ' %s(%s)' % (
                self.cname, ', '.join(ps) or 'void')
        else:
            if isinstance(self.ret, tuple):
                ps += ['%s *sj_r%d' % (_CT[t], k) for k, t in enumerate(self.ret)]
                rt = 'void'
            else:
                rt = 'void' if self.ret is None else _CT[self.ret]
            head = 'static %s %s(%s)' % (rt, self.cname, ', '.join(ps) or 'void')
        self.text = '\n'.join([head + ' {'] + decl + self.out + ['}'])

    def texparam(self, p, t):
        written = p in self.texwritten
        if self.unit.target == 'gpu':
            if written:
                return 'gpu_storage2d_%s v_%s' % (t.format, p)
            return 'gpu_%stexture2d%s v_%s' % ({'f': '', 'u': 'u', 'i': 'i'}[t.ct], '_array' if t.array else '', p)
        self.unit.textures = True
        return '%s%s *v_%s, const int *v_%s__h' % ('' if written else 'const ', _CTEX[t.ct], p, p)

    def setvar(self, name, t, node):
        old = self.vars.get(name)
        if isinstance(old, Tex) or isinstance(t, Tex):
            raise _Bad(node, '%s is a texture: a texture variable cannot be assigned in a device function' % name)
        if isinstance(old, Arr) or isinstance(t, Arr) or isinstance(t, tuple):
            if isinstance(t, tuple):
                raise _Bad(node, 'several values must be unpacked into names: a, b = ...')
            raise _Bad(node, '%s is an array: an array variable cannot be assigned in a device function' % name)
        new = _join(old, t)
        if new is None:
            raise _Bad(node, '%s is given values of types that do not unify' % name)
        if new != old:
            self.vars[name] = new
            self.changed = True
        return new

    def conv(self, code, src, dst):
        if src == dst or dst is None or (src in (I, B) and dst in (I, B)):
            return code
        if dst == F:
            return '((float)(%s))' % code
        if dst in (I, B) and src == F:
            return 'sj_f2i(%s)' % code
        raise AssertionError((src, dst))

    def truth(self, code, t, node):
        if t == B:
            return code
        if t == I:
            return '((%s) != 0)' % code
        if t == F:
            return '((%s) != 0.0f)' % code
        raise _Bad(node, 'this is not a number or a comparison')

    @staticmethod
    def ends(stmts):
        if not stmts:
            return False
        s = stmts[-1]
        if isinstance(s, ast.Return):
            return True
        if isinstance(s, ast.If):
            return _Fn.ends(s.body) and _Fn.ends(s.orelse)
        if isinstance(s, ast.While) and isinstance(s.test, ast.Constant) and s.test.value is True:
            return not any(isinstance(n, ast.Break) for n in ast.walk(s))
        return False

    # ---- the kernel

    def run_kernel(self):
        gpu = self.unit.target == 'gpu'
        self.block(self.setup)
        nd = len(self.loops)
        steps = []
        for d, lp in enumerate(self.loops):
            a, b, s, lit = self.range_args(lp)
            self.w('int sj_a%d = %s, sj_b%d = %s, sj_s%d = %s;' % (d, a, d, b, d, s))
            steps.append(lit)
        for d, lp in enumerate(self.loops):
            v = lp.target.id
            self.setvar(v, I, lp)
            lit = steps[d]
            if lit is not None:
                cond = 'v_%s %s sj_b%d' % (v, '<' if lit > 0 else '>', d)
            else:
                cond = '(sj_s%d > 0 ? v_%s < sj_b%d : v_%s > sj_b%d)' % (d, v, d, v, d)
            if gpu:
                if nd == 1:
                    tid = '(gpu_block_id(1) * gpu_grid_dim(0) + gpu_block_id(0)) * gpu_block_dim(0) + gpu_thread_id(0)'
                else:
                    ax = nd - 1 - d
                    tid = 'gpu_block_id(%d) * gpu_block_dim(%d) + gpu_thread_id(%d)' % (ax, ax, ax)
                self.w('v_%s = SJ_ADD(sj_a%d, SJ_MUL(%s, sj_s%d));' % (v, d, tid, d))
                self.w('if (!(%s)) return;' % cond)
            else:
                self.w('for (int sj_k%d = sj_a%d; ; sj_k%d = SJ_ADD(sj_k%d, sj_s%d)) {' % (d, d, d, d, d))
                self.depth += 1
                self.w('v_%s = sj_k%d;' % (v, d))
                self.w('if (!(%s)) break;' % cond)
            if d < nd - 1:
                self.block(self.prefix[d])
        self.loopstack.append('par')
        self.block(self.inner)
        self.loopstack.pop()
        if not gpu:
            for d in range(nd):
                self.depth -= 1
                self.w('}')

    def range_args(self, lp):
        """(start, stop, step) of a for's range as C, and the step's value when it is a literal."""
        args = lp.iter.args
        vals = []
        for a in args:
            c, t = self.ex(a)
            if t not in (I, B):
                raise _Bad(a, 'range() takes integers')
            vals.append(c)
        lit = 1
        if len(args) == 3:
            try:
                lit = ast.literal_eval(args[2])
            except (ValueError, SyntaxError):
                lit = None
            if lit is not None and (not isinstance(lit, int) or isinstance(lit, bool) or lit == 0):
                raise _Bad(args[2], 'range() step must be a non-zero integer')
        if len(vals) == 1:
            return '0', vals[0], '1', 1
        if len(vals) == 2:
            return vals[0], vals[1], '1', 1
        return vals[0], vals[1], vals[2], lit

    # ---- statements

    def block(self, stmts):
        for s in stmts:
            m = getattr(self, 'st_' + type(s).__name__, None)
            if m is None:
                raise _Bad(s, '`%s` is not supported in a device function'
                           % type(s).__name__.lower().replace('functiondef', 'def'))
            m(s)

    def st_Pass(self, n):
        pass

    def st_Expr(self, n):
        if isinstance(n.value, ast.Constant):
            return
        if not isinstance(n.value, ast.Call):
            raise _Bad(n, 'an expression whose value is not used')
        c, t = self.call(n.value, stmt=True)
        if c:
            self.w('%s;' % c)

    def st_Assign(self, n):
        if len(n.targets) == 1 and isinstance(n.targets[0], (ast.Tuple, ast.List)):
            self.unpack(n.targets[0], n.value, n)
            return
        c, t = self.ex(n.value)
        if len(n.targets) > 1:
            x = self.tmp(t if t in (I, F, B) else I)
            self.w('%s = %s;' % (x, c))
            c = x
        for tg in n.targets:
            self.assign(tg, c, t, n)

    def assign(self, tg, c, t, n):
        if t is None:
            raise _Bad(n, 'this call returns nothing to assign')
        if isinstance(tg, ast.Name):
            vt = self.setvar(tg.id, t, n)
            self.w('v_%s = %s;' % (tg.id, self.conv(c, t, vt)))
        elif isinstance(tg, ast.Subscript):
            self.store(tg, c, t)
        else:
            raise _Bad(tg, 'this cannot be assigned to in a device function')

    def unpack(self, tg, value, n):
        names = tg.elts
        if isinstance(value, (ast.Tuple, ast.List)):
            if len(value.elts) != len(names):
                raise _Bad(n, 'unpacking %d values into %d names' % (len(value.elts), len(names)))
            vals = [self.ex(e) for e in value.elts]
        elif isinstance(value, ast.Attribute) and value.attr == 'shape':
            a, t = self.array(value.value)
            if t.ndim != len(names):
                raise _Bad(n, 'the array has %d dimensions, unpacked into %d names' % (t.ndim, len(names)))
            vals = [(self.dim(a, t, k), I) for k in range(t.ndim)]
        elif isinstance(value, ast.Call):
            vals = self.call(value, several=True)
            if len(vals) != len(names):
                raise _Bad(n, 'unpacking %d values into %d names' % (len(vals), len(names)))
        else:
            raise _Bad(n, 'only a tuple, a call or an array\'s shape can be unpacked')
        if isinstance(value, (ast.Tuple, ast.List)) and len(vals) > 1:  # all the values first: a, b = b, a
            held = []
            for c, t in vals:
                if t not in (I, F, B):
                    raise _Bad(n, 'only numbers can be unpacked')
                x = self.tmp(t)
                self.w('%s = %s;' % (x, c))
                held.append((x, t))
            vals = held
        for tg1, (c, t) in zip(names, vals):
            self.assign(tg1, c, t, n)

    def st_AnnAssign(self, n):
        want = {'float': F, 'int': I, 'bool': B}.get(n.annotation.id) if isinstance(n.annotation, ast.Name) else None
        if not isinstance(n.target, ast.Name):
            raise _Bad(n, 'an annotation on something that is not a name')
        if want is not None:
            self.setvar(n.target.id, want, n)
        if n.value is not None:
            c, t = self.ex(n.value)
            if want in (I, B) and t == F:
                raise _Bad(n, 'a float assigned to a name annotated int: write int(...)')
            self.assign(n.target, c, t, n)

    def st_AugAssign(self, n):
        if isinstance(n.target, ast.Name):
            load = ast.copy_location(ast.Name(id=n.target.id, ctx=ast.Load()), n.target)
            c, t = self.ex(ast.copy_location(ast.BinOp(left=load, op=n.op, right=n.value), n))
            self.assign(n.target, c, t, n)
        elif isinstance(n.target, ast.Subscript):
            a, t, ix = self.index(n.target, hold=True)
            ev = self.loadcode(a, t, ix)
            c, vt = self.binop(n.op, ev, (self.ex(n.value)), n)
            self.storecode(n.target, a, t, ix, c, vt)
        else:
            raise _Bad(n, 'this cannot be assigned to in a device function')

    def st_If(self, n):
        c, t = self.ex(n.test)
        self.w('if (%s) {' % self.truth(c, t, n.test))
        self.depth += 1
        self.block(n.body)
        self.depth -= 1
        while len(n.orelse) == 1 and isinstance(n.orelse[0], ast.If):
            n = n.orelse[0]
            c, t = self.ex(n.test)
            self.w('} else if (%s) {' % self.truth(c, t, n.test))
            self.depth += 1
            self.block(n.body)
            self.depth -= 1
        if n.orelse:
            self.w('} else {')
            self.depth += 1
            self.block(n.orelse)
            self.depth -= 1
        self.w('}')

    def st_While(self, n):
        if n.orelse:
            raise _Bad(n, 'while ... else is not supported in a device function')
        if isinstance(n.test, ast.Constant) and n.test.value is True:
            self.w('for (;;) {')
        else:
            c, t = self.ex(n.test)
            self.w('while (%s) {' % self.truth(c, t, n.test))
        self.depth += 1
        self.loopstack.append('seq')
        self.block(n.body)
        self.loopstack.pop()
        self.depth -= 1
        self.w('}')

    def st_For(self, n):
        if not _isrange(n):
            raise _Bad(n, 'a for loop in a device function is over range(...)')
        if n.orelse:
            raise _Bad(n, 'for ... else is not supported in a device function')
        if not isinstance(n.target, ast.Name):
            raise _Bad(n, 'the loop variable must be a name')
        a, b, s, lit = self.range_args(n)
        ka, kb, ks, k = self.tmp(I), self.tmp(I), self.tmp(I), self.tmp(I)
        self.w('%s = %s; %s = %s; %s = %s;' % (ka, a, kb, b, ks, s))
        cond = ('%s %s %s' % (k, '<' if lit > 0 else '>', kb)) if lit is not None else \
            '(%s > 0 ? %s < %s : %s > %s)' % (ks, k, kb, k, kb)
        self.setvar(n.target.id, I, n)
        self.w('for (%s = %s; %s; %s = SJ_ADD(%s, %s)) {' % (k, ka, cond, k, k, ks))
        self.depth += 1
        self.w('v_%s = %s;' % (n.target.id, self.conv(k, I, self.vars[n.target.id])))
        self.loopstack.append('seq')
        self.block(n.body)
        self.loopstack.pop()
        self.depth -= 1
        self.w('}')

    def st_Break(self, n):
        if not self.loopstack:
            raise _Bad(n, 'break outside a loop')
        if self.loopstack[-1] == 'par':
            raise _Bad(n, 'break out of the parallel loop: its iterations run at once, so none is first; use '
                          '`continue` to end one iteration')
        self.w('break;')

    def st_Continue(self, n):
        if not self.loopstack:
            raise _Bad(n, 'continue outside a loop')
        if self.loopstack[-1] == 'par' and self.unit.target == 'gpu':
            self.w('return;')
        else:
            self.w('continue;')

    def st_Return(self, n):
        if self.kernel:
            if n.value is not None and not (isinstance(n.value, ast.Constant) and n.value.value is None):
                raise _Bad(n, 'a device function returns nothing: it stores its results into arrays')
            if self.loopstack:
                raise _Bad(n, 'return inside the parallel loop: use `continue` to end one iteration')
            self.w('return;')
            return
        if n.value is None or (isinstance(n.value, ast.Constant) and n.value.value is None):
            t = None
        elif isinstance(n.value, ast.Tuple):
            vals = [self.ex(e) for e in n.value.elts]
            if any(t not in (I, F, B) for _, t in vals):
                raise _Bad(n, 'a function returns numbers')
            t = tuple(t for _, t in vals)
        else:
            c, t = self.ex(n.value)
            if t not in (I, F, B):
                raise _Bad(n, 'a function returns numbers')
        if self.ret is _UNSET:
            self.ret = t
            self.changed = True
        elif (t is None) != (self.ret is None):
            raise _Bad(n, 'it returns a value on some paths and nothing on others')
        elif t is not None:
            new = _join(self.ret, t)
            if new is None:
                raise _Bad(n, 'its return values do not have one type')
            if new != self.ret:
                self.ret = new
                self.changed = True
        if t is None:
            self.w('return;')
        elif isinstance(t, tuple):
            for k, ((c, vt), rt) in enumerate(zip(vals, self.ret)):
                self.w('*sj_r%d = %s;' % (k, self.conv(c, vt, rt)))
            self.w('return;')
        else:
            self.w('return %s;' % self.conv(c, t, self.ret))

    # ---- arrays

    def array(self, node):
        """(C name, type) of the array a name refers to."""
        if isinstance(node, ast.Name):
            t = self.vars.get(node.id)
            if isinstance(t, Arr):
                return 'v_' + node.id, t
            if isinstance(t, Tex):
                raise _Bad(node, '%s is a texture, not an array: read a texel with %s.load(x, y), or sample it'
                           % (node.id, node.id))
            if node.id not in self.locals:
                obj = self.static(node)
                if hasattr(obj, '__array_interface__') and obj.__array_interface__['shape'] != ():
                    t = self.unit.table(obj, node)
                    return t.cname, t
        raise _Bad(node, 'this is not an array')

    def dim(self, a, t, k):
        return str(t.dims[k]) if t.dims is not None else '%s__n%d' % (a, k)

    def index(self, sub, hold=False):
        """(C name, type, flat index) of a[i, j]; hold: the index goes through a variable (it is used twice)."""
        a, t = self.array(sub.value)
        ix = sub.slice.elts if isinstance(sub.slice, ast.Tuple) else [sub.slice]
        if len(ix) != t.ndim:
            raise _Bad(sub, 'an array of %d dimension%s indexed with %d: give every dimension (rows and slices are not '
                            'supported on a device)' % (t.ndim, '' if t.ndim == 1 else 's', len(ix)))
        code = None
        for k, e in enumerate(ix):
            if isinstance(e, ast.Slice):
                raise _Bad(e, 'slices are not supported in a device function')
            c, et = self.ex(e)
            if et not in (I, B):
                raise _Bad(e, 'an index must be an integer: write int(...)')
            neg = None
            try:
                neg = ast.literal_eval(e)
            except (ValueError, SyntaxError):
                pass
            if isinstance(neg, int) and neg < 0:  # a[-1]: counted from the end, as Python does
                c = '(%s + %s)' % (self.dim(a, t, k), c)
            c = 'SJ_IX(%s, %s)' % (c, self.dim(a, t, k))
            code = c if code is None else '(%s) * %s + %s' % (code, self.dim(a, t, k), c)
        if hold:
            x = self.tmp(I)
            self.w('%s = %s;' % (x, code))
            code = x
        return a, t, code

    def loadcode(self, a, t, ix):
        ct, st, _ = _ELEM[t.dtype]
        c = '%s[%s]' % (a, ix)
        return (c if ct in ('float', 'int') else '((int)%s)' % c), st

    def store(self, sub, c, vt):
        a, t, ix = self.index(sub)
        self.storecode(sub, a, t, ix, c, vt)

    def storecode(self, sub, a, t, ix, c, vt):
        if vt not in (I, F, B):
            raise _Bad(sub, 'an array element holds a number')
        if t.dims is not None:
            raise _Bad(sub, 'a module-level array is a constant on a device: pass the array as an argument to store '
                            'into it')
        if not self.kernel:
            raise _Bad(sub, 'only the device function itself stores into arrays; a function it calls returns values')
        ct, st, ok = _ELEM[t.dtype]
        if not ok:
            raise _Bad(sub, 'a store into a %s array: on a device an element that is stored is 32 bits (float32, int32 '
                            'or uint32)' % ct)
        v = self.conv(c, vt, st)
        if ct == 'unsigned':
            v = '(unsigned)(%s)' % v
        self.written.add(sub.value.id)
        self.w('%s[%s] = %s;' % (a, ix, v))

    # ---- expressions: (C, type)

    def ex(self, n):
        m = getattr(self, 'ex_' + type(n).__name__, None)
        if m is None:
            raise _Bad(n, 'this kind of expression (%s) is not supported in a device function' % type(n).__name__)
        return m(n)

    def const(self, v, n):
        if isinstance(v, bool):
            return ('1' if v else '0'), B
        if isinstance(v, int):
            c = _ilit(v)
            if c is None:
                raise _Bad(n, 'the integer %d does not fit 32 bits' % v)
            return c, I
        if isinstance(v, float):
            return _flit(v), F
        raise _Bad(n, 'a %s is not a number' % type(v).__name__)

    def ex_Constant(self, n):
        return self.const(n.value, n)

    def static(self, n):
        """The Python object a name or dotted name outside the function refers to, or _MISSING."""
        if isinstance(n, ast.Name):
            if n.id in self.locals:
                return _MISSING
            g = self.pyfn.__globals__
            if n.id in g:
                return g[n.id]
            return getattr(_builtins, n.id, _MISSING)
        if isinstance(n, ast.Attribute):
            o = self.static(n.value)
            return _MISSING if o is _MISSING else getattr(o, n.attr, _MISSING)
        return _MISSING

    def ex_Name(self, n):
        if n.id in self.locals:
            t = self.vars.get(n.id)
            if t is None:
                raise _Bad(n, '%s is read before it is assigned' % n.id)
            if isinstance(t, Arr):
                raise _Bad(n, 'the array %s is used as a number: index it' % n.id)
            if isinstance(t, Tex):
                raise _Bad(n, 'the texture %s is used as a value: a texture is only sampled, loaded, stored, or '
                              'passed to a function as itself (a texture variable cannot be assigned)' % n.id)
            return 'v_' + n.id, t
        o = self.static(n)
        if o is _MISSING:
            raise _Bad(n, '%s is not defined' % n.id)
        return self.value(o, n)

    def value(self, o, n):
        if isinstance(o, (bool, int, float)):
            return self.const(o, n)
        ai = getattr(o, '__array_interface__', None)
        if ai is not None and ai['shape'] == ():
            return self.const(o.item(), n)
        raise _Bad(n, 'a %s cannot be used as a number in a device function' % type(o).__name__)

    def ex_Attribute(self, n):
        if n.attr in ('size', 'ndim') and isinstance(n.value, ast.Name) and isinstance(self.vars.get(n.value.id), Arr):
            a, t = self.array(n.value)
            if n.attr == 'ndim':
                return str(t.ndim), I
            return '(%s)' % ' * '.join(self.dim(a, t, k) for k in range(t.ndim)), I
        if isinstance(n.value, ast.Name) and isinstance(self.vars.get(n.value.id), Tex):
            raise _Bad(n, 'a texture has the methods sample(), load(), store(), size() and levels() in a device '
                          'function, not .%s' % n.attr)
        o = self.static(n)
        if o is _MISSING:
            raise _Bad(n, 'this attribute is not supported in a device function')
        return self.value(o, n)

    def ex_Subscript(self, n):
        if isinstance(n.value, ast.Attribute) and n.value.attr == 'shape':
            a, t = self.array(n.value.value)
            try:
                k = ast.literal_eval(n.slice)
            except (ValueError, SyntaxError):
                k = None
            if not isinstance(k, int) or not -t.ndim <= k < t.ndim:
                raise _Bad(n, 'shape[...] takes a constant dimension number')
            return self.dim(a, t, k % t.ndim), I
        a, t, ix = self.index(n)
        return self.loadcode(a, t, ix)

    def ex_BinOp(self, n):
        return self.binop(n.op, self.ex(n.left), self.ex(n.right), n)

    def binop(self, op, l, r, n):
        (a, ta), (b, tb) = l, r
        if ta not in (I, F, B) or tb not in (I, F, B):
            raise _Bad(n, 'arithmetic on something that is not a number')
        ints = ta != F and tb != F
        fa, fb = self.conv(a, ta, F), self.conv(b, tb, F)
        if isinstance(op, (ast.Add, ast.Sub, ast.Mult)):
            if ints:
                return '%s(%s, %s)' % ({ast.Add: 'SJ_ADD', ast.Sub: 'SJ_SUB', ast.Mult: 'SJ_MUL'}[type(op)], a, b), I
            return '(%s %s %s)' % (fa, {ast.Add: '+', ast.Sub: '-', ast.Mult: '*'}[type(op)], fb), F
        if isinstance(op, ast.Div):
            return '(%s / %s)' % (fa, fb), F
        if isinstance(op, ast.FloorDiv):
            return ('sj_idiv(%s, %s)' % (a, b), I) if ints else ('floorf(%s / %s)' % (fa, fb), F)
        if isinstance(op, ast.Mod):
            return ('sj_imod(%s, %s)' % (a, b), I) if ints else ('sj_fmod(%s, %s)' % (fa, fb), F)
        if isinstance(op, ast.Pow):
            k = None
            try:
                k = ast.literal_eval(n.right) if isinstance(n, ast.BinOp) else None
            except (ValueError, SyntaxError):
                pass
            if ints and isinstance(k, int) and not isinstance(k, bool) and k >= 0:
                return 'sj_ipow(%s, %d)' % (a, k), I
            if isinstance(k, int) and not isinstance(k, bool) and k == 2:
                x = self.tmp(F)
                return '(%s = %s, %s * %s)' % (x, fa, x, x), F
            if ints:
                raise _Bad(n, 'an integer to a power that is not a non-negative constant: Python gives an int or a '
                              'float depending on the value; write float(x) ** y')
            return 'powf(%s, %s)' % (fa, fb), F
        if isinstance(op, (ast.LShift, ast.RShift, ast.BitAnd, ast.BitOr, ast.BitXor)):
            if not ints:
                raise _Bad(n, 'a bit operation on a float')
            if isinstance(op, ast.LShift):
                return 'SJ_SHL(%s, %s)' % (a, b), I
            if isinstance(op, ast.RShift):
                return 'SJ_SHR(%s, %s)' % (a, b), I
            c = '(%s %s %s)' % (a, {ast.BitAnd: '&', ast.BitOr: '|', ast.BitXor: '^'}[type(op)], b)
            return c, (B if ta == B and tb == B else I)
        raise _Bad(n, 'the operator %s is not supported in a device function' % type(op).__name__)

    def ex_UnaryOp(self, n):
        c, t = self.ex(n.operand)
        if isinstance(n.op, ast.Not):
            return '(!%s)' % self.truth(c, t, n), B
        if t not in (I, F, B):
            raise _Bad(n, 'arithmetic on something that is not a number')
        if isinstance(n.op, ast.UAdd):
            return c, (I if t == B else t)
        if isinstance(n.op, ast.USub):
            return ('(-%s)' % c, F) if t == F else ('SJ_NEG(%s)' % c, I)
        if isinstance(n.op, ast.Invert):
            if t == F:
                raise _Bad(n, 'a bit operation on a float')
            return '(~(%s))' % c, I
        raise _Bad(n, 'this operator is not supported in a device function')

    def ex_BoolOp(self, n):
        vals = [self.ex(v) for v in n.values]
        if all(t == B for _, t in vals):
            return '(%s)' % (' && ' if isinstance(n.op, ast.And) else ' || ').join(c for c, _ in vals), B
        t = None
        for _, vt in vals:
            t = _join(t, vt)
            if t is None or vt not in (I, F, B):
                raise _Bad(n, '`and` / `or` of things that are not numbers')
        # Python's value: the first operand that decides
        c, vt = vals[-1]
        code = self.conv(c, vt, t)
        for c, vt in reversed(vals[:-1]):
            x = self.tmp(t)
            test = self.truth(x, t, n)
            if isinstance(n.op, ast.And):
                code = '(%s = %s, %s ? %s : %s)' % (x, self.conv(c, vt, t), test, code, x)
            else:
                code = '(%s = %s, %s ? %s : %s)' % (x, self.conv(c, vt, t), test, x, code)
        return code, t

    def ex_Compare(self, n):
        ops = {ast.Eq: '==', ast.NotEq: '!=', ast.Lt: '<', ast.LtE: '<=', ast.Gt: '>', ast.GtE: '>='}
        left = self.ex(n.left)
        parts = []
        for k, (op, right) in enumerate(zip(n.ops, n.comparators)):
            if type(op) not in ops:
                raise _Bad(n, '`%s` is not supported in a device function'
                           % {ast.Is: 'is', ast.IsNot: 'is not', ast.In: 'in', ast.NotIn: 'not in'}[type(op)])
            r = self.ex(right)
            (a, ta), (b, tb) = left, r
            if ta not in (I, F, B) or tb not in (I, F, B):
                raise _Bad(n, 'a comparison of things that are not numbers')
            if k < len(n.ops) - 1:  # a < b < c: b once
                x = self.tmp(tb)
                b = '(%s = %s)' % (x, b)
                r = (x, tb)
            if F in (ta, tb):
                a, b = self.conv(a, ta, F), self.conv(b, tb, F)
            parts.append('(%s %s %s)' % (a, ops[type(op)], b))
            left = r
        return (parts[0] if len(parts) == 1 else '(%s)' % ' && '.join(parts)), B

    def ex_IfExp(self, n):
        c, tc = self.ex(n.test)
        (a, ta), (b, tb) = self.ex(n.body), self.ex(n.orelse)
        t = _join(ta, tb)
        if t is None or t not in (I, F, B):
            raise _Bad(n, 'the two values of this conditional do not have one number type')
        return '(%s ? %s : %s)' % (self.truth(c, tc, n.test), self.conv(a, ta, t), self.conv(b, tb, t)), t

    def ex_Call(self, n):
        c, t = self.call(n)
        return c, t

    # ---- calls

    def call(self, n, stmt=False, several=False):
        if n.keywords:
            raise _Bad(n, 'keyword arguments are not supported in a device function')
        if any(isinstance(a, ast.Starred) for a in n.args):
            raise _Bad(n, '*arguments are not supported in a device function')
        if isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and n.func.value.id in self.locals:
            t = self.vars.get(n.func.value.id)
            if isinstance(t, Tex):
                return self.texcall(n, n.func.value.id, t, stmt, several)
            if isinstance(t, Arr) and n.func.attr in _TEXMETHODS:
                raise _Bad(n, '%s is an array, not a texture: %s() is a texture\'s (pass dev.texture(...) for it)'
                           % (n.func.value.id, n.func.attr))
        f = self.static(n.func)
        if f is _MISSING:
            raise _Bad(n, 'what is called here cannot be told before the function runs')
        r = self.builtin(f, n)
        if r is not None:
            if several:
                raise _Bad(n, 'this call gives one value, not several')
            return r
        py = _pyfunc(f)
        if (getattr(f, '__module__', None) or '').split('.')[0] == 'numpy':
            raise _Bad(n, 'numpy.%s() is not available in a device function: a device function works on one element '
                          'at a time; write the loop' % getattr(f, '__name__', '?'))
        if py is None:
            name = getattr(f, '__name__', type(f).__name__)
            raise _Bad(n, '%s() is not available in a device function (numbers, math, and functions whose source is '
                          'Python)' % name)
        args, types = [], []
        for a in n.args:
            if isinstance(a, ast.Name) and isinstance(self.vars.get(a.id), Tex):
                args.append('v_%s' % a.id if self.unit.target == 'gpu' else 'v_%s, v_%s__h' % (a.id, a.id))
                types.append(self.vars[a.id])
            elif isinstance(a, ast.Name) and (isinstance(self.vars.get(a.id), Arr) or (
                    a.id not in self.locals and hasattr(self.static(a), '__array_interface__')
                    and self.static(a).__array_interface__['shape'] != ())):
                an, at = self.array(a)
                args.append(', '.join([an] + [self.dim(an, at, k) for k in range(at.ndim)]))
                types.append(Arr(at.dtype, at.ndim))
            else:
                c, t = self.ex(a)
                args.append(c)
                types.append(t)
        key = (py, tuple(types))
        unit = self.unit
        h = unit.helpers.get(key)
        if h is None:
            if py in unit.stack or py is self.pyfn:
                raise _Bad(n, 'recursion is not supported in a device function')
            unit.stack.append(py)
            try:
                h = _Fn(unit, py, tuple(types), cname='h_%s_%d' % (py.__name__, len(unit.helpers)))
            finally:
                unit.stack.pop()
            unit.helpers[key] = h
            unit.order.append(h)
        if self.emit:
            h.used = True
        if isinstance(h.ret, tuple):
            if not several:
                raise _Bad(n, '%s() returns %d values: unpack them (a, b = %s(...))'
                           % (py.__name__, len(h.ret), py.__name__))
            outs = [(self.tmp(t), t) for t in h.ret]
            self.w('%s(%s);' % (h.cname, ', '.join(args + ['&' + x for x, _ in outs])))
            return outs
        if several:
            raise _Bad(n, '%s() gives one value, not several' % py.__name__)
        code = '%s(%s)' % (h.cname, ', '.join(args))
        if h.ret is None:
            if not stmt:
                raise _Bad(n, '%s() returns nothing' % py.__name__)
            return code, None
        return code, h.ret

    def texcall(self, n, name, t, stmt, several):
        """tex.sample(), load(), store(), size() and levels(): (C, type), or [(C, type)] for several values."""
        m = n.func.attr
        gpu = self.unit.target == 'gpu'
        cn = 'v_' + name
        written = name in self.texwritten
        if m not in _TEXMETHODS:
            raise _Bad(n, 'a texture has sample(), load(), store(), size() and levels(), not %s()' % m)
        if m in ('size', 'levels'):
            if n.args:
                raise _Bad(n, '%s() takes no arguments' % m)
            if m == 'levels':
                if several:
                    raise _Bad(n, 'levels() gives one value')
                return ('gpu_texture_levels(%s)' % cn if gpu else '%s__h[3]' % cn), I
            k = 3 if t.array else 2
            if not several:
                raise _Bad(n, 'size() gives %d values: %s = %s.size()' % (k, ', '.join('whn'[:k]), name))
            if gpu:
                return [('gpu_texture_%s(%s)' % (q, cn), I) for q in ('width', 'height', 'layers')[:k]]
            return [('%s__h[%d]' % (cn, q), I) for q in range(k)]

        def vals(args, kinds):
            out = []
            for a, kd in zip(args, kinds):
                c, at = self.ex(a)
                if at not in (I, F, B):
                    raise _Bad(a, 'an argument of %s() that is not a number' % m)
                if kd == I and at == F:
                    raise _Bad(a, 'texel coordinates, layers and levels are integers: write int(...)')
                out.append(self.conv(c, at, kd))
            return out

        if m == 'store':
            if not self.kernel:
                raise _Bad(n, 'only the device function itself stores into textures; a function it calls returns '
                              'values')
            if not t.storage:
                raise _Bad(n, '%s is not a storage texture: one that a device function writes is made with '
                              'dev.texture(..., storage=True)' % name)
            if t.array:
                raise _Bad(n, 'a texture array is not written by a device function (a storage texture is 2D)')
            nch = t.channels
            if len(n.args) - 2 not in (nch, 4):
                raise _Bad(n, 'store() takes x, y and %s value%s (%s has %d channel%s)'
                           % ('1 or 4' if nch == 1 else '4', '' if nch == 1 else 's', t.format, nch,
                              '' if nch == 1 else 's'))
            x, y = vals(n.args[:2], (I, I))
            ct = t.ct
            chans = []
            for a in n.args[2:]:
                c, at = self.ex(a)
                if at not in (I, F, B):
                    raise _Bad(a, 'a texel holds numbers')
                if ct != 'f' and at == F:
                    raise _Bad(a, 'a %s texture holds integers: write int(...)' % t.format)
                c = self.conv(c, at, F if ct == 'f' else I)
                chans.append('(unsigned)(%s)' % c if ct == 'u' else c)
            pad = ['0.0f', '0.0f', '1.0f'] if ct == 'f' else ['0u', '0u', '1u'] if ct == 'u' else ['0', '0', '1']
            chans += pad[len(chans) - 1:]
            self.written.add(name)
            if gpu:
                return 'gpu_store(%s, %s, %s, %s)' % (cn, x, y, ', '.join(chans)), None
            return 'sj_tex_store%s(%s, %s__h, %s, %s, %s)' % ({'f': '', 'u': 'u', 'i': 'i'}[ct], cn, cn, x, y,
                                                              ', '.join(chans)), None
        if written:
            raise _Bad(n, '%s is written in this function (%s.store()): a texture is written or read in one launch, '
                          'not both; read it in the next device function' % (name, name))
        lay = t.array
        if m == 'sample':
            if t.ct != 'f':
                raise _Bad(n, '%s is a texture of integers (%s), which is not filtered: read its texels with '
                              '%s.load(x, y)' % (name, t.format, name))
            want = ('layer, ' if lay else '') + 'u, v and an optional lod'
            k = len(n.args) - (1 if lay else 0)
            if k not in (2, 3):
                raise _Bad(n, 'sample() takes %s%s' % (want, ' (it is a texture array)' if lay else ''))
            v = vals(n.args, ((I,) if lay else ()) + (F, F, F))
            if k == 2:
                v.append('0.0f')
        else:
            want = ('layer, ' if lay else '') + 'x, y and an optional mip level'
            k = len(n.args) - (1 if lay else 0)
            if k not in (2, 3):
                raise _Bad(n, 'load() takes %s%s' % (want, ' (it is a texture array)' if lay else ''))
            v = vals(n.args, (I,) * len(n.args))
            if k == 2:
                v.append('0')
        if not lay:
            v.insert(0, '0')
        self.ntmp += 1
        out = 'sj_c%d' % self.ntmp
        self.arrtmps.append((out, _CTEX[t.ct]))
        sfx = {'f': '', 'u': 'u', 'i': 'i'}[t.ct]
        if gpu:
            if m == 'sample':
                code = ('gpu_sample_layer(%s, %s)' % (cn, ', '.join(v + [out])) if lay else
                        'gpu_sample(%s, %s)' % (cn, ', '.join(v[1:] + [out])))
            else:
                code = ('gpu_load_layer(%s, %s)' % (cn, ', '.join(v + [out])) if lay else
                        'gpu_load(%s, %s)' % (cn, ', '.join(v[1:] + [out])))
        else:
            code = 'sj_tex_%s%s(%s, %s__h, %s)' % (m, sfx if m == 'load' else '', cn, cn, ', '.join(v + [out]))
        st = F if t.ct == 'f' else I
        elem = ('%s[%%d]' if t.ct != 'u' else '((int)%s[%%d])') % out
        if several:
            self.w('%s;' % code)
            return [(elem % k, st) for k in range(4)]
        if t.channels == 1:
            return '(%s, %s)' % (code, elem % 0), st
        raise _Bad(n, '%s.%s() gives 4 values (r, g, b, a): r, g, b, a = %s.%s(...)%s'
                   % (name, m, name, m, '' if stmt else '; a one-channel texture gives one'))

    def builtin(self, f, n):
        """A call of a builtin or of math's: (C, type), or None when f is neither."""
        na = len(n.args)

        def args(k=None, kmax=None):
            if k is not None and not k <= na <= (kmax or k):
                raise _Bad(n, '%s() takes %s argument%s here' % (getattr(f, '__name__', '?'), k, '' if k == 1 else 's'))
            vals = [self.ex(a) for a in n.args]
            for _, t in vals:
                if t not in (I, F, B):
                    raise _Bad(n, 'an argument that is not a number')
            return vals

        def fl(v):
            return self.conv(v[0], v[1], F)

        name = _MATHFN.get(f) if getattr(f, '__module__', None) == 'math' or f in _MATHFN else None
        mod = getattr(f, '__module__', None)
        if name is None and mod == 'numpy' and getattr(f, '__name__', '') in ('float32', 'int32', 'uint32', 'bool_'):
            f = {'float32': float, 'int32': int, 'uint32': int, 'bool_': bool}[f.__name__]
        if f is int:
            (v,) = args(1)
            return self.conv(v[0], v[1], I), I
        if f is float:
            (v,) = args(1)
            return fl(v), F
        if f is bool:
            (v,) = args(1)
            return self.truth(v[0], v[1], n), B
        if f is abs:
            (v,) = args(1)
            if v[1] == F:
                return 'fabsf(%s)' % v[0], F
            x = self.tmp(I)
            return '(%s = %s, %s < 0 ? SJ_NEG(%s) : %s)' % (x, v[0], x, x, x), I
        if f is min or f is max:
            vals = args(2, 64)
            t = None
            for _, vt in vals:
                t = _join(t, vt)
            if t == B:
                t = I
            code = self.conv(vals[0][0], vals[0][1], t)
            for c, vt in vals[1:]:  # as Python: the first of equals
                x, y = self.tmp(t), self.tmp(t)
                code = '(%s = %s, %s = %s, %s %s %s ? %s : %s)' % (x, code, y, self.conv(c, vt, t), y,
                                                                  '<' if f is min else '>', x, y, x)
            return code, t
        if f is round:
            (v,) = args(1)
            return (v[0], I) if v[1] != F else ('sj_f2i(rintf(%s))' % v[0], I)
        if f is len:
            if na != 1:
                raise _Bad(n, 'len() takes one argument')
            a, t = self.array(n.args[0])
            return self.dim(a, t, 0), I
        if f is pow:
            vals = args(2)
            return self.binop(ast.Pow(), vals[0], vals[1], n)
        if name is None:
            return None
        if name in _MATH1:
            (v,) = args(1)
            return '%s(%s)' % (_MATH1[name], fl(v)), F
        if name in _MATH2:
            a, b = args(2)
            return '%s(%s, %s)' % (_MATH2[name], fl(a), fl(b)), F
        if name == 'log':
            vals = args(1, 2)
            if na == 1:
                return 'logf(%s)' % fl(vals[0]), F
            return '(logf(%s) / logf(%s))' % (fl(vals[0]), fl(vals[1])), F
        if name == 'hypot':
            a, b = args(2)
            return 'hypotf(%s, %s)' % (fl(a), fl(b)), F
        if name in ('floor', 'ceil', 'trunc'):
            (v,) = args(1)
            if v[1] != F:
                return v[0], I
            return 'sj_f2i(%s(%s))' % ({'floor': 'floorf', 'ceil': 'ceilf', 'trunc': 'truncf'}[name], v[0]), I
        if name in ('isnan', 'isinf', 'isfinite'):
            (v,) = args(1)
            x = self.tmp(F)
            test = {'isnan': '%s != %s' % (x, x), 'isinf': 'fabsf(%s) == (1.0f / 0.0f)' % x,
                    'isfinite': 'fabsf(%s) < (1.0f / 0.0f)' % x}[name]
            return '(%s = %s, %s)' % (x, fl(v), test), B
        if name in ('radians', 'degrees'):
            (v,) = args(1)
            k = math.pi / 180 if name == 'radians' else 180 / math.pi
            return '(%s * %s)' % (fl(v), _flit(k)), F
        return None


# ---- running

_FMT = {'f': '<f4', 'i': '<i4', 'I': '<u4', 'l': '<i4', 'L': '<u4', 'B': '|u1', 'b': '|i1', 'H': '<u2', 'h': '<i2',
        '?': '|b1'}
_NAMES = {'<f4': 'float32', '<i4': 'int32', '<u4': 'uint32', '|u1': 'uint8', '|i1': 'int8', '<u2': 'uint16',
          '<i2': 'int16', '|b1': 'bool'}
_DTYPES = {v: k for k, v in _NAMES.items()}


def _typeof(a):
    """The device type of an argument: a number's, or an array's element type and dimensions."""
    if isinstance(a, bool):
        return B
    if isinstance(a, int):
        return I
    if isinstance(a, float):
        return F
    if isinstance(a, DeviceArray):
        return Arr(a.typestr, len(a.shape))
    if isinstance(a, DeviceTexture):
        return Tex(a.format, a.array, a.storage)
    ai = getattr(a, '__array_interface__', None)
    if ai is not None:
        ts, shape = ai['typestr'], tuple(ai['shape'])
        if ts.startswith('='):
            ts = '<' + ts[1:]
        if shape == ():
            if ts[1] == 'f':
                return F
            if ts[1] in 'iu':
                return I
            if ts[1] == 'b':
                return B
        elif ts in _ELEM:
            if ai.get('strides') is not None:
                raise TypeError('a device function takes contiguous arrays (C order): pass np.ascontiguousarray(a)')
            return Arr(ts, len(shape))
        elif ts[1:] in ('f8', 'i8', 'u8'):
            raise TypeError('a %s array: a device has 32-bit numbers, and nothing is narrowed for you; pass '
                            'a.astype(np.%s)' % ({'f8': 'float64', 'i8': 'int64', 'u8': 'uint64'}[ts[1:]],
                                                 {'f8': 'float32', 'i8': 'int32', 'u8': 'uint32'}[ts[1:]]))
    raise TypeError('a device function takes numbers and arrays (or textures), not %s' % type(a).__name__)


def _array_size(shape, typestr):
    # Kernel dimensions, products of strides and byte offsets must all fit in signed int32.
    n = int(typestr[2:])
    for d in shape:
        n *= int(d)
        if d >= 1 << 31 or n >= 1 << 31:
            raise OverflowError('a device array must fit in the 32-bit address range')
    return n


class DeviceArray:
    """An array that stays on a device between calls (Device.array): what a device function reads and stores into
    without a copy. write() and read() copy from and to the host. buffer is the WebGPU buffer, for a page that draws
    from it."""

    def __init__(self, device, shape, typestr, dev=None, host=None):
        self.device, self.shape, self.typestr = device, tuple(int(d) for d in shape), typestr
        self._dev, self._host = dev, host

    @property
    def dtype(self):
        return _NAMES[self.typestr]

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def size(self):
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def nbytes(self):
        return self.size * int(self.typestr[2:])

    def __len__(self):
        return self.shape[0]

    @property
    def buffer(self):
        if self._dev is None:
            raise TypeError('an array of the CPU device has no GPU buffer')
        return self._dev.buffer

    def _check(self, a):
        n = memoryview(a).nbytes
        if n != self.nbytes:
            raise ValueError('%d bytes for a device array of %d' % (n, self.nbytes))

    def write(self, a):
        """Copy the host array a (same size and element type) into this one."""
        self._check(a)
        if self._dev is not None:
            self._dev.from_host(a)
        else:
            memoryview(self._host).cast('B')[:] = memoryview(a).cast('B')

    def _new(self):
        try:
            import numpy as np
        except ImportError:
            return bytearray(self.nbytes)
        return np.empty(self.shape, dtype=self.typestr)

    def read(self, out=None):
        """The contents as a host array (numpy's when there is numpy), or copied into out. On a GPU it waits for the
        launches before it. In a browser tab without stack switching: await read_async()."""
        out = self._new() if out is None else out
        self._check(out)
        if self._dev is not None:
            self._dev.to_host(out)
        else:
            memoryview(out).cast('B')[:] = memoryview(self._host).cast('B')
        return out

    async def read_async(self, out=None):
        out = self._new() if out is None else out
        self._check(out)
        if self._dev is not None:
            await self._dev.to_host_async(out)
        else:
            memoryview(out).cast('B')[:] = memoryview(self._host).cast('B')
        return out

    def __repr__(self):
        return '<scramjit device array %s%r on %s>' % (self.dtype, list(self.shape), self.device.kind)


class DeviceTexture:
    """A texture on a device (Device.texture): what a device function samples (r, g, b, a = tex.sample(u, v)), loads
    (tex.load(x, y)) or, made with storage=True, writes (tex.store(x, y, r, g, b, a)). size() and levels() are the
    device function's, here too; read() copies a level to the host. On a GPU, texture is the GPUTexture, for a page
    that draws from it."""

    def __init__(self, device, format, width, height, layers, levels, array, storage, gpu=None, cpu=None):
        self.device, self.format, self.width, self.height = device, format, width, height
        self.layers, self._levels, self.array, self.storage = layers, levels, bool(array), bool(storage)
        self._gpu = gpu
        self._sopts = None
        if cpu is not None:
            self._levels_host, self._sopts = cpu
            self._pack()

    @property
    def texture(self):
        if self._gpu is None:
            raise TypeError('a texture of the CPU device has no GPU texture')
        return self._gpu.texture

    def size(self):
        """(width, height), and layers for an array"""
        return (self.width, self.height, self.layers) if self.array else (self.width, self.height)

    def levels(self):
        """The number of mip levels"""
        return self._levels

    @property
    def shape(self):
        """Of level 0 as read() gives it: ([layers,] height, width[, channels])"""
        c = _texformats()[self.format][1]
        return ((self.layers,) if self.array else ()) + (self.height, self.width) + ((c,) if c > 1 else ())

    # the CPU's: every level's texels as floats (or integers) as a kernel reads them, and the header
    # (PRELUDE_CPU_TEX)
    def _pack(self):
        import numpy as np
        from cimo.gpu import webgpu as W
        ct, c = W.TEXTURE_FORMATS[self.format][:2]
        dt = {'f': np.float32, 'u': np.uint32, 'i': np.int32}[ct]
        hdr = np.zeros(16 + 3 * 16, np.int32)
        parts, off = [], 0
        for k, lv in enumerate(self._levels_host):
            v = W.texel_values(lv, self.format)
            n, h, w = v.shape[:3]
            full = np.zeros((n, h, w, 4), dt)
            full[..., 3] = 1
            full[..., :c] = v
            parts.append(full.reshape(-1))
            hdr[16 + 3 * k:19 + 3 * k] = (off, w, h)
            off += full.size
        filt, mip, au, av = self._sopts
        mode = {'clamp-to-edge': 0, 'repeat': 1, 'mirror-repeat': 2}
        hdr[:10] = (self.width, self.height, self.layers, self._levels, filt == 'linear', mip == 'linear', mode[au],
                    mode[av], c, {'rgba8unorm': 1, 'rgba8snorm': 2}.get(self.format, 0) if self.storage else 0)
        self._data, self._hdr = np.concatenate(parts), hdr

    def _host_level(self, level):
        import numpy as np
        from cimo.gpu import webgpu as W
        if not 0 <= level < self._levels:
            raise ValueError('level %d of a texture of %d' % (level, self._levels))
        ct, c, dt = W.TEXTURE_FORMATS[self.format][:3]
        if self.storage:  # the CPU's stores went into the floats (or integers): as the format holds them
            o, w, h = (int(x) for x in self._hdr[16:19])
            v = self._data[o:o + self.layers * h * w * 4].reshape(self.layers, h, w, 4)[..., :c]
            a = W.encode_texels(v.astype(np.float64), self.format) if ct == 'f' else v.astype(dt)
        else:
            a = self._levels_host[level]
        if c == 1:
            a = a[..., 0]
        return np.array(a if self.array else a[0])

    def read(self, level=0):
        """One mip level as a numpy array: ([layers,] height, width[, channels]) in the format's channel type (uint8
        for rgba8unorm, ...). On a GPU it waits for the launches before it; in a browser tab without stack switching:
        await read_async()."""
        if self._gpu is not None:
            return self._gpu.to_host(level)
        return self._host_level(level)

    async def read_async(self, level=0):
        if self._gpu is not None:
            return await self._gpu.to_host_async(level)
        return self._host_level(level)

    def write(self, a, level=0):
        """Copy a host array (the shape and channel type of the level, as read() gives it) into one level."""
        if self._gpu is not None:
            self._gpu.from_host(a, level)
            return
        import numpy as np
        from cimo.gpu import webgpu as W
        c = W.TEXTURE_FORMATS[self.format][1]
        lv = self._levels_host[level] if not self.storage else None
        shape = (self.layers, max(1, self.height >> level), max(1, self.width >> level), c)
        v = W.convert_texels(np.asarray(a).reshape(shape), self.format)
        if self.storage:
            self._levels_host = [v]
            self._pack()
        else:
            self._levels_host[level] = v
            self._pack()
        del lv

    def free(self):
        if self._gpu is not None:
            self._gpu.free()
        self._data = self._hdr = None

    def __repr__(self):
        return '<scramjit device texture %s %dx%d%s on %s>' % (
            self.format, self.width, self.height, ' x %d layers' % self.layers if self.array else '',
            self.device.kind)


class Device:
    """Where device functions run: kind 'webgpu' (a GPU; gpu is cimo's device) or 'cpu'."""

    def __init__(self, kind, gpu=None):
        self.kind, self.gpu = kind, gpu

    def array(self, a=None, shape=None, dtype='float32'):
        """An array on the device: a copy of the host array a, or zeros of the shape and element type."""
        if a is not None:
            t = _typeof(a)
            if not isinstance(t, Arr):
                raise TypeError('Device.array() takes an array')
            ai = a.__array_interface__
            shape, ts = tuple(ai['shape']), t.dtype
        else:
            if shape is None:
                raise TypeError('Device.array() takes an array, or shape= and dtype=')
            shape = (shape,) if isinstance(shape, int) else tuple(shape)
            ts = _DTYPES.get(str(dtype), str(dtype))
            if ts not in _ELEM:
                raise TypeError('a device array is float32, int32, uint32 or a smaller integer, not %s' % dtype)
        shape = tuple(operator.index(d) for d in shape)
        if not shape or any(d < 0 for d in shape):
            raise ValueError('a device array needs one or more nonnegative dimensions')
        n = _array_size(shape, ts)
        if self.gpu is not None:
            d = self.gpu.array(a) if a is not None else self.gpu.zeros(n)
            return DeviceArray(self, shape, ts, dev=d)
        import numpy as np
        host = np.array(a, dtype=ts, order='C') if a is not None else np.zeros(shape, dtype=ts)
        return DeviceArray(self, shape, ts, host=host)

    def texture(self, a=None, format=None, width=None, height=None, layers=None, mips=None, storage=False,
                filter=None, mipmap_filter=None, address='clamp', array=None):
        """A texture on the device, as cimo.gpu.webgpu's Device.texture() makes it: a copy of the numpy array a
        (H x W x C with 1, 2 or 4 channels, H x W for one; N x H x W x C, or array=True, for an array of N layers),
        with its mip levels made on the CPU; or width x height (and layers) of zeros, in format. storage=True: one a
        device function writes. Its sampler: filter ('linear', or 'nearest' for a format that cannot be filtered),
        mipmap_filter and address ('clamp', 'repeat', 'mirror', or a pair for u and v)."""
        from cimo.gpu import webgpu as W
        if self.gpu is not None:
            g = self.gpu.texture(a, format, width, height, layers, mips, storage, filter, mipmap_filter, address, array)
            return DeviceTexture(self, g.format, g.width, g.height, g.layers, g.levels, g.array, g.storage, gpu=g)
        fmt, w, h, n, nlev, arr, levels = W.texture_spec(a, format, width, height, layers, mips, storage, array)
        sopts = W.sampler_options(fmt, filter, mipmap_filter, address)
        if levels is None:
            import numpy as np
            fi = W.TEXTURE_FORMATS[fmt]
            levels = [np.zeros((n, max(1, h >> k), max(1, w >> k), fi[1]), fi[2]) for k in range(nlev)]
        return DeviceTexture(self, fmt, w, h, n, nlev, arr, storage, cpu=(levels, sopts))

    def wrap_texture(self, texture, filter=None, mipmap_filter=None, address='clamp', array=None):
        """A GPU texture made elsewhere (a render target: a wgpu GPUTexture natively, the page's in a browser tab), as
        a texture a device function reads or (with STORAGE_BINDING usage) writes. A WebGPU device's only."""
        if self.gpu is None:
            raise TypeError('the CPU device has no GPU textures to wrap: make one with dev.texture()')
        g = self.gpu.wrap_texture(texture, filter, mipmap_filter, address, array)
        return DeviceTexture(self, g.format, g.width, g.height, g.layers, g.levels, g.array, g.storage, gpu=g)

    def sync(self):
        """Wait for every launch so far (a GPU runs them after the call returns)."""
        if self.gpu is not None:
            self.gpu.sync()

    @property
    def gpu_device(self):
        """The WebGPU device under this one (a wgpu GPUDevice natively, the page's GPUDevice in a browser tab), for
        code that encodes its own passes (a raster pass) on the device the device functions use. None on the CPU."""
        return None if self.gpu is None else self.gpu.gpu_device

    def __repr__(self):
        return '<scramjit device %s%s>' % (self.kind, ': %s' % getattr(self.gpu, 'name', '') if self.gpu else '')


_devices = {}


def device(kind=None):
    """A device for @scram(device=...): 'webgpu' (a GPU, through wgpu natively or the browser's WebGPU), 'cpu', or
    None for the GPU when there is one and the CPU otherwise. In a browser tab, pass the page's GPUDevice (or a
    cimo.gpu.webgpu device) instead of a name."""
    if isinstance(kind, Device):
        return kind
    if kind is not None and not isinstance(kind, str):
        from cimo.gpu import webgpu
        g = kind if isinstance(kind, webgpu.Device) else webgpu.device(device=kind)
        return Device('webgpu', g)
    d = _devices.get(kind)
    if d is not None:
        return d
    if kind == 'cpu':
        d = Device('cpu')
    elif kind in ('webgpu', None):
        from cimo.gpu import webgpu
        try:
            d = Device('webgpu', webgpu.device())
        except webgpu.GpuError as e:
            if kind == 'webgpu':
                raise RuntimeError('no WebGPU device: %s' % e) from None
            d = device('cpu')
    else:
        raise ValueError("device() takes 'webgpu', 'cpu' or None, not %r" % (kind,))
    _devices[kind] = d
    return d


def _needed(setup, exprs):
    """The statements of setup that the expressions depend on: the launch size is worked out on the host, where an
    array that lives on the device has a shape but no elements to read."""
    want = {n.id for e in exprs for n in ast.walk(e) if isinstance(n, ast.Name)}
    keep = []
    for s in reversed(setup):
        stored = {n.id for n in ast.walk(s) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
        if stored & want:
            keep.append(s)
            want |= {n.id for n in ast.walk(s) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    return keep[::-1]


class _Spec:
    """A device function compiled for one combination of argument types."""

    def __init__(self, fn, types, dev):
        import copy
        self.types, self.dev = types, dev
        gpu = dev.gpu is not None
        unit = _Unit('gpu' if gpu else 'cpu')
        k = _Fn(unit, fn, types, kernel=True)
        self.source = unit.source(k)
        self.nd = len(k.loops)
        self.written = {i for i, name in enumerate(k.params) if name in k.written}
        # the launch size, on the host: the statements before the loop, then the length of each range
        f = copy.copy(k.node)
        f.name = '_sj_extents'
        f.decorator_list = []
        ranges = [ast.Call(func=ast.Name(id='range', ctx=ast.Load()), args=lp.iter.args, keywords=[])
                  for lp in k.loops]
        f.body = _needed(k.setup, ranges) + [ast.Return(value=ast.Tuple(
            elts=[ast.Call(func=ast.Name(id='len', ctx=ast.Load()), args=[r], keywords=[]) for r in ranges],
            ctx=ast.Load()))]
        mod = ast.fix_missing_locations(ast.Module(body=[f], type_ignores=[]))
        ns = {}
        exec(compile(mod, '<scramjit: launch size of %s>' % fn.__qualname__, 'exec'), fn.__globals__, ns)
        self.extents = ns['_sj_extents']
        if gpu:
            self.module = dev.gpu.compile(self.source)
        else:
            import cimo
            self.module = cimo.compile(self.source)
        self.kernel = self.module.sj_kernel

    def _check_buffers(self, args):
        # The dependence analysis works on parameter names. Enforce that two names
        # cannot refer to overlapping storage if the kernel writes through either one.
        spans = []
        for i, (a, t) in enumerate(zip(args, self.types)):
            if not isinstance(t, (Arr, Tex)):
                continue
            write = i in self.written
            if isinstance(a, (DeviceArray, DeviceTexture)):
                if isinstance(a, DeviceArray) and not a.size:
                    raise ValueError('an empty array cannot be used in a nonempty launch')
                resource = a.texture if isinstance(a, DeviceTexture) and a.device.gpu is not None else a
                owner, lo, hi = id(resource), 0, 1
            else:
                ai = a.__array_interface__
                lo, readonly = ai['data']
                if write and readonly:
                    raise ValueError('argument %d is a read-only output array' % (i + 1))
                owner, hi = None, lo + _array_size(ai['shape'], t.dtype)
                if lo == hi:
                    raise ValueError('an empty array cannot be used in a nonempty launch')
            for other, start, end, written, j in spans:
                if owner == other and (write or written) and lo < end and start < hi:
                    raise ValueError('arguments %d and %d overlap and one is written' % (j + 1, i + 1))
            spans.append((owner, lo, hi, write, i))

    def run(self, args):
        try:
            ext = self.extents(*args)
        except TypeError as e:
            if any(isinstance(a, DeviceArray) for a in args):
                raise TypeError('the ranges of the parallel loop are worked out before the launch, on the host: they '
                                'can use the shapes of device arrays and the numbers passed, not elements (%s)' % e) \
                    from None
            raise
        if ext is None or any(n <= 0 for n in ext):
            return
        if any(n >= 1 << 31 for n in ext):
            raise OverflowError('a parallel loop must fit in a 32-bit signed counter')
        self._check_buffers(args)
        gpu = self.dev.gpu is not None
        cargs = []
        for a, t in zip(args, self.types):
            if isinstance(t, Tex):
                if a.device is not self.dev:
                    raise ValueError('a texture of another device: %r' % (a,))
                if gpu:
                    cargs.append(a._gpu)
                else:
                    if a._data is None:
                        raise ValueError('a freed texture: %r' % (a,))
                    cargs += [a._data, a._hdr]
            elif isinstance(t, Arr):
                if isinstance(a, DeviceArray):
                    if a.device is not self.dev:
                        raise ValueError('an array of another device: %r' % (a,))
                    shape = a.shape
                    a = a._dev if gpu else a._host
                else:
                    shape = a.__array_interface__['shape']
                cargs.append(a)
                cargs.extend(int(d) for d in shape)
            elif t == F:
                cargs.append(float(a))
            else:
                v = int(a)
                if not -(1 << 31) <= v < (1 << 32):
                    raise OverflowError('%d does not fit the 32-bit int of a device function' % v)
                cargs.append(v - (1 << 32) if v >= 1 << 31 else v)
        if not gpu:
            self.kernel(*cargs)
            return
        if self.nd == 1:
            groups = -(-ext[0] // 256)
            lim = self.dev.gpu.limits.get('max_compute_workgroups_per_dimension', 65535)
            gy = -(-groups // lim)
            if gy > lim:
                raise ValueError('a loop of %d iterations is more iterations than the device runs in one launch (%d)'
                                 % (ext[0], lim * lim * 256))
            grid, block = (-(-groups // gy), gy), (256,)
        elif self.nd == 2:
            grid, block = (-(-ext[1] // 8), -(-ext[0] // 8)), (8, 8)
        else:
            grid, block = (-(-ext[2] // 4), -(-ext[1] // 4), -(-ext[0] // 4)), (4, 4, 4)
        self.kernel(*cargs, grid=grid, block=block)


class DeviceFunction:
    """What @scram(device=dev) makes of a function: calling it runs its parallel loop on the device. Arrays passed as
    host arrays are copied to the device and, when the function stores into them, back, and the call waits; arrays
    made with dev.array() stay on the device, and the call returns while the GPU still works (dev.sync(), or
    a.read(), waits)."""

    def __init__(self, fn, dev):
        import functools
        functools.update_wrapper(self, fn)
        self._fn = fn
        self.device = device(dev)
        self._specs = {}

    def _spec(self, args):
        key = tuple(_typeof(a) for a in args)
        s = self._specs.get(key)
        if s is None:
            s = self._specs[key] = _Spec(self._fn, key, self.device)
        return s

    def __call__(self, *args):
        self._spec(args).run(args)

    def source(self, *args):
        """The GPU kernel C made for these arguments' types."""
        return self._spec(args).source

    def wgsl(self, *args):
        """The WGSL of the kernel for these arguments' types (a WebGPU device)."""
        m = self._spec(args).module
        return m.wgsl['sj_kernel']

    def __repr__(self):
        return '<scramjit device function %s on %s>' % (self._fn.__qualname__, self.device.kind)

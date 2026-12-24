# On the GPU

`@scram(device=...)` runs a function's loop in parallel on a device: a GPU through WebGPU, natively or in a browser tab, or the CPU with the same arithmetic. The function stays Python; scramjit translates it to GPU kernel C and cimo compiles that to WGSL, the shading language of WebGPU.

```python
import math
import numpy as np
import scramjit
from scramjit import scram

dev = scramjit.device()          # a GPU when there is one, else the CPU

@scram(device=dev)
def ripples(img, t):
    h, w = img.shape
    for y in range(h):           # each (y, x) is one GPU thread
        for x in range(w):
            d = math.hypot(x - w / 2, y - h / 2)
            v = int((math.sin(d * 0.15 - t) * 0.5 + 0.5) * 255)
            img[y, x] = 0xff000000 | (v << 16) | (v << 8) | v

img = np.zeros((540, 960), dtype=np.uint32)
ripples(img, 0.0)
```

## Devices

`scramjit.device()` gives a WebGPU device when one is available and the CPU device otherwise; `scramjit.device('webgpu')` and `scramjit.device('cpu')` ask for one of them. Natively, WebGPU comes from the `wgpu` package (`pip install wgpu`), which is not a dependency. `dev.kind` says which you got.

The CPU device compiles the same kernel C to machine code, or to WebAssembly in a browser, and runs the loop on one thread. The arithmetic is the same 32-bit arithmetic, so a function written for a device works where there is no GPU, only slower. Integer results are identical; a float can differ in its last bits, because a GPU's division and `sin` are not exactly rounded.

## What a device function is

Setup statements, then one `for` over `range(...)` as the last statement. The iterations of that loop are what runs in parallel. `for` loops over `range` nested directly inside it, up to three deep, become more dimensions of the launch, as `y` and `x` do above. An inner loop whose range depends on the outer variable runs inside each thread instead.

The function returns nothing: it stores its results into arrays.

Inside, there are numbers, arrays and textures, and nothing else:

- **Numbers** are 32 bits on every device: an `int` wraps past 2³¹, and a `float` is single precision. This is the one place results differ from Python's. `//` and `%` round as Python's do, `int()` of a float out of range gives the nearest int, and an integer divided by zero gives 0.
- **Arrays** are numpy arrays of `float32`, `int32` or `uint32`, of any number of dimensions, indexed with every dimension: `a[i, j]`, not `a[i]` or a slice. Arrays of 8- and 16-bit integers can be read but not stored into. A `float64` or `int64` array is refused: nothing is narrowed for you. A `uint32` element is read as the same 32 bits in an `int`.
- **Arithmetic, comparisons, `and`/`or`/`not`, `if`/`elif`/`else`, `while`, `for` over `range`, `break`, `continue`**, conditional expressions, and tuple assignment (`a, b = b, a`).
- **`math`**: `sin`, `cos`, `tan`, the inverse and hyperbolic functions, `exp`, `log`, `log2`, `sqrt`, `pow`, `atan2`, `hypot`, `fmod`, `floor`, `ceil`, `trunc`, `fabs`, `copysign`, `isnan`, `isinf`, `isfinite`, `radians`, `degrees`, `pi` and the other constants. And the builtins `int`, `float`, `bool`, `abs`, `min`, `max`, `round`, `len`.
- **Calls of your other functions**, compiled into the kernel for the types they are called with. A function can take arrays and return a number, or several: `r, g, b = colour(t)`. No recursion.
- **Module-level numbers** are constants of the kernel, and a module-level numpy array of up to 65,536 elements is a table in it.
- **Textures** made with `dev.texture()`: `tex.sample(u, v, lod)`, `tex.load(x, y)`, `out.store(x, y, r, g, b, a)` (see [Textures](#textures)).

Lists, tuples as values, dicts, strings, objects, exceptions and numpy functions are not available: a device function works on one element at a time. What is refused raises `CompileError` with the line; there is no fallback to Python, because on a GPU there is no Python to fall back to.

## Iterations must not depend on each other

They run at once, in no order. scramjit accepts a loop when it can see that this is safe:

- A store indexes its array with every parallel loop variable, each alone in one position: `out[y, x] = ...`. So no two iterations store to one element.
- An array that is stored to is read only at that same index. To read neighbours, read from a second array.
- A variable assigned in the loop is assigned before it is read. Nothing carries from one iteration to the next, so a running total needs its own loop inside one iteration.
- No `break` or `return` out of the parallel loop; `continue` ends one iteration.

```python
@scram(device=dev)
def blur(src, out):
    for i in range(1, len(src) - 1):
        out[i] = (src[i - 1] + src[i] + src[i + 1]) / 3.0     # reads src, stores out
```

## Arrays on the device

Called with numpy arrays, a device function copies them to the device, runs, copies back the ones it stores into, and waits. That is the simple way, and the slow one when the same data is used again.

`dev.array(a)` copies an array to the device once, and `dev.array(shape=(h, w), dtype='uint32')` makes zeros there. A function called with device arrays copies nothing and, on a GPU, returns while the GPU still works.

```python
frame = dev.array(shape=(540, 960), dtype='uint32')
for i in range(100):
    ripples(frame, i * 0.1)      # queued; nothing is copied
pixels = frame.read()            # waits, then a numpy array
```

`a.write(host_array)` replaces the contents, `a.read()` copies them back, and `dev.sync()` waits for everything launched so far. `a.buffer` is the WebGPU buffer itself, for a page that draws from it without a copy, and `dev.gpu_device` is the WebGPU device itself (a `wgpu` device natively, the page's `GPUDevice` in a browser tab; `None` on the CPU), for code that records its own passes, such as a raster pass, on the device the device functions run on.

## Textures

A device function can also read textures and write one: filtered, mip-mapped sampling of an image, reading a render target that a raster pass made (an id buffer, a depth target), and writing the picture. `dev.texture(...)` makes one, and the function calls its methods.

```python
import numpy as np
import scramjit
from scramjit import scram

dev = scramjit.device()

@scram(device=dev)
def shade(albedo, ids, out, lod):
    w, h = out.size()
    for y in range(h):
        for x in range(w):
            r, g, b, a = albedo.sample((x + 0.5) / w * 4, (y + 0.5) / h * 4, lod)   # tiled: address='repeat'
            k = 1.0 if ids.load(x, y) != 0 else 0.25                               # r32uint: one value
            out.store(x, y, r * k, g * k, b * k, 1.0)

rng = np.random.default_rng(0)
albedo = dev.texture(rng.integers(0, 256, (64, 64, 4), dtype=np.uint8), address='repeat')
ids = dev.texture(np.arange(256 * 256, dtype=np.uint32).reshape(256, 256) // 97 % 2)
out = dev.texture(width=256, height=256, format='rgba8unorm', storage=True)
shade(albedo, ids, out, 0.5)
pixels = out.read()           # 256 x 256 x 4 uint8
```

In the function:

- `r, g, b, a = tex.sample(u, v, lod)` filters the texture at `(u, v)`, 0 to 1 across it, through its sampler. `lod` is the mip level of detail (0, the full size, when it is left out): a GPU's compute shaders have no derivatives to choose one. An array of layers takes the layer first, `tex.sample(layer, u, v, lod)`.
- `tex.load(x, y)` is the texel at integer `x`, `y`, unfiltered, of mip level 0 or of `tex.load(x, y, level)`; `tex.load(layer, x, y)` for an array. A texture of integers (`r32uint`, `rgba32uint`, ...) gives ints, and is only loaded.
- Both give four values, `r, g, b, a`. A one-channel texture (`r32uint`, `r32float`) gives one value too, where a number is wanted: `d = depth.load(x, y)`. The channels a format lacks are 0, and alpha is 1.
- `out.store(x, y, r, g, b, a)` writes a texel of a texture made with `storage=True` (`out.store(x, y, v)` for a one-channel one), at an `x` and `y` made of the parallel loop variables, as for an array.
- `w, h = tex.size()` (`w, h, n = ` for an array of `n` layers), and `tex.levels()`, the number of mip levels. These work before the loop too, and outside the function.

A function either writes a texture or reads it: the next device function reads what this one wrote. A texture is passed to your other functions as itself, for them to read; it is not assigned, indexed or used as a number. What is wrong is refused with `CompileError` and the line: sampling an integer texture, storing into one made without `storage=True`, a texture where an array is used or the other way round, float texel coordinates.

Making textures:

- `dev.texture(a)` copies a numpy array: `H x W x C` with 1, 2 or 4 channels (`H x W` for one), or `N x H x W x C` for an array of `N` layers (`array=True` makes `N x H x W` one too). The format follows the array: `uint8` is `rgba8unorm` (or `r8unorm`, `rg8unorm`), `float32` is `rgba32float`.., `float16` `rgba16float`.., `uint32` `r32uint`.., `int32` `r32sint`..; `format='rgba8unorm-srgb'` names another, and floats go into a normalized format converted. A float texture from an array gets all its mip levels, averaged on the CPU (`mips=False` for one level).
- The sampler is chosen with it: `filter='linear'` or `'nearest'`, `mipmap_filter=`, and `address='clamp'`, `'repeat'` or `'mirror'`. WebGPU filters only the 8- and 16-bit float formats, so an `r32float` texture is sampled with `'nearest'` (its default); for filtered floats use `format='rgba16float'`.
- `dev.texture(width=w, height=h, format='rgba8unorm', storage=True)` is one a device function writes. The formats it can be are `rgba8unorm`, `rgba8snorm`, `rgba16float`, `r32float`, `rgba32float`, `r32uint`, `rgba32uint` and `r32sint`.
- On a WebGPU device, `dev.wrap_texture(t)` takes a GPU texture made elsewhere (a `wgpu` texture natively, the page's in a browser tab), such as a raster pass's target, to read or, if it was made for storage, to write.
- `tex.read(level=0)` gives a level back as a numpy array (`await tex.read_async()` in a browser tab), `tex.write(a)` replaces one, and `tex.free()` lets it go. `tex.texture` is the WebGPU texture, for a page that draws from it.

On the CPU device the same functions do the same filtering in C, so the results agree with a GPU's to within its filtering precision (a step of 1/255 in an `rgba8unorm` picture). A GPU leaves a load or a store outside the texture undefined; check `x` and `y` against `tex.size()`.

## In a browser tab

WebGPU hands out devices asynchronously, so the page asks for one and passes it in:

```js
const adapter = await navigator.gpu.requestAdapter();
const device = await adapter.requestDevice();
pyodide.globals.set('gpu_device', device);
```

```python
dev = scramjit.device(gpu_device)
```

A browser cannot wait for the GPU in the middle of a function. Use device arrays, and read one back with `pixels = await frame.read_async()`. Where the browser can suspend WebAssembly (JSPI, in Chromium today) and the code was started with `runPythonAsync`, `read()` and host arrays work as they do natively.

Without WebGPU, `scramjit.device()` gives the CPU device, which is WebAssembly in the page.

## Seeing what was made

`f.source(*args)` is the kernel C made for those arguments' types, and on a WebGPU device `f.wgsl(*args)` is the shader.

## Limits

- Keep indices in bounds. Device functions do not raise Python index errors inside a kernel.
- Arrays use contiguous C order and must be smaller than 2 GiB. A nonempty launch requires nonempty arrays.
  Output arrays must be writable and must not overlap other arguments. Two inputs may share storage.
- WebGPU allows eight arrays in one function unless the page asks for more, and an array that is stored into cannot be passed twice in one call.
- WebGPU allows 16 textures read and 4 written in one function unless the page asks for more, and a texture that is written cannot be passed twice in one call. Cube maps, 3D textures, comparison samplers and compressed formats are not available.
- A float divided by zero is `inf` or `nan` on the CPU; on a GPU the result is whatever the driver gives.
- Only the device function itself stores into arrays; the functions it calls return values.

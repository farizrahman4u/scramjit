# Device tests in the browser

Run `python tools/sync_site.py` from the repository root with the matching Cimo checkout
next to it. Run `python -m http.server 8000 --bind 127.0.0.1` from the same directory.
Open <http://127.0.0.1:8000/tests/webgpu/page.html> in a WebGPU browser.

The page loads Pyodide 0.27.7 and NumPy from jsDelivr, then runs the shared device cases
on WebGPU and WebAssembly. The final line shows the result. Automation can wait for
`window.report.done` and read `window.report.ok`, `cases` and `errors`.
To use an offline copy of Pyodide including the NumPy wheel, serve it under
`/pyodide/` and append `?local` to the page URL.

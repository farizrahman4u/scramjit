// tests/device_cases.py in a browser tab: Pyodide, this checkout's scramjit and a one-file cimo, on the tab's
// WebGPU device and on the CPU device (WebAssembly). Serve the checkout root and open /tests/webgpu/page.html.
const PYODIDE = location.search === '?local' ? new URL('/pyodide/', location).href
  : 'https://cdn.jsdelivr.net/pyodide/v0.27.7/full/';
const report = window.report = { done: false, ok: false, errors: [] };
const log = s => { document.getElementById('out').textContent += s + '\n'; };
const text = async u => { const r = await fetch(u, { cache: 'no-store' }); if (!r.ok) throw new Error(u + ': ' + r.status); return r.text(); };
try {
  const t0 = performance.now();
  const { loadPyodide } = await import(PYODIDE + 'pyodide.mjs');
  const py = await loadPyodide({ indexURL: PYODIDE });
  await py.loadPackage('numpy', { messageCallback: () => {} });
  py.FS.mkdirTree('/w/scramjit');
  py.FS.writeFile('/w/cimo.py', await text('/docs/py/cimo.py'));
  for (const f of await (await fetch('/docs/py/scramjit.json')).json()) if (f.endsWith('.py')) py.FS.writeFile('/w/scramjit/' + f, await text('/docs/py/scramjit/' + f));
  py.FS.writeFile('/w/device_cases.py', await text('/tests/device_cases.py'));
  py.FS.writeFile('/w/web_cases.py', await text('/tests/webgpu/web_cases.py'));
  py.runPython("import sys; sys.path.insert(0, '/w')");
  report.bootMs = Math.round(performance.now() - t0);
  let device = null;
  const adapter = navigator.gpu ? await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }) : null;
  if (adapter) {
    device = await adapter.requestDevice();
    device.addEventListener('uncapturederror', e => report.errors.push('uncaptured: ' + e.error.message));
    const i = adapter.info || {};
    report.adapter = { vendor: i.vendor, architecture: i.architecture, software: !!i.isFallbackAdapter };
  } else report.errors.push('no WebGPU adapter');
  py.globals.set('js_device', device);
  const res = JSON.parse(await py.runPythonAsync('import web_cases\nawait web_cases.main(js_device)'));
  Object.assign(report, res);
  report.ok = !report.errors.length && res.cases.every(c => c.ok);
  for (const c of res.cases) log(`${c.ok ? 'ok  ' : 'FAIL'} ${c.device} ${c.name} ${c.ok ? c.ms + ' ms' : JSON.stringify(c.error || c.bad)}`);
} catch (e) {
  report.errors.push(String(e && e.message || e));
  log('error: ' + e);
}
report.done = true;
log(report.ok ? 'all passed' : 'FAILED');

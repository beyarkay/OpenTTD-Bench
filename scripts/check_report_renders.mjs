// Execute a generated report in a real DOM and report what actually drew.
//
// Static assertions about script ordering are not the same as the charts
// appearing: the first version of this page ordered its tags plausibly and still
// rendered six empty canvases, because every registration threw before the
// registry existed. This runs the page and counts the charts Chart.js built.
import { readFileSync } from 'node:fs';
import { JSDOM, VirtualConsole } from 'jsdom';

const file = process.argv[2];
const errors = [];
const virtualConsole = new VirtualConsole();
virtualConsole.on('jsdomError', (error) => errors.push(String(error.message || error)));
virtualConsole.on('error', (...args) => errors.push(args.join(' ')));

const dom = new JSDOM(readFileSync(file, 'utf8'), {
  runScripts: 'dangerously',
  pretendToBeVisual: true,
  virtualConsole,
});

// Chart.js needs a 2D context; jsdom's canvas has none unless node-canvas is
// installed. Stub enough of one that construction succeeds, so this measures the
// page's own logic rather than the absence of a canvas backend.
// jsdom has no ResizeObserver, which Chart.js uses for `responsive: true`. Every
// browser has had it since 2020, so this is a gap in the harness rather than in
// the page.
dom.window.ResizeObserver = class {
  observe() {}
  unobserve() {}
  disconnect() {}
};

// Chart.js only accepts a context whose `.canvas` is the element it was asked
// about, so the stub has to be built per element rather than shared.
dom.window.HTMLCanvasElement.prototype.getContext = function () {
  if (!this.__stubContext) {
    const element = this;
    this.__stubContext = new Proxy({}, {
      get: (_target, prop) => {
        if (prop === 'canvas') return element;
        if (prop === 'measureText') return () => ({ width: 10 });
        if (prop === 'getImageData') return () => ({ data: new Uint8ClampedArray(4) });
        if (prop === 'createLinearGradient') return () => ({ addColorStop() {} });
        if (prop === 'save' || prop === 'restore') return () => {};
        return () => {};
      },
      set: () => true,
    });
  }
  return this.__stubContext;
};

await new Promise((resolve) => {
  if (dom.window.document.readyState === 'complete') resolve();
  else dom.window.addEventListener('load', resolve);
});
await new Promise((resolve) => setTimeout(resolve, 300));

const { window } = dom;
const canvases = window.document.querySelectorAll('canvas').length;
const registered = (window.benchCharts || []).length;
const Chart = window.Chart;
const built = Chart ? Object.keys(Chart.instances || {}).length : 0;
const drawn = Chart
  ? [...window.document.querySelectorAll('canvas')].filter((c) => Chart.getChart(c)).length
  : 0;

console.log(JSON.stringify({
  canvases,
  chartjs_loaded: Boolean(Chart),
  registered,
  drawn,
  errors: errors.slice(0, 5),
}, null, 2));

process.exit(drawn === canvases && canvases > 0 && errors.length === 0 ? 0 : 1);

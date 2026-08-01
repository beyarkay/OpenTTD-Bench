// Execute a generated report in a real DOM and report what actually drew.
//
// Static assertions about script ordering are not the same as the charts
// appearing: an earlier version of this page ordered its tags plausibly and
// still rendered six empty boxes, because every registration threw before the
// registry existed. This runs the page and counts the plots Plotly built.
//
//   node scripts/check_report_renders.mjs results/<run-id>/report.html
//
// Needs jsdom, which is not a benchmark dependency: `npm install jsdom` in a
// scratch directory and run it from there.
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

// Plotly measures text to lay out axes, which jsdom's SVG cannot do. These stubs
// give it plausible numbers so layout completes, which keeps this a test of the
// page's own logic rather than of jsdom's SVG support.
// jsdom has no ResizeObserver, which Plotly uses for `responsive: true`. Every
// browser has had it since 2020, so this is a gap in the harness rather than in
// the page.
dom.window.ResizeObserver = class {
  observe() {}
  unobserve() {}
  disconnect() {}
};

// Plotly probes for a 2D context while measuring; the stub has to be built per
// element because anything reading `.canvas` expects the element it asked about.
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
const boxes = window.document.querySelectorAll('.chart-box').length;
const registered = (window.benchCharts || []).length;
// Plotly stamps this class on every element it has drawn into, so counting it
// measures charts that actually rendered rather than containers that exist.
const drawn = window.document.querySelectorAll('.js-plotly-plot').length;
const traces = [...window.document.querySelectorAll('.js-plotly-plot')]
  .reduce((total, node) => total + ((node.data || []).length), 0);

console.log(JSON.stringify({
  boxes,
  plotly_loaded: Boolean(window.Plotly),
  registered,
  drawn,
  traces,
  errors: errors.slice(0, 5),
}, null, 2));

process.exit(drawn === boxes && boxes > 0 && errors.length === 0 ? 0 : 1);

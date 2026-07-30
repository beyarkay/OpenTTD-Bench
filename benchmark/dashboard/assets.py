"""Inline CSS for the generated HTML.

Inlined rather than linked so a report is a single self-contained file that works
from disk, from a zip, or attached to an issue -- with no network access at view
time. Both light and dark are supported through ``prefers-color-scheme`` and an
explicit ``data-theme`` override, so the report is readable wherever it is opened.
"""

from __future__ import annotations

STYLES = """
:root {
  --bg: #fbfaf8;
  --surface: #ffffff;
  --surface-alt: #f4f2ee;
  --border: #ddd8d0;
  --text: #22201d;
  --text-muted: #6b6560;
  --accent: #3d7dd6;
  --warn-bg: #fdf3e2;
  --warn-border: #e0b878;
  --warn-text: #6b4a12;
  --good: #2e8b6f;
  --bad: #c2483f;
  --grid: #e8e4dd;
  --mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #17161a;
    --surface: #1e1d22;
    --surface-alt: #26252b;
    --border: #35333b;
    --text: #e9e6e1;
    --text-muted: #9d978f;
    --accent: #6ea3e8;
    --warn-bg: #33280f;
    --warn-border: #7a5c1e;
    --warn-text: #f0d9a8;
    --good: #55b394;
    --bad: #e0796e;
    --grid: #2e2d34;
  }
}
:root[data-theme="dark"] {
  --bg: #17161a; --surface: #1e1d22; --surface-alt: #26252b; --border: #35333b;
  --text: #e9e6e1; --text-muted: #9d978f; --accent: #6ea3e8;
  --warn-bg: #33280f; --warn-border: #7a5c1e; --warn-text: #f0d9a8;
  --good: #55b394; --bad: #e0796e; --grid: #2e2d34;
}
:root[data-theme="light"] {
  --bg: #fbfaf8; --surface: #ffffff; --surface-alt: #f4f2ee; --border: #ddd8d0;
  --text: #22201d; --text-muted: #6b6560; --accent: #3d7dd6;
  --warn-bg: #fdf3e2; --warn-border: #e0b878; --warn-text: #6b4a12;
  --good: #2e8b6f; --bad: #c2483f; --grid: #e8e4dd;
}

* { box-sizing: border-box; }
body {
  margin: 0; padding: 0 1.25rem 4rem;
  background: var(--bg); color: var(--text);
  font: 15px/1.6 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}
.wrap { max-width: 1120px; margin: 0 auto; }
header { padding: 2rem 0 1rem; border-bottom: 1px solid var(--border); margin-bottom: 1.5rem; }
h1 { margin: 0 0 .4rem; font-size: 1.6rem; letter-spacing: -0.01em; }
h2 { margin: 2.2rem 0 .8rem; font-size: 1.2rem; }
h3 { margin: 1.6rem 0 .5rem; font-size: 1rem; color: var(--text-muted);
     text-transform: uppercase; letter-spacing: .06em; }
p { margin: .5rem 0; }
a { color: var(--accent); }
code, .mono { font-family: var(--mono); font-size: .88em; }

.subtitle { color: var(--text-muted); margin: 0; }
.tiles { display: grid; gap: .75rem; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); margin: 1rem 0 1.5rem; }
.tile { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: .8rem .9rem; }
.tile .label { font-size: .74rem; text-transform: uppercase; letter-spacing: .06em; color: var(--text-muted); }
.tile .value { font-size: 1.35rem; font-weight: 600; margin-top: .2rem; font-variant-numeric: tabular-nums; }
.tile .note { font-size: .78rem; color: var(--text-muted); margin-top: .15rem; }

.panel { background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
         padding: 1rem 1.1rem; margin: 1rem 0; }
.scroll { overflow-x: auto; -webkit-overflow-scrolling: touch; }

table { border-collapse: collapse; width: 100%; font-size: .88rem; }
th, td { text-align: left; padding: .45rem .6rem; border-bottom: 1px solid var(--border); }
th { font-weight: 600; color: var(--text-muted); font-size: .76rem;
     text-transform: uppercase; letter-spacing: .05em; white-space: nowrap; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; font-family: var(--mono); }
tbody tr:hover { background: var(--surface-alt); }
tbody tr:last-child td { border-bottom: none; }

.warning { background: var(--warn-bg); border: 1px solid var(--warn-border); color: var(--warn-text);
           border-radius: 6px; padding: .6rem .8rem; margin: .8rem 0; font-size: .88rem; }
.warning strong { font-weight: 600; }
.pill { display: inline-block; padding: .1rem .45rem; border-radius: 999px; font-size: .72rem;
        border: 1px solid var(--border); color: var(--text-muted); background: var(--surface-alt); }
.pill.good { color: var(--good); border-color: var(--good); }
.pill.bad { color: var(--bad); border-color: var(--bad); }
.muted { color: var(--text-muted); }
.small { font-size: .82rem; }

.chart { width: 100%; height: auto; display: block; margin: .5rem 0; }
.chart-title { fill: var(--text); font-size: 12px; font-weight: 600; }
.grid { stroke: var(--grid); stroke-width: 1; }
.axis { stroke: var(--border); stroke-width: 1; }
.zero-line { stroke: var(--text-muted); stroke-width: 1; stroke-dasharray: 3 3; }
.tick { fill: var(--text-muted); font-size: 10px; }
.tick-y { text-anchor: end; }
.axis-label { text-anchor: middle; }
.series-label { font-size: 11px; font-weight: 600; }
.value-label { fill: var(--text-muted); font-size: 10px; font-family: var(--mono); }
.ci { stroke: var(--text); stroke-width: 1.5; opacity: .65; }
.sparkline { color: var(--accent); vertical-align: middle; }

details { margin: .6rem 0; }
summary { cursor: pointer; font-weight: 600; padding: .3rem 0; }
summary:hover { color: var(--accent); }

footer { margin-top: 3rem; padding-top: 1rem; border-top: 1px solid var(--border);
         color: var(--text-muted); font-size: .82rem; }
"""


def style_tag() -> str:
    return f"<style>{STYLES}</style>"

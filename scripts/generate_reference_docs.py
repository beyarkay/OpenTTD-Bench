#!/usr/bin/env python3
"""Regenerate the complete reference tables inside the documentation.

Two of the documents make a completeness claim -- ``protocol.md`` describes the
action vocabulary and ``metrics.md`` describes the metric catalogue -- and a
hand-maintained list of 20 actions and 140-odd metrics silently drifts. So the
prose is written by hand and the tables are generated, delimited by markers:

    <!-- BEGIN GENERATED: actions -->
    ...
    <!-- END GENERATED: actions -->

Everything outside the markers is left untouched. ``tests/`` asserts that every
action and metric appears in its document, so a forgotten regeneration is a test
failure rather than a stale page.

Usage::

    python scripts/generate_reference_docs.py          # rewrite in place
    python scripts/generate_reference_docs.py --check   # fail if out of date
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from benchmark.env.actions import ACTIONS, ACTIONS_BY_CATEGORY  # noqa: E402
from benchmark.metrics import CATEGORIES, registry  # noqa: E402

DOCS = REPO / "benchmark" / "docs"


def _escape(text: str) -> str:
    """Make text safe inside a Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ").strip()


def _field_list(spec) -> str:
    parts = []
    for name in sorted(spec.properties):
        if name == "action":
            continue
        marker = "**" if name in spec.required else ""
        parts.append(f"{marker}`{name}`{marker}")
    return ", ".join(parts) or "—"


def actions_table() -> str:
    lines = [
        "Required fields are shown in bold. Every action is an exact JSON object; "
        "unknown fields are rejected rather than ignored.",
        "",
    ]
    for category in sorted(ACTIONS_BY_CATEGORY):
        lines.append(f"### {category.replace('_', ' ').title()}")
        lines.append("")
        lines.append("| Action | Fields | Mutating | Description |")
        lines.append("|---|---|---|---|")
        for name in ACTIONS_BY_CATEGORY[category]:
            spec = ACTIONS[name]
            lines.append(
                f"| `{name}` | {_field_list(spec)} | "
                f"{'yes' if spec.mutating else 'no'} | {_escape(spec.summary)} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def metrics_table() -> str:
    specs = registry()
    lines = [
        f"All {len(specs)} metrics, generated from the registry. `direction` is the "
        "sense in which a larger value is better; `—` marks descriptive figures that "
        "are reported but never scored.",
        "",
    ]
    for category in CATEGORIES:
        in_category = sorted(
            (spec for spec in specs.values() if spec.category == category),
            key=lambda spec: spec.name,
        )
        if not in_category:
            continue
        heading = category.replace("_", " ").title()
        note = ""
        if category == "subjective":
            note = (
                " These are heuristics whose definition is a judgement call. They are "
                "excluded from the composite score and reported separately."
            )
        lines.append(f"### {heading} ({len(in_category)}){note}")
        lines.append("")
        lines.append("| Metric | Unit | Direction | Definition |")
        lines.append("|---|---|---|---|")
        for spec in in_category:
            direction = (
                "higher"
                if spec.higher_is_better is True
                else "lower"
                if spec.higher_is_better is False
                else "—"
            )
            lines.append(
                f"| `{spec.name}` | {_escape(spec.unit) or '—'} | {direction} | "
                f"{_escape(spec.description)} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


SECTIONS = {
    "actions": (DOCS / "protocol.md", actions_table),
    "metrics": (DOCS / "metrics.md", metrics_table),
}


def render(path: Path, marker: str, body: str) -> str:
    begin = f"<!-- BEGIN GENERATED: {marker} -->"
    end = f"<!-- END GENERATED: {marker} -->"
    text = path.read_text(encoding="utf-8")
    block = f"{begin}\n\n{body}\n{end}"
    if begin in text and end in text:
        head, _, rest = text.partition(begin)
        _, _, tail = rest.partition(end)
        return f"{head}{block}{tail}"
    separator = "" if text.endswith("\n\n") else "\n" if text.endswith("\n") else "\n\n"
    return f"{text}{separator}\n{block}\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="exit non-zero if a document is out of date"
    )
    args = parser.parse_args()

    stale: list[str] = []
    for marker, (path, builder) in SECTIONS.items():
        updated = render(path, marker, builder())
        if updated == path.read_text(encoding="utf-8"):
            continue
        if args.check:
            stale.append(str(path.relative_to(REPO)))
        else:
            path.write_text(updated, encoding="utf-8")
            print(f"updated {path.relative_to(REPO)} ({marker})")

    if stale:
        print(
            "out of date: "
            + ", ".join(stale)
            + "\nrun: python scripts/generate_reference_docs.py",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

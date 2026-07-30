#!/usr/bin/env python3
"""Assert every relative link in the documentation resolves.

Documentation rots quietly: a renamed or deleted page leaves links that still
look fine in a diff. This is the check that made deleting ``simulator.md`` safe.

    python scripts/check_doc_links.py benchmark/docs README.md
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

LINK = re.compile(r"\]\(([^)]+)\)")


def broken_links(paths: list[pathlib.Path]) -> list[str]:
    broken: list[str] = []
    for path in paths:
        for target in LINK.findall(path.read_text(encoding="utf-8")):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            resolved = (path.parent / target.split("#", 1)[0]).resolve()
            if not resolved.exists():
                broken.append(f"{path}: {target}")
    return broken


def collect(roots: list[str]) -> list[pathlib.Path]:
    paths: list[pathlib.Path] = []
    for root in roots:
        candidate = pathlib.Path(root)
        paths.extend(sorted(candidate.glob("*.md")) if candidate.is_dir() else [candidate])
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", help="markdown files or directories of them")
    args = parser.parse_args(argv)

    paths = collect(args.roots)
    if not paths:
        print(f"FAIL no markdown found under {args.roots}", file=sys.stderr)
        return 1

    broken = broken_links(paths)
    if broken:
        print("FAIL broken links:", *broken, sep="\n  ", file=sys.stderr)
        return 1
    print(f"OK   {len(paths)} file(s), every internal link resolves")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

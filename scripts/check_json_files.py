#!/usr/bin/env python3
"""Assert a directory holds at least one JSON file and that all of them parse.

Used on the exported wire schemas: an export step that wrote nothing, or wrote
something malformed, would otherwise pass silently and only be discovered by
whoever tried to validate against the result.

    python scripts/check_json_files.py ci-schemas
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", help="directory of .json files")
    args = parser.parse_args(argv)

    files = sorted(pathlib.Path(args.directory).glob("*.json"))
    if not files:
        print(f"FAIL no JSON files under {args.directory}", file=sys.stderr)
        return 1

    for path in files:
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            print(f"FAIL {path}: {error}", file=sys.stderr)
            return 1

    print(f"OK   {len(files)} JSON file(s) valid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

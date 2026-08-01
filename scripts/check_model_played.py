#!/usr/bin/env python3
"""Assert a real model actually played, rather than the run merely finishing.

A run against a live provider can exit zero while the model returned nothing
usable: empty responses, zero output tokens, every turn unparsed. Those are the
failures worth catching, because they mean the prompt, the parser or the provider
adapter is broken -- not that the model is bad at the game.

    python scripts/check_model_played.py ci-llm --provider anthropic
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from benchmark.core.jsonio import read_json


class CheckFailed(AssertionError):
    """Raised when the recorded run does not show a model playing."""


def check(results_dir: pathlib.Path, *, provider: str | None) -> None:
    runs = sorted(path for path in results_dir.glob("*") if path.is_dir())
    if not runs:
        raise CheckFailed(f"no run directory under {results_dir}")
    run = runs[0]

    summary = read_json(run / "run_summary.json")
    manifest = summary["manifest"]

    # The manifest must record what was actually negotiated, not what was asked
    # for: several current models reject sampling parameters outright.
    print("capabilities:", manifest["provider"]["capabilities"])
    if provider and manifest["provider"]["provider"] != provider:
        raise CheckFailed(
            f"manifest records provider {manifest['provider']['provider']!r}, expected {provider!r}"
        )

    episodes = sorted(run.glob("episodes/*/seed-*"))
    if not episodes:
        raise CheckFailed("no episodes recorded")
    turns = sorted((episodes[0] / "turns").glob("turn-*"))
    if not turns:
        raise CheckFailed("no turns recorded")

    parsed_ok = 0
    actions = 0
    for turn in turns:
        record = read_json(turn / "turn.json")
        parsed_ok += bool(record["parse_ok"])
        actions += len(read_json(turn / "parsed_actions.json").get("validation") or [])
        if record["usage"]["output_tokens"] <= 0:
            raise CheckFailed(f"{turn.name}: the model produced no output tokens")
        if not (turn / "response.txt").read_text(encoding="utf-8").strip():
            raise CheckFailed(f"{turn.name}: the recorded response is empty")

    print(f"{parsed_ok}/{len(turns)} turns parsed, {actions} actions proposed")
    if parsed_ok == 0:
        raise CheckFailed(
            "the model never produced a parseable response; the prompt, the parser "
            "or the provider adapter is broken"
        )
    if summary["cost_usd"] < 0:
        raise CheckFailed(f"negative cost recorded: {summary['cost_usd']}")
    print(f"OK   cost ${summary['cost_usd']:.4f}, {summary['usage']['total_tokens']} tokens")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", help="directory holding the run directories")
    parser.add_argument("--provider", help="provider name the manifest must record")
    args = parser.parse_args(argv)
    try:
        check(pathlib.Path(args.results_dir), provider=args.provider)
    except CheckFailed as error:
        print(f"FAIL {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

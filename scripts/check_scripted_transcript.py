#!/usr/bin/env python3
"""Assert a scripted run recorded exactly what the script said.

``configs/ci-mock.json`` drives the harness with a fixed sequence of replies that
deliberately contains an invalid action and an unparseable turn. This checks the
transcript proves both paths ran, rather than trusting that the run exited zero:
a harness that silently dropped the bad action, or retried without counting the
retry, would still finish successfully and report nothing amiss.

    python scripts/check_scripted_transcript.py ci-results
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from benchmark.core.jsonio import read_json


class CheckFailed(AssertionError):
    """Raised when the recorded transcript does not match the script."""


def check(results_dir: pathlib.Path) -> None:
    episodes = sorted(results_dir.glob("*/episodes/*/seed-0"))
    if not episodes:
        raise CheckFailed(f"no seed-0 episode recorded under {results_dir}")
    episode = episodes[0]

    first = read_json(episode / "turns" / "turn-0001" / "parsed_actions.json")
    names = [entry["action"]["action"] for entry in first["validation"]]
    if names != ["TakeLoan", "NotARealAction"]:
        raise CheckFailed(f"turn 1 recorded {names}, expected the two scripted actions")
    if first["validation"][0]["accepted"] is not True:
        raise CheckFailed("the valid scripted action was not accepted")
    if first["validation"][1]["accepted"] is not False:
        raise CheckFailed("the deliberately invalid action was accepted")
    if "NotARealAction" not in first["validation"][1]["errors"][0]:
        raise CheckFailed("the rejection does not name the action it rejected")

    # Turn 2's scripted reply is prose. The repair retry supplies JSON, and both
    # calls must be counted rather than the failure being hidden.
    second = read_json(episode / "turns" / "turn-0002" / "turn.json")
    if second["provider_calls"] != 2:
        raise CheckFailed(
            f"turn 2 recorded {second['provider_calls']} provider call(s); the "
            "unparseable reply and its repair retry should both be counted"
        )

    print(f"OK   {episode}: scripted transcript recorded exactly as written")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", help="directory holding the run directories")
    args = parser.parse_args(argv)
    try:
        check(pathlib.Path(args.results_dir))
    except CheckFailed as error:
        print(f"FAIL {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

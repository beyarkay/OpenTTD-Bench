#!/usr/bin/env python3
"""Assert that a completed run is well formed.

CI needs more than "the command exited zero". A run can finish successfully while
recording nothing useful: prompts that never reached a model, rejections with no
explanation, aggregates built from one seed. This checks the invariants the
benchmark actually promises, against the artefacts on disk.

Usage::

    python scripts/check_run.py results/<run-id> [--min-seeds 2] [--expect-rejections]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from benchmark.core.jsonio import read_json, read_jsonl  # noqa: E402
from benchmark.metrics import metric_names  # noqa: E402

#: Every turn must record all six. This is the "nothing hidden" promise, checked.
TURN_ARTEFACTS = (
    "state.json",
    "prompt.txt",
    "response.txt",
    "parsed_actions.json",
    "metrics.json",
    "turn.json",
)


class CheckFailed(AssertionError):
    """Raised when a run does not meet the benchmark's own guarantees."""


def check(run_dir: Path, *, min_seeds: int, expect_rejections: bool) -> list[str]:
    notes: list[str] = []

    for name in ("manifest.json", "run_summary.json", "report.html"):
        if not (run_dir / name).exists():
            raise CheckFailed(f"{run_dir} has no {name}")

    manifest = read_json(run_dir / "manifest.json")
    for key in ("versions", "provider", "agent_config", "prompt", "scenarios", "host"):
        if key not in manifest:
            raise CheckFailed(f"manifest is missing {key!r}")
    if not manifest["agent_config"].get("digest"):
        raise CheckFailed("the manifest records no agent-config digest, so results "
                          "cannot be attributed to a model rather than to scaffolding")

    summary = read_json(run_dir / "run_summary.json")
    aggregate = summary.get("aggregate") or {}
    episodes = sorted((run_dir / "episodes").glob("*/seed-*"))
    if not episodes:
        raise CheckFailed("the run recorded no episodes")
    notes.append(f"{len(episodes)} episode(s)")

    total_turns = 0
    total_actions = 0
    rejections = 0
    parse_failures = 0
    repairs = 0

    for episode in episodes:
        turns = sorted((episode / "turns").glob("turn-*"))
        if not turns:
            raise CheckFailed(f"{episode} recorded no turns")
        total_turns += len(turns)

        for turn in turns:
            missing = [name for name in TURN_ARTEFACTS if not (turn / name).exists()]
            if missing:
                raise CheckFailed(f"{turn} is missing {missing}")
            if not (turn / "prompt.txt").read_text(encoding="utf-8").strip():
                raise CheckFailed(f"{turn} recorded an empty prompt")

            record = read_json(turn / "turn.json")
            if not record.get("parse_ok", True):
                parse_failures += 1
                if not record.get("parse_error"):
                    raise CheckFailed(f"{turn} failed to parse but recorded no reason")
            if int(record.get("provider_calls", 1)) > 1:
                repairs += 1

            parsed = read_json(turn / "parsed_actions.json")
            for entry in parsed.get("validation") or []:
                total_actions += 1
                if not entry.get("accepted"):
                    rejections += 1
                    if not entry.get("errors"):
                        raise CheckFailed(
                            f"{turn} rejected {entry.get('action')} with no explanation; "
                            "a rejection the agent cannot learn from is a silent failure"
                        )

            metrics = read_json(turn / "metrics.json")
            if not metrics:
                raise CheckFailed(f"{turn} recorded no metrics")

        replay = read_jsonl(episode / "replay.jsonl")
        if len(replay) != len(turns):
            raise CheckFailed(
                f"{episode}: {len(replay)} replay records for {len(turns)} turns"
            )
        # State digests are recorded empty: reproducing a recorded episode would
        # need a portable savegame, and OpenTTD has none. Assert they are
        # uniformly empty rather than sometimes present, so a half-implemented
        # digest can never be mistaken for a reproducibility guarantee.
        digests = [bool(record.get("state_digest")) for record in replay]
        if any(digests):
            raise CheckFailed(
                f"{episode} has replay records carrying state digests; OpenTTD cannot "
                "produce one that means anything, so a non-empty digest is a bug"
            )

    notes.append(f"{total_turns} turns, {total_actions} actions, {rejections} rejected")
    notes.append(f"{parse_failures} unparseable response(s), {repairs} repair retry/ies")

    if expect_rejections and rejections == 0:
        raise CheckFailed(
            "expected at least one rejected action; the scripted run includes an "
            "invalid action precisely so the rejection path is exercised"
        )

    # Aggregation must describe a distribution, not a single sample presented as one.
    composite = aggregate.get("overall_composite") or {}
    if int(composite.get("n", 0)) < min_seeds:
        raise CheckFailed(
            f"aggregate covers {composite.get('n')} episode(s), expected at least {min_seeds}"
        )
    if not 0.0 <= float(composite.get("mean", -1)) <= 1.0:
        raise CheckFailed(f"composite mean {composite.get('mean')} is outside 0..1")
    # The warning has three states and all of them are meaningful: no variance
    # estimate at all (n=1), a very wide interval (n=2), and quiet (n>=3).
    warning = composite.get("single_seed_warning") or ""
    sample = int(composite.get("n", 0))
    if sample < 3 and not warning:
        raise CheckFailed(f"n={sample} but the aggregate carries no small-sample warning")
    if sample >= 3 and warning:
        raise CheckFailed(f"n={sample} should not warn about sample size, got {warning!r}")
    notes.append(
        f"composite {composite.get('mean'):.4f} "
        f"(95% CI {composite.get('ci95_low'):.4f}-{composite.get('ci95_high'):.4f}, "
        f"n={composite.get('n')})"
    )

    # Every metric must be present for every scenario, or aggregation has holes.
    expected_metrics = set(metric_names())
    for scenario_id, data in (aggregate.get("scenarios") or {}).items():
        recorded = set(data.get("metrics") or {})
        missing = expected_metrics - recorded
        if missing:
            raise CheckFailed(f"{scenario_id} is missing {len(missing)} metrics, e.g. "
                              f"{sorted(missing)[:3]}")
        if not (data.get("composite") or {}).get("group_scores"):
            raise CheckFailed(f"{scenario_id} publishes a composite with no group breakdown")

    report = (run_dir / "report.html").read_text(encoding="utf-8")
    if "<script src" in report or "@import" in report:
        raise CheckFailed("the report pulls in external assets; it must be self-contained")
    if "subjective" not in report.lower():
        raise CheckFailed("the report does not separate subjective metrics")

    return notes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="a results/<run-id> directory")
    parser.add_argument("--min-seeds", type=int, default=1)
    parser.add_argument(
        "--expect-rejections",
        action="store_true",
        help="require at least one rejected action (for scripted runs that include one)",
    )
    args = parser.parse_args()

    try:
        notes = check(
            Path(args.run_dir),
            min_seeds=args.min_seeds,
            expect_rejections=args.expect_rejections,
        )
    except CheckFailed as error:
        print(f"FAIL {args.run_dir}: {error}", file=sys.stderr)
        return 1
    print(f"OK   {args.run_dir}")
    for note in notes:
        print(f"     {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Command-line interface.

``python -m benchmark <verb>``. Every verb is a thin wrapper over the library, so
anything the CLI can do is also reachable from Python -- and nothing is only
reachable from the CLI.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

from ..core.jsonio import dumps, write_json
from ..version import BENCHMARK_VERSION, version_manifest
from .config import AgentConfig, ConfigError, ProviderConfig, RunConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m benchmark",
        description="OpenTTD-Bench: a long-horizon strategic planning benchmark for LLMs.",
    )
    parser.add_argument("--version", action="version", version=f"OpenTTD-Bench {BENCHMARK_VERSION}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # -- run ---------------------------------------------------------------
    run = subparsers.add_parser("run", help="run a benchmark")
    run.add_argument("--config", help="path to a run config (JSON, or YAML if PyYAML is installed)")
    run.add_argument("--provider", help="provider name, e.g. anthropic")
    run.add_argument("--model", help="model identifier")
    run.add_argument("--run-name", help="label for the run")
    run.add_argument("--scenario", action="append", dest="scenarios", help="scenario id (repeatable)")
    run.add_argument("--suite", help="scenario suite: 'all' or a family name")
    run.add_argument("--seed", action="append", type=int, dest="seeds", help="seed (repeatable)")
    run.add_argument("--turns", type=int, help="override the per-scenario turn count")
    run.add_argument("--memory", choices=("stateless", "stateful"), help="memory mode")
    run.add_argument("--memory-budget", help="memory budget: 16k, 64k, 256k, 1m or an integer")
    run.add_argument(
        "--thinking",
        choices=("none", "short", "medium", "long", "unlimited"),
        help="thinking budget",
    )
    run.add_argument("--temperature", type=float, help="only for models that accept it")
    run.add_argument("--top-p", type=float, help="only for models that accept it")
    run.add_argument("--max-output-tokens", type=int)
    run.add_argument("--output-dir", help="where results are written")
    run.add_argument(
        "--no-resume",
        action="store_true",
        help="replay episodes that already have results, instead of skipping them",
    )
    run.add_argument("--fail-fast", action="store_true", help="stop on the first episode failure")
    run.add_argument("--quiet", action="store_true", help="suppress progress output")
    run.add_argument(
        "--compare",
        metavar="FILE",
        help="rebuild this comparison page after every turn, so it tracks the run "
        "as it happens rather than only once it finishes",
    )
    run.add_argument(
        "--compare-from",
        action="append",
        metavar="DIR",
        help="a directory of runs to include in --compare; repeatable. Defaults to "
        "the parent of this run's output directory, where sibling runs usually live",
    )

    # -- dashboard ---------------------------------------------------------
    dashboard = subparsers.add_parser("dashboard", help="build the cross-run dashboard/leaderboard")
    dashboard.add_argument("results_dir", help="directory containing run subdirectories")
    dashboard.add_argument("--output-dir", help="where to write index.html and leaderboard.json")

    # -- comparison --------------------------------------------------------
    compare = subparsers.add_parser(
        "compare", help="build one page comparing every run, a line per episode"
    )
    compare.add_argument(
        "results_dir",
        nargs="+",
        help="one or more directories containing runs or run summaries; runs still "
        "in progress are included and labelled",
    )
    compare.add_argument("--output", help="where to write compare.html")

    # -- replay ------------------------------------------------------------
    replay = subparsers.add_parser("replay", help="render the static replay viewer")
    replay.add_argument("path", help="a run directory or a single episode directory")
    replay.add_argument("--output", help="output path (single episode only)")

    # -- introspection -----------------------------------------------------
    listing = subparsers.add_parser("list", help="list scenarios, metrics or providers")
    listing.add_argument("what", choices=("scenarios", "metrics", "providers", "actions", "versions"))
    listing.add_argument("--json", action="store_true")

    export = subparsers.add_parser(
        "export-schema", help="write the action and observation schemas to a directory"
    )
    export.add_argument("output_dir")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        handler = {
            "run": _cmd_run,
            "dashboard": _cmd_dashboard,
            "compare": _cmd_compare,
            "replay": _cmd_replay,
            "list": _cmd_list,
            "export-schema": _cmd_export_schema,
        }[args.command]
        return handler(args)
    except (ConfigError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except FileNotFoundError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


# ==========================================================================
# run
# ==========================================================================


def _cmd_run(args: argparse.Namespace) -> int:
    from .runner import BenchmarkRunner

    config = _config_from_args(args)
    progress = (lambda message: None) if args.quiet else (lambda message: print(message, flush=True))

    rebuild = _comparison_rebuilder(args, config)
    runner = BenchmarkRunner(config, progress=progress, after_turn=rebuild)
    try:
        summary = runner.run()
    finally:
        runner.close()

    aggregate = summary.get("aggregate", {}).get("overall_headline", {})
    print()
    print(f"run          {summary['run_id']}")
    print(f"output       {config.output_path}")
    print(f"episodes     {summary['episode_count']} ({summary['failed_episode_count']} failed)")
    print(
        f"value        £{aggregate.get('mean', 0):,.0f} "
        f"(95% CI £{aggregate.get('ci95_low', 0):,.0f}-£{aggregate.get('ci95_high', 0):,.0f}, "
        f"n={aggregate.get('n', 0)})"
    )
    if aggregate.get("single_seed_warning"):
        print(f"WARNING      {aggregate['single_seed_warning']}")
    print(f"cost         ${summary.get('cost_usd', 0):.4f}")
    print(f"report       {config.output_path / 'report.html'}")

    if rebuild is not None:
        rebuild()
        print(f"comparison   {args.compare}")
    return 1 if summary["failed_episode_count"] and args.fail_fast else 0


def _comparison_rebuilder(args: argparse.Namespace, config) -> "Callable[[], None] | None":
    """Something to call after each turn that keeps a comparison page current.

    Rebuilding by hand is the step that gets forgotten, and then a page quietly
    describes an older run. It is cheap enough to do every turn -- the page is
    built from artefacts already on disk, against a turn that takes about a
    minute -- so the page tracks a run as it happens.
    """
    if not getattr(args, "compare", None):
        return None
    from ..dashboard.compare import build_comparison

    sources = [Path(directory) for directory in (args.compare_from or [])]
    if not sources:
        # Runs are usually filed as siblings under one directory, so that is the
        # useful default when nothing else is said.
        sources = [config.output_path.parent]
    destination = args.compare

    def rebuild() -> None:
        build_comparison(*sources, output=destination)

    return rebuild


def _config_from_args(args: argparse.Namespace) -> RunConfig:
    """Build a RunConfig from a file plus command-line overrides."""
    base: dict[str, Any] = RunConfig.load(args.config).to_dict() if args.config else {}
    base.pop("digest", None)
    base.pop("run_id", None)

    provider = dict(base.get("provider") or {})
    if args.provider:
        provider["name"] = args.provider
    if args.model:
        provider["model"] = args.model
    if provider:
        base["provider"] = provider

    inference = dict(base.get("inference") or {})
    for key, value in (
        ("thinking", args.thinking),
        ("temperature", args.temperature),
        ("top_p", args.top_p),
        ("max_output_tokens", args.max_output_tokens),
    ):
        if value is not None:
            inference[key] = value
    if inference:
        base["inference"] = inference

    agent = dict(base.get("agent") or {})
    agent.pop("digest", None)
    if args.memory:
        agent["memory_mode"] = args.memory
    if args.memory_budget:
        agent["memory_budget_tokens"] = args.memory_budget
    if agent:
        base["agent"] = agent

    for key, value in (
        ("run_name", args.run_name),
        ("suite", args.suite),
        ("output_dir", args.output_dir),
    ):
        if value:
            base[key] = value
    if args.scenarios:
        base["scenarios"] = args.scenarios
    if args.seeds:
        base["seeds"] = args.seeds
    if args.turns:
        base["max_turns"] = args.turns
    if args.no_resume:
        base["resume"] = False
    if args.fail_fast:
        base["fail_fast"] = True

    base.setdefault("provider", ProviderConfig().to_dict())
    base.setdefault("agent", AgentConfig().to_dict())
    return RunConfig.from_dict(base)


# ==========================================================================
def _cmd_dashboard(args: argparse.Namespace) -> int:
    from ..dashboard.build import build

    leaderboard = build(args.results_dir, output_dir=args.output_dir)
    destination = Path(args.output_dir or args.results_dir)
    print(f"wrote {destination / 'index.html'}")
    print(f"wrote {destination / 'leaderboard.json'}")
    print(f"{len(leaderboard['entries'])} submission(s)")
    if leaderboard.get("mixed_agent_configs"):
        print(
            "note: submissions use different agent configurations; differences between them "
            "are not attributable to the model alone"
        )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    from ..dashboard.compare import build_comparison, collect

    destination = build_comparison(*args.results_dir, output=args.output)
    episodes = collect(args.results_dir)
    models = {episode.model for episode in episodes}
    running = sum(1 for episode in episodes if episode.in_flight)
    print(f"wrote {destination}")
    print(f"{len(episodes)} episode(s) across {len(models)} model(s)")
    if running:
        print(f"{running} still being played; their lines end where the run has got to")
    protocols = {episode.protocol_version for episode in episodes}
    if len(protocols) > 1:
        print(
            f"note: these runs span protocol versions {', '.join(sorted(protocols))}; "
            "the observation changed shape between them, so differences across that "
            "line are not evidence about a model"
        )
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    from ..replay.reader import find_episodes
    from ..replay.viewer import write_viewer

    path = Path(args.path)
    if (path / "turns").is_dir():
        print(f"wrote {write_viewer(path, output=args.output)}")
        return 0

    episodes = find_episodes(path)
    if not episodes:
        print(f"no episodes found under {path}", file=sys.stderr)
        return 2
    for episode in episodes:
        print(f"wrote {write_viewer(episode)}")
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    if args.what == "scenarios":
        from ..scenarios import load_all

        scenarios = load_all()
        if args.json:
            print(dumps([scenario.to_dict() for scenario in scenarios], indent=2))
        else:
            print(f"{len(scenarios)} scenarios:")
            for scenario in scenarios:
                print(
                    f"  {scenario.scenario_id:<28} {scenario.family:<12} "
                    f"v{scenario.version}  {scenario.total_turns:>3} turns  "
                    f"seeds {len(scenario.seeds)}"
                )
        return 0

    if args.what == "metrics":
        from .. import metrics as metrics_module

        catalogue = metrics_module.catalogue()
        if args.json:
            print(dumps(catalogue, indent=2))
        else:
            print(f"{len(catalogue)} metrics:")
            for entry in catalogue:
                flag = " [subjective]" if entry["subjective"] else ""
                print(f"  {entry['name']:<52} {entry['unit']:<14}{flag}")
        return 0

    if args.what == "providers":
        from ..providers import provider_names

        names = provider_names()
        print(dumps(names, indent=2) if args.json else "\n".join(names))
        return 0

    if args.what == "actions":
        from ..env.actions import action_reference

        reference = action_reference()
        if args.json:
            print(dumps(reference, indent=2))
        else:
            for entry in reference:
                print(f"  {entry['name']:<24} {entry['category']:<16} {entry['summary']}")
        return 0

    print(dumps(version_manifest(), indent=2))
    return 0


def _cmd_export_schema(args: argparse.Namespace) -> int:
    """Write the wire schemas out, so external tooling can validate against them."""
    from ..env.actions import ACTIONS, RESPONSE_SCHEMA
    from ..scenarios import SCENARIO_SCHEMA

    destination = Path(args.output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "response.schema.json", RESPONSE_SCHEMA)
    write_json(
        destination / "actions.schema.json",
        {name: spec.schema for name, spec in sorted(ACTIONS.items())},
    )
    write_json(destination / "scenario.schema.json", SCENARIO_SCHEMA)
    print(f"wrote 3 schema files to {destination}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

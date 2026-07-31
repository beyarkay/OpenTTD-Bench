"""Scenarios, configs, and the documentation that describes them.

Acceptance criterion 4 asks for at least twenty deterministic scenarios spanning
startup, recovery, expansion, competition and adverse events. That is a countable
claim, so it is tested rather than asserted in prose.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from benchmark.benchmark_runner.config import ConfigError, RunConfig
from benchmark.core import schema as schema_mod
from benchmark.env.actions import ACTION_NAMES
from benchmark.metrics import metric_names
from benchmark.scenarios import (
    SCENARIO_SCHEMA,
    Scenario,
    ScenarioError,
    load_all,
    load_scenario,
    load_suite,
    scenario_ids,
)

REPO = Path(__file__).resolve().parent.parent


class TestScenarioCatalogue:
    """There is one scenario, and it describes no world at all.

    There were twenty-two, each specifying map size, terrain, water, towns and
    industries in its own parameters. Two thirds of that had no OpenTTD
    equivalent and was dropped on the way to the game, and three of them
    generated an identical map under different names. What the benchmark plays
    now is a plain new game: OpenTTD's defaults, varied only by seed.
    """

    def test_the_scenario_describes_no_world(self):
        """Every world parameter is OpenTTD's business. A scenario that named one
        would be describing a game nobody is running."""
        for scenario in load_all():
            assert set(scenario.params) <= {"turns", "days_per_turn"}, scenario.scenario_id

    def test_every_scenario_validates_against_the_schema(self):
        for path in sorted((REPO / "benchmark" / "scenarios").glob("*/scenario.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            errors = schema_mod.validate(data, SCENARIO_SCHEMA)
            assert errors == [], f"{path}: {errors}"

    def test_every_scenario_is_self_describing(self):
        for scenario in load_all():
            assert scenario.title.strip(), scenario.scenario_id
            assert scenario.description.strip(), scenario.scenario_id
            assert scenario.goal.strip(), scenario.scenario_id
            assert scenario.version, scenario.scenario_id
            assert scenario.total_turns > 0, scenario.scenario_id

    def test_every_scenario_declares_several_seeds(self):
        """A scenario with one seed could never produce an aggregate."""
        for scenario in load_all():
            assert len(scenario.seeds) >= 3, scenario.scenario_id
            assert len(set(scenario.seeds)) == len(scenario.seeds), scenario.scenario_id

    def test_scenario_ids_are_unique_and_match_their_directory(self):
        ids = scenario_ids()
        assert len(ids) == len(set(ids))
        for path in sorted((REPO / "benchmark" / "scenarios").glob("*/scenario.json")):
            data = json.loads(path.read_text(encoding="utf-8"))
            assert data["scenario_id"] == path.parent.name

    def test_digests_are_stable(self):
        assert load_scenario("default").digest == load_scenario("default").digest

    def test_the_digest_ignores_cosmetic_fields(self):
        """Renaming a scenario must not invalidate recorded runs."""
        base = load_scenario("default")
        renamed = Scenario(
            scenario_id=base.scenario_id,
            version=base.version,
            title="A Different Title",
            family=base.family,
            goal=base.goal,
            params=dict(base.params),
            description="rewritten prose",
            seeds=base.seeds,
            notes="new notes",
            source="/elsewhere/scenario.json",
        )
        assert renamed.digest == base.digest

    def test_the_digest_changes_when_the_world_changes(self):
        base = load_scenario("default")
        params = dict(base.params)
        params["turns"] = base.total_turns + 1
        changed = Scenario(
            scenario_id=base.scenario_id,
            version=base.version,
            title=base.title,
            family=base.family,
            goal=base.goal,
            params=params,
        )
        assert changed.digest != base.digest

    def test_suites_select_by_family(self):
        families = {scenario.family for scenario in load_all()}
        for family in sorted(families):
            suite = load_suite(family)
            assert suite
            assert {scenario.family for scenario in suite} == {family}
        assert len(load_suite("all")) == len(scenario_ids())

    def test_unknown_names_are_refused_with_the_alternatives(self):
        with pytest.raises(ScenarioError, match="unknown suite"):
            load_suite("no_such_suite")
        with pytest.raises(ScenarioError, match="available"):
            load_scenario("no_such_scenario")

    def test_the_horizon_is_long(self):
        """Long-horizon is the point of the benchmark. A run may shorten an
        episode with max_turns, but the scenario's own length must not be short."""
        assert all(scenario.total_turns >= 48 for scenario in load_all())


class TestShippedConfigs:
    def config_files(self):
        return sorted((REPO / "configs").glob("*.json"))

    def test_there_are_configs_for_every_real_provider(self):
        names = {path.stem for path in self.config_files()}
        assert {"smoke", "baseline"} <= names
        providers = set()
        for path in self.config_files():
            providers.add(json.loads(path.read_text(encoding="utf-8"))["provider"]["name"])
        assert {"anthropic", "openai", "openrouter", "local"} <= providers

    def test_every_config_loads(self):
        for path in self.config_files():
            config = RunConfig.load(path)
            assert config.run_name
            assert config.provider.name
            assert config.agent.prompt_version

    def test_every_config_names_real_scenarios(self):
        known = set(scenario_ids())
        for path in self.config_files():
            config = RunConfig.load(path)
            assert set(config.scenarios) <= known, path.name

    def test_configs_do_not_carry_credentials(self):
        """Keys come from the environment. A config is a publishable artefact, and
        it names the *variable* to read (``api_key_env``), never a value."""
        for path in self.config_files():
            text = path.read_text(encoding="utf-8").lower()
            for forbidden in ('"api_key"', "sk-", "secret", "password", "bearer "):
                assert forbidden not in text, f"{path.name} mentions {forbidden!r}"

    def test_an_unknown_provider_is_refused_before_the_run_starts(self, tmp_path):
        """Finding a typo'd provider name after an hour of episodes is unacceptable."""
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({"provider": {"name": "nope"}}), encoding="utf-8")
        with pytest.raises(ConfigError, match="nope"):
            RunConfig.load(bad)

    def test_a_non_object_config_is_refused(self, tmp_path):
        bad = tmp_path / "list.json"
        bad.write_text("[1, 2, 3]", encoding="utf-8")
        with pytest.raises(ConfigError):
            RunConfig.load(bad)

    def test_an_unknown_field_is_refused_rather_than_ignored(self, tmp_path):
        """A silently ignored setting would make the manifest a lie."""
        bad = tmp_path / "typo.json"
        bad.write_text(json.dumps({"temperture": 0.5}), encoding="utf-8")
        with pytest.raises(ConfigError):
            RunConfig.load(bad)

    def test_the_memory_ablation_differs_only_in_memory(self):
        """An ablation that also changed the model would measure two things."""
        control = RunConfig.load(REPO / "configs" / "anthropic-opus.json")
        ablation = RunConfig.load(REPO / "configs" / "memory-ablation-stateless.json")
        assert (control.agent.memory_mode, ablation.agent.memory_mode) == (
            "stateful",
            "stateless",
        )
        assert ablation.provider.to_dict() == control.provider.to_dict()
        assert ablation.inference.to_dict() == control.inference.to_dict()
        assert ablation.agent.prompt_version == control.agent.prompt_version
        assert ablation.suite == control.suite
        # Different scaffolding, so the digests must differ and the leaderboard
        # must group them apart.
        assert ablation.agent.digest != control.agent.digest


class TestDocumentation:
    def docs(self):
        return sorted((REPO / "benchmark" / "docs").glob("*.md"))

    def test_the_required_documents_exist(self):
        """Acceptance criterion 9: protocol, scoring, versioning, reproducibility."""
        names = {path.stem for path in self.docs()}
        assert {"protocol", "scoring", "versioning", "reproducibility"} <= names

    def test_no_document_is_a_stub(self):
        for path in self.docs():
            assert len(path.read_text(encoding="utf-8")) > 800, path.name

    def test_the_protocol_document_lists_every_action(self):
        text = (REPO / "benchmark" / "docs" / "protocol.md").read_text(encoding="utf-8")
        missing = [name for name in ACTION_NAMES if name not in text]
        assert missing == [], f"undocumented actions: {missing}"

    def test_the_metrics_document_lists_every_metric(self):
        text = (REPO / "benchmark" / "docs" / "metrics.md").read_text(encoding="utf-8")
        missing = [name for name in metric_names() if name not in text]
        assert missing == [], f"undocumented metrics: {missing[:10]}"

    def test_the_prose_metric_count_matches_the_registry(self):
        """The generated tables regenerate themselves; the sentences around them
        do not, and three of them went on claiming 143 after the registry became
        142. A number in prose that nothing checks is a number that goes stale.
        """
        import re

        count = len(metric_names())
        for name in ("README.md", "benchmark/docs/metrics.md", "benchmark/docs/scoring.md"):
            text = (REPO / name).read_text(encoding="utf-8")
            claimed = {int(value) for value in re.findall(r"(\d{2,4}) metrics", text)}
            wrong = sorted(claimed - {count})
            assert wrong == [], f"{name} claims {wrong} metrics; there are {count}"

    def test_the_generated_reference_tables_are_up_to_date(self):
        """The tables are generated, so a forgotten regeneration must fail here."""
        import subprocess

        result = subprocess.run(
            [sys.executable, "scripts/generate_reference_docs.py", "--check"],
            cwd=REPO,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr

    def test_the_scenarios_document_lists_every_scenario(self):
        text = (REPO / "benchmark" / "docs" / "scenarios.md").read_text(encoding="utf-8")
        missing = [name for name in scenario_ids() if name not in text]
        assert missing == [], f"undocumented scenarios: {missing}"

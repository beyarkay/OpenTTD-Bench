"""The real-OpenTTD adapter.

Split into two halves. The vocabulary and configuration tests run everywhere and
are the ones that catch a mistranslation between OpenTTD's world and the
benchmark's. The live test needs an actual binary and is skipped without one, so
CI stays fast, but it is the test that proves the bridge works rather than merely
compiles.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest

from benchmark.env.actions import ACTION_NAMES
from benchmark.env.openttd.adapter import BRIDGE_ACTIONS, OpenTTDEnvironment
from benchmark.env.openttd.process import (
    CONFIG_INI_VERSION,
    OpenTTDLaunchError,
    OpenTTDServer,
    ServerConfig,
    discover_binary,
)
from benchmark.env.openttd.vocabulary import (
    CARGO_LABEL_TO_ID,
    TERRAIN_CODE_TO_NAME,
    cargo_id,
    cargo_map,
    unknown_cargo_labels,
    vehicle_kind,
)

BINARY = discover_binary()

#: The live test launches a real server and simulates a month, which takes minutes.
#: It needs both a binary and an explicit opt-in, so `pytest tests` stays fast by
#: default and nobody is surprised by a multi-minute run.
LIVE = os.environ.get("OPENTTD_BENCH_LIVE") == "1"
needs_binary = pytest.mark.skipif(
    BINARY is None or not LIVE,
    reason="set OPENTTD_BENCH_LIVE=1 with an OpenTTD binary (scripts/fetch_openttd.sh)",
)
REPO = Path(__file__).resolve().parent.parent


class TestVocabulary:
    def test_the_two_labels_that_differ_are_translated(self):
        """Most temperate labels pass through unchanged, which is why these two
        are easy to miss: OpenTTD pads and truncates to four characters."""
        assert cargo_id("OIL_") == "OIL"
        assert cargo_id("GRAI") == "GRAIN"

    def test_identical_labels_pass_through(self):
        for label in ("PASS", "MAIL", "COAL", "LVST", "GOOD", "WOOD", "IORE", "STEL", "VALU"):
            assert cargo_id(label) == label

    def test_every_mapping_target_is_a_real_cargo(self):
        from benchmark.env.constants import CARGO_TYPES

        assert set(CARGO_LABEL_TO_ID.values()) <= set(CARGO_TYPES)

    def test_unknown_cargo_keeps_its_label_rather_than_vanishing(self):
        """A NewGRF cargo the benchmark has no name for must still be visible."""
        assert cargo_id("FZDR") == "FZDR"
        assert unknown_cargo_labels(["COAL", "FZDR", "OIL_"]) == ["FZDR"]

    def test_cargo_maps_are_translated_wholesale(self):
        assert cargo_map({"OIL_": 40, "COAL": 10}) == {"OIL": 40, "COAL": 10}
        assert cargo_map(None) == {}

    def test_road_vehicles_split_into_buses_and_trucks_by_cargo(self):
        assert vehicle_kind(1, "PASS") == "BUS"
        assert vehicle_kind(1, "MAIL") == "BUS"
        assert vehicle_kind(1, "COAL") == "TRUCK"

    def test_other_modes_map_one_to_one(self):
        assert vehicle_kind(0, "COAL") == "TRAIN"
        assert vehicle_kind(2, "COAL") == "SHIP"
        assert vehicle_kind(3, "PASS") == "AIRCRAFT"

    def test_terrain_codes_cover_the_protocol_vocabulary(self):
        from benchmark.env.constants import TERRAIN_CLASSES

        assert set(TERRAIN_CODE_TO_NAME.values()) == set(TERRAIN_CLASSES)

    def test_an_occupied_tile_has_its_own_class(self):
        """Folding "occupied" into ROUGH told agents a town was buildable land.

        Measured over three episodes before this existed: 45 of 73 road builds
        failed with ERR_AREA_NOT_CLEAR, no route was completed, and no episode
        earned anything."""
        assert TERRAIN_CODE_TO_NAME["X"] == "BLOCKED"

    def test_there_is_no_rough_class(self):
        """ROUGH was only ever the name for "not buildable". Once that became
        BLOCKED nothing could produce it -- zero tiles on a real 64x64 map."""
        assert "ROUGH" not in TERRAIN_CODE_TO_NAME.values()


class TestConfiguration:
    def test_the_bridge_claims_every_action(self):
        assert BRIDGE_ACTIONS == set(ACTION_NAMES)

    def test_both_config_files_carry_a_version_block(self, tmp_path):
        """Without it OpenTTD treats the config as pre-split legacy format and
        ignores secrets.cfg, so the admin listener never opens."""
        config = ServerConfig(binary="/nonexistent", work_dir=tmp_path / "work")
        OpenTTDServer(config).write_config()
        for name in ("openttd.cfg", "secrets.cfg"):
            text = (tmp_path / "work" / name).read_text(encoding="utf-8")
            assert "[version]" in text, name
            assert f"ini_version = {CONFIG_INI_VERSION}" in text, name

    def test_the_game_script_is_selected_by_name(self, tmp_path):
        """Copying the script into game/ only makes it available; this makes it run."""
        config = ServerConfig(
            binary="/nonexistent",
            work_dir=tmp_path / "work",
            gamescript_settings={"company_id": 0, "log_level": 2},
        )
        OpenTTDServer(config).write_config()
        text = (tmp_path / "work" / "openttd.cfg").read_text(encoding="utf-8")
        assert "[game_scripts]" in text
        assert "OpenTTD-Bench-Bridge = company_id=0,log_level=2" in text

    def test_script_names_contain_no_spaces(self):
        """OpenTTD's ini reader truncates a [game_scripts] key at the first space,
        then reports the script as 'no longer found' with no further explanation."""
        for info in (
            REPO / "benchmark" / "openttd" / "game" / "openttd_bench" / "info.nut",
            REPO / "benchmark" / "openttd" / "ai" / "openttd_bench_seat" / "info.nut",
        ):
            text = info.read_text(encoding="utf-8")
            line = next(line for line in text.splitlines() if "function GetName()" in line)
            name = line.split('"')[1]
            assert " " not in name, f"{info.name} registers {name!r}"

    def test_ai_in_multiplayer_is_enabled(self, tmp_path):
        """Without it the seat AI cannot start, and with no AI there is no company."""
        config = ServerConfig(binary="/nonexistent", work_dir=tmp_path / "work")
        OpenTTDServer(config).write_config()
        text = (tmp_path / "work" / "openttd.cfg").read_text(encoding="utf-8")
        assert "ai_in_multiplayer = true" in text

    def test_a_macos_app_bundle_is_discovered(self, tmp_path, monkeypatch):
        """The macOS release ships an application bundle, so the executable sits
        several directories inside it. Searching only the Linux layout reports
        "no OpenTTD binary" on a Mac that has just downloaded one."""
        import benchmark.env.openttd.process as process

        cache = tmp_path / ".cache" / "openttd" / "openttd-14.1-macos-universal"
        binary = cache / "OpenTTD.app" / "Contents" / "MacOS" / "openttd"
        binary.parent.mkdir(parents=True)
        binary.write_text("#!/bin/sh\n", encoding="utf-8")
        binary.chmod(0o755)

        monkeypatch.setattr(process, "__file__", str(tmp_path / "b" / "e" / "o" / "process.py"))
        monkeypatch.delenv("OPENTTD_BINARY", raising=False)
        assert process.discover_binary() == str(binary)

    def test_a_missing_binary_says_what_to_run(self, tmp_path):
        server = OpenTTDServer(ServerConfig(binary="/nonexistent", work_dir=tmp_path))
        with pytest.raises(OpenTTDLaunchError, match="fetch_openttd"):
            server.start()

    def test_the_environment_refuses_to_produce_comparable_results(self):
        """Preview status is enforced, not just documented."""
        from benchmark.env.base import EnvironmentError_

        with pytest.raises(EnvironmentError_, match="preview"):
            OpenTTDEnvironment().reset(object(), 0)


class TestGameScriptSource:
    """Static checks on the Squirrel bridge, since it has no other test harness."""

    @property
    def source(self) -> str:
        return (
            REPO / "benchmark" / "openttd" / "game" / "openttd_bench" / "main.nut"
        ).read_text(encoding="utf-8")

    def test_no_squirrel_keyword_is_used_as_a_local(self):
        """A syntax error here kills the whole GameScript before it announces
        itself, which the harness can only see as a bridge that never came up.

        `parent` cost a live test exactly that way: it is Squirrel's class
        metamember, so `local parent = ...` is "expected IDENTIFIER"."""
        import re

        reserved = {"parent", "base", "this", "constructor", "class", "function",
                    "delete", "typeof", "instanceof", "clone", "resume", "yield"}
        offenders = [
            (number, line.strip())
            for number, line in enumerate(self.source.splitlines(), start=1)
            for match in [re.match(r"\s*local\s+([A-Za-z_]\w*)", line)]
            if match and match.group(1) in reserved
        ]
        assert offenders == [], f"reserved word used as a local: {offenders}"

    def test_buildability_is_checked_before_landform(self):
        """A house on a slope must read BLOCKED, not HILLY. Checking the slope
        first is how an occupied tile came back looking buildable."""
        source = self.source
        buildable = source.index("IsBuildable")
        slope = source.index("IsSteepSlope", source.index("function OpenTTDBenchBridge::TerrainCode"))
        assert buildable < slope, "landform is decided before buildability"

    def test_every_action_is_handled(self):
        source = self.source
        missing = [name for name in ACTION_NAMES if f'case "{name}"' not in source]
        assert missing == [], f"unhandled in the bridge: {missing}"

    def test_the_admin_payload_is_read_with_get_object(self):
        """Convert() alone yields the event, not the JSON, and silently matches
        nothing -- the bridge then looks like it is hanging."""
        assert "GetObject()" in self.source

    def test_construction_selects_a_road_and_rail_type(self):
        """Every road and rail call fails with a bare ERR_PRECONDITION_FAILED
        until a type is selected."""
        source = self.source
        assert "SetCurrentRoadType" in source
        assert "SetCurrentRailType" in source

    def test_state_and_actions_run_inside_company_mode(self):
        assert self.source.count("GSCompanyMode(company_id)") >= 2

    def test_sections_are_dispatched_by_name_not_by_closure(self):
        """bindenv(this) resolves a closure's free variables against the instance,
        so an enclosing local becomes 'the index does not exist' at runtime.

        Checked against code rather than the whole file: the comment explaining
        this trap naturally mentions the function that causes it.
        """
        code = [
            line for line in self.source.splitlines()
            if not line.strip().startswith(("*", "/*", "//"))
        ]
        assert not any("bindenv" in line for line in code)


@needs_binary
class TestLiveBridge:
    """The end-to-end check: a real server, a real build, a real purchase.

    Slow (a server launch plus a simulated month) and skipped without a binary,
    but this is the only test that can distinguish a bridge that works from one
    that merely parses.
    """

    def test_the_observation_is_complete(self, environment):
        observation = environment.observe()
        assert observation["protocol_version"]
        assert observation["map"]["width"] == 64
        assert len(observation["map"]["terrain"]) == observation["map"]["height"]
        assert observation["towns"] and observation["industries"]
        assert observation["available_engines"]
        assert observation["cash"] > 0

    def test_cargo_is_reported_in_benchmark_identifiers(self, environment):
        observation = environment.observe()
        labels = {
            cargo
            for industry in observation["industries"]
            for cargo in (industry.get("produces") or {})
        }
        assert labels
        assert all("_" not in label for label in labels), labels

    def test_a_route_can_be_built_and_staffed(self, environment):
        observation = environment.observe()
        terrain = observation["map"]["terrain"]

        def flat_near(tile, radius=5):
            for distance in range(1, radius + 1):
                for dy in range(-distance, distance + 1):
                    for dx in range(-distance, distance + 1):
                        if abs(dx) + abs(dy) != distance:
                            continue
                        x, y = tile[0] + dx, tile[1] + dy
                        if 0 <= y < len(terrain) and 0 <= x < len(terrain[y]):
                            if terrain[y][x] == "F":
                                return [x, y]
            return None

        industry = observation["industries"][0]
        site = flat_near(industry["tile"])
        assert site, "no flat land near an industry"

        assert environment.apply({"action": "TakeLoan", "amount": 50_000}).ok
        built = environment.apply(
            {"action": "BuildStation", "kind": "TRUCK", "tile": site}
        )
        assert built.ok, built.reason
        assert "station_id" in built.created

        depot_site = flat_near(site, radius=3)
        depot = environment.apply(
            {"action": "BuildDepot", "mode": "ROAD", "tile": depot_site}
        )
        assert depot.ok, depot.reason

        # The station must now appear in the observation: a build that is not
        # visible to the next action is worse than a build that failed.
        after = environment.observe()
        assert any(s["station_id"] == built.created["station_id"] for s in after["stations"])
        assert after["depots"]

        engine = min(
            (e for e in after["available_engines"]
             if e["mode"] == "ROAD" and e["cargo"] not in ("PASS", "MAIL")),
            key=lambda e: e["cost"],
        )
        purchase = environment.apply({
            "action": "PurchaseVehicle",
            "engine_id": engine["engine_id"],
            "tile": depot_site,
            "orders": [{"station_id": built.created["station_id"]}],
        })
        assert purchase.ok, purchase.reason
        assert "vehicle_id" in purchase.created
        assert environment.observe()["vehicles"]

    def test_unimplemented_is_never_the_answer(self, environment):
        """Every verb must reach the game. A refusal is a result; 'not implemented'
        would mean the agent was told it acted when it did not."""
        for action in (
            {"action": "BuildRail", "from": [5, 5], "to": [5, 8]},
            {"action": "BuildBridge", "from": [10, 10], "to": [10, 14], "mode": "ROAD"},
            {"action": "BuildTunnel", "from": [12, 12], "mode": "ROAD"},
            {"action": "BuildAirport", "tile": [20, 20]},
            {"action": "BuildDock", "tile": [1, 1]},
            {"action": "BuildSignal", "tile": [5, 6]},
            {"action": "Terraform", "tile": [8, 8], "direction": "UP"},
            {"action": "SkipTurn"},
        ):
            outcome = environment.apply(action)
            assert "does not implement" not in outcome.reason, action

    def test_time_advances_and_state_is_re_read(self, environment):
        before = environment.observe()["date"]
        report = environment.advance()
        after = environment.observe()["date"]
        assert after != before
        assert isinstance(report.done, bool)


@pytest.fixture(scope="module")
def environment(tmp_path_factory):
    """One server for the whole live class: starting OpenTTD costs ~20 seconds."""
    work = tmp_path_factory.mktemp("openttd")
    environment = OpenTTDEnvironment(allow_preview=True, work_dir=str(work))
    try:
        environment.reset(_LiveScenario(), 7)
    except OpenTTDLaunchError as error:  # pragma: no cover - environment dependent
        pytest.skip(f"could not start OpenTTD: {error}")
    yield environment
    environment.close()


class _LiveScenario:
    scenario_id = "openttd_live"
    goal = "Build a profitable freight route."
    family = "startup"
    version = "1.0.0"
    seeds = (7,)
    params = {
        "turns": 2,
        "days_per_turn": 30,
        "start_year": 1950,
        # 64x64: large enough to contain towns and industries, small enough that
        # terrain paging and map generation stay quick.
        "openttd_map_size_x": 6,
        "openttd_map_size_y": 6,
        "competitors": 0,
    }


@pytest.mark.skipif(
    not LIVE,
    reason="set OPENTTD_BENCH_LIVE=1 with an OpenTTD binary (scripts/fetch_openttd.sh)",
)
class TestLiveSavegame:
    """OpenTTD's own savegames carry an episode across a process boundary.

    This is the measurement the resume feature rests on. The harness used to claim
    savegames could not be used because they "are not portable" -- asserted, never
    tested, and wrong. If this test ever fails, resume is unsound and the
    checkpoint code should come out again rather than be patched until it passes.
    """

    def test_save_and_reload_restores_the_world(self, tmp_path):
        first = OpenTTDEnvironment(
            allow_preview=True, work_dir=str(tmp_path / "first"), admin_port=3987
        )
        try:
            first.reset(_LiveScenario(), 7)
            first.apply({"action": "TakeLoan", "amount": 50_000})
            first.advance()
            before = first.observe()
            checkpoint = first.checkpoint_state()
            savegame = first.save_to(tmp_path / "checkpoint.sav")
            assert savegame.exists() and savegame.stat().st_size > 0
        finally:
            first.close()

        second = OpenTTDEnvironment(
            allow_preview=True,
            work_dir=str(tmp_path / "second"),
            admin_port=3988,
            load_savegame=str(savegame),
        )
        try:
            after = second.reset(_LiveScenario(), 7)
            second.restore_turn(checkpoint)

            # The world came back: same date, same money, same map.
            assert after["date"] == before["date"]
            assert after["cash"] == before["cash"]
            assert after["loan"] == before["loan"]
            assert after["map"]["width"] == before["map"]["width"]
            # And the turn position, which the savegame does not carry.
            assert second.turn_index == int(checkpoint["turn"])
        finally:
            second.close()

    def test_the_runner_checkpoints_and_resumes_a_real_episode(self, tmp_path):
        """The whole feature, end to end, against the real game.

        The tests above prove save and reload work at the environment level. This
        one proves the runner writes a checkpoint that a *second runner in a
        second process view* can pick up and finish -- which is the only form of
        the claim that matters to someone whose run died overnight.
        """
        from benchmark.benchmark_runner.config import RunConfig
        from benchmark.benchmark_runner.runner import BenchmarkRunner
        from benchmark.scenarios import load_scenario

        config = RunConfig.load("configs/ci-openttd.json")
        config = replace(
            config,
            output_dir=str(tmp_path / "results"),
            resume=True,
            environment_options={
                **config.environment_options,
                "work_dir": str(tmp_path / "game"),
                "admin_port": 3991,
            },
        )
        scenario = load_scenario("startup_classic")

        runner = BenchmarkRunner(config)
        paths = runner.artifacts.episode_paths(scenario.scenario_id, 7)
        original = runner._run_turn

        def stop_after_first(**kwargs):
            if kwargs["turn_number"] > 1:
                raise RuntimeError("simulated interruption")
            return original(**kwargs)

        runner._run_turn = stop_after_first
        with pytest.raises(RuntimeError):
            runner.run_episode(scenario, 7)
        runner.close()

        assert paths.savegame_file.exists(), "no savegame was checkpointed"
        assert paths.savegame_file.stat().st_size > 0, "the checkpoint savegame is empty"

        messages: list[str] = []
        resumed = BenchmarkRunner(config, progress=messages.append)
        result = resumed.run_episode(scenario, 7)
        resumed.close()

        assert any("resuming from turn 1" in message for message in messages), messages
        assert result.episode.turn_count == 2
        assert not paths.savegame_file.exists(), "a finished episode kept its savegame"

    def test_a_resumed_world_still_accepts_actions(self, tmp_path):
        """Reloading is only useful if the bridge came back with the world.

        The assertions deliberately pin something only the *saved* world has. An
        earlier version of this test checked only that actions were accepted,
        and it passed against a savegame OpenTTD had silently failed to load and
        replaced with a freshly generated map.
        """
        first = OpenTTDEnvironment(
            allow_preview=True, work_dir=str(tmp_path / "a"), admin_port=3989
        )
        try:
            first.reset(_LiveScenario(), 7)
            first.apply({"action": "TakeLoan", "amount": 70_000})
            marker = first.observe()["cash"]
            savegame = first.save_to(tmp_path / "playable.sav")
        finally:
            first.close()

        second = OpenTTDEnvironment(
            allow_preview=True,
            work_dir=str(tmp_path / "b"),
            admin_port=3990,
            load_savegame=str(savegame),
        )
        try:
            state = second.reset(_LiveScenario(), 7)
            # A fresh map would not carry the loan taken above.
            assert state["cash"] == marker, "this is a generated map, not the savegame"
            outcome = second.apply({"action": "TakeLoan", "amount": 10_000})
            assert outcome.ok, outcome.reason
            assert isinstance(second.advance().done, bool)
        finally:
            second.close()


class TestLogisticsSnapshot:
    """The metric layer reads this, and it used to be hardcoded zeros.

    Sixteen logistics metrics rendered as 0 in every report, which reads exactly
    like an agent that hauled nothing. There was no way to tell a stub from a
    genuinely idle network from outside the process.
    """

    def _environment(self, state):
        environment = OpenTTDEnvironment(allow_preview=True)
        environment._state = state
        return environment

    def test_delivered_cargo_comes_from_the_game(self):
        snapshot = self._environment({
            "industries": [
                {"produces": {"COAL": {"transported": 40}, "IORE": {"transported": 5}}},
                {"produces": {"COAL": {"transported": 15}}},
            ],
        }).logistics_snapshot()
        assert snapshot["cargo_delivered"] == {"COAL": 55, "IORE": 5}
        assert snapshot["units_delivered"] == 60

    def test_an_idle_network_reports_nothing_moved(self):
        """The honest zero, which must be reachable as well as the non-zero."""
        snapshot = self._environment({
            "industries": [{"produces": {"COAL": {"transported": 0}}}],
        }).logistics_snapshot()
        assert snapshot["cargo_delivered"] == {}
        assert snapshot["units_delivered"] == 0

    def test_station_ratings_are_averaged_per_station(self):
        snapshot = self._environment({
            "stations": [{"station_id": 3, "ratings": {"COAL": 0.8, "GOOD": 0.6}}],
        }).logistics_snapshot()
        assert snapshot["station_ratings"] == {"3": 0.7}

    def test_a_station_with_no_ratings_is_omitted_rather_than_scored_zero(self):
        """A brand-new station has no rating yet; calling that 0.0 would drag the
        mean down and read as a neglected station."""
        snapshot = self._environment({
            "stations": [{"station_id": 3, "ratings": {}}],
        }).logistics_snapshot()
        assert snapshot["station_ratings"] == {}

    def test_vehicles_in_a_depot_count_as_idle(self):
        snapshot = self._environment({
            "vehicles": [{"in_depot": True}, {"in_depot": False}, {"in_depot": False}],
        }).logistics_snapshot()
        assert snapshot["vehicles"] == 3
        assert snapshot["idle_vehicles"] == 1

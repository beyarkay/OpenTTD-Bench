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

from benchmark.env.actions import ACTION_NAMES, ACTIONS, ORDER_SCHEMA
from benchmark.env.constants import ORDER_FLAGS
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

    def test_every_cargo_the_agent_can_name_translates_back_for_the_game(self):
        """Actions carry the benchmark's names and the bridge knows only
        OpenTTD's. Buying a grain lorry was refused with "no cargo called
        'GRAIN'" -- for a cargo the map was full of, under the game's own name.
        """
        from benchmark.env.constants import CARGO_TYPES
        from benchmark.env.openttd.vocabulary import cargo_label

        for identifier in CARGO_TYPES:
            assert cargo_id(cargo_label(identifier)) == identifier, identifier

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

    def test_construction_is_allowed_while_the_clock_is_held(self, tmp_path):
        """The harness pauses the game while the model thinks. OpenTTD refuses
        construction below command_pause_level 3, so without this every action the
        agent takes during its own turn would come back refused.
        """
        config = ServerConfig(binary="/nonexistent", work_dir=tmp_path / "work")
        OpenTTDServer(config).write_config()
        text = (tmp_path / "work" / "openttd.cfg").read_text(encoding="utf-8")
        assert "command_pause_level = 3" in text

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

    def test_every_documented_field_is_read_by_the_command_parser(self):
        """A field the schema advertises and the parser never reads is the worst
        shape of bug this benchmark has: the action is accepted, and quietly does
        something other than what was asked.

        Four were like this at once. `count` meant one vehicle arrived when eight
        were bought and paid for; `flags` meant no schedule ever had a full-load
        stop; `running` meant "make sure this is running" stopped a running
        vehicle; `cargo` meant nothing at all. Every one reported success.
        """
        import re

        source = self.source
        read = set(re.findall(r'Extract\w+\((?:text|body), "(\w+)"\)', source))
        for group in re.findall(r"foreach \(key in \[([^\]]*)\]\)", source):
            read.update(re.findall(r'"(\w+)"', group))

        documented = {key for spec in ACTIONS.values() for key in spec.properties}
        documented |= set(ORDER_SCHEMA["properties"])
        # depot_tile never reaches the bridge under that name: it *is* the tile, so
        # the adapter moves it onto `tile` before sending. reason is for the
        # transcript.
        missing = sorted(documented - read - {"depot_tile", "reason", "orders"})
        assert missing == [], f"documented but never read by the bridge: {missing}"

    def test_every_order_flag_is_translated(self):
        """A flag the agent is offered and the bridge drops is a schedule that
        silently differs from the one asked for."""
        flags = self.source[self.source.index("function OpenTTDBenchBridge::OrderFlags"):]
        flags = flags[: flags.index("\n}")]
        missing = [name for name in ORDER_FLAGS if name != "LOAD_ANY" and name not in flags]
        assert missing == [], f"order flags the bridge ignores: {missing}"

    def test_a_road_building_faces_a_side_road_can_reach(self):
        """A depot on a slope goes up happily and can then be impossible to
        connect, because the road into it would slope the wrong way. That is a
        depot with no way out, reported as a success: it cost one model six
        trucks and an entire episode. The side is now chosen by testing the road
        first, and refused outright when no side works."""
        source = self.source
        assert "function OpenTTDBenchBridge::RoadFacingTile" in source
        assert "GSTestMode" in source[source.index("RoadFacingTile"):]
        for function in ("BuildStationOfKind", "BuildDepotOfMode"):
            body = source[source.index(f"function OpenTTDBenchBridge::{function}"):]
            body = body[: body.index("\n}")]
            assert "RoadFacingTile" in body, function

    def test_road_routing_goes_via_the_tile_vehicles_drive_on(self):
        """The pathfinder cannot lay road out of a bay truck stop, so asked to
        join two stops it reported that no route existed -- every time. That one
        refusal is why no episode ever moved cargo: nothing could reach a station,
        and OpenTTD sends no cargo to a station no vehicle has called at."""
        source = self.source
        connect = source[source.index("function OpenTTDBenchBridge::ConnectRoad"):]
        connect = connect[: connect.index("\n/* The tile a vehicle uses")]
        assert "RoadAccessTile" in connect
        assert "JoinToRoad" in connect
        assert "GetRoadStationFrontTile" in source

    def test_the_prompt_only_names_observation_fields_that_exist(self):
        """The prompt told the agent to check `route_valid` and `route_problem`
        on every vehicle and to read a station's `catchment_radius`. None of the
        three has ever existed in the OpenTTD observation. An agent that follows
        instructions gets nothing back and has to guess, and a benchmark that
        counts its mistakes is counting its own.
        """
        import re
        from pathlib import Path

        from benchmark.env.actions import ACTIONS
        from benchmark.env.openttd.adapter import OpenTTDEnvironment, _terrain_windows

        environment = OpenTTDEnvironment.__new__(OpenTTDEnvironment)
        # The prompt names action fields as well as observation fields, and both
        # have to exist. Taken from the registry so a renamed field cannot stay
        # in the prompt under its old name.
        action_fields = {key for spec in ACTIONS.values() for key in spec.properties}
        published = {
            # Top-level observation keys, from the one place that builds them.
            "protocol_version", "turn", "turns_remaining", "date", "days_per_turn",
            "cash", "loan", "max_loan", "company_value", "net_worth",
            "revenue_last_turn", "costs_last_turn", "profit_last_turn", "map",
            "goal", "vehicles", "stations", "depots", "industries", "towns",
            "competitors", "available_engines", "terrain_legend", "recent_events",
            # Reply-format fields, which the prompt also names in backticks.
            "actions", "thoughts", "plan", "notes", "reason", "horizon_turns",
            "goals", "population", "rating",
        }
        for view in ("_station_view", "_vehicle_view", "_industry_view",
                     "_engine_view", "_depot_view"):
            published |= set(getattr(environment, view)({}))

        # The map section and the shape of one terrain window, from the code that
        # builds them rather than from a copy kept here that can drift.
        environment._terrain = environment._terrain_opening = ["FF", "FF"]
        published |= set(environment._map_view({"width": 2, "height": 2}, {}))
        published |= set(_terrain_windows(["FF", "FF"], [(0, 0)], 1, 2, 2, ["a mine"])[0])
        published |= action_fields

        named: set[str] = set()
        for path in (Path(__file__).resolve().parent.parent / "benchmark" / "prompts" / "v1").glob("*.md"):
            for token in re.findall(r"`([a-z_][a-z_0-9.]*)`", path.read_text(encoding="utf-8")):
                named.update(token.split("."))

        missing = sorted(named - published)
        assert missing == [], f"the prompt names fields the observation lacks: {missing}"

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


class TestATurnsMoneyIsTheTurnsMoney:
    """`revenue_last_turn` and `costs_last_turn` were quarters, not turns.

    OpenTTD keeps income and expenses per quarter as running totals since the
    quarter began, and a turn is a month. Published under those names they climbed
    for three turns and reset on the quarter: in a measured 30-turn run every
    reset landed exactly on a calendar quarter, the agent was told a month had
    cost £1,115 when the month cost £374, and the chart drew the calendar rather
    than the company.
    """

    def _environment(self, date="1950-02-28"):
        from benchmark.env.openttd.adapter import OpenTTDEnvironment

        environment = OpenTTDEnvironment.__new__(OpenTTDEnvironment)
        environment._quarter_reading = None
        environment._date = date
        environment._state = {}
        return environment

    def test_the_first_reading_of_an_episode_is_taken_whole(self):
        environment = self._environment()
        assert environment._flow_this_turn({"income": 500, "expenses": -200}) == (500, 200)

    def test_a_turn_inside_a_quarter_reports_only_its_own_change(self):
        environment = self._environment("1950-08-29")
        environment._quarter_reading = {"quarter": ("1950", 2), "income": 1000, "expenses": 741}
        income, expenses = environment._flow_this_turn({"income": 1400, "expenses": -1115})
        assert (income, expenses) == (400, 374)

    def test_a_turn_crossing_a_quarter_keeps_both_halves(self):
        """The month straddles the boundary: part of it is the tail of the
        quarter that closed, part is the head of the new one. Dropping either
        would lose real money from the record."""
        environment = self._environment("1950-10-28")
        environment._quarter_reading = {"quarter": ("1950", 2), "income": 900, "expenses": 700}
        income, expenses = environment._flow_this_turn({
            "income": 120, "expenses": -353,
            "income_last_quarter": 1000, "expenses_last_quarter": -800,
        })
        # 100 earned before the quarter closed plus 120 after; 100 spent plus 353.
        assert (income, expenses) == (220, 453)

    def test_reading_the_observation_twice_in_a_turn_gives_the_same_answer(self):
        """The validator re-reads the observation after every accepted action. A
        baseline that moved on each read would report the turn's costs once and
        zero for the rest of the turn."""
        environment = self._environment("1950-08-29")
        environment._quarter_reading = {"quarter": ("1950", 2), "income": 1000, "expenses": 741}
        finance = {"income": 1400, "expenses": -1115}
        assert environment._flow_this_turn(finance) == environment._flow_this_turn(finance)

    def test_the_baseline_only_moves_when_a_turn_does(self):
        environment = self._environment("1950-08-29")
        environment._state = {"finance": {"income": 1400, "expenses": -1115}}
        environment._remember_flow_baseline()
        assert environment._quarter_reading == {
            "quarter": ("1950", 2), "income": 1400, "expenses": 1115
        }

    def test_a_quarter_that_starts_a_year_is_not_confused_with_last_year_s(self):
        """Q1 1951 and Q1 1950 are both quarter 0. Comparing only the quarter
        number would treat a year's turn as a mid-quarter change."""
        environment = self._environment("1951-01-26")
        environment._quarter_reading = {"quarter": ("1950", 0), "income": 900, "expenses": 700}
        income, expenses = environment._flow_this_turn({
            "income": 50, "expenses": -368,
            "income_last_quarter": 900, "expenses_last_quarter": -700,
        })
        assert (income, expenses) == (50, 368)


class TestADepotIsAPlaceNotAnId:
    """`depot_id` held OpenTTD's raw tile index and read like `station_id`.

    Station ids are a small counter from 0. Depot "ids" were numbers like 15194.
    Across five runs, half of every refusal was a model guessing at one: "there is
    no depot with id 0", "id 1", or an id exactly one above a depot that existed.
    A depot is a place, so it is now named the way every other place is.
    """

    def test_a_depot_publishes_no_id_to_guess_at(self):
        from benchmark.env.openttd.adapter import OpenTTDEnvironment

        environment = OpenTTDEnvironment.__new__(OpenTTDEnvironment)
        view = environment._depot_view({"depot_id": 15194, "tile": [88, 59], "mode": "ROAD"})
        assert "depot_id" not in view
        assert view["tile"] == [88, 59]

    def test_buying_a_vehicle_asks_for_a_tile(self):
        from benchmark.env.actions import ACTIONS

        spec = ACTIONS["PurchaseVehicle"]
        assert "depot_tile" in spec.schema["required"]
        assert "depot_id" not in spec.properties
        assert spec.properties["depot_tile"]["type"] == "array"

    def test_the_tile_is_moved_onto_the_field_the_bridge_reads(self):
        from benchmark.env.openttd.adapter import OpenTTDEnvironment

        environment = OpenTTDEnvironment.__new__(OpenTTDEnvironment)
        resolved = environment._resolve_ids(
            {"action": "PurchaseVehicle", "depot_tile": [88, 59], "engine_id": 12}
        )
        assert resolved["tile"] == [88, 59]
        assert "depot_tile" not in resolved

    def test_no_action_field_called_id_actually_holds_a_tile(self):
        """The whole failure was one field's name promising a counter and
        delivering a coordinate. Nothing named `*_id` may be a tile again."""
        from benchmark.env.actions import ACTIONS, TILE_SCHEMA

        for name, spec in ACTIONS.items():
            for field, schema in spec.properties.items():
                if field.endswith("_id"):
                    assert schema != TILE_SCHEMA, f"{name}.{field} is a tile named as an id"


class TestTheClockOnlyRunsWhenAsked:
    """A turn is meant to be thirty simulated days. It was not.

    OpenTTD runs in real time and does not stop while a model is thinking, so a
    turn was thirty days plus however long inference took: measured at 34 to 69
    days across three recorded runs, mean 43. A slow model was handed more months
    to earn money in than a fast one, in the one number the benchmark reports.
    """

    class _RecordingClient:
        def __init__(self):
            self.commands = []

        def rcon(self, command, **_):
            self.commands.append(command)
            return []

    def _environment(self):
        from benchmark.env.openttd.adapter import OpenTTDEnvironment

        environment = OpenTTDEnvironment.__new__(OpenTTDEnvironment)
        environment._client = self._RecordingClient()
        return environment

    def test_holding_and_releasing_are_the_game_s_own_commands(self):
        environment = self._environment()
        environment._hold_the_clock()
        environment._release_the_clock()
        assert environment._client.commands == ["pause", "unpause"]

    def test_time_is_released_only_around_the_advance(self):
        """If the clock were released before the model was asked, or left running
        after the days had passed, the bug would be exactly as it was.
        """
        environment = self._environment()
        sent = []
        environment._send = lambda command: sent.append(command)
        environment._collect = lambda expected, **_: {}
        environment._request_state = lambda: {}
        environment._done = False
        environment._turn = 0
        environment._days_per_turn = 30
        environment._state_is_stale = False
        environment._terrain_is_stale = False
        environment._quarter_reading = None
        environment._date = "1950-01-31"
        environment._state = {}
        environment._events = []
        environment._termination_reason = ""
        environment._scenario = type("S", (), {"params": {"turns": 48}})()

        environment.advance()

        assert environment._client.commands == ["unpause", "pause"]
        assert sent == [{"cmd": "advance", "days": 30}]


class TestTheMapTheAgentSees:
    """The map used to be the whole 256x256 grid, resent every turn.

    That is 67,074 bytes, two thirds of the observation, and byte-identical from
    one turn to the next -- most of the prompt spent restating a constant. Worse,
    it was only re-read after `Terraform`, so a station built during an episode
    never appeared on it: in a measured three-seed run, three stations and a depot
    all still read FLAT, which invites the agent to build on top of them.
    """

    @staticmethod
    def _grid(width, height, fill="F"):
        return [fill * width for _ in range(height)]

    def test_a_window_is_indexed_the_same_way_the_full_grid_was(self):
        from benchmark.env.openttd.adapter import _terrain_windows

        grid = ["FFFFF", "FFWFF", "FFFFF", "FFFFF", "FFFFF"]
        window = _terrain_windows(grid, [(2, 1)], 1, 5, 5)[0]
        x0, y0 = window["origin"]
        assert window["rows"][1 - y0][2 - x0] == grid[1][2] == "W"

    def test_every_place_worth_serving_gets_ground_around_it(self):
        from benchmark.env.openttd.adapter import _terrain_windows

        anchors = [(10, 10), (60, 40), (3, 61)]
        windows = _terrain_windows(self._grid(64, 64), anchors, 4, 64, 64)
        covered = {
            (window["origin"][0] + column, window["origin"][1] + row)
            for window in windows
            for row, line in enumerate(window["rows"])
            for column in range(len(line))
        }
        for anchor in anchors:
            assert anchor in covered

    def test_ground_at_the_map_edge_is_clipped_not_wrapped(self):
        from benchmark.env.openttd.adapter import _terrain_windows

        window = _terrain_windows(self._grid(20, 20), [(0, 19)], 4, 20, 20)[0]
        assert window["origin"] == [0, 15]
        assert all(len(row) == 5 for row in window["rows"])
        assert len(window["rows"]) == 5

    def test_a_place_inside_another_place_is_not_sent_twice(self):
        """Industries cluster beside towns, so the same ground is in range of
        several of them. Emitting a box already covered by one just spends bytes --
        but the place that was dropped still has to be findable by name.
        """
        from benchmark.env.openttd.adapter import _terrain_windows

        windows = _terrain_windows(
            self._grid(40, 40), [(20, 20), (20, 20)], 4, 40, 40, ["a mine", "a town"]
        )
        assert len(windows) == 1
        assert windows[0]["around"] == ["a mine", "a town"]

    def test_a_square_says_which_places_it_covers(self):
        """Eighty-two unlabelled squares make the agent test every origin against
        a coordinate to find the ground beside one particular coal mine.
        """
        from benchmark.env.openttd.adapter import _terrain_windows

        windows = _terrain_windows(
            self._grid(64, 64), [(10, 10), (50, 50)], 4, 64, 64, ["Dadingworth Forest", "Bindingham"]
        )
        assert [window["around"] for window in windows] == [
            ["Dadingworth Forest"], ["Bindingham"]
        ]

    def test_changes_are_measured_against_the_opening_map(self):
        """Against the previous turn, a station built in month two would vanish
        from the report in month three -- and it is still there.
        """
        from benchmark.env.openttd.adapter import _terrain_changes

        opening = ["FFFF", "FFFF"]
        now = ["FFXF", "FFFF"]
        assert _terrain_changes(opening, now) == [[2, 0, "X"]]

    def test_an_untouched_map_reports_no_changes(self):
        from benchmark.env.openttd.adapter import _terrain_changes

        grid = self._grid(16, 16)
        assert _terrain_changes(grid, list(grid)) == []

    def test_the_map_is_re_read_after_anything_that_changes_ground(self):
        """Only Terraform used to invalidate it, so BuildStation and BuildDepot
        left the agent looking at ground that no longer existed.
        """
        from benchmark.env.openttd.adapter import GROUND_CHANGING_ACTIONS

        for action in ("BuildStation", "BuildDepot", "Demolish", "Terraform",
                       "ConnectRoad", "BuildRoad", "BuildRail", "BuildBridge"):
            assert action in GROUND_CHANGING_ACTIONS
        for action in ("PurchaseVehicle", "TakeLoan", "SkipTurn", "RenameStation"):
            assert action not in GROUND_CHANGING_ACTIONS

    def test_the_map_costs_a_fraction_of_what_the_full_grid_did(self):
        """The point of the change, asserted on the real thing: a default OpenTTD
        map with the object counts a real episode produced.
        """
        from benchmark.core.jsonio import dumps
        from benchmark.env.openttd.adapter import _terrain_windows

        width = height = 256
        grid = self._grid(width, height)
        # 55 industries and 27 towns, the counts a measured seed produced.
        anchors = [((index * 37) % width, (index * 53) % height) for index in range(82)]
        windows = _terrain_windows(grid, anchors, 4, width, height)
        assert len(dumps(windows)) < len(dumps(grid)) / 3


def _covered_tiles(map_info):
    """The observation's squares of ground, flattened to one code per tile."""
    tiles = {}
    for window in map_info.get("terrain") or []:
        x0, y0 = window["origin"]
        for offset, row in enumerate(window["rows"]):
            for index, code in enumerate(row):
                tiles[(x0 + index, y0 + offset)] = code
    return tiles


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
        # The map is squares of ground around the places worth serving, so what
        # completeness means is that every one of them got some.
        covered = _covered_tiles(observation["map"])
        assert covered
        for place in observation["industries"] + observation["towns"]:
            assert tuple(place["tile"]) in covered, place["name"]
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
        terrain = _covered_tiles(observation["map"])

        def flat_near(tile, radius=5):
            for distance in range(1, radius + 1):
                for dy in range(-distance, distance + 1):
                    for dx in range(-distance, distance + 1):
                        if abs(dx) + abs(dy) != distance:
                            continue
                        if terrain.get((tile[0] + dx, tile[1] + dy)) == "F":
                            return [tile[0] + dx, tile[1] + dy]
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

    def test_a_turn_is_exactly_the_days_it_asked_for(self, environment):
        """`after != before` was all this used to check, and it passed throughout
        the period when a 30-day turn was delivering 34 to 69 days -- OpenTTD runs
        in real time and was simulating the model's thinking time too.
        """
        import datetime

        before = environment.observe()
        report = environment.advance()
        after = environment.observe()["date"]
        elapsed = (
            datetime.date.fromisoformat(after)
            - datetime.date.fromisoformat(before["date"])
        ).days
        assert elapsed == before["days_per_turn"], (
            f"asked for {before['days_per_turn']} days and got {elapsed}"
        )
        assert isinstance(report.done, bool)

    def test_the_clock_does_not_run_between_turns(self, environment):
        """The gap between turns is where a model thinks, and it can be a minute.
        If the game runs through it, a slow model is handed more months to earn
        money in than a fast one.
        """
        import time

        before = environment.observe()["date"]
        time.sleep(12)
        environment._state = environment._request_state()
        assert environment.observe()["date"] == before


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
class TestLiveDelivery:
    """Does a correct route move cargo and earn money?

    This is the one property the whole benchmark rests on, and for a long time it
    was false: no episode ever moved a single unit. Every score reported in that
    period was a measurement of a broken pipeline rather than of a model.

    It went unnoticed because the failure looked exactly like a legitimate zero.
    A model that builds nothing scores nothing, and so did a model that built the
    textbook coal route. Only a control with a known-good answer tells them
    apart, so this is that control. It costs a year of game time; it is worth it.
    """

    def test_a_coal_route_delivers_and_earns(self, tmp_path):
        environment = OpenTTDEnvironment(
            allow_preview=True, work_dir=str(tmp_path / "haul"), admin_port=3989
        )
        try:
            state = environment.reset(_LiveScenario(), 7)
            terrain = _covered_tiles(state["map"])
            taken: set[tuple[int, int]] = set()

            def flat_near(tile):
                for distance in range(1, 4):
                    for dy in range(-distance, distance + 1):
                        for dx in range(-distance, distance + 1):
                            if max(abs(dx), abs(dy)) != distance:
                                continue
                            x, y = tile[0] + dx, tile[1] + dy
                            if terrain.get((x, y)) == "F" and (x, y) not in taken:
                                taken.add((x, y))
                                return [x, y]
                return None

            industries = state["industries"]
            producers = [i for i in industries if "COAL" in (i.get("produces") or {})]
            consumers = [i for i in industries if "COAL" in (i.get("accepts") or [])]
            if not producers or not consumers:
                pytest.skip("this map has no coal mine and power station pair")

            load_site = flat_near(producers[0]["tile"])
            drop_site = flat_near(consumers[0]["tile"])
            assert load_site and drop_site, "no flat land beside the industries"

            assert environment.apply({"action": "TakeLoan", "amount": 100_000}).ok
            load = environment.apply(
                {"action": "BuildStation", "kind": "TRUCK", "tile": load_site}
            )
            drop = environment.apply(
                {"action": "BuildStation", "kind": "TRUCK", "tile": drop_site}
            )
            assert load.ok and drop.ok, (load.reason, drop.reason)

            depot_site = flat_near(load_site)
            depot = environment.apply(
                {"action": "BuildDepot", "mode": "ROAD", "tile": depot_site}
            )
            assert depot.ok, depot.reason
            assert depot.created.get("depot_tile") == depot_site, (
                "a new depot must be usable at once, named by the tile it was "
                "asked for rather than by an id the agent has to guess"
            )

            haul = environment.apply(
                {"action": "ConnectRoad", "from": load_site, "to": drop_site}
            )
            assert haul.ok, haul.reason
            spur = environment.apply(
                {"action": "ConnectRoad", "from": depot_site, "to": load_site}
            )
            assert spur.ok, spur.reason

            engines = [
                e
                for e in environment.observe()["available_engines"]
                if e["kind"] == "TRUCK" and e["cargo"] == "COAL"
            ]
            assert engines, "no coal truck is available in this year"

            bought = environment.apply({
                "action": "PurchaseVehicle",
                "depot_tile": depot.created["depot_tile"],
                "engine_id": engines[0]["engine_id"],
                "count": 3,
                "orders": [
                    {"station_id": load.created["station_id"], "flags": ["LOAD_FULL"]},
                    {"station_id": drop.created["station_id"], "flags": ["UNLOAD_ALL"]},
                ],
            })
            assert bought.ok, bought.reason
            # count is not advisory: a fleet of one where three were paid for is a
            # different route, and used to be reported as a complete purchase.
            assert bought.created["count"] == 3, bought.created

            def moved() -> int:
                return sum(
                    int(batch.get("transported", 0) or 0)
                    for industry in environment.observe()["industries"]
                    for batch in (industry.get("produces") or {}).values()
                    if isinstance(batch, dict)
                )

            for _ in range(8):
                environment.advance()
                if moved() > 0:
                    break

            assert moved() > 0, (
                "no cargo moved on a hand-built coal route: stations, road, depot "
                "and trucks all reported success, so the failure is in the harness "
                "rather than in any decision a model could make"
            )
        finally:
            environment.close()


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
        scenario = load_scenario("default")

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

    def test_station_ratings_are_averaged_per_station_on_a_zero_to_one_scale(self):
        """The bridge passes OpenTTD's 0..255 through untouched. Every metric that
        reads this calls it a ratio, so the conversion has to happen here -- a raw
        204 arriving where 0.8 was meant reads as a wildly good station."""
        snapshot = self._environment({
            "stations": [{"station_id": 3, "ratings": {"COAL": 204, "GOOD": 153}}],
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

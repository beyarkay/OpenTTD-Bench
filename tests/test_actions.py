"""Action schema, response parsing, and three-stage validation.

The rule these tests defend is the one from the specification: everything is
explicit, and nothing is interpreted by heuristics. An action the agent got wrong
must come back as a *recorded rejection with an explanation*, never as a guess at
what it might have meant, and never as a crashed episode.
"""

from __future__ import annotations

import pytest

from benchmark.benchmark_runner.parsing import parse_response, repair_instruction
from benchmark.benchmark_runner.validation import ActionValidator, describe_record
from benchmark.env import create_environment
from benchmark.env.actions import (
    ACTION_NAMES,
    ACTIONS,
    ACTIONS_BY_CATEGORY,
    action_reference,
    validate_action,
)
from benchmark.scenarios import load_scenario

#: Named explicitly in the specification. Extras are allowed; absences are not.
REQUIRED_ACTIONS = (
    "BuildRail",
    "BuildRoad",
    "BuildStation",
    "BuildDepot",
    "PurchaseVehicle",
    "SellVehicle",
    "ModifyOrders",
    "RenameStation",
    "TakeLoan",
    "RepayLoan",
    "Demolish",
    "Terraform",
    "BuildBridge",
    "BuildTunnel",
    "BuildAirport",
    "BuildDock",
    "SkipTurn",
)


@pytest.fixture
def world():
    environment = create_environment("sim")
    observation = environment.reset(load_scenario("startup_classic"), 0)
    yield environment, observation
    environment.close()


class TestActionRegistry:
    def test_every_specified_action_exists(self):
        missing = [name for name in REQUIRED_ACTIONS if name not in ACTION_NAMES]
        assert missing == []

    def test_every_action_is_documented_and_categorised(self):
        for name, spec in ACTIONS.items():
            assert spec.summary.strip(), f"{name} has no summary"
            assert spec.category in ACTIONS_BY_CATEGORY, name
            assert set(spec.required) <= set(spec.properties) | {"action"}, name

    def test_the_reference_shown_to_the_agent_covers_every_action(self):
        """The agent is told what it may do; a gap here is a hidden capability."""
        reference = {entry["name"]: entry for entry in action_reference()}
        assert set(reference) == set(ACTION_NAMES)
        for name, entry in reference.items():
            assert entry["summary"].strip(), name
            assert entry["schema"]["title"] == name
            assert entry["schema"]["additionalProperties"] is False, name

    def test_unknown_actions_are_rejected_with_a_suggestion(self):
        errors = validate_action({"action": "BuildTrain"})
        assert errors
        joined = " ".join(str(error) for error in errors)
        assert "BuildTrain" in joined
        # A near-miss gets a pointer, which is feedback rather than interpretation:
        # the action is still rejected.
        assert "did you mean" in joined.lower()

    def test_a_mode_kind_mix_up_is_told_the_right_value(self):
        """The action set carries two overlapping vocabularies -- depots take a
        vehicle kind, bridges take a transport mode -- and a real model tripped
        over it three times in one episode. Listing the legal values was not
        enough; the rejection now names the one that was meant."""
        errors = validate_action(
            {"action": "BuildBridge", "from": [1, 1], "to": [1, 3], "mode": "BUS"}
        )
        assert errors
        assert "the mode you want is ROAD" in errors[0].message

        errors = validate_action({"action": "BuildDepot", "tile": [5, 5], "kind": "ROAD"})
        assert errors
        assert "the kind you want is BUS or TRUCK" in errors[0].message

    def test_a_genuinely_unknown_value_gets_no_invented_hint(self):
        errors = validate_action(
            {"action": "BuildBridge", "from": [1, 1], "to": [1, 3], "mode": "TELEPORT"}
        )
        assert errors
        assert "must be one of" in errors[0].message
        assert "you want" not in errors[0].message

    def test_missing_required_fields_name_the_field(self):
        errors = validate_action({"action": "BuildStation"})
        assert any("kind" in str(error) or "tile" in str(error) for error in errors)

    def test_wrong_types_are_rejected(self):
        assert validate_action({"action": "TakeLoan", "amount": "lots"})
        assert validate_action({"action": "BuildRail", "start": [1, 2], "end": "over there"})

    def test_non_objects_are_rejected_rather_than_coerced(self):
        assert validate_action("BuildRail")
        assert validate_action(None)
        assert validate_action([{"action": "SkipTurn"}])


class TestResponseParsing:
    def test_plain_json_object(self):
        parsed = parse_response('{"actions": [{"action": "SkipTurn"}]}')
        assert parsed.ok
        assert parsed.extraction == "direct"
        assert parsed.actions == ({"action": "SkipTurn"},)

    def test_fenced_json(self):
        parsed = parse_response('Here you go:\n```json\n{"actions": []}\n```\nHope that helps!')
        assert parsed.ok
        assert parsed.extraction == "fenced"

    def test_json_surrounded_by_prose(self):
        parsed = parse_response('I will wait.\n{"actions": [{"action": "SkipTurn"}]}\nDone.')
        assert parsed.ok

    def test_braces_inside_strings_do_not_end_the_scan(self):
        parsed = parse_response('{"thoughts": "a } brace", "actions": []}')
        assert parsed.ok
        assert parsed.thoughts == "a } brace"

    def test_trailing_commas_are_repaired(self):
        parsed = parse_response('{"actions": [{"action": "SkipTurn"},],}')
        assert parsed.ok
        assert "repaired" in parsed.extraction

    def test_a_bare_action_object_is_wrapped(self):
        parsed = parse_response('{"action": "SkipTurn"}')
        assert parsed.ok
        assert "wrapped" in parsed.extraction
        assert parsed.actions == ({"action": "SkipTurn"},)

    def test_plan_and_notes_are_captured(self):
        parsed = parse_response(
            '{"thoughts": "t", "notes": "n", "plan": {"horizon_turns": 12, '
            '"goals": ["coal route"]}, "actions": []}'
        )
        assert parsed.plan_horizon == 12
        assert parsed.plan_goals == ("coal route",)
        assert parsed.notes == "n"

    def test_empty_responses_fail_with_a_reason(self):
        parsed = parse_response("   ")
        assert not parsed.ok
        assert "empty" in parsed.error

    def test_prose_only_responses_fail_without_guessing(self):
        parsed = parse_response("I think we should build a coal line to Fardon.")
        assert not parsed.ok
        assert parsed.actions == ()

    def test_a_bare_action_list_keeps_every_action(self):
        """Silently executing a subset of what the agent asked for is the worst
        available outcome, so a top-level list is wrapped whole."""
        parsed = parse_response(
            '[{"action": "SkipTurn"}, {"action": "TakeLoan", "amount": 5000}]'
        )
        assert parsed.ok
        assert len(parsed.actions) == 2

    def test_a_list_of_non_actions_is_refused_rather_than_guessed(self):
        parsed = parse_response('["build a coal line", "buy trucks"]')
        assert not parsed.ok

    def test_repair_instructions_only_ask_for_formatting(self):
        """A repair prompt that hinted at strategy would be prompt engineering."""
        instruction = repair_instruction("the response was empty")
        lowered = instruction.lower()
        assert "json" in lowered
        for hint in ("build", "profit", "loan", "route", "station"):
            assert hint not in lowered


class TestThreeStageValidation:
    def test_valid_actions_are_accepted_and_charged(self, world):
        environment, observation = world
        records = ActionValidator().execute_turn(
            environment, observation, [{"action": "TakeLoan", "amount": 50_000}]
        )
        assert [record.accepted for record in records] == [True]
        assert records[0].stage == "accepted"

    def test_schema_failures_stop_at_stage_one(self, world):
        environment, observation = world
        records = ActionValidator().execute_turn(
            environment, observation, [{"action": "TakeLoan", "amount": -5}]
        )
        assert records[0].stage == "schema"
        assert not records[0].accepted

    def test_semantic_failures_are_explained_in_terms_of_the_world(self, world):
        environment, observation = world
        records = ActionValidator().execute_turn(
            environment, observation, [{"action": "SellVehicle", "vehicle_id": 999}]
        )
        assert records[0].stage in ("semantic", "environment")
        assert records[0].errors
        assert "999" in " ".join(records[0].errors)

    def test_an_invalid_action_does_not_stop_the_turn(self, world):
        """The agent continues: one bad action must not cost the whole turn."""
        environment, observation = world
        records = ActionValidator().execute_turn(
            environment,
            observation,
            [
                {"action": "Nonsense"},
                {"action": "TakeLoan", "amount": 10_000},
                {"action": "SellVehicle", "vehicle_id": 4242},
                {"action": "SkipTurn"},
            ],
        )
        assert [record.accepted for record in records] == [False, True, False, True]

    def test_out_of_bounds_tiles_are_rejected_by_the_environment(self, world):
        environment, observation = world
        width = observation["map"]["width"]
        records = ActionValidator().execute_turn(
            environment,
            observation,
            [{"action": "BuildStation", "kind": "TRUCK", "tile": [width + 5, 0]}],
        )
        assert not records[0].accepted

    def test_the_action_limit_is_reported_not_silently_truncated(self, world):
        environment, observation = world
        actions = [{"action": "SkipTurn"} for _ in range(5)]
        records = ActionValidator(max_actions_per_turn=2).execute_turn(
            environment, observation, actions
        )
        assert len(records) == 5
        assert sum(record.accepted for record in records) == 2
        assert "limit" in records[2].errors[0]

    def test_feedback_names_the_action_and_the_reason(self, world):
        environment, observation = world
        records = ActionValidator().execute_turn(
            environment, observation, [{"action": "RepayLoan", "amount": 99_999_999}]
        )
        text = describe_record(records[0])
        assert "RepayLoan" in text
        assert records[0].errors[0] in text

    def test_later_actions_see_earlier_ones(self, world):
        """Building a station then renaming it in the same turn must work."""
        environment, observation = world
        tile = observation["towns"][0]["tile"]
        records = ActionValidator().execute_turn(
            environment,
            observation,
            [
                {"action": "BuildStation", "kind": "TRUCK", "tile": tile},
                {"action": "RenameStation", "station_id": 0, "name": "Testville Freight"},
            ],
        )
        assert records[0].accepted
        assert records[1].accepted, records[1].errors

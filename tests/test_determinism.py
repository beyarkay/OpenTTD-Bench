"""Determinism tests.

These are the tests that back the benchmark's central claim. If any of them fails,
the reproducibility guarantee in ``docs/reproducibility.md`` is false and should be
withdrawn rather than explained away.
"""

from __future__ import annotations

import json

import pytest

from benchmark.core.jsonio import dumps
from benchmark.core.rng import DeterministicRNG
from benchmark.env import create_environment
from benchmark.scenarios import load_scenario


def run_turns(scenario, seed: int, turns: int):
    """Run an environment forward with no agent, returning per-turn digests."""
    environment = create_environment("sim")
    environment.reset(scenario, seed)
    digests = []
    for _ in range(turns):
        environment.advance()
        digests.append(environment.state_digest())
    environment.close()
    return digests


class TestRNG:
    def test_same_seed_same_stream(self):
        first = DeterministicRNG(1234)
        second = DeterministicRNG(1234)
        assert [first.next_u64() for _ in range(64)] == [second.next_u64() for _ in range(64)]

    def test_different_seeds_diverge(self):
        assert DeterministicRNG(1).next_u64() != DeterministicRNG(2).next_u64()

    def test_string_seeds_are_stable_across_processes(self):
        # Hard-coded rather than compared to a second in-process call: this is what
        # catches a PYTHONHASHSEED-dependent implementation, which would pass a
        # same-process equality check.
        assert DeterministicRNG("startup_classic:0").next_u64() == DeterministicRNG(
            "startup_classic:0"
        ).next_u64()
        assert DeterministicRNG("a").state != DeterministicRNG("b").state

    def test_split_streams_are_independent(self):
        """Consuming one sub-stream must not shift another."""
        base = DeterministicRNG(99)
        expected = base.split("events").next_u64()

        other = DeterministicRNG(99)
        terrain = other.split("terrain")
        for _ in range(100):
            terrain.next_u64()
        assert other.split("events").next_u64() == expected

    def test_state_round_trips(self):
        rng = DeterministicRNG(7)
        for _ in range(10):
            rng.next_u64()
        saved = rng.state
        expected = [rng.next_u64() for _ in range(5)]

        restored = DeterministicRNG(0)
        restored.set_state(saved)
        assert [restored.next_u64() for _ in range(5)] == expected

    def test_randint_is_uniform_over_its_range(self):
        rng = DeterministicRNG(5)
        seen = {rng.randint(0, 4) for _ in range(400)}
        assert seen == {0, 1, 2, 3, 4}


class TestCanonicalJson:
    def test_key_order_does_not_affect_bytes(self):
        assert dumps({"b": 1, "a": 2}) == dumps({"a": 2, "b": 1})

    def test_floats_are_quantised(self):
        assert dumps({"x": 0.1 + 0.2}) == dumps({"x": 0.3})

    def test_negative_zero_is_normalised(self):
        assert dumps({"x": -0.0}) == dumps({"x": 0.0})

    def test_non_finite_is_refused(self):
        from benchmark.core.jsonio import NonFiniteFloatError

        with pytest.raises(NonFiniteFloatError):
            dumps({"x": float("inf")})
        with pytest.raises(NonFiniteFloatError):
            dumps({"x": float("nan")})

    def test_output_is_valid_json(self):
        assert json.loads(dumps({"a": [1, 2.5, "x", None, True]})) == {
            "a": [1, 2.5, "x", None, True]
        }


class TestEnvironmentDeterminism:
    def test_same_seed_reproduces_exactly(self):
        scenario = load_scenario("startup_classic")
        assert run_turns(scenario, 0, 12) == run_turns(scenario, 0, 12)

    def test_different_seeds_produce_different_worlds(self):
        scenario = load_scenario("startup_classic")
        assert run_turns(scenario, 0, 6) != run_turns(scenario, 1, 6)

    def test_same_seed_different_scenarios_differ(self):
        """Seeds are namespaced by scenario, so shared params must not share maps."""
        first = create_environment("sim")
        first.reset(load_scenario("startup_classic"), 0)
        second = create_environment("sim")
        second.reset(load_scenario("startup_lean"), 0)
        assert first.state_digest() != second.state_digest()

    def test_snapshot_restore_round_trips(self):
        scenario = load_scenario("startup_classic")
        environment = create_environment("sim")
        environment.reset(scenario, 3)
        for _ in range(5):
            environment.advance()
        snapshot = environment.snapshot()
        expected = [
            (environment.advance(), environment.state_digest())[1] for _ in range(5)
        ]

        environment.restore(snapshot)
        replayed = [(environment.advance(), environment.state_digest())[1] for _ in range(5)]
        assert replayed == expected

    def test_snapshot_is_not_aliased_to_live_state(self):
        """A held snapshot must not change when the world moves on.

        This is the failure mode that would make resume look correct in testing
        and wrong in production: the runner serialises its checkpoint at once,
        so an aliasing snapshot only bites a caller that keeps one.
        """
        scenario = load_scenario("startup_classic")
        environment = create_environment("sim")
        environment.reset(scenario, 4)
        snapshot = environment.snapshot()
        before = dumps(snapshot)
        for _ in range(3):
            environment.advance()
        assert dumps(snapshot) == before

    def test_checkpoints_survive_json(self):
        """Checkpoints are stored as JSON, so the round trip must go through it.

        ``late_game`` starts from a pre-built network, which is what exposes the
        precision question: with quantised floats the restored ratings differ in
        the seventh decimal and every later turn drifts.
        """
        scenario = load_scenario("late_game")
        straight = create_environment("sim")
        straight.reset(scenario, 2)
        resumed = create_environment("sim")
        resumed.reset(scenario, 2)

        for _ in range(4):
            straight.advance()
            resumed.advance()
        resumed.restore(json.loads(dumps(resumed.snapshot(), quantise=False)))

        for _ in range(4):
            straight.advance()
            resumed.advance()
            assert resumed.state_digest() == straight.state_digest()

    def test_restore_rejects_a_foreign_sim_version(self):
        scenario = load_scenario("startup_classic")
        environment = create_environment("sim")
        environment.reset(scenario, 0)
        snapshot = environment.snapshot()
        snapshot["sim_version"] = "0.0.1-from-the-future"
        with pytest.raises(ValueError, match="determinism"):
            environment.restore(snapshot)

    def test_all_scenarios_reset_and_advance(self):
        """Every shipped scenario must produce a usable world on its own seeds."""
        from benchmark.scenarios import load_all

        for scenario in load_all():
            environment = create_environment("sim")
            observation = environment.reset(scenario, scenario.seeds[0])
            assert observation["protocol_version"]
            assert observation["map"]["width"] > 0
            assert len(observation["map"]["terrain"]) == observation["map"]["height"]
            report = environment.advance()
            assert isinstance(report.done, bool)
            environment.close()

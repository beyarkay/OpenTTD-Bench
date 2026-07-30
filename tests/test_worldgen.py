"""Scenario parameters must reach OpenTTD's generator, or be named as unhonoured.

These are the checks that would have caught the bug this module was written for:
twenty-two scenarios describing twenty-two worlds, all of which OpenTTD built
identically because only map size, start year and competitor count were passed
through and everything else was silently dropped.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.env.openttd.worldgen import (
    MAX_MAP_EXPONENT,
    MIN_MAP_EXPONENT,
    generator_settings,
    map_exponents,
    unsupported_params,
)
from benchmark.scenarios import load_all


class TestMapSize:
    def test_tile_counts_become_power_of_two_exponents(self):
        assert map_exponents({"map_width": 64, "map_height": 64}) == (6, 6)
        assert map_exponents({"map_width": 256, "map_height": 512}) == (8, 9)

    def test_a_size_that_is_not_a_power_of_two_snaps_to_the_nearest(self):
        """56 is not expressible; refusing would fail a scenario over nothing."""
        assert map_exponents({"map_width": 56, "map_height": 56}) == (6, 6)

    def test_sizes_outside_openttd_s_range_are_clamped(self):
        assert map_exponents({"map_width": 8, "map_height": 8}) == (
            MIN_MAP_EXPONENT,
            MIN_MAP_EXPONENT,
        )
        assert map_exponents({"map_width": 99999, "map_height": 99999}) == (
            MAX_MAP_EXPONENT,
            MAX_MAP_EXPONENT,
        )

    def test_openttd_units_win_when_given(self):
        """A scenario written in OpenTTD's own units should not round-trip."""
        params = {"map_width": 64, "openttd_map_size_x": 9, "openttd_map_size_y": 10}
        assert map_exponents(params) == (9, 10)


class TestGeneratorSettings:
    def test_town_count_is_passed_as_an_exact_number(self):
        settings = generator_settings({"town_count": 14})
        assert settings["difficulty"]["number_towns"] == 4
        assert settings["game_creation"]["custom_town_number"] == 14

    def test_water_becomes_a_sea_level_percentage(self):
        assert generator_settings({"water_fraction": 0.44})["game_creation"][
            "custom_sea_level"
        ] == 44

    def test_sea_level_stays_inside_openttd_s_range(self):
        assert generator_settings({"water_fraction": 0.0})["game_creation"][
            "custom_sea_level"
        ] == 1
        assert generator_settings({"water_fraction": 1.0})["game_creation"][
            "custom_sea_level"
        ] == 90

    def test_roughness_lands_in_a_terrain_band(self):
        flat = generator_settings({"terrain_roughness": 0.0})["difficulty"]["terrain_type"]
        rough = generator_settings({"terrain_roughness": 1.0})["difficulty"]["terrain_type"]
        assert flat == 0
        assert rough == 4

    def test_industry_count_only_distinguishes_none_from_some(self):
        """Measured against 14.1: every non-zero density built the same map, so
        claiming finer control would be a lie told in code."""
        few = generator_settings({"industry_count": 5})["difficulty"]["industry_density"]
        many = generator_settings({"industry_count": 60})["difficulty"]["industry_density"]
        none = generator_settings({"industry_count": 0})["difficulty"]["industry_density"]
        assert few == many
        assert none == 0

    def test_industry_scale_can_empty_a_map(self):
        settings = generator_settings({"industry_count": 20, "industry_scale": 0.0})
        assert settings["difficulty"]["industry_density"] == 0

    def test_max_loan_is_passed_through_in_pounds(self):
        assert generator_settings({"max_loan": 700000})["difficulty"]["max_loan"] == 700000

    def test_a_scenario_that_asks_for_nothing_sets_nothing(self):
        assert generator_settings({"turns": 48, "days_per_turn": 30}) == {}


class TestUnsupportedParams:
    def test_parameters_openttd_cannot_honour_are_named(self):
        assert "starting_cash" in unsupported_params({"starting_cash": 100000})

    def test_parameters_that_do_reach_the_generator_are_not_named(self):
        assert unsupported_params({"town_count": 12, "water_fraction": 0.2}) == []

    def test_harness_parameters_are_not_named(self):
        """turns and days_per_turn are the runner's, not the generator's."""
        assert unsupported_params({"turns": 48, "days_per_turn": 30}) == []

    def test_an_unrecognised_parameter_is_reported_rather_than_dropped(self):
        """The failure mode this whole module exists to prevent."""
        assert unsupported_params({"invented_knob": 3}) == ["invented_knob"]


class TestShippedScenarios:
    def test_every_shipped_scenario_reaches_the_generator(self):
        """Each scenario must differ from the default world in some way OpenTTD
        acts on, or it is not a scenario -- it is the same map with a new name."""
        for scenario in load_all():
            settings = generator_settings(scenario.params)
            assert settings, f"{scenario.scenario_id} sets nothing OpenTTD reads"

    def test_scenarios_that_should_differ_do_differ(self):
        by_id = {scenario.scenario_id: scenario for scenario in load_all()}
        wet = generator_settings(by_id["archipelago"].params)
        dry = generator_settings(by_id["mountainous"].params)
        assert (
            wet["game_creation"]["custom_sea_level"]
            > dry["game_creation"]["custom_sea_level"]
        )
        assert (
            generator_settings(by_id["dense_cities"].params)["game_creation"][
                "custom_town_number"
            ]
            > generator_settings(by_id["startup_classic"].params)["game_creation"][
                "custom_town_number"
            ]
        )

    def test_unhonoured_parameters_are_known_rather_than_surprising(self):
        """A scenario may ask for something OpenTTD cannot do; it may not ask for
        something nobody has looked at."""
        for scenario in load_all():
            for name in unsupported_params(scenario.params):
                assert name in {
                    "starting_cash",
                    "starting_loan",
                    "base_population",
                    "industry_closure_rate",
                    "industry_opening_rate",
                    "minimum_open_industries",
                    "prebuilt",
                    "prebuild_routes",
                    "prebuild_orphan_stations",
                    "competitor_expansion_rate",
                    "competitor_start_value",
                }, f"{scenario.scenario_id} sets unreviewed parameter {name!r}"

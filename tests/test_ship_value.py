"""
Draft value of the gun hulls (src/llm/ship_value.py, scripts/calibrate_ship_values.py):
follows the ship data, is relative to the battleship, and carries a measured
correction that has to be measured again once a hull has changed too much.
"""

import copy
import json
from pathlib import Path

import pytest

from src.llm.fleet_draft import FIGHT_POINTS, PD_POINTS_PER_TURRET, ship_point_cost
from src.llm.ship_value import (
    CALIBRATION_PATH, CORRECTION, REFERENCE_HULL, corrected_fight_value, fight_value, has_guns, kills_per_minute,
    load_calibration)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def fleet():
    return json.loads((ROOT / "data" / "fleet_ships.json").read_text())


GUN_HULLS = ("frigate", "destroyer", "battlecruiser", "cruiser", "battleship", "dreadnought", "dreadnought_siege")


def test_the_battleship_is_the_yardstick(fleet):
    assert REFERENCE_HULL == "battleship"
    assert fight_value("battleship", fleet) == corrected_fight_value("battleship", fleet) == 1.0
    turrets = sum(w["type"] == "pd_laser" for w in fleet["ships"]["battleship"]["weapons"])
    assert ship_point_cost("battleship", fleet) == FIGHT_POINTS + PD_POINTS_PER_TURRET * turrets == 43


def test_only_gun_hulls_have_a_fight_value(fleet):
    assert {h for h in fleet["ships"] if has_guns(h, fleet)} == set(GUN_HULLS) == set(CORRECTION)
    for hull in ("corvette", "cruiser_torpedo"):
        assert fight_value(hull, fleet) == corrected_fight_value(hull, fleet) == 0.0
    # Their prices are the torpedo rule's (docs/draft_mode.md), untouched by this one.
    assert (ship_point_cost("corvette", fleet), ship_point_cost("cruiser_torpedo", fleet)) == (20, 78)


def _with(fleet, change):
    data = copy.deepcopy(fleet)
    change(data)
    return data


@pytest.mark.parametrize("hull", [h for h in GUN_HULLS if h != REFERENCE_HULL])
def test_price_follows_armor_guns_and_engine(fleet, hull):
    base = corrected_fight_value(hull, fleet)

    def thicker(data):
        for section in data["ships"][hull]["armor"]["sections"].values():
            section["thickness_cm"] *= 1.5

    def fewer_guns(data):
        guns = data["ships"][hull]["weapons"]
        guns.remove(next(w for w in guns if w["type"] != "pd_laser"))

    def slower(data):
        data["ships"][hull]["performance"]["combat_acceleration_ms2"] *= 0.5

    assert corrected_fight_value(hull, _with(fleet, thicker)) > 1.05 * base
    assert corrected_fight_value(hull, _with(fleet, fewer_guns)) < 0.95 * base
    assert corrected_fight_value(hull, _with(fleet, slower)) < base


def test_a_better_gun_makes_its_hull_dearer(fleet):
    def weaker(data):
        data["weapon_types"]["heavy_siege_coiler_mk3"]["kinetic_energy_gj"] *= 0.5

    assert ship_point_cost("dreadnought_siege", _with(fleet, weaker)) < ship_point_cost("dreadnought_siege", fleet)
    assert ship_point_cost("dreadnought", _with(fleet, weaker)) == ship_point_cost("dreadnought", fleet)


def test_value_is_the_square_root_of_offence_times_durability(fleet):
    mirror = kills_per_minute("battleship", "battleship", fleet)
    offence = kills_per_minute("dreadnought", "battleship", fleet) / mirror
    durability = mirror / kills_per_minute("battleship", "dreadnought", fleet)
    assert offence > 1 and durability > 1
    assert fight_value("dreadnought", fleet) == pytest.approx((offence * durability) ** 0.5)


def test_the_measured_ships_are_these_ships(fleet):
    """The correction was measured on ships like these. When a hull has moved
    further, fight the battles again:
    scripts/calibrate_ship_values.py (its docstring has the commands)."""
    calibration = load_calibration()
    assert calibration["reference"] == REFERENCE_HULL and CALIBRATION_PATH.exists()
    for hull, row in calibration["hulls"].items():
        assert fight_value(hull, fleet) == pytest.approx(row["formula"], rel=0.15), hull
        assert CORRECTION[hull] == row["correction"], hull
        assert 0.5 < row["correction"] < 2.0, hull


def test_a_missing_calibration_means_no_correction(tmp_path):
    assert load_calibration(tmp_path / "none.json").get("hulls", {}) == {}


def test_the_readme_quotes_these_prices(fleet):
    text = (ROOT / "README.md").read_text()
    labels = {"cruiser_torpedo": "Torpedo cruiser", "dreadnought_siege": "Siege dreadnought"}
    for hull in fleet["ships"]:
        label = labels.get(hull, hull.capitalize())
        assert f"| {label} | {ship_point_cost(hull, fleet)} |" in text, hull

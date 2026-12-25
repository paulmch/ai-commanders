"""
What a gun ship is worth in a fight, from its own data: how hard it hits x how
long it lives.

By Lanchester's square law a fleet of n equal ships fights like n^2 x offence x
durability, so the fair price of one ship is proportional to
sqrt(offence x durability): twice the armor does not double what a ship is
worth, and armor behind weak guns is worth less than the same armor behind
strong ones. Here

* offence    = battleships it would kill per minute with every gun it carries,
* durability = minutes it would live under a battleship's guns,

both from the engine's own parts and nothing else: the hits it takes on nose
and side to lose bridge or reactor (src/shots_to_kill.py, armor, crater,
modules), the salvo rhythm, and the chance to hit a hull of this size and
acceleration, steady and dodging, over the ranges battles are fought at
(src/firecontrol.py). Change a ship's armor, guns, size or engine and its value
moves by itself.

What the formula cannot see - who gets the first salvo, who can hold the nose
on the enemy, which facing the hits come in on - is measured: every class
fights every other class, and `scripts/calibrate_ship_values.py` writes one
correction factor per class to data/ship_value_calibration.json. The factor
multiplies the formula, so a corrected price still follows the ship's data.
tests/test_ship_value.py fails when a hull has moved so far from what was
measured that the battles have to be fought again.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

try:
    from ..combat import HitLocation, Weapon
    from ..firecontrol import TargetMotion, calculate_hit_probability
    from ..geometry import create_geometry_from_fleet_data
    from ..physics import Vector3D
    from ..shots_to_kill import simulate_shots_to_kill
except ImportError:  # pragma: no cover - script-style import path
    from combat import HitLocation, Weapon
    from firecontrol import TargetMotion, calculate_hit_probability
    from geometry import create_geometry_from_fleet_data
    from physics import Vector3D
    from shots_to_kill import simulate_shots_to_kill

# Every value is relative to this hull (its own value is 1).
REFERENCE_HULL = "battleship"
# Ranges the guns of a battle are fired at (km), equally weighted.
RANGES_KM = (100.0, 150.0, 200.0, 250.0, 300.0)
# Hits come in on the nose and on the side equally often: rule-based captains
# keep the nose on the enemy, LLM fleets take most of theirs on the side
# (311 of 381 on the siege dreadnoughts of the recorded Opus - Neon battle).
FACINGS = (HitLocation.NOSE, HitLocation.LATERAL)

CALIBRATION_PATH = Path(__file__).parent.parent.parent / "data" / "ship_value_calibration.json"


def _guns(hull: str, fleet_data: Dict[str, Any]) -> Dict[str, int]:
    """Gun mounts of a hull by weapon type."""
    types = fleet_data.get("weapon_types", {})
    guns: Dict[str, int] = {}
    for mount in fleet_data["ships"][hull].get("weapons", []):
        wtype = mount.get("type")
        if types.get(wtype, {}).get("kinetic_energy_gj", 0.0) > 0:
            guns[wtype] = guns.get(wtype, 0) + 1
    return guns


def has_guns(hull: str, fleet_data: Dict[str, Any]) -> bool:
    """Whether the hull mounts any gun (torpedo boats do not)."""
    return bool(_guns(hull, fleet_data))


def shots_per_minute(gun: Weapon) -> float:
    """Sustained rate of fire over a full salvo cycle."""
    cycle_s = (gun.salvo_size - 1) * gun.intra_salvo_cooldown_s + gun.cooldown_s
    return 60.0 * gun.salvo_size / cycle_s if cycle_s > 0 else 0.0


def mean_hit_chance(gun: Weapon, target: str, fleet_data: Dict[str, Any]) -> float:
    """
    P(hit) of one round at a target that holds its nose on the shooter, averaged
    over RANGES_KM, half of it against a steady target and half against one that
    dodges.
    """
    zero, nose = Vector3D(0.0, 0.0, 0.0), Vector3D(-1.0, 0.0, 0.0)
    geometry = create_geometry_from_fleet_data(target, fleet_data)
    accel = fleet_data["ships"][target]["performance"]["combat_acceleration_ms2"]
    total = 0.0
    for km in RANGES_KM:
        if km > gun.range_km:
            continue
        for dodges in (False, True):
            total += calculate_hit_probability(
                zero, zero, Vector3D(km * 1000.0, 0.0, 0.0), zero, geometry, nose, gun.muzzle_velocity_kps,
                target_motion=TargetMotion(accel_ms2=accel, dodges=dodges)).hit_probability
    return total / (2 * len(RANGES_KM))


def kills_per_minute(shooter: str, target: str, fleet_data: Dict[str, Any]) -> float:
    """Ships like `target` that all guns of one `shooter` kill per minute."""
    ships = fleet_data["ships"]
    return _kills_per_minute(shooter, target, json.dumps(
        {"ships": {h: ships[h] for h in (shooter, target)}, "weapon_types": fleet_data["weapon_types"]}))


@lru_cache(maxsize=256)
def _kills_per_minute(shooter: str, target: str, data_json: str) -> float:
    """kills_per_minute, remembered per ship data (a price table asks for the same pairs again)."""
    fleet_data = json.loads(data_json)
    total = 0.0
    for wtype, mounts in _guns(shooter, fleet_data).items():
        gun = Weapon.from_json(wtype, fleet_data["weapon_types"][wtype])
        per_hit = sum(1.0 / simulate_shots_to_kill(gun, target, facing, fleet_data).shots_to_kill
                      for facing in FACINGS) / len(FACINGS)
        total += mounts * shots_per_minute(gun) * mean_hit_chance(gun, target, fleet_data) * per_hit
    return total


def fight_value(hull: str, fleet_data: Dict[str, Any]) -> float:
    """
    sqrt(offence x durability) of a gun hull, 1.0 for the reference hull, before
    the measured correction. 0 for a hull without guns.
    """
    if hull == REFERENCE_HULL:
        return 1.0
    if not has_guns(hull, fleet_data):
        return 0.0
    mirror = kills_per_minute(REFERENCE_HULL, REFERENCE_HULL, fleet_data)
    offence = kills_per_minute(hull, REFERENCE_HULL, fleet_data) / mirror
    durability = mirror / kills_per_minute(REFERENCE_HULL, hull, fleet_data)
    return math.sqrt(offence * durability)


def load_calibration(path: Optional[Path] = None) -> Dict[str, Any]:
    """The measured corrections (none when the file is missing)."""
    try:
        with open(path or CALIBRATION_PATH) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


CORRECTION: Dict[str, float] = {
    hull: float(row["correction"]) for hull, row in load_calibration().get("hulls", {}).items()}


def corrected_fight_value(hull: str, fleet_data: Dict[str, Any]) -> float:
    """fight_value x what the class-against-class battles say about this class."""
    return fight_value(hull, fleet_data) * CORRECTION.get(hull, 1.0)

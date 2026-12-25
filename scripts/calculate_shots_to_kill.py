#!/usr/bin/env python3
"""
Calculate shots-to-kill for all weapon/ship/facing combinations via simulation.

This script simulates combat to determine how many hits are needed to destroy
each ship class from full armor, for each weapon type and hit location.
"""

import sys
from pathlib import Path

# Add project root to path for proper imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import json
from src.combat import (
    Weapon, HitLocation, crater_area_for_mass, load_fleet_data, create_weapon_from_fleet_data,
)
from src.shots_to_kill import (
    TORPEDO_KINETIC_FLAT_CHIPPING, TORPEDO_KINETIC_IMPACT_AREA_M2, SimulationResult, simulate_shots_to_kill,
)


# Crater of a slug that has no crater_area_m2 of its own: the engine's formula, so the
# published tables cannot drift from what the simulation does.
impact_area_for_projectile_mass = crater_area_for_mass


def create_torpedo_weapon(
    fleet_data: dict,
    impact_velocity_kps: float = 5.0,
    weapon_key: str = "torpedo_launcher",
) -> Weapon:
    """Create a torpedo weapon with calculated kinetic energy at given impact velocity.

    Penetrator mass / cooldown / range / magazine are read from fleet_ships.json
    rather than hard-coded, so the table tracks the data the simulation uses.
    """
    torp_data = fleet_data["weapon_types"][weapon_key]
    penetrator_mass_kg = torp_data["penetrator_mass_kg"]
    # KE = 0.5 * m * v^2
    velocity_ms = impact_velocity_kps * 1000
    kinetic_energy_j = 0.5 * penetrator_mass_kg * velocity_ms ** 2
    kinetic_energy_gj = kinetic_energy_j / 1e9

    return Weapon(
        name=f"Torpedo @ {impact_velocity_kps} km/s",
        weapon_type="torpedo",
        kinetic_energy_gj=kinetic_energy_gj,
        cooldown_s=torp_data["cooldown_s"],
        range_km=torp_data["range_km"],
        # Match the engine's torpedo penetrator chipping, not the coilgun value.
        flat_chipping=TORPEDO_KINETIC_FLAT_CHIPPING,
        mass_tons=torp_data["mass_tons"],
        magazine=torp_data["magazine"],
        muzzle_velocity_kps=impact_velocity_kps,
        warhead_mass_kg=penetrator_mass_kg,
        mount=torp_data.get("mount", "hull_turret"),
        is_missile=True,
    )


def format_shots(result: SimulationResult) -> str:
    """Render a shots-to-kill cell.

    A result that hit the shot cap was never actually a kill, so print it as
    ">N" instead of an exact-looking count.
    """
    if result.kill_reason == "survived":
        return f">{result.shots_to_kill}"
    return str(result.shots_to_kill)


# Every hull in data/fleet_ships.json, variants next to their base class.
SHIP_TYPES = [
    "corvette", "frigate", "destroyer", "cruiser", "cruiser_torpedo",
    "battlecruiser", "battleship", "dreadnought", "dreadnought_siege",
]

# Table names for hull keys that are not a plain class name (docs/ships.md
# section titles).
DISPLAY_NAMES = {
    "cruiser_torpedo": "Torpedo Cruiser",
    "dreadnought_siege": "Siege Dreadnought",
}


def display_name(ship_type: str) -> str:
    return DISPLAY_NAMES.get(ship_type, ship_type.capitalize())


def main():
    # Load fleet data
    data_path = Path(__file__).parent.parent / "data" / "fleet_ships.json"
    fleet_data = load_fleet_data(data_path)

    # Ship types to test
    ship_types = SHIP_TYPES

    # Weapons to test
    weapon_types = [
        "spinal_coiler_mk3",
        "heavy_siege_coiler_mk3",
        "heavy_coilgun_mk3",
        "coilgun_mk3",
        "light_coilgun_mk3",
    ]

    # Create weapons
    weapons = {}
    for wtype in weapon_types:
        weapons[wtype] = create_weapon_from_fleet_data(fleet_data, wtype)

    # Add torpedoes at the impact speeds the guidance law delivers (measured,
    # 400 km launch: tests/test_doctrine_accuracy.py): ~9 km/s launched from
    # rest, ~14 launched while closing at 5 km/s, ~26 on a head-on pass.
    weapons["torpedo_9kps"] = create_torpedo_weapon(fleet_data, 9.0)
    weapons["torpedo_14kps"] = create_torpedo_weapon(fleet_data, 14.0)
    weapons["torpedo_26kps"] = create_torpedo_weapon(fleet_data, 26.0)   # head-on pass

    # Hit locations
    locations = [HitLocation.NOSE, HitLocation.LATERAL, HitLocation.TAIL]

    # Run simulations - store results by (ship, weapon_key, location)
    results = {}

    print("Running shots-to-kill simulations...")
    print("=" * 80)

    for ship_type in ship_types:
        print(f"\n{display_name(ship_type).upper()}")
        print("-" * 40)

        for weapon_key, weapon in weapons.items():
            for location in locations:
                result = simulate_shots_to_kill(
                    weapon=weapon,
                    ship_type=ship_type,
                    location=location,
                    fleet_data=fleet_data
                )
                results[(ship_type, weapon_key, location.value)] = result

        # Print table for this ship
        print(f"\n{'Weapon':<25} {'Nose':>8} {'Lateral':>8} {'Tail':>8}")
        print("-" * 55)

        for weapon_key in list(weapons.keys()):
            nose = results[(ship_type, weapon_key, "nose")]
            lat = results[(ship_type, weapon_key, "lateral")]
            tail = results[(ship_type, weapon_key, "tail")]

            weapon_display = weapons[weapon_key].name[:24]
            print(f"{weapon_display:<25} {format_shots(nose):>8} {format_shots(lat):>8} {format_shots(tail):>8}")

    # Generate markdown tables
    print("\n\n" + "=" * 80)
    print("MARKDOWN OUTPUT FOR docs/ships.md")
    print("=" * 80)

    # Shots to Kill (combined penetration + destruction)
    print("\n### Shots to Kill (from full armor)\n")
    print("Number of hits required to destroy each ship class, starting from full armor.\n")

    for ship_type in ship_types:
        # Get armor thicknesses for header
        ship_data = fleet_data["ships"][ship_type]
        armor_data = ship_data["armor"]["sections"]
        nose_cm = armor_data["nose"]["thickness_cm"]
        lat_cm = armor_data["lateral"]["thickness_cm"]
        tail_cm = armor_data["tail"]["thickness_cm"]

        print(f"\n#### vs {display_name(ship_type)} (Armor: {nose_cm:.0f}/{lat_cm:.0f}/{tail_cm:.0f} cm)\n")
        print("| Weapon | Nose | Lateral | Tail |")
        print("|--------|------|---------|------|")

        for weapon_key in list(weapons.keys()):
            nose = results[(ship_type, weapon_key, "nose")]
            lat = results[(ship_type, weapon_key, "lateral")]
            tail = results[(ship_type, weapon_key, "tail")]

            weapon_display = weapons[weapon_key].name[:25]
            print(f"| {weapon_display} | {format_shots(nose)} | {format_shots(lat)} | {format_shots(tail)} |")

    # Summary table - all ships, spinal coiler only
    print("\n### Summary: Shots to Kill by Ship Class\n")
    print("Using Spinal Coiler Mk3 (4.29 GJ per shot):\n")
    print("| Ship | Armor (N/L/T cm) | Nose | Lateral | Tail |")
    print("|------|-----------------|------|---------|------|")

    for ship_type in ship_types:
        ship_data = fleet_data["ships"][ship_type]
        armor_data = ship_data["armor"]["sections"]
        nose_cm = armor_data["nose"]["thickness_cm"]
        lat_cm = armor_data["lateral"]["thickness_cm"]
        tail_cm = armor_data["tail"]["thickness_cm"]

        nose = results[(ship_type, "spinal_coiler_mk3", "nose")]
        lat = results[(ship_type, "spinal_coiler_mk3", "lateral")]
        tail = results[(ship_type, "spinal_coiler_mk3", "tail")]

        print(f"| {display_name(ship_type)} | {nose_cm:.0f}/{lat_cm:.0f}/{tail_cm:.0f} | {format_shots(nose)} | {format_shots(lat)} | {format_shots(tail)} |")


if __name__ == "__main__":
    main()

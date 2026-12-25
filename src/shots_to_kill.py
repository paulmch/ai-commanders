"""
How many identical hits on one facing kill a ship, by the engine's own damage
model: armor ablation (combat.Armor.apply_energy_damage), then module damage
until the bridge or the reactor is gone. No battle, no RNG.

Used by the tables of docs/ships.md (scripts/calculate_shots_to_kill.py) and by
the draft prices (src/llm/ship_value.py).
"""

from __future__ import annotations

from dataclasses import dataclass

try:
    from .combat import HitLocation, HitResult, Weapon, create_ship_armor_from_fleet_data
    from .modules import ModuleLayout
except ImportError:  # pragma: no cover - script-style import path
    from combat import HitLocation, HitResult, Weapon, create_ship_armor_from_fleet_data
    from modules import ModuleLayout

# Impact area used by the simulation engine when a torpedo's kinetic penetrator
# strikes armor (see SimulationEngine._resolve_torpedo_hit in src/simulation.py).
TORPEDO_KINETIC_IMPACT_AREA_M2 = 0.1
# flat_chipping the engine uses for that same penetrator (penetrators are focused).
TORPEDO_KINETIC_FLAT_CHIPPING = 0.3


@dataclass
class SimulationResult:
    """Result of a shots-to-kill simulation."""
    ship_type: str
    weapon_type: str
    location: str
    shots_to_penetrate: int
    shots_to_kill: int
    kill_reason: str  # "reactor", "bridge", or "hull"


def simulate_shots_to_kill(
    weapon: Weapon,
    ship_type: str,
    location: HitLocation,
    fleet_data: dict,
    max_shots: int = 500
) -> SimulationResult:
    """
    Simulate combat until ship is destroyed using energy-based damage.

    Returns the number of shots needed to:
    1. Penetrate armor (first penetrating hit)
    2. Kill the ship (reactor/bridge destroyed or hull critical)
    """
    # Create fresh armor and module layout
    ship_armor = create_ship_armor_from_fleet_data(fleet_data, ship_type)
    module_layout = ModuleLayout.from_ship_type(ship_type, fleet_data)

    # Get ship structural integrity
    ship_data = fleet_data["ships"][ship_type]
    structural_integrity = ship_data["hull"]["structural_integrity"]

    shots_fired = 0
    shots_to_penetrate = 0
    first_penetration = False
    kill_reason = ""

    # Use the same impact area the simulation engine uses for this projectile.
    if weapon.is_missile:
        impact_area_m2 = TORPEDO_KINETIC_IMPACT_AREA_M2
    else:
        impact_area_m2 = weapon.impact_area_m2()

    armor_section = ship_armor.get_section(location)
    if armor_section is None:
        # No armor - immediate penetration
        return SimulationResult(
            ship_type=ship_type,
            weapon_type=weapon.weapon_type,
            location=location.value,
            shots_to_penetrate=1,
            shots_to_kill=1,
            kill_reason="no_armor"
        )

    while shots_fired < max_shots:
        shots_fired += 1

        # Apply energy-based damage to armor
        ablation_cm, energy_to_hull_gj, chipping = armor_section.apply_energy_damage(
            energy_gj=weapon.kinetic_energy_gj,
            flat_chipping=weapon.flat_chipping,
            impact_area_m2=impact_area_m2
        )

        # Check if armor is penetrated
        penetrated = armor_section.is_penetrated()

        # Track first penetration
        if penetrated and not first_penetration:
            shots_to_penetrate = shots_fired
            first_penetration = True

        # If penetrated, apply damage to internal modules
        if penetrated:
            # Energy that actually reaches the hull is what apply_energy_damage
            # returns, exactly as the engine does it (src/simulation.py:
            # `remaining_energy_gj = energy_to_hull_gj`). The old `0.9 * KE`
            # ignored the armor's protection factor and over-damaged internals.
            remaining_damage_gj = energy_to_hull_gj

            # Create a hit result for module damage
            hit_result = HitResult(
                hit=True,
                location=location,
                penetrated=True,
                remaining_damage_gj=remaining_damage_gj
            )

            damage_results = module_layout.apply_penetrating_damage(
                hit_result,
                spread_angle_deg=15.0
            )

        # Check for kill conditions
        # 1. Critical module destroyed (reactor or bridge)
        if module_layout.has_critical_damage:
            for module in module_layout.get_critical_modules():
                if module.is_destroyed:
                    kill_reason = module.module_type.value
                    break
            break

        # 2. Hull integrity critical (below 25%)
        if module_layout.ship_integrity_percent < 25.0:
            kill_reason = "hull"
            break

    # If we never penetrated, set penetration to max
    if not first_penetration:
        shots_to_penetrate = shots_fired

    return SimulationResult(
        ship_type=ship_type,
        weapon_type=weapon.weapon_type,
        location=location.value,
        shots_to_penetrate=shots_to_penetrate,
        shots_to_kill=shots_fired if kill_reason else max_shots,
        kill_reason=kill_reason or "survived"
    )

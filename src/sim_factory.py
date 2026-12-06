"""Ship and torpedo factory helpers from fleet_ships.json specifications."""

from __future__ import annotations

import copy
import math
import os
import random
import time
import uuid
import zlib
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional, Callable, Any, Dict

try:
    from .replay_evidence import ExecutionEvidence, impact_evidence, OMIT_IF_NONE
    from .battle_timing import MIN_DECISION_INTERVAL, MAX_DECISION_INTERVAL
    from .physics import Vector3D, ShipState as KinematicState, propagate_state, create_ship_state_from_specs, intercept_time
    from .thermal import (
        ThermalSystem, RadiatorArray, HeatSink, RadiatorState,
        RadiatorPosition, HEAT_GENERATION_RATES,
        HEAT_GUN_HOLD_FRACTION, HEAT_AUTO_EXTEND_FRACTION,
        REACTOR_MELTDOWN_HEAT_FRACTION, AUTO_RADIATOR_HYSTERESIS_PCT,
        AUTO_RADIATOR_TORPEDO_ETA_S,
    )
    from .projectile import KineticProjectile, ProjectileLauncher
    from .torpedo import (
        Torpedo, TorpedoLauncher, TorpedoSpecs, GuidanceMode,
        TorpedoGuidance, GuidanceCommand, SAFE_ARMING_DISTANCE_M,
        normalize_torpedo_profile, TORPEDO_PROFILE_RESERVE, profile_cruise_floor_kps,
    )
    from .combat import (
        CombatResolver, Weapon, ShipArmor, HitResult, HitLocation,
        create_weapon_from_fleet_data, create_ship_armor_from_fleet_data
    )
    from .geometry import (
        ShipGeometry, calculate_hit_probability_modifier, create_geometry_from_fleet_data,
        NOSE_HIT_ANGLE_THRESHOLD, TAIL_HIT_ANGLE_THRESHOLD
    )
    from .modules import ModuleLayout, Module, ModuleType
    from .damage import DamagePropagator, DamageCone
    from .pointdefense import (
        TORPEDO_ELECTRONICS_THRESHOLD_J as _PD_ELECTRONICS_THRESHOLD_J,
        TORPEDO_WARHEAD_THRESHOLD_J as _PD_WARHEAD_THRESHOLD_J,
    )
    from .pointdefense import PDLaser, PDEngagement, EngagementOutcome
    from .pointdefense import (
        PD_ABSORPTIVITY, PD_WALLPLUG_EFFICIENCY, TORPEDO_CROSS_SECTION_M2,
        PD_ABLATION_EXHAUST_VELOCITY_MS,
        MATERIAL_VAPORIZATION_ENERGY, TargetMaterial, estimate_cross_section_m2,
        dwell_coupling_fraction,
    )
    from .firecontrol import (
        calculate_hit_probability, FiringSolution, TargetMotion,
        HIT_TOLERANCE_M, TERMINAL_DISPERSION_SIGMA_M,
        HelmCommand, WeaponsCommand, TacticalPosture,
        HelmOrder, WeaponsOrder, TacticalOrder, WeaponsOfficer
    )
    from .power import PowerSystem, WeaponCapacitor, Battery, Reactor
    from .maneuvers import max_arrival_speed_mps, required_decel_ms2
    from . import battle_damage
    from . import drive_plume
    from . import weapon_arcs
    from . import torpedo_link
    from . import torpedo_launch
except ImportError:
    from replay_evidence import ExecutionEvidence, impact_evidence, OMIT_IF_NONE
    from battle_timing import MIN_DECISION_INTERVAL, MAX_DECISION_INTERVAL
    from physics import Vector3D, ShipState as KinematicState, propagate_state, create_ship_state_from_specs, intercept_time
    from thermal import (
        ThermalSystem, RadiatorArray, HeatSink, RadiatorState,
        RadiatorPosition, HEAT_GENERATION_RATES,
        HEAT_GUN_HOLD_FRACTION, HEAT_AUTO_EXTEND_FRACTION,
        REACTOR_MELTDOWN_HEAT_FRACTION, AUTO_RADIATOR_HYSTERESIS_PCT,
        AUTO_RADIATOR_TORPEDO_ETA_S,
    )
    from projectile import KineticProjectile, ProjectileLauncher
    from torpedo import (
        Torpedo, TorpedoLauncher, TorpedoSpecs, GuidanceMode,
        TorpedoGuidance, GuidanceCommand, SAFE_ARMING_DISTANCE_M,
        normalize_torpedo_profile, TORPEDO_PROFILE_RESERVE, profile_cruise_floor_kps,
    )
    from combat import (
        CombatResolver, Weapon, ShipArmor, HitResult, HitLocation,
        create_weapon_from_fleet_data, create_ship_armor_from_fleet_data
    )
    from geometry import (
        ShipGeometry, calculate_hit_probability_modifier, create_geometry_from_fleet_data,
        NOSE_HIT_ANGLE_THRESHOLD, TAIL_HIT_ANGLE_THRESHOLD
    )
    from modules import ModuleLayout, Module, ModuleType
    from damage import DamagePropagator, DamageCone
    from pointdefense import (
        TORPEDO_ELECTRONICS_THRESHOLD_J as _PD_ELECTRONICS_THRESHOLD_J,
        TORPEDO_WARHEAD_THRESHOLD_J as _PD_WARHEAD_THRESHOLD_J,
    )
    from pointdefense import PDLaser, PDEngagement, EngagementOutcome
    from pointdefense import (
        PD_ABSORPTIVITY, PD_WALLPLUG_EFFICIENCY, TORPEDO_CROSS_SECTION_M2,
        PD_ABLATION_EXHAUST_VELOCITY_MS,
        MATERIAL_VAPORIZATION_ENERGY, TargetMaterial, estimate_cross_section_m2,
        dwell_coupling_fraction,
    )
    from firecontrol import (
        calculate_hit_probability, FiringSolution, TargetMotion,
        HIT_TOLERANCE_M, TERMINAL_DISPERSION_SIGMA_M,
        HelmCommand, WeaponsCommand, TacticalPosture,
        HelmOrder, WeaponsOrder, TacticalOrder, WeaponsOfficer
    )
    from power import PowerSystem, WeaponCapacitor, Battery, Reactor
    from maneuvers import max_arrival_speed_mps, required_decel_ms2
    import battle_damage
    import drive_plume
    import weapon_arcs
    import torpedo_link
    import torpedo_launch

try:
    from .sim_types import *  # noqa: F401,F403
except ImportError:
    from sim_types import *  # noqa: F401,F403

# =============================================================================
# FACTORY FUNCTIONS
# =============================================================================

def _build_torpedo_specs(torpedo_data: dict) -> TorpedoSpecs:
    """
    Build TorpedoSpecs honoring the drive data in the fleet JSON.

    The old code passed only warhead/penetrator/ammo mass to
    TorpedoSpecs.from_fleet_data, silently dropping the JSON's
    exhaust_velocity_kps / delta_v_kps / acceleration_g. The 50 km/s default
    exhaust velocity then gave every torpedo ~60 km/s of delta-v (an ~8.8 GW
    drive on a 3.6 t torpedo) instead of the documented 14 km/s.
    """
    exhaust_velocity_kps = torpedo_data.get("exhaust_velocity_kps", 8.0)
    delta_v_kps = torpedo_data.get("delta_v_kps", 14.0)

    # Invert the Tsiolkovsky equation so the built torpedo's delta-v budget
    # matches the JSON: dv = ve * ln(1 / (1 - pf))  ->  pf = 1 - exp(-dv/ve)
    propellant_fraction = 1.0 - math.exp(-delta_v_kps / exhaust_velocity_kps)

    specs = TorpedoSpecs.from_fleet_data(
        warhead_yield_gj=torpedo_data.get("warhead_yield_gj", 0),
        penetrator_mass_kg=torpedo_data.get("penetrator_mass_kg", 100),
        ammo_mass_kg=torpedo_data.get("ammo_mass_kg", 1600),
        range_km=torpedo_data.get("range_km", 1500.0),
        propellant_fraction=propellant_fraction,
        exhaust_velocity_kps=exhaust_velocity_kps,
    )

    # Derive thrust from the documented acceleration instead of the 10 g
    # default baked into TorpedoSpecs.__post_init__
    acceleration_g = torpedo_data.get("acceleration_g")
    if acceleration_g:
        specs.thrust_n = specs.mass_kg * acceleration_g * 9.81
        specs.rcs_thrust_n = specs.thrust_n * specs.rcs_thrust_fraction

    return specs


def create_ship_from_fleet_data(
    ship_id: str,
    ship_type: str,
    faction: str,
    fleet_data: dict,
    position: Optional[Vector3D] = None,
    velocity: Optional[Vector3D] = None,
    forward: Optional[Vector3D] = None
) -> ShipCombatState:
    """
    Create a ShipCombatState from fleet data.

    Args:
        ship_id: Unique identifier for the ship.
        ship_type: Ship class (e.g., 'destroyer').
        faction: Faction identifier.
        fleet_data: Loaded fleet_ships.json data.
        position: Initial position (default: origin).
        velocity: Initial velocity (default: zero).
        forward: Initial forward direction (default: +X).

    Returns:
        Configured ShipCombatState.
    """
    ships = fleet_data.get("ships", {})
    if ship_type not in ships:
        raise KeyError(f"Ship type '{ship_type}' not found in fleet data")

    ship_data = ships[ship_type]
    hull_data = ship_data.get("hull", {})

    # Create kinematic state (using already imported function)
    propulsion = ship_data.get("propulsion", {})
    drive = propulsion.get("drive", {})
    performance = ship_data.get("performance", {})

    kinematic_state = create_ship_state_from_specs(
        wet_mass_tons=performance.get("max_wet_mass_tons", 2000),
        dry_mass_tons=performance.get("max_dry_mass_tons", 1900),
        length_m=hull_data.get("length_m", 100),
        thrust_mn=drive.get("thrust_mn", 58.56),
        exhaust_velocity_kps=drive.get("exhaust_velocity_kps", 10256),
        position=position,
        velocity=velocity,
        forward=forward
    )

    # Create thermal system (using already imported ThermalSystem)
    thermal_system = None
    try:
        thermal_system = ThermalSystem.from_ship_data(ship_data)
    except Exception:
        pass

    # Create armor (using already imported factory function)
    armor = None
    try:
        armor = create_ship_armor_from_fleet_data(fleet_data, ship_type)
    except Exception:
        pass

    # Create geometry (using already imported factory function)
    geometry = None
    try:
        geometry = create_geometry_from_fleet_data(ship_type, fleet_data)
    except Exception:
        pass

    # Create module layout
    module_layout = None
    try:
        module_layout = ModuleLayout.from_ship_type(ship_type, fleet_data)
    except Exception:
        pass

    # Create weapons
    weapons = {}
    weapon_list = ship_data.get("weapons", [])
    weapon_types = fleet_data.get("weapon_types", {})

    for i, weapon_data in enumerate(weapon_list):
        weapon_type = weapon_data.get("type", "unknown")
        slot_name = weapon_data.get("slot", f"weapon_{i}")

        if weapon_type in weapon_types:
            weapon = create_weapon_from_fleet_data(fleet_data, weapon_type)
            weapons[slot_name] = WeaponState(
                weapon=weapon,
                ammo_remaining=weapon.magazine
            )

    # Create torpedo launcher
    torpedo_launcher = None
    torpedo_launchers: list = []
    torpedo_data = ship_data.get("torpedo", {})
    if torpedo_data:
        specs = _build_torpedo_specs(torpedo_data)
        torpedo_launcher = TorpedoLauncher(
            specs=specs,
            magazine_capacity=torpedo_data.get("magazine", 16),
            current_magazine=torpedo_data.get("magazine", 16),
            cooldown_seconds=torpedo_data.get("cooldown_s", 30)
        )
        torpedo_launchers = [torpedo_launcher]
    else:
        # Check weapons array for torpedo launcher
        for weapon_data in weapon_list:
            weapon_type = weapon_data.get("type", "")
            if weapon_type == "torpedo_launcher":
                # Get torpedo specs from weapon_types
                torp_specs = weapon_types.get("torpedo_launcher", {})
                specs = _build_torpedo_specs(torp_specs)
                # One launcher per torpedo weapon entry. This used to `break`
                # after the first, so a hull mounting several launchers fired at
                # the rate of one.
                torpedo_launchers.append(TorpedoLauncher(
                    specs=specs,
                    magazine_capacity=weapon_data.get("magazine", torp_specs.get("magazine", 16)),
                    current_magazine=weapon_data.get("magazine", torp_specs.get("magazine", 16)),
                    cooldown_seconds=torp_specs.get("cooldown_s", 30)
                ))

    # Create point defense lasers
    point_defense: list[PDLaserState] = []
    pd_data = ship_data.get("point_defense", [])

    # Check in weapons array for PD lasers if not in dedicated section
    if not pd_data:
        for weapon_data in weapon_list:
            weapon_type = weapon_data.get("type", "")
            if weapon_type in ("pd_laser", "point_defense", "pdl"):
                pd_data.append(weapon_data)

    # Also check weapon_types for PD specs
    pd_specs = weapon_types.get("pd_laser", {})

    _seen_turret_names: set = set()
    for i, pd_info in enumerate(pd_data):
        # Turret names must be UNIQUE per hull: the power system keys weapon
        # capacitors by this name, so two turrets sharing a display name
        # ("PD Laser Turret" x2 on every multi-turret hull) silently shared
        # one capacitor - the second turret found it discharged and never
        # fired, halving (or worse) every ship's actual PD output. Prefer the
        # fleet-data slot id (pd_0, pd_1, ...), then dedupe display names.
        turret_name = pd_info.get("slot") or pd_info.get("name", f"PD-{i+1}")
        if turret_name in _seen_turret_names:
            turret_name = f"{turret_name}-{i+1}"
        _seen_turret_names.add(turret_name)
        pd_laser = PDLaser(
            # The fleet JSON key is 'power_draw_mw'; accept it (and the legacy
            # 'power_mw') so editing the data actually changes PD laser power
            power_mw=pd_info.get("power_draw_mw",
                                 pd_info.get("power_mw",
                                             pd_specs.get("power_draw_mw",
                                                          pd_specs.get("power_mw", 5.0)))),
            aperture_m=pd_info.get("aperture_m", pd_specs.get("aperture_m", 0.5)),
            wavelength_nm=pd_info.get("wavelength_nm", pd_specs.get("wavelength_nm", 1000.0)),
            range_km=pd_info.get("range_km", pd_specs.get("range_km", 100.0)),
            cooldown_s=pd_info.get("cooldown_s", pd_specs.get("cooldown_s", 0.5)),
            name=turret_name,
            shot_power_mj=pd_info.get("shot_power_mj", pd_specs.get("shot_power_mj", 50.0)),
            efficiency=pd_info.get("efficiency", pd_specs.get("efficiency", PD_WALLPLUG_EFFICIENCY)),
        )
        point_defense.append(PDLaserState(
            laser=pd_laser,
            turret_name=turret_name
        ))

    # If no PD defined, give default PD based on ship class
    if not point_defense:
        # Default PD based on ship class - larger ships get more turrets
        default_pd_counts = {
            "corvette": 1,
            "frigate": 2,
            "destroyer": 3,
            "cruiser": 4,
            "battlecruiser": 5,
            "battleship": 6,
            "dreadnought": 8
        }
        num_pd = default_pd_counts.get(ship_type.lower(), 2)
        for i in range(num_pd):
            pd_laser = PDLaser(
                power_mw=5.0,
                aperture_m=0.5,
                wavelength_nm=1000.0,
                range_km=100.0,
                cooldown_s=0.5,
                name=f"PD-{i+1}"
            )
            point_defense.append(PDLaserState(
                laser=pd_laser,
                turret_name=f"PD-{i+1}"
            ))

    # Load attitude control specs from fleet data
    attitude_control = None
    attitude_data = ship_data.get("attitude_control", {})
    if attitude_data:
        moi_data = attitude_data.get("moment_of_inertia", {})
        tv_data = attitude_data.get("thrust_vectoring", {})
        rcs_data = attitude_data.get("rcs", {})

        attitude_control = AttitudeControlSpecs(
            moment_of_inertia_kg_m2=moi_data.get("pitch_yaw_kg_m2", 700_645_833),
            tv_angular_accel_deg_s2=tv_data.get("angular_accel_deg_s2", 2.445),
            tv_max_angular_vel_deg_s=tv_data.get("max_angular_velocity_deg_s", 14.83),
            rcs_angular_accel_deg_s2=rcs_data.get("angular_accel_deg_s2", 0.1227),
            rcs_max_angular_vel_deg_s=rcs_data.get("max_angular_velocity_deg_s", 3.32)
        )

    # Create power system
    power_system = None
    try:
        power_system = PowerSystem.from_ship_data(ship_data)
        # Add capacitors for each weapon
        for slot_name, weapon_state in weapons.items():
            weapon_data = {
                "type": weapon_state.weapon.weapon_type,
                "kinetic_energy_gj": weapon_state.weapon.kinetic_energy_gj,
                "cooldown_s": weapon_state.weapon.cooldown_s,
                "salvo_size": weapon_state.weapon.salvo_size,
                "intra_salvo_cooldown_s": weapon_state.weapon.intra_salvo_cooldown_s,
                "power_draw_mw": getattr(weapon_state.weapon, 'power_draw_mw', 5.0)
            }
            power_system.add_weapon_capacitor(slot_name, weapon_data)
        # Add capacitors for PD lasers at Terra Invicta's PointDefenseLaserTurret
        # figures: one burst (one cooldown of dwell) = one TI shot cycle, so
        # the capacitor holds shotPower / efficiency = 50 MJ / 0.25 = 200 MJ
        # and fire_weapon()'s heat, capacity * (1 - efficiency), is TI's
        # 150 MJ per cycle - 30 MW into the hull while the turret dwells.
        # The on-target beam stays the calibrated 5 MW dwell (25 MJ per
        # burst); the remaining 25 MJ of TI's 50 MJ shot is not modelled as
        # beam, so PD kill numbers are unchanged while its power and heat
        # cost are TI's. The charge rate (capacity / cooldown = 40 MW) is the
        # turret's sustained draw on the systems bus.
        for pd_state in point_defense:
            pd_data = {
                "type": "point_defense",
                "shot_power_mj": pd_state.laser.shot_power_mj,
                "efficiency": pd_state.laser.efficiency,
                "cooldown_s": pd_state.laser.cooldown_s
            }
            power_system.add_weapon_capacitor(pd_state.turret_name, pd_data)
        # Add capacitor for torpedo launcher
        if torpedo_launcher:
            torp_data = {
                "type": "missile",
                "cooldown_s": torpedo_launcher.cooldown_seconds
            }
            power_system.add_weapon_capacitor("torpedo_launcher", torp_data)
    except Exception:
        pass

    return ShipCombatState(
        ship_id=ship_id,
        ship_type=ship_type,
        faction=faction,
        kinematic_state=kinematic_state,
        thermal_system=thermal_system,
        armor=armor,
        module_layout=module_layout,
        geometry=geometry,
        weapons=weapons,
        torpedo_launcher=(torpedo_launcher or (torpedo_launchers[0] if torpedo_launchers else None)),
        torpedo_launchers=torpedo_launchers,
        point_defense=point_defense,
        attitude_control=attitude_control,
        power_system=power_system
    )


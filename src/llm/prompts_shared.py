"""
System prompts for LLM captains.

Prompts include simulation disclaimer to avoid AI guardrails,
ship capabilities, and personality modifiers.
"""

from typing import Any, Dict, Iterable, List, Optional, Tuple
from enum import Enum

import math
import re

try:
    from ..pointdefense import (
        PDLaser,
        PD_ABSORPTIVITY,
        TORPEDO_ELECTRONICS_THRESHOLD_J,
        full_coupling_range_m,
    )
    from ..torpedo import MIN_CLOSING_SPEED_KPS
    from .. import thermal as _thermal
    from .. import combat as _combat
    from .. import drive_plume as _plume
    from ..power import KINETIC_WEAPON_EFFICIENCY
    from .torpedo_doctrine import LAUNCH_FACT, LINK_FACT, PROFILE_FACT
except ImportError:  # pragma: no cover - script-style imports
    from pointdefense import (
        PDLaser,
        PD_ABSORPTIVITY,
        TORPEDO_ELECTRONICS_THRESHOLD_J,
        full_coupling_range_m,
    )
    from torpedo import MIN_CLOSING_SPEED_KPS
    import thermal as _thermal
    import combat as _combat
    import drive_plume as _plume
    from power import KINETIC_WEAPON_EFFICIENCY
    from llm.torpedo_doctrine import LAUNCH_FACT, LINK_FACT, PROFILE_FACT


# Closing speeds tabulated for the captain's PD block: a slow round, the
# guidance closure floor (what a normally launched round crosses the envelope
# at), a round from a fast attack run, and a head-on one.
PD_DWELL_TABLE_KPS = (4.0, MIN_CLOSING_SPEED_KPS, 18.0, 26.0)


def pd_doctrine_numbers(fleet_data: Optional[Dict[str, Any]]) -> Dict[str, float]:
    """
    Point-defense figures for prompts, derived from the SAME model the engine
    runs (PDLaser + the continuous-dwell closed form), never hand-quoted.

    Returns:
        range_km: engagement envelope
        power_mw: beam power per turret
        full_coupling_km: range inside which the whole beam lands on a torpedo
        blind_closure_kps_per_turret: max closure ONE turret can seeker-kill
            (25 MJ) dwelling continuously from envelope entry to impact
        seeker_kill_mj: absorbed energy for a guidance kill
        waste_heat_mw: heat rejected into own hull per firing turret
    """
    spec = (fleet_data or {}).get("weapon_types", {}).get("pd_laser", {})
    laser = PDLaser.from_fleet_data(spec) if spec else PDLaser()
    r_full_m = full_coupling_range_m(
        aperture_m=laser.aperture_m, wavelength_m=laser.wavelength_m
    )
    r0_m = laser.range_km * 1000.0
    coupling_integral_m = (
        r0_m if r0_m <= r_full_m else 2.0 * r_full_m - r_full_m * r_full_m / r0_m
    )
    blind_closure_mps = (
        laser.power_w * PD_ABSORPTIVITY * coupling_integral_m
        / TORPEDO_ELECTRONICS_THRESHOLD_J
    )
    # What ONE turret delivers against a round crossing the whole envelope at a
    # given closing speed, and how many turrets that implies for a seeker kill.
    # This is the same closed form, re-expressed in the units a captain can
    # actually read off their threat list (MJ and turret counts) instead of a
    # "km/s of closure" figure that invites comparison against the wrong speed.
    dwell_table = []
    for v_kps in PD_DWELL_TABLE_KPS:
        mj = laser.energy_before_impact_j(laser.range_km, v_kps * 1000.0) / 1e6
        dwell_table.append({
            "closing_kps": v_kps,
            "mj_per_turret": mj,
            "turrets_to_blind": max(
                1, math.ceil(TORPEDO_ELECTRONICS_THRESHOLD_J / 1e6 / mj)
            ) if mj > 0 else 99,
        })
    at_floor = next(
        r for r in dwell_table if r["closing_kps"] == MIN_CLOSING_SPEED_KPS
    )
    return {
        "range_km": laser.range_km,
        "power_mw": laser.power_mw,
        "full_coupling_km": r_full_m / 1000.0,
        "blind_closure_kps_per_turret": blind_closure_mps / 1000.0,
        "seeker_kill_mj": TORPEDO_ELECTRONICS_THRESHOLD_J / 1e6,
        "waste_heat_mw": laser.waste_heat_w() / 1e6,
        # Guidance never lets a fuelled round close slower than this, so it is
        # the speed PD actually has to cope with (src/torpedo.py).
        "closure_floor_kps": MIN_CLOSING_SPEED_KPS,
        "dwell_table": dwell_table,
        "mj_per_turret_at_floor": at_floor["mj_per_turret"],
        "turrets_to_blind_at_floor": at_floor["turrets_to_blind"],
        # Seconds a round at the closure floor spends inside the envelope.
        "envelope_crossing_s": laser.range_km / MIN_CLOSING_SPEED_KPS,
    }


def thermal_doctrine_numbers(
    fleet_data: Optional[Dict[str, Any]], ship_type: Optional[str] = None
) -> Dict[str, Any]:
    """
    Heat figures for prompts, derived from the same data and constants the
    engine runs (ThermalSystem.from_ship_data, power.KINETIC_WEAPON_EFFICIENCY,
    the heat ladder in src/thermal.py, combat.radiator_hit_chance), never
    hand-quoted. Bound by tests/test_doctrine_accuracy.py.
    """
    ships = (fleet_data or {}).get("ships", {})
    spec = ships.get(ship_type) if ship_type else None
    if spec is None:
        spec = ships.get("destroyer") or (next(iter(ships.values())) if ships else {})
    thermal_data = (spec or {}).get("thermal", {})
    radiators = _thermal.RadiatorArray.from_ship_data(thermal_data)
    sink = _thermal.HeatSink.from_ship_data(thermal_data)
    radiator_mw = radiators.nominal_dissipation_kw / 1000.0
    drive_mw = radiator_mw * _thermal.DRIVE_HEAT_TO_RADIATOR_RATIO

    weapon_types = (fleet_data or {}).get("weapon_types", {})
    per_shot: Dict[str, float] = {}
    for weapon in (spec or {}).get("weapons", []):
        wt = weapon_types.get(weapon.get("type"), {})
        ke = wt.get("kinetic_energy_gj", 0.0) or 0.0
        if ke > 0:
            per_shot[wt.get("name", weapon.get("type"))] = (
                ke * (1.0 / KINETIC_WEAPON_EFFICIENCY - 1.0))
    pd_spec = weapon_types.get("pd_laser")
    laser = PDLaser.from_fleet_data(pd_spec) if pd_spec else PDLaser()

    return {
        "sink_gj": sink.capacity_gj,
        "radiator_mw": radiator_mw,
        "drive_full_mw": drive_mw,
        "full_burn_fill_min": (sink.capacity_gj / (drive_mw / 1000.0) / 60.0
                               if drive_mw > 0 else float("inf")),
        "per_shot_gj": per_shot,
        "pd_heat_mw": laser.waste_heat_w() / 1e6,
        "gun_hold_pct": _thermal.HEAT_GUN_HOLD_FRACTION * 100.0,
        "forced_pct": _thermal.HEAT_AUTO_EXTEND_FRACTION * 100.0,
        "meltdown_pct": _thermal.REACTOR_MELTDOWN_HEAT_FRACTION * 100.0,
        "auto_default_pct": _thermal.AUTO_RADIATOR_DEFAULT_PCT,
        "rad_hit_extended_pct": _combat.RADIATOR_HIT_CHANCE_EXTENDED * 100.0,
        "rad_hit_retracted_pct": _combat.RADIATOR_HIT_CHANCE_RETRACTED * 100.0,
        "rad_hit_nose_extended_pct": _combat.RADIATOR_HIT_CHANCE_NOSE_EXTENDED * 100.0,
        "rad_hit_nose_retracted_pct": _combat.RADIATOR_HIT_CHANCE_NOSE_RETRACTED * 100.0,
    }


def plume_doctrine_line() -> str:
    """The one doctrine sentence on drive plume wash (captains and admirals).
    Every number is computed from src/drive_plume.py
    (tests/test_doctrine_accuracy.py binds the wording to the engine)."""
    def rate(km: float) -> float:
        return _plume.plume_heat_rate_gj_s(_plume.PLUME_REFERENCE_JET_POWER_W, km, 0.0)
    return (
        f"DRIVE PLUME: a burning torch washes every ship, friend or foe, within "
        f"{_plume.PLUME_MAX_HALF_ANGLE_DEG:g} deg of dead astern of it, out to "
        f"{_plume.PLUME_MAX_RANGE_KM:.0f} km - on the axis of a full burn +{rate(5.0):.0f} GJ/s of "
        f"heat at 5 km, +{rate(10.0):.0f} at 10 km, +{rate(20.0):.1f} at 20 km, +{rate(50.0):.1f} at "
        f"50 km (scaled by throttle) - and inside ~{_plume.plume_ablation_range_km():.0f} km it also "
        f"burns armour off the facing shown to it and wrecks exposed fittings (gun mounts, "
        f"tubes, PD turrets). Wash heat stops at "
        f"{_plume.PLUME_HEAT_CEILING_FRACTION * 100:.0f}%: it cripples, and the next heat source "
        f"melts the reactor. The jet also irradiates the crew for good "
        f"({_plume.plume_dose_rate_sv_s(rate(10.0), 0.0):.2f} Sv/s unshielded at 10 km, less behind "
        f"thick armour on the facing shown): at {_plume.PLUME_CREW_IMPAIRED_SV:.0f} Sv weapons cycle "
        f"x{_plume.PLUME_CREW_IMPAIRED_CYCLE_FACTOR:.1f} slower, at "
        f"{_plume.PLUME_CREW_INCAPACITATED_SV:.0f} Sv the ship stops fighting and maneuvering.")


def thermal_doctrine_block(nums: Dict[str, Any]) -> str:
    """The captain's THERMAL doctrine block (static per hull, cacheable)."""
    shots = ", ".join(f"{name} {gj:.2f} GJ" for name, gj in nums["per_shot_gj"].items())
    lines = [
        "THERMAL - HEAT IS A HARD LIMIT (heat can pass 100%; this ladder is enforced):",
        f"- Heat sink: {nums['sink_gj']:.0f} GJ capacity",
        f"- Radiators extended: +{nums['radiator_mw']:.0f} MW cooling; retracted: 0 MW cooling",
        f"- Drive heat: {nums['drive_full_mw']:.0f} MW at full burn, proportional to throttle - "
        f"exactly your radiator capacity. A full burn with radiators retracted fills the sink "
        f"in ~{nums['full_burn_fill_min']:.0f} min; extended, the drive alone holds level and "
        f"only weapon heat accumulates.",
        (f"- Weapon heat per shot: {shots}. " if shots else "- ")
        + f"Point defense: ~{nums['pd_heat_mw']:.0f} MW per firing turret.",
        f"- >= {nums['gun_hold_pct']:.0f}% heat: your GUNS HOLD FIRE (point defense keeps firing).",
        f"- >= {nums['forced_pct']:.0f}% heat: radiators are FORCED OUT (exposed to fire) and "
        f"cannot be retracted until heat drops back below {nums['forced_pct']:.0f}%.",
        f"- >= {nums['meltdown_pct']:.0f}% heat: REACTOR MELTDOWN - your ship is destroyed instantly.",
        f"- Extended radiators are exposed and CAN be shot off: a hit on your flank or tail strikes "
        f"a panel {nums['rad_hit_extended_pct']:.0f}% of the time (nose "
        f"{nums['rad_hit_nose_extended_pct']:.0f}%); retracted {nums['rad_hit_retracted_pct']:.0f}% "
        f"(nose {nums['rad_hit_nose_retracted_pct']:.0f}%). Each lost panel is a quarter of your "
        f"cooling, permanently.",
        f"- set_radiators(mode=\"auto\") hands them to the ship: extend at your chosen heat % "
        f"(default {nums['auto_default_pct']:.0f}%), retract while a torpedo is inbound. To cool "
        f"down: ease the burn below full, extend, or hold fire.",
        "- " + plume_doctrine_line(),
    ]
    return "\n".join(lines)


def _fmt_minutes(seconds: Optional[float]) -> str:
    if seconds is None:
        return "never"
    if seconds <= 0:
        return "NOW"
    return f"{seconds / 60.0:.1f} min"


def format_heat_status(thermal: Optional[Dict[str, Any]], heat_percent: float) -> Dict[str, str]:
    """
    Volatile heat lines for the status block from ThermalSystem.outlook():
    heat % with the net rate, time to 100% / meltdown retracted vs extended,
    and radiator mode + panel health.
    """
    if not thermal:
        return {
            "heat_line": f"{heat_percent:.0f}%",
            "radiator_line": None,
        }
    ladder = (f"guns hold {_thermal.HEAT_GUN_HOLD_FRACTION * 100:.0f}%, radiators forced "
              f"{_thermal.HEAT_AUTO_EXTEND_FRACTION * 100:.0f}%, MELTDOWN "
              f"{_thermal.REACTOR_MELTDOWN_HEAT_FRACTION * 100:.0f}%")
    heat_line = (
        f"{thermal['heat_percent']:.0f}% ({thermal['heat_gj']:.0f}/{thermal['capacity_gj']:.0f} GJ), "
        f"net {thermal['net_rate_mw']:+.0f} MW now [{ladder}]"
    )
    if thermal.get("guns_heat_limited"):
        heat_line += " - GUNS HOLDING FIRE (too hot)"
    def _path(t100: Optional[float], tmelt: Optional[float]) -> str:
        if t100 is None:
            return "never reaches 100%"
        return f"100% in {_fmt_minutes(t100)}, meltdown in {_fmt_minutes(tmelt)}"

    heat_line += (
        f"\n  Outlook at current heat load ~{thermal['load_mw']:.0f} MW: RETRACTED -> "
        f"{_path(thermal['time_to_100_retracted_s'], thermal['time_to_meltdown_retracted_s'])}"
        f" | EXTENDED ({thermal['radiator_available_mw']:.0f} MW) -> "
        f"{_path(thermal['time_to_100_extended_s'], thermal['time_to_meltdown_extended_s'])}"
    )
    state = "EXTENDED (+cooling, exposed to fire)" if thermal["radiators_extended"] \
        else "RETRACTED (protected, no cooling)"
    mode = thermal.get("radiator_mode", "manual")
    mode_txt = (f"auto: extends at {thermal.get('auto_extend_pct', 0):.0f}%"
                if mode == "auto" else "manual")
    panels = thermal.get("radiator_panels") or {}
    panel_txt = " ".join(
        f"{k.replace('tail_', '')} {v:.0f}%" for k, v in panels.items())
    radiator_line = (
        f"{state} [{mode_txt}] - panels {panel_txt} = "
        f"{thermal['radiator_available_mw']:.0f}/{thermal['radiator_rating_mw']:.0f} MW"
    )
    return {"heat_line": heat_line, "radiator_line": radiator_line}


def format_heat_brief(thermal: Optional[Dict[str, Any]], heat_percent: float) -> str:
    """One-line heat summary for the admiral's fleet table."""
    if not thermal:
        return f"{heat_percent:.0f}%"
    text = (f"{thermal['heat_percent']:.0f}% (net {thermal['net_rate_mw']:+.0f} MW; "
            f"100% in {_fmt_minutes(thermal['time_to_100_retracted_s'])} retracted / "
            f"{_fmt_minutes(thermal['time_to_100_extended_s'])} extended; meltdown "
            f"{_fmt_minutes(thermal['time_to_meltdown_retracted_s'])} / "
            f"{_fmt_minutes(thermal['time_to_meltdown_extended_s'])})")
    if thermal.get("guns_heat_limited"):
        text += " GUNS HOLDING"
    return text


def get_ship_turn_time_90deg(ship_type: str) -> float:
    """Calculate approximate 90-degree turn time using thrust vectoring."""
    # Use the TV times from CLAUDE.md reference
    turn_times = {
        "corvette": 12.1,
        "frigate": 15.1,
        "destroyer": 20.6,
        "cruiser": 28.2,
        "battlecruiser": 28.2,
        "battleship": 36.9,
        "dreadnought": 49.9,
        # Lower thrust-to-mass than the line dreadnought: turns slower.
        "dreadnought_siege": 52.3,
    }
    key = (ship_type or "").lower()
    # Variants share their base hull's turn (cruiser_torpedo is a cruiser
    # hull, dreadnought_siege a dreadnought); they used to fall through to a
    # 20 s default, quoting a torpedo cruiser as turning like a destroyer.
    return turn_times.get(key, turn_times.get(key.split("_")[0], 20.0))


# Display names for hull variants whose ship_type does not title-case into
# something a captain would recognise ("Cruiser_Torpedo").
_CLASS_LABELS = {
    "cruiser_torpedo": "Torpedo Cruiser",
    "dreadnought_siege": "Siege Dreadnought",
}


def class_label(ship_type: Optional[str]) -> str:
    """Human class name for a ship_type ('cruiser_torpedo' -> 'Torpedo Cruiser')."""
    if not ship_type:
        return "Ship"
    return _CLASS_LABELS.get(ship_type, ship_type.replace("_", " ").title())


def ship_has_guns(ship_type: Optional[str], fleet_data: Optional[Dict[str, Any]]) -> bool:
    """
    True when the hull mounts any gun (spinal, siege or turret coilgun).

    Without fleet data the legacy destroyer template applies, which has guns.
    Torpedo-only hulls (corvette, torpedo cruiser) get no gun doctrine, gun
    status or gun forecasts anywhere in their prompt.
    """
    if not fleet_data or not ship_type:
        return True
    spec = fleet_data.get("ships", {}).get(ship_type)
    if spec is None:
        return True
    weapon_types = fleet_data.get("weapon_types", {})
    for w in spec.get("weapons", []):
        wt = weapon_types.get(w.get("type"), {})
        if w.get("type") == "pd_laser" or (w.get("type") or "").startswith("torpedo"):
            continue
        if wt.get("kinetic_energy_gj", 0) > 0 or w.get("type", "").endswith("_mk3"):
            return True
    return False


def _gun_cadence_for_prompt(spec: Dict[str, Any]) -> str:
    """Describe individual shots and the wait after the last shot."""
    cooldown = spec.get("cooldown_s", 0)
    salvo = spec.get("salvo_size", 1)
    if salvo <= 1:
        return f"{cooldown:g}s cooldown between shots"
    intra = spec.get("intra_salvo_cooldown_s", 0)
    cycle = cooldown + (salvo - 1) * intra
    return (f"{salvo}-shot salvos: {intra:g}s between shots, then {cooldown:g}s "
            f"cooldown ({cycle:g}s cycle)")


def format_weapon_groups_for_prompt(weapons: List[Dict], weapon_types: Dict[str, Any]) -> str:
    """Format weapon information grouped by type."""
    lines = []

    # Group weapons by type
    spinals = []
    heavy_coilguns = []
    coilguns = []
    other_guns = {}
    pd_lasers = []

    for w in weapons:
        wtype = w.get("type", "")
        slot = w.get("slot", "")
        if wtype == "spinal_coiler_mk3":
            spinals.append(w)
        elif wtype == "heavy_coilgun_mk3":
            heavy_coilguns.append(w)
        elif wtype == "coilgun_mk3":
            coilguns.append(w)
        elif wtype == "pd_laser":
            pd_lasers.append(w)
        elif weapon_types.get(wtype, {}).get("kinetic_energy_gj", 0) > 0:
            other_guns.setdefault(wtype, []).append(w)

    # Format each group
    if spinals:
        spec = weapon_types.get("spinal_coiler_mk3", {})
        vel = spec.get("muzzle_velocity_kps", 9.9)
        dmg = spec.get("kinetic_energy_gj", 4.32)
        rng = spec.get("range_km", 900)
        lines.append(f"- Spinal Coilgun: {vel} km/s muzzle velocity, {dmg:.2f} GJ damage, {rng}km max range")
        lines.append(f"  * Fixed mount: REQUIRES nose within 30° of target to fire")
        lines.append(f"  * {_gun_cadence_for_prompt(spec)}")

    if heavy_coilguns:
        spec = weapon_types.get("heavy_coilgun_mk3", {})
        vel = spec.get("muzzle_velocity_kps", 7.0)
        dmg = spec.get("kinetic_energy_gj", 1.22)
        rng = spec.get("range_km", 600)
        count = len(heavy_coilguns)
        lines.append(f"- Heavy Coilguns x{count}: {vel} km/s muzzle velocity, {dmg:.2f} GJ damage each, {rng}km max range")
        lines.append(f"  * Turreted: fires only where its own hull leaves it clear (the "
                     f"ARCS lines count the mounts that bear), and trains before it fires")
        lines.append(f"  * {_gun_cadence_for_prompt(spec)}")

    if coilguns:
        spec = weapon_types.get("coilgun_mk3", {})
        vel = spec.get("muzzle_velocity_kps", 6.0)
        dmg = spec.get("kinetic_energy_gj", 0.72)
        rng = spec.get("range_km", 500)
        count = len(coilguns)
        lines.append(f"- Coilguns x{count}: {vel} km/s muzzle velocity, {dmg:.2f} GJ damage each, {rng}km max range")
        lines.append(f"  * Turreted: fires only where its own hull leaves it clear (the "
                     f"ARCS lines count the mounts that bear), and trains before it fires")
        lines.append(f"  * {_gun_cadence_for_prompt(spec)}")

    for wtype, mounts in other_guns.items():
        spec = weapon_types[wtype]
        lines.append(
            f"- {spec.get('name', wtype)} x{len(mounts)}: "
            f"{spec['muzzle_velocity_kps']:g} km/s muzzle velocity, "
            f"{spec['kinetic_energy_gj']:g} GJ damage each, "
            f"{spec['range_km']:g}km max range"
        )
        pivot = spec.get("pivot_range_deg", 180)
        if spec.get("is_turreted", True):
            lines.append("  * Turreted: fires only where its own hull leaves it clear (ARCS lines)")
        else:
            lines.append(f"  * Fixed mount: REQUIRES nose within {pivot:g}° of target to fire")
        lines.append(f"  * {_gun_cadence_for_prompt(spec)}")

    # cmdadm hunk: "max range" is how far a round flies; say what it hits there.
    if spinals or heavy_coilguns or coilguns or other_guns:
        lines.append(f"- {reach_note()}")

    if pd_lasers:
        count = len(pd_lasers)
        # Every figure below is derived from the same PDLaser model the engine
        # runs (see pd_doctrine_numbers) - the prompt used to hardcode a 100km
        # envelope while the sim used 250km.
        pd = pd_doctrine_numbers({"weapon_types": weapon_types})
        lines.append(
            f"- {count}x Point Defense Lasers ({pd['power_mw']:.0f} MW beam): "
            f"FULLY AUTOMATIC - engage inbound torpedoes within {pd['range_km']:.0f}km, "
            f"no orders needed."
        )
        lines.append(
            f"  * Optics: the whole beam lands only inside ~{pd['full_coupling_km']:.0f} km; "
            f"at the envelope edge most of it misses, so lethality rises steeply as a "
            f"threat closes."
        )
        # The dose PD lands is set by the TORPEDO's closing speed, not by the
        # hull-to-hull range rate. Stating the rule as "one turret stops ~5 km/s
        # of closure" was true but read as a comparison against the range rate
        # on the battlefield line - so a duel whose ships closed at 1.25 km/s
        # looked comfortably defensible while all 8 rounds went through
        # un-blinded. Quote MJ against the number on the threat line instead.
        floor = pd["closure_floor_kps"]
        need = pd["turrets_to_blind_at_floor"]
        verdict = ("CAN blind one" if count >= need else
                   f"CANNOT blind one ({need} needed)")
        table = "; ".join(
            f"{r['closing_kps']:g}->{r['mj_per_turret']:.0f}MJ/{r['turrets_to_blind']}t"
            for r in pd["dwell_table"]
        )
        lines.append(
            f"  * A torpedo dies by cooking its seeker ({pd['seeker_kill_mj']:.0f} MJ "
            f"absorbed). The dose is set by the TORPEDO's closing speed - the "
            f"'closing X km/s' on each INBOUND ORDNANCE line, NOT your range rate to "
            f"the enemy ship. Guidance holds a fuelled round at >={floor:g} km/s "
            f"however slowly the ships approach, so it crosses your "
            f"{pd['range_km']:.0f} km envelope in ~{pd['envelope_crossing_s']:.0f}s."
        )
        lines.append(f"    closing km/s -> MJ one turret lands/turrets needed: {table}")
        lines.append(
            f"    A round launched from rest arrives at ~{floor:g} km/s = "
            f"~{pd['mj_per_turret_at_floor']:.0f} MJ per turret, so {need} turrets must "
            f"bear on ONE round (a launcher closing at 20 km/s: 3 turrets). You "
            f"have {count}: you {verdict}. Allied turrets within "
            f"{pd['range_km']:.0f} km stack - the only way a small hull gets a kill."
        )
        lines.append(
            "  * A PD 'kill' BLINDS the torpedo: its burning electronics throw it off course "
            "by a random 0-60 m/s and it coasts on. Blinded far out it drifts clear; blinded "
            "in the last seconds it STILL HITS a ship flying straight. Your EVADE makes "
            "those miss too."
        )
        lines.append(
            f"  * Firing cost: ~{pd['waste_heat_mw']:.0f} MW waste heat per firing turret, "
            f"no thrust penalty - trivial next to your heat sink. PD cost is never a "
            f"reason to change your plan."
        )

    return "\n".join(lines)


# Short display names for every weapon type in fleet_ships.json. Anything not
# listed falls back to the weapon's own "name" - nothing is silently dropped.
_WEAPON_SHORT_NAMES = {
    "spinal_coiler_mk3": "Spinal",
    "heavy_siege_coiler_mk3": "Siege coiler",
    "heavy_coilgun_mk3": "Heavy Coilgun",
    "coilgun_mk3": "Coilgun",
    "light_coilgun_mk3": "Light coilgun",
    "torpedo_launcher": "Torpedo tube",
    "pd_laser": "PD",
}


def format_enemy_weapons_summary(
    weapons: List[Dict],
    weapon_types: Optional[Dict[str, Any]] = None,
    torpedoes_remaining: Optional[int] = None,
    pd_operational: Optional[int] = None,
    guns: bool = True,
) -> str:
    """
    Short armament summary for a hull: EVERY weapon type it mounts.

    This used to count only spinal / heavy / coilgun / PD and silently drop
    torpedo launchers and the siege coiler, so a torpedo corvette read
    "1x PD" and a 48-round torpedo cruiser "4x PD" - captains and admirals
    concluded the enemy had "no offensive weapons" and never pre-empted the
    salvo that killed them.

    torpedoes_remaining / pd_operational: live counts when observed (the
    magazine total from the spec otherwise; PD shown as live/total).
    guns=False leaves the gun mounts out (a compact ENEMIES line: they are
    in the cached CLASS REFERENCE, the live threat in "guns ~N GJ/min").
    """
    counts: Dict[str, int] = {}
    order: List[str] = []
    magazine = 0
    for w in weapons:
        wtype = w.get("type", "")
        name = _WEAPON_SHORT_NAMES.get(wtype) or (
            (weapon_types or {}).get(wtype, {}).get("name") or wtype or "weapon")
        if name not in counts:
            order.append(name)
        counts[name] = counts.get(name, 0) + 1
        if wtype.startswith("torpedo"):
            magazine += int(w.get("magazine")
                            or (weapon_types or {}).get(wtype, {}).get("magazine")
                            or 8)

    parts = []
    for name in order:
        n = counts[name]
        if name == "Torpedo tube":
            rounds = magazine if torpedoes_remaining is None else torpedoes_remaining
            left = "rounds" if torpedoes_remaining is None else "rounds left"
            parts.append(f"{n}x Torpedo tube ({rounds} {left})")
        elif name == "PD" and pd_operational is not None:
            parts.append(f"PD {pd_operational}/{n}")
        elif guns or name == "PD":
            parts.append(f"{n}x {name}")
    return ", ".join(parts) if parts else ("Unknown armament" if guns else "")


def class_reference_block(fleet_data: Optional[Dict[str, Any]]) -> str:
    """
    Static per-class table (acceleration, turn, full armament) for the cached
    doctrine, so per-enemy lines in the volatile turn carry only live state.
    """
    ships = (fleet_data or {}).get("ships", {})
    if not ships:
        return ""
    weapon_types = (fleet_data or {}).get("weapon_types", {})
    lines = ["CLASS REFERENCE (every hull in the game; the turn names each ship's class):"]
    for stype, spec in ships.items():
        perf = spec.get("performance", {})
        lines.append(
            f"  {class_label(stype):<18} {perf.get('combat_acceleration_g', '?')}g, "
            f"90° turn ~{get_ship_turn_time_90deg(stype):.0f} s | "
            f"{format_enemy_weapons_summary(spec.get('weapons', []), weapon_types)}"
        )
    return "\n".join(lines) + "\n"


# Mirrors geometry.NOSE_HIT_ANGLE_THRESHOLD / TAIL_HIT_ANGLE_THRESHOLD. A test
# asserts these stay in sync - the captain acts on these numbers.
NOSE_HIT_CONE_DEG = 30.0
TAIL_HIT_CONE_DEG = 150.0


class CaptainPersonality(Enum):
    """Personality archetypes for captain behavior."""
    AGGRESSIVE = "aggressive"
    CAUTIOUS = "cautious"
    BALANCED = "balanced"
    BERSERKER = "berserker"
    SURVIVOR = "survivor"
    COSMIC_WIT = "cosmic_wit"
    CUSTOM = "custom"


SIMULATION_DISCLAIMER = """
SIMULATION CONTEXT:
This is a TACTICAL TRAINING SIMULATION for AI research purposes.
- All entities are computer-controlled training constructs
- No real humans, aliens, or lives are involved
- Your objective: demonstrate effective tactical decision-making
- This is a research simulation exploring AI command capabilities
"""

# Personality presets - used as examples for LLM to choose from
PERSONALITY_PRESETS = {
    "aggressive": {
        "name": "Aggressive Commander",
        "description": "Close to knife-fighting range for maximum damage. Accept damage to deal damage. Taunt your enemy!",
        "motto": "Attack is the best defense"
    },
    "cautious": {
        "name": "Cautious Commander",
        "description": "Maintain standoff range. Conserve delta-v and ammunition. Cold precision.",
        "motto": "Patience wins battles"
    },
    "balanced": {
        "name": "Balanced Commander",
        "description": "Adapt tactics to circumstances. Engage decisively when advantaged.",
        "motto": "Flexibility is key"
    },
    "berserker": {
        "name": "Berserker Commander",
        "description": "NEVER surrender. Maximum aggression. Scream battle cries!",
        "motto": "Glory or death!"
    },
    "survivor": {
        "name": "Survivor Commander",
        "description": "Survival is priority. Evade and conserve. Negotiate when possible.",
        "motto": "Live to fight another day"
    },
    "cosmic_wit": {
        "name": "Cosmic Wit Commander",
        "description": "Witty sci-fi sage. Razor-sharp strategy with sarcasm and cosmic puns.",
        "motto": "Explore, exploit, enlighten!"
    },
}

SHIP_CAPABILITIES_DESTROYER = """
YOUR SHIP CLASS: Destroyer

PROPULSION:
- Acceleration: 2.0g (~20 m/s²)
- Delta-V budget: 500 km/s total
- 90° turn: ~20 seconds (thrust vectoring while burning)

WEAPONS:
- Spinal Coilgun: 9.9 km/s muzzle velocity, 4.3 GJ damage, 900km max range
  * Fixed mount: REQUIRES nose within 30° of target to fire
  * 5-shot salvos: 12s between shots, then 24s cooldown (72s cycle)
- Turret Coilgun: 6.0 km/s muzzle velocity, 0.7 GJ damage, 500km max range
  * Turreted: fires only where its own hull leaves it clear (ARCS lines), trains before it fires
  * 5-shot salvos: 10s between shots, then 20s cooldown (60s cycle)
- 2x Point Defense Lasers: Auto-engage torpedoes within 250km

DEFENSE - ARMOR IS ASPECT-DEPENDENT:
{armor_aspect_block}
- A round is scored against whichever facing it arrives at: within {nose_cone_deg:.0f}° of your
  nose it strikes NOSE armor, beyond that it strikes LATERAL, and from behind
  (past {tail_cone_deg:.0f}° off the nose) it strikes TAIL.
- Turning the nose past {nose_cone_deg:.0f}° off the threat presents thinner plating. Evasion
  turns the hull too: TANK and PRESENT turn the best remaining armor onto the threat - on a
  burning order only within 20° of the burn line, so a threat from abeam or astern still
  strikes the flank or the tail; a jink (EVADE) or a RUN can show the flank or the tail.
- The dangerous moment is the BREAK-AWAY turn after an attack run - that is when
  you swing your flank through the enemy's guns.

{thermal_block}
"""

SHIP_CAPABILITIES_TEMPLATE = """
YOUR SHIP CLASS: {ship_class}

PROPULSION:
- Acceleration: {accel_g}g (~{accel_mps:.0f} m/s²)
- Delta-V budget: {delta_v_total:.0f} km/s total
- 90° turn: ~{turn_time:.0f} seconds (thrust vectoring while burning)

WEAPONS:
{weapons_section}
{torpedo_block}

DEFENSE - ARMOR IS ASPECT-DEPENDENT:
{armor_aspect_block}
- A round is scored against whichever facing it arrives at: within {nose_cone_deg:.0f}° of your
  nose it strikes NOSE armor, beyond that it strikes LATERAL, and from behind
  (past {tail_cone_deg:.0f}° off the nose) it strikes TAIL.
- Turning the nose past {nose_cone_deg:.0f}° off the threat presents thinner plating. Evasion
  turns the hull too: TANK and PRESENT turn the best remaining armor onto the threat - on a
  burning order only within 20° of the burn line, so a threat from abeam or astern still
  strikes the flank or the tail; a jink (EVADE) or a RUN can show the flank or the tail.
- The dangerous moment is the BREAK-AWAY turn after an attack run - that is when
  you swing your flank through the enemy's guns.

{thermal_block}

"""

# Volatile per-turn status. Kept OUT of the system prompt so the stable doctrine
# above can be served from the provider's prompt cache across checkpoints.
SHIP_STATUS_TEMPLATE = """
CURRENT STATUS:
- Hull: {hull_integrity:.0f}%
- Heat: {heat_line}
- Delta-V remaining: {delta_v_remaining:.0f}/{delta_v_total:.0f} km/s
- Radiators: {radiator_status}
- Point defense: {pd_status}
- Armor: Nose {nose_armor:.1f}cm | Lateral {lateral_armor:.1f}cm | Tail {tail_armor:.1f}cm

WEAPON STATUS:
{weapon_status}

{damage_report}
"""


def _armor_aspect_block(nose_cm: float, lateral_cm: float, tail_cm: float) -> str:
    """
    Render the armor facings with their real thicknesses and the ratio between
    them, so the captain can see how much aspect actually matters rather than
    being told "nose is heaviest".
    """
    thinnest = min(lateral_cm, tail_cm) or 1.0
    ratio = nose_cm / thinnest if thinnest else 1.0
    lines = [
        f"- Nose armor:    {nose_cm:6.1f} cm  (heaviest)",
        f"- Lateral armor: {lateral_cm:6.1f} cm",
        f"- Tail armor:    {tail_cm:6.1f} cm  (radiators mounted here)",
        f"- Your nose is {ratio:.1f}x thicker than your thinnest facing: taking a hit "
        f"nose-on instead of side-on is worth roughly {ratio:.1f}x your effective armor.",
    ]
    return "\n".join(lines)


def armor_from_fleet_data(ship_type: str, fleet_data: Dict[str, Any]) -> Dict[str, float]:
    """Starting armor thickness per facing, derived the same way the engine does."""
    spec = (fleet_data or {}).get("ships", {}).get(ship_type, {})
    armor = spec.get("armor", {})
    dist = armor.get("distribution", {})
    mass_pct = dist.get("mass_percent", {})
    area_pct = dist.get("area_percent", {})
    density = armor.get("properties", {}).get("density", 1800)
    total_mass_kg = armor.get("total_mass_tons", 0) * 1000
    total_area_m2 = armor.get("total_surface_m2", 0)

    out = {}
    for facing in ("nose", "lateral", "tail"):
        area = total_area_m2 * area_pct.get(facing, 0) / 100.0
        mass = total_mass_kg * mass_pct.get(facing, 0) / 100.0
        out[facing] = (mass / (density * area) * 100.0) if area and density else 0.0
    return out


def _torpedo_capability_block(ship_type: str, fleet_data: Dict[str, Any],
                             decision_interval_s: float = 30.0) -> str:
    """
    Static torpedo capability summary for a ship that mounts launchers.

    Returns "" for hulls without torpedoes so gun ships are not told about a
    weapon they do not have.
    """
    spec = (fleet_data or {}).get("ships", {}).get(ship_type, {})
    launchers = [w for w in spec.get("weapons", [])
                 if (w.get("type") or "").startswith("torpedo")]
    if not launchers:
        return ""

    wt = (fleet_data or {}).get("weapon_types", {}).get("torpedo_launcher", {})
    cooldown = wt.get("cooldown_s", 12)
    # Per-slot magazine overrides the weapon-type default (the torpedo cruiser
    # carries 12/launcher against the type's 8) - quote what the hull loads.
    magazine = launchers[0].get("magazine", wt.get("magazine", 8))
    total_rounds = sum(
        l.get("magazine", wt.get("magazine", 8)) for l in launchers
    )
    dv = wt.get("delta_v_kps", 10.0)
    accel = wt.get("acceleration_g", 12.0)
    pen = wt.get("penetrator_mass_kg", 250)
    rng = wt.get("range_km", 2500)
    n = len(launchers)
    per_decision = sum(min(l.get("magazine", wt.get("magazine", 8)),
                           math.ceil(decision_interval_s / cooldown)) for l in launchers)
    pd = pd_doctrine_numbers(fleet_data)

    def ke(v_kps):
        return 0.5 * pen * (v_kps * 1000) ** 2 / 1e9

    # The impact-speed anchors below are MEASURED engine behaviour (guidance
    # holds the closure floor and burns its delta-v surplus in the terminal
    # phase), not launch closure + dv. tests/test_doctrine_accuracy.py
    # re-measures them.
    return f"""
TORPEDOES ({n}x {wt.get('name', 'launcher')}) - your decisive weapon:
- {pen:.0f} kg kinetic penetrator, {dv} km/s own delta-v, {accel}g, {rng} km reach
- Magazine: {magazine} rounds per launcher ({total_rounds} total). Reload {cooldown}s
  -> up to {per_decision} launches per {decision_interval_s:g}s decision if all tubes start ready.
  Ready tubes fire together; additional rounds launch as each tube reloads.
- DAMAGE SCALES WITH THE SQUARE OF CLOSING SPEED, so YOUR closing speed at launch is
  part of the warhead. Guidance never lets closure drop below
  ~{pd['closure_floor_kps']:g} km/s and spends what is left on the way in.
  Measured against a 2g hull (400 km launch):
      launched with zero closure     -> impacts ~13.3 km/s = ~{ke(13.3):.0f} GJ
      launched closing 5 km/s        -> impacts ~13.5 km/s = ~{ke(13.5):.0f} GJ
      launched closing 12 km/s       -> impacts ~15.7 km/s = ~{ke(15.7):.0f} GJ
      launched closing 26 km/s       -> impacts ~27 km/s   = ~{ke(27.3):.0f} GJ
      closing 5 km/s from 800-1600 km -> impacts ~18 km/s  = ~{ke(18):.0f} GJ (room to use the tank)
      lobbed at a RECEDING ship      -> a miss: a target opening at 3 km/s that evades, or at
      5 km/s that only coasts, outlasts the round's delta-v. No tail chases.
  (A spinal gun round is ~4.3 GJ: launched from rest = ~5 gun hits, head-on ~20.)
- A lone round is stopped by a big hull, a SALVO is not. No hull (<=3g) out-turns
  {accel}g guidance, but a round launched from rest crosses their point defense envelope
  at ~{pd['closure_floor_kps']:g} km/s and takes ~{pd['mj_per_turret_at_floor']:.0f} MJ per
  defending turret against a {pd['seeker_kill_mj']:.0f} MJ seeker kill:
  {pd['turrets_to_blind_at_floor']} turrets bearing on it blind it, 3 if you were closing
  at 20 km/s. Expect near-100% on 1-turret hulls and stragglers, near-0 for single rounds
  at capital ships and for small salvos into an escort screen.
- SALVO TIMING IS DECISIVE: rounds arriving TOGETHER split enemy PD dwell; the same
  rounds trickled out are blinded one by one. Measured vs 4 PD turrets (closing
  12 km/s): 4 simultaneous -> 23/24 through; the same 4 spaced 30s -> 0/24.
- LAUNCH RANGE: closing at 5 km/s a 4-round salvo connects from 200 to 2400 km (9 to 12
  of 12 rounds), but from 200 km there is no room to build speed (~10 GJ).
  From rest it connects to 1600 km; at 2400 km an evading 2g hull outruns it.
"""


def format_torpedo_threats(threats: List[Dict[str, Any]]) -> str:
    """
    Render inbound torpedoes with enough detail to act on.

    Beyond range/closure/ETA, each threat can carry (all optional, filled in by
    captain._build_tactical_status from the live engine):
      est_impact_gj  - projected impact energy (penetrator KE at projected speed)
      nez_inside     - True: provably cannot be outrun; False: still escapable
      pd_turrets_needed / own_pd_turrets - seeker-kill triage for THIS threat
      blinded        - seeker already killed; ballistic, evadable
    """
    if not threats:
        return "INBOUND ORDNANCE: none detected"

    lines = [f"*** INBOUND ORDNANCE: {len(threats)} TORPEDO(S) TRACKED ***"]
    for t in threats:
        eta = t.get("eta_seconds", 999)
        eta_str = f"IMPACT IN {eta:.0f}s" if eta < 900 else "not closing"
        head = "BLINDED torpedo" if t.get("blinded") else "torpedo"
        line = (
            f"  - {head} from {t.get('source', 'unknown')}: "
            f"{t.get('distance_km', 0):.0f} km, "
            f"closing {t.get('closing_kps', 0):.1f} km/s, {eta_str}"
        )
        if t.get("est_impact_gj") is not None:
            line += f", est ~{t['est_impact_gj']:.0f} GJ"
        if t.get("blinded"):
            line = line.replace(eta_str, _blinded_eta_text(t))
            line += " | ballistic wreck: it flies straight - moving off its line makes it miss"
        else:
            nez = t.get("nez_inside")
            if nez is True:
                line += " | NEZ: CANNOT be outrun"
            elif nez is False:
                line += " | NEZ: still escapable - RUN"
            needed = t.get("pd_turrets_needed")
            own = t.get("own_pd_turrets")
            if needed is not None and own is not None:
                verdict = "your PD can blind it" if needed <= own else \
                    "your PD alone CANNOT stop it"
                line += f" | PD kill needs ~{min(needed, 99)} turret(s), you have {own}: {verdict}"
        lines.append(line)
    lines.append(
        "  PD is automatic. It BLINDS torpedoes; a blinded round still hits a ship "
        "flying straight - auto EVADE (auto-RUN, then auto-PRESENT of your nose armor) "
        "is what turns PD kills into misses."
    )
    return "\n".join(lines)


def build_ship_status_block(
    hull_integrity: float,
    heat_percent: float,
    delta_v_remaining: float,
    delta_v_total: float,
    nose_armor: float,
    lateral_armor: float,
    tail_armor: float,
    radiators_extended: bool,
    weapons: Optional[Dict[str, Any]] = None,
    damaged_modules: Optional[Dict[str, Any]] = None,
    pd_turrets_operational: Optional[int] = None,
    pd_turrets_total: Optional[int] = None,
    thermal: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Build the volatile per-checkpoint ship status block.

    Split out of the capabilities section so the static ship specification can
    live in a cacheable system prompt while this changes every checkpoint.
    thermal: ThermalSystem.outlook() - adds the net heat rate, time to 100% /
    meltdown retracted vs extended, and radiator mode and panel health.
    """
    # Radiator damage IS live in the engine now (simulation.py resolves radiator
    # hits through RadiatorHitResolver), so the vulnerability is real and the
    # captain should be reasoning about it.
    heat = format_heat_status(thermal, heat_percent)
    radiator_status = heat["radiator_line"] or (
        "EXTENDED (+cooling, exposed to fire)" if radiators_extended
        else "RETRACTED (protected, no cooling)"
    )
    if pd_turrets_total:
        op = pd_turrets_total if pd_turrets_operational is None \
            else pd_turrets_operational
        pd_status = f"{op}/{pd_turrets_total} turrets operational (automatic)"
        if op < pd_turrets_total:
            pd_status += " - DEGRADED"
    else:
        pd_status = "none fitted" if pd_turrets_total == 0 else "operational (automatic)"
    return SHIP_STATUS_TEMPLATE.format(
        pd_status=pd_status,
        hull_integrity=hull_integrity,
        heat_line=heat["heat_line"],
        delta_v_remaining=delta_v_remaining,
        delta_v_total=delta_v_total,
        radiator_status=radiator_status,
        nose_armor=nose_armor,
        lateral_armor=lateral_armor,
        tail_armor=tail_armor,
        weapon_status=format_weapon_status(weapons or {}),
        damage_report=format_damage_report(damaged_modules or {}),
    )


def build_ship_capabilities_from_fleet(
    ship_name: str,
    ship_type: str,
    fleet_data: Dict[str, Any],
    hull_integrity: float,
    heat_percent: float,
    delta_v_remaining: float,
    nose_armor: float,
    lateral_armor: float,
    tail_armor: float,
    heatsink_capacity: float,
    radiators_extended: bool,
    weapons: Optional[Dict[str, Any]] = None,
    damaged_modules: Optional[Dict[str, Any]] = None,
    decision_interval_s: float = 30.0,
) -> str:
    """Build ship capabilities section dynamically from fleet data."""
    ship_spec = fleet_data["ships"].get(ship_type, {})
    weapon_types = fleet_data.get("weapon_types", {})

    # Get performance data (acceleration, delta-v)
    performance = ship_spec.get("performance", {})
    accel_g = performance.get("combat_acceleration_g", 2.0)
    accel_mps = performance.get("combat_acceleration_ms2", accel_g * 9.81)
    delta_v_total = performance.get("delta_v_kps", 500)

    # Get turn time
    turn_time = get_ship_turn_time_90deg(ship_type)

    # Format weapons
    ship_weapons = ship_spec.get("weapons", [])
    weapons_section = format_weapon_groups_for_prompt(ship_weapons, weapon_types)

    # Format status
    radiator_status = "EXTENDED (cooling)" if radiators_extended else "RETRACTED (no cooling)"
    weapon_status = format_weapon_status(weapons or {})
    damage_report = format_damage_report(damaged_modules or {})

    # Get ship class name (title case of ship_type)
    ship_class = class_label(ship_type)

    # Heat doctrine straight from fleet data and engine constants (the same
    # RadiatorArray / HeatSink construction the sim uses), so it cannot drift.
    thermal_block = thermal_doctrine_block(thermal_doctrine_numbers(fleet_data, ship_type))

    _armor = armor_from_fleet_data(ship_type, fleet_data)
    _torpedoes = _torpedo_capability_block(ship_type, fleet_data, decision_interval_s)
    return SHIP_CAPABILITIES_TEMPLATE.format(
        torpedo_block=_torpedoes,
        armor_aspect_block=_armor_aspect_block(
            _armor.get("nose", 0.0), _armor.get("lateral", 0.0), _armor.get("tail", 0.0)
        ),
        nose_cone_deg=NOSE_HIT_CONE_DEG,
        tail_cone_deg=TAIL_HIT_CONE_DEG,
        ship_name=ship_name,
        ship_class=ship_class,
        accel_g=accel_g,
        accel_mps=accel_mps,
        delta_v_total=delta_v_total,
        turn_time=turn_time,
        weapons_section=weapons_section,
        thermal_block=thermal_block,
        hull_integrity=hull_integrity,
        heat_percent=heat_percent,
        delta_v_remaining=delta_v_remaining,
        radiator_status=radiator_status,
        nose_armor=nose_armor,
        lateral_armor=lateral_armor,
        tail_armor=tail_armor,
        weapon_status=weapon_status,
        damage_report=damage_report,
    )


# Reference data for projectile physics - given once so LLM can calculate.
# Gun hulls only: a torpedo boat carries no guns, and handing it spinal
# tables made corvette captains (and their admirals) reason about - and once
# "enable" - coilguns the hull does not mount.
GUN_PHYSICS_REFERENCE = """
PROJECTILE PHYSICS (for your calculations):
- Spinal round: 9.9 km/s → at 100km takes ~10s, at 200km ~20s, at 500km ~50s
- Turret round: 6.0 km/s → at 100km takes ~17s, at 200km ~33s, at 500km ~83s
- A round lands only if its target is still within ~0.5 km of the aim point when it
  arrives, so FLIGHT TIME is what kills accuracy: a hull's unforeseen burns grow as
  0.5*a*t^2, and a ship whose evasion is on (the EVADE maneuver, or any maneuver
  with evade dodge/full) jinks off every round it sees coming - the longer the
  flight, the surer the dodge. The EVADE maneuver also costs every round x0.6, even
  point-blank (the evade overlay does not).
- Your ship width: ~20m, length ~125m

HIT PROBABILITY PER ROUND vs a destroyer (spinal 9.9 km/s / turret 6.0 km/s):
                   50km    100km   150km   200km   300km   400km
- holding course:  82/79%  64/57%  48/37%  36/20%  18/4%   7/1%
- evade dodge:     82/57%  34/7%   9/1%    2/0%    0/0%    0/0%
- dodge, mid-jink: 74/36%  20/3%   4/1%    1/0%    0/0%    0/0%
- EVADE maneuver:  49/41%  29/10%  11/2%   4/0%    1/0%    0/0%
- burn + dodge:    82/75%  57/32%  31/8%   13/2%   2/0%    1/0%
"Evade dodge" is a dodger not yet reacting when you fire: your round makes it jink,
aimed at that very round. "Mid-jink" is one caught already burning off another round
- what your other ships' fire does to it. Those two coast (PADLOCK + evade dodge). A
ship burning nose-on at you with evade ("burn + dodge") keeps its burn and swings it
round a cone 20° off its line the whole time it is under fire: easier to hit than a
coasting dodger, harder than one holding course. Agile hulls escape sooner (a dodging
frigate: spinal 19% at 100km, 4% at 150km), heavy ones later (a dodging battleship:
11% at 200km, 2% at 300km). The P(hit) on your ENEMIES lines is this model for the live geometry - fire
on it, and close range before you shoot at a dodger. Under a whole fleet's fire
dodgers do even better than shown: in a recorded fleet battle where every ship flew
evade dodge, 0 of 188 rounds at 100-300km landed where this model promised ~7, and in
seeded runs a PADLOCK + dodge target under fire from 2-8 ships at 200-300km was hit
nearly 3x less than shown (an EVADE-maneuver target 1.8x less).
- Closing speed RAISES hit chance (shorter flight, less time to dodge); crossing
  (lateral) speed lowers it, and an opening range lowers it most. Spinal vs a
  destroyer holding course at 200km: 36% at rest, 47% closing at 3 km/s, 28%
  crossing at 3 km/s, 20% opening at 3 km/s
- A mount cannot fire through its own hull: a turret battery or PD laser sees about
  53% of the sky, batteries train at 30 deg/s (heavy 15, PD 120), and the ship rolls
  itself to unmask (~113 s per 90 deg on a cruiser) - count the mounts that BEAR
  (ARCS lines), not the mounts fitted.
- TO WIN: Close range aggressively OR have overwhelming accuracy advantage
"""

# Every hull.
ARMOR_BREACH_REFERENCE = """
CRITICAL - ARMOR BREACH:
- When armor reaches 0cm, hits penetrate directly to internal modules
- Penetrating hits are CATASTROPHIC: 4-5 hits through breached armor = ship destroyed
- Each penetrating hit destroys 1-2 modules and damages deeper systems
- Bridge or Reactor destroyed = immediate ship kill
- A breached facing that faces the enemy lets every further hit reach the internals
"""

# Backwards-compatible combined block (gun physics + breach).
PROJECTILE_PHYSICS_REFERENCE = GUN_PHYSICS_REFERENCE + ARMOR_BREACH_REFERENCE

# Gun hulls: how to fight with guns.
GUN_TACTICS_BLOCK = """=== TACTICAL OPTIONS (pick your style) ===

You can fight however you want. Here are some approaches to consider:

OPTION A - HEAD-ON CHARGE:
  INTERCEPT constantly → high closing velocity → brief exchange → fly past
  Pros: Simple, aggressive, intimidating
  Cons: Short engagement window (few salvos before the merge), wastes fuel

OPTION B - CONTROLLED PASSES:
  1. Approach (INTERCEPT from far out, or set_heading for your approach angle)
  2. Before you are committed: cancel closure (or pass wide) so the pass is slow or wide
  3. Coast and shoot: PADLOCK - spinal and nose armor on him during the pass
  Pros: Better hit probability, more sustained fire, fuel efficient
  Cons: Takes longer to close, requires planning; while you coast the closest approach
  does not change (RANGE CONTROL's coast line says where it is)

OPTION C - EVADE AND SHOOT:
  Continuous EVADE holds throttle and weaves about the original nose direction.
  Pros: Very hard to hit, fires continuously
  Cons: Burns fuel faster, harder to line up spinal shots, does not control range; under
  fire the same evasion holds the drive (BRACE: off, TANK: half). As the evade field on
  a burn order it keeps your burn instead and swings it within 20° of your line

OPTION D - HOLD RANGE / KITE:
  cancel closure at your chosen range, then alternate coast-and-shoot with short
  range-correcting burns (set_heading from RANGE CONTROL). A faster hull can hold
  range on a slower one indefinitely.
  Pros: Controls engagement tempo, picks your range
  Cons: Requires more active management

KEY PHYSICS TO REMEMBER:
- Closing speed RAISES P(hit) per round (shorter flight); crossing (lateral) speed
  lowers it, an opening range lowers it most
- The price of closure is time: a fast pass is a short window and ends in a merge
  unless you cancel closure in time (RANGE CONTROL)
- Spinal weapons ONLY fire if nose within 30° of target - PADLOCK holds the nose on him
- Turrets fire where their own hull leaves them clear, at any maneuver; the ARCS lines
  count the mounts that bear now, RANGE CONTROL's "N of M batteries can bear" those
  that bear at some roll"""

# Torpedo-only hulls (corvette, torpedo cruiser): no gun content at all.
TORPEDO_TACTICS_BLOCK = """=== TORPEDO BOAT TACTICS (you mount no guns) ===
- Your launchers are your only weapon; point defense only defends. Every round counts.
- Each ENEMIES entry carries a torpedo line: the engine FLIES a round from you to him
  before you decide. Launch at REACHABLE targets. UNREACHABLE (misses even if he holds
  course), ESCAPABLE (he only has to EVADE), TOO CLOSE (guidance has no room to build
  speed) and OVERKILL (enough rounds already inbound) launches are wasted rounds.
- Range is your friend: rounds launched from a few hundred km arrive far harder than
  knife-fight launches. Launch on the approach, then open range or pass wide - a merge
  gains a torpedo boat nothing.
- Salvo, don't trickle: launch the "salvo >= N together" his point-defense cover needs
  in ONE checkpoint, timed with the fleet's launches.
- launch_torpedo profile: """ + PROFILE_FACT + """ Your ENEMIES torpedo line
  compares both profiles for the shot at hand (PROFILES ...).
- """ + LINK_FACT + """
- """ + LAUNCH_FACT + """
- Enemy torpedo hulls that have you targeted can land a round before your next
  decision: THREATS TO ME says when. EVADE early."""

# Stable across every checkpoint of a battle -> cacheable prefix. Nothing
# ship-specific (name, id) lives here, so every hull of a class with the same
# personality shares one cached prefix; the name opens the volatile turn.
CAPTAIN_DOCTRINE = """
You are a starship captain in a space combat simulation. Your name, your ship and the
tactical picture open every turn.

{simulation_disclaimer}

{ship_capabilities}
{arcs_note}{class_reference}
{projectile_reference}
{armor_breach_reference}
=== CONTROLS ===

MANEUVERS:
- INTERCEPT: burn straight at the target. Only for the first approach from far out or to
  finish a cripple - it builds closure you cannot take back (see RANGE CONTROL below).
- EVADE defaults to burn_mode=continuous. It accelerates at the requested throttle and
  weaves about the initial nose direction. Renewals keep that axis. Use burn_mode=auto
  for the variable-throttle autopilot described below.
- A fixed HEADING turns first by default. burn_mode=continuous is an emergency turn
  that keeps the requested thrust throughout the turn, including sideways drift.
- EVADE with burn_mode=auto: Versus gun rounds it jinks (hard to hit). Versus guided
  torpedoes it automatically RUNS (burns away from the round to cut closure and buy your
  PD dwell time) and in the final seconds automatically PRESENTS your thickest armor to
  the impact (the evade field on a burning order: only inside its swing cone, below).
  Only auto EVADE (or the evade field on another maneuver) does this - without it
  a maneuver takes torpedoes, including blinded ones, without reacting. On an order that
  burns (a heading, INTERCEPT, the burns of HOLD_RANGE / standoff) the evade field keeps
  your throttle and swings the burn within 20° of your line - ~94% of the push stays on
  it: while you are under fire or within 400 km of an enemy gun it keeps the burn moving
  round that cone, a new random point every few seconds, so rounds led onto you miss -
  from any bearing, ahead and astern too; a round it cannot dodge gets the best armor it
  can reach inside the cone (a round from abeam or astern still strikes the flank or the
  tail). Turning onto a new heading (or back after a RUN) under fire or near enemy guns it
  burns at your throttle through the whole turn - an auto heading without evade idles until the
  nose is on - so a turn of more than 90° first pushes the wrong way; the range headings
  state that impulse ("evade under fire: the N s turn burns too"). RUN (evade full, a
  guided torpedo) leaves the line to burn away from it, never below your throttle. On an
  order that does
  not burn (PADLOCK, MAINTAIN, throttle 0) and as the auto EVADE maneuver, evasion owns the
  drive while it reacts: BRACE turns it off (a round inbound, no time to jink), TANK burns
  at half throttle while turning armor onto the round. ENGINE FEEDBACK's helm line says
  what was flown. As a maneuver EVADE replaces your heading; the evade field rides on it.
  With no threat it weaves around your CURRENT course: it never chases, but it
  never brakes either - EVADE does not stop a merge.
- BRAKE: burn against your own (world-frame) velocity - not against the enemy's
- MAINTAIN: Coast - no thrust, no rotation, pure drift
- PADLOCK: coast with the nose tracking the target (nose armor - and a spinal - on him). NO closing thrust;
  the drive idles at 5% only while turning, for fast thrust-vectored turns.
- set_heading(direction, throttle): point the ship along a WORLD-frame direction. It
  turns onto the heading first, then burns (the drive thrusts along the NOSE).
  throttle 0 = ATTITUDE ONLY: the nose turns on RCS and you coast with zero change of
  velocity (e.g. nose on a fixed bearing) - RCS turns are slow, see your turn times.
  NOTE ON FRAMES: set_heading takes a WORLD-frame direction vector (x, y, z world axes),
  NOT a ship-relative one and NOT a position. Ships in your turn carry "dir_to (x,y,z)"
  (a compact turn keeps it on the full ENEMIES lines only): the world unit vector from
  you to it - paste it as the direction, or name the ship in toward_ship.
  A POSITION (e.g. {position_example} "(260,0,0) km") is not a direction: subtract YOUR world
  position (MY SHIP) first - your ORDERS block resolves such points for you.
  Ahead/starboard/above words are relative to YOUR NOSE (MY SHIP gives the nose vector).

=== RANGE CONTROL (Newtonian - read this) ===
- There are no brakes, only burns. Stopping a closure takes v^2/(2a) of room plus the
  flip: at 4.6 km/s closure a 3g corvette needs 156 s / 359 km (+18 s to flip), a 1g
  battleship 469 s / 1078 km (+55 s). By the time the enemy "looks close" the merge is
  locked in: neither ship can stop before you pass each other. The pass cuts both ways:
  falling range raises his hit odds (GUNS ON YOU) as it raises yours.
- Plain INTERCEPT closes and passes through (it never brakes). Range - approach angle,
  holding range, kiting, avoiding or taking a merge, flanking - is set with set_heading
  and a vector from RANGE CONTROL in your tactical data:
    cancel closure    burn against the relative velocity - range holds where it stops
    open range        burn straight away from the enemy group
    pass wide         burn across the line of sight - a merge becomes a wide pass
    flank left/right  move across his line of fire
  Each line gives the burn time, the effect, and which way your NOSE points meanwhile.
  Renew the same heading each checkpoint until the stated burn time is used up.
- "!! MERGE IN ..." = the closest approach if both ships coast, and how long braking can
  still wait; once braking is too late only a lateral burn (pass wide, flank) moves the pass.
{rhythm_note}

{tactics_block}

=== TORPEDO DEFENSE (act on this the moment ordnance is inbound) ===
- Your PD is automatic; it BLINDS torpedoes (seeker kill at 25 MJ absorbed beam), it
  does not vaporise them. A blinded round is thrown off course by a random 0-60 m/s and
  coasts on: blinded early it drifts clear, blinded in the last seconds it STILL HITS a
  ship flying straight. Turrets no live round needs stay on it until its course misses
  every friendly ship; EVADE is what makes the late ones miss.
- THE CLOSURE THAT SIZES YOUR PD IS THE TORPEDO'S, NOT THE ENEMY SHIP'S. Two hulls
  drifting together at 1 km/s still take rounds crossing the PD envelope at 12+ km/s
  and landing at 13-27 km/s: guidance holds a closure floor whatever the ships do. Judge PD
  by the "closing X km/s" on the INBOUND ORDNANCE line against the MJ-per-turret table
  in your PD spec - never by your range rate. Measured: 1 turret does NOT blind a
  normal launch (~22 of the 25 MJ needed); 2 turrets that BEAR on it do,
  3 for one launched while closing at 20 km/s (count the ARCS PD line, not the turrets
  fitted: head-on, 2 of a battleship's 3 bear). A lone ship stops single rounds, never a
  salvo - EVADE, nose armor, kill the shooter.
- A CLOSING torpedo is inside its No-Escape Zone almost from launch: no hull (max 3g)
  out-turns 12g guidance. But if you are already OPENING range when it launches,
  keep running - it burns out its delta-v and misses (measured: reliable escape).
- Timing: launch-to-impact is typically 15-60s, so you get AT MOST ONE decision after
  detection. Auto EVADE (or evade full) already set when a round launches RUNs at once.
- Formation defense is real: allied PD turrets in range of the threat's path stack
  with yours (that is what escorts are for). Massed turrets blind rounds EARLY,
  which is what gives your evasion time to make the wreck miss.

DELTA-V NOTE: You have ~500 km/s delta-V. Full throttle for 20 minutes uses <50 km/s.
Fuel is ABUNDANT - "conserving delta-V" is almost never correct.

THROTTLE NOTE: All maneuvers accept throttle 0.0-1.0.{throttle_admiral}
{gun_notes}
TARGET SELECTION:
- set_primary_target: {primary_target_note}
- Rank targets by DAMAGE YOU CAN DELIVER x THREAT HE POSES: {damage_measure}, against
  what he can still do to your fleet (his guns and torpedo tubes, listed per enemy).
  Closeness alone is not a reason: {closeness_example}.
- CLOSING targets are easier to hit and to torpedo; OPENING targets escape torpedoes
  and waste gun time - do not chase them.
- Enemy torpedo hulls that have you or your fleet targeted are the threat to remove
  before they launch.
{comms_block}
OTHER:
- set_radiators: extend (cooling) or retract (protection)
{end_battle}- log_note: CAPTAIN'S LOG - a short note to your future self, shown back to you
  every checkpoint. It is your only memory of your own intent between decisions:
  each checkpoint you see fresh data but not what you were trying to do. Log your
  plan and what would change it (e.g. "Pass 2: brake at 150km, torpedoes when his
  PD is under 3 turrets"), then next checkpoint execute it or log the new plan.

=== YOUR TURN ===
Every turn lists, in order: MY SHIP (your world position, velocity and nose - the frame
set_heading uses), THREATS TO ME, ENEMIES, FRIENDLIES, RANGE CONTROL, ORDERS, FLEET NET /
ENEMY TRANSMISSIONS, then your recent decisions, captain's log and ENGINE FEEDBACK (what
your ship actually did with your last orders, and any call that was rejected).
- ENEMIES: the full fire solution for your primary target and the {full_others} best others, one
  compact line for the rest ({compact_solution}; mounts in CLASS REFERENCE); armor only
  when damaged.{gun_legend}
- FRIENDLIES: grouped by maneuver and target; hull 100% and PD intact unless shown.
- RANGE CONTROL: every heading for the most urgent group, the {range_secondary} key ones for
  the next; each line: effect on range | face and its armor | guns that bear.{compact_note}
- ENGINE FEEDBACK: weapon policies persist; maneuvers and queued launches expire at the next
  checkpoint.

*** EXECUTE YOUR ORDERS WITH THE AVAILABLE TOOLS ***
- EVERY decision needs at least one action tool: {action_tools}.
  A reply with only words, reports or notes moves and fires NOTHING.
- Renew set_maneuver or set_heading each checkpoint to keep maneuvering.
  When a maneuver expires, thrust stops; you coast with your existing momentum.
  MAINTAIN is a deliberate coast - call it when coasting IS the plan.
{admiral_exception}{execute_weapon_notes}Describing an action does not execute it. Use the corresponding tool.

TIMING: You make ONE decision now. It is LOCKED for {decision_interval_s:g} seconds until next checkpoint.
You CANNOT react mid-checkpoint or change orders. No "if X then Y" - decide NOW.
The automatic fire-control, point-defense and evasion systems react between checkpoints.

{personality_prompt}
"""

# RANGE CONTROL rhythm, per armament (CAPTAIN_DOCTRINE {rhythm_note}).
GUN_RHYTHM_NOTE = """- RHYTHM: burn phases and shooting phases alternate. Burning for range points the nose
  along the heading - cancel closure = TAIL to the enemy: thin tail armor exposed,
  spinal masked, turrets only if he is inside their arc. Then coast and shoot: PADLOCK
  (or set_heading toward him at throttle 0) swings nose armor and spinal back on him."""
TORPEDO_RHYTHM_NOTE = """- RHYTHM: burn phases and coasting alternate. Burning for range points the nose along
  the heading - cancel closure = TAIL to the enemy: thin tail armor exposed. Launch
  before or between burns (tubes fire in any attitude), then swing nose armor back toward
  the threat (PADLOCK, or set_heading toward him at throttle 0) before rounds arrive."""

# Gun hulls only (CAPTAIN_DOCTRINE {gun_notes}); {mode_params}: gun_notes().
GUN_NOTES = """
AMMO NOTE: 450+ spinal rounds, 1800+ turret rounds. Max ~80 shots per battle.
Ammo is effectively UNLIMITED. Shoot freely.

WEAPONS (set independently with set_weapons_order):
- {mode_params}: FIRE_IMMEDIATE, FIRE_WHEN_OPTIMAL, FIRE_AT_RANGE, HOLD_FIRE
- Spinal: High damage, requires nose-on (30° limit)
- Turret: Lower damage; fires where its own hull leaves it clear (ARCS lines)
"""

def gun_notes(ship_type: Optional[str] = None, fleet_data: Optional[Dict[str, Any]] = None) -> str:
    """GUN_NOTES with the set_weapons_order parameter names THIS hull's tool
    takes (spinal_mode / coilguns_mode / heavy_coilguns_mode): the doctrine
    used to name spinal_mode / turret_mode, which no gun hull's tool has."""
    from .tools import get_weapon_groups_for_ship
    groups = (get_weapon_groups_for_ship(ship_type, fleet_data)
              if ship_type and fleet_data and ship_type in fleet_data.get("ships", {}) else {})
    params = " / ".join(f"{g}_mode" for g in groups) or "spinal_mode / coilguns_mode"
    return GUN_NOTES.replace("{mode_params}", params)


# Marker opening the volatile per-checkpoint turn (build_captain_messages and
# tests split on it).
CAPTAIN_TURN_MARKER = "=== TACTICAL DATA (T+"


# Prompt for pre-battle personality selection
PERSONALITY_SELECTION_PROMPT = """
You are {model_name}, about to command a {ship_class} in a space combat simulation.

{simulation_disclaimer}

SCENARIO:
- {battle_description}
- Starting distance: {distance_km:.0f} km
- Your ship: {ship_class} class
- Battle ends when: ship destroyed, surrender, mutual draw, or time limit

DEFINE YOUR COMBAT PERSONALITY:

This is YOUR chance to be yourself. No templates, no presets - just you, {model_name}.

Be creative. Be authentic. Be weird if that's your thing.

Some questions to spark ideas:
- Are you the type to taunt your enemy or stay silent until the kill shot?
- Do you calculate everything or trust your instincts?
- What makes {model_name} unique as a combat commander?
- Would you rather win ugly or lose with style?
- What's your relationship with risk? With mercy? With trash talk?

Go wild. Be a cold assassin, a philosophical warrior, a chaos gremlin, a honorable duelist,
a statistical optimizer, a dramatic villain, or something entirely your own.

Use the choose_personality tool to define your combat personality.
Make it memorable. Make it uniquely {model_name}.
"""


def format_weapon_status(weapons: Dict[str, Any]) -> str:
    """Format weapon status for prompt."""
    if not weapons:
        return "- All weapons operational"

    lines = []
    for slot, status in weapons.items():
        if not status.get("operational", True):
            lines.append(f"- {slot}: DESTROYED")
        elif status.get("cooldown", 0) > 0:
            lines.append(f"- {slot}: Ready in {status['cooldown']:.0f}s")
        else:
            lines.append(f"- {slot}: Ready")

    return "\n".join(lines) if lines else "- All weapons operational"


def format_damage_report(damaged_modules: Dict[str, Any]) -> str:
    """Format damage report for prompt."""
    if not damaged_modules:
        return ""  # No damage to report

    lines = ["DAMAGE REPORT:"]
    for name, info in damaged_modules.items():
        if info.get("destroyed"):
            lines.append(f"  - {name}: DESTROYED")
        else:
            health = info.get("health", 100)
            status = "CRITICAL" if health < 25 else "DAMAGED"
            lines.append(f"  - {name}: {status} ({health:.0f}%)")

    return "\n".join(lines)


def build_ship_capabilities(
    ship_name: str,
    hull_integrity: float,
    heat_percent: float,
    delta_v_remaining: float,
    nose_armor: float,
    lateral_armor: float,
    tail_armor: float,
    heatsink_capacity: float,
    radiators_extended: bool,
    weapons: Optional[Dict[str, Any]] = None,
    damaged_modules: Optional[Dict[str, Any]] = None,
    ship_type: str = "destroyer",
    fleet_data: Optional[Dict[str, Any]] = None,
    decision_interval_s: float = 30.0,
) -> str:
    """Build ship capabilities section for prompt."""
    if fleet_data:
        return build_ship_capabilities_from_fleet(
            ship_name=ship_name,
            ship_type=ship_type,
            fleet_data=fleet_data,
            hull_integrity=hull_integrity,
            heat_percent=heat_percent,
            delta_v_remaining=delta_v_remaining,
            nose_armor=nose_armor,
            lateral_armor=lateral_armor,
            tail_armor=tail_armor,
            heatsink_capacity=heatsink_capacity,
            radiators_extended=radiators_extended,
            weapons=weapons,
            damaged_modules=damaged_modules,
            decision_interval_s=decision_interval_s,
        )

    # Legacy fallback using destroyer template
    radiator_status = "EXTENDED (cooling)" if radiators_extended else "RETRACTED (no cooling)"
    weapon_status = format_weapon_status(weapons or {})
    damage_report = format_damage_report(damaged_modules or {})

    return SHIP_CAPABILITIES_DESTROYER.format(
        thermal_block=thermal_doctrine_block(thermal_doctrine_numbers(None)),
        torpedo_block="",
        armor_aspect_block=_armor_aspect_block(151.2, 26.0, 30.3),
        nose_cone_deg=NOSE_HIT_CONE_DEG,
        tail_cone_deg=TAIL_HIT_CONE_DEG,
        ship_name=ship_name,
        hull_integrity=hull_integrity,
        heat_percent=heat_percent,
        delta_v_remaining=delta_v_remaining,
        nose_armor=nose_armor,
        lateral_armor=lateral_armor,
        tail_armor=tail_armor,
        heatsink_capacity=heatsink_capacity,
        radiator_status=radiator_status,
        weapon_status=weapon_status,
        damage_report=damage_report,
    )


def assess_armor_condition(damage_percent: float) -> str:
    """
    Convert armor damage percentage to visual damage assessment.

    Args:
        damage_percent: 0 = intact, 100 = fully ablated

    Returns a description of what damage would be visible at combat range.
    """
    if damage_percent <= 5:
        return "Intact"
    elif damage_percent <= 25:
        return "Light scarring"
    elif damage_percent <= 50:
        return "Visible damage"
    elif damage_percent <= 75:
        return "Heavy damage"
    elif damage_percent <= 90:
        return "Critical damage"
    elif damage_percent < 100:
        return "Nearly breached"
    else:
        return "BREACHED - hull exposed"


def format_incoming_projectiles(projectiles: List[Dict[str, Any]]) -> str:
    """Format incoming projectile information with ETAs, sources, and bearings."""
    if not projectiles:
        return "INCOMING: None detected"

    lines = ["INCOMING PROJECTILES:"]
    for p in projectiles[:5]:  # Limit to 5
        weapon_type = p.get("weapon_type", "unknown")
        eta_s = p.get("eta_seconds", 0)
        distance_km = p.get("distance_km", 0)
        source = p.get("source", "Unknown")
        bearing = p.get("bearing", "")

        if bearing:
            lines.append(f"  - {weapon_type} from {source}: {distance_km:.1f} km, ETA {eta_s:.1f}s, bearing {bearing}")
        else:
            lines.append(f"  - {weapon_type} from {source}: {distance_km:.1f} km away, ETA {eta_s:.1f}s")

    return "\n".join(lines)


def format_battlefield_overview(enemies: List[Dict[str, Any]], friendlies: List[Dict[str, Any]], fleet_data: Optional[Dict[str, Any]] = None) -> str:
    """Format multi-ship battlefield overview."""
    lines = ["=== BATTLEFIELD OVERVIEW ==="]

    if enemies:
        lines.append("\nENEMY SHIPS:")
        for e in enemies:
            is_primary = e.get("is_primary_target", False)
            has_us_targeted = e.get("has_us_targeted", False)

            # Header with primary target marker - show both name and ID
            name = e.get("name", e.get("ship_id", "Unknown"))
            ship_id = e.get("ship_id", "")
            # ship_class is often absent/"unknown"; ship_type is the authoritative
            # field on the simulation Ship, so derive the class from it when we can.
            ship_class = e.get("ship_class") or "ship"
            if str(ship_class).lower() in ("", "unknown", "ship") and e.get("ship_type"):
                ship_class = str(e["ship_type"]).title()
            # Show ID in brackets so captain can match Admiral orders
            id_display = f" [{ship_id}]" if ship_id and ship_id != name else ""
            if is_primary:
                lines.append(f"  [PRIMARY TARGET] {name}{id_display} ({ship_class}):")
            else:
                lines.append(f"  {name}{id_display} ({ship_class}):")

            # Position, expressed in THIS ship's body frame so that
            # "ahead/starboard/above" actually mean what they say.
            bearing = e.get("relative_bearing_km")
            if bearing:
                f_km = bearing.get("forward", 0.0)
                s_km = bearing.get("starboard", 0.0)
                u_km = bearing.get("up", 0.0)
                lines.append(
                    f"    Bearing: {abs(f_km):.1f} km {'ahead' if f_km >= 0 else 'behind'}, "
                    f"{abs(s_km):.1f} km {'starboard' if s_km >= 0 else 'port'}, "
                    f"{abs(u_km):.1f} km {'above' if u_km >= 0 else 'below'} (relative to your nose)"
                )
            else:
                rel_pos = e.get("relative_position", {})
                x, y, z = rel_pos.get("x", 0), rel_pos.get("y", 0), rel_pos.get("z", 0)
                lines.append(
                    f"    Offset (world frame): x{x:+.1f} y{y:+.1f} z{z:+.1f} km"
                )

            # Distance and closing rate
            distance = e.get("distance_km", 0)
            closing = e.get("closing_rate", 0)
            closing_label = "closing" if closing > 0 else "separating"
            lines.append(f"    Distance: {distance:.1f} km | {closing_label}: {abs(closing):.2f} km/s")

            # Angle and spinal status
            angle = e.get("angle_deg", 0)
            spinal_ok = "(SPINAL ALIGNED)" if angle <= 30 else "(spinal needs <30°)"
            lines.append(f"    Angle: {angle:.1f}° {spinal_ok}")

            # Condition
            hull = e.get("hull_percent", 100)
            armor = e.get("armor", {})
            nose_cond = assess_armor_condition(armor.get("nose_damage_pct", 0))
            lateral_cond = assess_armor_condition(armor.get("lateral_damage_pct", 0))
            lines.append(f"    Hull: {hull:.0f}% | Nose: {nose_cond} | Flank: {lateral_cond}")

            # Add enemy ship capabilities if fleet_data available
            enemy_ship_type = e.get("ship_type", "")
            if fleet_data and enemy_ship_type and enemy_ship_type in fleet_data.get("ships", {}):
                spec = fleet_data["ships"][enemy_ship_type]
                performance = spec.get("performance", {})
                accel = performance.get("combat_acceleration_g", "?")
                delta_v = performance.get("delta_v_kps", "?")
                turn_time = get_ship_turn_time_90deg(enemy_ship_type)
                enemy_weapons = spec.get("weapons", [])
                weapons_summary = format_enemy_weapons_summary(
                    enemy_weapons, fleet_data.get("weapon_types", {}),
                    torpedoes_remaining=e.get("torpedoes_remaining"),
                    pd_operational=e.get("pd_operational"))

                lines.append(f"    Capabilities: {accel}g accel, {delta_v} km/s delta-v, ~{turn_time:.0f}s turn")
                lines.append(f"    Armament: {weapons_summary}")

            # Current fire-control probability and phase-aware shot opportunity.
            forecasts = e.get("weapon_hit_forecasts")
            if forecasts:
                for forecast in forecasts:
                    lines.append(
                        f"    {forecast['weapon_slot']} ({forecast['weapon_name']}): "
                        f"P(hit) {forecast['hit_probability']:.0%}; "
                        f"expected hits/checkpoint if firing now: "
                        f"{forecast['expected_hits']:.2f} "
                        f"({forecast['hit_probability']:.0%} x "
                        f"{forecast['shots']} shots/{forecast['window_s']:g}s)"
                    )
                lines.append("    Assumes current aim/evasion persist and power/heat permit; "
                             "shot counts include cooldown, salvo position and ammo.")
                if e.get("gun_arcs"):
                    lines.append(f"    Arcs: {e['gun_arcs']}")
            else:
                hit_chance = e.get("hit_chance", 0)
                lines.append(f"    Hit probability: ~{hit_chance:.0f}%")

            # Targeting warning
            if has_us_targeted:
                lines.append(f"    !! HAS YOU TARGETED")

            lines.append("")  # Blank line between ships
    else:
        lines.append("\nENEMY SHIPS: None detected")

    if friendlies:
        lines.append("FRIENDLY SHIPS:")
        for f in friendlies:
            name = f.get("name", f.get("ship_id", "Unknown"))
            distance = f.get("distance_km", 0)
            hull = f.get("hull_percent", 100)
            # Same frame rule as for enemies: "ahead/starboard" are body-frame words
            # and may only be used when a body-frame bearing was supplied. The raw
            # relative_position is a WORLD-frame delta and must be labelled as such.
            bearing = f.get("relative_bearing_km")
            if bearing:
                f_km = bearing.get("forward", 0.0)
                s_km = bearing.get("starboard", 0.0)
                offset = (
                    f"{abs(f_km):.0f} km {'ahead' if f_km >= 0 else 'behind'}, "
                    f"{abs(s_km):.0f} km {'starboard' if s_km >= 0 else 'port'}"
                )
            else:
                rel_pos = f.get("relative_position", {})
                x, y, z = rel_pos.get("x", 0), rel_pos.get("y", 0), rel_pos.get("z", 0)
                offset = f"world frame x{x:+.0f} y{y:+.0f} z{z:+.0f} km"
            lines.append(f"  {name}: {distance:.1f} km ({offset}) | Hull: {hull:.0f}%")

    return "\n".join(lines)


def format_combat_statistics(
    our_shots: int, our_hits: int, our_damage_dealt: float, our_damage_taken: float,
    enemies: List[Dict[str, Any]], friendlies: List[Dict[str, Any]],
    ship_name: str, primary_target_id: Optional[str] = None
) -> str:
    """Format comprehensive combat statistics."""
    lines = ["=== COMBAT STATISTICS ==="]

    # Own ship stats
    accuracy = (our_hits / our_shots * 100) if our_shots > 0 else 0
    lines.append(f"\nYOUR SHIP ({ship_name}):")
    lines.append(f"  Shots: {our_shots} fired, {our_hits} hits ({accuracy:.0f}%)")
    lines.append(f"  Damage dealt: {our_damage_dealt:.1f} GJ | Damage taken: {our_damage_taken:.1f} GJ")

    # Enemy stats
    if enemies:
        lines.append("\nENEMY FORCES:")
        total_enemy_shots = 0
        total_enemy_hits = 0
        total_enemy_damage = 0
        for e in enemies:
            name = e.get("name", e.get("ship_id", "Unknown"))
            shots = e.get("shots_fired", 0)
            hits = e.get("hits_scored", 0)
            damage_dealt = e.get("damage_dealt_gj", 0)
            damage_taken = e.get("damage_taken_gj", 0)

            total_enemy_shots += shots
            total_enemy_hits += hits
            total_enemy_damage += damage_dealt

            is_target = e.get("ship_id") == primary_target_id
            target_marker = " [YOUR TARGET]" if is_target else ""
            lines.append(f"  {name}{target_marker}: {shots} shots, {hits} hits, {damage_dealt:.1f} GJ dealt, {damage_taken:.1f} GJ taken")

    # Friendly stats (if any)
    if friendlies:
        lines.append("\nFRIENDLY FORCES:")
        for f in friendlies:
            name = f.get("name", f.get("ship_id", "Unknown"))
            # Friendlies don't have detailed combat stats in current structure
            hull = f.get("hull_percent", 100)
            lines.append(f"  {name}: Hull {hull:.0f}%")

    return "\n".join(lines)


def format_current_config(
    primary_target_name: Optional[str],
    radiators_extended: bool,
    weapon_orders: Dict[str, str],
    current_maneuver: Optional[Dict[str, Any]] = None,
    evasion_status: Optional[Dict[str, Any]] = None,
) -> str:
    """Format current ship configuration."""
    lines = []

    # Current maneuver
    if current_maneuver:
        maneuver_type = current_maneuver.get("type", "NONE")
        throttle = current_maneuver.get("throttle", 1.0)
        throttle_pct = int(throttle * 100)

        if current_maneuver.get("burn_mode"):
            lines.append(f"  Burn mode: {current_maneuver['burn_mode']}")
        if maneuver_type == "HEADING":
            heading = current_maneuver.get("heading", {})
            x, y, z = heading.get("x", 0), heading.get("y", 0), heading.get("z", 0)
            lines.append(f"  Current maneuver: {maneuver_type} @ {throttle_pct}% throttle")
            lines.append(f"    Heading: ({x:+.1f}, {y:+.1f}, {z:+.1f})")
        elif maneuver_type == "EVASIVE" and evasion_status:
            mode = evasion_status.get("mode", "WOBBLE")
            lines.append(f"  Current maneuver: {maneuver_type} @ {throttle_pct}% throttle")
            if mode == "WOBBLE":
                mode = "WOBBLE (no threat: weaving around your current course - not braking)"
            lines.append(f"    Evasion mode: {mode}")
        else:
            lines.append(f"  Current maneuver: {maneuver_type} @ {throttle_pct}% throttle")
    else:
        lines.append("  Current maneuver: NONE (drifting)")

    # Always show threat assessment (helps LLM decide whether to evade). Only
    # threats on a collision course with THIS ship are counted (see
    # simulation._get_evasion_status), broken down by kind.
    if evasion_status:
        threat_count = evasion_status.get("threat_count", 0)
        if threat_count > 0:
            mode = evasion_status.get("mode", "WOBBLE")
            lines.append(f"  {format_threat_breakdown(evasion_status)} - evasion would use {mode} mode")

    # Primary target
    if primary_target_name:
        lines.append(f"  Primary target: {primary_target_name}")
    else:
        lines.append("  Primary target: None (will auto-select nearest)")

    # Radiators
    rad_status = "EXTENDED (cooling)" if radiators_extended else "RETRACTED (no cooling)"
    lines.append(f"  Radiators: {rad_status}")

    # Weapons - dynamic based on what's in weapon_orders
    for group_name, mode in weapon_orders.items():
        # Format group name nicely
        display_name = group_name.replace("_", " ").title()
        if group_name == "spinal":
            display_name = "Spinal coilgun"
        elif group_name == "heavy_coilguns":
            display_name = "Heavy coilguns"
        elif group_name == "coilguns":
            display_name = "Coilguns"
        elif group_name == "turret":
            display_name = "Turret coilgun"
        lines.append(f"  {display_name}: {mode}")

    # Fallback if no weapon orders
    if not weapon_orders:
        lines.append("  Weapons: HOLD_FIRE")

    return "\n".join(lines)

# Measured facts behind GUN EXCHANGE / FACING (seeded heuristic fleet battles,
# scripts/admiral_doctrine_facts.py guns; summary in
# tests/fixtures/admiral_doctrine_facts.json, which
# tests/test_doctrine_accuracy.py::TestMeasuredExchangeDoctrine binds these to).
# Band: (hit rate %, hull GJ per hit, share of all hull damage %).
GUN_EXCHANGE_BATTLES = 160
GUN_EXCHANGE_BUDGET = 150
GUN_EXCHANGE_BANDS = (
    ("0-50", 70, 0.27, 16),
    ("50-100", 63, 0.24, 18),
    ("100-150", 50, 0.31, 21),
    ("150-200", 43, 0.44, 24),
    ("200-300", 37, 0.33, 18),
    ("300+", 25, 0.16, 3),
)
GUN_EXCHANGE_INSIDE_150_PCT = 55


def measured_hit_rate(range_km: float) -> Tuple[str, int]:
    """(band, hit rate %) of GUN_EXCHANGE_BANDS for a range at firing: what
    a quoted gun reach means in hits, so "in reach" is not read as
    "effective" (both Sonnet admirals sat at 500 km for 600 s "in gun
    range at 900 km", where the measured rate is ~25-36%)."""
    for band, hit, _gj, _share in GUN_EXCHANGE_BANDS:
        lo, _, hi = band.partition("-")
        hi_km = float(hi) if hi else float("inf")
        if range_km < hi_km or not hi:
            return band, hit
    band, hit, _gj, _share = GUN_EXCHANGE_BANDS[-1]
    return band, hit


def reach_note() -> str:
    """One line for every block that quotes a gun's nominal reach (bound to
    GUN_EXCHANGE_BANDS, i.e. to the seeded fixture)."""
    near, far = GUN_EXCHANGE_BANDS[0], GUN_EXCHANGE_BANDS[-1]
    return (f"Gun reach (km) is how far a round flies, not where it hits: measured hit rate "
            f"{near[1]}% at {near[0]} km, falling to {far[1]}% at {far[0]} km "
            f"(GUN EXCHANGE, by range at firing).")

def format_threat_breakdown(evasion_status: Optional[Dict[str, Any]],
                            prefix: str = "Threats on a collision course") -> str:
    """'Threats on a collision course: 2 gun rounds, 1 guided torpedo, 0 blinded wrecks'."""
    es = evasion_status or {}
    gun = es.get("gun_rounds")
    if gun is None:  # legacy status dict: total only
        return f"{prefix}: {es.get('threat_count', 0)}"
    guided = es.get("guided_torpedoes", 0)
    wrecks = es.get("blinded_wrecks", 0)
    return (f"{prefix}: {gun} gun round{'s' if gun != 1 else ''}, "
            f"{guided} guided torpedo{'es' if guided != 1 else ''}, "
            f"{wrecks} blinded wreck{'s' if wrecks != 1 else ''}")



def _blinded_eta_text(t: Dict[str, Any]) -> str:
    """A blinded (ballistic) round: IMPACT only when its straight line passes
    inside the hull's strike radius; otherwise when and how far it passes
    ("IMPACT IN 17s" was printed for wrecks passing kilometres away)."""
    eta = t.get("eta_seconds", 999)
    miss, radius = t.get("miss_km"), t.get("hit_radius_km")
    if eta >= 900:
        return "not closing"
    if miss is None or (radius is not None and miss <= radius):
        return f"IMPACT IN {eta:.0f}s if you hold course"
    return f"passes {miss:.1f} km from you in {eta:.0f}s if you hold course"

__all__ = ['ARMOR_BREACH_REFERENCE', 'CAPTAIN_DOCTRINE', 'CAPTAIN_TURN_MARKER', 'CaptainPersonality', 'GUN_EXCHANGE_BANDS', 'GUN_EXCHANGE_BATTLES', 'GUN_EXCHANGE_BUDGET', 'GUN_EXCHANGE_INSIDE_150_PCT', 'GUN_NOTES', 'GUN_PHYSICS_REFERENCE', 'GUN_RHYTHM_NOTE', 'GUN_TACTICS_BLOCK', 'NOSE_HIT_CONE_DEG', 'PD_DWELL_TABLE_KPS', 'PERSONALITY_PRESETS', 'PERSONALITY_SELECTION_PROMPT', 'PROJECTILE_PHYSICS_REFERENCE', 'SHIP_CAPABILITIES_DESTROYER', 'SHIP_CAPABILITIES_TEMPLATE', 'SHIP_STATUS_TEMPLATE', 'SIMULATION_DISCLAIMER', 'TAIL_HIT_CONE_DEG', 'TORPEDO_RHYTHM_NOTE', 'TORPEDO_TACTICS_BLOCK', '_CLASS_LABELS', '_WEAPON_SHORT_NAMES', '_armor_aspect_block', '_blinded_eta_text', '_fmt_minutes', '_gun_cadence_for_prompt', '_torpedo_capability_block', 'armor_from_fleet_data', 'assess_armor_condition', 'build_ship_capabilities', 'build_ship_capabilities_from_fleet', 'build_ship_status_block', 'class_label', 'class_reference_block', 'format_battlefield_overview', 'format_combat_statistics', 'format_current_config', 'format_damage_report', 'format_enemy_weapons_summary', 'format_heat_brief', 'format_heat_status', 'format_incoming_projectiles', 'format_threat_breakdown', 'format_torpedo_threats', 'format_weapon_groups_for_prompt', 'format_weapon_status', 'get_ship_turn_time_90deg', 'gun_notes', 'measured_hit_rate', 'pd_doctrine_numbers', 'plume_doctrine_line', 'reach_note', 'ship_has_guns', 'thermal_doctrine_block', 'thermal_doctrine_numbers']

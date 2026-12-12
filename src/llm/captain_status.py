"""Ship, enemy, tactical, friendly, and threat status builders for LLMCaptain."""

import json
import re
from src.replay_evidence import tool_evidence
import math
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple

from .client import DEFAULT_MODEL, CaptainClient, LLMCallError, ToolCall
from .tools import get_captain_tools, get_captain_tools_for_ship, get_weapon_groups_for_ship, PERSONALITY_SELECTION_TOOLS, RESPOND_TO_ORDERS_TOOL, radiator_command_from_args
from . import arcs_status
from .prompts import (
    build_captain_prompt,
    build_captain_messages,
    build_personality_selection_prompt,
    format_admiral_orders_for_captain,
    ship_has_guns,
    ship_ref,
    pd_doctrine_numbers,
    CaptainPersonality,
    PERSONALITY_PRESETS,
)
from .communication import (
    CaptainMessage, MessageType, MAX_DISCUSSION_EXCHANGES, MAX_ENEMY_MESSAGES_PER_DECISION,
    MAX_FLEET_SIGNALS_PER_DECISION, REPORT_REASON_CHARS, SIGNAL_TEXT_CHARS, clip, normalize_report,
    normalize_signal,
)
from .tools import (
    ACTION_REASON_TOOLS, FLEET_SIGNAL_TOOL, REPORT_TO_ADMIRAL_TOOL, with_reason_fields,
    without_admiral_texts)
from .admiral_tools import DISCUSS_WITH_ADMIRAL_TOOL
from .maneuver_orders import maneuver_label


# Tools that make the ship DO something (move, fire, aim). A decision that
# produces none of their commands leaves the ship coasting with its guns on
# whatever policy they had - measured across three prompt-carrying battles,
# 31% of captain decisions were exactly that (an acknowledgment and nothing
# else), and two whole sides never moved or fired.
ACTION_TOOLS = frozenset({"set_maneuver", "set_heading", "launch_torpedo",
                          "set_weapons_order", "set_primary_target"})
# Follow-up rounds per checkpoint when a reply issued no action (all decide()
# calls of one checkpoint - discussion re-decides included - share it).
MAX_FOLLOWUP_ROUNDS = 2
# finish_reason values that mean the reply was cut off or broke, not that the
# model chose to say nothing (CP-09: 'length' at max_tokens spent entirely on
# reasoning, 'error' mid-generation - both used to be recorded as "none").
FAILED_FINISH_REASONS = frozenset({"error", "length", "refusal"})
# A refused call (Anthropic stop_reason "refusal") is not re-asked: the turn is
# lost and recorded as such - re-running it, on this or another model, would
# put a different decision in this model's column.
NO_RETRY_FINISH_REASONS = frozenset({"refusal"})
# Torpedo fire solutions per decision: the nearest contacts get a flown
# solution (each ~5-50 ms of shadow engine), the rest are out of reach anyway.
MAX_TORPEDO_SOLUTIONS = 6
MAX_THREAT_HULL_SOLUTIONS = 4
# Distances quoted in an order that disagree with this ship's sensors by more
# than this (and by NUMBER_CHECK_MIN_KM) get a NUMBER CHECK line.
NUMBER_CHECK_REL = 0.3
NUMBER_CHECK_MIN_KM = 30.0
_TRIPLE_RE = re.compile(
    r"\(\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\)")
_XYZ_RE = re.compile(
    r"X\s*=\s*([+-]?\d+(?:\.\d+)?)\s*,?\s*Y\s*=\s*([+-]?\d+(?:\.\d+)?)\s*,?\s*Z\s*=\s*([+-]?\d+(?:\.\d+)?)",
    re.IGNORECASE)
# A distance, not a speed: "86 km" but never the "3" of "3 km/s".
_KM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*km\b(?!\s*/\s*s)", re.IGNORECASE)
_THROTTLE_RE = re.compile(r"(\d{1,3})\s*%")
_INTERCEPT_RE = re.compile(r"\bINTERCEPT\b", re.IGNORECASE)
# Order prose is not a parser: these keep the text heuristics from printing
# an engine "check" of something the order does not say (a CHECK showing an
# order failing is a reason to DEVIATE, so a false one does real harm).
_NEGATION_RE = re.compile(r"\b(?:not|no|never|avoid|don'?t|cancel|stop|without)\b",
                          re.IGNORECASE)
_SPEED_AFTER_RE = re.compile(r"\s*(?:k?m\s*/\s*s|kps)\b", re.IGNORECASE)
_VELOCITY_BEFORE_RE = re.compile(r"\b(?:vel(?:ocity)?|moving|speed|drift(?:ing)?)\b[^()]{0,16}$",
                                 re.IGNORECASE)
_NOT_THROTTLE_RE = re.compile(r"\b(?:hull|armou?r|heat|fuel|integrity|health|delta|dv|PD)\b",
                              re.IGNORECASE)


def _ordered_intercept(text: str) -> Optional[float]:
    """
    Throttle (0-1) of an INTERCEPT the order text actually orders, or None.

    Skips a negated mention ("do NOT intercept"), and reads the throttle only
    from a percentage next to the word - in the same clause right after it
    ("INTERCEPT Lancer-1 at 80%", "INTERCEPT@80%") or just before it ("80%
    INTERCEPT") - never from an unrelated "hull is at 40%". 1.0 when unstated.
    """
    for m in _INTERCEPT_RE.finditer(text):
        clause = re.split(r"[.;:!?,\n]", text[max(0, m.start() - 40):m.start()])[-1]
        if _NEGATION_RE.search(" ".join(clause.split()[-3:])):
            continue
        after = re.split(r"[.;!?\n]", text[m.end():m.end() + 40], maxsplit=1)[0]
        pct = _THROTTLE_RE.search(after)
        if pct is not None and _NOT_THROTTLE_RE.search(after[:pct.start()][-14:]):
            pct = None
        if pct is None:
            pct = re.search(r"(\d{1,3})\s*%\s*(?:throttle\s*|thrust\s*)?$",
                            text[max(0, m.start() - 18):m.start()], re.IGNORECASE)
        return min(100, int(pct.group(1))) / 100.0 if pct else 1.0
    return None


def _quoted_triples(text: str) -> List[Tuple[float, float, float]]:
    """
    Coordinate triples quoted in order text ("(90,55,10)", "X=90, Y=55,
    Z=10"), minus velocities: a triple followed by km/s / m/s, or introduced
    by "velocity" / "moving at", is a speed, not a position.
    """
    out = []
    for m in list(_TRIPLE_RE.finditer(text)) + list(_XYZ_RE.finditer(text)):
        if _SPEED_AFTER_RE.match(text, m.end()):
            continue
        if _VELOCITY_BEFORE_RE.search(text[max(0, m.start() - 30):m.start()]):
            continue
        out.append((float(m.group(1)), float(m.group(2)), float(m.group(3))))
    return out


def _has_launchers(ship: Any) -> bool:
    """True when the ship mounts torpedo launchers (tolerates test doubles)."""
    launchers = getattr(ship, "ready_torpedo_launchers", None)
    if isinstance(launchers, (list, tuple)):
        return bool(launchers)
    single = getattr(ship, "torpedo_launcher", None)
    return single is not None and hasattr(single, "current_magazine")


def _bare_name(name: str) -> str:
    """'OCS Lancer-4' -> 'Lancer-4' (admiral prose drops the fleet prefix)."""
    parts = str(name).split(" ", 1)
    return parts[1] if len(parts) == 2 and parts[0].isupper() and len(parts[0]) <= 4 else str(name)


def _crew_state(ship):
    """drive_plume.crew_state (works for both import styles)."""
    try:
        from ..drive_plume import crew_state
    except ImportError:  # imported as a top-level module
        from drive_plume import crew_state
    return crew_state(ship)


def _plume_status_lines(simulation, ship):
    """drive_plume.plume_status_lines (works for both import styles)."""
    try:
        from ..drive_plume import plume_status_lines
    except ImportError:  # imported as a top-level module
        from drive_plume import plume_status_lines
    return plume_status_lines(simulation, ship)


def pd_turrets_needed(rep_laser: Any, torp_flight: Any, dist_km: float,
                      closing_ms: float) -> Optional[int]:
    """
    Turrets needed to seeker-kill a torpedo before impact (one PD laser as the
    representative). A fuelled round is floored at the guidance closure
    MIN_CLOSING_SPEED_KPS (see the THREATS TO ME triage): flooring scored 30
    of 31 live checkpoints where the instantaneous speed scored 24.
    """
    from ..torpedo import MIN_CLOSING_SPEED_KPS
    if rep_laser is None or closing_ms <= 0:
        return None
    try:
        torp = getattr(torp_flight, 'torpedo', None)
        fuelled = not getattr(torp, 'fuel_exhausted', True)
        effective_ms = (max(closing_ms, MIN_CLOSING_SPEED_KPS * 1000.0) if fuelled else closing_ms)
        e = rep_laser.energy_before_impact_j(dist_km, effective_ms)
        heat_to_kill = max(0.0, torp_flight.ELECTRONICS_THRESHOLD_J - torp_flight.heat_absorbed_j)
        if e <= 0:
            return 99
        return max(1, math.ceil(heat_to_kill / e))
    except (AttributeError, TypeError):
        return None


def _strike_radius_km(ship: Any) -> Optional[float]:
    """Largest cross-section radius of ``ship`` (km): a ballistic round whose
    closest approach is inside it strikes the hull (simulation's chance-
    collision test uses the cross-section the round arrives at)."""
    geom = getattr(ship, "geometry", None)
    if geom is None:
        return None
    try:
        area = max(float(getattr(geom, a)) for a in (
            "nose_cross_section_m2", "lateral_cross_section_m2", "tail_cross_section_m2"))
    except (AttributeError, TypeError, ValueError):
        return None
    return math.sqrt(area / math.pi) / 1000.0


# A captain heading within this angle of the applied admiral heading (same
# throttle and evade) reproduces the order: compliance, the order keeps flying.
REPRODUCE_HEADING_DEG = 3.0

# The kinetic phase of a torpedo hit (simulation._resolve_torpedo_hit), bound
# to the engine by tests/test_fixes_cmdcap.py TestTorpedoArmor.
TORPEDO_KINETIC_IMPACT_AREA_M2 = 0.1
TORPEDO_KINETIC_FLAT_CHIPPING = 0.3
ROUNDS_TO_BREACH_CAP = 20


def rounds_to_breach(section: Any, gj: float, cap: int = ROUNDS_TO_BREACH_CAP) -> Optional[int]:
    """
    Rounds of ``gj`` kinetic energy that ablate ``section`` to 0 cm, trialled
    on a copy with the engine's own armor model (no RNG: the chip-through
    critical roll is left out, so a breach can come sooner). 0 when already
    breached, None when it holds more than ``cap``.
    """
    import copy
    if getattr(section, "thickness_cm", 0.0) <= 0.0:
        return 0
    if gj <= 0:
        return None
    trial = copy.deepcopy(section)
    for n in range(1, cap + 1):
        trial.apply_energy_damage(energy_gj=gj, flat_chipping=TORPEDO_KINETIC_FLAT_CHIPPING,
                                  impact_area_m2=TORPEDO_KINETIC_IMPACT_AREA_M2)
        if trial.thickness_cm <= 0.0:
            return n
    return None




class _CaptainStatusMixin:
    def _build_ship_status(self, ship: Any) -> Dict[str, Any]:
        """Build ship status dict from ship state."""
        status = {
            "hull_integrity": ship.hull_integrity,
            "delta_v_remaining": ship.remaining_delta_v_kps,
        }

        # Thermal
        if ship.thermal_system:
            status["heat_percent"] = ship.thermal_system.heat_percent
            status["heatsink_capacity"] = ship.thermal_system.heatsink.capacity_gj
            # Damaged-but-deployed panels count as extended (they still reject heat)
            extended = getattr(ship.thermal_system, "radiators_extended", False)
            status["radiators_extended"] = extended if isinstance(extended, bool) else False
            # Net rate, time to 100% / meltdown retracted vs extended, panels
            outlook = getattr(ship.thermal_system, "outlook", None)
            outlook = outlook() if callable(outlook) else None
            if isinstance(outlook, dict):
                status["thermal"] = outlook
        else:
            status["heat_percent"] = 0
            status["heatsink_capacity"] = 320
            status["radiators_extended"] = False

        # Armor
        if ship.armor:
            from ..combat import HitLocation

            nose = ship.armor.get_section(HitLocation.NOSE)
            lateral = ship.armor.get_section(HitLocation.LATERAL)
            tail = ship.armor.get_section(HitLocation.TAIL)
            # 0.0 means "no armor left on this facing" - never invent a
            # plausible-looking thickness, the captain acts on these numbers.
            status["nose_armor"] = nose.current_thickness_cm if nose else 0.0
            status["lateral_armor"] = lateral.current_thickness_cm if lateral else 0.0
            status["tail_armor"] = tail.current_thickness_cm if tail else 0.0
            if getattr(ship.armor, "lateral_panels", None):
                status["armor_panels"] = {
                    k: round(p.thickness_cm, 1)
                    for k, p in ship.armor.lateral_panels.items()
                }
                status["damaged_armor_panels"] = [
                    (k, round(p.thickness_cm, 1))
                    for k, p in ship.armor.damaged_lateral_panels(threshold_frac=0.95)
                ]
        else:
            status["nose_armor"] = 0.0
            status["lateral_armor"] = 0.0
            status["tail_armor"] = 0.0

        # Weapon status - use weapon name instead of slot
        weapon_status = {}
        if hasattr(ship, 'weapons'):
            for slot, weapon_state in ship.weapons.items():
                # Get weapon name from weapon spec if available
                weapon_name = slot
                if hasattr(weapon_state, 'weapon') and hasattr(weapon_state.weapon, 'name'):
                    weapon_name = weapon_state.weapon.name
                weapon_status[weapon_name] = {
                    "operational": weapon_state.is_operational,
                    "ready": weapon_state.is_ready if hasattr(weapon_state, 'is_ready') else True,
                    "cooldown": weapon_state.cooldown_remaining if hasattr(weapon_state, 'cooldown_remaining') else 0,
                }
        status["weapons"] = weapon_status

        # Gun groups as the captain commands them (one entry per weapon group:
        # mode, how many mounts are ready / reloading / destroyed). Keyed by
        # slot - the name-keyed dict above merges identical turrets.
        gun_groups = []
        weapons = getattr(ship, 'weapons', None) or {}
        for group, slots in (self.weapon_groups or {}).items():
            states = [weapons[s] for s in slots if s in weapons]
            if not states:
                continue
            ready = reloading_n = destroyed = 0
            reloading = []
            for ws in states:
                if not getattr(ws, 'is_operational', True):
                    destroyed += 1
                elif getattr(ws, 'cooldown_remaining', 0) > 0:
                    reloading.append(float(ws.cooldown_remaining))
                else:
                    ready += 1
            weapon = getattr(states[0], 'weapon', None)
            label = getattr(weapon, 'name', None) or group.replace('_', ' ').title()
            mode = (self.current_weapon_orders.get(group)
                    or (self.current_weapon_orders.get('turret') if group != 'spinal' else None)
                    or 'HOLD_FIRE')
            gun_groups.append({'group': group, 'label': label, 'mode': mode, 'count': len(states),
                               'ready': ready, 'reloading': reloading, 'destroyed': destroyed})
        if gun_groups:
            status["gun_groups"] = gun_groups

        # Torpedo magazine. The launch_torpedo tool warns "Limited ammunition!"
        # but the remaining count was never disclosed anywhere, so the captain had
        # no way to know when the magazine was empty.
        # NOTE: sum across ALL launchers - reading only ship.torpedo_launcher
        # under-reported a 4-launcher torpedo cruiser's magazine by 4x.
        launchers = getattr(ship, 'ready_torpedo_launchers', None)
        if not isinstance(launchers, (list, tuple)) or not launchers:
            single = getattr(ship, 'torpedo_launcher', None)
            launchers = [single] if single is not None else []
        def _launcher_count(launcher, *attrs) -> Optional[int]:
            for attr in attrs:
                value = getattr(launcher, attr, None)
                if isinstance(value, (int, float)):
                    return int(value)
            return None

        if launchers:
            per_launcher = [
                _launcher_count(l, 'current_magazine', 'torpedoes_remaining')
                for l in launchers
            ]
            capacities = [_launcher_count(l, 'magazine_capacity')
                          for l in launchers]
            if any(v is not None for v in per_launcher):
                status["torpedoes_remaining"] = sum(v or 0 for v in per_launcher)
                capacity = sum(v or 0 for v in capacities)
                status["torpedo_capacity"] = capacity or None

        # Point defense turret state for the status display. PD is automatic,
        # but the captain must know how much blinding capacity is left.
        pd_list = getattr(ship, 'point_defense', None)
        if isinstance(pd_list, (list, tuple)):
            status["pd_turrets_total"] = len(pd_list)
            status["pd_turrets_operational"] = sum(
                1 for pd in pd_list if getattr(pd, 'is_operational', True)
            )

        # Damaged-but-working fittings (battle damage: slower cycle, PD at risk)
        try:
            from ..battle_damage import damaged_fitting_lines
        except ImportError:  # imported as a top-level module
            from battle_damage import damaged_fitting_lines
        damaged = damaged_fitting_lines(ship)
        if damaged:
            status["damaged_fittings"] = damaged

        # Module damage status
        module_status = {}
        if ship.module_layout:
            for module in ship.module_layout.get_all_modules():
                if module.health_percent < 100:
                    module_status[module.name] = {
                        "health": module.health_percent,
                        "operational": module.is_functional,
                        "destroyed": module.is_destroyed,
                        "type": module.module_type.value,
                    }
        status["damaged_modules"] = module_status

        return status

    def _calculate_impact_bearing(self, ship: Any, proj_pos: Any, proj_vel: Any) -> str:
        """
        Calculate which armor section a projectile is likely to hit.

        Returns bearing like 'NOSE', 'TAIL', 'PORT', 'STARBOARD', 'PORT-AFT', etc.
        """
        import math

        # Direction from projectile to ship (approach vector)
        to_ship = (ship.position - proj_pos).normalized()

        # Get ship orientation vectors
        forward = ship.forward
        up = ship.up if hasattr(ship, 'up') else type(forward)(0, 0, 1)
        right = forward.cross(up).normalized() if hasattr(forward, 'cross') else type(forward)(0, 1, 0)

        # Calculate angles
        forward_dot = forward.dot(to_ship)  # positive = coming from ahead
        right_dot = right.dot(to_ship)  # positive = coming from starboard
        up_dot = up.dot(to_ship)  # positive = coming from above

        # Determine primary bearing
        bearings = []

        # Forward/Aft component
        if forward_dot > 0.5:
            bearings.append("NOSE")
        elif forward_dot < -0.5:
            bearings.append("TAIL")

        # Port/Starboard component
        if right_dot > 0.3:
            bearings.append("STARBOARD")
        elif right_dot < -0.3:
            bearings.append("PORT")

        # If no strong direction, it's a flank shot
        if not bearings:
            if abs(right_dot) > abs(forward_dot):
                bearings.append("PORT" if right_dot < 0 else "STARBOARD")
            else:
                bearings.append("NOSE" if forward_dot > 0 else "TAIL")

        bearing = "-".join(bearings)

        # Add armor zone hint
        if "NOSE" in bearing:
            bearing += " (frontal)"
        elif "TAIL" in bearing:
            bearing += " (rear)"
        else:
            bearing += " (flank)"

        return bearing

    def _identify_projectile(self, proj: Any) -> tuple:
        """
        Identify an inbound round from its launch parameters.

        Returns:
            (label, kinetic_energy_gj) - label is the weapon name when it can be
            matched against fleet data, otherwise a class based on muzzle velocity.

        The previous implementation classified by the projectile's WORLD-frame
        speed (>8 km/s = "Spinal"). Projectiles inherit shooter velocity, so that
        threshold mislabels every round fired from a moving ship and permanently
        mislabelled the 4.7 km/s siege coiler round (the heaviest in the game) as
        a light turret round. Muzzle velocity and mass are frame-independent and
        are recorded on the projectile at launch.
        """
        muzzle_kps = getattr(proj, 'muzzle_velocity_kps', None)
        mass_kg = getattr(proj, 'mass_kg', None)

        weapon_types = (self.config.fleet_data or {}).get("weapon_types", {})
        if muzzle_kps is not None and mass_kg is not None:
            for wname, spec in weapon_types.items():
                spec_muzzle = spec.get("muzzle_velocity_kps")
                spec_mass = spec.get("warhead_mass_kg")
                if spec_muzzle is None or spec_mass is None:
                    continue
                if abs(spec_muzzle - muzzle_kps) < 1e-6 and abs(spec_mass - mass_kg) < 1e-6:
                    # Report the weapon's NOMINAL (muzzle-frame) energy, which is
                    # what the weapon tables in the prompt list. The projectile's
                    # own kinetic_energy_gj is world-frame and therefore depends
                    # on the shooter's velocity, so quoting it here would
                    # contradict those tables for the same round.
                    return wname, spec.get("kinetic_energy_gj", getattr(proj, 'kinetic_energy_gj', 0.0))

        energy_gj = getattr(proj, 'kinetic_energy_gj', 0.0)
        if muzzle_kps is None:
            return "Unknown round", energy_gj
        # Frame-independent fallback: spinal mounts are the high-muzzle-velocity
        # weapons, turrets the low ones.
        return ("Spinal" if muzzle_kps > 8 else "Turret"), energy_gj

    def _build_enemy_info(self, ship: Any, enemy: Any, simulation: Any) -> Dict[str, Any]:
        """Build tactical info for a single enemy ship."""
        import math

        info = {
            "ship_id": enemy.ship_id,
            "name": getattr(enemy, 'name', enemy.ship_id),
            "ship_class": getattr(enemy, 'ship_class', 'unknown'),
            # ShipCombatState carries ship_type, not ship_class. Without this the
            # prompt formatter's fallback never fires and every enemy renders as a
            # generic "(ship)" - captains could not tell a corvette from a
            # dreadnought, which drives target priority.
            "ship_type": getattr(enemy, 'ship_type', None),
        }

        # Calculate relative position
        rel_pos = enemy.position - ship.position
        distance_m = rel_pos.magnitude
        distance_km = distance_m / 1000
        info["distance_km"] = distance_km

        info["relative_position"] = {
            "x": rel_pos.x / 1000,
            "y": rel_pos.y / 1000,
            "z": rel_pos.z / 1000,
        }

        # Body-frame bearing. The world-frame vector above must never be labelled
        # "ahead/starboard/above" - those words are only meaningful relative to
        # where this ship is actually pointing. Beta-fleet ships start facing
        # (-1,0,0), so world +x is BEHIND them and the raw labels were inverted
        # from the first checkpoint of every battle.
        try:
            fwd = ship.forward.normalized()
            up = ship.up.normalized()
            starboard = up.cross(fwd).normalized()
            info["relative_bearing_km"] = {
                "forward": rel_pos.dot(fwd) / 1000,
                "starboard": rel_pos.dot(starboard) / 1000,
                "up": rel_pos.dot(up) / 1000,
            }
        except (AttributeError, TypeError):
            # Ship without a usable orientation (e.g. a test double). The prompt
            # formatter falls back to explicitly world-labelled coordinates rather
            # than printing misleading body-frame words.
            pass

        # Calculate relative velocity
        rel_vel = enemy.velocity - ship.velocity
        info["relative_velocity"] = {
            "x": rel_vel.x / 1000,
            "y": rel_vel.y / 1000,
            "z": rel_vel.z / 1000,
        }

        # Closing rate
        if distance_m > 0:
            info["closing_rate"] = -rel_pos.normalized().dot(rel_vel) / 1000
        else:
            info["closing_rate"] = 0

        # Angle to enemy
        if distance_m > 0:
            direction_to_enemy = rel_pos.normalized()
            dot = ship.forward.dot(direction_to_enemy)
            dot = max(-1.0, min(1.0, dot))
            info["angle_deg"] = math.degrees(math.acos(dot))
        else:
            info["angle_deg"] = 0

        # Show the same P(hit) that gates each gun shot, plus the number of
        # opportunities in this decision window (including a partial salvo).
        # simulation.gun_firing_solution is the gate's own call: it prices in
        # where the target can be by the time the round arrives (dodges,
        # unforeseen burns), not just the round's dispersion.
        window_s = getattr(simulation, "decision_interval", 30.0)
        forecasts = []
        for slot, ws in getattr(ship, "weapons", {}).items():
            if ws.weapon.is_missile or ws.weapon.muzzle_velocity_kps <= 0:
                continue
            solution = simulation.gun_firing_solution(ship, enemy, ws)
            probability = solution.hit_probability if solution.can_fire else 0.0
            in_arc = ws.is_target_in_arc(ship.forward, rel_pos.normalized())
            # Weapon arcs: a mount masked by the ship's own hull fires nothing
            bears = arcs_status.mount_bears(simulation, ship, slot, enemy)
            shots = ws.shots_in_window(window_s) if in_arc and bears and solution.can_fire else 0
            forecasts.append({
                "weapon_slot": slot, "weapon_name": ws.weapon.name, "bears": bears,
                "hit_probability": probability, "shots": shots,
                "window_s": window_s, "expected_hits": probability * shots,
                # Expected damage per shot (P(hit) x round energy): the number
                # that ranks targets, not closeness (R10).
                "expected_gj_per_shot": probability * float(
                    getattr(ws.weapon, "kinetic_energy_gj", 0.0) or 0.0),
            })
        info["weapon_hit_forecasts"] = forecasts
        gun_arcs = arcs_status.gun_arcs_text(simulation, ship, enemy)
        if gun_arcs:
            info["gun_arcs"] = gun_arcs

        # World-frame unit vector to him (paste-able into set_heading), his
        # live point defense and magazine, and his remaining gun output.
        if distance_m > 0:
            u = rel_pos.normalized()
            info["dir_to"] = {"x": u.x, "y": u.y, "z": u.z}
        pd_list = getattr(enemy, "point_defense", None)
        if isinstance(pd_list, (list, tuple)):
            info["pd_operational"] = sum(1 for pd in pd_list if getattr(pd, "is_operational", True))
        if _has_launchers(enemy):
            remaining = getattr(enemy, "torpedoes_remaining", None)
            if isinstance(remaining, (int, float)):
                info["torpedoes_remaining"] = int(remaining)
        gun_rate = 0.0
        enemy_weapons = getattr(enemy, "weapons", None)
        for ews in (enemy_weapons.values() if isinstance(enemy_weapons, dict) else ()):
            w = getattr(ews, "weapon", None)
            if (w is None or getattr(w, "is_missile", False)
                    or (getattr(w, "muzzle_velocity_kps", 0) or 0) <= 0
                    or not getattr(ews, "is_operational", True)):
                continue
            salvo = max(1, int(getattr(w, "salvo_size", 1) or 1))
            cycle = (float(getattr(w, "cooldown_s", 0) or 0)
                     + (salvo - 1) * float(getattr(w, "intra_salvo_cooldown_s", 0) or 0))
            if cycle > 0:
                gun_rate += float(getattr(w, "kinetic_energy_gj", 0) or 0) * salvo * 60.0 / cycle
        if gun_rate > 0:
            info["gun_gj_per_min"] = gun_rate
        info["hit_chance"] = 100 * max(
            (f["hit_probability"] for f in forecasts), default=0.0)

        # Enemy condition
        info["hull_percent"] = enemy.hull_integrity
        # Crew state as seen from outside (plume radiation, src/drive_plume.py):
        # reported like hull and PD - an incapacitated enemy neither maneuvers
        # nor fires and must not read as an intact threat.
        enemy_crew = _crew_state(enemy)
        if enemy_crew != "fit":
            info["crew_state"] = enemy_crew

        # Armor status
        if enemy.armor:
            enemy_nose = enemy.armor.get_section("nose")
            enemy_lateral = enemy.armor.get_section("lateral")
            enemy_tail = enemy.armor.get_section("tail")
            info["armor"] = {
                "nose_damage_pct": enemy_nose.damage_percent if enemy_nose else 0,
                "lateral_damage_pct": enemy_lateral.damage_percent if enemy_lateral else 0,
                "tail_damage_pct": enemy_tail.damage_percent if enemy_tail else 0,
            }
        else:
            info["armor"] = {}

        # Combat stats
        info["shots_fired"] = enemy.shots_fired
        info["hits_scored"] = enemy.hits_scored
        info["damage_dealt_gj"] = enemy.damage_dealt_gj
        info["damage_taken_gj"] = enemy.damage_taken_gj

        return info

    def _build_tactical_status(
        self,
        ship: Any,
        enemy: Optional[Any],
        simulation: Any,
    ) -> Dict[str, Any]:
        """Build tactical status dict with multi-ship support."""
        from ..physics import Vector3D
        import math

        status = {
            "sim_time": simulation.current_time,
            "ship_forward": {
                "x": ship.forward.x,
                "y": ship.forward.y,
                "z": ship.forward.z,
            },
            # Own ship combat stats
            "our_shots": ship.shots_fired,
            "our_hits": ship.hits_scored,
            "our_damage_dealt": ship.damage_dealt_gj,
            "our_damage_taken": ship.damage_taken_gj,
            # Multi-ship data
            "enemies": [],
            "friendlies": [],
            "primary_target_id": self.primary_target_id,
            "targeting_me": self.targeting_me,
            "incoming_projectiles": [],
        }

        # Get all ships
        all_enemies = simulation.get_enemy_ships(ship.ship_id)
        all_friendlies = simulation.get_friendly_ships(ship.ship_id) if hasattr(simulation, 'get_friendly_ships') else []

        # Build enemy info list with primary target first
        enemies_info = []
        for e in all_enemies:
            info = self._build_enemy_info(ship, e, simulation)
            info["is_primary_target"] = (e.ship_id == self.primary_target_id)
            info["has_us_targeted"] = (e.ship_id in self.targeting_me)
            enemies_info.append(info)

        # Sort: primary target first, then by distance
        enemies_info.sort(key=lambda x: (not x["is_primary_target"], x["distance_km"]))
        status["enemies"] = enemies_info

        # MY SHIP in the world frame: position and velocity are what
        # set_heading directions and admiral coordinates are expressed in.
        # Captains used to get neither, and copied absolute positions from
        # orders into set_heading (one corvette burned 144 deg off target).
        try:
            pos, vel = ship.position, ship.velocity
            own = {
                "ship_id": ship.ship_id,
                "position_km": {"x": pos.x / 1000, "y": pos.y / 1000, "z": pos.z / 1000},
                "velocity_kps": {"x": vel.x / 1000, "y": vel.y / 1000, "z": vel.z / 1000},
                "speed_kps": vel.magnitude / 1000,
            }
            try:
                own["engine_fraction"] = float(ship.get_effective_thrust_fraction())
                own["accel_g"] = (ship.kinematic_state.max_acceleration_ms2()
                                  * own["engine_fraction"] / 9.80665)
            except (AttributeError, TypeError, ValueError):
                pass
            if hasattr(simulation, "_estimate_turn_time"):
                try:
                    own["turn_90_s"] = simulation._estimate_turn_time(
                        ship, math.pi / 2, engines_on=True)
                    if own.get("engine_fraction", 1.0) <= 0.0:
                        own["turn_90_rcs_s"] = simulation._estimate_turn_time(
                            ship, math.pi / 2, engines_on=False)
                except (AttributeError, TypeError, ValueError):
                    pass
            status["own"] = own
        except AttributeError:
            pass

        # Friendlies: where, doing what, at whom, with how much PD - formation
        # defense is real only if the captain can see who covers whom.
        pd_range_km = None
        if self.config.fleet_data:
            pd_range_km = pd_doctrine_numbers(self.config.fleet_data)["range_km"]
        umbrella = []
        for f in all_friendlies:
            if f.ship_id == ship.ship_id:
                continue  # Skip self
            status["friendlies"].append(self._friendly_info(ship, f, simulation, all_enemies))
            info = status["friendlies"][-1]
            if (pd_range_km is not None and info.get("pd_operational")
                    and info["distance_km"] <= pd_range_km):
                umbrella.append((info["name"], info["pd_operational"]))
        own_pd_list = getattr(ship, 'point_defense', None)
        own_pd = [pd for pd in (own_pd_list if isinstance(own_pd_list, (list, tuple)) else [])
                  if getattr(pd, 'is_operational', True)]
        if pd_range_km is not None:
            status["pd_umbrella"] = {"own": len(own_pd), "allies": umbrella,
                                     "range_km": pd_range_km}

        # Legacy fields for backward compatibility (from primary target or first enemy)
        primary_enemy = None
        if self.primary_target_id:
            for e in all_enemies:
                if e.ship_id == self.primary_target_id:
                    primary_enemy = e
                    break
        if not primary_enemy and all_enemies:
            primary_enemy = all_enemies[0]

        if primary_enemy:
            rel_pos = primary_enemy.position - ship.position
            distance_m = rel_pos.magnitude
            distance_km = distance_m / 1000
            status["distance_km"] = distance_km
            status["relative_position"] = {
                "x": rel_pos.x / 1000,
                "y": rel_pos.y / 1000,
                "z": rel_pos.z / 1000,
            }
            rel_vel = primary_enemy.velocity - ship.velocity
            status["relative_velocity"] = {
                "x": rel_vel.x / 1000,
                "y": rel_vel.y / 1000,
                "z": rel_vel.z / 1000,
            }
            if distance_m > 0:
                status["closing_rate"] = -rel_pos.normalized().dot(rel_vel) / 1000
                direction_to_enemy = rel_pos.normalized()
                dot = ship.forward.dot(direction_to_enemy)
                dot = max(-1.0, min(1.0, dot))
                status["angle_to_enemy_deg"] = math.degrees(math.acos(dot))
            else:
                status["closing_rate"] = 0
                status["angle_to_enemy_deg"] = 0

            if distance_km <= 500:
                base_hit = max(0.05, 0.9 - (distance_km / 500) * 0.85)
            else:
                base_hit = 0.05
            status["our_hit_chance"] = base_hit * 100

            status["enemy_shots"] = primary_enemy.shots_fired
            status["enemy_hits"] = primary_enemy.hits_scored
            status["enemy_hull_percent"] = primary_enemy.hull_integrity

            if primary_enemy.armor:
                enemy_nose = primary_enemy.armor.get_section("nose")
                enemy_lateral = primary_enemy.armor.get_section("lateral")
                enemy_tail = primary_enemy.armor.get_section("tail")
                status["enemy_armor"] = {
                    "nose_damage_pct": enemy_nose.damage_percent if enemy_nose else 0,
                    "lateral_damage_pct": enemy_lateral.damage_percent if enemy_lateral else 0,
                    "tail_damage_pct": enemy_tail.damage_percent if enemy_tail else 0,
                }
            else:
                status["enemy_armor"] = {}
        else:
            # No enemies - set defaults
            status["distance_km"] = 1000
            status["closing_rate"] = 0
            status["relative_position"] = {"x": 0, "y": 0, "z": 0}
            status["relative_velocity"] = {"x": 0, "y": 0, "z": 0}
            status["angle_to_enemy_deg"] = 0
            status["our_hit_chance"] = 0
            status["enemy_shots"] = 0
            status["enemy_hits"] = 0
            status["enemy_hull_percent"] = 100
            status["enemy_armor"] = {}

        # Build incoming projectiles with source and bearing
        incoming_projectiles = []
        if hasattr(simulation, 'projectiles') and simulation.projectiles:
            for proj_flight in simulation.projectiles:
                # simulation.projectiles holds ProjectileInFlight wrappers, whose
                # target field is `target_ship_id` and whose kinematics live on
                # `.projectile`. Reading `.target_id` / `.position` off the wrapper
                # silently matched nothing, so INCOMING FIRE was empty in every
                # battle. Accept either shape so test doubles keep working.
                target_id = getattr(proj_flight, 'target_ship_id', None)
                if target_id is None:
                    target_id = getattr(proj_flight, 'target_id', None)
                if target_id != ship.ship_id:
                    continue

                proj = getattr(proj_flight, 'projectile', proj_flight)
                proj_pos = getattr(proj, 'position', None) or Vector3D(0, 0, 0)
                proj_vel = getattr(proj, 'velocity', None) or Vector3D(0, 0, 0)

                offset = ship.position - proj_pos
                dist_to_ship = offset.magnitude
                dist_km = dist_to_ship / 1000

                if dist_to_ship > 0:
                    to_ship = offset.normalized()
                    # The target is moving too - what matters is the CLOSING rate
                    # of the projectile relative to this ship, not the projectile's
                    # speed in the world frame. Ignoring own velocity made the ETA
                    # wrong by up to a factor of two in either direction.
                    approach_speed = (proj_vel - ship.velocity).dot(to_ship)
                else:
                    to_ship = Vector3D(1, 0, 0)
                    approach_speed = 0.0

                eta_s = dist_to_ship / approach_speed if approach_speed > 0 else 999

                weapon_type, energy_gj = self._identify_projectile(proj)

                # Get source ship name
                source_name = "Unknown"
                source_id = getattr(proj_flight, 'source_ship_id', None)
                if source_id:
                    source_ship = simulation.get_ship(source_id)
                    if source_ship:
                        source_name = getattr(source_ship, 'name', source_id)

                # Calculate bearing
                bearing = self._calculate_impact_bearing(ship, proj_pos, proj_vel)

                incoming_projectiles.append({
                    "weapon_type": weapon_type,
                    "energy_gj": energy_gj,
                    "source": source_name,
                    "distance_km": dist_km,
                    "eta_seconds": eta_s,
                    "closing_kps": approach_speed / 1000,
                    "bearing": bearing,
                })

        # Sort by ETA
        incoming_projectiles.sort(key=lambda p: p["eta_seconds"])
        status["incoming_projectiles"] = incoming_projectiles[:5]  # Limit to 5

        # Check for incoming torpedoes. GUIDED threats get the engine's own
        # threat evaluation (NEZ, projected impact energy, terminal flag) via
        # _gather_guided_torpedo_threats (read-only: latch_commit=False), plus
        # a PD triage: how many turrets a seeker kill needs before impact vs
        # how many this ship has. BLINDED torpedoes coasting at us are listed
        # too - they are ballistic and still hit a non-maneuvering ship.
        from ..torpedo import MIN_CLOSING_SPEED_KPS

        torpedo_threats = []
        _pd_list = getattr(ship, 'point_defense', None)
        if not isinstance(_pd_list, (list, tuple)):
            _pd_list = []
        own_pd = [pd for pd in _pd_list if getattr(pd, 'is_operational', True)]
        rep_laser = own_pd[0].laser if own_pd else None

        def _pd_triage(torp_flight, dist_km, closing_ms):
            # Turrets needed to seeker-kill this round (pd_turrets_needed: a
            # fuelled round floored at the guidance closure - the instantaneous
            # speed gave false "your PD can blind it" verdicts).
            return pd_turrets_needed(rep_laser, torp_flight, dist_km, closing_ms)


        gathered = None
        if hasattr(simulation, '_gather_guided_torpedo_threats'):
            try:
                gathered = simulation._gather_guided_torpedo_threats(
                    ship, latch_commit=False)
            except (TypeError, AttributeError):
                gathered = None

        if gathered is not None:
            for t in gathered:
                tf = t['torp_flight']
                closing_ms = (t['distance_m'] / t['t_go']
                              if t['t_go'] not in (0, float('inf')) else 0.0)
                source_id = getattr(tf, 'source_ship_id', 'Unknown')
                source_ship = simulation.get_ship(source_id) if source_id else None
                source_name = (ship_ref(getattr(source_ship, 'name', source_id), source_id)
                               if source_ship else source_id)
                torpedo_threats.append({
                    "distance_km": t['distance_m'] / 1000,
                    "closing_kps": closing_ms / 1000,
                    "eta_seconds": t['t_go'] if t['t_go'] != float('inf') else 999,
                    "source": source_name,
                    "est_impact_gj": t['ke_gj'],
                    "nez_inside": t['nez'].inside,
                    "terminal": t['terminal'],
                    "blinded": False,
                    "pd_turrets_needed": _pd_triage(
                        tf, t['distance_m'] / 1000, closing_ms),
                    # Turrets that BEAR on this round (weapon arcs: a turret
                    # masked by its own hull is no defence against it).
                    "own_pd_turrets": arcs_status.pd_turrets_bearing(
                        simulation, ship, tf.torpedo.position)[0],
                    # Allied turrets whose envelope the round's path to us
                    # crosses: their dwell stacks with ours (CP-13).
                    "allied_pd_turrets": self._allied_pd_on_path(
                        ship, tf.torpedo.position, all_friendlies, pd_range_km,
                        simulation),
                })

        # Blinded wrecks: only those on a COLLISION course with this ship, from
        # whichever side - the engine's own closest-approach filter, the same
        # one behind the threat count, so the count and the list agree.
        if hasattr(simulation, 'blinded_wreck_threats'):
            for w in simulation.blinded_wreck_threats(ship):
                tf = w['torp_flight']
                source_id = getattr(tf, 'source_ship_id', None)
                source_ship = simulation.get_ship(source_id) if source_id else None
                torpedo_threats.append({
                    "distance_km": w['distance_m'] / 1000,
                    "closing_kps": w['closing_ms'] / 1000,
                    "eta_seconds": w['tca_s'],
                    "source": (ship_ref(getattr(source_ship, 'name', source_id), source_id)
                               if source_ship else source_id),
                    "blinded": True,
                    "own_side": bool(source_ship is not None
                                     and source_ship.faction == ship.faction),
                    "miss_km": w['miss_m'] / 1000,
                    "est_impact_gj": w['ke_gj'],
                    # The engine strikes a ship when a wreck passes inside the
                    # radius of the hull's cross-section (largest: lateral).
                    "hit_radius_km": _strike_radius_km(ship),
                })
        elif hasattr(simulation, 'torpedoes') and simulation.torpedoes:
            for torp_flight in simulation.torpedoes:
                torp = torp_flight.torpedo
                is_blinded = getattr(torp_flight, 'is_disabled', False)
                if gathered is not None and not is_blinded:
                    continue  # live threats already covered above
                if not is_blinded and torp.target_id != ship.ship_id:
                    continue
                offset = ship.position - torp.position
                dist_m = offset.magnitude
                if dist_m > 0:
                    closing_ms = (torp.velocity - ship.velocity).dot(offset.normalized())
                else:
                    closing_ms = 0.0
                if is_blinded and (closing_ms <= 0 or dist_m > 500_000):
                    continue  # a receding or distant wreck is not a threat
                eta_s = dist_m / closing_ms if closing_ms > 0 else 999

                source_id = getattr(torp_flight, 'source_ship_id', None) or getattr(
                    torp, 'source_ship_id', 'Unknown')
                source_ship = simulation.get_ship(source_id) if source_id else None
                source_name = getattr(source_ship, 'name', source_id) if source_ship else source_id

                threat = {
                    "distance_km": dist_m / 1000,
                    "closing_kps": closing_ms / 1000,
                    "eta_seconds": eta_s,
                    "source": source_name,
                    "blinded": is_blinded,
                }
                if is_blinded:
                    specs = getattr(torp, 'specs', None)
                    if specs is not None and closing_ms > 0:
                        threat["est_impact_gj"] = (
                            0.5 * specs.penetrator_mass_kg * closing_ms ** 2 / 1e9
                        )
                torpedo_threats.append(threat)
        torpedo_threats.sort(key=lambda t: t["eta_seconds"])
        status["torpedo_threats"] = torpedo_threats
        # What each facing absorbs of rounds like the first live one (C7).
        live = [t for t in torpedo_threats if not t.get("blinded") and t.get("est_impact_gj")]
        armor = getattr(ship, "armor", None)
        if live and armor is not None and hasattr(armor, "get_section"):
            gj = float(live[0]["est_impact_gj"])
            faces = []
            for face in ("nose", "lateral", "tail"):
                sec = armor.get_section(face)
                if sec is not None:
                    faces.append((face, float(sec.thickness_cm), rounds_to_breach(sec, gj)))
            if faces and gj > 0:
                status["torpedo_armor"] = {"gj": gj, "faces": faces}

        # Add current configuration to status
        current_maneuver_info = None
        if ship.current_maneuver:
            maneuver = ship.current_maneuver
            maneuver_type = maneuver.maneuver_type.name if hasattr(maneuver, 'maneuver_type') else "UNKNOWN"
            throttle = maneuver.throttle if hasattr(maneuver, 'throttle') else 1.0
            current_maneuver_info = {
                "type": maneuver_type,
                "throttle": throttle,
                # When it was issued and how long it runs: a maneuver that
                # ends at this checkpoint must be renewed or the ship coasts.
                "start_time": getattr(maneuver, 'start_time', None),
                "duration": getattr(maneuver, 'duration', None),
            }
            # Add heading direction if it's a heading maneuver
            if hasattr(maneuver, 'heading_direction') and maneuver.heading_direction:
                current_maneuver_info["heading"] = maneuver.heading_direction
            if getattr(maneuver, "burn_mode", None):
                current_maneuver_info["burn_mode"] = maneuver.burn_mode

        status["current_config"] = {
            "primary_target": self.primary_target_id,
            "weapon_orders": self.current_weapon_orders.copy(),
            "current_maneuver": current_maneuver_info,
        }

        # Always include threat assessment so LLM can decide whether to evade
        if hasattr(simulation, '_get_evasion_status'):
            evasion_status = simulation._get_evasion_status(ship)
            status["evasion_status"] = evasion_status

        # Fire solutions this hull can act on, and who can hit it next.
        self._add_torpedo_solutions(status, ship, all_enemies, simulation)
        self._add_threats_to_me(status, ship, all_enemies, simulation)
        return status

    @staticmethod
    def _allied_pd_on_path(ship: Any, torp_pos: Any, friendlies: List[Any],
                           pd_range_km: Optional[float], simulation: Any = None) -> int:
        """Allied live PD turrets within PD range of the segment torpedo -> ship
        (with a simulation: those that bear on the torpedo, src/weapon_arcs.py)."""
        if pd_range_km is None:
            return 0
        a, b = torp_pos, ship.position
        ab = b - a
        L2 = ab.dot(ab)
        total = 0
        for f in friendlies:
            if f.ship_id == ship.ship_id:
                continue
            if simulation is not None:
                n = arcs_status.pd_turrets_bearing(simulation, f, torp_pos)[0]
            else:
                n = sum(1 for pd in (getattr(f, 'point_defense', None) or [])
                        if getattr(pd, 'is_operational', True))
            if not n:
                continue
            t = 0.0 if L2 <= 0 else max(0.0, min(1.0, (f.position - a).dot(ab) / L2))
            if (f.position - (a + ab * t)).magnitude <= pd_range_km * 1000.0:
                total += n
        return total

    def _friendly_info(self, ship: Any, f: Any, simulation: Any,
                       enemies: List[Any]) -> Dict[str, Any]:
        """One friendly as the FRIENDLIES block shows it."""
        rel_pos = f.position - ship.position
        distance_m = rel_pos.magnitude
        info: Dict[str, Any] = {
            "ship_id": f.ship_id,
            "name": getattr(f, 'name', f.ship_id),
            "ship_type": getattr(f, 'ship_type', None),
            "distance_km": distance_m / 1000,
            "hull_percent": f.hull_integrity,
            "relative_position": {"x": rel_pos.x / 1000, "y": rel_pos.y / 1000,
                                  "z": rel_pos.z / 1000},
        }
        if distance_m > 0:
            u = rel_pos.normalized()
            info["dir_to"] = {"x": u.x, "y": u.y, "z": u.z}
        try:
            info["rel_speed_kps"] = (f.velocity - ship.velocity).magnitude / 1000
        except AttributeError:
            pass
        m = getattr(f, 'current_maneuver', None)
        if m is not None and hasattr(m, 'maneuver_type'):
            info["maneuver"] = {"type": m.maneuver_type.name,
                                "throttle": getattr(m, 'throttle', 1.0),
                                "heading": getattr(m, 'heading_direction', None)}
        elif hasattr(f, 'current_maneuver'):
            info["maneuver"] = None
        tid = getattr(f, 'primary_target_id', None)
        if tid:
            tgt = simulation.get_ship(tid) if hasattr(simulation, 'get_ship') else None
            info["target_id"] = tid
            info["target_name"] = getattr(tgt, 'name', tid) if tgt else tid
        pd_list = getattr(f, 'point_defense', None)
        if isinstance(pd_list, (list, tuple)) and pd_list:
            info["pd_total"] = len(pd_list)
            info["pd_operational"] = sum(1 for pd in pd_list if getattr(pd, 'is_operational', True))
        self._add_friendly_torpedo_threat(info, f, simulation)
        if _has_launchers(f):
            remaining = getattr(f, 'torpedoes_remaining', None)
            if isinstance(remaining, (int, float)):
                info["torpedoes_remaining"] = int(remaining)
            in_flight = []
            for tf in getattr(simulation, 'torpedoes', None) or []:
                if tf.source_ship_id != f.ship_id or getattr(tf, 'is_disabled', False):
                    continue
                tgt = simulation.get_ship(tf.torpedo.target_id)
                if tgt is None:
                    continue
                off = tgt.position - tf.torpedo.position
                closing = -(off.normalized()).dot(tgt.velocity - tf.torpedo.velocity) \
                    if off.magnitude > 0 else 0.0
                in_flight.append(off.magnitude / closing if closing > 1.0 else None)
            if in_flight:
                info["rounds_in_flight"] = len(in_flight)
                etas = [e for e in in_flight if e is not None]
                if etas:
                    info["first_impact_s"] = min(etas)
        return info

    def _add_friendly_torpedo_threat(self, info: Dict[str, Any], f: Any, simulation: Any) -> None:
        """
        Live hostile torpedoes homing on friendly ``f`` (comms audit M5: a
        request for cover reaches the fleet a checkpoint late, the engine
        knows now): how many, the first impact, and whether the PD around it
        - its own turrets plus allies within PD range - can blind them all.
        """
        from .fleet_comms import torpedo_eta
        live = [tf for tf in getattr(simulation, 'torpedoes', None) or []
                if not getattr(tf, 'is_disabled', False)
                and getattr(getattr(tf, 'torpedo', None), 'target_id', None) == f.ship_id]
        if not live:
            return
        info["torps_inbound"] = len(live)
        etas = [e for e in (torpedo_eta(tf, f) for tf in live) if e is not None]
        if etas:
            info["torps_first_s"] = min(etas)
        lasers = [pd for pd in (getattr(f, 'point_defense', None) or [])
                  if getattr(pd, 'is_operational', True)]
        pd_range_km = (pd_doctrine_numbers(self.config.fleet_data)["range_km"]
                       if self.config.fleet_data else None)
        rep = getattr(lasers[0], 'laser', None) if lasers else None
        if rep is None or pd_range_km is None:
            return
        needs = []
        for tf in live:
            off = f.position - tf.torpedo.position
            dist = off.magnitude
            closing = (tf.torpedo.velocity - f.velocity).dot(off.normalized()) if dist > 0 else 0.0
            n = pd_turrets_needed(rep, tf, dist / 1000.0, closing)
            if n is not None:
                needs.append(n)
        if not needs:
            return
        turrets = len(lasers)
        for ally in (simulation.get_friendly_ships(f.ship_id)
                     if hasattr(simulation, 'get_friendly_ships') else []):
            if ally.ship_id == f.ship_id or (ally.position - f.position).magnitude > pd_range_km * 1000.0:
                continue
            turrets += sum(1 for pd in (getattr(ally, 'point_defense', None) or [])
                           if getattr(pd, 'is_operational', True))
        per_round = max(1, min(needs))
        info["torps_pd"] = {"turrets": turrets, "per_round": per_round,
                            "can_blind": min(len(live), turrets // per_round)}

    def _ordered_targets_line(self, simulation: Any, ship: Any,
                              friendlies: List[Dict[str, Any]]) -> Optional[str]:
        """
        Who the admiral ordered onto which target this checkpoint (comms
        audit M2: 12 of 25 target deviations joined the fleet's majority
        target - captains never saw the split). Shown only when the orders
        split the fleet or some ship is ordered off the target it engages
        now (FRIENDLIES shows the current ones).
        """
        from .fleet_comms import primary_order
        orders = getattr(self, "fleet_orders", None) or {}
        if not orders:
            return None
        enemies = simulation.get_enemy_ships(ship.ship_id)
        current = {f["ship_id"]: f.get("target_id") for f in friendlies}
        current[ship.ship_id] = self.primary_target_id
        names = {f["ship_id"]: f.get("name") or f["ship_id"] for f in friendlies}
        names[ship.ship_id] = "you"
        by_target: Dict[str, List[str]] = {}
        differs = False
        for sid, ship_orders in orders.items():
            if sid not in current:
                continue
            order = primary_order(ship_orders)
            raw = getattr(order, "torpedo_target", None) or getattr(order, "suggested_target", None)
            if not raw:
                continue
            target, _ = self._resolve_ship(raw, enemies)
            if target is None:
                continue
            now_on = current.get(sid)
            differs = differs or (now_on is not None and now_on != target.ship_id)
            label = ship_ref(getattr(target, "name", target.ship_id), target.ship_id)
            by_target.setdefault(label, []).append(names[sid])
        # One target for the whole fleet that everyone already engages: nothing
        # the FRIENDLIES grouping does not show.
        if not by_target or not (differs or len(by_target) > 1):
            return None
        return "  ORDERED TARGETS (this checkpoint): " + "; ".join(
            f"{t} <- {', '.join(sorted(s, key=lambda n: n != 'you'))}" for t, s in by_target.items())

    def _add_torpedo_solutions(self, status: Dict[str, Any], ship: Any,
                               enemies: List[Any], simulation: Any) -> None:
        """
        Flown torpedo solutions for the nearest contacts (torpedo hulls only):
        TOF, impact energy, PD cover, friendly rounds inbound and a verdict.
        """
        if not self.config.has_torpedoes or not self.config.fleet_data or not enemies:
            return
        remaining = getattr(ship, "torpedoes_remaining", None)
        if isinstance(remaining, (int, float)) and remaining <= 0:
            return  # magazine empty: no launch to plan
        infos = {e["ship_id"]: e for e in status.get("enemies", [])}
        nearest = sorted(enemies, key=lambda e: (e.position - ship.position).magnitude)
        for e in nearest[:MAX_TORPEDO_SOLUTIONS]:
            sol = self._torpedo_solution(simulation, ship, e)
            if sol is not None and e.ship_id in infos:
                infos[e.ship_id]["torpedo_solution"] = sol.summary()
                infos[e.ship_id]["torpedo_verdict"] = sol.verdict

    def _add_threats_to_me(self, status: Dict[str, Any], ship: Any,
                           enemies: List[Any], simulation: Any) -> None:
        """
        Enemy torpedo hulls that have this ship targeted (and when a launch
        made now would land: a flown shadow round), and enemy guns on it.
        """
        targeting = set(self.targeting_me or [])
        fleet = self.config.fleet_data
        hulls, guns = [], []
        from .fire_solutions import fly_torpedo
        evading = bool(ship.current_maneuver is not None
                       and getattr(ship.current_maneuver.maneuver_type, 'name', '') == 'EVASIVE')
        window_s = getattr(simulation, "decision_interval", 30.0)
        for e in sorted(enemies, key=lambda x: (x.position - ship.position).magnitude):
            if e.ship_id not in targeting:
                continue
            rng_km = (e.position - ship.position).magnitude / 1000
            remaining = getattr(e, 'torpedoes_remaining', 0)
            remaining = remaining if isinstance(remaining, (int, float)) else 0
            launchers = getattr(e, 'ready_torpedo_launchers', None)
            launchers = launchers if isinstance(launchers, (list, tuple)) else []
            if launchers and remaining > 0 and len(hulls) < MAX_THREAT_HULL_SOLUTIONS:
                key = ("threat", round(float(simulation.current_time), 3), e.ship_id, ship.ship_id)
                shot = self._solution_cache.get(key)
                if key not in self._solution_cache and fleet:
                    try:
                        shot = fly_torpedo(simulation, e, ship, fleet, target_evades=evading)
                    except Exception:  # noqa: BLE001 - advisory only
                        shot = None
                    self._solution_cache[key] = shot
                hulls.append({"ship_id": e.ship_id, "name": getattr(e, 'name', e.ship_id),
                              "tubes": len(launchers), "rounds": int(remaining),
                              "range_km": rng_km,
                              "launch_tof_s": shot.tof_s if shot is not None and shot.hits else None})
            best, shots = 0.0, 0
            to_me = ship.position - e.position
            if to_me.magnitude <= 0:
                continue
            e_weapons = getattr(e, 'weapons', None)
            for ws in (e_weapons.values() if isinstance(e_weapons, dict) else ()):
                w = getattr(ws, 'weapon', None)
                if (w is None or w.is_missile or w.muzzle_velocity_kps <= 0
                        or not getattr(ws, 'is_operational', True)):
                    continue
                try:
                    # His gate's own number against us - our dodge included.
                    sol = simulation.gun_firing_solution(e, ship, ws)
                except (AttributeError, TypeError):
                    continue
                if not sol.can_fire or not ws.is_target_in_arc(e.forward, to_me.normalized()):
                    continue
                best = max(best, sol.hit_probability)
                shots += ws.shots_in_window(window_s)
            if shots:
                guns.append({"ship_id": e.ship_id, "name": getattr(e, 'name', e.ship_id),
                             "range_km": rng_km, "p_hit": best, "shots": shots})
        if hulls:
            status["torpedo_hulls_on_me"] = hulls
        if guns:
            status["guns_on_me"] = guns


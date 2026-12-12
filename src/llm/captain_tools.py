"""Tool execution and inbox handlers for LLMCaptain."""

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




class _CaptainToolsMixin:
    @tool_evidence
    def _execute_tool(
        self,
        tool_call: ToolCall,
        simulation: Any,
        ship_id: str,
    ) -> Optional[Any]:
        """
        Execute a tool call and return the resulting command.

        Args:
            tool_call: Tool call from LLM
            simulation: Combat simulation
            ship_id: This ship's ID

        Returns:
            Command object or None
        """
        name = tool_call.name
        args = tool_call.arguments
        if not isinstance(args, dict):
            args = {}
        if name in ACTION_REASON_TOOLS and self.has_admiral and args.get("reason"):
            # Filed as the reason on this checkpoint's report (battle_runner
            # _build_captain_report) when no report_to_admiral was made.
            reason = clip(args.get("reason"), REPORT_REASON_CHARS)
            if reason:
                self.call_reasons.append(f"{name}: {reason}")

        if name == "set_maneuver":
            from ..simulation import Maneuver, ManeuverType
            from .maneuver_orders import (
                ManeuverArgError, enum_token, maneuver_extras, resolve_ship, ship_choices)
            try:
                # Map LLM-friendly names to actual enum values ('"padlock"'
                # and ' Evade' included: quotes, case, whitespace tolerated).
                maneuver_name = enum_token(args["maneuver_type"]).upper().replace(" ", "_")
                if maneuver_name == "EVADE":
                    maneuver_name = "EVASIVE"  # LLM uses EVADE, enum uses EVASIVE
                maneuver_type = ManeuverType[maneuver_name]
                throttle = self._throttle_arg(args, "set_maneuver")
            except (KeyError, ValueError) as e:
                self._record_tool_error(
                    f"set_maneuver: invalid maneuver_type {args.get('maneuver_type')!r} ({e}). "
                    f"Valid values: {', '.join(m.name for m in ManeuverType)}"
                )
                return None

            # INTERCEPT / PADLOCK / HOLD_RANGE fly relative to a ship: the
            # one named in target_id (one call instead of set_primary_target
            # first - and it leaves the gun target alone), else the primary
            # target, else the first enemy.
            target_id = None
            if maneuver_type in (ManeuverType.INTERCEPT, ManeuverType.PADLOCK,
                                 ManeuverType.HOLD_RANGE):
                ref = args.get("target_id")
                if ref is not None and str(ref).strip():
                    target = resolve_ship(simulation, ship_id, ref)
                    if target is None:
                        self._record_tool_error(
                            f"set_maneuver: no live ship named {ref!r} for target_id. "
                            f"Ships: {ship_choices(simulation, ship_id)}")
                        return None
                    target_id = target.ship_id
                elif self.primary_target_id:
                    target_id = self.primary_target_id
                else:
                    enemies = simulation.get_enemy_ships(ship_id)
                    target_id = enemies[0].ship_id if enemies else None

            # Optional parameters (standoff, arrival speed, hold range, evade):
            # none given -> exactly the maneuver this tool always built.
            extras: Dict[str, Any] = {}
            # An unreadable evade must not cost the maneuver: fly it without
            # the overlay and say so (a '"dodge"' once dropped whole calls).
            margs = self._without_bad_evade(args, "set_maneuver", maneuver_type.name)
            if maneuver_type in (ManeuverType.HOLD_RANGE, ManeuverType.EVASIVE) or any(
                    margs.get(k) not in (None, "") for k in
                    ("standoff_km", "arrival_closing_kps", "range_km", "evade", "burn_mode")):
                try:
                    extras, notes = maneuver_extras(simulation, ship_id, maneuver_type,
                                                    margs, target_id)
                except ManeuverArgError as e:
                    self._record_tool_error(f"set_maneuver: {e}")
                    return None
                for note in notes:
                    self._record_tool_note(f"set_maneuver {maneuver_type.name}: {note}")

            return Maneuver(
                maneuver_type=maneuver_type,
                target_id=target_id,
                start_time=simulation.current_time,
                duration=getattr(simulation, "decision_interval", 30.0),
                throttle=throttle,
                **extras,
            )

        elif name == "set_primary_target":
            # Set the primary target for this captain: by id, exact name, bare
            # name or a UNIQUE partial match (names repeat across fleets, so
            # "first substring wins" could silently pick the wrong ship).
            target_ref = args.get("target_id") or args.get("target_name", "")
            enemies = simulation.get_enemy_ships(ship_id)
            # The captain-side field alone is not enough: the Admiral's per-ship
            # snapshot (current_target / targeted_by) reads ship.primary_target_id,
            # which is only written by a 'set_target' command. Returning the command
            # as well as setting the local field keeps the two in sync.
            enemy, candidates = self._resolve_ship(target_ref, enemies)
            if enemy is not None:
                self.primary_target_id = enemy.ship_id
                return {"type": "set_target", "target_id": enemy.ship_id}
            if candidates:
                self._record_tool_error(
                    f"set_primary_target: '{target_ref}' is ambiguous - "
                    + ", ".join(ship_ref(getattr(c, 'name', c.ship_id), c.ship_id) for c in candidates)
                    + ". Pass target_id."
                )
                return None
            valid = ", ".join(ship_ref(getattr(e, 'name', e.ship_id), e.ship_id)
                              for e in enemies) or "(none)"
            self._record_tool_error(
                f"set_primary_target: no enemy named '{target_ref}'. Valid targets: {valid}"
            )
            return None

        elif name == "set_heading":
            # Set a course in a specific 3D direction - or toward a position /
            # a ship's current bearing (toward_point / toward_ship).
            from ..simulation import Maneuver, ManeuverType
            from .maneuver_orders import (
                ManeuverArgError, burn_options, heading_target, parse_evade, position_like_direction_note,
                usable_direction)
            throttle = self._throttle_arg(args, "set_heading")
            extras: Dict[str, Any] = {}
            hargs = self._without_bad_evade(args, "set_heading", "heading")
            try:
                extras.update(burn_options("HEADING", hargs))
                live, notes = heading_target(simulation, ship_id, hargs)
                if hargs.get("evade") not in (None, ""):
                    evade = parse_evade(hargs.get("evade"))
                    if evade is not None:
                        extras["evade"] = evade
            except ManeuverArgError as e:
                self._record_tool_error(f"set_heading: {e}")
                return None
            for note in notes:
                self._record_tool_note(f"set_heading: {note}")
            if live is not None:
                extras.update(live)
                direction = extras.pop("heading_direction", None)
            else:
                direction = args.get("direction")
                if not usable_direction(direction):
                    # No silent default: a call without a usable direction
                    # used to burn along world +X.
                    self._record_tool_error(
                        f"set_heading: needs direction {{x, y, z}} (a world-frame direction, "
                        f"not all zero), toward_point {{x, y, z}} km or toward_ship - got "
                        f"direction={direction!r}")
                    return None
                # A position pasted from the orders is still flown as the
                # direction it literally is - but say so (CP-03).
                if isinstance(direction, dict) and (self.admiral_orders or self.fleet_directive):
                    texts = [getattr(o, "order_text", "") or "" for o in self.admiral_orders or []]
                    texts.append(self.fleet_directive or "")
                    note = position_like_direction_note(
                        direction, simulation.get_ship(ship_id), texts)
                    if note:
                        self._record_tool_note(note)

            return Maneuver(
                maneuver_type=ManeuverType.HEADING,
                target_id=None,
                start_time=simulation.current_time,
                duration=getattr(simulation, "decision_interval", 30.0),
                throttle=throttle,
                heading_direction=direction,
                **extras,
            )

        elif name == "set_weapons_order":
            from ..firecontrol import WeaponsCommand, WeaponsOrder

            # Persistent gun orders follow the ship's live primary target.
            # Capturing an id here made later target changes ineffective.
            target_id = None

            orders = []

            # The tool schema advertises "spinal_mode" / "turret_mode" (tools.py),
            # but weapon groups are named spinal / coilguns / heavy_coilguns. Without
            # this aliasing every turret order the model issues matches no group and
            # is silently dropped.
            def _arg_for(group: str, suffix: str):
                direct = args.get(f"{group}_{suffix}")
                if direct is not None:
                    return direct, f"{group}_{suffix}"
                alias = "spinal" if group == "spinal" else "turret"
                return args.get(f"{alias}_{suffix}"), f"{alias}_{suffix}"

            from .maneuver_orders import enum_token

            def _number(value: Any, field: str, default: float) -> float:
                if value is None or (isinstance(value, (int, float)) and not isinstance(value, bool)):
                    return default if value is None else value
                try:
                    return float(enum_token(value).rstrip("%").strip())
                except (TypeError, ValueError):
                    self._record_tool_error(f"set_weapons_order: {field} {value!r} is not a "
                                            f"number - used the default {default:g}")
                    return default

            # Process each weapon group dynamically
            modes_given = False
            for group_name, slots in self.weapon_groups.items():
                mode, field = _arg_for(group_name, "mode")
                if mode:
                    modes_given = True
                    # Quotes / case / spaces tolerated; an unknown mode used to
                    # become FIRE_WHEN_OPTIMAL silently ('"HOLD_FIRE"' fired).
                    token = enum_token(mode).upper().replace(" ", "_")
                    try:
                        command = WeaponsCommand[token]
                    except KeyError:
                        self._record_tool_error(
                            f"set_weapons_order: {field} {mode!r} is not one of "
                            f"{', '.join(c.name for c in WeaponsCommand)} - {group_name} keep "
                            f"their previous order; the rest of the call was applied")
                        continue
                    mode = command.name

                    min_prob, field = _arg_for(group_name, "min_probability")
                    min_prob = _number(min_prob, field, 0.3)
                    max_range, field = _arg_for(group_name, "max_range_km")
                    max_range = _number(max_range, field, 500.0)

                    # Create order for each weapon in this group
                    for slot in slots:
                        orders.append(WeaponsOrder(
                            command=command,
                            weapon_slot=slot,
                            target_id=target_id,
                            min_hit_probability=min_prob,
                            max_range_km=max_range,
                        ))

                    # Track current weapon orders (use group name for display)
                    self.current_weapon_orders[group_name] = mode

            # If no specific modes set, default all groups to FIRE_WHEN_OPTIMAL
            # (not when the modes given were all unreadable: those groups keep
            # their orders, and the error says so).
            if not orders and self.weapon_groups and not modes_given:
                for group_name, slots in self.weapon_groups.items():
                    for slot in slots:
                        orders.append(WeaponsOrder(
                            command=WeaponsCommand.FIRE_WHEN_OPTIMAL,
                            weapon_slot=slot,
                            target_id=target_id,
                            min_hit_probability=0.3,
                        ))
                    self.current_weapon_orders[group_name] = "FIRE_WHEN_OPTIMAL"

            return {
                "type": "weapons_orders",
                "orders": orders,
                "default_target_id": self.primary_target_id or next(
                    (e.ship_id for e in simulation.get_enemy_ships(ship_id)), None),
            }

        elif name == "launch_torpedo":
            enemies = simulation.get_enemy_ships(ship_id)
            if not enemies:
                self._record_tool_error("launch_torpedo: no enemy ships to target")
                return None
            # Honour the designated primary target. Firing at enemies[0] meant a
            # torpedo - the scarcest munition on the ship - could be spent on a
            # ship the captain had explicitly declined to engage.
            target_id = None
            explicit = args.get("target_name")
            if explicit:
                enemy, candidates = self._resolve_ship(explicit, enemies)
                if enemy is not None:
                    target_id = enemy.ship_id
                else:
                    which = (" is ambiguous (" + ", ".join(
                        ship_ref(getattr(c, 'name', c.ship_id), c.ship_id) for c in candidates)
                        + ")") if candidates else " matches no enemy"
                    self._record_tool_error(
                        f"launch_torpedo: '{explicit}'{which}; using primary target"
                    )
            if target_id is None and self.primary_target_id:
                if any(e.ship_id == self.primary_target_id for e in enemies):
                    target_id = self.primary_target_id
            # Explicit target_id from the schema wins over the legacy target_name.
            requested_id = args.get("target_id")
            if requested_id:
                from .maneuver_orders import enum_token
                requested_id = enum_token(requested_id)
                # A name in target_id ("OCS Lancer-2") resolves like target_name.
                named, _ = self._resolve_ship(requested_id, enemies)
                if named is not None:
                    requested_id = named.ship_id
                if any(e.ship_id == requested_id for e in enemies):
                    target_id = requested_id
                else:
                    valid = ", ".join(e.ship_id for e in enemies)
                    self._record_tool_error(
                        f"launch_torpedo: unknown target_id '{requested_id}'. Valid: {valid}"
                    )
            if target_id is None and self.primary_target_id:
                if any(e.ship_id == self.primary_target_id for e in enemies):
                    target_id = self.primary_target_id
            if target_id is None:
                # Nearest contact (the enemy list's order is arbitrary).
                try:
                    me = simulation.get_ship(ship_id)
                    target_id = min(enemies, key=lambda e: (e.position - me.position).magnitude).ship_id
                except (AttributeError, TypeError):
                    target_id = enemies[0].ship_id

            # Reserve only rounds that can leave a tube before the next decision.
            try:
                count = int(args.get("count", 1))
            except (TypeError, ValueError):
                count = 1
            max_salvo = self._max_torpedo_salvo(ship_id, simulation)
            if count > max_salvo:
                self._record_tool_error(
                    f"launch_torpedo: requested {count}, launcher can fire {max_salvo} "
                    f"this decision (12s reload, magazine limits)"
                )
            count = max(1, min(count, max_salvo)) if max_salvo > 0 else 0
            if count == 0:
                self._record_tool_error(
                    "launch_torpedo: magazine empty or launcher still reloading"
                )
                return None

            # Feasibility: fly the round on the engine shadow first. A launch
            # that misses even if the target holds course while it OPENS range
            # is refused (19 of 49 rounds in one battle went at receding
            # targets for 0 GJ); every other doubtful verdict is accepted with
            # the warning as the tool's answer (shown next turn).
            if not self._torpedo_feasible(simulation, ship_id, target_id, count, args):
                return None

            # Launch profile: the call's, else the admiral's salvo order's.
            from ..torpedo import normalize_torpedo_profile
            profile = args.get("profile")
            if not profile:
                profile = next((getattr(o, "torpedo_profile", None)
                                for o in (self.admiral_orders or [])
                                if getattr(o, "torpedo_profile", None)), None)
            launch = {"type": "launch_torpedo", "target_id": target_id,
                      "queue_if_reloading": True}
            if profile:
                launch["profile"] = normalize_torpedo_profile(profile)
            return [dict(launch) for _ in range(count)]

        elif name == "set_radiators":
            return radiator_command_from_args(args)

        elif name == "send_message":
            # Enemy/open channel. Queued in the outbox; the runner routes it
            # (faction-checked) after the decision. Several per decision are
            # kept - the old single slot silently dropped all but the last.
            text = clip(args.get("message"), SIGNAL_TEXT_CHARS)
            if not text:
                return None
            sent = sum(1 for m in self.outbox if m["tool"] == "send_message")
            if sent >= MAX_ENEMY_MESSAGES_PER_DECISION:
                self._record_tool_error(
                    f"send_message: only {MAX_ENEMY_MESSAGES_PER_DECISION} transmissions per "
                    "decision - this one was not sent")
                return None
            recipient = str(args.get("recipient") or "ALL_ENEMIES").strip().upper()
            target_ship = args.get("target_ship")
            self.outbox.append({
                "tool": "send_message",
                "to": target_ship if recipient == "SPECIFIC" and target_ship else recipient,
                "recipient": recipient,
                "target_ship": target_ship,
                "kind": "FREE",
                "text": text,
            })
            return None

        elif name == "fleet_signal":
            signal, errors = normalize_signal(args)
            for error in errors:
                self._record_tool_error(error)
            if signal is None:
                return None
            sent = sum(1 for m in self.outbox if m["tool"] == "fleet_signal")
            if sent >= MAX_FLEET_SIGNALS_PER_DECISION:
                self._record_tool_error(
                    f"fleet_signal: only {MAX_FLEET_SIGNALS_PER_DECISION} signals per decision - "
                    f"this {signal['kind']} was not sent")
                return None
            self.outbox.append({"tool": "fleet_signal", **signal})
            return None

        elif name == "log_note":
            note = str(args.get("note", "")).strip()
            if not note:
                return None
            # Bound both dimensions: entry length and entry count. The tool
            # advertises ~250 chars; hard-cut a little above that so a verbose
            # model degrades gracefully instead of flooding its own prompt.
            if len(note) > self.MAX_LOG_NOTE_CHARS:
                note = note[:self.MAX_LOG_NOTE_CHARS] + "..."
            self.captain_log.append({
                "time": simulation.current_time,
                "note": note,
            })
            del self.captain_log[:-self.MAX_LOG_ENTRIES]
            return None

        elif name == "surrender":
            self.has_surrendered = True
            reason = (args or {}).get("reason") if isinstance(args, dict) else None
            self.surrender_reason = str(reason) if reason else None
            return None

        elif name == "propose_draw":
            self.has_proposed_draw = True
            self.has_retracted_draw = False  # Clear retraction if re-proposing
            return None

        elif name == "retract_draw":
            if self.has_proposed_draw:
                self.has_retracted_draw = True
                self.has_proposed_draw = False
            return None

        elif name == "discuss_with_admiral":
            # Captain wants to discuss with Admiral
            if not self.has_admiral:
                self._record_tool_error(
                    "discuss_with_admiral: you have no Admiral - you are an independent command."
                )
                return None

            if self.discussion_exchanges >= self.max_discussion_exchanges:
                self._record_tool_error(
                    f"discuss_with_admiral: you have used all "
                    f"{self.max_discussion_exchanges} discussion exchanges this checkpoint. "
                    "Issue tactical orders instead."
                )
                return {
                    "type": "discussion_limit_reached",
                    "message": f"You have already used your {self.max_discussion_exchanges} discussion exchanges with the Admiral this checkpoint."
                }

            question = args.get("question", "")
            if not question:
                return None

            self.discussion_exchanges += 1
            # Return a marker for battle_runner to handle
            # The battle_runner will call Admiral.respond_to_captain() and inject the response
            return {
                "type": "discuss_with_admiral",
                "question": question,
                "exchange_number": self.discussion_exchanges,
            }

        elif name in ("report_to_admiral", "respond_to_orders"):
            # Captain -> Admiral. respond_to_orders is the legacy alias (old
            # prompts, recorded tool calls); its args map onto the report.
            if not self.has_admiral:
                self._record_tool_error(
                    f"{name}: you have no Admiral - you are an independent command.")
                return None
            report, errors = normalize_report(args, legacy=(name == "respond_to_orders"))
            for error in errors:
                self._record_tool_error(error)
            report["tool"] = name
            # Legacy keys, for anything still reading the old response shape.
            report["type"] = "ACKNOWLEDGE" if report["status"] == "ACK" else report["status"]
            report["deviation_reason"] = report["reason"]
            report["acknowledgment_note"] = report["intent"]
            self.order_response = report
            text = report["reason"] or report["intent"] or "Orders received, executing."
            print(f"  [{report['status']}] {self.name}: {text}")
            return None  # No command: the runner files it for the Admiral

        else:
            self._record_tool_error(f"unknown tool {name!r} - it was ignored.")
            return None

    def get_pending_message(self) -> Optional[Dict[str, Any]]:
        """
        Pop the next outgoing enemy-channel message (1v1 duel path).

        Returns:
            Dict with 'content', 'recipient', 'target_ship' keys, or None
        """
        msg = self.pending_message
        self.pending_message = None
        if isinstance(msg, str):  # legacy string format
            return {"content": msg, "recipient": "ALL_ENEMIES", "target_ship": None}
        if msg:
            return msg
        for i, entry in enumerate(self.outbox):
            if entry.get("tool") == "send_message":
                del self.outbox[i]
                self._record_sent_message(entry["text"], self._last_decision_time())
                return {"content": entry["text"], "recipient": entry.get("recipient", "ALL_ENEMIES"),
                        "target_ship": entry.get("target_ship")}
        return None

    def _last_decision_time(self) -> float:
        return self.decision_history[-1]["time"] if self.decision_history else 0.0

    def note_sent(self, text: str, time: float, to: str) -> None:
        """
        Log a message the runner actually transmitted (COMMUNICATION LOG).

        `to` (recipient and signal kind, e.g. "ALL [TARGET_CLAIM]") leads the
        logged text: the log entry has no recipient field, and "I claimed
        Lancer to my fleet" must not read like a taunt sent to the enemy.
        """
        self._record_sent_message(f"-> {to}: {text}", time)

    def drain_outbox(self) -> List[Dict[str, Any]]:
        """
        Take every message composed this checkpoint (fleet battles).

        Entries: {tool: 'fleet_signal'|'send_message', to, kind, text, ...}.
        A legacy `pending_message` dict (set directly by older callers) is
        drained too, as a send_message.
        """
        out = list(self.outbox)
        self.outbox = []
        legacy = self.pending_message
        self.pending_message = None
        if isinstance(legacy, str):
            legacy = {"content": legacy, "recipient": "ALL_ENEMIES", "target_ship": None}
        if isinstance(legacy, dict) and legacy.get("content"):
            recipient = str(legacy.get("recipient") or "ALL_ENEMIES").upper()
            target = legacy.get("target_ship")
            out.append({"tool": "send_message", "kind": "FREE", "text": str(legacy["content"]),
                        "recipient": recipient, "target_ship": target,
                        "to": target if recipient == "SPECIFIC" and target else recipient})
        return out

    def take_comms_pass(self) -> Dict[str, Any]:
        """
        Detach this decision pass's outbox and report (discussion re-decide).

        The runner may re-run decide() in one checkpoint (after an Admiral
        discussion); the re-run executes the comms tools again. The runner
        detaches the superseded pass's comms here and hands them back to
        `restore_comms_pass`, which keeps whatever the re-run did not replace.
        """
        taken = {"outbox": self.outbox, "report": self.order_response,
                 "reasons": list(getattr(self, "call_reasons", []) or [])}
        self.outbox = []
        self.order_response = None
        self.call_reasons = []
        return taken

    def restore_comms_pass(self, earlier: Dict[str, Any]) -> None:
        """Fall back to an earlier pass's outbox/report where the re-run sent none."""
        if not self.outbox:
            self.outbox = list(earlier.get("outbox") or [])
        if self.order_response is None:
            self.order_response = earlier.get("report")
        if not getattr(self, "call_reasons", None):
            self.call_reasons = list(earlier.get("reasons") or [])

    def receive_inbox(self, items: List[Dict[str, Any]], delivered_t: float) -> None:
        """
        This checkpoint's fleet comms (replaces the previous checkpoint's).

        Data only: the captain prompt renders the inbox (FLEET NET / ENEMY
        TRANSMISSIONS) and copies it into the COMMUNICATION LOG history,
        de-duplicated by msg_id - logging it here as well would log every
        message twice.
        """
        self.inbox = list(items)
        self.inbox_delivered_t = delivered_t

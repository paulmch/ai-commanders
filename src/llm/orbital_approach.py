"""
Pre-Battle Reactive Orbital Approach Phase & Orbital Relay Objective.

A strategic approach in simultaneous admiral turns before the 3D tactical
battle begins (T+0):
  - Fleets start on a converging orbital intercept (default 6,850 km apart,
    7.0 km/s nominal closure) centred on an Orbital Relay Objective and fly
    300 s turns until they make contact, at most six.
  - Each admiral partitions their fleet into 1 or 2 task groups (Main Line +
    optional Fast Flankers; an LLM admiral may pick the second group's ships
    with its turn-1 orders) and issues per-turn burn vectors (accel_g,
    fixed-frame direction, burn_s) plus radiator posture (extended / partial /
    retracted / auto, with an optional mid-turn switch_at_s).
  - Real ThermalSystem physics run every 1 s tick, including 30 s linear
    radiator travel, 50% partial cooling, 90% gun-hold, and 100% forced
    auto-extend.
  - Between turns, admirals receive timestamped enemy tracks, turn-integrated
    torch plume history (preventing 299 s burn / 1 s coast spoofing), visible
    IR radiator posture (hiding exact enemy internal heat), and friendly
    thermal/arrival forecasts.
  - Handoff to the unified 3D tactical battle triggers via swept inter-tick
    contact detection at the earlier of:
      (a) >50% of either fleet's operational draft points closing inside the
          speed-scaled handoff range (550..950 km),
      (b) any opposing pair closing inside hard close-contact range (350 km) or
          coming within 75 s of a pass (a group sent ahead fast gets the same
          time to fire as a whole fleet), or
      (c) the end of the last approach turn (default 1,800 s).
    All ships enter the single 3D tactical battle at their exact physical
    positions, velocities, heat levels, and radiator travel states. The battle
    lasts ``tactical_window_s`` from that moment, whenever it is, and the relay
    scores during its last minutes (OrbitalObjective).
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from ..physics import Vector3D
from ..thermal import (
    RADIATOR_PARTIAL_EXTENSION,
    RADIATOR_TRANSITION_TIME_S,
    ThermalSystem,
)
from .call_policy import call_meta, reask_overrides
from .client import LLMCallError
from .fleet_config import FleetDefinition, ShipConfig
from .fleet_draft import SHIP_POINT_COSTS

G_STANDARD = 9.81

# Default orbital approach geometry: 900 s at 7 km/s closes 6,300 km from 6,850 km
# to the 550 km tactical handoff (1 opening order + 2 reactions). Fleets that brake
# on the way take longer; the turns go on until they meet, so that no battle turn is
# spent (and paid for) flying towards an enemy who is still out of reach.
DEFAULT_APPROACH_DISTANCE_KM = 6850.0
DEFAULT_NOMINAL_CLOSING_KPS = 7.0
DEFAULT_APPROACH_TURNS = 6
DEFAULT_APPROACH_TURN_S = 300.0
DEFAULT_BASE_HANDOFF_KM = 550.0
DEFAULT_HARD_CONTACT_KM = 350.0
DEFAULT_MAX_HANDOFF_KM = 950.0
DEFAULT_HANDOFF_LEAD_S = 75.0  # Ensures >= ~2.5 x 30 s checkpoints even at 12 km/s

# Orbital Relay Objective defaults
DEFAULT_RELAY_RADIUS_KM = 250.0
DEFAULT_RELAY_SCORING_WINDOW_S = 360.0
# Only a ship that holds the relay scores: faster than this relative to it is a
# fly-by. Without the limit both sides timed one pass for the scoring window. Ships
# that fight inside the zone drift at 0.5-1 km/s while they dodge: a limit of 0.5
# left a fifth of the points inside the zone (median of eight free battles), 1.0
# three fifths.
DEFAULT_RELAY_HOLD_KPS = 1.0
DEFAULT_TACTICAL_WINDOW_S = 600.0

RADIATOR_POSTURE_TO_FRAC = {
    "retracted": 0.0,
    "partial": RADIATOR_PARTIAL_EXTENSION,
    "half": RADIATOR_PARTIAL_EXTENSION,
    "extended": 1.0,
}

# Fixed scenario-frame directional presets (Alpha faces +X, Beta faces -X, z is up
# for both, so port is +Y for Alpha and -Y for Beta, as in the ships' body frame).
# Recordings made before 2026-12-24 have port and starboard the other way round;
# they carry the flown tracks.
_DIRECTION_PRESETS_ALPHA: Dict[str, Tuple[float, float, float]] = {
    "coast": (0.0, 0.0, 0.0),
    "prograde": (1.0, 0.0, 0.0),
    "retrograde": (-1.0, 0.0, 0.0),
    "port": (0.0, 1.0, 0.0),
    "starboard": (0.0, -1.0, 0.0),
    "dorsal": (0.0, 0.0, 1.0),
    "ventral": (0.0, 0.0, -1.0),
    "oblique_port": (0.70710678, 0.70710678, 0.0),
    "oblique_starboard": (0.70710678, -0.70710678, 0.0),
    "retro_port": (-0.70710678, 0.70710678, 0.0),
    "retro_starboard": (-0.70710678, -0.70710678, 0.0),
}


def resolve_direction_vector(
    direction: Any,
    faction: str,
) -> Vector3D:
    """Resolve a named scenario-frame direction or [x, y, z] triple into a unit Vector3D."""
    sign = 1.0 if faction == "alpha" else -1.0
    if isinstance(direction, (list, tuple)) and len(direction) == 3:
        v = Vector3D(float(direction[0]), float(direction[1]), float(direction[2]))
        return v.normalized() if v.magnitude > 1e-6 else Vector3D(0.0, 0.0, 0.0)
    key = str(direction or "coast").strip().lower().replace("-", "_").replace(" ", "_")
    raw = _DIRECTION_PRESETS_ALPHA.get(key)
    if raw is None:
        return Vector3D(0.0, 0.0, 0.0)
    # Mirror x & y for beta so 'prograde' always points toward the enemy and
    # 'port'/'starboard' match the faction's facing frame.
    return Vector3D(raw[0] * sign, raw[1] * sign, raw[2]).normalized() if any(raw) else Vector3D(0.0, 0.0, 0.0)


def effective_handoff_range_km(
    closing_kps: float,
    base_km: float = DEFAULT_BASE_HANDOFF_KM,
    max_km: float = DEFAULT_MAX_HANDOFF_KM,
    lead_s: float = DEFAULT_HANDOFF_LEAD_S,
) -> float:
    """
    Speed-scaled tactical handoff radius so high-speed passes (>= 9 km/s)
    still grant at least ~2.5 tactical checkpoints before center crossing.
    """
    return max(base_km, min(max_km, lead_s * max(0.0, closing_kps)))


def pair_makes_contact(
    distance_m: float,
    time_to_pass_s: float,
    miss_km: float,
    hard_km: float = DEFAULT_HARD_CONTACT_KM,
    base_km: float = DEFAULT_BASE_HANDOFF_KM,
    lead_s: float = DEFAULT_HANDOFF_LEAD_S,
) -> bool:
    """
    Whether one opposing pair opens the battle: inside hard contact range, or
    coasting to a pass inside ``base_km`` that is at most ``lead_s`` away. A
    longer lead is not a free choice: with 150 s to fire, one torpedo cruiser
    coming in at 19 km/s killed five unescorted dreadnoughts; with 75 s about two
    (docs/torpedo-balance.md).
    """
    return distance_m <= hard_km * 1000.0 or (0.0 < time_to_pass_s <= lead_s and miss_km <= base_km)


@dataclass
class OrbitalObjective:
    """
    Orbital relay zone that gives lateral avoidance, high-speed flybys, and
    early scout contacts a clear, symmetric victory condition. ``hold_speed_kps``
    is the speed relative to the relay below which a ship inside the zone holds it
    (None: any speed scores, as in recordings made before 2026-12-24).
    """
    name: str = "Orbital Relay Alpha-7"
    position_km: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    velocity_kps: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    radius_km: float = DEFAULT_RELAY_RADIUS_KM
    scoring_window_s: float = DEFAULT_RELAY_SCORING_WINDOW_S
    attacker_faction: str = "alpha"
    hold_speed_kps: Optional[float] = DEFAULT_RELAY_HOLD_KPS

    def position_at_m(self, mission_t_s: float) -> Vector3D:
        """World position (meters) of the relay at absolute mission time."""
        return Vector3D(
            (self.position_km[0] + self.velocity_kps[0] * mission_t_s) * 1000.0,
            (self.position_km[1] + self.velocity_kps[1] * mission_t_s) * 1000.0,
            (self.position_km[2] + self.velocity_kps[2] * mission_t_s) * 1000.0,
        )

    def relative_velocity(self, velocity_ms: Vector3D) -> Vector3D:
        """A ship's velocity as seen from the relay (m/s)."""
        return velocity_ms - Vector3D(*(v * 1000.0 for v in self.velocity_kps))

    def rule(self) -> str:
        """What scores, in one clause, for every text that explains the relay."""
        slow = (f" and slower than {self.hold_speed_kps:g} km/s relative to it"
                if self.hold_speed_kps is not None else "")
        return f"every ship still fighting within {self.radius_km:.0f} km of the relay{slow}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "position_km": list(self.position_km),
            "velocity_kps": list(self.velocity_kps),
            "radius_km": self.radius_km,
            "scoring_window_s": self.scoring_window_s,
            "attacker_faction": self.attacker_faction,
            "hold_speed_kps": self.hold_speed_kps,
        }


@dataclass
class ObjectiveTracker:
    """
    Integrates operational draft-point-seconds of the ships that hold the
    OrbitalObjective during the last ``scoring_window_s`` before the deadline
    (mission time: the battle's opening + the length of the battle).
    """
    objective: OrbitalObjective
    mission_deadline_s: float
    alpha_point_seconds: float = 0.0
    beta_point_seconds: float = 0.0
    scoring_elapsed_s: float = 0.0

    @property
    def window_start_s(self) -> float:
        return max(0.0, self.mission_deadline_s - self.objective.scoring_window_s)

    def holds(self, center_m: Vector3D, ship: Any) -> bool:
        """Whether a ship at this moment is inside the zone and slow enough to hold it."""
        if (ship.position - center_m).magnitude > self.objective.radius_km * 1000.0:
            return False
        limit = self.objective.hold_speed_kps
        velocity = getattr(ship, "velocity", None)
        return (limit is None or velocity is None
                or self.objective.relative_velocity(velocity).magnitude <= limit * 1000.0)

    def presence(self, mission_t_s: float, ships: Iterable[Any]) -> Tuple[int, int]:
        """Return the draft points currently scoring for Alpha and Beta."""
        center_m = self.objective.position_at_m(mission_t_s)
        inside = {"alpha": 0, "beta": 0}
        for ship in ships:
            if getattr(ship, "is_destroyed", False) or getattr(ship, "is_dying", False):
                continue
            if getattr(ship, "is_surrendered", False):
                continue
            if getattr(ship, "position", None) is None:
                continue
            side = getattr(ship, "faction", "")
            if side in inside and self.holds(center_m, ship):
                inside[side] += SHIP_POINT_COSTS.get(getattr(ship, "ship_type", ""), 20)
        return inside["alpha"], inside["beta"]

    def update(self, mission_t_s: float, dt_s: float, ships: Iterable[Any]) -> None:
        """Score only the part of the completed tick within the mission window."""
        start = max(mission_t_s - dt_s, self.window_start_s)
        end = min(mission_t_s, self.mission_deadline_s)
        if end <= start:
            return
        alpha, beta = self.presence(mission_t_s, ships)
        self.scoring_elapsed_s += end - start
        self.alpha_point_seconds += alpha * (end - start)
        self.beta_point_seconds += beta * (end - start)

    def winner(self) -> Tuple[str, str]:
        """Attacker wins by exceeding defender presence; defender retains on tie."""
        atk = self.objective.attacker_faction
        dfn = "beta" if atk == "alpha" else "alpha"
        atk_pts = self.alpha_point_seconds if atk == "alpha" else self.beta_point_seconds
        dfn_pts = self.beta_point_seconds if atk == "alpha" else self.alpha_point_seconds
        if atk_pts > dfn_pts:
            return atk, (
                f"{atk.capitalize()} secured {self.objective.name} "
                f"({atk_pts:.0f} vs {dfn_pts:.0f} pt-s)"
            )
        return dfn, (
            f"{dfn.capitalize()} retained {self.objective.name} "
            f"({dfn_pts:.0f} vs {atk_pts:.0f} pt-s)"
        )

    def to_dict(self) -> Dict[str, Any]:
        win, reason = self.winner()
        return {
            "objective": self.objective.to_dict(),
            "mission_deadline_s": self.mission_deadline_s,
            "window_start_s": self.window_start_s,
            "scoring_elapsed_s": round(self.scoring_elapsed_s, 1),
            "alpha_point_seconds": round(self.alpha_point_seconds, 1),
            "beta_point_seconds": round(self.beta_point_seconds, 1),
            "relay_winner": win,
            "relay_reason": reason,
        }

    def format_tactical_status(self, mission_t_s: float, ships: Iterable[Any]) -> str:
        """Shared mission clock and rule for all tactical commanders."""
        center_m = self.objective.position_at_m(mission_t_s)
        a_in, b_in = self.presence(mission_t_s, ships)
        defender = "Beta" if self.objective.attacker_faction == "alpha" else "Alpha"
        if mission_t_s >= self.mission_deadline_s:
            win_str = "SCORING CLOSED"
        elif mission_t_s >= self.window_start_s:
            rem = max(0.0, self.mission_deadline_s - mission_t_s)
            win_str = f"SCORING LIVE ({rem:.0f}s left)"
        else:
            wait = max(0.0, self.window_start_s - mission_t_s)
            win_str = f"scoring opens in {wait:.0f}s (final {self.objective.scoring_window_s:.0f}s)"
        return (
            f"OBJECTIVE: {self.objective.name} at "
            f"({center_m.x / 1000.0:.0f}, {center_m.y / 1000.0:.0f}, {center_m.z / 1000.0:.0f}) km "
            f"(radius {self.objective.radius_km:.0f} km) | {win_str} | "
            f"Holding it now: Alpha {a_in}pt / Beta {b_in}pt | "
            f"Score: Alpha {self.alpha_point_seconds:.1f} vs Beta {self.beta_point_seconds:.1f} pt-s. "
            f"While scoring is live, {self.objective.rule()} earns its points every second; the higher "
            f"score at the time limit wins. {defender} wins ties."
        )

    def format_ship_outlook(self, mission_t_s: float, ship: Any, turn_s: float = 0.0) -> str:
        """One ship and the relay: where it is, whether it holds the zone, where a
        full brake would stop it, and where coasting takes it while scoring is open.

        The ship's own world position is given, never the offset to the relay: an
        admiral once read that offset as the position and sent destroyers to
        waypoints mirrored through the relay (opus_vs_neon, 14 of 35). ``turn_s``:
        how long it takes to point the drive for the brake."""
        delta = self.objective.position_at_m(mission_t_s) - ship.position
        velocity = self.objective.relative_velocity(ship.velocity)
        radius = self.objective.radius_km * 1000
        start = max(0.0, self.window_start_s - mission_t_s)
        end = max(0.0, self.mission_deadline_s - mission_t_s)
        speed_sq = velocity.dot(velocity)
        nearest = min(end, max(start, delta.dot(velocity) / speed_sq)) if speed_sq > 1e-9 else start
        miss = (delta - velocity * nearest).magnitude
        status = "IN" if delta.magnitude <= radius else "OUT"
        points = SHIP_POINT_COSTS.get(ship.ship_type, 20)
        pace, limit = "", self.objective.hold_speed_kps
        if limit is not None:
            speed = math.sqrt(speed_sq)
            pace = f" | {speed / 1000:.2f} km/s relative to it"
            if speed > limit * 1000:
                pace += f": too fast to score (limit {limit:g})"
                stop = self._full_brake(delta, velocity, ship, turn_s)
                if stop:
                    pace += (f"; turning and braking at full burn stops it in {stop[0]:.0f}s, {stop[1] / 1000:.0f} km "
                             f"from the centre ({'inside' if stop[1] <= radius else 'outside'} zone)")
        at = ship.position
        return (
            f"RELAY {status} ({points}pt) | this ship is at "
            f"({at.x / 1000:+.1f},{at.y / 1000:+.1f},{at.z / 1000:+.1f}) km, "
            f"{delta.magnitude / 1000:.0f} km from the relay's centre{pace} | "
            f"During scoring if coasting from now, closest {miss / 1000:.1f} km in {nearest:.1f}s "
            f"({'inside' if miss <= radius else 'outside'} zone)."
        )

    @staticmethod
    def _full_brake(delta: Vector3D, velocity: Vector3D, ship: Any,
                    turn_s: float = 0.0) -> Optional[Tuple[float, float]]:
        """(seconds, metres from the relay) of a stop started now: coasting through the
        turn that points the drive, then full burn; None when the drive is dead."""
        ks = getattr(ship, "kinematic_state", None)
        accel = ks.max_acceleration_ms2() * ship.get_effective_thrust_fraction() if ks is not None else 0.0
        if accel <= 0.05:
            return None
        speed = velocity.magnitude
        return turn_s + speed / accel, (delta - velocity * (turn_s + 0.5 * speed / accel)).magnitude

    def _coast(self, mission_t_s: float, delta: Vector3D, velocity: Vector3D) -> str:
        """Where a ship with its engine off crosses the edge of the zone before the end."""
        left = max(0.0, self.mission_deadline_s - mission_t_s)
        a, b = velocity.dot(velocity), delta.dot(velocity)
        c = delta.dot(delta) - (self.objective.radius_km * 1000.0) ** 2
        inside, root = c <= 0, b * b - a * c
        if a > 1e-9 and root >= 0:
            enter, leave = (b - math.sqrt(root)) / a, (b + math.sqrt(root)) / a
            if inside and leave <= left:
                return f"coasting leaves the zone in {leave:.0f}s"
            if not inside and 0 < enter <= left:
                return f"coasting enters the zone in {enter:.0f}s"
        return ("coasting stays inside to the end" if inside
                else "coasting never enters the zone before the end")

    def format_fleet_outlook(self, mission_t_s: float, ships: Iterable[Any],
                             turn_s: Callable[[Any], float] = lambda ship: 0.0) -> str:
        """The admiral's own ships and the relay, one line each: who holds it, why the
        others do not, and what coasting or a full brake from now leads to."""
        center = self.objective.position_at_m(mission_t_s)
        radius, limit = self.objective.radius_km * 1000.0, self.objective.hold_speed_kps
        live = self.window_start_s <= mission_t_s < self.mission_deadline_s
        rows = []
        for ship in ships:
            delta = center - ship.position
            velocity = self.objective.relative_velocity(ship.velocity)
            fast = limit is not None and velocity.magnitude > limit * 1000.0
            why = [text for off, text in ((delta.magnitude > radius, "outside the zone"),
                                          (fast, f"too fast (limit {limit:g})" if fast else "")) if off]
            state = ("NOT scoring: " if live else "would not score: ") + ", ".join(why) if why else (
                "SCORING" if live else "would score")
            row = (f"  {getattr(ship, 'name', None) or ship.ship_id} [{ship.ship_id}] "
                   f"{SHIP_POINT_COSTS.get(ship.ship_type, 20)}pt: {delta.magnitude / 1000:.0f} km from the "
                   f"centre, {velocity.magnitude / 1000:.2f} km/s - {state} | "
                   f"{self._coast(mission_t_s, delta, velocity)}")
            stop = self._full_brake(delta, velocity, ship, turn_s(ship)) if fast else None
            if stop:
                row += (f"; turning and braking now stops it in {stop[0]:.0f}s, {stop[1] / 1000:.0f} km from the "
                        f"centre ({'inside' if stop[1] <= radius else 'outside'})")
            rows.append(row)
        return "\n".join(["YOUR SHIPS AND THE RELAY:", *rows]) if rows else ""


@dataclass
class ApproachConfig:
    """Configuration for the pre-battle reactive orbital approach phase."""
    initial_separation_km: float = DEFAULT_APPROACH_DISTANCE_KM
    nominal_closing_kps: float = DEFAULT_NOMINAL_CLOSING_KPS
    num_turns: int = DEFAULT_APPROACH_TURNS      # at most; contact ends the approach
    turn_duration_s: float = DEFAULT_APPROACH_TURN_S
    base_handoff_range_km: float = DEFAULT_BASE_HANDOFF_KM
    hard_contact_range_km: float = DEFAULT_HARD_CONTACT_KM
    max_handoff_range_km: float = DEFAULT_MAX_HANDOFF_KM
    majority_draft_fraction: float = 0.50
    tactical_window_s: float = DEFAULT_TACTICAL_WINDOW_S  # the 3D battle, from the moment it opens
    objective: OrbitalObjective = field(default_factory=OrbitalObjective)
    seed: int = 42

    @property
    def approach_deadline_s(self) -> float:
        """When the 3D battle opens at the latest."""
        return self.num_turns * self.turn_duration_s

    @property
    def scoring_opens_s(self) -> float:
        """How long after the opening of the battle the relay starts to score."""
        return max(0.0, self.tactical_window_s - self.objective.scoring_window_s)


@dataclass
class TaskGroupOrder:
    """One task group's burn + radiator order for a single approach turn."""
    group_id: str = "main"
    accel_g: float = 0.0
    direction: Any = "coast"
    burn_s: float = 0.0
    radiator_mode: str = "extended"  # 'extended' | 'partial' | 'retracted' | 'auto'
    switch_at_s: Optional[float] = None
    switch_to: Optional[str] = None
    rationale: str = ""


@dataclass
class ApproachTurnPlan:
    """An admiral's orders for one approach turn (1 or 2 task groups)."""
    turn: int
    group_orders: List[TaskGroupOrder] = field(default_factory=list)
    notes: str = ""
    # Turn 1 only: the ships of the second group (None keeps the partition).
    flank_ships: Optional[List[str]] = None
    # Why the autopilot flew this turn in the admiral's place (None: it did not).
    autopilot: Optional[str] = None


@dataclass
class ShipHandoffState:
    """Exact physical & thermal state of one ship handed into T+0 tactical combat."""
    ship_id: str
    ship_name: str
    ship_type: str
    faction: str
    group_id: str
    position_m: Vector3D
    velocity_ms: Vector3D
    forward: Vector3D
    heat_gj: float
    heat_fraction: float
    radiator_extension: float
    radiator_target: float
    radiator_mode: str
    delta_v_used_kps: float
    forced_radiator_override: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ship_id": self.ship_id,
            "ship_name": self.ship_name,
            "ship_type": self.ship_type,
            "faction": self.faction,
            "group_id": self.group_id,
            "position_km": [
                round(self.position_m.x / 1000.0, 2),
                round(self.position_m.y / 1000.0, 2),
                round(self.position_m.z / 1000.0, 2),
            ],
            "velocity_kps": [
                round(self.velocity_ms.x / 1000.0, 3),
                round(self.velocity_ms.y / 1000.0, 3),
                round(self.velocity_ms.z / 1000.0, 3),
            ],
            "forward": [
                round(self.forward.x, 4),
                round(self.forward.y, 4),
                round(self.forward.z, 4),
            ],
            "heat_gj": round(self.heat_gj, 2),
            "heat_pct": round(self.heat_fraction * 100.0, 1),
            "radiator_extension": round(self.radiator_extension, 3),
            "radiator_target": round(self.radiator_target, 3),
            "radiator_mode": self.radiator_mode,
            "delta_v_used_kps": round(self.delta_v_used_kps, 3),
            "forced_radiator_override": self.forced_radiator_override,
        }


@dataclass
class ApproachResult:
    """Complete record & handoff payload produced by the pre-battle approach phase."""
    config: ApproachConfig
    handoff_time_s: float
    handoff_reason: str  # 'majority_contact' | 'close_contact' | 'turn_limit'
    handoff_range_km: float
    closing_speed_at_handoff_kps: float
    remaining_mission_time_s: float
    triggering_pair: Optional[Tuple[str, str]]
    alpha_groups: Dict[str, List[str]]
    beta_groups: Dict[str, List[str]]
    ship_states: Dict[str, ShipHandoffState]
    turns_log: List[Dict[str, Any]]
    main_body_eta_s: Dict[str, Optional[float]]
    group_tracks: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)

    @property
    def mission_deadline_s(self) -> float:
        """The battle's time limit on the approach's clock."""
        return self.handoff_time_s + self.remaining_mission_time_s

    def plan_notes(self, faction: str) -> Optional[str]:
        """What this side's admiral wrote for itself during the approach, with its
        task groups: the first standing battle plan. None when it wrote nothing."""
        notes = [(t["turn"], " ".join(str(t.get(f"{faction}_notes") or "").split())) for t in self.turns_log]
        notes = [f"turn {n}: {text[:600]}" for n, text in notes if text]
        if not notes:
            return None
        groups = self.alpha_groups if faction == "alpha" else self.beta_groups
        names = {gid: ", ".join(self.ship_states[sid].ship_name for sid in sids if sid in self.ship_states)
                 for gid, sids in groups.items()}
        return ("From your orbital approach. Groups: " + "; ".join(f"{g} = {n}" for g, n in names.items())
                + ". Your notes, " + "; ".join(notes))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "initial_separation_km": self.config.initial_separation_km,
            "nominal_closing_kps": self.config.nominal_closing_kps,
            "num_turns": self.config.num_turns,
            "turn_duration_s": self.config.turn_duration_s,
            "mission_deadline_s": round(self.mission_deadline_s, 1),
            "handoff_time_s": round(self.handoff_time_s, 1),
            "handoff_reason": self.handoff_reason,
            "handoff_range_km": round(self.handoff_range_km, 1),
            "closing_speed_at_handoff_kps": round(self.closing_speed_at_handoff_kps, 2),
            "remaining_mission_time_s": round(self.remaining_mission_time_s, 1),
            "triggering_pair": list(self.triggering_pair) if self.triggering_pair else None,
            "main_body_eta_s": self.main_body_eta_s,
            "objective": self.config.objective.to_dict(),
            "ship_point_costs": dict(SHIP_POINT_COSTS),
            "alpha_groups": self.alpha_groups,
            "beta_groups": self.beta_groups,
            "turns": self.turns_log,
            "handoff_ships": {sid: st.to_dict() for sid, st in self.ship_states.items()},
            "group_tracks": self.group_tracks,
        }


@dataclass
class _ApproachShip:
    ship_id: str
    ship_name: str
    ship_type: str
    faction: str
    group_id: str
    draft_points: float
    max_accel_g: float
    position_m: Vector3D
    velocity_ms: Vector3D
    forward: Vector3D
    thermal: ThermalSystem
    delta_v_used_kps: float = 0.0
    forced_override: bool = False
    # Per-turn integrated plume telemetry (prevents 299 s burn / 1 s coast spoofing)
    turn_burn_s: float = 0.0
    turn_accel_g_sum: float = 0.0
    turn_peak_accel_g: float = 0.0
    turn_thrust_vec_sum: Vector3D = field(default_factory=lambda: Vector3D(0.0, 0.0, 0.0))

    def reset_turn_plume(self) -> None:
        self.turn_burn_s = 0.0
        self.turn_accel_g_sum = 0.0
        self.turn_peak_accel_g = 0.0
        self.turn_thrust_vec_sum = Vector3D(0.0, 0.0, 0.0)


def default_task_groups(
    fleet: FleetDefinition,
    fleet_data: Dict[str, Any],
) -> Dict[str, List[str]]:
    """
    Default partition into 1 or 2 task groups: fast flankers (>= 2.0 g) separate
    into 'flank' when slower line ships (< 2.0 g) are also present; otherwise
    one unified 'main' group.
    """
    fast: List[str] = []
    line: List[str] = []
    ships_spec = fleet_data.get("ships", {})
    for sc in fleet.ships:
        g = float(ships_spec.get(sc.ship_type, {}).get("performance", {}).get("combat_acceleration_g", 1.5))
        if g >= 2.0:
            fast.append(sc.ship_id)
        else:
            line.append(sc.ship_id)
    if fast and line:
        return {"main": line, "flank": fast}
    return {"main": [sc.ship_id for sc in fleet.ships]}


def split_off_flank(ship_ids: Sequence[str], flank_ships: Sequence[str]) -> Dict[str, List[str]]:
    """The two task groups of an admiral who named the second one; naming nobody
    (known) or everybody leaves one group."""
    chosen = set(flank_ships)
    flank = [sid for sid in ship_ids if sid in chosen]
    main = [sid for sid in ship_ids if sid not in chosen]
    return {"main": main, "flank": flank} if flank and main else {"main": list(ship_ids)}


def _swept_min_distance_m(
    p1_0: Vector3D,
    p1_1: Vector3D,
    p2_0: Vector3D,
    p2_1: Vector3D,
) -> float:
    """Minimum distance between two linearly moving ships across a single step."""
    d0 = p1_0 - p2_0
    dv = (p1_1 - p1_0) - (p2_1 - p2_0)
    dv_sq = dv.dot(dv)
    if dv_sq <= 1e-12:
        return d0.magnitude
    tau = max(0.0, min(1.0, -d0.dot(dv) / dv_sq))
    closest = d0 + dv * tau
    return closest.magnitude


def forecast_opening(
    own: Sequence["_ApproachShip"], enemy: Sequence["_ApproachShip"], cfg: "ApproachConfig",
    horizon_s: float, step_s: float = 5.0,
) -> Optional[Tuple[float, str]]:
    """
    (seconds from now, reason) at which the battle opens if every ship coasts,
    by the rules of run_orbital_approach; None within ``horizon_s``.
    """
    pairs = []
    close_s = float("inf")
    base, hard = cfg.base_handoff_range_km, cfg.hard_contact_range_km
    for a in own:
        for b in enemy:
            dp, dv = b.position_m - a.position_m, b.velocity_ms - a.velocity_ms
            t_cpa, miss_km = _forecast_closest_approach(a.position_m, a.velocity_ms, b.position_m, b.velocity_ms)
            if dp.magnitude <= hard * 1000.0:
                close_s = 0.0
            elif t_cpa > 0.0 and miss_km <= base:
                close_s = min(close_s, max(0.0, t_cpa - DEFAULT_HANDOFF_LEAD_S))
            pairs.append((a, b, dp.dot(dp), 2.0 * dp.dot(dv), dv.dot(dv)))
    points = [sum(s.draft_points for s in side) * cfg.majority_draft_fraction for side in (own, enemy)]
    (pa, va), (pb, vb) = _fleet_com(own), _fleet_com(enemy)
    t = 0.0
    while t <= min(horizon_s, close_s):
        rel = pb - pa + (vb - va) * t
        closing = (va - vb).dot(rel * (1.0 / max(1.0, rel.magnitude))) / 1000.0
        reach_sq = (1000.0 * effective_handoff_range_km(closing, base, cfg.max_handoff_range_km)) ** 2
        near = [(a, b) for a, b, c0, c1, c2 in pairs if c0 + (c1 + c2 * t) * t <= reach_sq]
        if near and all(
                sum(s.draft_points for s in {id(pair[i]): pair[i] for pair in near}.values()) >= points[i]
                for i in (0, 1)):
            return t, "majority_contact"
        t += step_s
    return (close_s, "close_contact") if close_s <= horizon_s else None


def _pairwise_closing_kps(s1: _ApproachShip, s2: _ApproachShip) -> float:
    rel_p = s2.position_m - s1.position_m
    dist = rel_p.magnitude
    if dist <= 1e-6:
        return (s1.velocity_ms - s2.velocity_ms).magnitude / 1000.0
    rel_v = s1.velocity_ms - s2.velocity_ms
    return rel_v.dot(rel_p * (1.0 / dist)) / 1000.0


def _fleet_com(ships: Sequence[_ApproachShip]) -> Tuple[Vector3D, Vector3D]:
    if not ships:
        return Vector3D(0.0, 0.0, 0.0), Vector3D(0.0, 0.0, 0.0)
    total_w = sum(s.draft_points for s in ships) or 1.0
    px = sum(s.position_m.x * s.draft_points for s in ships) / total_w
    py = sum(s.position_m.y * s.draft_points for s in ships) / total_w
    pz = sum(s.position_m.z * s.draft_points for s in ships) / total_w
    vx = sum(s.velocity_ms.x * s.draft_points for s in ships) / total_w
    vy = sum(s.velocity_ms.y * s.draft_points for s in ships) / total_w
    vz = sum(s.velocity_ms.z * s.draft_points for s in ships) / total_w
    return Vector3D(px, py, pz), Vector3D(vx, vy, vz)


def _forecast_closest_approach(
    p1: Vector3D, v1: Vector3D, p2: Vector3D, v2: Vector3D
) -> Tuple[float, float]:
    """Return (time_to_cpa_s, miss_distance_km) assuming coasting from now."""
    dp = p2 - p1
    dv = v2 - v1
    dv_sq = dv.dot(dv)
    if dv_sq <= 1e-9:
        return 0.0, dp.magnitude / 1000.0
    t_cpa = max(0.0, -dp.dot(dv) / dv_sq)
    miss_m = (dp + dv * t_cpa).magnitude
    return t_cpa, miss_m / 1000.0


TORPEDO_HULLS = ("corvette", "cruiser_torpedo")

# The autopilot wants to stand at the relay this long after the start of the
# approach: about the soonest a 0.75 g dreadnought can stop there from the
# default start. The battle opens on the way.
AUTOPILOT_ARRIVAL_S = 1320.0


def relay_burn(brief: Dict[str, Any], group: Dict[str, Any]) -> Tuple[str, float, float]:
    """
    This turn's burn (direction, accel_g, burn_s) of a group that is to come to
    rest at the relay. Every preset direction is tried at a few strengths and
    lengths; the best leaves the least acceleration still to be flown after the
    turn, as a share of what the group can do.
    """
    turn_s, now = brief["turn_duration_s"], brief["time_s"]
    objective = brief["objective"]
    left = max(30.0, AUTOPILOT_ARRIVAL_S - now - turn_s)
    max_g = max(0.05, group["max_accel_g"])
    offset = Vector3D(*(-1000.0 * x for x in group["to_relay_km"]))
    velocity = Vector3D(*(1000.0 * x for x in group["velocity_kps"]))
    # Half-way into the zone will do: no need to stop on the station itself.
    if offset.magnitude > 1.0:
        offset = offset - offset.normalized() * min(offset.magnitude, 500.0 * objective["radius_km"])
    faction = brief["faction"]

    def cost(direction: str, share: float, burn: float) -> float:
        push = resolve_direction_vector(direction, faction) * (share * max_g * G_STANDARD)
        v = velocity + push * burn
        p = offset + velocity * turn_s + push * (burn * (turn_s - 0.5 * burn))
        # The least-effort way to rest at the relay `left` seconds later pulls
        # hardest at its start or at its end.
        need = max((p * 6.0 + v * (4.0 * left)).magnitude,
                   (p * 6.0 + v * (2.0 * left)).magnitude) / left ** 2
        return need / (max_g * G_STANDARD) + 0.1 * share * burn / turn_s

    options = [("coast", 0.0, 0.0)] + [
        (d, share, turn_s * part) for d in _DIRECTION_PRESETS_ALPHA if d != "coast"
        for share in (0.25, 0.5, 0.75, 1.0) for part in (0.25, 0.5, 0.75, 1.0)]
    direction, share, burn = min(options, key=lambda o: cost(*o))
    return direction, share * max_g, burn


class HeuristicApproachAdmiral:
    """
    Deterministic, zero-cost approach admiral: flies the fleet to the relay so
    that it can stop there (relay_burn), lets a wing with torpedoes run in at
    speed on the turn the battle is due to open, and stages the radiators
    (extended -> partial -> pre-battle retract). Also the autopilot of an LLM admiral that gave no
    usable orders.
    """

    def __init__(self, faction: str, doctrine: str = "tactical"):
        self.faction = faction
        self.doctrine = doctrine

    def partition_groups(
        self, fleet: FleetDefinition, fleet_data: Dict[str, Any]
    ) -> Dict[str, List[str]]:
        return default_task_groups(fleet, fleet_data)

    def decide_turn(self, brief: Dict[str, Any]) -> ApproachTurnPlan:
        turn = brief["turn"]
        turn_s = brief["turn_duration_s"]
        opens = brief["battle_opens"]["coasting_in_s"]
        is_final = turn >= brief["num_turns"] or (opens is not None and opens <= turn_s)

        orders: List[TaskGroupOrder] = []
        for grp in brief["friendly_groups"]:
            gid = grp["group_id"]
            max_g = grp["max_accel_g"]
            avg_heat = grp["avg_heat_pct"]

            # Everyone flies to the relay; radiators follow the clock
            direction, accel, burn_s = relay_burn(brief, grp)
            why = "to a stop at the relay"
            if is_final and gid == "flank" and any(
                    s["ship_type"] in TORPEDO_HULLS for s in brief["friendly_ships"] if s["group_id"] == gid):
                # Its rounds need speed: a torpedo wing leaves the line and runs in.
                direction, accel, burn_s = "prograde", min(max_g, 1.2), turn_s * 0.65
                why = "torpedo run"
            if turn == 1:
                rad_mode, sw_at, sw_to = "extended", None, None
            elif not is_final:
                rad_mode = "partial" if avg_heat < 35.0 else "extended"
                sw_at, sw_to = None, None
            else:
                rad_mode = "partial" if avg_heat < 45.0 else "extended"
                sw_at = max(0.0, turn_s - 45.0) if avg_heat < 60.0 else None
                sw_to = "retracted" if sw_at is not None else None

            orders.append(TaskGroupOrder(
                group_id=gid, accel_g=accel, direction=direction,
                burn_s=burn_s, radiator_mode=rad_mode,
                switch_at_s=sw_at, switch_to=sw_to,
                rationale=f"{gid.capitalize()} T{turn}: {why}",
            ))

        return ApproachTurnPlan(turn=turn, group_orders=orders)


APPROACH_ORDER_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_approach_orders",
        "description": (
            "Submit pre-battle orbital approach burn and radiator posture orders "
            "for each of your task groups for this turn (300 s, or less if the battle opens in it)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "notes": {
                    "type": "string",
                    "description": "Brief strategic rationale for this turn's approach plan.",
                },
                "flank_ships": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Turn 1 only: ship_ids that form the second group ('flank'); all others "
                        "are 'main'. Omit to keep the groups in friendly_groups."
                    ),
                },
                "group_orders": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "group_id": {"type": "string", "enum": ["main", "flank"]},
                            "accel_g": {
                                "type": "number",
                                "minimum": 0.0,
                                "maximum": 3.0,
                                "description": "Burn acceleration in g (capped at group's slowest ship).",
                            },
                            "direction": {
                                "type": "string",
                                "enum": list(_DIRECTION_PRESETS_ALPHA.keys()),
                                "description": (
                                    "Burn direction, fixed for the turn. The brief's `directions` gives "
                                    "each one's XYZ for your side: prograde points at the enemy's start, "
                                    "port and starboard are left and right of that, dorsal is +Z."
                                ),
                            },
                            "burn_s": {
                                "type": "number",
                                "minimum": 0.0,
                                "maximum": 300.0,
                                "description": "Seconds to burn before coasting for the rest of the turn.",
                            },
                            "radiator_mode": {
                                "type": "string",
                                "enum": ["extended", "partial", "retracted", "auto"],
                                "description": (
                                    "Radiator posture: 'extended' (100% cooling, exposed), "
                                    "'partial' (50% cooling, reduced exposure, 15 s travel), "
                                    "'retracted' (0% cooling, armored, 30 s full travel), or 'auto'."
                                ),
                            },
                            "switch_at_s": {
                                "type": "number",
                                "minimum": 0.0,
                                "maximum": 300.0,
                                "description": "Optional timestamp within the turn to switch radiator posture.",
                            },
                            "switch_to": {
                                "type": "string",
                                "enum": ["extended", "partial", "retracted", "auto"],
                                "description": "Target radiator posture when switch_at_s triggers.",
                            },
                        },
                        "required": ["group_id", "accel_g", "direction", "burn_s", "radiator_mode"],
                    },
                },
            },
            "required": ["group_orders"],
        },
    },
}


def opening_rules(cfg: ApproachConfig) -> str:
    """When the 3D battle opens, for the admiral and the fleet buyer."""
    return (
        "The 3D battle opens at the moment of contact, also in the middle of a turn (the rest of that turn's "
        "burns is then never flown): when half of both fleets, by points, is inside handoff range "
        f"({cfg.base_handoff_range_km:.0f} km, up to {cfg.max_handoff_range_km:.0f} km at high closing speed), "
        f"when any two enemies are within {cfg.hard_contact_range_km:.0f} km or {DEFAULT_HANDOFF_LEAD_S:.0f} s "
        f"short of a pass inside {cfg.base_handoff_range_km:.0f} km, or at the latest after turn {cfg.num_turns}, "
        f"{cfg.approach_deadline_s:.0f} s after the start. It opens for every ship, where it is and at the speed "
        f"it has, and lasts {cfg.tactical_window_s:.0f} s from then on, however long the approach took."
    )


def relay_rules(cfg: ApproachConfig) -> str:
    """What decides a battle that reaches its time limit."""
    relay = cfg.objective
    tie = "BETA" if relay.attacker_faction == "alpha" else "ALPHA"
    window = min(relay.scoring_window_s, cfg.tactical_window_s)
    return (
        f"{relay.rule().capitalize()} scores its price in points for each of the last {window:.0f} seconds of "
        f"the battle (scoring opens {cfg.scoring_opens_s:.0f} s after the battle does), and the higher score "
        f"wins; a tie goes to {tie}. A fleet put out of action loses whatever the score."
    )


def approach_rules(cfg: ApproachConfig) -> str:
    """
    What the admiral of an approach has to know: when the battle opens, what
    carries over, what decides, and what each of the levers does. Rules and
    consequences, not a plan: what to do with two groups, speed and time is the
    admiral's to work out.
    """
    return (
        f"HOW IT RUNS: both admirals give orders at the same time, then both fleets fly them for "
        f"{cfg.turn_duration_s:.0f} s; at most {cfg.num_turns} turns. " + opening_rules(cfg) +
        " Nobody can fire before it opens. `battle_opens` in the brief says when that is if nobody burns any "
        "more, and where your groups are then; every burn, yours or his, moves it.\n"
        "WHAT DECIDES: " + relay_rules(cfg) + "\n"
        "WHAT YOU CAN SET: when, how fast and from which side each of up to two groups arrives. In turn 1 you "
        "may choose who flies in the second one (flank_ships); a group burns at most at the acceleration of its "
        "slowest ship.\n"
        "- Early or late: prograde burns bring a group in sooner and faster, retrograde burns later and slower. "
        "A group ahead of the rest meets the enemy alone and opens the battle for everybody: ships still far "
        "out then fly on, on the battle's clock. A group that is at the relay early can be stopped, cooled "
        "down and turned to the enemy when he comes.\n"
        "- Fast or slow: speed carries over into the battle. At 5 km/s closing, coilgun slugs hit with two to "
        "four times the energy they have between ships at rest, yours and his alike, and torpedoes start with "
        "the speed of the ship that fires them, which is what carries them through point defence. The faster "
        "the pass, the shorter the time to shoot, and a close one takes the enemy past your ships sooner than "
        "a heavy hull can follow with its nose: a dreadnought turns 90 degrees in 50 s, and the sides of "
        "every hull carry a sixth to a quarter of the armour of its nose. A ship that arrives fast cannot stop at the relay: "
        "`stop` in the brief says how long each group brakes to come to rest, and how far from the relay. "
        "Braking left for the battle is flown under fire, with the tail to an enemy ahead.\n"
        "- Side: a burn across the line of approach opens another angle on the enemy; the distance has to be "
        "flown back to score.\n"
        "- Heat: the sink holds 320 GJ, a full burn makes 780 MW (a dreadnought: 373 GJ, 910 MW), as much as extended radiators reject "
        "(partial: half of it); radiators take 30 s to travel and are exposed while they are out."
    )


def approach_draft_facts(cfg: ApproachConfig) -> str:
    """
    What the fleet buyer is told of an approach battle, in place of the start
    range: how the fleets get to each other and what decides at the time limit.
    Rules, not a plan, like approach_rules.
    """
    return (
        f"The battle opens with an ORBITAL APPROACH: the fleets start {cfg.initial_separation_km:.0f} km apart, "
        f"closing at {cfg.nominal_closing_kps:g} km/s, and you order burns in turns of "
        f"{cfg.turn_duration_s:.0f} s, at most {cfg.num_turns}. You may split your fleet into two groups; a group "
        "burns at most at the acceleration of its slowest ship. " + opening_rules(cfg) +
        " Rounds start with the speed of the ship that fires them.\n"
        "An ORBITAL RELAY half-way between the starting points decides a battle that reaches the time limit. "
        + relay_rules(cfg)
    )


class LLMApproachAdmiral:
    """LLM-backed admiral for the reactive pre-battle orbital approach."""

    def __init__(self, faction: str, model: str, client: Any, name: str = "Admiral",
                 clock: Any = None, config: Optional[ApproachConfig] = None):
        self.faction = faction
        self.config = config or ApproachConfig()
        self.clock = clock      # .current_time follows the approach (for the call log)
        self.model = model
        self.client = client
        self.name = name
        self._fallback = HeuristicApproachAdmiral(faction)

    def partition_groups(
        self, fleet: FleetDefinition, fleet_data: Dict[str, Any]
    ) -> Dict[str, List[str]]:
        return default_task_groups(fleet, fleet_data)

    def decide_turn(self, brief: Dict[str, Any]) -> ApproachTurnPlan:
        if self.client is None:
            return self._fallback.decide_turn(brief)
        system_prompt = (
            f"You are {self.name} commanding the {self.faction.upper()} fleet in the ORBITAL APPROACH "
            f"to {self.config.objective.name}, before the 3D battle. You command the battle too: what you "
            "write in `notes` is handed to you as your first battle plan.\n"
            + approach_rules(self.config) + "\nCall submit_approach_orders once."
        )
        user_prompt = (
            f"APPROACH TURN {brief['turn']} of at most {brief['num_turns']} (T+{brief['time_s']:.0f}s)\n"
            + json.dumps(brief, separators=(",", ":"))
        )
        if self.clock is not None:
            self.clock.current_time = brief["time_s"]
        plan, failure, again = self._ask(system_prompt, user_prompt, brief["turn"])
        if again:
            print(f"[APPROACH T{brief['turn']} {self.faction.upper()}] no orders ({failure}) - asking again",
                  flush=True)
            overrides = reask_overrides(self.client, call_meta(self.client))
            plan, second, _ = self._ask(system_prompt, user_prompt + (
                f"\n\nRETRY: your previous answer for this turn gave no orders ({failure}). Keep your "
                "reasoning short and call submit_approach_orders now."), brief["turn"], **overrides)
            failure = f"{failure}; retry: {second}"
        if plan is None:
            print(f"[APPROACH T{brief['turn']} {self.faction.upper()}] AUTOPILOT flies this turn ({failure})",
                  flush=True)
            plan = self._fallback.decide_turn(brief)
            plan.autopilot = failure
        return plan

    def _ask(self, system_prompt: str, user_prompt: str, turn: int,
             **overrides) -> Tuple[Optional[ApproachTurnPlan], str, bool]:
        """One request -> (orders or None, why there are none, whether asking again can help)."""
        try:
            calls = self.client.decide_with_tools(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                tools=[APPROACH_ORDER_TOOL],
                model=self.model,
                **overrides,
            )
        except LLMCallError as exc:     # the client has already retried what can be
            return None, f"call error: {exc}", False
        meta = call_meta(self.client)
        if meta.get("finish_reason") == "refusal":
            return None, "refused by the model", False
        call = next((c for c in calls or [] if c.name == "submit_approach_orders"), None)
        if call is None:
            if meta.get("finish_reason") == "length":
                return None, (f"cut off at {meta.get('max_tokens')} output tokens, "
                              f"{meta.get('reasoning_tokens') or 0} of them reasoning"), True
            return None, "no submit_approach_orders call", True
        try:
            plan = self._parse(call.arguments or {}, turn)
        except (TypeError, ValueError, AttributeError) as exc:
            return None, f"unreadable orders ({exc})", True
        if not plan.group_orders:
            return None, "no group_orders", True
        print(
            f"[APPROACH T{turn} {self.faction.upper()} ({self.model})] "
            + "; ".join(
                f"{o.group_id}: {o.accel_g:.2f}g {o.direction} x{o.burn_s:.0f}s rad={o.radiator_mode}"
                + (f"->{o.switch_to}@{o.switch_at_s:.0f}s" if o.switch_at_s is not None and o.switch_to else "")
                for o in plan.group_orders
            )
            + (f" | {plan.notes[:160]}" if plan.notes else ""),
            flush=True,
        )
        return plan, "", False

    @staticmethod
    def _parse(args: Dict[str, Any], turn: int) -> ApproachTurnPlan:
        flank = args.get("flank_ships")
        return ApproachTurnPlan(
            turn=turn,
            group_orders=[
                TaskGroupOrder(
                    group_id=str(o.get("group_id", "main")),
                    accel_g=max(0.0, float(o.get("accel_g", 0.0))),
                    direction=o.get("direction", "coast"),
                    burn_s=max(0.0, float(o.get("burn_s", 0.0))),
                    radiator_mode=str(o.get("radiator_mode", "extended")).lower(),
                    switch_at_s=float(o["switch_at_s"]) if o.get("switch_at_s") is not None else None,
                    switch_to=str(o["switch_to"]).lower() if o.get("switch_to") is not None else None,
                )
                for o in args.get("group_orders") or []
            ],
            notes=str(args.get("notes", "")),
            flank_ships=[str(s) for s in flank] if isinstance(flank, list) and flank else None,
        )


def _apply_radiator_posture(
    ship: _ApproachShip, mode: str, instant: bool = False
) -> None:
    mode = str(mode or "extended").lower()
    th = ship.thermal
    if mode == "auto":
        th.radiator_mode = "auto"
        return
    th.radiator_mode = "manual"
    target = RADIATOR_POSTURE_TO_FRAC.get(mode, 1.0)
    if th.radiators_forced and target < 0.99:
        ship.forced_override = True
        th.radiators.command_extension(1.0, instant=instant)
        return
    th.radiators.command_extension(target, instant=instant)


def _ir_radiator_label(ext: float) -> str:
    if ext <= 0.05:
        return "RETRACTED"
    if ext < 0.85:
        return "PARTIAL"
    return "EXTENDED"


def run_orbital_approach(
    alpha_fleet: FleetDefinition,
    beta_fleet: FleetDefinition,
    fleet_data: Dict[str, Any],
    config: Optional[ApproachConfig] = None,
    alpha_admiral: Optional[Any] = None,
    beta_admiral: Optional[Any] = None,
) -> ApproachResult:
    """
    Execute the deterministic multi-turn reactive orbital approach phase and
    return exact physical/thermal handoff states for all ships at T+0.
    """
    cfg = config or ApproachConfig()
    rng = random.Random(cfg.seed)
    a_adm = alpha_admiral or HeuristicApproachAdmiral("alpha")
    b_adm = beta_admiral or HeuristicApproachAdmiral("beta")

    alpha_groups = a_adm.partition_groups(alpha_fleet, fleet_data)
    beta_groups = b_adm.partition_groups(beta_fleet, fleet_data)

    # Validate partition: every ship belongs to exactly one group
    def _ship_group_map(fleet: FleetDefinition, groups: Dict[str, List[str]]) -> Dict[str, str]:
        gmap: Dict[str, str] = {}
        for gid, members in groups.items():
            for sid in members:
                if sid not in gmap:
                    gmap[sid] = gid
        for sc in fleet.ships:
            if sc.ship_id not in gmap:
                gmap[sc.ship_id] = "main"
                groups.setdefault("main", []).append(sc.ship_id)
        return gmap

    a_gmap = _ship_group_map(alpha_fleet, alpha_groups)
    b_gmap = _ship_group_map(beta_fleet, beta_groups)

    ships_spec = fleet_data.get("ships", {})
    half_sep_m = (cfg.initial_separation_km * 1000.0) * 0.5
    half_close_ms = (cfg.nominal_closing_kps * 1000.0) * 0.5

    def _init_ships(
        fleet: FleetDefinition, faction: str, gmap: Dict[str, str]
    ) -> List[_ApproachShip]:
        sign = -1.0 if faction == "alpha" else 1.0
        base_x = sign * half_sep_m
        base_vx = -sign * half_close_ms
        fwd = Vector3D(-sign, 0.0, 0.0)

        # Preserve relative formation offsets around the fleet's drafted centroid
        raw_offsets: List[Tuple[float, float, float]] = []
        for i, sc in enumerate(fleet.ships):
            if sc.position:
                raw_offsets.append((
                    float(sc.position.get("x", 0.0)),
                    float(sc.position.get("y", i * 5.0)),
                    float(sc.position.get("z", 0.0)),
                ))
            else:
                raw_offsets.append((0.0, float(i * 5.0), 0.0))
        cx = sum(o[0] for o in raw_offsets) / max(1, len(raw_offsets))
        cy = sum(o[1] for o in raw_offsets) / max(1, len(raw_offsets))
        cz = sum(o[2] for o in raw_offsets) / max(1, len(raw_offsets))

        out: List[_ApproachShip] = []
        for sc, (ox, oy, oz) in zip(fleet.ships, raw_offsets):
            spec = ships_spec.get(sc.ship_type, {})
            max_g = float(spec.get("performance", {}).get("combat_acceleration_g", 1.5))
            thermal = ThermalSystem.from_ship_data(spec)
            # Fleets cruise into the orbital approach cold with radiators extended
            thermal.radiators.extend_all(instant=True)
            thermal.radiator_transition_time_s = RADIATOR_TRANSITION_TIME_S
            pos = Vector3D(
                base_x + (ox - cx) * 1000.0,
                (oy - cy) * 1000.0,
                (oz - cz) * 1000.0,
            )
            vel = Vector3D(base_vx, 0.0, 0.0)
            out.append(_ApproachShip(
                ship_id=sc.ship_id,
                ship_name=sc.ship_name,
                ship_type=sc.ship_type,
                faction=faction,
                group_id=gmap[sc.ship_id],
                draft_points=float(SHIP_POINT_COSTS.get(sc.ship_type, 20)),
                max_accel_g=max_g,
                position_m=pos,
                velocity_ms=vel,
                forward=fwd,
                thermal=thermal,
            ))
        return out

    alpha_ships = _init_ships(alpha_fleet, "alpha", a_gmap)
    beta_ships = _init_ships(beta_fleet, "beta", b_gmap)
    all_ships = alpha_ships + beta_ships

    alpha_total_pts = sum(s.draft_points for s in alpha_ships) or 1.0
    beta_total_pts = sum(s.draft_points for s in beta_ships) or 1.0

    def _opening_forecast(own: List[_ApproachShip], enemy: List[_ApproachShip],
                          groups: Dict[str, List[str]]) -> Dict[str, Any]:
        """When and how the battle opens if nobody burns from now on, and where
        this side's groups are then."""
        found = forecast_opening(own, enemy, cfg, cfg.approach_deadline_s - sim_t)
        t = found[0] if found else cfg.approach_deadline_s - sim_t
        out: Dict[str, Any] = {
            "coasting_in_s": round(found[0]) if found else None,
            "by": {"majority_contact": "half of both fleets inside handoff range",
                   "close_contact": "two enemies about to pass each other"}[found[1]] if found
                  else "no contact on these courses: the last turn ends",
            "groups_then": {},
        }
        for gid, sids in groups.items():
            gships = [s for s in own if s.ship_id in sids]
            if gships:
                gp, gv = _fleet_com(gships)
                nearest = min((e.position_m + e.velocity_ms * t - s.position_m - s.velocity_ms * t).magnitude
                              for s in gships for e in enemy)
                out["groups_then"][gid] = {
                    "km_from_relay": round((gp + gv * t - cfg.objective.position_at_m(sim_t + t)).magnitude / 1e3),
                    "km_from_nearest_enemy": round(nearest / 1e3),
                }
        return out

    def _build_brief(
        faction: str,
        turn: int,
        now_s: float,
        own: List[_ApproachShip],
        enemy: List[_ApproachShip],
        groups: Dict[str, List[str]],
    ) -> Dict[str, Any]:
        own_com_p, own_com_v = _fleet_com(own)
        en_com_p, en_com_v = _fleet_com(enemy)
        rel_p = en_com_p - own_com_p
        sep_km = rel_p.magnitude / 1000.0
        closing_kps = (
            (own_com_v - en_com_v).dot(rel_p * (1.0 / max(1.0, rel_p.magnitude))) / 1000.0
        )
        t_cpa, miss_km = _forecast_closest_approach(own_com_p, own_com_v, en_com_p, en_com_v)
        relay_pos = cfg.objective.position_at_m(now_s)
        relay_t, relay_miss = _forecast_closest_approach(
            own_com_p, own_com_v,
            relay_pos,
            Vector3D(*(v * 1000.0 for v in cfg.objective.velocity_kps)),
        )

        # Group summaries with cap = slowest ship in group
        grp_info = []
        for gid, sids in groups.items():
            gships = [s for s in own if s.ship_id in sids]
            if not gships:
                continue
            gp, gv = _fleet_com(gships)
            g_cpa_t, g_cpa_miss = _forecast_closest_approach(gp, gv, en_com_p, en_com_v)
            relay_v = cfg.objective.relative_velocity(gv)
            accel = G_STANDARD * min(s.max_accel_g for s in gships)
            stop_s = relay_v.magnitude / accel
            g_relay_t, g_relay_miss = _forecast_closest_approach(
                gp, relay_v, relay_pos, Vector3D(0.0, 0.0, 0.0))
            grp_info.append({
                "group_id": gid,
                "members": sids,
                "max_accel_g": round(min(s.max_accel_g for s in gships), 3),
                # Scenario frame, relative to the relay
                "to_relay_km": [round(x / 1000.0, 1) for x in
                                (relay_pos.x - gp.x, relay_pos.y - gp.y, relay_pos.z - gp.z)],
                "velocity_kps": [round(x / 1000.0 - r, 3) for x, r in
                                 zip((gv.x, gv.y, gv.z), cfg.objective.velocity_kps)],
                "closing_kps": round((gv - en_com_v).dot((en_com_p - gp).normalized()) / 1000.0, 2),
                "avg_heat_pct": round(sum(s.thermal.heat_percent for s in gships) / len(gships), 1),
                "max_heat_pct": round(max(s.thermal.heat_percent for s in gships), 1),
                "avg_radiator_ext": round(sum(s.thermal.radiator_extension for s in gships) / len(gships), 2),
                "coast_cpa_s": round(g_cpa_t, 1),
                "coast_miss_km": round(g_cpa_miss, 1),
                "coast_relay_pass": {"in_s": round(g_relay_t), "at_km": round(g_relay_miss, 1)},
                # To rest relative to the relay at the group's full burn, from now
                "stop": {"burn_s": round(stop_s),
                         "ends_km_from_relay": round(
                             (gp + relay_v * (0.5 * stop_s) - relay_pos).magnitude / 1000.0)},
            })

        # Enemy tracks: velocity with small track uncertainty + preceding-turn integrated plume!
        prograde_axis = resolve_direction_vector("prograde", "beta" if faction == "alpha" else "alpha")
        en_tracks = []
        pro_g_accum = 0.0
        for e in enemy:
            # Small deterministic track uncertainty (±0.12 km/s)
            ux = (rng.random() - 0.5) * 0.24
            uy = (rng.random() - 0.5) * 0.24
            uz = (rng.random() - 0.5) * 0.24
            avg_g = (e.turn_accel_g_sum / cfg.turn_duration_s) if turn > 1 else 0.0
            avg_dir = (
                e.turn_thrust_vec_sum.normalized()
                if e.turn_thrust_vec_sum.magnitude > 1e-6
                else Vector3D(0.0, 0.0, 0.0)
            )
            pro_g_accum += avg_g * avg_dir.dot(prograde_axis)
            en_tracks.append({
                "ship_id": e.ship_id,
                "ship_type": e.ship_type,
                "position_km": [
                    round(e.position_m.x / 1000.0, 1),
                    round(e.position_m.y / 1000.0, 1),
                    round(e.position_m.z / 1000.0, 1),
                ],
                "est_velocity_kps": [
                    round(e.velocity_ms.x / 1000.0 + ux, 2),
                    round(e.velocity_ms.y / 1000.0 + uy, 2),
                    round(e.velocity_ms.z / 1000.0 + uz, 2),
                ],
                "ir_radiators": _ir_radiator_label(e.thermal.radiator_extension),
                "prev_turn_plume": {
                    "burn_s": round(e.turn_burn_s, 0),
                    "avg_accel_g": round(avg_g, 2),
                    "peak_accel_g": round(e.turn_peak_accel_g, 2),
                    "avg_dir": [round(avg_dir.x, 2), round(avg_dir.y, 2), round(avg_dir.z, 2)],
                },
            })

        return {
            "faction": faction,
            "turn": turn,
            "num_turns": cfg.num_turns,
            "turn_duration_s": cfg.turn_duration_s,
            "time_s": round(now_s, 1),
            "directions": {
                name: [round(c, 2) + 0.0 for c in resolve_direction_vector(name, faction).to_tuple()]
                for name in _DIRECTION_PRESETS_ALPHA if name != "coast"},
            "battle_opens": {
                **_opening_forecast(own, enemy, groups),
                "at_the_latest_in_s": round(cfg.approach_deadline_s - now_s),
                "battle_length_s": cfg.tactical_window_s,
                "scoring_opens_s_after": cfg.scoring_opens_s,
            },
            "fleet_separation_km": round(sep_km, 1),
            "fleet_closing_kps": round(closing_kps, 2),
            "effective_handoff_range_km": round(
                effective_handoff_range_km(
                    closing_kps,
                    cfg.base_handoff_range_km,
                    cfg.max_handoff_range_km,
                ),
                1,
            ),
            "coast_cpa_s": round(t_cpa, 1),
            "coast_miss_km": round(miss_km, 1),
            "objective": cfg.objective.to_dict(),
            "objective_eta_s": round(relay_t, 1),
            "objective_miss_km": round(relay_miss, 1),
            "friendly_groups": grp_info,
            "friendly_ships": [
                {
                    "ship_id": s.ship_id,
                    "ship_type": s.ship_type,
                    "group_id": s.group_id,
                    "draft_points": int(s.draft_points),
                    "max_accel_g": s.max_accel_g,
                    "heat_pct": round(s.thermal.heat_percent, 1),
                    "radiator_ext": round(s.thermal.radiator_extension, 2),
                    "delta_v_used_kps": round(s.delta_v_used_kps, 2),
                }
                for s in own
            ],
            "enemy_tracks": en_tracks,
            "enemy_plume_summary": {
                "prograde_avg_g": round(pro_g_accum / max(1, len(enemy)), 2),
                "max_burn_s": round(max((e.turn_burn_s for e in enemy), default=0.0), 0),
            },
        }

    turns_log: List[Dict[str, Any]] = []
    group_tracks: Dict[str, List[Dict[str, Any]]] = {}

    def _record_group_samples(
        now_t: float,
        turn_num: int,
        a_orders: Optional[Dict[str, Dict[str, Any]]] = None,
        b_orders: Optional[Dict[str, Dict[str, Any]]] = None,
        t_in_turn: float = 0.0,
    ) -> None:
        for fac, flist, groups_map, orders_map in (
            ("alpha", alpha_ships, alpha_groups, a_orders or {}),
            ("beta", beta_ships, beta_groups, b_orders or {}),
        ):
            for gid, sids in groups_map.items():
                gships = [s for s in flist if s.ship_id in sids]
                if not gships:
                    continue
                gp, gv = _fleet_com(gships)
                res = orders_map.get(gid)
                burning = bool(res and t_in_turn < res["burn_s"] and res["applied_g"] > 0.0)
                dir_v = res["direction_vec"] if (res and burning) else (
                    gv.normalized() if gv.magnitude > 1e-6 else Vector3D(1.0 if fac == "alpha" else -1.0, 0.0, 0.0)
                )
                avg_rad = sum(s.thermal.radiator_extension for s in gships) / len(gships)
                avg_heat = sum(s.thermal.heat_percent for s in gships) / len(gships)
                key = f"{fac}:{gid}"
                group_tracks.setdefault(key, []).append({
                    "t": round(now_t, 1),
                    "pos_km": [round(gp.x / 1000.0, 2), round(gp.y / 1000.0, 2), round(gp.z / 1000.0, 2)],
                    "vel_kps": [round(gv.x / 1000.0, 3), round(gv.y / 1000.0, 3), round(gv.z / 1000.0, 3)],
                    "burning": burning,
                    "accel_g": round(res["applied_g"], 3) if burning else 0.0,
                    "dir": [round(dir_v.x, 3), round(dir_v.y, 3), round(dir_v.z, 3)],
                    "rad_ext": round(avg_rad, 3),
                    "avg_heat_pct": round(avg_heat, 1),
                    "turn": turn_num,
                })

    sim_t = 0.0
    _record_group_samples(0.0, 1)
    handoff_reason = "turn_limit"
    triggering_pair: Optional[Tuple[str, str]] = None
    handoff_triggered = False

    for turn in range(1, cfg.num_turns + 1):
        a_brief = _build_brief("alpha", turn, sim_t, alpha_ships, beta_ships, alpha_groups)
        b_brief = _build_brief("beta", turn, sim_t, beta_ships, alpha_ships, beta_groups)

        a_plan = a_adm.decide_turn(a_brief)
        b_plan = b_adm.decide_turn(b_brief)

        # An admiral may name the second group with its first orders
        if turn == 1:
            for plan, ships, groups in ((a_plan, alpha_ships, alpha_groups), (b_plan, beta_ships, beta_groups)):
                if plan.flank_ships is None:
                    continue
                chosen = split_off_flank([s.ship_id for s in ships], plan.flank_ships)
                groups.clear()
                groups.update(chosen)
                for s in ships:
                    s.group_id = next(gid for gid, sids in groups.items() if s.ship_id in sids)
            group_tracks.clear()
            _record_group_samples(0.0, 1)

        # Resolve per-group orders & cap accel_g at each group's slowest hull
        def _resolve_plan(
            plan: ApproachTurnPlan,
            ships: List[_ApproachShip],
            faction: str,
        ) -> Dict[str, Dict[str, Any]]:
            by_gid = {o.group_id: o for o in plan.group_orders}
            resolved: Dict[str, Dict[str, Any]] = {}
            group_ids = sorted({s.group_id for s in ships})
            for gid in group_ids:
                order = by_gid.get(gid) or (plan.group_orders[0] if plan.group_orders else TaskGroupOrder(group_id=gid))
                gships = [s for s in ships if s.group_id == gid]
                cap_g = min(s.max_accel_g for s in gships) if gships else 0.0
                applied_g = max(0.0, min(cap_g, float(order.accel_g)))
                burn_s = max(0.0, min(cfg.turn_duration_s, float(order.burn_s)))
                vec = resolve_direction_vector(order.direction, faction)
                if vec.magnitude <= 1e-6 or applied_g <= 0.0:
                    applied_g = 0.0
                    burn_s = 0.0
                resolved[gid] = {
                    "group_id": gid,
                    "requested_g": round(float(order.accel_g), 3),
                    "applied_g": round(applied_g, 3),
                    "direction_vec": vec,
                    "direction_label": str(order.direction),
                    "burn_s": round(burn_s, 1),
                    "radiator_mode": str(order.radiator_mode or "extended").lower(),
                    "switch_at_s": order.switch_at_s,
                    "switch_to": order.switch_to,
                    "rationale": order.rationale,
                }
            return resolved

        a_res = _resolve_plan(a_plan, alpha_ships, "alpha")
        b_res = _resolve_plan(b_plan, beta_ships, "beta")

        for s in all_ships:
            s.reset_turn_plume()
            res = a_res[s.group_id] if s.faction == "alpha" else b_res[s.group_id]
            _apply_radiator_posture(s, res["radiator_mode"], instant=False)

        turn_entry: Dict[str, Any] = {
            "turn": turn,
            "start_s": round(sim_t, 1),
            "alpha_orders": {
                gid: {k: v for k, v in d.items() if k != "direction_vec"}
                for gid, d in a_res.items()
            },
            "beta_orders": {
                gid: {k: v for k, v in d.items() if k != "direction_vec"}
                for gid, d in b_res.items()
            },
            "alpha_notes": a_plan.notes,
            "beta_notes": b_plan.notes,
            **{f"{side}_autopilot": plan.autopilot
               for side, plan in (("alpha", a_plan), ("beta", b_plan)) if plan.autopilot},
        }

        # Step 1 s at a time across the turn with swept contact detection
        dt = 1.0
        steps = int(round(cfg.turn_duration_s / dt))
        for step_idx in range(steps):
            t_in_turn = step_idx * dt
            prev_pos = {s.ship_id: s.position_m for s in all_ships}

            for s in all_ships:
                res = a_res[s.group_id] if s.faction == "alpha" else b_res[s.group_id]
                # Optional mid-turn radiator switch
                if (
                    res["switch_at_s"] is not None
                    and res["switch_to"] is not None
                    and abs(t_in_turn - res["switch_at_s"]) < 0.5 * dt
                ):
                    _apply_radiator_posture(s, res["switch_to"], instant=False)

                burning = t_in_turn < res["burn_s"] and res["applied_g"] > 0.0
                if burning:
                    accel_g = res["applied_g"]
                    accel_ms2 = accel_g * G_STANDARD
                    dir_v: Vector3D = res["direction_vec"]
                    throttle = min(1.0, accel_g / max(0.05, s.max_accel_g))
                    dv = dir_v * (accel_ms2 * dt)
                    s.position_m = s.position_m + s.velocity_ms * dt + dv * (0.5 * dt)
                    s.velocity_ms = s.velocity_ms + dv
                    s.forward = dir_v
                    s.delta_v_used_kps += (accel_ms2 * dt) / 1000.0
                    s.turn_burn_s += dt
                    s.turn_accel_g_sum += accel_g * dt
                    s.turn_peak_accel_g = max(s.turn_peak_accel_g, accel_g)
                    s.turn_thrust_vec_sum = s.turn_thrust_vec_sum + dir_v * (accel_g * dt)
                else:
                    throttle = 0.0
                    s.position_m = s.position_m + s.velocity_ms * dt

                # Thermal tick (real 30 s radiator travel + forced auto-extend at 100%)
                s.thermal.set_drive_throttle(throttle)
                if s.thermal.radiators_forced:
                    if s.thermal.radiator_target_extension < 0.99:
                        s.forced_override = True
                    s.thermal.radiators.command_extension(1.0, instant=False)
                elif s.thermal.radiator_mode == "auto":
                    if s.thermal.heat_percent >= s.thermal.auto_extend_pct:
                        s.thermal.radiators.command_extension(1.0, instant=False)
                    elif s.thermal.heat_percent < s.thermal.auto_extend_pct - 25.0:
                        s.thermal.radiators.command_extension(0.0, instant=False)
                s.thermal.update(dt)

            sim_t += dt

            if int(round(sim_t)) % 15 == 0:
                _record_group_samples(sim_t, turn, a_res, b_res, t_in_turn)

            # Swept inter-tick contact check against speed-scaled handoff range
            a_com_p, a_com_v = _fleet_com(alpha_ships)
            b_com_p, b_com_v = _fleet_com(beta_ships)
            rel_ab = b_com_p - a_com_p
            fleet_close_kps = (
                (a_com_v - b_com_v).dot(rel_ab * (1.0 / max(1.0, rel_ab.magnitude))) / 1000.0
            )
            handoff_m = 1000.0 * effective_handoff_range_km(
                fleet_close_kps, cfg.base_handoff_range_km, cfg.max_handoff_range_km)

            alpha_in_pts = 0.0
            beta_in_pts = 0.0
            min_pair_m = float("inf")
            min_pair: Optional[Tuple[str, str]] = None
            contact_pair: Optional[Tuple[str, str]] = None
            contact_m = float("inf")

            alpha_in_set = set()
            beta_in_set = set()
            for sa in alpha_ships:
                for sb in beta_ships:
                    d_m = _swept_min_distance_m(
                        prev_pos[sa.ship_id], sa.position_m,
                        prev_pos[sb.ship_id], sb.position_m,
                    )
                    if d_m < min_pair_m:
                        min_pair_m = d_m
                        min_pair = (sa.ship_id, sb.ship_id)
                    if d_m <= handoff_m:
                        alpha_in_set.add(sa.ship_id)
                        beta_in_set.add(sb.ship_id)
                    if d_m < contact_m and pair_makes_contact(
                        d_m, *_forecast_closest_approach(
                            sa.position_m, sa.velocity_ms, sb.position_m, sb.velocity_ms),
                        hard_km=cfg.hard_contact_range_km, base_km=cfg.base_handoff_range_km,
                    ):
                        contact_m, contact_pair = d_m, (sa.ship_id, sb.ship_id)

            alpha_in_pts = sum(s.draft_points for s in alpha_ships if s.ship_id in alpha_in_set)
            beta_in_pts = sum(s.draft_points for s in beta_ships if s.ship_id in beta_in_set)

            if (
                alpha_in_pts / alpha_total_pts >= cfg.majority_draft_fraction
                and beta_in_pts / beta_total_pts >= cfg.majority_draft_fraction
            ):
                handoff_reason = "majority_contact"
                triggering_pair = min_pair
                handoff_triggered = True
                break
            if contact_pair is not None:
                handoff_reason = "close_contact"
                triggering_pair = contact_pair
                handoff_triggered = True
                break

        turn_entry["end_s"] = round(sim_t, 1)
        turn_entry["handoff_triggered"] = handoff_triggered
        turns_log.append(turn_entry)
        # Ensure exact turn-end / handoff sample is present
        last_sample_t = next((pts[-1]["t"] for pts in group_tracks.values() if pts), -1.0)
        if abs(sim_t - last_sample_t) > 0.25:
            _record_group_samples(sim_t, turn, a_res, b_res, cfg.turn_duration_s)
        if handoff_triggered:
            break

    # Orient every ship toward the enemy fleet COM at T+0 (ready to engage)
    a_com_p, a_com_v = _fleet_com(alpha_ships)
    b_com_p, b_com_v = _fleet_com(beta_ships)
    rel_ab = b_com_p - a_com_p
    final_closing_kps = (
        (a_com_v - b_com_v).dot(rel_ab * (1.0 / max(1.0, rel_ab.magnitude))) / 1000.0
    )

    min_final_km = min(
        ((sa.position_m - sb.position_m).magnitude / 1000.0 for sa in alpha_ships for sb in beta_ships),
        default=cfg.initial_separation_km,
    )

    # Forecast when 50% of each fleet's draft value reaches handoff range (legible
    # straggler visibility when a vanguard triggers early contact)
    handoff_ref_km = effective_handoff_range_km(
        final_closing_kps, cfg.base_handoff_range_km, cfg.max_handoff_range_km
    )

    def _main_body_eta(own: List[_ApproachShip], en_p: Vector3D, en_v: Vector3D) -> Optional[float]:
        op, ov = _fleet_com(own)
        dist_km = (en_p - op).magnitude / 1000.0
        if dist_km <= handoff_ref_km:
            return 0.0
        rel = en_p - op
        close_kps = (ov - en_v).dot(rel * (1.0 / max(1.0, rel.magnitude))) / 1000.0
        if close_kps <= 0.05:
            return None
        return round((dist_km - handoff_ref_km) / close_kps, 1)

    ship_states: Dict[str, ShipHandoffState] = {}
    for s in all_ships:
        target_com = b_com_p if s.faction == "alpha" else a_com_p
        to_enemy = target_com - s.position_m
        fwd = to_enemy.normalized() if to_enemy.magnitude > 1.0 else s.forward
        ship_states[s.ship_id] = ShipHandoffState(
            ship_id=s.ship_id,
            ship_name=s.ship_name,
            ship_type=s.ship_type,
            faction=s.faction,
            group_id=s.group_id,
            position_m=s.position_m,
            velocity_ms=s.velocity_ms,
            forward=fwd,
            heat_gj=s.thermal.heatsink.current_heat_gj,
            heat_fraction=s.thermal.heat_fraction,
            radiator_extension=s.thermal.radiator_extension,
            radiator_target=s.thermal.radiator_target_extension,
            radiator_mode=s.thermal.radiator_mode,
            delta_v_used_kps=s.delta_v_used_kps,
            forced_radiator_override=s.forced_override,
        )

    return ApproachResult(
        config=cfg,
        handoff_time_s=sim_t,
        handoff_reason=handoff_reason,
        handoff_range_km=min_final_km,
        closing_speed_at_handoff_kps=final_closing_kps,
        remaining_mission_time_s=cfg.tactical_window_s,
        triggering_pair=triggering_pair,
        alpha_groups=alpha_groups,
        beta_groups=beta_groups,
        ship_states=ship_states,
        turns_log=turns_log,
        main_body_eta_s={
            "alpha": _main_body_eta(alpha_ships, b_com_p, b_com_v),
            "beta": _main_body_eta(beta_ships, a_com_p, a_com_v),
        },
        group_tracks=group_tracks,
    )

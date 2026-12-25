"""Core simulation constants, enums, and state dataclasses (extracted from simulation.py)."""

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
    from .pointdefense import PDLaser
    from .pointdefense import (
        PD_ABSORPTIVITY, PD_WALLPLUG_EFFICIENCY,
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
    from pointdefense import PDLaser
    from pointdefense import (
        PD_ABSORPTIVITY, PD_WALLPLUG_EFFICIENCY,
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

# =============================================================================
# CONSTANTS
# =============================================================================

DEFAULT_TIME_STEP = 1.0  # seconds
DEFAULT_DECISION_INTERVAL = 30.0  # seconds between LLM decision points

# Hit detection radius in meters
HIT_DETECTION_RADIUS = 50.0

# -----------------------------------------------------------------------------
# Terminal ballistics of kinetic rounds
# -----------------------------------------------------------------------------

# HIT_TOLERANCE_M (the 500 m gate around the hull a round must pass through to
# roll for a hit) and TERMINAL_DISPERSION_SIGMA_M (the geometry factor's sigma)
# live in firecontrol.py: the fire-control forecast (calculate_hit_probability)
# is the expectation of exactly this gate + roll, so both read one definition.

# -----------------------------------------------------------------------------
# Evasion tuning constants (see CombatSimulation._calculate_evasion)
# -----------------------------------------------------------------------------

# A GUIDED torpedo drives the evasion response only once it is inside this
# time-to-go. Beyond ~5 minutes the engagement geometry will change completely
# before it arrives (torpedo burns last tens of seconds, ships jink at 2-3 g),
# and reacting that early would let a single distant torpedo pin the ship
# forever. 300 s is several decision cycles of headroom over the ~60-90 s
# terminal engagements measured in the harness.
GUIDED_TORPEDO_REACT_TIME_S = 300.0

# A guided torpedo that is NOT yet closing (e.g. launched from behind, still
# accelerating) has no finite time-to-go, so gate on raw distance instead.
# 1,000 km at Poseidon-class delta-v (~18 km/s) is still ~a minute of flight.
GUIDED_TORPEDO_REACT_RANGE_M = 1_000_000.0

# Terminal armor presentation begins when time-to-impact falls below
# pad x (estimated rotation time to the thickest facing) + hold window.
# Getting caught mid-turn is the worst case - it exposes the thin lateral
# belt at an oblique angle - so the rotation budget is always padded. The
# pad depends on the NEZ:
#
# * INSIDE the torpedo's no-escape zone a miss is provably impossible, so
#   running only buys PD dwell time. Facing certainty is worth more than a
#   few more seconds of PD fire, so commit early:
#   a 2x pad on the bang-bang turn-time estimate (which ignores current
#   angular velocity and mid-fight torque damage).
# * OUTSIDE the NEZ the torpedo's accel/delta-v margins are still beatable -
#   measured runs drive pursuing torpedoes to "insufficient delta-v" - so
#   keep running until the last feasible moment: a slim 1.2x pad.
#
# NOTE deliberately NOT `terminal = nez.inside` alone: against low-g hulls a
# high-accel torpedo is inside its NEZ from ~300 s out, which would swallow
# the entire RUN phase and give up all the PD dwell time running buys.
TERMINAL_TURN_MARGIN_NEZ = 2.0
TERMINAL_TURN_MARGIN_CONTESTED = 1.2

# Inside the final seconds the ship holds its presentation regardless of
# margins: 10 s of running at 2 g changes closing speed by ~200 m/s against
# km/s-scale closures (<2% more dwell), while a late mode flip can swing the
# threat bearing out of the armor cone right at impact (observed in testing).
PRESENT_HOLD_WINDOW_S = 10.0

# RUN is only started when the hull can turn away, burn at least this long,
# and still turn back to its armour presentation before impact (see
# CombatSimulation._run_round_trip_too_late). Below it the burn buys almost
# no closure (10 s at 1 g is 0.1 km/s against km/s-scale closures) while the
# turn out and back costs the facing: a battleship that flipped tail-on to
# RUN from a salvo 70 s out could not flip back and took it in the tail.
RUN_MIN_BURN_S = 10.0

# Far from its target (more than 90 deg) a spinning ship keeps its spin's own
# axis rather than the exact great circle, as long as the swing about it
# passes within this angle of the target (_rotate_ship_toward). Covers
# WOBBLE's +-5 deg aim jitter near a flip.
SPIN_AXIS_KEEP_DEG = 10.0

# PADLOCK and a HEADING turning on a token throttle (turn first, or a held
# formation burn) steer on thrust vectoring until the nose is within this
# angle of the target and then idle the drive and finish on RCS, which has
# 21-63x less authority. The turn is planned so the ship arrives here at a
# rate RCS can stop in the remaining angle (CombatSimulation
# ._rotate_ship_toward handover_rad), and thrust vectoring stays engaged
# while the carried rate is more than RCS can stop (_attitude_needs_tv):
# handing over at a thrust-vectoring rate overshot past this angle on the
# far side, relit the drive and hunted (a frigate under PADLOCK crossed it
# ~355 times in 900 s and gained 266 m/s in 300 s).
ATTITUDE_TV_HANDOVER_DEG = 2.0

# Armour presentation (CombatSimulation._calculate_presentation_direction):
# candidate facings closer than PRESENT_CANDIDATE_MERGE_DEG to one already
# scored are skipped (a salvo's rounds arrive along nearly one bearing and
# gave dozens of near-identical candidates), and the reachable attitude of a
# spinning ship is found by bisection to 1 / 2^REACH_BISECTION_STEPS of the
# turn (at rest it is closed-form).
PRESENT_CANDIDATE_MERGE_DEG = 2.0
REACH_BISECTION_STEPS = 8

# Aim this far INSIDE the chosen armor section's arc rather than at its
# edge. Terminal jitter (bearing drift, residual angular rate) of a few
# degrees must not flip the struck section from nose to lateral.
PRESENT_ARC_MARGIN_DEG = 10.0

# Throttle modifier while presenting armor. A token 5% burn keeps the main
# engines lit so thrust vectoring stays available: TV+RCS turns ~20x faster
# than RCS alone (2.445 + 0.123 vs 0.123 deg/s^2 for a corvette). The linear
# velocity this adds during a ~20 s terminal window is at most a few tens of
# m/s against km/s-scale closing speeds - negligible closure cost for a
# several-fold faster turn. (Same trick PADLOCK uses.)
PRESENT_THROTTLE_MOD = 0.05

# Ballistic threats (slugs, seeker-killed torpedoes) are only actionable
# inside this time-to-closest-approach window; beyond it a lateral jink is
# wasted delta-v because the shooter/geometry will have changed.
BALLISTIC_THREAT_HORIZON_S = 60.0

# Ballistic EVADE needs time: EVASION_TURN_ALLOWANCE_S to swing the nose off
# the line of fire, then at least EVASION_MIN_JINK_S of lateral burn. A round
# closer than their sum is tanked or braced for instead (see
# _ballistic_evasion_decision). The fire-control forecast reads the same
# numbers (CombatSimulation.target_motion) so it never credits a dodge the
# evasion would not fly.
EVASION_TURN_ALLOWANCE_S = 5.0
EVASION_MIN_JINK_S = 2.0

# Evade overlay on a burning order (see the module docstring): the drive keeps
# the order's throttle and evasion swings the thrust axis inside this cone
# around the burn line. The nose arc less the presentation margin: a round
# down the burn line still strikes the nose armour at the cone edge. Along-
# track share at the edge cos(20) = 0.94, sideways sin(20) = 0.34.
EVADE_BURN_CONE_DEG = NOSE_HIT_ANGLE_THRESHOLD - PRESENT_ARC_MARGIN_DEG
# A new swing aim every max(MIN, SHARE x the edge-to-edge swing time from
# rest on thrust vectoring): the hull is retargeted before it settles, so it
# is always turning at its own authority and never holds an attitude the
# shooter's lead can extrapolate (a swing held for a whole edge-to-edge cycle
# was hit twice as often: destroyer across 3 gun ships, 19.8 % -> 12.7 % of
# rounds). A hull that cannot cross the whole cone within MAX swings the
# widest cone it can cross in MAX.
EVADE_BURN_CYCLE_MIN_S = 4.0
EVADE_BURN_CYCLE_SHARE = 0.5
EVADE_BURN_CYCLE_MAX_S = 30.0
# What the order flies this tick must be at least this throttle to count as a
# burn; below it (range-keeping trims, a coast) the order is engine-off for
# the overlay. Formation-matched burns go down to ~0.25 (a corvette matched
# to a dreadnought).
EVADE_BURN_MIN_THROTTLE = 0.1
# A range keeper turning onto its correction under the overlay burns its
# feed-forward share (_turn_then_burn evade=True) until it is round, then the
# correction: fire control prices its dodge at that share plus this fraction
# of the rest (fitted: harness hold_dodge, tests/test_fire_control_calibration).
KEEPER_TURN_DODGE_SHARE = 0.5
# Armour swing (TANK / BRACE / PRESENT on a burning order): the burn line plus
# this many points on the cone edge are scored.
EVADE_BURN_ARMOUR_AZIMUTHS = 8
# The swing runs continuously while the ship is under fire (gun rounds or
# blinded torpedoes inbound at it) or an armed enemy gun ship is within this
# range: a round is led onto the target's predicted position a whole flight
# time before it arrives, so what defeats it is being unpredictable for the
# whole flight, not a reaction to rounds already a few seconds out. 400 km
# is the doctrine P(hit) table's last column (a destroyer holding course is
# hit 7 % / 1 % by spinals / turrets there).
EVADE_BURN_GUN_REACH_KM = 400.0
# Inbound rounds whose approach is within this angle of the burn line (fore
# or aft) do not define a side to dodge to: any point of the cone moves the
# ship off their line, so the swing then picks its cone azimuth at random
# per cycle.
EVADE_BURN_ALONG_LINE_DEG = 30.0

# Commander threat display (status only, never steers the ship): a
# seeker-killed torpedo counts as a threat to a ship only when its straight-
# line closest approach passes within WRECK_THREAT_MISS_KM of it inside the
# next WRECK_THREAT_HORIZON_S. Counting every blinded round in the battle
# (including the ship's OWN side's, drifting away 300 km off) told captains
# "Incoming threats: 6" next to "INBOUND ORDNANCE: none" and sent them into
# EVADE against nothing. The horizon spans the next decision plus one, so a
# wreck that will arrive before the captain decides again is always listed.
WRECK_THREAT_MISS_KM = 5.0
WRECK_THREAT_HORIZON_S = 120.0

# EVADE with no actionable threat (execution mode WOBBLE) jinks around the
# ship's CURRENT course instead of chasing anyone: the velocity it had when
# it fell into WOBBLE is latched and held, and every WOBBLE_JINK_CYCLE_S a
# fresh random offset (perpendicular to that course, drawn from a throwaway
# RNG keyed on seed/ship/cycle so seeded battles and the prediction shadow
# reproduce it) of WOBBLE_JINK_ACCEL_S seconds of the ship's acceleration is
# added to the held velocity. The ship burns toward that target velocity with
# a WOBBLE_HOLD_TAU_S time constant. Net effect: a bounded weave (a corvette
# at full throttle strays ~0.1 km/s from its course) with no mean change of
# course or closure - "hold the wall" stays a wall.
WOBBLE_JINK_CYCLE_S = 8.0
WOBBLE_JINK_ACCEL_S = 4.0
WOBBLE_HOLD_TAU_S = 2.0
# Inside this velocity error the ship coasts instead of chattering.
WOBBLE_DEADBAND_MPS = 5.0
# Below this speed there is no meaningful course to jink around: the weave is
# then laid out across the line of sight to the nearest enemy.
WOBBLE_MIN_COURSE_MPS = 50.0
# Token throttle while turning (thrust vectoring needs a lit drive); the same
# trick as PRESENT_THROTTLE_MOD and PADLOCK.
MANEUVER_TURN_THROTTLE = 0.05
# Recoil trim: a gun kick (src/impact_physics.py gun_recoil) that would keep
# RCS busy for longer than this is stopped with the drive instead - a puff at
# most MANEUVER_TURN_THROTTLE strong for a tick, the engine bells swung against
# the kick (pitch and yaw together, roll against each other). Without it a
# capital ship that coasts and fires abeam is turned by its own guns: with the
# keel guns of the old hulls a siege dreadnought by ~120 deg in five minutes, a
# battleship by ~55; its turrets still roll a dreadnought ~30 deg out of the
# attitude that lets them bear.
RECOIL_TRIM_RCS_S = 5.0
_WOBBLE_JINK_SALT = 0x77AB_B1E5

# HEADING turns first, then burns: the main drive thrusts along the nose, so
# full throttle while the nose is still swinging round spends delta-v in the
# wrong direction (a 180-degree flip at full burn used to throw a corvette
# ~0.3 km/s sideways). Outside this cone the ship turns on a token throttle;
# inside it the ordered throttle applies. Throttle 0 is attitude-only: the
# nose turns on RCS alone and the velocity does not change at all.
HEADING_BURN_CONE_DEG = 10.0

# HEADING toward a point / ship (toward_point, toward_ship) goes THERE and
# stops: it is flown by the range-keeping controller below (burn along the
# velocity change that heads for the aim, nulling sideways drift, then flip
# and brake in time), not by pointing the nose at the bearing - with any
# sideways velocity that only circles the aim. A point is reached when the
# ship holds within this distance of it; a ship is joined this far off it,
# matching its velocity (falling in alongside, not ramming).
HEADING_POINT_ARRIVAL_M = 2000.0

# Range keeping: INTERCEPT with a standoff / arrival speed, and HOLD_RANGE.
# Plain INTERCEPT never brakes - it builds closure until it passes through the
# target. Range keeping flies latched phases instead (Maneuver._range_phase):
#   CLOSE/OPEN  head for the wanted range at up to the speed that can still
#               be stopped there, nulling sideways drift,
#   ARRIVE      flip and burn against the relative velocity once the flip plus
#               the stopping distance at the current closing speed have used
#               up the range still to go (src/maneuvers.py kinematics),
#   HOLD        keep the range: null the relative velocity, nudge onto it.
# The stop is planned on this share of the deceleration the ship can make
# against the target (its own, less his burn toward it), so a nose still
# settling or engine damage mid-brake does not overshoot. When he out-burns
# that there is no stop to plan: the ship matches his burn (HOLD) instead of
# closing, buying the time it can.
RANGE_BRAKE_ACCEL_FRACTION = 0.8
# Exception: when the target is range keeping too (two ships closing to one
# standoff), his "charge" is his own CLOSE burn and he will brake as well -
# planning on what is left would have both ships back away from each other.
# The plan is then never below this share of our deceleration.
RANGE_MIN_PLAN_FRACTION = 0.3
# An INTERCEPT arrival speed (arrival_closing_mps) is capped so that the
# overshoot past the standoff can be stopped within this share of the
# standoff - a fast arrival never flies through the target. It applies to
# the FIRST arrival only; once the range has been held, re-approaches arrive
# matched.
RANGE_ARRIVAL_ROOM_FRACTION = 0.5
# ...plus this many seconds of travel at the current closing speed.
RANGE_BRAKE_MARGIN_S = 3.0
# HOLD takes over within this range error (from a standing start, or once
# ARRIVE has killed the closure) and hands back past RANGE_HOLD_EXIT_M.
RANGE_HOLD_ZONE_M = 2000.0
RANGE_HOLD_EXIT_M = 8000.0
# ARRIVE gives up and re-closes (a fleeing target) only when the speed toward
# the wanted range drops below this share of the fastest still-stoppable one:
# the gap keeps the ship from flipping back and forth.
RANGE_RECLOSE_FRACTION = 0.5
# ARRIVE is done once the closing speed is down to the arrival speed plus
# this, on the side of the wanted range it came from. Having crossed the
# range it keeps braking until the relative motion along the line is this
# small (the overshoot is stopped, not read as "arrived").
RANGE_ARRIVED_MPS = 10.0
# HOLD: inside RANGE_HOLD_DEADZONE_M of the wanted range only the relative
# velocity is cancelled; beyond it the ship drifts back toward the range at
# |error| / RANGE_HOLD_TAU_S (capped by what it can still stop from). The
# relative velocity error is closed with a RANGE_HOLD_VEL_TAU_S time constant,
# and inside RANGE_HOLD_DEADBAND_MPS the ship coasts instead of chattering.
RANGE_HOLD_DEADZONE_M = 1000.0
RANGE_HOLD_TAU_S = 30.0
RANGE_HOLD_VEL_TAU_S = 4.0
RANGE_HOLD_DEADBAND_MPS = 5.0

# Execution modes the evasion overlay (Maneuver.evade) reports while it has
# the helm; anything else is the base maneuver flying.
EVASION_OVERLAY_MODES = frozenset({'EVADE', 'TANK', 'BRACE', 'RUN', 'PRESENT'})

# Two-stage ship death. A killing blow that does not destroy the reactor
# leaves a combat-dead hulk whose containment is failing: it tumbles adrift,
# torches sputtering, for a random 0..DYING_MAX_DURATION_S before the reactor
# detonates. Ordnance that strikes the hulk vents more of the containment -
# every GJ of damage brings the detonation forward by
# DYING_HIT_TIME_BURN_S_PER_GJ seconds - and a hit that destroys the reactor
# outright detonates it immediately.
DYING_MAX_DURATION_S = 30.0
DYING_HIT_TIME_BURN_S_PER_GJ = 0.25
# Uncontrolled residual attitude drift of the dying hulk (deg/s) - slow
# tumble, not a spin: attitude thrusters are dead and only the impulse that
# killed the ship is left in the airframe.
DYING_TUMBLE_RATE_MIN_DEG_S = 1.0
DYING_TUMBLE_RATE_MAX_DEG_S = 5.0
# Torch flicker: the drive relights and dies at random as plasma feed
# stutters. Mean seconds between on/off flips, and the throttle band a
# sputtering torch can still produce.
DYING_TORCH_TOGGLE_MEAN_S = 2.0
DYING_TORCH_THROTTLE_MIN = 0.05
DYING_TORCH_THROTTLE_MAX = 0.35


# =============================================================================
# EVENT TYPES
# =============================================================================

class SimulationEventType(Enum):
    """Types of events that can occur during simulation."""
    # Projectile events
    PROJECTILE_LAUNCHED = auto()
    PROJECTILE_IMPACT = auto()
    PROJECTILE_MISS = auto()
    TORPEDO_LAUNCHED = auto()
    TORPEDO_IMPACT = auto()
    TORPEDO_INTERCEPTED = auto()
    TORPEDO_FUEL_EXHAUSTED = auto()
    TORPEDO_RETARGETED = auto()
    # The round's torch lit at the end of its launch sequence
    # (src/torpedo_launch.py; recorded as torpedo_ignition).
    TORPEDO_IGNITION = auto()

    # Maneuver events
    COMMAND_STATUS = auto()
    WEAPON_STATUS = auto()
    EXECUTION_STATE = auto()
    MANEUVER_STARTED = auto()
    MANEUVER_COMPLETED = auto()

    # Damage events
    DAMAGE_TAKEN = auto()
    MODULE_DAMAGED = auto()
    MODULE_DESTROYED = auto()
    SHIP_DYING = auto()
    SHIP_DESTROYED = auto()
    ARMOR_PENETRATED = auto()

    # Thermal events
    THERMAL_WARNING = auto()
    THERMAL_CRITICAL = auto()
    HEAT_WARNING = auto()        # upward crossing of a HEAT_WARNING_LEVELS level
    REACTOR_MELTDOWN = auto()    # heat >= REACTOR_MELTDOWN_HEAT_FRACTION
    RADIATOR_EXTENDED = auto()
    RADIATOR_RETRACTED = auto()
    RADIATOR_DAMAGED = auto()

    # Point defense events
    PD_ENGAGED = auto()
    PD_TORPEDO_DISABLED = auto()
    PD_TORPEDO_DESTROYED = auto()
    PD_SLUG_DAMAGED = auto()
    PD_SLUG_DESTROYED = auto()

    # Battle-damage consequences (src/battle_damage.py; recorded under the
    # lower-cased name, see docs/pass-5-recording-additions.md)
    MOUNT_DAMAGED = auto()       # a gun mount / PD turret degraded or knocked out
    REACTOR_BLAST = auto()       # a dead ship's reactor detonation and what it caught
    BLAST_DAMAGE = auto()        # one ship caught in a reactor blast
    MAGAZINE_COOKOFF = auto()    # a destroyed magazine burned rounds / blew neighbours

    # Control events
    DECISION_POINT_REACHED = auto()
    COMMAND_ISSUED = auto()

    # Battle flow events
    SIMULATION_STARTED = auto()
    SIMULATION_ENDED = auto()

    # Drive plume wash (src/drive_plume.py): a ship in another ship's exhaust
    PLUME_WASH = auto()
    CREW_RADIATION = auto()      # a crew's plume radiation dose crossed a threshold
    DRIVE_INTERLOCK = auto()     # the drive interlock started / stopped limiting a throttle
    # Weapon arcs (src/weapon_arcs.py): a mount with a target is masked by
    # the ship's own hull (entry after MOUNT_MASKED_REPORT_S, and exit)
    MOUNT_MASKED = auto()
    # Point defence melted through a torpedo's tank: the escaping propellant
    # threw the round off its course (src/sim_pointdefense.py)
    TORPEDO_TANK_BREACH = auto()
    TORPEDO_DAMAGE = auto()
    TORPEDO_BUMP = auto()


# =============================================================================
# SIMULATION EVENT
# =============================================================================

@dataclass
class SimulationEvent:
    """
    An event that occurs during simulation.

    Events are recorded for analysis and can be used to reconstruct
    the battle timeline.

    Attributes:
        event_type: The type of event.
        timestamp: Simulation time when event occurred (seconds).
        ship_id: ID of the ship involved (if applicable).
        target_id: ID of the target (if applicable).
        data: Additional event-specific data.
    """
    event_type: SimulationEventType
    timestamp: float
    ship_id: Optional[str] = None
    target_id: Optional[str] = None
    data: dict = field(default_factory=dict)

    def __str__(self) -> str:
        ship_str = f"[{self.ship_id}]" if self.ship_id else ""
        target_str = f" -> {self.target_id}" if self.target_id else ""
        return f"T+{self.timestamp:.1f}s {ship_str} {self.event_type.name}{target_str}"


# =============================================================================
# MANEUVER TYPES
# =============================================================================

class ManeuverType(Enum):
    """Types of maneuvers a ship can execute."""
    BURN = auto()           # Constant thrust burn
    ROTATE = auto()         # Rotate to new heading
    EVASIVE = auto()        # Random evasive pattern
    INTERCEPT = auto()      # Intercept course toward target
    BRAKE = auto()          # Deceleration burn
    MAINTAIN = auto()       # Hold current course (coast, no thrust)
    HEADING = auto()        # Fly in a specific 3D direction
    PADLOCK = auto()        # Track target with nose, no thrust (coast while aiming)
    HOLD_RANGE = auto()     # Keep a set range to a target (close/open to it, then hold)


def maneuver_reacts_to_threats(maneuver: Optional['Maneuver']) -> bool:
    """
    True when the maneuver steers by incoming threats: EVASIVE always, any
    other maneuver when it carries the evasion overlay (Maneuver.evade).
    The prediction shadow uses this to decide which ships need the threats.
    """
    if maneuver is None:
        return False
    return (maneuver.maneuver_type == ManeuverType.EVASIVE
            or bool(getattr(maneuver, 'evade', None)))


def fire_control_record(solution: FiringSolution) -> Optional[dict]:
    """
    The fire-control forecast's inputs for one shot, recorded on shot_fired
    as 'fc' (scripts/fire_control_calibration.py re-evaluates the model from
    them): track probability and displacement sigma, plus the TargetMotion -
    acceleration, dodge throttle (None = does not dodge), whether it flies
    EVASIVE, missed jink burn, pending HEADING burn and - for the evade
    overlay on a burning order - the swing's sideways acceleration.
    """
    motion = solution.target_motion
    if motion is None:
        return None
    return {
        'track': round(solution.track_probability, 4),
        'sigma_m': round(solution.displacement_sigma_m, 1),
        'a': round(motion.accel_ms2, 3),
        'dodge': round(motion.dodge_throttle, 2) if motion.dodges else None,
        'evasive': motion.evasive,
        'jink': round(motion.jink_accel_ms2, 3),
        'pend': round(motion.pending_burn_ms2, 3),
        'pend_in': round(motion.pending_burn_in_s, 2),
        'stale': round(motion.stale_burn_ms2, 3),
        'react': motion.reacting,
        **({'swing': round(motion.swing_ms2, 3)} if motion.swing_ms2 > 0.0 else {}),
    }


@dataclass
class Maneuver:
    """
    A maneuver being executed by a ship.

    Attributes:
        maneuver_type: Type of maneuver.
        start_time: Simulation time when maneuver started.
        duration: Total duration in seconds (0 = indefinite).
        throttle: Throttle setting (0.0 to 1.0).
        direction: Thrust or rotation direction.
        target_id: Target ship ID for intercept maneuvers.
        heading_direction: Direction dict for HEADING maneuvers {x, y, z}.

    Every field after hold_velocity_t is optional and None by default; a
    maneuver that sets none of them flies exactly as before they existed.
    """
    maneuver_type: ManeuverType
    start_time: float
    duration: float = 0.0
    throttle: float = 1.0
    direction: Optional[Vector3D] = None
    target_id: Optional[str] = None
    heading_direction: Optional[Dict[str, float]] = None
    evasion_intensity: str = "MODERATE"
    # HEADING only: hold the main burn (turn, then wait nose-on) until this
    # sim time. Formation orders set it so every hull starts burning together
    # after the slowest one has finished its turn.
    burn_start_time: Optional[float] = None
    # EVASIVE/WOBBLE runtime state: the course (velocity) being held and the
    # last tick it was held on (see WOBBLE_JINK_CYCLE_S).
    hold_velocity: Optional[Vector3D] = None
    hold_velocity_t: float = -1.0
    # HEADING toward a POINT (world frame, km) or toward a SHIP: flies there
    # and stops (range keeping onto the point / alongside the ship, see
    # HEADING_POINT_ARRIVAL_M); heading_direction is rewritten every tick to
    # the CURRENT bearing for consumers. Throttle 0 only turns the nose onto
    # that bearing. Coasts if the ship is gone.
    heading_point_km: Optional[Dict[str, float]] = field(default=None, metadata=OMIT_IF_NONE)
    heading_target_id: Optional[str] = field(default=None, metadata=OMIT_IF_NONE)
    # INTERCEPT arrival control: stop closing at this range (m) and hold it /
    # cross it at no more than this closing speed (m/s). Either one switches
    # INTERCEPT from "burn to the end" to range keeping (RANGE_* constants).
    standoff_m: Optional[float] = field(default=None, metadata=OMIT_IF_NONE)
    arrival_closing_mps: Optional[float] = field(default=None, metadata=OMIT_IF_NONE)
    # HOLD_RANGE: the range (m) to keep to target_id; None = the range at the
    # first tick (cancel closure where you are).
    hold_range_m: Optional[float] = field(default=None, metadata=OMIT_IF_NONE)
    # Evasion overlay for any non-EVASIVE maneuver: 'full' hands the helm to
    # threat-aware evasion (RUN/PRESENT/jink) whenever a threat is actually
    # inbound; 'dodge' does the same except it never RUNs from a guided
    # torpedo (keeps closing, presents armor in the final seconds). With no
    # threat the base maneuver flies.
    evade: Optional[str] = field(default=None, metadata=OMIT_IF_NONE)
    # Optional on a fixed HEADING or EVASIVE. A missing mode preserves the
    # original autopilot in recorded commands. Continuous keeps the ordered
    # drive setting throughout the turn, subject to normal ship limits.
    burn_mode: Optional[str] = field(default=None, metadata=OMIT_IF_NONE)
    # World-space centre of a continuous weave, retained across renewals.
    _weave_axis: Optional[Vector3D] = field(default=None, repr=False)
    # Range-keeping runtime state, carried over when the same order is renewed
    # (see _carry_range_keeping): the phase (CLOSE/OPEN/ARRIVE/HOLD), the side
    # of the wanted range ARRIVE started from (+1 outside, -1 inside) and
    # whether the range has been held yet (the arrival speed is spent then).
    # Underscored: not part of the recorded command.
    _range_phase: Optional[str] = field(default=None, repr=False)
    _range_side: Optional[float] = field(default=None, repr=False)
    _range_arrived: bool = field(default=False, repr=False)

    @property
    def range_keeping(self) -> bool:
        """INTERCEPT with arrival control, or HOLD_RANGE."""
        if self.maneuver_type == ManeuverType.HOLD_RANGE:
            return True
        return (self.maneuver_type == ManeuverType.INTERCEPT
                and (self.standoff_m is not None or self.arrival_closing_mps is not None))

    @property
    def live_heading(self) -> bool:
        """HEADING toward a point or a ship (flown by range keeping)."""
        return (self.maneuver_type == ManeuverType.HEADING
                and (self.heading_point_km is not None or self.heading_target_id is not None))

    @property
    def steers_to_aim(self) -> bool:
        """Range keeping or a live heading: flown by _keep_range."""
        return self.range_keeping or self.live_heading

    def is_complete(self, current_time: float) -> bool:
        """Check if maneuver has completed."""
        if self.duration <= 0:
            return False
        return current_time >= self.start_time + self.duration


# =============================================================================
# ATTITUDE CONTROL
# =============================================================================

@dataclass
class AttitudeControlSpecs:
    """
    Attitude control specifications for a ship.

    Stores angular acceleration capabilities from thrust vectoring and RCS,
    used for realistic bang-bang rotation control.

    Attributes:
        moment_of_inertia_kg_m2: Ship's moment of inertia (kg*m^2)
        tv_angular_accel_deg_s2: Angular acceleration from thrust vectoring (deg/s^2)
        tv_max_angular_vel_deg_s: Max angular velocity with thrust vectoring (deg/s)
        rcs_angular_accel_deg_s2: Angular acceleration from RCS only (deg/s^2)
        rcs_max_angular_vel_deg_s: Max angular velocity with RCS only (deg/s)
    """
    moment_of_inertia_kg_m2: float = 700_645_833  # Default: corvette
    tv_angular_accel_deg_s2: float = 2.445  # Thrust vectoring (requires engines)
    tv_max_angular_vel_deg_s: float = 14.83
    rcs_angular_accel_deg_s2: float = 0.1227  # RCS only (engines off)
    rcs_max_angular_vel_deg_s: float = 3.32

    def get_angular_accel(self, engines_on: bool) -> float:
        """Get available angular acceleration in rad/s^2."""
        if engines_on:
            # TV + RCS combined
            return math.radians(self.tv_angular_accel_deg_s2 + self.rcs_angular_accel_deg_s2)
        else:
            # RCS only
            return math.radians(self.rcs_angular_accel_deg_s2)

    def get_max_angular_vel(self, engines_on: bool) -> float:
        """Get max angular velocity in rad/s."""
        if engines_on:
            return math.radians(self.tv_max_angular_vel_deg_s)
        else:
            return math.radians(self.rcs_max_angular_vel_deg_s)


@dataclass
class RotationState:
    """
    Tracks the state of an ongoing rotation maneuver.

    Implements bang-bang control: accelerate to midpoint, then decelerate.

    Attributes:
        target_direction: The direction we're rotating toward
        initial_direction: Direction when rotation started
        total_angle_rad: Total angle to rotate
        current_angular_vel_rad_s: Current angular velocity (rad/s)
        rotation_axis: Axis of rotation (normalized)
        phase: 'accelerate', 'decelerate', or 'complete'
    """
    target_direction: Vector3D
    initial_direction: Vector3D
    total_angle_rad: float
    current_angular_vel_rad_s: float = 0.0
    rotation_axis: Vector3D = field(default_factory=Vector3D.zero)
    phase: str = "accelerate"

    def angle_remaining(self, current_forward: Vector3D) -> float:
        """Calculate remaining angle to target in radians."""
        return current_forward.angle_to(self.target_direction)

    def is_complete(self, current_forward: Vector3D, tolerance_rad: float = 0.01) -> bool:
        """Check if rotation is complete."""
        return (self.angle_remaining(current_forward) < tolerance_rad and
                abs(self.current_angular_vel_rad_s) < 0.01)


# =============================================================================
# WEAPON STATE
# =============================================================================

@dataclass
class WeaponState:
    """
    State of a weapon system on a ship.

    Attributes:
        weapon: The weapon specification.
        ammo_remaining: Current ammunition count.
        cooldown_remaining: Time until weapon can fire again (seconds).
        is_operational: Whether the weapon is functional.
        current_aim_direction: Current turret aim direction (for turreted weapons).
        mount_position: Position on hull {'x': 0-1, 'side': str}.
        slot_name: Identifier for this weapon slot.
    """
    weapon: Weapon
    ammo_remaining: int
    cooldown_remaining: float = 0.0
    is_operational: bool = True
    current_aim_direction: Optional[Vector3D] = None
    mount_position: Optional[dict] = None
    slot_name: str = ""
    salvo_index: int = 0  # Index of the NEXT shot; holds across fire-control pauses.
    # Cooldown multiplier of an irradiated (impaired) crew, src/drive_plume.py.
    crew_cycle_factor: float = 1.0
    shots_fired: int = 0  # Lifetime count for cosmetic barrel alternation.
    # Mount state (src/weapon_arcs.MountState) once the ship's arcs are attached.
    mount: Any = field(default=None, repr=False, compare=False)
    # Mount health 0-100 (src/battle_damage.py): a damaged mount cycles slower
    # (mount_cooldown_factor), at 0 the weapon is knocked out.
    mount_health: float = 100.0

    def can_fire(self) -> bool:
        """Check if weapon can fire."""
        return (
            self.is_operational and
            self.ammo_remaining > 0 and
            self.cooldown_remaining <= 0
        )

    def fire(self) -> bool:
        """Commit one shot. Paused salvos resume without skipped/catch-up shots."""
        if not self.can_fire():
            return False
        self.ammo_remaining -= 1
        self.cooldown_remaining = self._cooldown_after_shot(self.salvo_index)
        self.salvo_index = (self.salvo_index + 1) % self.weapon.salvo_size
        self.shots_fired += 1
        return True

    def _cooldown_after_shot(self, salvo_index: int) -> float:
        if salvo_index + 1 < self.weapon.salvo_size:
            base = self.weapon.intra_salvo_cooldown_s
        else:
            base = self.weapon.cooldown_s
        if self.mount_health < 100.0:
            base = base * battle_damage.mount_cooldown_factor(self.mount_health)
        if self.crew_cycle_factor != 1.0:
            base = base * self.crew_cycle_factor
        return base

    def shots_in_window(self, duration_s: float) -> int:
        """Timing/ammo ceiling before the next checkpoint, excluding its endpoint.

        Assumes fire control stays open and power/heat permit each shot. Does not
        mutate the salvo, consume ammunition, or draw from the battle RNG.
        """
        if not self.is_operational:
            return 0
        time_s = max(0.0, self.cooldown_remaining)
        index = self.salvo_index
        shots = 0
        while time_s < duration_s and shots < self.ammo_remaining:
            shots += 1
            time_s += self._cooldown_after_shot(index)
            index = (index + 1) % self.weapon.salvo_size
        return shots

    def update(self, dt: float) -> None:
        """Update cooldown timer."""
        if self.cooldown_remaining > 0:
            self.cooldown_remaining = max(0.0, self.cooldown_remaining - dt)

    def is_target_in_arc(self, ship_forward: Vector3D, target_direction: Vector3D) -> bool:
        """
        Check if target is within weapon's firing arc.

        Args:
            ship_forward: Ship's forward direction vector.
            target_direction: Direction to target (normalized).

        Returns:
            True if target is within weapon's arc.
        """
        # Calculate angle from ship forward to target
        angle_to_target = ship_forward.angle_to(target_direction)
        angle_deg = math.degrees(angle_to_target)

        # Determine the weapon's boresight direction based on facing
        if self.weapon.facing == "rear":
            # Rear-facing weapons: boresight is opposite of forward
            # Target is in arc if angle from forward is > (180 - pivot_range)
            min_angle = 180.0 - self.weapon.pivot_range_deg
            return angle_deg >= min_angle
        else:
            # Forward-facing weapons: target in arc if angle from forward < pivot_range
            return angle_deg <= self.weapon.pivot_range_deg

    def calculate_fire_direction(
        self,
        ship_forward: Vector3D,
        ship_velocity: Vector3D,
        target_position: Vector3D,
        target_velocity: Vector3D,
        shooter_position: Vector3D,
        target_acceleration: Optional[Vector3D] = None
    ) -> Optional[Vector3D]:
        """
        Calculate the direction to fire this weapon.

        For turreted weapons: calculates lead and checks arc.
        For fixed weapons: fires along ship forward (with gimbal adjustment).

        Args:
            target_acceleration: Optional target acceleration in m/s^2.
                If provided, uses quadratic prediction for better lead calculation
                against maneuvering targets.

        Returns:
            Fire direction vector, or None if target not in arc.
        """
        # Direction to target
        to_target = (target_position - shooter_position)
        distance = to_target.magnitude
        if distance < 1.0:
            return None
        target_dir = to_target.normalized()

        # Check if target is in arc
        if not self.is_target_in_arc(ship_forward, target_dir):
            return None

        tof = intercept_time(to_target, target_velocity - ship_velocity,
                             self.weapon.muzzle_velocity_kps * 1000, target_acceleration)
        if tof is None:
            return None
        accel = target_acceleration or Vector3D.zero()
        lead_dir = (to_target + (target_velocity - ship_velocity) * tof
                    + accel * (0.5 * tof * tof)).normalized()
        self.current_aim_direction = lead_dir

        if self.weapon.is_turreted:
            return lead_dir if self.is_target_in_arc(ship_forward, lead_dir) else None
        else:
            # Check if lead direction is within gimbal range of ship forward
            lead_angle_deg = math.degrees(ship_forward.angle_to(lead_dir))

            if lead_angle_deg <= self.weapon.pivot_range_deg:
                # Lead is within gimbal range - use full lead
                return lead_dir
            elif lead_angle_deg <= self.weapon.pivot_range_deg * 2:
                # Lead is slightly outside gimbal - aim at gimbal limit toward lead
                # Blend ship_forward toward lead_dir, limited by gimbal
                # Calculate the direction from forward toward lead, limited by gimbal
                gimbal_fraction = self.weapon.pivot_range_deg / lead_angle_deg
                adjusted_dir = (ship_forward * (1 - gimbal_fraction) + lead_dir * gimbal_fraction).normalized()
                return adjusted_dir
            else:
                # Target too far off-axis even with lead - can't fire
                return None

    def _calculate_lead_direction(
        self,
        shooter_position: Vector3D,
        shooter_velocity: Vector3D,
        target_position: Vector3D,
        target_velocity: Vector3D,
        target_acceleration: Optional[Vector3D] = None
    ) -> Vector3D:
        """
        Calculate intercept direction with proper lead.

        Solves for the earliest intercept point, accounting for:
        - Relative velocity between shooter and target
        - Target acceleration (if provided) using quadratic prediction

        In shooter's reference frame:
        - Projectile travels at muzzle_speed in aim direction
        - Target moves at relative velocity + acceleration
        - Solve the quadratic or quartic intercept equation

        Args:
            target_acceleration: Optional acceleration in m/s^2. If provided,
                uses quadratic extrapolation: pos(t) = pos + vel*t + 0.5*accel*t²
        """
        rel_pos = target_position - shooter_position
        rel_vel = target_velocity - shooter_velocity
        tof = intercept_time(rel_pos, rel_vel, self.weapon.muzzle_velocity_kps * 1000,
                             target_acceleration)
        if tof is None:
            return rel_pos.normalized()
        accel = target_acceleration or Vector3D.zero()
        aim_dir = (rel_pos + rel_vel * tof + accel * (0.5 * tof * tof)).normalized()
        self.current_aim_direction = aim_dir
        return aim_dir

    def _calculate_lead_direction_linear(
        self,
        rel_pos: Vector3D,
        rel_vel: Vector3D,
        muzzle_mps: float
    ) -> Vector3D:
        """
        Calculate lead direction assuming constant velocity (no acceleration).

        Uses closed-form quadratic solution for faster computation when
        target is not accelerating.
        """
        tof = intercept_time(rel_pos, rel_vel, muzzle_mps)
        if tof is None:
            return rel_pos.normalized()
        aim_dir = (rel_pos + rel_vel * tof).normalized()
        self.current_aim_direction = aim_dir
        return aim_dir


# =============================================================================
# POINT DEFENSE STATE
# =============================================================================

@dataclass
class PDLaserState:
    """
    State of a point defense laser turret on a ship.

    Attributes:
        laser: The PDLaser specification.
        cooldown_remaining: Time until a new burst can start (seconds).
        is_operational: Whether the PD laser is functional.
        current_target_id: ID of torpedo/slug being engaged.
        heat_delivered_j: Total heat delivered to current target.
        turret_name: Identifier for this PD turret.
        burst_energy_j: Beam energy remaining in the current burst (joules).
            The continuous-dwell path discharges the turret capacitor into
            this reservoir when a burst starts, then emits from it at
            laser.power_w each tick - so the beam is a burst of continuous
            energy rather than an instantaneous fixed-value shot.
    """
    laser: PDLaser
    cooldown_remaining: float = 0.0
    is_operational: bool = True
    current_target_id: Optional[str] = None
    heat_delivered_j: float = 0.0
    turret_name: str = "PD-1"
    burst_energy_j: float = 0.0
    # Turret health 0-100 (src/battle_damage.py); at 0 the turret is lost.
    mount_health: float = 100.0
    # Mount state (src/weapon_arcs.MountState) once the ship's arcs are attached.
    mount: Any = field(default=None, repr=False, compare=False)

    def can_fire(self) -> bool:
        """Check if PD laser can engage."""
        return self.is_operational and self.cooldown_remaining <= 0

    def can_dwell(self) -> bool:
        """
        Check if the turret can put beam energy on a target this tick:
        either mid-burst (reservoir not yet emitted) or ready to start a
        new burst.
        """
        return self.is_operational and (
            self.burst_energy_j > 0.0 or self.cooldown_remaining <= 0
        )

    def engage(self) -> bool:
        """Attempt to fire the PD laser. Returns True if successful."""
        if not self.can_fire():
            return False
        self.cooldown_remaining = self.laser.cooldown_s
        return True

    def update(self, dt: float) -> None:
        """Update cooldown timer."""
        if self.cooldown_remaining > 0:
            self.cooldown_remaining = max(0.0, self.cooldown_remaining - dt)

    def reset_target(self) -> None:
        """Reset target tracking when target is destroyed or out of range."""
        self.current_target_id = None
        self.heat_delivered_j = 0.0


# =============================================================================
# SHIP COMBAT STATE
# =============================================================================

@dataclass
class ShipCombatState:
    """
    Complete combat state for a ship in the simulation.

    This class tracks all aspects of a ship during combat:
    - Kinematic state (position, velocity, orientation)
    - Propulsion state (delta-v, propellant)
    - Thermal state (heat sink, radiators)
    - Weapon states (cooldowns, ammo)
    - Damage state (armor, modules)
    - Current maneuver

    Attributes:
        ship_id: Unique identifier for this ship.
        ship_type: Ship class (e.g., 'destroyer', 'cruiser').
        faction: Faction identifier for friend/foe determination.
        kinematic_state: Physics state (position, velocity, etc.).
        thermal_system: Heat management system.
        armor: Ship armor configuration.
        module_layout: Internal module arrangement.
        geometry: Ship geometry for hit calculations.
        weapons: Dict of weapon slot to weapon state.
        torpedo_launcher: Ship's torpedo launcher system.
        point_defense: List of point defense laser turrets.
        current_maneuver: Currently executing maneuver.
        is_destroyed: Whether ship has been destroyed.
        kill_credit: ID of ship that destroyed this one.
    """
    ship_id: str
    ship_type: str
    faction: str
    kinematic_state: KinematicState
    thermal_system: Optional[ThermalSystem] = None
    armor: Optional[ShipArmor] = None
    module_layout: Optional[ModuleLayout] = None
    geometry: Optional[ShipGeometry] = None
    weapons: dict[str, WeaponState] = field(default_factory=dict)
    torpedo_launcher: Optional[TorpedoLauncher] = None
    # Full set of launchers. `torpedo_launcher` above remains the first of these
    # so existing call sites keep working; a hull mounting several gets its full
    # salvo rate from this list.
    torpedo_launchers: List[TorpedoLauncher] = field(default_factory=list)
    point_defense: list[PDLaserState] = field(default_factory=list)
    current_maneuver: Optional[Maneuver] = None
    is_destroyed: bool = False
    is_surrendered: bool = False  # Ship has surrendered, drifts and is untargetable
    kill_credit: Optional[str] = None

    # Death spiral: a mortally wounded ship whose reactor is still intact does
    # not vanish on the killing blow. It goes combat-dead (untargetable, guns
    # and PD offline, no captain), tumbles adrift with its torches sputtering,
    # and detonates when the runaway reactor finally lets go - anywhere from
    # instantly to DYING_MAX_DURATION_S later. Ordnance already in flight can
    # still strike the hulk and hasten (or directly trigger) the detonation.
    is_dying: bool = False
    dying_time_remaining: float = 0.0
    dying_torch_on: bool = False
    dying_torch_throttle: float = 0.0  # flicker amplitude, rolled once at death
    dying_thrust: float = 0.0  # throttle actually applied this tick (recorded)

    # Crew radiation dose from time spent in drive plumes (src/drive_plume.py),
    # permanent for the battle. Impaired: weapons cycle slower. Incapacitated:
    # the ship neither fights nor maneuvers (it coasts; automatic PD and the
    # thermal automation keep running) and counts as unable to deal damage.
    crew_dose_sv: float = 0.0
    crew_impaired: bool = False
    crew_incapacitated: bool = False
    # Set each tick by the drive interlock while it limits this ship's
    # throttle (drive_plume.apply_interlock), else None.
    drive_interlock: Optional[dict] = None
    dying_tumble_axis: Optional[Vector3D] = None
    dying_tumble_rate_rad_s: float = 0.0
    # Active physical hull-breach / cook-off gas vents (src/impact_physics.py):
    # each applies continuous reaction thrust and torque until it bleeds down.
    hull_vents: list = field(default_factory=list)
    # Weapon arcs (src/weapon_arcs.ShipArcs): mounts, body frame, roll.
    arcs: Any = field(default=None, repr=False, compare=False)

    # Attitude control (rotation)
    attitude_control: Optional[AttitudeControlSpecs] = None
    rotation_state: Optional[RotationState] = None
    angular_velocity_rad_s: float = 0.0  # Current angular velocity (magnitude)
    # Unit axis the ship spins about (right-hand rule); None at rest.
    angular_axis: Optional[Vector3D] = None
    # Set by _rotate_ship_toward; a tick without an attitude command freezes
    # the attitude, so _update_ship must not bank the rate for the next turn.
    attitude_commanded: bool = False
    # Pitch/yaw spin (rad/s, world frame) this ship's own guns gave it and
    # nothing has worked off yet; None: none (_recoil_trim).
    recoil_spin: Optional[Vector3D] = field(default=None, repr=False)
    # The same for the hull's roll rate (rad/s), and the shares of the two that
    # this tick's drive puff takes out.
    recoil_roll: float = field(default=0.0, repr=False)
    recoil_shares: tuple = field(default=(0.0, 0.0), repr=False)
    # The maneuver the ship last FLEW (set after its step). On the tick a new
    # order is applied, weapons fire before the ship moves: its drive still
    # shows the last order's burn while current_maneuver is already the new
    # one (CombatSimulation.target_motion reads the difference).
    flown_maneuver: Optional['Maneuver'] = None
    # Evade overlay on a burning order (module docstring): set by the ship's
    # step - (throttle of the order's burn, sin of the swing cone, burn line)
    # while its order burns with the overlay on, else None (the fire-control
    # forecast's TargetMotion.swing_ms2, the status display's threat model);
    # evade_swing is True on a step the overlay flew the swing (recorded on
    # execution_state as 'swing').
    evade_burn: Optional[tuple] = None
    evade_swing: bool = False
    # ... and on such a step the nose was still outside the cone plus
    # HEADING_BURN_CONE_DEG (the order's first turn, or back after a RUN):
    # burning at the order's throttle, but not along its line yet.
    evade_off_line: bool = False

    # Power system
    power_system: Optional[PowerSystem] = None

    # LLM captain weapons orders (indexed by weapon slot or 'all')
    weapons_orders: dict = field(default_factory=dict)

    # Engagement tracking
    primary_target_id: Optional[str] = None
    shots_fired: int = 0
    hits_scored: int = 0
    damage_dealt_gj: float = 0.0
    damage_taken_gj: float = 0.0
    pd_intercepts: int = 0  # Torpedoes/slugs this ship's PD physically DESTROYED
    # Distinct torpedoes this ship's PD blinded. Tracked
    # apart from pd_intercepts because a blinded torpedo is still inbound on a
    # ballistic course and still kills a target that does not maneuver.
    pd_seeker_kills: int = 0
    # Electrical power the PD turrets draw from the systems bus this tick (GW).
    # Written by _update_point_defense; telemetry only (the drive no longer
    # shares the weapons' power).
    pd_power_draw_gw: float = 0.0

    @property
    def position(self) -> Vector3D:
        """Current position."""
        return self.kinematic_state.position

    @property
    def velocity(self) -> Vector3D:
        """Current velocity."""
        return self.kinematic_state.velocity

    @property
    def forward(self) -> Vector3D:
        """Forward direction vector."""
        return self.kinematic_state.forward

    @property
    def up(self) -> Vector3D:
        """Up direction vector."""
        return self.kinematic_state.up

    @property
    def remaining_delta_v_kps(self) -> float:
        """Remaining delta-v in km/s."""
        return self.kinematic_state.remaining_delta_v_kps()

    @property
    def heat_percent(self) -> float:
        """Current heat level as percentage (exceeds 100 past the sink rating)."""
        if self.thermal_system:
            return self.thermal_system.heat_percent
        return 0.0

    @property
    def heat_fraction(self) -> float:
        """Current heat as a fraction of heat-sink capacity (may exceed 1.0)."""
        if self.thermal_system:
            return self.thermal_system.heat_fraction
        return 0.0

    @property
    def radiators_extended(self) -> bool:
        """True if any surviving radiator panel is out."""
        if self.thermal_system:
            return self.thermal_system.radiators_extended
        return False

    @property
    def torpedo_launcher_count(self) -> int:
        """How many torpedo launchers this hull mounts."""
        if self.torpedo_launchers:
            return len(self.torpedo_launchers)
        return 1 if self.torpedo_launcher else 0

    @property
    def ready_torpedo_launchers(self) -> List[TorpedoLauncher]:
        """Every launcher on the hull, normalised to a list."""
        if self.torpedo_launchers:
            return self.torpedo_launchers
        return [self.torpedo_launcher] if self.torpedo_launcher else []

    @property
    def torpedoes_remaining(self) -> int:
        """Total rounds left across all launchers."""
        return sum(getattr(l, "current_magazine", 0) for l in self.ready_torpedo_launchers)

    @property
    def hull_integrity(self) -> float:
        """Overall hull integrity percentage."""
        if self.module_layout:
            return self.module_layout.ship_integrity_percent
        return 100.0

    # -------------------------------------------------------------------------
    # Module Damage Effects
    # -------------------------------------------------------------------------

    def _get_modules_by_type(self, module_type: str) -> list:
        """Get all modules of a specific type."""
        if not self.module_layout:
            return []
        from src.modules import ModuleType
        try:
            mtype = ModuleType(module_type)
        except ValueError:
            return []
        return [m for m in self.module_layout._module_cache.values()
                if m.module_type == mtype]

    @property
    def sensor_effectiveness(self) -> float:
        """
        Calculate sensor system effectiveness based on module damage.

        Returns value from 0.0 to 1.0:
        - 1.0 = sensors fully operational
        - 0.5 = sensors at 50% effectiveness (reduced accuracy)
        - 0.0 = sensors destroyed (blind)

        Uses best available sensor if multiple exist.
        """
        sensors = self._get_modules_by_type("sensor")
        if not sensors:
            return 1.0  # No sensor modules defined = assume working

        # Use best available sensor (damaged ships can rely on backup)
        best_effectiveness = max(s.effectiveness for s in sensors)

        # If best sensor is non-functional (<25% health), major penalty
        functional_sensors = [s for s in sensors if s.is_functional]
        if not functional_sensors:
            return best_effectiveness * 0.25  # Severely degraded

        return best_effectiveness

    @property
    def engine_effectiveness(self) -> float:
        """
        Calculate engine system effectiveness based on module damage.

        Returns value from 0.0 to 1.0:
        - 1.0 = engines fully operational
        - 0.5 = engines at 50% (reduced thrust and maneuverability)
        - 0.0 = engines destroyed (no thrust)

        Below 25% health, engines are non-functional.
        """
        engines = self._get_modules_by_type("engine")
        if not engines:
            return 1.0  # No engine modules defined = assume working

        # Average effectiveness of all engines
        avg_effectiveness = sum(e.effectiveness for e in engines) / len(engines)

        # If no engines are functional, ship is adrift
        functional_engines = [e for e in engines if e.is_functional]
        if not functional_engines:
            return 0.0  # No thrust available

        return avg_effectiveness

    @property
    def reactor_effectiveness(self) -> float:
        """
        Calculate reactor system effectiveness based on module damage.

        Returns value from 0.0 to 1.0:
        - 1.0 = reactors fully operational
        - 0.5 = systems bus at half power (the battery covers the deficit
          until it runs dry, then capacitors charge at half rate)
        - 0.0 = reactors destroyed (no power)

        Multiple reactors provide redundancy.
        """
        reactors = self._get_modules_by_type("reactor")
        if not reactors:
            return 1.0  # No reactor modules defined = assume working

        # Use best reactor (primary + aux provide redundancy)
        best_effectiveness = max(r.effectiveness for r in reactors)

        # If primary reactor down but aux works, 75% power
        functional_reactors = [r for r in reactors if r.is_functional]
        if not functional_reactors:
            return best_effectiveness * 0.1  # Emergency power only

        # If we have redundancy, we're better off
        if len(functional_reactors) >= 2:
            return max(0.75, best_effectiveness)

        return best_effectiveness

    @property
    def bridge_effectiveness(self) -> float:
        """
        Calculate bridge/command effectiveness based on module damage.

        Returns value from 0.0 to 1.0:
        - 1.0 = bridge fully operational
        - 0.5 = reduced command capability
        - 0.0 = bridge destroyed (ship may be destroyed)
        """
        bridges = self._get_modules_by_type("bridge")
        if not bridges:
            return 1.0  # No bridge modules defined = assume working

        # Bridge is usually singular and critical
        return bridges[0].effectiveness if bridges else 1.0

    def get_effective_thrust_fraction(self) -> float:
        """
        Get the effective thrust as a fraction of maximum.

        Combines engine damage with throttle settings.
        """
        return self.engine_effectiveness

    def get_effective_turn_rate_multiplier(self) -> float:
        """
        Get the effective turn rate multiplier based on engine damage.

        Damaged engines reduce thrust vectoring capability.
        - RCS still works at 100% (no engine needed)
        - Thrust vectoring reduced proportionally to engine damage
        """
        return self.engine_effectiveness

    def get_targeting_accuracy_multiplier(self) -> float:
        """
        Get targeting accuracy multiplier based on sensor and bridge damage.

        Combines sensor effectiveness with bridge (fire control).
        """
        # Both sensors and bridge affect targeting
        sensor_factor = self.sensor_effectiveness
        bridge_factor = self.bridge_effectiveness

        # Combined effect (both need to work well)
        return sensor_factor * (0.5 + 0.5 * bridge_factor)

    @property
    def fuel_tank_effectiveness(self) -> float:
        """
        Calculate fuel tank system effectiveness based on module damage.

        Damaged fuel tanks leak propellant, reducing available delta-v.
        Returns value from 0.0 to 1.0.
        """
        fuel_tanks = self._get_modules_by_type("fuel_tank")
        if not fuel_tanks:
            return 1.0  # No fuel tank modules defined = assume working

        # Average effectiveness of all tanks (damaged tanks leak)
        total_capacity = sum(t.size_m2 for t in fuel_tanks)  # size as proxy for capacity
        effective_capacity = sum(t.size_m2 * t.effectiveness for t in fuel_tanks)

        if total_capacity <= 0:
            return 1.0
        return effective_capacity / total_capacity

    def get_effective_delta_v(self) -> float:
        """
        Get effective remaining delta-v accounting for fuel tank damage.

        Damaged fuel tanks = leaked propellant = reduced delta-v.
        """
        base_dv = self.remaining_delta_v_kps
        fuel_eff = self.fuel_tank_effectiveness
        return base_dv * fuel_eff

    def distance_to(self, other: ShipCombatState) -> float:
        """Calculate distance to another ship in meters."""
        return self.position.distance_to(other.position)

    def relative_velocity_to(self, other: ShipCombatState) -> Vector3D:
        """Calculate relative velocity to another ship."""
        return self.velocity - other.velocity

    def closing_rate_to(self, other: ShipCombatState) -> float:
        """Calculate closing rate with another ship (positive = closing)."""
        rel_pos = other.position - self.position
        rel_vel = self.velocity - other.velocity
        distance = rel_pos.magnitude
        if distance < 1.0:
            return 0.0
        # rel_vel points in same direction as rel_pos → we're closing
        return rel_vel.dot(rel_pos.normalized())


# =============================================================================
# PROJECTILE IN FLIGHT
# =============================================================================

@dataclass
class ProjectileInFlight:
    """
    A kinetic projectile being tracked in the simulation.

    Attributes:
        projectile_id: Unique identifier.
        projectile: The projectile physics object.
        source_ship_id: ID of ship that fired this.
        target_ship_id: Intended target (for tracking).
        launch_time: When projectile was launched.
        min_distance_to_target: Closest distance achieved to target (meters).
        prev_distance_to_target: Previous tick's distance to target (for miss detection).
        hit_probability: Fire-control P(hit) captured at launch (None = unknown):
            the forecast, conversion x track (see firecontrol).
        conversion_probability: The part of it the dispersion roll consumes -
            P(lands | arrives where aimed). None = use hit_probability (rounds
            launched without a split solution, e.g. tests).
        launch_miss_margin_m: How far from the target hull this round was
            predicted to pass at the instant it was fired, assuming both ships
            hold their velocities. This is the firing solution's own aim error,
            and it is ALREADY priced into the conversion probability
            (flight-time and crossing-angle penalties). Recorded so that the
            terminal geometry check can charge only for deflection acquired
            AFTER launch - PD ablation recoil, and maneuvering the solution did
            not anticipate - instead of billing the shot twice for the same
            lead error.
        weapon: The weapon that fired this projectile (for chipping/radiator stats).
    """
    projectile_id: str
    projectile: KineticProjectile
    source_ship_id: str
    target_ship_id: Optional[str] = None
    launch_time: float = 0.0
    min_distance_to_target: float = float('inf')
    prev_distance_to_target: float = float('inf')
    hit_probability: Optional[float] = None
    launch_miss_margin_m: float = 0.0
    weapon: Optional[Weapon] = None
    conversion_probability: Optional[float] = None
    impact_time_s: Optional[float] = None  # sub-tick contact in battle seconds


@dataclass
class TorpedoInFlight:
    """
    A torpedo being tracked in the simulation.

    Attributes:
        torpedo_id: Unique identifier.
        torpedo: The torpedo physics object.
        source_ship_id: ID of ship that launched this.
        launch_time: When torpedo was launched.
        heat_absorbed_j: Beam energy it has taken in so far (telemetry).
        is_disabled: Its guidance is dead (src/torpedo_body.py lose_guidance).
        body: Temperatures, damage and attitude; None until something touches it.
        prev_distance_to_target: Distance to target last tick (for closest approach detection).
        min_distance_to_target: Minimum distance achieved to target.
        main_engine_dv_used_kps: Delta-v used by main engine.
        rcs_dv_used_kps: Delta-v used by lateral RCS corrections.
    """
    torpedo_id: str
    torpedo: Torpedo
    source_ship_id: str
    launch_time: float = 0.0
    heat_absorbed_j: float = 0.0
    is_disabled: bool = False
    body: Optional[Any] = None
    prev_distance_to_target: float = float('inf')
    min_distance_to_target: float = float('inf')
    main_engine_dv_used_kps: float = 0.0
    rcs_dv_used_kps: float = 0.0
    # Once-only latch: without it TORPEDO_FUEL_EXHAUSTED was re-logged (and
    # re-broadcast to every event callback) every tick for coasting torpedoes.
    fuel_exhausted_logged: bool = False
    # The guidance kill has been booked (PD_TORPEDO_DISABLED counts torpedoes).
    seeker_kill_logged: bool = False
    # This tick's beams: ship id -> energy taken in (who gets the credit).
    beam_credit: dict[str, float] = field(default_factory=dict)
    hit_by: Optional[str] = None    # ship whose beams last did the most
    bumped: set[str] = field(default_factory=set)   # rounds it has touched
    # Seeker killed by a reactor blast (src/battle_damage.py), not by PD: a
    # hit afterwards is not a PD seeker kill that still hit.
    blast_blinded: bool = False
    # Terminal-presentation latch for the TARGET ship's evasion logic. Once
    # the target commits to presenting armor against this torpedo it must not
    # flip back to running: at the commit boundary the NEZ margins flap
    # (inside <-> "insufficient delta-v"), which was observed to produce a
    # PRESENT -> RUN -> PRESENT stutter in the final ~10 s that swung the
    # threat bearing out of the armor cone right before impact. t_go only
    # shrinks once the target stops running, so the latch is monotone-safe.
    terminal_latched: bool = False

    @property
    def burn_fraction(self) -> float:
        """How far lasers have got with its guidance: 0 untouched .. 1 blind."""
        if self.is_disabled:
            return 1.0
        return self.body.damage_fraction() if self.body is not None else 0.0


# =============================================================================
# ENGAGEMENT METRICS
# =============================================================================

@dataclass
class EngagementMetrics:
    """
    Metrics tracking overall engagement statistics.

    Attributes:
        total_shots_fired: Total projectiles launched.
        total_hits: Total hits scored.
        total_torpedoes_launched: Total torpedoes launched.
        total_torpedo_hits: Total torpedo impacts.
        total_torpedo_intercepted: Torpedoes PD physically DESTROYED (fuel tank
            blown up). A destroyed torpedo leaves the simulation.
        total_torpedo_seeker_killed: Distinct torpedoes PD blinded (guidance
            burnt out). A blinded torpedo is NOT intercepted: it
            keeps its velocity and still hits a target that does not maneuver.
            These are counted separately precisely so PD's contribution is not
            overstated by lumping mission kills in with hard kills.
        total_torpedo_hits_after_seeker_kill: Of total_torpedo_hits, how many
            were landed by a torpedo PD had already blinded. This is the
            "leaker" figure - blinds that bought nothing.
        total_damage_dealt: Total damage dealt (GJ).
        ships_destroyed: List of destroyed ship IDs.
        battle_duration: Total simulation time.
        torpedo_main_engine_dv_kps: Total main engine delta-v used by torpedoes.
        torpedo_rcs_dv_kps: Total RCS delta-v used by torpedoes.
    """
    total_shots_fired: int = 0
    total_hits: int = 0
    total_torpedoes_launched: int = 0
    total_torpedo_hits: int = 0
    total_torpedo_intercepted: int = 0
    total_torpedo_seeker_killed: int = 0
    total_torpedo_hits_after_seeker_kill: int = 0
    # Of the ones PD destroyed, how many it had blinded before.
    total_torpedo_blinded_then_destroyed: int = 0
    # Torpedoes destroyed / seeker-blinded by a reactor blast (not PD's work).
    total_torpedo_blast_destroyed: int = 0
    total_torpedo_blast_blinded: int = 0
    # Torpedoes lost to each other: ran into one, or caught its fragments.
    total_torpedo_collided: int = 0
    # Of total_torpedo_hits, how many a blast had blinded (never PD's).
    total_torpedo_hits_after_blast_blind: int = 0
    total_damage_dealt: float = 0.0
    ships_destroyed: list[str] = field(default_factory=list)
    battle_duration: float = 0.0
    torpedo_main_engine_dv_kps: float = 0.0
    torpedo_rcs_dv_kps: float = 0.0

    @property
    def hit_rate(self) -> float:
        """Calculate overall hit rate."""
        if self.total_shots_fired == 0:
            return 0.0
        return self.total_hits / self.total_shots_fired

    @property
    def total_torpedo_neutralized(self) -> int:
        """
        Torpedoes point defense actually took off the board: hard kills, plus
        blinds that did NOT go on to hit anything. Each round counts once.

        Kept as a derived property rather than a counter so it can never drift
        out of step with the raw numbers it is built from.
        """
        blinds_that_still_hit = self.total_torpedo_hits_after_seeker_kill
        return (self.total_torpedo_intercepted
                + max(0, self.total_torpedo_seeker_killed - blinds_that_still_hit
                      - self.total_torpedo_blinded_then_destroyed))

    def torpedo_outcome_summary(self) -> str:
        """One-line, non-overstating account of what happened to torpedoes."""
        return (
            f"{self.total_torpedoes_launched} launched, "
            f"{self.total_torpedo_intercepted} destroyed by PD, "
            f"{self.total_torpedo_seeker_killed} blinded by PD "
            f"({self.total_torpedo_hits_after_seeker_kill} of those still hit), "
            f"{self.total_torpedo_hits} total impacts"
        )


__all__ = ['ATTITUDE_TV_HANDOVER_DEG', 'AttitudeControlSpecs', 'BALLISTIC_THREAT_HORIZON_S', 'DEFAULT_DECISION_INTERVAL', 'DEFAULT_TIME_STEP', 'DYING_HIT_TIME_BURN_S_PER_GJ', 'DYING_MAX_DURATION_S', 'DYING_TORCH_THROTTLE_MAX', 'DYING_TORCH_THROTTLE_MIN', 'DYING_TORCH_TOGGLE_MEAN_S', 'DYING_TUMBLE_RATE_MAX_DEG_S', 'DYING_TUMBLE_RATE_MIN_DEG_S', 'EVADE_BURN_ALONG_LINE_DEG', 'EVADE_BURN_ARMOUR_AZIMUTHS', 'EVADE_BURN_CONE_DEG', 'EVADE_BURN_CYCLE_MAX_S', 'EVADE_BURN_CYCLE_MIN_S', 'EVADE_BURN_CYCLE_SHARE', 'EVADE_BURN_GUN_REACH_KM', 'EVADE_BURN_MIN_THROTTLE', 'EVASION_MIN_JINK_S', 'EVASION_OVERLAY_MODES', 'EVASION_TURN_ALLOWANCE_S', 'EngagementMetrics', 'GUIDED_TORPEDO_REACT_RANGE_M', 'GUIDED_TORPEDO_REACT_TIME_S', 'HEADING_BURN_CONE_DEG', 'HEADING_POINT_ARRIVAL_M', 'HIT_DETECTION_RADIUS', 'KEEPER_TURN_DODGE_SHARE', 'MANEUVER_TURN_THROTTLE', 'Maneuver', 'ManeuverType', 'PDLaserState', 'PRESENT_ARC_MARGIN_DEG', 'PRESENT_CANDIDATE_MERGE_DEG', 'PRESENT_HOLD_WINDOW_S', 'PRESENT_THROTTLE_MOD', 'ProjectileInFlight', 'RANGE_ARRIVAL_ROOM_FRACTION', 'RANGE_ARRIVED_MPS', 'RANGE_BRAKE_ACCEL_FRACTION', 'RANGE_BRAKE_MARGIN_S', 'RANGE_HOLD_DEADBAND_MPS', 'RANGE_HOLD_DEADZONE_M', 'RANGE_HOLD_EXIT_M', 'RANGE_HOLD_TAU_S', 'RANGE_HOLD_VEL_TAU_S', 'RANGE_HOLD_ZONE_M', 'RANGE_MIN_PLAN_FRACTION', 'RANGE_RECLOSE_FRACTION', 'REACH_BISECTION_STEPS', 'RECOIL_TRIM_RCS_S', 'RUN_MIN_BURN_S', 'RotationState', 'SPIN_AXIS_KEEP_DEG', 'ShipCombatState', 'SimulationEvent', 'SimulationEventType', 'TERMINAL_TURN_MARGIN_CONTESTED', 'TERMINAL_TURN_MARGIN_NEZ', 'TorpedoInFlight', 'WOBBLE_DEADBAND_MPS', 'WOBBLE_HOLD_TAU_S', 'WOBBLE_JINK_ACCEL_S', 'WOBBLE_JINK_CYCLE_S', 'WOBBLE_MIN_COURSE_MPS', 'WRECK_THREAT_HORIZON_S', 'WRECK_THREAT_MISS_KM', 'WeaponState', '_WOBBLE_JINK_SALT', 'fire_control_record', 'maneuver_reacts_to_threats']

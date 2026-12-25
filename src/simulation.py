#!/usr/bin/env python3
"""
Combat Simulation Engine for AI Commanders Space Battle Simulator.

This module implements the core combat simulation loop that:
- Runs in discrete time steps (configurable, default 1 second)
- Tracks multiple ships with full state (position, velocity, orientation, heat, delta-v)
- Tracks all projectiles (coilgun slugs, torpedoes) in flight
- Updates physics, thermal, and weapon states each tick
- Supports "decision points" where an LLM would act

The simulation produces a comprehensive event log for analysis and replay.

Evade overlay on a burning order (Maneuver.evade, owner's rule, 2026-11):
"with evade the engine burns the whole time using thrust vectoring to turn".

- Scope: the overlay rides on an order that BURNS this tick - what the order
  itself would fly (CombatSimulation._fly_maneuver, asked without moving the
  ship) is a burn of at least EVADE_BURN_MIN_THROTTLE along a burn line:
  HEADING (once its formation start has come), BURN, BRAKE, plain INTERCEPT,
  and the burns of range keeping (HOLD_RANGE, standoff INTERCEPT,
  toward_point / toward_ship). An engine-off order (PADLOCK, MAINTAIN,
  throttle 0, a held formation burn, a range keeper coasting or trimming
  below the threshold) and the EVASIVE maneuver keep the older overlay: the
  helm goes to EVADE / TANK / BRACE / RUN / PRESENT at full throttle, half,
  none, run, token.
- On a burning order the drive keeps the order's throttle for the tick
  (the drive interlock, a damaged or dead drive, fuel and the heat ladder
  still apply after it) and evasion steers the THRUST AXIS round a cone of
  half-angle EVADE_BURN_CONE_DEG about the burn line - 20 deg, the nose arc
  (30 deg) less PRESENT_ARC_MARGIN_DEG, so a round coming down the burn line
  still strikes the nose armour while the nose is on its aim. At the cone
  edge the burn keeps cos(20) = 94 % of its push along the line; the
  sideways 34 % is the dodge. The aim
  is always a cone point; the nose overshoots it on carried spin (measured
  up to ~41 deg; past 30 deg - outside the nose arc - on under 1 % of
  swing ticks: scripts/evade_burn_measure.py max_off_deg, the review's
  monitor). Shooters a few degrees off the burn line do see the flank more
  often: in the review's nose-on charge 4 % (dreadnought) to 47 % (frigate)
  of the hits struck the lateral belt.
- When it swings: whenever evasion has the helm (a round, a blinded torpedo
  or a guided torpedo inbound) and also while an armed enemy gun ship is
  within EVADE_BURN_GUN_REACH_KM with nothing inbound yet (_under_guns). A
  coilgun round is led onto the target's predicted position a whole flight
  time before it arrives, so what defeats it is being unpredictable for the
  whole flight - reacting to rounds a few seconds out does not (round 1 of
  this rule flew the straight line against fire along the burn line and was
  hit as often as a ship without the overlay).
- How it swings (_swing_dodge_aim): a fresh aim on the cone edge every
  max(EVADE_BURN_CYCLE_MIN_S, EVADE_BURN_CYCLE_SHARE x the hull's
  edge-to-edge swing time on thrust vectoring at its real authority,
  _get_rotation_params incl. engine damage) - retargeted before it settles,
  so the hull is always turning and never holds an attitude the shooter's
  lead can extrapolate; a hull that cannot cross the cone within
  EVADE_BURN_CYCLE_MAX_S swings a narrower cone (_evade_burn_swing: the
  dreadnought classes). Rounds coming in across the line give the side
  (perpendicular to the line and their relative velocity, urgency-weighted)
  with a +-15 deg scatter and a random flip; rounds within
  EVADE_BURN_ALONG_LINE_DEG of the line (ahead or astern) or none at all
  give no side and the cone azimuth is drawn uniformly. All draws from the
  keyed throwaway RNG the jink always used (seed, ship, cycle; never the
  battle RNG).
- TANK / BRACE (a round that cannot be dodged) and PRESENT (a terminal
  torpedo), _swing_armour_aim: only cone points - the burn line or one of
  EVADE_BURN_ARMOUR_AZIMUTHS points on the cone edge - scored at the
  attitude reachable before impact (_presentation_score: energy, then
  thickness). When none beats the line the swing keeps dodging instead.
  Hull roll does not enter: the armour sections are bands around the
  thrust axis. What it gives up against the older overlay: a threat more
  than ~50 deg off the burn line can no longer be put on the nose armour.
- RUN ('full', a guided torpedo inbound) still leaves the line to burn away
  from it, never below the order's throttle.
- Off the cone (the order's first turn under fire, or turning back after a
  RUN) the hull turns toward the chosen cone point at full authority - no
  attitude off the cone is ever held - and the drive burns at the order's
  throttle through the whole turn (owner's decision: "burn through the
  turn with the percentage given in command"), also while the nose points
  more than 90 deg off the line and the burn pushes against the order for
  part of the turn (there is no idle any more). What commanders are told of a heading burn under the
  overlay, the trajectory plans and the range keeper's feed-forward
  (_keep_range) all account for that impulse. With no threat and no gun in
  reach the
  order flies itself; a nose a swing left within the cone plus
  HEADING_BURN_CONE_DEG swings back at the order's throttle.
- Threats: a burning ship's evasion takes each round's miss at its closest
  approach with the ship's own burn (1/2 a t^2) added
  (_gather_ballistic_threats own_accel).
- Range keepers are a hybrid: their burns at or above
  EVADE_BURN_MIN_THROTTLE are swung; below it (coasting or trimming on the
  range) the order is engine-off for the overlay and it jinks at full
  throttle as before. The fire-control forecast prices them as engine-off
  dodgers, which fits their harness rounds better than the swing.
- The round-trip budget of a RUN (_run_round_trip_too_late) on a burning
  order counts the turn back to the swing cone, not to the thickest armour.
- Recorded: execution_state carries 'swing': true while the drive is lit
  and the aim is off the line ('off_line' too while the nose is still
  outside the cone plus 10 deg); the fire-control forecast prices a
  fixed-line burn by its swing (TargetMotion.swing_ms2,
  firecontrol.SWING_ACCEL_FRACTION).
"""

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

# Import from existing modules using try/except for compatibility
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
    from . import impact_physics
    from . import weapon_arcs
    from . import torpedo_link
    from . import torpedo_launch
    from . import torpedo_body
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
    import impact_physics
    import weapon_arcs
    import torpedo_link
    import torpedo_launch
    import torpedo_body



try:
    from .sim_types import *  # noqa: F401,F403
    from .sim_maneuvers import _SimManeuverMixin
    from .sim_ballistics import _SimBallisticsMixin
    from .sim_torpedoes import _SimTorpedoMixin
    from .sim_pointdefense import _SimPointDefenseMixin
    from .sim_arcs import _SimArcsMixin
    from .sim_factory import _build_torpedo_specs, create_ship_from_fleet_data
except ImportError:
    from sim_types import *  # noqa: F401,F403
    from sim_maneuvers import _SimManeuverMixin
    from sim_ballistics import _SimBallisticsMixin
    from sim_torpedoes import _SimTorpedoMixin
    from sim_pointdefense import _SimPointDefenseMixin
    from sim_arcs import _SimArcsMixin
    from sim_factory import _build_torpedo_specs, create_ship_from_fleet_data


# =============================================================================
# COMBAT SIMULATION
# =============================================================================

class CombatSimulation(
    _SimManeuverMixin,
    _SimBallisticsMixin,
    _SimTorpedoMixin,
    _SimPointDefenseMixin,
    _SimArcsMixin,
):
    """
    Main combat simulation engine.

    This class manages the complete simulation loop:
    - Discrete time stepping
    - Ship state updates (physics, thermal, weapons)
    - Projectile tracking and hit detection
    - Damage resolution
    - Event logging
    - Decision point callbacks

    Usage:
        sim = CombatSimulation(time_step=1.0, decision_interval=30.0)
        sim.add_ship(ship_state)
        sim.set_decision_callback(my_callback)
        sim.run(duration=300.0)

    Attributes:
        time_step: Simulation time step in seconds.
        decision_interval: Time between LLM decision points.
        current_time: Current simulation time.
        ships: Dict of ship_id to ShipCombatState.
        projectiles: List of active projectiles.
        torpedoes: List of active torpedoes.
        events: List of simulation events.
        metrics: Engagement metrics.
    """

    # Off for subclasses that skip __init__ (the movement-only prediction
    # shadow): arcs never change motion.
    weapon_arcs = False
    roll_to_unmask = False
    hull_mounts: dict = {}
    # Per-step scratch of the ship being updated (never read across ships):
    # the burn line and throttle the standing order noted this step
    # (_fly_maneuver), and the evade overlay asking the order what it would
    # fly without letting it steer (_order_burn: _rotate_ship_toward returns
    # at once while this is set).
    _burn_note: Optional[tuple] = None
    _attitude_capture: bool = False
    _arcs_lead_cache: dict = {}
    _arcs_settled = False

    def __init__(
        self,
        time_step: float = DEFAULT_TIME_STEP,
        decision_interval: float = DEFAULT_DECISION_INTERVAL,
        seed: Optional[int] = None,
        weapon_arcs_enabled: Optional[bool] = None,
        roll_to_unmask: Optional[bool] = None,
    ) -> None:
        """
        Initialize the combat simulation.

        Args:
            time_step: Simulation time step in seconds (default 1.0).
            decision_interval: Seconds between decision points (default 30.0).
            seed: Random seed for reproducibility.
        """
        self.time_step = time_step
        self.decision_interval = max(
            MIN_DECISION_INTERVAL,
            min(MAX_DECISION_INTERVAL, decision_interval)
        )
        self.current_time: float = 0.0
        self.last_decision_time: float = 0.0
        # Console narration (FIRED / HIT / MODULE DESTROYED / MORTALLY
        # WOUNDED ...). Private forecast shadows switch it off: their
        # throw-away ships ('shooter', 'target') used to narrate into the
        # battle log ~70 times per battle.
        self.echo: bool = True

        # Ship tracking
        self.ships: dict[str, ShipCombatState] = {}

        # Projectile tracking
        self.projectiles: list[ProjectileInFlight] = []
        self.torpedoes: list[TorpedoInFlight] = []
        # Captain salvos reserve launches until their next decision. Ready
        # tubes fire immediately; reloading tubes consume these orders later.
        self.pending_torpedo_launches: list[tuple[str, dict, float]] = []

        # Event log
        self.events: list[SimulationEvent] = []
        self.evidence = ExecutionEvidence()

        # Metrics
        self.metrics = EngagementMetrics()

        # Combat resolver for damage calculations
        # An unseeded battle draws its own seed: the per-ordnance roll RNGs
        # below are keyed on it, and a fixed fallback (42) gave every
        # unseeded battle identical torpedo/slug dice. Kept on the instance
        # so any battle can be replayed exactly.
        if seed is None:
            seed = random.SystemRandom().randrange(2**31)
        self._initial_seed = seed
        self.rng = random.Random(seed)
        # Ordnance ids must be DETERMINISTIC sequence numbers, not uuids:
        # each torpedo's private hit-roll RNG is seeded from
        # f"{seed}:{torpedo_id}", so a random id silently made seeded
        # battles non-reproducible (marginal rolls flipped run to run).
        self._torpedo_seq = 0
        self._projectile_seq = 0
        # projectile_id -> firing weapon slot, so a round's impact / miss
        # events name the gun that fired it (see _log_event).
        self._projectile_slots: dict[str, str] = {}
        self.combat_resolver = CombatResolver(rng=self.rng)
        self.damage_propagator = DamagePropagator()
        # Battle-damage consequences (src/battle_damage.py) roll on their own
        # stream derived from the battle seed, so they never shift the main
        # RNG that decides hits; reactor blasts queue here and resolve once
        # per tick.
        self._damage_rng = random.Random(f"{seed}:battle_damage")
        self._pending_blasts: list[dict] = []
        # Drive plume wash (src/drive_plume.py). Private forecast shadows
        # switch it off; its episode state is created lazily on first contact.
        self.plume_wash_enabled: bool = True
        # Weapon arcs and turret traverse (src/weapon_arcs.py): mounts fire
        # only in directions their own hull leaves open, after slewing onto
        # them; ships roll about the thrust axis to unmask. Hull classes
        # without an entry in the mount table are ungated.
        self.weapon_arcs = (weapon_arcs.weapon_arcs_default()
                            if weapon_arcs_enabled is None else bool(weapon_arcs_enabled))
        self.roll_to_unmask = (weapon_arcs.roll_to_unmask_default()
                               if roll_to_unmask is None else bool(roll_to_unmask))
        self.hull_mounts = weapon_arcs.load_hull_mounts()
        # Ticks on which fire control released a round from a trainable gun
        # mount, and how many of those the mount held back (masked / slewing).
        self.arcs_tally = {'released': 0, 'masked': 0, 'slewing': 0}
        self._arcs_lead_cache: dict = {}
        # Torpedo launch profile when an order names none ('sprint'; the
        # AIC_TORPEDO_PROFILE env switch is for measuring rule-based fleets
        # only - heuristic captains name no profile).
        self.default_torpedo_profile: str = normalize_torpedo_profile(
            os.environ.get('AIC_TORPEDO_PROFILE'))
        # Torpedo datalink (src/torpedo_link.py): live-seeker rounds of one
        # side reassign lost targets as a group and divert reserve-profile
        # surplus. False restores the pre-link per-round retarget exactly
        # (measurement only).
        self.torpedo_datalink: bool = os.environ.get('AIC_TORPEDO_DATALINK', '1') != '0'
        self._link_surplus_t: dict = {}
        # Launch sequence (src/torpedo_launch.py): rounds leave their rack or
        # cell, drift clear and turn before the torch lights. False: the old
        # instant ignition at the ship's centre (measurement only).
        self.launch_sequence: bool = torpedo_launch.LAUNCH_SEQUENCE_DEFAULT
        # Recoil (src/impact_physics.py gun_recoil): every slug pushes the ship
        # that fires it, at its mount. Noted per ship at the shot, applied
        # before the ships move. False: guns without recoil (measurement only).
        self.gun_recoil: bool = os.environ.get('AIC_GUN_RECOIL', '1') != '0'
        self._pending_recoil: dict = {}
        # Start-of-tick hull snapshot the launch rules read (step(), before
        # the ships move); None when no round is in its sequence.
        self._launch_snap = None

        # Decision callback
        self._decision_callback: Optional[Callable[[str, 'CombatSimulation'], list[Any]]] = None

        # Event callbacks (for external recording/logging)
        self._event_callbacks: list[Callable[['SimulationEvent'], None]] = []

        # Simulation state
        self._running = False
        self._paused = False

    # -------------------------------------------------------------------------
    # Ship Management
    # -------------------------------------------------------------------------

    def add_ship(self, ship: ShipCombatState) -> None:
        """
        Add a ship to the simulation.

        Args:
            ship: The ship combat state to add.
        """
        self.ships[ship.ship_id] = ship

    def remove_ship(self, ship_id: str) -> Optional[ShipCombatState]:
        """
        Remove a ship from the simulation.

        Args:
            ship_id: ID of ship to remove.

        Returns:
            The removed ship, or None if not found.
        """
        return self.ships.pop(ship_id, None)

    def get_ship(self, ship_id: str) -> Optional[ShipCombatState]:
        """Get a ship by ID."""
        return self.ships.get(ship_id)

    def get_ships_by_faction(self, faction: str) -> list[ShipCombatState]:
        """Get all ships of a given faction."""
        return [s for s in self.ships.values() if s.faction == faction]

    def get_enemy_ships(self, ship_id: str) -> list[ShipCombatState]:
        """Get all enemy ships relative to a given ship.

        Excludes destroyed, dying, and surrendered ships - a dying ship is a
        confirmed kill counting down to its reactor detonation, so nobody
        wastes fire on it (only ordnance already in flight can still connect).
        """
        ship = self.get_ship(ship_id)
        if not ship:
            return []
        return [
            s for s in self.ships.values()
            if s.faction != ship.faction and not s.is_destroyed
            and not s.is_dying and not s.is_surrendered
        ]

    def get_friendly_ships(self, ship_id: str) -> list[ShipCombatState]:
        """Get all friendly ships relative to a given ship.

        Excludes destroyed, dying, and surrendered ships.
        """
        ship = self.get_ship(ship_id)
        if not ship:
            return []
        return [
            s for s in self.ships.values()
            if s.faction == ship.faction and s.ship_id != ship_id
            and not s.is_destroyed and not s.is_dying and not s.is_surrendered
        ]

    # -------------------------------------------------------------------------
    # Decision Point Callback
    # -------------------------------------------------------------------------

    def set_decision_callback(
        self,
        callback: Callable[[str, 'CombatSimulation'], list[Any]]
    ) -> None:
        """
        Set the callback function for decision points.

        The callback is called for each ship when a decision point is reached.
        It receives the ship_id and the simulation instance, and should return
        a list of commands to execute.

        Args:
            callback: Function(ship_id, simulation) -> list[commands]
        """
        self._decision_callback = callback

    # -------------------------------------------------------------------------
    # Command Injection
    # -------------------------------------------------------------------------

    def inject_command(self, ship_id: str, command: Any) -> bool:
        cid = self.evidence.begin(ship_id, command)
        before = len(self.pending_torpedo_launches)
        with self.evidence.using([cid]):
            self._command_status(ship_id, cid, 'issued')
            success = self._execute_command(ship_id, command)
            status = ('queued' if len(self.pending_torpedo_launches) > before else 'accepted') if success else 'rejected'
            self._command_status(ship_id, cid, status,
                                 None if success else 'Command could not execute; inspect ship, target and weapon readiness')
        if success:
            keys = []
            if isinstance(command, Maneuver):
                keys = ['maneuver']
            elif isinstance(command, dict):
                kind = command.get('type')
                if kind == 'set_target':
                    keys = ['target']
                elif kind in ('weapons_order', 'weapons_orders'):
                    ship = self.get_ship(ship_id)
                    orders = command.get('orders', [command.get('order')])
                    keys = ['weapon:' + slot for slot, order in ship.weapons_orders.items()
                            if order in orders]
            # One 'superseded' per replaced command, once it governs nothing:
            # a weapons order binds one key per slot, so a 3-gun ship used to
            # log the same command superseded three times.
            replaced = []
            for key in keys:
                previous = self.evidence.bind(ship_id, key, cid)
                if previous and previous != cid and previous not in replaced:
                    replaced.append(previous)
            still_bound = set(self.evidence.active.get(ship_id, {}).values())
            for previous in replaced:
                if previous not in still_bound:
                    self._command_status(ship_id, previous, 'superseded')
        return success

    def _command_status(self, ship_id, cid, status, reason=None):
        data = {**self.evidence.commands[cid], 'status': status, 'reason': reason,
                'command_ids': [cid]}
        ship = self.get_ship(ship_id)
        if status == 'accepted' and ship:
            data['resolved_target_id'] = ship.primary_target_id
        with self.evidence.using([cid]):
            self._log_event(SimulationEventType.COMMAND_STATUS, ship_id, data=data)

    def _weapon_status(self, ship, slot, reason, target_id=None, **details):
        key = (ship.ship_id, slot)
        state = (reason, target_id, self.evidence.active.get(ship.ship_id, {}).get('weapon:' + slot))
        if self.evidence.transitions.get(key) == state:
            return
        self.evidence.transitions[key] = state
        self._log_event(SimulationEventType.WEAPON_STATUS, ship.ship_id, target_id,
                        {'weapon_slot': slot, 'reason': reason, **details})

    @staticmethod
    def _carry_range_keeping(command: Maneuver, previous: Maneuver) -> None:
        """
        A renewed range-keeping order on the same target (or a renewed
        toward_point / toward_ship on the same aim) keeps the phase it was
        flying: re-deciding from scratch every checkpoint would turn a ship
        that has just flipped to brake back toward the target. A renewed
        HOLD_RANGE without a range keeps the range it latched instead of
        re-latching wherever the ship has drifted to.
        """
        if command.range_keeping:
            if not previous.range_keeping or previous.target_id != command.target_id:
                return
            if (command.maneuver_type == ManeuverType.HOLD_RANGE
                    and previous.maneuver_type == ManeuverType.HOLD_RANGE
                    and command.hold_range_m is None):
                command.hold_range_m = previous.hold_range_m
        elif command.live_heading:
            if (not previous.live_heading
                    or previous.heading_target_id != command.heading_target_id
                    or previous.heading_point_km != command.heading_point_km):
                return
        else:
            return
        command._range_phase = previous._range_phase
        command._range_side = previous._range_side
        command._range_arrived = previous._range_arrived

    def _execute_command(self, ship_id: str, command: Any) -> bool:
        """
        Inject a command for a ship to execute.

        Commands can be:
        - Maneuver objects for movement
        - 'fire_at' dict for weapon firing
        - 'launch_torpedo' dict for torpedo launch

        Args:
            ship_id: ID of ship to command.
            command: The command to execute.

        Returns:
            True if command was accepted.
        """
        ship = self.get_ship(ship_id)
        if not ship or ship.is_destroyed or ship.is_dying:
            return False

        # Handle different command types
        if isinstance(command, Maneuver):
            previous = ship.current_maneuver
            if command.burn_mode not in (None, 'auto', 'continuous'):
                return False
            if command.burn_mode == 'continuous':
                if command.maneuver_type == ManeuverType.EVASIVE:
                    # Preserve a world-fixed axis when renewing the weave.
                    # Recentring on the nose each turn would cause a random walk.
                    command._weave_axis = (
                        previous._weave_axis if previous is not None
                        and previous.maneuver_type == ManeuverType.EVASIVE
                        and previous.burn_mode == 'continuous'
                        and previous._weave_axis is not None else ship.forward.normalized()
                    )
                elif command.maneuver_type != ManeuverType.HEADING or command.live_heading:
                    return False
            if (command.maneuver_type == ManeuverType.EVASIVE
                    and command.hold_velocity is None
                    and previous is not None
                    and previous.maneuver_type == ManeuverType.EVASIVE
                    and previous.hold_velocity is not None):
                # A renewed EVADE keeps the course it was holding: re-latching
                # the current velocity every checkpoint would bank whatever
                # jink offset the ship happened to be flying at that instant,
                # a random walk off course.
                command.hold_velocity = previous.hold_velocity
                command.hold_velocity_t = previous.hold_velocity_t
            if command.steers_to_aim and previous is not None:
                self._carry_range_keeping(command, previous)
            ship.current_maneuver = command
            data = {
                'maneuver_type': command.maneuver_type.name,
                'duration': command.duration, 'throttle': command.throttle,
                'target_id': command.target_id, 'heading_direction': command.heading_direction
            }
            # Optional parameters only when given: plain orders log as before.
            for key in ('heading_point_km', 'heading_target_id', 'standoff_m',
                        'arrival_closing_mps', 'hold_range_m', 'evade', 'burn_mode'):
                value = getattr(command, key)
                if value is not None:
                    data[key] = value
            self._log_event(SimulationEventType.MANEUVER_STARTED, ship_id, data=data)
            return True

        if isinstance(command, dict):
            if command.get('type') == 'fire_at':
                return self._handle_fire_command(ship, command)
            elif command.get('type') == 'launch_torpedo':
                if command.get('queue_if_reloading'):
                    return self._order_torpedo_launch(ship, command)
                if self._tube_waits(ship):
                    # Loaded, but the tube beside it has only just fired.
                    ready = sum(tube.can_launch(self.current_time)
                                for tube in ship.ready_torpedo_launchers)
                    waiting = sum(sid == ship_id for sid, _, _ in self.pending_torpedo_launches)
                    return ready > waiting and self._order_torpedo_launch(ship, command)
                return self._handle_torpedo_command(ship, command)
            elif command.get('type') == 'set_radiators':
                return self._handle_radiator_command(ship, command)
            elif command.get('type') == 'set_target':
                ship.primary_target_id = command.get('target_id')
                return True
            elif command.get('type') == 'weapons_order':
                return self._handle_weapons_order(ship, command)
            elif command.get('type') == 'weapons_orders':
                # Handle multiple weapon orders (new format with separate spinal/turret modes)
                if not ship.primary_target_id and command.get('default_target_id'):
                    ship.primary_target_id = command['default_target_id']
                orders = command.get('orders', [])
                for order in orders:
                    self._handle_weapons_order(ship, {'order': order})
                return True

        return False

    def _handle_fire_command(self, ship: ShipCombatState, command: dict) -> bool:
        """Handle a fire weapon command."""
        weapon_slot = command.get('weapon_slot')
        target_id = command.get('target_id')

        if not weapon_slot or weapon_slot not in ship.weapons:
            return False

        weapon_state = ship.weapons[weapon_slot]
        if not weapon_state.can_fire():
            return False

        # Power gate: capacitor must be charged (see _process_weapons_orders)
        if ship.power_system and not ship.power_system.can_weapon_fire(weapon_slot):
            return False

        # Heat gate: guns hold fire at HEAT_GUN_HOLD_FRACTION and above
        if self._guns_heat_limited(ship):
            return False

        target = self.get_ship(target_id)
        if (not target or target.is_destroyed or target.is_dying
                or target.is_surrendered or ship.is_surrendered):
            return False

        # Check if target is in weapon arc before consuming ammo
        to_target = (target.position - ship.position).normalized()
        if not weapon_state.is_target_in_arc(ship.forward, to_target):
            # Target not in arc - don't fire
            return False

        # Weapon arcs: masked by the own hull, or still slewing onto the lead.
        # A fire_at RETARGETS the mount for this tick: it slews toward this
        # target (its one slew of the tick - the standing order's target is
        # not trained again until the next tick) and fires only if that slew
        # brings it on. A fire_at at a ship far from where the mount points
        # therefore needs repeating on the following ticks, like the per-tick
        # fire_at of firecontrol.FireControlSystem; a one-shot fire_at does
        # not fire a mount that is still swinging.
        mount = weapon_state.mount
        if mount is not None and mount.kind == 'gun' and self.weapon_arcs:
            if ship.arcs.frame_time != self.current_time:
                ship.arcs.set_frame(ship.forward, ship.kinematic_state.up, self.current_time)
            if self._arcs_train_gun(ship, weapon_state, mount, target,
                                    self.time_step) != weapon_arcs.ON_TARGET:
                return False

        # Commit ammo, capacitor and cooldown only after an achievable launch.
        # The accelerated lead can leave the gimbal even with the target in arc.
        if self._launch_projectile(ship, target, weapon_state):
            weapon_state.fire()
            # Discharge weapon capacitor and generate heat
            if ship.power_system:
                heat_gj = ship.power_system.fire_weapon(weapon_slot)
                if ship.thermal_system and heat_gj > 0:
                    ship.thermal_system.add_heat("weapons", heat_gj)

            return True

        return False

    def torpedo_launch_capacity(self, ship_id: str) -> int:
        """Unreserved launches possible strictly before the next checkpoint."""
        ship = self.get_ship(ship_id)
        if not ship or ship.is_destroyed or ship.is_dying:
            return 0
        # Seconds from now at which each tube is loaded, and its rounds. They
        # fire one after the other (_tube_waits).
        tubes = [[max(0.0, tube.last_launch_time + tube.cooldown_seconds - self.current_time),
                  tube.current_magazine, tube.cooldown_seconds]
                 for tube in ship.ready_torpedo_launchers if tube.cooldown_seconds > 0]
        capacity, free = 0, self._last_launch_s(ship) + torpedo_body.TUBE_STAGGER_S - self.current_time
        while True:
            tube = min((t for t in tubes if t[1] > 0), key=lambda t: t[0], default=None)
            if tube is None or max(tube[0], free) >= self.decision_interval - 1e-9:
                break
            at = max(tube[0], free, 0.0)
            tube[0], tube[1] = at + tube[2], tube[1] - 1
            capacity, free = capacity + 1, at + torpedo_body.TUBE_STAGGER_S
        reserved = sum(1 for sid, _, expiry in self.pending_torpedo_launches
                       if sid == ship_id and expiry > self.current_time)
        return max(0, capacity - reserved)

    def _order_torpedo_launch(self, ship: ShipCombatState, command: dict) -> bool:
        target = self.get_ship(command.get('target_id'))
        if (not target or target.is_destroyed or target.is_dying or target.faction == ship.faction
                or target.is_surrendered or ship.is_surrendered):
            return False
        if self.torpedo_launch_capacity(ship.ship_id) <= 0:
            return False
        if (self._tube_waits(ship)
                or not self._handle_torpedo_command(ship, command)):
            self.pending_torpedo_launches.append((
                ship.ship_id, {**command, '_command_ids': list(self.evidence.context)}, self.current_time + self.decision_interval))
        return True

    def _process_pending_torpedo_launches(self) -> None:
        pending = []
        for ship_id, command, expiry in self.pending_torpedo_launches:
            ship = self.get_ship(ship_id)
            target = self.get_ship(command.get('target_id'))
            if (self.current_time >= expiry or not ship or ship.is_destroyed or ship.is_dying
                    or getattr(ship, 'is_surrendered', False) or not ship.torpedoes_remaining
                    or not target or target.is_destroyed or target.is_dying
                    or getattr(target, 'is_surrendered', False)):
                for cid in command.get('_command_ids', []):
                    self._command_status(ship_id, cid, 'expired' if self.current_time >= expiry else 'cancelled',
                                         'Decision window ended' if self.current_time >= expiry else 'Ship, target or magazine unavailable')
                continue
            with self.evidence.using(command.get('_command_ids', [])):
                launched = (not self._tube_waits(ship)
                            and self._handle_torpedo_command(ship, command))
            if not launched:
                pending.append((ship_id, command, expiry))
            else:
                for cid in command.get('_command_ids', []):
                    self._command_status(ship_id, cid, 'executed')
        self.pending_torpedo_launches = pending

    def _tube_waits(self, ship: ShipCombatState) -> bool:
        """Tubes fire one after the other: rounds let go together would fly as a
        bunch, run into each other and die of each other's fuel."""
        return self.current_time - self._last_launch_s(ship) < torpedo_body.TUBE_STAGGER_S - 1e-9

    def _last_launch_s(self, ship: ShipCombatState) -> float:
        return max((tf.launch_time for tf in self.torpedoes
                    if tf.source_ship_id == ship.ship_id), default=-math.inf)

    def _handle_torpedo_command(self, ship: ShipCombatState, command: dict) -> bool:
        """
        Handle a torpedo launch command.

        Command dict fields:
            target_id: ID of target ship (required)
            guidance_mode: Optional GuidanceMode to use (e.g., GuidanceMode.SMART)
        """
        target_id = command.get('target_id')
        target = self.get_ship(target_id)

        if (not target or target.is_destroyed or target.is_dying
                or target.is_surrendered or ship.is_surrendered
                or getattr(ship, 'crew_incapacitated', False)):
            return False

        # Pick the first launcher with a round chambered and off cooldown. With a
        # single-launcher hull this is the old behaviour; a multi-launcher hull
        # now actually fires at its full rate instead of one launcher's.
        launcher_index, launcher = next(
            ((i, l) for i, l in enumerate(ship.ready_torpedo_launchers)
             if l.can_launch(self.current_time)),
            (-1, None),
        )
        if launcher is None:
            return False

        torpedo = launcher.launch(
            shooter_position=ship.position,
            shooter_velocity=ship.velocity,
            target_id=target_id,
            target_position=target.position,
            target_velocity=target.velocity,
            current_time=self.current_time
        )

        if torpedo:
            # Discharge torpedo launcher capacitor and generate heat
            if ship.power_system:
                heat_gj = ship.power_system.fire_weapon("torpedo_launcher")
                if ship.thermal_system and heat_gj > 0:
                    ship.thermal_system.add_heat("weapons", heat_gj)

            # Override guidance mode if specified in command
            guidance_mode = command.get('guidance_mode')
            if guidance_mode is not None and isinstance(guidance_mode, GuidanceMode):
                torpedo.guidance_mode = guidance_mode
            # Launch profile (sprint default / reserve), see src/torpedo.py.
            torpedo.profile = normalize_torpedo_profile(
                command.get('profile') or self.default_torpedo_profile)

            # Launch sequence: the round leaves its own rack / cell with the
            # ship's motion plus the ejection push, torch cold.
            sequence_data = (torpedo_launch.begin(self, ship, launcher_index, torpedo, target)
                             if self.launch_sequence else None)

            self._torpedo_seq += 1
            torpedo_id = f"torp_{ship.ship_id}_{self._torpedo_seq:04d}"
            self.torpedoes.append(TorpedoInFlight(
                torpedo_id=torpedo_id,
                torpedo=torpedo,
                source_ship_id=ship.ship_id,
                launch_time=self.current_time
            ))
            self.metrics.total_torpedoes_launched += 1
            # Count the launch as a shot so hit rate is well-defined for
            # torpedo-armed hulls.
            ship.shots_fired += 1
            target_ship = self.get_ship(target_id) if target_id else None
            launch_distance_km = (
                ship.position.distance_to(target_ship.position) / 1000.0
                if target_ship else 0.0
            )
            launch_data = {
                'torpedo_id': torpedo_id,
                'initial_velocity_kps': torpedo.velocity.magnitude / 1000.0,
                'warhead_gj': torpedo.specs.warhead_yield_gj,
                'delta_v_kps': torpedo.specs.total_delta_v_kps,
                'guidance_mode': torpedo.guidance_mode.name,
                'launch_distance_km': launch_distance_km,
            }
            # Launch profile: recorded when not the default (absent = sprint),
            # so a sprint launch stays byte-identical to pre-profile recordings.
            if torpedo.profile != 'sprint':
                launch_data['profile'] = torpedo.profile
            # Launch sequence: mount slot, round, body-frame eject point /
            # direction / rest nose and eject speed (recording only).
            if sequence_data:
                launch_data.update(sequence_data)
            self._log_event(SimulationEventType.TORPEDO_LAUNCHED, ship.ship_id, target_id,
                            launch_data)
            return True

        return False

    def _handle_radiator_command(self, ship: ShipCombatState, command: dict) -> bool:
        """
        Handle a set_radiators command.

        command: {'type': 'set_radiators', 'extend': bool} for manual control,
        or {'type': 'set_radiators', 'mode': 'auto', 'auto_extend_pct': X} to
        hand the radiators to the rule layer (_update_radiator_automation).
        A manual extend/retract switches the ship back to manual mode. A
        retract is refused while heat is at or above HEAT_AUTO_EXTEND_FRACTION
        (the ladder holds the radiators out).
        """
        thermal = ship.thermal_system
        if not thermal:
            return False

        mode = str(command.get('mode') or 'manual').lower()
        if mode == 'auto':
            thermal.radiator_mode = 'auto'
            pct = command.get('auto_extend_pct')
            if pct is not None:
                thermal.auto_extend_pct = max(0.0, min(100.0, float(pct)))
            self._update_radiator_automation(ship)
            return True

        thermal.radiator_mode = 'manual'
        if mode in ('partial', 'half') or command.get('extension') is not None:
            raw_ext = command.get('extension')
            target = 0.5 if raw_ext is None else max(0.0, min(1.0, float(raw_ext)))
            if thermal.radiators_forced and target < 0.99:
                return False
            self._set_radiators(ship, target > 0.01, target_extension=target)
            return True

        extend = command.get('extend', True)
        if extend:
            self._set_radiators(ship, True, target_extension=1.0)
        else:
            if thermal.radiators_forced:
                return False
            self._set_radiators(ship, False, target_extension=0.0)

        return True

    def _set_radiators(self, ship: ShipCombatState, extend: bool,
                       reason: Optional[str] = None,
                       target_extension: Optional[float] = None) -> None:
        """
        Command every surviving panel toward target_extension (0.0 retracted,
        0.5 partial, 1.0 full) over RADIATOR_TRANSITION_TIME_S (30 s full travel)
        and log the change if the target changed.
        """
        radiators = ship.thermal_system.radiators
        target = (1.0 if extend else 0.0) if target_extension is None else max(0.0, min(1.0, float(target_extension)))
        prev_target = radiators.target_extension
        if abs(target - prev_target) <= 1e-4:
            # No-op if already commanded to the same target (check surviving panels)
            if target >= 0.99 and not radiators.any_retracted and not any(
                r.state == RadiatorState.PARTIAL for r in radiators.radiators.values()
            ):
                return
            if target <= 0.01 and not radiators.any_extended:
                return
            if 0.01 < target < 0.99 and abs(prev_target - target) <= 1e-4:
                return

        moved = radiators.command_extension(target, instant=False)
        if moved <= 0:
            return
        data: Dict[str, Any] = {'target_extension': round(target, 3)}
        if reason:
            data['reason'] = reason
        if target > prev_target:
            self._log_event(SimulationEventType.RADIATOR_EXTENDED, ship.ship_id, data=data)
        else:
            self._log_event(SimulationEventType.RADIATOR_RETRACTED, ship.ship_id, data=data)

    def _guns_heat_limited(self, ship: ShipCombatState) -> bool:
        """Guns hold fire at or above HEAT_GUN_HOLD_FRACTION of sink capacity."""
        return (ship.thermal_system is not None
                and ship.thermal_system.heat_fraction >= HEAT_GUN_HOLD_FRACTION)

    def _torpedo_inbound(self, ship: ShipCombatState, horizon_s: float) -> bool:
        """A live torpedo targets this ship, is closing, and arrives within horizon_s."""
        for torp_flight in self.torpedoes:
            torp = torp_flight.torpedo
            if torp.target_id != ship.ship_id or torp.in_launch_sequence:
                continue
            rel_pos = torp.position - ship.position
            dist_m = rel_pos.magnitude
            if dist_m <= 0.0:
                return True
            closing_ms = -(torp.velocity - ship.velocity).dot(rel_pos * (1.0 / dist_m))
            if closing_ms > 0.0 and dist_m / closing_ms < horizon_s:
                return True
        return False

    def _update_radiator_automation(self, ship: ShipCombatState) -> None:
        """
        Rule-layer radiator control, every tick (deterministic, RNG-free).

        1. The ladder: at HEAT_AUTO_EXTEND_FRACTION and above, any retracted
           panel is forced out (reason 'heat_limit'), in any mode.
        2. mode 'auto': extend at auto_extend_pct unless a torpedo is inbound
           (AUTO_RADIATOR_TORPEDO_ETA_S); retract while one is inbound, or once
           heat falls AUTO_RADIATOR_HYSTERESIS_PCT below the extend line.
        """
        thermal = ship.thermal_system
        if thermal is None:
            return
        # In a drive plume stronger than the array could reject, extending
        # would only feed the panels to the jet (src/drive_plume.py): the
        # ladder does not force them out and 'auto' does not move them. State
        # of the previous tick's wash, the same for every ship.
        if drive_plume.radiators_in_jet(self, ship):
            return
        if thermal.radiators_forced:
            self._set_radiators(ship, True, reason='heat_limit')
            return
        if thermal.radiator_mode != 'auto':
            return
        heat_pct = thermal.heat_percent
        under_fire = self._torpedo_inbound(ship, AUTO_RADIATOR_TORPEDO_ETA_S)
        if under_fire:
            self._set_radiators(ship, False, reason='auto_under_fire')
        elif heat_pct >= thermal.auto_extend_pct:
            self._set_radiators(ship, True, reason='auto_heat')
        elif heat_pct < thermal.auto_extend_pct - AUTO_RADIATOR_HYSTERESIS_PCT:
            self._set_radiators(ship, False, reason='auto_cool')

    def _handle_weapons_order(self, ship: ShipCombatState, command: dict) -> bool:
        """Handle a weapons order command from LLM captain."""
        order = command.get('order')
        if not order:
            return False

        # Store the order - the step() method will process it
        weapon_slot = order.weapon_slot
        if weapon_slot == 'all':
            # Apply to all weapons
            for slot in ship.weapons:
                ship.weapons_orders[slot] = order
        else:
            ship.weapons_orders[weapon_slot] = order

        return True

    def _process_weapons_orders(self, ship: ShipCombatState, debug: bool = False) -> None:
        """Process weapons orders and fire weapons according to their orders."""
        from .firecontrol import WeaponsCommand

        if not ship.weapons_orders:
            if debug:
                self._echo(f"  [{ship.ship_id}] No weapons orders")
            return

        for weapon_slot, order in ship.weapons_orders.items():
            if weapon_slot not in ship.weapons:
                continue

            weapon_state = ship.weapons[weapon_slot]
            if order.command == WeaponsCommand.HOLD_FIRE:
                self._weapon_status(ship, weapon_slot, 'hold_fire')
                continue
            if not weapon_state.can_fire():
                reason = 'damaged' if not weapon_state.is_operational else ('empty' if weapon_state.ammo_remaining <= 0 else 'cooldown')
                self._weapon_status(ship, weapon_slot, reason)
                continue

            # Power gate: the weapon capacitor must be charged. Without this
            # check the power system was decorative - reactor damage or power
            # starvation never slowed the guns.
            if ship.power_system and not ship.power_system.can_weapon_fire(weapon_slot):
                self._weapon_status(ship, weapon_slot, 'capacitor_charging')
                continue

            # Heat gate: guns hold fire at HEAT_GUN_HOLD_FRACTION and above
            # (point defense is not a weapons-order slot and keeps firing).
            if self._guns_heat_limited(ship):
                self._weapon_status(ship, weapon_slot, 'heat_limited',
                                    heat=round(ship.heat_fraction, 3))
                continue

            # Get target
            target_id = order.target_id or ship.primary_target_id
            # Weapon arcs: a battery whose own hull masks its target engages
            # the enemy it bears on instead (_arcs_train_guns, this tick).
            fallback = getattr(weapon_state.mount, 'fallback_id', None) if self.weapon_arcs else None
            if fallback is not None and weapon_state.mount.stamp == self.current_time:
                target_id = fallback
            if not target_id:
                self._weapon_status(ship, weapon_slot, 'no_target')
                continue

            target = self.get_ship(target_id)
            if (not target or target.is_destroyed or target.is_dying
                    or target.is_surrendered):
                self._weapon_status(ship, weapon_slot, 'target_unavailable', target_id)
                continue

            # Check if target is in weapon arc
            to_target = (target.position - ship.position).normalized()
            if not weapon_state.is_target_in_arc(ship.forward, to_target):
                self._weapon_status(ship, weapon_slot, 'outside_arc', target_id)
                continue

            # For non-turreted weapons (spinal), also check if lead direction is achievable
            # This is important because target might be in arc but lead required for hit is outside gimbal
            if not weapon_state.weapon.is_turreted:
                fire_direction = weapon_state.calculate_fire_direction(
                    ship_forward=ship.forward,
                    ship_velocity=ship.velocity,
                    target_position=target.position,
                    target_velocity=target.velocity,
                    shooter_position=ship.position
                )
                if fire_direction is None:
                    self._weapon_status(ship, weapon_slot, 'no_intercept', target_id)
                    continue

            # Calculate firing solution: the same call every commander-facing
            # P(hit) uses (captain forecasts, MCP), so the gate a captain sets
            # is checked against the number the captain was shown.
            solution = self.gun_firing_solution(ship, target, weapon_state)

            if not solution.can_fire:
                self._weapon_status(ship, weapon_slot, 'no_firing_solution', target_id)
                continue

            # Evaluate based on order command
            should_fire = False
            if order.command == WeaponsCommand.FIRE_IMMEDIATE:
                should_fire = True
            elif order.command == WeaponsCommand.FIRE_WHEN_OPTIMAL:
                should_fire = solution.hit_probability >= order.min_hit_probability
            elif order.command == WeaponsCommand.FIRE_AT_RANGE:
                distance_km = (target.position - ship.position).magnitude / 1000
                should_fire = distance_km <= order.max_range_km
            elif order.command == WeaponsCommand.HOLD_FIRE:
                should_fire = False
            elif order.command == WeaponsCommand.FREE_FIRE:
                should_fire = solution.hit_probability >= 0.1

            if not should_fire:
                self._weapon_status(ship, weapon_slot, 'range_gate' if order.command == WeaponsCommand.FIRE_AT_RANGE else 'probability_gate',
                                    target_id, hit_probability=solution.hit_probability,
                                    min_hit_probability=order.min_hit_probability, max_range_km=order.max_range_km)
            if should_fire:
                # Weapon arcs: the round leaves only when the lead direction
                # is clear of the ship's own hull and the mount has slewed
                # onto it (trained this tick by _arcs_train_guns). Checked
                # last, so the tally counts rounds that fire control had
                # released and the mount held back.
                mount = weapon_state.mount
                if mount is not None and mount.kind == 'gun' and self.weapon_arcs:
                    tally = self.arcs_tally
                    tally['released'] += 1
                    if self._arcs_train_gun(ship, weapon_state, mount, target,
                                            self.time_step) != weapon_arcs.ON_TARGET:
                        reason = 'masked' if mount.state == weapon_arcs.MASKED else 'slewing'
                        tally[reason] += 1
                        self._weapon_status(ship, weapon_slot, reason, target_id)
                        continue
                distance_km = (target.position - ship.position).magnitude / 1000
                muzzle_v = weapon_state.weapon.muzzle_velocity_kps
                time_to_target = solution.time_of_flight_s
                weapon_name = weapon_state.weapon.name
                if not self._launch_projectile(
                    ship, target, weapon_state,
                    distance_m=distance_km * 1000,
                    eta_s=time_to_target,
                    hit_probability=solution.hit_probability,
                    weapon_slot=weapon_slot,
                    conversion_probability=solution.conversion_probability,
                    fire_control=fire_control_record(solution),
                ):
                    self._weapon_status(ship, weapon_slot, 'lead_unavailable', target_id)
                    continue

                self._weapon_status(ship, weapon_slot, 'fired', target_id)
                weapon_state.fire()
                if ship.power_system:
                    heat_gj = ship.power_system.fire_weapon(weapon_slot)
                    if ship.thermal_system and heat_gj > 0:
                        ship.thermal_system.add_heat("weapons", heat_gj)

                self._echo(f"  [{ship.ship_id}] FIRED {weapon_name} at {target_id}")
                self._echo(f"       Distance: {distance_km:.0f}km, ETA: {time_to_target:.1f}s, "
                      f"v: {muzzle_v:.1f}km/s, P(hit): {solution.hit_probability:.1%}")

    # -------------------------------------------------------------------------
    # Projectile Launch
    # -------------------------------------------------------------------------

    def target_motion(self, target: ShipCombatState,
                      shooter: Optional[ShipCombatState] = None) -> TargetMotion:
        """
        What ``target`` can do to a round while it flies, for the fire-control
        forecast (firecontrol.displacement_sigma_m): its full-thrust
        acceleration now (engine damage included), whether its evasion dodges
        inbound rounds (EVASIVE, or the evade overlay on any other maneuver)
        at what throttle - with the evasion's own horizon and minimum time to
        go - the part of a jink it is flying now that the lead does not
        extrapolate, and an ordered HEADING burn that has not lit yet. ``shooter`` (the firing
        ship) sets the line of fire the burns are measured across; without it
        their full magnitude counts.

        Everything here is observable from outside (hull class, drive state,
        the target's habit of jinking off rounds, which way it is turning);
        nothing reads the RNG.
        """
        accel = 0.0
        ks = getattr(target, 'kinematic_state', None)
        if ks is not None:
            accel = ks.max_acceleration_ms2() * target.get_effective_thrust_fraction()
        maneuver = target.current_maneuver
        dodges = (maneuver_reacts_to_threats(maneuver)
                  and not target.is_destroyed and not target.is_dying)
        throttle = float(maneuver.throttle) if maneuver is not None else 0.0
        line = None
        if shooter is not None:
            rel = target.position - shooter.position
            if rel.magnitude > 1.0:
                line = rel.normalized()

        def across(v: Vector3D) -> float:
            """Magnitude of v across the line of fire."""
            if line is None:
                return v.magnitude
            return (v - line * v.dot(line)).magnitude

        # A jink in progress: the evade overlay has the helm (a threat holds
        # it) and the drive is pushing the ship somewhere its lead
        # (_estimate_target_acceleration, which reads the base maneuver) does
        # not go. The EVASIVE maneuver's lead already assumes half a burn
        # along the nose; firecontrol prices it with its own dodge fraction.
        evasive = maneuver is not None and maneuver.maneuver_type == ManeuverType.EVASIVE
        jink = 0.0
        if (dodges and not evasive and ks is not None
                and getattr(target, 'execution_mode', None) in EVASION_OVERLAY_MODES):
            jink = across(self._thrust_accel(target)
                          - self._estimate_target_acceleration(target))

        # The evade overlay on a burning order (module docstring) dodges by
        # swinging the burn inside its cone: the sideways acceleration it can
        # put across the line of fire is the burn times sin(cone). Read off
        # the order's burn as the target last flew it (evade_burn).
        swing = 0.0
        burn = getattr(target, 'evade_burn', None)
        if (dodges and not evasive and burn is not None
                and not (maneuver is not None and maneuver.steers_to_aim)):
            # A fixed-line burn swung by the overlay. A range keeper is
            # priced by the older dodge model, which fits it better
            # (firecontrol.SWING_ACCEL_FRACTION comment): it also jinks at
            # full throttle whenever its correction falls below
            # EVADE_BURN_MIN_THROTTLE, and its corrections move the line.
            swing = accel * burn[0] * burn[1]
        # A range keeper turning onto its correction under the overlay burns
        # only its feed-forward share (_turn_then_burn evade=True: throttle x
        # cos(angle off), floored at EVADE_BURN_MIN_THROTTLE): its dodge is
        # priced at that throttle, not at the order's.
        dodge_throttle = throttle
        if (dodges and not evasive and burn is not None and maneuver is not None
                and maneuver.steers_to_aim and getattr(target, 'evade_off_line', False)):
            low = min(throttle, float(burn[0]))
            dodge_throttle = low + KEEPER_TURN_DODGE_SHARE * (throttle - low)

        # The HEADING burn the lead does not see yet. The lead extrapolates
        # the drive's output now; a HEADING order turns first (token throttle
        # until inside HEADING_BURN_CONE_DEG, or held until a formation's
        # burn_start_time) and then burns at the ordered throttle along the
        # ordered heading - a burn that lights pending_in seconds from now.
        # Inside the cone the nose is still swinging the last few degrees
        # onto the heading, so the same difference (ordered burn minus the
        # drive's output) is the part of the burn the lead aims wrong.
        #
        # On the tick a new HEADING order is applied, weapons fire before the
        # ship moves: its drive (and so the lead, which reads the drive)
        # still shows the LAST order's burn. The order in force turns on a
        # token throttle (or burns along the nose once inside the cone), so
        # the burn it will fly is computed from the order, not read off the
        # drive, and the part of the old burn the lead still extrapolates is
        # charged as stale (pending_burn already lit: from now). Seen in seed
        # 39 budget 100 at t=270: a cruiser leaving EVASIVE at 6.4 m/s^2 for a
        # HEADING turn at 0.7 m/s^2; six rounds forecast at 0.72 all passed
        # outside the gate.
        pending, pending_in, stale = 0.0, 0.0, 0.0
        heading_handled = False
        if (ks is not None and maneuver is not None
                and maneuver.maneuver_type == ManeuverType.HEADING
                and not maneuver.live_heading and maneuver.heading_direction
                and throttle > 0.0
                and not (dodges and getattr(target, 'execution_mode', None) in EVASION_OVERLAY_MODES)):
            hd = maneuver.heading_direction
            direction = Vector3D(hd.get('x', 0.0), hd.get('y', 0.0), hd.get('z', 0.0))
            if direction.magnitude > 0.0:
                heading_handled = True
                direction = direction.normalized()
                cone = math.radians(HEADING_BURN_CONE_DEG)
                angle = target.forward.angle_to(direction)
                hold = (maneuver.burn_start_time - self.current_time
                        if maneuver.burn_start_time is not None else 0.0)
                drive = self._thrust_accel(target)
                if maneuver is not getattr(target, 'flown_maneuver', maneuver):
                    # The order in force, as the HEADING branch of _update_ship
                    # flies it this tick.
                    if angle > cone or hold > 1e-9:
                        flown = (throttle * MANEUVER_TURN_THROTTLE
                                 if self._attitude_needs_tv(target, angle, self.time_step)
                                 else 0.0)
                    else:
                        flown = throttle
                    drive = (ks.forward * (ks.thrust_n * flown / ks.mass_kg)
                             if ks.mass_kg > 0 else Vector3D(0.0, 0.0, 0.0))
                    stale = across(self._estimate_target_acceleration(target) - drive)
                if angle > cone or hold > 1e-9:
                    pending_in = max(self._heading_burn_light_s(target, direction), hold)
                if math.isfinite(pending_in):     # a hull that cannot turn never lights it
                    pending = across(direction * (accel * min(1.0, throttle)) - drive)
                else:
                    pending_in = 0.0

        # Any other fresh order whose lead reads the drive (HEADING without a
        # pending turn-then-burn - attitude only, toward a point or ship -
        # BURN, HOLD_RANGE, a range-keeping INTERCEPT): on its first tick the
        # drive still shows the last order's burn. BURN burns along the nose
        # from the first tick; the range-keeping orders and attitude-only
        # HEADING start from a coast (they turn first), so the whole old burn
        # is stale. Orders whose lead reads the ORDER (PADLOCK, MAINTAIN,
        # plain INTERCEPT, EVASIVE) are led from the new order at once.
        # A re-issued order of the same kind on the same target (every
        # checkpoint re-sends one) changes no burn: nothing is stale.
        flown = getattr(target, 'flown_maneuver', maneuver)
        if (not heading_handled and ks is not None and maneuver is not None
                and maneuver is not flown
                and not (flown is not None
                         and flown.maneuver_type == maneuver.maneuver_type
                         and flown.target_id == maneuver.target_id
                         and flown.direction == maneuver.direction
                         and flown.heading_direction == maneuver.heading_direction)
                and not (dodges and getattr(target, 'execution_mode', None) in EVASION_OVERLAY_MODES)):
            mt = maneuver.maneuver_type
            reads_drive = (mt in (ManeuverType.HEADING, ManeuverType.BURN, ManeuverType.HOLD_RANGE)
                           or (mt == ManeuverType.INTERCEPT and maneuver.range_keeping))
            if reads_drive:
                expected = Vector3D(0.0, 0.0, 0.0)
                if mt == ManeuverType.BURN and maneuver.direction and ks.mass_kg > 0:
                    expected = ks.forward * (ks.thrust_n * max(0.0, min(1.0, throttle)) / ks.mass_kg)
                stale = across(self._estimate_target_acceleration(target) - expected)

        return TargetMotion(
            accel_ms2=accel,
            dodges=dodges,
            evasive=evasive,
            dodge_throttle=max(0.0, min(1.0, dodge_throttle)),
            dodge_horizon_s=BALLISTIC_THREAT_HORIZON_S,
            dodge_min_time_s=EVASION_TURN_ALLOWANCE_S + EVASION_MIN_JINK_S,
            jink_accel_ms2=jink,
            pending_burn_ms2=pending,
            pending_burn_in_s=pending_in,
            stale_burn_ms2=stale,
            reacting=bool(dodges and getattr(target, 'execution_mode', None)
                          in ('EVADE', 'TANK', 'BRACE', 'RUN', 'PRESENT')),
            swing_ms2=swing,
        )

    def gun_firing_solution(
        self,
        shooter: ShipCombatState,
        target: ShipCombatState,
        weapon_state: 'WeaponState',
    ) -> FiringSolution:
        """
        The firing solution for one gun at one target right now - the single
        source of P(hit): the FIRE_WHEN_OPTIMAL gate, the per-round forecast
        recorded on shot_fired, captain forecasts and threat lines, and MCP
        hit chances all call this.
        """
        # Looked up at call time (tests isolate fire control by patching it).
        from .firecontrol import calculate_hit_probability
        # Compare against the enum member: the evasive maneuver is
        # ManeuverType.EVASIVE (there is no 'EVADE'); this flag only feeds the
        # conversion roll's legacy x0.6. Whether the target DODGES rounds
        # (EVASIVE or the evade overlay) is TargetMotion.dodges.
        maneuver = target.current_maneuver
        is_evading = (maneuver is not None
                      and getattr(maneuver, 'maneuver_type', None) == ManeuverType.EVASIVE)
        # Use target geometry if available, otherwise create a simple one
        # (ShipGeometry has no beam_m/nose_section_length kwargs - passing
        # them raised TypeError and crashed the sim for geometry-less ships)
        target_geometry = target.geometry or ShipGeometry(
            length_m=100.0,
            radius_m=12.5,
            nose_cone_length_m=20.0,
            engine_section_length_m=20.0,
        )
        return calculate_hit_probability(
            shooter_position=shooter.position,
            shooter_velocity=shooter.velocity,
            target_position=target.position,
            target_velocity=target.velocity,
            target_geometry=target_geometry,
            target_forward=target.forward,
            muzzle_velocity_kps=weapon_state.weapon.muzzle_velocity_kps,
            target_is_evading=is_evading,
            target_motion=self.target_motion(target, shooter),
        )

    def _estimate_target_acceleration(self, target: ShipCombatState) -> Vector3D:
        """
        Estimate target's current acceleration vector based on their maneuver.

        This is used for lead calculation - if target is maneuvering (INTERCEPT,
        EVADE, etc.), we need to account for their acceleration in the
        intercept prediction.

        Returns:
            Estimated acceleration vector in m/s^2
        """
        # If no maneuver or maneuver is coast/maintain, no acceleration
        if not target.current_maneuver:
            return Vector3D.zero()

        maneuver = target.current_maneuver
        maneuver_type = maneuver.maneuver_type

        # Get max acceleration capability
        max_accel_ms2 = target.kinematic_state.max_acceleration_ms2()
        throttle = maneuver.throttle

        # Determine acceleration direction based on maneuver type
        if maneuver_type == ManeuverType.MAINTAIN:
            # Coasting - no acceleration
            return Vector3D.zero()

        elif maneuver_type == ManeuverType.BRAKE:
            # Braking - accelerating opposite to velocity
            if target.velocity.magnitude > 1.0:
                accel_dir = target.velocity.normalized() * -1
                return accel_dir * max_accel_ms2 * throttle
            return Vector3D.zero()

        elif maneuver_type == ManeuverType.INTERCEPT:
            if maneuver.range_keeping:
                # Standoff INTERCEPT throttles and flips on its own: read
                # the drive's actual output instead of the ordered throttle.
                return self._thrust_accel(target)
            # Intercepting - accelerating toward some target
            # The actual direction depends on their target, but we can
            # approximate as accelerating in their forward direction
            return target.forward * max_accel_ms2 * throttle

        elif maneuver_type == ManeuverType.HOLD_RANGE:
            # Range keeping mostly coasts with small corrections.
            return self._thrust_accel(target)

        elif maneuver_type == ManeuverType.EVASIVE:
            # Evading - direction changes frequently, hard to predict
            # Use forward direction as approximation (conservative)
            return target.forward * max_accel_ms2 * throttle * 0.5

        elif maneuver_type in (ManeuverType.BURN, ManeuverType.HEADING):
            # Read the drive's actual output - what a fire-control track sees
            # in the plume - not the order. HEADING turns first and burns once
            # nose-on (token throttle meanwhile), formation orders hold the
            # burn until burn_start_time, toward_point/toward_ship throttle
            # down to arrive, and throttle 0 only points the nose: extrapolating
            # "full burn along the ordered heading" through any of those
            # over-led the round by 0.5 * a * T^2 (13 km for a 2 g hull and a
            # 36 s flight). Measured: replaying recorded rounds at HEADING
            # targets 200+ km out (n=432, mostly the old-code flash mirror)
            # against the targets' real paths, rounds aimed this way pass the
            # 500 m gate 40% of the time vs 32% for the order-read lead; in
            # seeded engine engagements against HEADING burners gate passes
            # go 0.97/0.90/0.84 -> 1.00/0.96/0.87 for flights <12/12-25/25-40 s
            # (0.62 -> 0.59 beyond 40 s, where the turn-phase plume
            # under-reads a burn that is about to start).
            return self._thrust_accel(target)

        elif maneuver_type == ManeuverType.PADLOCK:
            # Padlock - tracking target rotationally, no thrust
            # Ship coasts while keeping nose on target
            return Vector3D.zero()

        # Default: assume forward acceleration
        return target.forward * max_accel_ms2 * throttle

    def _launch_projectile(
        self,
        shooter: ShipCombatState,
        target: ShipCombatState,
        weapon_state: WeaponState,
        distance_m: float = None,
        eta_s: float = None,
        hit_probability: float = None,
        weapon_slot: int = None,
        conversion_probability: float = None,
        fire_control: Optional[dict] = None,
    ) -> bool:
        """Launch a kinetic projectile from shooter toward target.

        Handles both turreted and fixed weapons:
        - Turreted weapons (coilgun batteries): calculate lead, aim turret
        - Fixed weapons (spinal coilers): fire along ship forward with limited gimbal

        Args:
            shooter: Ship firing the projectile
            target: Target ship
            weapon_state: Weapon being fired
            distance_m: Distance to target in meters (for recording)
            eta_s: Estimated time to target in seconds (for recording)
            hit_probability: Fire-control P(hit) forecast (recorded)
            weapon_slot: Weapon slot index (for recording)
            conversion_probability: P(lands | arrives where aimed) - what the
                terminal dispersion roll consumes (None = hit_probability)
            fire_control: The forecast's inputs (fire_control_record), recorded
                on shot_fired as 'fc' so calibration can re-evaluate the model

        Returns:
            True if projectile was launched, False if target not in arc.
        """
        weapon = weapon_state.weapon

        # Estimate target's current acceleration for better lead calculation
        target_acceleration = self._estimate_target_acceleration(target)

        # Calculate fire direction based on weapon type
        fire_direction = weapon_state.calculate_fire_direction(
            ship_forward=shooter.forward,
            ship_velocity=shooter.velocity,
            target_position=target.position,
            target_velocity=target.velocity,
            shooter_position=shooter.position,
            target_acceleration=target_acceleration
        )

        if fire_direction is None:
            # Target not in weapon arc - can't fire
            return False

        # Create projectile
        projectile = KineticProjectile.from_launch(
            shooter_position=shooter.position,
            shooter_velocity=shooter.velocity,
            target_direction=fire_direction,
            muzzle_velocity_kps=weapon.muzzle_velocity_kps,
            mass_kg=weapon.warhead_mass_kg
        )

        # Track projectile. The aim error the firing solution is leaving on the
        # table is measured HERE, against the target's velocity at the trigger,
        # so terminal resolution can tell "fire control never had it" apart
        # from "something knocked it off course in flight".
        self._projectile_seq += 1
        proj_id = f"proj_{shooter.ship_id}_{self._projectile_seq:04d}"
        self.projectiles.append(ProjectileInFlight(
            projectile_id=proj_id,
            projectile=projectile,
            source_ship_id=shooter.ship_id,
            target_ship_id=target.ship_id,
            launch_time=self.current_time,
            hit_probability=hit_probability,
            conversion_probability=conversion_probability,
            launch_miss_margin_m=self._projectile_miss_margin_m(
                projectile.position, projectile.velocity, target
            ),
            weapon=weapon
        ))

        # Update stats
        shooter.shots_fired += 1
        self.metrics.total_shots_fired += 1

        # Recoil: noted now, applied once everybody has fired (_apply_recoil),
        # so no other gun or ship aims on a hull that is already kicked.
        recoil = None
        if self.gun_recoil:
            mount = weapon_state.mount
            recoil = impact_physics.gun_recoil(
                shooter, weapon.warhead_mass_kg, weapon.muzzle_velocity_kps * 1000.0,
                fire_direction, mount.pos if mount is not None else None)
            push, turn = self._pending_recoil.get(
                shooter.ship_id, (Vector3D.zero(), Vector3D.zero()))
            self._pending_recoil[shooter.ship_id] = (push + recoil[0], turn + recoil[1])

        # Shot heat is charged once, by the capacitor discharge at the call
        # site (power.fire_weapon: shot energy x (1 - efficiency)). The flat
        # 0.5 GJ adder that used to sit here double-counted every shot.

        # Build event data with firing info for recording
        event_data = {
            'projectile_id': proj_id,
            'kinetic_energy_gj': projectile.kinetic_energy_gj,
            'muzzle_velocity_kps': weapon.muzzle_velocity_kps,
            'weapon_type': weapon.weapon_type,
            'weapon_name': weapon.name,
            'is_turreted': weapon.is_turreted,
            'salvo_index': weapon_state.salvo_index,
            'salvo_size': weapon.salvo_size,
            'barrel': weapon_state.shots_fired % 2 if weapon.is_turreted else 0,
            'fire_direction': f"({fire_direction.x:.3f}, {fire_direction.y:.3f}, {fire_direction.z:.3f})"
        }
        # Add optional firing data if provided
        if distance_m is not None:
            event_data['distance_km'] = distance_m / 1000.0
        if eta_s is not None:
            event_data['eta_s'] = eta_s
        if hit_probability is not None:
            event_data['hit_probability'] = hit_probability
        if conversion_probability is not None:
            event_data['conversion_probability'] = conversion_probability
        if fire_control:
            event_data['fc'] = fire_control
        if recoil is not None:
            # What this shot does to the shooter: m/s, pitch/yaw deg/s, roll deg/s
            dv, spin, roll = impact_physics.recoil_motion(shooter, *recoil)
            event_data['recoil'] = [round(dv.magnitude, 3), round(math.degrees(spin.magnitude), 4),
                                    round(math.degrees(roll), 4)]
        if weapon_slot is not None:
            event_data['weapon_slot'] = weapon_slot
            self._projectile_slots[proj_id] = weapon_slot

        self._log_event(SimulationEventType.PROJECTILE_LAUNCHED, shooter.ship_id, target.ship_id, event_data)

        return True

    # -------------------------------------------------------------------------
    # Simulation Loop
    # -------------------------------------------------------------------------

    def run(self, duration: float, realtime: bool = False) -> None:
        """
        Run the simulation for a specified duration.

        Args:
            duration: Total simulation time in seconds.
            realtime: If True, run at realtime speed (not implemented).
        """
        self._running = True
        self._log_event(SimulationEventType.SIMULATION_STARTED)

        end_time = self.current_time + duration

        while self._running and self.current_time < end_time:
            if not self._paused:
                self.step()
            else:
                # Don't busy-spin at 100% CPU while paused
                time.sleep(0.01)

        self.metrics.battle_duration = self.current_time

        # Log projectiles still in flight at end
        in_flight_count = len(self.projectiles)

        self._log_event(SimulationEventType.SIMULATION_ENDED, data={
            'duration': self.current_time,
            'ships_destroyed': len(self.metrics.ships_destroyed),
            'projectiles_in_flight': in_flight_count
        })

    def step(self) -> list[SimulationEvent]:
        """
        Execute a single simulation step.

        Returns:
            List of events that occurred during this step.
        """
        events_before = len(self.events)
        dt = self.time_step

        # Check for decision point. Also trigger at t=0 (0 >= interval is
        # False, so captains previously issued no commands for the entire
        # first decision interval and ships drifted uncommanded).
        first_step = self.current_time == 0.0 and self.last_decision_time == 0.0
        decided = False
        if first_step or (self.current_time - self.last_decision_time >= self.decision_interval):
            self._trigger_decision_points()
            decided = True
            self.last_decision_time = self.current_time

        # Resolve weapons fire for every ship BEFORE any ship moves.
        #
        # Firing solutions must be computed from a single consistent snapshot of
        # the battlefield. Previously this ran inside the per-ship update loop, so
        # a shooter saw already-updated ships at T1 and not-yet-updated ships at
        # T0, while _update_projectiles unconditionally rolls the target back to
        # T0 - leaving a residual aim error of |v_target| * dt for whichever side
        # happened to be updated first. Hit or miss on crossing shots was decided
        # by dict insertion order. Firing from T0 for everyone makes the aim
        # solution consistent with how projectiles are propagated, and makes the
        # engagement symmetric between factions.
        self._process_pending_torpedo_launches()
        arcs_on = self.weapon_arcs
        if arcs_on:
            if decided and not self._arcs_settled and self._arcs_ready_to_settle():
                self.settle_arcs()
            # Body frame of every hull for this tick; mounts train on their
            # targets from the same start-of-step snapshot fire control uses.
            self._arcs_begin_tick()
        for ship in self.ships.values():
            # A surrendered ship is out of the fight: its standing weapons
            # orders must not keep firing (see also the target check below).
            if (not ship.is_destroyed and not ship.is_dying and not ship.is_surrendered
                    and not ship.crew_incapacitated):
                if arcs_on:
                    self._arcs_train_guns(ship, dt)
                self._process_weapons_orders(ship)

        # Point defense engages incoming torpedoes and projectiles. It runs on
        # the same start-of-step snapshot as fire control: it used to run
        # after ships had moved but before torpedoes had, so every PD range
        # mixed two instants (error = ship speed x dt; a 30 km/s fleet saw a
        # torpedo 240 km out at 270 km, outside its 250 km envelope).
        self._update_point_defense(dt)

        # Roll to unmask: each hull's roll about its thrust axis, decided
        # from the same snapshot (never changes where the drive points).
        if arcs_on and self.roll_to_unmask:
            self._arcs_update_rolls(dt)

        # The guns' recoil reaches the hulls (velocity, spin, roll rate): after
        # everything that reads the start-of-step picture, before they move.
        self._apply_recoil()

        # Launch sequence: the hulls as they are now, before anyone moves -
        # what every round still ejecting / separating clears against.
        self._launch_snap = (torpedo_launch.snapshot(self)
                             if any(tf.torpedo.in_launch_sequence for tf in self.torpedoes)
                             else None)

        # Update all ships (each one against the same start-of-step picture
        # of the others, see _update_ships)
        self._update_ships(dt)

        # Ships have already moved. Impulses change the velocity for the
        # next step, never the swept path traversed during this one. Keep
        # the same motion for both passes, including simultaneous arrivals.
        self._sweep_velocities = {s.ship_id: s.velocity for s in self.ships.values()}
        try:
            self._update_projectiles(dt)
            self._update_torpedoes(dt)
        finally:
            self._sweep_velocities = None

        # Reactor detonations queued by this tick's deaths reach their
        # surroundings (ships, torpedoes); deaths they cause detonate next tick.
        battle_damage.resolve_pending_blasts(self)

        # Drive plume wash: every ship in another ship's exhaust this tick,
        # computed from one snapshot of the moved fleet and applied in id
        # order (no RNG; never kills by itself - see src/drive_plume.py).
        drive_plume.resolve_plume_wash(self, dt)

        # Check for battle end conditions
        # (No last-tick flush is needed: resolving a blast never kills, so it
        # never queues another one; a chain death - a hulk whose fuse the
        # blast burned down - happens on a later tick,
        # and the battle does not end while a dying hulk is still pending.)
        self._check_battle_end()

        # Advance time
        self.current_time += dt

        # Return the events generated during this step (the old code returned
        # a list that was never appended to, so callers always saw nothing)
        return self.events[events_before:]

    def _apply_recoil(self) -> None:
        """Push and turn every ship that fired this tick by its shots' recoil."""
        if not self._pending_recoil:
            return
        pending, self._pending_recoil = self._pending_recoil, {}
        for ship_id, (push, turn) in pending.items():
            ship = self.ships.get(ship_id)
            if ship is not None and not ship.is_destroyed and not ship.is_dying:
                impact_physics.apply_recoil(ship, push, turn, roll=self.roll_to_unmask)

    def stop(self) -> None:
        """Stop the simulation."""
        self._running = False

    def pause(self) -> None:
        """Pause the simulation."""
        self._paused = True

    def resume(self) -> None:
        """Resume the simulation."""
        self._paused = False

    # -------------------------------------------------------------------------
    # Ship Update
    # -------------------------------------------------------------------------

    def _update_ships(self, dt: float) -> None:
        """
        Advance every ship one step, each against the SAME start-of-step
        snapshot of all the others.

        Ships used to be updated in place, one after another in dict order,
        so a ship updated later steered on the already-moved position,
        velocity and drive burn of every ship updated before it, while the
        first ones saw everybody at the start of the step. Dict order is
        alpha first, and the difference is not small: two mirrored fleets
        ordered to HOLD_RANGE on each other did not fly mirrored courses -
        alpha, seeing beta's drives still cold, went to CLOSE at full throttle;
        beta, updated next, saw alpha already charging, planned around that
        burn and sat in HOLD at 5%. Mirror battles were then decided by which
        fleet had been added to the simulation first (same seed, insertion
        order swapped: the winner swapped with it).

        Here each ship's new state is staged and its start-of-step state put
        back until every ship has been updated, exactly as weapons fire and
        point defence already resolve from one snapshot (see step()). What
        another ship's steering reads - kinematic state, the drive's applied
        throttle (_thrust_accel) and the standing maneuver (_keeps_range) - is
        therefore the same for every ship, whatever the insertion order.

        A death inside this loop is staged the same way: a reactor meltdown
        (heat) or a dying hulk's fuse running out flips is_destroyed /
        is_dying while the ship is being updated, and a ship updated later
        used to see its target already gone (INTERCEPT / HOLD_RANGE / PADLOCK
        coast at once) where one updated earlier still steered on it. The
        death itself - event, kill credit, queued reactor blast - happens
        when it happens; only what the OTHER ships see of it this step is
        held back to the end of the loop. (crew_incapacitated needs no
        staging: it is only ever set by the plume wash at the end of step(),
        so the weapons loop and this one read the same value for everyone;
        the coast it forces clears current_maneuver, which is staged.)
        """
        # Drive interlock (src/drive_plume.py): every ship's throttle cap for
        # this step, from the same start-of-step snapshot (pure, no RNG; the
        # prediction shadow runs this very code and so predicts capped burns).
        self._drive_interlock_caps = drive_plume.interlock_caps(self, dt)
        # The spin (angular_velocity_rad_s about angular_axis, and the turn's
        # rotation_state) is staged with the attitude it drives: another
        # ship's fire-control forecast reads it (_heading_burn_light_s).
        staged = []
        for ship in self.ships.values():
            seen_by_others = (ship.kinematic_state.copy(),
                              getattr(ship, 'applied_throttle', 0.0),
                              ship.current_maneuver,
                              ship.is_destroyed, ship.is_dying,
                              ship.angular_velocity_rad_s, ship.angular_axis,
                              copy.copy(ship.rotation_state), ship.flown_maneuver,
                              [copy.copy(v) for v in ship.hull_vents])
            self._advance_ship(ship, dt)
            staged.append((ship, ship.kinematic_state,
                           getattr(ship, 'applied_throttle', 0.0),
                           ship.current_maneuver,
                           ship.is_destroyed, ship.is_dying,
                           ship.angular_velocity_rad_s, ship.angular_axis,
                           ship.rotation_state, ship.current_maneuver,
                           ship.hull_vents))
            (ship.kinematic_state, ship.applied_throttle, ship.current_maneuver,
             ship.is_destroyed, ship.is_dying, ship.angular_velocity_rad_s,
             ship.angular_axis, ship.rotation_state, ship.flown_maneuver,
             ship.hull_vents) = seen_by_others
        for (ship, state, applied_throttle, maneuver, destroyed, dying,
             spin, spin_axis, rotation, flown, vents) in staged:
            ship.kinematic_state = state
            ship.applied_throttle = applied_throttle
            ship.current_maneuver = maneuver
            ship.is_destroyed = destroyed
            ship.is_dying = dying
            ship.angular_velocity_rad_s = spin
            ship.angular_axis = spin_axis
            ship.rotation_state = rotation
            ship.flown_maneuver = flown
            ship.hull_vents = vents

    def _advance_ship(self, ship: ShipCombatState, dt: float) -> None:
        """One ship's step inside _update_ships: fly it, or coast the wreck."""
        if not ship.is_destroyed:
            self._update_ship(ship, dt)
        else:
            # A wreck keeps coasting on its last velocity (no thrust, no
            # control). It used to freeze in space while its recorded
            # velocity stayed at the last value. Everything that fights
            # (targeting, PD, collisions, blasts, victory) skips
            # is_destroyed ships, so only its position moves.
            ks = ship.kinematic_state
            ks.position = ks.position + ks.velocity * dt

    def _update_ship(self, ship: ShipCombatState, dt: float) -> None:
        """Update a single ship for one time step."""
        # A dying ship is a physics object on a fuse, not a combatant: no
        # maneuvers, no weapons, no thermal/power management - just the
        # tumble, the sputtering torch, and the countdown.
        if ship.is_dying:
            self._update_dying_ship(ship, dt)
            return

        # An incapacitated crew (radiation, src/drive_plume.py) flies nothing:
        # whatever was ordered, the ship coasts.
        if getattr(ship, 'crew_incapacitated', False):
            ship.current_maneuver = None

        # Process current maneuver
        ship.execution_mode = 'COAST'
        throttle = 0.0
        gimbal_pitch = 0.0
        gimbal_yaw = 0.0
        ship.attitude_commanded = False
        ship.evade_burn = None
        ship.evade_swing = False
        ship.evade_off_line = False

        if ship.current_maneuver:
            maneuver = ship.current_maneuver

            if maneuver.is_complete(self.current_time):
                self._log_event(SimulationEventType.MANEUVER_COMPLETED, ship.ship_id, data={
                    'maneuver_type': maneuver.maneuver_type.name
                })
                ship.current_maneuver = None
            else:
                throttle = maneuver.throttle

                # Evasion overlay (Maneuver.evade): while a threat is actually
                # inbound, threat-aware evasion flies the ship; otherwise the
                # base maneuver below does.
                overlay_throttle = None
                overlay = bool(maneuver.evade) and maneuver.maneuver_type != ManeuverType.EVASIVE
                self._burn_note = None
                if overlay and (maneuver.burn_mode != 'continuous' or throttle > 0):
                    overlay_throttle = self._evasion_overlay(ship, maneuver, throttle, dt)

                if overlay_throttle is not None:
                    # In continuous mode an overlay may steer but the pilot
                    # retains throttle control, including partial settings.
                    if maneuver.burn_mode != 'continuous':
                        throttle = overlay_throttle
                else:
                    throttle = self._fly_maneuver(ship, maneuver, throttle, dt)
                note = self._burn_note
                if (overlay and note is not None and note[1] >= EVADE_BURN_MIN_THROTTLE
                        and ship.get_effective_thrust_fraction() > 0.0):
                    # Burning with the overlay on: what the forecast prices.
                    ship.evade_burn = (note[1], math.sin(self._evade_burn_swing(ship)[0]),
                                       note[0])

        # No attitude command this tick: the ship's RCS brakes the spin it
        # carries, at RCS authority, and the nose keeps swinging while it
        # does. (It used to zero a live spin for free - a thrust-vectoring
        # rate gone in one tick, up to ~200 ticks' worth of RCS authority.)
        if not ship.attitude_commanded:
            self._brake_spin(ship, dt)

        # Active hull-breach / cook-off gas vents apply continuous exiting-gas
        # reaction thrust and off-axis torque (bleeding fuel on tank ruptures).
        impact_physics.step_hull_vents(ship, dt)

        # Recoil trim: a puff of the drive against a kick from the ship's own
        # guns that RCS cannot hold.
        trim = (self._recoil_trim(ship, throttle, dt)
                if ship.recoil_spin is not None or ship.recoil_roll != 0.0 else 0.0)
        ordered = throttle
        throttle = max(throttle, trim)

        # Drive interlock: never cook a friendly astern (src/drive_plume.py).
        if throttle > 0.0 or getattr(ship, 'drive_interlock', None) is not None:
            throttle = drive_plume.apply_interlock(self, ship, throttle, dt)
        if trim > 0.0:
            self._stop_recoil_spin(ship, throttle / trim)

        # Apply engine damage to effective thrust
        engine_eff = ship.get_effective_thrust_fraction()
        effective_throttle = throttle * engine_eff

        # PD, like every weapon, runs off the ship-systems bus (see
        # PowerSystem.update); it no longer takes its draw out of the drive.

        # Record the average applied throttle, including fuel-limited burns.
        requested = ship.current_maneuver.throttle if ship.current_maneuver else 0.0
        ks = ship.kinematic_state
        fuel_needed = ks.thrust_n * max(0.0, min(1.0, effective_throttle)) / ks.exhaust_velocity_ms * dt
        fuel_fraction = min(1.0, ks.propellant_kg / fuel_needed) if fuel_needed > 0 else 1.0
        ship.applied_throttle = max(0.0, min(1.0, effective_throttle)) * fuel_fraction
        if ship.execution_mode == 'COAST' and ship.current_maneuver:
            ship.execution_mode = ship.current_maneuver.maneuver_type.name
        # (a trim puff is no change of what the drive is doing: not logged)
        execution = (ship.execution_mode,
                     round(ship.applied_throttle if ordered > 0.0 else 0.0, 2), round(requested, 2),
                     ship.evade_swing, ship.evade_off_line)
        key = (ship.ship_id, 'execution')
        if self.evidence.transitions.get(key) != execution:
            self.evidence.transitions[key] = execution
            data = {'mode': ship.execution_mode, 'requested_throttle': requested,
                    'applied_throttle': ship.applied_throttle, 'engine_fraction': engine_eff,
                    'fuel_fraction': fuel_fraction}
            if ship.evade_swing:
                # The evade overlay is swinging the order's burn (module
                # docstring): the drive is on the order, the mode says why.
                data['swing'] = True
                if ship.evade_off_line:
                    # ... still turning onto its line (outside the cone)
                    data['off_line'] = True
            self._log_event(SimulationEventType.EXECUTION_STATE, ship.ship_id, data=data)

        # Update kinematic state with reduced thrust if engines damaged
        ship.kinematic_state = propagate_state(
            ship.kinematic_state, dt, effective_throttle, gimbal_pitch, gimbal_yaw
        )

        # Update thermal system
        if ship.thermal_system:
            # Heat that reached the meltdown line this step (shots, PD bursts
            # and last tick's heating) kills before the radiators get a say.
            if ship.thermal_system.heat_fraction >= REACTOR_MELTDOWN_HEAT_FRACTION:
                self._reactor_meltdown(ship)
                return

            # Drive waste heat scales with the throttle actually PRODUCED
            # (engine damage, dry tanks): full burn = the radiators' rating.
            ship.thermal_system.set_drive_throttle(ship.applied_throttle)

            # Radiators: the ladder's forced extension, then "auto" mode.
            # Runs before the heat update so a panel that deploys this tick
            # also rejects this tick (sim_trace 'rad' flips on this frame).
            self._update_radiator_automation(ship)

            # Generate continuous heat, reject through the radiators
            ship.thermal_system.update(dt)

            for level in ship.thermal_system.crossed_warning_levels():
                self._log_event(SimulationEventType.HEAT_WARNING, ship.ship_id, data={
                    'level': level,
                    'heat': round(ship.thermal_system.heat_fraction, 3),
                })

            if ship.thermal_system.heat_fraction >= REACTOR_MELTDOWN_HEAT_FRACTION:
                self._reactor_meltdown(ship)
                return

        # Update power system: the systems bus charges the capacitors, scaled
        # by reactor module health; the battery covers any deficit. This
        # replaces both the full-throttle power cliff and the reactor-damage
        # cooldown multiplier.
        if ship.power_system:
            ship.power_system.set_drive_throttle(ship.applied_throttle)
            ship.power_system.set_bus_scale(ship.reactor_effectiveness)
            ship.power_system.update(dt)

        # Update weapon cooldowns
        for weapon_state in ship.weapons.values():
            weapon_state.update(dt)


    # -------------------------------------------------------------------------
    # Damage Propagation
    # -------------------------------------------------------------------------

    def _propagate_internal_damage(
        self,
        ship: ShipCombatState,
        hit_result: HitResult,
        impact_vector: Vector3D
    ) -> None:
        """Propagate penetrating damage through ship modules."""
        if not ship.module_layout or not hit_result.location:
            return

        # Create damage cone
        entry_point = ship.position  # Simplified
        damage_cone = DamageCone.from_weapon_type(
            entry_point=entry_point,
            direction=impact_vector,
            energy_gj=hit_result.remaining_damage_gj,
            is_missile=False
        )

        # Propagate damage
        results = self.damage_propagator.propagate(damage_cone, ship.module_layout)

        for result in results:
            self._log_event(SimulationEventType.MODULE_DAMAGED, ship.ship_id, data={
                'module_name': result.module_name,
                'damage_gj': result.damage_taken_gj,
                'health_remaining': result.health_after,
                'destroyed': result.destroyed
            })

            if result.destroyed:
                self._log_event(SimulationEventType.MODULE_DESTROYED, ship.ship_id, data={
                    'module_name': result.module_name
                })
                self._echo(f"  !!! [{ship.ship_id}] MODULE DESTROYED: {result.module_name}")
                self._disable_weapon_for_module(ship, result.module_name)

    def _disable_weapon_for_module(self, ship: ShipCombatState, module_name: str) -> None:
        """
        Disable the weapon corresponding to a destroyed weapon module.

        The old implementation used a hard-coded name map that only covered the
        destroyer layout, so destroyed weapon modules on every other ship class
        kept firing. Now falls back to a structural mapping: the Nth gun module
        in the layout (nose to tail) maps to the Nth non-PD weapon slot, and PD
        modules map to PD slots/turrets by the same ordinal rule. A module
        named like a whole PD array disables every PD turret.
        """
        # Explicit legacy mapping (destroyer layout) takes precedence
        module_to_weapon = {
            "Spinal Coiler Mount": "weapon_0",
            "Dorsal Turret Mount": "weapon_1",
            "PD Laser Dorsal": "pd_0",
            "PD Laser Ventral": "pd_1",
        }

        def _is_pd_name(name: str) -> bool:
            lname = name.lower()
            return "point defense" in lname or lname.startswith("pd") or " pd " in f" {lname} "

        def _disable_slot(slot: str) -> None:
            if slot in ship.weapons:
                ship.weapons[slot].is_operational = False
            # PD engagements run off ship.point_defense, so the matching
            # turret state must be disabled too (slot pd_N -> Nth turret)
            if slot.startswith("pd"):
                try:
                    idx = int(slot.split("_")[-1])
                except ValueError:
                    return
                if 0 <= idx < len(ship.point_defense):
                    ship.point_defense[idx].is_operational = False

        weapon_slot = module_to_weapon.get(module_name)
        if weapon_slot:
            _disable_slot(weapon_slot)
            return

        # Structural fallback for layouts not covered by the explicit map
        if not ship.module_layout:
            return

        weapon_modules = [
            m
            for layer in ship.module_layout.layers
            for m in layer.modules
            if m.module_type == ModuleType.WEAPON
        ]
        pd_module_names = [m.name for m in weapon_modules if _is_pd_name(m.name)]
        gun_module_names = [m.name for m in weapon_modules if not _is_pd_name(m.name)]

        gun_slots = [s for s in ship.weapons if not s.startswith("pd")]
        pd_slots = [s for s in ship.weapons if s.startswith("pd")]

        if module_name in gun_module_names:
            idx = gun_module_names.index(module_name)
            if idx < len(gun_slots):
                _disable_slot(gun_slots[idx])
        elif module_name in pd_module_names:
            if "array" in module_name.lower():
                # A single array module represents the whole PD suite
                for slot in pd_slots:
                    _disable_slot(slot)
                for pd_state in ship.point_defense:
                    pd_state.is_operational = False
            else:
                idx = pd_module_names.index(module_name)
                if idx < len(pd_slots):
                    _disable_slot(pd_slots[idx])
                elif idx < len(ship.point_defense):
                    ship.point_defense[idx].is_operational = False
            self._echo(f"  !!! [{ship.ship_id}] {module_name} DESTROYED - {weapon_slot} disabled")

        # Also check PD lasers
        if weapon_slot and hasattr(ship, 'pd_lasers') and ship.pd_lasers:
            if weapon_slot in ship.pd_lasers:
                ship.pd_lasers[weapon_slot].is_operational = False

    def _reactor_destroyed(self, ship: ShipCombatState) -> bool:
        """Whether any critical reactor module on this hull is destroyed."""
        return any(
            r.is_destroyed and r.is_critical
            for r in ship._get_modules_by_type("reactor")
        )

    def _check_ship_destroyed(self, ship: ShipCombatState, attacker_id: Optional[str]) -> None:
        """
        Check if a ship has taken a killing blow, and route it into the right
        death: a destroyed reactor detonates immediately, anything else
        (bridge kill, hull integrity zero) starts the death spiral - the ship
        goes combat-dead and tumbles until its reactor lets go.
        """
        if ship.is_destroyed:
            return

        # A ship already in its death spiral only escalates if a follow-up
        # hit reaches the reactor; the timer reduction for ordinary hits is
        # applied at the hit-resolution site where the damage figure lives.
        if ship.is_dying:
            if self._reactor_destroyed(ship):
                self._destroy_ship(ship, attacker_id, cause='reactor_destroyed')
            return

        lethal = (
            (ship.module_layout is not None
             and ship.module_layout.has_critical_damage)
            or ship.hull_integrity <= 0
        )
        if not lethal:
            return

        if self._reactor_destroyed(ship):
            self._destroy_ship(ship, attacker_id, cause='reactor_destroyed')
        else:
            self._start_death_spiral(ship, attacker_id)

    def _start_death_spiral(self, ship: ShipCombatState, attacker_id: Optional[str]) -> None:
        """
        Put a mortally wounded ship into its death spiral: combat systems
        dead, torch sputtering, slow uncontrolled tumble, reactor containment
        failing on a random 0..DYING_MAX_DURATION_S fuse.
        """
        ship.is_dying = True
        ship.kill_credit = attacker_id
        ship.dying_time_remaining = self.rng.uniform(0.0, DYING_MAX_DURATION_S)
        ship.dying_torch_on = self.rng.random() < 0.5
        ship.dying_torch_throttle = self.rng.uniform(
            DYING_TORCH_THROTTLE_MIN, DYING_TORCH_THROTTLE_MAX
        )
        # Random fallback tumble axis: consume the same RNG draws for determinism,
        # then prefer real physical spin imparted by the killing impact / venting gas.
        axis = Vector3D(
            self.rng.gauss(0.0, 1.0), self.rng.gauss(0.0, 1.0), self.rng.gauss(0.0, 1.0)
        )
        if axis.magnitude < 1e-9:
            axis = Vector3D(0.0, 0.0, 1.0)
        rand_rate = math.radians(self.rng.uniform(
            DYING_TUMBLE_RATE_MIN_DEG_S, DYING_TUMBLE_RATE_MAX_DEG_S
        ))
        live_axis = getattr(ship, 'angular_axis', None)
        live_rate = float(getattr(ship, 'angular_velocity_rad_s', 0.0) or 0.0)
        if live_axis is not None and live_rate >= 0.015:
            ship.dying_tumble_axis = live_axis.normalized()
            ship.dying_tumble_rate_rad_s = min(
                impact_physics.MAX_DYING_SPIN_RAD_S,
                max(live_rate, math.radians(DYING_TUMBLE_RATE_MIN_DEG_S)),
            )
        else:
            ship.dying_tumble_axis = axis.normalized()
            ship.dying_tumble_rate_rad_s = rand_rate

        # Combat-dead: drop orders, targets, and fire-control state. Weapons,
        # PD, and captain decisions are gated off elsewhere by is_dying.
        ship.current_maneuver = None
        ship.weapons_orders = {}
        ship.primary_target_id = None

        self._log_event(SimulationEventType.SHIP_DYING, ship.ship_id, data={
            'killer_id': attacker_id,
            'hull_integrity': ship.hull_integrity,
            'detonation_in_s': ship.dying_time_remaining,
        })
        self._echo(f"  !!! [{ship.ship_id}] MORTALLY WOUNDED - reactor containment "
              f"failing, detonation in {ship.dying_time_remaining:.1f}s")

    def _detonate_reactor(self, ship: ShipCombatState,
                          cause: str = 'reactor_detonation') -> None:
        """
        The dying ship's reactor finally lets go. Destroying the reactor
        modules here matters beyond bookkeeping: the recorded
        MODULE_DESTROYED event is what tells the replay viewer this death
        detonates immediately instead of getting a second client-side drift.
        """
        for module in ship._get_modules_by_type("reactor"):
            if not module.is_destroyed:
                module.health_percent = 0.0
                self._log_event(SimulationEventType.MODULE_DESTROYED, ship.ship_id, data={
                    'module_name': module.name
                })
        self._destroy_ship(ship, ship.kill_credit, cause=cause)

    def _reactor_meltdown(self, ship: ShipCombatState) -> None:
        """
        Heat reached REACTOR_MELTDOWN_HEAT_FRACTION: containment fails and the
        reactor detonates at once - the same death as a reactor kill, with
        cause 'reactor_overheat'. No kill credit: the ship cooked itself.
        """
        heat = ship.thermal_system.heat_fraction if ship.thermal_system else 0.0
        self._log_event(SimulationEventType.REACTOR_MELTDOWN, ship.ship_id, data={
            'heat': round(heat, 3),
        })
        self._echo(f"  !!! [{ship.ship_id}] REACTOR MELTDOWN at {heat * 100:.0f}% heat")
        self._detonate_reactor(ship, cause='reactor_overheat')

    def _destroy_ship(
        self,
        ship: ShipCombatState,
        attacker_id: Optional[str],
        cause: str,
    ) -> None:
        """Final destruction: the reactor has gone up, the ship is removed from play."""
        ship.is_destroyed = True
        ship.is_dying = False
        ship.dying_thrust = 0.0
        ship.dying_torch_on = False
        if ship.kill_credit is None:
            ship.kill_credit = attacker_id
        self.metrics.ships_destroyed.append(ship.ship_id)

        self._log_event(SimulationEventType.SHIP_DESTROYED, ship.ship_id, data={
            'killer_id': ship.kill_credit,
            'hull_integrity': ship.hull_integrity,
            'cause': cause,
        })
        # The reactor has gone up: its blast reaches the surroundings at the
        # end of this tick (battle_damage.resolve_pending_blasts).
        battle_damage.queue_reactor_blast(self, ship, cause)

    # -------------------------------------------------------------------------
    # Decision Points
    # -------------------------------------------------------------------------

    def _trigger_decision_points(self) -> None:
        """Trigger decision callbacks for all active ships."""
        self._log_event(SimulationEventType.DECISION_POINT_REACHED, data={
            'time': self.current_time
        })

        if not self._decision_callback:
            return

        for ship in self.ships.values():
            if ship.is_destroyed or ship.is_dying:
                continue

            try:
                commands = self._decision_callback(ship.ship_id, self)
                if commands:
                    for cmd in commands:
                        self.inject_command(ship.ship_id, cmd)
                        self._log_event(SimulationEventType.COMMAND_ISSUED, ship.ship_id, data={
                            'command': str(type(cmd).__name__)
                        })
            except Exception as e:
                # Log error but don't crash simulation
                self._log_event(SimulationEventType.COMMAND_ISSUED, ship.ship_id, data={
                    'error': str(e)
                })

    # -------------------------------------------------------------------------
    # Battle End Check
    # -------------------------------------------------------------------------

    def _check_battle_end(self) -> None:
        """Check if the battle should end."""
        active_factions: set[str] = set()
        detonation_pending = False

        for ship in self.ships.values():
            if ship.is_destroyed:
                continue
            if ship.is_dying:
                # Combat-dead, but its reactor hasn't gone up yet: don't cut
                # the simulation short of the detonation, or the recording
                # ends on an intact-looking hulk and the kill never lands in
                # the metrics.
                detonation_pending = True
                continue
            active_factions.add(ship.faction)

        if len(active_factions) <= 1 and not detonation_pending:
            self._running = False

    # -------------------------------------------------------------------------
    # Event Logging
    # -------------------------------------------------------------------------

    def add_event_callback(self, callback: Callable[['SimulationEvent'], None]) -> None:
        """
        Register a callback to be called for each simulation event.

        Args:
            callback: Function that takes a SimulationEvent.
        """
        self._event_callbacks.append(callback)

    def remove_event_callback(self, callback: Callable[['SimulationEvent'], None]) -> None:
        """Remove an event callback."""
        if callback in self._event_callbacks:
            self._event_callbacks.remove(callback)

    def _echo(self, *args: Any, **kwargs: Any) -> None:
        """Console narration; silent when ``self.echo`` is off (shadow sims)."""
        if getattr(self, 'echo', True):
            print(*args, **kwargs)

    def _log_event(
        self,
        event_type: SimulationEventType,
        ship_id: Optional[str] = None,
        target_id: Optional[str] = None,
        data: Optional[dict] = None
    ) -> SimulationEvent:
        """Log a simulation event and notify callbacks."""
        # A gun round's impact / miss names the slot that fired it. Those
        # events carried no slot (or 'unknown'), so every recorded hit and
        # miss, every captain's shot history ("You fired unknown") and every
        # DAMAGE TAKEN line lost the weapon.
        if (event_type in (SimulationEventType.PROJECTILE_IMPACT,
                           SimulationEventType.PROJECTILE_MISS)
                and data and data.get('weapon_slot') in (None, 'unknown')):
            slot = self._projectile_slots.get(data.get('projectile_id'))
            if slot is not None:
                data = {**data, 'weapon_slot': slot}
        event = SimulationEvent(
            event_type=event_type,
            timestamp=self.current_time,
            ship_id=ship_id,
            target_id=target_id,
            data=self.evidence.enrich(event_type.name, ship_id, data)
        )
        self.events.append(event)

        # Notify event callbacks
        for callback in self._event_callbacks:
            try:
                callback(event)
            except Exception as e:
                print(f"[SIM] Event callback error: {e}")

        return event

    # -------------------------------------------------------------------------
    # State Snapshot
    # -------------------------------------------------------------------------

    def get_battle_snapshot(self, ship_id: str) -> dict:
        """
        Get a snapshot of the battle state from a ship's perspective.

        This is the data that would be passed to an LLM for decision making.

        Args:
            ship_id: ID of the ship requesting the snapshot.

        Returns:
            Dict containing battle state information.
        """
        ship = self.get_ship(ship_id)
        if not ship:
            return {}

        enemies = self.get_enemy_ships(ship_id)
        friendlies = self.get_friendly_ships(ship_id)

        # Find closest enemy
        closest_enemy = None
        closest_distance = float('inf')
        for enemy in enemies:
            dist = ship.distance_to(enemy)
            if dist < closest_distance:
                closest_distance = dist
                closest_enemy = enemy

        # Get incoming threats
        incoming_torpedoes = [
            {
                'torpedo_id': t.torpedo_id,
                'source_ship_id': t.source_ship_id,
                'position': t.torpedo.position.to_tuple(),
                'velocity': t.torpedo.velocity.magnitude / 1000,
                'distance_km': ship.position.distance_to(t.torpedo.position) / 1000,
                'armed': t.torpedo.armed
            }
            for t in self.torpedoes
            if t.torpedo.target_id == ship_id
        ]

        return {
            'timestamp': self.current_time,
            'own_ship': {
                'ship_id': ship.ship_id,
                'ship_type': ship.ship_type,
                'position_km': (ship.position / 1000).to_tuple(),
                'velocity_kps': (ship.velocity / 1000).magnitude,
                'forward': ship.forward.to_tuple(),
                'delta_v_remaining_kps': ship.remaining_delta_v_kps,
                'heat_percent': ship.heat_percent,
                'hull_integrity': ship.hull_integrity,
                'weapons': {
                    slot: {
                        'ammo': ws.ammo_remaining,
                        'cooldown': ws.cooldown_remaining,
                        'operational': ws.is_operational
                    }
                    for slot, ws in ship.weapons.items()
                }
            },
            'enemies': [
                {
                    'ship_id': e.ship_id,
                    'ship_type': e.ship_type,
                    'position_km': (e.position / 1000).to_tuple(),
                    'velocity_kps': (e.velocity / 1000).magnitude,
                    'distance_km': ship.distance_to(e) / 1000,
                    'closing_rate_kps': ship.closing_rate_to(e) / 1000,
                    'hull_integrity': e.hull_integrity
                }
                for e in enemies
            ],
            'friendlies': [
                {
                    'ship_id': f.ship_id,
                    'ship_type': f.ship_type,
                    'distance_km': ship.distance_to(f) / 1000
                }
                for f in friendlies
            ],
            'incoming_threats': incoming_torpedoes,
            'engagement_range_km': closest_distance / 1000 if closest_enemy else 0,
            'primary_target_id': ship.primary_target_id,
            'current_maneuver': ship.current_maneuver.maneuver_type.name if ship.current_maneuver else None
        }

    # -------------------------------------------------------------------------
    # Event History
    # -------------------------------------------------------------------------

    def get_events_since(self, since_time: float) -> list[SimulationEvent]:
        """Get all events since a given time."""
        return [e for e in self.events if e.timestamp >= since_time]

    def get_events_for_ship(self, ship_id: str) -> list[SimulationEvent]:
        """Get all events involving a specific ship."""
        return [
            e for e in self.events
            if e.ship_id == ship_id or e.target_id == ship_id
        ]

    def get_events_by_type(self, event_type: SimulationEventType) -> list[SimulationEvent]:
        """Get all events of a specific type."""
        return [e for e in self.events if e.event_type == event_type]

    # -------------------------------------------------------------------------
    # LLM Sensor Report
    # -------------------------------------------------------------------------

    def generate_sensor_report(self, ship_id: str) -> str:
        """
        Generate a human-readable sensor report for LLM decision making.

        This produces a clear, structured text report that an LLM can easily
        parse and use to make tactical decisions. The format is designed for
        clarity and actionability.

        Args:
            ship_id: ID of the ship requesting the report.

        Returns:
            Formatted string containing tactical situation report.
        """
        snapshot = self.get_battle_snapshot(ship_id)
        if not snapshot:
            return f"ERROR: Ship {ship_id} not found in simulation."

        ship = self.get_ship(ship_id)
        lines = []

        # Header
        lines.append("=" * 60)
        lines.append(f"TACTICAL SENSOR REPORT - {ship_id.upper()}")
        lines.append(f"Time: T+{snapshot['timestamp']:.1f}s")
        lines.append("=" * 60)

        # Own ship status
        own = snapshot['own_ship']
        lines.append("")
        lines.append("YOUR SHIP STATUS:")
        lines.append(f"  Class: {own['ship_type'].title()}")
        lines.append(f"  Position: ({own['position_km'][0]:.1f}, {own['position_km'][1]:.1f}, {own['position_km'][2]:.1f}) km")
        lines.append(f"  Speed: {own['velocity_kps']:.2f} km/s")
        lines.append(f"  Hull Integrity: {own['hull_integrity']:.1f}%")
        lines.append(f"  Heat Level: {own['heat_percent']:.1f}%")
        lines.append(f"  Delta-V Remaining: {own['delta_v_remaining_kps']:.1f} km/s")

        # Armor status
        if ship and ship.armor:
            lines.append("")
            lines.append("  ARMOR:")
            for loc in [HitLocation.NOSE, HitLocation.LATERAL, HitLocation.TAIL]:
                section = ship.armor.get_section(loc)
                if section:
                    lines.append(f"    {loc.value.title()}: {section.thickness_cm:.1f}cm ({section.protection_percent:.0f}% protection)")

        # Weapons status
        lines.append("")
        lines.append("  WEAPONS:")
        for slot, weapon_data in own['weapons'].items():
            status = "READY" if weapon_data['operational'] and weapon_data['cooldown'] <= 0 else "RELOADING"
            if not weapon_data['operational']:
                status = "DAMAGED"
            lines.append(f"    {slot}: {status} (Ammo: {weapon_data['ammo']}, Cooldown: {weapon_data['cooldown']:.1f}s)")

        # Torpedo launcher
        if ship and ship.torpedo_launcher:
            torp_status = "READY" if ship.torpedo_launcher.can_launch(self.current_time) else "RELOADING"
            # TorpedoLauncher has no 'torpedoes_remaining' attribute - the old
            # code raised AttributeError for any torpedo-armed ship
            lines.append(f"    torpedo_launcher: {torp_status} (Torpedoes: {ship.torpedo_launcher.current_magazine})")

        # Point defense
        if ship and ship.point_defense:
            pd_ready = sum(1 for pd in ship.point_defense if pd.can_fire())
            lines.append(f"    point_defense: {pd_ready}/{len(ship.point_defense)} turrets ready")

        # Enemy contacts
        enemies = snapshot['enemies']
        lines.append("")
        lines.append(f"ENEMY CONTACTS ({len(enemies)}):")
        if enemies:
            for i, enemy in enumerate(sorted(enemies, key=lambda e: e['distance_km']), 1):
                closing = enemy['closing_rate_kps']
                closing_str = f"closing at {closing:.1f} km/s" if closing > 0 else f"opening at {-closing:.1f} km/s"
                bearing = self._calculate_bearing(ship_id, enemy['ship_id'])
                lines.append(f"  [{i}] {enemy['ship_id']} ({enemy['ship_type'].title()})")
                lines.append(f"      Distance: {enemy['distance_km']:.1f} km, {closing_str}")
                lines.append(f"      Bearing: {bearing}")
                lines.append(f"      Hull: {enemy['hull_integrity']:.0f}%")
        else:
            lines.append("  No enemy contacts detected.")

        # Friendly contacts
        friendlies = snapshot['friendlies']
        if friendlies:
            lines.append("")
            lines.append(f"FRIENDLY CONTACTS ({len(friendlies)}):")
            for friendly in friendlies:
                lines.append(f"  - {friendly['ship_id']} ({friendly['ship_type'].title()}) at {friendly['distance_km']:.1f} km")

        # Incoming threats
        threats = snapshot['incoming_threats']
        lines.append("")
        lines.append(f"INCOMING THREATS ({len(threats)}):")
        if threats:
            for threat in threats:
                eta = threat['distance_km'] / max(threat['velocity'], 0.001)
                status = "ARMED" if threat['armed'] else "arming"
                lines.append(f"  ! TORPEDO from {threat['source_ship_id']}")
                lines.append(f"    Distance: {threat['distance_km']:.1f} km, ETA: {eta:.1f}s, Status: {status}")
        else:
            lines.append("  No incoming threats detected.")

        # Recent events (last 30 seconds)
        recent_events = self.get_events_since(self.current_time - 30.0)
        combat_events = [e for e in recent_events if e.event_type in [
            SimulationEventType.DAMAGE_TAKEN,
            SimulationEventType.PROJECTILE_IMPACT,
            SimulationEventType.TORPEDO_IMPACT,
            SimulationEventType.PD_TORPEDO_DESTROYED,
            SimulationEventType.PD_SLUG_DESTROYED
        ] and (e.ship_id == ship_id or e.target_id == ship_id)]

        if combat_events:
            lines.append("")
            lines.append("RECENT COMBAT EVENTS (last 30s):")
            for event in combat_events[-5:]:  # Last 5 events
                if event.event_type == SimulationEventType.DAMAGE_TAKEN and event.ship_id == ship_id:
                    dmg = event.data.get('damage_gj', 0)
                    loc = event.data.get('location', 'unknown')
                    lines.append(f"  - T+{event.timestamp:.1f}s: Took {dmg:.1f} GJ damage to {loc}")
                elif event.event_type == SimulationEventType.PROJECTILE_IMPACT and event.target_id == ship_id:
                    lines.append(f"  - T+{event.timestamp:.1f}s: Hit by projectile from {event.ship_id}")
                elif event.event_type == SimulationEventType.PD_TORPEDO_DESTROYED and event.ship_id == ship_id:
                    lines.append(f"  - T+{event.timestamp:.1f}s: Point defense destroyed incoming torpedo")

        # Tactical summary
        lines.append("")
        lines.append("-" * 60)
        lines.append("TACTICAL SUMMARY:")

        if enemies:
            closest_enemy = min(enemies, key=lambda e: e['distance_km'])
            engagement_range = closest_enemy['distance_km']

            # Determine engagement phase
            if closest_enemy['closing_rate_kps'] > 1.0:
                phase = "CLOSING - Engagement imminent"
            elif closest_enemy['closing_rate_kps'] < -1.0:
                phase = "SEPARATING - Consider pursuit or disengage"
            else:
                phase = "HOLDING - Relative position stable"

            lines.append(f"  Engagement Range: {engagement_range:.1f} km")
            lines.append(f"  Phase: {phase}")

            # Weapon recommendations
            ready_weapons = [slot for slot, w in own['weapons'].items()
                           if w['operational'] and w['cooldown'] <= 0 and w['ammo'] > 0]
            if ready_weapons:
                lines.append(f"  Ready Weapons: {', '.join(ready_weapons)}")
        else:
            lines.append("  No enemies in sensor range.")

        # Current orders
        if snapshot['current_maneuver']:
            lines.append(f"  Current Maneuver: {snapshot['current_maneuver']}")
        if snapshot['primary_target_id']:
            lines.append(f"  Primary Target: {snapshot['primary_target_id']}")

        lines.append("-" * 60)
        lines.append("END SENSOR REPORT")
        lines.append("")

        return "\n".join(lines)

    def _calculate_bearing(self, from_ship_id: str, to_ship_id: str) -> str:
        """Calculate bearing from one ship to another in human-readable form."""
        from_ship = self.get_ship(from_ship_id)
        to_ship = self.get_ship(to_ship_id)

        if not from_ship or not to_ship:
            return "unknown"

        # Get direction vector
        direction = (to_ship.position - from_ship.position).normalized()
        forward = from_ship.forward

        # Calculate angle to forward
        import math
        angle = math.degrees(forward.angle_to(direction))

        # Determine rough bearing
        if angle < 30:
            return "AHEAD"
        elif angle < 60:
            return "FORWARD-QUARTER"
        elif angle < 120:
            return "BEAM (side)"
        elif angle < 150:
            return "AFT-QUARTER"
        else:
            return "ASTERN"




# =============================================================================
# EXAMPLE USAGE / SELF-TEST
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("AI COMMANDERS COMBAT SIMULATION ENGINE - SELF TEST")
    print("=" * 70)

    # Create a simple test simulation
    print("\n--- Creating Simulation ---")
    sim = CombatSimulation(time_step=1.0, decision_interval=30.0, seed=42)

    # Create two test ships
    from physics import create_ship_state_from_specs

    # Ship A - at origin, facing +X
    ship_a_kinematic = create_ship_state_from_specs(
        wet_mass_tons=2000,
        dry_mass_tons=1900,
        length_m=100,
        position=Vector3D(0, 0, 0),
        velocity=Vector3D(5000, 0, 0),  # 5 km/s
        forward=Vector3D(1, 0, 0)
    )

    ship_a = ShipCombatState(
        ship_id="alpha_1",
        ship_type="destroyer",
        faction="alpha",
        kinematic_state=ship_a_kinematic
    )

    # Add a weapon
    test_weapon = Weapon(
        name="Test Coilgun",
        weapon_type="coilgun",
        kinetic_energy_gj=15.0,
        cooldown_s=5.0,
        range_km=500,
        flat_chipping=0.8,
        magazine=100,
        muzzle_velocity_kps=10.0,
        warhead_mass_kg=25.0
    )
    ship_a.weapons["spinal"] = WeaponState(weapon=test_weapon, ammo_remaining=100)

    # Ship B - 200 km away, facing -X (toward Ship A)
    ship_b_kinematic = create_ship_state_from_specs(
        wet_mass_tons=2000,
        dry_mass_tons=1900,
        length_m=100,
        position=Vector3D(200_000, 10_000, 0),  # 200 km away
        velocity=Vector3D(-5000, 0, 0),  # 5 km/s toward ship A
        forward=Vector3D(-1, 0, 0)
    )

    ship_b = ShipCombatState(
        ship_id="beta_1",
        ship_type="destroyer",
        faction="beta",
        kinematic_state=ship_b_kinematic
    )
    ship_b.weapons["spinal"] = WeaponState(weapon=test_weapon, ammo_remaining=100)

    sim.add_ship(ship_a)
    sim.add_ship(ship_b)

    print(f"Ships added: {list(sim.ships.keys())}")
    print(f"Ship A position: {ship_a.position}")
    print(f"Ship B position: {ship_b.position}")
    print(f"Initial distance: {ship_a.distance_to(ship_b) / 1000:.1f} km")
    print(f"Closing rate: {ship_a.closing_rate_to(ship_b) / 1000:.1f} km/s")

    # Test fire command
    print("\n--- Testing Fire Command ---")
    result = sim.inject_command("alpha_1", {
        'type': 'fire_at',
        'weapon_slot': 'spinal',
        'target_id': 'beta_1'
    })
    print(f"Fire command accepted: {result}")
    print(f"Projectiles in flight: {len(sim.projectiles)}")

    # Run a few simulation steps
    print("\n--- Running 10 Steps ---")
    for i in range(10):
        sim.step()

    print(f"Current time: {sim.current_time:.1f}s")
    print(f"Projectiles in flight: {len(sim.projectiles)}")
    print(f"Ship A ammo: {sim.ships['alpha_1'].weapons['spinal'].ammo_remaining}")
    print(f"Events logged: {len(sim.events)}")

    # Test maneuver
    print("\n--- Testing Maneuver ---")
    maneuver = Maneuver(
        maneuver_type=ManeuverType.INTERCEPT,
        start_time=sim.current_time,
        duration=60.0,
        throttle=0.5,
        target_id="beta_1"
    )
    sim.inject_command("alpha_1", maneuver)

    # Run more steps
    for i in range(50):
        sim.step()

    print(f"Current time: {sim.current_time:.1f}s")
    print(f"Ship A position: {ship_a.position}")
    print(f"Distance now: {ship_a.distance_to(ship_b) / 1000:.1f} km")

    # Print battle snapshot
    print("\n--- Battle Snapshot ---")
    snapshot = sim.get_battle_snapshot("alpha_1")
    print(f"Timestamp: {snapshot['timestamp']:.1f}s")
    print(f"Enemies: {len(snapshot['enemies'])}")
    if snapshot['enemies']:
        print(f"  - {snapshot['enemies'][0]['ship_id']}: {snapshot['enemies'][0]['distance_km']:.1f} km")
    print(f"Engagement range: {snapshot['engagement_range_km']:.1f} km")

    # Print event summary
    print("\n--- Event Summary ---")
    event_counts: dict[str, int] = {}
    for event in sim.events:
        name = event.event_type.name
        event_counts[name] = event_counts.get(name, 0) + 1

    for event_type, count in sorted(event_counts.items()):
        print(f"  {event_type}: {count}")

    # Print metrics
    print("\n--- Metrics ---")
    print(f"Total shots fired: {sim.metrics.total_shots_fired}")
    print(f"Total hits: {sim.metrics.total_hits}")
    print(f"Hit rate: {sim.metrics.hit_rate * 100:.1f}%")

    print("\n" + "=" * 70)
    print("Combat simulation engine tests completed!")
    print("=" * 70)

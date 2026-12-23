"""Torpedo stepping, datalink retargeting, launch release, and hit resolution."""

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
except ImportError:
    from sim_types import *  # noqa: F401,F403


class _SimTorpedoMixin:
    # -------------------------------------------------------------------------
    # Torpedo Update
    # -------------------------------------------------------------------------

    def _torpedo_rng(self, torp_flight: 'TorpedoInFlight') -> random.Random:
        """
        Deterministic RNG stream private to one torpedo.

        Derived from the simulation seed and the torpedo's id, so a given
        round rolls the same way regardless of how many other rounds are in
        flight or what order they are evaluated in.
        """
        cached = getattr(torp_flight, '_rng', None)
        if cached is None:
            cached = random.Random(
                f"{self._initial_seed}:{torp_flight.torpedo_id}"
            )
            torp_flight._rng = cached
        return cached

    # How much delta-v a retargeting round must still hold AFTER the steer
    # to the new intercept: enough for the terminal maneuver, mirroring the
    # launcher's ~10% terminal reserve. Below that the chase would arrive
    # with nothing left to correct with.
    RETARGET_MIN_RESERVE_KPS = 1.0
    RETARGET_RESERVE_FRACTION = 0.08
    # Do not chase a new target for longer than this - a minutes-long stern
    # chase across the whole battlespace is a culled round in denial.
    RETARGET_MAX_INTERCEPT_S = 600.0
    # Once lasers are this far through to its guidance, a retargeting round
    # stops optimizing impact energy and races its own blindness instead.
    RETARGET_HURRY_HEAT_FRACTION = 0.35

    def _retarget_torpedo(self, torp_flight: 'TorpedoInFlight') -> Optional['ShipCombatState']:
        """
        Try to acquire a replacement target for a round whose target died.

        The round measures its own seeker health to pick an imperative:
        - Fresh seeker: choose the reachable enemy whose intercept leaves the
          most delta-v in the tank - surplus becomes terminal closing speed,
          and impact energy scales with its square.
        - PD-singed seeker (past RETARGET_HURRY_HEAT_FRACTION of the blind
          threshold): choose the FASTEST reachable intercept - every extra
          second of flight is more laser dwell on already-cooked electronics.

        Returns the new target ship, or None if nothing is reachable within
        the delta-v and time budgets.
        """
        torp = torp_flight.torpedo
        candidates = self.get_enemy_ships(torp_flight.source_ship_id)
        if not candidates:
            return None

        reserve_kps = max(
            self.RETARGET_MIN_RESERVE_KPS,
            torp.specs.total_delta_v_kps * self.RETARGET_RESERVE_FRACTION,
        )
        hurried = torp_flight.burn_fraction >= self.RETARGET_HURRY_HEAT_FRACTION

        best = None
        best_score = -float('inf')
        best_fuel = 0.0
        best_time = 0.0
        for candidate in candidates:
            ok, t_intercept, fuel_left = torp.can_intercept(
                candidate.position, self._sweep_velocity(candidate)
            )
            if not ok or t_intercept > self.RETARGET_MAX_INTERCEPT_S:
                continue
            if fuel_left < reserve_kps:
                continue
            score = -t_intercept if hurried else fuel_left
            if score > best_score:
                best = candidate
                best_score = score
                best_fuel = fuel_left
                best_time = t_intercept

        if best is None:
            return None

        old_target_id = torp.target_id
        torp.target_id = best.ship_id
        # The APN acceleration estimator is target-specific state; feeding
        # it the velocity delta between the OLD and NEW target would inject
        # a huge phantom acceleration into the first guidance solution.
        torp.last_observed_target_velocity = None
        torp.estimated_target_accel = Vector3D.zero()
        # Closest approach and the target-side terminal latch were measured
        # against the OLD target. Kept, they resolved the round against the
        # new one on the first tick its CPA fell in-step - with the dead
        # target's miss distance (phantom hits from 100+ km, or a live round
        # discarded as a miss) - and put the new target straight into PRESENT.
        torp_flight.min_distance_to_target = float('inf')
        torp_flight.prev_distance_to_target = float('inf')
        torp_flight.terminal_latched = False

        self._log_event(
            SimulationEventType.TORPEDO_RETARGETED,
            torp_flight.source_ship_id,
            target_id=best.ship_id,
            data={
                'torpedo_id': torp_flight.torpedo_id,
                'old_target_id': old_target_id,
                'new_target_id': best.ship_id,
                'distance_km': torp.position.distance_to(best.position) / 1000,
                'time_to_intercept_s': best_time,
                'dv_remaining_kps': torp.remaining_delta_v_kps,
                'selection_mode': 'fastest' if hurried else 'max_energy',
                'seeker_heat_fraction': round(torp_flight.burn_fraction, 3),
            },
        )
        return best

    # -------------------------------------------------------------------------
    # Torpedo datalink (src/torpedo_link.py)
    # -------------------------------------------------------------------------

    def _reassign_torpedo(self, torp_flight: 'TorpedoInFlight', ship: 'ShipCombatState',
                          reason: str, group: str, group_size: int = 1,
                          time_to_intercept_s: Optional[float] = None,
                          selection_mode: str = 'max_energy') -> None:
        """Point a live round at ``ship`` for the datalink: a fresh engagement
        (the same resets as _retarget_torpedo) and a new cruise floor - the
        closure it already has toward ``ship`` plus whatever the tank holds
        beyond the steer and the reassignment reserve, never above its
        profile's floor - so it never burns the reserve to regain speed
        (src/torpedo.py cruise_floor_kps). Recorded as torpedo_retargeted
        with reason / group."""
        torp = torp_flight.torpedo
        ok, t_int, left = torp.can_intercept(ship.position, ship.velocity)
        if time_to_intercept_s is None:
            time_to_intercept_s = t_int
        cap = max(self.RETARGET_MIN_RESERVE_KPS,
                  torp.specs.total_delta_v_kps * self.RETARGET_RESERVE_FRACTION)
        spare = (max(0.0, left - torpedo_link.reassign_reserve_kps(t_int, cap))
                 if ok else 0.0)
        rel = ship.position - torp.position
        d = rel.magnitude
        closure_kps = (-(ship.velocity - torp.velocity).dot(rel / d) / 1000.0
                       if d > 0 else 0.0)
        torp.cruise_floor_override_kps = min(profile_cruise_floor_kps(torp.profile),
                                             max(0.0, closure_kps) + spare)
        old_target_id = torp.target_id
        torp.target_id = ship.ship_id
        torp.last_observed_target_velocity = None
        torp.estimated_target_accel = Vector3D.zero()
        torp_flight.min_distance_to_target = float('inf')
        torp_flight.prev_distance_to_target = float('inf')
        torp_flight.terminal_latched = False
        self._log_event(
            SimulationEventType.TORPEDO_RETARGETED,
            torp_flight.source_ship_id,
            target_id=ship.ship_id,
            data={
                'torpedo_id': torp_flight.torpedo_id,
                'old_target_id': old_target_id,
                'new_target_id': ship.ship_id,
                'distance_km': torp.position.distance_to(ship.position) / 1000,
                'time_to_intercept_s': time_to_intercept_s,
                'dv_remaining_kps': torp.remaining_delta_v_kps,
                'selection_mode': selection_mode,
                'seeker_heat_fraction': round(torp_flight.burn_fraction, 3),
                'reason': reason,
                'group': group,
                'group_size': group_size,
                'profile': torp.profile,
            },
        )

    def _torpedo_datalink(self) -> None:
        """Group reassignment of lost targets and reserve-profile surplus
        diversion, per side, from the start-of-tick state (before any round
        moves). Sides are independent and every choice is sorted by stable
        ids, so neither side order nor list order can change an outcome."""
        by_side: dict[str, list] = {}
        for tf in self.torpedoes:
            if tf.is_disabled or tf.torpedo.fuel_exhausted:
                continue   # a blinded or dry round is off the link
            src = self.get_ship(tf.source_ship_id)
            if src is None:
                continue
            by_side.setdefault(src.faction, []).append(tf)
        for faction in sorted(by_side):
            self._torpedo_datalink_side(
                faction, sorted(by_side[faction], key=lambda tf: tf.torpedo_id))

    def _link_options(self, tf: 'TorpedoInFlight', enemies: list, exclude: str = None):
        torp = tf.torpedo
        cap = max(self.RETARGET_MIN_RESERVE_KPS,
                  torp.specs.total_delta_v_kps * self.RETARGET_RESERVE_FRACTION)
        hurried = tf.burn_fraction >= self.RETARGET_HURRY_HEAT_FRACTION
        opts = []
        for ship in enemies:
            if ship.ship_id == exclude:
                continue
            g = torpedo_link.reassign_gate(torp, ship, self.RETARGET_MAX_INTERCEPT_S, cap)
            if g.ok:
                opts.append(torpedo_link.Option(
                    ship.ship_id, -g.t_s if hurried else g.fuel_left_kps,
                    g.t_s, g.fuel_left_kps))
        return opts, ('fastest' if hurried else 'max_energy')

    def torpedo_board(self, faction: str) -> dict:
        """The datalink's board for ``faction``: per live enemy hull with live
        rounds of this side homing on it, {'rounds': [...], 'need':
        RoundsNeeded, 'keep': kill_count, 'eta': sorted forecast arrivals}.
        The same numbers the captain's OVERKILL line and the admiral's
        TORPEDO ECONOMY quote (torpedo_link.need_for / kill_count)."""
        board = {}
        for tf in sorted(self.torpedoes, key=lambda x: x.torpedo_id):
            if tf.is_disabled or tf.torpedo.fuel_exhausted:
                continue
            src = self.get_ship(tf.source_ship_id)
            tgt = self.get_ship(tf.torpedo.target_id)
            if (src is None or src.faction != faction or tgt is None or tgt.is_destroyed
                    or tgt.is_dying or tgt.is_surrendered):
                continue
            board.setdefault(tgt.ship_id, []).append(tf)
        out = {}
        for sid, rounds in sorted(board.items()):
            tgt = self.get_ship(sid)
            need = torpedo_link.need_for(self, tgt, rounds)
            out[sid] = {'rounds': rounds, 'need': need,
                        'keep': torpedo_link.kill_count(need),
                        'eta': sorted(torpedo_link.round_forecast(tf.torpedo, tgt).eta_s
                                      for tf in rounds)}
        return out

    def _torpedo_datalink_side(self, faction: str, members: list) -> None:
        enemies = sorted((s for s in self.ships.values()
                          if s.faction != faction and not s.is_destroyed
                          and not s.is_dying and not s.is_surrendered),
                         key=lambda s: s.ship_id)
        if not enemies:
            return
        by_id = {s.ship_id: s for s in enemies}
        orphans, homing = [], []
        for tf in members:
            tgt = self.get_ship(tf.torpedo.target_id)
            # A dying hulk is already lost, and a ship that struck its colours
            # is out of the fight (owner decision, pass 5): their rounds are
            # reassigned as soon as anything else is reachable, else they keep
            # homing on it (a surrender never shields a fleet-mate, and it
            # does not shield the ship from rounds nobody could re-task).
            if tgt is None or tgt.is_destroyed or tgt.is_dying or tgt.is_surrendered:
                orphans.append(tf)
            else:
                homing.append(tf)
        need_cache: dict = {}

        def inbound_on(sid):
            return [tf for tf in homing if tf.torpedo.target_id == sid]

        def board_for(candidates):
            """need (kill_count) and inbound arrival times per enemy: sized on
            the rounds already homing on it, else on ``candidates``."""
            need, eta = {}, {}
            for s in enemies:
                inbound = inbound_on(s.ship_id)
                sized = inbound or candidates
                need[s.ship_id] = torpedo_link.kill_count(
                    torpedo_link.need_for(self, s, sized, need_cache))
                eta[s.ship_id] = [torpedo_link.round_forecast(tf.torpedo, s).eta_s
                                  for tf in inbound]
            return need, eta

        # (a) group reassignment of rounds whose target is lost
        if orphans:
            rounds, modes = [], {}
            for tf in orphans:
                opts, modes[tf.torpedo_id] = self._link_options(tf, enemies)
                rounds.append((tf.torpedo_id, opts))
            if any(opts for _, opts in rounds):
                placeable = [tf for tf, (_, o) in zip(orphans, rounds) if o]
                need, eta = board_for(placeable)
                plan = torpedo_link.plan_group(rounds, need, eta)
                times = {tid: {o.target_id: o.t_s for o in opts} for tid, opts in rounds}

                def why(tf):
                    tgt = self.get_ship(tf.torpedo.target_id)
                    return ('target_surrendered' if tgt is not None and tgt.is_surrendered
                            and not tgt.is_destroyed and not tgt.is_dying else 'target_lost')
                sizes: dict = {}
                for tf in orphans:
                    if tf.torpedo_id in plan:
                        sizes[why(tf)] = sizes.get(why(tf), 0) + 1
                for tf in orphans:
                    sid = plan.get(tf.torpedo_id)
                    if sid is None:
                        continue
                    reason = why(tf)
                    self._reassign_torpedo(
                        tf, by_id[sid], reason, f"{faction}@{self.current_time:g}:{reason}",
                        sizes[reason],
                        time_to_intercept_s=times[tf.torpedo_id][sid],
                        selection_mode=modes[tf.torpedo_id])
                    homing.append(tf)

        # (c) surplus diversion: reserve-profile rounds only, on a slow clock
        if not torpedo_link.LINK_SURPLUS_DIVERSION:
            return
        last = self._link_surplus_t.get(faction)
        if last is not None and self.current_time - last < torpedo_link.LINK_SURPLUS_INTERVAL_S:
            return
        reserve_rounds = [tf for tf in homing
                          if tf.torpedo.profile == TORPEDO_PROFILE_RESERVE]
        if not reserve_rounds:
            return
        self._link_surplus_t[faction] = self.current_time
        surplus_rounds = []
        for sid in sorted({tf.torpedo.target_id for tf in reserve_rounds}):
            target = by_id.get(sid)
            if target is None:
                continue
            inbound = inbound_on(sid)
            keep = torpedo_link.kill_count(torpedo_link.need_for(self, target, inbound,
                                                                 need_cache))
            if len(inbound) <= keep:
                continue
            # the first `keep` arrivals stay; later reserve rounds beyond them
            # that are not yet committed are surplus
            order = sorted(inbound, key=lambda tf: (
                torpedo_link.round_forecast(tf.torpedo, target).eta_s, tf.torpedo_id))
            for tf in order[keep:]:
                if tf.torpedo.profile != TORPEDO_PROFILE_RESERVE:
                    continue
                if (torpedo_link.round_forecast(tf.torpedo, target).eta_s
                        > torpedo_link.LINK_COMMITTED_S):
                    surplus_rounds.append(tf)
        if not surplus_rounds:
            return
        need, eta = board_for(surplus_rounds)
        rounds, modes = [], {}
        for tf in surplus_rounds:
            opts, modes[tf.torpedo_id] = self._link_options(tf, enemies,
                                                             exclude=tf.torpedo.target_id)
            rounds.append((tf.torpedo_id, opts))
        # Whole strikes only (torpedo_link.plan_packets): a packet that cannot
        # fill its new target's need would trickle into that target's PD and
        # kill nothing (measured: a torpedo cruiser against the gunline lost
        # 17 of 66 kills to partial packets); such rounds stay where they are.
        plan = torpedo_link.plan_packets(rounds, need,
                                         {sid: len(v) for sid, v in eta.items()})
        if not plan:
            return
        group = f"{faction}@{self.current_time:g}:datalink_surplus"
        times = {tid: {o.target_id: o.t_s for o in opts} for tid, opts in rounds}
        for tf in surplus_rounds:
            sid = plan.get(tf.torpedo_id)
            if sid is None:
                continue
            self._reassign_torpedo(
                tf, by_id[sid], 'datalink_surplus', group, len(plan),
                time_to_intercept_s=times[tf.torpedo_id][sid],
                selection_mode=modes[tf.torpedo_id])

    def _launch_heading(self, torp: Torpedo, target: ShipCombatState, dt: float) -> Vector3D:
        """The first guidance heading of a round still separating: what its
        guidance would command now (COLLISION: the engine's own law, which
        also feeds the seeker's target-acceleration estimator the TARGET's
        velocity only), else / when that would coast, the line of sight."""
        if torp.guidance_mode == GuidanceMode.COLLISION:
            command = TorpedoGuidance().update_collision_guidance(
                torp, target.position, self._sweep_velocity(target), dt)
            if (command.throttle > 0 and not command.use_rcs
                    and command.direction.magnitude > 0.01):
                return command.direction.normalized()
        los = (target.position - self._sweep_velocity(target) * dt) - torp.position
        return los.normalized() if los.magnitude > 0 else torp.launch_seq.nose

    def _launch_los(self, torp: Torpedo, target: ShipCombatState, dt: float) -> Vector3D:
        """Unit line of sight from the round to its target, both at the start
        of the tick (the target rolled back, as the guidance does)."""
        los = (target.position - self._sweep_velocity(target) * dt) - torp.position
        return los.normalized() if los.magnitude > 0 else Vector3D(1.0, 0.0, 0.0)

    def _release_torpedo(self, torp_flight: TorpedoInFlight, seq: Any, reason: str,
                         snaps: dict) -> None:
        """End a round's launch sequence: the torch lights this tick."""
        torp = torp_flight.torpedo
        # The torch lights along the nose, which the sequence turned onto the
        # crab burn direction (torpedo_launch.crab_direction): its first tick
        # nulls the sideways launch drift (left to the APN law, a 20-30 m/s
        # drift held a reserve round off its terminal burn: 27 GJ instead of
        # 34 head-on). The engine then follows the nose for the window
        # (torpedo_launch.steer).
        torpedo_launch.release(seq, self.current_time, reason)
        own = snaps.get(seq.source_id)
        gap = (torpedo_launch.hull_gap_m(own, torp.position)
               if own is not None and not own.gone else None)
        data = {
            'torpedo_id': torp_flight.torpedo_id,
            'delay_s': round(self.current_time - seq.t0, 3),
            'reason': reason,
            'own_gap_m': round(gap, 1) if gap is not None else None,
            'nose': [round(c, 4) for c in seq.nose.to_tuple()],
            'heading': ([round(c, 4) for c in seq.heading.to_tuple()]
                        if seq.heading is not None else None),
        }
        self._log_event(SimulationEventType.TORPEDO_IGNITION, torp_flight.source_ship_id,
                        torp.target_id, data)

    def _update_torpedoes(self, dt: float) -> None:
        """Update all torpedoes and check for hits."""
        torpedoes_to_remove: list[TorpedoInFlight] = []
        if self.torpedo_datalink and self.torpedoes:
            self._torpedo_datalink()
        start = {tf.torpedo_id: tf.torpedo.position for tf in self.torpedoes}

        for torp_flight in self.torpedoes:
            torp = torp_flight.torpedo
            torp.begin_thruster_tick()  # recording telemetry only
            target = self.get_ship(torp.target_id)

            # A round whose target has died is orphaned, not cancelled. It
            # used to be deleted outright on the tick the target was
            # destroyed, which silently voided ordnance already seconds from
            # impact - in one recorded duel a torpedo 241 km out vanished
            # with no event of any kind, and a mirrored pair of rounds that
            # should both have landed produced a single winner.
            #
            # An orphan keeps its mass and velocity but has nothing left to
            # steer toward, so it behaves exactly like a seeker-killed round:
            # coast ballistically, strike whatever its trajectory actually
            # intersects, and get culled by the same timeout/range rules.
            orphaned = target is None or target.is_destroyed

            # RETARGETING: a round with a live seeker and delta-v above its
            # terminal reserve hunts for a replacement target it can still
            # reach before giving up and going ballistic. This is what makes
            # overkill concentration recoverable: the back half of a salvo
            # that killed its target early swings onto the next hull instead
            # of coasting into the void. Blinded seekers cannot reacquire
            # and dry tanks cannot steer - those orphan exactly as before.
            if (orphaned and not self.torpedo_datalink
                    and not torp_flight.is_disabled and not torp.fuel_exhausted):
                new_target = self._retarget_torpedo(torp_flight)
                if new_target is not None:
                    target = new_target
                    orphaned = False

            # A leaking round is pushed, starved of thrust and perhaps spun
            # out of control before it gets to steer.
            body = torp_flight.body
            if (body is not None and body.leaks and not torp_flight.is_disabled
                    and not torp.in_launch_sequence):
                self._book_torpedo_faults(torp_flight, self._torpedo_body(
                    torp_flight).leak_under_guidance(dt, torp, self._damage_rng))

            # Blinded torpedoes fly without guidance: whatever motor, thrusters
            # and leaks still do moves them (TorpedoBody.fly).
            # They must still be subject to the timeout/range cull below -
            # the old bare `continue` skipped it, so PD-disabled torpedoes
            # accumulated in self.torpedoes forever.
            if torp_flight.is_disabled or orphaned:
                # Update position without guidance
                disabled_prev_pos = Vector3D(
                    torp.position.x, torp.position.y, torp.position.z)
                if torp_flight.is_disabled:
                    self._book_torpedo_faults(
                        torp_flight, self._torpedo_body(torp_flight).fly(dt, torp))
                else:
                    torp.position = torp.position + torp.velocity * dt
                torp.time_since_launch += dt
                flown = (torp.position - disabled_prev_pos) / dt

                # No guidance error after a seeker kill. Sweep the entire
                # coast against each moving hull, retaining the FIRST entry.
                # A closest pass to the centre can skip a long bow, hit
                # empty space above the flank or prefer a more distant ship.
                struck_ship = None
                first_entry = float('inf')
                # A round still in its launch sequence sits beside its own
                # rack: it never strikes the hull that launched it.
                own_id = (torp_flight.source_ship_id if torp.in_launch_sequence
                          else None)
                for candidate in self.ships.values():
                    if candidate.is_destroyed or candidate.ship_id == own_id:
                        continue
                    cand_pos_t0 = candidate.position - self._sweep_velocity(candidate) * dt
                    entry = self._moving_cylinder_fraction(
                        disabled_prev_pos, torp.position, candidate, cand_pos_t0, candidate.position)
                    if entry is not None and entry < first_entry:
                        struck_ship = candidate
                        first_entry = entry

                # Track closest approach to the original target for metrics.
                # An orphaned round may have no target object at all (the ship
                # can be gone, not merely flagged destroyed), so range-keeping
                # falls back to the nearest live hull - which is also the
                # right quantity for deciding when it has left the battle.
                if target is not None:
                    tgt_vel = self._sweep_velocity(target)
                    tgt_pos_t0 = target.position - tgt_vel * dt
                    tgt_tca_s, tgt_cpa = self._calculate_time_to_closest_approach(
                        disabled_prev_pos, flown, tgt_pos_t0, tgt_vel
                    )
                    if (0 <= tgt_tca_s <= dt
                            and tgt_cpa < torp_flight.min_distance_to_target):
                        torp_flight.min_distance_to_target = tgt_cpa
                    current_dist = torp.position.distance_to(target.position)
                    if current_dist < torp_flight.min_distance_to_target:
                        torp_flight.min_distance_to_target = current_dist
                else:
                    current_dist = min(
                        (torp.position.distance_to(s.position)
                         for s in self.ships.values() if not s.is_destroyed),
                        default=float('inf'),
                    )

                # Blinded before its torch lit: once off its ship it is a
                # stray round like any other.
                if own_id is not None:
                    own = self.get_ship(own_id)
                    if own is None or own.is_destroyed or torpedo_launch.hull_gap_m(
                            torpedo_launch.ShipSnap(own), torp.position) >= torpedo_launch.LAUNCH_CLEAR_M:
                        torp.launch_seq.phase = torpedo_launch.PHASE_BOOST

                if struck_ship is not None:
                    self._torpedo_contact(torp_flight, struck_ship, disabled_prev_pos, dt, first_entry)
                    torpedoes_to_remove.append(torp_flight)
                    continue

                flight_time = self.current_time - torp_flight.launch_time
                # (balance, pass 5) a SPENT round - see _torpedo_is_spent -
                # is culled here as a miss instead of drifting for an hour.
                if (flight_time > 3600 or current_dist > 10_000_000
                        or self._torpedo_is_spent(torp_flight)):
                    self._log_torpedo_left_battle(torp_flight, current_dist)
                    torpedoes_to_remove.append(torp_flight)
                continue

            # Launch sequence (src/torpedo_launch.py): eject and separate with
            # the torch cold until the release rules hold on the start-of-tick
            # snapshot; the torch lights at the start of that tick and the
            # round flies its guidance from here on this very tick.
            seq = torp.launch_seq
            if seq is not None and seq.active:
                snaps = self._launch_snap or torpedo_launch.snapshot(self)
                reason = torpedo_launch.check_release(seq, torp, snaps, self.current_time)
                if reason not in (None, "hard_timeout") and any(
                        other.source_ship_id == torp_flight.source_ship_id
                        and other.torpedo.launch_seq is not None
                        and other.torpedo.launch_seq.ignition_t is not None
                        and self.current_time - other.torpedo.launch_seq.ignition_t
                        < torpedo_body.TUBE_STAGGER_S - 1e-9 for other in self.torpedoes):
                    reason = None       # the round before it has just lit up
                if reason is None:
                    heading = self._launch_heading(torp, target, dt)
                    torp_flight.rcs_dv_used_kps += torpedo_launch.advance(
                        seq, torp, heading, snaps, dt, self.current_time,
                        los=self._launch_los(torp, target, dt))
                    torp_flight.prev_distance_to_target = torp.position.distance_to(
                        target.position)
                    continue
                self._release_torpedo(torp_flight, seq, reason, snaps)
            if (seq is not None and seq.steering
                    and torp.guidance_mode != GuidanceMode.COLLISION):
                seq.steering = False    # (the nose-following window is COLLISION's)

            # Store previous position for sweep detection
            prev_pos = Vector3D(torp.position.x, torp.position.y, torp.position.z)
            sweep_vel = self._sweep_velocity(target)

            # Update torpedo with appropriate guidance mode
            if torp.guidance_mode == GuidanceMode.COLLISION:
                # COLLISION guidance: align relative velocity with LOS
                guidance = TorpedoGuidance()
                command = guidance.update_collision_guidance(
                    torp, target.position, sweep_vel, dt
                )
                # Right after ignition the fixed main engine pushes along the
                # nose, which turns at its limits onto the command
                # (torpedo_launch.steer); RCS-only trims stay lateral.
                if seq is not None and seq.steering:
                    burns = (command.throttle > 0 and not command.use_rcs
                             and command.direction.magnitude > 0.01)
                    nose = torpedo_launch.steer(
                        seq, torp, command.direction.normalized() if burns else None,
                        command.throttle if burns else 0.0,
                        self._launch_los(torp, target, dt), dt, self.current_time)
                    if burns:
                        command.direction = nose

                # Update time and arming
                torp.time_since_launch += dt
                if not torp.armed and torp.distance_from_launch() >= SAFE_ARMING_DISTANCE_M:
                    torp.armed = True

                # Apply thrust command if not coasting - track delta-v usage
                if command.throttle > 0 and command.direction.magnitude > 0.01:
                    dv_before = torp.remaining_delta_v_kps
                    if command.use_rcs:
                        # Use lateral RCS ONLY for small, precise corrections
                        torp.apply_lateral_thrust(command.direction, dt, command.throttle)
                        dv_used = dv_before - torp.remaining_delta_v_kps
                        torp_flight.rcs_dv_used_kps += dv_used
                    else:
                        # Use main engine
                        torp.apply_thrust(command.direction, dt, command.throttle)
                        torp.last_terminal_burn = command.terminal_burn and torp.last_main_throttle > 0
                        dv_used = dv_before - torp.remaining_delta_v_kps
                        torp_flight.main_engine_dv_used_kps += dv_used

                # Apply simultaneous RCS correction if present (combined guidance)
                if command.rcs_direction is not None and command.rcs_throttle > 0:
                    dv_before = torp.remaining_delta_v_kps
                    torp.apply_lateral_thrust(command.rcs_direction, dt, command.rcs_throttle)
                    dv_used = dv_before - torp.remaining_delta_v_kps
                    torp_flight.rcs_dv_used_kps += dv_used

                # Update position (Euler integration)
                torp.position = torp.position + torp.velocity * dt

            elif torp.guidance_mode == GuidanceMode.SMART:
                # SMART guidance: pursuit cone + fuel reserve management
                # Get target's max acceleration for evasion budget calculation
                target_accel_g = target.kinematic_state.max_acceleration_g()

                # Create guidance system and get command
                guidance = TorpedoGuidance()
                command = guidance.update_smart_guidance(
                    torp, target.position, sweep_vel, target_accel_g, dt
                )

                # Update time and arming
                torp.time_since_launch += dt
                if not torp.armed and torp.distance_from_launch() >= SAFE_ARMING_DISTANCE_M:
                    torp.armed = True

                # Apply thrust command if not coasting
                if command.throttle > 0 and command.direction.magnitude > 0.01:
                    torp.apply_thrust(command.direction, dt, command.throttle)

                # Update position (Euler integration)
                torp.position = torp.position + torp.velocity * dt
            else:
                # Standard guidance modes (PURSUIT, INTERCEPT, PROPORTIONAL_NAV, etc.)
                torp.update(dt, target.position, sweep_vel)

            # Check fuel exhaustion (log only on the transition, not every tick)
            if (torp.fuel_exhausted and torp.guidance_mode == GuidanceMode.COAST
                    and not torp_flight.fuel_exhausted_logged):
                torp_flight.fuel_exhausted_logged = True
                self._log_event(SimulationEventType.TORPEDO_FUEL_EXHAUSTED,
                               torp_flight.source_ship_id, target.ship_id, {
                    'torpedo_id': torp_flight.torpedo_id,
                    'distance_to_target_km':
                        torp.position.distance_to(target.position) / 1000.0,
                    'speed_kps': torp.velocity.magnitude / 1000.0
                })

            # ================================================================
            # First hull entry sets the instant of contact. The analytic
            # closest pass still drives the terminal guidance-error model.
            # Both use the same relative motion, including a fast pass
            # whose two endpoints lie completely outside the cylinder.
            current_dist = torp.position.distance_to(target.position)

            # The ship-update loop has already moved the target to its
            # end-of-step position; roll back to get its start-of-step
            # position for the swept CPA calculation.
            target_pos_t0 = target.position - sweep_vel * dt
            tca_s, cpa_dist = self._calculate_time_to_closest_approach(
                prev_pos, torp.velocity, target_pos_t0, sweep_vel
            )
            # Once opening, only an actual hull crossing can cause contact.
            # A past closest pass must never pull a round back into a ship.
            cpa_in_step = 0 <= tca_s <= dt
            if cpa_in_step and cpa_dist < torp_flight.min_distance_to_target:
                torp_flight.min_distance_to_target = cpa_dist

            # Update minimum distance tracking with the endpoint sample too
            if current_dist < torp_flight.min_distance_to_target:
                torp_flight.min_distance_to_target = current_dist

            # A long ship can be struck a tick before the closest pass.
            entry = self._moving_cylinder_fraction(
                prev_pos, torp.position, target, target_pos_t0, target.position)
            in_envelope = cpa_in_step and torp_flight.min_distance_to_target < 5_000
            if (entry is not None or in_envelope) and torp.armed:
                # Calculate hit probability at closest approach
                closest_dist_m = torp_flight.min_distance_to_target

                # Get geometry for probability calculation
                # (must use ShipGeometry's real signature - beam_m/height_m
                # kwargs raised TypeError and killed the sim mid-battle)
                geometry = target.geometry
                if geometry is None:
                    geometry = ShipGeometry(
                        length_m=100.0,
                        radius_m=12.5,
                        nose_cone_length_m=20.0,
                        engine_section_length_m=20.0,
                    )

                # Cross-section from the approach direction in the target
                # frame (bearing the torpedo comes FROM). The end-of-step
                # position used before is already past the CPA on this step,
                # which made the aspect depend on the step phase.
                approach_dir = sweep_vel - torp.velocity
                if approach_dir.magnitude > 1e-6:
                    angle_to_forward = math.degrees(target.forward.angle_to(approach_dir))
                else:
                    angle_to_forward = 90.0

                if angle_to_forward < NOSE_HIT_ANGLE_THRESHOLD:
                    cross_section = geometry.nose_cross_section_m2
                elif angle_to_forward > TAIL_HIT_ANGLE_THRESHOLD:
                    cross_section = geometry.tail_cross_section_m2
                else:
                    cross_section = geometry.lateral_cross_section_m2

                # Effective target radius from cross-section
                target_radius_m = math.sqrt(cross_section / math.pi)

                # Guidance-error model.
                #
                # The previous angular-size formula returned 41-64% for a closest
                # approach of 25-49 km against a cruiser - i.e. a torpedo that
                # missed by tens of kilometres still scored a hit, and a 0.05
                # probability floor meant nothing ever cleanly missed. Model the
                # terminal guidance error directly instead: a torpedo that gets
                # inside the target's physical radius hits, and beyond that the
                # probability falls off as a Gaussian in miss distance.
                #
                # NOTE: closest_dist_m now comes from the analytic within-step
                # CPA above, so it is accurate even for very high closing
                # speeds (no tick-boundary sampling error).
                #
                # One sigma for live and dry rounds. A dry tank used to get
                # 500 m "for worse guidance", but the lost steering is already
                # in the exact CPA; a wider Gaussian on top only made the dry
                # round MORE forgiving (84% vs 13% hit at a 400 m CPA).
                guidance_sigma_m = 150.0

                miss_distance_m = (0.0 if entry is not None
                                   else max(0.0, closest_dist_m - target_radius_m))
                if miss_distance_m <= 0.0:
                    hit_probability = 0.98
                else:
                    hit_probability = math.exp(
                        -(miss_distance_m ** 2) / (2.0 * guidance_sigma_m ** 2)
                    )
                hit_probability = min(0.98, hit_probability)

                # Roll for hit from a PER-TORPEDO stream, not the shared
                # simulation RNG.
                #
                # Drawing from self.rng made the outcome depend on where this
                # round happened to sit in self.torpedoes: two torpedoes
                # reaching closest approach on the same tick with identical
                # geometry - and therefore identical hit_probability - drew
                # consecutive values from one sequence and could resolve
                # differently. Because the runner asks alpha to decide before
                # beta, alpha's rounds are always earlier in the list and
                # always drew first, so a perfectly mirrored duel was decided
                # by iteration order rather than by either captain.
                #
                # Seeding per torpedo keeps battles reproducible while making
                # each round's roll independent of evaluation order, so
                # mirrored engagements resolve the same way on both sides.
                roll = self._torpedo_rng(torp_flight).random()
                hit = roll < hit_probability

                if hit:
                    # A near miss converted by guidance has no geometric
                    # intersection. Anchor it to the pass, then let the same
                    # damage ray project it onto the hull.
                    fraction = entry if entry is not None else max(0.0, tca_s / dt)
                    self._torpedo_contact(torp_flight, target, prev_pos, dt, fraction)
                    torpedoes_to_remove.append(torp_flight)
                else:
                    # Miss - log with probability info
                    self._log_event(SimulationEventType.PROJECTILE_MISS,
                                   torp_flight.source_ship_id, target.ship_id, {
                        'projectile_id': torp_flight.torpedo_id,
                        'closest_approach_km': closest_dist_m / 1000,
                        'hit_probability': hit_probability,
                        'roll': roll,
                        'type': 'torpedo'
                    })
                    torpedoes_to_remove.append(torp_flight)

            # Update previous distance for next tick
            torp_flight.prev_distance_to_target = current_dist

            # Check if torpedo is too far or timed out
            flight_time = self.current_time - torp_flight.launch_time
            # (balance, pass 5) ... or spent: tanks dry and opening on every hull.
            if ((flight_time > 3600 or current_dist > 10_000_000  # 1 hour or 10,000 km
                 or (torp.fuel_exhausted and self._torpedo_is_spent(torp_flight)))
                    and torp_flight not in torpedoes_to_remove):
                self._log_torpedo_left_battle(torp_flight, current_dist)
                torpedoes_to_remove.append(torp_flight)

        # Remove finished torpedoes and accumulate delta-v stats
        for torp in torpedoes_to_remove:
            if torp in self.torpedoes:
                # Track delta-v usage before removing
                self.metrics.torpedo_main_engine_dv_kps += torp.main_engine_dv_used_kps
                self.metrics.torpedo_rcs_dv_kps += torp.rcs_dv_used_kps
                self.torpedoes.remove(torp)

        self._torpedo_collisions(start, dt)

    # A round that can no longer steer (seeker killed, target gone with no
    # replacement, or tanks dry) is SPENT once it is opening on every live
    # hull and farther than this from all of them: beyond the 250 km PD
    # envelope, receding at km/s, it will never touch anything again. Spent
    # rounds used to stay in self.torpedoes for an hour of flight, and "a
    # round of its own still in flight" (battle_damage.side_can_deal_damage)
    # kept a fleet with empty tubes "able to deal damage": in one inspected
    # battle 10 of 32 rounds were still listed at 600 s with every magazine
    # empty, and only 10 of 534 tournament battles were ever ruled
    # combat-ineffective. Culled with the existing left_battle miss event.
    SPENT_TORPEDO_CULL_RANGE_M = 300_000.0

    # -------------------------------------------------------------------------
    # Rounds against each other
    # -------------------------------------------------------------------------

    def _torpedo_lost(self, torp_flight: 'TorpedoInFlight', cause: str, data: dict) -> None:
        """A round wrecked by another round: gone, and its fuel with it."""
        torp = torp_flight.torpedo
        self.torpedoes.remove(torp_flight)
        self.metrics.total_torpedo_collided += 1
        self._log_event(SimulationEventType.TORPEDO_INTERCEPTED,
                        torp_flight.source_ship_id, torp.target_id, {
            'torpedo_id': torp_flight.torpedo_id,
            'cause': cause,
            'fuel_kg': round(torp.propellant_kg),
            'position': [round(c, 1) for c in torp.position.to_tuple()],
            'total_heat_absorbed_j': torp_flight.heat_absorbed_j,
            **data,
        })
        if torp.propellant_kg > torpedo_body.MIN_BLAST_FUEL_KG:
            self._torpedo_fragments(torp_flight)

    def _torpedo_fragments(self, burst: 'TorpedoInFlight') -> None:
        """Fragments of a round whose fuel went up, against the rounds beside it.
        A neighbour that blows up in turn passes it on."""
        at = burst.torpedo.position
        for other in list(self.torpedoes):
            distance = max(1.0, other.torpedo.position.distance_to(at))
            if distance > 6.0 * torpedo_body.FRAGMENT_M or other not in self.torpedoes:
                continue
            chance = 1.0 - math.exp(-(torpedo_body.FRAGMENT_M / distance) ** 2)
            if self._damage_rng.random() < chance:
                body = self._torpedo_body(other)
                self._book_torpedo_faults(
                    other, body.struck(other.torpedo, self._damage_rng), fragments=True)

    def _torpedo_collisions(self, start: dict, dt: float) -> None:
        """Rounds that touched during this tick (straight relative motion from
        `start` to now). Rounds still beside their rack are left out."""
        flying = [tf for tf in self.torpedoes
                  if not tf.torpedo.in_launch_sequence and tf.torpedo_id in start]
        touch = torpedo_body.LENGTH_M + 2.0 * torpedo_body.RADIUS_M
        for i, a in enumerate(flying):
            pa, qa = start[a.torpedo_id], a.torpedo.position
            for b in flying[i + 1:]:
                pb, qb = start[b.torpedo_id], b.torpedo.position
                rx, ry, rz = pb.x - pa.x, pb.y - pa.y, pb.z - pa.z
                mx, my, mz = qb.x - qa.x - rx, qb.y - qa.y - ry, qb.z - qa.z - rz
                moved = mx * mx + my * my + mz * mz
                f = -(rx * mx + ry * my + rz * mz) / moved if moved > 1e-12 else 0.0
                f = min(1.0, max(0.0, f))
                gx, gy, gz = rx + mx * f, ry + my * f, rz + mz * f
                gap = math.sqrt(gx * gx + gy * gy + gz * gz)
                if gap > touch or a not in self.torpedoes or b not in self.torpedoes:
                    continue
                speed = math.sqrt(moved) / dt
                toward = (Vector3D(gx / gap, gy / gap, gz / gap) if gap > 1e-6
                          else Vector3D(0.0, 0.0, 1.0))
                reach = self._torpedo_body(a).reach(toward) + self._torpedo_body(b).reach(toward)
                if gap > reach:
                    continue
                if moved > 1e-12:
                    # Back along the path to where they first touched.
                    f = max(0.0, f - math.sqrt((reach * reach - gap * gap) / moved))
                    first = Vector3D(rx + mx * f, ry + my * f, rz + mz * f)
                    if first.magnitude > 1e-6:
                        toward = first.normalized()
                self._torpedo_contact_pair(a, b, toward, speed)

    def _torpedo_contact_pair(self, a: 'TorpedoInFlight', b: 'TorpedoInFlight',
                              toward: Vector3D, speed: float) -> None:
        if speed >= torpedo_body.WRECK_SPEED_M_S:
            for one, other in ((a, b), (b, a)):
                if one in self.torpedoes:    # (the first one's fuel may have taken it)
                    self._torpedo_lost(one, 'collision', {
                        'other_id': other.torpedo_id, 'speed_ms': round(speed, 1)})
            return
        # They shoulder each other aside.
        ta, tb = a.torpedo, b.torpedo
        closing = (ta.velocity - tb.velocity).dot(toward)
        push = max(1.0, 1.5 * closing)
        mass = ta.current_mass_kg + tb.current_mass_kg
        ta.velocity = ta.velocity - toward * (push * tb.current_mass_kg / mass)
        tb.velocity = tb.velocity + toward * (push * ta.current_mass_kg / mass)
        if b.torpedo_id not in a.bumped:
            a.bumped.add(b.torpedo_id)
            self._log_event(SimulationEventType.TORPEDO_BUMP, a.source_ship_id, ta.target_id, {
                'torpedo_id': a.torpedo_id, 'other_id': b.torpedo_id,
                'speed_ms': round(speed, 1)})

    SPENT_TORPEDO_PUSH_S = 10.0     # (it spins, so it never pushes one way for long)

    def _torpedo_is_spent(self, torp_flight: 'TorpedoInFlight') -> bool:
        """True for an unguided round that is opening on every live hull
        beyond SPENT_TORPEDO_CULL_RANGE_M (see the constant)."""
        torp = torp_flight.torpedo
        orphan = self.get_ship(torp.target_id)
        if not (torp_flight.is_disabled or torp.fuel_exhausted
                or orphan is None or orphan.is_destroyed):
            return False
        # What a stuck motor or a leak can still undo of its opening speed.
        body, push = torp_flight.body, 0.0
        if body is not None and body.loose:
            push = body.push_m_s2(torp) * self.SPENT_TORPEDO_PUSH_S
        # With no enemy hull left alive there is nothing to rule a round out
        # against (and the battle is over): an orphan keeps coasting as before.
        source = self.get_ship(torp_flight.source_ship_id)
        if source is not None and not any(
                not s.is_destroyed and s.faction != source.faction
                for s in self.ships.values()):
            return False
        for ship in self.ships.values():
            if ship.is_destroyed:
                continue
            rel_pos = ship.position - torp.position
            if rel_pos.magnitude <= self.SPENT_TORPEDO_CULL_RANGE_M:
                return False
            # Closing: the hull's bearing and the relative velocity agree
            if rel_pos.normalized().dot(torp.velocity - ship.velocity) > -push:
                return False
        return True

    def _log_torpedo_left_battle(self, torp_flight: 'TorpedoInFlight',
                                 current_dist_m: float) -> None:
        """
        A round culled at the battle edge (10,000 km from its target, or an
        hour of flight) is a miss. The cull used to drop it with no event, so
        seeker-killed rounds coasting away vanished from the recording and
        the torpedo ledger could not balance.
        """
        closest_m = min(torp_flight.min_distance_to_target, current_dist_m)
        self._log_event(SimulationEventType.PROJECTILE_MISS,
                        torp_flight.source_ship_id, torp_flight.torpedo.target_id, {
            'projectile_id': torp_flight.torpedo_id,
            'closest_approach_km': closest_m / 1000.0,
            'hit_probability': 0.0,
            'type': 'torpedo',
            'reason': 'left_battle',
        })

    def _resolve_radiator_hit(
        self,
        target: ShipCombatState,
        weapon: Optional[Weapon],
        hit_location: HitLocation,
        energy_gj: Optional[float] = None,
    ) -> None:
        """Roll the one radiator-hit model for a hull hit and log any damage."""
        if not target.thermal_system:
            return
        try:
            rad_result = self.combat_resolver.radiator_resolver.resolve_radiator_hit(
                weapon, target.thermal_system, hit_location, energy_gj=energy_gj
            )
        except Exception:
            rad_result = None  # thermal system without radiator API
        if rad_result is not None and rad_result.hit:
            # dissipation_lost_kw is the LIVE rejection lost (0 for a retracted
            # panel); capacity_lost_kw is the rated rejection the panel can
            # never give again, whatever its state when it was hit.
            try:
                panel = target.thermal_system.radiators.radiators.get(
                    RadiatorPosition(rad_result.radiator_position))
            except Exception:
                panel = None
            health_pct = panel.health_percent if panel is not None else 0.0
            # DropletRadiator.damage: 20% health per GJ.
            capacity_lost_kw = (
                panel.max_dissipation_kw * rad_result.damage_taken_gj * 20.0 / 100.0
                if panel is not None else 0.0
            )
            self._log_event(SimulationEventType.RADIATOR_DAMAGED, target.ship_id, data={
                'radiator_position': rad_result.radiator_position,
                'damage_gj': rad_result.damage_taken_gj,
                'destroyed': rad_result.radiator_destroyed,
                'dissipation_lost_kw': rad_result.dissipation_lost_kw,
                'capacity_lost_kw': round(capacity_lost_kw, 1),
                'health_pct': round(health_pct, 1),
                'array_health_pct': round(
                    target.thermal_system.radiators.health_percent, 1),
            })
            self._echo(f"  !!! [{target.ship_id}] RADIATOR HIT: {rad_result.radiator_position} "
                  f"({'DESTROYED' if rad_result.radiator_destroyed else 'damaged'})")

    def _torpedo_contact(
        self, flight: TorpedoInFlight, target: ShipCombatState,
        start: Vector3D, dt: float, fraction: float,
    ) -> None:
        """Advance the penetrator and struck hull to the same sub-tick instant."""
        torp = flight.torpedo
        torp.position = start + (torp.position - start) * fraction
        center = target.position - self._sweep_velocity(target) * (dt * (1.0 - fraction))
        self._resolve_torpedo_hit(
            flight, target, rel_offset_world=torp.position - center,
            impact_time_s=self.current_time + fraction * dt,
        )

    @impact_evidence
    def _resolve_torpedo_hit(
        self,
        torp_flight: TorpedoInFlight,
        target: ShipCombatState,
        rel_offset_world: Optional[Vector3D] = None,
        impact_time_s: Optional[float] = None,
    ) -> None:
        """
        Resolve a torpedo hit on a ship.

        Torpedo damage has two phases:
        1. KINETIC - dry mass at impact velocity, applied directionally like a slug
        2. EXPLOSIVE - warhead detonation, spreads in a cone

        The kinetic impact punches through armor first, then the warhead detonates.
        """
        torp = torp_flight.torpedo
        source_ship = self.get_ship(torp_flight.source_ship_id)

        # Calculate impact velocity (relative to target)
        rel_velocity = torp.velocity - self._sweep_velocity(target)
        impact_speed_ms = rel_velocity.magnitude
        impact_vector = rel_velocity.normalized() if impact_speed_ms > 0 else torp.velocity.normalized()

        # KINETIC PENETRATOR: Damage from penetrator mass at impact velocity
        # KE = 0.5 * m * v²  (in Joules, convert to GJ)
        # Using penetrator mass (dense material like tungsten/DU), not full dry mass
        penetrator_mass_kg = torp.specs.penetrator_mass_kg
        kinetic_energy_j = 0.5 * penetrator_mass_kg * (impact_speed_ms ** 2)
        kinetic_damage_gj = kinetic_energy_j / 1e9

        # Explosive yield (0 for pure kinetic penetrators)
        explosive_damage_gj = torp.specs.warhead_yield_gj

        # Total damage
        total_damage_gj = kinetic_damage_gj + explosive_damage_gj

        self.metrics.total_torpedo_hits += 1
        self.metrics.total_damage_dealt += total_damage_gj
        if torp_flight.blast_blinded:
            # Blinded by a reactor blast, not by PD: kept out of PD's tally.
            self.metrics.total_torpedo_hits_after_blast_blind += 1
        elif torp_flight.is_disabled:
            # A blinded torpedo that still connected. Recorded so that PD's
            # seeker kills can never be read as interceptions: a blind only
            # counts for something if the target then moves out of the way.
            self.metrics.total_torpedo_hits_after_seeker_kill += 1

        if source_ship:
            # A torpedo hit is a hit. Only the projectile path incremented
            # hits_scored, so a torpedo boat reported 0 hits from 0 shots no
            # matter how many rounds it landed - which also locked the only
            # torpedo-armed hull out of the tactical scorer's accuracy bonus
            # (`if ship.shots_fired > 0`).
            source_ship.hits_scored += 1
            source_ship.damage_dealt_gj += total_damage_gj

        target.damage_taken_gj += total_damage_gj

        # Determine exact 3D body-frame entry geometry and derive hit_location
        # from the actual struck hull face so armor panel & 3D ray always agree.
        fallback_location = HitLocation.LATERAL
        if target.geometry:
            fallback_location = target.geometry.calculate_hit_location(
                impact_vector, target.forward
            )
        hit_geom = impact_physics.resolve_impact_geometry(
            target, rel_velocity, fallback_location, rel_offset_world=rel_offset_world
        )
        hit_location = hit_geom.hit_location
        hit_vis_fields = hit_geom.visualizer_fields()
        if impact_time_s is not None and rel_offset_world is not None:
            center = torp.position - rel_offset_world
            torp.position = center + impact_physics.body_to_world(target, hit_geom.local_pos)
            hit_vis_fields.update(impact_time_s=impact_time_s, impact_position=list(torp.position.to_tuple()))
        panel_key = (
            target.armor.resolve_panel_key(
                hit_location, flank=hit_geom.lateral_face, axial_frac=hit_geom.axial_frac
            )
            if target.armor
            else hit_location.value
        )

        self._log_event(SimulationEventType.TORPEDO_IMPACT,
                       torp_flight.source_ship_id, target.ship_id, {
            'torpedo_id': torp_flight.torpedo_id,
            'kinetic_damage_gj': kinetic_damage_gj,
            'explosive_damage_gj': explosive_damage_gj,
            'total_damage_gj': total_damage_gj,
            'impact_speed_kps': impact_speed_ms / 1000,
            'penetrator_mass_kg': penetrator_mass_kg,
            'hit_location': hit_location.value,
            'armor_panel': panel_key,
            **hit_vis_fields,
        })

        # Torpedo impacts roll for radiator damage like any other hit (same
        # model: combat.radiator_hit_chance). They used to be exempt.
        self._resolve_radiator_hit(target, None, hit_location, energy_gj=total_damage_gj)
        battle_damage.resolve_surface_hit(
            self, target, hit_location, total_damage_gj, torp_flight.source_ship_id)

        # Apply armor damage using physics-based ablation
        penetrated = False
        remaining_energy_gj = 0.0
        critical_through_chip = False
        chipping_after = 0.0

        if target.armor:
            armor_section = target.armor.get_panel(
                hit_location, flank=hit_geom.lateral_face, axial_frac=hit_geom.axial_frac
            )
            if armor_section:
                initial_thickness = armor_section.thickness_cm
                initial_chipping = armor_section.chipping_fraction

                # Check for critical hit through chipped armor
                critical_through_chip = armor_section.roll_critical_through_chipping(self.rng)

                # PHASE 1: Kinetic penetrator using physics-based damage
                # Impact area spreads as crater forms: ~36cm diameter = 0.1 m²
                kinetic_impact_area = 0.1
                kinetic_ablation, kinetic_to_hull, kinetic_chip = armor_section.apply_energy_damage(
                    energy_gj=kinetic_damage_gj,
                    flat_chipping=0.3,  # Penetrators are focused
                    impact_area_m2=kinetic_impact_area
                )
                target.armor.sync_lateral_aggregate()

                self._log_event(SimulationEventType.DAMAGE_TAKEN, target.ship_id, data={
                    'damage_type': 'kinetic',
                    'damage_gj': kinetic_damage_gj,
                    'absorbed_gj': kinetic_to_hull,
                    'location': hit_location.value,
                    'armor_panel': panel_key,
                    'armor_ablation_cm': kinetic_ablation,
                    'armor_remaining_cm': armor_section.thickness_cm,
                    'chipping_fraction': armor_section.chipping_fraction,
                    'chipping_added': kinetic_chip,
                    'source': 'torpedo',
                    'source_ship_id': torp_flight.source_ship_id,
                    'torpedo_id': torp_flight.torpedo_id,
                    'penetrated': armor_section.is_penetrated()
                })

                # PHASE 2: Explosive warhead (if any)
                explosive_ablation = 0.0
                explosive_to_hull = 0.0
                if explosive_damage_gj > 0.01:
                    # Explosive has larger impact area (spreads damage)
                    explosive_impact_area = 0.5
                    explosive_ablation, explosive_to_hull, explosive_chip = armor_section.apply_energy_damage(
                        energy_gj=explosive_damage_gj,
                        flat_chipping=0.5,  # Explosives chip more
                        impact_area_m2=explosive_impact_area
                    )
                    target.armor.sync_lateral_aggregate()

                    self._log_event(SimulationEventType.DAMAGE_TAKEN, target.ship_id, data={
                        'damage_type': 'explosive',
                        'damage_gj': explosive_damage_gj,
                        'absorbed_gj': explosive_to_hull,
                        'location': hit_location.value,
                        'armor_panel': panel_key,
                        'armor_ablation_cm': explosive_ablation,
                        'armor_remaining_cm': armor_section.thickness_cm,
                        'chipping_fraction': armor_section.chipping_fraction,
                        'chipping_added': explosive_chip,
                        'source': 'torpedo',
                        'source_ship_id': torp_flight.source_ship_id,
                        'torpedo_id': torp_flight.torpedo_id,
                        'penetrated': armor_section.is_penetrated()
                    })

                # Check if armor was penetrated (either through ablation or chipping)
                penetrated = armor_section.is_penetrated() or critical_through_chip
                chipping_after = armor_section.chipping_fraction

                if penetrated:
                    # Calculate remaining energy that penetrates
                    # Armor.apply_energy_damage() returns the energy that PASSES THROUGH to
                    # the hull, not the energy the armor absorbed. Subtracting it
                    # inverted the armor model - thicker armor yielded MORE internal
                    # damage. It is the penetrating energy directly.
                    remaining_energy_gj = kinetic_to_hull + explosive_to_hull

        # Physical impact momentum transfer (direct kinetic strike + crater ejecta)
        impact_info = impact_physics.apply_impact_momentum(
            target, rel_velocity, hit_location, penetrator_mass_kg, penetrated,
            geometry=hit_geom,
        )

        # Propagate 3D torpedo penetration cone + breach spalling through the
        # space-filling internal compartments, open escaping-gas vent, and log
        # ARMOR_PENETRATED with synced physical hit & vent metadata.
        damage_events = []
        if penetrated:
            residual_energy_gj = remaining_energy_gj
            if target.module_layout and remaining_energy_gj > 0.05:
                _, ship_right, _ = impact_physics.body_basis(target)
                damage_events, residual_energy_gj = target.module_layout.apply_3d_penetration_and_spall(
                    entry_point=hit_location,
                    remaining_energy_gj=remaining_energy_gj,
                    primary_cone_deg=45.0,  # Wide cone for torpedo penetrator / blast
                    entry_pos_body=hit_geom.local_pos.to_tuple(),
                    travel_dir_body=hit_geom.local_dir.to_tuple(),
                    direction_vector=impact_vector.to_tuple(),
                    ship_right=ship_right.to_tuple(),
                    entry_layer_index=hit_geom.entry_layer_index(target.module_layout.total_layers),
                    spall_factor=0.15,
                    spall_cone_deg=55.0,
                    secondary_shrapnel_factor=0.15,
                )

            hit_modules = [m for m, _, _ in damage_events]
            through_pen = bool(hit_geom.exit_local_pos is not None and residual_energy_gj > 0.5)

            vent_meta = impact_physics.open_breach_vent(
                target,
                hit_location,
                impact_info['local_pos'],
                impact_info['local_out_dir'],
                max(remaining_energy_gj, total_damage_gj * 0.5),
                destroyed_modules=hit_modules,
            )

            self._log_event(SimulationEventType.ARMOR_PENETRATED, target.ship_id, data={
                'location': hit_location.value,
                'armor_panel': panel_key,
                'remaining_energy_gj': remaining_energy_gj,
                'critical_through_chip': critical_through_chip,
                'chipping_fraction': chipping_after,
                'ordnance_id': torp_flight.torpedo_id,
                'impact_dv_ms': round(impact_info['dv_ms'], 4),
                'impact_domega_deg_s': round(impact_info['domega_deg_s'], 4),
                'through_penetration': through_pen,
                **hit_vis_fields,
                **(vent_meta or {}),
            })

            for module, energy_applied, was_destroyed in damage_events:
                self._log_event(SimulationEventType.MODULE_DAMAGED, target.ship_id, data={
                    'module_name': module.name,
                    'damage_gj': energy_applied,
                    'destroyed': was_destroyed,
                    'health_pct': round(module.health_percent, 1),
                })
                if was_destroyed:
                    self._log_event(SimulationEventType.MODULE_DESTROYED, target.ship_id, data={
                        'module_name': module.name
                    })
                    self._echo(f"  !!! [{target.ship_id}] MODULE DESTROYED: {module.name}")
                    # Disable corresponding weapon if weapon module destroyed
                    self._disable_weapon_for_module(target, module.name)
                    battle_damage.resolve_magazine_cookoff(
                        self, target, module, torp_flight.source_ship_id)

        # A torpedo landing on an already-dying hulk vents more of the
        # failing reactor containment: bring the detonation forward in
        # proportion to the delivered energy. A reactor kill from this hit
        # is handled by _check_ship_destroyed below - immediate detonation.
        if target.is_dying:
            target.dying_time_remaining = max(
                0.0,
                target.dying_time_remaining
                - total_damage_gj * DYING_HIT_TIME_BURN_S_PER_GJ,
            )

        self._check_ship_destroyed(target, torp_flight.source_ship_id)


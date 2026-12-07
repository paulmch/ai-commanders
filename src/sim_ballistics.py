"""Ballistic projectile stepping, geometric hit detection, and impact resolution."""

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
    from . import impact_physics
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
    import impact_physics
    import weapon_arcs
    import torpedo_link
    import torpedo_launch

try:
    from .sim_types import *  # noqa: F401,F403
except ImportError:
    from sim_types import *  # noqa: F401,F403


class _SimBallisticsMixin:
    # -------------------------------------------------------------------------
    # Projectile Update
    # -------------------------------------------------------------------------

    def _update_projectiles(self, dt: float) -> None:
        """
        Update all projectiles using adaptive timestep with geometric hit detection.

        When a projectile is far from target (TCA > 4s), uses normal timestep.
        When close to target, switches to micro-timesteps (1ms) for precise
        geometric intersection detection against ship cylinder.
        """
        projectiles_to_remove: list[ProjectileInFlight] = []

        # Adaptive timestep constants
        TCA_THRESHOLD_S = 4.0  # Switch to micro-steps when TCA < 4 seconds
        MICRO_DT = 0.001  # 1ms micro-timestep for precise detection
        MAX_MICRO_STEPS = 5000  # Safety limit (5 seconds at 1ms)

        # Hit tolerance: extra radius added to ship for hit detection.
        # Module-level constant (see its definition) - it used to be redeclared
        # here, which hid it from the terminal-dispersion model that has to
        # share its scale.

        for proj_flight in self.projectiles:
            if proj_flight in projectiles_to_remove:
                continue

            proj = proj_flight.projectile
            target_ship = self.get_ship(proj_flight.target_ship_id) if proj_flight.target_ship_id else None

            if not target_ship or target_ship.is_destroyed:
                # No valid target - just update position normally.
                # The `continue` used to skip the too-far cleanup at the bottom
                # of the loop, so orphaned projectiles were tracked forever and
                # scanned by every ship's PD every tick. Cull them here.
                proj.update(dt)
                min_dist = min(
                    (proj.distance_to(s.position)
                     for s in self.ships.values() if not s.is_destroyed),
                    default=float('inf')
                )
                if min_dist > 5_000_000:  # 5000 km from every live ship
                    self._log_event(SimulationEventType.PROJECTILE_MISS,
                                   proj_flight.source_ship_id, proj_flight.target_ship_id, {
                        'projectile_id': proj_flight.projectile_id,
                        'reason': 'orphaned_too_far'
                    })
                    projectiles_to_remove.append(proj_flight)
                continue

            # IMPORTANT: Ship physics has already been updated for this timestep,
            # so target_ship.position is at T1 (end of step). Roll back to get T0.
            # This is critical for accurate hit detection with relative motion.
            target_pos_at_step_start = target_ship.position - target_ship.velocity * dt

            # Calculate time to closest approach using positions at step start
            tca, closest_dist = self._calculate_time_to_closest_approach(
                proj.position, proj.velocity,
                target_pos_at_step_start, target_ship.velocity
            )

            # Update minimum distance tracking (use step-start position for consistency)
            current_dist = proj.distance_to(target_pos_at_step_start)
            if current_dist < proj_flight.min_distance_to_target:
                proj_flight.min_distance_to_target = current_dist

            # Decide on timestep strategy.
            # Negative TCA = already past closest approach (receding), so the
            # coarse path handles it: the swept line-cylinder check still
            # catches a genuine within-step pass, and the miss check below
            # (which tests tca < 0) retires the projectile. Before TCA was
            # signed, past-CPA projectiles fell into the expensive micro-step
            # branch and the tca < 0 miss test was dead code.
            if tca > TCA_THRESHOLD_S or tca < 0:
                # Far from target (or receding) - use normal timestep
                prev_position = Vector3D(proj.position.x, proj.position.y, proj.position.z)
                proj.update(dt)

                # Sweep both objects over the same interval in the target frame.
                hit, impact_point, target_at_impact = self._check_moving_cylinder_intersection(
                    prev_position, proj.position, target_ship,
                    target_pos_at_step_start, target_ship.position, HIT_TOLERANCE_M
                )
                if hit:
                    proj.position = impact_point
                    self._resolve_projectile_hit_geometric(
                        proj_flight, target_ship, impact_point,
                        target_at_impact
                    )
                    projectiles_to_remove.append(proj_flight)
                    continue

                # Update distance tracking using end-of-step positions
                new_dist = proj.distance_to(target_ship.position)

                # MISS DETECTION for coarse timestep path:
                # Check if TCA is negative (already past closest approach) or
                # if distance is increasing after we've reached minimum approach
                if tca < 0 or (new_dist > proj_flight.prev_distance_to_target and
                               proj_flight.prev_distance_to_target <= proj_flight.min_distance_to_target * 1.1):
                    # Past closest approach - it's a miss
                    closest_km = proj_flight.min_distance_to_target / 1000.0
                    flight_time = self.current_time - proj_flight.launch_time
                    self._log_event(SimulationEventType.PROJECTILE_MISS,
                                   proj_flight.source_ship_id, proj_flight.target_ship_id, {
                        'projectile_id': proj_flight.projectile_id,
                        'closest_approach_km': closest_km,
                        'flight_time_s': flight_time,
                        'detection': 'coarse_tca',
                        'tca': tca
                    })
                    self._echo(f"  --- [{proj_flight.source_ship_id}] MISS {proj_flight.target_ship_id} "
                          f"(closest: {closest_km:.2f}km, flight: {flight_time:.1f}s, tca: {tca:.1f}s)")
                    projectiles_to_remove.append(proj_flight)
                    continue

                proj_flight.prev_distance_to_target = new_dist

            else:
                # Close to target - use micro-timesteps for precision
                time_remaining = dt
                time_elapsed = 0.0  # Time elapsed since start of this timestep
                micro_steps = 0
                hit_detected = False

                # Leading micro-steps in which nothing can happen (no hit, no
                # proximity hit, no miss) run in scalar arithmetic; the loop
                # below takes over at the first step that needs a decision.
                time_remaining, time_elapsed, micro_steps, current_dist = (
                    self._coast_micro_steps(
                        proj_flight, target_ship, target_pos_at_step_start,
                        time_remaining, current_dist, MICRO_DT, MAX_MICRO_STEPS))

                while time_remaining > 0 and micro_steps < MAX_MICRO_STEPS:
                    micro_dt = min(MICRO_DT, time_remaining)

                    # Store previous position for intersection check
                    prev_position = Vector3D(proj.position.x, proj.position.y, proj.position.z)

                    # Calculate target position at START of this micro-step
                    # This is where the target was when projectile was at prev_position
                    target_pos_at_micro_start = target_pos_at_step_start + target_ship.velocity * time_elapsed

                    # Update projectile position
                    proj.update(micro_dt)
                    time_elapsed += micro_dt

                    # Calculate target position at END of this micro-step
                    target_pos_at_micro_end = target_pos_at_step_start + target_ship.velocity * time_elapsed

                    hit, impact_point, target_at_impact = self._check_moving_cylinder_intersection(
                        prev_position, proj.position, target_ship,
                        target_pos_at_micro_start, target_pos_at_micro_end, HIT_TOLERANCE_M
                    )

                    if hit:
                        proj.position = impact_point
                        self._resolve_projectile_hit_geometric(
                            proj_flight, target_ship, impact_point,
                            target_at_impact
                        )
                        projectiles_to_remove.append(proj_flight)
                        hit_detected = True
                        break

                    # Calculate new distance at end of micro-step
                    new_dist = proj.distance_to(target_pos_at_micro_end)

                    # Also calculate the closest approach distance DURING this micro-step
                    # to catch cases where objects pass closest between sample points
                    micro_tca, micro_closest = self._calculate_time_to_closest_approach(
                        prev_position, proj.velocity,
                        target_pos_at_micro_start, target_ship.velocity
                    )

                    # Safety check: if closest approach distance is within hit tolerance,
                    # count as hit even if cylinder intersection didn't detect it
                    # (handles edge cases from moving target geometry).
                    # IMPORTANT: only accept this when the closest approach
                    # actually occurs INSIDE this micro-step (micro_tca <=
                    # micro_dt). The unclamped check resolved hits up to 4 s
                    # before physical impact - as soon as the predicted future
                    # pass came within tolerance - which nullified terminal
                    # evasion and cut short the PD engagement window.
                    ship_radius = target_ship.geometry.radius_m if target_ship.geometry else 50.0
                    if 0 <= micro_tca <= micro_dt and micro_closest <= ship_radius + HIT_TOLERANCE_M:
                        # Hit by proximity! Resolve damage. The projectile is at
                        # the end of this micro-step, so the target must be too.
                        self._resolve_projectile_hit_geometric(
                            proj_flight, target_ship, None,  # No specific impact point
                            target_pos_at_micro_end
                        )
                        projectiles_to_remove.append(proj_flight)
                        hit_detected = True
                        break

                    # Update min distance tracking with the better of endpoint or mid-step closest
                    closest_this_step = min(new_dist, micro_closest)
                    if closest_this_step < proj_flight.min_distance_to_target:
                        proj_flight.min_distance_to_target = closest_this_step

                    # Check if we've passed closest approach (distance increasing)
                    if new_dist > current_dist and current_dist < proj_flight.min_distance_to_target + 100:
                        # Past closest approach - it's a miss
                        closest_km = proj_flight.min_distance_to_target / 1000.0
                        flight_time = self.current_time - proj_flight.launch_time
                        self._log_event(SimulationEventType.PROJECTILE_MISS,
                                       proj_flight.source_ship_id, proj_flight.target_ship_id, {
                            'projectile_id': proj_flight.projectile_id,
                            'closest_approach_km': closest_km,
                            'flight_time_s': flight_time,
                            'detection': 'geometric',
                            'micro_steps': micro_steps
                        })
                        self._echo(f"  --- [{proj_flight.source_ship_id}] MISS {proj_flight.target_ship_id} "
                              f"(closest: {closest_km:.2f}km, flight: {flight_time:.1f}s)")
                        projectiles_to_remove.append(proj_flight)
                        hit_detected = True  # Well, miss detected
                        break

                    current_dist = new_dist
                    time_remaining -= micro_dt
                    micro_steps += 1

                if not hit_detected:
                    proj_flight.prev_distance_to_target = current_dist

            # Cleanup: remove if projectile is way too far from any target
            max_distance = 5_000_000  # 5000 km
            if proj_flight not in projectiles_to_remove:
                min_dist = min(
                    (proj.distance_to(s.position)
                     for s in self.ships.values()
                     if s.ship_id != proj_flight.source_ship_id),
                    default=max_distance + 1
                )
                if min_dist > max_distance:
                    self._log_event(SimulationEventType.PROJECTILE_MISS,
                                   proj_flight.source_ship_id, proj_flight.target_ship_id, {
                        'projectile_id': proj_flight.projectile_id,
                        'reason': 'too_far'
                    })
                    projectiles_to_remove.append(proj_flight)

        # Remove finished projectiles
        for proj in projectiles_to_remove:
            if proj in self.projectiles:
                self.projectiles.remove(proj)

    def _coast_micro_steps(
        self,
        proj_flight: ProjectileInFlight,
        target_ship: ShipCombatState,
        target_start: Vector3D,
        time_remaining: float,
        current_dist: float,
        micro_dt_max: float,
        max_micro_steps: int,
    ) -> tuple[float, float, int, float]:
        """
        Fast path of the terminal micro-step loop in ``_update_projectiles``.

        A round spends its last ~4 s of flight in 1 ms micro-steps, and in
        nearly all of them it is simply still on its way: no hull hit, no
        proximity hit, no miss. This runs exactly those leading uneventful
        micro-steps in scalar arithmetic (no Vector3D temporaries, no calls)
        and stops BEFORE the first step in which anything could be decided,
        leaving that step and the rest to the loop in ``_update_projectiles``.

        It performs the loop's floating-point operations one for one, in the
        same order (position accumulated as ``p + v * micro_dt``, target as
        ``start + v_target * time_elapsed``, the closest-approach formula of
        ``_calculate_time_to_closest_approach``, ``**2`` in the magnitudes),
        so position, ``min_distance_to_target``, the step counter and the
        carried distance are bit-identical to running the full loop - pinned
        by ``tests/test_perf_equivalence.py`` and ``scripts/perf_check.py``.
        If you change the micro-step loop, change this to match (or make it
        return its inputs unchanged: the loop is then the whole truth again).

        A step is left to the full loop when any of these holds:
        - the swept segment is not clearly outside the hull's bounding sphere
          (same conservative test as ``_check_moving_cylinder_intersection``);
        - closest approach falls inside the step and within the proximity
          radius (the loop's proximity-hit test, evaluated exactly);
        - the loop's miss test is true (evaluated exactly).

        Nothing is cached: every input is read from the live objects on each
        call, and the target does not change while one round is being
        stepped.

        Returns ``(time_remaining, time_elapsed, micro_steps, current_dist)``
        after the steps taken; ``proj.position`` and
        ``proj_flight.min_distance_to_target`` are updated in place.
        """
        proj = proj_flight.projectile
        geom = target_ship.geometry
        pos = proj.position
        vel = proj.velocity
        tvel = target_ship.velocity
        if (geom is None or type(proj) is not KineticProjectile
                or type(pos) is not Vector3D or type(vel) is not Vector3D
                or type(tvel) is not Vector3D or type(target_start) is not Vector3D):
            return time_remaining, 0.0, 0, current_dist

        px, py, pz = pos.x, pos.y, pos.z
        vx, vy, vz = vel.x, vel.y, vel.z
        tvx, tvy, tvz = tvel.x, tvel.y, tvel.z
        sx, sy, sz = target_start.x, target_start.y, target_start.z

        # _calculate_time_to_closest_approach: rel_vel and its square are the
        # same every micro-step (both velocities are constant in the loop).
        rvx = vx - tvx
        rvy = vy - tvy
        rvz = vz - tvz
        vel_mag_sq = rvx * rvx + rvy * rvy + rvz * rvz
        if not vel_mag_sq >= 1e-10:
            # No relative motion (or NaN): the loop's own special case.
            return time_remaining, 0.0, 0, current_dist

        proximity_m = geom.radius_m + HIT_TOLERANCE_M
        sphere_sq = (geom.length_m / 2.0) ** 2 + (geom.radius_m + HIT_TOLERANCE_M) ** 2
        min_dist = proj_flight.min_distance_to_target
        sqrt = math.sqrt
        time_elapsed = 0.0
        micro_steps = 0

        # Steps during which the round cannot reach the hull's bounding
        # sphere at all: in the target frame it closes by at most
        # step_m = |rel_vel| * micro_dt per step, so from clear_m out it
        # stays more than a sphere radius (plus ten steps and 10 m) outside
        # the sphere for clear_steps steps, and the per-step hull test below
        # is skipped for them. (Only the hull test: closest approach, the
        # proximity hit and the miss test are still evaluated every step.)
        clear_steps = 0
        step_m = sqrt(vel_mag_sq) * micro_dt_max
        clear_m = (sqrt((px - sx) ** 2 + (py - sy) ** 2 + (pz - sz) ** 2)
                   - 2.0 * sqrt(sphere_sq) - 10.0 * step_m - 10.0)
        if step_m > 0.0 and 0.0 < clear_m < 1e15:
            clear_steps = int(clear_m / step_m)

        while time_remaining > 0 and micro_steps < max_micro_steps:
            # micro_dt = min(MICRO_DT, time_remaining)
            micro_dt = time_remaining if time_remaining < micro_dt_max else micro_dt_max

            # Target at the start of the micro-step, round and target at its end
            ax = sx + tvx * time_elapsed
            ay = sy + tvy * time_elapsed
            az = sz + tvz * time_elapsed
            nx = px + vx * micro_dt
            ny = py + vy * micro_dt
            nz = pz + vz * micro_dt
            elapsed_end = time_elapsed + micro_dt
            bx = sx + tvx * elapsed_end
            by = sy + tvy * elapsed_end
            bz = sz + tvz * elapsed_end

            # Hull hit possible? (segment in the target frame vs bounding sphere)
            rx = px - ax
            ry = py - ay
            rz = pz - az
            if micro_steps >= clear_steps:
                lx = (nx - (bx - ax)) - px
                ly = (ny - (by - ay)) - py
                lz = (nz - (bz - az)) - pz
                if not (rx * rx + ry * ry + rz * rz
                        > 4.0 * (sphere_sq + (lx * lx + ly * ly + lz * lz))):
                    break

            # new_dist = proj.distance_to(target_pos_at_micro_end)
            new_dist = sqrt((nx - bx) ** 2 + (ny - by) ** 2 + (nz - bz) ** 2)

            # micro_tca, micro_closest = _calculate_time_to_closest_approach(
            #     prev_position, proj.velocity, target_pos_at_micro_start, target velocity)
            tca = -(rx * rvx + ry * rvy + rz * rvz) / vel_mag_sq
            if tca < 0:
                closest = sqrt(rx ** 2 + ry ** 2 + rz ** 2)
            else:
                cx = rx + rvx * tca
                cy = ry + rvy * tca
                cz = rz + rvz * tca
                closest = sqrt(cx ** 2 + cy ** 2 + cz ** 2)

            # Proximity hit: the loop resolves it
            if 0 <= tca <= micro_dt and closest <= proximity_m:
                break

            # closest_this_step = min(new_dist, micro_closest); min-distance tracking
            closest_this_step = closest if closest < new_dist else new_dist
            new_min = closest_this_step if closest_this_step < min_dist else min_dist

            # Miss: the loop logs it
            if new_dist > current_dist and current_dist < new_min + 100:
                break

            # Uneventful step: commit it
            px, py, pz = nx, ny, nz
            time_elapsed = elapsed_end
            min_dist = new_min
            current_dist = new_dist
            time_remaining -= micro_dt
            micro_steps += 1

        if micro_steps:
            proj.position = Vector3D(px, py, pz)
            proj_flight.min_distance_to_target = min_dist
        return time_remaining, time_elapsed, micro_steps, current_dist

    def _resolve_projectile_hit_geometric(
        self,
        proj_flight: ProjectileInFlight,
        target: ShipCombatState,
        impact_point: Optional[Vector3D],
        target_position: Optional[Vector3D] = None,
    ) -> None:
        """
        Resolve a projectile hit detected via geometric intersection.

        Delegates to the existing _resolve_projectile_hit method which handles
        all armor, modules, and combat mechanics correctly.

        Args:
            proj_flight: The projectile that hit
            target: The ship that was hit
            impact_point: The point of impact (if known, for logging)
            target_position: Target position at the projectile's own instant.
                Defaults to the ship's current (end-of-step) position, which is
                only correct when the projectile has also been advanced to the
                end of the step.
        """
        # DISPERSION ROLL: the swept-geometry test uses a generous tolerance
        # (HIT_TOLERANCE_M, ~33x the hull radius) that represents the weapon's
        # dispersion/tracking-error envelope, so passing it means "close enough
        # that fire control COULD convert this". Whether the shot actually
        # lands is decided here by rolling against the fire-control
        # CONVERSION probability captured at launch - P(lands | it arrives
        # where it was aimed). Not the forecast hit_probability: that one
        # already prices in the chance the target is no longer inside this
        # gate (firecontrol track_probability), and the gate itself has just
        # been decided physically, so rolling against it would charge the
        # target's motion twice. Without this roll the reported probability
        # was decorative and realized hit rate was ~100% at any in-range
        # distance.
        #
        # The roll used to consult ONLY that launch-time estimate, which meant
        # the round's real trajectory was computed and then thrown away: a
        # round that passed through the hull and a round that passed 450 m wide
        # were resolved identically. Anything that bends a round in flight -
        # PD ablation recoil, an evasive turn the fire-control solution never
        # anticipated - was therefore physically simulated but causally inert.
        #
        # Now the launch-time probability is scaled by how far the round was
        # pushed off its firing solution AFTER launch, under the
        # terminal-dispersion model documented at TERMINAL_DISPERSION_SIGMA_M.
        #
        # The charge is on the CHANGE in miss margin, not the absolute margin.
        # That distinction is what keeps this a bug fix rather than a
        # rebalance: the fire-control solution's own lead error is already
        # priced into the conversion probability via the flight-time and crossing-angle
        # penalties, so billing the shot again for the resulting geometric
        # miss would double-charge it (measured: charging the absolute margin
        # drove crossing-target hit rate from 22% to 0%). What is NOT priced in
        # is anything that moved the round or the target after the trigger -
        # PD ablation recoil, a jink the solution never saw - and that is
        # exactly what this term now rewards.
        conversion = (proj_flight.conversion_probability
                      if proj_flight.conversion_probability is not None
                      else proj_flight.hit_probability)
        if conversion is not None:
            margin_m = self._projectile_miss_margin_m(
                proj_flight.projectile.position,
                proj_flight.projectile.velocity,
                target,
                target_position,
            )
            deflection_m = max(0.0, margin_m - proj_flight.launch_miss_margin_m)
            geometry_factor = math.exp(
                -(deflection_m ** 2) / (2.0 * TERMINAL_DISPERSION_SIGMA_M ** 2)
            )
            effective_probability = conversion * geometry_factor
            # Salvos put different-speed rounds into the same integration step.
            # Their processing order can change as dt shrinks; key dispersion
            # to the round so that cannot swap which projectile hits (as with
            # the per-torpedo RNG). This does not change P(hit) or damage.
            roll = random.Random(
                f"{self._initial_seed}:{proj_flight.projectile_id}:dispersion"
            ).random()
            if roll >= effective_probability:
                closest_km = proj_flight.min_distance_to_target / 1000.0
                flight_time = self.current_time - proj_flight.launch_time
                self._log_event(SimulationEventType.PROJECTILE_MISS,
                               proj_flight.source_ship_id, proj_flight.target_ship_id, {
                    'projectile_id': proj_flight.projectile_id,
                    'closest_approach_km': closest_km,
                    'flight_time_s': flight_time,
                    'detection': 'dispersion_roll',
                    'hit_probability': proj_flight.hit_probability,
                    'conversion_probability': conversion,
                    'miss_margin_m': margin_m,
                    'launch_miss_margin_m': proj_flight.launch_miss_margin_m,
                    'deflection_m': deflection_m,
                    'geometry_factor': geometry_factor,
                    'effective_hit_probability': effective_probability,
                    'roll': roll
                })
                self._echo(f"  --- [{proj_flight.source_ship_id}] MISS {proj_flight.target_ship_id} "
                      f"(dispersion, P={conversion:.0%}"
                      f"x{geometry_factor:.2f} @ {deflection_m:.0f}m deflection, "
                      f"roll={roll:.2f})")
                return

        # Use the existing projectile hit resolution which handles all combat mechanics
        # Pass the impact point and target position at impact for exact hit geometry
        self._resolve_projectile_hit(proj_flight, target, impact_point, target_position)

    def _projectile_miss_margin_m(
        self,
        proj_position: Vector3D,
        proj_velocity: Vector3D,
        target: ShipCombatState,
        target_position: Optional[Vector3D] = None,
    ) -> float:
        """
        How far a round on this trajectory passes from the target's hull.

        `target_position` must be the target's position at the SAME instant as
        `proj_position`; it defaults to the ship's current position. Getting
        this wrong is not a rounding error: ships move up to |v| * dt between
        the start and end of a step (2 km for a 2 km/s crossing target at
        dt = 1 s), and the resulting offset is not parallel to the relative
        velocity, so it shows up directly as fictitious miss distance. Feeding
        the end-of-step position to a projectile resolved mid-step invented
        ~1 km of miss on crossing shots that were in fact dead on.

        Returns metres of clearance between the flight line and the hull
        surface, floored at 0. Zero means the round passes through the hull; a
        positive value is a geometric miss that only the dispersion envelope
        (HIT_TOLERANCE_M) let through the gate.

        Worked in the target's rest frame, so the "trajectory" is the relative
        one - which is what evasive thrust and PD ablation recoil actually
        change. The hull is the same capsule the gate uses: the ship's axis
        segment (length_m along `forward`, centred on the ship) inflated by
        radius_m.
        """
        tgt_pos = target_position if target_position is not None else target.position

        rel_vel = proj_velocity - target.velocity
        speed = rel_vel.magnitude
        if speed < 1e-9:
            # No relative motion: the "trajectory" is a point.
            return max(0.0, proj_position.distance_to(tgt_pos)
                       - (target.geometry.radius_m if target.geometry else HIT_DETECTION_RADIUS))

        direction = rel_vel * (1.0 / speed)

        if target.geometry is None:
            radius = HIT_DETECTION_RADIUS
            half_length = 0.0
            axis = direction  # degenerate: treated as a sphere
        else:
            radius = target.geometry.radius_m
            half_length = target.geometry.length_m / 2.0
            axis = target.forward.normalized()

        # Distance from the infinite flight line to the ship's axis SEGMENT.
        # Parametrise the axis by s in [-half_length, +half_length] and the
        # flight line by t in R; minimise |(p0 + t*d) - (c + s*a)|.
        rel_pos = proj_position - tgt_pos
        d_dot_a = direction.dot(axis)
        denom = 1.0 - d_dot_a * d_dot_a

        if half_length <= 0.0 or denom < 1e-12:
            # Parallel (or a sphere): clamp the axis parameter to the segment
            # using the flight line's own closest point.
            s = max(-half_length, min(half_length, rel_pos.dot(axis)))
        else:
            r_dot_d = rel_pos.dot(direction)
            r_dot_a = rel_pos.dot(axis)
            s = (r_dot_a - r_dot_d * d_dot_a) / denom
            s = max(-half_length, min(half_length, s))

        # Closest point on the flight line to that point of the axis.
        to_proj = rel_pos - axis * s   # projectile, measured from the axis point
        t = -to_proj.dot(direction)
        separation = (to_proj + direction * t).magnitude

        return max(0.0, separation - radius)

    def _calculate_time_to_closest_approach(
        self,
        proj_pos: Vector3D,
        proj_vel: Vector3D,
        target_pos: Vector3D,
        target_vel: Vector3D
    ) -> tuple[float, float]:
        """
        Calculate time to closest approach (TCA) for a projectile vs target.

        Uses relative kinematics: models target as stationary with relative velocity.
        TCA = -dot(r, v) / dot(v, v) where r = relative position, v = relative velocity

        Args:
            proj_pos: Projectile position
            proj_vel: Projectile velocity
            target_pos: Target position
            target_vel: Target velocity

        Returns:
            Tuple of (time_to_closest_approach_seconds, closest_approach_distance_m).
            TCA is SIGNED: a negative value means closest approach already
            happened, and the returned distance is the CURRENT distance (which
            is the closest the pair will ever be from now on). Callers use the
            sign to detect past-closest-approach projectiles (the old version
            clamped to 0.0, which made those checks dead code).
        """
        # Scalar form of the Vector3D expressions (rel_pos = proj_pos -
        # target_pos, rel_vel = proj_vel - target_vel, dot products,
        # magnitudes), operation for operation, so the results are
        # bit-identical: this runs once per projectile micro-step (millions of
        # calls per battle) and the temporaries dominated its cost.
        # Relative position and velocity
        rx = proj_pos.x - target_pos.x
        ry = proj_pos.y - target_pos.y
        rz = proj_pos.z - target_pos.z
        vx = proj_vel.x - target_vel.x
        vy = proj_vel.y - target_vel.y
        vz = proj_vel.z - target_vel.z

        vel_mag_sq = vx * vx + vy * vy + vz * vz

        if vel_mag_sq < 1e-10:
            # No relative motion - current distance is closest
            return 0.0, math.sqrt(rx**2 + ry**2 + rz**2)

        # TCA = -dot(r, v) / |v|^2
        tca = -(rx * vx + ry * vy + rz * vz) / vel_mag_sq

        if tca < 0:
            # Already past closest approach - receding from here on
            return tca, math.sqrt(rx**2 + ry**2 + rz**2)

        # Calculate closest approach distance
        cx = rx + vx * tca
        cy = ry + vy * tca
        cz = rz + vz * tca

        return tca, math.sqrt(cx**2 + cy**2 + cz**2)

    def _check_moving_cylinder_intersection(
        self, start: Vector3D, end: Vector3D, ship: ShipCombatState,
        target_start: Vector3D, target_end: Vector3D, tolerance: float,
    ) -> tuple[bool, Optional[Vector3D], Optional[Vector3D]]:
        """Sweep in the translating target frame, then restore world coordinates."""
        # Cheap rejection before any vector is built: the hull cylinder lies
        # inside the sphere of radius sqrt(half_length^2 + radius^2) around
        # the target, and a segment that starts further out than that sphere
        # plus its own length cannot reach it. The test is conservative by a
        # wide margin (factor 2 on squared distance, i.e. the segment stays
        # 40% of (sphere + length) clear), so rounding can never turn a
        # segment the full check would call a hit into a rejection; anything
        # near - or any NaN - falls through to the exact check below.
        geom = ship.geometry
        if geom is not None:
            sx = start.x - target_start.x
            sy = start.y - target_start.y
            sz = start.z - target_start.z
            lx = (end.x - (target_end.x - target_start.x)) - start.x
            ly = (end.y - (target_end.y - target_start.y)) - start.y
            lz = (end.z - (target_end.z - target_start.z)) - start.z
            reach_sq = ((geom.length_m / 2.0) ** 2 + (geom.radius_m + tolerance) ** 2
                        + (lx * lx + ly * ly + lz * lz))
            if sx * sx + sy * sy + sz * sz > 4.0 * reach_sq:
                return False, None, None
        displacement = target_end - target_start
        hit, _, fraction = self._check_line_cylinder_intersection_at_pos(
            start, end - displacement, ship, target_start, tolerance)
        if not hit:
            return False, None, None
        return (True, start + (end - start) * fraction,
                target_start + displacement * fraction)

    def _check_line_cylinder_intersection(
        self,
        line_start: Vector3D,
        line_end: Vector3D,
        ship: ShipCombatState,
        hit_tolerance_m: float = 0.0
    ) -> tuple[bool, Optional[Vector3D], Optional[float]]:
        """
        Check if a line segment intersects a ship's bounding cylinder.

        The ship is modeled as a cylinder aligned with ship.forward.
        Center of cylinder is at ship.position, extending half-length in each direction.

        Args:
            line_start: Start of line segment (previous position)
            line_end: End of line segment (current position)
            ship: The target ship
            hit_tolerance_m: Extra radius added to ship for hit detection (meters).
                           Simulates weapon spread, tracking error, etc.

        Returns:
            Tuple of (hit, impact_point, t_parameter)
            - hit: True if intersection occurred
            - impact_point: Point of intersection (if hit)
            - t_parameter: Parametric position along segment [0,1] where hit occurred
        """
        if ship.geometry is None:
            # Fallback to sphere check with default size
            radius = 50.0 + hit_tolerance_m  # 50m default + tolerance
            hit = self._check_line_sphere_intersection(
                line_start, line_end, ship.position, radius
            )
            if hit:
                return True, ship.position, 0.5
            return False, None, None

        geom = ship.geometry
        length = geom.length_m
        # Add hit tolerance to effective radius (simulates weapon spread, tracking error)
        radius = geom.radius_m + hit_tolerance_m

        # Ship coordinate system
        forward = ship.forward.normalized()
        # Create orthonormal basis (forward is X-axis in ship frame)
        if abs(forward.z) < 0.9:
            up = Vector3D(0, 0, 1)
        else:
            up = Vector3D(1, 0, 0)
        right = forward.cross(up).normalized()
        up = right.cross(forward).normalized()

        # Ship center is at ship.position
        # Cylinder extends from -length/2 to +length/2 along forward axis
        half_length = length / 2.0

        # Transform line segment to ship-local coordinates
        # In ship frame: forward = X, right = Y, up = Z
        def to_local(p: Vector3D) -> tuple[float, float, float]:
            rel = p - ship.position
            x = rel.dot(forward)  # Along ship axis
            y = rel.dot(right)
            z = rel.dot(up)
            return x, y, z

        start_local = to_local(line_start)
        end_local = to_local(line_end)

        # Line direction in local coords
        dx = end_local[0] - start_local[0]
        dy = end_local[1] - start_local[1]
        dz = end_local[2] - start_local[2]

        # Check for infinite cylinder intersection (ignoring end caps)
        # Ray: p = start + t * d
        # Cylinder surface: y^2 + z^2 = r^2
        # Substitute: (sy + t*dy)^2 + (sz + t*dz)^2 = r^2
        # Expand: (dy^2 + dz^2)*t^2 + 2*(sy*dy + sz*dz)*t + (sy^2 + sz^2 - r^2) = 0

        A = dy * dy + dz * dz
        B = 2.0 * (start_local[1] * dy + start_local[2] * dz)
        C = start_local[1] ** 2 + start_local[2] ** 2 - radius ** 2

        # Also check end caps (circles at x = -half_length and x = +half_length)
        intersection_t = None
        intersection_type = None  # 'cylinder' or 'cap'

        if A > 1e-10:
            # Quadratic in t
            discriminant = B * B - 4.0 * A * C

            if discriminant >= 0:
                sqrt_disc = math.sqrt(discriminant)
                t1 = (-B - sqrt_disc) / (2.0 * A)
                t2 = (-B + sqrt_disc) / (2.0 * A)

                # Check each solution
                for t in [t1, t2]:
                    if 0.0 <= t <= 1.0:
                        # Check if within cylinder length bounds
                        hit_x = start_local[0] + t * dx
                        if -half_length <= hit_x <= half_length:
                            if intersection_t is None or t < intersection_t:
                                intersection_t = t
                                intersection_type = 'cylinder'

        # Check end caps (front at x = half_length, back at x = -half_length)
        if abs(dx) > 1e-10:
            for cap_x in [half_length, -half_length]:
                t_cap = (cap_x - start_local[0]) / dx
                if 0.0 <= t_cap <= 1.0:
                    # Check if within radius
                    hit_y = start_local[1] + t_cap * dy
                    hit_z = start_local[2] + t_cap * dz
                    if hit_y ** 2 + hit_z ** 2 <= radius ** 2:
                        if intersection_t is None or t_cap < intersection_t:
                            intersection_t = t_cap
                            intersection_type = 'cap'

        if intersection_t is not None:
            # Calculate world-space impact point
            impact_point = Vector3D(
                line_start.x + intersection_t * (line_end.x - line_start.x),
                line_start.y + intersection_t * (line_end.y - line_start.y),
                line_start.z + intersection_t * (line_end.z - line_start.z)
            )
            return True, impact_point, intersection_t

        return False, None, None

    def _check_line_cylinder_intersection_at_pos(
        self,
        line_start: Vector3D,
        line_end: Vector3D,
        ship: ShipCombatState,
        ship_position: Vector3D,
        hit_tolerance_m: float = 0.0
    ) -> tuple[bool, Optional[Vector3D], Optional[float]]:
        """
        Check if a line segment intersects a ship's bounding cylinder at a specific position.

        Same as _check_line_cylinder_intersection but uses an explicit position
        instead of ship.position. This allows checking against interpolated
        positions when both projectile and target are moving.

        Args:
            line_start: Start of line segment (previous projectile position)
            line_end: End of line segment (current projectile position)
            ship: The target ship (for geometry and orientation)
            ship_position: Override position for the ship (interpolated)
            hit_tolerance_m: Extra radius added to ship for hit detection (meters).

        Returns:
            Tuple of (hit, impact_point, t_parameter)
        """
        if ship.geometry is None:
            # Fallback to sphere check with default size
            radius = 50.0 + hit_tolerance_m
            hit = self._check_line_sphere_intersection(
                line_start, line_end, ship_position, radius
            )
            if hit:
                return True, ship_position, 0.5
            return False, None, None

        geom = ship.geometry
        length = geom.length_m
        radius = geom.radius_m + hit_tolerance_m

        # Ship coordinate system (use ship orientation, but override position)
        forward = ship.forward.normalized()
        if abs(forward.z) < 0.9:
            up = Vector3D(0, 0, 1)
        else:
            up = Vector3D(1, 0, 0)
        right = forward.cross(up).normalized()
        up = right.cross(forward).normalized()

        half_length = length / 2.0

        # Transform to ship-local coordinates using override position
        def to_local(p: Vector3D) -> tuple[float, float, float]:
            rel = p - ship_position  # Use override position!
            x = rel.dot(forward)
            y = rel.dot(right)
            z = rel.dot(up)
            return x, y, z

        start_local = to_local(line_start)
        end_local = to_local(line_end)

        dx = end_local[0] - start_local[0]
        dy = end_local[1] - start_local[1]
        dz = end_local[2] - start_local[2]

        # Infinite cylinder intersection
        A = dy * dy + dz * dz
        B = 2.0 * (start_local[1] * dy + start_local[2] * dz)
        C = start_local[1] ** 2 + start_local[2] ** 2 - radius ** 2

        intersection_t = None

        if A > 1e-10:
            discriminant = B * B - 4.0 * A * C
            if discriminant >= 0:
                sqrt_disc = math.sqrt(discriminant)
                t1 = (-B - sqrt_disc) / (2.0 * A)
                t2 = (-B + sqrt_disc) / (2.0 * A)

                for t in [t1, t2]:
                    if 0.0 <= t <= 1.0:
                        hit_x = start_local[0] + t * dx
                        if -half_length <= hit_x <= half_length:
                            if intersection_t is None or t < intersection_t:
                                intersection_t = t

        # Check end caps
        if abs(dx) > 1e-10:
            for cap_x in [half_length, -half_length]:
                t_cap = (cap_x - start_local[0]) / dx
                if 0.0 <= t_cap <= 1.0:
                    hit_y = start_local[1] + t_cap * dy
                    hit_z = start_local[2] + t_cap * dz
                    if hit_y ** 2 + hit_z ** 2 <= radius ** 2:
                        if intersection_t is None or t_cap < intersection_t:
                            intersection_t = t_cap

        if intersection_t is not None:
            impact_point = Vector3D(
                line_start.x + intersection_t * (line_end.x - line_start.x),
                line_start.y + intersection_t * (line_end.y - line_start.y),
                line_start.z + intersection_t * (line_end.z - line_start.z)
            )
            return True, impact_point, intersection_t

        return False, None, None

    def _check_line_sphere_intersection(
        self,
        line_start: Vector3D,
        line_end: Vector3D,
        sphere_center: Vector3D,
        sphere_radius: float
    ) -> bool:
        """
        Check if a line segment intersects a sphere.

        Uses closest point on line segment to sphere center.
        This handles high-speed projectiles passing through targets.

        Args:
            line_start: Start of line segment (previous position)
            line_end: End of line segment (current position)
            sphere_center: Center of target sphere
            sphere_radius: Radius of collision sphere

        Returns:
            True if line segment passes within sphere_radius of center
        """
        # Vector from start to end
        line_vec = line_end - line_start
        line_len_sq = line_vec.dot(line_vec)

        if line_len_sq < 1e-10:
            # Degenerate line segment - just check point distance
            return line_start.distance_to(sphere_center) <= sphere_radius

        # Vector from start to sphere center
        start_to_center = sphere_center - line_start

        # Project sphere center onto line, clamped to segment
        t = max(0.0, min(1.0, start_to_center.dot(line_vec) / line_len_sq))

        # Closest point on segment to sphere center
        closest_point = line_start + line_vec * t

        # Check distance
        distance = closest_point.distance_to(sphere_center)
        return distance <= sphere_radius

    @impact_evidence
    def _resolve_projectile_hit(
        self,
        proj_flight: ProjectileInFlight,
        target: ShipCombatState,
        impact_point: Optional[Vector3D] = None,
        target_position: Optional[Vector3D] = None,
    ) -> None:
        """Resolve a projectile hit on a ship."""
        proj = proj_flight.projectile

        # Use impact point if provided, otherwise use target position
        target_pos_ref = target_position if target_position is not None else target.position
        final_position = impact_point if impact_point else target_pos_ref
        rel_offset_world = (impact_point - target_pos_ref) if impact_point is not None else None
        source_ship = self.get_ship(proj_flight.source_ship_id)

        # Calculate impact angle for hit location.
        # Use the TARGET-RELATIVE velocity: the physically meaningful approach
        # direction on the hull is (proj.velocity - target.velocity). The
        # world-frame projectile velocity is tilted by the target's own motion
        # (targets move at km/s here), which picked the wrong armor section and
        # the wrong obliquity for moving targets. Same frame the torpedo path
        # and the swept-collision test use.
        rel_impact_velocity = proj.velocity - target.velocity
        if rel_impact_velocity.magnitude > 1e-9:
            impact_vector = rel_impact_velocity.normalized()
        else:
            impact_vector = proj.velocity.normalized()
        hit_location = HitLocation.LATERAL

        if target.geometry:
            hit_location = target.geometry.calculate_hit_location(
                impact_vector, target.forward
            )

        # Calculate angle for debugging and effective armor
        import math
        angle_deg = math.degrees(impact_vector.angle_to(target.forward))

        # Calculate impact angle from surface normal for armor effectiveness
        # Surface normal varies by hit location:
        # - NOSE: normal points forward (same as ship forward)
        # - TAIL: normal points backward (opposite to ship forward)
        # - LATERAL: normal is radial (perpendicular to ship axis)
        if hit_location == HitLocation.NOSE:
            # For nose hit, normal is ship forward
            # Projectile coming from ahead has velocity opposite to normal
            # Impact angle = 180 - angle_to_forward (0° = perpendicular)
            impact_angle_from_normal = 180.0 - angle_deg
        elif hit_location == HitLocation.TAIL:
            # For tail hit, normal is -ship forward
            # Impact angle = angle_to_forward
            impact_angle_from_normal = angle_deg
        else:
            # For lateral hit, assume roughly perpendicular (simplified)
            # In reality, would depend on exact hit point on cylinder
            impact_angle_from_normal = abs(90.0 - angle_deg) if angle_deg <= 90 else abs(angle_deg - 90.0)

        # Clamp to 0-89 degrees
        impact_angle_from_normal = max(0.0, min(89.0, impact_angle_from_normal))

        # Calculate kinetic energy accounting for PD ablation
        # If PD has ablated some mass, the remaining slug has less energy
        original_mass = proj.mass_kg
        pd_ablation = getattr(proj, '_pd_ablation', 0.0)
        remaining_mass = max(0.1, original_mass - pd_ablation)  # Min 0.1 kg

        # Impact energy from the velocity RELATIVE to the target, not the
        # world-frame speed. Projectile.kinetic_energy_gj is frame-dependent
        # (it includes any common fleet velocity, which does no damage); the
        # torpedo path already computes damage from relative velocity, so this
        # makes the two weapon types physically consistent.
        impact_speed_ms = rel_impact_velocity.magnitude
        effective_ke_gj = 0.5 * remaining_mass * (impact_speed_ms ** 2) / 1e9

        # Update metrics
        self.metrics.total_hits += 1
        if source_ship:
            source_ship.hits_scored += 1
            source_ship.damage_dealt_gj += effective_ke_gj

        target.damage_taken_gj += effective_ke_gj

        # Calculate flight time for display
        flight_time = self.current_time - proj_flight.launch_time
        self._echo(f"  >>> [{proj_flight.source_ship_id}] HIT {target.ship_id} "
              f"({hit_location.value}): {effective_ke_gj:.1f} GJ, flight: {flight_time:.1f}s")

        # Physical impact geometry (exact 3D hull-surface strike point & ray)
        # resolved before armor so lateral strikes hit the exact side/axial panel.
        hit_geom = impact_physics.resolve_impact_geometry(
            target, rel_impact_velocity, hit_location, rel_offset_world=rel_offset_world
        )
        panel_key = (
            target.armor.resolve_panel_key(
                hit_location, flank=hit_geom.lateral_face, axial_frac=hit_geom.axial_frac
            )
            if target.armor
            else hit_location.value
        )

        # Apply armor damage using Terra Invicta physics-based ablation
        penetrated = False
        remaining_energy_gj = 0.0
        armor_ablation_cm = 0.0
        energy_to_hull_gj = 0.0
        energy_absorbed_by_armor_gj = 0.0
        critical_through_chip = False
        armor_section = None

        if target.armor:
            armor_section = target.armor.get_panel(
                hit_location, flank=hit_geom.lateral_face, axial_frac=hit_geom.axial_frac
            )
            if armor_section:
                # Check for critical hit through chipped armor
                critical_through_chip = armor_section.roll_critical_through_chipping(self.rng)

                # Calculate impact area based on projectile mass
                # High-velocity impacts create larger craters than the projectile size
                # Impact crater spreads energy over larger area, reducing ablation per hit
                # ~30cm diameter for light coilgun (10kg), ~50cm for spinal (88kg)
                impact_area_m2 = 0.1 + (remaining_mass / 100) * 0.1  # 0.1-0.2 m²
                impact_area_m2 = min(0.3, max(0.1, impact_area_m2))  # Clamp to 0.1-0.3 m²

                # Account for impact angle - oblique hits are less effective
                # At 45°, projectile must travel through 1.41x more armor
                # Energy transferred is reduced by cos(angle) factor
                import math
                angle_rad = math.radians(impact_angle_from_normal)
                cos_angle = max(0.1736, math.cos(angle_rad))  # Cap at 80° (5.76x armor)

                # Effective energy is reduced at oblique angles (projectile deflects/skips)
                angle_efficiency = cos_angle  # 0° = 100%, 45° = 71%, 60° = 50%
                angled_ke_gj = effective_ke_gj * angle_efficiency

                # Apply physics-based damage using Terra Invicta formula.
                # Use the firing weapon's flat_chipping stat from
                # fleet_ships.json when known (e.g. heavy_siege_coiler_mk3 is
                # 0.25); the 0.35 literal previously overrode the data for
                # every weapon.
                if proj_flight.weapon is not None:
                    flat_chipping = proj_flight.weapon.flat_chipping
                else:
                    flat_chipping = 0.35  # Standard coilgun chipping

                armor_ablation_cm, energy_to_hull_gj, chipping_added = armor_section.apply_energy_damage(
                    energy_gj=angled_ke_gj,
                    flat_chipping=flat_chipping,
                    impact_area_m2=impact_area_m2
                )
                target.armor.sync_lateral_aggregate()

                # Energy actually stopped by the armor (for reporting only).
                energy_absorbed_by_armor_gj = max(0.0, angled_ke_gj - energy_to_hull_gj)

                # Check if armor was penetrated
                penetrated = armor_section.is_penetrated() or critical_through_chip

                if penetrated:
                    # Armor.apply_energy_damage() returns the energy that PASSES THROUGH to
                    # the hull, not the energy the armor absorbed. Subtracting it
                    # inverted the armor model - thicker armor yielded MORE internal
                    # damage. It is the penetrating energy directly.
                    remaining_energy_gj = energy_to_hull_gj

        # Get armor remaining on the struck panel after hit (for recording)
        armor_remaining_cm = 0.0
        chipping_fraction_after = 0.0
        if armor_section is not None:
            armor_remaining_cm = armor_section.thickness_cm
            chipping_fraction_after = getattr(armor_section, 'chipping_fraction', 0.0)

        # Check for critical hit (10% base chance, higher if penetrated)
        critical_hit = penetrated and self.rng.random() < 0.5

        # Momentum transfer (linear delta-v + 3D angular stagger).
        impact_info = impact_physics.apply_impact_momentum(
            target, rel_impact_velocity, hit_location, remaining_mass, penetrated,
            geometry=hit_geom,
        )
        hit_vis_fields = hit_geom.visualizer_fields()

        # Log projectile impact with all armor/penetration data
        # Include impact position for visualizer extrapolation
        self._log_event(SimulationEventType.PROJECTILE_IMPACT,
                       proj_flight.source_ship_id, target.ship_id, {
            'projectile_id': proj_flight.projectile_id,
            'weapon_slot': getattr(proj, 'weapon_slot', 'unknown'),
            'source_ship_id': proj_flight.source_ship_id,
            'kinetic_energy_gj': effective_ke_gj,
            'original_energy_gj': proj.kinetic_energy_gj,
            'hit_location': hit_location.value,
            'armor_panel': panel_key,
            'impact_angle_deg': impact_angle_from_normal,
            'armor_ablation_cm': armor_ablation_cm,
            'armor_remaining_cm': armor_remaining_cm,
            'damage_to_hull_gj': remaining_energy_gj if penetrated else 0.0,
            'penetrated': penetrated,
            'critical_hit': critical_hit,
            'flight_time_s': flight_time,
            'impact_position': [final_position.x, final_position.y, final_position.z],
            'impact_dv_ms': round(impact_info['dv_ms'], 4),
            'impact_domega_deg_s': round(impact_info['domega_deg_s'], 4),
            **hit_vis_fields,
        })

        # Log damage taken. armor_remaining_cm/source travel with it so the
        # battle recorder can write a complete armour-ablation ledger from this
        # event alone - it used to have to guess them and wrote zeros.
        self._log_event(SimulationEventType.DAMAGE_TAKEN, target.ship_id, data={
            'damage_gj': effective_ke_gj,
            'location': hit_location.value,
            'armor_panel': panel_key,
            'absorbed_gj': energy_absorbed_by_armor_gj,
            'armor_ablation_cm': armor_ablation_cm,
            'armor_remaining_cm': armor_remaining_cm,
            'chipping_fraction': chipping_fraction_after,
            'source': 'projectile',
            'source_ship_id': proj_flight.source_ship_id,
            'penetrated': penetrated
        })

        # Radiator hit check. CombatResolver was constructed but never called,
        # so radiators were indestructible in actual battles - the only code
        # path that damages them lives in resolve_radiator_hit. Extended
        # radiators are fragile and have a meaningful chance of being struck.
        if proj_flight.weapon is not None:
            self._resolve_radiator_hit(target, proj_flight.weapon, hit_location)

        # External fittings (gun mounts, PD turrets) can be struck by any
        # hull hit, penetrating or not.
        battle_damage.resolve_surface_hit(
            self, target, hit_location, effective_ke_gj, proj_flight.source_ship_id)

        if penetrated:
            # Propagate primary hypervelocity cone + 45° breach-entry spalling
            # cone + module-destruction secondary shrapnel through the space-
            # filling 3D compartments (no artificial 2-module cap).
            damage_events = []
            residual_energy_gj = remaining_energy_gj
            if target.module_layout and remaining_energy_gj > 0.05:
                cone_angle = 15.0 if effective_ke_gj > 5.0 else 25.0
                _, ship_right, _ = impact_physics.body_basis(target)
                damage_events, residual_energy_gj = target.module_layout.apply_3d_penetration_and_spall(
                    entry_point=hit_location,
                    remaining_energy_gj=remaining_energy_gj,
                    primary_cone_deg=cone_angle,
                    entry_pos_body=hit_geom.local_pos.to_tuple(),
                    travel_dir_body=hit_geom.local_dir.to_tuple(),
                    direction_vector=impact_vector.to_tuple(),
                    ship_right=ship_right.to_tuple(),
                    entry_layer_index=hit_geom.entry_layer_index(target.module_layout.total_layers),
                    spall_factor=0.25,
                    spall_cone_deg=45.0,
                    secondary_shrapnel_factor=0.18,
                )

            hit_modules = [m for m, _, _ in damage_events]
            through_pen = bool(hit_geom.exit_local_pos is not None and residual_energy_gj > 0.25)

            vent_meta = impact_physics.open_breach_vent(
                target,
                hit_location,
                impact_info['local_pos'],
                impact_info['local_out_dir'],
                max(remaining_energy_gj, effective_ke_gj * 0.5),
                destroyed_modules=hit_modules,
            )

            # 'remaining_energy_gj' mirrors the torpedo path's key name so both
            # penetration events have one shape for downstream consumers;
            # 'remaining_damage_gj' is kept for anything already reading it.
            self._log_event(SimulationEventType.ARMOR_PENETRATED, target.ship_id, data={
                'location': hit_location.value,
                'armor_panel': panel_key,
                'remaining_damage_gj': remaining_energy_gj,
                'remaining_energy_gj': remaining_energy_gj,
                'chipping_fraction': chipping_fraction_after,
                'critical_through_chip': critical_through_chip,
                'ordnance_id': proj_flight.projectile_id,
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
                        self, target, module, proj_flight.source_ship_id)
        elif (
            target.module_layout
            and armor_section is not None
            and getattr(armor_section, 'original_thickness_cm', 0.0) > 0.0
            and 0.0 < armor_section.thickness_cm <= 0.25 * armor_section.original_thickness_cm
            and effective_ke_gj >= 1.5
        ):
            # Back-face shock spalling from heavy kinetic hits on severely
            # thinned armor (<=25% remaining): flakes off inner armor plating
            # into the immediate compartment behind the struck panel.
            backface_spall_gj = effective_ke_gj * 0.12
            _, ship_right, _ = impact_physics.body_basis(target)
            spall_mods = target.module_layout.get_modules_in_cone(
                entry_point=hit_location,
                angle_deg=35.0,
                direction_vector=impact_vector.to_tuple(),
                ship_right=ship_right.to_tuple(),
                entry_layer_index=hit_geom.entry_layer_index(target.module_layout.total_layers),
                entry_pos_body=hit_geom.local_pos.to_tuple(),
                travel_dir_body=hit_geom.local_dir.to_tuple(),
            )
            live_spall = [m for m in spall_mods if not m.is_destroyed][:2]
            if live_spall:
                share = backface_spall_gj / len(live_spall)
                for module in live_spall:
                    was_alive = not module.is_destroyed
                    rem = module.damage(share)
                    applied = share - rem
                    if applied > 1e-4:
                        was_destroyed = was_alive and module.is_destroyed
                        self._log_event(SimulationEventType.MODULE_DAMAGED, target.ship_id, data={
                            'module_name': module.name,
                            'damage_gj': applied,
                            'destroyed': was_destroyed,
                            'health_pct': round(module.health_percent, 1),
                        })
                        if was_destroyed:
                            self._log_event(SimulationEventType.MODULE_DESTROYED, target.ship_id, data={
                                'module_name': module.name
                            })
                            self._echo(f"  !!! [{target.ship_id}] MODULE DESTROYED (spall): {module.name}")
                            self._disable_weapon_for_module(target, module.name)
                            battle_damage.resolve_magazine_cookoff(
                                self, target, module, proj_flight.source_ship_id)

        # A hit on an already-dying hulk vents more of the failing reactor
        # containment: the detonation comes forward in proportion to the
        # energy delivered. If this hit destroyed the reactor outright,
        # _check_ship_destroyed below detonates the ship immediately.
        if target.is_dying:
            target.dying_time_remaining = max(
                0.0,
                target.dying_time_remaining
                - effective_ke_gj * DYING_HIT_TIME_BURN_S_PER_GJ,
            )

        # Check for ship destruction
        self._check_ship_destroyed(target, proj_flight.source_ship_id)


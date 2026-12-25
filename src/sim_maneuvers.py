"""Ship maneuvers, attitude/rotation control, evasion, swing-burn, and range keeping."""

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

try:
    from .sim_types import *  # noqa: F401,F403
except ImportError:
    from sim_types import *  # noqa: F401,F403


class _SimManeuverMixin:
    def _fly_maneuver(self, ship: ShipCombatState, maneuver: Maneuver,
                      throttle: float, dt: float) -> float:
        """
        Fly the standing maneuver itself for one tick: steer the ship (or
        let it coast) and return the throttle to apply. ``throttle`` is the
        order's throttle; branches that throttle on their own (turn first,
        range keeping, BRAKE taper, PADLOCK token) return what they fly.
        The evade overlay, when it has the helm, flies instead of this.
        """
        if maneuver.maneuver_type == ManeuverType.BURN and maneuver.direction:
            # Rotate to burn direction (engines on if throttle > 0)
            if throttle > 0:
                self._burn_note = (maneuver.direction.normalized(), throttle)
            self._rotate_ship_toward(ship, maneuver.direction, dt, engines_on=(throttle > 0))

        elif maneuver.maneuver_type == ManeuverType.ROTATE and maneuver.direction:
            # Rotate to a new heading without thrusting (RCS only).
            # Previously ROTATE had no branch at all: the ship never
            # rotated and simply thrusted forward at maneuver.throttle.
            self._rotate_ship_toward(ship, maneuver.direction, dt, engines_on=False)
            throttle = 0.0

        elif maneuver.maneuver_type == ManeuverType.EVASIVE:
            if maneuver.burn_mode == 'continuous':
                # Steer about the original nose direction with the drive on.
                # The normal attitude controller limits angular acceleration
                # and carries spin. No instantaneous change of velocity.
                ship.execution_mode = 'WEAVE'
                if maneuver._weave_axis is None:
                    maneuver._weave_axis = ship.forward.normalized()
                line = maneuver._weave_axis
                cone, cycle = self._evade_burn_swing(ship)
                aim = self._swing_dodge_aim(ship, line, cone, cycle, free_weave=True)
                self._rotate_ship_toward(ship, aim, dt, engines_on=throttle > 0)
                return throttle
            # Threat-aware evasion: analyze incoming threats and maneuver accordingly
            # Modes: WOBBLE (no threats), EVADE (lateral jink vs ballistic),
            # RUN (open range vs guided torpedo to buy PD time),
            # PRESENT (terminal: thickest armor onto torpedo bearing),
            # TANK (best armor vs ballistic), BRACE (no time)
            evade_dir, mode, throttle_mod = self._calculate_evasion(ship, dt)
            ship.execution_mode = mode
            throttle = throttle * throttle_mod

            if mode in ('EVADE', 'TANK', 'RUN', 'PRESENT') and evade_dir:
                # EVADE: turn toward jink direction and thrust.
                # RUN: turn away from the torpedo and burn to cut closure.
                # PRESENT: rotate chosen armor facing onto the threat
                #   (token throttle keeps thrust vectoring available;
                #   see PRESENT_THROTTLE_MOD).
                # TANK: turn best armor toward the ballistic threat.
                self._rotate_ship_toward(ship, evade_dir, dt, engines_on=(throttle > 0))
            elif mode == 'WOBBLE':
                # No actionable threat: jink around the CURRENT course.
                # This used to intercept the nearest enemy with a
                # wobble, so a defensive order ("hold the wall, do not
                # chase") chased - and every fleet merged.
                jink_dir, throttle = self._wobble_hold_course(ship, maneuver, throttle)
                if jink_dir is not None:
                    # Small random wobble (±5°) on the aim, as before
                    wobble = self.rng.gauss(0, math.radians(5))
                    jink_dir = jink_dir.rotate_around_axis(ship.up, wobble)
                    self._rotate_ship_toward(ship, jink_dir, dt, engines_on=(throttle > 0))
            # BRACE mode: no thrust, just take the hit

        elif maneuver.maneuver_type == ManeuverType.INTERCEPT and maneuver.target_id:
            target = self.get_ship(maneuver.target_id)
            if target and not target.is_destroyed and not target.is_dying:
                if maneuver.range_keeping and throttle > 0:
                    # Standoff / arrival speed given: close, flip,
                    # brake and hold instead of burning to the end.
                    throttle = self._fly_range_keeping(ship, target, maneuver, throttle, dt)
                else:
                    intercept_dir = self._calculate_intercept_direction(ship, target)
                    if throttle > 0:
                        self._burn_note = (intercept_dir.normalized(), throttle)
                    self._rotate_ship_toward(ship, intercept_dir, dt, engines_on=(throttle > 0))
            else:
                # Target gone: coast (as PADLOCK does) instead of
                # burning at the wreck until the next checkpoint.
                throttle = 0.0

        elif maneuver.maneuver_type == ManeuverType.HOLD_RANGE:
            target = self.get_ship(maneuver.target_id) if maneuver.target_id else None
            if (target and not target.is_destroyed and not target.is_dying
                    and throttle > 0):
                throttle = self._fly_range_keeping(ship, target, maneuver, throttle, dt)
            else:
                # No target (or no throttle): nothing to keep the
                # range to - coast.
                throttle = 0.0

        elif maneuver.maneuver_type == ManeuverType.BRAKE:
            # Thrust retrograde (opposite to velocity) to slow down
            velocity = ship.velocity
            speed = velocity.magnitude

            if speed > 1.0:  # Only brake if moving (>1 m/s)
                retrograde_dir = velocity.normalized() * -1  # Opposite to velocity
                self._rotate_ship_toward(ship, retrograde_dir, dt, engines_on=(throttle > 0))

                # Taper thrust as velocity approaches zero to avoid oscillation
                # Full thrust above 100 m/s, linear taper below
                if speed < 100.0:
                    throttle = throttle * (speed / 100.0)
                if throttle > 0:
                    self._burn_note = (retrograde_dir, throttle)
            else:
                # Velocity near zero - stop
                throttle = 0.0

        elif maneuver.maneuver_type == ManeuverType.MAINTAIN:
            # Coast - maintain current course, no thrust.
            # Must zero the throttle: Maneuver.throttle defaults to
            # 1.0, so without this a MAINTAIN order burned forward at
            # full power instead of coasting.
            throttle = 0.0

        elif maneuver.maneuver_type == ManeuverType.HEADING:
            # Fly in a specific 3D direction - or to a point / ship
            # (toward_point, toward_ship): range keeping flies there
            # and stops; throttle 0 just turns the nose onto the
            # CURRENT bearing.
            heading = maneuver.heading_direction
            if maneuver.live_heading:
                aim = self._heading_aim(maneuver)
                heading = self._live_heading(ship, maneuver, aim)
                if aim is None:
                    # The ship is gone (or the point unusable): coast.
                    throttle = 0.0
                elif throttle > 0:
                    throttle = self._keep_range(
                        ship, maneuver, *aim, throttle=throttle, dt=dt)
                    heading = None      # steered by _keep_range
            if heading:
                direction = Vector3D(
                    heading.get('x', 0),
                    heading.get('y', 0),
                    heading.get('z', 0)
                )
                if direction.magnitude > 0:
                    direction = direction.normalized()
                    # Check if significant rotation is needed
                    angle_to_heading = math.acos(max(-1.0, min(1.0,
                        ship.kinematic_state.forward.dot(direction))))
                    needs_rotation = self._attitude_needs_tv(ship, angle_to_heading, dt)
                    continuous = maneuver.burn_mode == 'continuous'
                    burn_held = (not continuous and maneuver.burn_start_time is not None
                                 and self.current_time < maneuver.burn_start_time - 1e-9)
                    if throttle > 0 and not burn_held:
                        # The order's burn line (the evade overlay swings
                        # around it): turning or not, this is where it burns.
                        self._burn_note = (direction, throttle)
                    if throttle <= 0:
                        # Attitude only: point the nose (e.g. spinal
                        # on the enemy) on RCS and coast - no burn,
                        # no change of velocity.
                        self._rotate_ship_toward(ship, direction, dt, engines_on=False)
                        throttle = 0.0
                    elif burn_held or (not continuous and
                                       angle_to_heading > math.radians(HEADING_BURN_CONE_DEG)):
                        # Turn first (token throttle keeps thrust
                        # vectoring available), burn once nose-on.
                        # The token scales with the ordered throttle so
                        # formation-matched hulls drift equally.
                        self._rotate_ship_toward(
                            ship, direction, dt, engines_on=needs_rotation,
                            handover_rad=math.radians(ATTITUDE_TV_HANDOVER_DEG))
                        throttle = (throttle * MANEUVER_TURN_THROTTLE
                                    if needs_rotation else 0.0)
                    else:
                        self._rotate_ship_toward(ship, direction, dt, engines_on=True)

        elif maneuver.maneuver_type == ManeuverType.PADLOCK and maneuver.target_id:
            # Padlock - track target with nose, minimal thrust for rotation
            # Ship uses thrust vectoring to rotate quickly while minimizing linear acceleration
            # Perfect for firing spinal weapons during a planned pass
            target = self.get_ship(maneuver.target_id)
            if target and not target.is_destroyed and not target.is_dying:
                target_dir = (target.position - ship.position).normalized()
                # Check if we need to rotate
                angle_to_target = math.acos(max(-1.0, min(1.0,
                    ship.kinematic_state.forward.dot(target_dir))))
                # Thrust vectoring while turning (or still carrying a
                # rate RCS cannot stop), then RCS: see
                # ATTITUDE_TV_HANDOVER_DEG.
                rel = target.position - ship.position
                r2 = rel.dot(rel)
                los_rate = (rel.cross(target.velocity - ship.velocity) * (1.0 / r2)
                            if r2 > 1.0 else Vector3D(0.0, 0.0, 0.0))
                needs_rotation = self._attitude_needs_tv(ship, angle_to_target, dt,
                                                         target_rate=los_rate)
                self._rotate_ship_toward(
                    ship, target_dir, dt, engines_on=needs_rotation,
                    handover_rad=math.radians(ATTITUDE_TV_HANDOVER_DEG),
                    target_rate=los_rate)
                # Use small throttle for rotation (thrust vectoring), zero when aligned
                throttle = 0.05 if needs_rotation else 0.0
            else:
                throttle = 0.0

        # Note: Use HEADING for manual directional flight,
        # PADLOCK for tracking target while coasting,
        # EVASIVE for automatic threat-aware evasion
        return throttle

    def _update_dying_ship(self, ship: ShipCombatState, dt: float) -> None:
        """
        Advance a mortally wounded ship one tick: burn down the detonation
        fuse, flicker the torch, and tumble the hulk.

        The torch flips on/off at random (mean DYING_TORCH_TOGGLE_MEAN_S
        between flips) at a low throttle rolled once at death - so the hulk
        veers unpredictably on whatever heading the tumble has swung it to,
        still spending real propellant. The tumble itself is a slow fixed-axis
        rotation: attitude control is dead, only residual angular momentum
        remains.
        """
        ship.dying_time_remaining -= dt
        if ship.dying_time_remaining <= 0.0:
            # Coast through this tick first: the blast resolves at the end of
            # the tick (battle_damage.resolve_pending_blasts), after every
            # other ship and torpedo has moved, so it must go off where the
            # hulk is then - not v*dt behind it. No RNG draw here.
            ship.kinematic_state = propagate_state(ship.kinematic_state, dt, 0.0, 0.0, 0.0)
            self._detonate_reactor(ship)
            return

        # Torch flicker
        if self.rng.random() < dt / DYING_TORCH_TOGGLE_MEAN_S:
            ship.dying_torch_on = not ship.dying_torch_on
        throttle = ship.dying_torch_throttle if ship.dying_torch_on else 0.0
        throttle *= ship.get_effective_thrust_fraction()
        ship.dying_thrust = throttle

        from . import impact_physics
        impact_physics.step_hull_vents(ship, dt)

        ship.kinematic_state = propagate_state(
            ship.kinematic_state, dt, throttle, 0.0, 0.0
        )

        # Slow tumble: rotate the orientation basis around the fixed axis,
        # then re-orthonormalize the same way propagate_state does.
        if ship.dying_tumble_axis is not None and ship.dying_tumble_rate_rad_s > 0.0:
            angle = ship.dying_tumble_rate_rad_s * dt
            ks = ship.kinematic_state
            ks.forward = ks.forward.rotate_around_axis(
                ship.dying_tumble_axis, angle
            ).normalized()
            up = ks.up.rotate_around_axis(ship.dying_tumble_axis, angle)
            ks.up = (
                up - ks.forward * up.dot(ks.forward)
            ).normalized()


    def _rotate_ship_toward(
        self,
        ship: ShipCombatState,
        target_dir: Vector3D,
        dt: float,
        engines_on: bool = True,
        handover_rad: Optional[float] = None,
        target_rate: Optional[Vector3D] = None,
    ) -> None:
        """
        Rotate ship to face a direction using bang-bang control.

        Implements realistic rotation physics:
        1. Accelerate angular velocity using available torque (TV + RCS or RCS only)
        2. At the midpoint, switch to braking
        3. Decelerate to zero angular velocity exactly at target orientation

        Args:
            ship: The ship to rotate
            target_dir: Target direction to face
            dt: Time step in seconds
            engines_on: Whether main engines are firing (enables thrust vectoring)
            handover_rad: With engines_on, the caller will idle the drive and
                finish on RCS inside this angle of the target: brake on thrust
                vectoring so the ship arrives there at a rate RCS can stop in
                the rest of the turn (a two-stage stopping profile).
            target_rate: The aim direction's own angular velocity (rad/s,
                world frame) - a PADLOCK target's line of sight swings as the
                ships move. The turn then plans relative to the moving aim
                and arrives MATCHING its rate (tracking it) instead of
                stopping dead and falling behind.
        """
        if self._attitude_capture:
            # The evade overlay is asking the order where it would steer
            # (_order_burn): note, do not turn.
            return
        ship.attitude_commanded = True
        current_forward = ship.forward
        target_normalized = target_dir.normalized()
        angle_to_target = current_forward.angle_to(target_normalized)

        # Tolerance for "close enough"
        ANGLE_TOLERANCE = 0.01  # ~0.6 degrees

        # Get attitude control specs (use defaults if not set)
        # Engine damage reduces thrust vectoring but RCS still works
        angular_accel, max_angular_vel = self._get_rotation_params(ship, engines_on)
        authority = angular_accel * dt          # rate change available this tick

        # The ship's spin is a vector: |rate| about angular_axis. It used to be
        # a bare magnitude re-pointed at the target every tick, so a turn could
        # reverse - or stop dead at the target - instantly at any rate (a
        # battleship spun up on thrust vectoring reversed on RCS at ~850x its
        # authority). Now the spin is carried honestly: only `authority` per
        # tick can change it.
        w_mag = ship.angular_velocity_rad_s
        axis_prev = getattr(ship, 'angular_axis', None)

        # Done: on target, and slow enough to stop within this tick.
        if angle_to_target < ANGLE_TOLERANCE and w_mag <= max(authority, 1e-9):
            self._stop_rotation(ship)
            return

        # Calculate rotation axis
        rotation_axis = current_forward.cross(target_normalized)
        if rotation_axis.magnitude < 1e-6:
            if angle_to_target < ANGLE_TOLERANCE and axis_prev is not None:
                # On target but still spinning: the spin carries on.
                rotation_axis = axis_prev
            else:
                # Use up as rotation axis for 180-degree flip
                rotation_axis = ship.up
        elif (axis_prev is not None and w_mag > 0.0
              and angle_to_target > math.pi / 2
              and axis_prev.dot(rotation_axis) > 0.0):
            # Far from the target any axis across the nose gets there: keep
            # the spin's own axis (made perpendicular to the nose) instead of
            # the exact great circle. Near a flip the great-circle axis swings
            # wildly with a slightly jittered aim (WOBBLE's +-5 deg), and
            # chasing it braked the spin to nothing. Only while the swing
            # about that axis still passes the target (within
            # SPIN_AXIS_KEEP_DEG): a spin across the turn - a cruiser
            # rolled out of the plane and ordered 120 deg round - used to be
            # kept too and flew a long detour past the target.
            along = axis_prev - current_forward * axis_prev.dot(current_forward)
            if (along.magnitude > 1e-6 and abs(target_normalized.dot(along.normalized()))
                    < math.sin(math.radians(SPIN_AXIS_KEEP_DEG))):
                rotation_axis = along
        rotation_axis = rotation_axis.normalized()

        # Check if we need to initialize or update rotation state
        if ship.rotation_state is None or ship.rotation_state.target_direction.distance_to(target_normalized) > 0.1:
            # New rotation - initialize state
            ship.rotation_state = RotationState(
                target_direction=target_normalized,
                initial_direction=Vector3D(current_forward.x, current_forward.y, current_forward.z),
                total_angle_rad=angle_to_target,
                current_angular_vel_rad_s=ship.angular_velocity_rad_s,
                rotation_axis=rotation_axis,
                phase="accelerate"
            )

        if target_rate is not None:
            self._track_turn(ship, target_normalized, rotation_axis, angle_to_target,
                             target_rate, dt, engines_on, handover_rad,
                             angular_accel, max_angular_vel, authority, w_mag, axis_prev)
            return

        # Split the carried spin: w_par about the new axis (negative = still
        # turning AWAY from the target), w_perp sideways. The sideways part is
        # braked first, out of the same per-tick authority.
        if w_mag > 0.0 and axis_prev is not None:
            w_vec = axis_prev * w_mag
            w_par = w_vec.dot(rotation_axis)
            w_perp = w_vec - rotation_axis * w_par
        else:
            w_par = w_mag
            w_perp = Vector3D(0.0, 0.0, 0.0)
        budget = authority
        perp = w_perp.magnitude
        if perp > 1e-12:
            cut = min(perp, budget)
            w_perp = w_perp * ((perp - cut) / perp)
            budget -= cut
        else:
            w_perp = Vector3D(0.0, 0.0, 0.0)

        if w_par < 0.0:
            # Turning the wrong way: brake (it may cross zero this tick).
            phase = "decelerate"
            w_par = w_par + budget
        else:
            # Discrete bang-bang: the fastest rate this tick from which the
            # per-tick braking still stops on the target. Flying w for one
            # tick and then braking by `authority` per tick covers about
            # w^2/(2a) + w*dt/2, so w_cmd solves that = angle.
            current_omega = w_par
            if angular_accel > 0.0:
                w_cmd = angular_accel * (-0.5 * dt + math.sqrt(
                    0.25 * dt * dt + 2.0 * angle_to_target / angular_accel))
                if handover_rad is not None and engines_on:
                    w_cmd = min(w_cmd, self._handover_rate(
                        ship, angle_to_target, handover_rad, angular_accel, dt))
            else:
                w_cmd = current_omega
            w_cmd = min(w_cmd, max_angular_vel)
            lo = max(0.0, current_omega - budget)
            hi = min(max(current_omega, max_angular_vel), current_omega + budget)
            w_par = max(lo, min(hi, w_cmd))
            if w_par > current_omega + 1e-12:
                phase = "accelerate"
            elif w_par < current_omega - 1e-12:
                phase = "decelerate"
            else:
                phase = "coast"
        ship.rotation_state.phase = phase

        # Travel this tick. Landing exactly on the target is allowed when the
        # remaining rate could be stopped within one tick (normal bang-bang
        # arrival); a faster spin overshoots and has to come back. On that
        # arrival tick the nose's actual rate (travel / dt) can differ from the
        # stored rate by up to one tick's authority, so the attitude's rate
        # changes by up to ~2x one tick's authority between the ticks either
        # side of it (never more).
        travel = w_par * dt
        if w_par > 0.0 and travel > angle_to_target and w_par <= authority + 1e-12:
            travel = angle_to_target
        rotation_vec = rotation_axis * travel + w_perp * dt
        rotation_amount = rotation_vec.magnitude

        if rotation_amount > 0:
            axis = rotation_vec * (1.0 / rotation_amount)
            # Update forward and up vectors
            new_forward = ship.kinematic_state.forward.rotate_around_axis(
                axis, rotation_amount
            )
            new_up = ship.kinematic_state.up.rotate_around_axis(
                axis, rotation_amount
            )

            ship.kinematic_state.forward = new_forward.normalized()
            ship.kinematic_state.up = new_up.normalized()

        spin = rotation_axis * w_par + w_perp
        ship.angular_velocity_rad_s = spin.magnitude
        ship.angular_axis = (spin * (1.0 / ship.angular_velocity_rad_s)
                             if ship.angular_velocity_rad_s > 1e-12 else None)

    def _track_turn(self, ship: ShipCombatState, target: Vector3D, rotation_axis: Vector3D,
                    angle: float, target_rate: Vector3D, dt: float, engines_on: bool,
                    handover_rad: Optional[float], angular_accel: float,
                    max_angular_vel: float, authority: float, w_mag: float,
                    axis_prev: Optional[Vector3D]) -> None:
        """
        _rotate_ship_toward toward an aim that is itself turning at
        ``target_rate``: the wanted spin is the aim's rate (across the nose)
        plus the bang-bang closing rate for the remaining angle (two-stage
        when handing over to RCS); the carried spin moves toward it by at
        most one tick's authority (as a vector), and the nose turns by the
        new spin. On target it settles onto the aim's rate - tracking it.
        """
        fwd = ship.forward
        tr = target_rate - fwd * target_rate.dot(fwd)
        w_vec = axis_prev * w_mag if (axis_prev is not None and w_mag > 0.0) else Vector3D(0.0, 0.0, 0.0)
        if angle < 0.01:
            w_close = 0.0
        else:
            w_close = angular_accel * (-0.5 * dt + math.sqrt(
                0.25 * dt * dt + 2.0 * angle / angular_accel)) if angular_accel > 0.0 else 0.0
            if handover_rad is not None and engines_on and angular_accel > 0.0:
                w_close = min(w_close, self._handover_rate(
                    ship, angle, handover_rad, angular_accel, dt))
            w_close = min(w_close, max_angular_vel)
        desired = tr + rotation_axis * w_close
        delta = desired - w_vec
        dm = delta.magnitude
        if dm > authority and dm > 0.0:
            delta = delta * (authority / dm)
        spin = w_vec + delta
        # Do not swing past the aim on this tick when the closing rate is
        # within one tick's authority: land on it (moving with it).
        closing = (spin - tr).dot(rotation_axis)
        if angle > 0.0 and closing * dt > angle and dm <= authority + 1e-12:
            rotation_vec = rotation_axis * angle + tr * dt
        else:
            rotation_vec = spin * dt
        amount = rotation_vec.magnitude
        if amount > 0.0:
            axis = rotation_vec * (1.0 / amount)
            ks = ship.kinematic_state
            ks.forward = ks.forward.rotate_around_axis(axis, amount).normalized()
            ks.up = ks.up.rotate_around_axis(axis, amount).normalized()
        if ship.rotation_state is not None:
            ship.rotation_state.phase = "track"
        ship.angular_velocity_rad_s = spin.magnitude
        ship.angular_axis = spin * (1.0 / spin.magnitude) if spin.magnitude > 1e-12 else None

    def _handover_rate(self, ship: ShipCombatState, angle: float, handover_rad: float,
                       angular_accel: float, dt: float) -> float:
        """
        The fastest closing rate a turn that hands over to RCS inside
        ``handover_rad`` may carry at ``angle`` from its aim: inside the
        handover angle the rate RCS can stop in what is left (thrust
        vectoring, still on because the rate was too high, brakes down to it
        instead of speeding up again); outside it, thrust vectoring braking
        down to that rate at the handover angle (a two-stage stop: flying w
        for a tick and braking to w_h covers about (w^2 - w_h^2)/(2a) + w*dt/2
        = angle - handover).
        """
        a_rcs, _ = self._get_rotation_params(ship, False)
        if a_rcs <= 0.0:
            return float('inf')
        if angle <= handover_rad:
            return a_rcs * (-0.5 * dt + math.sqrt(0.25 * dt * dt + 2.0 * angle / a_rcs))
        w_h = a_rcs * (-0.5 * dt + math.sqrt(0.25 * dt * dt + 2.0 * handover_rad / a_rcs))
        return angular_accel * (-0.5 * dt + math.sqrt(
            0.25 * dt * dt + 2.0 * (angle - handover_rad) / angular_accel
            + (w_h / angular_accel) ** 2))

    def _attitude_needs_tv(self, ship: ShipCombatState, angle_rad: float, dt: float,
                           target_rate: Optional[Vector3D] = None) -> bool:
        """
        Whether a PADLOCK / token-throttle HEADING turn keeps thrust
        vectoring (a token burn) engaged this tick: outside
        ATTITUDE_TV_HANDOVER_DEG, or inside it while the carried rate is more
        than RCS can stop in the remaining angle.
        """
        if angle_rad > math.radians(ATTITUDE_TV_HANDOVER_DEG):
            return True
        w = ship.angular_velocity_rad_s or 0.0
        if target_rate is not None:
            # relative to the aim's own swing
            axis = getattr(ship, 'angular_axis', None)
            spin = axis * w if (axis is not None and w > 0.0) else Vector3D(0.0, 0.0, 0.0)
            fwd = ship.forward
            w = (spin - (target_rate - fwd * target_rate.dot(fwd))).magnitude
        if w <= 0.0:
            return False
        a_rcs, _ = self._get_rotation_params(ship, False)
        if a_rcs <= 0.0:
            return True
        w_stop = a_rcs * (-0.5 * dt + math.sqrt(0.25 * dt * dt + 2.0 * angle_rad / a_rcs))
        return w > w_stop + a_rcs * dt

    def _brake_spin(self, ship: ShipCombatState, dt: float) -> None:
        """
        A tick with no attitude command: RCS brakes the carried spin at its
        own authority and the nose keeps swinging meanwhile (semi-implicit,
        as _rotate_ship_toward travels).
        """
        w = ship.angular_velocity_rad_s or 0.0
        axis = getattr(ship, 'angular_axis', None)
        if w <= 0.0 or axis is None:
            self._stop_rotation(ship)
            return
        a_rcs, _ = self._get_rotation_params(ship, False)
        w_new = max(0.0, w - a_rcs * dt)
        travel = w_new * dt
        if travel > 0.0:
            ks = ship.kinematic_state
            ks.forward = ks.forward.rotate_around_axis(axis, travel).normalized()
            ks.up = ks.up.rotate_around_axis(axis, travel).normalized()
        if w_new <= 0.0:
            self._stop_rotation(ship)
        else:
            ship.angular_velocity_rad_s = w_new
            ship.rotation_state = None

    def _recoil_trim(self, ship: ShipCombatState, throttle: float, dt: float) -> float:
        """
        The drive throttle this tick needs to stop what the ship's own guns -
        fixed gun and turrets alike - did to its attitude (ship.recoil_spin in
        pitch and yaw, ship.recoil_roll), 0 when none is needed.

        RCS works kicks off by itself up to RECOIL_TRIM_RCS_S worth of them.
        The rest is stopped by swinging the engine bells: together against
        pitch and yaw, against each other round the engine ring for roll
        (_stop_recoil_spin takes the shares noted here). A coasting drive is
        lit for it at token throttle, in proportion to the part of the tick it
        takes; a burn that is steering an attitude command already holds pitch
        and yaw.
        """
        ship.recoil_shares = (0.0, 0.0)
        if ship.crew_incapacitated:
            ship.recoil_spin, ship.recoil_roll = None, 0.0
            return 0.0
        a_rcs, _ = self._get_rotation_params(ship, False)
        a_tv, _ = self._get_rotation_params(ship, True)
        lit = (a_tv > a_rcs and ship.get_effective_thrust_fraction() > 0.0
               and ship.kinematic_state.propellant_kg > 0.0)

        turn = 0.0
        if ship.recoil_spin is not None:
            owed = ship.recoil_spin.magnitude
            left = owed - a_rcs * dt        # RCS did its part this tick
            if left <= 0.0 or (throttle > 0.0 and ship.attitude_commanded):
                ship.recoil_spin = None
            else:
                ship.recoil_spin = ship.recoil_spin * (left / owed)
                if lit and left > a_rcs * RECOIL_TRIM_RCS_S:
                    turn = left / (a_tv * dt)

        roll = 0.0
        if ship.recoil_roll != 0.0:
            by_rcs = a_rcs * weapon_arcs.ROLL_RCS_AUTHORITY_FACTOR
            owed = abs(ship.recoil_roll)
            left = max(0.0, owed - by_rcs * dt)
            ship.recoil_roll *= left / owed
            if lit and left > by_rcs * RECOIL_TRIM_RCS_S:
                roll = left / (a_tv * weapon_arcs.ROLL_TV_AUTHORITY_FACTOR * dt)

        need = turn + roll
        if need <= 0.0:
            return 0.0
        done = min(1.0, 1.0 / need)
        ship.recoil_shares = (done if turn else 0.0, done if roll else 0.0)
        return max(throttle, MANEUVER_TURN_THROTTLE * min(1.0, need))

    @staticmethod
    def _stop_recoil_spin(ship: ShipCombatState, share: float) -> None:
        """Take the shares _recoil_trim noted out of the ship's spin and roll
        rate; ``share``: what the drive interlock left of the puff."""
        share = max(0.0, min(1.0, share))
        turn, roll = (part * share for part in ship.recoil_shares)
        if turn > 0.0:
            owed = ship.recoil_spin
            axis = ship.angular_axis
            rate = ship.angular_velocity_rad_s or 0.0
            spin = axis * rate if (axis is not None and rate > 0.0) else Vector3D(0.0, 0.0, 0.0)
            spin = spin - owed * turn
            rate = spin.magnitude
            ship.angular_velocity_rad_s = rate if rate > 1e-12 else 0.0
            ship.angular_axis = spin * (1.0 / rate) if rate > 1e-12 else None
            ship.recoil_spin = owed * (1.0 - turn) if turn < 1.0 - 1e-9 else None
        if roll > 0.0:
            ship.arcs.roll_rate -= ship.recoil_roll * roll
            ship.recoil_roll = ship.recoil_roll * (1.0 - roll) if roll < 1.0 - 1e-9 else 0.0

    @staticmethod
    def _stop_rotation(ship: ShipCombatState) -> None:
        ship.angular_velocity_rad_s = 0.0
        ship.angular_axis = None
        ship.rotation_state = None

    def _get_rotation_params(
        self,
        ship: ShipCombatState,
        engines_on: bool
    ) -> tuple[float, float]:
        """
        Available angular acceleration and max angular velocity (rad/s^2, rad/s).

        Single source of truth for rotation authority - used by the actual
        rotation integrator (_rotate_ship_toward) and by the turn-time
        estimators, so evasion planning can never assume agility the ship
        does not have. Engine damage degrades thrust vectoring only.
        """
        engine_eff = ship.get_effective_turn_rate_multiplier()

        if ship.attitude_control:
            tv_accel = ship.attitude_control.tv_angular_accel_deg_s2
            tv_max_vel = ship.attitude_control.tv_max_angular_vel_deg_s
            rcs_accel = ship.attitude_control.rcs_angular_accel_deg_s2
            rcs_max_vel = ship.attitude_control.rcs_max_angular_vel_deg_s

            # Apply engine damage to thrust vectoring only
            effective_tv_accel = tv_accel * engine_eff
            effective_tv_max_vel = tv_max_vel * engine_eff

            if engines_on:
                angular_accel = math.radians(effective_tv_accel + rcs_accel)
                max_angular_vel = math.radians(max(effective_tv_max_vel, rcs_max_vel))
            else:
                angular_accel = math.radians(rcs_accel)
                max_angular_vel = math.radians(rcs_max_vel)
        else:
            # Default: cruiser-like specs with engine damage applied
            if engines_on:
                tv_accel = 0.454 * engine_eff  # TV reduced by damage
                angular_accel = math.radians(tv_accel + 0.0085)  # TV + RCS
                max_angular_vel = math.radians(6.39 * engine_eff)
            else:
                angular_accel = math.radians(0.0085)  # RCS only (unaffected)
                max_angular_vel = math.radians(0.87)

        return angular_accel, max_angular_vel

    def _estimate_turn_time(
        self,
        ship: ShipCombatState,
        angle_rad: float,
        engines_on: bool = True
    ) -> float:
        """
        Time to rotate through angle_rad with bang-bang control (from rest).

        Triangular profile below the velocity limit: t = 2*sqrt(theta/alpha).
        Trapezoidal above it: t = theta/omega_max + omega_max/alpha.
        """
        if angle_rad <= 1e-6:
            return 0.0
        accel, max_vel = self._get_rotation_params(ship, engines_on)
        if accel <= 0.0:
            return float('inf')
        theta_crit = max_vel * max_vel / accel  # angle covered by ramp up + down
        if angle_rad <= theta_crit:
            return 2.0 * math.sqrt(angle_rad / accel)
        return angle_rad / max_vel + max_vel / accel

    def _heading_burn_light_s(self, ship: ShipCombatState, direction: Vector3D) -> float:
        """
        Seconds until a HEADING turn onto ``direction`` brings the nose inside
        HEADING_BURN_CONE_DEG, where the ordered burn lights: the turn
        (thrust vectoring) through the whole angle flown from the spin the
        ship already has (_turn_time_to: toward, away or sideways), minus the
        braking tail it flies inside the cone. A from-rest turn to the cone
        edge overstates it for a ship already swinging round (it reaches the
        cone at speed).
        """
        angle = ship.forward.angle_to(direction)
        cone = math.radians(HEADING_BURN_CONE_DEG)
        if angle <= cone:
            return 0.0
        alpha, w_max = self._get_rotation_params(ship, True)
        if alpha <= 0.0 or w_max <= 0.0:
            return float('inf')
        # The last `cone` of a bang-bang turn: braking from at most w_max.
        brake = w_max * w_max / (2.0 * alpha)
        tail = (math.sqrt(2.0 * cone / alpha) if brake >= cone
                else (cone - brake) / w_max + w_max / alpha)
        return max(0.0, self._turn_time_to(ship, direction, engines_on=True,
                                           params=(alpha, w_max)) - tail)

    def _turn_time_to(
        self,
        ship: ShipCombatState,
        direction: Vector3D,
        engines_on: bool = True,
        forward: Optional[Vector3D] = None,
        spin: Optional[Vector3D] = None,
        _depth: int = 0,
        params: Optional[tuple] = None,
    ) -> float:
        """
        Time to bring the nose onto ``direction`` from the current attitude
        AND the current spin, as _rotate_ship_toward flies it: the spin
        across the turn's axis is braked first, a spin the wrong way is
        braked (the extra swing it carries is added to the turn), a spin
        the right way is kept, and one too fast to stop on the target
        overshoots and comes back. _estimate_turn_time is the from-rest
        special case. ``forward`` / ``spin`` (rad/s vector) override the
        ship's own (spin None = the ship's, a zero vector = at rest).
        Used with engines_on=True only: an RCS turn begun from a spin far
        above the RCS rate limit (a thrust-vectoring rate) is overestimated
        (811 s estimated for 627 s flown in the reviewer's case) - nothing
        asks that.
        """
        # params: (angular accel, max rate) for engines_on, when the caller
        # already has them (_get_rotation_params reads the engine modules).
        alpha, w_max = params if params is not None else self._get_rotation_params(ship, engines_on)
        if alpha <= 0.0:
            return float('inf')
        fwd = forward if forward is not None else ship.forward
        if spin is None:
            axis_prev = getattr(ship, 'angular_axis', None)
            w = ship.angular_velocity_rad_s or 0.0
            spin = axis_prev * w if (axis_prev is not None and w > 0.0) else Vector3D.zero()
        target = direction.normalized()
        theta = fwd.angle_to(target)
        w_mag = spin.magnitude

        def from_rest(angle: float) -> float:
            if angle <= 1e-6:
                return 0.0
            theta_crit = w_max * w_max / alpha
            if angle <= theta_crit:
                return 2.0 * math.sqrt(angle / alpha)
            return angle / w_max + w_max / alpha

        if w_mag <= 1e-9:
            return from_rest(theta)
        axis = fwd.cross(target)
        if axis.magnitude < 1e-6:
            axis = spin * (1.0 / w_mag) if theta < 0.01 else ship.up
        axis = axis.normalized()
        w_par = spin.dot(axis)
        w_perp = (spin - axis * w_par).magnitude
        if theta > math.pi / 2 and w_par > 0.0:
            # The integrator keeps the spin's own axis this far off target
            # while the swing about it passes the target (SPIN_AXIS_KEEP_DEG).
            spin_axis = spin * (1.0 / w_mag)
            along = spin_axis - fwd * spin_axis.dot(fwd)
            if (along.magnitude > 1e-6 and abs(target.dot(along.normalized()))
                    < math.sin(math.radians(SPIN_AXIS_KEEP_DEG))):
                w_par, w_perp = w_mag, 0.0
        t = 0.0
        if w_perp > 1e-9:
            if _depth < 3:
                # The sideways spin is braked first (it takes the whole
                # authority); meanwhile it swings the nose w_perp^2 / 2a off
                # the turn's plane and the in-plane spin carries on
                # unchanged. Then the turn is flown from where that leaves
                # the nose (the great circle from there is a new one).
                t_p = w_perp / alpha
                perp_vec = spin - axis * w_par
                rv = perp_vec * (0.5 * t_p) + axis * (w_par * t_p)
                ang = rv.magnitude
                fwd2 = (fwd.rotate_around_axis(rv * (1.0 / ang), ang).normalized()
                        if ang > 1e-12 else fwd)
                return t_p + self._turn_time_to(ship, direction, engines_on,
                                                forward=fwd2, spin=axis * w_par,
                                                _depth=_depth + 1, params=(alpha, w_max))
            t = w_perp / alpha
            theta = math.hypot(theta, w_perp * w_perp / (2.0 * alpha))
        if w_par < 0.0:
            swing = w_par * w_par / (2.0 * alpha)
            if theta + swing < math.pi:
                # Brake the wrong-way spin, then turn back through the swing.
                return t + (-w_par) / alpha + from_rest(theta + swing)
            # The swing carries the nose past 180 deg off target, where the
            # turn's axis flips: the ship carries on round the long way.
            theta, w_par = 2.0 * math.pi - theta, -w_par
        w0 = w_par
        brake = w0 * w0 / (2.0 * alpha)
        if brake >= theta:
            # Too fast to stop on the target: brake, then come back.
            past = math.fmod(brake - theta, 2.0 * math.pi)
            return t + w0 / alpha + from_rest(min(past, 2.0 * math.pi - past))
        w_peak = math.sqrt(alpha * theta + w0 * w0 / 2.0)
        if w_peak <= w_max:
            return t + (2.0 * w_peak - w0) / alpha
        ramp = (w_max * w_max - w0 * w0) / (2.0 * alpha) + w_max * w_max / (2.0 * alpha)
        return t + (2.0 * w_max - w0) / alpha + (theta - ramp) / w_max

    def _reachable_attitude(
        self,
        ship: ShipCombatState,
        direction: Vector3D,
        time_s: float,
        engines_on: bool = True,
        params: Optional[tuple] = None,
        cache: Optional[dict] = None,
    ) -> Vector3D:
        """
        Where the nose can actually be after ``time_s`` when turning toward
        ``direction``: the direction itself when _turn_time_to fits in the
        time, else the farthest point along the great circle toward it that
        does. A spinning ship that cannot even stop in time ends where its
        spin carries it (the stopping attitude). ``params`` / ``cache`` let a
        caller scoring many candidates for one ship and tick share the
        rotation parameters and the candidate-independent turn back.
        """
        if params is None:
            params = self._get_rotation_params(ship, engines_on)
        if self._turn_time_to(ship, direction, engines_on, params=params) <= time_s:
            return direction.normalized()
        fwd = ship.forward
        angle = fwd.angle_to(direction)
        axis = fwd.cross(direction)
        if axis.magnitude < 1e-6:
            axis = ship.up
        axis = axis.normalized()

        def partial(f: float) -> Vector3D:
            return fwd.rotate_around_axis(axis, angle * f).normalized()

        w_now = ship.angular_velocity_rad_s or 0.0
        if w_now <= 1e-9:
            # At rest the from-rest bang-bang reach is closed-form (the
            # inverse of _turn_time_to's from_rest).
            alpha, w_max = params
            if alpha <= 0.0 or angle <= 1e-9:
                return fwd
            if w_max > 0.0 and time_s > 2.0 * w_max / alpha:
                reach = w_max * (time_s - w_max / alpha)
            else:
                reach = alpha * time_s * time_s / 4.0
            return partial(min(1.0, max(0.0, reach / angle)))
        back = cache.get('back') if cache is not None else None
        if back is None:
            back = self._turn_time_to(ship, fwd, engines_on, params=params)
            if cache is not None:
                cache['back'] = back
        if back > time_s:
            w = ship.angular_velocity_rad_s or 0.0
            axis_prev = getattr(ship, 'angular_axis', None)
            alpha = params[0]
            if axis_prev is None or w <= 0.0 or alpha <= 0.0:
                return fwd
            return fwd.rotate_around_axis(axis_prev, w * w / (2.0 * alpha)).normalized()
        lo, hi = 0.0, 1.0
        for _ in range(REACH_BISECTION_STEPS):
            mid = 0.5 * (lo + hi)
            if self._turn_time_to(ship, partial(mid), engines_on, params=params) <= time_s:
                lo = mid
            else:
                hi = mid
        return partial(lo)

    def _max_turn_angle(
        self,
        ship: ShipCombatState,
        time_s: float,
        engines_on: bool = True
    ) -> float:
        """Max angle (rad) the ship can rotate through in time_s (bang-bang, from rest)."""
        if time_s <= 0.0:
            return 0.0
        accel, max_vel = self._get_rotation_params(ship, engines_on)
        if accel <= 0.0:
            return 0.0
        t_ramp = max_vel / accel
        if time_s <= 2.0 * t_ramp:
            # Triangular: accelerate half the time, brake the other half
            return accel * time_s * time_s / 4.0
        # Trapezoidal: cruise at max_vel between symmetric ramps
        return max_vel * (time_s - t_ramp)

    # -------------------------------------------------------------------------
    # Threat gathering
    # -------------------------------------------------------------------------

    def _gather_ballistic_threats(self, ship: ShipCombatState,
                                  own_accel: Optional[Vector3D] = None) -> list[dict]:
        """
        Collect BALLISTIC threats: kinetic rounds targeting this ship, plus
        blinded (is_disabled) torpedoes, read as coasting from where they are now.

        A disabled torpedo cannot steer, so it is treated like a slug:
        closest-approach extrapolation is valid and lateral evasion works.

        ``own_accel``: the ship will keep burning this (the evade overlay on a
        burning order): the miss is taken at the round's closest approach
        with the burn's 1/2 a t^2 added to the ship's track. A round led onto
        a burning ship passes kilometres off its straight-line track and was
        read as a miss until its last seconds.
        """
        threats = []

        # Scalar form of the Vector3D expressions, operation for operation
        # (every evading ship - and every ghost of one in the prediction
        # shadow, every shadow step - scans all rounds here, and most are
        # rejected): the ship's state is read once, and the relative
        # position/velocity vectors are only built for threats that are kept.
        ship_pos = ship.position
        ship_vel = ship.velocity
        spx, spy, spz = ship_pos.x, ship_pos.y, ship_pos.z
        svx, svy, svz = ship_vel.x, ship_vel.y, ship_vel.z
        sqrt = math.sqrt

        def _add_threat(pos: Vector3D, vel: Vector3D, ke_gj: float) -> None:
            vx = vel.x - svx
            vy = vel.y - svy
            vz = vel.z - svz
            rel_speed = sqrt(vx**2 + vy**2 + vz**2)

            if rel_speed < 100:  # Effectively stationary relative to us
                return

            rx = pos.x - spx
            ry = pos.y - spy
            rz = pos.z - spz

            # Time to closest approach (TCA)
            # TCA = -dot(rel_pos, rel_vel) / dot(rel_vel, rel_vel)
            tca = -(rx * vx + ry * vy + rz * vz) / (vx * vx + vy * vy + vz * vz)
            if tca < 0 or tca > BALLISTIC_THREAT_HORIZON_S:
                return

            # Miss distance at closest approach
            cx = rx + vx * tca
            cy = ry + vy * tca
            cz = rz + vz * tca
            if own_accel is not None:
                half = 0.5 * tca * tca
                cx -= own_accel.x * half
                cy -= own_accel.y * half
                cz -= own_accel.z * half
            miss_dist = sqrt(cx**2 + cy**2 + cz**2)
            rel_vel = Vector3D(vx, vy, vz)
            rel_pos = Vector3D(rx, ry, rz)

            # Urgency score: (1/TCA) * KE * (1/miss_dist)
            # Faster closing, higher energy, closer miss = higher urgency
            urgency = (1.0 / max(tca, 0.5)) * ke_gj * (1.0 / max(miss_dist, 100))

            threats.append({
                'tca': tca,
                'miss_dist': miss_dist,
                'urgency': urgency,
                'rel_vel': rel_vel,
                'rel_pos': rel_pos,
                'ke_gj': ke_gj,
            })

        for proj_flight in self.projectiles:
            if proj_flight.target_ship_id != ship.ship_id:
                continue
            proj = proj_flight.projectile
            # Energy the round would deliver: relative speed and remaining
            # (post-ablation) mass, as in _resolve_projectile_hit. The
            # world-frame kinetic_energy_gj swung 1.2 GJ -> 27-55 GJ with a
            # 40 km/s fleet drift, skewing urgency and the TANK armour trial.
            mass_kg = max(0.1, proj.mass_kg - getattr(proj, '_pd_ablation', 0.0))
            proj_vel = proj.velocity
            rel_speed = sqrt((proj_vel.x - svx)**2 + (proj_vel.y - svy)**2
                             + (proj_vel.z - svz)**2)
            _add_threat(proj.position, proj_vel,
                        0.5 * mass_kg * rel_speed ** 2 / 1e9)

        # Seeker-killed torpedoes: ballistic multi-tonne masses. Evade them
        # regardless of who launched them or whom they were homing on - a
        # dead seeker does not discriminate.
        for torp_flight in self.torpedoes:
            if not torp_flight.is_disabled:
                continue
            torp = torp_flight.torpedo
            rel_speed = (torp.velocity - ship.velocity).magnitude
            ke_gj = 0.5 * torp.specs.penetrator_mass_kg * rel_speed ** 2 / 1e9
            _add_threat(torp.position, torp.velocity, ke_gj)

        return threats

    def _gather_guided_torpedo_threats(
        self,
        ship: ShipCombatState,
        latch_commit: bool = True,
    ) -> list[dict]:
        """
        Collect GUIDED torpedo threats: live-seeker torpedoes homing on this
        ship. These actively steer, so closest-approach extrapolation (and
        therefore lateral jinking) is meaningless against them.

        Each threat dict carries the NEZ evaluation (can this ship provably
        still escape?) and a 'terminal' flag: True when evasion can no longer
        help and the ship should spend its remaining time presenting armor.

        latch_commit: when False (read-only status queries), the terminal
        commit latch on TorpedoInFlight is consulted but never written.
        """
        threats = []
        guidance = TorpedoGuidance()
        rotation_params = None          # _get_rotation_params(ship, True), on first use
        # Evaluate the NEZ against OUR real lateral acceleration, not the
        # fleet-wide 3 g assumption the torpedo itself uses: the ship knows
        # its own performance (and its current engine damage).
        own_accel_ms2 = (ship.kinematic_state.max_acceleration_ms2()
                         * ship.get_effective_thrust_fraction())

        for torp_flight in self.torpedoes:
            if torp_flight.is_disabled:
                continue
            torp = torp_flight.torpedo
            # (a round still in its launch sequence, torch cold beside its
            # own ship, is nobody's inbound threat yet)
            if torp.target_id != ship.ship_id or torp.in_launch_sequence:
                continue

            rel_pos = torp.position - ship.position
            distance_m = rel_pos.magnitude
            if distance_m < 1e-6:
                continue
            bearing = rel_pos.normalized()  # unit vector ship -> torpedo
            rel_vel = torp.velocity - ship.velocity
            closing_speed = -rel_pos.dot(rel_vel) / distance_m  # >0 = closing
            t_go = distance_m / closing_speed if closing_speed > 1e-6 else float('inf')

            # React gate: time-to-go horizon, or raw range for a torpedo that
            # is not yet closing (still turning/accelerating toward us).
            if (t_go > GUIDED_TORPEDO_REACT_TIME_S
                    and distance_m > GUIDED_TORPEDO_REACT_RANGE_M):
                continue

            # Expected impact energy: penetrator KE at the PROJECTED impact
            # speed plus warhead yield. A pursuing torpedo burns its
            # remaining delta-v closing, so the current relative speed is a
            # gross underestimate early in the flight (0.2 GJ vs a measured
            # 23 GJ impact); add the delta-v it can still convert to closure
            # before impact. Slightly conservative (assumes all remaining
            # burn goes into closure) - which is the right bias for choosing
            # which armor face to bet on. Used for prioritisation and
            # presentation scoring, never for damage resolution.
            rel_speed = rel_vel.magnitude
            if t_go != float('inf'):
                burn_gain_mps = min(
                    torp.remaining_delta_v_kps * 1000.0,
                    torp.specs.acceleration_at_mass(torp.current_mass_kg) * t_go,
                )
            else:
                burn_gain_mps = torp.remaining_delta_v_kps * 1000.0
            impact_speed_est = rel_speed + burn_gain_mps
            ke_gj = (0.5 * torp.specs.penetrator_mass_kg * impact_speed_est ** 2 / 1e9
                     + torp.specs.warhead_yield_gj)

            nez = guidance.nez_status(
                torp, ship.position, ship.velocity,
                target_max_lateral_accel_ms2=own_accel_ms2
            )

            # Terminal = time-to-impact is down to the (padded) time needed
            # to rotate the thickest armor onto the threat bearing, plus a
            # hold window so the facing cannot be flapped away in the final
            # seconds. The NEZ picks the pad: inside (escape provably
            # impossible) commit early; outside keep running longer. See the
            # constant block for the full rationale.
            # The turn time is flown from the spin the ship HAS (a ship
            # still swinging away into RUN has to stop that first).
            if rotation_params is None:
                rotation_params = self._get_rotation_params(ship, True)
            turn_time_s = self._presentation_turn_time(ship, bearing, params=rotation_params)
            pad = TERMINAL_TURN_MARGIN_NEZ if nez.inside else TERMINAL_TURN_MARGIN_CONTESTED
            terminal = t_go <= pad * turn_time_s + PRESENT_HOLD_WINDOW_S
            # Latch the commit (see TorpedoInFlight.terminal_latched). Only
            # the live maneuver loop latches; read-only status queries
            # (latch_commit=False) must not mutate simulation state.
            if torp_flight.terminal_latched:
                terminal = True
            elif terminal and latch_commit:
                torp_flight.terminal_latched = True

            # Earliest arrival: the torpedo burns its remaining delta-v
            # straight into closure. A torpedo just off the rail (not yet
            # closing, t_go infinite) still arrives within this - the RUN
            # round-trip check must not read "never" as "plenty of time".
            accel = torp.specs.acceleration_at_mass(torp.current_mass_kg)
            v0 = max(0.0, closing_speed)
            dv = torp.remaining_delta_v_kps * 1000.0
            if accel > 0.0 and dv > 0.0:
                t_burn = dv / accel
                d_burn = v0 * t_burn + 0.5 * accel * t_burn * t_burn
                if d_burn >= distance_m:
                    t_go_est = (-v0 + math.sqrt(v0 * v0 + 2.0 * accel * distance_m)) / accel
                else:
                    t_go_est = t_burn + (distance_m - d_burn) / (v0 + dv)
            else:
                t_go_est = t_go
            t_go_est = min(t_go, t_go_est)

            urgency = (ke_gj / max(t_go, 0.5) if t_go != float('inf')
                       else ke_gj / GUIDED_TORPEDO_REACT_TIME_S)

            threats.append({
                'torp_flight': torp_flight,
                'bearing': bearing,
                'rel_pos': rel_pos,
                'rel_vel': rel_vel,
                'distance_m': distance_m,
                't_go': t_go,
                't_go_est': t_go_est,
                'ke_gj': ke_gj,
                'nez': nez,
                'terminal': terminal,
                'pad': pad,
                'urgency': urgency,
            })

        threats.sort(key=lambda t: t['urgency'], reverse=True)
        return threats

    def _calculate_evasion(
        self,
        ship: ShipCombatState,
        dt: float,
        allow_run: bool = True,
        own_accel: Optional[Vector3D] = None,
        burn_line: Optional[Vector3D] = None,
    ) -> tuple[Optional[Vector3D], str, float]:
        """
        Calculate threat-aware evasion maneuver.

        Threats come in two kinds with opposite counters:

        * GUIDED torpedoes (live seeker) actively steer, so lateral jinking
          is near-useless - inside the torpedo's no-escape zone, provably so.
          The correct response is to RUN: thrust away along the threat axis
          to reduce closing speed. Point-defense kills are gated by shots
          landed, shots landed by dwell time, and dwell time by closure -
          every m/s of closure removed buys more PD engagement windows. In
          the terminal phase (NEZ, or too little time left to finish a turn)
          the ship instead PRESENTs its thickest remaining armor toward the
          threat bearing.

        * BALLISTIC threats (kinetic rounds and seeker-killed torpedoes) fly
          fixed trajectories, so a lateral jink that moves the ship off the
          predicted intercept point genuinely works (EVADE), with TANK/BRACE
          fallbacks when there is no time to build displacement.

        Priority: PRESENT (imminent unavoidable torpedo) > EVADE (a slug
        arriving sooner than the torpedo) > RUN (guided torpedo inbound) >
        EVADE/TANK/BRACE (ballistic only) > WOBBLE (no threats).

        allow_run=False (the 'dodge' evasion overlay) skips RUN: a guided
        torpedo that is not yet terminal is left to point defense and the
        ship keeps flying its own maneuver (WOBBLE is returned when nothing
        else applies).

        Returns:
            Tuple of (evasion_direction, mode, throttle_modifier)
            - evasion_direction: Direction to point the nose (None = maintain)
            - mode: 'WOBBLE', 'EVADE', 'TANK', 'BRACE', 'RUN', 'PRESENT'
            - throttle_modifier: 0.0-1.0 throttle adjustment
        """
        ship_radius_m = 50.0  # Approximate ship cross-section

        ballistic = self._gather_ballistic_threats(ship, own_accel)
        # dt == 0 marks a read-only status query - do not latch commits
        guided = self._gather_guided_torpedo_threats(ship, latch_commit=(dt > 0))
        # The evade overlay on a burning order steers by the same threats
        # (_swing_dodge_aim / _swing_armour_aim), read straight after this.
        # (ballistic is sorted in place below.)
        self._evasion_threats = (ballistic, guided)

        # ---- 1. Terminal guided torpedoes: present the thickest armor ----
        terminal = [t for t in guided if t['terminal']]
        if terminal:
            present_dir = self._calculate_presentation_direction(ship, terminal)
            return present_dir, 'PRESENT', PRESENT_THROTTLE_MOD

        # ---- Ballistic pre-sort (shared by branches below) ----
        ballistic.sort(key=lambda t: t['urgency'], reverse=True)
        dangerous_ballistic = [
            t for t in ballistic if t['miss_dist'] <= ship_radius_m * 10
        ]

        min_guided_t_go = min((t['t_go'] for t in guided), default=float('inf'))

        # ---- 2. A round arriving before the torpedo: dodge it first ----
        # The threat list is stateless and recomputed every tick, so after
        # the round passes the ship falls straight back into RUN.
        if guided and dangerous_ballistic:
            most_urgent = dangerous_ballistic[0]
            if most_urgent['tca'] < min_guided_t_go:
                decision = self._ballistic_evasion_decision(
                    ship, ballistic, most_urgent, ship_radius_m)
                if decision is not None and decision[1] == 'EVADE':
                    return decision

        # ---- 3. Guided torpedoes inbound: run to buy PD time ----
        if guided and allow_run:
            run_dir = self._calculate_run_direction(ship, guided)
            late = self._run_round_trip_too_late(ship, guided, run_dir, burn_line)
            if not late:
                # Burn only once the nose points away: thrust while it still
                # swings through the threat-facing half pushes the ship TOWARD
                # the round (the token throttle keeps thrust vectoring lit).
                if ship.forward.dot(run_dir) > 0.0:
                    return run_dir, 'RUN', 1.0
                return run_dir, 'RUN', MANEUVER_TURN_THROTTLE
            # Running means turning away and then all the way back before
            # impact; a hull that cannot finish that round trip presents
            # its armour now instead of starting a flip it cannot complete.
            if dt > 0:
                for t in late:
                    t['torp_flight'].terminal_latched = True
            present_dir = self._calculate_presentation_direction(ship, late)
            return present_dir, 'PRESENT', PRESENT_THROTTLE_MOD

        # ---- 4. Ballistic-only handling (original behaviour) ----
        if not dangerous_ballistic:
            # No threats, or all will miss by a comfortable margin
            return None, 'WOBBLE', 1.0

        decision = self._ballistic_evasion_decision(
            ship, ballistic, dangerous_ballistic[0], ship_radius_m)
        if decision is not None:
            return decision

        # No time - brace for impact
        return None, 'BRACE', 0.0

    def _ballistic_evasion_decision(
        self,
        ship: ShipCombatState,
        threats: list,
        most_urgent: dict,
        ship_radius_m: float,
    ) -> Optional[tuple[Optional[Vector3D], str, float]]:
        """
        EVADE/TANK decision for ballistic threats (original logic).

        Returns (direction, mode, throttle) or None when neither evading nor
        tanking is possible (caller falls through to BRACE).
        """
        # Check if evasion is possible
        # Need: time to turn + time to build displacement > TCA
        turn_time = EVASION_TURN_ALLOWANCE_S  # enough of a turn to get significant lateral
        jink_time = most_urgent['tca'] - turn_time

        if jink_time > EVASION_MIN_JINK_S:  # time to build displacement
            # Calculate potential displacement
            # At 45° off-axis, lateral accel ≈ 0.7 * max_accel
            max_accel = 20.0  # ~2g in m/s²
            lateral_accel = max_accel * 0.7
            potential_displacement = 0.5 * lateral_accel * (jink_time ** 2)

            # Need to displace by at least (current miss - ship radius)
            required_displacement = max(0, ship_radius_m * 2 - most_urgent['miss_dist'])

            if potential_displacement > required_displacement:
                # Evasion possible! Calculate direction
                evade_dir = self._calculate_evasion_direction(ship, threats)
                return evade_dir, 'EVADE', 1.0

        # Evasion not possible - can we tank?
        if most_urgent['tca'] > 3.0:
            # Time to turn armor toward threat
            # Choose best remaining armor section
            tank_dir = self._calculate_tank_direction(ship, most_urgent['rel_vel'])
            return tank_dir, 'TANK', 0.5  # Reduce throttle, focus on turning

        return None

    def _run_round_trip_too_late(
        self,
        ship: ShipCombatState,
        guided_threats: list,
        run_dir: Vector3D,
        burn_line: Optional[Vector3D] = None,
    ) -> list:
        """
        The guided threats a RUN onto ``run_dir`` cannot pay for: turning
        onto the run heading (from the current spin), at least
        RUN_MIN_BURN_S of burn, then the padded turn back to the armour
        presentation (from rest on the run heading) and the hold window must
        all fit inside the threat's time to go (earliest arrival: t_go_est) -
        the same budget the terminal trigger will ask for once the ship is
        running. Only threats inside their no-escape zone count: outside it
        running can make the round miss outright. Empty when running is
        worth it (or the ship is already on the run heading: then the
        terminal trigger alone decides).

        ``burn_line``: the evade overlay rides on a burning order, whose
        PRESENT turns back only as far as the swing cone around that line
        (_swing_armour_aim): the turn back budgeted is to the nearest point of
        that cone, not to the thickest armour.
        """
        params = self._get_rotation_params(ship, True)
        out_s = self._turn_time_to(ship, run_dir, engines_on=True, params=params)
        if out_s <= 1e-6:
            return []
        cone_back_s = None
        if burn_line is not None:
            cone = self._evade_burn_swing(ship)[0]
            off = run_dir.angle_to(burn_line)
            if off <= cone:
                cone_back_s = 0.0
            else:
                axis = burn_line.cross(run_dir)
                if axis.magnitude < 1e-6:
                    axis = self._perpendicular(burn_line, ship.up)
                edge = burn_line.rotate_around_axis(axis.normalized(), cone).normalized()
                cone_back_s = self._turn_time_to(ship, edge, engines_on=True, forward=run_dir,
                                                 spin=Vector3D.zero(), params=params)
        late = []
        for t in guided_threats:
            t_go = t.get('t_go_est', t['t_go'])
            if t_go == float('inf'):
                continue
            nez = t.get('nez')
            if nez is not None and not nez.inside:
                # Outside the no-escape zone running can make the round miss
                # outright (it runs out of delta-v): no turn back is owed.
                continue
            back_s = (cone_back_s if cone_back_s is not None else self._presentation_turn_time(
                ship, t['bearing'], forward=run_dir, spin=Vector3D.zero(), params=params))
            budget = out_s + RUN_MIN_BURN_S + t['pad'] * back_s + PRESENT_HOLD_WINDOW_S
            if t_go <= budget:
                late.append(t)
        return late

    def _calculate_run_direction(
        self,
        ship: ShipCombatState,
        guided_threats: list,
    ) -> Vector3D:
        """
        Direction to thrust to maximise time-to-impact against guided torpedoes.

        Thrusting directly away along the line of sight is the maximum-rate
        reduction of closing speed (thrust anti-parallel to the LOS puts the
        full acceleration into the closure term). More time-to-impact = more
        PD engagement windows = more chances at a seeker kill, which converts
        the threat into a ballistic one that CAN be dodged. With several
        inbound torpedoes, weight each away-vector by threat urgency.
        """
        run_vec = Vector3D.zero()
        for t in guided_threats:
            run_vec = run_vec + (t['bearing'] * -1) * t['urgency']
        if run_vec.magnitude < 1e-9:
            # Degenerate (opposing bearings cancel): flee the most urgent one
            return guided_threats[0]['bearing'] * -1
        return run_vec.normalized()

    def _armor_thicknesses(self, ship: ShipCombatState) -> Optional[dict]:
        """Current (damage-adjusted) armor thickness per section, or None."""
        if not ship.armor:
            return None
        sections = {}
        for loc in (HitLocation.NOSE, HitLocation.LATERAL, HitLocation.TAIL):
            section = ship.armor.get_section(loc)
            sections[loc] = section.thickness_cm if section else 0.0
        return sections

    def _presentation_turn_time(
        self,
        ship: ShipCombatState,
        bearing: Vector3D,
        forward: Optional[Vector3D] = None,
        spin: Optional[Vector3D] = None,
        params: Optional[tuple] = None,
    ) -> float:
        """
        Time to bring ``bearing`` inside the (margined) arc of the thickest
        armour section, from attitude ``forward`` (default: the ship's) and
        the ship's current spin (``spin`` overrides, see _turn_time_to): the
        great-circle turn of _presentation_angle_needed, flown from the spin
        the ship actually has. A ship already inside the arc but spinning
        out of it needs the time to stop and come back.
        """
        fwd = forward if forward is not None else ship.forward
        needed = self._presentation_angle_needed(ship, bearing, forward=fwd)
        thickness = self._armor_thicknesses(ship)
        toward = bearing
        if thickness is not None:
            nose = thickness[HitLocation.NOSE]
            lateral = thickness[HitLocation.LATERAL]
            tail = thickness[HitLocation.TAIL]
            if not (nose >= lateral and nose >= tail):
                if tail >= lateral:
                    toward = bearing * -1
                elif fwd.angle_to(bearing) < math.pi / 2:
                    toward = bearing * -1
        if needed <= 1e-6:
            facing = fwd
        else:
            axis = fwd.cross(toward)
            if axis.magnitude < 1e-6:
                axis = ship.up
            facing = fwd.rotate_around_axis(axis.normalized(), needed).normalized()
        return self._turn_time_to(ship, facing, engines_on=True, forward=fwd, spin=spin,
                                  params=params)

    def _presentation_angle_needed(
        self,
        ship: ShipCombatState,
        bearing: Vector3D,
        forward: Optional[Vector3D] = None,
    ) -> float:
        """
        Rotation (rad) required to bring `bearing` inside the arc of the
        ship's thickest remaining armor section, from the current attitude.

        Arc geometry mirrors geometry.calculate_hit_location: NOSE covers
        angles < 30 deg off the nose (NOSE_HIT_ANGLE_THRESHOLD), TAIL > 150
        deg (TAIL_HIT_ANGLE_THRESHOLD), LATERAL the band between. The budget
        targets PRESENT_ARC_MARGIN_DEG inside the arc edge, not the edge
        itself, so terminal jitter cannot flip the struck section. Returns 0
        when the bearing is already inside the (margined) thickest arc.
        """
        thickness = self._armor_thicknesses(ship)
        fwd = forward if forward is not None else ship.forward
        angle = fwd.angle_to(bearing)  # 0 = threat dead ahead
        margin = math.radians(PRESENT_ARC_MARGIN_DEG)
        nose_arc = math.radians(NOSE_HIT_ANGLE_THRESHOLD) - margin
        tail_arc = math.radians(TAIL_HIT_ANGLE_THRESHOLD) + margin

        if thickness is None:
            # No armor data: nose-on minimises presented cross-section
            return max(0.0, angle - nose_arc)

        nose = thickness[HitLocation.NOSE]
        lateral = thickness[HitLocation.LATERAL]
        tail = thickness[HitLocation.TAIL]

        if nose >= lateral and nose >= tail:
            return max(0.0, angle - nose_arc)
        if tail >= lateral:
            return max(0.0, tail_arc - angle)
        # Lateral thickest: bearing must sit in the margined (40, 140) band
        lat_lo = math.radians(NOSE_HIT_ANGLE_THRESHOLD) + margin
        lat_hi = math.radians(TAIL_HIT_ANGLE_THRESHOLD) - margin
        if angle < lat_lo:
            return lat_lo - angle
        if angle > lat_hi:
            return angle - lat_hi
        return 0.0

    def _presentation_score(
        self,
        ship: ShipCombatState,
        forward: Vector3D,
        terminal_threats: list,
        threat_cache: Optional[dict] = None,
    ) -> tuple[float, float, float]:
        """
        Score an attitude against the terminal torpedoes. Lower is better,
        compared lexicographically:

        ``threat_cache`` (optional, a dict owned by ONE caller for ONE set of
        candidate attitudes - see _calculate_presentation_direction) holds
        what does not depend on the attitude: each threat's impact vector
        (key: threat index) and the hull energy of each (threat, struck
        section) trial (key: (index, location)). The ship's armor and the
        threats must not change while it is in use; it is never stored.

        1. Hull-delivered energy (GJ): for each threat, determine which armor
           section its impact vector would strike at this attitude (same
           30/150 degree cones as live hit resolution) and ask the ship's
           OWN armor model - deep-copied, no state mutates - how much energy
           reaches the hull. Real armor response means already-ablated
           sections are naturally avoided.
        2. Negated energy-weighted thickness of the struck sections: early
           in the terminal phase the projected impact energy is often
           stopped by EVERY facing (primary ties at zero); prefer the
           thicker section anyway - the energy figure is an estimate,
           thickness is margin.
        3. Energy-weighted angular distance from the struck section's arc
           center: prefer attitudes deep inside the section's cone over
           ones scraping a cone edge, so a few degrees of terminal drift
           cannot flip the struck section.
        """
        geometry = ship.geometry or ShipGeometry(
            length_m=100.0, radius_m=12.5,
            nose_cone_length_m=20.0, engine_section_length_m=20.0,
        )

        total_gj = 0.0
        weighted_thickness = 0.0
        center_distance = 0.0
        for index, t in enumerate(terminal_threats):
            # Impact vector = direction the torpedo travels at impact. A
            # closing torpedo arrives roughly along the reversed bearing; use
            # its actual relative velocity whenever it is closing.
            impact_vector = threat_cache.get(index) if threat_cache is not None else None
            if impact_vector is None:
                rel_vel = t['rel_vel']
                if rel_vel.magnitude > 1e-6 and rel_vel.dot(t['bearing']) < 0:
                    impact_vector = rel_vel.normalized()
                else:
                    impact_vector = t['bearing'] * -1
                if threat_cache is not None:
                    threat_cache[index] = impact_vector

            location = geometry.calculate_hit_location(impact_vector, forward)

            # Angular distance from the struck section's arc center.
            # calculate_hit_location convention: angle(impact_dir, forward)
            # ~180 deg = nose hit, ~0 deg = tail hit, ~90 deg = lateral.
            impact_angle = impact_vector.angle_to(forward)
            if location == HitLocation.NOSE:
                center_off = abs(math.pi - impact_angle)
            elif location == HitLocation.TAIL:
                center_off = impact_angle
            else:
                center_off = abs(math.pi / 2.0 - impact_angle)
            center_distance += t['ke_gj'] * center_off

            if not ship.armor:
                total_gj += t['ke_gj']
                continue
            face_key = None
            if location == HitLocation.LATERAL and ship.armor.lateral_panels:
                face_key = impact_physics.lateral_face_from_world_dir(
                    ship, impact_vector * -1.0, forward=forward
                )
                face_panels = ship.armor.get_face_panels(face_key)
                # Judge an exposed lateral side by its weakest panel so a ship
                # with a breached flank (e.g. port_fwd = 0 cm) actively turns
                # a fresh side or cap toward the incoming salvo.
                section = (
                    min(face_panels, key=lambda p: p.thickness_cm)
                    if face_panels
                    else ship.armor.get_section(location)
                )
            else:
                section = ship.armor.get_section(location)
            if section is None:
                total_gj += t['ke_gj']
                continue

            weighted_thickness += t['ke_gj'] * section.thickness_cm

            # Simulate the impact on a copy of the section (same parameters
            # as the kinetic phase of _resolve_torpedo_hit); the trial is
            # memoised by value, see _trial_energy_to_hull_gj.
            if threat_cache is None:
                total_gj += self._trial_energy_to_hull_gj(section, t['ke_gj'])
            else:
                trial_key = (index, location, face_key)
                to_hull_gj = threat_cache.get(trial_key)
                if to_hull_gj is None:
                    to_hull_gj = threat_cache[trial_key] = self._trial_energy_to_hull_gj(
                        section, t['ke_gj'])
                total_gj += to_hull_gj

        # Round the leading components so float noise cannot defeat the
        # tie-breaks (1e-3 GJ / 0.1 energy-weighted-cm resolution).
        return (round(total_gj, 3), round(-weighted_thickness, 1), center_distance)

    #: Entries kept by _trial_energy_to_hull_gj before the memo is dropped.
    _TRIAL_HULL_CACHE_MAX = 4096

    def _trial_energy_to_hull_gj(self, section: Any, ke_gj: float) -> float:
        """
        Energy (GJ) that reaches the hull if a torpedo carrying ``ke_gj``
        struck ``section`` as it stands now: the impact is trialled on a copy
        (same parameters as the kinetic phase of _resolve_torpedo_hit), the
        section itself is not touched.

        _presentation_score asks this for every candidate attitude x every
        terminal torpedo, but the answer depends only on which section is
        struck and with how much energy - a ship weighing 50 attitudes
        against 8 torpedoes repeats the same 24 trials 400 times, every tick,
        and again in every prediction shadow. So the trial is memoised.

        The memo is keyed by VALUE: the section's class and every one of its
        attributes (thickness, chipping, material constants, ...) plus the
        energy. Nothing has to invalidate it - armor that is ablated, chipped
        or replaced simply produces a different key - and a stale entry can
        never be returned (tests/test_perf_equivalence.py mutates each
        input). It lives on the simulation instance (the prediction shadow
        gets its own) and is dropped when it grows past
        _TRIAL_HULL_CACHE_MAX entries. A section that cannot be keyed (no
        instance dict, unhashable attribute) is trialled directly.
        """
        cache = self.__dict__.get('_trial_hull_cache')
        if cache is None:
            cache = self.__dict__['_trial_hull_cache'] = {}
        try:
            key = (type(section), ke_gj, tuple(vars(section).items()))
            cached = cache.get(key)
        except TypeError:
            key = cached = None
        if cached is not None:
            return cached
        trial = copy.deepcopy(section)
        _, to_hull_gj, _ = trial.apply_energy_damage(
            energy_gj=ke_gj,
            flat_chipping=0.3,
            impact_area_m2=0.1,
        )
        if key is not None:
            if len(cache) >= self._TRIAL_HULL_CACHE_MAX:
                cache.clear()
            cache[key] = to_hull_gj
        return to_hull_gj

    def _expected_presentation_damage_gj(
        self,
        ship: ShipCombatState,
        forward: Vector3D,
        terminal_threats: list,
    ) -> float:
        """Expected hull-delivered energy (GJ) at attitude `forward` (see _presentation_score)."""
        return self._presentation_score(ship, forward, terminal_threats)[0]

    def _calculate_presentation_direction(
        self,
        ship: ShipCombatState,
        terminal_threats: list,
    ) -> Vector3D:
        """
        Choose the nose direction that minimises expected damage from the
        terminal torpedoes, honouring finite turn rates.

        Candidate facings per threat bearing b: nose-on (+b), tail-on (-b),
        and beam-on (perpendicular). With several threats from different
        bearings, additional candidates: the energy-weighted mean bearing
        (and its negation), and pairwise plane normals (which put BOTH
        threats on the lateral belt). Each candidate is scored not at its
        ideal attitude but at the attitude actually REACHABLE before the
        earliest impact (bang-bang turn limit from _max_turn_angle), so an
        unreachable perfect facing loses to a reachable good one. The
        current attitude is always a candidate, so presentation can never
        select a facing with higher expected damage than doing nothing.
        """
        # Rotation budget: the earliest impact bounds how far we can turn
        t_go_min = min(
            (t['t_go'] for t in terminal_threats if t['t_go'] != float('inf')),
            default=GUIDED_TORPEDO_REACT_TIME_S,
        )

        # ---- Build candidate nose directions ----
        candidates: list[Vector3D] = [ship.forward]  # stop-turning baseline
        # A salvo's rounds come down nearly one bearing: build the candidates
        # from bearings PRESENT_CANDIDATE_MERGE_DEG apart (the pairwise plane
        # normals of near-identical bearings are numerical noise).
        merge_cos = math.cos(math.radians(PRESENT_CANDIDATE_MERGE_DEG))
        bearings: list = []
        for t in terminal_threats:
            b = t['bearing']
            if not any(b.dot(k) > merge_cos for k in bearings):
                bearings.append(b)
        for b in bearings:
            candidates.append(b)          # nose-on
            candidates.append(b * -1)     # tail-on
            side = b.cross(ship.up)
            if side.magnitude < 1e-6:
                side = b.cross(ship.forward)
            if side.magnitude > 1e-6:
                candidates.append(side.normalized())  # beam-on

        if len(bearings) >= 2:
            mean = Vector3D.zero()
            for t in terminal_threats:
                mean = mean + t['bearing'] * t['ke_gj']
            if mean.magnitude > 1e-6:
                mean = mean.normalized()
                candidates.append(mean)
                candidates.append(mean * -1)
            for i in range(len(bearings)):
                for j in range(i + 1, len(bearings)):
                    normal = bearings[i].cross(bearings[j])
                    if normal.magnitude > 1e-6:
                        candidates.append(normal.normalized())

        # ---- Score candidates at their REACHABLE attitude ----
        # The commanded facing is the ACHIEVED attitude, not the raw
        # candidate: when a candidate lies beyond the rotation budget, what
        # scored well was the partial rotation toward it. Commanding the full
        # candidate would make the ship rotate PAST the good attitude on
        # later ticks (observed: a lateral-thickest hull overshooting the
        # broadside band toward a thin tail-on facing). Each tick recomputes
        # with a fresh budget, so the command converges as time permits.
        # Reachability is the real turn from the current attitude AND spin
        # (_reachable_attitude / _turn_time_to): a ship still swinging away
        # cannot stop dead, and a far facing it cannot finish is scored where
        # the turn would actually leave the nose at impact.
        best_dir = ship.forward
        best_score: Optional[tuple] = None
        # Per-threat work that is the same for every candidate (impact
        # vectors, armor trials): local to this call - nothing touches the
        # armor or the threats while the candidates are scored.
        threat_cache: dict = {}
        rotation_params = self._get_rotation_params(ship, True)
        reach_cache: dict = {}
        merge_cos = math.cos(math.radians(PRESENT_CANDIDATE_MERGE_DEG))
        kept: list = []
        for cand in candidates:
            if any(cand.dot(k) > merge_cos for k in kept):
                continue
            kept.append(cand)
            achieved = self._reachable_attitude(ship, cand, t_go_min, engines_on=True,
                                                params=rotation_params, cache=reach_cache)
            score = self._presentation_score(ship, achieved, terminal_threats, threat_cache)
            if best_score is None or score < best_score:
                best_score = score
                best_dir = achieved

        return best_dir

    def _calculate_evasion_direction(
        self,
        ship: ShipCombatState,
        threats: list,
    ) -> Vector3D:
        """
        Calculate weighted perpendicular evasion direction.

        Biases toward the safest gap between incoming threats.
        Adds randomness for unpredictability.
        """
        evade_vec = Vector3D.zero()
        total_weight = 0.0

        for threat in threats[:5]:  # Top 5 threats
            rel_vel = threat['rel_vel']

            # Find perpendicular direction to threat approach
            # Use ship's up vector as reference
            perp = rel_vel.cross(ship.up)
            if perp.magnitude < 0.01:
                # Threat coming from directly above/below, use forward
                perp = rel_vel.cross(ship.forward)
            if perp.magnitude > 0.01:
                perp = perp.normalized()
            else:
                perp = Vector3D(0, 1, 0)  # Fallback

            # Weight by urgency
            weight = threat['urgency']
            evade_vec = evade_vec + perp * weight
            total_weight += weight

        if total_weight > 0:
            evade_vec = evade_vec * (1.0 / total_weight)

        if evade_vec.magnitude > 0.01:
            evade_vec = evade_vec.normalized()
        else:
            evade_vec = ship.up  # Fallback: go "up"

        # Add randomness (±15°) for unpredictability.
        # Draw from a DEDICATED throwaway RNG keyed on (master seed, ship,
        # evasion cycle). The previous code reseeded self.rng with
        # hash(ship.ship_id) - Python string hashing is salted per process
        # (PYTHONHASHSEED), so identical seeded battles evaded differently on
        # every run - and then "restored" self.rng by reseeding it from
        # wall-time, which collapsed the main RNG stream and made read-only
        # status queries mutate simulation RNG state.
        cycle_number = int(self.current_time / 8.0)  # New random every 8s
        ship_key = zlib.crc32(ship.ship_id.encode('utf-8'))  # stable across processes
        jink_rng = random.Random(
            (self._initial_seed * 1_000_003) ^ (ship_key * 65_537) ^ cycle_number
        )

        noise_angle = jink_rng.gauss(0, math.radians(15))
        # Random left/right flip
        if jink_rng.random() < 0.5:
            evade_vec = evade_vec * -1

        # Rotate evade_vec by noise_angle around ship forward
        if abs(noise_angle) > 0.01:
            evade_vec = evade_vec.rotate_around_axis(ship.forward, noise_angle)

        return evade_vec.normalized()

    def _calculate_tank_direction(
        self,
        ship: ShipCombatState,
        threat_velocity: Vector3D,
    ) -> Vector3D:
        """
        Calculate direction to present best remaining armor toward threat.

        Checks nose, lateral, and tail armor thickness and presents
        whichever section has the most remaining protection.

        Args:
            ship: The ship to calculate for
            threat_velocity: Velocity vector of incoming threat

        Returns:
            Direction to point the ship (what to aim nose at)
        """
        # Threat approach direction (where projectile is coming from)
        threat_approach = threat_velocity.normalized() * -1

        # Default: present nose (most common case)
        best_direction = threat_approach
        best_armor = 0.0

        # Check armor sections if armor exists
        if ship.armor:
            from .combat import HitLocation
            nose = ship.armor.get_section(HitLocation.NOSE)
            lateral = ship.armor.get_section(HitLocation.LATERAL)
            tail = ship.armor.get_section(HitLocation.TAIL)

            nose_armor = nose.thickness_cm if nose else 0.0
            lateral_armor = lateral.thickness_cm if lateral else 0.0
            tail_armor = tail.thickness_cm if tail else 0.0

            # Determine best armor section
            if nose_armor >= lateral_armor and nose_armor >= tail_armor:
                # Nose is best - point nose at threat
                best_direction = threat_approach
                best_armor = nose_armor
            elif tail_armor >= lateral_armor:
                # Tail is best - point tail at threat (nose away)
                best_direction = threat_approach * -1
                best_armor = tail_armor
            else:
                # Lateral is best - turn side toward threat
                # Calculate perpendicular direction in horizontal plane
                # Use ship's up vector to get a side-facing direction
                side_dir = threat_approach.cross(ship.up)
                if side_dir.magnitude < 0.01:
                    # Threat coming from above/below, use forward as reference
                    side_dir = threat_approach.cross(ship.forward)
                if side_dir.magnitude > 0.01:
                    best_direction = side_dir.normalized()
                else:
                    # Fallback to nose
                    best_direction = threat_approach
                best_armor = lateral_armor

        return best_direction

    def blinded_wreck_threats(
        self,
        ship: ShipCombatState,
        horizon_s: float = WRECK_THREAT_HORIZON_S,
        miss_km: float = WRECK_THREAT_MISS_KM,
    ) -> list[dict]:
        """
        Seeker-killed torpedoes on a collision course with ``ship``.

        A blinded round is ballistic, so its straight-line closest approach
        is exact while the ship coasts. Listed whoever launched it - a dead
        seeker does not discriminate - but only when it actually passes
        within ``miss_km`` inside ``horizon_s``. Read-only (display/status).
        """
        out = []
        for torp_flight in self.torpedoes:
            if not torp_flight.is_disabled:
                continue
            torp = torp_flight.torpedo
            rel_pos = torp.position - ship.position
            rel_vel = torp.velocity - ship.velocity
            vv = rel_vel.dot(rel_vel)
            if vv < 1e-6:
                continue
            tca = -rel_pos.dot(rel_vel) / vv
            if tca < 0 or tca > horizon_s:
                continue
            miss_m = (rel_pos + rel_vel * tca).magnitude
            if miss_m > miss_km * 1000.0:
                continue
            distance_m = rel_pos.magnitude
            closing_ms = -rel_pos.dot(rel_vel) / distance_m if distance_m > 0 else 0.0
            out.append({
                'torp_flight': torp_flight,
                'tca_s': tca,
                'miss_m': miss_m,
                'distance_m': distance_m,
                'closing_ms': closing_ms,
                'ke_gj': 0.5 * torp.specs.penetrator_mass_kg * vv / 1e9,
            })
        out.sort(key=lambda t: t['tca_s'])
        return out

    def _get_evasion_status(self, ship: ShipCombatState) -> dict:
        """Get current evasion status for tactical display."""
        # A ship whose evade overlay rides on a burn reads threats with its
        # burn added, as its evasion does (_evasion_overlay).
        own_accel = None
        burn = getattr(ship, 'evade_burn', None)
        if burn is not None and len(burn) > 2:
            own_accel = burn[2] * (ship.kinematic_state.max_acceleration_ms2()
                                   * ship.get_effective_thrust_fraction() * burn[0])
        evade_dir, mode, throttle = self._calculate_evasion(ship, 0.0, own_accel=own_accel)
        current = ship.current_maneuver
        if (current and current.maneuver_type == ManeuverType.EVASIVE
                and current.burn_mode == 'continuous'):
            mode, evade_dir = 'WEAVE', None

        # Threats on a collision course with THIS ship: projectiles aimed at
        # it, guided torpedoes homing on it, and seeker-killed wrecks whose
        # closest approach actually passes close (whoever launched them).
        # Counting every blinded round in the battle reported the ship's own
        # side's distant wrecks as incoming fire.
        gun_rounds = sum(
            1 for p in self.projectiles
            if p.target_ship_id == ship.ship_id
        )
        guided = sum(
            1 for t in self.torpedoes
            if not t.is_disabled and t.torpedo.target_id == ship.ship_id
            and not t.torpedo.in_launch_sequence
        )
        wrecks = len(self.blinded_wreck_threats(ship))

        return {
            'mode': mode,
            'threat_count': gun_rounds + guided + wrecks,
            'gun_rounds': gun_rounds,
            'guided_torpedoes': guided,
            'blinded_wrecks': wrecks,
            'evade_direction': evade_dir.to_tuple() if evade_dir else None,
        }

    def _wobble_hold_course(
        self,
        ship: ShipCombatState,
        maneuver: Maneuver,
        throttle: float,
    ) -> tuple[Optional[Vector3D], float]:
        """
        EVADE with no actionable threat: jink around the current course.

        Latches the ship's velocity when it (re)enters WOBBLE - at the start
        of the order, or when a threat-driven mode (EVADE/RUN/...) hands
        back - and steers toward that held velocity plus a per-cycle jink
        offset (see WOBBLE_JINK_CYCLE_S). Never references an enemy's
        position except to lay out the weave of a ship at rest, so it cannot
        close (or open) range on its own.

        Returns (aim direction or None to hold attitude, throttle).
        """
        now = self.current_time
        step = self.time_step if getattr(self, 'time_step', 0) else 1.0
        if (maneuver.hold_velocity is None
                or now - maneuver.hold_velocity_t > 1.5 * step + 1e-9):
            v = ship.velocity
            maneuver.hold_velocity = Vector3D(v.x, v.y, v.z)
        maneuver.hold_velocity_t = now
        course = maneuver.hold_velocity

        a_max = (ship.kinematic_state.max_acceleration_ms2()
                 * ship.get_effective_thrust_fraction() * max(0.0, throttle))
        if a_max <= 0.0:
            return None, 0.0

        # Jink offset for this cycle, perpendicular to the held course.
        if course.magnitude > WOBBLE_MIN_COURSE_MPS:
            axis = course.normalized()
        else:
            enemies = self.get_enemy_ships(ship.ship_id)
            nearest = min(enemies, key=lambda e: ship.distance_to(e)) if enemies else None
            los = (nearest.position - ship.position) if nearest else Vector3D(0, 0, 0)
            axis = los.normalized() if los.magnitude > 1.0 else ship.forward
        perp = axis.cross(Vector3D(0, 0, 1))
        if perp.magnitude < 0.1:
            perp = axis.cross(Vector3D(0, 1, 0))
        perp = perp.normalized()
        cycle = int(now / WOBBLE_JINK_CYCLE_S)
        ship_key = zlib.crc32(ship.ship_id.encode('utf-8'))
        jink_rng = random.Random(
            (self._initial_seed * 1_000_003) ^ (ship_key * 65_537)
            ^ (cycle * 7_919) ^ _WOBBLE_JINK_SALT
        )
        phi = jink_rng.uniform(0.0, 2.0 * math.pi)
        jink = perp.rotate_around_axis(axis, phi) * (a_max * WOBBLE_JINK_ACCEL_S)

        error = course + jink - ship.velocity
        err = error.magnitude
        if err < WOBBLE_DEADBAND_MPS:
            return None, 0.0
        direction = error * (1.0 / err)
        demand = min(1.0, err / (a_max * WOBBLE_HOLD_TAU_S))
        # Burn only with the nose's share of the wanted direction; a token
        # throttle keeps thrust vectoring for the turn.
        align = max(0.0, ship.forward.dot(direction))
        return direction, throttle * max(demand * align, MANEUVER_TURN_THROTTLE)

    def _calculate_intercept_direction(
        self,
        ship: ShipCombatState,
        target: ShipCombatState
    ) -> Vector3D:
        """
        Calculate optimal burn direction to intercept target.

        Uses collision course guidance (same as torpedo logic):
        1. Decompose relative velocity into closing speed + lateral drift
        2. If not closing: burn toward target
        3. If closing but have lateral drift: blend toward-target with cancel-lateral
        4. If on good course: burn toward target to increase closing speed
        """
        # Line of sight to target
        to_target = target.position - ship.position
        distance_m = to_target.magnitude

        if distance_m < 100.0:  # Essentially at target
            return ship.forward  # Maintain current heading

        los = to_target.normalized()  # Unit vector toward target

        # Relative velocity: how we move relative to target
        # Positive closing speed = we're approaching
        rel_vel = ship.velocity - target.velocity

        # Decompose relative velocity into:
        # - Closing speed (along LOS, toward target is positive)
        # - Lateral velocity (perpendicular to LOS, causes miss)
        closing_speed_mps = rel_vel.dot(los)
        lateral_vel = rel_vel - los * closing_speed_mps
        lateral_speed_mps = lateral_vel.magnitude

        # Minimum closing speed we want (km/s)
        MIN_CLOSING_SPEED_KPS = 2.0  # Want at least 2 km/s closing
        MIN_CLOSING_SPEED_MPS = MIN_CLOSING_SPEED_KPS * 1000.0

        # PHASE 1: Not closing - burn directly toward target
        if closing_speed_mps <= 0:
            return los

        # PHASE 2: Closing but too slow - prioritize building closing speed
        if closing_speed_mps < MIN_CLOSING_SPEED_MPS:
            if lateral_speed_mps > 100.0:  # Have significant lateral drift
                # Blend: mostly toward target, some lateral correction
                lateral_correction = (lateral_vel * -1.0).normalized()
                # Weight toward target more heavily when we need speed
                weight_toward = 0.8
                weight_lateral = 0.2
                burn_dir = los * weight_toward + lateral_correction * weight_lateral
                return burn_dir.normalized()
            else:
                # On course, just need speed - burn toward target
                return los

        # PHASE 3: Good closing speed - focus on lateral correction
        if lateral_speed_mps > 50.0:  # Have lateral drift to correct
            lateral_correction = (lateral_vel * -1.0).normalized()
            # More weight to lateral correction when we have enough closing speed
            # Scale based on how much lateral drift we have
            lateral_ratio = min(1.0, lateral_speed_mps / 500.0)  # Max at 500 m/s drift
            weight_toward = 1.0 - lateral_ratio * 0.6  # At most 60% to lateral
            weight_lateral = lateral_ratio * 0.6
            burn_dir = los * weight_toward + lateral_correction * weight_lateral
            return burn_dir.normalized()

        # PHASE 4: On good intercept course - burn toward target
        return los

    # -------------------------------------------------------------------------
    # Maneuver extensions: live headings, range keeping, evasion overlay
    # -------------------------------------------------------------------------

    def _heading_aim(self, maneuver: Maneuver) -> Optional[tuple]:
        """
        What a HEADING toward_point / toward_ship flies to, as the
        ``_keep_range`` aim: (position, velocity, acceleration, range to
        stop at, aim keeps range itself). None when there is nothing to steer
        at: the ship is gone, or the point is unusable.
        """
        if maneuver.heading_target_id is not None:
            target = self.get_ship(maneuver.heading_target_id)
            if target is None or target.is_destroyed or target.is_dying:
                return None
            return (target.position, target.velocity, self._thrust_accel(target),
                    HEADING_POINT_ARRIVAL_M, self._keeps_range(target))
        p = maneuver.heading_point_km or {}
        try:
            aim = Vector3D(float(p.get('x', 0.0)) * 1000.0, float(p.get('y', 0.0)) * 1000.0,
                           float(p.get('z', 0.0)) * 1000.0)
        except (TypeError, ValueError, AttributeError):
            return None
        return aim, Vector3D(0.0, 0.0, 0.0), Vector3D(0.0, 0.0, 0.0), 0.0, False

    @staticmethod
    def _live_heading(ship: ShipCombatState, maneuver: Maneuver,
                      aim: Optional[tuple]) -> Optional[Dict[str, float]]:
        """
        HEADING toward a point / ship: the unit vector along the aim's CURRENT
        bearing, written back to maneuver.heading_direction so status readers
        see where the ship is going. None when there is no aim or the ship
        is on top of it (the bearing is meaningless there).
        """
        if aim is None:
            return None
        to_aim = aim[0] - ship.position
        distance = to_aim.magnitude
        if distance < 1.0:
            return None
        u = to_aim * (1.0 / distance)
        heading = {'x': u.x, 'y': u.y, 'z': u.z}
        maneuver.heading_direction = heading
        return heading

    def _evasion_overlay(self, ship: ShipCombatState, maneuver: Maneuver,
                         throttle: float, dt: float) -> Optional[float]:
        """
        Maneuver.evade: let threat-aware evasion fly the ship while a threat
        is actually inbound. Returns the throttle when evasion took the helm,
        None when nothing threatens and the base maneuver should fly.
        'dodge' never RUNs from a guided torpedo (see _calculate_evasion).

        On an order that burns this tick (_order_burn) evasion swings the
        burn instead of replacing it (_swing_burn, module docstring). On an
        engine-off order it flies the ship as it always did: at the order's
        throttle, or at full throttle when the order itself does not burn
        (throttle 0: an attitude-only HEADING, a coasting PADLOCK / MAINTAIN)
        - a dodge at throttle 0 cannot move the ship, and "coast and shoot,
        evade dodge" did order the dodge - halved for TANK, off for BRACE.
        """
        burn = self._order_burn(ship, maneuver, throttle, dt)
        own_accel = None
        if burn is not None:
            # The ship keeps this burn: rounds led onto it are threats.
            ks = ship.kinematic_state
            own_accel = burn[0] * (ks.max_acceleration_ms2()
                                   * ship.get_effective_thrust_fraction() * burn[1])
        evade_dir, mode, throttle_mod = self._calculate_evasion(
            ship, dt, allow_run=(maneuver.evade != 'dodge'), own_accel=own_accel,
            burn_line=burn[0] if burn is not None else None)
        if burn is not None and mode not in EVASION_OVERLAY_MODES and self._under_guns(ship):
            # No round needs a reaction, but guns are on (or in reach of)
            # the ship: the swing keeps running so it stays unpredictable.
            mode = 'EVADE'
        if mode not in EVASION_OVERLAY_MODES:
            return self._swing_back(ship, maneuver, burn, dt)
        if burn is not None:
            return self._swing_burn(ship, maneuver, burn, evade_dir, mode, throttle_mod,
                                    throttle, dt)
        ship.execution_mode = mode
        throttle = (throttle if throttle > 0 else 1.0) * throttle_mod
        if mode in ('EVADE', 'TANK', 'RUN', 'PRESENT') and evade_dir:
            self._rotate_ship_toward(ship, evade_dir, dt, engines_on=(throttle > 0))
        # BRACE: no thrust, just take the hit
        return throttle

    def _order_burn(self, ship: ShipCombatState, maneuver: Maneuver, throttle: float,
                    dt: float) -> Optional[tuple]:
        """
        What the standing order would burn this tick, asked without letting it
        steer: (burn line, throttle of that burn, the throttle it would fly
        right now - its turn-first token while the nose is off the line -, the
        order flown on a copy) or None when it does not burn at least
        EVADE_BURN_MIN_THROTTLE (an engine-off order, a coast, a trim).

        The order flies on a shallow copy, so its runtime latches (range-
        keeping phase, the HOLD_RANGE range, a live heading) advance only if
        the swing then flies it (_swing_burn adopts them); an engine-off
        order is left exactly as the older overlay left it. No RNG is drawn.
        """
        flown = copy.copy(maneuver)
        mode_before = getattr(ship, 'execution_mode', None)
        self._burn_note = None
        self._attitude_capture = True
        try:
            now = self._fly_maneuver(ship, flown, throttle, dt)
        finally:
            self._attitude_capture = False
        flown_mode = getattr(ship, 'execution_mode', None)
        ship.execution_mode = mode_before
        note = self._burn_note
        if note is None or note[1] < EVADE_BURN_MIN_THROTTLE:
            return None
        return note[0], note[1], now, flown, flown_mode

    def _swing_back(self, ship: ShipCombatState, maneuver: Maneuver, burn: Optional[tuple],
                    dt: float) -> Optional[float]:
        """
        No threat for the overlay: the order flies - except that a burning
        order whose nose a swing left off its burn line keeps its burn while
        it swings back, instead of idling the drive at the order's own
        turn-first gate (HEADING_BURN_CONE_DEG). Inside that gate, or farther
        off than the swing cone plus the gate (the order's own turn, a turn
        back after a RUN), returns None and the order flies itself.
        """
        if burn is None:
            return None
        line, burn_throttle, _, flown, flown_mode = burn
        off = ship.forward.angle_to(line)
        gate = math.radians(HEADING_BURN_CONE_DEG)
        if off <= gate or off > self._evade_burn_swing(ship)[0] + gate:
            return None
        maneuver.__dict__.update(flown.__dict__)
        ship.execution_mode = flown_mode
        self._rotate_ship_toward(ship, line, dt, engines_on=True)
        return burn_throttle

    def _evade_burn_swing(self, ship: ShipCombatState) -> tuple:
        """
        (cone half-angle rad, swing cycle s) this hull flies around a burn
        line: EVADE_BURN_CONE_DEG and a new aim every max(EVADE_BURN_CYCLE_MIN_S,
        EVADE_BURN_CYCLE_SHARE x the edge-to-edge swing time from rest on
        thrust vectoring - retargeted before it settles); a hull
        that cannot cross that cone within EVADE_BURN_CYCLE_MAX_S gets the
        widest cone it can cross in that time. From _get_rotation_params, so
        a damaged drive (less thrust vectoring) swings a narrower, slower cone.
        """
        params = self._get_rotation_params(ship, True)
        cache = self.__dict__.setdefault('_swing_cache', {})
        hit = cache.get(params)
        if hit is not None:
            return hit
        full = math.radians(EVADE_BURN_CONE_DEG)
        swing_s = self._estimate_turn_time(ship, 2.0 * full, engines_on=True)
        if swing_s <= EVADE_BURN_CYCLE_MAX_S:
            out = (full, max(EVADE_BURN_CYCLE_MIN_S, EVADE_BURN_CYCLE_SHARE * swing_s))
        else:
            lo, hi = 0.0, full
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if self._estimate_turn_time(ship, 2.0 * mid, engines_on=True) <= EVADE_BURN_CYCLE_MAX_S:
                    lo = mid
                else:
                    hi = mid
            out = (lo, max(EVADE_BURN_CYCLE_MIN_S,
                           EVADE_BURN_CYCLE_SHARE * EVADE_BURN_CYCLE_MAX_S))
        if len(cache) > 256:
            cache.clear()
        cache[params] = out
        return out

    def _under_guns(self, ship: ShipCombatState) -> bool:
        """
        Whether the ship is under gun fire - a ballistic round (gun round or
        blinded torpedo) inbound at it within the threat horizon - or an
        armed enemy gun ship is within EVADE_BURN_GUN_REACH_KM. Reads other
        ships' start-of-step state only (positions, destroyed / dying are
        staged in _update_ships); no RNG.
        """
        ballistic = (getattr(self, '_evasion_threats', None) or ([], []))[0]
        if ballistic:
            return True
        reach = EVADE_BURN_GUN_REACH_KM * 1000.0
        reach2 = reach * reach
        pos = ship.position
        for enemy in self.get_enemy_ships(ship.ship_id):
            if enemy.is_destroyed or enemy.is_dying:
                continue
            d = enemy.position - pos
            if d.dot(d) > reach2:
                continue
            if self._mounts_guns(enemy):
                return True
        return False

    @staticmethod
    def _mounts_guns(ship: ShipCombatState) -> bool:
        """The ship mounts a gun (a weapon with a muzzle velocity)."""
        return any(getattr(ws.weapon, 'muzzle_velocity_kps', 0.0) > 0.0
                   for ws in ship.weapons.values())

    def _swing_burn(self, ship: ShipCombatState, maneuver: Maneuver, burn: tuple,
                    evade_dir: Optional[Vector3D], mode: str, throttle_mod: float,
                    order_throttle: float, dt: float) -> float:
        """
        The evade overlay on a burning order (module docstring): keep the
        order's burn and swing its thrust axis around the cone about the
        burn line - continuously, to a new unpredictable point every swing
        cycle (_swing_dodge_aim), or to the cone point that shows an
        undodgeable round better armour (TANK / BRACE / PRESENT,
        _swing_armour_aim). RUN still burns away from a guided torpedo,
        never below the order's throttle. Off the cone the hull turns toward
        it at full authority and the drive burns at the order's throttle
        through the whole turn. Returns the throttle.
        """
        line, burn_throttle, throttle_now, flown, _ = burn
        # The order's own latches advance as it flies (range-keeping phase).
        maneuver.__dict__.update(flown.__dict__)
        ship.execution_mode = mode
        if mode == 'RUN':
            run = (order_throttle if order_throttle > 0 else 1.0) * throttle_mod
            throttle = max(run, burn_throttle)
            if evade_dir:
                self._rotate_ship_toward(ship, evade_dir, dt, engines_on=throttle > 0)
            return throttle
        cone, cycle = self._evade_burn_swing(ship)
        aim = None
        if mode in ('TANK', 'BRACE', 'PRESENT'):
            aim = self._swing_armour_aim(ship, line, cone, mode)
        if aim is None:
            aim = self._swing_dodge_aim(ship, line, cone, cycle)
        off = ship.forward.angle_to(line)
        throttle = burn_throttle
        thrust = throttle * ship.get_effective_thrust_fraction()
        # Recorded as a swing only while the drive is lit and the aim is off
        # the line (a dead drive cannot swing anything).
        ship.evade_swing = thrust > 0.0 and aim.angle_to(line) > math.radians(1.0)
        ship.evade_off_line = ship.evade_swing and off > cone + math.radians(HEADING_BURN_CONE_DEG)
        self._rotate_ship_toward(ship, aim, dt, engines_on=throttle > 0)
        return throttle

    @staticmethod
    def _perpendicular(line: Vector3D, *refs: Vector3D) -> Vector3D:
        """A unit vector perpendicular to ``line``, along the first ref that
        is not (nearly) parallel to it."""
        for ref in refs + (Vector3D(0.0, 0.0, 1.0), Vector3D(0.0, 1.0, 0.0)):
            v = ref - line * ref.dot(line)
            if v.magnitude > 1e-3:
                return v.normalized()
        return Vector3D(1.0, 0.0, 0.0)

    def _swing_dodge_aim(self, ship: ShipCombatState, line: Vector3D, cone: float,
                         cycle: float, *, free_weave: bool = False) -> Vector3D:
        """
        The swing's aim for this cycle: a point on the edge of the cone about
        the burn line, held for the cycle (so the hull flies to it at the
        authority _evade_burn_swing measured) and replaced by a fresh one the
        next cycle, drawn from the keyed throwaway RNG the jink always used
        (seed, ship, cycle; never the battle RNG): Gaussian +-15 deg scatter,
        then the side, then a cone azimuth.

        Rounds coming in across the burn line define the useful side: the
        swing goes perpendicular to the line and to their relative velocity
        (urgency-weighted, like _calculate_evasion_direction), side and
        scatter from the draw. Rounds within EVADE_BURN_ALONG_LINE_DEG of the
        line (fire from ahead or astern), or no round at all, define none:
        every cone point moves the ship off their line, and the azimuth is
        drawn uniformly (world-fixed basis, so the side is the same for both
        sides of a mirrored battle).
        """
        # A standalone weave uses only its seeded azimuth. The shared cache
        # can still describe a different ship's preceding turn.
        ballistic = () if free_weave else (getattr(self, '_evasion_threats', None) or ([], []))[0]
        side = Vector3D.zero()
        ref = None
        across = 0.0
        weight = 0.0
        for threat in ballistic[:5]:
            rel = threat['rel_vel']
            speed = rel.magnitude
            if speed < 1e-6:
                continue
            perp = line.cross(rel)
            sin_off = perp.magnitude / speed
            across += sin_off * threat['urgency']
            weight += threat['urgency']
            if perp.magnitude < 1e-6:
                continue
            perp = perp.normalized()
            if ref is None:
                ref = perp
            elif perp.dot(ref) < 0.0:
                perp = perp * -1.0
            side = side + perp * threat['urgency']
        cycle_number = int(self.current_time / cycle)
        ship_key = zlib.crc32(ship.ship_id.encode('utf-8'))
        jink_rng = random.Random(
            (self._initial_seed * 1_000_003) ^ (ship_key * 65_537) ^ cycle_number
        )
        noise_angle = jink_rng.gauss(0, math.radians(15))
        flip = jink_rng.random() < 0.5
        phi = jink_rng.uniform(0.0, 2.0 * math.pi)
        along = (weight <= 0.0 or side.magnitude <= 1e-9
                 or across / weight < math.sin(math.radians(EVADE_BURN_ALONG_LINE_DEG)))
        if along:
            u1 = self._perpendicular(line, Vector3D(0.0, 0.0, 1.0), Vector3D(0.0, 1.0, 0.0))
            u2 = line.cross(u1).normalized()
            side = u1 * math.cos(phi) + u2 * math.sin(phi)
        else:
            side = side.normalized()
            if flip:
                side = side * -1
            if abs(noise_angle) > 0.01:
                side = side.rotate_around_axis(line, noise_angle)
        return (line * math.cos(cone) + side * math.sin(cone)).normalized()

    def _swing_armour_aim(self, ship: ShipCombatState, line: Vector3D, cone: float,
                          mode: str) -> Optional[Vector3D]:
        """
        TANK / BRACE / PRESENT on a burning order: of the points of the swing
        cone - the burn line and EVADE_BURN_ARMOUR_AZIMUTHS points on its
        edge - the one whose attitude, as far as the hull can turn toward it
        before impact (_reachable_attitude), lets the least energy through
        the armour it shows the threat (_presentation_score: energy, then
        thickness). Only cone points: a hull off the cone turns toward the
        chosen one at full authority, it never holds an attitude off the
        cone. None when no cone point beats the burn line (nothing to gain:
        the swing keeps dodging instead).
        """
        ballistic, guided = getattr(self, '_evasion_threats', None) or ([], [])
        if mode == 'PRESENT':
            threats = [t for t in guided if t.get('terminal')] or list(guided)
            t_avail = min((t['t_go'] for t in threats if t['t_go'] != float('inf')),
                          default=GUIDED_TORPEDO_REACT_TIME_S)
        else:
            dangerous = [t for t in ballistic if t['miss_dist'] <= 500.0] or list(ballistic)
            threats = [{'rel_vel': t['rel_vel'],
                        'bearing': (t['rel_pos'].normalized() if t['rel_pos'].magnitude > 1e-9
                                    else t['rel_vel'].normalized() * -1),
                        'ke_gj': t['ke_gj']} for t in dangerous[:5]]
            t_avail = min((t['tca'] for t in dangerous[:5]), default=EVASION_TURN_ALLOWANCE_S)
        if not threats:
            return None
        # World-fixed azimuths: the candidates must not turn with the hull.
        u1 = self._perpendicular(line, Vector3D(0.0, 0.0, 1.0), Vector3D(0.0, 1.0, 0.0))
        u2 = line.cross(u1).normalized()
        candidates = [line]
        c, s = math.cos(cone), math.sin(cone)
        for k in range(EVADE_BURN_ARMOUR_AZIMUTHS):
            phi = 2.0 * math.pi * k / EVADE_BURN_ARMOUR_AZIMUTHS
            candidates.append((line * c + (u1 * math.cos(phi) + u2 * math.sin(phi)) * s).normalized())
        params = self._get_rotation_params(ship, True)
        reach_cache: dict = {}
        threat_cache: dict = {}
        best, best_score, line_score = line, None, None
        for cand in candidates:
            achieved = self._reachable_attitude(ship, cand, t_avail, engines_on=True,
                                                params=params, cache=reach_cache)
            # Energy through the armour, then the thickness shown; not the
            # arc-centring tie-break (_presentation_score's third term): the
            # cone keeps a burn-line threat PRESENT_ARC_MARGIN_DEG inside the
            # nose arc, and a swing for centring alone costs push.
            score = self._presentation_score(ship, achieved, threats, threat_cache)[:2]
            if line_score is None:
                line_score = score
            if best_score is None or score < best_score:
                best, best_score = cand, score
        if best_score == line_score:
            return None
        return best

    @staticmethod
    def _thrust_accel(ship: ShipCombatState) -> Vector3D:
        """Acceleration the ship's drive is producing right now (m/s^2)."""
        ks = ship.kinematic_state
        applied = getattr(ship, 'applied_throttle', 0.0) or 0.0
        if ks.mass_kg <= 0 or applied <= 0:
            return Vector3D(0.0, 0.0, 0.0)
        return ks.forward * (ks.thrust_n * applied / ks.mass_kg)

    def _turn_then_burn(self, ship: ShipCombatState, direction: Vector3D,
                        throttle: float, dt: float, evade: bool = False) -> float:
        """
        HEADING's attitude rule for a burn along ``direction``: outside
        HEADING_BURN_CONE_DEG turn on a token throttle (thrust vectoring),
        inside it burn at ``throttle``. Returns the throttle to apply.

        ``evade`` (a range keeper with the evade overlay, which burns at the
        noted throttle through the turn): feed-forward - the correction it
        notes while the nose is off the swing cone is sized by the share of
        the push that goes its way, throttle x cos(angle off), floored at
        EVADE_BURN_MIN_THROTTLE so it stays a burn the overlay turns on
        thrust vectoring (a 180 deg turn then pushes the wrong way at 10 %,
        not at the full correction). Pure, no state.
        """
        if throttle > 0:
            noted = throttle
            if evade:
                off = ship.forward.angle_to(direction)
                if off > math.radians(EVADE_BURN_CONE_DEG):
                    noted = throttle * max(0.0, math.cos(off))
                    if throttle >= EVADE_BURN_MIN_THROTTLE:
                        noted = max(EVADE_BURN_MIN_THROTTLE, noted)
            self._burn_note = (direction, noted)
        angle = ship.forward.angle_to(direction)
        if angle > math.radians(HEADING_BURN_CONE_DEG):
            self._rotate_ship_toward(ship, direction, dt, engines_on=True)
            return throttle * MANEUVER_TURN_THROTTLE
        self._rotate_ship_toward(ship, direction, dt, engines_on=True)
        return throttle

    @staticmethod
    def _keeps_range(ship: ShipCombatState) -> bool:
        """True when the ship is range keeping itself (or flying to an aim):
        its burn toward us is a CLOSE it will brake out of, not a charge."""
        maneuver = ship.current_maneuver
        return maneuver is not None and maneuver.steers_to_aim

    def _fly_range_keeping(self, ship: ShipCombatState, target: ShipCombatState,
                           maneuver: Maneuver, throttle: float, dt: float) -> float:
        """
        One tick of range keeping - INTERCEPT with standoff_m /
        arrival_closing_mps, or HOLD_RANGE - against a live ``target``
        (see _keep_range). Returns the throttle to apply.
        """
        if maneuver.maneuver_type == ManeuverType.HOLD_RANGE:
            if maneuver.hold_range_m is None:
                # Hold the range we are at (latched once; a renewed order
                # carries it over, see _carry_range_keeping).
                maneuver.hold_range_m = (target.position - ship.position).magnitude
            want = maneuver.hold_range_m
            end_speed = 0.0
        else:
            want = maneuver.standoff_m or 0.0
            end_speed = maneuver.arrival_closing_mps or 0.0
        return self._keep_range(ship, maneuver, target.position, target.velocity,
                                self._thrust_accel(target), want, self._keeps_range(target),
                                throttle=throttle, dt=dt, end_speed=end_speed)

    def _keep_range(self, ship: ShipCombatState, maneuver: Maneuver,
                    aim_pos: Vector3D, aim_vel: Vector3D, aim_acc: Vector3D,
                    want: float, mutual: bool, *, throttle: float, dt: float,
                    end_speed: float = 0.0) -> float:
        """
        One tick of range keeping to an aim (a ship's position, velocity and
        burn, or a fixed point): get to ``want`` metres from it and stay
        there. Steers the ship, latches the phase on the maneuver (see the
        RANGE_* constants) and returns the throttle to apply.

        One-dimensional along the line of sight: ``error`` is the range still
        to go (positive = too far), ``toward`` the speed at which the ship
        approaches the wanted range. The ship heads for the range (CLOSE in,
        OPEN out) no faster than it can still stop there, flips to ARRIVE once
        the flip plus the stopping distance at ``toward`` have used up the
        range still to go, and HOLDs the range once there (cancel closure,
        then a gentle drift back onto the range). The aim's own burn is
        planned around: a stop is planned on what is left of our deceleration
        after his burn toward us (``mutual``: he is range keeping too, so that
        burn is a CLOSE he will brake out of - see RANGE_MIN_PLAN_FRACTION);
        when nothing is left the ship matches his burn instead of closing.
        Pure kinematics, no RNG.
        """
        to_aim = aim_pos - ship.position
        rng = to_aim.magnitude
        los = to_aim * (1.0 / rng) if rng > 1.0 else ship.forward
        rel_v = ship.velocity - aim_vel
        closing = rel_v.dot(los)

        want = max(0.0, want)
        error = rng - want
        sign = 1.0 if error >= 0.0 else -1.0
        dist = abs(error)
        toward = closing * sign

        a_full = (ship.kinematic_state.max_acceleration_ms2()
                  * ship.get_effective_thrust_fraction())
        accel = a_full * throttle
        if accel <= 0.0:
            return 0.0
        # The aim's own burn along the line: push > 0 adds to our approach
        # speed (he charges), < 0 takes it off (he brakes too).
        target_acc = aim_acc
        push = -sign * target_acc.dot(los)
        # Deceleration we plan the stop on: a share of what our drive can make
        # against his charge. Only a range-keeping target gets the floor (his
        # CLOSE burn ends in a brake; planning on what is left would have two
        # ships closing to one standoff back away from each other).
        decel = RANGE_BRAKE_ACCEL_FRACTION * (accel - max(0.0, push))
        if mutual:
            decel = max(RANGE_MIN_PLAN_FRACTION * accel, decel)
        # He out-burns any stop we could plan: never close on him.
        outrun = decel <= 0.0
        # The arrival speed is a closing speed for the FIRST arrival only, and
        # never more than the overshoot past the standoff can still be stopped
        # from inside it (RANGE_ARRIVAL_ROOM_FRACTION): no fly-through.
        v_end = 0.0
        if sign > 0 and end_speed > 0.0 and not maneuver._range_arrived and not outrun:
            v_end = min(end_speed, max_arrival_speed_mps(
                RANGE_ARRIVAL_ROOM_FRACTION * want, decel))

        brake_dir = (rel_v * -1.0).normalized() if rel_v.magnitude > 1.0 else los * -sign
        margin = max(0.0, toward) * (RANGE_BRAKE_MARGIN_S + dt)
        # The fastest approach speed the flip from the current attitude plus
        # the planned deceleration can still stop at the wanted range.
        flip_s = self._estimate_turn_time(ship, ship.forward.angle_to(brake_dir),
                                          engines_on=True)
        # His charge keeps adding closure while we turn (flip_accel).
        cap = max_arrival_speed_mps(dist - margin, decel, flip_s, v_end, max(0.0, push))
        must_arrive = toward > v_end and toward >= cap

        move = 'CLOSE' if sign > 0 else 'OPEN'
        phase = maneuver._range_phase
        side = maneuver._range_side
        if phase is None:
            phase = 'HOLD' if dist <= RANGE_HOLD_ZONE_M else move
        if outrun:
            # No stop can be planned against his charge: match his burn and
            # cancel what closure we can (HOLD), buying time - closing first
            # would only build closure that cannot be braked away.
            phase = 'HOLD'
        elif phase in ('CLOSE', 'OPEN'):
            phase = move    # passed the wanted range: head back for it
            if dist <= RANGE_HOLD_ZONE_M and abs(closing) <= v_end + RANGE_ARRIVED_MPS:
                phase = 'HOLD'
            elif must_arrive:
                phase, side = 'ARRIVE', sign
        elif phase == 'ARRIVE':
            if side is None:
                side = sign
            if side != sign:
                # Crossed the wanted range while braking: not "arrived" -
                # keep braking until the overshoot is stopped (no longer
                # moving away from the range), then come back onto it.
                if toward >= -RANGE_ARRIVED_MPS:
                    phase = 'HOLD' if dist <= RANGE_HOLD_EXIT_M else move
            elif toward <= v_end + RANGE_ARRIVED_MPS:
                phase = 'HOLD' if dist <= RANGE_HOLD_EXIT_M else move
            elif dist > RANGE_HOLD_EXIT_M:
                # Fleeing target: re-close only well below the stoppable
                # speed (a full flip back costs time), never flip-flop.
                limit = max_arrival_speed_mps(
                    dist - margin, decel,
                    self._estimate_turn_time(ship, math.pi, engines_on=True), v_end,
                    max(0.0, push))
                if toward < RANGE_RECLOSE_FRACTION * limit:
                    phase = move
        elif phase == 'HOLD':
            if dist > RANGE_HOLD_EXIT_M:
                if must_arrive:
                    phase, side = 'ARRIVE', sign
                else:
                    phase = move
        if phase == 'HOLD' and dist <= RANGE_HOLD_EXIT_M:
            # On the range: the arrival speed is spent, re-approaches arrive
            # matched.
            maneuver._range_arrived = True
        maneuver._range_phase = phase
        maneuver._range_side = side if phase == 'ARRIVE' else None
        ship.execution_mode = phase

        if phase in ('CLOSE', 'OPEN'):
            # Head for the range at up to the stoppable speed, nulling any
            # sideways drift: burning straight at him while drifting sideways
            # turns into an orbit at the range where thrust equals v^2/r.
            dv = los * (sign * cap) - rel_v
            mag = dv.magnitude
            if mag < RANGE_HOLD_DEADBAND_MPS:
                return 0.0
            demand = mag / (a_full * RANGE_HOLD_VEL_TAU_S)
            return self._turn_then_burn(ship, dv * (1.0 / mag), min(throttle, demand), dt,
                                        evade=bool(maneuver.evade))

        if phase == 'ARRIVE':
            if side != sign:
                # Stopping an overshoot: everything against the relative
                # velocity.
                return self._turn_then_burn(ship, brake_dir, throttle, dt,
                                            evade=bool(maneuver.evade))
            # Constant-deceleration guidance: the deceleration that lands
            # exactly on the wanted range at the arrival speed, plus his
            # charge (or less his own braking - two ships braking toward one
            # standoff share the work instead of both braking in full and
            # crawling in); thrust against the relative velocity also kills
            # the lateral drift.
            need = max(0.0, required_decel_ms2(toward, dist, v_end) + push)
            axis_share = max(0.1, toward / max(rel_v.magnitude, 1.0))
            demand = need / (axis_share * a_full) if a_full > 0 else 1.0
            return self._turn_then_burn(ship, brake_dir, min(throttle, demand), dt,
                                        evade=bool(maneuver.evade))

        # HOLD: null the relative velocity (matching his burn), and drift
        # back onto the range when off it by more than the dead zone.
        off = max(0.0, dist - RANGE_HOLD_DEADZONE_M)
        speed = min(off / RANGE_HOLD_TAU_S, max_arrival_speed_mps(off, decel))
        wanted_rel_v = los * (sign * speed)
        dv = wanted_rel_v - rel_v
        if dv.magnitude < RANGE_HOLD_DEADBAND_MPS and target_acc.magnitude < 0.01 * a_full:
            return 0.0
        command = dv * (1.0 / RANGE_HOLD_VEL_TAU_S) + target_acc
        mag = command.magnitude
        if mag <= 1e-9:
            return 0.0
        return self._turn_then_burn(ship, command * (1.0 / mag), min(throttle, mag / a_full), dt,
                                    evade=bool(maneuver.evade))


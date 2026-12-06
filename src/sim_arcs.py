"""Weapon arc masking, turret traverse, roll-to-unmask planning, and trace fields."""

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


class _SimArcsMixin:
    # -------------------------------------------------------------------------
    # Weapon arcs and turret traverse (src/weapon_arcs.py)
    # -------------------------------------------------------------------------

    def _arcs_for(self, ship: ShipCombatState):
        """The ship's ShipArcs, attached on first use (hull class keyed)."""
        arcs = ship.arcs
        if arcs is None:
            arcs = ship.arcs = weapon_arcs.ShipArcs(
                self.hull_mounts.get(ship.ship_type), ship)
        return arcs

    def _arcs_begin_tick(self) -> None:
        """
        Body frame of every live hull from the start-of-step attitude. A hull
        that is out of the fight stands its mounts down (idle, any reported
        mask closed with its cause): a destroyed, dying or surrendered ship
        all of them, a crew-incapacitated one its guns (its PD is automatic
        and keeps working).
        """
        now = self.current_time
        for ship in self.ships.values():
            arcs = ship.arcs
            if ship.is_destroyed or ship.is_dying or ship.is_surrendered:
                if arcs is not None and arcs.mounts and not arcs.stood_down:
                    arcs.stood_down = True
                    cause = ('destroyed' if ship.is_destroyed else
                             'dying' if ship.is_dying else 'surrendered')
                    self._arcs_stand_down(ship, arcs.mounts, cause)
                if ship.is_destroyed:
                    continue
            elif ship.crew_incapacitated and arcs is not None and arcs.guns:
                self._arcs_stand_down(ship, arcs.guns.values(), 'crew_incapacitated')
            if arcs is None:
                arcs = self._arcs_for(ship)
            ks = ship.kinematic_state
            arcs.set_frame(ks.forward, ks.up, now)

    def _arcs_stand_down(self, ship: ShipCombatState, mounts, cause: str) -> None:
        """Idle the mounts; a mask that was reported gets its exit event."""
        for mount in mounts:
            if mount.masked_reported:
                self._log_event(SimulationEventType.MOUNT_MASKED, ship.ship_id, mount.target_id, {
                    'slot': mount.slot, 'kind': mount.kind, 'masked': False,
                    'duration_s': self.current_time - mount.masked_since, 'cause': cause,
                })
            mount.masked_since = None
            mount.masked_reported = False
            mount.fallback_id = None
            mount.idle()

    def _arcs_note_mask(self, ship: ShipCombatState, mount, state: int, reason: str) -> None:
        """
        mount_masked bookkeeping: one event when a mount has been masked for
        MOUNT_MASKED_REPORT_S with a target, one when it clears (with the
        masked duration).
        """
        if state == weapon_arcs.MASKED:
            now = self.current_time
            if mount.masked_since is None:
                mount.masked_since = now
            elif (not mount.masked_reported
                  and now - mount.masked_since >= weapon_arcs.MOUNT_MASKED_REPORT_S):
                mount.masked_reported = True
                self._log_event(SimulationEventType.MOUNT_MASKED, ship.ship_id, mount.target_id, {
                    'slot': mount.slot, 'kind': mount.kind, 'masked': True,
                    'reason': reason, 'since': mount.masked_since,
                })
        elif mount.masked_since is not None:
            if mount.masked_reported:
                self._log_event(SimulationEventType.MOUNT_MASKED, ship.ship_id, mount.target_id, {
                    'slot': mount.slot, 'kind': mount.kind, 'masked': False,
                    'duration_s': self.current_time - mount.masked_since,
                })
            mount.masked_since = None
            mount.masked_reported = False

    def _arcs_train_guns(self, ship: ShipCombatState, dt: float) -> None:
        """
        Train every gun mount of the ship on its target for this tick -
        whether or not the gun is ready to fire, so a battery tracks through
        its cooldown and pays a slew only when the target or the attitude
        actually changes.
        """
        arcs = ship.arcs
        if arcs is None or not arcs.guns:
            return
        weapons = ship.weapons
        orders = ship.weapons_orders
        primary = ship.primary_target_id
        # Turret mounts with the same target and muzzle velocity share one
        # lead direction (it depends on nothing else), computed once a tick.
        self._arcs_lead_cache = leads = {'ship': ship.ship_id, 'time': self.current_time}
        for slot, mount in arcs.guns.items():
            ws = weapons.get(slot)
            order = orders.get(slot)
            target_id = (order.target_id if order is not None else None) or primary
            target = self.get_ship(target_id) if target_id else None
            if (ws is None or not ws.is_operational or target is None
                    or target.is_destroyed or target.is_dying or target.is_surrendered):
                self._arcs_note_mask(ship, mount, weapon_arcs.IDLE, 'hull')
                mount.idle()
                continue
            if mount.stamp == self.current_time and mount.target_id != target_id:
                # retargeted for this tick by a fire_at (see _handle_fire_command)
                continue
            mount.fallback_id = None
            if (mount.kind == 'gun' and self._arcs_fallback_allowed(order)
                    and self._arcs_gun_masked_on(ship, ws, mount, target)):
                alt = self._arcs_fallback_target(ship, ws, mount, target)
                if alt is not None:
                    mount.fallback_id = alt.ship_id
                    target = alt
            self._arcs_train_gun(ship, ws, mount, target, dt)

    @staticmethod
    def _arcs_fallback_allowed(order) -> bool:
        """
        May a battery whose target its own hull masks engage another enemy?
        Yes when the order leaves the target free: no order, an order without
        its own target_id (the battery follows the ship's primary target) or
        FREE_FIRE ("any valid target"). No for an order that names its own
        target_id (a commander's single-target order stays binding) and for
        HOLD_FIRE. The battery returns to the assigned target the tick the
        mount bears on it again.
        """
        if order is None:
            return True
        if order.command == WeaponsCommand.HOLD_FIRE:
            return False
        return order.target_id is None or order.command == WeaponsCommand.FREE_FIRE

    def _arcs_train_gun(self, ship: ShipCombatState, weapon_state: 'WeaponState',
                        mount, target: ShipCombatState, dt: float) -> int:
        """
        Slew one gun mount toward the lead direction on ``target`` and return
        its state. The wanted direction is the very direction the round would
        leave in (WeaponState.calculate_fire_direction with the engine's
        target-acceleration estimate); nothing here changes it. Idempotent
        within a tick for the same target.

        Spinal mounts keep their analytic gimbal rule (pivot_range_deg): that
        rule is the gate, the mount only mirrors it (ON_TARGET inside the
        gimbal, MASKED outside) so recordings and commanders see one model.
        """
        now = self.current_time
        target_id = target.ship_id
        if mount.stamp == now and mount.target_id == target_id:
            return mount.state
        # A mount slews at most once per tick: a second, different target in
        # the same tick (a fire_at at another ship, or the order target after
        # a fire_at) is checked against where the mount already points.
        moved = mount.stamp == now
        fire_dir = self._arcs_gun_lead(ship, weapon_state, mount, target)
        arcs = ship.arcs
        mount.target_id = target_id
        mount.stamp = now
        if mount.kind == 'spinal':
            if fire_dir is None:
                mount.state = state = weapon_arcs.MASKED
                mount.has_want = False
            else:
                mount.ax, mount.ay, mount.az = arcs.to_body(fire_dir.x, fire_dir.y, fire_dir.z)
                mount.state = state = weapon_arcs.ON_TARGET
            self._arcs_note_mask(ship, mount, state, 'gimbal')
            return state
        if fire_dir is None:
            # No intercept solution: track the line of sight.
            fire_dir = (target.position - ship.position).normalized()
        bx, by, bz = arcs.to_body(fire_dir.x, fire_dir.y, fire_dir.z)
        state = mount.check(bx, by, bz) if moved else mount.train(bx, by, bz, dt)
        self._arcs_note_mask(ship, mount, state, 'hull')
        return state

    def _arcs_gun_lead(self, ship: ShipCombatState, weapon_state: 'WeaponState',
                       mount, target: ShipCombatState):
        """World lead direction of a gun mount on ``target`` (None: no
        intercept), shared by same-calibre turret mounts within a tick."""
        now = self.current_time
        target_id = target.ship_id
        leads = self._arcs_lead_cache
        key = None
        fire_dir = False
        if (mount.kind == 'gun' and leads.get('ship') == ship.ship_id
                and leads.get('time') == now):
            key = (target_id, weapon_state.weapon.muzzle_velocity_kps,
                   weapon_state.weapon.pivot_range_deg)
            fire_dir = leads.get(key, False)
        if fire_dir is False:
            saved_aim = weapon_state.current_aim_direction
            fire_dir = weapon_state.calculate_fire_direction(
                ship_forward=ship.forward,
                ship_velocity=ship.velocity,
                target_position=target.position,
                target_velocity=target.velocity,
                shooter_position=ship.position,
                target_acceleration=self._estimate_target_acceleration(target),
            )
            weapon_state.current_aim_direction = saved_aim
            if key is not None:
                leads[key] = fire_dir
        return fire_dir

    def _arcs_gun_masked_on(self, ship: ShipCombatState, ws: 'WeaponState', mount,
                            target: ShipCombatState) -> bool:
        """True when the turret mount's own hull masks its lead on ``target``."""
        fire_dir = self._arcs_gun_lead(ship, ws, mount, target)
        if fire_dir is None:
            fire_dir = (target.position - ship.position).normalized()
        return bool(mount.mask[weapon_arcs.cell_index(
            *ship.arcs.to_body(fire_dir.x, fire_dir.y, fire_dir.z))])

    def _arcs_fallback_target(self, ship: ShipCombatState, ws: 'WeaponState', mount,
                              assigned: ShipCombatState) -> Optional[ShipCombatState]:
        """
        The enemy a turret battery engages while its own hull masks the
        assigned target: of the live enemies in
        weapon range and arc that the mount BEARS on, the one fire control
        ranks first - highest P(hit) (gun_firing_solution, the number the
        FireControlSystem ranks by), then nearest, then ship id. None when
        nothing bears. Snapshot-only, no RNG.
        """
        best = None
        best_key = None
        own = ship.position
        range_m = ws.weapon.range_km * 1000.0
        for enemy in self.get_enemy_ships(ship.ship_id):
            if enemy is assigned:
                continue
            rel = enemy.position - own
            dist = rel.magnitude
            if dist <= 0.0 or dist > range_m:
                continue
            if not ws.is_target_in_arc(ship.forward, rel.normalized()):
                continue
            if self._arcs_gun_masked_on(ship, ws, mount, enemy):
                continue
            solution = self.gun_firing_solution(ship, enemy, ws)
            if not solution.can_fire:
                continue
            key = (-solution.hit_probability, dist, enemy.ship_id)
            if best_key is None or key < best_key:
                best, best_key = enemy, key
        return best

    def _arcs_pd_cell(self, ship: ShipCombatState, arcs, target_info: dict) -> int:
        """Mask cell of the line of sight to a PD target (memoised per list)."""
        cell = target_info.get('_cell')
        if cell is None:
            cell = target_info['_cell'] = weapon_arcs.cell_index(
                *self._arcs_pd_dir(ship, arcs, target_info))
        return cell

    def _arcs_pd_dir(self, ship: ShipCombatState, arcs, target_info: dict):
        """Body-frame line of sight from the ship to a PD target (memoised)."""
        body = target_info.get('_body')
        if body is None:
            obj = target_info['target']
            pos = (obj.torpedo.position if target_info['target_type'] == 'torpedo'
                   else obj.projectile.position)
            own = ship.position
            dx, dy, dz = pos.x - own.x, pos.y - own.y, pos.z - own.z
            n = math.sqrt(dx * dx + dy * dy + dz * dz)
            if n <= 0.0:
                body = (1.0, 0.0, 0.0)
            else:
                body = arcs.to_body(dx / n, dy / n, dz / n)
            target_info['_body'] = body
        return body

    def _arcs_pd_pretrain(self, ship: ShipCombatState, arcs, pd, mount,
                          targets: list, dt: float) -> None:
        """
        A turret without an assignment this tick (cooling down, nothing in
        its envelope) tracks the most urgent target it can bear on; with no
        such target it tracks the most urgent one to the edge of its arc.
        """
        if not targets or not pd.is_operational:
            self._arcs_note_mask(ship, mount, weapon_arcs.IDLE, 'hull')
            mount.idle()
            return
        chosen = None
        mask = mount.mask
        for info in targets:
            cell = info.get('_cell')
            if cell is None:
                cell = self._arcs_pd_cell(ship, arcs, info)
            if not mask[cell]:
                chosen = info
                break
        if chosen is None:
            chosen = targets[0]
        body = self._arcs_pd_dir(ship, arcs, chosen)
        state = mount.train(body[0], body[1], body[2], dt)
        mount.target_id = chosen['target_id']
        # Only a masked target inside the envelope is worth reporting.
        in_reach = pd.laser.is_in_range(chosen['distance_km'])
        self._arcs_note_mask(
            ship, mount, state if (in_reach or state != weapon_arcs.MASKED) else weapon_arcs.IDLE,
            'hull')

    def _arcs_roll_params(self, ship: ShipCombatState) -> tuple[float, float]:
        """Roll acceleration and rate cap (rad/s^2, rad/s) from the RCS authority."""
        accel, max_rate = self._get_rotation_params(ship, False)
        k = weapon_arcs.ROLL_RCS_AUTHORITY_FACTOR
        return accel * k, max_rate * k

    def _arcs_roll_inputs(self, ship: ShipCombatState, arcs):
        """
        What the roll is chosen for: body-frame lines of sight to the hostile
        live torpedoes near the ship, each with its time to impact at the
        present closing speed (inf when it is not closing), with the
        operational PD mounts; and the wanted directions of the trainable gun
        mounts that have a target (with their energy per round as weight).
        """
        torps = []
        pd_mounts = [pd.mount for pd in ship.point_defense
                     if pd.is_operational and pd.mount is not None]
        if pd_mounts and self.torpedoes:
            horizon_m = (weapon_arcs.ROLL_PD_HORIZON_ENVELOPES * 1000.0
                         * max(pd.laser.range_km for pd in ship.point_defense))
            own = ship.position
            ox, oy, oz = own.x, own.y, own.z
            vel = ship.velocity
            faction = ship.faction
            for flight in self.torpedoes:
                if flight.is_disabled or flight.torpedo.in_launch_sequence:
                    continue
                source = self.get_ship(flight.source_ship_id)
                if source is not None and source.faction == faction:
                    continue
                pos = flight.torpedo.position
                dx, dy, dz = pos.x - ox, pos.y - oy, pos.z - oz
                n = math.sqrt(dx * dx + dy * dy + dz * dz)
                if 0.0 < n <= horizon_m:
                    tv = flight.torpedo.velocity
                    ux, uy, uz = dx / n, dy / n, dz / n
                    closing = -(ux * (tv.x - vel.x) + uy * (tv.y - vel.y) + uz * (tv.z - vel.z))
                    t_hit = n / closing if closing > 0.0 else math.inf
                    bx, by, bz = arcs.to_body(ux, uy, uz)
                    torps.append((bx, by, bz, t_hit))
        guns = []
        for slot, mount in arcs.guns.items():
            if mount.kind != 'gun' or not mount.has_want or mount.state == weapon_arcs.IDLE:
                continue
            ws = ship.weapons.get(slot)
            if ws is None or not ws.is_operational or ws.ammo_remaining <= 0:
                continue
            guns.append((mount, ws.weapon.kinetic_energy_gj))
        return torps, pd_mounts, guns

    @staticmethod
    def _arcs_roll_score(phi: float, torps, pd_mounts, guns,
                         reach_s: float = 0.0) -> tuple[int, float]:
        """
        (PD turret-on-torpedo pairs, gun energy bearing) after rolling phi
        more - summed over phi and phi +/- ROLL_MARGIN_DEG, so a roll that
        leaves a target on the very edge of an arc scores a third of one that
        holds it with margin (targets in the battle plane sit exactly on the
        horizon of an unrolled dorsal or ventral mount). A torpedo that
        impacts before the hull can complete the roll (``reach_s``, seconds)
        scores nothing for it: that attitude is no defence against it.
        """
        cell_index = weapon_arcs.cell_index
        pairs = 0
        energy = 0.0
        for offset in weapon_arcs.ROLL_MARGIN_SAMPLES_RAD:
            c, s = math.cos(phi + offset), math.sin(phi + offset)
            for bx, by, bz, t_hit in torps:
                if t_hit < reach_s:
                    continue
                cell = cell_index(bx, by * c + bz * s, bz * c - by * s)
                for mount in pd_mounts:
                    if not mount.mask[cell]:
                        pairs += 1
            for mount, weight in guns:
                by, bz = mount.wy, mount.wz
                if not mount.mask[cell_index(mount.wx, by * c + bz * s, bz * c - by * s)]:
                    energy += weight
        return pairs, energy

    def _arcs_plan_roll(self, ship: ShipCombatState, arcs) -> None:
        """
        Choose the roll goal: the roll that puts the most PD turrets onto
        inbound torpedoes first, and with that settled the most gun energy
        onto the gun target. The smallest roll wins ties; the standing goal
        is kept unless a candidate is better by one whole turret-torpedo pair
        (ROLL_PD_HYSTERESIS_SAMPLES) or by ROLL_GUN_HYSTERESIS_FRACTION of the
        hull's trainable gun energy, and it stands at least ROLL_GOAL_COMMIT_S
        (a gun-only change also waits out the standing goal's planned roll
        time, goal_eta).
        Every attitude is scored by what it defends once the hull has rolled
        there (weapon_arcs.roll_time_s from rest): a goal the hull cannot
        reach before a torpedo impacts earns nothing against that torpedo, so
        it never displaces one it can reach.
        """
        now = self.current_time
        held_s = math.inf if arcs.goal_since is None else now - arcs.goal_since
        if held_s < weapon_arcs.ROLL_GOAL_COMMIT_S - 1e-9:
            return
        torps, pd_mounts, guns = self._arcs_roll_inputs(ship, arcs)
        if not torps and not guns:
            return
        score = self._arcs_roll_score
        accel, max_rate = self._arcs_roll_params(ship)
        roll_time = weapon_arcs.roll_time_s
        standing_phi = arcs.roll_goal - arcs.roll
        standing = score(standing_phi, torps, pd_mounts, guns,
                         roll_time(standing_phi, accel, max_rate) if torps else 0.0)
        step = math.radians(weapon_arcs.ROLL_CANDIDATE_STEP_DEG)
        n = int(round(math.pi / step))
        best_phi, best = 0.0, score(0.0, torps, pd_mounts, guns)
        for k in range(1, n + 1):
            for phi in ((k * step, -k * step) if k < n else (k * step,)):
                cand = score(phi, torps, pd_mounts, guns,
                             roll_time(phi, accel, max_rate) if torps else 0.0)
                if cand[0] > best[0] or (cand[0] == best[0] and cand[1] > best[1] + 1e-9):
                    best_phi, best = phi, cand
        samples = len(weapon_arcs.ROLL_MARGIN_SAMPLES_RAD)
        margin = weapon_arcs.ROLL_GUN_HYSTERESIS_FRACTION * samples * sum(w for _, w in guns)
        pd_gain = best[0] >= standing[0] + weapon_arcs.ROLL_PD_HYSTERESIS_SAMPLES
        gun_gain = (best[0] >= standing[0] and best[1] > standing[1] + margin + 1e-9
                    and held_s >= arcs.goal_eta - 1e-9)
        if pd_gain or gun_gain:
            arcs.roll_goal = arcs.roll + best_phi
            arcs.goal_since = now
            arcs.goal_eta = roll_time(best_phi, accel, max_rate)

    def settle_arcs(self) -> None:
        """
        Initial condition of an engagement: every hull is already rolled for
        its first targets and its mounts are trained on them, as after the
        minutes of approach that precede a battle. step() does this once, at
        the first decision point that names targets (t = 0 in a scripted
        scenario; the first 30 s checkpoint in a runner battle, whose t = 0
        decision names none) while nothing has been fired yet; a scripted
        scenario that hands out targets later may call it itself. Never used
        to move a mount or a hull once the shooting has started: after it,
        every designation - a mount's first included - slews at its rate.
        """
        if not self.weapon_arcs:
            return
        self._arcs_settled = True
        self._arcs_begin_tick()
        now = self.current_time
        for ship in self.ships.values():
            arcs = ship.arcs
            if (arcs is None or not arcs.mounts or ship.is_destroyed or ship.is_dying
                    or ship.is_surrendered):
                continue
            self._arcs_train_guns(ship, 0.0)
            if self.roll_to_unmask:
                self._arcs_plan_roll(ship, arcs)
                arcs.roll = arcs.roll_goal
                arcs.roll_rate = 0.0
                arcs.goal_since = None      # settled: the first in-battle re-plan is free
            ks = ship.kinematic_state
            arcs.set_frame(ks.forward, ks.up, now)
            # train again in the settled (rolled) attitude
            for mount in arcs.mounts:
                mount.trained = False
                mount.stamp = -1.0
            self._arcs_train_guns(ship, 0.0)
            for mount in arcs.mounts:
                mount.stamp = -1.0
                mount.state = weapon_arcs.IDLE
                mount.masked_since = None
                mount.masked_reported = False

    def _arcs_ready_to_settle(self) -> bool:
        """
        Some live hull has a target and no gun round has left yet. (Torpedoes
        do not count: a torpedo boat's t = 0 launch is minutes from anyone,
        and the guns are what the settled attitude is for.)
        """
        if self.projectiles:
            return False
        named = False
        for ship in self.ships.values():
            if any(ws.shots_fired for ws in ship.weapons.values()
                   if ws.mount is not None and ws.mount.kind in ('gun', 'spinal')):
                return False
            if ship.is_destroyed or ship.is_dying or ship.is_surrendered:
                continue
            if ship.primary_target_id or any(
                    o.target_id for o in ship.weapons_orders.values()):
                named = True
        return named

    def _arcs_update_rolls(self, dt: float) -> None:
        """
        Roll to unmask. Each live hull re-plans its roll goal on the
        ROLL_REPLAN_INTERVAL_S lattice and rolls toward it about its thrust
        axis with a bang-bang controller on the RCS roll authority. Roll is
        hull attitude only: it never changes forward, the navigation up
        evasion steers by, or anything else that moves a ship.
        """
        now = self.current_time
        replan = (now % weapon_arcs.ROLL_REPLAN_INTERVAL_S) < dt * 0.5
        for ship in self.ships.values():
            arcs = ship.arcs
            if (arcs is None or not arcs.mounts or ship.is_destroyed or ship.is_dying
                    or ship.is_surrendered or ship.crew_incapacitated):
                continue
            if replan:
                self._arcs_plan_roll(ship, arcs)
            err = arcs.roll_goal - arcs.roll
            rate = arcs.roll_rate
            if err == 0.0 and rate == 0.0:
                continue
            accel, max_rate = self._arcs_roll_params(ship)
            # Rate profile that can always stop on the goal: the rate changes
            # by at most a dt per tick and is held under the largest rate
            # from which braking a dt per tick still stops within |err|
            # (v^2 / 2a + v dt / 2 <= |err|, the discrete-time stopping distance).
            half = 0.5 * accel * dt
            wanted = min(max_rate, math.sqrt(half * half + 2.0 * accel * abs(err)) - half)
            if err < 0.0:
                wanted = -wanted
            limit = accel * dt
            change = wanted - rate
            rate += limit if change > limit else (-limit if change < -limit else change)
            travel = rate * dt
            # Arrive only when the remaining rate can be braked within this
            # tick; a hull whose goal has just moved close in front of it
            # overshoots and comes back instead of stopping dead.
            if abs(rate) <= 2.0 * limit and ((err - travel) * err <= 0.0
                                             or abs(err) <= limit * dt):
                arcs.roll = arcs.roll_goal
                arcs.roll_rate = 0.0
            else:
                arcs.roll += travel
                arcs.roll_rate = rate

    def arcs_trace_fields(self, ship: ShipCombatState) -> dict:
        """
        Trace-frame fields of the weapon arcs: the hull's 'up' (unit vector,
        body z in world coordinates, roll included) and 'tur', per mount in
        hull_mounts order [az_deg, el_deg, state]. Empty when arcs are off.
        """
        if not self.weapon_arcs:
            return {}
        # A replay can open with a salvo before the first simulation tick.
        # Record the hull attitude even before the mount states exist.
        arcs = ship.arcs or weapon_arcs.ShipArcs(None, ship)
        ks = ship.kinematic_state
        arcs.set_frame(ks.forward, ks.up, self.current_time)
        out = {'up': [round(arcs.ux, 4), round(arcs.uy, 4), round(arcs.uz, 4)]}
        if arcs.mounts:
            out['tur'] = arcs.trace()
        return out


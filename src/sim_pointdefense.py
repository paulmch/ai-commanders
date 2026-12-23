"""Fleet-coordinated point defense targeting, continuous dwell, and ablation recoil."""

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
        PD_ABLATION_EXHAUST_VELOCITY_MS, TORPEDO_FAULT_KICK_MAX_MS,
        TORPEDO_FAULT_KICK_DRY_MAX_MS, TORPEDO_TANK_BREACH_J,
        TORPEDO_TANK_VENT_SHARE, TORPEDO_TANK_VENT_VELOCITY_MS,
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
        PD_ABLATION_EXHAUST_VELOCITY_MS, TORPEDO_FAULT_KICK_MAX_MS,
        TORPEDO_FAULT_KICK_DRY_MAX_MS, TORPEDO_TANK_BREACH_J,
        TORPEDO_TANK_VENT_SHARE, TORPEDO_TANK_VENT_VELOCITY_MS,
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


class _SimPointDefenseMixin:
    # -------------------------------------------------------------------------
    # Point Defense Update - Smart Targeting System
    # -------------------------------------------------------------------------

    # Target type priorities (lower = higher priority)
    # PD target priorities (lower = engaged first). Torpedoes strictly outrank
    # kinetic slugs: a torpedo dies at the 25 MJ seeker threshold, while a slug
    # must be PHYSICALLY vaporised (60 MJ/kg tungsten: 600 MJ for even the
    # 10 kg light-coilgun round, 3 GJ for a 50 kg heavy slug) - 12x to ~800x
    # more energy than a seeker kill. Burning dwell on a slug while any
    # torpedo is in the envelope is therefore near-useless by construction.
    # Among torpedoes, ones that can still be killed before impact (given the
    # friendly turrets in range - see _build_pd_target_list) outrank ones that
    # are already unkillable in the remaining time.
    PD_PRIORITY_TORPEDO_SAVABLE_SELF = 1   # Savable torpedo threatening us
    PD_PRIORITY_TORPEDO_SAVABLE_ALLY = 2   # Savable torpedo threatening an ally
    PD_PRIORITY_TORPEDO_BLIND = 2.5        # Blinded round still on a collision course
    PD_PRIORITY_TORPEDO_UNSAVABLE = 3      # Torpedo that cannot be stopped in time
    PD_PRIORITY_SLUG_INTERCEPT = 4         # Slug on collision course with us
    PD_PRIORITY_SLUG_ALLY = 5              # Slug headed for an allied ship

    # A round that can no longer steer (blinded, or its tank is dry) is a target
    # until it is sure to miss: while its straight course passes this close to a
    # friendly hull (centre to line, m). Recoil and a breached tank can still
    # push it clear.
    PD_BALLISTIC_MISS_M = 200.0

    def _update_point_defense(self, dt: float) -> None:
        """
        Update all point defense systems with fleet-wide coordinated targeting.

        Each ship's turrets dwell continuously on assigned targets (see
        _pd_emit_beam): a burst discharges the turret capacitor into a beam
        reservoir which is emitted at laser power over the following ticks,
        so delivered energy integrates intensity over the (closing) range
        profile instead of arriving in fixed-value lumps.

        Fleet coordination: ships of the same faction share PD assignments per
        tick instead of every hull independently piling all turrets onto the
        first torpedo in a wave. Pass 1 covers savable live torpedoes across
        the salvo (closest/highest-coupling bearing turrets first); Pass 2
        stays on blinded torpedoes until their course misses every friendly
        hull (ablation deflection, tank breach, thermal breakup); Pass 3 piles
        leftover turrets onto live torpedoes (savable first, then unsavable);
        Pass 4 assigns remaining turrets on ships with no live torpedo in envelope to
        incoming slugs.
        """
        by_faction: dict[str, list[ShipCombatState]] = {}
        for ship in self.ships.values():
            if (ship.is_destroyed or ship.is_dying or ship.is_surrendered
                    or not ship.point_defense):
                ship.pd_power_draw_gw = 0.0
                continue
            for pd in ship.point_defense:
                pd.update(dt)
            ship.pd_power_draw_gw = 0.0
            by_faction.setdefault(ship.faction, []).append(ship)

        for faction_ships in by_faction.values():
            targets_by_ship: dict[str, list[dict]] = {
                ship.ship_id: self._build_pd_target_list(ship)
                for ship in faction_ships
            }
            assignments_by_ship = self._coordinate_fleet_pd(
                faction_ships, targets_by_ship, dt
            )
            for ship in faction_ships:
                targets = targets_by_ship[ship.ship_id]
                turret_assignments = assignments_by_ship[ship.ship_id]
                arcs = ship.arcs if self.weapon_arcs else None
                for pd, target_info in turret_assignments:
                    mount = pd.mount if arcs is not None else None
                    if target_info is None:
                        if mount is not None:
                            self._arcs_pd_pretrain(ship, arcs, pd, mount, targets, dt)
                        continue
                    if mount is not None:
                        bx, by, bz = self._arcs_pd_dir(ship, arcs, target_info)
                        state = mount.train(bx, by, bz, dt)
                        mount.target_id = target_info['target_id']
                        self._arcs_note_mask(ship, mount, state, 'hull')
                        if state != weapon_arcs.ON_TARGET:
                            continue
                    self._pd_execute_engagement(ship, pd, target_info, dt)

    def _coordinate_fleet_pd(
        self,
        faction_ships: list[ShipCombatState],
        targets_by_ship: dict[str, list[dict]],
        dt: float,
    ) -> dict[str, list[tuple[PDLaserState, Optional[dict]]]]:
        """
        Coordinate PD turret assignments across all operational ships of one
        faction so multi-ship escort screens distribute fire across a torpedo
        salvo rather than piling every ship's turrets onto one round.
        """
        if len(faction_ships) == 1:
            ship = faction_ships[0]
            return {
                ship.ship_id: self._coordinate_pd_turrets(
                    ship, targets_by_ship[ship.ship_id], dt
                )
            }

        # Map each (ship_id, pd_idx) -> chosen target_info (or None)
        assigned: dict[tuple[str, int], Optional[dict]] = {}
        avail_turrets: list[tuple[int, ShipCombatState, int, PDLaserState]] = []
        ship_reaches: dict[str, Any] = {}
        ship_target_map: dict[str, dict[str, dict]] = {}
        ship_has_live_torp_in_env: dict[str, bool] = {}

        for s_idx, ship in enumerate(faction_ships):
            targets = targets_by_ship[ship.ship_id]
            for t in targets:
                t['turrets_needed'] = self._estimate_turrets_needed(ship, t, dt)
            ship_target_map[ship.ship_id] = {t['target_id']: t for t in targets}
            own_env_km = max(
                (pd.laser.range_km for pd in ship.point_defense if pd.is_operational),
                default=0.0,
            )
            ship_has_live_torp_in_env[ship.ship_id] = any(
                t['target_type'] == 'torpedo'
                and not t.get('is_blind', False)
                and t['distance_km'] <= own_env_km
                for t in targets
            )
            arcs = ship.arcs if self.weapon_arcs else None
            if arcs is not None and arcs.mounts:
                pd_cell = self._arcs_pd_cell

                def _make_reaches(sh, ar):
                    def _reaches(pd, info) -> bool:
                        if not pd.laser.is_in_range(info['distance_km']):
                            return False
                        mount = pd.mount
                        if mount is None:
                            return True
                        cell = info.get('_cell')
                        if cell is None:
                            cell = pd_cell(sh, ar, info)
                        return not mount.mask[cell]
                    return _reaches

                ship_reaches[ship.ship_id] = _make_reaches(ship, arcs)
            else:
                ship_reaches[ship.ship_id] = (
                    lambda pd, info: pd.laser.is_in_range(info['distance_km'])
                )

            for pd_idx, pd in enumerate(ship.point_defense):
                if pd.can_dwell():
                    avail_turrets.append((s_idx, ship, pd_idx, pd))

        # Collect unique torpedoes seen by the faction (preserve enemy torpedo order
        # for symmetry-safe deterministic tie-breaking).
        torp_order: dict[str, int] = {
            tf.torpedo_id: idx for idx, tf in enumerate(self.torpedoes)
        }
        live_savable: dict[str, dict] = {}
        live_unsavable: dict[str, dict] = {}
        blind_torps: dict[str, dict] = {}

        for ship in faction_ships:
            for t in targets_by_ship[ship.ship_id]:
                if t['target_type'] != 'torpedo':
                    continue
                tid = t['target_id']
                if t.get('is_blind', False):
                    cur = blind_torps.get(tid)
                    if cur is None or t['time_to_impact'] < cur['time_to_impact']:
                        blind_torps[tid] = {
                            'target_id': tid,
                            'time_to_impact': t['time_to_impact'],
                            'min_dist_km': t['distance_km'],
                            'order': torp_order.get(tid, 10 ** 6),
                        }
                    else:
                        cur['min_dist_km'] = min(cur['min_dist_km'], t['distance_km'])
                    continue
                bucket = live_savable if t.get('savable', False) else live_unsavable
                cur = bucket.get(tid)
                if cur is None:
                    bucket[tid] = {
                        'target_id': tid,
                        'time_to_impact': t['time_to_impact'],
                        'min_dist_km': t['distance_km'],
                        'turrets_needed': t.get('turrets_needed_kill', 1),
                        'heat_to_kill': t.get('heat_to_kill', 0.0),
                        'order': torp_order.get(tid, 10 ** 6),
                    }
                else:
                    cur['time_to_impact'] = min(cur['time_to_impact'], t['time_to_impact'])
                    cur['min_dist_km'] = min(cur['min_dist_km'], t['distance_km'])
                    # Take the minimum turret count among ships that can see it
                    # (closest escort sets the best coupling rate).
                    cur['turrets_needed'] = min(
                        cur['turrets_needed'], t.get('turrets_needed_kill', 1)
                    )
        # If any ship considers a live torpedo savable, remove from unsavable.
        for tid in live_savable:
            live_unsavable.pop(tid, None)

        used_turrets: set[tuple[str, int]] = set()
        fleet_assigned_count: dict[str, int] = {}

        def _reachable_unassigned(tid: str) -> list[tuple[float, int, int, ShipCombatState, PDLaserState, dict]]:
            cands = []
            for s_idx, ship, pd_idx, pd in avail_turrets:
                key = (ship.ship_id, pd_idx)
                if key in used_turrets:
                    continue
                t_info = ship_target_map[ship.ship_id].get(tid)
                if t_info is None:
                    continue
                if ship_reaches[ship.ship_id](pd, t_info):
                    cands.append((t_info['distance_km'], s_idx, pd_idx, ship, pd, t_info))
            cands.sort(key=lambda c: (round(c[0], 6), c[1], c[2]))
            return cands

        # Pass 1: Focus-fire savable live torpedoes across the fleet. Within
        # each arrival wave (~6 s time-to-impact bucket), finish the round
        # closest to the 25 MJ seeker-kill threshold first so the fleet never
        # thrashes between equal-ETA rounds in a salvo and blinds each one as
        # early as possible. Only stop assigning turrets to a torpedo on the
        # tick that finishes its remaining seeker-kill heat so excess beams
        # roll immediately onto the next round without overkill waste.
        savable_sorted = sorted(
            live_savable.values(),
            key=lambda x: (
                int(x['time_to_impact'] // 6.0) if math.isfinite(x['time_to_impact']) else 10 ** 6,
                round(x['heat_to_kill'], 1),
                round(x['time_to_impact'], 6),
                round(x['min_dist_km'], 6),
                x['order'],
            ),
        )
        for meta in savable_sorted:
            tid = meta['target_id']
            cands = _reachable_unassigned(tid)
            if not cands:
                continue
            heat_rem = meta['heat_to_kill']
            tick_heat_accum = 0.0
            for dist_km, _s_idx, pd_idx, ship, pd, t_info in cands:
                if heat_rem > 0 and tick_heat_accum >= heat_rem * 1.05:
                    break
                key = (ship.ship_id, pd_idx)
                assigned[key] = t_info
                used_turrets.add(key)
                fleet_assigned_count[tid] = fleet_assigned_count.get(tid, 0) + 1
                t_info['turrets_assigned'] += 1
                tick_heat_accum += (
                    pd.laser.power_w * dt
                    * dwell_coupling_fraction(
                        dist_km, TORPEDO_CROSS_SECTION_M2,
                        pd.laser.aperture_m, pd.laser.wavelength_m,
                    )
                    * PD_ABSORPTIVITY
                )

        # Pass 2: a blinded round keeps drawing fire until its course misses every
        # friendly hull (_ballistic_round_eta_s), the soonest first. Ahead of the
        # pile-on below: these turrets are surplus to what the live rounds that can
        # still be stopped need. Giving a blinded round equal rank instead let more
        # live ones through (docs/torpedo-balance.md).
        blind_sorted = sorted(blind_torps.values(), key=lambda x: (
            round(x['time_to_impact'], 6), round(x['min_dist_km'], 6), x['order']))
        for _s_idx, ship, pd_idx, pd in avail_turrets if blind_sorted else ():
            key = (ship.ship_id, pd_idx)
            if key in used_turrets:
                continue
            for meta in blind_sorted:
                t_info = ship_target_map[ship.ship_id].get(meta['target_id'])
                if t_info is not None and ship_reaches[ship.ship_id](pd, t_info):
                    assigned[key] = t_info
                    used_turrets.add(key)
                    t_info['turrets_assigned'] += 1
                    break

        # Pass 3: Pile leftover turrets onto live torpedoes (savable first,
        # round-robin; then unsavable only if no savable torpedo is reachable
        # by that turret). This accelerates blinding for earlier deflection and
        # ensures single-torpedo scenarios still get full fleet concentration.
        unsavable_sorted = sorted(
            live_unsavable.values(),
            key=lambda x: (round(x['time_to_impact'], 6), round(x['min_dist_km'], 6), x['order']),
        )
        for pool in (savable_sorted, unsavable_sorted):
            if not pool:
                continue
            cycle = 0
            for _s_idx, ship, pd_idx, pd in avail_turrets:
                key = (ship.ship_id, pd_idx)
                if key in used_turrets:
                    continue
                for offset in range(len(pool)):
                    tid = pool[(cycle + offset) % len(pool)]['target_id']
                    t_info = ship_target_map[ship.ship_id].get(tid)
                    if t_info is not None and ship_reaches[ship.ship_id](pd, t_info):
                        assigned[key] = t_info
                        used_turrets.add(key)
                        t_info['turrets_assigned'] += 1
                        cycle += offset + 1
                        break

        # Pass 4: Slugs (per ship, only when that ship has no live torpedo in
        # its envelope).
        for _s_idx, ship, pd_idx, pd in avail_turrets:
            key = (ship.ship_id, pd_idx)
            if key in used_turrets or ship_has_live_torp_in_env[ship.ship_id]:
                continue
            for t_info in targets_by_ship[ship.ship_id]:
                if t_info['target_type'] != 'projectile':
                    continue
                if ship_reaches[ship.ship_id](pd, t_info):
                    assigned[key] = t_info
                    used_turrets.add(key)
                    t_info['turrets_assigned'] += 1
                    break

        out: dict[str, list[tuple[PDLaserState, Optional[dict]]]] = {}
        for ship in faction_ships:
            ship_list: list[tuple[PDLaserState, Optional[dict]]] = []
            for pd_idx, pd in enumerate(ship.point_defense):
                ship_list.append((pd, assigned.get((ship.ship_id, pd_idx))))
            out[ship.ship_id] = ship_list
        return out


    def _build_pd_target_list(self, ship: ShipCombatState) -> list[dict]:
        """
        Build prioritized list of all potential PD targets.

        Torpedo triage: for each torpedo the closed-form dwell integral
        (PDLaser.energy_before_impact_j) gives the energy ONE turret can still
        put on it before impact; dividing the remaining seeker-kill threshold
        by that gives the number of turrets a kill requires. A torpedo is
        "savable" if that many operational friendly turrets (fleet-wide) have
        it inside their envelope - which is exactly what makes massed mutual
        PD support work: a torpedo unkillable by a lone 2-turret hull is
        savable when three escorts overlap it.

        Slugs are only listed at all when NO torpedo is inside this ship's
        envelope: vaporising a slug takes 12x-800x the energy of a seeker
        kill, so dwell spent on a slug while a killable torpedo closes is
        wasted (see PD_PRIORITY_* comment).

        Returns list of dicts with:
            - target_type: 'torpedo', 'projectile'
            - target: The actual target object
            - priority: Priority level (lower = more urgent)
            - distance_km: Distance to target
            - time_to_impact: Estimated time to impact on its victim
            - heat_to_kill: Remaining energy to a seeker kill (torpedoes)
            - turrets_needed_kill: Turrets required to kill before impact
            - savable: Whether friendly turrets in range can still kill it
            - mass_to_kill: Remaining mass to vaporise (slugs)
            - turrets_assigned: Number of turrets already assigned this tick
        """
        targets: list[dict] = []

        # Get allied ships for defense calculations
        allied_ships = self.get_friendly_ships(ship.ship_id)

        # Representative laser for this ship's deliverable-energy estimates
        rep_laser = ship.point_defense[0].laser if ship.point_defense else None
        own_envelope_km = max(
            (pd.laser.range_km for pd in ship.point_defense if pd.is_operational),
            default=0.0,
        )

        # Turret cover of every friendly hull that can still shoot: position
        # and the envelope of each operational turret. Constant while the
        # list is built (nothing moves or is damaged in here), so it is read
        # once instead of per torpedo x hull x turret.
        # With weapon arcs a turret only counts if it BEARS on the torpedo
        # (its own hull does not mask the line of sight).
        arcs_on = self.weapon_arcs
        turret_cover = [
            (friendly.position,
             [(pd.laser.range_km, pd.mount if arcs_on else None)
              for pd in friendly.point_defense if pd.is_operational],
             friendly.arcs if arcs_on else None)
            for friendly in [ship] + allied_ships
            if not (friendly.is_destroyed or friendly.is_dying or friendly.is_surrendered)
        ] if self.torpedoes else []

        # Assess all torpedoes
        for torp_flight in self.torpedoes:
            # (rounds still in their launch sequence are not PD targets)
            if torp_flight.torpedo.in_launch_sequence:
                continue

            # Don't target own faction's torpedoes
            source_ship = self.get_ship(torp_flight.source_ship_id)
            if source_ship and source_ship.faction == ship.faction:
                continue

            torp = torp_flight.torpedo
            distance_m = torp.position.distance_to(ship.position)
            distance_km = distance_m / 1000

            if torp_flight.is_disabled or torp.fuel_exhausted:
                # It flies straight now: no beam for one that is sure to miss.
                eta_s = self._ballistic_round_eta_s(torp, [ship] + allied_ships)
                if eta_s is None:
                    continue
            if torp_flight.is_disabled:
                if distance_km <= own_envelope_km:
                    targets.append({
                        'target_type': 'torpedo',
                        'target': torp_flight,
                        'target_id': torp_flight.torpedo_id,
                        'priority': self.PD_PRIORITY_TORPEDO_BLIND,
                        'distance_km': distance_km,
                        'time_to_impact': eta_s,
                        'heat_to_kill': max(0.0, torp_flight.WARHEAD_THRESHOLD_J
                                            - torp_flight.heat_absorbed_j),
                        'turrets_needed_kill': len(ship.point_defense),
                        'savable': False,
                        'is_blind': True,
                        'turrets_assigned': 0,
                        'allied_target': None,
                    })
                continue

            # Check if torpedo threatens this ship or allies
            threatens_self = self._threatens_ship(
                torp.position, torp.velocity, ship.position, ship.velocity)
            target_is_self = torp.target_id == ship.ship_id

            # Check if threatens allied ships (the ally it is homing on
            # first, so time-to-impact is measured against the real victim)
            threatens_ally = False
            allied_target = None
            for ally in sorted(allied_ships, key=lambda a: a.ship_id != torp.target_id):
                if self._threatens_ship(torp.position, torp.velocity,
                                        ally.position, ally.velocity):
                    threatens_ally = True
                    allied_target = ally
                    break

            if not (threatens_self or target_is_self or threatens_ally):
                continue

            # Time to impact on the torpedo's actual victim (us, or the
            # threatened ally when it is not coming at us).
            victim = ship if (threatens_self or target_is_self) else allied_target
            victim_dist_m = torp.position.distance_to(victim.position)
            victim_closing = self._calculate_closing_speed(
                torp.position, torp.velocity, victim.position, victim.velocity
            )
            if victim_closing > 0:
                time_to_impact = victim_dist_m / max(victim_closing, 1.0)
            else:
                time_to_impact = float('inf')

            # Energy still needed for a seeker (mission) kill. The structural
            # 1 GJ threshold is unreachable in practice (~134 full-coupling
            # bursts) and is NOT what triage should budget for.
            heat_to_kill = max(
                0.0,
                torp_flight.ELECTRONICS_THRESHOLD_J - torp_flight.heat_absorbed_j,
            )

            # Savability triage: energy one of our turrets can deliver before
            # the torpedo impacts. The closure used is the one implied by MY
            # range and the victim's time-to-impact (exact when I am the
            # victim; for an escort it approximates the converging geometry).
            turrets_needed = 1
            if rep_laser is not None and math.isfinite(time_to_impact):
                if time_to_impact > 0:
                    implied_closing_ms = distance_m / time_to_impact
                    e_per_turret = rep_laser.energy_before_impact_j(
                        distance_km, implied_closing_ms
                    )
                else:
                    e_per_turret = 0.0
                if e_per_turret > 0:
                    turrets_needed = max(
                        1, math.ceil(heat_to_kill / e_per_turret)
                    )
                else:
                    turrets_needed = 10 ** 6  # no deliverable energy: unkillable

            # Fleet-wide turrets that can still reach this torpedo. This is
            # what makes "savable" a formation property, not a lone-hull one.
            friendly_turrets_in_range = 0
            torp_pos = torp.position
            for friendly_pos, turrets, f_arcs in turret_cover:
                f_dist_m = torp_pos.distance_to(friendly_pos)
                f_dist_km = f_dist_m / 1000
                body = None
                for turret_range_km, f_mount in turrets:
                    if f_dist_km <= turret_range_km:
                        if f_mount is not None and f_dist_m > 0.0:
                            if body is None:
                                inv = 1.0 / f_dist_m
                                body = f_arcs.to_body(
                                    (torp_pos.x - friendly_pos.x) * inv,
                                    (torp_pos.y - friendly_pos.y) * inv,
                                    (torp_pos.z - friendly_pos.z) * inv)
                            if f_mount.mask[weapon_arcs.cell_index(*body)]:
                                continue
                        friendly_turrets_in_range += 1

            savable = turrets_needed <= friendly_turrets_in_range

            if savable and (threatens_self or target_is_self):
                priority = self.PD_PRIORITY_TORPEDO_SAVABLE_SELF
            elif savable:
                priority = self.PD_PRIORITY_TORPEDO_SAVABLE_ALLY
            else:
                # Unkillable in the remaining time: engaged only after every
                # savable torpedo has its turrets - closure estimates are
                # conservative, so residual dwell still goes here rather
                # than into slugs.
                priority = self.PD_PRIORITY_TORPEDO_UNSAVABLE

            targets.append({
                'target_type': 'torpedo',
                'target': torp_flight,
                'target_id': torp_flight.torpedo_id,
                'priority': priority,
                'distance_km': distance_km,
                'time_to_impact': time_to_impact,
                'heat_to_kill': heat_to_kill,
                'turrets_needed_kill': turrets_needed,
                'savable': savable,
                'turrets_assigned': 0,
                'allied_target': allied_target
            })

        # Slugs are considered ONLY when no live torpedo is inside this ship's
        # engagement envelope. Ablating a slug is near-useless (it must be
        # fully vaporised to die) while a torpedo seeker kill is cheap, so
        # any reachable live torpedo claims every turret first.
        torpedo_in_envelope = any(
            t['distance_km'] <= own_envelope_km and not t.get('is_blind', False)
            for t in targets
        )
        if torpedo_in_envelope:
            targets.sort(key=lambda t: (t['priority'], t['time_to_impact'], t['distance_km']))
            return targets

        # Assess all projectiles (slugs)
        # This loop runs ships x slugs x allies every tick, and nearly every
        # slug is rejected. Nothing moves while the list is built, so each
        # ship's position/velocity is read once (they are property chains),
        # and the range is only worked out for the slugs that are kept.
        ship_pos = ship.position
        ship_vel = ship.velocity
        ship_faction = ship.faction
        ally_states = [(ally, ally.position, ally.velocity) for ally in allied_ships]
        on_collision_course = self._on_collision_course
        for proj_flight in self.projectiles:
            # Don't target own faction's projectiles
            source_ship = self.get_ship(proj_flight.source_ship_id)
            if source_ship and source_ship.faction == ship_faction:
                continue

            proj = proj_flight.projectile
            proj_pos = proj.position
            proj_vel = proj.velocity

            # Check collision course with self
            on_collision_self = on_collision_course(proj_pos, proj_vel, ship_pos, ship_vel)

            # Check collision course with allies
            threatens_ally = False
            allied_target = None
            for ally, ally_pos, ally_vel in ally_states:
                if on_collision_course(proj_pos, proj_vel, ally_pos, ally_vel):
                    threatens_ally = True
                    allied_target = ally
                    break

            if not (on_collision_self or threatens_ally):
                continue

            distance_m = proj_pos.distance_to(ship_pos)
            distance_km = distance_m / 1000

            if on_collision_self:
                priority = self.PD_PRIORITY_SLUG_INTERCEPT
            else:
                priority = self.PD_PRIORITY_SLUG_ALLY

            # Time to impact
            closing_speed = self._calculate_closing_speed(
                proj.position, proj.velocity, ship.position, ship.velocity
            )
            time_to_impact = distance_m / max(closing_speed, 1.0) if closing_speed > 0 else float('inf')

            # Estimate mass to ablate
            slug_mass = getattr(proj, 'mass_kg', 50.0)
            already_ablated = getattr(proj, '_pd_ablation', 0.0)
            mass_to_kill = max(0, slug_mass - already_ablated)

            targets.append({
                'target_type': 'projectile',
                'target': proj_flight,
                'target_id': proj_flight.projectile_id,
                'priority': priority,
                'distance_km': distance_km,
                'time_to_impact': time_to_impact,
                'mass_to_kill': mass_to_kill,
                'turrets_assigned': 0,
                'allied_target': allied_target
            })

        # Sort by priority, then by time to impact (most urgent first)
        targets.sort(key=lambda t: (t['priority'], t['time_to_impact'], t['distance_km']))

        return targets

    def _coordinate_pd_turrets(
        self,
        ship: ShipCombatState,
        targets: list[dict],
        dt: float
    ) -> list[tuple[PDLaserState, Optional[dict]]]:
        """
        Coordinate PD turret assignments to avoid overkill.

        Distributes turrets across targets efficiently:
        - Estimates damage per turret per engagement
        - Assigns enough turrets to kill each target
        - Spreads remaining turrets to other targets

        Returns:
            List of (turret, target_info) tuples
        """
        assignments: list[tuple[PDLaserState, Optional[dict]]] = []
        # A turret can put energy on a target this tick if it is mid-burst
        # (reservoir energy remaining) or ready to start a new burst.
        available_turrets = [pd for pd in ship.point_defense if pd.can_dwell()]
        assigned_turrets: set[int] = set()  # Track by index

        if not available_turrets or not targets:
            for pd in ship.point_defense:
                assignments.append((pd, None))
            return assignments

        # Calculate damage per turret at various ranges
        for target_info in targets:
            target_info['turrets_needed'] = self._estimate_turrets_needed(
                ship, target_info, dt
            )

        # A turret reaches a target when it is inside its envelope and, with
        # weapon arcs, the turret's own hull does not mask the line of sight.
        arcs = ship.arcs if self.weapon_arcs else None
        if arcs is not None and arcs.mounts:
            pd_cell = self._arcs_pd_cell

            def reaches(pd, info) -> bool:
                if not pd.laser.is_in_range(info['distance_km']):
                    return False
                mount = pd.mount
                if mount is None:
                    return True
                cell = info.get('_cell')
                if cell is None:
                    cell = pd_cell(ship, arcs, info)
                return not mount.mask[cell]
        else:
            def reaches(pd, info) -> bool:
                return pd.laser.is_in_range(info['distance_km'])

        # First pass: assign turrets to highest priority targets
        for target_info in targets:
            if len(assigned_turrets) >= len(available_turrets):
                break

            distance_km = target_info['distance_km']

            # Check if any turret can reach this target
            reachable_indices = [
                i for i, pd in enumerate(available_turrets)
                if i not in assigned_turrets and reaches(pd, target_info)
            ]

            if not reachable_indices:
                continue

            # Determine how many turrets to assign
            turrets_needed = target_info['turrets_needed']
            already_assigned = target_info['turrets_assigned']
            turrets_to_assign = min(
                turrets_needed - already_assigned,
                len(reachable_indices)
            )

            # Assign turrets
            for i in range(turrets_to_assign):
                idx = reachable_indices[i]
                pd = available_turrets[idx]
                assignments.append((pd, target_info))
                target_info['turrets_assigned'] += 1
                assigned_turrets.add(idx)

        # Second pass: pile leftover turrets onto torpedo targets (in priority
        # order, round-robin) rather than idling them. The turrets_needed
        # estimate assumes an unbroken dwell to impact; extra beams buy margin
        # against the torpedo accelerating or a turret losing its burst.
        # Leftovers never go to slugs while a torpedo is engaged - a slug must
        # be fully vaporised to die, so that dwell would be wasted.
        torpedo_targets = [
            t for t in targets
            if t['target_type'] == 'torpedo'
            and any(reaches(pd, t) for pd in available_turrets)
        ]
        pile_on = [t for t in torpedo_targets if not t.get('is_blind')] or torpedo_targets or [
            t for t in targets
            if t['target_type'] == 'projectile'
            and any(reaches(pd, t) for pd in available_turrets)
        ]
        if pile_on:
            cycle = 0
            for i, pd in enumerate(available_turrets):
                if i in assigned_turrets:
                    continue
                # Find the next pile-on target this turret can actually reach
                for offset in range(len(pile_on)):
                    target_info = pile_on[(cycle + offset) % len(pile_on)]
                    if reaches(pd, target_info):
                        assignments.append((pd, target_info))
                        target_info['turrets_assigned'] += 1
                        assigned_turrets.add(i)
                        cycle += offset + 1
                        break

        # Assign remaining available turrets to None (no target)
        for i, pd in enumerate(available_turrets):
            if i not in assigned_turrets:
                assignments.append((pd, None))

        # Also include turrets that couldn't fire (mid-cooldown, no reservoir)
        for pd in ship.point_defense:
            if not pd.can_dwell():
                assignments.append((pd, None))

        return assignments

    def _estimate_turrets_needed(
        self,
        ship: ShipCombatState,
        target_info: dict,
        dt: float
    ) -> int:
        """Estimate how many turrets needed to kill target before impact."""
        target_type = target_info['target_type']
        distance_km = target_info['distance_km']
        time_to_impact = target_info['time_to_impact']

        if not ship.point_defense:
            return 0

        # Get representative PD laser for calculations
        pd = ship.point_defense[0]

        if target_type == 'torpedo':
            # Computed by _build_pd_target_list from the closed-form closing
            # dwell integral against the remaining SEEKER-kill threshold.
            needed = target_info.get('turrets_needed_kill', 1)
            return min(max(1, needed), len(ship.point_defense))

        elif target_type == 'projectile':
            # Kill = full vaporisation. Delivered power uses the same optics
            # model as torpedoes, but coupled through the slug's own tiny
            # cross-section (a 50 kg steel slug presents ~0.034 m^2, so the
            # full-coupling range is ~20 km instead of ~110 km).
            mass_to_kill = target_info.get('mass_to_kill', 50.0)
            cross_section_m2 = estimate_cross_section_m2(
                mass_to_kill, TargetMaterial.STEEL
            )
            absorbed_w = pd.laser.delivered_power_on_target_w(
                distance_km, cross_section_m2
            )
            vape_j_per_kg = MATERIAL_VAPORIZATION_ENERGY[TargetMaterial.STEEL] * 1e6
            ablation_rate = absorbed_w / vape_j_per_kg  # kg/s per turret
            time_to_kill_one_turret = mass_to_kill / max(ablation_rate, 1e-9)

            if time_to_impact <= 0:
                return len(ship.point_defense)
            turrets_needed = max(1, int(time_to_kill_one_turret / time_to_impact) + 1)
            return min(turrets_needed, len(ship.point_defense))

        else:  # enemy ship
            return 1  # Only use 1 turret for harassing enemy ships

    def _pd_execute_engagement(
        self,
        ship: ShipCombatState,
        pd: PDLaserState,
        target_info: dict,
        dt: float
    ) -> None:
        """Execute a PD engagement based on target info (continuous dwell)."""
        target_type = target_info['target_type']

        if target_type == 'torpedo':
            self._pd_dwell_torpedo(ship, pd, target_info['target'], dt)
        elif target_type == 'projectile':
            self._pd_dwell_projectile(ship, pd, target_info['target'], dt)

    def _pd_emit_beam(
        self,
        ship: ShipCombatState,
        pd: PDLaserState,
        dt: float
    ) -> float:
        """
        Advance one turret's beam by one tick and return the beam energy (J)
        emitted toward its target this tick.

        Burst cycle: starting a burst is gated on the turret capacitor
        (PowerSystem.can_weapon_fire) and discharges it via fire_weapon(),
        which routes the conversion waste heat into the ThermalSystem. The
        discharged energy becomes a beam reservoir of
        power_w * cooldown_s joules, emitted at power_w over the following
        ticks - continuous dwell, not an instantaneous lump. The capacitor
        recharges at capacity/cooldown during the burst, so an amply powered
        ship sustains a 100% duty cycle; a power-starved one (full-throttle
        drive plus a drained battery) simply cannot start the next burst.

        Also accumulates the turret's bus draw into ship.pd_power_draw_gw
        (telemetry; the power itself comes off the systems bus).
        """
        if pd.burst_energy_j <= 0.0:
            if not pd.can_fire():
                return 0.0
            # Power gate: the turret capacitor must be charged (registered
            # under the turret name at ship creation; True if untracked).
            if ship.power_system and not ship.power_system.can_weapon_fire(pd.turret_name):
                return 0.0
            if not pd.engage():
                return 0.0

            # Burst reservoir: one cooldown period of beam power. For ticks
            # longer than the cooldown the reservoir covers the whole tick so
            # average emitted power stays dt-invariant (the energy books
            # undercount the extra capacitor discharges in that nonphysical
            # regime; production ticks are <= 1 s against a 5 s cooldown).
            self._pd_start_burst(ship, pd, dt)

        emitted_j = min(pd.laser.power_w * dt, pd.burst_energy_j)
        pd.burst_energy_j -= emitted_j

        # Ledger the bus draw behind this tick's beam output (TI turret
        # figures: 40 MW while the beam is on, see PDLaser.electrical_draw_w).
        if dt > 0 and pd.laser.power_w > 0:
            ship.pd_power_draw_gw += (
                (emitted_j / dt) / pd.laser.power_w
                * pd.laser.electrical_draw_w() / 1e9
            )
        return emitted_j

    def _pd_start_burst(
        self,
        ship: ShipCombatState,
        pd: PDLaserState,
        dt: float
    ) -> None:
        """Discharge the turret capacitor into a new beam reservoir."""
        burst_beam_j = pd.laser.power_w * max(pd.laser.cooldown_s, dt)

        if ship.power_system:
            # Capacitors hold one burst's draw at Terra Invicta's turret
            # figures (shotPower / efficiency, see create_ship_from_fleet_data),
            # so fire_weapon()'s heat - capacity * (1 - efficiency) - is the
            # TI turret's waste heat per cycle (150 MJ = 30 MW while dwelling).
            heat_gj = ship.power_system.fire_weapon(pd.turret_name)
            if ship.thermal_system and heat_gj > 0:
                ship.thermal_system.add_heat("weapons", heat_gj)
        elif ship.thermal_system:
            # No power model: charge the same per-burst heat anyway.
            ship.thermal_system.add_heat("weapons", pd.laser.burst_heat_j() / 1e9)

        pd.burst_energy_j += burst_beam_j

    def _pd_dwell_torpedo(
        self,
        ship: ShipCombatState,
        pd: PDLaserState,
        torp_flight: TorpedoInFlight,
        dt: float
    ) -> None:
        """
        Hold one turret's beam on a torpedo for one tick.

        Delivered energy = emitted beam energy x coupling(range) x
        absorptivity, evaluated at the CURRENT range - so a closing torpedo
        eats rapidly increasing power as the delivered spot shrinks onto it,
        and dwell at the edge of the envelope is worth little.
        """
        # Idempotency guard: multiple turrets are deliberately assigned to one
        # torpedo. Once an earlier turret has destroyed it this tick it is
        # removed from self.torpedoes; without this guard each additional
        # turret would re-trigger absorb_pd_heat and double-count the kill.
        if torp_flight not in self.torpedoes:
            return

        torp = torp_flight.torpedo
        distance_km = torp.position.distance_to(ship.position) / 1000

        if not pd.laser.is_in_range(distance_km):
            return

        emitted_j = self._pd_emit_beam(ship, pd, dt)
        if emitted_j <= 0:
            return

        heat_delivered = emitted_j * dwell_coupling_fraction(
            distance_km, TORPEDO_CROSS_SECTION_M2,
            pd.laser.aperture_m, pd.laser.wavelength_m,
        ) * PD_ABSORPTIVITY

        # Apply damage to torpedo
        pd.current_target_id = torp_flight.torpedo_id
        pd.heat_delivered_j += heat_delivered
        destroyed = torp_flight.absorb_pd_heat(heat_delivered)

        # Laser-ablation recoil on the torpedo shroud/tank (same momentum-
        # conservation physics as _pd_dwell_projectile): vaporised skin/tank
        # mass leaves back toward the firing turret, pushing the torpedo away
        # along the beam axis. Guided rounds steer back against small trims;
        # once blinded, oblique escort beams push the round off collision course.
        recoil_dv_ms = 0.0
        if heat_delivered > 0.0 and not destroyed:
            vape_j_per_kg = MATERIAL_VAPORIZATION_ENERGY[TargetMaterial.ALUMINUM] * 1e6
            mass_ablated = heat_delivered / vape_j_per_kg
            torp_mass_kg = max(getattr(torp, 'current_mass_kg', 1000.0), 250.0)
            beam_axis = torp.position - ship.position
            if beam_axis.magnitude > 1e-9:
                recoil_dv_ms = PD_ABLATION_EXHAUST_VELOCITY_MS * mass_ablated / torp_mass_kg
                torp.velocity = torp.velocity + beam_axis.normalized() * recoil_dv_ms

        # Log engagement
        self._log_event(SimulationEventType.PD_ENGAGED, ship.ship_id, data={
            'turret': pd.turret_name,
            'target_type': 'torpedo',
            'target_id': torp_flight.torpedo_id,
            'distance_km': distance_km,
            'heat_delivered_j': heat_delivered,
            'total_heat_j': torp_flight.heat_absorbed_j,
            'recoil_dv_ms': recoil_dv_ms,
        })

        if not destroyed:
            self._pd_heat_tank(ship, torp_flight, heat_delivered)
        self._apply_pd_torpedo_result(ship, pd, torp_flight, destroyed)

    def _ballistic_round_eta_s(self, torp: Torpedo, friendlies: list) -> Optional[float]:
        """Seconds until a ballistic round passes through (or skims) the first of
        these hulls; None when it clears them all."""
        best = None
        for hull in friendlies:
            if hull.is_destroyed:
                continue
            rel = torp.position - hull.position
            vel = torp.velocity - hull.velocity
            speed_sq = vel.dot(vel)
            if speed_sq < 1e-6:
                continue
            eta_s = -rel.dot(vel) / speed_sq
            if (eta_s > 0.0
                    and (rel + vel * eta_s).magnitude <= self.PD_BALLISTIC_MISS_M
                    and (best is None or eta_s < best)):
                best = eta_s
        return best

    def _torpedo_nose(self, torp: Torpedo) -> Optional[Vector3D]:
        """Where the round points: along its course relative to its target."""
        target = self.get_ship(torp.target_id)
        course = torp.velocity - target.velocity if target is not None else torp.velocity
        return course.normalized() if course.magnitude > 1e-6 else None

    def _pd_heat_tank(self, ship: ShipCombatState, torp_flight: TorpedoInFlight,
                      heat_j: float) -> None:
        """Beam heat on the flank reaches the tank; once it melts through, some
        of the remaining propellant boils out toward the turret and throws the
        round the other way (TORPEDO_TANK_BREACH_J). Once per round."""
        torp = torp_flight.torpedo
        if torp_flight.tank_breached or torp.propellant_kg <= 0.0:
            return
        nose = self._torpedo_nose(torp)
        beam = torp.position - ship.position
        if nose is None or beam.magnitude < 1e-6:
            return
        beam = beam.normalized()
        across = beam - nose * beam.dot(nose)
        torp_flight.tank_heat_j += heat_j * across.magnitude
        if torp_flight.tank_heat_j < TORPEDO_TANK_BREACH_J:
            return
        torp_flight.tank_breached = True
        low, high = TORPEDO_TANK_VENT_SHARE
        vented_kg = torp.propellant_kg * (low + (high - low) * self._damage_rng.random())
        torp.lose_propellant(vented_kg)
        kick_ms = TORPEDO_TANK_VENT_VELOCITY_MS * vented_kg / torp.current_mass_kg
        push = across.normalized()
        torp.velocity = torp.velocity + push * kick_ms
        self._log_event(SimulationEventType.TORPEDO_TANK_BREACH, ship.ship_id, torp.target_id, {
            'torpedo_id': torp_flight.torpedo_id,
            'source_ship': torp_flight.source_ship_id,
            'vented_kg': round(vented_kg, 1),
            'kick_ms': round(kick_ms, 1),
            'push': [round(c, 3) for c in (push.x, push.y, push.z)],
            'blinded': torp_flight.is_disabled,
        })

    def _seeker_fault_kick(self, torp: Torpedo) -> float:
        """Throw a freshly blinded round in a random direction by a random speed
        (TORPEDO_FAULT_KICK_MAX_MS); returns that speed in m/s."""
        ahead = self._torpedo_nose(torp)
        if ahead is None:
            return 0.0
        # Axes that turn with the engagement, so mirrored rolls stay mirrored.
        side = ahead.cross(Vector3D(0.0, 0.0, 1.0))
        if side.magnitude < 1e-6:
            side = ahead.cross(Vector3D(0.0, 1.0, 0.0))
        side = side.normalized()
        up = ahead.cross(side)
        rng = self._damage_rng
        fuelled = torp.propellant_kg > 0.0
        kick_ms = rng.random() * (TORPEDO_FAULT_KICK_MAX_MS if fuelled
                                  else TORPEDO_FAULT_KICK_DRY_MAX_MS)
        cos_off = 2.0 * rng.random() - 1.0
        sin_off = math.sqrt(max(0.0, 1.0 - cos_off * cos_off))
        around = 2.0 * math.pi * rng.random()
        if fuelled:
            kick_ms = min(kick_ms, torp.remaining_delta_v_kps * 1000.0)
            torp.lose_propellant(torp.current_mass_kg * (
                1.0 - math.exp(-kick_ms / (torp.specs.exhaust_velocity_kps * 1000.0))))
        torp.velocity = torp.velocity + (
            ahead * cos_off + side * (sin_off * math.cos(around))
            + up * (sin_off * math.sin(around))) * kick_ms
        return kick_ms

    def _apply_pd_torpedo_result(
        self,
        ship: ShipCombatState,
        pd: PDLaserState,
        torp_flight: TorpedoInFlight,
        destroyed: bool,
    ) -> None:
        """
        Book the outcome of one turret-tick of PD fire against a torpedo.

        Shared by the continuous-dwell path (_pd_dwell_torpedo) and the legacy
        one-call burst path (_pd_engage_torpedo). Those two differ ONLY in how
        much beam energy they deliver; what a delivered joule does to a torpedo
        must not depend on which caller delivered it, so the bookkeeping lives
        here once instead of being copy-pasted into both.

        Two distinct outcomes, deliberately NOT merged into one counter:

          destroyed (1 GJ structural)  - the torpedo is gone. Counted in
            metrics.total_torpedo_intercepted / ship.pd_intercepts.
          blinded (25 MJ electronics)  - the seeker is dead. The burning
            electronics also misfire the motor in a random direction
            (_seeker_fault_kick), so rounds blinded early mostly drift clear
            while point-blank blinds still threaten the hull.
            Counted in metrics.total_torpedo_seeker_killed /
            ship.pd_seeker_kills, once per torpedo.
        """
        if destroyed:
            self._log_event(SimulationEventType.PD_TORPEDO_DESTROYED, ship.ship_id, data={
                'torpedo_id': torp_flight.torpedo_id,
                'source_ship': torp_flight.source_ship_id,
                'total_heat_absorbed_j': torp_flight.heat_absorbed_j
            })
            self.metrics.total_torpedo_intercepted += 1
            ship.pd_intercepts += 1
            pd.reset_target()

            # Remove torpedo from simulation
            if torp_flight in self.torpedoes:
                self.torpedoes.remove(torp_flight)

        elif torp_flight.is_disabled and not torp_flight.seeker_kill_logged:
            torp_flight.seeker_kill_logged = True
            before = torp_flight.torpedo.velocity
            kick_ms = self._seeker_fault_kick(torp_flight.torpedo)
            push = (torp_flight.torpedo.velocity - before).normalized()
            self._log_event(SimulationEventType.PD_TORPEDO_DISABLED, ship.ship_id, data={
                'torpedo_id': torp_flight.torpedo_id,
                'source_ship': torp_flight.source_ship_id,
                'total_heat_absorbed_j': torp_flight.heat_absorbed_j,
                'kick_ms': round(kick_ms, 1),
                'push': [round(c, 3) for c in (push.x, push.y, push.z)],
            })
            self.metrics.total_torpedo_seeker_killed += 1
            ship.pd_seeker_kills += 1

    def _pd_dwell_projectile(
        self,
        ship: ShipCombatState,
        pd: PDLaserState,
        proj_flight: ProjectileInFlight,
        dt: float
    ) -> None:
        """
        Hold one turret's beam on a kinetic slug for one tick.

        Ablation couples through the slug's own cross-section (far smaller
        than a torpedo's), so slugs are only meaningfully damaged at short
        range - and even then, a kill requires vaporising the entire mass.
        Only reached when no torpedo is in the envelope.
        """
        # Idempotency guard (see _pd_dwell_torpedo)
        if proj_flight not in self.projectiles:
            return

        proj = proj_flight.projectile
        distance_km = proj.position.distance_to(ship.position) / 1000

        if not pd.laser.is_in_range(distance_km):
            return

        emitted_j = self._pd_emit_beam(ship, pd, dt)
        if emitted_j <= 0:
            return

        slug_mass_kg = getattr(proj, 'mass_kg', 50.0)
        already_ablated = getattr(proj, '_pd_ablation', 0.0)
        cross_section_m2 = estimate_cross_section_m2(
            max(slug_mass_kg - already_ablated, 0.0), TargetMaterial.STEEL
        )
        absorbed_j = emitted_j * dwell_coupling_fraction(
            distance_km, cross_section_m2,
            pd.laser.aperture_m, pd.laser.wavelength_m,
        ) * PD_ABSORPTIVITY
        vape_j_per_kg = MATERIAL_VAPORIZATION_ENERGY[TargetMaterial.STEEL] * 1e6
        mass_ablated = absorbed_j / vape_j_per_kg

        # Track cumulative damage to this projectile
        if not hasattr(proj, '_pd_ablation'):
            proj._pd_ablation = 0.0
        proj._pd_ablation += mass_ablated
        pd.current_target_id = proj_flight.projectile_id

        # Ablation recoil (laser-ablation propulsion): the vapor plume leaves
        # the illuminated face back toward the turret, so the reaction pushes
        # the slug AWAY from the shooter along the beam axis:
        #     dv = m_ablated * v_exhaust / m_remaining.
        # Emergent geometry: defending your OWN hull the beam is nearly
        # anti-parallel to the slug's velocity, so this is almost pure
        # deceleration (damage mitigation - impact KE drops with both the
        # ablated mass and v^2). Defending a CONSORT the beam is oblique, so
        # a large component is LATERAL - the round is deflected and can be
        # made to miss the neighbour outright without being destroyed.
        remaining_mass_kg = max(slug_mass_kg - proj._pd_ablation, 0.1)
        recoil_dv_ms = 0.0
        if mass_ablated > 0.0:
            beam_axis = proj.position - ship.position
            if beam_axis.magnitude > 1e-9:
                recoil_dv_ms = (
                    PD_ABLATION_EXHAUST_VELOCITY_MS * mass_ablated
                    / remaining_mass_kg
                )
                proj.velocity = (
                    proj.velocity + beam_axis.normalized() * recoil_dv_ms
                )

        # Log engagement
        self._log_event(SimulationEventType.PD_ENGAGED, ship.ship_id, data={
            'turret': pd.turret_name,
            'target_type': 'slug',
            'target_id': proj_flight.projectile_id,
            'distance_km': distance_km,
            'mass_ablated_kg': mass_ablated,
            'total_ablated_kg': proj._pd_ablation,
            'recoil_dv_ms': recoil_dv_ms
        })

        if proj._pd_ablation >= slug_mass_kg:
            self._log_event(SimulationEventType.PD_SLUG_DESTROYED, ship.ship_id, data={
                'projectile_id': proj_flight.projectile_id,
                'source_ship': proj_flight.source_ship_id
            })
            ship.pd_intercepts += 1

            # Remove projectile from simulation
            if proj_flight in self.projectiles:
                self.projectiles.remove(proj_flight)
        else:
            self._log_event(SimulationEventType.PD_SLUG_DAMAGED, ship.ship_id, data={
                'projectile_id': proj_flight.projectile_id,
                'remaining_mass_kg': slug_mass_kg - proj._pd_ablation
            })

    def _threatens_ship(
        self,
        threat_pos: Vector3D,
        threat_vel: Vector3D,
        ship_pos: Vector3D,
        ship_vel: Optional[Vector3D] = None,
        threat_range_m: float = 500_000
    ) -> bool:
        """Check if a threat is approaching a ship (in the ship's frame)."""
        # Scalar form (PD calls this per ship x threat x ally every tick);
        # the same operations as distance_to / the relative velocity /
        # _is_closing, in the same order.
        tx = ship_pos.x - threat_pos.x
        ty = ship_pos.y - threat_pos.y
        tz = ship_pos.z - threat_pos.z
        distance = math.sqrt((threat_pos.x - ship_pos.x)**2 + (threat_pos.y - ship_pos.y)**2
                             + (threat_pos.z - ship_pos.z)**2)
        if distance > threat_range_m:
            return False
        # Closing is a RELATIVE-velocity question. Testing the threat's world
        # velocity made escort PD frame-dependent: with a common 30 km/s
        # fleet drift an escort stopped listing a torpedo bearing down on
        # its neighbour at all.
        if ship_vel is not None:
            return ((threat_vel.x - ship_vel.x) * tx + (threat_vel.y - ship_vel.y) * ty
                    + (threat_vel.z - ship_vel.z) * tz) > 0
        return (threat_vel.x * tx + threat_vel.y * ty + threat_vel.z * tz) > 0

    def _on_collision_course(
        self,
        obj_pos: Vector3D,
        obj_vel: Vector3D,
        target_pos: Vector3D,
        target_vel: Vector3D,
        miss_threshold_m: float = 5000.0  # 5 km - matches hit detection range
    ) -> bool:
        """
        Check if object is on collision course with target.

        Uses closest point of approach (CPA) calculation.
        The 5km threshold accounts for hit probability at close range.
        """
        # Scalar form of the Vector3D expressions, operation for operation
        # (PD calls this per ship x slug x ally every tick).
        # Relative position and velocity
        rx = obj_pos.x - target_pos.x
        ry = obj_pos.y - target_pos.y
        rz = obj_pos.z - target_pos.z
        vx = obj_vel.x - target_vel.x
        vy = obj_vel.y - target_vel.y
        vz = obj_vel.z - target_vel.z

        rel_speed_sq = vx * vx + vy * vy + vz * vz
        if rel_speed_sq < 1e-10:
            # Not moving relative to each other
            return math.sqrt(rx**2 + ry**2 + rz**2) < miss_threshold_m

        # Time to closest point of approach
        t_cpa = -(rx * vx + ry * vy + rz * vz) / rel_speed_sq

        if t_cpa < 0:
            # CPA is in the past, object moving away
            return False

        # Position at CPA
        cx = rx + vx * t_cpa
        cy = ry + vy * t_cpa
        cz = rz + vz * t_cpa

        return math.sqrt(cx**2 + cy**2 + cz**2) < miss_threshold_m

    def _calculate_closing_speed(
        self,
        obj_pos: Vector3D,
        obj_vel: Vector3D,
        target_pos: Vector3D,
        target_vel: Vector3D
    ) -> float:
        """Calculate closing speed between object and target."""
        # Scalar form of: rel_pos = target_pos - obj_pos; rel_vel = obj_vel -
        # target_vel; rel_vel.dot(rel_pos.normalized()) - same operations.
        rx = target_pos.x - obj_pos.x
        ry = target_pos.y - obj_pos.y
        rz = target_pos.z - obj_pos.z
        distance = math.sqrt(rx**2 + ry**2 + rz**2)

        if distance < 1.0:
            return 0.0

        # Closing speed is component of relative velocity toward target
        return ((obj_vel.x - target_vel.x) * (rx / distance)
                + (obj_vel.y - target_vel.y) * (ry / distance)
                + (obj_vel.z - target_vel.z) * (rz / distance))

    def _is_closing(self, pos: Vector3D, vel: Vector3D, target_pos: Vector3D) -> bool:
        """Check if object is closing on target."""
        to_target = target_pos - pos
        return vel.dot(to_target) > 0

    def _pd_engage_torpedo(
        self,
        ship: ShipCombatState,
        pd: PDLaserState,
        torp_flight: TorpedoInFlight,
        dt: float
    ) -> None:
        """
        Engage a torpedo with a single discrete PD burst (legacy path).

        The battle loop now dwells continuously via _pd_dwell_torpedo; this
        method is kept as the one-call burst API (delivers max(cooldown, dt)
        seconds of beam in a lump at the current range) for callers that
        drive a single engagement directly.
        """
        # Idempotency guard: _coordinate_pd_turrets deliberately assigns
        # multiple turrets to one torpedo. Once an earlier turret has destroyed
        # it this tick it is removed from self.torpedoes; without this guard
        # each additional turret re-triggered absorb_pd_heat (already past
        # threshold), re-logging the kill and double-counting intercepts.
        if torp_flight not in self.torpedoes:
            return

        torp = torp_flight.torpedo
        distance_km = torp.position.distance_to(ship.position) / 1000

        if not pd.laser.is_in_range(distance_km):
            return

        # Power gate: PD turret capacitor must be charged (registered under
        # the turret name at ship creation; returns True if untracked)
        if ship.power_system and not ship.power_system.can_weapon_fire(pd.turret_name):
            return

        # Fire PD laser
        if not pd.engage():
            return

        # Discharge the turret capacitor and route waste heat to the heat sink
        # (PD previously fired for free: no capacitor drain and no heat)
        if ship.power_system:
            heat_gj = ship.power_system.fire_weapon(pd.turret_name)
            if ship.thermal_system and heat_gj > 0:
                ship.thermal_system.add_heat("weapons", heat_gj)

        # Calculate heat delivered. Exposure window must not shrink relative
        # to the tick length: with dt > cooldown_s the turret fires once per
        # tick, so using only cooldown_s made average delivered power a
        # function of the integrator step size (power * cooldown / dt).
        exposure_time = max(pd.laser.cooldown_s, dt)
        engagement = PDEngagement(pd.laser)
        heat_delivered = engagement.calculate_heat_transfer(
            pd.laser.power_w, distance_km, exposure_time
        )

        # Apply damage to torpedo
        pd.current_target_id = torp_flight.torpedo_id
        pd.heat_delivered_j += heat_delivered
        destroyed = torp_flight.absorb_pd_heat(heat_delivered)

        # Log engagement
        self._log_event(SimulationEventType.PD_ENGAGED, ship.ship_id, data={
            'turret': pd.turret_name,
            'target_type': 'torpedo',
            'target_id': torp_flight.torpedo_id,
            'distance_km': distance_km,
            'heat_delivered_j': heat_delivered,
            'total_heat_j': torp_flight.heat_absorbed_j
        })

        if not destroyed:
            self._pd_heat_tank(ship, torp_flight, heat_delivered)
        self._apply_pd_torpedo_result(ship, pd, torp_flight, destroyed)

    def _pd_engage_projectile(
        self,
        ship: ShipCombatState,
        pd: PDLaserState,
        proj_flight: ProjectileInFlight,
        dt: float
    ) -> None:
        """
        Engage a kinetic projectile with a single discrete PD burst (legacy
        path - the battle loop now uses _pd_dwell_projectile).

        Note: Projectiles are harder to destroy than torpedoes - need sustained
        ablation to vaporize the slug.
        """
        # Idempotency guard (see _pd_engage_torpedo): skip slugs an earlier
        # turret already destroyed this tick
        if proj_flight not in self.projectiles:
            return

        proj = proj_flight.projectile
        distance_km = proj.position.distance_to(ship.position) / 1000

        if not pd.laser.is_in_range(distance_km):
            return

        # Power gate: PD turret capacitor must be charged
        if ship.power_system and not ship.power_system.can_weapon_fire(pd.turret_name):
            return

        # Fire PD laser
        if not pd.engage():
            return

        # Discharge the turret capacitor and route waste heat to the heat sink
        if ship.power_system:
            heat_gj = ship.power_system.fire_weapon(pd.turret_name)
            if ship.thermal_system and heat_gj > 0:
                ship.thermal_system.add_heat("weapons", heat_gj)

        # Calculate ablation (slugs need sustained fire to destroy).
        # Use max(cooldown, dt) so delivered energy is dt-invariant (see
        # _pd_engage_torpedo).
        exposure_time = max(pd.laser.cooldown_s, dt)
        ablation_rate = pd.laser.calculate_ablation_rate(distance_km)
        mass_ablated = ablation_rate * exposure_time

        # Track cumulative damage to this projectile
        if not hasattr(proj, '_pd_ablation'):
            proj._pd_ablation = 0.0
        proj._pd_ablation += mass_ablated

        # Log engagement
        self._log_event(SimulationEventType.PD_ENGAGED, ship.ship_id, data={
            'turret': pd.turret_name,
            'target_type': 'slug',
            'target_id': proj_flight.projectile_id,
            'distance_km': distance_km,
            'mass_ablated_kg': mass_ablated,
            'total_ablated_kg': proj._pd_ablation
        })

        # Check if slug is destroyed (assume 50kg slug)
        slug_mass_kg = getattr(proj, 'mass_kg', 50.0)
        if proj._pd_ablation >= slug_mass_kg:
            self._log_event(SimulationEventType.PD_SLUG_DESTROYED, ship.ship_id, data={
                'projectile_id': proj_flight.projectile_id,
                'source_ship': proj_flight.source_ship_id
            })
            ship.pd_intercepts += 1

            # Remove projectile from simulation
            if proj_flight in self.projectiles:
                self.projectiles.remove(proj_flight)
        else:
            self._log_event(SimulationEventType.PD_SLUG_DAMAGED, ship.ship_id, data={
                'projectile_id': proj_flight.projectile_id,
                'remaining_mass_kg': slug_mass_kg - proj._pd_ablation
            })


"""
Gun recoil: every slug pushes the ship that fires it, at its mount
(src/impact_physics.py gun_recoil / apply_recoil, CombatSimulation._apply_recoil),
and the ship works the kick off with RCS and, where that is too slow, a puff of
the drive (CombatSimulation._recoil_trim).
"""
import json
import math
import random
from pathlib import Path

import pytest

from src import impact_physics as ip
from src.firecontrol import WeaponsCommand, WeaponsOrder
from src.physics import Vector3D
from src.sim_types import MANEUVER_TURN_THROTTLE, RECOIL_TRIM_RCS_S
from src.simulation import (CombatSimulation, Maneuver, ManeuverType, SimulationEventType,
                            create_ship_from_fleet_data)
from src.weapon_arcs import load_hull_mounts
from tests.test_side_symmetry import _SameRolls

FLEET = json.loads((Path(__file__).parent.parent / "data" / "fleet_ships.json").read_text())
SPINAL_HULLS = ("destroyer", "cruiser", "battlecruiser", "battleship", "dreadnought",
                "dreadnought_siege")
GUN_HULLS = ("frigate",) + SPINAL_HULLS
SPINAL = "weapon_0"


def _ship(sim, sid, hull, side, pos, fwd, vel=(0.0, 0.0, 0.0)):
    ship = create_ship_from_fleet_data(
        sid, hull, side, FLEET, position=Vector3D(*pos), velocity=Vector3D(*vel),
        forward=Vector3D(*fwd).normalized())
    sim.add_ship(ship)
    return ship


def _duel(hull, bearing=(1.0, 0.0, 0.0), range_m=150_000.0, seed=5):
    """A gun ship facing +x, its target along ``bearing``, which does not shoot back."""
    sim = CombatSimulation(seed=seed)
    b = Vector3D(*bearing).normalized()
    a = _ship(sim, "a", hull, "alpha", (0, 0, 0), (1, 0, 0))
    _ship(sim, "b", "dreadnought", "beta", (b.x * range_m, b.y * range_m, b.z * range_m),
          (-b.x, -b.y, -b.z))
    a.primary_target_id = "b"
    return sim, a


def _fire(ship, slots=None):
    for slot in slots or ship.weapons:
        ship.weapons_orders[slot] = WeaponsOrder(
            command=WeaponsCommand.FIRE_IMMEDIATE, weapon_slot=slot, target_id="b")


def _shots(sim, sid="a"):
    return [e for e in sim.events if e.event_type == SimulationEventType.PROJECTILE_LAUNCHED
            and e.ship_id == sid]


def _hold(ship, throttle=0.0):
    ship.current_maneuver = Maneuver(ManeuverType.HEADING, 0.0, 1e9, throttle,
                                     heading_direction={"x": 1.0, "y": 0.0, "z": 0.0})


class TestTheKick:
    @pytest.mark.parametrize("hull", SPINAL_HULLS)
    def test_momentum_of_ship_and_slug_is_conserved(self, hull):
        sim, a = _duel(hull)
        _fire(a, [SPINAL])
        mass = ip.ship_mass_kg(a)
        sim.step()
        (shot,) = _shots(sim)
        w = a.weapons[SPINAL].weapon
        slug = w.warhead_mass_kg * w.muzzle_velocity_kps * 1000.0
        assert a.velocity.x * mass == pytest.approx(-slug, rel=1e-3)
        assert abs(a.velocity.y) + abs(a.velocity.z) < 1e-6
        assert shot.data["recoil"][0] == pytest.approx(slug / mass, abs=1e-3)

    def test_the_siege_gun_kicks_hardest_of_the_fixed_guns(self):
        """docs/ships.md quotes these: cm/s per shot."""
        def push(hull, slot):
            sim = CombatSimulation(seed=1)
            s = _ship(sim, "a", hull, "alpha", (0, 0, 0), (1, 0, 0))
            w = s.weapons[slot].weapon
            j, _ = ip.gun_recoil(s, w.warhead_mass_kg, w.muzzle_velocity_kps * 1e3, s.forward)
            return 100 * j.magnitude / ip.ship_mass_kg(s)
        assert push("dreadnought_siege", SPINAL) == pytest.approx(45, abs=1)
        assert push("destroyer", SPINAL) == pytest.approx(29, abs=1)
        assert push("dreadnought", SPINAL) == pytest.approx(9.4, abs=0.3)
        assert push("dreadnought", "weapon_1") == pytest.approx(3.8, abs=0.2)
        assert push("frigate", "weapon_0") == pytest.approx(12, abs=0.5)

    @pytest.mark.parametrize("hull", SPINAL_HULLS)
    def test_fixed_guns_lie_on_the_axis(self, hull):
        """...so a shot straight ahead does not turn the ship (the keel mounts
        of the old hulls did: 43 s of RCS per shot on a siege dreadnought)."""
        (mount,) = [m for m in load_hull_mounts()[hull].mounts if m.kind == "spinal"]
        assert mount.pos[0] > 0 and mount.pos[1] == mount.pos[2] == 0
        sim, a = _duel(hull)
        w = a.weapons[SPINAL].weapon
        _, turn = ip.gun_recoil(a, w.warhead_mass_kg, w.muzzle_velocity_kps * 1e3, a.forward, mount.pos)
        assert turn.magnitude < 1e-3

    def test_a_shot_off_the_centre_turns_and_rolls_the_ship(self):
        """r x J, with the mount's place on the hull: port is +y for a ship
        facing +x with +z up."""
        sim, a = _duel("cruiser")
        i_pitch, i_roll = ip.ship_moments_of_inertia(a)
        kg, ms, pos = 40.0, 6000.0, (30.0, 20.0, 5.0)
        # fired to port: the push is to starboard, ahead of the centre of mass
        j, turn = ip.gun_recoil(a, kg, ms, Vector3D(0, 1, 0), pos)
        assert (j.x, j.y, j.z) == pytest.approx((0, -kg * ms, 0))
        lever = Vector3D(*pos)
        want = lever.cross(j)
        assert (turn.x, turn.y, turn.z) == pytest.approx((want.x, want.y, want.z), abs=1e-3)
        dv, spin, roll = ip.recoil_motion(a, j, turn)
        assert spin.z == pytest.approx(-30.0 * kg * ms / i_pitch, rel=1e-6)    # nose to starboard
        assert spin.x == pytest.approx(0.0, abs=1e-15)                         # that is the roll
        assert roll == pytest.approx(5.0 * kg * ms / i_roll, rel=1e-6)

    def test_every_gun_kicks_from_its_own_place(self):
        sim, a = _duel("battleship", bearing=(0.3, 1.0, 0.2))
        _fire(a)
        for _ in range(12):
            sim.step()
        by_slot = {e.data["weapon_slot"]: e.data["recoil"] for e in _shots(sim)}
        turrets = [s for s, w in a.weapons.items() if w.weapon.is_turreted and s in by_slot]
        assert len(turrets) >= 2
        assert all(by_slot[s][1] > 0 for s in turrets)
        assert len({by_slot[s][2] for s in turrets}) > 1

    def test_shots_of_one_tick_leave_a_ship_that_is_not_kicked_yet(self):
        """All the guns of a tick fire from the start-of-step state; the kick
        comes once, before the ship moves."""
        sim, a = _duel("dreadnought", range_m=280_000.0)   # beyond the target's lasers
        _fire(a)
        sim.step()
        shots = _shots(sim)
        assert len(shots) >= 3
        by_id = {e.data["projectile_id"]: e.data for e in shots}
        for flight in sim.projectiles:
            d = by_id[flight.projectile_id]
            assert flight.projectile.velocity.magnitude == pytest.approx(
                d["muzzle_velocity_kps"] * 1000.0, rel=1e-6)
        assert a.velocity.x < 0 and not sim._pending_recoil

    def test_the_switch_turns_it_off(self):
        sim, a = _duel("dreadnought_siege", bearing=(1.0, 0.2, 0.1))
        sim.gun_recoil = False
        _fire(a)
        for _ in range(20):
            sim.step()
        assert _shots(sim) and "recoil" not in _shots(sim)[0].data
        assert a.velocity.magnitude == 0.0 and a.recoil_spin is None and a.recoil_roll == 0.0


class TestHoldingTheShipStill:
    # ahead, a steered shot of the fixed gun, broadside: all guns, five minutes
    @pytest.mark.parametrize("hull", GUN_HULLS)
    @pytest.mark.parametrize("bearing", [(1.0, 0.0, 0.0), (0.97, 0.24, 0.0), (0.0, 1.0, 0.0)])
    def test_a_coasting_ship_keeps_its_attitude_through_its_own_fire(self, hull, bearing):
        sim, a = _duel(hull, bearing=bearing, range_m=200_000.0)
        _hold(a)
        _fire(a)
        off, roll_off, lit = 0.0, 0.0, 0
        for i in range(240):
            sim.step()
            off = max(off, math.degrees(a.forward.angle_to(Vector3D(1, 0, 0))))
            if i > 90:                      # the planned roll is done
                roll_off = max(roll_off, abs(math.degrees(a.arcs.roll - a.arcs.roll_goal)))
            assert a.applied_throttle <= MANEUVER_TURN_THROTTLE + 1e-9
            lit += a.applied_throttle > 0
        assert len(_shots(sim)) >= 15
        assert off < 1.5 and roll_off < 1.5
        assert lit < 80                     # puffs, not a burn
        assert a.velocity.magnitude < 25.0

    def test_a_steered_siege_shot_needs_the_drive(self):
        """20 deg off the bow the muzzle is 75 m off the line through the centre
        of mass: minutes of RCS, a second or two of thrust vectoring."""
        sim, a = _duel("dreadnought_siege", bearing=(0.95, 0.31, 0.0))
        _hold(a)
        _fire(a, [SPINAL])
        sim.step()
        (shot,) = _shots(sim)
        rcs, _ = sim._get_rotation_params(a, False)
        assert math.radians(shot.data["recoil"][1]) / rcs > 120.0
        lit = [a.applied_throttle > 0]
        for _ in range(25):
            sim.step()
            lit.append(a.applied_throttle > 0)
        assert 1 <= sum(lit) <= 6
        assert a.angular_velocity_rad_s <= rcs * RECOIL_TRIM_RCS_S

    def test_small_kicks_are_left_to_the_thrusters(self):
        sim, a = _duel("destroyer")
        _hold(a)
        a.recoil_spin = Vector3D(0, 0, sim._get_rotation_params(a, False)[0] * 3.0)
        a.angular_axis, a.angular_velocity_rad_s = Vector3D(0, 0, 1), a.recoil_spin.z
        for _ in range(6):
            sim.step()
            assert a.applied_throttle == 0.0
        assert a.recoil_spin is None

    def test_no_drive_no_puff(self):
        """A ship without propellant has only its thrusters - and the guns turn it."""
        sim, a = _duel("dreadnought_siege", bearing=(0.95, 0.31, 0.0))
        a.kinematic_state.propellant_kg = 0.0
        _hold(a)
        _fire(a, [SPINAL])
        for _ in range(25):
            sim.step()
            assert a.applied_throttle == 0.0
        assert a.forward.angle_to(Vector3D(1, 0, 0)) > math.radians(2.0)

    def test_a_trajectory_forecast_never_touches_the_real_roll(self):
        from src.trajectory_prediction import _ghost_ship
        sim, a = _duel("dreadnought", bearing=(0.0, 1.0, 0.0))
        _fire(a)
        for _ in range(3):
            sim.step()
        a.recoil_roll = 0.01
        ghost = _ghost_ship(a)
        assert ghost.arcs is a.arcs and ghost.recoil_roll == 0.0


def test_same_battle_whatever_the_order_ships_were_added(monkeypatch):
    monkeypatch.setattr(random, "Random", _SameRolls)

    def fly(first):
        sim = CombatSimulation(seed=9)
        spec = [("a", "battleship", "alpha", (0, 0, 0), (1, 0, 0)),
                ("b", "dreadnought", "beta", (160_000, 30_000, 0), (-1, 0, 0))]
        for s in (spec if first == "a" else spec[::-1]):
            _ship(sim, *s)
        for me, foe in (("a", "b"), ("b", "a")):
            ship = sim.ships[me]
            ship.primary_target_id = foe
            for slot in ship.weapons:
                ship.weapons_orders[slot] = WeaponsOrder(
                    command=WeaponsCommand.FIRE_IMMEDIATE, weapon_slot=slot, target_id=foe)
        for _ in range(60):
            sim.step()
        return {i: (s.position, s.velocity, s.forward, s.arcs.roll, s.shots_fired)
                for i, s in sorted(sim.ships.items())}
    one, two = fly("a"), fly("b")
    for i in one:
        for u, v in zip(one[i][:3], two[i][:3]):
            assert (u - v).magnitude < 1e-6
        assert one[i][3:] == pytest.approx(two[i][3:])
        assert one[i][4] > 0

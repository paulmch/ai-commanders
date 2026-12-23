"""
What point defence does to a torpedo besides blinding it (src/pointdefense.py
TORPEDO_FAULT_KICK_* / TORPEDO_TANK_*, src/sim_pointdefense.py):

- burning seeker electronics misfire the motor: a kick of random size in a
  random direction, paid for in propellant;
- a beam on the flank melts through the tank: some of the remaining propellant
  boils out toward the turret and pushes the round the other way;
- a round that cannot steer any more keeps drawing fire until it is sure to miss,
  from the turrets that live rounds which can still be stopped do not need.
"""

import json
import math
from pathlib import Path

import pytest

from src.physics import Vector3D
from src.pointdefense import (
    TORPEDO_ELECTRONICS_THRESHOLD_J, TORPEDO_FAULT_KICK_DRY_MAX_MS,
    TORPEDO_FAULT_KICK_MAX_MS, TORPEDO_TANK_BREACH_J, TORPEDO_TANK_VENT_SHARE,
    TORPEDO_TANK_VENT_VELOCITY_MS,
)
from src.simulation import (
    CombatSimulation, SimulationEventType, TorpedoInFlight, create_ship_from_fleet_data,
)
from src.torpedo import GuidanceMode, Torpedo, TorpedoSpecs

pytestmark = pytest.mark.usefixtures("all_round_fire")  # every turret bears; see conftest

FLEET = json.loads((Path(__file__).parent.parent / "data" / "fleet_ships.json").read_text())


def _sim(seed=1, ships=(("tg", (0, 0, 0)),), hull="destroyer"):
    sim = CombatSimulation(time_step=1.0, decision_interval=1e9, seed=seed)
    for ship_id, pos in ships:
        sim.add_ship(create_ship_from_fleet_data(
            ship_id, hull, "alpha", FLEET, position=Vector3D(*pos), forward=Vector3D(1, 0, 0)))
    sim.add_ship(create_ship_from_fleet_data(
        "foe", "corvette", "beta", FLEET, position=Vector3D(2_000_000, 0, 0),
        forward=Vector3D(-1, 0, 0)))
    return sim


def _round(sim, pos=(100_000, 0, 0), vel=(-10_000, 0, 0), dry=False, blind=False, name="r1"):
    torp = Torpedo(specs=TorpedoSpecs.trident(), position=Vector3D(*pos),
                   velocity=Vector3D(*vel), target_id="tg",
                   guidance_mode=GuidanceMode.COLLISION)
    if dry:
        torp.lose_propellant(torp.propellant_kg)
    flight = TorpedoInFlight(torpedo_id=name, torpedo=torp, source_ship_id="foe")
    if blind:
        flight.heat_absorbed_j = TORPEDO_ELECTRONICS_THRESHOLD_J
        flight.is_disabled = True
        flight.seeker_kill_logged = True
        torp.guidance_mode = GuidanceMode.COAST
    sim.torpedoes.append(flight)
    return flight


def _events(sim, kind):
    return [e for e in sim.events if e.event_type == kind]


class TestSeekerFaultKick:
    def _kicks(self, dry=False, n=300):
        sim, out = _sim(), []
        for _ in range(n):
            torp = _round(sim, dry=dry).torpedo
            before, fuel = torp.velocity, torp.propellant_kg
            speed = sim._seeker_fault_kick(torp)
            out.append((torp.velocity - before, speed, fuel - torp.propellant_kg))
        return out

    def test_size_and_direction_are_random(self):
        kicks = self._kicks()
        speeds = [s for _, s, _ in kicks]
        assert all(0.0 <= s <= TORPEDO_FAULT_KICK_MAX_MS for s in speeds)
        assert min(speeds) < 0.1 * TORPEDO_FAULT_KICK_MAX_MS
        assert max(speeds) > 0.9 * TORPEDO_FAULT_KICK_MAX_MS
        assert all(dv.magnitude == pytest.approx(s, abs=1e-6) for dv, s, _ in kicks)
        # No favoured direction: every axis sees both signs about equally.
        for axis in ("x", "y", "z"):
            positive = sum(getattr(dv, axis) > 0 for dv, _, _ in kicks)
            assert 0.4 < positive / len(kicks) < 0.6, axis

    def test_kick_burns_the_propellant_it_takes(self):
        ve = TorpedoSpecs.trident().exhaust_velocity_kps * 1000.0
        mass = TorpedoSpecs.trident().mass_kg
        for _, speed, burnt in self._kicks(n=20):
            assert burnt == pytest.approx(mass * (1 - math.exp(-speed / ve)), rel=1e-6, abs=1e-6)

    def test_dry_round_gets_only_the_small_burst(self):
        speeds = [s for _, s, _ in self._kicks(dry=True)]
        assert 0.8 * TORPEDO_FAULT_KICK_DRY_MAX_MS < max(speeds) <= TORPEDO_FAULT_KICK_DRY_MAX_MS

    def test_rolls_follow_the_seed_and_never_touch_the_battle_rng(self):
        def kick(seed):
            sim = _sim(seed=seed)
            state = sim.rng.getstate()
            torp = _round(sim).torpedo
            before = torp.velocity
            sim._seeker_fault_kick(torp)
            assert sim.rng.getstate() == state
            return torp.velocity - before
        assert kick(3) == kick(3)
        assert (kick(3) - kick(4)).magnitude > 1e-3

    def test_blinding_by_pd_reports_the_kick(self):
        sim = _sim(hull="battleship")
        _round(sim, pos=(60_000, 0, 0), vel=(-1_000, 0, 0))
        for _ in range(20):
            sim.step()
        (event,) = _events(sim, SimulationEventType.PD_TORPEDO_DISABLED)
        assert 0.0 <= event.data["kick_ms"] <= TORPEDO_FAULT_KICK_MAX_MS
        assert math.hypot(*event.data["push"]) == pytest.approx(1.0, abs=2e-3)


class TestTankBreach:
    """The beam runs from the ship to the round; the round flies along -x."""

    def _heat(self, pos, heat_j, dry=False):
        sim = _sim(ships=(("tg", (0, 0, 0)), ("esc", (0, 80_000, 0))))
        flight = _round(sim, pos=pos, dry=dry)
        before = flight.torpedo.velocity
        fuel = flight.torpedo.propellant_kg
        sim._pd_heat_tank(sim.get_ship("esc" if pos[0] < 50_000 else "tg"), flight, heat_j)
        return sim, flight, flight.torpedo.velocity - before, fuel - flight.torpedo.propellant_kg

    def test_side_on_beam_vents_fuel_and_pushes_away_from_the_turret(self):
        sim, flight, dv, vented = self._heat((10_000, 0, 0), 1.1 * TORPEDO_TANK_BREACH_J)
        assert flight.tank_breached
        full = TorpedoSpecs.trident().propellant_mass_kg
        low, high = TORPEDO_TANK_VENT_SHARE
        assert low * full <= vented <= high * full
        assert dv.magnitude == pytest.approx(
            TORPEDO_TANK_VENT_VELOCITY_MS * vented / flight.torpedo.current_mass_kg)
        # The escort stands at +y: the round goes to -y, square to its course.
        assert dv.y < 0 and abs(dv.x) < 1e-6 * dv.magnitude
        (event,) = _events(sim, SimulationEventType.TORPEDO_TANK_BREACH)
        assert event.data["kick_ms"] == pytest.approx(dv.magnitude, abs=0.1)
        assert event.data["torpedo_id"] == "r1"
        assert event.data["push"] == pytest.approx([0.0, -1.0, 0.0], abs=1e-3)

    def test_only_once_per_round(self):
        sim, flight, _, _ = self._heat((10_000, 0, 0), 1.1 * TORPEDO_TANK_BREACH_J)
        velocity = flight.torpedo.velocity
        sim._pd_heat_tank(sim.get_ship("esc"), flight, 10 * TORPEDO_TANK_BREACH_J)
        assert flight.torpedo.velocity == velocity

    def test_beam_down_the_nose_never_reaches_the_tank(self):
        _, flight, dv, vented = self._heat((100_000, 0, 0), 20 * TORPEDO_TANK_BREACH_J)
        assert not flight.tank_breached and dv.magnitude == 0.0 and vented == 0.0

    def test_dry_round_has_nothing_to_vent(self):
        _, flight, dv, _ = self._heat((10_000, 0, 0), 20 * TORPEDO_TANK_BREACH_J, dry=True)
        assert not flight.tank_breached and dv.magnitude == 0.0

    def test_a_round_that_can_still_see_steers_back(self):
        """A breach is a nuisance to a guided round, not a kill: it nulls the
        push with the fuel it has left and hits a hull that holds course."""
        sim = _sim()
        sim.get_ship("tg").point_defense = []
        flight = _round(sim, pos=(200_000, 0, 0), vel=(-9_000, 0, 0))
        flight.torpedo.velocity = flight.torpedo.velocity + Vector3D(0, 120, 0)
        flight.tank_breached = True
        for _ in range(60):
            sim.step()
        assert _events(sim, SimulationEventType.TORPEDO_IMPACT)


class TestPointDefenceOnBlindedRounds:
    def _engaged(self, sim):
        sim.step()
        return [e.data["target_id"] for e in _events(sim, SimulationEventType.PD_ENGAGED)]

    def test_stays_on_a_blinded_round_that_will_hit(self):
        sim = _sim()
        _round(sim, blind=True)
        assert set(self._engaged(sim)) == {"r1"}

    def test_ignores_one_that_flies_past(self):
        sim = _sim()
        _round(sim, pos=(100_000, 5_000, 0), blind=True)
        assert self._engaged(sim) == []

    def test_fire_stops_once_its_course_is_sure_to_miss(self):
        """The same round, before and after it is pushed off the hull."""
        sim = _sim()
        flight = _round(sim, pos=(150_000, 0, 0), blind=True)
        assert set(self._engaged(sim)) == {"r1"}
        flight.torpedo.velocity = flight.torpedo.velocity + Vector3D(0, 60, 0)
        shots = len(_events(sim, SimulationEventType.PD_ENGAGED))
        assert len(self._engaged(sim)) == shots

    def test_dry_round_that_misses_is_left_alone(self):
        """An empty tank cannot steer back, seeker or not."""
        sim = _sim()
        _round(sim, pos=(100_000, 5_000, 0), dry=True)
        assert self._engaged(sim) == []
        sim = _sim()
        _round(sim, dry=True)
        assert set(self._engaged(sim)) == {"r1"}

    @pytest.mark.parametrize("ships", [
        (("tg", (0, 0, 0)),),
        (("tg", (0, 0, 0)), ("esc", (0, 20_000, 0))),
    ])
    def test_live_round_gets_what_it_needs_then_the_wreck(self, ships):
        """Beams a live round does not need this tick go to the wreck still on
        its way in, not to more beams on the live one."""
        sim = _sim(ships=ships)
        _round(sim, pos=(60_000, 0, 0), blind=True, name="wreck")
        live = _round(sim, pos=(90_000, 0, 0), name="live")
        live.heat_absorbed_j = 0.98 * TORPEDO_ELECTRONICS_THRESHOLD_J
        engaged = self._engaged(sim)
        assert set(engaged) == {"live", "wreck"}
        assert engaged.count("live") == 1

    def test_live_round_that_can_be_stopped_takes_every_beam_it_needs(self):
        sim = _sim(ships=(("tg", (0, 0, 0)), ("esc", (0, 20_000, 0))))
        _round(sim, pos=(150_000, 0, 0), blind=True, name="wreck")
        _round(sim, pos=(220_000, 0, 0), name="live")
        assert set(self._engaged(sim)) == {"live"}

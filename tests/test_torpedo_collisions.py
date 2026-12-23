"""
Rounds are solid to each other (CombatSimulation._torpedo_collisions,
_torpedo_fragments), and a ship therefore fires its tubes one after the other
(TUBE_STAGGER_S in src/torpedo_body.py).
"""

import json
import math
from itertools import combinations
from pathlib import Path

import pytest

from src import torpedo_body as tb
from src.physics import Vector3D
from src.simulation import (
    CombatSimulation, SimulationEventType, TorpedoInFlight, create_ship_from_fleet_data,
)
from src.torpedo import GuidanceMode, Torpedo, TorpedoSpecs

FLEET = json.loads((Path(__file__).parent.parent / "data" / "fleet_ships.json").read_text())


def _ship(sim, ship_id, hull, faction, pos, facing=1):
    ship = create_ship_from_fleet_data(ship_id, hull, faction, FLEET,
                                       position=Vector3D(*pos), forward=Vector3D(facing, 0, 0))
    sim.add_ship(ship)
    return ship


def _empty_space(seed=1):
    """Two ships well clear of what happens at the origin (but near enough
    that a round there still counts as in the battle)."""
    sim = CombatSimulation(time_step=1.0, decision_interval=1e9, seed=seed)
    _ship(sim, "a", "corvette", "alpha", (0, 200_000, 0))
    _ship(sim, "b", "corvette", "beta", (0, -200_000, 0), -1)
    return sim


def _drifting(sim, name, pos, vel=(0, 0, 0), source="b", nose=(1, 0, 0), dry=False):
    """A round with everything shut: it flies straight on."""
    torp = Torpedo(specs=TorpedoSpecs.trident(), position=Vector3D(*pos), velocity=Vector3D(*vel),
                   target_id="a" if source == "b" else "b", guidance_mode=GuidanceMode.COAST)
    if dry:
        torp.lose_propellant(torp.propellant_kg)
    flight = TorpedoInFlight(torpedo_id=name, torpedo=torp, source_ship_id=source)
    body = sim._torpedo_body(flight)
    body.nose, body.up = Vector3D(*nose), Vector3D(0, 0, 1)
    body.guidance_dead = flight.is_disabled = flight.seeker_kill_logged = True
    sim.torpedoes.append(flight)
    return flight


def _events(sim, kind):
    return [e for e in sim.events if e.event_type == kind]


def _nothing_happened(sim):
    kinds = (SimulationEventType.TORPEDO_INTERCEPTED, SimulationEventType.TORPEDO_BUMP,
             SimulationEventType.TORPEDO_DAMAGE, SimulationEventType.TORPEDO_TANK_BREACH)
    return not any(_events(sim, kind) for kind in kinds) and sim.metrics.total_torpedo_collided == 0


# =============================================================================
# Contact
# =============================================================================

class TestContact:
    @pytest.mark.parametrize("sources", [("b", "b"), ("b", "a")])       # friend or foe
    def test_two_rounds_meeting_at_speed_wreck_each_other(self, sources):
        """They pass through each other in mid-tick, far apart before and after."""
        sim = _empty_space()
        _drifting(sim, "r1", (-1_000, 0, 0), (2_000, 0, 0), source=sources[0], dry=True)
        _drifting(sim, "r2", (0, -500, 0), (0, 1_000, 0), source=sources[1], dry=True)
        sim.step()
        assert sim.torpedoes == [] and sim.metrics.total_torpedo_collided == 2
        lost = {e.data["torpedo_id"]: e.data for e in _events(sim, SimulationEventType.TORPEDO_INTERCEPTED)}
        assert {k: v["other_id"] for k, v in lost.items()} == {"r1": "r2", "r2": "r1"}
        for data in lost.values():
            assert data["cause"] == "collision"
            assert data["speed_ms"] == pytest.approx(math.hypot(2_000, 1_000), rel=1e-3)
        assert sim.metrics.total_torpedo_intercepted == 0       # nobody's kill
        assert all(s.pd_intercepts == 0 for s in sim.ships.values())

    def test_full_rounds_meeting_at_speed_are_both_gone_too(self):
        for seed in range(10):
            sim = _empty_space(seed)
            _drifting(sim, "r1", (-1_000, 0, 0), (2_000, 0, 0))
            _drifting(sim, "r2", (1_000, 0, 0), (-2_000, 0, 0))
            sim.step()
            assert sim.torpedoes == [] and sim.metrics.total_torpedo_collided == 2
            assert len(_events(sim, SimulationEventType.TORPEDO_INTERCEPTED)) == 2

    @pytest.mark.parametrize("meet", [
        {"pos": (0, -500, 200), "vel": (0, 1_000, 0)},      # 200 m above
        {"pos": (0, -1_500, 0), "vel": (0, 1_000, 0)},      # a second later
    ])
    def test_a_near_miss_is_a_miss(self, meet):
        sim = _empty_space()
        _drifting(sim, "r1", (-1_000, 0, 0), (2_000, 0, 0))
        _drifting(sim, "r2", **meet)
        sim.step()
        sim.step()
        assert len(sim.torpedoes) == 2 and _nothing_happened(sim)

    def test_long_thin_rounds_pass_side_by_side_but_not_through_each_other(self):
        """5 m apart: clear when they lie parallel, not when one lies across."""
        for nose, touched in (((1, 0, 0), False), ((0, 1, 0), True)):
            sim = _empty_space()
            _drifting(sim, "r1", (0, 0, 0))
            _drifting(sim, "r2", (0, 5, 0), nose=nose)
            sim.step()
            assert bool(_events(sim, SimulationEventType.TORPEDO_BUMP)) == touched

    @pytest.mark.parametrize("start_m", [4.0, 5.3, 6.0, 7.0])
    @pytest.mark.parametrize("across_m_s", [0.0, 0.25])
    def test_a_slow_touch_only_pushes_them_apart(self, start_m, across_m_s):
        """Whenever in the tick they meet, they bounce and do not pass through
        each other."""
        sim = _empty_space()
        r1 = _drifting(sim, "r1", (0, 0, 0), (1_000, 1.5, 0))
        r2 = _drifting(sim, "r2", (0, start_m, 0), (1_000, -1.5, across_m_s), dry=True)

        def momentum():
            return r1.torpedo.velocity * r1.torpedo.current_mass_kg + (
                r2.torpedo.velocity * r2.torpedo.current_mass_kg)

        before, v1, v2 = momentum(), r1.torpedo.velocity, r2.torpedo.velocity
        for _ in range(12):
            sim.step()
        assert sim.torpedoes == [r1, r2] and sim.metrics.total_torpedo_collided == 0
        (event,) = _events(sim, SimulationEventType.TORPEDO_BUMP)
        assert event.data["speed_ms"] == pytest.approx(math.hypot(3.0, across_m_s), abs=0.1)
        # Each is still on its own side, and they part.
        apart = r2.torpedo.position - r1.torpedo.position
        assert apart.y > 0.0 and apart.magnitude > 2 * tb.RADIUS_M
        assert (r2.torpedo.velocity - r1.torpedo.velocity).dot(apart) > 0.0
        assert (momentum() - before).magnitude < 1e-6 * before.magnitude
        # The light one is thrown further than the heavy one.
        kick1, kick2 = (r1.torpedo.velocity - v1).magnitude, (r2.torpedo.velocity - v2).magnitude
        assert kick2 > kick1 > 0.0

    def test_rounds_beside_their_rack_are_left_out(self):
        class _Separating:
            phase, active, ignition_t = "separate", True, None

        for waiting in (True, False):
            sim = _empty_space()
            r1 = _drifting(sim, "r1", (0, 0, 0))
            _drifting(sim, "r2", (0, 1, 0))
            if waiting:
                r1.torpedo.launch_seq = _Separating()
                assert r1.torpedo.in_launch_sequence
            sim._torpedo_collisions({f.torpedo_id: f.torpedo.position for f in sim.torpedoes}, 1.0)
            assert _nothing_happened(sim) == waiting

    @pytest.mark.parametrize("dry", [True, False])
    def test_the_order_of_the_rounds_does_not_matter(self, dry):
        def outcome(order):
            sim = _empty_space()
            rounds = {"r1": ((-1_000, 0, 0), (2_000, 0, 0)), "r2": ((0, -500, 0), (0, 1_000, 0)),
                      "r3": ((50_000, 0, 0), (0, 0, 0))}
            for name in order:
                _drifting(sim, name, *rounds[name], dry=dry)
            sim.step()
            return {f.torpedo_id for f in sim.torpedoes}, sim.metrics.total_torpedo_collided

        assert outcome(("r1", "r2", "r3")) == outcome(("r3", "r2", "r1")) == ({"r3"}, 2)


# =============================================================================
# Fragments
# =============================================================================

def _hurt(sim, flight):
    return flight not in sim.torpedoes or bool(
        flight.body.leaks or flight.body.motor_dead or flight.body.cause)


class TestFragments:
    def _struck(self, distance_m, n=200, dry=False):
        """How many of n neighbours at this distance the explosion harms."""
        sim, hurt = _empty_space(), 0
        for _ in range(n):
            sim.torpedoes.clear()
            burst = _drifting(sim, "burst", (0, 0, 0), dry=dry)
            other = _drifting(sim, "other", (0, distance_m, 0))
            # A live one: it has guidance to lose.
            other.is_disabled = other.seeker_kill_logged = other.body.guidance_dead = False
            sim._torpedo_lost(burst, "collision", {})
            hurt += _hurt(sim, other)
        return hurt

    def test_an_explosion_takes_its_neighbours_with_it_and_spares_the_distant(self):
        near, middle, far = self._struck(20.0), self._struck(90.0), self._struck(300.0)
        assert near == 200
        assert near > middle > far > 0
        assert middle / 200 == pytest.approx(1.0 - math.exp(-(tb.FRAGMENT_M / 90.0) ** 2), abs=0.12)
        assert self._struck(1_000.0) == 0

    def test_a_round_with_no_fuel_left_makes_no_fragments(self):
        assert self._struck(20.0, n=30, dry=True) == 0

    def test_a_distant_explosion_leaves_no_trace(self):
        """Not even on the dice."""
        sim = _empty_space()
        burst = _drifting(sim, "burst", (0, 0, 0))
        other = _drifting(sim, "other", (0, 1_000, 0))
        state, velocity = sim._damage_rng.getstate(), other.torpedo.velocity
        sim._torpedo_lost(burst, "collision", {})
        assert sim._damage_rng.getstate() == state
        assert sim.torpedoes == [other] and not _hurt(sim, other)
        assert other.torpedo.velocity == velocity

    def test_every_kind_of_harm_happens_and_none_is_point_defences_work(self):
        sim, seen = _empty_space(), set()
        for _ in range(200):
            sim.torpedoes.clear()
            burst = _drifting(sim, "burst", (0, 0, 0))
            other = _drifting(sim, "other", (0, 20, 0))
            other.is_disabled = other.seeker_kill_logged = other.body.guidance_dead = False
            other.hit_by = "a"
            sim._torpedo_lost(burst, "collision", {})
            seen.add("blown up" if other not in sim.torpedoes else "leak" if other.body.leaks
                     else "motor" if other.body.motor_dead else other.body.cause)
            assert other.is_disabled == other.body.guidance_dead == other.blast_blinded
        assert seen == {"blown up", "leak", "motor", "fragments"}
        assert sim.metrics.total_torpedo_intercepted == sim.metrics.total_torpedo_seeker_killed == 0
        assert _events(sim, SimulationEventType.PD_TORPEDO_DISABLED) == []
        assert all(s.pd_intercepts == s.pd_seeker_kills == 0 for s in sim.ships.values())
        blown = [e for e in _events(sim, SimulationEventType.TORPEDO_INTERCEPTED)
                 if e.data["cause"] == "fragments"]
        assert blown and all(e.data["fuel_kg"] > tb.MIN_BLAST_FUEL_KG for e in blown)

    def test_a_bunch_can_go_up_as_a_chain(self):
        """A round out of the first one's reach dies of the one in between."""
        chained = 0
        for seed in range(30):
            sim = _empty_space(seed)
            rounds = [_drifting(sim, f"r{i}", (0, 60.0 * i, 0)) for i in range(12)]
            assert 60.0 * 11 > 6.0 * tb.FRAGMENT_M
            sim._torpedo_lost(rounds[0], "collision", {})
            chained += _hurt(sim, rounds[-1])
            assert len(sim.torpedoes) == 12 - sim.metrics.total_torpedo_collided
            ids = [e.data["torpedo_id"] for e in _events(sim, SimulationEventType.TORPEDO_INTERCEPTED)]
            assert len(ids) == len(set(ids))
        assert chained > 0

    def test_two_neighbours_blowing_up_in_the_same_tick(self):
        """The first one's fragments may take the second before its own turn:
        it dies once, and is nobody's kill."""
        by_fragments = 0
        for seed in range(40):
            sim = _empty_space(seed)
            for name, y in (("r1", 0.0), ("r2", 30.0)):
                body = _drifting(sim, name, (0, y, 0)).body
                patch = body._patch(tb.FWD_TANK.name, 1)
                patch.wall_k, patch.radius_m, patch.flux, patch._flux_r = 700.0, 0.6, 1e6, 6e5
                body.lit = True
            sim._heat_torpedoes(1.0)
            assert sim.torpedoes == []
            blown = _events(sim, SimulationEventType.PD_TORPEDO_DESTROYED)
            struck = _events(sim, SimulationEventType.TORPEDO_INTERCEPTED)
            assert sorted(e.data["torpedo_id"] for e in blown + struck) == ["r1", "r2"]
            assert sim.metrics.total_torpedo_intercepted == len(blown)
            assert sim.metrics.total_torpedo_collided == len(struck)
            by_fragments += len(struck)
        assert 0 < by_fragments < 40


# =============================================================================
# One tube after the other
# =============================================================================

def _boats(n=1, dt=1.0, interval=30.0, hull="cruiser_torpedo", range_m=800_000):
    sim = CombatSimulation(time_step=dt, decision_interval=interval, seed=2)
    target = _ship(sim, "tg", "battleship", "alpha", (0, 0, 0))
    target.point_defense = []
    boats = [_ship(sim, f"boat{i}", hull, "beta", (range_m, 20_000 * i, 0), -1) for i in range(n)]
    return sim, boats


def _order(sim, boat, count):
    return sum(sim.inject_command(boat.ship_id, {
        "type": "launch_torpedo", "target_id": "tg", "queue_if_reloading": True})
        for _ in range(count))


def _gaps(times):
    times = sorted(times)
    return [b - a for a, b in zip(times, times[1:])]


class TestStaggeredLaunch:
    @pytest.mark.parametrize("dt", [1.0, 0.5])
    def test_a_salvo_leaves_and_lights_up_one_by_one_and_arrives_as_a_string(self, dt):
        sim, (boat,) = _boats(dt=dt)
        assert _order(sim, boat, 4) == 4
        rounds = {}
        for _ in range(int(200 / dt)):
            sim.step()
            rounds.update({f.torpedo_id: f for f in sim.torpedoes})
            lit = [(sim.current_time - f.torpedo.launch_seq.ignition_t, f.torpedo.position)
                   for f in sim.torpedoes if not f.torpedo.in_launch_sequence]
            for (age_a, a), (age_b, b) in combinations(lit, 2):
                gap = a.distance_to(b)
                assert gap > 30.0                       # never beside each other
                if min(age_a, age_b) > 20.0:
                    assert gap > 1_500.0
                if min(age_a, age_b) > 60.0:
                    assert gap > 5_000.0
            if len(rounds) == 4 and not sim.torpedoes:
                break
        assert len(rounds) == 4
        launched = [f.launch_time for f in rounds.values()]
        lit = [f.torpedo.launch_seq.ignition_t for f in rounds.values()]
        assert min(_gaps(launched)) >= tb.TUBE_STAGGER_S - 1e-9
        assert min(_gaps(lit)) >= tb.TUBE_STAGGER_S - 1e-9
        assert max(launched) - min(launched) <= 4 * tb.TUBE_STAGGER_S      # and no slower than that
        assert _nothing_happened(sim)
        assert len(_events(sim, SimulationEventType.TORPEDO_IMPACT)) == 4

    def test_launch_commands_in_one_tick_also_wait_for_each_other(self):
        """One plain command per round, as an outside client sends them."""
        sim, (boat,) = _boats()
        fire = {"type": "launch_torpedo", "target_id": "tg"}
        assert [sim.inject_command(boat.ship_id, fire) for _ in range(5)] == [True] * 4 + [False]
        assert len(sim.torpedoes) == 1
        rounds = {}
        for _ in range(20):
            sim.step()
            rounds.update({f.torpedo_id: f for f in sim.torpedoes})
        assert sorted(f.launch_time for f in rounds.values()) == [
            tube * tb.TUBE_STAGGER_S for tube in range(4)]
        lit = [f.torpedo.launch_seq.ignition_t for f in rounds.values()]
        assert min(_gaps(lit)) >= tb.TUBE_STAGGER_S - 1e-9
        assert sim.pending_torpedo_launches == []

    @pytest.mark.parametrize("dt", [1.0, 0.5])
    def test_the_ship_still_fires_everything_its_tubes_can(self, dt):
        """Two windows of 30 s at one round per tube and cooldown."""
        sim, (boat,) = _boats(dt=dt)
        (cooldown,) = {t.cooldown_seconds for t in boat.ready_torpedo_launchers}
        tubes, fired = len(boat.ready_torpedo_launchers), 0
        for window in range(2):
            capacity = sim.torpedo_launch_capacity(boat.ship_id)
            assert _order(sim, boat, capacity + 1) == capacity
            for _ in range(int(30 / dt)):
                sim.step()
            assert sim.metrics.total_torpedoes_launched == fired + capacity
            fired += capacity
            assert sim.pending_torpedo_launches == []
        assert fired == tubes * math.ceil(60.0 / cooldown)

    def test_ships_do_not_wait_for_each_other(self):
        sim, boats = _boats(n=2)
        for boat in boats:
            _order(sim, boat, 4)
        for _ in range(5):
            sim.step()
        launched = {b.ship_id: sorted(f.launch_time for f in sim.torpedoes
                                      if f.source_ship_id == b.ship_id) for b in boats}
        assert launched["boat0"] == launched["boat1"] and len(launched["boat0"]) == 4

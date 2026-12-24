"""
Drift tests: every quantitative claim in the LLM-facing doctrine must be tied
to the code (constant, closed form, or a small seeded run of the real engine).

The doctrine went stale once already because nothing bound prompt text to
behaviour: captains were told torpedo delta-v adds to closure (the engine
enforces a 12 km/s closure floor and a terminal burn instead), quoted PD
survival fractions that were never measured, and were never told that a
PD "kill" only blinds the torpedo. Each claim below names the prompt text it
guards. If a test here fails, fix the DOCTRINE or the model - never the test
alone.

Measured torpedo and point-defence numbers are not typed into prompts: they
are read from src/llm/torpedo_facts.json. A failing TestMeasuredFacts means
the engine moved: run scripts/torpedo_defence_facts.py (commands in its
docstring) and the texts follow.
"""

import json
import math
import re

import pytest

from src.physics import Vector3D
from src.pointdefense import PDLaser, PD_WALLPLUG_EFFICIENCY
from src.simulation import (
    CombatSimulation,
    Maneuver,
    ManeuverType,
    SimulationEventType,
    TorpedoInFlight,
    create_ship_from_fleet_data,
)
from src.torpedo import MIN_CLOSING_SPEED_KPS, Torpedo, TorpedoSpecs, GuidanceMode
from src.torpedo_body import guidance_fluence
from src.llm.prompts import (
    ADMIRAL_DOCTRINE,
    CAPTAIN_DOCTRINE,
    build_ship_capabilities_from_fleet,
    format_torpedo_threats,
    pd_doctrine_numbers,
)
from src.llm.torpedo_doctrine import MEASURED, closing_table_text


@pytest.fixture(scope="module")
def fleet():
    with open("data/fleet_ships.json") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def corvette_capabilities(fleet):
    return build_ship_capabilities_from_fleet(
        ship_name="TIS Wasp", ship_type="corvette", fleet_data=fleet,
        hull_integrity=100, heat_percent=0, delta_v_remaining=500,
        nose_armor=212, lateral_armor=36, tail_armor=42,
        heatsink_capacity=525, radiators_extended=False,
    )


def _build(sim, ship_id, stype, faction, fleet, x_km, vx_kps, fwd):
    ship = create_ship_from_fleet_data(
        ship_id, stype, faction, fleet,
        position=Vector3D(x_km * 1000.0, 0, 0),
        velocity=Vector3D(vx_kps * 1000.0, 0, 0),
        forward=Vector3D(fwd, 0, 0))
    sim.add_ship(ship)
    return ship


def _evade(ship):
    ship.current_maneuver = Maneuver(
        maneuver_type=ManeuverType.EVASIVE, start_time=0.0,
        duration=1e9, throttle=1.0)


def _ballistic_trident(range_m, closure_mps, target_id, disabled=False):
    """A Trident already up to speed, coasting dead-on at the target."""
    specs = TorpedoSpecs.from_fleet_data(
        warhead_yield_gj=0.0, penetrator_mass_kg=250.0, ammo_mass_kg=3600.0,
        exhaust_velocity_kps=8.0)
    torp = Torpedo(specs=specs, position=Vector3D(range_m, 0, 0),
                   velocity=Vector3D(-closure_mps, 0, 0), target_id=target_id)
    torp.armed = True
    torp.lose_propellant(1e9)      # dry: nothing left to explode
    torp.fuel_exhausted = True
    torp.guidance_mode = GuidanceMode.COAST
    return TorpedoInFlight(torpedo_id=f"t{range_m}", torpedo=torp,
                           source_ship_id="attacker", is_disabled=disabled)


def _run_torpedo_engagement(fleet, target_type, range_km, closure_kps,
                            evading, n_torps, seed, spacing_s=0.0,
                            max_t=400.0, pd=True):
    """Real launch -> guided flight -> PD -> impact, on the shipped engine.
    pd=False: what the round lands when nothing shoots at it."""
    sim = CombatSimulation(time_step=0.5, decision_interval=1e9, seed=seed)
    _build(sim, 'sh', 'cruiser_torpedo', 'beta', fleet,
           range_km, -closure_kps / 2, -1)
    target = _build(sim, 'tg', target_type, 'alpha', fleet,
                    0.0, closure_kps / 2, 1)
    if not pd:
        target.point_defense = []
    if evading:
        _evade(target)
    launched, next_t, impacts = 0, 0.0, []
    for _ in range(int(max_t / 0.5)):
        while launched < n_torps and sim.current_time >= next_t:
            if sim.inject_command('sh', {'type': 'launch_torpedo',
                                         'target_id': 'tg'}):
                launched += 1
                next_t = sim.current_time + spacing_s
            else:
                break
        for ev in sim.step():
            if ev.event_type == SimulationEventType.TORPEDO_IMPACT:
                impacts.append(ev.data)
        if launched >= n_torps and not sim.torpedoes:
            break
        if target.is_destroyed:
            break
    return impacts, target


def _pd_envelope_km(fleet):
    return PDLaser.from_fleet_data(fleet["weapon_types"]["pd_laser"]).range_km


def _torpedo_run(fleet, target_type, sep_km, ship_closure_kps=0.0, seed=11,
                 dt=0.5, max_t=600.0, sample=None):
    """
    One real launch, guided flight and PD engagement on the shipped engine.

    `sample(sim, target, torp_flight)` is called after every step while the
    round is in flight. Returns (blinded, n_operational_turrets).
    """
    sim = CombatSimulation(time_step=dt, decision_interval=1e9, seed=seed)
    _build(sim, 'sh', 'cruiser_torpedo', 'beta', fleet,
           sep_km, -ship_closure_kps / 2, -1)
    target = _build(sim, 'tg', target_type, 'alpha', fleet,
                    0.0, ship_closure_kps / 2, 1)
    _evade(target)
    n_turrets = len([p for p in (getattr(target, 'point_defense', []) or [])
                     if getattr(p, 'is_operational', True)])
    assert sim.inject_command('sh', {'type': 'launch_torpedo',
                                     'target_id': 'tg'}), "launch rejected"
    blinded = False
    while sim.current_time < max_t:
        for ev in sim.step():
            if ev.event_type == SimulationEventType.PD_TORPEDO_DISABLED:
                blinded = True
        if not sim.torpedoes:
            break
        if sample is not None:
            sample(sim, target, sim.torpedoes[0])
        if target.is_destroyed:
            break
    return blinded, n_turrets


def _closing_kps(torp, target):
    offset = target.position - torp.position
    if offset.magnitude <= 0:
        return 0.0
    return (torp.velocity - target.velocity).dot(offset.normalized()) / 1000.0


def _envelope_entry_speed_kps(fleet, sep_km, ship_closure_kps, seed=11):
    """Torpedo's own closing speed the first time it is inside the PD envelope."""
    envelope_km = _pd_envelope_km(fleet)
    found = []

    def sample(sim, target, tf):
        if found:
            return
        torp = tf.torpedo
        dist_km = torp.position.distance_to(target.position) / 1000.0
        if dist_km <= envelope_km:
            found.append(_closing_kps(torp, target))

    _torpedo_run(fleet, 'corvette', sep_km, ship_closure_kps, seed=seed,
                 sample=sample)
    assert found, "round never entered the PD envelope"
    return found[0]


def _blinded_before_impact_s(fleet, target_type, closing_kps):
    """Seconds before impact at which this hull, alone, blinds a dry round
    coasting straight at it (None: never)."""
    sim = CombatSimulation(time_step=0.5, decision_interval=1e9, seed=7)
    target = _build(sim, 'tg', target_type, 'alpha', fleet, 0, 0, 1)
    _build(sim, 'en', 'corvette', 'beta', fleet, 1500, 0, -1)
    tf = _ballistic_trident(_pd_envelope_km(fleet) * 1000 + 5000, closing_kps * 1000, 'tg')
    sim.torpedoes.append(tf)
    while tf in sim.torpedoes and sim.current_time < 200.0:
        sim.step()
        if tf.is_disabled:
            return tf.torpedo.position.distance_to(target.position) / (closing_kps * 1000)
    return None


def _triage_verdicts_over_flight(fleet, target_type, sep_km, seed=11,
                                 interval_s=10.0, ship_closure_kps=0.0):
    """
    ([(turrets_needed, turrets_owned)], blinded): the pairs the captain is
    actually shown while the round flies, and whether the engine then blinds
    it. Read straight out of LLMCaptain._build_tactical_status so the test
    exercises the shipped display.
    """
    from src.llm.captain import LLMCaptain, LLMCaptainConfig

    cfg = LLMCaptainConfig(name="V", ship_name="TIS V", model="scripted",
                           ship_type=target_type, fleet_data=fleet)
    captain = LLMCaptain(cfg, client=None)
    verdicts = []

    def sample(sim, target, tf):
        if tf.is_disabled:
            return
        if abs(sim.current_time % interval_s) > 0.3 or sim.current_time <= 0:
            return
        status = captain._build_tactical_status(target, sim.get_ship('sh'), sim)
        for threat in status.get("torpedo_threats") or []:
            needed = threat.get("pd_turrets_needed")
            own = threat.get("own_pd_turrets")
            if needed is not None and own is not None:
                verdicts.append((needed, own))

    blinded, _ = _torpedo_run(fleet, target_type, sep_km, ship_closure_kps, seed=seed, sample=sample)
    return verdicts, blinded


def _admiral_with_tubes(fleet):
    from src.llm.prompts import build_admiral_static
    return " ".join(build_admiral_static(
        "A", "alpha", fleet, None, phase="directive",
        battle_classes={"ours": ["corvette", "battlecruiser"], "theirs": ["corvette"]}).split())


# =============================================================================
# Point defense: closed-form numbers quoted to both roles
# =============================================================================

class TestPDDoctrineNumbers:
    """Guards the PD block in format_weapon_groups_for_prompt and the
    '=== TORPEDO DEFENSE ===' / 'TORPEDO WARFARE' doctrine sections."""

    def test_pd_numbers_come_from_fleet_data(self, fleet):
        pd = pd_doctrine_numbers(fleet)
        spec = fleet["weapon_types"]["pd_laser"]
        assert pd["range_km"] == spec["range_km"]
        assert pd["power_mw"] == spec["power_draw_mw"]

    def test_most_of_the_light_lands_in_the_last_100_km(self, fleet, corvette_capabilities):
        """Both roles: allied beams count 'most in the last 100' km."""
        laser = PDLaser.from_fleet_data(fleet["weapon_types"]["pd_laser"])
        v = MIN_CLOSING_SPEED_KPS * 1000.0
        assert laser.fluence_before_impact(100.0, v) > 0.6 * laser.fluence_before_impact(laser.range_km, v)
        assert "most in the last 100" in corvette_capabilities
        assert "most of the effect comes in the last 100" in _admiral_with_tubes(fleet)

    def test_turret_table_is_the_closed_form(self, fleet, corvette_capabilities):
        """'1 up to N km/s, 2 up to M, ...': at each row's closing speed that many
        turrets put just enough light through the nose in time. Every surface
        that quotes the table quotes this one."""
        from src.llm.fleet_draft import _selection_prompt
        pd = pd_doctrine_numbers(fleet)
        laser = PDLaser.from_fleet_data(fleet["weapon_types"]["pd_laser"])
        table = pd["closing_table"]
        assert [r["turrets"] for r in table] == [1, 2, 3, 4]
        assert [r["closing_kps"] for r in table] == sorted(r["closing_kps"] for r in table)
        for r in table:
            light = r["turrets"] * laser.fluence_before_impact(laser.range_km, r["closing_kps"] * 1000.0)
            assert light == pytest.approx(guidance_fluence(), rel=1e-3)
        text = closing_table_text(pd)
        for r in table:                          # rounded down: never more than the engine does
            assert f"{r['turrets']} up to {math.floor(r['closing_kps'])}" in text
        assert corvette_capabilities.count(text) == 2       # the PD block and the torpedo block
        assert text in _admiral_with_tubes(fleet)
        assert text in _selection_prompt("A", "alpha", 150, 8, "", 500.0)

    def test_the_side_is_thinner_than_the_nose(self, corvette_capabilities):
        """Both roles: an ally off to the side 'burns its thin flank'."""
        assert guidance_fluence(from_ahead=False) < guidance_fluence()
        assert "burns its thin flank and its fuel tank" in corvette_capabilities
        assert "burns its thin flank and its fuel tank" in " ".join(ADMIRAL_DOCTRINE.split())

    def test_doctrine_names_the_torpedos_closure_not_the_ships(self, fleet):
        """
        Both doctrines must say WHICH closure sizes point defense.

        Guards the reframing: torpedo guidance holds a fuelled round at
        MIN_CLOSING_SPEED_KPS however slowly the two hulls approach, so the
        hull-to-hull range rate is the wrong number to judge PD with.
        """
        assert "THE CLOSURE THAT SIZES YOUR PD IS THE TORPEDO'S" in CAPTAIN_DOCTRINE
        assert "INBOUND ORDNANCE" in CAPTAIN_DOCTRINE, (
            "captain is told to use a threat-line figure that is never named"
        )
        assert "NOT BY FLEET-TO-FLEET CLOSURE" in ADMIRAL_DOCTRINE
        # The bare form ("one turret blinds N km/s of closure") was read against
        # the range rate between the hulls: it must not come back.
        for doctrine in (CAPTAIN_DOCTRINE, ADMIRAL_DOCTRINE):
            assert not re.search(r"blinds?\s+~?[\d.]+\s+km/s\s+of\s+closure", doctrine)
        # The admiral's copies must be interpolated, not re-typed as literals
        # that can drift away from the model.
        for placeholder in ("{pd_closure_floor_kps", "{pd_closing_table}", "{pd_late_blind}",
                            "{pd_escorts}", "{pd_wall_break}", "{pd_fleet_defence}"):
            assert placeholder in ADMIRAL_DOCTRINE, (
                f"{placeholder} was replaced by a hardcoded number"
            )

    def test_closure_floor_is_what_pd_actually_faces(self, fleet):
        """
        Doctrine: 'guidance holds a fuelled round at >=12 km/s however slowly the
        two ships approach'. Measured on the engine, not asserted from the
        constant: launch at 500 km with the two hulls at rest relative to each
        other and check the speed the round crosses the PD envelope at.
        """
        pd = pd_doctrine_numbers(fleet)
        assert pd["closure_floor_kps"] == MIN_CLOSING_SPEED_KPS

        entry = _envelope_entry_speed_kps(fleet, sep_km=500.0,
                                          ship_closure_kps=0.0, seed=11)
        assert entry >= MIN_CLOSING_SPEED_KPS - 1.0, (
            f"a round launched at 500 km now enters the PD envelope at "
            f"{entry:.1f} km/s, below the {MIN_CLOSING_SPEED_KPS} km/s floor the "
            "doctrine quotes"
        )

        # ...and the hull-to-hull rate genuinely does not govern it: a large
        # change in ship closure must not move envelope-entry speed much.
        entry_fast = _envelope_entry_speed_kps(fleet, sep_km=500.0,
                                               ship_closure_kps=6.0, seed=11)
        assert abs(entry_fast - entry) < 4.0, (
            "envelope-entry speed now tracks ship-to-ship closure - the doctrine "
            "tells captains it does not"
        )

    def test_the_spec_says_whether_this_hull_can_blind_a_normal_round(self, fleet):
        """'a round launched from rest arrives at about that, and your PD can /
        CANNOT blind one' follows the turrets fitted and the laser."""
        def text(laser_power):
            data = json.loads(json.dumps(fleet))
            data["weapon_types"]["pd_laser"]["power_draw_mw"] *= laser_power
            return data, build_ship_capabilities_from_fleet(
                ship_name="TIS Wasp", ship_type="corvette", fleet_data=data,
                hull_integrity=100, heat_percent=0, delta_v_remaining=500,
                nose_armor=212, lateral_armor=36, tail_armor=42,
                heatsink_capacity=525, radiators_extended=False)
        for laser_power in (0.1, 1.0, 10.0):
            data, spec = text(laser_power)
            need = pd_doctrine_numbers(data)["turrets_to_blind_at_floor"]
            assert "closing X km/s" in spec, "the table has no stated input"
            said = "your PD can blind one" if need <= 1 else f"your PD CANNOT ({need} needed) blind one"
            assert said in spec, (laser_power, need)

    @pytest.mark.usefixtures("all_round_fire")  # head-on scenario; see tests/conftest.py
    @pytest.mark.parametrize("turrets,hull", [
        (1, "corvette"), (2, "destroyer"), (3, "battleship"), (4, "dreadnought")])
    def test_the_table_is_what_the_engine_does(self, fleet, turrets, hull):
        """'Turrets that must bear on ONE round to blind it just before impact',
        with all-round fire so every fitted turret bears; that the count is of
        turrets that BEAR is pinned under arcs by
        tests/test_fixes_arcs_review.py::TestCommanderNumbersUnderArcs."""
        row = next(r for r in pd_doctrine_numbers(fleet)["closing_table"] if r["turrets"] == turrets)
        slower, at, faster = (_blinded_before_impact_s(fleet, hull, f * row["closing_kps"])
                              for f in (0.7, 1.0, 1.5))
        assert at is not None and 0.0 < at < 4.0, at         # blinded, and only just
        assert slower > at + 0.5                              # a slower round (or more turrets): earlier
        assert faster is None or faster < 1.0                 # a faster one: too late to matter

    def test_pd_triage_verdict_is_not_optimistic(self, fleet):
        """
        The per-turn threat line must not tell a hull it can blind a round it
        then does not blind.

        Regression: the triage used the torpedo's INSTANTANEOUS closing speed.
        Shortly after launch a still-burning round is slow, so the closed form
        promised a kill at the FIRST checkpoint - the one decision the captain
        actually gets.
        """
        pd = pd_doctrine_numbers(fleet)
        fast = pd["closing_table"][0]["closing_kps"] * 1.6
        verdicts, blinded = _triage_verdicts_over_flight(
            fleet, 'corvette', sep_km=500.0, ship_closure_kps=fast)
        assert verdicts and all(needed > own for needed, own in verdicts), verdicts
        assert not blinded
        # From rest the line follows what one turret does to a round at the floor.
        verdicts, blinded = _triage_verdicts_over_flight(fleet, 'corvette', sep_km=500.0)
        assert verdicts
        can = pd["turrets_to_blind_at_floor"] <= 1
        assert (verdicts[0][0] <= verdicts[0][1]) is can
        assert blinded or not can

    def test_a_round_too_close_to_blind_is_said_so(self):
        """No turret count is quoted for a round no turret can blind in time."""
        from src.torpedo_link import PD_TOO_LATE
        text = format_torpedo_threats([
            {"distance_km": 20.0, "closing_kps": 14.0, "eta_seconds": 1.4, "source": "X",
             "pd_turrets_needed": PD_TOO_LATE, "own_pd_turrets": 2}])
        assert "too close for PD to blind in time" in text
        assert str(PD_TOO_LATE) not in text

    def test_waste_heat_is_30_mw_per_firing_turret(self, fleet):
        """Doctrine (captain block + admiral): '~30 MW hull heat per turret' -
        Terra Invicta's PointDefenseLaserTurret (50 MJ shot / 0.25 efficiency
        every 5 s -> 150 MJ of heat per cycle), charged by the engine per burst."""
        pd = pd_doctrine_numbers(fleet)
        assert abs(pd["waste_heat_mw"] - 30.0) < 1.0, (
            f"waste heat per turret is now {pd['waste_heat_mw']:.1f} MW"
        )
        laser = PDLaser.from_fleet_data(fleet["weapon_types"]["pd_laser"])
        assert laser.waste_heat_w() == pytest.approx(
            laser.shot_power_mj * 1e6 / PD_WALLPLUG_EFFICIENCY
            * (1 - PD_WALLPLUG_EFFICIENCY) / laser.cooldown_s)
        # The engine charges exactly that per burst.
        ship = create_ship_from_fleet_data("d", "destroyer", "alpha", fleet)
        cap = ship.power_system.weapon_capacitors[ship.point_defense[0].turret_name]
        assert cap.calculate_heat_generated() / laser.cooldown_s == pytest.approx(
            pd["waste_heat_mw"])
        assert "{pd_heat_mw:.0f} MW hull heat per firing turret" in ADMIRAL_DOCTRINE

    def test_guided_arrival_band_13_to_27_kps(self, fleet):
        """Doctrine: 'guided torpedoes arrive at 13-27 km/s'. Anchored by the
        band's two ends: a zero-closure launch and a 26 km/s head-on."""
        impacts_slow, _ = _run_torpedo_engagement(
            fleet, 'destroyer', 400, 0.0, True, 1, seed=101, pd=False)
        impacts_fast, _ = _run_torpedo_engagement(
            fleet, 'destroyer', 400, 26.0, True, 1, seed=102, max_t=120.0, pd=False)
        assert impacts_slow and impacts_fast, "reference launches must connect"
        v_slow = impacts_slow[0]['impact_speed_kps']
        v_fast = impacts_fast[0]['impact_speed_kps']
        assert 12.5 <= v_slow <= 14.5, f"slow-end anchor moved: {v_slow:.1f} km/s"
        assert 25.0 <= v_fast <= 29.0, f"fast-end anchor moved: {v_fast:.1f} km/s"
        assert "13-27 km/s" in CAPTAIN_DOCTRINE
        assert "13-27 km/s" in ADMIRAL_DOCTRINE


# =============================================================================
# Torpedo capability block (captain) and Trident doctrine (admiral)
# =============================================================================

class TestTorpedoDoctrineNumbers:
    def test_trident_stats_quoted_from_fleet_data(self, fleet, corvette_capabilities):
        wt = fleet["weapon_types"]["torpedo_launcher"]
        text = corvette_capabilities
        assert f"{wt['penetrator_mass_kg']:.0f} kg kinetic penetrator" in text
        assert f"{wt['delta_v_kps']} km/s own delta-v" in text
        assert f"Reload {wt['cooldown_s']}s" in text
        assert f"{wt['magazine']} rounds per launcher" in text

    def test_cruise_floor_quoted_matches_guidance_constant(self, corvette_capabilities):
        """Block: 'Guidance never lets closure drop below ~12 km/s'."""
        assert MIN_CLOSING_SPEED_KPS == 12.0
        assert "drop below ~12 km/s" in " ".join(corvette_capabilities.split())

    def test_impact_energy_anchors_match_ke_formula(self, fleet, corvette_capabilities):
        """The GJ figures are computed from 0.5*m*v^2 at the measured speeds,
        so they can only drift if the anchors or the penetrator mass move."""
        pen = fleet["weapon_types"]["torpedo_launcher"]["penetrator_mass_kg"]

        def ke(v_kps):
            return 0.5 * pen * (v_kps * 1000) ** 2 / 1e9

        for v_kps, gj in ((13.3, 22), (13.5, 23), (15.7, 31), (27.3, 93), (18.0, 40)):
            assert round(ke(v_kps)) == gj
            assert f"km/s = ~{gj} GJ" in re.sub(r" +", " ", corvette_capabilities)
            assert f"~{gj} GJ" in ADMIRAL_DOCTRINE

    @pytest.mark.parametrize("closing_kps,quoted_gj", [
        (0.0, 22), (5.0, 23), (12.0, 31), (26.0, 93)])
    def test_the_quoted_energies_are_what_a_launch_lands(self, fleet, closing_kps, quoted_gj):
        """Block and admiral doctrine: the impact energy by closing speed at
        launch, 400 km at a 2g hull - real engine, nothing shooting at it."""
        impacts, _ = _run_torpedo_engagement(
            fleet, 'destroyer', 400, closing_kps, True, 1, seed=1, max_t=150.0, pd=False)
        assert len(impacts) == 1
        assert impacts[0]['total_damage_gj'] == pytest.approx(quoted_gj, rel=0.1)

    def test_receding_evader_escapes(self, fleet):
        """Block: 'a target opening at 3 km/s that evades, or at 5 km/s that only
        coasts, outlasts the round's delta-v' (0 of 8 seeds hit either; evading at
        2 km/s 3 of 8 did, coasting at 4 km/s 2 of 8)."""
        for evading, opening_kps in ((True, 3.0), (False, 5.0)):
            impacts, target = _run_torpedo_engagement(
                fleet, 'destroyer', 400, -opening_kps, evading, 1, seed=111, max_t=600.0)
            assert impacts == [], "receding targets no longer escape - retune doctrine"
            assert not target.is_destroyed

    def test_launch_ranges_quoted(self, fleet, corvette_capabilities):
        """Both roles: 'closing at 5 km/s rounds reach from 200 to 2400 km, but
        from 200 km there is no room to build speed (~10 GJ). From rest they
        reach ~1300 km; further out an evading 2g hull starts to outrun them.'"""
        text = " ".join(corvette_capabilities.split())
        assert "closing at 5 km/s rounds reach from 200 to 2400 km" in text
        assert "From rest they reach ~1300 km" in text
        assert "From rest they reach ~1300 km" in " ".join(ADMIRAL_DOCTRINE.split())

        def gj(range_km, closing):
            impacts, _ = _run_torpedo_engagement(
                fleet, 'destroyer', range_km, closing, True, 1, seed=1, max_t=900.0, pd=False)
            return impacts[0]['total_damage_gj'] if impacts else None
        assert gj(200, 5.0) == pytest.approx(10.0, abs=1.0)
        assert gj(2400, 5.0) > 30.0
        assert gj(1300, 0.0) > 15.0
        assert gj(2400, 0.0) is None

    def test_a_lone_round_is_stopped_and_a_salvo_is_not(self, fleet, corvette_capabilities):
        """Block: 'A lone round is stopped, a SALVO is not' - one round launched
        from rest does not get through a destroyer's own PD, several of a sized
        salvo do (that the salvo kills: TestMeasuredFacts)."""
        assert "A lone round is stopped, a SALVO is not" in corvette_capabilities
        lone = [len(_run_torpedo_engagement(fleet, 'destroyer', 450, 0.0, True, 1, seed=s)[0])
                for s in (21, 22, 23)]
        assert sum(lone) <= 1, lone
        n = MEASURED["sizing"]["450|0"]["destroyer"]
        salvo = [len(_run_torpedo_engagement(
            fleet, 'destroyer', 450, 0.0, True, n, seed=s, max_t=300.0)[0]) for s in (21, 22, 23)]
        assert min(salvo) >= 2, salvo


# =============================================================================
# Blinding vs stopping - the core PD doctrine claim
# =============================================================================

class TestBlindingIsNotStopping:
    def test_blinded_torpedo_still_hits_nonmaneuvering_ship(self, fleet):
        """Doctrine: a blinded round 'can still hit' - one that keeps coasting
        dead-on strikes a ship that stays on its line."""
        sim = CombatSimulation(time_step=0.5, decision_interval=1e9, seed=5)
        target = _build(sim, 'tg', 'destroyer', 'alpha', fleet, 0, 0, 1)
        target.point_defense = []  # nothing left to shave it
        _build(sim, 'en', 'corvette', 'beta', fleet, 900, 0, -1)
        sim.torpedoes.append(
            _ballistic_trident(30_000, 12_000, 'tg', disabled=True))
        hit = False
        for _ in range(30):
            for ev in sim.step():
                if ev.event_type == SimulationEventType.TORPEDO_IMPACT:
                    hit = True
        assert hit, "a dead-on blinded round no longer hits a ship that stays on its line"

    def test_what_a_dying_guidance_leaves_behind(self, fleet):
        """Both roles: 'thrown off course, motor stuck or tumbling' - over a few
        seeds the engine's fault rolls leave rounds with a stuck motor or
        thrusters, and rounds that end up pointing away from their course."""
        stuck, tumbled = 0, 0
        for seed in range(1, 13):
            sim = CombatSimulation(time_step=0.5, decision_interval=1e9, seed=seed)
            target = _build(sim, 'tg', 'battleship', 'alpha', fleet, 0, 0, 1)
            target.point_defense = []
            _build(sim, 'sh', 'cruiser_torpedo', 'beta', fleet, 500, 0, -1)
            assert sim.inject_command('sh', {'type': 'launch_torpedo', 'target_id': 'tg'})
            while sim.torpedoes and sim.torpedoes[0].torpedo.position.distance_to(target.position) > 60e3:
                sim.step()
            flight = sim.torpedoes[0]
            sim._torpedo_lose_guidance(flight, 'burn_through')
            s = flight.body.stuck
            stuck += bool(s.throttle > 0.0 or s.rcs)
            for _ in range(8):
                if flight in sim.torpedoes:
                    sim.step()
            nose = flight.body.nose
            course = (flight.torpedo.velocity - target.velocity).normalized()
            tumbled += nose is not None and nose.dot(course) < math.cos(math.radians(30))
        assert stuck >= 2 and tumbled >= 2, (stuck, tumbled)
        assert "motor stuck or tumbling" in build_ship_capabilities_from_fleet(
            ship_name="T", ship_type="destroyer", fleet_data=fleet, hull_integrity=100,
            heat_percent=0, delta_v_remaining=500, nose_armor=100, lateral_armor=26,
            tail_armor=26, heatsink_capacity=525, radiators_extended=False)

    def test_point_defence_blows_up_rounds_that_still_carry_fuel(self, fleet):
        """Doctrine: 'blows up some that still carry fuel'."""
        assert "blows up some that still carry fuel" in " ".join(CAPTAIN_DOCTRINE.split())
        gone = []
        for seed in range(1, 5):
            sim = CombatSimulation(time_step=0.5, decision_interval=1e9, seed=seed)
            _evade(_build(sim, 'tg', 'battleship', 'alpha', fleet, 0, 6.0, 1))
            _build(sim, 'sh', 'cruiser_torpedo', 'beta', fleet, 500, -6.0, -1)
            assert sim.inject_command('sh', {'type': 'launch_torpedo', 'target_id': 'tg'})
            for _ in range(200):
                gone += [ev.data["fuel_kg"] for ev in sim.step()
                         if ev.event_type == SimulationEventType.PD_TORPEDO_DESTROYED]
                if not sim.torpedoes:
                    break
        assert gone and all(fuel > 0 for fuel in gone), gone

    def test_evasion_dodges_a_blinded_torpedo(self, fleet):
        """Doctrine: 'It cannot follow you: EVADE takes you off its line if there
        is time'. The same dead-on round, blinded far out."""
        sim = CombatSimulation(time_step=0.5, decision_interval=1e9, seed=5)
        target = _build(sim, 'tg', 'destroyer', 'alpha', fleet, 0, 0, 1)
        target.point_defense = []
        _evade(target)
        _build(sim, 'en', 'corvette', 'beta', fleet, 900, 0, -1)
        sim.torpedoes.append(
            _ballistic_trident(250_000, 12_000, 'tg', disabled=True))
        hit = False
        for _ in range(120):
            for ev in sim.step():
                if ev.event_type == SimulationEventType.TORPEDO_IMPACT:
                    hit = True
        assert not hit, (
            "an evading ship was hit by a wreck blinded 250 km out - either "
            "evasion regressed or the doctrine's dodge claim is wrong"
        )


# =============================================================================
# Displays: the data contract behind the awareness sections
# =============================================================================

class TestThreatDisplayContract:
    def test_enriched_fields_are_rendered(self):
        text = format_torpedo_threats([
            {"distance_km": 180.0, "closing_kps": 22.4, "eta_seconds": 8.0,
             "source": "HFS Sonnet5", "est_impact_gj": 63.0,
             "nez_inside": True, "pd_turrets_needed": 5, "own_pd_turrets": 2},
            {"distance_km": 90.0, "closing_kps": 12.0, "eta_seconds": 8.0,
             "source": "HFS Sonnet5", "blinded": True},
        ])
        assert "est ~63 GJ" in text
        assert "NEZ: CANNOT be outrun" in text
        assert "blinding it takes ~5 PD turrets, you have 2" in text
        assert "CANNOT stop it" in text
        assert "BLINDED torpedo" in text
        assert "moving off its line makes it miss" in text   # cmdcap: a fact, not "KEEP MANEUVERING"

    @pytest.mark.usefixtures("all_round_fire")  # exact head-on scenario; see tests/conftest.py
    def test_live_sim_populates_enrichment(self, fleet):
        """captain._build_tactical_status must fill the enriched keys from the
        engine's own threat evaluation, not leave the renderer starved."""
        from unittest.mock import Mock
        from src.llm.captain import LLMCaptain, LLMCaptainConfig

        sim = CombatSimulation(time_step=0.5, decision_interval=1e9, seed=42)
        target = _build(sim, 'tg', 'destroyer', 'alpha', fleet, 0, 6.0, 1)
        _build(sim, 'sh', 'cruiser_torpedo', 'beta', fleet, 400, -6.0, -1)
        assert sim.inject_command('sh', {'type': 'launch_torpedo',
                                         'target_id': 'tg'})
        for _ in range(20):
            sim.step()

        captain = LLMCaptain(
            LLMCaptainConfig(name="C", ship_name="tg", ship_type="destroyer",
                             fleet_data=fleet),
            client=Mock(),
        )
        tactical = captain._build_tactical_status(target, None, sim)
        threats = tactical["torpedo_threats"]
        assert threats, "live torpedo did not reach the threat display"
        t = threats[0]
        for key in ("est_impact_gj", "nez_inside", "pd_turrets_needed",
                    "own_pd_turrets", "blinded"):
            assert key in t, f"threat enrichment lost key {key!r}"
        assert t["own_pd_turrets"] == 2  # destroyer mounts 2 PD turrets
        assert t["nez_inside"] is True  # closing Trident vs 2g hull

        status = captain._build_ship_status(target)
        assert status["pd_turrets_total"] == 2
        assert status["pd_turrets_operational"] == 2

    def test_admiral_sees_torpedoes_and_magazines(self, fleet):
        from unittest.mock import Mock
        from src.llm.admiral import AdmiralConfig, LLMAdmiral
        from src.llm.captain import LLMCaptain, LLMCaptainConfig

        sim = CombatSimulation(time_step=0.5, decision_interval=1e9, seed=42)
        _build(sim, 'tg', 'destroyer', 'alpha', fleet, 0, 6.0, 1)
        _build(sim, 'sh', 'cruiser_torpedo', 'beta', fleet, 400, -6.0, -1)
        assert sim.inject_command('sh', {'type': 'launch_torpedo',
                                         'target_id': 'tg'})
        for _ in range(10):
            sim.step()

        admiral = LLMAdmiral(AdmiralConfig(name="A", model="m"),
                             faction="beta", client=Mock(), fleet_data=fleet)
        captain = LLMCaptain(
            LLMCaptainConfig(name="B", ship_name="sh",
                             ship_type="cruiser_torpedo", fleet_data=fleet),
            client=Mock(),
        )
        captain.ship_id = 'sh'
        snap = admiral._build_snapshot(sim, [captain])

        friendly = snap.friendly_ships[0]
        # 4 launchers x 12 rounds (per-slot magazine override) minus 1 fired
        assert friendly.torpedoes_remaining == 47
        assert friendly.pd_turrets_total == 4
        torp_snaps = [p for p in snap.projectiles
                      if "orpedo" in p.weapon_type]
        assert torp_snaps, "in-flight torpedo invisible to the admiral"
        assert "guided" in torp_snaps[0].weapon_type


# =============================================================================
# Formation doctrine (admiral)
# =============================================================================

def _defence_script():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "torpedo_defence_facts", "scripts/torpedo_defence_facts.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestMeasuredFacts:
    """src/llm/torpedo_facts.json: the measured salvo, escort, wall and sizing
    numbers. They are this engine's (part of them flown again here), the
    prompts quote them, and what the prompts conclude from them holds."""

    STALE = "the engine moved - run scripts/torpedo_defence_facts.py"

    def test_salvo_and_escort_numbers_are_this_engine(self):
        s = _defence_script()
        assert MEASURED["runs"] == len(s.SEEDS)
        for closing, escorts in ((0.0, 0), (5.0, 0), (5.0, 4)):
            rows = [s.engage("battleship", 1200.0, closing, 6, seed, escorts=escorts)
                    for seed in s.SEEDS]
            want = MEASURED["escorts"][f"{closing:g}|{escorts}"]
            assert sum(r["hits"] for r in rows) == pytest.approx(want["hits"], abs=2), self.STALE
            assert sum(r["killed"] for r in rows) == pytest.approx(want["killed"], abs=1), self.STALE

    def test_sizing_is_this_engine(self):
        """The quoted salvo killed in every run; one round less did not."""
        s = _defence_script()

        def kills(hull, case, rounds):
            rng, closing = (float(x) for x in case.split("|"))
            return sum(s.engage(hull, rng, closing, rounds, seed)["killed"] for seed in s.SEEDS)
        for case, hull in (("450|0", "destroyer"), ("1200|5", "destroyer"), ("1200|5", "dreadnought")):
            n = MEASURED["sizing"][case][hull]
            assert kills(hull, case, n) == len(s.SEEDS), self.STALE
            assert kills(hull, case, n - 1) < len(s.SEEDS), self.STALE

    def test_late_blinding_is_this_engine(self):
        s = _defence_script()
        late = MEASURED["late_blind"]
        runs = 20
        for key in (k for k in late if k != "runs"):
            hits = sum(s.late_blind(float(key), seed) for seed in range(1, runs + 1))
            assert hits / runs == pytest.approx(late[key] / late["runs"], abs=0.25), self.STALE

    def test_the_copies_are_the_two_fleet_fixtures(self):
        s = _defence_script()
        assert s.copied() == {k: MEASURED[k] for k in ("wall_fleet", "link")}, (
            "run scripts/torpedo_defence_facts.py --copy-only")

    def test_the_prompts_quote_them(self, fleet, corvette_capabilities):
        from src.llm import torpedo_doctrine as D
        from src.llm.admiral_tools import ADMIRAL_TOOLS
        issue = next(x for x in ADMIRAL_TOOLS if x["function"]["name"] == "issue_order")
        tool = issue["function"]["parameters"]["properties"]["torpedo_salvo"]["description"]
        admiral = _admiral_with_tubes(fleet)
        for text in (tool, admiral, corvette_capabilities):
            assert D.salvo_fact() in text
        from src.llm import prompts
        assert D.attack_run_fact() in admiral and D.attack_run_fact() in prompts.TORPEDO_TACTICS_BLOCK
        for fact in (D.escort_fact(), D.ring_fact(), D.wall_break_fact(), D.late_blind_fact()):
            assert fact in admiral
        assert D.late_blind_fact() in corvette_capabilities
        dd, big = D.sizing("450|0")
        assert f"{dd} rounds kill a destroyer and {big} anything up to a dreadnought" in admiral
        assert f"{dd} rounds kill a destroyer, {big} anything" in tool
        assert "{} and {} do; 1-2 rounds wound only".format(*D.sizing("1200|5")) in admiral
        s = MEASURED["salvo"]
        assert D.salvo_fact().startswith(f"4 together -> {s['together']}/{s['launched']} hit")

    def test_attack_run_numbers_are_this_engine(self):
        s = _defence_script()
        a = MEASURED["attack_run"]
        assert a["runs"] == len(s.RUN_SEEDS)
        for name in s.torpedo_attack_run.APPROACHES:
            rows = [s._attack((name, seed)) for seed in s.RUN_SEEDS[:3]]
            assert sum(r["blinded"] for r in rows) / sum(r["launched"] for r in rows) == pytest.approx(
                a[name]["blinded"] / a[name]["launched"], abs=0.1), self.STALE
            assert sum(r["killed"] for r in rows) / 3 == pytest.approx(
                a[name]["killed"] / a["runs"], abs=1.0), self.STALE

    def test_what_the_prompts_conclude_holds(self):
        m = MEASURED
        # 'do not sit back and lob': speed first beats either way of drifting
        a = m["attack_run"]
        assert a["run_1200"]["killed"] >= 3 * max(a["cruise_2000"]["killed"], a["cruise_1200"]["killed"])
        # rounds arriving together beat the same rounds trickled
        assert m["salvo"]["together"] >= 5 * max(1, m["salvo"]["spaced"])
        # blinded earlier = far fewer hits
        soon, far = sorted((k for k in m["late_blind"] if k != "runs"), key=float)
        assert m["late_blind"][soon] >= 2 * m["late_blind"][far]
        # 'a few escorts change everything'
        for closing in ("0", "5"):
            alone, four = (m["escorts"][f"{closing}|{n}"]["hits"] for n in (0, 4))
            assert alone >= 6 and four <= alone / 3
        # 'ring radius is not' what counts
        rings = [v for k, v in m["rings"].items() if k != "launched"]
        assert max(rings) - min(rings) <= m["rings"]["launched"] / 8
        # 'the wall is beaten by closing speed and by more rounds at once'
        w = m["walls"]
        assert w["4|12|10|1"] > w["4|12|0|1"] and w["8|24|5|3"] > w["8|24|5|1"]
        # '1-2 rounds wound only', bigger hulls take more, closing speed saves rounds
        rest, run = m["sizing"]["450|0"], m["sizing"]["1200|5"]
        assert min(run.values()) > 2
        assert rest["destroyer"] < rest["dreadnought"] and run["dreadnought"] < rest["dreadnought"]

    def test_the_shared_estimate_agrees_with_the_measured_salvos(self, fleet):
        """TORPEDO ECONOMY / OVERKILL / the datalink board size a salvo as PD
        soak + rounds that must land (torpedo_link.KILL_ROUNDS_*). Against a
        lone hull that is the measured salvo from rest, give or take two."""
        from src import torpedo_link as L
        for hull, n in MEASURED["sizing"]["450|0"].items():
            sim = CombatSimulation(time_step=0.5, decision_interval=1e9, seed=1)
            victim = _build(sim, 'v', hull, 'alpha', fleet, 0, 0, 1)
            need = L.rounds_needed(sim, victim, threat_from=Vector3D(450e3, 0, 0), fleet_data=fleet)
            assert need.total == pytest.approx(n, abs=2), (hull, need)


# =============================================================================
# Heat: THERMAL block (captain) and HEAT LADDER (admiral)
# =============================================================================

class TestHeatDoctrine:
    """Every number in the heat doctrine is interpolated from the engine and
    the ladder it quotes is the ladder the engine enforces."""

    @pytest.fixture(scope="class")
    def destroyer_caps(self, fleet):
        return build_ship_capabilities_from_fleet(
            ship_name="TIS Line", ship_type="destroyer", fleet_data=fleet,
            hull_integrity=100, heat_percent=0, delta_v_remaining=500,
            nose_armor=151, lateral_armor=26, tail_armor=30,
            heatsink_capacity=320, radiators_extended=False,
        )

    def test_ladder_quoted_from_the_engine_constants(self, destroyer_caps):
        from src.thermal import (HEAT_GUN_HOLD_FRACTION, HEAT_AUTO_EXTEND_FRACTION,
                                 REACTOR_MELTDOWN_HEAT_FRACTION)
        assert (f">= {HEAT_GUN_HOLD_FRACTION * 100:.0f}% heat: your GUNS HOLD FIRE"
                in destroyer_caps)
        assert (f">= {HEAT_AUTO_EXTEND_FRACTION * 100:.0f}% heat: radiators are FORCED OUT"
                in destroyer_caps)
        assert (f">= {REACTOR_MELTDOWN_HEAT_FRACTION * 100:.0f}% heat: REACTOR MELTDOWN"
                in destroyer_caps)
        assert "no weapon lockout" not in destroyer_caps

    def test_the_quoted_ladder_is_enforced(self, fleet):
        """90%: guns hold (PD still fires); 100%: radiators forced out;
        150%: meltdown through the reactor-detonation death path."""
        from src.firecontrol import WeaponsCommand, WeaponsOrder
        from src.thermal import (HEAT_GUN_HOLD_FRACTION, HEAT_AUTO_EXTEND_FRACTION,
                                 REACTOR_MELTDOWN_HEAT_FRACTION)
        sim = CombatSimulation(time_step=1.0, decision_interval=1e9, seed=5)
        a = _build(sim, 'a', 'destroyer', 'alpha', fleet, 0, 0, 1)
        _build(sim, 'b', 'destroyer', 'beta', fleet, 300, 0, -1)
        sim.inject_command('a', {'type': 'set_target', 'target_id': 'b'})
        sim.inject_command('a', {'type': 'weapons_order', 'order': WeaponsOrder(
            command=WeaponsCommand.FIRE_IMMEDIATE, weapon_slot='all', target_id='b')})
        cap = a.thermal_system.heatsink.capacity_gj

        a.thermal_system.heatsink.current_heat_gj = cap * (HEAT_GUN_HOLD_FRACTION + 0.02)
        shots = a.shots_fired
        sim.step()
        assert a.shots_fired == shots
        assert any(e.data.get('reason') == 'heat_limited' for e in
                   sim.get_events_by_type(SimulationEventType.WEAPON_STATUS))
        assert not a.radiators_extended

        a.thermal_system.heatsink.current_heat_gj = cap * (HEAT_AUTO_EXTEND_FRACTION + 0.01)
        sim.step()
        assert a.radiators_extended

        a.thermal_system.heatsink.current_heat_gj = cap * REACTOR_MELTDOWN_HEAT_FRACTION
        sim.step()
        assert a.is_destroyed
        destroyed = sim.get_events_by_type(SimulationEventType.SHIP_DESTROYED)
        assert destroyed[-1].data['cause'] == 'reactor_overheat'

    def test_drive_heat_equals_radiator_capacity(self, fleet, destroyer_caps):
        from src.llm.prompts import thermal_doctrine_numbers
        from src.thermal import ThermalSystem
        nums = thermal_doctrine_numbers(fleet, "destroyer")
        th = ThermalSystem.from_ship_data(fleet["ships"]["destroyer"])
        assert th.drive_heat_full_kw == pytest.approx(th.radiators.nominal_dissipation_kw)
        assert nums["drive_full_mw"] == pytest.approx(th.drive_heat_full_kw / 1000.0)
        assert f"Drive heat: {nums['drive_full_mw']:.0f} MW at full burn" in destroyer_caps
        assert f"+{nums['radiator_mw']:.0f} MW cooling" in destroyer_caps
        assert f"Heat sink: {th.heatsink.capacity_gj:.0f} GJ" in destroyer_caps

    def test_full_burn_fill_time_matches_the_engine(self, fleet, destroyer_caps):
        """'A full burn with radiators retracted fills the sink in ~N min.'"""
        from src.llm.prompts import thermal_doctrine_numbers
        from src.thermal import ThermalSystem
        nums = thermal_doctrine_numbers(fleet, "destroyer")
        th = ThermalSystem.from_ship_data(fleet["ships"]["destroyer"])
        th.set_drive_throttle(1.0)
        t = 0
        while th.heat_fraction < 1.0:
            th.update(1.0)
            t += 1
        assert abs(t / 60.0 - nums["full_burn_fill_min"]) < 0.5
        assert f"fills the sink in ~{nums['full_burn_fill_min']:.0f} min" in destroyer_caps

    def test_per_shot_heat_matches_the_capacitor(self, fleet, destroyer_caps):
        from src.llm.prompts import thermal_doctrine_numbers
        nums = thermal_doctrine_numbers(fleet, "destroyer")
        ship = create_ship_from_fleet_data("d", "destroyer", "alpha", fleet)
        seen = set()
        for slot, ws in ship.weapons.items():
            if ws.weapon.kinetic_energy_gj <= 0:
                continue
            quoted = nums["per_shot_gj"][ws.weapon.name]
            heat = ship.power_system.fire_weapon(slot)
            assert heat == pytest.approx(quoted)
            assert f"{ws.weapon.name} {quoted:.2f} GJ" in destroyer_caps
            seen.add(ws.weapon.name)
        assert seen == set(nums["per_shot_gj"])

    def test_radiator_hit_chances_quoted_from_combat(self, destroyer_caps):
        from src.combat import (RADIATOR_HIT_CHANCE_EXTENDED, RADIATOR_HIT_CHANCE_RETRACTED,
                                RADIATOR_HIT_CHANCE_NOSE_EXTENDED,
                                RADIATOR_HIT_CHANCE_NOSE_RETRACTED)
        assert (f"strikes a panel {RADIATOR_HIT_CHANCE_EXTENDED * 100:.0f}% of the time "
                f"(nose {RADIATOR_HIT_CHANCE_NOSE_EXTENDED * 100:.0f}%); retracted "
                f"{RADIATOR_HIT_CHANCE_RETRACTED * 100:.0f}% "
                f"(nose {RADIATOR_HIT_CHANCE_NOSE_RETRACTED * 100:.0f}%)") in destroyer_caps

    def test_admiral_prompt_states_the_ladder_and_fleet_heat(self, fleet):
        from unittest.mock import Mock
        from src.llm.admiral import AdmiralConfig, LLMAdmiral
        from src.llm.captain import LLMCaptain, LLMCaptainConfig
        from src.llm.prompts import build_admiral_prompt, thermal_doctrine_numbers
        from src.thermal import REACTOR_MELTDOWN_HEAT_FRACTION

        sim = CombatSimulation(time_step=1.0, decision_interval=1e9, seed=42)
        _build(sim, 'tg', 'destroyer', 'alpha', fleet, 0, 0, 1)
        _build(sim, 'en', 'destroyer', 'beta', fleet, 600, 0, -1)
        sim.get_ship('tg').thermal_system.set_drive_throttle(1.0)
        for _ in range(5):
            sim.step()
        admiral = LLMAdmiral(AdmiralConfig(name="A", model="m"),
                             faction="alpha", client=Mock(), fleet_data=fleet)
        captain = LLMCaptain(LLMCaptainConfig(name="B", ship_name="tg",
                                              ship_type="destroyer", fleet_data=fleet),
                             client=Mock())
        captain.ship_id = 'tg'
        snap = admiral._build_snapshot(sim, [captain])
        assert snap.friendly_ships[0].thermal is not None
        text = build_admiral_prompt("A", "alpha", snap, snap, None, fleet)
        nums = thermal_doctrine_numbers(fleet)
        assert (f">= {REACTOR_MELTDOWN_HEAT_FRACTION * 100:.0f}% REACTOR MELTDOWN"
                in text)
        assert f"~{nums['pd_heat_mw']:.0f} MW hull heat per firing turret" in text
        # A cold ship (here +0.4 MW: 100% in days) gets no heat line (audit A7)...
        fleet_table = text.split("=== YOUR FLEET")[1]
        assert "100% in" not in fleet_table
        # ...a ship that reaches 100% within the outlook window does.
        snap.friendly_ships[0].thermal = dict(snap.friendly_ships[0].thermal,
                                              time_to_100_retracted_s=300.0, net_rate_mw=250.0)
        text = build_admiral_prompt("A", "alpha", snap, snap, None, fleet)
        assert "100% in 5.0 min retracted" in text.split("=== YOUR FLEET")[1]


class TestRangeControlDoctrine:
    """
    Guards the Newtonian RANGE CONTROL doctrine (captain + admiral): the
    stopping example taken from the Sonnet-5 vs DeepSeek merge (4.6 km/s
    closure), the flip times quoted next to it, and PADLOCK's token burn.
    """

    CLOSURE_MPS = 4600.0
    # (hull, stop seconds, stop km, 180-degree thrust-vectored flip seconds)
    QUOTED = (("corvette", 156, 359, 18), ("battleship", 469, 1078, 55))

    def test_stopping_example_matches_hull_acceleration(self, fleet):
        from src.physics import G_STANDARD
        from src.llm.range_control import stopping
        for stype, secs, km, _ in self.QUOTED:
            accel = fleet["ships"][stype]["performance"]["combat_acceleration_g"] * G_STANDARD
            t, d = stopping(self.CLOSURE_MPS, accel)
            assert round(t) == secs, stype
            assert int(d / 1000.0) == km, stype

    def test_engine_hulls_brake_as_quoted(self, fleet):
        """The live ships (thrust/mass) agree with the class figures."""
        from src.llm.range_control import ship_accel_ms2, stopping
        for stype, secs, km, _ in self.QUOTED:
            ship = create_ship_from_fleet_data("s", stype, "alpha", fleet,
                                               position=Vector3D(0, 0, 0))
            t, d = stopping(self.CLOSURE_MPS, ship_accel_ms2(ship))
            assert t == pytest.approx(secs, abs=1.0), stype
            assert d / 1000.0 == pytest.approx(km, abs=1.5), stype

    def test_flip_times_match_the_turn_estimator(self, fleet):
        sim = CombatSimulation(seed=1)
        for stype, _, _, flip in self.QUOTED:
            ship = create_ship_from_fleet_data("s", stype, "alpha", fleet,
                                               position=Vector3D(0, 0, 0))
            assert round(sim._estimate_turn_time(ship, math.pi, engines_on=True)) == flip

    def test_both_doctrines_quote_the_example(self):
        for doctrine in (CAPTAIN_DOCTRINE, ADMIRAL_DOCTRINE):
            text = " ".join(doctrine.split())
            assert "at 4.6 km/s closure a 3g corvette needs 156 s / 359 km (+18 s" in text
            assert "1g battleship 469 s / 1078 km (+55 s)" in text

    @pytest.mark.parametrize("hull", ["corvette", "frigate", "destroyer", "cruiser",
                                      "cruiser_torpedo", "battlecruiser", "battleship",
                                      "dreadnought"])
    def test_padlock_idles_the_drive_at_5_percent_only_while_turning(self, fleet, hull):
        """Every hull: the 5% token burn while the nose swings round, then
        the drive idles and STAYS idle (no hunting back across the
        thrust-vectoring handover, ATTITUDE_TV_HANDOVER_DEG)."""
        assert "the drive idles at 5% only while turning" in " ".join(CAPTAIN_DOCTRINE.split())
        sim = CombatSimulation(seed=1, time_step=1.0)
        me = _build(sim, "me", hull, "alpha", fleet, 0, 0, 1)
        _build(sim, "foe", "corvette", "beta", fleet, 0, 0, -1)
        sim.ships["foe"].kinematic_state.position = Vector3D(0, 300_000, 0)
        me.current_maneuver = Maneuver(ManeuverType.PADLOCK, start_time=0.0, target_id="foe")
        sim._update_ship(me, 1.0)
        assert me.applied_throttle == pytest.approx(0.05)
        turn = 2 * round(sim._estimate_turn_time(me, math.pi / 2, engines_on=True)) + 10
        for _ in range(turn):
            sim._update_ship(me, 1.0)
        assert me.applied_throttle == 0.0
        lit = 0
        for _ in range(300):
            sim._update_ship(me, 1.0)
            lit += me.applied_throttle > 0.0
        assert lit == 0, f"{hull}: drive relit {lit} times while holding the padlock"


# =============================================================================
# Admiral turn-state claims (pass 4, workstream B)
# =============================================================================

class TestAdmiralIntelClaims:
    """
    Numbers the admiral is told about torpedo economy and dead rounds, bound
    to the engine: launches per tube per checkpoint, magazines, and the
    'a dead round within 0.5 km in 60 s is a threat' rule (ADM-01/05/10).
    """

    def test_launches_per_tube_per_checkpoint_is_what_the_engine_allows(self, fleet):
        from src.llm.prompts import torpedo_launches_per_checkpoint
        quoted = torpedo_launches_per_checkpoint(fleet, 30.0)
        for stype in ("corvette", "cruiser_torpedo"):
            sim = CombatSimulation(time_step=1.0, decision_interval=30.0, seed=1)
            ship = _build(sim, "s", stype, "alpha", fleet, 0, 0, 1)
            tubes = len(ship.ready_torpedo_launchers)
            assert sim.torpedo_launch_capacity("s") == quoted * tubes, stype
        assert quoted == 3

    def test_admiral_doctrine_and_issue_order_quote_those_numbers(self, fleet):
        from src.llm.admiral_tools import ADMIRAL_TOOLS
        from src.llm.prompts import build_admiral_static
        reload_s = fleet["weapon_types"]["torpedo_launcher"]["cooldown_s"]
        text = " ".join(build_admiral_static(
            "A", "alpha", fleet, None, phase="directive",
            battle_classes={"ours": ["corvette", "cruiser_torpedo"], "theirs": ["battleship"]}).split())
        assert f"Reload {reload_s}s -> at most 3 launches per tube per 30s checkpoint" in text
        mag = fleet["weapon_types"]["torpedo_launcher"]["magazine"]
        assert f"corvette {mag} rounds (1 tube x {mag})" in text
        cruiser = [w for w in fleet["ships"]["cruiser_torpedo"]["weapons"]
                   if w["type"] == "torpedo_launcher"]
        per = cruiser[0]["magazine"]
        assert f"cruiser torpedo {per * len(cruiser)} rounds ({len(cruiser)} tubes x {per})" in text
        salvo = next(t for t in ADMIRAL_TOOLS if t["function"]["name"] == "issue_order")[
            "function"]["parameters"]["properties"]["torpedo_salvo"]
        desc = " ".join(salvo["description"].split())
        assert f"reloads every {reload_s}s, so 3 per launcher per 30s checkpoint" in desc
        assert f"a {len(cruiser)}-tube torpedo cruiser: {3 * len(cruiser)}" in desc
        assert salvo["maximum"] >= 3 * len(cruiser)

    def test_dead_round_threat_rule_is_the_engines_evasion_trigger(self, fleet):
        """The turn state calls a dead round a threat when it passes within
        WRECK_THREAT_MISS_M inside the engine's ballistic horizon: exactly when
        an EVADE ship's evasion reacts to it (not WOBBLE)."""
        from src.llm import fleet_intel as intel
        from src.simulation import BALLISTIC_THREAT_HORIZON_S
        assert intel.ballistic_horizon_s() == BALLISTIC_THREAT_HORIZON_S
        doctrine = " ".join(ADMIRAL_DOCTRINE.split())
        assert "passes within {wreck_miss_km:.1f} km" in doctrine

        def mode(miss_m, eta_s=20.0):
            sim = CombatSimulation(time_step=1.0, decision_interval=1e9, seed=1)
            ship = _build(sim, "tg", "destroyer", "alpha", fleet, 0, 0, 1)
            _evade(ship)
            wreck = _ballistic_trident(10_000.0 * eta_s, 10_000.0, "tg", disabled=True)
            wreck.torpedo.position = Vector3D(10_000.0 * eta_s, miss_m, 0)
            sim.torpedoes.append(wreck)
            flagged = intel.ballistic_threat(wreck.torpedo.position, wreck.torpedo.velocity,
                                             [ship]) is not None
            return sim._calculate_evasion(ship, 0.0)[1], flagged

        engine, ours = mode(0.8 * intel.WRECK_THREAT_MISS_M)
        assert engine != "WOBBLE" and ours
        engine, ours = mode(1.5 * intel.WRECK_THREAT_MISS_M)
        assert engine == "WOBBLE" and not ours
        engine, ours = mode(0.8 * intel.WRECK_THREAT_MISS_M,
                            eta_s=BALLISTIC_THREAT_HORIZON_S + 15)
        assert engine == "WOBBLE" and not ours


# =============================================================================
# DRIVE PLUME (src/drive_plume.py): "a burning torch washes every ship ...
# +40 GJ/s of heat at 5 km, +16 at 10 km, +4.7 at 20 km, +0.8 at 50 km ..."
# =============================================================================

class TestDrivePlumeDoctrine:
    """The one plume sentence captains and admirals read is bound to the
    engine: the quoted heat rates are what a ship astern of a full burn
    actually takes in its sink, the cone edge and the ranges are the
    module's constants."""

    @staticmethod
    def _measured_rate(fleet, gap_km, off_axis_deg=0.0):
        sim = CombatSimulation(time_step=1.0, decision_interval=1e9, seed=7)
        lead = _build(sim, 'lead', 'cruiser', 'alpha', fleet, 0, 0, 1)
        lateral = gap_km * math.tan(math.radians(off_axis_deg))
        # An ENEMY astern: the drive interlock never eases for one.
        tail = _build(sim, 'tail', 'destroyer', 'beta', fleet, -gap_km, 0, 1)
        tail.kinematic_state.position = Vector3D(-gap_km * 1000.0, lateral * 1000.0, 0)
        _build(sim, 'foe', 'destroyer', 'beta', fleet, 5000, 0, -1)
        lead.current_maneuver = Maneuver(maneuver_type=ManeuverType.BURN, start_time=0.0,
                                         duration=1e9, throttle=1.0)
        sim.step()
        before = tail.thermal_system.heatsink.current_heat_gj
        lead.kinematic_state.position = Vector3D(0, 0, 0)
        sim.step()
        own = CombatSimulation(time_step=1.0, decision_interval=1e9, seed=7)
        alone = _build(own, 'tail', 'destroyer', 'alpha', fleet, -gap_km, 0, 1)
        _build(own, 'foe', 'destroyer', 'beta', fleet, 5000, 0, -1)
        own.step()
        idle_before = alone.thermal_system.heatsink.current_heat_gj
        own.step()
        idle = alone.thermal_system.heatsink.current_heat_gj - idle_before
        return tail.thermal_system.heatsink.current_heat_gj - before - idle

    def test_sentence_is_in_both_doctrines(self, fleet):
        from src.llm.prompts import build_admiral_static, plume_doctrine_line
        line = plume_doctrine_line()
        caps = build_ship_capabilities_from_fleet(
            ship_name="TIS Dart", ship_type="destroyer", fleet_data=fleet,
            hull_integrity=100, heat_percent=0, delta_v_remaining=500,
            nose_armor=151, lateral_armor=26, tail_armor=30,
            heatsink_capacity=320, radiators_extended=False)
        assert line in caps
        assert line in build_admiral_static("A", "alpha", fleet, None)

    def test_quoted_heat_rates_are_what_the_engine_delivers(self, fleet):
        import re
        from src.llm.prompts import plume_doctrine_line
        line = plume_doctrine_line()
        quoted = {5.0: float(re.search(r"\+([\d.]+) GJ/s of heat at 5 km", line).group(1))}
        for km in (10, 20, 50):
            quoted[float(km)] = float(re.search(rf"\+([\d.]+) at {km} km", line).group(1))
        for km, rate in quoted.items():
            # One tick apart the lead has pulled ~7 m ahead: within rounding.
            assert self._measured_rate(fleet, km) == pytest.approx(rate, rel=0.03, abs=0.06), km

    def test_cone_edge_range_and_ceiling_are_the_engines(self, fleet):
        import re
        from src import drive_plume as dp
        from src.llm.prompts import plume_doctrine_line
        from src.thermal import REACTOR_MELTDOWN_HEAT_FRACTION
        line = plume_doctrine_line()
        edge = float(re.search(r"within ([\d.]+) deg of dead astern", line).group(1))
        reach = float(re.search(r"out to (\d+) km", line).group(1))
        burn = float(re.search(r"inside ~(\d+) km it also burns armour", line).group(1))
        ceiling = float(re.search(r"stops at (\d+)%", line).group(1))
        assert edge == dp.PLUME_MAX_HALF_ANGLE_DEG and reach == dp.PLUME_MAX_RANGE_KM
        assert self._measured_rate(fleet, 10.0, edge - 0.5) > 0.0
        assert self._measured_rate(fleet, 10.0, edge + 0.5) == pytest.approx(0.0, abs=1e-9)
        assert self._measured_rate(fleet, reach + 2.0) == pytest.approx(0.0, abs=1e-9)
        assert burn == pytest.approx(dp.plume_ablation_range_km(), abs=0.5)
        # Armour burns just inside that range, not just outside it.
        full = dp.PLUME_REFERENCE_JET_POWER_W
        assert dp.plume_armor_ablation_cm_s(dp.plume_heat_rate_gj_s(full, burn - 2.0, 0.0)) > 0.0
        assert dp.plume_armor_ablation_cm_s(dp.plume_heat_rate_gj_s(full, burn + 2.0, 0.0)) == 0.0
        assert ceiling == pytest.approx(dp.PLUME_HEAT_CEILING_FRACTION * 100.0, abs=0.5)
        assert ceiling < REACTOR_MELTDOWN_HEAT_FRACTION * 100.0

    def test_crew_dose_numbers_are_the_engines(self, fleet):
        import re
        from src import drive_plume as dp
        from src.llm.prompts import plume_doctrine_line
        line = plume_doctrine_line()
        rate = float(re.search(r"\(([\d.]+) Sv/s unshielded at 10 km", line).group(1))
        impaired = float(re.search(r"at (\d+) Sv weapons cycle x([\d.]+) slower", line).group(1))
        factor = float(re.search(r"at (\d+) Sv weapons cycle x([\d.]+) slower", line).group(2))
        out = float(re.search(r"at (\d+) Sv the ship stops fighting", line).group(1))
        assert (impaired, factor, out) == (dp.PLUME_CREW_IMPAIRED_SV,
                                           dp.PLUME_CREW_IMPAIRED_CYCLE_FACTOR,
                                           dp.PLUME_CREW_INCAPACITATED_SV)
        # A ship 10 km astern of a full burn, measured in the engine: the
        # quoted rate is the unshielded one; its armour cuts it.
        sim = CombatSimulation(time_step=1.0, decision_interval=1e9, seed=7)
        lead = _build(sim, 'lead', 'cruiser', 'alpha', fleet, 0, 0, 1)
        tail = _build(sim, 'tail', 'frigate', 'alpha', fleet, -10, 0, 1)
        tail.kinematic_state.forward = Vector3D(0, 1, 0)             # thin flank to the jet
        _build(sim, 'foe', 'destroyer', 'beta', fleet, 5000, 0, -1)
        lead.applied_throttle = 1.0
        dp.resolve_plume_wash(sim, 1.0)
        flank_cm = tail.armor.get_section(dp.HitLocation.LATERAL).thickness_cm
        assert tail.crew_dose_sv == pytest.approx(rate * dp.dose_shielding(flank_cm), rel=0.03)
        assert 0.8 * rate < tail.crew_dose_sv < rate


# =============================================================================
# Weapon arcs (src/weapon_arcs.py): the one doctrine sentence and its numbers
# =============================================================================

class TestWeaponArcsDoctrine:
    """'A mount cannot fire through its own hull: ... sees about N% of the
    sky, batteries train at B deg/s (heavy H, PD P) ... ~T s per 90 deg on a
    cruiser' - N from data/hull_mounts.json, B/H/P from the engine constants,
    T from the cruiser's RCS authority."""

    def _numbers(self):
        import json
        from src.llm.arcs_status import arcs_doctrine_numbers
        with open("data/fleet_ships.json") as f:
            return arcs_doctrine_numbers(json.load(f))

    def test_the_sentence_quotes_the_engine(self):
        import re
        from src.llm.prompts import GUN_PHYSICS_REFERENCE
        n = self._numbers()
        text = " ".join(GUN_PHYSICS_REFERENCE.split())
        m = re.search(r"sees about (\d+)% of the sky, batteries train at (\d+) deg/s "
                      r"\(heavy (\d+), PD (\d+)\), and the ship rolls itself to unmask "
                      r"\(~(\d+) s per 90 deg on a cruiser\)", text)
        assert m, "the weapon-arcs doctrine sentence is missing from GUN_PHYSICS_REFERENCE"
        quoted = [float(g) for g in m.groups()]
        assert quoted[0] == pytest.approx(n["open_sky_pct"], abs=1.5)
        assert quoted[1] == n["battery_deg_s"]
        assert quoted[2] == n["heavy_deg_s"]
        assert quoted[3] == n["pd_deg_s"]
        assert quoted[4] == pytest.approx(n["cruiser_roll_90_s"], abs=1.0)

    def test_the_roll_time_is_what_the_engine_flies(self):
        """A cruiser ordered to roll 90 degrees arrives in the quoted time."""
        import json
        import math
        from src import weapon_arcs
        from src.physics import Vector3D
        from src.simulation import CombatSimulation, create_ship_from_fleet_data
        with open("data/fleet_ships.json") as f:
            fleet = json.load(f)
        sim = CombatSimulation(time_step=1.0, decision_interval=1e9, seed=1,
                               weapon_arcs_enabled=True, roll_to_unmask=True)
        sim.echo = False
        ship = create_ship_from_fleet_data("a", "cruiser", "alpha", fleet,
                                           position=Vector3D(0, 0, 0), forward=Vector3D(1, 0, 0))
        sim.add_ship(ship)
        sim.step()
        ship.arcs.roll_goal = ship.arcs.roll + math.pi / 2.0
        ticks = 0
        while ship.arcs.roll != ship.arcs.roll_goal and ticks < 1000:
            sim.step()
            ticks += 1
        assert ticks == pytest.approx(self._numbers()["cruiser_roll_90_s"], abs=3.0)


# =============================================================================
# Admiral GUN EXCHANGE / FACING / CROSSFIRE / TORPEDO DEFENCE, MEASURED
# (src/llm/prompts.py; seeded runs: scripts/admiral_doctrine_facts.py,
# summarised in tests/fixtures/admiral_doctrine_facts.json)
# =============================================================================

FACTS_FIXTURE = "tests/fixtures/admiral_doctrine_facts.json"


def _admiral_static(fleet, ours=("battlecruiser", "destroyer", "frigate"),
                    theirs=("corvette", "frigate"), phase="directive"):
    from src.llm.prompts import build_admiral_static
    return build_admiral_static("A", "alpha", fleet, None, phase=phase,
                                battle_classes={"ours": list(ours), "theirs": list(theirs)})


class TestMeasuredExchangeDoctrine:
    """Every number in the measured blocks comes from the fixture (seeded
    battles) or from the engine itself; the fixture is checked against the
    current engine by re-running three of its battles."""

    @pytest.fixture(scope="class")
    def facts(self):
        with open(FACTS_FIXTURE) as f:
            return json.load(f)

    def test_the_one_sided_sentences_are_gone(self, fleet):
        """A3: 'nothing meaningful happens' after a merge, 'turrets fire over a
        180 deg arc', 'massing turrets is the ONLY lever', '(recommended)'."""
        for phase in ("directive", "full"):
            text = " ".join(_admiral_static(fleet, phase=phase).split())
            for gone in ("nothing meaningful happens", "180 deg arc", "ONLY lever",
                         "(recommended)", "your most important lever", "Keep enemies in FRONT"):
                assert gone not in text, (phase, gone)

    def test_gun_exchange_table_is_the_seeded_runs(self, facts):
        from src.llm.prompts import (GUN_EXCHANGE_BANDS, GUN_EXCHANGE_BATTLES,
                                     GUN_EXCHANGE_INSIDE_150_PCT)
        bands = facts["guns"]["bands"]
        total = sum(b["hull_gj"] for b in bands.values())
        assert GUN_EXCHANGE_BATTLES == facts["guns"]["battles"]
        assert [b[0] for b in GUN_EXCHANGE_BANDS] == list(bands)
        for name, hit_pct, gj, share in GUN_EXCHANGE_BANDS:
            b = bands[name]
            assert hit_pct == pytest.approx(100 * b["hits"] / b["shots"], abs=0.6), name
            assert gj == pytest.approx(b["hull_gj"] / b["hits"], abs=0.006), name
            assert share == pytest.approx(100 * b["hull_gj"] / total, abs=0.6), name
        inside = sum(bands[k]["hull_gj"] for k in ("0-50", "50-100", "100-150"))
        assert GUN_EXCHANGE_INSIDE_150_PCT == pytest.approx(100 * inside / total, abs=0.6)

    def test_the_table_is_rendered(self, fleet):
        text = _admiral_static(fleet)
        assert "range at firing (km)  0-50    50-100  100-150 150-200 200-300 300+" in text
        assert "hit rate              70%     63%     50%     43%     37%     25%" in text
        assert "55% of all hull damage landed inside 150 km, 45% beyond." in text

    def test_facing_battle_numbers_are_the_seeded_runs(self, facts):
        """Pooled numbers from the fixture; only classes whose nose-vs-flank
        order holds under each heuristic doctrine separately are quoted."""
        from src.llm.prompts import FACING_MEASURED
        facing = facts["guns"]["facing"]
        for cls, *_ in FACING_MEASURED:
            for doctrine in ("legacy", "tactical"):
                d = facts["guns"]["facing_by_doctrine"][doctrine][cls]
                assert d["lateral"]["pen"] / d["lateral"]["hits"] > d["nose"]["pen"] / d["nose"]["hits"], \
                    (cls, doctrine)
        for cls, npen, ngj, fpen, fgj in FACING_MEASURED:
            nose, flank = facing[cls]["nose"], facing[cls]["lateral"]
            assert npen == pytest.approx(100 * nose["pen"] / nose["hits"], abs=0.6), cls
            assert ngj == pytest.approx(nose["hull_gj"] / nose["hits"], abs=0.006), cls
            assert fpen == pytest.approx(100 * flank["pen"] / flank["hits"], abs=0.6), cls
            assert fgj == pytest.approx(flank["hull_gj"] / flank["hits"], abs=0.006), cls

    def test_hits_to_kill_are_the_engine_damage_model(self, fleet):
        import importlib.util
        from src.combat import HitLocation, create_weapon_from_fleet_data
        from src.llm.prompts import FACING_SPINAL_HITS_TO_KILL
        spec = importlib.util.spec_from_file_location(
            "calculate_shots_to_kill", "scripts/calculate_shots_to_kill.py")
        stk = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(stk)
        weapon = create_weapon_from_fleet_data(fleet, "spinal_coiler_mk3")
        for cls, *quoted in FACING_SPINAL_HITS_TO_KILL:
            got = [stk.simulate_shots_to_kill(weapon, cls, loc, fleet).shots_to_kill
                   for loc in (HitLocation.NOSE, HitLocation.LATERAL, HitLocation.TAIL)]
            assert got == quoted, cls

    def test_crossfire_numbers_are_the_engine(self, fleet):
        from src.llm.prompts import CROSSFIRE_EXAMPLE_DEG, crossfire_doctrine_numbers
        n = crossfire_doctrine_numbers(fleet)
        half = math.radians(CROSSFIRE_EXAMPLE_DEG / 2)
        # Two groups each `lateral` off the line are 35 deg apart seen from him.
        assert math.degrees(2 * math.atan(n["lateral_km"] / 250.0)) == pytest.approx(
            CROSSFIRE_EXAMPLE_DEG, abs=0.01)
        assert n["lateral_km"] == pytest.approx(250.0 * math.tan(half))
        # Burn half way, flip, brake: d = 2 * (a/2) (t/2)^2.
        for g, t in n["move_s"].items():
            a = g * 9.80665
            assert 2 * 0.5 * a * (t / 2) ** 2 == pytest.approx(n["lateral_km"] * 1000.0, rel=1e-6)
        sim = CombatSimulation(seed=0)
        target = Vector3D(math.cos(math.radians(CROSSFIRE_EXAMPLE_DEG)),
                          math.sin(math.radians(CROSSFIRE_EXAMPLE_DEG)), 0.0)
        for cls, quoted in n["turn_s"].items():
            ship = create_ship_from_fleet_data("a", cls, "alpha", fleet,
                                               position=Vector3D(0, 0, 0), forward=Vector3D(1, 0, 0))
            assert quoted == pytest.approx(sim._turn_time_to(ship, target, True), abs=0.6), cls
        text = " ".join(_admiral_static(fleet).split())
        assert "each group moves ~79 km sideways" in text
        assert "~104 s at 3g, ~146 s at 1.5g, ~179 s at 1g" in text

    def test_torpedo_defence_text_is_the_seeded_runs(self, fleet, facts):
        cells = facts["torpedo"]["cells"]

        def cell(dist, mode):
            return cells[f"torpedo_boats|{dist}|{mode}"]

        def hit(c):
            return 100 * c["impacts"] / c["launched"]

        def lost(c):
            return c["wall_lost"] / c["battles"]

        from src.llm.torpedo_doctrine import MEASURED, fleet_defence_fact
        w = MEASURED["wall_fleet"]
        for key, got in w.items():
            c = cell(*key.split("|"))
            assert got["hit_pct"] == pytest.approx(hit(c), abs=0.51), key
            assert got["lost"] == pytest.approx(lost(c), abs=0.051), key
            assert got["boats_lost"] == pytest.approx(c["boats_lost"] / c["battles"], abs=0.051), key
            if c["impacts"]:
                assert got["kps"] == pytest.approx(c["impact_kps_median"], abs=0.051), key
                assert got["gj"] == pytest.approx(c["impact_gj"] / c["impacts"], abs=0.51), key
        text = _admiral_static(fleet)
        assert fleet_defence_fact() in text
        assert f"nose-on PADLOCK - {w['500|static']['hit_pct']}% hit" in text
        assert f"{w['1000|charge']['boats_lost']:g} boats per battle charging" in text
        # What the block concludes: a nose-on wall blinds nearly all of these
        # rounds; a long run or a long charge lets more through and costs hulls.
        for dist in ("500", "1000"):
            assert w[f"{dist}|static"]["hit_pct"] <= 10 and w[f"{dist}|static"]["lost"] <= 1
            assert w[f"{dist}|open"]["hit_pct"] > w[f"{dist}|static"]["hit_pct"]
            assert w[f"{dist}|open"]["lost"] > w[f"{dist}|static"]["lost"]
            # 'running offers the thin tail'
            assert set(list(w[f"{dist}|open"]["faces"])[:2]) <= {"tail", "lateral"}
        assert w["1000|charge"]["hit_pct"] > w["1000|static"]["hit_pct"]

    def test_the_fixture_is_this_engine(self, facts):
        """Re-run three of the fixture's battles: an engine change that moves
        them means regenerating the fixture and the doctrine numbers (commands
        in the fixture)."""
        import importlib.util
        import tempfile
        spec = importlib.util.spec_from_file_location(
            "admiral_doctrine_facts", "scripts/admiral_doctrine_facts.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        args = type("Args", (), dict(seeds=[1], out=tempfile.mkdtemp(), time_limit=600.0,
                                     distances=[500.0], attackers=["torpedo_boats"]))
        jobs = {j["tag"]: j for j in mod.gun_jobs(args) + mod.torpedo_jobs(args)}
        for tag, ref in facts["reruns"].items():
            got = mod.run_battle(jobs[tag])
            assert "error" not in got, got.get("trace")
            if "torpedo" in ref:
                assert got["torpedo"]["launched"] == ref["torpedo"]["launched"], tag
                assert got["torpedo"]["impacts"] == pytest.approx(ref["torpedo"]["impacts"], abs=2), tag
                assert len(got["dead"]) == pytest.approx(len(ref["dead"]), abs=1), tag
            else:
                for band, b in ref["bands"].items():
                    if b["shots"] >= 50:
                        g = got["bands"][band]
                        assert 100 * g["hits"] / g["shots"] == pytest.approx(
                            100 * b["hits"] / b["shots"], abs=10.0), (tag, band)

    def test_battery_blind_cones_are_the_only_blind_directions(self):
        """FORCES says 'batteries blind within N deg of dead astern (fire
        everywhere else)': outside the cone some roll brings a battery to bear."""
        from src import weapon_arcs
        from src.llm.arcs_status import blind_cones
        for cls, hull in weapon_arcs.load_hull_mounts().items():
            cones = blind_cones(hull)
            for kind in ("gun", "pd"):
                masks = [m.mask for m in hull.mounts if m.kind == kind]
                if not masks:
                    continue
                for step in range(0, 181, 2):
                    off = math.radians(step)
                    if step <= cones[f"{kind}_nose"] or 180 - step <= cones[f"{kind}_stern"]:
                        continue
                    bears = any(
                        any(not mk[weapon_arcs.cell_index(math.cos(off), math.sin(off) * math.cos(p),
                                                          math.sin(off) * math.sin(p))] for mk in masks)
                        for p in (math.radians(k) for k in range(0, 360, 2)))
                    assert bears, (cls, kind, step)

    def test_forces_states_blind_cones_once_per_class(self, fleet):
        text = _admiral_static(fleet)
        assert "Frigate (FF):" in text
        lines = text.splitlines()
        i = next(k for k, x in enumerate(lines) if x.startswith("- Frigate (FF)"))
        # the captain's wording (arcs_status.blind_cone_doctrine), once per class
        assert lines[i + 1].strip().startswith(
            "No gun battery can fire at a target within 15 deg of dead astern, at any roll")
        assert "at least one gun battery bears at some roll" in lines[i + 1]

    def test_draft_counterplay_is_the_seeded_runs(self):
        """fleet_draft's TORPEDO COUNTERPLAY used to say 'charging feeds it ...
        burning AWAY cuts impact energy, stretches flight time ... bleeds
        magazines dry' - now the same seeded numbers as the battle doctrine."""
        from src.llm.fleet_draft import _selection_prompt
        from src.llm.torpedo_doctrine import MEASURED, draft_defence_fact
        text = " ".join(_selection_prompt("A", "alpha", 150, 8, "", 500.0).split())
        assert " ".join(draft_defence_fact().split()) in text
        w = MEASURED["wall_fleet"]
        assert f"nose-on lost {w['1000|static']['lost']:g} of 8" in text
        assert f"charging {w['1000|charge']['lost']:g} (and killed" in text
        assert "Charging a torpedo fleet feeds it" not in text and "bleeds finite magazines" not in text


class TestEvasionDriveClaims:
    """
    cmdcap / evadeburn: what the doctrine, the evade field descriptions and
    the helm feedback say evasion does with the drive. On an order that does
    not burn BRACE turns the drive OFF and TANK burns at HALF throttle (the
    throttle modifiers simulation._calculate_evasion returns); on an order
    that burns the overlay keeps the burn and swings it inside
    EVADE_BURN_CONE_DEG (the simulation module docstring), and the doctrine's
    measured lines are scripts/evade_burn_measure.py on this engine.
    """

    def _ship(self):
        import json
        from src.simulation import CombatSimulation, create_ship_from_fleet_data
        with open("data/fleet_ships.json") as f:
            fleet = json.load(f)
        sim = CombatSimulation(time_step=1.0, seed=1)
        ship = create_ship_from_fleet_data("a", "destroyer", "alpha", fleet,
                                           position=Vector3D(0, 0, 0), forward=Vector3D(1, 0, 0))
        sim.add_ship(ship)
        return sim, ship

    def test_tank_is_half_throttle(self):
        from src.simulation import EVASION_MIN_JINK_S, EVASION_TURN_ALLOWANCE_S
        sim, ship = self._ship()
        urgent = {"tca": min(EVASION_TURN_ALLOWANCE_S + EVASION_MIN_JINK_S, 6.0) - 0.5,
                  "miss_dist": 0.0, "rel_vel": Vector3D(-5000.0, 0.0, 0.0)}
        _, mode, throttle = sim._ballistic_evasion_decision(ship, [urgent], urgent, 50.0)
        assert mode == "TANK" and throttle == 0.5

    def test_brace_is_drive_off(self):
        sim, ship = self._ship()
        urgent = {"tca": 1.0, "miss_dist": 0.0, "rel_vel": Vector3D(-5000.0, 0.0, 0.0)}
        assert sim._ballistic_evasion_decision(ship, [urgent], urgent, 50.0) is None   # -> BRACE
        from src.llm.execution_feedback import _EVASION_TAG
        assert _EVASION_TAG["BRACE"] == "drive off" and _EVASION_TAG["TANK"] == "half throttle"

    def test_doctrine_states_them(self):
        from src.llm.prompts import build_captain_doctrine
        doc = " ".join(build_captain_doctrine(ship_type="destroyer").split())
        assert "BRACE turns it off" in doc and "TANK burns at half throttle" in doc
        assert "On an order that does not burn (PADLOCK, MAINTAIN, throttle 0)" in doc

    def test_the_cone_and_the_push_quoted_are_the_engine(self):
        from src.llm.admiral_tools import ADMIRAL_TOOLS
        from src.llm.execution_feedback import helm_window_text  # noqa: F401 (quotes the constant)
        from src.llm.prompts import ADMIRAL_DOCTRINE_CORE, build_captain_doctrine
        from src.llm.tools import CAPTAIN_TOOLS_BASE
        from src.simulation import EVADE_BURN_CONE_DEG
        cone = f"{EVADE_BURN_CONE_DEG:.0f}"
        push = f"~{100 * math.cos(math.radians(EVADE_BURN_CONE_DEG)):.0f}%"
        captain = " ".join(build_captain_doctrine(ship_type="destroyer").split())
        admiral = " ".join(ADMIRAL_DOCTRINE_CORE.split())
        assert f"swings the burn within {cone}° of your line - {push} of the push stays on it" in captain
        assert (f"keeps swinging the thrust round a cone {cone}° off the ordered line ({push} of "
                f"the push stays on it) - a dodge against fire from any bearing") in admiral
        evade = next(t for t in ADMIRAL_TOOLS if t["function"]["name"] == "issue_order")[
            "function"]["parameters"]["properties"]["evade"]["description"]
        assert f"within {cone} deg of the ordered line ({push} of the push stays on it)" in evade
        from src.simulation import EVADE_BURN_GUN_REACH_KM
        assert f"within {EVADE_BURN_GUN_REACH_KM:.0f} km of enemy guns" in evade
        assert "burns at the order's throttle through the whole turn" in evade
        assert f"within {EVADE_BURN_GUN_REACH_KM:.0f} km of an enemy gun" in captain
        assert "burns at your throttle through the whole turn" in captain
        assert "burns at the order's throttle through the whole turn" in admiral
        from src.llm.range_control import EVADE_NOTE_MIN_DEG
        assert f"a turn of more than {EVADE_NOTE_MIN_DEG:.0f}° first pushes the wrong way" in captain
        for tool in ("set_maneuver", "set_heading"):
            desc = next(t for t in CAPTAIN_TOOLS_BASE if t["function"]["name"] == tool)[
                "function"]["parameters"]["properties"]["evade"]["description"]
            assert f"within {cone} deg of" in desc, tool

    def test_admiral_doctrine_and_issue_order_state_what_the_overlay_does(self):
        """What the evade overlay does to an ordered burn under fire, in the
        admiral's doctrine and the issue_order evade field (the BRACE / TANK
        throttles of an engine-off order are pinned above)."""
        from src.llm.admiral_tools import ADMIRAL_TOOLS
        from src.llm.prompts import ADMIRAL_DOCTRINE_CORE
        doc = " ".join(ADMIRAL_DOCTRINE_CORE.split())
        assert "on an order that BURNS keeps the burn and, while rounds are inbound" in doc
        assert "TANK (half throttle) or BRACE (drive off)" in doc
        assert "burns only a small part of the time" not in doc
        evade = next(t for t in ADMIRAL_TOOLS if t["function"]["name"] == "issue_order")[
            "function"]["parameters"]["properties"]["evade"]["description"]
        assert "keeps the order's throttle and swings the burn" in evade
        assert "so it dodges fire from any bearing" in evade
        assert "TANKs (half throttle) or BRACEs (drive off)" in evade
        assert "burns only a small part of the time" not in evade

    def test_the_measured_overlay_lines_are_this_engine(self):
        """The admiral doctrine's measured sentence: scripts/evade_burn_measure.py
        (FIRE_IMMEDIATE shooters, so the forecast does not enter) re-run on
        the quoted 24 seeds, and the drive-intact split on the escape."""
        import importlib.util
        import re
        from src.llm.prompts import ADMIRAL_DOCTRINE_CORE
        from src.simulation import CombatSimulation, SimulationEventType
        spec = importlib.util.spec_from_file_location("ebm", "scripts/evade_burn_measure.py")
        ebm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ebm)
        doc = " ".join(ADMIRAL_DOCTRINE_CORE.split())
        m = re.search(r"Measured \(seeded, 24 runs each\): a destroyer burning across the line "
                      r"of fire of 3 gun ships 120-200 km off \(nose already on its heading\) "
                      r"burned on its order (\d+)% of the time under fire and took (\d+)% of "
                      r"the rounds fired at it, (\d+)% without the overlay; a dreadnought \(a "
                      r"narrower, slower swing\) (\d+)% against (\d+)%\. A destroyer burning "
                      r"straight away from 2 gun ships 150 km off took (\d+)% of the rounds "
                      r"\((\d+)% without\), on the tail and flank; tail hits wreck the drive, "
                      r"and a damaged drive dodges far less \((\d+)% of rounds hit while it was "
                      r"intact, (\d+)% after\): it was lost in (\d+) of 24 runs with the "
                      r"overlay, (\d+) of 24 without\. A destroyer cancelling 2 km/s of closure "
                      r"with its nose still on the enemy: closing at ([\d.]+) km/s after 60 s "
                      r"with the overlay, ([\d.]+) without it \(lost in (\d+) and (\d+) of 24 "
                      r"runs\)", doc)
        assert m, "the measured overlay sentence changed shape"
        q = [float(g) for g in m.groups()]
        seeds = range(1, 25)
        todo = (ebm.jobs(["cross"], ["destroyer", "dreadnought"], seeds, (None, "dodge"))
                + ebm.jobs(["flip"], ["destroyer"], seeds, (None, "dodge")))
        got = {(s["scen"], s["hull"], s["evade"]): s
               for s in ebm.summarise([ebm.run(j) for j in todo])}
        # The escape with every round sorted by the drive's state at launch.
        state, split = {}, {True: [0, 0], False: [0, 0]}
        original = CombatSimulation.step

        def step(sim):
            t = sim.ships.get("target")
            intact = t is not None and t.get_effective_thrust_fraction() > 0.9
            events = original(sim)
            for e in events:
                d = e.data or {}
                if (e.event_type == SimulationEventType.PROJECTILE_LAUNCHED
                        and e.target_id == "target"):
                    state[d.get("projectile_id")] = intact
                    split[intact][0] += 1
                elif (e.event_type == SimulationEventType.PROJECTILE_IMPACT
                      and e.target_id == "target" and d.get("projectile_id") in state):
                    split[state[d.get("projectile_id")]][1] += 1
            return events

        rows = []
        CombatSimulation.step = step
        try:
            for job in ebm.jobs(["escape"], ["destroyer"], seeds, ("dodge",)):
                rows.append(ebm.run(job))
        finally:
            CombatSimulation.step = original
        rows += [ebm.run(j) for j in ebm.jobs(["escape"], ["destroyer"], seeds, (None,))]
        got.update({(s["scen"], s["hull"], s["evade"]): s for s in ebm.summarise(rows)})
        dd = got[("cross", "destroyer", "dodge")]
        assert q[0] == pytest.approx(dd["on_order"], abs=1.0)
        assert q[1] == pytest.approx(dd["hit_pct"], abs=1.0)
        assert q[2] == pytest.approx(got[("cross", "destroyer", "None")]["hit_pct"], abs=1.0)
        assert q[3] == pytest.approx(got[("cross", "dreadnought", "dodge")]["hit_pct"], abs=1.0)
        assert q[4] == pytest.approx(got[("cross", "dreadnought", "None")]["hit_pct"], abs=1.0)
        assert q[5] == pytest.approx(got[("escape", "destroyer", "dodge")]["hit_pct"], abs=1.0)
        assert q[6] == pytest.approx(got[("escape", "destroyer", "None")]["hit_pct"], abs=1.0)
        assert q[7] == pytest.approx(100 * split[True][1] / split[True][0], abs=1.0)
        assert q[8] == pytest.approx(100 * split[False][1] / split[False][0], abs=1.0)
        assert q[9] == got[("escape", "destroyer", "dodge")]["dead"]
        assert q[10] == got[("escape", "destroyer", "None")]["dead"]
        assert q[11] == pytest.approx(got[("flip", "destroyer", "dodge")]["close60"], abs=0.05)
        assert q[12] == pytest.approx(got[("flip", "destroyer", "None")]["close60"], abs=0.05)
        assert q[13] == got[("flip", "destroyer", "dodge")]["dead"]
        assert q[14] == got[("flip", "destroyer", "None")]["dead"]
        loc = got[("escape", "destroyer", "dodge")]["loc"]
        assert loc.get("tail", 0) + loc.get("lateral", 0) > 2 * loc.get("nose", 0)


# =============================================================================
# Torpedo launch profiles and the datalink (src/llm/torpedo_doctrine.py)
# =============================================================================

class TestTorpedoLinkDoctrine:
    """PROFILE_FACT / LINK_FACT quote engine constants and the measurements in
    tests/fixtures/torpedo_link_facts.json (scripts/torpedo_link_facts.py)."""

    @pytest.fixture(scope="class")
    def facts(self):
        from pathlib import Path
        return json.loads((Path(__file__).parent / "fixtures" /
                           "torpedo_link_facts.json").read_text())

    def test_quoted_numbers_are_the_fixture(self, facts):
        from src.llm.torpedo_doctrine import FACTS
        for prof in ("sprint", "reserve"):
            got, ref = FACTS[prof], facts["profiles"][prof]
            assert set(got) == set(ref)
            for k in ref:
                assert got[k] == round(ref[k]), (prof, k)
        for k in FACTS["battles"]:
            assert FACTS["battles"][k] == facts["battles"][k], k

    def test_constants_are_the_engine(self, facts):
        from src import torpedo as T, torpedo_link as L
        from src.llm.torpedo_doctrine import PROFILE_FACT
        c = facts["constants"]
        assert c["RESERVE_CRUISE_CLOSING_KPS"] == T.RESERVE_CRUISE_CLOSING_KPS
        assert c["RESERVE_TERMINAL_WINDOW_S"] == T.RESERVE_TERMINAL_WINDOW_S
        assert c["REASSIGN_RESERVE_BASE_KPS"] == L.REASSIGN_RESERVE_BASE_KPS
        assert c["REASSIGN_RESERVE_PER_S_KPS"] == L.REASSIGN_RESERVE_PER_S_KPS
        assert c["RESERVE_WINDOW_BURN_FACTOR"] == T.RESERVE_WINDOW_BURN_FACTOR
        assert c["LINK_KILL_MARGIN_ROUNDS"] == L.LINK_KILL_MARGIN_ROUNDS
        assert f"cruises at {T.RESERVE_CRUISE_CLOSING_KPS:g} km/s" in PROFILE_FACT
        assert f"the last {T.RESERVE_TERMINAL_WINDOW_S:.0f} s" in PROFILE_FACT

    def test_the_fixture_is_this_engine(self, facts):
        """Re-fly the two 500 km profile flights."""
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "torpedo_profile_sweep", "scripts/torpedo_profile_sweep.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        from src import torpedo as T
        try:
            for prof, setting in (("sprint", None), ("reserve", (
                    T.RESERVE_CRUISE_CLOSING_KPS, T.RESERVE_TERMINAL_WINDOW_S))):
                for lname, kps in (("rest", 0.0), ("closing3", 3.0)):
                    got = mod.flight(setting, 500.0, launcher_kps=kps)
                    ref = facts["profiles"][prof]
                    assert got["tof_s"] == ref[f"tof_500_{lname}_s"]
                    assert got["impact_gj"] == pytest.approx(ref[f"gj_500_{lname}"], abs=0.2)
        finally:
            mod._set((8.0, 20.0))
        assert (T.RESERVE_CRUISE_CLOSING_KPS, T.RESERVE_TERMINAL_WINDOW_S) == (8.0, 20.0)

    def test_launch_fact_is_measured_on_this_engine(self, facts):
        """LAUNCH_FACT (one sentence, src/llm/torpedo_doctrine.py) quotes the
        launch-to-ignition seconds measured by scripts/launch_sequence_facts.py
        (fixture "launch"), and those are what the engine flies now."""
        import importlib.util
        from src.llm.torpedo_doctrine import FACTS, LAUNCH_FACT
        from src.llm import prompts
        ref = facts["launch"]
        assert FACTS["launch"] == {"ahead_s": round(ref["ahead_s"]),
                                   "half_round_s": round(ref["half_round_s"])}
        assert f"~{FACTS['launch']['ahead_s']} s after launch" in LAUNCH_FACT
        assert f"~{FACTS['launch']['half_round_s']} s when it must turn about" in LAUNCH_FACT
        from src.torpedo_body import TUBE_STAGGER_S
        assert f"light {TUBE_STAGGER_S:g} s apart" in LAUNCH_FACT
        salvo = ref["cases"]["cruiser_torpedo/coast_ahead"]
        assert {b - a for a, b in zip(salvo, salvo[1:])} == {TUBE_STAGGER_S}
        assert LAUNCH_FACT in prompts.TORPEDO_TACTICS_BLOCK
        assert LAUNCH_FACT in prompts.ADMIRAL_TORPEDO_DOCTRINE
        spec = importlib.util.spec_from_file_location(
            "launch_sequence_facts", "scripts/launch_sequence_facts.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        got = mod.doctrine_facts()
        assert (got["ahead_s"], got["half_round_s"]) == (ref["ahead_s"], ref["half_round_s"])

    def test_every_commander_surface_states_the_link_and_the_profiles(self):
        from src.llm.torpedo_doctrine import LINK_FACT, PROFILE_FACT
        from src.llm import admiral_tools, fleet_draft, prompts
        issue = next(t for t in admiral_tools.ADMIRAL_TOOLS
                     if t["function"]["name"] == "issue_order")["function"]["parameters"]
        assert LINK_FACT in issue["properties"]["torpedo_salvo"]["description"]
        assert issue["properties"]["torpedo_profile"]["description"] == PROFILE_FACT
        assert LINK_FACT in prompts.TORPEDO_TACTICS_BLOCK
        assert PROFILE_FACT in prompts.TORPEDO_TACTICS_BLOCK
        assert LINK_FACT in prompts.ADMIRAL_TORPEDO_DOCTRINE
        assert PROFILE_FACT in prompts.ADMIRAL_TORPEDO_DOCTRINE
        draft = fleet_draft._selection_prompt("A", "alpha", 100, 8, "CAT", 500)
        assert LINK_FACT in draft and PROFILE_FACT in draft

    def test_no_surface_promises_more_retargeting_than_the_engine_delivers(self):
        """The pre-link text ("retarget the nearest reachable enemy ... so
        overkill partially carries onto the next hull") is gone: the engine
        never picked the nearest, and the Opus admiral read it as 'overkill
        retargets'."""
        import inspect
        from src.llm import admiral_tools, fleet_draft, prompts, tools, mcp_server
        for mod in (admiral_tools, fleet_draft, prompts, tools, mcp_server):
            text = inspect.getsource(mod)
            assert "retarget the nearest" not in text, mod.__name__
            assert "overkill partially carries" not in text, mod.__name__
            assert "retarget a\n  reachable enemy on their own" not in text, mod.__name__

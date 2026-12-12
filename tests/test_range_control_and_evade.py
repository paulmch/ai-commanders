"""
Anti-merge: EVADE without a threat holds its course, HEADING is the range
control tool (turn, then burn; throttle 0 = attitude only), and commanders get
precomputed headings whose stated effects come true in the engine.

Background: in the Sonnet-5 vs DeepSeek battle (data/recordings/
sonnet5_vs_dsv41flash_150pt_20260926) the fleets flew through each other at
~4.6 km/s after a single pass. EVADE with no threat used to INTERCEPT the
nearest enemy with a wobble ("hold the wall" chased), every maneuver closed
range, and nobody was told that a 3 g corvette needs 156 s / 359 km to kill
4.6 km/s of closure.
"""

import json
import math
from pathlib import Path

import pytest

from src.physics import Vector3D
from src.simulation import (
    CombatSimulation,
    HEADING_BURN_CONE_DEG,
    Maneuver,
    ManeuverType,
    WOBBLE_JINK_ACCEL_S,
    create_ship_from_fleet_data,
)
from src.llm.range_control import (
    MERGE_KM,
    PASS_WIDE_TARGET_KM,
    analyze_range_control,
    admiral_range_control,
    captain_range_control,
    format_heading_options,
    formation_heading_maneuvers,
    formation_throttles,
    ship_accel_ms2,
)

FLEET = json.loads((Path(__file__).parent.parent / "data" / "fleet_ships.json").read_text())


def _ship(sim, sid, stype, faction, pos_km, vel_kps=(0.0, 0.0, 0.0), fwd=(1.0, 0.0, 0.0)):
    ship = create_ship_from_fleet_data(
        sid, stype, faction, FLEET,
        position=Vector3D(*(c * 1000.0 for c in pos_km)),
        velocity=Vector3D(*(c * 1000.0 for c in vel_kps)),
        forward=Vector3D(*fwd))
    ship.name = sid
    sim.add_ship(ship)
    return ship


def _coast(ship):
    ship.current_maneuver = Maneuver(ManeuverType.MAINTAIN, start_time=0.0, duration=0.0)


def _range_km(a, b):
    return (a.position - b.position).magnitude / 1000.0


def _evade(sim, ship_id, throttle=1.0):
    sim.inject_command(ship_id, Maneuver(
        ManeuverType.EVASIVE, start_time=sim.current_time, duration=30.0, throttle=throttle))


def _fly_option(sim, ship, opt, extra_s=0):
    """Fly a precomputed heading for its stated turn+burn time, renewing it
    every 30 s checkpoint exactly as a commander would."""
    t0 = sim.current_time
    t_end = t0 + opt.turn_s + opt.burn_s
    h = {"x": opt.heading.x, "y": opt.heading.y, "z": opt.heading.z}
    while sim.current_time < t_end - 1e-6:
        if (sim.current_time - t0) % 30.0 < 1e-6:
            sim.inject_command(ship.ship_id, Maneuver(
                ManeuverType.HEADING, start_time=sim.current_time,
                duration=min(30.0, t_end - sim.current_time),
                throttle=opt.throttle, heading_direction=h))
        sim.step()
    for _ in range(int(extra_s)):
        sim.step()


# =============================================================================
# A. EVADE with no threat holds its course
# =============================================================================

class TestEvadeWithoutThreatHoldsCourse:

    def test_ship_at_rest_does_not_close_on_the_enemy(self):
        sim = CombatSimulation(seed=4, time_step=1.0)
        me = _ship(sim, "me", "corvette", "alpha", (0, 0, 0))
        foe = _ship(sim, "foe", "battleship", "beta", (500, 0, 0), fwd=(-1, 0, 0))
        _coast(foe)
        r0 = _range_km(me, foe)
        speeds = []
        for k in range(180):
            if k % 30 == 0:
                _evade(sim, "me")
            sim.step()
            assert me.execution_mode == "WOBBLE"
            speeds.append(me.velocity.magnitude)
        # The old WOBBLE intercepted the nearest enemy: ~475 km closer after
        # 3 minutes at 3 g. Holding course, the weave stays local.
        assert abs(_range_km(me, foe) - r0) < 10.0
        jink = me.kinematic_state.max_acceleration_ms2() * WOBBLE_JINK_ACCEL_S
        assert max(speeds) < 2.0 * jink

    def test_moving_ship_keeps_its_course_and_closure(self):
        sim = CombatSimulation(seed=4, time_step=1.0)
        # Crossing the enemy's bow at 2 km/s while closing at 1 km/s.
        me = _ship(sim, "me", "corvette", "alpha", (0, 0, 0), vel_kps=(1.0, 2.0, 0.0),
                   fwd=(0, 1, 0))
        foe = _ship(sim, "foe", "destroyer", "beta", (400, 0, 0), fwd=(-1, 0, 0))
        _coast(foe)
        v0 = Vector3D(me.velocity.x, me.velocity.y, me.velocity.z)
        samples = []
        for k in range(240):
            if k % 30 == 0:
                _evade(sim, "me")
            sim.step()
            samples.append(me.velocity)
        mean = Vector3D(sum(v.x for v in samples) / len(samples),
                        sum(v.y for v in samples) / len(samples),
                        sum(v.z for v in samples) / len(samples))
        # Course held: the mean velocity stays on the original vector (the
        # renewed orders keep the latched course - no random walk), and no
        # sample strays further than the weave amplitude.
        jink = me.kinematic_state.max_acceleration_ms2() * WOBBLE_JINK_ACCEL_S
        assert (mean - v0).magnitude < 0.5 * jink
        assert max((v - v0).magnitude for v in samples) < 2.0 * jink
        assert math.degrees(mean.angle_to(v0)) < 3.0

    def test_wobble_has_no_implicit_target(self):
        sim = CombatSimulation(seed=4, time_step=1.0)
        me = _ship(sim, "me", "corvette", "alpha", (0, 0, 0))
        _ship(sim, "foe", "battleship", "beta", (300, 0, 0), fwd=(-1, 0, 0))
        _evade(sim, "me")
        sim.step()
        assert me.current_maneuver.hold_velocity is not None
        assert me.current_maneuver.target_id is None


# =============================================================================
# HEADING: turn first, then burn; throttle 0 = attitude only
# =============================================================================

class TestContinuousBurn:

    @pytest.mark.parametrize("throttle", [0.0, 0.4, 1.0])
    def test_reverse_heading_burns_immediately_along_the_actual_nose(self, throttle):
        sim = CombatSimulation(seed=4, time_step=1.0)
        me = _ship(sim, "me", "dreadnought", "alpha", (0, 0, 0))
        order = Maneuver(ManeuverType.HEADING, 0, throttle=throttle,
                         heading_direction=dict(x=-1, y=0, z=0), burn_mode="continuous")
        sim.inject_command("me", order)
        propellant = me.kinematic_state.propellant_kg
        sim.step()
        assert me.applied_throttle == pytest.approx(throttle)
        assert me.forward.x > 0.99
        if throttle:
            assert me.velocity.x > 0  # real drift while the hull is still turning
            assert me.kinematic_state.propellant_kg < propellant
        else:
            assert me.velocity.magnitude == 0
            assert me.kinematic_state.propellant_kg == propellant
        for _ in range(90):
            sim.step()
            assert me.applied_throttle == pytest.approx(throttle)
        if throttle:
            assert me.forward.x < -0.99

    def test_continuous_evade_weaves_without_recentring_or_consuming_sim_rng(self):
        def fly(renew):
            sim = CombatSimulation(seed=11, time_step=1.0)
            me = _ship(sim, "me", "dreadnought", "alpha", (0, 0, 0))
            samples = []
            rng = sim.rng.getstate()
            for t in range(120):
                if t == 0 or (renew and t % 30 == 0):
                    sim.inject_command("me", Maneuver(ManeuverType.EVASIVE, t,
                                       duration=30 if renew else 0, throttle=1, burn_mode="continuous"))
                sim.step()
                assert me.current_maneuver._weave_axis.to_tuple() == (1, 0, 0)
                assert me.execution_mode == "WEAVE"
                assert me.applied_throttle == pytest.approx(1.0)
                samples.append(me.forward.to_tuple())
            assert sim.rng.getstate() == rng
            assert len(set(samples)) > 30
            assert me.velocity.x > 0
            assert sim._get_evasion_status(me)["mode"] == "WEAVE"
            return samples

        assert fly(True) == fly(False)

    def test_continuous_burn_still_runs_out_of_propellant(self):
        sim = CombatSimulation(seed=4, time_step=1.0)
        me = _ship(sim, "me", "corvette", "alpha", (0, 0, 0))
        me.kinematic_state.propellant_kg = 0.0
        sim.inject_command("me", Maneuver(ManeuverType.EVASIVE, 0, burn_mode="continuous"))
        sim.step()
        assert me.applied_throttle == 0.0
        assert me.velocity.magnitude == 0

    def test_raw_recording_does_not_opt_in(self):
        from src.replay_evidence import json_value
        from scripts.replay_relay_movement import decode_command
        old = Maneuver(ManeuverType.EVASIVE, 0)
        assert "burn_mode" not in json_value(old)
        assert decode_command(json_value(old)).burn_mode is None
        sim = CombatSimulation(seed=4, time_step=1.0)
        me = _ship(sim, "me", "corvette", "alpha", (0, 0, 0))
        sim.inject_command("me", Maneuver(ManeuverType.EVASIVE, 0, burn_mode="continuous"))
        raw = json_value(me.current_maneuver)
        assert "_weave_axis" not in raw
        assert decode_command(raw).burn_mode == "continuous"


class TestHeadingAttitudeAndBurn:

    @pytest.mark.parametrize("stype", ["corvette", "destroyer"])
    def test_throttle_zero_turns_the_nose_without_changing_velocity(self, stype):
        sim = CombatSimulation(seed=1, time_step=1.0)
        ship = _ship(sim, "s", stype, "alpha", (0, 0, 0), vel_kps=(1.0, 0.2, 0.0))
        v0 = Vector3D(ship.velocity.x, ship.velocity.y, ship.velocity.z)
        target = Vector3D(0, 1, 0)
        sim.inject_command("s", Maneuver(
            ManeuverType.HEADING, start_time=0.0, duration=0.0, throttle=0.0,
            heading_direction={"x": 0, "y": 1, "z": 0}))
        # Documented RCS turn time (fleet data, CLAUDE.md "90 deg Turn (RCS)").
        rcs_90 = FLEET["ships"][stype]["attitude_control"]["rcs"]["time_to_rotate_90_deg_s"]
        for _ in range(int(math.ceil(rcs_90 * 1.1))):
            sim.step()
            assert ship.applied_throttle == 0.0
        assert (ship.velocity - v0).magnitude < 1e-9
        assert math.degrees(ship.forward.angle_to(target)) < 1.0

    def test_burning_heading_turns_before_it_burns(self):
        """A 180-degree flip no longer throws the ship sideways."""
        sim = CombatSimulation(seed=1, time_step=1.0)
        ship = _ship(sim, "s", "corvette", "alpha", (0, 0, 0))
        sim.inject_command("s", Maneuver(
            ManeuverType.HEADING, start_time=0.0, duration=0.0, throttle=1.0,
            heading_direction={"x": -1, "y": 0, "z": 0}))
        for _ in range(60):
            sim.step()
        v = ship.velocity
        assert v.x < -1000.0                      # it burned along the heading
        # Sideways residue: only the token turning burn (was ~300 m/s when
        # the drive burned at full throttle all the way round).
        assert math.hypot(v.y, v.z) < 40.0


# =============================================================================
# B'. Precomputed headings do what they say
# =============================================================================

def _duel(own_type, en_type, rng_km, closing_kps, lateral_km=0.0, seed=3):
    sim = CombatSimulation(seed=seed, time_step=1.0)
    me = _ship(sim, "me", own_type, "alpha", (0, 0, 0), vel_kps=(closing_kps, 0, 0))
    foe = _ship(sim, "foe", en_type, "beta", (rng_km, lateral_km, 0), fwd=(-1, 0, 0))
    _coast(foe)
    return sim, me, foe


class TestPrecomputedHeadings:

    @pytest.mark.parametrize("own,foe_type,rng,closing", [
        ("corvette", "battleship", 500.0, 1.5),
        ("destroyer", "cruiser", 400.0, 1.0),
        ("battleship", "corvette", 1500.0, 2.0),
    ])
    def test_cancel_closure_holds_range_as_stated(self, own, foe_type, rng, closing):
        sim, me, foe = _duel(own, foe_type, rng, closing)
        group = analyze_range_control(sim, [me])[0]
        opt = group.option("cancel")
        assert opt.throttle == pytest.approx(1.0)
        assert "TAIL to enemy" in opt.aspect       # the nose points away while braking
        _fly_option(sim, me, opt)
        held = _range_km(me, foe)
        assert held == pytest.approx(opt.end_range_km, rel=0.01)
        assert (me.velocity - foe.velocity).magnitude < 60.0
        _fly_option(sim, me, group.option("face"))  # coast & shoot a checkpoint
        for _ in range(30):
            sim.step()
        assert _range_km(me, foe) == pytest.approx(held, abs=3.0)

    def test_small_closure_is_cancelled_within_one_checkpoint(self):
        sim, me, foe = _duel("corvette", "destroyer", 300.0, 0.3)
        opt = analyze_range_control(sim, [me])[0].option("cancel")
        assert opt.turn_s + opt.burn_s <= 30.0 + 1e-6
        assert 0.0 < opt.throttle < 1.0            # spread over the checkpoint
        _fly_option(sim, me, opt)
        assert (me.velocity - foe.velocity).magnitude < 30.0
        assert _range_km(me, foe) == pytest.approx(opt.end_range_km, rel=0.01)

    def test_pass_wide_turns_a_merge_into_a_wide_pass(self):
        sim, me, foe = _duel("corvette", "battleship", 600.0, 3.0, lateral_km=20.0)
        group = analyze_range_control(sim, [me])[0]
        assert group.cpa_km == pytest.approx(20.0, abs=0.5)
        opt = group.option("wide")
        assert opt.cpa_km >= PASS_WIDE_TARGET_KM
        closest = float("inf")
        t0 = sim.current_time
        _fly_option(sim, me, opt)
        while sim.current_time - t0 < opt.cpa_t_s + 60.0:
            sim.step()
            closest = min(closest, _range_km(me, foe))
        assert closest >= 0.95 * opt.cpa_km
        assert closest > 5.0 * group.cpa_km

    def test_merge_warning_when_braking_is_too_late(self):
        # The recorded merge: 4.6 km/s closure, ~312 km out.
        sim = CombatSimulation(seed=3, time_step=1.0)
        me = _ship(sim, "me", "corvette", "alpha", (0, 0, 0), vel_kps=(2.3, 0, 0))
        foe = _ship(sim, "foe", "battleship", "beta", (312, 1.1, 0), vel_kps=(-2.3, 0, 0),
                    fwd=(-1, 0, 0))
        _coast(foe)
        text = captain_range_control(sim, me)
        assert "!! MERGE IN 68 s at 1.1 km" in text
        assert "too late to brake" in text
        assert "stop: 156 s / " in text and " km at 3.0g" in text
        group = analyze_range_control(sim, [me])[0]
        assert group.stop_km == pytest.approx(359.5, abs=1.0)   # 4.6^2 / (2 * 3 g)
        assert "pass wide" in text and "set_heading(" in text
        assert "TAIL to enemy" in text and "nose 212 cm" in text

    def test_early_warning_while_braking_still_works(self):
        sim = CombatSimulation(seed=3, time_step=1.0)
        me = _ship(sim, "me", "corvette", "alpha", (0, 0, 0), vel_kps=(4.6, 0, 0))
        foe = _ship(sim, "foe", "battleship", "beta", (480, 0.5, 0), fwd=(-1, 0, 0))
        _coast(foe)
        group = analyze_range_control(sim, [me])[0]
        assert group.warning and "braking must start within" in group.warning
        assert group.option("cancel").cpa_km > MERGE_KM

    def test_no_warning_without_a_merge(self):
        sim, me, foe = _duel("destroyer", "corvette", 600.0, 0.8, lateral_km=200.0)
        assert analyze_range_control(sim, [me])[0].warning is None


# =============================================================================
# Formation: one heading, matched acceleration, synchronized burn
# =============================================================================

class TestFormationHeading:

    def _fleet(self, sim):
        ships = [
            _ship(sim, "c", "corvette", "alpha", (0, 0, 0)),
            _ship(sim, "d", "destroyer", "alpha", (0, 20, 0), fwd=(0, 1, 0)),
            _ship(sim, "b", "battleship", "alpha", (0, 40, 0), fwd=(1, 1, 0)),
        ]
        foe = _ship(sim, "foe", "cruiser", "beta", (800, 20, 0), fwd=(-1, 0, 0))
        _coast(foe)
        return ships

    def test_throttles_match_the_slowest_hull(self):
        sim = CombatSimulation(seed=2, time_step=1.0)
        ships = self._fleet(sim)
        thr = formation_throttles(ships, 1.0)
        accels = {s.ship_id: ship_accel_ms2(s) * thr[s.ship_id] for s in ships}
        assert thr["b"] == pytest.approx(1.0)
        assert max(accels.values()) == pytest.approx(min(accels.values()), rel=1e-9)
        maneuvers = formation_heading_maneuvers(sim, ships, {"x": -1, "y": 0.3, "z": 0}, 1.0)
        assert len({m.burn_start_time for m in maneuvers.values()}) == 1

    def test_fleet_heading_keeps_the_formation(self):
        sim = CombatSimulation(seed=2, time_step=1.0)
        ships = self._fleet(sim)

        def spread():
            return [(a.position - b.position).magnitude for a, b in
                    ((ships[0], ships[1]), (ships[1], ships[2]), (ships[0], ships[2]))]

        before = spread()
        start = Vector3D(ships[0].position.x, ships[0].position.y, ships[0].position.z)
        for k in range(180):
            if k % 30 == 0:
                for sid, m in formation_heading_maneuvers(
                        sim, ships, {"x": -1, "y": 0.3, "z": 0}, 1.0).items():
                    sim.inject_command(sid, m)
            sim.step()
        after = spread()
        travelled_km = (ships[0].position - start).magnitude / 1000.0
        assert travelled_km > 50.0
        for b, a in zip(before, after):
            assert abs(a - b) < 2500.0, (before, after)

    def test_admiral_all_ships_order_is_expanded_by_the_runner(self):
        from src.llm.battle_runner import BattleConfig, LLMBattleRunner
        from src.llm.captain import LLMCaptainConfig
        from src.llm.client import CallStats, ToolCall
        from src.llm.fleet_config import BattleFleetConfig
        from src.llm.prompts import CaptainPersonality

        seen = {"captain": [], "phase1": [], "order": []}

        class Stub:
            stats = CallStats()
            session_id = None

            def decide_with_tools(self, messages, tools, model=None, temperature=None,
                                  tool_choice="auto"):
                names = {t["function"]["name"] for t in tools}
                if names == {"issue_order"}:
                    seen["order"].append(messages)
                    return [ToolCall(id="1", name="issue_order", arguments={
                        "ship_name": "x", "order_text": "Hold formation.", "priority": "NORMAL"})]
                if "set_fleet_directive" in names:
                    seen["phase1"].append(messages)
                    return [
                        ToolCall(id="1", name="set_fleet_directive",
                                 arguments={"directive": "Cancel closure as one."}),
                        ToolCall(id="2", name="issue_order", arguments={
                            "ship_name": "all ships", "order_text": "Formation burn.",
                            "heading": {"x": -1, "y": 0, "z": 0}, "throttle": 1.0}),
                    ]
                seen["captain"].append(messages)
                return [ToolCall(id="1", name="respond_to_orders",
                                 arguments={"response_type": "ACKNOWLEDGE"})]

        fleet_config = BattleFleetConfig.from_dict({
            "battle_name": "Formation", "time_limit_s": 300.0, "decision_interval_s": 30.0,
            "initial_distance_km": 500.0,
            "alpha_fleet": {"admiral": {"model": "stub/m"}, "ships": [
                {"ship_type": "corvette", "model": "stub/m"},
                {"ship_type": "battleship", "model": "stub/m"}]},
            "beta_fleet": {"admiral": {"model": "stub/m"}, "ships": [
                {"ship_type": "destroyer", "model": "stub/m"}]},
        })
        config = BattleConfig(initial_distance_km=500.0, time_limit_s=300.0,
                              max_checkpoints=1, verbose=False, personality_selection=False,
                              record_battle=False, parallel_llm=False, seed=7)
        dummy = LLMCaptainConfig(name="-", ship_name="-", model="stub/m",
                                 personality=CaptainPersonality.BALANCED)
        runner = LLMBattleRunner(config=config, alpha_config=dummy, beta_config=dummy,
                                 client=Stub(), fleet_config=fleet_config)
        runner.run_fleet_battle(FLEET)

        alpha = [runner.simulation.get_ship(sid) for sid in runner.alpha_captains]
        maneuvers = {s.ship_id: s.current_maneuver for s in alpha}
        assert all(m.maneuver_type == ManeuverType.HEADING for m in maneuvers.values())
        accel = {s.ship_id: ship_accel_ms2(s) * maneuvers[s.ship_id].throttle for s in alpha}
        assert max(accel.values()) == pytest.approx(min(accel.values()), rel=1e-3)
        assert len({m.burn_start_time for m in maneuvers.values()}) == 1
        # The admiral saw range control (its headings, in the live user turn);
        # the per-ship order call saw the formation heading; the captains saw
        # the applied order.
        assert any("=== HEADINGS" in m[-1]["content"] and "cancel closure" in m[-1]["content"]
                   for m in seen["phase1"])
        assert any("FLEET HEADING IN FORCE" in m[-1]["content"] for m in seen["order"])
        captain_turns = [m[-1]["content"] for m in seen["captain"]]
        assert any("HEADING ORDER (ALREADY APPLIED" in t and "FORMATION" in t
                   for t in captain_turns)
        assert any("=== RANGE CONTROL" in t for t in captain_turns)


# =============================================================================
# Prompt / MCP surfaces
# =============================================================================

class TestSurfaces:

    def test_admiral_block_has_formation_throttles(self):
        sim = CombatSimulation(seed=2, time_step=1.0)
        c = _ship(sim, "Dart-1", "corvette", "alpha", (0, 0, 0))
        b = _ship(sim, "Anvil-1", "battleship", "alpha", (0, 20, 0))
        _ship(sim, "Wall-1", "battleship", "beta", (400, 0, 0), vel_kps=(-1.0, 0, 0),
              fwd=(-1, 0, 0))
        text = admiral_range_control(sim, [c, b])
        assert "RANGE CONTROL" in text and "cancel closure" in text
        assert "Dart-1 33%" in text and "Anvil-1 100%" in text
        assert 'ship_name="all ships"' in text

    def test_heading_order_is_shown_as_applied(self):
        from src.llm.admiral import AdmiralOrder
        from src.llm.prompts import format_admiral_orders_for_captain
        order = AdmiralOrder(target_ship_id="a", target_ship_name="A", order_text="Hold.",
                             heading={"x": -1.0, "y": 0.0, "z": 0.0}, throttle=1.0,
                             formation=True, applied_throttle=0.33)
        text = format_admiral_orders_for_captain([order], "Hold the wall.")
        assert "HEADING ORDER (ALREADY APPLIED" in text
        assert "33% throttle" in text and "FORMATION" in text

    def test_mcp_fleet_heading_and_state(self):
        from src.llm.mcp_controller import apply_mcp_commands_to_simulation
        from src.llm.mcp_state import MCPCommand, MCPCommandType
        from src.llm.range_control import mcp_range_control
        sim = CombatSimulation(seed=2, time_step=1.0)
        c = _ship(sim, "c", "corvette", "alpha", (0, 0, 0))
        b = _ship(sim, "b", "battleship", "alpha", (0, 20, 0))
        _ship(sim, "foe", "destroyer", "beta", (500, 0, 0), vel_kps=(-2.0, 0, 0),
              fwd=(-1, 0, 0))
        state = mcp_range_control(sim, [c, b])
        assert state["fleet_groups"][0]["options"][0]["option"] == "cancel"
        assert state["formation_throttles"]["c"] == pytest.approx(1.0 / 3.0, rel=0.01)
        cmd = MCPCommand(MCPCommandType.SET_MANEUVER, ship_id="all", parameters={
            "maneuver_type": "HEADING", "throttle": 1.0,
            "heading_direction": {"x": -1, "y": 0, "z": 0}})
        result = apply_mcp_commands_to_simulation([cmd], sim, "alpha")
        assert {r["ship_id"] for r in result["applied"]} == {"c", "b"}
        assert c.current_maneuver.throttle == pytest.approx(1.0 / 3.0, rel=0.01)
        assert b.current_maneuver.throttle == pytest.approx(1.0)
        assert c.current_maneuver.burn_start_time == b.current_maneuver.burn_start_time


class TestHeuristicCaptainRangeControl:

    # The pass-4 ("legacy") doctrine's range control; the tactical doctrine's
    # is pinned in tests/test_heuristic_tactics.py.
    def _captain(self, stype, doctrine="legacy"):
        from src.llm.captain import LLMCaptainConfig
        from src.llm.heuristic_captain import HEURISTIC_MODEL, HeuristicCaptain
        from src.llm.prompts import CaptainPersonality
        return HeuristicCaptain(LLMCaptainConfig(
            name="H", ship_name="me", model=HEURISTIC_MODEL,
            personality=CaptainPersonality.BALANCED, ship_type=stype, fleet_data=FLEET),
            doctrine=doctrine)

    def test_tactical_keep_range_order_holds_the_current_range(self):
        sim, me, foe = _duel("destroyer", "cruiser", 400.0, 1.0)
        captain = self._captain("destroyer", doctrine="tactical")
        captain.receive_admiral_orders([self._order("Keep range at 400 km, do not chase.")])
        moves = [c for c in captain.decide("me", sim) if isinstance(c, Maneuver)]
        assert moves and moves[0].maneuver_type == ManeuverType.HOLD_RANGE
        assert moves[0].target_id == "foe" and moves[0].hold_range_m is None   # latched by the engine

    def test_tactical_keeps_an_applied_admiral_heading(self):
        sim, me, foe = _duel("destroyer", "cruiser", 400.0, 1.0)
        captain = self._captain("destroyer", doctrine="tactical")
        captain.receive_admiral_orders([self._order("Formation burn.", {"x": -1, "y": 0, "z": 0})])
        captain.decide("me", sim)
        names = [tc.name for tc in captain.last_tool_calls]
        assert "set_maneuver" not in names and "set_heading" not in names

    def _order(self, text, heading=None):
        from src.llm.admiral import AdmiralOrder
        return AdmiralOrder(target_ship_id="me", target_ship_name="me", order_text=text,
                            heading=heading, throttle=1.0 if heading else None)

    def test_keeps_an_applied_admiral_heading(self):
        sim, me, foe = _duel("destroyer", "cruiser", 400.0, 1.0)
        captain = self._captain("destroyer")
        captain.receive_admiral_orders([self._order("Formation burn.", {"x": -1, "y": 0, "z": 0})])
        captain.decide("me", sim)
        names = [tc.name for tc in captain.last_tool_calls]
        assert "set_maneuver" not in names and "set_heading" not in names

    def test_keep_range_order_flies_the_cancel_closure_heading(self):
        sim, me, foe = _duel("destroyer", "cruiser", 400.0, 1.0)
        captain = self._captain("destroyer")
        captain.receive_admiral_orders([self._order("Keep range at 400 km, do not chase.")])
        commands = captain.decide("me", sim)
        heading = [c for c in commands if isinstance(c, Maneuver)]
        assert heading and heading[0].maneuver_type == ManeuverType.HEADING
        h = heading[0].heading_direction
        assert h["x"] < -0.99                   # against the 1 km/s closure

    def test_torpedo_boat_inside_standoff_burns_to_hold_range(self):
        sim, me, foe = _duel("corvette", "battleship", 200.0, 1.5)
        captain = self._captain("corvette")
        commands = captain.decide("me", sim)
        maneuvers = [c for c in commands if isinstance(c, Maneuver)]
        assert maneuvers[0].maneuver_type == ManeuverType.HEADING


# =============================================================================
# Determinism
# =============================================================================

def test_evade_weave_and_range_control_are_deterministic():
    def run():
        sim = CombatSimulation(seed=11, time_step=1.0)
        me = _ship(sim, "me", "corvette", "alpha", (0, 0, 0), vel_kps=(1.0, 0.5, 0))
        foe = _ship(sim, "foe", "battleship", "beta", (450, 30, 0), fwd=(-1, 0, 0))
        _coast(foe)
        text = captain_range_control(sim, me)
        for k in range(150):
            if k % 30 == 0:
                _evade(sim, "me")
            sim.step()
        return text, me.position.to_tuple(), me.velocity.to_tuple()

    assert run() == run()


def test_heading_burn_cone_constant_is_what_the_estimates_assume():
    # range_control's burn-start model and the engine share this constant.
    assert 0.0 < HEADING_BURN_CONE_DEG <= 15.0


# =============================================================================
# Evidence: a corvette group kites a charging battleship line at ~300 km
# =============================================================================

def test_corvette_group_kites_a_battleship_line_with_the_precomputed_headings():
    """
    A commander that only ever picks one of the precomputed options - coast &
    shoot while braking now would still stop outside the band, cancel closure
    once the stated hold range falls into it, open range if pushed inside -
    flown as ONE formation heading for the group, holds ~300 km against a
    battleship line that INTERCEPTs at full burn: no merge, formation intact.
    """
    import itertools
    target_km, tol_km = 300.0, 30.0
    sim = CombatSimulation(seed=5, time_step=1.0)
    noses = [(1, 0, 0), (0, 1, 0), (-1, 1, 0), (0, -1, 0)]
    darts = [_ship(sim, f"dart{i}", "corvette", "alpha", (0, 15 * i, 0), fwd=noses[i])
             for i in range(4)]
    walls = [_ship(sim, f"wall{i}", "battleship", "beta", (700, -10 + 20 * i, 0),
                   fwd=(-1, 0, 0)) for i in range(3)]

    def spacing():
        return [(a.position - b.position).magnitude for a, b in itertools.combinations(darts, 2)]

    spacing0 = spacing()
    in_band, closest, worst_dev = [], float("inf"), 0.0
    for _ in range(22):
        for w in walls:
            prey = min(darts, key=lambda d: (d.position - w.position).magnitude)
            sim.inject_command(w.ship_id, Maneuver(
                ManeuverType.INTERCEPT, start_time=sim.current_time, duration=30.0,
                throttle=1.0, target_id=prey.ship_id))
        group = analyze_range_control(sim, darts)[0]
        cancel = group.option("cancel")
        if group.range_km < target_km - tol_km and group.closing_kps > -0.3:
            opt = group.option("open")
        elif cancel.end_range_km > target_km + tol_km and not group.warning:
            opt = group.option("face")
        else:
            opt = cancel
        for sid, m in formation_heading_maneuvers(sim, darts, opt.heading, opt.throttle).items():
            sim.inject_command(sid, m)
        for _ in range(30):
            sim.step()
            closest = min(closest, min(_range_km(d, w) for d in darts for w in walls))
        centre = lambda ships: Vector3D(sum(s.position.x for s in ships) / len(ships),
                                        sum(s.position.y for s in ships) / len(ships), 0.0)
        rng = (centre(darts) - centre(walls)).magnitude / 1000.0
        in_band.append(abs(rng - target_km) <= tol_km)
        worst_dev = max(worst_dev, max(abs(a - b) for a, b in zip(spacing(), spacing0)))

    streak = max(len(list(g)) for held, g in itertools.groupby(in_band) if held)
    assert streak >= 10, in_band
    assert closest > target_km - 2 * tol_km          # never merged, never even close
    assert worst_dev < 1000.0                         # formation held to < 1 km
    assert walls[0].velocity.magnitude > 5000.0       # the line really was charging


# =============================================================================
# ADM-09: honest cancel option, re-engage after a pass, torpedo launch window
# =============================================================================

class TestRangeControlHonesty:

    def test_out_accelerated_cancel_is_impossible_not_matched(self):
        """A 1 g battle line vs a 3 g corvette swarm burning at it: no burn of
        ours can null the closure, and the block must not claim it is matched."""
        sim = CombatSimulation(seed=1, time_step=1.0)
        me = _ship(sim, "bb", "battleship", "alpha", (0, 0, 0))
        for i in range(3):
            d = _ship(sim, f"d{i}", "corvette", "beta", (300, 5 * i, 0), vel_kps=(-2.0, 0, 0),
                      fwd=(-1, 0, 0))
            d.applied_throttle = 1.0
        group = analyze_range_control(sim, [me])[0]
        assert group.rel_speed_kps * 1000.0 > 10.0
        cancel = group.option("cancel")
        assert cancel.throttle == 0.0
        assert cancel.effect.startswith("IMPOSSIBLE: he out-accelerates you")
        text = captain_range_control(sim, me)
        assert "matched" not in text
        assert "out-accelerates you toward you - braking cannot stop it" in text

    def test_matched_only_when_really_matched(self):
        sim = CombatSimulation(seed=1, time_step=1.0)
        me = _ship(sim, "me", "destroyer", "alpha", (0, 0, 0), vel_kps=(0.005, 0, 0))
        foe = _ship(sim, "foe", "cruiser", "beta", (400, 0, 0), fwd=(-1, 0, 0))
        _coast(foe)
        cancel = analyze_range_control(sim, [me])[0].option("cancel")
        assert cancel.effect.startswith("already matched")

    def test_opening_range_offers_a_re_engage_heading_that_works(self):
        # After a pass: 100 km apart and opening at 4 km/s.
        sim = CombatSimulation(seed=1, time_step=1.0)
        me = _ship(sim, "me", "corvette", "alpha", (0, 0, 0), vel_kps=(-2.0, 0, 0))
        foe = _ship(sim, "foe", "destroyer", "beta", (100, 10, 0), vel_kps=(2.0, 0, 0),
                    fwd=(-1, 0, 0))
        _coast(foe)
        group = analyze_range_control(sim, [me])[0]
        assert group.closing_kps < -3.9
        assert group.option("cancel").label == "hold range"
        opt = group.option("reengage")
        assert opt is not None and opt.label == "re-engage"
        assert "range stops opening after" in opt.effect
        _fly_option(sim, me, opt)
        rel = (foe.position - me.position)
        closing = -(rel.normalized().dot(foe.velocity - me.velocity)) / 1000.0
        assert closing == pytest.approx(1.0, abs=0.15)          # REENGAGE_CLOSING_KPS
        assert _range_km(me, foe) == pytest.approx(opt.end_range_km, rel=0.02)

    def test_re_engage_against_an_enemy_still_burning_away(self):
        """Reviewer repro: he flees at 2 km/s AND keeps burning away at 2 g.
        The re-engage burn must include his burn (it used to ignore it and
        promise 'range stops opening' while the range was still opening)."""
        sim = CombatSimulation(seed=1, time_step=1.0)
        me = _ship(sim, "me", "corvette", "alpha", (0, 0, 0))
        foe = _ship(sim, "foe", "destroyer", "beta", (200, 0, 0), vel_kps=(2.0, 0, 0))
        foe.applied_throttle = 1.0
        foe.current_maneuver = Maneuver(ManeuverType.HEADING, start_time=0.0, duration=1e9,
                                        throttle=1.0, heading_direction={"x": 1, "y": 0, "z": 0})
        group = analyze_range_control(sim, [me])[0]
        hold, opt = group.option("cancel"), group.option("reengage")
        assert hold.label == "hold range" and opt.throttle == pytest.approx(1.0)
        # Matching his burn AND turning the opening into a closure takes longer
        # than matching it alone (the old option was shorter: impossible).
        assert opt.turn_s + opt.burn_s > hold.turn_s + hold.burn_s
        assert "while you keep matching his 2.0g burn" in opt.effect
        _fly_option(sim, me, opt)
        assert foe.velocity.x > 7000.0                          # he really kept burning
        rel = foe.position - me.position
        closing = -(rel.normalized().dot(foe.velocity - me.velocity)) / 1000.0
        assert closing == pytest.approx(1.0, abs=0.15)          # REENGAGE_CLOSING_KPS
        assert _range_km(me, foe) == pytest.approx(opt.end_range_km, rel=0.03)

    def test_re_engage_is_impossible_when_he_out_accelerates_you(self):
        sim = CombatSimulation(seed=1, time_step=1.0)
        me = _ship(sim, "me", "destroyer", "alpha", (0, 0, 0))
        foe = _ship(sim, "foe", "corvette", "beta", (200, 0, 0), vel_kps=(2.0, 0, 0))
        foe.applied_throttle = 1.0                                # 3 g away from a 2 g hull
        group = analyze_range_control(sim, [me])[0]
        opt = group.option("reengage")
        assert opt.throttle == 0.0
        assert opt.effect.startswith("IMPOSSIBLE: he out-accelerates you away from you")
        assert group.option("cancel").effect.endswith("the range opens as long as he keeps burning")
        text = captain_range_control(sim, me)
        assert "re-engage" in text and "stops opening" not in text

    def test_equal_acceleration_flight_is_impossible_not_a_runaway_solve(self):
        """Seeded battle hang (run_draft_battle --seed 11 --budget 200): a
        corvette fleeing a corvette at the same 3 g (4e-6 m/s^2 apart) gave
        the cancel solve a 9e8 s burn, and integrating it in 2 s steps never
        finished. A burn past the search horizon is no plan: both the hold
        and the re-engage option say IMPOSSIBLE, and the analysis is instant."""
        import time
        from src.llm.range_control import MAX_SOLVE_BURN_S, current_accel
        sim = CombatSimulation(seed=1, time_step=1.0)
        me = _ship(sim, "me", "corvette", "alpha", (0, 0, 0))
        foe = _ship(sim, "foe", "corvette", "beta", (200, 0, 0), vel_kps=(2.0, 0, 0))
        foe.applied_throttle = 0.9999999                      # a hair slower than us
        assert 0.0 < ship_accel_ms2(me) - current_accel(foe).magnitude < 1e-4
        t0 = time.perf_counter()
        group = analyze_range_control(sim, [me])[0]
        text = captain_range_control(sim, me)
        assert time.perf_counter() - t0 < 5.0
        for key in ("cancel", "reengage"):
            opt = group.option(key)
            assert opt.throttle == 0.0 and opt.burn_s <= MAX_SOLVE_BURN_S
            assert opt.effect.startswith("IMPOSSIBLE: he burns as hard as you can"), opt.effect
        assert "stops opening" not in text

    def test_closing_range_has_no_re_engage_option(self):
        sim, me, foe = _duel("corvette", "battleship", 500.0, 1.5)
        assert analyze_range_control(sim, [me])[0].option("reengage") is None

    def test_gunless_group_gets_the_launch_window_not_coast_and_shoot(self):
        sim, me, foe = _duel("corvette", "battleship", 500.0, 1.5)
        face = analyze_range_control(sim, [me])[0].option("face")
        assert face.label == "coast & launch"
        assert "torpedoes launched now keep their solution" in face.effect
        sim, me, foe = _duel("destroyer", "battleship", 500.0, 1.5)
        assert analyze_range_control(sim, [me])[0].option("face").label == "coast & shoot"

    def test_ship_frame_block_for_the_admirals_per_ship_order(self):
        from src.llm.range_control import format_range_control
        sim, me, foe = _duel("destroyer", "cruiser", 400.0, 1.0)
        text = format_range_control(analyze_range_control(sim, [me]), who="Ship", max_detail=1)
        assert "issue_order heading= for this ship" in text
        assert "If it coasts:" in text and "Its stop:" in text
        assert "heading(" in text and "set_heading(" not in text


class TestCaptainBlockSize:
    """Captain prompt size (pass-4 follow-up): the RANGE CONTROL block grew
    to ~1000 tokens once a second enemy group was in range - every heading
    for both groups, each with the armor thickness MY SHIP already lists."""

    @staticmethod
    def _two_groups():
        sim = CombatSimulation(seed=3, time_step=1.0)
        me = _ship(sim, "me", "destroyer", "alpha", (0, 0, 0), vel_kps=(2.0, 0, 0))
        near = _ship(sim, "near", "frigate", "beta", (80, 5, 0), fwd=(-1, 0, 0))
        far = _ship(sim, "far", "cruiser", "beta", (0, 400, 0), vel_kps=(0, -1.0, 0),
                    fwd=(0, -1, 0))
        _coast(near)
        _coast(far)
        return sim, me

    @staticmethod
    def _group_lines(text, label):
        lines = text.splitlines()
        start = next(i for i, l in enumerate(lines) if l.startswith(label))
        end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("GROUP")),
                   len(lines))
        return [l[2:16].strip() for l in lines[start + 1:end]       # labels are padded to 14
                if l.startswith("  ") and not l.strip().startswith(("If ", "!!"))]

    def test_second_group_lists_its_key_headings_only(self):
        sim, me = self._two_groups()
        infos = analyze_range_control(sim, [me])
        assert [i.names for i in infos] == [["near"], ["far"]]
        assert infos[0].warning and not infos[1].warning and infos[1].closing_kps > 0
        text = captain_range_control(sim, me)
        # Near-identical vectors are one line (cmdcap: "pass wide" = "flank
        # right" in 293 recorded turns): every heading is still listed.
        lines = [l for l in text.splitlines() if l.startswith("  ") and "set_heading(" in l]
        group_a = lines[:4]
        assert [l.split(" set_heading(")[0].strip() for l in group_a] == [
            "cancel closure = open range", "pass wide = flank right", "flank left",
            "coast & shoot"]
        # Closing, no merge: hold the range or turn the guns on him.
        assert self._group_lines(text, "GROUP B") == ["cancel closure", "coast & shoot"]
        # The admiral's fleet view keeps every heading for both groups.
        fleet = admiral_range_control(sim, [me])
        block = fleet[fleet.index("GROUP B"):]
        assert all(o.label in block for o in infos[1].options)

    def test_every_option_line_shows_the_armor_it_presents(self):
        # cmdcap C4/C6: every option line carries the same fields (range
        # effect, face + armor, guns that bear) - coast & shoot used to be
        # the only one with an armor number.
        from src.llm.range_control import format_range_control
        sim, me = self._two_groups()
        text = captain_range_control(sim, me)
        assert "TAIL to enemy ~128 s (tail 30 cm)" in text and "(nose 151 cm)" in text
        ship = format_range_control(analyze_range_control(sim, [me]), who="Ship", max_detail=1,
                                    armor_on_burns=False)
        assert "(tail 30 cm)" not in ship and "TAIL to enemy" in ship

    @pytest.mark.parametrize("warning,closing,expected", [
        ("MERGE IN 40 s", 2.0, ["cancel", "wide"]),
        (None, 1.0, ["cancel", "face"]),
        (None, -1.0, ["reengage", "face"]),
    ])
    def test_key_options_by_situation(self, warning, closing, expected):
        from src.llm.range_control import GroupRangeInfo, HeadingOption, _key_options
        x = Vector3D(1.0, 0.0, 0.0)
        opts = [HeadingOption(key=k, label=k, heading=x, throttle=0.0 if k == "face" else 1.0,
                              turn_s=0.0, burn_s=30.0, effect="")
                for k in ("cancel", "open", "reengage", "wide", "left", "right", "face")]
        info = GroupRangeInfo(label="GROUP B", names=["x"], ship_ids=["x"], range_km=300.0,
                              closing_kps=closing, rel_speed_kps=abs(closing), cpa_km=10.0,
                              cpa_t_s=100.0, stop_s=0.0, stop_km=0.0, flip_s=0.0, accel_g=2.0,
                              warning=warning, options=opts)
        assert sorted(o.key for o in _key_options(info, 2)) == sorted(expected)
        # An option with no heading (IMPOSSIBLE / already matched) is skipped.
        opts[0].throttle = 0.0
        keys = [o.key for o in _key_options(info, 2)]
        assert "cancel" not in keys and len(keys) == 2

    def test_doctrine_legend_quotes_the_constant(self):
        from src.llm.prompts import build_captain_doctrine
        from src.llm.range_control import CAPTAIN_SECONDARY_OPTIONS
        system = " ".join(build_captain_doctrine(ship_type="destroyer", fleet_data=FLEET).split())
        assert (f"RANGE CONTROL: every heading for the most urgent group, the "
                f"{CAPTAIN_SECONDARY_OPTIONS} key ones for the next") in system


# =============================================================================
# The same heading burns with evade: the overlay burns through the turn
# (owner: "burn through the turn with the percentage given in command.
# Predictions should account for that")
# =============================================================================

def _fly_option_evade(sim, ship, opt, evade="full"):
    t0 = sim.current_time
    t_end = t0 + opt.turn_s + opt.burn_s
    h = {"x": opt.heading.x, "y": opt.heading.y, "z": opt.heading.z}
    while sim.current_time < t_end - 1e-6:
        if (sim.current_time - t0) % 30.0 < 1e-6:
            sim.inject_command(ship.ship_id, Maneuver(
                ManeuverType.HEADING, start_time=sim.current_time,
                duration=min(30.0, t_end - sim.current_time),
                throttle=opt.throttle, heading_direction=h, evade=evade))
        sim.step()


class TestEvadeTurnImpulse:

    @pytest.mark.parametrize("own,foe_type,rng,closing", [
        ("destroyer", "cruiser", 380.0, 1.5),
        ("battlecruiser", "destroyer", 390.0, 1.0),
        ("dreadnought", "destroyer", 390.0, 0.5),
    ])
    def test_cancel_with_evade_states_the_range_it_flies(self, own, foe_type, rng, closing):
        # Nose on the enemy, an armed enemy inside EVADE_BURN_GUN_REACH_KM:
        # the overlay swings, and the 180 deg turn onto the brake heading
        # burns too - first toward him.
        sim, me, foe = _duel(own, foe_type, rng, closing)
        opt = analyze_range_control(sim, [me])[0].option("cancel")
        assert opt.evade_effect.startswith(
            f"evade under fire: the {opt.evade_turn_s:.0f} s turn burns too")
        assert opt.evade_end_range_km < opt.end_range_km     # the wrong-way push costs range
        _fly_option_evade(sim, me, opt)
        flown = _range_km(me, foe)
        assert flown == pytest.approx(opt.evade_end_range_km, rel=0.015)
        assert abs(flown - opt.evade_end_range_km) < 0.4 * abs(flown - opt.end_range_km)
        closing_now = (me.velocity - foe.velocity).dot(
            (foe.position - me.position).normalized())
        assert closing_now == pytest.approx(opt.evade_closing_mps, abs=70.0)

    def test_open_range_with_evade_states_the_range_it_flies(self):
        sim, me, foe = _duel("battlecruiser", "destroyer", 390.0, 1.0)
        opt = analyze_range_control(sim, [me])[0].option("open")
        assert "turn burns too" in opt.evade_effect
        _fly_option_evade(sim, me, opt)
        assert _range_km(me, foe) == pytest.approx(opt.evade_end_range_km, rel=0.01)

    def test_no_evade_clause_when_the_nose_is_already_near_the_heading(self):
        from src.llm.range_control import EVADE_NOTE_MIN_DEG
        sim, me, foe = _duel("destroyer", "cruiser", 380.0, 1.5)
        opt = analyze_range_control(sim, [me])[0].option("cancel")
        me.kinematic_state.forward = opt.heading
        again = analyze_range_control(sim, [me])[0]
        for o in again.options:
            off = math.degrees(me.forward.angle_to(o.heading))
            assert bool(o.evade_effect) == (o.throttle > 0 and o.burn_s > 0 and o.key != "face"
                                            and off >= EVADE_NOTE_MIN_DEG), o.key
        line = format_heading_options([analyze_range_control(sim, [me])[0]])
        assert "turn burns too" not in line.split("cancel")[1].split("\n")[0]

    def test_captain_order_check_states_the_turn_impulse_with_evade(self):
        from unittest.mock import Mock
        from src.llm.admiral import AdmiralOrder
        from src.llm.captain import LLMCaptain, LLMCaptainConfig
        sim, me, foe = _duel("destroyer", "cruiser", 380.0, 1.5)
        captain = LLMCaptain(LLMCaptainConfig(name="C", ship_name="me", ship_type="destroyer",
                                              fleet_data=FLEET, model="anthropic/claude-sonnet-5"),
                             client=Mock())
        captain.ship_id = "me"
        back = {"x": -1.0, "y": 0.0, "z": 0.0}

        def order(evade, fleet=None):
            # Built the way issue_order builds it (admiral._attach_heading).
            from src.llm.admiral import _attach_heading
            args = {"ship_name": "me", "order_text": "Brake.", "heading": back, "throttle": 1.0}
            if evade:
                args["evade"] = "full"
            o = AdmiralOrder(target_ship_id="me", target_ship_name="me", order_text="Brake.")
            _attach_heading(o, args, fleet)
            return o

        def check(evade):
            o = order(evade)
            assert o.heading is not None and bool((o.maneuver or {}).get("evade")) == evade
            return captain._order_check(o, sim, me, [])["engine"]

        plain, evading = check(False), check(True)
        turn = sim._estimate_turn_time(me, math.pi, engines_on=True)
        assert "turn burns too" not in plain
        assert f"with evade under fire the {turn:.0f} s turn burns too (180° off)" in evading
        cpa = lambda text: float(text.split("closest approach ")[1].split(" km")[0])
        # The 180 deg turn sweeps the push through the beam: the evade burn
        # moves the pass sideways (a merge without evade is not one with it).
        assert cpa(plain) < MERGE_KM < cpa(evading)
        # Flown: the heading with evade for the turn plus one checkpoint, then coasting.
        sim.inject_command("me", Maneuver(ManeuverType.HEADING, start_time=0.0,
                                          duration=turn + 30.0, throttle=1.0,
                                          heading_direction=back, evade="full"))
        closest = float("inf")
        for _ in range(450):
            sim.step()
            if sim.current_time >= turn + 30.0 and me.current_maneuver.maneuver_type != \
                    ManeuverType.MAINTAIN:
                _coast(me)
            closest = min(closest, _range_km(me, foe))
        assert closest == pytest.approx(cpa(evading), rel=0.15)

    def test_formation_headings_carry_no_evade_clause(self):
        # An "all ships" order holds every burn until the synced start: flown
        # with evade the hull comes round first and lands near the plain
        # statement, so the fleet-centre rows (admiral HEADINGS, MCP) and the
        # captain's check of a formation order state no turn impulse.
        from src.llm.range_control import formation_heading_maneuvers
        sim, me, foe = _duel("battlecruiser", "destroyer", 390.0, 1.0)
        opt = analyze_range_control(sim, [me], formation=True)[0].option("cancel")
        assert opt.evade_effect == "" and opt.evade_end_range_km is None
        assert "turn burns too" not in admiral_range_control(sim, [me])
        t0 = sim.current_time
        t_end = t0 + opt.turn_s + opt.burn_s
        h = {"x": opt.heading.x, "y": opt.heading.y, "z": opt.heading.z}
        while sim.current_time < t_end - 1e-6:
            if (sim.current_time - t0) % 30.0 < 1e-6:
                m = formation_heading_maneuvers(sim, [me], h, opt.throttle,
                                                duration=min(30.0, t_end - sim.current_time))
                m[me.ship_id].evade = "full"
                sim.inject_command(me.ship_id, m[me.ship_id])
            sim.step()
        assert _range_km(me, foe) == pytest.approx(opt.end_range_km, rel=0.04)

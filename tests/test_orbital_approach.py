"""
Tests for 30 s linear radiator travel, half-extended (partial) radiator mode,
the Pre-Battle Reactive Orbital Approach Phase, and the Orbital Relay Objective.
"""

import json
import math
from types import SimpleNamespace
import pytest

from src.combat import (
    HitLocation,
    RADIATOR_HIT_CHANCE_EXTENDED,
    RADIATOR_HIT_CHANCE_NOSE_EXTENDED,
    RADIATOR_HIT_CHANCE_NOSE_RETRACTED,
    RADIATOR_HIT_CHANCE_RETRACTED,
    radiator_hit_chance,
)
from src.llm.battle_runner import BattleConfig, LLMBattleRunner, load_fleet_data
from src.llm.captain import LLMCaptainConfig
from src.llm.client import LLMCallError
from src.llm.fleet_config import BattleFleetConfig
from src.llm.fleet_draft import (
    DraftedShip, FleetDraft, SHIP_POINT_COSTS, draft_to_fleet_definition, run_admiral_draft)
from src.llm.heuristic_captain import HEURISTIC_MODEL
from src.llm.orbital_approach import (
    ApproachConfig,
    ApproachTurnPlan,
    DEFAULT_HANDOFF_LEAD_S,
    HeuristicApproachAdmiral,
    LLMApproachAdmiral,
    ObjectiveTracker,
    OrbitalObjective,
    TaskGroupOrder,
    approach_draft_facts,
    approach_rules,
    effective_handoff_range_km,
    pair_makes_contact,
    resolve_direction_vector,
    run_orbital_approach,
)
from src.llm.prompts import CaptainPersonality
from src.llm.tools import radiator_command_from_args
from src.physics import Vector3D
from src.simulation import CombatSimulation, create_ship_from_fleet_data
from src.thermal import (
    RADIATOR_PARTIAL_EXTENSION,
    RADIATOR_TRANSITION_TIME_S,
    ThermalSystem,
)


@pytest.fixture(scope="module")
def fleet_data():
    return load_fleet_data()


class TestRadiatorTransitionAndPartialMode:
    def test_30s_linear_retraction_absorbs_expected_heat_under_full_burn(self, fleet_data):
        """
        Retracting linearly over 30 s under 780 MW full burn rejects ~50%
        average power -> ~11.7 GJ (+3.66% sink) accumulated during retraction.
        """
        th = ThermalSystem.from_ship_data(fleet_data["ships"]["cruiser"])
        th.radiators.extend_all(instant=True)
        th.set_drive_throttle(1.0)
        assert th.radiator_extension == pytest.approx(1.0)

        th.radiators.command_extension(0.0, instant=False)
        assert th.radiators_transitioning
        for _ in range(15):
            th.update(1.0)
        assert th.radiator_extension == pytest.approx(0.5, abs=1e-4)
        assert th.radiators_transitioning
        for _ in range(15):
            th.update(1.0)
        assert th.radiator_extension == pytest.approx(0.0, abs=1e-4)
        assert not th.radiators_transitioning
        # 30 s * (0.781 GW gen - 0.390 GW avg rejection) = 11.73 GJ
        assert th.heatsink.current_heat_gj == pytest.approx(11.73, abs=0.15)
        assert th.heat_percent == pytest.approx(11.73 / 320.0 * 100.0, abs=0.1)

    def test_partial_half_extended_mode_cooling_and_exposure(self, fleet_data):
        """
        Half-extended (0.5) takes 15 s from retracted, rejects 50% cooling
        (~390 MW), and scales hit exposure halfway between retracted & extended.
        """
        sim = CombatSimulation(time_step=1.0, decision_interval=1e9, seed=7)
        ship = create_ship_from_fleet_data(
            "a", "cruiser", "alpha", fleet_data,
            position=Vector3D(0, 0, 0), velocity=Vector3D(0, 0, 0),
            forward=Vector3D(1, 0, 0),
        )
        sim.add_ship(ship)
        th = ship.thermal_system
        th.heatsink.current_heat_gj = 160.0  # 50% heat

        assert sim.inject_command("a", {"type": "set_radiators", "mode": "partial"})
        assert th.radiator_posture == "partial"
        assert th.radiator_target_extension == pytest.approx(RADIATOR_PARTIAL_EXTENSION)

        # 15 s reaches 0.5 exactly
        for _ in range(15):
            sim.step()
        assert th.radiator_extension == pytest.approx(0.5, abs=1e-4)
        assert not th.radiators_transitioning

        # Steady-state rejection on tick 16 is ~390 MW (0.390 GW)
        sim.step()
        assert th.rad_out_gw == pytest.approx(0.390, abs=0.002)

        # Hit chance interpolates cleanly halfway between retracted and extended
        mid_lat = radiator_hit_chance(HitLocation.LATERAL, True, 0.5)
        assert mid_lat == pytest.approx(
            0.5 * (RADIATOR_HIT_CHANCE_RETRACTED + RADIATOR_HIT_CHANCE_EXTENDED)
        )
        mid_nose = radiator_hit_chance(HitLocation.NOSE, True, 0.5)
        assert mid_nose == pytest.approx(
            0.5 * (RADIATOR_HIT_CHANCE_NOSE_RETRACTED + RADIATOR_HIT_CHANCE_NOSE_EXTENDED)
        )

    def test_set_radiators_tool_normalizes_partial_and_extension(self):
        assert radiator_command_from_args({"mode": "partial"}) == {
            "type": "set_radiators", "mode": "partial", "extension": 0.5, "extend": True
        }
        assert radiator_command_from_args({"mode": "half"})["extension"] == 0.5
        assert radiator_command_from_args({"extension": 0.5})["mode"] == "partial"
        assert radiator_command_from_args({"extend": "half"})["extension"] == 0.5
        assert radiator_command_from_args({"extension": 0.0}) == {
            "type": "set_radiators", "extend": False
        }
        assert radiator_command_from_args({"extension": 1.0}) == {
            "type": "set_radiators", "extend": True
        }


class _ScriptedApproachAdmiral:
    def __init__(self, groups_fn, orders_by_turn):
        self._groups_fn = groups_fn
        self._orders = orders_by_turn
        self.briefs = []

    def partition_groups(self, fleet, fleet_data):
        return self._groups_fn(fleet, fleet_data)

    def decide_turn(self, brief):
        self.briefs.append(brief)
        return self._orders[brief["turn"]]


def _make_fleet_def(faction, specs):
    prefix = "TIS" if faction == "alpha" else "OCS"
    draft = FleetDraft(
        faction=faction,
        budget=200,
        ships=[
            DraftedShip(t, f"{faction}_{i+1}", name if " " in name else f"{prefix} {name}", off)
            for i, (t, name, off) in enumerate(specs)
        ],
    )
    return draft_to_fleet_definition(draft, 500.0, captain_model=HEURISTIC_MODEL)


class TestOrbitalApproachPhase:
    def test_scoring_clips_both_edges_of_each_completed_tick(self):
        tracker = ObjectiveTracker(OrbitalObjective(scoring_window_s=2.5), 10.0)
        ships = [SimpleNamespace(faction="alpha", ship_type="cruiser", position=Vector3D(0, 0, 0))]
        for flag in ("is_destroyed", "is_dying", "is_surrendered"):
            ships.append(SimpleNamespace(faction="beta", ship_type="cruiser",
                                         position=Vector3D(0, 0, 0), **{flag: True}))
        tracker.update(7.5, 1, ships)
        assert tracker.scoring_elapsed_s == 0
        tracker.update(8, 0.5, ships)
        tracker.update(11, 3, ships)
        tracker.update(12, 1, ships)
        assert tracker.scoring_elapsed_s == 2.5
        assert tracker.alpha_point_seconds == SHIP_POINT_COSTS["cruiser"] * 2.5
        assert tracker.beta_point_seconds == 0
        assert "SCORING CLOSED" in tracker.format_tactical_status(10, ships)

    def test_speed_scaled_handoff_preserves_decision_cadence(self):
        assert effective_handoff_range_km(4.0) == pytest.approx(550.0)
        assert effective_handoff_range_km(7.0) == pytest.approx(550.0)
        assert effective_handoff_range_km(10.0) == pytest.approx(750.0)
        assert effective_handoff_range_km(12.0) == pytest.approx(900.0)
        assert effective_handoff_range_km(20.0) == pytest.approx(950.0)

    def test_coasting_6850km_at_7kps_hits_majority_contact_at_900s(self, fleet_data):
        af = _make_fleet_def("alpha", [("cruiser", "A1", (0, -5, 0)), ("cruiser", "A2", (0, 5, 0))])
        bf = _make_fleet_def("beta", [("cruiser", "B1", (0, -5, 0)), ("cruiser", "B2", (0, 5, 0))])
        coast_orders = {
            t: ApproachTurnPlan(t, [TaskGroupOrder("main", 0.0, "coast", 0.0, "extended")])
            for t in range(1, 7)
        }
        adm_a = _ScriptedApproachAdmiral(lambda f, d: {"main": [s.ship_id for s in f.ships]}, coast_orders)
        adm_b = _ScriptedApproachAdmiral(lambda f, d: {"main": [s.ship_id for s in f.ships]}, coast_orders)

        res = run_orbital_approach(af, bf, fleet_data, ApproachConfig(seed=1), adm_a, adm_b)
        assert res.handoff_reason == "majority_contact"
        assert res.handoff_time_s == pytest.approx(900.0, abs=2.0)
        assert res.handoff_range_km <= 551.0
        assert res.closing_speed_at_handoff_kps == pytest.approx(7.0, abs=0.05)

    def test_integrated_plume_prevents_299s_burn_1s_coast_spoofing(self, fleet_data):
        """A 299 s burn followed by 1 s coast must still show up clearly on Turn 2's brief."""
        af = _make_fleet_def("alpha", [("cruiser", "A1", (0, 0, 0))])
        bf = _make_fleet_def("beta", [("cruiser", "B1", (0, 0, 0))])
        a_orders = {
            1: ApproachTurnPlan(1, [TaskGroupOrder("main", 1.2, "prograde", 299.0, "partial")]),
            2: ApproachTurnPlan(2, [TaskGroupOrder("main", 0.0, "coast", 0.0, "extended")]),
            **{t: ApproachTurnPlan(t, [TaskGroupOrder("main", 0.0, "coast", 0.0, "extended")]) for t in range(3, 7)},
        }
        b_orders = {
            t: ApproachTurnPlan(t, [TaskGroupOrder("main", 0.0, "coast", 0.0, "extended")])
            for t in range(1, 7)
        }
        adm_a = _ScriptedApproachAdmiral(lambda f, d: {"main": ["alpha_1"]}, a_orders)
        adm_b = _ScriptedApproachAdmiral(lambda f, d: {"main": ["beta_1"]}, b_orders)

        run_orbital_approach(af, bf, fleet_data, ApproachConfig(seed=2), adm_a, adm_b)
        assert len(adm_b.briefs) >= 2
        t2_enemy = adm_b.briefs[1]["enemy_tracks"][0]
        assert t2_enemy["prev_turn_plume"]["burn_s"] >= 298
        assert t2_enemy["prev_turn_plume"]["avg_accel_g"] >= 1.15
        assert t2_enemy["ir_radiators"] == "PARTIAL"

    def test_lone_corvette_triggers_early_while_main_bodies_miss_and_relay_resolves(self, fleet_data):
        """
        Acceptance test: one fast corvette sprints ahead to trigger close_contact,
        both main bodies burn sideways to miss each other, neither side fires,
        the battle has its full length, and the Orbital Relay Objective cleanly
        explains who won the relay and the main-body ETAs.
        """
        af = _make_fleet_def("alpha", [
            ("dreadnought", "TIS Titan", (0, 0, 0)),
            ("corvette", "TIS Scout", (50, 0, 0)),
        ])
        bf = _make_fleet_def("beta", [
            ("dreadnought", "OCS Bastion", (0, 0, 0)),
            ("dreadnought", "OCS Guard", (0, 10, 0)),
        ])

        a_orders = {
            1: ApproachTurnPlan(1, [
                TaskGroupOrder("main", 0.75, "port", 300.0, "extended"),
                TaskGroupOrder("flank", 3.0, "prograde", 300.0, "extended"),
            ]),
            2: ApproachTurnPlan(2, [
                TaskGroupOrder("main", 0.75, "port", 300.0, "extended"),
                TaskGroupOrder("flank", 3.0, "prograde", 300.0, "partial"),
            ]),
            3: ApproachTurnPlan(3, [
                TaskGroupOrder("main", 0.75, "port", 300.0, "extended"),
                TaskGroupOrder("flank", 0.0, "coast", 0.0, "retracted"),
            ]),
        }
        # Beta holds coast on centerline so Alpha's fast scout hits Beta early
        # while Alpha's main dreadnought drifts >1,500 km sideways off-axis.
        b_orders = {
            t: ApproachTurnPlan(t, [TaskGroupOrder("main", 0.0, "coast", 0.0, "extended")])
            for t in range(1, 7)
        }
        adm_a = _ScriptedApproachAdmiral(
            lambda f, d: {"main": ["alpha_1"], "flank": ["alpha_2"]}, a_orders
        )
        adm_b = _ScriptedApproachAdmiral(
            lambda f, d: {"main": ["beta_1", "beta_2"]}, b_orders
        )

        cfg = ApproachConfig(seed=3, tactical_window_s=600.0)
        res = run_orbital_approach(af, bf, fleet_data, cfg, adm_a, adm_b)

        # Lone corvette triggers close_contact early, BEFORE the 900 s turn limit
        assert res.handoff_reason == "close_contact"
        assert res.handoff_time_s < cfg.approach_deadline_s
        assert res.triggering_pair is not None and res.triggering_pair[0] == "alpha_2"
        # The battle is as long as any other, and its clock starts at contact
        assert res.remaining_mission_time_s == cfg.tactical_window_s
        assert res.mission_deadline_s == res.handoff_time_s + 600.0 == res.to_dict()["mission_deadline_s"]
        # Main bodies are still far apart and their ETA is explicitly reported
        a_main = res.ship_states["alpha_1"]
        b_main = res.ship_states["beta_1"]
        assert (a_main.position_m - b_main.position_m).magnitude / 1000.0 > 1500.0

        # Neither side holds the relay while it scores -> defender (beta) retains
        tracker = ObjectiveTracker(objective=cfg.objective, mission_deadline_s=res.mission_deadline_s)
        class _DummyShip:
            def __init__(self, st):
                self.faction = st.faction
                self.ship_type = st.ship_type
                self.position = st.position_m
                self.is_destroyed = False
                self.is_dying = False
                self.is_surrendered = False

        ships = [_DummyShip(st) for st in res.ship_states.values()]
        # Move everyone far off-axis to confirm mutual avoidance tie -> defender wins
        for s in ships:
            s.position = Vector3D(0.0, 2_000_000.0, 0.0)
        tracker.update(res.mission_deadline_s - 60.0, 60.0, ships)
        winner, reason = tracker.winner()
        assert winner == "beta"
        assert "retained" in reason.lower()

        # If attacker holds the relay alone, attacker wins
        ships[0].position = Vector3D(0.0, 0.0, 0.0)
        tracker.update(res.mission_deadline_s - 10.0, 10.0, ships)
        winner2, reason2 = tracker.winner()
        assert winner2 == "alpha"
        assert "secured" in reason2.lower()

        status_line = tracker.format_tactical_status(res.mission_deadline_s - 10.0, ships)
        assert "OBJECTIVE:" in status_line
        assert "SCORING LIVE" in status_line
        assert "Alpha" in status_line

    def test_admiral_picks_the_second_group_and_its_speed_opens_the_battle(self, fleet_data):
        """A torpedo cruiser sent ahead of the slow line: 75 s before its pass the
        battle opens for everybody, the line still far behind."""
        def fly(flank_ships):
            af = _make_fleet_def("alpha", [("dreadnought", "Titan", (0, 0, 0)),
                                           ("cruiser_torpedo", "Lance", (0, 40, 0))])
            bf = _make_fleet_def("beta", [("dreadnought", "Bastion", (0, 0, 0))])
            burn = [TaskGroupOrder("main", 0.0, "coast", 0.0, "extended"),
                    TaskGroupOrder("flank", 3.0, "prograde", 300.0, "extended")]
            a = _ScriptedApproachAdmiral(lambda f, d: {"main": [s.ship_id for s in f.ships]}, {
                t: ApproachTurnPlan(t, burn, notes=f"plan {t}", flank_ships=flank_ships if t == 1 else ["alpha_1"])
                for t in range(1, 7)})
            b = _ScriptedApproachAdmiral(lambda f, d: {"main": ["beta_1"]}, {
                t: ApproachTurnPlan(t, [TaskGroupOrder("main", 0.0, "coast", 0.0, "extended")]) for t in range(1, 7)})
            return a, run_orbital_approach(af, bf, fleet_data, ApproachConfig(seed=1), a, b)

        admiral, res = fly(["alpha_2", "no such ship"])
        assert res.alpha_groups == {"main": ["alpha_1"], "flank": ["alpha_2"]}
        assert {s["ship_id"]: s["max_accel_g"] for s in admiral.briefs[0]["friendly_ships"]} == {
            "alpha_1": 0.75, "alpha_2": 1.5}
        assert {g["group_id"] for g in admiral.briefs[1]["friendly_groups"]} == {"main", "flank"}
        assert set(res.group_tracks) == {"alpha:main", "alpha:flank", "beta:main"}
        lance, titan, enemy = (res.ship_states[i] for i in ("alpha_2", "alpha_1", "beta_1"))
        assert res.handoff_reason == "close_contact" and res.triggering_pair == ("alpha_2", "beta_1")
        gap = (enemy.position_m - lance.position_m).magnitude
        speed = (enemy.velocity_ms - lance.velocity_ms).magnitude
        assert speed > 14_000 and gap / speed == pytest.approx(DEFAULT_HANDOFF_LEAD_S, abs=2.0)
        assert (enemy.position_m - titan.position_m).magnitude > 2 * gap
        plan = res.plan_notes("alpha")
        assert "flank = " in plan and "Lance" in plan and "turn 1: plan 1" in plan
        assert res.plan_notes("beta") is None

        # nobody known, or everybody, is one group flying as one
        for named in (["no such ship"], ["alpha_1", "alpha_2"]):
            assert fly(named)[1].alpha_groups == {"main": ["alpha_1", "alpha_2"]}

    def test_the_turns_go_on_until_the_fleets_meet(self, fleet_data):
        """Fleets that brake on the way used to be put into the battle after 900 s,
        2,000 km apart. Now they fly on; whoever stays away is met after six turns."""
        cruisers = [("cruiser", "A", (0, 0, 0))]

        def fly(burn_s, late=False):
            orders = {t: ApproachTurnPlan(t, [TaskGroupOrder(
                "main", 1.0, "retrograde", burn_s if t == 1 else 300.0 if late else 0.0, "extended")])
                for t in range(1, 7)}
            a, b = (_ScriptedApproachAdmiral(lambda f, d: {"main": [f.ships[0].ship_id]}, orders) for _ in "ab")
            return a, run_orbital_approach(_make_fleet_def("alpha", cruisers), _make_fleet_def("beta", cruisers),
                                           fleet_data, ApproachConfig(seed=1), a, b)
        admiral, res = fly(120.0)
        assert 1200.0 < res.handoff_time_s < 1500.0 and res.handoff_reason == "majority_contact"
        assert len(res.turns_log) == 5 and res.handoff_range_km < 551.0
        # Each brief says when that will be on the present courses. Turn 1 comes
        # before the burn; from then on the forecast is what happens.
        for brief in admiral.briefs[1:]:
            forecast = brief["battle_opens"]
            assert brief["time_s"] + forecast["coasting_in_s"] == pytest.approx(res.handoff_time_s, abs=6.0)
            assert forecast["at_the_latest_in_s"] == 1800 - brief["time_s"]
            there = forecast["groups_then"]["main"]
            assert there["km_from_nearest_enemy"] == pytest.approx(550, abs=20)
            assert there["km_from_relay"] == pytest.approx(275, abs=10)
        assert admiral.briefs[0]["battle_opens"]["coasting_in_s"] == 900

        admiral, res = fly(300.0, late=True)        # both turn round and leave
        assert res.handoff_reason == "turn_limit" and res.handoff_time_s == 1800.0
        assert admiral.briefs[-1]["battle_opens"]["coasting_in_s"] is None

    def test_the_forecast_sees_a_group_that_runs_ahead(self, fleet_data):
        """It opens the battle 75 s before its pass, and the brief says so and where the rest is then."""
        orders = {t: ApproachTurnPlan(t, [TaskGroupOrder("main", 0.0, "coast", 0.0, "extended"),
                                          TaskGroupOrder("flank", 3.0, "prograde", 300.0 if t == 1 else 0.0,
                                                         "extended")]) for t in range(1, 7)}
        a = _ScriptedApproachAdmiral(lambda f, d: {"main": ["alpha_1"], "flank": ["alpha_2"]}, orders)
        b = _ScriptedApproachAdmiral(lambda f, d: {"main": ["beta_1"]}, {
            t: ApproachTurnPlan(t, [TaskGroupOrder("main", 0.0, "coast", 0.0, "extended")]) for t in range(1, 7)})
        res = run_orbital_approach(
            _make_fleet_def("alpha", [("dreadnought", "D", (0, 0, 0)), ("frigate", "F", (0, 30, 0))]),
            _make_fleet_def("beta", [("dreadnought", "D", (0, 0, 0))]), fleet_data, ApproachConfig(seed=1), a, b)
        forecast = a.briefs[1]["battle_opens"]
        assert res.handoff_reason == "close_contact" and "pass" in forecast["by"]
        assert 300 + forecast["coasting_in_s"] == pytest.approx(res.handoff_time_s, abs=3.0)
        assert forecast["groups_then"]["main"]["km_from_nearest_enemy"] > \
            1.5 * forecast["groups_then"]["flank"]["km_from_nearest_enemy"]

    @pytest.mark.parametrize("side,forward", [("alpha", 1.0), ("beta", -1.0)])
    def test_port_is_left_of_the_way_to_the_enemy(self, fleet_data, side, forward):
        """As in the ships' body frame: port = up x forward. It was the other way round."""
        ahead, up = Vector3D(forward, 0, 0), Vector3D(0, 0, 1)
        port = up.cross(ahead)
        want = {"prograde": ahead, "retrograde": ahead * -1.0, "port": port, "starboard": port * -1.0,
                "dorsal": up, "ventral": up * -1.0, "oblique_port": ahead + port, "oblique_starboard": ahead - port,
                "retro_port": port - ahead, "retro_starboard": (port + ahead) * -1.0}
        for name, vector in want.items():
            assert (resolve_direction_vector(name, side) - vector.normalized()).magnitude < 1e-6, name
        coast = {t: ApproachTurnPlan(t, [TaskGroupOrder()]) for t in range(1, 7)}
        admirals = {s: _ScriptedApproachAdmiral(lambda f, d: {"main": [f.ships[0].ship_id]}, coast)
                    for s in ("alpha", "beta")}
        one = [("cruiser", "A", (0, 0, 0))]
        run_orbital_approach(_make_fleet_def("alpha", one), _make_fleet_def("beta", one), fleet_data,
                             ApproachConfig(seed=1), admirals["alpha"], admirals["beta"])
        told = admirals[side].briefs[0]["directions"]
        assert set(told) == set(want)
        assert all((Vector3D(*told[n]) - v.normalized()).magnitude < 0.01 for n, v in want.items())

    def test_the_brief_says_what_stopping_at_the_relay_takes(self, fleet_data):
        coast = {t: ApproachTurnPlan(t, [TaskGroupOrder()]) for t in range(1, 7)}
        a, b = (_ScriptedApproachAdmiral(lambda f, d: {"main": [f.ships[0].ship_id]}, coast) for _ in "ab")
        one = [("dreadnought", "D", (0, 0, 0))]
        run_orbital_approach(_make_fleet_def("alpha", one), _make_fleet_def("beta", one), fleet_data,
                             ApproachConfig(seed=1), a, b)
        group = b.briefs[0]["friendly_groups"][0]
        burn_s = 3500.0 / (9.81 * group["max_accel_g"])
        assert group["stop"]["burn_s"] == pytest.approx(burn_s, abs=1.0)
        assert group["stop"]["ends_km_from_relay"] == pytest.approx(3425 - 1.75 * burn_s, abs=2.0)
        assert group["coast_relay_pass"] == {"in_s": pytest.approx(979, abs=1), "at_km": 0.0}

    def test_the_rules_are_the_engines(self, fleet_data):
        """Every number of the approach briefing."""
        cfg = ApproachConfig()
        text = approach_rules(cfg)
        for fact in ("fly them for 300 s; at most 6 turns", "after turn 6, 1800 s after the start",
                     "lasts 600 s from then on", "last 360 seconds of the battle (scoring opens 240 s after",
                     "slower than 1 km/s relative to it", "a tie goes to BETA", "take 30 s"):
            assert fact in text, fact
        assert "two to four times" in text      # (muzzle speed + 5 km/s)^2, for every gun
        for name, gun in fleet_data["weapon_types"].items():
            if gun.get("muzzle_velocity_kps"):
                gain = (1.0 + 5.0 / gun["muzzle_velocity_kps"]) ** 2
                assert 2.0 <= gain <= 4.5, name
        assert RADIATOR_TRANSITION_TIME_S == 30.0 and RADIATOR_PARTIAL_EXTENSION == 0.5
        assert "a dreadnought turns 90 degrees in 50 s" in text and "a sixth to a quarter of the armour of its nose" in text
        sim = CombatSimulation(seed=1)
        for hull in fleet_data["ships"]:
            ship = create_ship_from_fleet_data(hull, hull, "alpha", fleet_data)
            side, nose = (ship.armor.sections[at].thickness_cm for at in (HitLocation.LATERAL, HitLocation.NOSE))
            assert nose / side == pytest.approx(4.4 if hull.startswith("dreadnought") else 6.0, abs=0.3), hull
            if hull.startswith("dreadnought"):
                assert sim._estimate_turn_time(ship, math.pi / 2, engines_on=True) == pytest.approx(50.0, abs=3.0)
        short = approach_rules(ApproachConfig(tactical_window_s=240.0))
        assert "last 240 seconds" in short and "opens 0 s after" in short

    def test_only_a_ship_that_holds_the_relay_scores(self):
        """A fly-by scores nothing; without a limit (old recordings) any speed does."""
        def ship(kps, km=0.0):
            return SimpleNamespace(faction="alpha", ship_type="cruiser", position=Vector3D(km * 1e3, 0, 0),
                                   velocity=Vector3D(0, kps * 1e3, 0))
        moving, price = OrbitalObjective(velocity_kps=(0.0, 2.0, 0.0)), SHIP_POINT_COSTS["cruiser"]
        for objective, kps, scores in ((OrbitalObjective(), 0.99, price), (OrbitalObjective(), 1.01, 0),
                                       (moving, 2.9, price), (moving, 0.5, 0),
                                       (OrbitalObjective(hold_speed_kps=None), 5.0, price)):
            relay = ObjectiveTracker(objective, 1000.0)
            assert relay.presence(0.0, [ship(kps)]) == (scores, 0)
            assert relay.presence(0.0, [ship(kps, km=251.0)]) == (0, 0)
            there = ship(kps)
            there.position = objective.position_at_m(900.0)
            relay.update(900.0, 1.0, [there])
            assert relay.alpha_point_seconds == scores

    def test_contact_needs_a_coming_pass(self):
        assert pair_makes_contact(349e3, 0.0, 900.0)          # hard contact, whatever the course
        assert pair_makes_contact(1200e3, 75.0, 100.0)
        assert not pair_makes_contact(1200e3, 76.0, 100.0)    # not yet
        assert not pair_makes_contact(1200e3, 60.0, 600.0)    # passes wide
        assert not pair_makes_contact(400e3, 0.0, 400.0)      # moving apart

    def test_llm_admiral_names_its_second_group(self):
        """The choice is in the tool and the rules in the prompt; the answer is parsed."""
        seen = {}

        class Client:
            def decide_with_tools(self, messages, tools, **kw):
                seen["system"], seen["tools"] = messages[0]["content"], tools
                return [SimpleNamespace(name="submit_approach_orders", arguments={
                    "notes": "strike first", "flank_ships": ["a_2"],
                    "group_orders": [{"group_id": "main", "accel_g": 0.0, "direction": "coast", "burn_s": 0,
                                      "radiators": "extended"}]})]
        admiral = LLMApproachAdmiral("alpha", "m", Client(), "A")
        plan = admiral.decide_turn({"turn": 1, "num_turns": 6, "time_s": 0.0})
        assert plan.flank_ships == ["a_2"] and plan.notes == "strike first"
        assert approach_rules(ApproachConfig()) in seen["system"]
        assert "flank_ships" in seen["tools"][0]["function"]["parameters"]["properties"]

    def test_the_approach_is_asked_twice_and_the_autopilot_is_named(self, fleet_data):
        """No orders: once more with room to think. Still none: the autopilot, on record."""
        orders = SimpleNamespace(name="submit_approach_orders", arguments={"group_orders": [
            {"group_id": "main", "accel_g": 0.5, "direction": "port", "burn_s": 60}]})
        broken = SimpleNamespace(name="submit_approach_orders", arguments={"group_orders": [
            {"group_id": "main", "accel_g": "full"}]})

        class Client:
            reasoning_effort, max_tokens = "high", 32768

            def __init__(self, *answers):
                self.answers, self.sent = list(answers), []

            def decide_with_tools(self, messages, tools, model=None, max_tokens=None, reasoning_effort=None):
                self.sent.append((messages[-1]["content"], max_tokens, reasoning_effort))
                calls, self.finish = self.answers.pop(0)
                if isinstance(calls, Exception):
                    raise calls
                return calls

            def last_call_meta(self):
                return {"finish_reason": self.finish, "max_tokens": 32768, "reasoning_tokens": 32000}

        def fly(*answers):
            client = Client(*answers)
            af = _make_fleet_def("alpha", [("cruiser", "A1", (0, 0, 0))])
            bf = _make_fleet_def("beta", [("cruiser", "B1", (0, 0, 0))])
            res = run_orbital_approach(af, bf, fleet_data, ApproachConfig(num_turns=1, seed=1),
                                       LLMApproachAdmiral("alpha", "m", client))
            return client, res.turns_log[0]

        client, turn = fly(([], "length"), ([orders], "tool_calls"))
        assert turn["alpha_orders"]["main"]["direction_label"] == "port" and "alpha_autopilot" not in turn
        assert client.sent[1][1:] == (65536, "medium") and client.sent[1][0].startswith(client.sent[0][0])
        assert "32000 of them reasoning" in client.sent[1][0]

        client, turn = fly(([broken], "tool_calls"), ([orders], "tool_calls"))
        assert "alpha_autopilot" not in turn and client.sent[1][1:] == (None, None)

        client, turn = fly(([], "length"), ([], "length"))
        assert turn["alpha_autopilot"].count("cut off at 32768") == 2 and "beta_autopilot" not in turn
        assert "relay" in turn["alpha_orders"]["main"]["rationale"] or turn["alpha_orders"]["main"]["burn_s"] > 0

        for answer, why in (([], "refusal"), "refused"), ((LLMCallError("down"), None), "down"):
            client, turn = fly(answer)       # asking again cannot help
            assert len(client.sent) == 1 and why in turn["alpha_autopilot"]

    def test_the_autopilot_brings_every_hull_where_it_can_stop_at_the_relay(self, fleet_data):
        heavy = [("dreadnought", "D", (0, 0, 0)), ("destroyer", "E", (0, 20, 0))]
        mixed = [("battleship", "B", (0, 0, 0)), ("cruiser", "C", (0, 20, 0)), ("frigate", "F", (0, 40, 0))]
        cfg = ApproachConfig(seed=1)
        res = run_orbital_approach(_make_fleet_def("alpha", heavy), _make_fleet_def("beta", mixed), fleet_data, cfg)
        assert res.handoff_reason != "turn_limit"
        opens = cfg.scoring_opens_s
        for s in res.ship_states.values():
            accel = 9.81 * fleet_data["ships"][s.ship_type]["performance"]["combat_acceleration_g"]
            distance, speed = s.position_m.magnitude, s.velocity_ms.magnitude
            assert s.velocity_ms.dot(s.position_m) < 0, s                       # still coming
            assert speed ** 2 / (2 * accel) < distance + 250e3, s               # can stop inside
            assert (distance - 250e3) / speed + 0.5 * speed / accel < opens, s  # and is there in time
            assert distance < 400e3, s

        # A fleet that somebody else sent off at speed and to the side in turn 1:
        # the autopilot brings it back.
        fast = ApproachTurnPlan(1, [TaskGroupOrder("main", 0.75, "oblique_port", 200.0, "extended")])

        class TakenOver(HeuristicApproachAdmiral):
            def partition_groups(self, fleet, data):
                return {"main": [s.ship_id for s in fleet.ships]}

            def decide_turn(self, brief):
                return fast if brief["turn"] == 1 else super().decide_turn(brief)
        res = run_orbital_approach(_make_fleet_def("alpha", heavy), _make_fleet_def("beta", mixed), fleet_data,
                                   cfg, TakenOver("alpha"))
        dreadnought = res.ship_states["alpha_1"]
        assert (dreadnought.position_m + dreadnought.velocity_ms * opens * 0.5).magnitude < 400e3

    def test_the_autopilot_does_not_care_which_side_it_flies(self, fleet_data):
        ships = [("dreadnought", "D", (0, 0, 0)), ("corvette", "K", (0, 0, 0)), ("cruiser_torpedo", "T", (0, 0, 0))]
        res = run_orbital_approach(_make_fleet_def("alpha", ships), _make_fleet_def("beta", ships), fleet_data,
                                   ApproachConfig(seed=1))
        for turn in res.turns_log:
            assert turn["alpha_orders"] == turn["beta_orders"]
        assert res.turns_log[-1]["alpha_orders"]["flank"]["rationale"].endswith("torpedo run")
        for i in (1, 2, 3):
            a, b = res.ship_states[f"alpha_{i}"], res.ship_states[f"beta_{i}"]
            assert (a.position_m + b.position_m).magnitude < 1e-3 and (a.velocity_ms + b.velocity_ms).magnitude < 1e-6

    def test_the_fleet_buyer_is_told_of_the_approach_and_the_relay(self, fleet_data):
        """Both prompts say what the battle is; the numbers are the approach's own."""
        cfg = ApproachConfig(initial_separation_km=6000.0, tactical_window_s=600.0)
        seen = []

        class Buyer:
            def decide_with_tools(self, messages, tools, **kw):
                seen.append(messages[0]["content"])
                if tools[0]["function"]["name"] == "select_fleet":
                    return [SimpleNamespace(name="select_fleet", id="1", arguments={
                        "ships": [{"ship_type": "cruiser", "count": 2}]})]
                return []
        run_admiral_draft(Buyer(), "m", "A", "alpha", fleet_data, verbose=False)
        run_admiral_draft(Buyer(), "m", "A", "alpha", fleet_data, verbose=False,
                          initial_distance_km=cfg.initial_separation_km, approach_facts=approach_draft_facts(cfg))
        direct, approach = seen[0], next(p for p in seen if "ORBITAL APPROACH" in p)
        assert "Battle starts at 500 km\nhead-on separation. Your ships" in direct
        assert "head-on separation" not in approach
        for fact in ("6000 km apart", "7 km/s", "turns of 300 s, at most 6", "550 km, up to 950 km",
                     "within 350 km or 75 s", "lasts 600 s", "within 250 km of the relay",
                     "slower than 1 km/s", "last 360 seconds", "opens 240 s after", "a tie goes to BETA"):
            assert fact in approach and fact not in direct, fact
        assert "starts 6000 km down the +x axis" in seen[-1]

    def test_the_battle_admiral_keeps_its_own_approach_plan(self, fleet_data):
        """What an admiral wrote during the approach is its first standing battle plan."""
        from src.llm.fleet_config import AdmiralConfig

        class Client:
            def decide_with_tools(self, messages, tools, **kw):
                return [SimpleNamespace(name="submit_approach_orders", arguments={
                    "notes": "Lance strikes, line holds", "flank_ships": ["alpha_2"],
                    "group_orders": [{"group_id": "flank", "accel_g": 1.5, "direction": "prograde", "burn_s": 300},
                                     {"group_id": "main", "accel_g": 0.0, "direction": "coast", "burn_s": 0}]})]
        af = _make_fleet_def("alpha", [("dreadnought", "Titan", (0, 0, 0)), ("cruiser_torpedo", "Lance", (0, 40, 0))])
        bf = _make_fleet_def("beta", [("dreadnought", "Bastion", (0, 0, 0))])
        af.admiral = AdmiralConfig(model="mock/admiral")
        fc = BattleFleetConfig(battle_name="plan", alpha_fleet=af, beta_fleet=bf, time_limit_s=180.0,
                               initial_distance_km=500.0, record_battle=False, personality_selection=False)
        dummy = LLMCaptainConfig(name="-", ship_name="-", model=HEURISTIC_MODEL, personality=CaptainPersonality.BALANCED)
        runner = LLMBattleRunner(
            config=BattleConfig(time_limit_s=180.0, verbose=False, personality_selection=False, record_battle=False,
                                seed=1, enable_approach=True),
            alpha_config=dummy, beta_config=dummy, client=Client(), fleet_config=fc)
        runner.setup_fleet_battle(fleet_data)
        assert runner.approach_result.alpha_groups["flank"] == ["alpha_2"]
        plan = runner.alpha_admiral.standing_plan
        assert "turn 1: Lance strikes, line holds" in plan and "Titan" in plan
        assert runner.beta_admiral is None

    def test_end_to_end_runner_with_approach_phase_and_handoff(self, fleet_data, tmp_path):
        af = _make_fleet_def("alpha", [
            ("cruiser", "TIS Bastion", (0, -6, 0)),
            ("destroyer", "TIS Lancer", (5, 8, 0)),
        ])
        bf = _make_fleet_def("beta", [
            ("cruiser", "OCS Bastion", (0, 6, 0)),
            ("destroyer", "OCS Falchion", (-5, -8, 0)),
        ])
        fc = BattleFleetConfig(
            battle_name="Approach E2E Test",
            alpha_fleet=af,
            beta_fleet=bf,
            time_limit_s=180.0,
            initial_distance_km=500.0,
            record_battle=True,
            record_sim_trace=True,
            personality_selection=False,
        )
        bc = BattleConfig(
            initial_distance_km=500.0,
            time_limit_s=180.0,
            max_checkpoints=6,
            verbose=False,
            personality_selection=False,
            record_battle=True,
            record_sim_trace=True,
            record_predictions=False,
            recording_dir=str(tmp_path),
            seed=19,
            enable_approach=True,
            approach_config=ApproachConfig(seed=19, tactical_window_s=180.0),
        )
        dummy = LLMCaptainConfig(name="-", ship_name="-", model=HEURISTIC_MODEL, personality=CaptainPersonality.BALANCED)
        runner = LLMBattleRunner(config=bc, alpha_config=dummy, beta_config=dummy, client=None, fleet_config=fc)
        result = runner.run_battle(fleet_data)

        assert result.approach_result is not None
        assert result.objective_result is not None
        assert len(result.approach_result["turns"]) >= 1
        # Ships inherited real non-zero orbital approach velocities, Δv spent & thermal/radiator staging at T+0
        handoff_ships = result.approach_result["handoff_ships"]
        handoff_a1 = handoff_ships["alpha_1"]
        assert abs(handoff_a1["velocity_kps"][0]) > 1.0
        assert handoff_a1["delta_v_used_kps"] > 0.0
        assert any(
            st["heat_pct"] > 0.0 or st["radiator_extension"] < 0.99
            for st in handoff_ships.values()
        )
        # Recording provenance persisted both approach_phase and objective_result
        assert result.recording_file is not None
        from src.recording_io import load_recording
        rec = load_recording(result.recording_file)
        assert "approach_phase" in rec["provenance"]
        assert "objective_result" in rec["provenance"]
        score = rec["provenance"]["objective_result"]
        assert score["scoring_elapsed_s"] <= 180
        assert rec["sim_trace"][0]["relay_pt_s"] == [0, 0]
        assert rec["sim_trace"][-1]["relay_pt_s"] == pytest.approx(
            [score["alpha_point_seconds"], score["beta_point_seconds"]], abs=0.05)
        assert rec["provenance"]["approach_phase"]["ship_point_costs"]["cruiser"] == SHIP_POINT_COSTS["cruiser"]
        tracks = rec["provenance"]["approach_phase"].get("group_tracks", {})
        assert "alpha:main" in tracks and len(tracks["alpha:main"]) >= 3
        assert tracks["alpha:main"][0]["t"] == 0.0
        assert tracks["alpha:main"][-1]["t"] == pytest.approx(result.approach_result["handoff_time_s"], abs=0.5)

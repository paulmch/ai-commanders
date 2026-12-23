"""
The torpedo as a physical object (src/torpedo_body.py) and which ship's lasers
work on what (src/sim_pointdefense.py).

Physics and rules, not tuned numbers: the constants marked (balance) may move.
"""

import json
import math
import random
from pathlib import Path

import pytest

from src import torpedo_body as tb
from src.physics import Vector3D
from src.pointdefense import PDLaser
from src.simulation import (
    CombatSimulation, SimulationEventType, TorpedoInFlight, create_ship_from_fleet_data,
)
from src.torpedo import GuidanceMode, Torpedo, TorpedoSpecs
from src.torpedo_body import AFT_TANK, ENGINE, FRONT, FWD_TANK, GUIDANCE, Aim, Leak, TorpedoBody

FLEET = json.loads((Path(__file__).parent.parent / "data" / "fleet_ships.json").read_text())
LASER = PDLaser(power_mw=5.0, aperture_m=0.5, wavelength_nm=1000.0, range_km=250.0, cooldown_s=5.0)

# The round flies along +x, its back (side 0) to +z.
AHEAD, UP = Vector3D(1, 0, 0), Vector3D(0, 0, 1)
SPEED = 10_000.0
SPEC = TorpedoSpecs.trident()


def _round(fuel_kg=None, weld=1.0):
    torp = Torpedo(specs=SPEC, position=Vector3D(0, 0, 0), velocity=AHEAD * SPEED, target_id="tg")
    if fuel_kg is not None:
        torp.lose_propellant(torp.propellant_kg - fuel_kg)
    body = TorpedoBody(weld)
    body.point(AHEAD)
    return torp, body


def _shine(torp, body, to_turret, turrets=1, km=100.0, laser=LASER, seconds=300.0, dt=0.5,
           aim=None, until=None, rng=None):
    """Hold `turrets` beams on the round, aimed as fire control would. Returns
    [(time, fault)], up to the first fault named in `until`."""
    rng, out, t = rng or random.Random(1), [], 0.0
    light = laser.irradiance(km)
    while t < seconds:
        spot = aim or body.aims([("s", to_turret, light * turrets)], torp.propellant_kg)["s"]
        for _ in range(turrets):
            body.light(to_turret, spot, light, laser.spot_radius_m(km))
        t += dt
        out += [(t, fault) for fault in body.heat(dt, torp, rng)]
        if any(fault["what"] in (until, "explosion") for _, fault in out):
            break
    return out


def _blind_after(to_turret, **kwargs):
    torp, body = _round()
    faults = _shine(torp, body, to_turret, dt=0.1, until="guidance", **kwargs)
    return faults[-1][0] if faults and body.guidance_dead else math.inf


def _what(faults):
    return [fault["what"] for _, fault in faults]


class _CountingRandom(random.Random):
    """Counts how often it is asked."""
    drawn = 0

    def random(self):
        self.drawn += 1
        return super().random()


# =============================================================================
# Heat
# =============================================================================

class TestHeat:
    @pytest.mark.parametrize("turrets", [2, 4])
    @pytest.mark.parametrize("km", [60.0, 120.0])
    def test_the_nose_takes_more_light_than_the_side(self, km, turrets):
        assert tb.guidance_fluence(from_ahead=True) > tb.guidance_fluence(from_ahead=False)
        ahead = _blind_after(AHEAD, km=km, turrets=turrets)
        side = _blind_after(UP, km=km, turrets=turrets)
        assert side < ahead < math.inf

    @pytest.mark.parametrize("to_turret", [AHEAD, UP])
    def test_four_beams_on_one_patch_do_more_than_four_times_one(self, to_turret):
        """What the patch loses meanwhile does not grow with the light."""
        one = _blind_after(to_turret, km=200.0)
        four = _blind_after(to_turret, km=200.0, turrets=4)
        assert four < math.inf and one > 4.0 * four

    def test_a_weak_beam_far_away_never_burns_through(self):
        weak = PDLaser(power_mw=1.0, range_km=250.0, cooldown_s=5.0)
        torp, body = _round()
        aim = body.aims([("s", AHEAD, weak.irradiance(250.0))], torp.propellant_kg)["s"]
        assert _what(_shine(torp, body, AHEAD, km=250.0, laser=weak, seconds=120.0)) == []
        patch = body.patches[aim.patch]
        assert patch.mirror and not patch.holed and not body.guidance_dead
        assert patch.skin_kg == pytest.approx(GUIDANCE.skin.density * GUIDANCE.skin_m)
        # It has settled: as much goes in as comes out.
        before = patch.skin_k
        _shine(torp, body, AHEAD, km=250.0, laser=weak, seconds=20.0)
        assert 0.0 <= patch.skin_k - before < 20.0
        assert body._seconds_left(*aim.patch, weak.irradiance(250.0) * aim.incidence,
                                  torp.propellant_kg) == math.inf

    def test_the_mirror_fails_before_the_metal_melts(self):
        torp, body = _round()
        light, whole = LASER.irradiance(120.0), GUIDANCE.skin.density * GUIDANCE.skin_m
        aim = Aim((GUIDANCE.name, 0), 1.0, math.inf)
        rates, at_failure = {True: [], False: []}, None
        for _ in range(2000):
            patch = body._patch(*aim.patch)
            had_mirror, before = patch.mirror, patch.skin_k
            taken = body.light(UP, aim, light, 0.3)
            assert taken == pytest.approx(
                light * math.pi * 0.09 * (tb.MIRROR_ABSORB if had_mirror else GUIDANCE.skin.absorb))
            body.heat(0.01, torp, random.Random(1))
            if patch.holed or patch.skin_kg < whole:
                break
            rates[had_mirror].append(patch.skin_k - before)
            if had_mirror and not patch.mirror:
                at_failure = patch.skin_k
        assert tb.MIRROR_FAIL_K <= at_failure < GUIDANCE.skin.melt_k
        assert not patch.mirror and patch.skin_kg < whole
        # Bare metal heats up much faster than the mirror did.
        assert rates[False][2] > 2.0 * rates[True][-2]

    @pytest.mark.parametrize("section,face", [
        (GUIDANCE.name, FRONT), (GUIDANCE.name, 1), (ENGINE.name, 2),
        (FWD_TANK.name, 0), (AFT_TANK.name, 3)])
    @pytest.mark.parametrize("skin_kg", [tb.FILM_KG_M2 * 1.001, 0.2, 4.0])
    @pytest.mark.parametrize("light", [0.0, 1e4, 1e6, 3e8])
    def test_temperatures_stay_sane_however_thin_the_skin(self, section, face, skin_kg, light):
        """A film of metal at melting heat used to swing below absolute zero."""
        torp, body = _round()
        patch = body._patch(section, face)
        melt_k = tb.SECTIONS[section].skin.melt_k
        patch.skin_kg, patch.skin_k, patch.mirror, patch.radius_m = skin_kg, melt_k, False, 0.5
        for _ in range(40):
            patch.flux, patch._flux_r = light, 0.5 * light
            body.heat(1.0, torp, random.Random(1))
            for p in body.patches.values():
                assert math.isfinite(p.skin_k) and math.isfinite(p.wall_k)
                assert tb.START_K - 30.0 < p.skin_k <= melt_k + 1.0
                assert tb.START_K - 30.0 < p.wall_k < 3000.0
                assert p.skin_kg >= 0.0
            assert math.isfinite(body.guidance_k) and math.isfinite(body.pressure)
            assert body.pressure >= 0.0

    @pytest.mark.parametrize("to_turret,km,turrets", [
        (AHEAD, 60.0, 1), (AHEAD, 150.0, 2), (UP, 100.0, 1), (UP, 200.0, 1)])
    def test_half_the_heat_substep_barely_changes_anything(self, monkeypatch, to_turret, km, turrets):
        def run():
            torp, body = _round()
            faults = _shine(torp, body, to_turret, km=km, turrets=turrets, dt=0.2, until="guidance")
            return faults[-1][0], body.cause

        coarse, cause = run()
        monkeypatch.setattr(tb, "HEAT_SUBSTEP_S", 0.5 * tb.HEAT_SUBSTEP_S)
        fine, fine_cause = run()
        assert fine_cause == cause
        assert fine == pytest.approx(coarse, rel=0.03, abs=0.21)

    def test_the_tick_length_barely_matters(self):
        torp, body = _round()
        slow = _shine(torp, body, AHEAD, km=150.0, dt=1.0, until="guidance")[-1][0]
        torp, body = _round()
        fast = _shine(torp, body, AHEAD, km=150.0, dt=0.25, until="guidance")[-1][0]
        assert slow == pytest.approx(fast, abs=1.01)

    def test_a_round_left_alone_cools_down(self):
        torp, body = _round()
        _shine(torp, body, UP, km=150.0, seconds=4.0)
        hot = max(p.skin_k for p in body.patches.values())
        for _ in range(300):
            assert body.heat(1.0, torp, random.Random(1)) == []
        assert max(p.skin_k for p in body.patches.values()) < hot - 100.0

    def test_fire_controls_estimate_agrees_with_the_heat_model(self):
        """The time it plans with is about the time it takes."""
        for to_turret in (AHEAD, UP):
            for km, turrets in ((60.0, 1), (150.0, 2), (200.0, 4)):
                torp, body = _round()
                light = turrets * LASER.irradiance(km)
                aim = body.aims([("s", to_turret, light)], torp.propellant_kg)["s"]
                took = _blind_after(to_turret, km=km, turrets=turrets)
                assert aim.fluence / light == pytest.approx(took, rel=0.35, abs=0.5)

    def test_damage_fraction_runs_from_untouched_to_blind(self):
        torp, body = _round()
        assert body.damage_fraction() == 0.0
        seen = [0.0]
        while not body.guidance_dead:
            _shine(torp, body, AHEAD, km=120.0, seconds=0.5)
            seen.append(body.damage_fraction())
        assert seen == sorted(seen) and 0.0 < seen[1] < 1.0 and seen[-1] == 1.0

    def test_blown_off_skin_pushes_the_round_away_from_the_turret(self):
        torp, body = _round()
        before = torp.velocity
        _shine(torp, body, UP, km=60.0, turrets=2, until="hole")
        push = torp.velocity - before
        assert push.z < 0.0
        assert abs(push.x) < 1e-6 and abs(push.y) < 1e-6
        blown = GUIDANCE.skin.density * GUIDANCE.skin_m * math.pi * tb.RADIUS_M ** 2
        assert push.magnitude < 1.5 * blown * tb.ABLATION_SPEED_M_S / torp.current_mass_kg


# =============================================================================
# Guidance loss
# =============================================================================

class TestGuidanceLoss:
    def test_a_strong_beam_burns_through(self):
        torp, body = _round()
        faults = _shine(torp, body, AHEAD, km=60.0, turrets=4, until="guidance")
        assert _what(faults)[:2] == ["hole", "guidance"]
        assert body.guidance_dead and body.cause == "burn_through"
        assert faults[1][1]["cause"] == "burn_through"

    def test_a_beam_too_weak_for_the_armour_still_cooks_the_bay(self):
        torp, body = _round()
        faults = _shine(torp, body, AHEAD, km=220.0, turrets=1, until="guidance")
        assert _what(faults) == ["guidance"] and faults[0][1]["cause"] == "overheat"
        assert not any(p.holed for p in body.patches.values())
        assert body.guidance_k >= tb.GUIDANCE_LIMIT_K

    def test_a_burning_motor_stays_at_its_last_setting_or_shuts(self):
        settings = []
        for seed in range(400):
            torp, body = _round()
            torp.last_main_throttle = 0.6
            body.lose_guidance(torp, random.Random(seed), "burn_through")
            settings.append(body.stuck.throttle)
            if body.stuck.throttle:
                assert body.stuck.main_s == math.inf
                assert math.hypot(*body.stuck.gimbal) <= tb.GIMBAL_FREEZE_RAD
        assert set(settings) == {0.0, 0.6}
        assert settings.count(0.6) / 400 == pytest.approx(tb.STUCK_MAIN_CHANCE, abs=0.08)

    def test_firing_thrusters_stay_open_the_way_they_pointed(self):
        kept = 0
        for seed in range(400):
            torp, body = _round()
            torp.last_rcs_thrust = UP * 0.4
            body.lose_guidance(torp, random.Random(seed), "burn_through")
            kept += len(body.stuck.rcs)
            assert body.stuck.rcs_s == math.inf
            for station, (bx, by), level in body.stuck.rcs:
                assert station in tb.RCS_RINGS_M
                assert (bx, by) == pytest.approx((1.0, 0.0)) and level == pytest.approx(0.2)
        assert kept / 800 == pytest.approx(tb.STUCK_RCS_CHANCE, abs=0.06)

    def test_a_cold_motor_only_coughs(self):
        opened = 0
        for seed in range(200):
            torp, body = _round()
            body.lose_guidance(torp, random.Random(seed), "overheat")
            if body.stuck.throttle:
                opened += 1
                assert 0.0 < body.stuck.throttle <= 1.0
                assert tb.STRAY_MAIN_S[0] <= body.stuck.main_s <= tb.STRAY_MAIN_S[1]
            assert len(body.stuck.rcs) <= 1 and body.stuck.rcs_s <= tb.STRAY_RCS_S[1]
        assert opened / 200 == pytest.approx(tb.STRAY_MAIN_CHANCE, abs=0.12)

    @pytest.mark.parametrize("why", ["dry", "no pressure", "dead motor"])
    def test_nothing_sticks_open_without_fuel_pressure_or_motor(self, why):
        for seed in range(50):
            torp, body = _round(fuel_kg=0.0 if why == "dry" else None)
            torp.last_main_throttle, torp.last_rcs_thrust = 1.0, UP
            if why == "no pressure":
                body.pressure = 0.5 * tb.FEED_STOP
            body.motor_dead = why == "dead motor"
            body.lose_guidance(torp, random.Random(seed), "overheat")
            assert body.stuck.throttle == 0.0
            assert body.loose == (why == "dead motor" and bool(body.stuck.rcs))

    def test_the_same_number_of_draws_whatever_happens(self):
        """Or one round's fate would shift the dice of all the later ones."""
        counts = set()
        for throttle in (0.0, 1.0):
            for rcs in (0.0, 1.0):
                for fuel in (None, 0.0):
                    for motor_dead in (False, True):
                        for pressure in (0.0, 1.0):
                            for seed in range(4):
                                torp, body = _round(fuel_kg=fuel)
                                torp.last_main_throttle, torp.last_rcs_thrust = throttle, UP * rcs
                                body.motor_dead, body.pressure = motor_dead, pressure
                                rng = _CountingRandom(seed)
                                body.lose_guidance(torp, rng, "overheat")
                                counts.add(rng.drawn)
        assert len(counts) == 1

    def test_heat_draws_nothing_until_the_guidance_dies(self):
        torp, body = _round()
        rng = _CountingRandom(1)
        while not body.guidance_dead:
            assert rng.drawn == 0
            _shine(torp, body, AHEAD, km=150.0, turrets=2, seconds=0.5, rng=rng)
        drawn = rng.drawn
        _shine(torp, body, UP, km=150.0, turrets=2, seconds=5.0, rng=rng)
        assert rng.drawn == drawn > 0


# =============================================================================
# Tanks
# =============================================================================

def _burn_tank(section=AFT_TANK.name, pressure=1.0, radius_m=0.6, fuel_kg=None, light=3e7,
               seconds=60.0, leaking=False):
    """One beam square on a tank until it gives way."""
    torp, body = _round(fuel_kg=fuel_kg)
    body.pressure = pressure
    if leaking:
        body.leaks.append(Leak(FWD_TANK.name, 2, 1e-4))
    rng, out, t = random.Random(1), [], 0.0
    while t < seconds and not out:
        body.light(UP, Aim((section, 0), 1.0, math.inf), light, radius_m)
        t += 0.1
        out += [(t, f) for f in body.heat(0.1, torp, rng)]
    return torp, body, out, t


class TestTanks:
    def test_a_wide_soft_patch_on_a_full_tank_tears_open(self):
        _, body, faults, _ = _burn_tank()
        assert _what(faults) == ["explosion"]
        assert faults[0][1]["section"] == AFT_TANK.name and faults[0][1]["side"] == 0
        assert faults[0][1]["fuel_kg"] == pytest.approx(SPEC.propellant_mass_kg)

    @pytest.mark.parametrize("kwargs", [
        {"radius_m": 0.1},          # a small hole does not run on
        {"pressure": 0.4, "leaking": True},     # nothing left to tear it
        {"fuel_kg": 0.5 * tb.MIN_BLAST_FUEL_KG},
    ])
    def test_a_small_hole_or_a_slack_tank_only_leaks(self, kwargs):
        _, body, faults, _ = _burn_tank(**kwargs)
        assert _what(faults) == ["leak"]
        assert 0.0 < body.leaks[-1].area_m2 < math.pi * kwargs.get("radius_m", 0.6) ** 2

    def test_an_empty_tank_does_neither(self):
        torp, body, faults, _ = _burn_tank(fuel_kg=0.0, seconds=20.0)
        assert faults == [] and body.leaks == [] and not body.loose

    def test_the_wall_gives_way_sooner_under_pressure(self):
        slack, nominal = _burn_tank(pressure=0.3)[3], _burn_tank(pressure=1.0)[3]
        assert nominal < slack

    def test_fuel_behind_the_wall_cools_it(self):
        """The forward tank runs dry first."""
        light = 3e6
        dry = _burn_tank(FWD_TANK.name, fuel_kg=tb.TANK_CAPACITY_KG, light=light)[3]
        full = _burn_tank(FWD_TANK.name, light=light)[3]
        aft = _burn_tank(AFT_TANK.name, fuel_kg=tb.TANK_CAPACITY_KG, light=light)[3]
        assert dry < full and dry < aft

    def test_the_relief_valve_brings_the_pressure_back_down(self):
        """Also once the skin is cold again."""
        torp, body = _round()
        while body.pressure < 1.1:
            body.light(UP, Aim((AFT_TANK.name, 0), 1.0, math.inf), 3e6, 0.6)
            assert body.heat(0.5, torp, random.Random(1)) == []
        for _ in range(240):
            body.heat(0.5, torp, random.Random(1))
        assert body.pressure == pytest.approx(1.0, abs=0.01)
        assert body.glow() == []

    def test_a_beam_into_the_open_tank_sets_the_fuel_off(self):
        torp, body, faults, _ = _burn_tank(radius_m=0.1)
        assert _what(faults) == ["leak"]
        for _ in range(300):
            body.light(UP, Aim((AFT_TANK.name, 0), 1.0, math.inf), 3e7, 0.1)
            faults = body.heat(0.1, torp, random.Random(1))
            if faults:
                break
        assert [f["what"] for f in faults] == ["explosion"]

    @pytest.mark.parametrize("radius_m", [0.1, 0.25])
    @pytest.mark.parametrize("guided", [True, False])
    def test_a_leak_starves_motor_and_thrusters_and_loses_no_more_than_there_is(self, guided, radius_m):
        torp, body = _round()
        body.guidance_dead = not guided
        # (on the axis: it pushes and does not spin)
        body.leaks.append(Leak(FWD_TANK.name, FRONT, math.pi * radius_m ** 2))
        fuel = pressure = math.inf
        feeds = [1.0]
        for _ in range(150):
            if body.guidance_dead:
                body.fly(1.0, torp)
            else:
                body.leak_under_guidance(1.0, torp, random.Random(1))
                body.stuck = tb.Stuck()                 # the leak alone, please
            assert 0.0 <= torp.propellant_kg < fuel
            assert 0.0 <= body.pressure <= pressure
            assert torp.current_mass_kg == pytest.approx(SPEC.dry_mass_kg + torp.propellant_kg)
            assert torp.remaining_delta_v_kps >= 0.0
            fuel, pressure = torp.propellant_kg, body.pressure
            feeds.append(torp.main_feed)
            assert torp.rcs_feed == torp.main_feed
        assert feeds == sorted(feeds, reverse=True) and feeds[1] < 1.0 and feeds[-1] == 0.0
        assert body.pressure <= tb.FEED_STOP and fuel > 0.0
        # Without pressure neither motor nor thrusters do anything.
        before = torp.velocity
        torp.apply_thrust(AHEAD, 1.0, 1.0)
        torp.apply_lateral_thrust(UP, 1.0, 1.0)
        assert torp.velocity == before and torp.propellant_kg == fuel

    def test_a_dry_round_stops_leaking(self):
        torp, body = _round(fuel_kg=20.0)
        body.leaks.append(Leak(AFT_TANK.name, 0, 1.0))
        body.guidance_dead = True
        for _ in range(20):
            body.fly(1.0, torp)
            assert torp.propellant_kg >= 0.0
        assert body.leaks == [] and body.pressure == 0.0

    @pytest.mark.parametrize("side", [0, 1, 2, 3, FRONT])
    def test_the_push_is_the_fuel_lost_times_its_speed(self, side):
        torp, body = _round()
        before, fuel = torp.velocity, torp.propellant_kg
        body.leaks.append(Leak(AFT_TANK.name, side, math.pi * 0.02 ** 2))
        impulse = Vector3D(0, 0, 0)
        for _ in range(100):
            velocity = torp.velocity
            assert body.leak_under_guidance(0.5, torp, random.Random(1)) == []
            impulse = impulse + (torp.velocity - velocity) * torp.current_mass_kg
        lost = fuel - torp.propellant_kg
        assert lost > 1.0
        assert impulse.magnitude == pytest.approx(lost * tb.VENT_SPEED_M_S, rel=0.02)
        # The fuel leaves through the hole, the round goes the other way.
        away = -AHEAD if side == FRONT else -body.side_normal(side)
        assert (torp.velocity - before).normalized().dot(away) == pytest.approx(1.0, abs=1e-6)

    def test_an_off_centre_leak_spins_the_round(self):
        """Ahead of and behind the centre of mass it turns opposite ways."""
        spins = {}
        for section in (AFT_TANK, FWD_TANK):
            torp, body = _round()
            body.guidance_dead = True
            body.leaks.append(Leak(section.name, 0, math.pi * 0.05 ** 2))
            body.fly(2.0, torp)
            spins[section.name] = body.omega
            com, _ = body.balance(torp.propellant_kg)
            assert (section.mid_m - com) * (1 if section is FWD_TANK else -1) > 0.0
        assert spins[AFT_TANK.name].magnitude > 0.01 and spins[FWD_TANK.name].magnitude > 0.01
        assert spins[AFT_TANK.name].normalized().dot(spins[FWD_TANK.name].normalized()) < -0.99

    def test_a_leak_through_the_nose_brakes_without_turning(self):
        torp, body = _round()
        body.guidance_dead = True
        body.leaks.append(Leak(FWD_TANK.name, FRONT, math.pi * 0.05 ** 2))
        for _ in range(30):
            body.fly(1.0, torp)
        assert body.omega.magnitude < 1e-9
        assert torp.velocity.x < SPEED and abs(torp.velocity.y) + abs(torp.velocity.z) < 1e-6

    def test_a_leak_the_thrusters_cannot_hold_costs_control(self):
        def held_for(radius_m, seconds=20):
            torp, body = _round()
            body.leaks.append(Leak(AFT_TANK.name, 1, math.pi * radius_m ** 2))
            for s in range(seconds):
                faults = body.leak_under_guidance(1.0, torp, random.Random(1))
                if faults:
                    assert [f["cause"] for f in faults] == ["tumbling"]
                    assert body.guidance_dead and body.cause == "tumbling"
                    return s
            assert not body.guidance_dead
            return seconds

        assert held_for(0.01) == 20
        assert held_for(0.3) < 3


# =============================================================================
# Free flight
# =============================================================================

def _blind(throttle=0.0, gimbal=(0.0, 0.0), rcs=(), seconds=math.inf, fuel_kg=None):
    torp, body = _round(fuel_kg=fuel_kg)
    body.guidance_dead = True
    body.stuck = tb.Stuck(throttle=throttle, gimbal=gimbal, main_s=seconds,
                          rcs=list(rcs), rcs_s=seconds)
    return torp, body


def _assert_square(body):
    assert body.nose.magnitude == pytest.approx(1.0, abs=1e-9)
    assert body.up.magnitude == pytest.approx(1.0, abs=1e-9)
    assert body.nose.dot(body.up) == pytest.approx(0.0, abs=1e-9)


class TestFreeFlight:
    def test_a_round_with_nothing_running_coasts_and_keeps_its_spin(self):
        torp, body = _blind()
        spin = body.omega = Vector3D(0.3, -0.5, 1.1)
        for _ in range(100):
            body.fly(1.0, torp)
            _assert_square(body)
        assert torp.velocity == AHEAD * SPEED
        assert torp.position.x == pytest.approx(100 * SPEED)
        assert body.omega == spin
        # Half a turn turns the nose round.
        torp, body = _blind()
        body.omega = UP * (math.pi / 4.0)
        for _ in range(4):
            body.fly(1.0, torp)
        assert body.nose.dot(AHEAD) == pytest.approx(-1.0, abs=1e-9)

    def test_a_straight_stuck_motor_follows_the_rocket_equation(self):
        torp, body = _blind(throttle=0.5)
        mass = torp.current_mass_kg
        for _ in range(30):
            body.fly(1.0, torp)
        ve = SPEC.exhaust_velocity_kps * 1000.0
        gained = torp.velocity.x - SPEED
        assert gained == pytest.approx(ve * math.log(mass / torp.current_mass_kg), rel=0.01)
        assert mass - torp.current_mass_kg == pytest.approx(0.5 * SPEC.thrust_n * 30.0 / ve, rel=0.01)
        assert body.omega.magnitude < 1e-9
        assert torp.last_main_throttle == pytest.approx(0.5)

    def test_a_canted_motor_drives_it_in_circles(self):
        straight, body = _blind(throttle=1.0)
        canted, tumbling = _blind(throttle=1.0, gimbal=(0.05, 0.02))
        for _ in range(60):
            body.fly(1.0, straight)
            tumbling.fly(1.0, canted)
            _assert_square(tumbling)
        assert tumbling.omega.magnitude > 1.0
        assert ((canted.velocity - AHEAD * SPEED).magnitude
                < 0.2 * (straight.velocity - AHEAD * SPEED).magnitude)

    def test_spin_is_torque_times_time_over_inertia(self):
        """One thruster ring for one second."""
        station, level = tb.RCS_RINGS_M[0], 0.5
        torp, body = _blind(rcs=[(station, (1.0, 0.0), level)])
        com, inertia = body.balance(torp.propellant_kg)
        body.fly(0.1, torp)
        thrust = SPEC.rcs_thrust_n * level
        assert body.omega.magnitude == pytest.approx(
            thrust * abs(station - com) * 0.1 / inertia, rel=0.01)
        assert torp.velocity.z == pytest.approx(thrust * 0.1 / torp.current_mass_kg, rel=0.01)
        assert abs(body.omega.dot(body.nose)) < 1e-12       # a push never rolls it

    def test_two_rings_pushing_against_each_other_only_turn_it(self):
        aft, fore = tb.RCS_RINGS_M
        torp, body = _blind(rcs=[(aft, (1.0, 0.0), 0.5), (fore, (-1.0, 0.0), 0.5)])
        body.fly(1.0, torp)
        assert body.omega.magnitude > 0.05
        assert (torp.velocity - AHEAD * SPEED).magnitude < 1e-6

    def test_everything_stops_when_the_tank_is_dry(self):
        torp, body = _blind(throttle=1.0, rcs=[(1.9, (0.0, 1.0), 0.5)], fuel_kg=100.0)
        for _ in range(60):
            body.fly(1.0, torp)
            assert torp.propellant_kg >= 0.0
        assert torp.propellant_kg == 0.0 and torp.fuel_exhausted and not body.loose
        velocity, spin = torp.velocity, body.omega
        body.fly(5.0, torp)
        assert torp.velocity == velocity and body.omega == spin

    def test_a_stray_burst_ends_after_its_time(self):
        torp, body = _blind(throttle=1.0, seconds=2.0)
        body.fly(5.0, torp)
        assert not body.loose
        assert torp.velocity.x - SPEED == pytest.approx(
            2.0 * SPEC.thrust_n / SPEC.mass_kg, rel=0.08)

    def test_it_flies_apart_when_it_spins_too_fast(self):
        """Fuel and leaks are gone; the front half with the rod leaves with
        the speed it was whirling at."""
        torp, body = _blind(throttle=1.0, gimbal=(tb.GIMBAL_FREEZE_RAD, 0.0))
        body.leaks.append(Leak(AFT_TANK.name, 1, 1e-4))
        faults = []
        for _ in range(100):
            before = torp.velocity
            faults += body.fly(0.1, torp)
            _assert_square(body)
            if faults:
                break
            assert body.omega.magnitude <= tb.BREAK_SPIN_RAD_S
        (fault,) = faults
        assert fault["what"] == "breakup" and fault["spin"] > tb.BREAK_SPIN_RAD_S
        assert body.broken and not body.loose and body.leaks == [] and body.pressure == 0.0
        assert torp.propellant_kg == 0.0 and torp.fuel_exhausted
        com, _ = body.balance(SPEC.mass_kg - SPEC.dry_mass_kg)
        whirl = fault["spin"] * (tb.LENGTH_M - com)
        assert 0.2 * whirl < (torp.velocity - before).magnitude < whirl
        # It is one piece of metal now: nothing more happens to it.
        velocity, spin = torp.velocity, body.omega
        assert body.fly(20.0, torp) == []
        assert torp.velocity == velocity and body.omega == spin

    @pytest.mark.parametrize("dt", [0.1, 1.0, 10.0])
    def test_it_breaks_up_once_however_long_the_tick(self, dt):
        """The motor that spun it up is gone with the first break."""
        torp, body = _blind(throttle=1.0, gimbal=(tb.GIMBAL_FREEZE_RAD, 0.0))
        body.leaks.append(Leak(AFT_TANK.name, 1, 1e-4))
        faults = [f for _ in range(round(20.0 / dt)) for f in body.fly(dt, torp)]
        assert [f["what"] for f in faults] == ["breakup"]
        assert body.omega.magnitude == pytest.approx(faults[0]["spin"])

    def test_a_spin_it_can_take_does_not_break_it(self):
        torp, body = _blind(rcs=[(tb.RCS_RINGS_M[0], (1.0, 0.0), 1e-6)])
        body.omega = UP * (0.95 * tb.BREAK_SPIN_RAD_S)
        assert body.fly(10.0, torp) == [] and not body.broken

    def test_a_fast_spinner_flies_the_same_in_long_and_short_ticks(self):
        ends = []
        for dt in (1.0, 0.1):
            torp, body = _blind(throttle=0.5)
            body.omega = UP * (0.8 * tb.BREAK_SPIN_RAD_S)
            for _ in range(round(4.0 / dt)):
                body.fly(dt, torp)
            ends.append((torp, body))
        (one, b1), (ten, b10) = ends
        assert (one.velocity - ten.velocity).magnitude < 1.0
        assert b1.nose.dot(b10.nose) > 0.999
        # Thrust that turns this fast hardly gets it anywhere.
        assert (one.velocity - AHEAD * SPEED).magnitude < 10.0

    def test_pointing_keeps_the_body_square_and_does_not_flip_it(self):
        rng = random.Random(4)
        _, body = _round()
        for _ in range(200):
            way = Vector3D(rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)).normalized()
            body.point(way)
            assert body.nose.dot(way) == pytest.approx(1.0)
            _assert_square(body)
        back = body.up
        body.point(back)            # straight along its own back
        assert body.nose.dot(back) == pytest.approx(1.0)
        _assert_square(body)


# =============================================================================
# Who shoots at what
# =============================================================================

def _unit(azimuth_deg, elevation_deg=0.0):
    a, e = math.radians(azimuth_deg), math.radians(elevation_deg)
    return Vector3D(math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e))


class TestAimPoint:
    @pytest.mark.parametrize("seed", range(12))
    def test_ships_that_can_see_the_best_patch_all_take_it(self, seed):
        rng = random.Random(seed)
        torp, body = _round()
        beams = [(i, _unit(rng.uniform(-80, 80), rng.uniform(-60, 60)), rng.uniform(1e6, 2e7))
                 for i in range(5)]
        aims = body.aims(beams, torp.propellant_kg)

        def seconds(patch, who):
            flux = sum(aims_incidence(body, patch, to) * e for i, to, e in beams if i in who)
            return body._seconds_left(*patch, flux, torp.propellant_kg)

        def aims_incidence(body, patch, to):
            ahead, sine, side = body._seen(to)
            if patch[1] == FRONT:
                return ahead * tb.NOSE_SLANT if ahead * tb.NOSE_SLANT > tb.MIN_INCIDENCE else 0.0
            return sine if side == patch[1] and sine > tb.MIN_INCIDENCE else 0.0

        sees = {i: lambda patch, to=to: aims_incidence(body, patch, to) > 0.0 for i, to, _ in beams}
        everyone = {i for i, _, _ in beams}
        patches = {(GUIDANCE.name, f) for f in (FRONT, 0, 1, 2, 3)}
        best = min(patches, key=lambda p: seconds(p, everyone))
        for i, to, _ in beams:
            assert sees[i](aims[i].patch)               # nobody aims through the round
            assert aims[i].incidence == pytest.approx(aims_incidence(body, aims[i].patch, to))
            if sees[i](best):
                assert aims[i].patch == best

    def test_the_order_of_the_ships_does_not_matter(self):
        torp, body = _round()
        beams = [("a", _unit(20), 5e6), ("b", _unit(-20), 5e6), ("c", _unit(5, 60), 5e6),
                 ("d", _unit(5, -60), 5e6)]
        forward = body.aims(beams, torp.propellant_kg)
        assert body.aims(beams[::-1], torp.propellant_kg) == forward

    def test_beams_leave_dead_electronics_and_go_for_the_fuel(self):
        torp, body = _round()
        body.guidance_dead = True
        for to in (_unit(90), _unit(75), _unit(-120)):
            assert body.aims([("s", to, 1e7)], torp.propellant_kg)["s"].patch[0] in tb.TANKS
        # From dead ahead the way to the tank is through the wrecked bay.
        assert body.aims([("s", AHEAD, 1e7)], torp.propellant_kg)["s"].patch == (GUIDANCE.name, FRONT)


pytest_arcs_off = pytest.mark.usefixtures("all_round_fire")     # every turret bears; see conftest


def _sim(seed=1, ships=(("tg", (0, 0, 0)),), hull="destroyer", dt=1.0):
    sim = CombatSimulation(time_step=dt, decision_interval=1e9, seed=seed)
    for ship_id, pos in ships:
        sim.add_ship(create_ship_from_fleet_data(
            ship_id, hull, "alpha", FLEET, position=Vector3D(*pos), forward=Vector3D(1, 0, 0)))
    sim.add_ship(create_ship_from_fleet_data(
        "foe", "corvette", "beta", FLEET, position=Vector3D(2_000_000, 0, 0),
        forward=Vector3D(-1, 0, 0)))
    return sim


def _inbound(sim, pos=(100_000, 0, 0), vel=(-10_000, 0, 0), dry=False, blind=False, name="r1"):
    torp = Torpedo(specs=SPEC, position=Vector3D(*pos), velocity=Vector3D(*vel), target_id="tg",
                   guidance_mode=GuidanceMode.COLLISION)
    torp.armed = True
    if dry:
        torp.lose_propellant(torp.propellant_kg)
    flight = TorpedoInFlight(torpedo_id=name, torpedo=torp, source_ship_id="foe")
    if blind:
        # Dead electronics, everything shut.
        body = sim._torpedo_body(flight)
        body.guidance_dead = flight.is_disabled = flight.seeker_kill_logged = True
        torp.guidance_mode = GuidanceMode.COAST
    sim.torpedoes.append(flight)
    return flight


def _events(sim, kind):
    return [e for e in sim.events if e.event_type == kind]


def _engaged(sim):
    """(torpedo, section, side) of the beams of one tick."""
    before = len(_events(sim, SimulationEventType.PD_ENGAGED))
    sim.step()
    return [(e.data["target_id"], e.data["section"], e.data["side"])
            for e in _events(sim, SimulationEventType.PD_ENGAGED)[before:]]


@pytest_arcs_off
class TestFireControl:
    ESCORTED = (("tg", (0, 0, 0)), ("e1", (0, 20_000, 0)), ("e2", (0, -15_000, 10_000)))

    def test_every_ship_burns_the_same_spot(self):
        sim = _sim(ships=self.ESCORTED)
        _inbound(sim, pos=(120_000, 0, 0))
        for _ in range(3):
            beams = _engaged(sim)
            assert len(beams) == sum(len(s.point_defense) for s in sim.ships.values()
                                     if s.faction == "alpha")
            assert len(set(beams)) == 1

    def test_no_beam_on_a_round_that_is_sure_to_miss(self):
        for state in ({"blind": True}, {"dry": True}):
            sim = _sim()
            _inbound(sim, pos=(100_000, 5_000, 0), **state)
            assert _engaged(sim) == []
            sim = _sim()
            _inbound(sim, **state)
            assert {b[0] for b in _engaged(sim)} == {"r1"}

    def test_fire_stops_once_its_course_is_sure_to_miss(self):
        """The same round, before and after it is pushed off the hull."""
        sim = _sim()
        flight = _inbound(sim, pos=(150_000, 0, 0), blind=True)
        assert _engaged(sim)
        flight.torpedo.velocity = flight.torpedo.velocity + Vector3D(0, 60, 0)
        assert _engaged(sim) == []

    def test_a_motor_stuck_open_may_still_bring_it_back(self):
        """5 km wide of the hull, but it can cover that before it is past."""
        sim = _sim()
        flight = _inbound(sim, pos=(150_000, 5_000, 0), blind=True)
        assert _engaged(sim) == []
        flight.body.stuck = tb.Stuck(throttle=1.0, main_s=math.inf)
        assert _engaged(sim)

    def test_a_live_round_far_off_course_is_still_a_threat(self):
        sim = _sim()
        _inbound(sim, pos=(100_000, 5_000, 0))
        assert _engaged(sim)

    @pytest.mark.parametrize("ships", [(("tg", (0, 0, 0)),), ESCORTED])
    def test_a_live_round_that_can_be_stopped_comes_before_a_blind_one(self, ships):
        sim = _sim(ships=ships)
        _inbound(sim, pos=(60_000, 0, 0), blind=True, name="wreck")
        # A lone destroyer needs both turrets for this one.
        _inbound(sim, pos=(180_000, 0, 0), vel=(-15_000 if len(ships) == 1 else -10_000, 0, 0),
                 name="live")
        targets = {t["target_id"]: t for t in sim._build_pd_target_list(sim.get_ship("tg"))}
        assert targets["wreck"]["is_blind"] and not targets["live"].get("is_blind")
        assert targets["live"]["savable"]
        assert targets["live"]["priority"] < targets["wreck"]["priority"]
        assert {b[0] for b in _engaged(sim)} == {"live"}

    @pytest.mark.parametrize("ships", [(("tg", (0, 0, 0)),), ESCORTED])
    def test_beams_the_live_round_does_not_need_go_to_the_blind_one(self, ships):
        sim = _sim(ships=ships)
        _inbound(sim, pos=(60_000, 0, 0), blind=True, name="wreck")
        live = _inbound(sim, pos=(90_000, 0, 0), name="live")
        sim._torpedo_body(live).guidance_k = tb.GUIDANCE_LIMIT_K - 1.0
        patch = live.body._patch(GUIDANCE.name, FRONT)
        patch.holed, patch.mirror, patch.skin_kg = True, False, 0.0
        engaged = [b[0] for b in _engaged(sim)]
        assert set(engaged) == {"live", "wreck"} and engaged.count("live") == 1

    def test_the_round_nearest_to_burning_through_is_finished_first(self):
        sim = _sim(ships=self.ESCORTED)
        for name, y in (("a", 0.0), ("b", 3_000.0), ("c", -3_000.0)):
            _inbound(sim, pos=(180_000, y, 0), name=name)
        torp = sim.torpedoes[1]
        body = sim._torpedo_body(torp)
        patch = body._patch(GUIDANCE.name, FRONT)
        patch.mirror, patch.skin_k = False, 1500.0
        assert {b[0] for b in _engaged(sim)} == {"b"}


@pytest_arcs_off
class TestCredit:
    def _blind_one(self, ships, pos=(90_000, 0, 0), vel=(-1_000, 0, 0), steps=40):
        sim = _sim(ships=ships, dt=0.5)
        flight = _inbound(sim, pos=pos, vel=vel)
        for _ in range(steps):
            sim.step()
            if flight.is_disabled or flight not in sim.torpedoes:
                break
        return sim, flight

    @pytest.mark.parametrize("near", ["tg", "esc"])
    def test_the_ship_that_put_in_the_most_gets_the_credit(self, near):
        """Same turrets on both ships; the nearer one's light is denser."""
        far = {"tg": "esc", "esc": "tg"}[near]
        places = {near: (0, 0, 0), far: (-60_000, 0, 0)}
        sim, flight = self._blind_one([(s, places[s]) for s in ("tg", "esc")])
        (event,) = _events(sim, SimulationEventType.PD_TORPEDO_DISABLED)
        assert event.ship_id == near == flight.hit_by
        assert sim.get_ship(near).pd_seeker_kills == 1 and sim.get_ship(far).pd_seeker_kills == 0

    def test_a_round_is_blinded_once_however_long_the_beams_stay(self):
        sim, flight = self._blind_one([("tg", (0, 0, 0)), ("esc", (0, 10_000, 0))])
        for _ in range(60):
            sim.step()
        assert len(_events(sim, SimulationEventType.PD_TORPEDO_DISABLED)) == 1
        assert sim.metrics.total_torpedo_seeker_killed == 1
        assert sum(s.pd_seeker_kills for s in sim.ships.values()) == 1
        blown = _events(sim, SimulationEventType.PD_TORPEDO_DESTROYED)
        assert (sim.metrics.total_torpedo_intercepted == len(blown)
                == sum(s.pd_intercepts for s in sim.ships.values()) <= 1)

    def test_blowing_up_the_fuel_is_a_kill_and_takes_the_round_away(self):
        sim = _sim(hull="battleship")
        flight = _inbound(sim, pos=(30_000, 0, 0), vel=(-10, 0, 0), blind=True)
        for _ in range(60):
            sim.step()
            if flight not in sim.torpedoes:
                break
        (event,) = _events(sim, SimulationEventType.PD_TORPEDO_DESTROYED)
        assert flight not in sim.torpedoes
        assert event.data["cause"] == "tank_explosion" and event.data["fuel_kg"] > 0
        assert sim.metrics.total_torpedo_intercepted == sim.get_ship("tg").pd_intercepts == 1
        assert all(pd.current_target_id != "r1" for pd in sim.get_ship("tg").point_defense)

    def test_a_blast_that_blinds_is_not_point_defences_kill(self):
        sim = _sim()
        flight = _inbound(sim, pos=(150_000, 0, 0))
        sim._torpedo_lose_guidance(flight, "reactor_blast")
        assert flight.is_disabled and flight.blast_blinded
        flight.body.stuck = tb.Stuck()
        for _ in range(25):
            sim.step()
        assert _events(sim, SimulationEventType.PD_ENGAGED)     # still inbound, still shot at
        assert _events(sim, SimulationEventType.PD_TORPEDO_DISABLED) == []
        assert sim.metrics.total_torpedo_seeker_killed == 0
        assert all(s.pd_seeker_kills == 0 for s in sim.ships.values())

    def test_faults_follow_the_seed_and_never_touch_the_battle_dice(self):
        def outcome(seed):
            sim = _sim(seed=seed)
            flight = _inbound(sim, pos=(90_000, 0, 0), vel=(-1_000, 0, 0))
            state = sim.rng.getstate()
            for _ in range(40):
                sim.step()
            assert flight.is_disabled
            assert sim.rng.getstate() == state
            return flight.torpedo.velocity, flight.body.omega

        assert outcome(3) == outcome(3)
        assert outcome(3) != outcome(4)

    def test_each_round_has_its_own_welds(self):
        sim = _sim()
        welds = {name: sim._torpedo_body(_inbound(sim, name=name)).weld for name in "abcdefgh"}
        assert len(set(welds.values())) == 8
        assert all(abs(w - 1.0) <= tb.WELD_SCATTER for w in welds.values())
        other = _sim()
        assert other._torpedo_body(_inbound(other, name="c")).weld == welds["c"]


class TestInTheBattle:
    def test_a_blinded_round_burns_on_as_it_was(self):
        """The motor of a round blinded in mid-burn stays open."""
        sim = _sim()
        sim.get_ship("tg").point_defense = []
        flight = _inbound(sim, pos=(900_000, 0, 0), vel=(-1_000, 0, 0))
        for _ in range(5):
            sim.step()
        throttle = flight.torpedo.last_main_throttle
        assert throttle > 0.0
        flight.torpedo.last_rcs_thrust = Vector3D(0, 0, 0)

        class _Zero(random.Random):
            def random(self):
                return 0.0
        rng, sim._damage_rng = sim._damage_rng, _Zero()
        sim._torpedo_lose_guidance(flight, "reactor_blast")
        sim._damage_rng = rng
        flight.body.stuck.rcs.clear()
        speed = flight.torpedo.velocity.magnitude
        for _ in range(10):
            sim.step()
            assert flight.torpedo.last_main_throttle == pytest.approx(throttle)
        assert flight.torpedo.velocity.magnitude > speed + 100.0

    def test_a_round_blinded_beside_its_rack_leaves_the_launch_sequence(self):
        """It never strikes the ship it came from, but becomes a target."""
        sim = _sim()
        boat = create_ship_from_fleet_data("boat", "cruiser_torpedo", "beta", FLEET,
                                           position=Vector3D(400_000, 0, 0), forward=Vector3D(-1, 0, 0))
        sim.add_ship(boat)
        assert sim.inject_command("boat", {"type": "launch_torpedo", "target_id": "tg"})
        (flight,) = sim.torpedoes
        assert flight.torpedo.in_launch_sequence
        sim._torpedo_lose_guidance(flight, "reactor_blast")
        flight.body.stuck = tb.Stuck()
        for _ in range(60):
            sim.step()
        assert not flight.torpedo.in_launch_sequence
        assert flight in sim.torpedoes
        assert _events(sim, SimulationEventType.TORPEDO_IMPACT) == []

    def test_the_front_half_of_a_broken_round_still_hits(self):
        sim = _sim()
        sim.get_ship("tg").point_defense = []
        flight = _inbound(sim, pos=(35_000, 0, 0), vel=(-10_000, 0, 0))
        body = sim._torpedo_body(flight)
        sim._torpedo_lose_guidance(flight, "reactor_blast")
        # Whirling, and across its course at the end of the first small step,
        # so that the half with the rod leaves along the course.
        body.point(Vector3D(math.sin(tb.SPIN_SUBSTEP_RAD), math.cos(tb.SPIN_SUBSTEP_RAD), 0))
        body.stuck = tb.Stuck(rcs=[(tb.RCS_RINGS_M[0], (1.0, 0.0), 1e-6)], rcs_s=math.inf)
        body.omega = UP * (1.1 * tb.BREAK_SPIN_RAD_S)
        sim.step()
        assert flight in sim.torpedoes and sim.metrics.total_torpedo_intercepted == 0
        for _ in range(8):
            sim.step()
        (broken,) = [e for e in _events(sim, SimulationEventType.TORPEDO_DAMAGE)
                     if e.data["what"] == "breakup"]
        assert broken.data["torpedo_id"] == flight.torpedo_id
        assert broken.data["spin"] > tb.BREAK_SPIN_RAD_S
        assert len(_events(sim, SimulationEventType.TORPEDO_IMPACT)) == 1

    @pytest.mark.parametrize("radius_m,throttle,opening,spent", [
        (0.0, 0.0, 500.0, True), (0.05, 0.0, 10_000.0, True), (0.2, 0.0, 10_000.0, True),
        (0.0, 1.0, 50.0, False)])
    def test_a_wreck_that_leaves_is_dropped_unless_it_may_come_back(
            self, radius_m, throttle, opening, spent):
        """A leak lasts for ever, and no longer keeps the battle going."""
        sim = _sim()
        flight = _inbound(sim, pos=(0, 320_000, 0), vel=(0, opening, 0))
        body = sim._torpedo_body(flight)
        sim._torpedo_lose_guidance(flight, "reactor_blast")
        body.stuck = tb.Stuck(throttle=throttle, main_s=math.inf)
        if radius_m:
            body.leaks.append(Leak(FWD_TANK.name, FRONT, math.pi * radius_m ** 2))
        for _ in range(3):
            sim.step()
        assert (flight not in sim.torpedoes) == spent

    def test_a_guided_round_steers_back_after_a_push(self):
        """A shove is a nuisance to a round that still sees, not a kill."""
        sim = _sim()
        sim.get_ship("tg").point_defense = []
        flight = _inbound(sim, pos=(200_000, 0, 0), vel=(-9_000, 0, 0))
        flight.torpedo.velocity = flight.torpedo.velocity + Vector3D(0, 60, 0)
        for _ in range(60):
            sim.step()
        assert _events(sim, SimulationEventType.TORPEDO_IMPACT)

    def test_a_leaking_guided_round_loses_thrust_and_then_control(self):
        sim = _sim()
        sim.get_ship("tg").point_defense = []
        flight = _inbound(sim, pos=(900_000, 0, 0), vel=(-3_000, 0, 0))
        sim._torpedo_body(flight).leaks.append(Leak(AFT_TANK.name, 0, math.pi * 0.15 ** 2))
        flight.hit_by = "tg"
        feeds = []
        for _ in range(100):
            sim.step()
            feeds.append(flight.torpedo.main_feed)
            if flight.is_disabled:
                break
        assert feeds == sorted(feeds, reverse=True) and feeds[0] < 1.0
        (event,) = _events(sim, SimulationEventType.PD_TORPEDO_DISABLED)
        assert event.data["cause"] == "tumbling" and event.ship_id == "tg"
        for _ in range(5):
            sim.step()
        assert flight.body.omega.magnitude > 0.05

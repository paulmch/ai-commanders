"""
The point defence laser as an instrument (src/pointdefense.py): its beam, what of
it lands on a slug, and what firing costs the ship.

What the light does to a torpedo is in tests/test_torpedo_body.py, who shoots at
what in tests/test_point_defense.py and tests/test_pd_redesign.py.
"""

import math

import pytest

from src.pointdefense import (
    MATERIAL_DENSITY_KG_M3, MATERIAL_VAPORIZATION_ENERGY, PD_ABSORPTIVITY, PD_KILL_LEAD_S,
    PD_POINTING_JITTER_RAD, PD_WALLPLUG_EFFICIENCY, PDLaser, TargetMaterial,
    delivered_spot_area_m2, dwell_coupling_fraction, estimate_cross_section_m2,
)


@pytest.fixture
def laser() -> PDLaser:
    return PDLaser(power_mw=5.0, aperture_m=0.5, wavelength_nm=1000.0, range_km=100.0,
                   cooldown_s=0.5, name="Test PD Laser")


class TestPDLaser:
    def test_initialization(self, laser):
        assert (laser.power_mw, laser.aperture_m, laser.wavelength_nm) == (5.0, 0.5, 1000.0)
        assert (laser.range_km, laser.cooldown_s, laser.name) == (100.0, 0.5, "Test PD Laser")

    def test_from_fleet_data(self):
        """As it appears in fleet_ships.json."""
        laser = PDLaser.from_fleet_data({
            "name": "PD Laser Turret", "mass_tons": 20, "ammo_mass_kg": 0, "power_draw_mw": 5,
            "cooldown_s": 0.5, "range_km": 100, "mount": "any", "type": "point_defense"})
        assert (laser.power_mw, laser.cooldown_s, laser.range_km) == (5.0, 0.5, 100.0)
        assert laser.name == "PD Laser Turret"

    def test_unit_conversions(self, laser):
        assert laser.wavelength_m == pytest.approx(1e-6)
        assert laser.power_w == 5e6

    @pytest.mark.parametrize("km,inside", [
        (50.0, True), (100.0, True), (100.1, False), (200.0, False), (0.0, False), (-10.0, False)])
    def test_range_check(self, laser, km, inside):
        assert laser.is_in_range(km) is inside

    def test_what_firing_costs_the_ship(self, laser):
        """Energy in = light out + waste heat, averaged over the burst cycle."""
        assert laser.burst_draw_j() == pytest.approx(laser.shot_power_mj * 1e6 / PD_WALLPLUG_EFFICIENCY)
        assert laser.burst_heat_j() == pytest.approx(laser.burst_draw_j() - laser.shot_power_mj * 1e6)
        assert laser.electrical_draw_w() == pytest.approx(laser.burst_draw_j() / laser.cooldown_s)
        assert laser.waste_heat_w() == pytest.approx(laser.burst_heat_j() / laser.cooldown_s)


class TestBeam:
    def test_the_spot_grows_linearly_with_range(self, laser):
        assert laser.spot_radius_m(20.0) == pytest.approx(2.0 * laser.spot_radius_m(10.0))
        # Diffraction and pointing jitter, in quadrature.
        angle = math.hypot(laser.wavelength_m / (2.0 * laser.aperture_m), PD_POINTING_JITTER_RAD)
        assert laser.spot_radius_m(50.0) == pytest.approx(angle * 50_000.0)

    def test_a_larger_mirror_or_shorter_wave_focuses_better(self, laser):
        wide = PDLaser(aperture_m=1.0, wavelength_nm=1000.0)
        blue = PDLaser(aperture_m=0.5, wavelength_nm=500.0)
        assert wide.spot_radius_m(50.0) < laser.spot_radius_m(50.0)
        assert blue.spot_radius_m(50.0) == pytest.approx(wide.spot_radius_m(50.0))

    def test_irradiance_falls_with_the_square_of_the_range(self, laser):
        assert laser.irradiance(10.0) == pytest.approx(4.0 * laser.irradiance(20.0))
        assert math.isfinite(laser.irradiance(0.0))

    @pytest.mark.parametrize("km", [1.0, 25.0, 100.0])
    def test_the_whole_beam_is_in_the_spot(self, laser, km):
        area = math.pi * laser.spot_radius_m(km) ** 2
        assert area == pytest.approx(delivered_spot_area_m2(km))
        assert laser.irradiance(km) * area == pytest.approx(laser.power_w)

    @pytest.mark.parametrize("start_km,speed", [(250.0, 12_000.0), (180.0, 4_000.0), (90.0, 20_000.0)])
    def test_light_before_impact_is_the_integral_over_the_approach(self, start_km, speed):
        laser = PDLaser(range_km=200.0)
        dt, left, summed = 0.001, start_km * 1000.0, 0.0
        while left > speed * PD_KILL_LEAD_S:
            if left <= 200_000.0:
                summed += laser.irradiance(left / 1000.0) * dt
            left -= speed * dt
        assert laser.fluence_before_impact(start_km, speed) == pytest.approx(summed, rel=0.01)

    def test_a_faster_or_nearer_round_gets_less_light(self):
        laser = PDLaser(range_km=250.0)
        by_speed = [laser.fluence_before_impact(250.0, v) for v in (4e3, 8e3, 12e3, 20e3, 26e3)]
        assert by_speed == sorted(by_speed, reverse=True) and by_speed[-1] > 0.0
        by_range = [laser.fluence_before_impact(km, 12e3) for km in (40.0, 60.0, 120.0, 250.0)]
        assert by_range == sorted(by_range) and by_range[0] > 0.0
        # Out of the envelope nothing is added.
        assert laser.fluence_before_impact(900.0, 12e3) == by_range[-1]

    def test_too_late_and_never(self):
        laser = PDLaser(range_km=250.0)
        assert laser.fluence_before_impact(12.0 * PD_KILL_LEAD_S, 12e3) == 0.0
        assert laser.fluence_before_impact(5.0, 12e3) == 0.0
        assert laser.fluence_before_impact(100.0, 0.0) == math.inf
        assert laser.fluence_before_impact(100.0, -500.0) == math.inf


class TestSlugs:
    """Solid metal: it has to be vaporised, and little of a wide beam lands on it."""

    def test_materials(self):
        for material in TargetMaterial:
            assert MATERIAL_VAPORIZATION_ENERGY[material] > 0
            assert MATERIAL_DENSITY_KG_M3[material] > 0
        assert (MATERIAL_VAPORIZATION_ENERGY[TargetMaterial.TUNGSTEN]
                > MATERIAL_VAPORIZATION_ENERGY[TargetMaterial.STEEL])

    def test_cross_section_follows_mass_and_density(self):
        assert estimate_cross_section_m2(0.0) == estimate_cross_section_m2(-1.0) == 0.0
        assert estimate_cross_section_m2(80.0) == pytest.approx(4.0 * estimate_cross_section_m2(10.0))
        assert (estimate_cross_section_m2(50.0, TargetMaterial.TUNGSTEN)
                < estimate_cross_section_m2(50.0, TargetMaterial.STEEL))

    def test_the_share_of_the_beam_that_lands(self):
        area = estimate_cross_section_m2(50.0)
        shares = [dwell_coupling_fraction(km, area) for km in (1, 10, 20, 50, 100, 250)]
        assert shares[0] == 1.0 and shares == sorted(shares, reverse=True)
        assert shares[-1] == pytest.approx(area / delivered_spot_area_m2(250))
        assert shares[4] == pytest.approx(shares[3] / 4.0)
        assert dwell_coupling_fraction(100.0, 0.0) == dwell_coupling_fraction(-1.0, area) == 0.0

    def test_a_slug_takes_in_what_lands_and_is_not_reflected(self, laser):
        area = estimate_cross_section_m2(50.0)
        assert laser.delivered_power_on_target_w(5.0, area) == pytest.approx(
            laser.power_w * PD_ABSORPTIVITY)
        assert laser.delivered_power_on_target_w(80.0, area) == pytest.approx(
            laser.irradiance(80.0) * area * PD_ABSORPTIVITY)

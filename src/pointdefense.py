"""
Point defense lasers: the turret and its beam.

A turret holds a continuous beam on its target. Diffraction and pointing jitter
spread the beam with range, so its irradiance (W/m2) falls with the square of
the distance: closing the range is what makes a laser deadly.

What the light then does to a torpedo - mirror, armour, tanks, temperatures - is
src/torpedo_body.py; who shoots at what is src/sim_pointdefense.py. Slugs are
solid metal and have to be vaporised (estimate_cross_section_m2,
dwell_coupling_fraction).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# Physical constants
PI = math.pi


class TargetMaterial(Enum):
    """Material types with their vaporization energies."""
    STEEL = "steel"
    TUNGSTEN = "tungsten"
    ALUMINUM = "aluminum"
    TITANIUM = "titanium"


# Material vaporization energies in MJ/kg (approximate values)
# Includes energy to heat, melt, and vaporize
MATERIAL_VAPORIZATION_ENERGY: dict[TargetMaterial, float] = {
    TargetMaterial.STEEL: 30.0,      # ~30 MJ/kg for steel
    TargetMaterial.TUNGSTEN: 60.0,   # ~60 MJ/kg for tungsten (high melting point)
    TargetMaterial.ALUMINUM: 15.0,   # ~15 MJ/kg for aluminum
    TargetMaterial.TITANIUM: 25.0,   # ~25 MJ/kg for titanium
}

# Bulk densities in kg/m^3 - used to estimate a projectile's cross-section from
# its mass, which is what determines how much of the beam it actually intercepts.
MATERIAL_DENSITY_KG_M3: dict[TargetMaterial, float] = {
    TargetMaterial.STEEL: 7850.0,
    TargetMaterial.TUNGSTEN: 19300.0,
    TargetMaterial.ALUMINUM: 2700.0,
    TargetMaterial.TITANIUM: 4500.0,
}

# Fraction of the incident beam a bare metal slug absorbs rather than reflects or
# re-radiates.
PD_ABSORPTIVITY = 0.3

# Pointing/tracking jitter. Beyond a few tens of km this, not diffraction,
# dominates the delivered spot size against a small manoeuvring target - which is
# what makes point defense range-dependent at all.
PD_POINTING_JITTER_RAD = 5.0e-6

# Wall-plug efficiency of the PD laser: electrical power in -> beam power out.
# This is the same figure as power.LASER_WEAPON_EFFICIENCY (Terra Invicta PD
# laser efficiency); it lives here too so the beam model can state the full
# energy budget without importing the power module. Sustaining a beam of power
# P_beam draws P_beam / PD_WALLPLUG_EFFICIENCY from the ship's bus and rejects
# the difference, P_beam * (1 - eta) / eta = 3 x P_beam, as waste heat inside
# the hull. This is what couples sustained point defense fire to the ship's
# power and thermal budgets.
PD_WALLPLUG_EFFICIENCY = 0.25

# Bulk velocity of the ablation plume leaving a laser-heated metal surface.
# Laser-ablation propulsion measurements on metals put plume velocities at
# ~1-10 km/s depending on irradiance (thermal vapor at steel's ~3100 K boiling
# point has a ~1.2 km/s mean thermal speed; gasdynamic expansion of the plume
# accelerates the bulk flow to a few km/s at the MW/m^2-class intensities a PD
# laser delivers in-envelope). 3 km/s is the mid-range figure - chosen from
# the physics, not from a damage target. The plume leaves the ILLUMINATED
# face, i.e. back toward the turret, so momentum conservation pushes the slug
# away from the shooter along the beam axis:
#     dv = m_ablated * v_exhaust / m_remaining
PD_ABLATION_EXHAUST_VELOCITY_MS = 3000.0

# A burn-through later than this before impact changes nothing any more: the blind
# round is already on the hull. Fire control plans to be done by then.
PD_KILL_LEAD_S = 3.0


def estimate_cross_section_m2(
    mass_kg: float,
    material: TargetMaterial = TargetMaterial.STEEL
) -> float:
    """
    Estimate the area a solid projectile of a given mass presents to a beam.

    Treated as a compact block of the material: side = (m / rho)^(1/3), and the
    presented area is one face. This is only an order-of-magnitude figure, but
    it is what determines how much of a diverging beam actually lands on the
    target, so it must not be assumed to be infinite.

    Args:
        mass_kg: Projectile mass in kilograms.
        material: Projectile material.

    Returns:
        Cross-sectional area in square meters (0.0 for a massless target).
    """
    if mass_kg <= 0:
        return 0.0
    density = MATERIAL_DENSITY_KG_M3.get(material, 7850.0)
    side_m = (mass_kg / density) ** (1.0 / 3.0)
    return side_m * side_m


# =============================================================================
# BEAM MODEL
# =============================================================================
# The delivered spot has two independent contributions, added in quadrature:
# diffraction (half-angle ~lambda / 2D: 1 urad for a 1 um beam from a 0.5 m
# aperture) and pointing jitter (PD_POINTING_JITTER_RAD: 5 urad against a
# manoeuvring km/s target). Both grow linearly with range, so the spot is 0.5 m
# in radius at 100 km and the irradiance goes as 1 / range^2.

def _effective_beam_angle_rad(
    aperture_m: float,
    wavelength_m: float,
    jitter_rad: float = PD_POINTING_JITTER_RAD,
) -> float:
    """
    Effective angular radius of the delivered spot per metre of range.

    Quadrature sum of the diffraction half-angle lambda/(2*D) and the pointing
    jitter. Multiplying by range gives the delivered spot radius.
    """
    diffraction_half_angle = wavelength_m / (2.0 * aperture_m)
    return math.hypot(diffraction_half_angle, jitter_rad)


def delivered_spot_area_m2(
    distance_km: float,
    aperture_m: float = 0.5,
    wavelength_m: float = 1.0e-6,
    jitter_rad: float = PD_POINTING_JITTER_RAD,
) -> float:
    """Area of the delivered (diffraction + jitter) spot at a given range."""
    radius_m = (
        _effective_beam_angle_rad(aperture_m, wavelength_m, jitter_rad)
        * distance_km * 1000.0
    )
    return PI * radius_m * radius_m


def dwell_coupling_fraction(
    distance_km: float,
    target_cross_section_m2: float,
    aperture_m: float = 0.5,
    wavelength_m: float = 1.0e-6,
    jitter_rad: float = PD_POINTING_JITTER_RAD,
) -> float:
    """
    Fraction of emitted beam power that lands on the target.

    1.0 while the delivered spot is smaller than the target; beyond that only
    the illuminated fraction target_area / spot_area couples in and the rest
    streams past. This, together with absorptivity, is the entire
    range-dependence of the dwell model - no tuned falloff curve.
    """
    if target_cross_section_m2 <= 0.0 or distance_km < 0.0:
        return 0.0
    spot_area = delivered_spot_area_m2(
        distance_km, aperture_m, wavelength_m, jitter_rad
    )
    if spot_area <= target_cross_section_m2:
        return 1.0
    return target_cross_section_m2 / spot_area


@dataclass
class PDLaser:
    """
    Point Defense Laser system with diffraction-limited optics.

    Attributes:
        power_mw: Laser power output in megawatts.
        aperture_m: Primary mirror/lens diameter in meters.
        wavelength_nm: Laser wavelength in nanometers.
        range_km: Maximum effective range in kilometers.
        cooldown_s: Time between shots/bursts in seconds.
        name: Display name of the PD laser system.
        shot_power_mj: Terra Invicta shotPower of the turret this models
            (PointDefenseLaserTurret: 50 MJ). Sets the turret's power draw
            and waste heat per burst, NOT its beam: the on-target dwell stays
            power_mw (the calibrated kill model).
        efficiency: Wall-plug efficiency (TI PointDefenseLaserTurret: 0.25).
    """
    power_mw: float = 5.0
    aperture_m: float = 0.5
    wavelength_nm: float = 1000.0  # 1 micron IR laser
    range_km: float = 100.0
    cooldown_s: float = 0.5
    name: str = "PD Laser Turret"
    shot_power_mj: float = 50.0
    efficiency: float = PD_WALLPLUG_EFFICIENCY

    @classmethod
    def from_fleet_data(cls, weapon_data: dict) -> PDLaser:
        """
        Create a PDLaser instance from fleet data JSON.

        Args:
            weapon_data: Dictionary containing PD laser specifications.

        Returns:
            A configured PDLaser instance.
        """
        return cls(
            power_mw=weapon_data.get("power_draw_mw", 5.0),
            aperture_m=weapon_data.get("aperture_m", 0.5),
            wavelength_nm=weapon_data.get("wavelength_nm", 1000.0),
            range_km=weapon_data.get("range_km", 100.0),
            cooldown_s=weapon_data.get("cooldown_s", 0.5),
            name=weapon_data.get("name", "PD Laser Turret"),
            shot_power_mj=weapon_data.get("shot_power_mj", 50.0),
            efficiency=weapon_data.get("efficiency", PD_WALLPLUG_EFFICIENCY),
        )

    @property
    def wavelength_m(self) -> float:
        """Get wavelength in meters."""
        return self.wavelength_nm * 1e-9

    @property
    def power_w(self) -> float:
        """Get power in watts."""
        return self.power_mw * 1e6

    def is_in_range(self, distance_km: float) -> bool:
        """
        Check if target is within effective range.

        Args:
            distance_km: Distance to target in kilometers.

        Returns:
            True if target is in range.
        """
        return 0 < distance_km <= self.range_km

    def spot_radius_m(self, distance_km: float) -> float:
        """Radius of the delivered (diffraction + jitter) spot."""
        return (_effective_beam_angle_rad(self.aperture_m, self.wavelength_m)
                * distance_km * 1000.0)

    def irradiance(self, distance_km: float) -> float:
        """Beam power per square metre (W/m2) in the spot at this range."""
        return self.power_w / delivered_spot_area_m2(
            max(distance_km, 1e-3), self.aperture_m, self.wavelength_m)

    def fluence_before_impact(self, range_km: float, closing_speed_ms: float,
                              lead_s: float = PD_KILL_LEAD_S) -> float:
        """
        Light per square metre (J/m2) one turret can put on a target that closes
        from range_km at constant speed, dwelling until lead_s before impact.

        Exact for irradiance I(r) = P / (pi theta^2 r^2):
            integral I dt = P / (pi theta^2 v) x (1 / r_end - 1 / r_start)
        clipped to the turret's envelope. Infinite for a target that does not close.
        """
        if closing_speed_ms <= 0.0:
            return float('inf')
        start = min(range_km, self.range_km)
        end = closing_speed_ms * lead_s / 1000.0
        if end >= start:
            return 0.0
        return (self.irradiance(1.0) * 1e6 / closing_speed_ms
                * (1.0 / (end * 1000.0) - 1.0 / (start * 1000.0)))

    def delivered_power_on_target_w(self, distance_km: float,
                                    target_cross_section_m2: float) -> float:
        """Power a metal slug of this cross-section absorbs at range."""
        return self.power_w * PD_ABSORPTIVITY * dwell_coupling_fraction(
            distance_km, target_cross_section_m2, self.aperture_m, self.wavelength_m)

    def burst_draw_j(self) -> float:
        """
        Energy one burst (one cooldown of dwell) draws from the systems bus.

        Terra Invicta's laser convention: shotPower / efficiency. One burst of
        our continuous-dwell turret stands in for one TI shot cycle.
        """
        return self.shot_power_mj * 1e6 / self.efficiency

    def burst_heat_j(self) -> float:
        """Waste heat one burst dumps into the hull: draw x (1 - efficiency)."""
        return self.burst_draw_j() * (1.0 - self.efficiency)

    def electrical_draw_w(self) -> float:
        """Average bus draw while the turret fires continuously (40 MW for TI's turret)."""
        return self.burst_draw_j() / self.cooldown_s if self.cooldown_s > 0 else 0.0

    def waste_heat_w(self) -> float:
        """
        Continuous-dwell heat equivalent while the turret is firing.

        TI's PointDefenseLaserTurret fires a 50 MJ shot every 5 s at 25%
        efficiency: 150 MJ of waste heat per 5 s cycle = 30 MW. Our turret
        dwells continuously and re-arms each cooldown, so while it is engaged
        it runs that cycle back-to-back: 30 MW into the hull.
        """
        return self.burst_heat_j() / self.cooldown_s if self.cooldown_s > 0 else 0.0

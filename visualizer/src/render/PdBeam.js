/**
 * The point-defence beam as the engine has it (src/pointdefense.py,
 * delivered_spot_area_m2): it leaves a mirror APERTURE_M across, is focused on
 * its target and covers a spot there that grows with range, from diffraction
 * and, mostly, the turret's aiming jitter. Same power on a wider spot: the
 * light per square metre falls with the square of the range.
 *
 * Pure functions, no THREE (tests/pd_beam.test.js binds the constants to the engine).
 */
import { KIT_M } from './TorpedoBody.js';

export const APERTURE_M = 0.5;
export const WAVELENGTH_M = 1e-6;
export const JITTER_RAD = 5e-6;

const SPREAD_RAD = Math.hypot(WAVELENGTH_M / (2 * APERTURE_M), JITTER_RAD);

/** Radius (m) of the spot the beam covers at this range. */
export const spotRadiusM = km => SPREAD_RAD * Math.max(0, km) * 1000;

/** Spot over mirror: below 1 the beam runs together toward its target, above 1 it opens. */
export const beamSpread = km => spotRadiusM(km) / (APERTURE_M / 2);

/** Half-width (kit units) at the lens, and of the spot at this range: one scale for both ends. */
export const LENS_HALF = APERTURE_M / 2 / KIT_M;
export const spotHalf = km => spotRadiusM(km) / KIT_M;

/** How hard the spot bites, 1 at about 50 km: softer than the light per square metre, so a far hit still shows. */
export const biteGain = km => Math.min(1.35, Math.max(0.4, Math.pow(Math.max(beamSpread(km), 1e-3), -0.65)));

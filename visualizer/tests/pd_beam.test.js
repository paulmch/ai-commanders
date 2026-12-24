import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import {
  APERTURE_M, WAVELENGTH_M, JITTER_RAD, LENS_HALF, spotRadiusM, spotHalf, beamSpread, biteGain
} from '../src/render/PdBeam.js';
import { sideClip } from '../src/render/WeaponBatches.js';
import { SIDE_MARGIN } from '../src/render/WeaponShaders.js';

const engine = readFileSync(new URL('../../src/pointdefense.py', import.meta.url), 'utf8');
const number = re => Number(engine.match(re)[1]);

test('the beam has the size the engine heats with', () => {
  assert.equal(APERTURE_M, number(/^    aperture_m: float = ([\d.e-]+)$/m));
  assert.ok(Math.abs(WAVELENGTH_M * 1e9 - number(/^    wavelength_nm: float = ([\d.e-]+)/m)) < 1e-6);
  assert.equal(JITTER_RAD, number(/^PD_POINTING_JITTER_RAD = ([\d.e-]+)$/m));
  // 5 MW on the spot: 24.5 / 6.1 / 1.5 MW/m2 at 50 / 100 / 200 km (docs, CLAUDE.md)
  for (const [km, flux] of [[50, 24.5], [100, 6.1], [200, 1.5]]) {
    assert.ok(Math.abs(5 / (Math.PI * spotRadiusM(km) ** 2) - flux) < 0.06, `${km} km`);
  }
});

test('it opens with range, from the mirror to the spot, and bites less', () => {
  assert.ok(Math.abs(beamSpread(200) / beamSpread(50) - 4) < 1e-9);
  assert.ok(beamSpread(20) < 1 && beamSpread(100) > 2, 'focused close by, wider than the mirror far out');
  assert.ok(Math.abs(spotHalf(100) / LENS_HALF - beamSpread(100)) < 1e-9, 'one scale for both ends');
  // on the model the spot covers what it covers on the real 1.2 m body
  assert.ok(Math.abs(spotHalf(100) / 0.13 - spotRadiusM(100) / 0.6) < 0.02);
  let last = Infinity;
  for (const km of [5, 30, 60, 120, 200]) { assert.ok(biteGain(km) <= last); last = biteGain(km); }
  assert.ok(biteGain(0) <= 1.35 && biteGain(250) >= 0.4);
});

test('a beam is cut just outside the picture, with its target behind the camera too', () => {
  // turret in view 1 km ahead, target 94 km behind the camera and far to the side
  const from = { x: 0.01, y: -0.02, w: 1 }, to = { x: 900, y: 2400, w: -94 };
  const near = (1 - 0.0005) / 95;       // the near clip's share of the run
  const { u0, u1 } = sideClip(from, to, 0, near);
  const at = u => ({ x: from.x + (to.x - from.x) * u, y: from.y + (to.y - from.y) * u, w: from.w + (to.w - from.w) * u });
  assert.equal(u0, 0);
  const end = at(u1);
  assert.ok(end.w > 0 && Math.abs(Math.max(Math.abs(end.x), Math.abs(end.y)) / end.w - SIDE_MARGIN) < 1e-6);
  // the whole beam in the picture is left alone, one beside it is dropped
  assert.deepEqual(sideClip({ x: 0, y: 0, w: 5 }, { x: 3, y: 1, w: 80 }), { u0: 0, u1: 1 });
  assert.equal(sideClip({ x: 40, y: 0, w: 5 }, { x: 400, y: 0, w: 80 }), null);
});

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as THREE from 'three';

// createTorch bakes a small noise texture: a canvas that accepts every 2D call is enough
const ctx2d = new Proxy({}, {
  get: (t, prop) => (prop === 'createImageData' || prop === 'getImageData'
    ? (w, h) => ({ data: new Uint8ClampedArray(Math.max(1, w * h * 4)), width: w, height: h })
    : prop === 'canvas' ? fakeCanvas() : () => ctx2d),
  set: () => true
});
function fakeCanvas() { return { width: 4, height: 4, style: {}, getContext: () => ctx2d }; }
globalThis.document ??= { createElement: () => fakeCanvas() };

const {
  TORCH_LEVELS, BODY_LEVELS, AFTERGLOW_S, PILOT_LEVEL, clusterLevels, plumeShape, torchCough, flowPhase, FLOW_RATE,
  createTorch, plumeAfterglow, plumeIgnition, damagedNozzle
} = await import('../src/render/Torch.js');
import { Interpolator } from '../src/Interpolator.js';
import { FAN, FAN_WIDTH, FAN_FALL, GUST, burnRoughness, plumeFragment, plumeVertex } from '../src/render/MotorPlume.js';

test('plume shape follows the throttle: idle is short and dim, full burn long and hot', () => {
  let prev = plumeShape(0);
  assert.ok(prev.length > 0.05 && prev.length < 0.25);
  assert.ok(prev.core < 0.3 && prev.wide < 0.3, 'an idle torch is a dim flicker');
  for (let th = 0.05; th <= 1.0001; th += 0.05) {
    const s = plumeShape(th);
    for (const k of ['length', 'width', 'core', 'wide']) assert.ok(s[k] > prev[k], `${k} grows with throttle`);
    prev = s;
  }
  const full = plumeShape(1);
  for (const k of ['length', 'width', 'core', 'wide']) assert.ok(Math.abs(full[k] - 1) < 1e-9, `${k} is 1 at full burn`);
  // clamped outside 0..1, same value every call (pure)
  assert.deepEqual(plumeShape(3), plumeShape(1));
  assert.deepEqual(plumeShape(-1), plumeShape(0));
});

test('a drive cluster keeps one plume worth of light', () => {
  assert.deepEqual(clusterLevels(1), { core: 1, wide: 1 });
  for (const n of [2, 3, 4, 6, 8]) {
    const k = clusterLevels(n);
    // all the wide layers of the cluster overlap: their sum stays near one
    // plume, and never reaches the bloom threshold (~1.35) on its own
    assert.ok(n * k.wide * TORCH_LEVELS.sheath < 1.35, `sheath of ${n} bells stays under bloom`);
    assert.ok(n * k.wide >= 1, 'more bells never get dimmer as a whole');
    assert.ok(k.core < 1 && k.core >= 1 / n);
  }
  // only the light in the bells is meant to cross the bloom threshold:
  // a core over it along its whole length was a white bar
  assert.ok(TORCH_LEVELS.flare > 1.35);
  assert.ok(TORCH_LEVELS.core <= 1.35 && TORCH_LEVELS.sheath < 1 && TORCH_LEVELS.halo < 0.3);
  assert.ok(BODY_LEVELS.core + BODY_LEVELS.sheath + BODY_LEVELS.halo < 1.35, 'the merged body alone never blooms');
});

test('torch shader keeps the renderer contracts', () => {
  const src = readFileSync(new URL('../src/render/Torch.js', import.meta.url), 'utf8');
  for (const chunk of ['<common>', '<logdepthbuf_pars_vertex>', '<logdepthbuf_vertex>', '<logdepthbuf_pars_fragment>', '<logdepthbuf_fragment>']) {
    assert.ok(src.includes(`#include ${chunk}`), chunk);
  }
  // battle time never reaches the shader: uTime is the wall-clock turbulence
  // scroll only, and the cough is a pure function of the time passed in
  assert.equal(torchCough(12.34), torchCough(12.34));
  assert.ok(!/uBattle|currentTime/.test(src));
});

// ---------------------------------------------------------------------------
// Gun classes: tracer / muzzle looks and the light pop
// ---------------------------------------------------------------------------
import { shotClass, GUN_CLASSES } from '../src/render/WeaponTimeline.js';
import { thrown } from '../src/render/LaunchFX.js';
import { SLUG_LOOK, MUZZLE_LOOK, MUZZLE_CHARGE_MAX, muzzlePop, muzzleCharge, barrelHeat, muzzleEnd, plasmaPuff, POP_LIGHTS } from '../src/render/GunLooks.js';

test('gun class comes from the weapon name and defaults to battery', () => {
  assert.equal(shotClass({ weapon_name: 'Coilgun Battery Mk3' }), 0);
  assert.equal(shotClass({ weapon_name: 'Light Coilgun Battery Mk3' }), 0);
  assert.equal(shotClass({ weapon_name: 'Heavy Coilgun Battery Mk3' }), 1);
  assert.equal(shotClass({ weapon_name: 'Spinal Coiler Mk3' }), 2);
  assert.equal(shotClass({ weapon_name: 'Heavy Siege Coiler Mk3' }), 3);
  assert.equal(shotClass({}), 0);
  assert.equal(shotClass(undefined), 0);
  assert.equal(GUN_CLASSES.length, 4);
});

test('bigger guns throw bigger tracers and flashes; the pop is a pure envelope', () => {
  assert.equal(SLUG_LOOK.length, 4);
  assert.equal(MUZZLE_LOOK.length, 4);
  for (let c = 1; c < 4; c++) {
    for (const k of ['width', 'length', 'gain', 'head', 'headPx']) assert.ok(SLUG_LOOK[c][k] > SLUG_LOOK[c - 1][k], `slug ${k}`);
    for (const k of ['size', 'jetLife', 'puffs', 'cloudLife', 'sparks', 'light', 'reach', 'charge']) {
      assert.ok(MUZZLE_LOOK[c][k] > MUZZLE_LOOK[c - 1][k], `muzzle ${k}`);
    }
    assert.ok(MUZZLE_LOOK[c].size * MUZZLE_LOOK[c].jet > MUZZLE_LOOK[c - 1].size * MUZZLE_LOOK[c - 1].jet);
    assert.ok(barrelHeat(0.8, c) > barrelHeat(0.8, c - 1), 'the bigger barrel holds its heat longer');
    assert.ok(muzzleEnd[c] >= muzzleEnd[c - 1]);
    assert.ok(MUZZLE_LOOK[c].vents >= MUZZLE_LOOK[c - 1].vents);
  }
  assert.ok(MUZZLE_CHARGE_MAX >= MUZZLE_LOOK[3].charge);
  // pre-fire coil charge ramps quadratically into t=0 and is 0 outside [-charge, 0)
  assert.equal(muzzleCharge(-0.25, 0.2), 0);
  assert.equal(muzzleCharge(0, 0.2), 0);
  assert.equal(muzzleCharge(0.05, 0.2), 0);
  assert.ok(muzzleCharge(-0.02, 0.2) > muzzleCharge(-0.1, 0.2));
  assert.ok(muzzleCharge(-0.1, 0.2) > 0 && muzzleCharge(-0.001, 0.2) < 1);
  // what a launch throws off leaves fast, slows down and arrives; the metal only cools
  assert.equal(thrown(0), 0);
  assert.ok(thrown(0.4) - thrown(0.2) < thrown(0.2) && thrown(0.4) > thrown(0.2));
  assert.equal(thrown(1), 1);
  assert.equal(thrown(5), 1);
  for (let c = 0; c < 4; c++) {
    assert.equal(barrelHeat(-0.1, c), 0);
    assert.equal(barrelHeat(0, c), 1);
    assert.ok(barrelHeat(0.3, c) > barrelHeat(0.6, c));
    assert.equal(barrelHeat(muzzleEnd[c], c), 0, 'no glow left when the shot stops being drawn');
  }
  // battery fire keeps the pass-4 tracer width and level
  assert.equal(SLUG_LOOK[0].width, 0.045);
  assert.equal(SLUG_LOOK[0].gain, 1);
  assert.ok(POP_LIGHTS <= 2, 'pops leave half of the 4-light reserve to detonations');
  assert.equal(muzzlePop(0, 0.3), 1);
  assert.equal(muzzlePop(0.3, 0.3), 0);
  assert.equal(muzzlePop(-1, 0.3), 0);
  let prev = 1;
  for (let a = 0.02; a < 0.3; a += 0.02) { const v = muzzlePop(a, 0.3); assert.ok(v < prev && v >= 0); prev = v; }
  assert.equal(muzzlePop(0.1, 0.3), muzzlePop(0.1, 0.3));
});

test('the plasma a gun lets go flies free: it never slows down, only opens up, dims and cools', () => {
  for (const look of MUZZLE_LOOK) {
    for (const u of [0, 0.5, 1]) {
      const a = plasmaPuff(u, 0.1, look, {}), b = plasmaPuff(u, 0.2, look, {}), c = plasmaPuff(u, 0.3, look, {});
      for (const k of ['along', 'radius']) {
        assert.ok(b[k] > a[k]);
        assert.ok(Math.abs((c[k] - b[k]) - (b[k] - a[k])) < 1e-9, `${k}: the same step every time, there is no air`);
      }
      assert.ok(a.gain > b.gain && b.gain > c.gain && a.cool < b.cool && b.cool < c.cool);
      assert.equal(plasmaPuff(u, look.cloudLife + 1e-6, look, {}).gain, 0);
      assert.equal(plasmaPuff(u, -0.01, look, {}).gain, 0, 'nothing before the shot');
      assert.ok(plasmaPuff(u, 50, look, {}).cool < 1, 'stays inside its shader kind');
    }
    const slow = plasmaPuff(0, 0.4, look, {}), fast = plasmaPuff(1, 0.4, look, {});
    assert.ok(fast.along > 5 * slow.along && fast.gain < slow.gain, 'the fast part is gone first');
  }
});

test('the plume is a rigid lance: no sweep, no breathing, streaks fast enough that none can be followed', () => {
  const src = readFileSync(new URL('../src/render/Torch.js', import.meta.url), 'utf8');
  // a 10,000 km/s exhaust shows no lag when the hull turns: no bend of the centreline
  assert.ok(!/uBend|plumeSweep/.test(src), 'no swept centreline');
  // nothing in the jet moves at "particle" speed: no pressure pulses, no length breathing
  assert.ok(!/pulse|breathe|uTime/.test(src), 'no slow pulses or breathing');
  // the streaks scroll several texture tiles per second (a fbm feature is
  // ~1/8 tile: over half its own length per 60 Hz frame), at incommensurate
  // rates; chemical vents (wrecks) keep slow gas
  const [a, b] = FLOW_RATE.fusion;
  assert.ok(a / 60 > 0.5 / 8 && b / 60 > 0.5 / 8, 'fusion streaks outrun the eye');
  assert.ok(Math.abs(b / a - Math.round(b / a)) > 0.2, 'incommensurate octaves');
  assert.ok(FLOW_RATE.chemical[0] < 1 && FLOW_RATE.chemical[1] < 1);
  // phases wrap on the CPU: a long session never loses float precision in the shader
  const ph = flowPhase(86400.123, FLOW_RATE.fusion);
  assert.ok(ph.every(x => x >= 0 && x < 1));
  assert.deepEqual(flowPhase(-3.3, [1, 1]).map(x => Math.round(x * 1e6) / 1e6), [0.7, 0.7]);
});

test('interpolated ship state carries the recorded turn rate, or null on old recordings', () => {
  const ship = (extra) => ({ pos: [0, 0, 0], vel: [0, 0, 0], fwd: [0, 0, 1], thrust: 1, ...extra });
  const traced = Interpolator.interpolateShips(
    { t: 0, ships: { a: ship({ omega: [0, 0.01, 0] }) } },
    { t: 1, ships: { a: ship({ omega: [0, 0.04, 0] }) } }, 0.5);
  assert.ok(Math.abs(traced.a.omega[1] - 0.025) < 1e-12 && traced.a.omega[0] === 0, 'continuous across frames');
  const old = Interpolator.interpolateShips({ t: 0, ships: { a: ship() } }, { t: 1, ships: { a: ship() } }, 0.5);
  assert.equal(old.a.omega, null);
});

test('plume axes are parallel to the thrust axis: no cant on any bell', () => {
  const src = readFileSync(new URL('../src/SceneManager.js', import.meta.url), 'utf8');
  const i = src.indexOf('createTorch({ radius: plumeR');
  assert.ok(i > 0);
  const block = src.slice(i, src.indexOf('torches.push(torch)', i));
  assert.ok(block.includes('torch.group.position.set('), 'bells are placed');
  assert.ok(!/torch\.group\.(rotation|quaternion|lookAt)/.test(block), 'and never rotated off the drive axis');
});

// ---------------------------------------------------------------------------
// One drive, one draw
// ---------------------------------------------------------------------------
function cluster(n, opts = {}) {
  const ship = new THREE.Group(), torches = [];
  for (let i = 0; i < n; i++) {
    const t = createTorch({ radius: 0.5, length: 12, cluster: n, phase: (i * 0.37) % 1, host: torches[0], ...opts });
    const a = 2 * Math.PI * i / n;
    t.group.position.set(n > 1 ? Math.cos(a) : 0, n > 1 ? Math.sin(a) : 0, -4);
    ship.add(t.group);
    torches.push(t);
  }
  return { ship, torches };
}
const attrs = (d) => ['aGeo', 'aGas', 'aLight', 'aState'].map(k => [...d[k].array]);

test('all the bells of a drive share one draw, plus one merged body', () => {
  for (const n of [1, 2, 6, 8]) {
    const { ship, torches } = cluster(n);
    let meshes = 0;
    ship.traverse(o => { if (o.isMesh) meshes++; });
    assert.equal(meshes, 1, `${n} bells: one draw call`);
    for (const t of torches) assert.equal(t.draw, torches[0].draw);
    assert.equal(torches[0].draw.mesh.geometry.instanceCount, n > 1 ? n + 1 : 1);
    torches[0].dispose();
  }
});

test('the draw survives any mix of dark and burning bells, and goes when all are dark', () => {
  const { torches } = cluster(6);
  const health = [];
  for (let i = 0; i < 6; i++) health.push({ ...damagedNozzle(40, i, 6, 7) });
  assert.ok(health.some(h => h.level === 0) && health.some(h => h.level > 0));
  torches.forEach((t, i) => t.update(health[i].level, 0, health[i].sputter, 5));
  const d = torches[0].draw;
  assert.equal(torches[0].group.visible, true, 'the first bell carries the draw even if it is dark');
  torches.forEach((t, i) => assert.equal(d.aGeo.array[i * 4 + 3] > 0, health[i].level > 0));
  // dead bells take their share out of the merged body too
  torches.forEach((t, i) => t.update(health[i].level > 0 ? 1 : 0, 0));
  const part = torches[0].profile().body.I[1];
  torches.forEach(t => t.update(1, 0));
  assert.ok(torches[0].profile().body.I[1] > part * 1.2);
  torches.forEach(t => t.update(0, 0));
  assert.equal(torches[0].group.visible, false);
  assert.equal(torches[0].profile().body, null);
  torches[0].dispose();
});

test('a drive is a pure function of throttle, battle time and events: any detour leads back to the same numbers', () => {
  const { torches } = cluster(4);
  const look = (thr, sputter, t, surge, ember) => {
    torches.forEach(q => q.update(thr, 3, sputter, t, surge, ember));
    return JSON.stringify([attrs(torches[0].draw), torches[0].profile()]);
  };
  const states = [[1, 0, 10, 0, 0], [1, 0, 10, 0.8, 0], [0.4, 0.7, 11.3, 0, 0], [0, 0, 12, 0, 0.5], [0, 0, 13, 0, 0], [0.1, 0, 14, 0, 0]];
  const first = states.map(s => look(...s));
  for (const i of [3, 0, 5, 2, 4, 1, 1, 0]) assert.equal(look(...states[i]), first[i], `state ${i}`);
  assert.ok(!first.join().includes('null,null') && attrs(torches[0].draw).flat().every(Number.isFinite));
  torches[0].dispose();
});

test('cutoff: the plume is gone on the step, only the light in the bell fades', () => {
  assert.equal(plumeAfterglow(1, 0, -0.01), 0);
  assert.equal(plumeAfterglow(0.2, 0.8, 0.1), 0, 'no afterglow while burning');
  assert.equal(plumeAfterglow(1, 0.1, 0.1), 0, 'throttled down, not cut');
  assert.equal(plumeAfterglow(undefined, 0, undefined), 0, 'old recordings');
  let prev = 1.0001;
  for (let a = 0; a < 2; a += 0.05) { const v = plumeAfterglow(1, 0, a); assert.ok(v < prev && v >= 0); prev = v; }
  assert.ok(plumeAfterglow(1, 0, 4 * AFTERGLOW_S) < 0.02);
  // an ember is light inside the bell: no plume, no merged body
  const { torches } = cluster(2);
  torches.forEach(t => t.update(0, 0, 0, 0, 0, PILOT_LEVEL));
  const p = torches[0].profile();
  assert.equal(p.len, 0);
  assert.equal(p.body, null);
  assert.ok(p.glow > 0 && p.I.every(v => v === 0));
  assert.ok(torches[0].draw.aGeo.array[3] < 4 * torches[0].mouth, 'nothing reaches out of the bell');
  torches[0].dispose();
});

test('ignition is one flash, spent within a second, and the whole lance is there on the step', () => {
  const { torches } = cluster(3);
  const at = (age) => {
    torches.forEach(t => t.update(1, 0, 0, age, plumeIgnition(0, 1, age)));
    return torches[0].profile();
  };
  const a = at(0.02), b = at(0.2), c = at(0.9);
  assert.ok(a.glow > 1.5 * c.glow && a.I[0] > b.I[0] && b.I[0] > c.I[0]);
  // nothing creeps or runs outward: a 10,000 km/s front is gone before a frame is over
  for (const p of [a, b]) {
    assert.equal(p.len, c.len); assert.equal(p.lam, c.lam); assert.equal(p.body.len, c.body.len);
  }
  torches[0].dispose();
});

test('vacuum: no engine in the viewer draws shock diamonds', () => {
  // a jet is only pinched into cells where an atmosphere pushes back
  for (const file of ['Torch', 'FleetHull', 'MotorPlume', 'DriveJet']) {
    const src = readFileSync(new URL(`../src/render/${file}.js`, import.meta.url), 'utf8');
    const shader = [...src.matchAll(/`([^`]*)`/g)].map(m => m[1]).join('\n').replace(/\/\/.*/g, '');
    assert.ok(!/shock|knot|bead|lozenge/i.test(shader), `${file}: a shock train`);
    assert.ok(!/cos\([^)]*\bx\b/.test(shader), `${file}: a wave along the axis`);
  }
  // the torpedo's fan: every streamline only fades on its way out, the axis is
  // brightest, and the far strip and the volume share one definition
  const side = (u, s) => FAN_WIDTH.map((w, i) => Math.exp(-(u * u) / (w * w)) * s ** -FAN_FALL[i]);
  for (const u of [0, 0.2, 0.5, 0.8]) for (let s = 1; s < 60; s *= 1.2) {
    side(u, s * 1.2).forEach((v, i) => assert.ok(v < side(u, s)[i]));
    side(u + 0.1, s).forEach((v, i) => assert.ok(v < side(u, s)[i]));
  }
  // far wider than any fusion lance, which lies inside the engine's 3 degree core
  assert.ok(FAN > 8 * Math.tan(3 * Math.PI / 180));
});

test('a torpedo\'s exhaust is alive: gusts fly out along straight streamlines, never as rings', () => {
  // the whole flame flickers a little, never on a beat, the same after a seek
  const at = (t, s = 0.3) => burnRoughness(t, s);
  const run = Array.from({ length: 2000 }, (_, i) => at(i / 60));
  assert.ok(Math.min(...run) > 0.8 && Math.max(...run) < 1.2);
  assert.ok(Math.max(...run) - Math.min(...run) > 0.1, 'to be seen');
  assert.equal(at(412.37), at(412.37));
  assert.notEqual(at(5, 0.3), at(5, 0.31), 'no two motors in step');
  for (let i = 1; i < run.length; i++) assert.ok(Math.abs(run[i] - run[i - 1]) < 0.12, 'a flicker, not a strobe');
  // time enters by one road: the start of the pattern along the flight, moving out
  assert.equal(plumeVertex.match(/uTime/g).length, 2);
  assert.ok(!plumeFragment.includes('uTime'));
  assert.ok(GUST.speed > 0 && GUST.along > 0);
  assert.equal(plumeFragment.match(/texture2D\(/g).length, 1, 'one lookup a sample');
  const looks = [...plumeFragment.matchAll(/vec2\(dot\(q, vec2\(([-\d.]+), ([-\d.]+)\)\) \* [\d.]+ \+ vGust\.[xz], vGust\.[yw] \+ far/g)];
  assert.equal(looks.length, 2, 'across: the streamline only; along: the way flown only');
  const [a, b] = looks.map(m => [+m[1], +m[2]]);
  assert.ok(Math.abs(a[0] * b[1] - a[1] * b[0]) > 0.7, 'the two sheets cross: uneven from every side');
  // on the axis all streamlines look alike, so there the pattern must be gone
  assert.match(plumeFragment, /gust\) \* smoothstep\(0\.03, 0\.28, u\)/);
});

test('the stern light stands beside the plume on the camera\'s side, and on the axis when there is none', () => {
  const light = new THREE.PointLight();
  light.distance = 20;
  const t = createTorch({ radius: 0.5, length: 12, cluster: 1, phase: 0.2, light });
  const k = 0.02;
  t.group.scale.setScalar(k);
  t.update(1, 0);
  assert.ok(Math.abs(light.distance - 20 * k) < 1e-9, 'reach in drawn units');
  const place = (x, y, z) => { t.fitBounds(1, new THREE.Vector3(x, y, z)); return light.position.clone(); };
  const right = place(1, 0, 0.4), left = place(-1, 0, 0.4), bow = place(0, 0, 1);
  assert.ok(right.x > 0 && Math.abs(right.x + left.x) < 1e-12 && right.z < 0);
  assert.ok(Math.abs(bow.x) < 1e-12 && Math.abs(bow.y) < 1e-12, 'no side to prefer from dead ahead');
  assert.ok(place(1, 0, 0.4).distanceTo(right) < 1e-15, 'no memory');
  t.update(0, 0);
  assert.equal(light.intensity, 0);
  t.dispose();
});

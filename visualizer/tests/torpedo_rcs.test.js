import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { BattleLoader } from '../src/BattleLoader.js';
import { Projectiles } from '../src/render/Projectiles.js';
import { WeaponTimeline, torpedoPower, bellHeatAt } from '../src/render/WeaponTimeline.js';
import { TorpedoBodies } from '../src/render/WeaponBatches.js';
import {
  ENGINE, RCS_LAYOUT, PULSE, SLEW, LEGACY, JET_COUNT, jetLevels, slewProfile, buildTorpedoThrusters,
  attitudeAt, pulsesAt, makePulses, legacyTrim, tickAt, throttleAt
} from '../src/render/TorpedoRcs.js';

const near = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);
const V = (x, y, z) => ({ x, y, z });
const EX = V(1, 0, 0), EY = V(0, 1, 0), ZERO = V(0, 0, 0);
const phi = k => RCS_LAYOUT.phase + (k & 3) * Math.PI / 2;
const nozzle = k => V(Math.cos(phi(k)), Math.sin(phi(k)), 0);   // body = world here
const ringZ = k => RCS_LAYOUT.rings[k >> 2];

test('all eight visible RCS ports have open rims and recessed centres', () => {
  const bodies = new TorpedoBodies(new THREE.Scene(), 1);
  const ray = new THREE.Raycaster();
  for (let k = 0; k < JET_COUNT; k++) {
    const n = new THREE.Vector3().copy(nozzle(k));
    const radiusAt = offset => {
      ray.ray.origin.copy(n).multiplyScalar(0.3).setZ(ringZ(k) + offset);
      ray.ray.direction.copy(n).negate();
      const [hit] = ray.intersectObject(bodies.skin, false);
      assert.ok(hit, `missing surface on port ${k}`);
      return hit.point.dot(n);
    };
    near(radiusAt(0.014), RCS_LAYOUT.radius);
    assert.ok(radiusAt(0.001) < RCS_LAYOUT.radius - 0.01, `capped port ${k}`);
  }
  bodies.dispose();
});

/** Net force and torque (about the origin) of jet levels on a +Z-nosed body. */
function wrench(levels) {
  const F = [0, 0, 0], T = [0, 0, 0];
  for (let k = 0; k < JET_COUNT; k++) {
    const n = nozzle(k), l = levels[k];
    const f = [-n.x * l, -n.y * l, 0];                 // thrust opposes the exhaust
    const r = [n.x * RCS_LAYOUT.radius, n.y * RCS_LAYOUT.radius, ringZ(k)];
    F[0] += f[0]; F[1] += f[1];
    T[0] += r[1] * f[2] - r[2] * f[1];
    T[1] += r[2] * f[0] - r[0] * f[2];
    T[2] += r[0] * f[1] - r[1] * f[0];
  }
  return { F, T };
}

test('a translation trim fires the quads facing away from the thrust, on both rings', () => {
  const out = new Float32Array(JET_COUNT);
  for (const [tx, ty] of [[1, 0], [0, -0.6], [0.3, 0.4], [-0.5, 0.2]]) {
    jetLevels(EX, EY, V(tx, ty, 0.8), ZERO, out);    // the along-nose part is ignored
    const { F } = wrench(out);
    near(F[0] / 2, tx); near(F[1] / 2, ty);           // each ring delivers exactly T_lat
    for (let k = 0; k < JET_COUNT; k++) {
      const n = nozzle(k);
      if (n.x * tx + n.y * ty >= 0) assert.equal(out[k], 0, `jet ${k} exhausts along the thrust`);
      assert.equal(out[k], out[(k + 4) % 8], 'rings fire alike: no torque couple');
    }
  }
  jetLevels(EX, EY, V(0, 0, 1), ZERO, out);
  assert.deepEqual(Array.from(out), Array(8).fill(0), 'no radial quad can push along the nose');
});

test('an attitude couple turns the nose toward the push with no net force', () => {
  const out = new Float32Array(JET_COUNT);
  jetLevels(EX, EY, ZERO, V(1, 0, 0), out);
  const { F, T } = wrench(out);
  near(F[0], 0); near(F[1], 0);
  assert.ok(T[1] > 0, 'torque about +Y swings +Z toward +X');
  near(T[0], 0);
  // forward quads exhaust away from the push, aft quads toward it
  for (let k = 0; k < JET_COUNT; k++) {
    if (!(out[k] > 0)) continue;
    assert.ok(k < 4 ? nozzle(k).x > 0 : nozzle(k).x < 0, `jet ${k}`);
  }
  // body axes are honoured: a rolled body picks different quads, same wrench
  const c = Math.cos(0.7), s = Math.sin(0.7);
  jetLevels(V(c, s, 0), V(-s, c, 0), ZERO, V(1, 0, 0), out);
  assert.ok(out.some(l => l > 0));
});

test('slew profile: accelerate, coast, brake; continuous and monotone', () => {
  for (const a of [0.12, 0.25, 0.5]) {
    assert.equal(slewProfile(0, a), 0); assert.equal(slewProfile(1, a), 1);
    near(slewProfile(0.5, a), 0.5);
    let prev = 0;
    for (let f = 0.001; f < 1; f += 0.001) {
      const v = slewProfile(f, a);
      assert.ok(v >= prev - 1e-12 && v - prev < 0.004, `a=${a} f=${f}`);
      prev = v;
    }
    near(slewProfile(a, a), slewProfile(a + 1e-9, a), 1e-6);
  }
});

/** Telemetry samples: ticks ending at t = 1..n, 1 s apart. */
function tele(rows) {
  return rows.map((r, i) => ({ t: i + 1, los: r.los, state: {
    pos: [i * 1000, 0, 0], vel: [1000, 0, 0], dv_remaining: 10 - i * 0.1, disabled: !!r.disabled,
    thr: r.thr ?? 0, ...(r.fwd ? { fwd: r.fwd } : {}), ...(r.rcs ? { rcs: r.rcs } : {})
  } }));
}

test('the nose is on each burn axis by its tick start, tracks the seeker when cold, holds when blind', () => {
  const samples = tele([
    { thr: 1, fwd: [1, 0, 0] },                  // tick 1: t 0..1
    { thr: 1, fwd: [1, 0, 0], los: [0, 1, 0] },  // tick 2
    { thr: 0 },                                  // tick 3 cold: seeker LOS at its start (+Y)
    { thr: 0.5, fwd: [0, 0, 1] },                // tick 4 lit along +Z
    { thr: 0, disabled: true, los: [0, -1, 0] }, // tick 5: seeker dead -> hold
    { thr: 0, disabled: true }
  ]);
  const th = buildTorpedoThrusters(samples);
  assert.ok(th.tele);
  const n = t => { const o = attitudeAt(th, t, V(0, 0, 0)); return [o.x, o.y, o.z].map(v => Math.round(v * 1e6) / 1e6); };
  assert.deepEqual(n(0), [1, 0, 0]);
  assert.deepEqual(n(1), [1, 0, 0]);   // start of tick 2
  assert.deepEqual(n(2), [0, 1, 0]);   // start of tick 3: looking down the LOS
  assert.deepEqual(n(3), [0, 0, 1]);   // start of tick 4: on the burn axis
  assert.deepEqual(n(4.5), [0, 0, 1]); // blind: holds
  assert.deepEqual(n(9), [0, 0, 1]);
  const mid = attitudeAt(th, 1.5, V(0, 0, 0));
  near(Math.hypot(mid.x, mid.y, mid.z), 1);
  near(mid.x, Math.SQRT1_2); near(mid.y, Math.SQRT1_2);   // symmetric profile: halfway at mid-tick
  assert.equal(tickAt(th, 3.2), 3); assert.equal(throttleAt(th, 3.2), 0.5);   // samples[3] closes 3..4
  assert.equal(tickAt(th, -1), 0); assert.equal(tickAt(th, 6), -1);
});

test('attitude couples: spin-up then brake, full RCS when cold, gimbal-assisted when lit', () => {
  const th = buildTorpedoThrusters(tele([
    { thr: 0, los: [1, 0, 0] }, { thr: 0, los: [0, 1, 0] }, { thr: 0 }, { thr: 1, fwd: [0, 1, 0] }, { thr: 1, fwd: [0, 0, 1] }, { thr: 1, fwd: [0, 0, 1] }
  ]));
  // Ticks 2-3 are cold: the seeker's line of sight swings +X -> +Y during
  // tick 2 (1..2 s) and the RCS alone turns the body after it.
  const list = makePulses(), gim = { x: 0, y: 0, z: 0, angle: 0 };
  pulsesAt(th, 1.05, 0, list, gim);
  const spin = Array.from({ length: list.count }, (_, k) => list[k]).find(p => p.push.y > 0.99);
  assert.ok(spin, 'spin-up pushes the nose toward the new attitude');
  assert.equal(spin.level, 1); assert.equal(spin.start, 1);
  assert.equal(gim.angle, 0, 'no gimbal with the engine cold');
  pulsesAt(th, 1.98, 0, list, gim);
  const brake = Array.from({ length: list.count }, (_, k) => list[k]).find(p => p.push.x > 0.99);
  assert.ok(brake, 'brake pushes back toward the old attitude');
  // Tick 4 (lit, +Y -> +Z): smaller RCS share, gimbal deflects toward the slew.
  pulsesAt(th, 3.05, 0, list, gim);
  const lit = Array.from({ length: list.count }, (_, k) => list[k]).find(p => p.push.z > 0.99);
  assert.ok(lit && lit.level > 0 && lit.level <= SLEW.litLevel + 1e-6);
  assert.ok(gim.angle > 0 && gim.angle <= SLEW.gimbalMax && gim.z > 0.99);
  // A steady attitude fires nothing.
  pulsesAt(th, 4.6, 0, list, gim);
  assert.equal(list.count, 0);
});

test('translation trims pulse at the recorded throttle and puffs outlive the tick briefly', () => {
  const th = buildTorpedoThrusters(tele([
    { thr: 1, fwd: [1, 0, 0] }, { thr: 0, rcs: [0, 0.5, 0] }, { thr: 0 }
  ]));
  const list = makePulses();
  const at = t => { pulsesAt(th, t, 0.05, list, null); return Array.from({ length: list.count }, (_, k) => list[k]); };
  assert.equal(at(0.9).length, 0, 'nothing before the trim tick');
  const firing = at(1.1);
  assert.equal(firing.length, 1);
  const p = firing[0];
  near(p.start, 1.05); near(p.end, 1.05 + 0.5 * PULSE.period);
  near(p.thrust.y, 1); near(p.level, 0.55 + 0.45 * 0.5);
  assert.ok(at(1.2).length >= 1);
  assert.ok(at(2 + PULSE.puffLife * 0.5).length >= 1, 'the last puff is still drifting');
  assert.equal(at(2 + PULSE.puffLife + 0.01).length, 0);
  // Duty cycle: on for tau of each period across the tick
  let on = 0;
  for (let t = 1.0005; t < 2; t += 0.001) if (at(t).some(q => t < q.end && t >= q.start)) on += 0.001;
  near(on, 0.5, 0.02);   // five 0.1 s openings, one per 0.2 s period
});

test('old recordings: a trim only where velocity turned with the main engine cold', () => {
  const out = new Float32Array(3);
  const a = { vel: [1000, 0, 0], dv_remaining: 8 };
  // 3 m/s^2 sideways plus 2 m/s^2 along track, 0.01 km/s of fuel: an RCS trim
  assert.ok(legacyTrim(a, { vel: [1002, 3, 0], dv_remaining: 7.99 }, 1, out, 0));
  near(out[1], 3 / LEGACY.refAccel, 0.01); near(out[0], 0, 0.02); near(out[2], 0);
  // the same turn while burning hard is the gimbaled main engine
  assert.equal(legacyTrim(a, { vel: [1100, 3, 0], dv_remaining: 7.6 }, 1, out, 0), false);
  // rounding noise and dead seekers fire nothing
  assert.equal(legacyTrim(a, { vel: [1000, 0.2, 0.1], dv_remaining: 8 }, 1, out, 0), false);
  assert.equal(legacyTrim({ ...a, disabled: true }, { vel: [1000, 3, 0], dv_remaining: 8 }, 1, out, 0), false);
  // a legacy track has no attitude keys: its nose stays on the velocity
  const th = buildTorpedoThrusters([{ t: 1, state: a }, { t: 2, state: { vel: [1000, 5, 0], dv_remaining: 8 } }]);
  assert.equal(th.tele, false);
  near(th.rcs[4], 5 / LEGACY.refAccel, 1e-4);
});

test('telemetry decides the plume: RCS fuel use alone never lights the main engine', () => {
  const a = { dv_remaining: 5.32 }, b = { dv_remaining: 5.31 };
  assert.equal(torpedoPower(a, { ...b, thr: 0, rcs: [0, 0.1, 0] }, 1, 300000, 12000), 0);
  assert.equal(torpedoPower(a, { ...a, thr: 0.4 }, 1, 300000, 12000), 0.42);
  assert.equal(torpedoPower(a, { ...b, thr: 1 }, 1, 30000, 12000), 1);
});

// ---------------------------------------------------------------------------
// Renderer: instanced, deterministic on battle time
// ---------------------------------------------------------------------------
const torp = (t, extra) => ({ id: 'torp', pos: [t * 5000, 0, 0], vel: [5000, 0, 0], source: 'alpha', target: 'beta',
  dv_remaining: 10 - t * 0.2, disabled: false, ...extra });
function recording() {
  const loader = new BattleLoader();
  const ship = { pos: [60000, 0, 0], vel: [0, 0, 0], fwd: [-1, 0, 0] };
  const alpha = { pos: [0, 0, 0], vel: [0, 0, 0], fwd: [1, 0, 0] };
  const rows = [
    { thr: 1, fwd: [1, 0, 0] }, { thr: 1, fwd: [0.8, 0.6, 0] }, { thr: 0, rcs: [0, 0, 0.7] },
    { thr: 0 }, { thr: 0.3, fwd: [1, 0, 0] }, { thr: 1, fwd: [1, 0, 0] }
  ];
  loader.simTrace = [{ t: 0, ships: { alpha, beta: ship } }, ...rows.map((r, i) => ({
    t: i + 1, ships: { alpha, beta: ship }, torpedoes: [torp(i + 1, r)]
  })), { t: 8, ships: { alpha, beta: ship } }];
  loader.events = [{ timestamp: 0, event_type: 'torpedo_launched', ship_id: 'alpha', data: { torpedo_id: 'torp' } }];
  loader.buildProjectileHitMap(); loader.buildLastProjectileStates();
  loader.buildTorpedoTimeline(); loader.buildPDBeamSegments();
  return loader;
}
function renderer(camX) {
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera();
  camera.position.set(camX, 0, 4);
  const ships = new Map();
  for (const id of ['alpha', 'beta']) {
    const obj = new THREE.Group(); obj.position.set(id === 'alpha' ? 0 : 60, 0, 0);
    obj.userData = { size: { length: 8, width: 2 }, shipType: 'destroyer' };
    ships.set(id, obj); scene.add(obj);
  }
  return new Projectiles({ scene, camera, ships });
}
function kinds(batch, kind) {
  const style = batch.geometry.attributes.aStyle.array, out = [];
  for (let i = 0; i < batch.count; i++) if (Math.round(style[4 * i + 2]) === kind) out.push(i);
  return out;
}
function snapshot(fx) {
  const r = [];
  for (const batch of [fx.ribbons, fx.plumes, fx.flashes]) {
    r.push(batch.count);
    for (const key of Object.keys(batch.fields)) {
      const a = batch.geometry.attributes[key];
      r.push(Array.from(a.array.subarray(0, batch.count * a.itemSize)));
    }
  }
  for (const m of [fx.bodies.mesh, fx.bodies.bell]) r.push(m.count, Array.from(m.instanceMatrix.array.subarray(0, m.count * 16)));
  const { aScorchA, aScorchB } = fx.bodies.geometry.attributes;
  for (const a of [fx.bodies.bellGeometry.attributes.aBellState, aScorchA, aScorchB]) {
    r.push(Array.from(a.array.subarray(0, fx.bodies.mesh.count * a.itemSize)));
  }
  return r;
}

test('bell colour follows recorded main burns and cools between them, even on a seek', () => {
  const track = new WeaponTimeline(recording()).torpedoes.get('torp');
  const heat = time => bellHeatAt(track, time);
  assert.equal(heat(0), 0);
  assert.ok(0 < heat(0.25) && heat(0.25) < heat(2));
  assert.ok(heat(2) > heat(3) && heat(3) > heat(4), 'RCS only and then coasting');
  assert.ok(heat(4) < heat(4.8));
  assert.ok(heat(6) > heat(7));
  const early = new WeaponTimeline(recording()).torpedoes.get('torp');
  early.disabledAt = 0.5;
  assert.ok(bellHeatAt(early, 0.5) > bellHeatAt(early, 1.5));
  assert.equal(bellHeatAt(early, 0.2), heat(0.2));
});

test('hot metal and contact marks survive instance growth and reset on reuse', () => {
  const bodies = new TorpedoBodies(new THREE.Scene(), 1);
  const p = new THREE.Vector3(), q = new THREE.Quaternion();
  try {
    bodies.add(p, q, 0, 0, 1, 0.5, 1);
    assert.ok(bodies.scorch(0, new THREE.Vector3(0, 0, -1), 1, new THREE.Vector3()));
    bodies.add(p, q);
    const { aScorchA } = bodies.geometry.attributes;
    const { aBellState } = bodies.bellGeometry.attributes;
    assert.equal(aScorchA.getW(0), 1);
    assert.equal(aScorchA.getW(1), 0);
    assert.equal(aBellState.getX(0), 0.5);
    assert.equal(aBellState.getY(0), 1);
    assert.equal(aBellState.getX(1), 0);
    bodies.begin();
    bodies.add(p, q);
    assert.equal(aScorchA.getW(0), 0);
    assert.equal(aBellState.getX(0), 0);
  } finally { bodies.dispose(); }
});

test('a laser mark stays on the skin, cooling in place after the beam ends', () => {
  const loader = recording(), fx = renderer(6);
  loader.pdBeamSegments = [{ key: 'a', start: 0.2, end: 0.5, shipId: 'beta', targetId: 'torp', targetType: 'torpedo' }];
  const mark = time => {
    fx.update(loader, time);
    return Array.from(fx.bodies.geometry.attributes.aScorchA.array.slice(0, 4));
  };
  try {
    assert.equal(mark(0.1)[3], 0);
    const hot = mark(1.4);
    assert.ok(hot[3] > 0.8);
    assert.equal(kinds(fx.flashes, 6).length, 1, 'only the emitter has a glint');
    assert.equal(kinds(fx.flashes, 2).length, 0);
    const warm = mark(1.55), cool = mark(2.5);
    assert.ok(warm[3] > cool[3] && cool[3] > 0);
    assert.deepEqual(warm.slice(0, 3), cool.slice(0, 3));
    assert.equal(mark(4.6)[3], 0);
    assert.deepEqual(mark(2.5), cool);
    assert.deepEqual(mark(1.4), hot);
  } finally { fx.dispose(); }
});

test('RCS jets point away from the recorded trim and appear only while it fires', () => {
  const loader = recording(), fx = renderer(15);
  try {
    fx.update(loader, 2.3);   // tick 3: engine cold, rcs +Z at 0.7
    const tr = fx.timeline.torpedoes.get('torp');
    assert.ok(tr.thrusters.tele);
    const jets = kinds(fx.ribbons, 7);
    assert.ok(jets.length > 0, 'trim jets drawn');
    assert.equal(kinds(fx.ribbons, 3).length, 0, 'main engine cold: no plume');
    assert.equal(fx.plumes.count, 0);
    const from = fx.ribbons.geometry.attributes.aFrom.array, to = fx.ribbons.geometry.attributes.aTo.array;
    for (const i of jets) assert.ok(to[3 * i + 2] - from[3 * i + 2] < 0, 'exhaust leaves opposite the +Z thrust');
    fx.update(loader, 3.5);   // tick 4: cold, no trim, steady attitude
    assert.equal(kinds(fx.ribbons, 7).length, 0);
    fx.update(loader, 4.5);   // tick 5: lit at 30%
    assert.equal(fx.plumes.count, 1);
    assert.equal(kinds(fx.ribbons, 3).length, 0, 'no strip over the resolved volume');
    // gone at fleet range
    const far = renderer(15); far.manager.camera.position.set(15, 0, 4000);
    far.update(loader, 2.3);
    assert.equal(kinds(far.ribbons, 7).length, 0);
    assert.equal(kinds(far.flashes, 5).length, 0);
    far.update(loader, 4.5);
    assert.equal(far.plumes.count, 0);
    assert.equal(kinds(far.ribbons, 3).length, 1, 'subpixel burn keeps its fleet marker');
    far.dispose();
  } finally { fx.dispose(); }
});

test('torpedo thruster buffers match on direct seek, playback, backward seek and pause', () => {
  const loader = recording(), fx = renderer(15), direct = renderer(15);
  try {
    for (const t of [0.4, 1.02, 1.5, 2.13, 2.37, 3.08, 4.9, 6.2]) {
      direct.update(loader, t);
      const expected = snapshot(direct);
      for (let s = 0; s < t; s += 0.07) fx.update(loader, s);
      fx.update(loader, t);
      assert.deepEqual(snapshot(fx), expected, `playback at ${t}`);
      fx.update(loader, 7.5); fx.update(loader, t);
      assert.deepEqual(snapshot(fx), expected, `backward seek at ${t}`);
      for (const part of expected.flat(2)) assert.ok(Number.isFinite(part));
    }
    assert.equal(fx.manager.scene.children.filter(c => c.isLight).length, 0);
  } finally { fx.dispose(); direct.dispose(); }
});

test('the body follows the recorded thrust axis, not the velocity', () => {
  const loader = recording(), fx = renderer(15);
  try {
    fx.update(loader, 1.0);   // start of tick 2: nose on (0.8, 0.6, 0) while flying +X
    const m = new THREE.Matrix4().fromArray(fx.bodies.mesh.instanceMatrix.array, 0);
    const nose = new THREE.Vector3(0, 0, 1).transformDirection(m);
    near(nose.x, 0.8, 1e-5); near(nose.y, 0.6, 1e-5);
    assert.ok(new WeaponTimeline(loader).torpedoes.get('torp').thrusters.tele);
  } finally { fx.dispose(); }
});

test('terminal telemetry supersedes range estimates and never lights a cold tick', () => {
  assert.equal(torpedoPower({ dv_remaining: 3 }, { thr: 1, term: false }, 1, 100, 20000), 0.42);
  assert.equal(torpedoPower({ dv_remaining: 0 }, { thr: 0.01, term: true }, 1, Infinity, 0), 1);
  assert.equal(torpedoPower({ dv_remaining: 2 }, { thr: 0, term: true }, 1, 100, 20000), 0);
});

test('antipodal attitude keys keep a unit nose at the midpoint of the turn', () => {
  const th = buildTorpedoThrusters([1, -1].map((x, i) => ({ t: i + 1, state: { thr: 1, fwd: [x, 0, 0] } })));
  const mid = attitudeAt(th, 0.5, new THREE.Vector3());
  near(mid.x, 0);
  near(mid.length(), 1);
});

test('the plume snaps out past its length, settles, and always opens at the same angle from the bell', () => {
  const fx = renderer(6), loader = recording();
  const angles = [];
  try {
    const lengths = [0.02, 0.11, 0.3, 0.7, 4.5, 5.2].map(t => {
      fx.update(loader, t);
      assert.equal(fx.plumes.count, 1);
      const { aSize } = fx.plumes.geometry.attributes;
      const length = aSize.getX(0), radius = aSize.getZ(0);
      const bell = new THREE.Matrix4();
      fx.bodies.bell.getMatrixAt(0, bell);
      const exit = ENGINE.exitRadius * bell.getMaxScaleOnAxis();
      near(aSize.getY(0), exit);
      angles.push((radius - exit) / length);
      return length;
    });
    for (const angle of angles) near(angle, angles[0], 1e-4);
    assert.ok(lengths[0] < lengths[2], 'it starts short');
    assert.ok(lengths[1] > 1.1 * lengths[2] && lengths[1] < 1.4 * lengths[2], 'and overshoots once');
    near(lengths[2], lengths[3], 1e-5);
    assert.ok(lengths[4] < lengths[5]);
  } finally { fx.dispose(); }
});

test('a correcting burn starts at the animated bell and has no separate world-space wake', () => {
  const fx = renderer(6), loader = recording();
  for (const f of loader.simTrace) for (const p of f.torpedoes || []) p.term = f.t >= 5;
  try {
    fx.update(loader, 1.12);
    assert.equal(fx.plumes.count, 1);
    const bell = new THREE.Matrix4();
    fx.bodies.bell.getMatrixAt(0, bell);
    const from = new THREE.Vector3().fromBufferAttribute(fx.plumes.geometry.attributes.aFrom, 0);
    const axis = new THREE.Vector3().fromBufferAttribute(fx.plumes.geometry.attributes.aAxis, 0);
    const exit = new THREE.Vector3(0, 0, -ENGINE.bell).applyMatrix4(bell);
    const dir = new THREE.Vector3(0, 0, -1).transformDirection(bell);
    near(from.distanceTo(exit), 0, 1e-5);
    near(axis.dot(dir), 1);
    assert.deepEqual(kinds(fx.ribbons, 6), []);
    assert.equal(fx.burnCues(true)[0].t, 4);
    assert.equal(fx.burnCues(false)[0].t, 0);
    fx.update(loader, 4.1);
    const direct = snapshot(fx);
    fx.update(loader, 2.7);
    fx.update(loader, 4.1);
    assert.deepEqual(snapshot(fx), direct);
  } finally { fx.dispose(); }
});

test('a turn during a side burn never fires opposite nozzles of one ring', () => {
  const fx = renderer(6);
  try {
    fx.ex.set(1, 0, 0); fx.ey.set(0, 1, 0);
    const list = fx.pulses;
    list.count = 2;
    Object.assign(list[0], { start: 0, end: 1, level: 1, thrust: V(1, 0, 0), push: V(0, 0, 0) });
    Object.assign(list[1], { start: 0, end: 1, level: 1, thrust: V(0, 0, 0), push: V(0.8, 0.6, 0) });
    fx.netJets(0.5);
    const open = Array.from(fx.jetNet, (n, k) => n * fx.jetSum[k] > 1e-6);
    for (let k = 0; k < JET_COUNT; k++) assert.ok(!(open[k] && open[k ^ 2]), `nozzles ${k} and ${k ^ 2}`);
    assert.ok(open.some(Boolean));
    fx.netJets(2);   // nothing open: nothing held back
    assert.ok(fx.jetNet.every(n => n === 1));
  } finally { fx.dispose(); }
});

test('a unit a few pixels long is one small far mesh, without bell, contact marks or jets', () => {
  const loader = recording(), near = renderer(15), far = renderer(15);
  far.manager.camera.position.set(15, 0, 90);
  try {
    near.update(loader, 2.3); far.update(loader, 2.3);
    assert.deepEqual([near.bodies.mesh.count, near.bodies.far.count], [1, 0]);
    assert.deepEqual([far.bodies.mesh.count, far.bodies.bell.count, far.bodies.far.count], [0, 0, 1]);
    const triangles = g => (g.index ? g.index.count : g.attributes.position.count) / 3;
    assert.ok(triangles(far.bodies.farGeometry) < 250);
    assert.ok(triangles(near.bodies.geometry) + triangles(near.bodies.bellGeometry) < 6000);
    assert.equal(far.timeline.torpedoes.get('torp').detail, 0);
  } finally { near.dispose(); far.dispose(); }
});

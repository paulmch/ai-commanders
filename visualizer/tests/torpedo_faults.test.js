import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { BattleLoader } from '../src/BattleLoader.js';
import { DecisionIndex, describeEvent } from '../src/DecisionIndex.js';
import { Projectiles } from '../src/render/Projectiles.js';
import { MARKS } from '../src/render/TorpedoModel.js';
import { kelvinHeat } from '../src/render/DamageLook.js';
import {
  bodyQuat, blindKeys, blindAttitude, facePlace, patchCode, patchesAt, pressureAt, sputter, stationZ,
  frontOrigin, rearOrigin, BREAK, BREAK_SPIN, FEED_STOP, PATCH_SLOTS
} from '../src/render/TorpedoBody.js';
import { leakLevel, burstSize, BURST_S } from '../src/render/TorpedoFaults.js';

const event = (event_type, timestamp, data) => ({ event_type, timestamp, ship_id: 'beta', data: { torpedo_id: 'torp', ...data } });
const blinded = (extra = {}) => event('pd_torpedo_disabled', 4, { cause: 'burn_through', stuck_main: 0, stuck_rcs: 0, ...extra });
const near = (a, b, eps = 1e-6) => assert.ok(a.distanceTo(b) < eps, `${a.toArray()} != ${b.toArray()}`);
const angle = (a, b) => 2 * Math.acos(Math.min(1, Math.abs(a.dot(b))));

/** A round flying along +x at 10 km/s; `frame(t)` adds recorded fields to its frame at t. */
function battle(events = [], frame = () => ({}), last = 15) {
  const loader = new BattleLoader();
  const ship = x => ({ pos: [x, 0, 0], vel: [0, 0, 0], fwd: [1, 0, 0] });
  const ships = { alpha: ship(0), beta: ship(400000) };
  loader.simTrace = Array.from({ length: 16 }, (_, t) => ({ t, ships, torpedoes: t && t <= last ? [{ id: 'torp', pos: [t * 10000, 0, 0], vel: [10000, 0, 0],
    source: 'alpha', target: 'beta', dv_remaining: 4, thr: 0, disabled: false, ...frame(t) }] : [] }));
  loader.events = [event('torpedo_launched', 0, { delta_v_kps: 14 }), ...events];
  loader.buildProjectileHitMap(); loader.buildLastProjectileStates();
  loader.buildTorpedoTimeline(); loader.buildPDBeamSegments();
  return loader;
}
/** Blind from T+4 (first blind frame T+5), spinning about its own up at `rate`. */
const tumbling = (rate, extra = () => ({})) => t => {
  if (t < 4) return {};
  const a = rate * Math.max(0, t - 4), attitude = { nose: [Math.cos(a), Math.sin(a), 0], up: [0, 0, 1] };
  return t === 4 ? attitude : { ...attitude, disabled: true, spin: [0, 0, rate], ...extra(t) };
};

function renderer(x = 26) {
  const camera = new THREE.PerspectiveCamera();
  camera.position.set(x, 1, 6);
  return new Projectiles({ scene: new THREE.Scene(), camera, ships: new Map() });
}
const drawn = (fx, loader, t) => {
  fx.update(loader, t);
  const n = fx.plumes.count, tr = fx.timeline.torpedoes.get('torp');
  const list = (batch, name, size) => Array.from(batch.geometry.attributes[name].array.slice(0, size * batch.count));
  return { plumes: n, axes: list(fx.plumes, 'aAxis', 3), light: list(fx.plumes, 'aLight', 2),
    ribbons: fx.ribbons.count, flashes: fx.flashes.count, lines: list(fx.ribbons, 'aTo', 3),
    marks: tr.bodyIndex >= 0 && tr.visible ? MARKS.map(m => Array.from(fx.bodies.geometry.attributes[m].array.slice(4 * tr.bodyIndex, 4 * tr.bodyIndex + 4))) : [] };
};

test('a patch sits on its section and on its side of the body', () => {
  // nose +x, up +z: side 1 is nose x up = -y, side 3 is +y
  const q = bodyQuat([1, 0, 0], [0, 0, 1]);
  const out = (section, face) => facePlace(section, face).normal.applyQuaternion(q);
  near(out('fwd_tank', 0), new THREE.Vector3(0, 0, 1));
  near(out('fwd_tank', 1), new THREE.Vector3(0, -1, 0));
  near(out('fwd_tank', 2), new THREE.Vector3(0, 0, -1));
  near(out('fwd_tank', 3), new THREE.Vector3(0, 1, 0));
  near(out('fwd_tank', 'front'), new THREE.Vector3(1, 0, 0));
  assert.ok(Math.abs(facePlace('aft_tank', 0).at.z - stationZ(3.1)) < 1e-9);
  assert.ok(facePlace('engine', 2).at.z < facePlace('aft_tank', 2).at.z && facePlace('fwd_tank', 2).at.z < facePlace('guidance', 2).at.z);
  const codes = ['engine', 'aft_tank', 'fwd_tank', 'guidance'].flatMap(s => ['front', 0, 1, 2, 3].map(f => patchCode(s, f)));
  assert.equal(new Set(codes).size, 20);
});

test('metal glows by its temperature: dark below 800 K, dull red at 900, white at 2000', () => {
  assert.equal(kelvinHeat(290), 0);
  assert.equal(kelvinHeat(800), 0);
  assert.ok(Math.abs(kelvinHeat(900) - 0.15) < 1e-9);
  assert.ok(Math.abs(kelvinHeat(2000) - 1.4) < 1e-9);
  for (let k = 800; k < 2100; k += 20) assert.ok(kelvinHeat(k + 20) >= kelvinHeat(k));
});

test('patches heat up and break between two frames, and only the worst are drawn', () => {
  const a = {}, b = {}, body = { hot: new Map([
    [a, [{ code: 18, kelvin: 1000, state: 0, radius: 0.4 }]],
    [b, [{ code: 18, kelvin: 1800, state: 2, radius: 0.6 }, { code: 13, kelvin: 700, state: 0, radius: 0.3 }]]]) };
  const [mid] = patchesAt(body, a, b, 0.5);
  assert.deepEqual([mid.kelvin, mid.state, mid.radius], [1400, 1, 0.5]);
  assert.equal(patchesAt(body, a, b, 0.5).length, 1, 'a warm whole patch is not drawn');
  body.hot.set(b, Array.from({ length: 7 }, (_, i) => ({ code: i, kelvin: 1000 + i, state: i % 3, radius: 0.3 })));
  const worst = patchesAt(body, b, b, 0);
  assert.equal(worst.length, PATCH_SLOTS);
  assert.ok(worst[0].state === 2 && worst[1].state === 2);
});

test('a blind round passes through every recorded attitude, however fast it spins', () => {
  for (const rate of [0, 0.7, 3, 11, BREAK_SPIN]) {
    const samples = battle([], tumbling(rate)).simTrace.filter(f => f.t).map(f => ({ t: f.t, state: f.torpedoes[0] }));
    const start = bodyQuat([1, 0, 0], [0, 0, 1]);
    const keys = blindKeys(samples, 4, start), q = new THREE.Quaternion(), p = new THREE.Quaternion();
    assert.ok(angle(blindAttitude(keys, 4, q), start) < 1e-6);
    for (const s of samples.filter(s => s.t > 4)) {
      const want = bodyQuat(s.state.nose, s.state.up);
      for (const dt of [0, -1e-7]) assert.ok(angle(blindAttitude(keys, s.t + dt, q), want) < 1e-3, `rate ${rate} at ${s.t}`);
    }
    // No jump anywhere (this round starts to spin at once: the first second has a turn to catch up)
    for (let t = 4; t < 14.9; t += 0.004) {
      const step = angle(blindAttitude(keys, t, q), blindAttitude(keys, t + 0.004, p));
      assert.ok(step < 0.004 * (rate + Math.PI) + 1e-4, `rate ${rate}: ${step} at ${t}`);
    }
  }
  // Four turns between two frames are all there
  const samples = battle([], tumbling(BREAK_SPIN)).simTrace.filter(f => f.t).map(f => ({ t: f.t, state: f.torpedoes[0] }));
  const keys = blindKeys(samples, 4, bodyQuat([1, 0, 0], [0, 0, 1]));
  near(new THREE.Vector3(0, 0, 1).applyQuaternion(blindAttitude(keys, 7.53, new THREE.Quaternion())), new THREE.Vector3(Math.cos(3.53 * BREAK_SPIN), Math.sin(3.53 * BREAK_SPIN), 0), 1e-3);
});

test('the leak is as strong as the pressure behind it, and stuck valves cough before they fall silent', () => {
  assert.equal(leakLevel(0), 0);
  for (let p = 0.02; p < 1; p += 0.02) assert.ok(leakLevel(p + 0.02) > leakLevel(p));
  const body = { pressure: [{ t: 5, p: 1 }, { t: 6, p: 0.5 }, { t: 7, p: 0.2 }, { t: 8, p: 0 }] };
  assert.equal(pressureAt(body, 4), 1);
  for (let t = 5; t < 8; t += 0.05) assert.ok(pressureAt(body, t + 0.05) <= pressureAt(body, t));
  assert.ok(Math.abs(pressureAt(body, 7) - 0.2) < 1e-9);
  const cough = Array.from({ length: 200 }, (_, i) => sputter(0.18, i * 0.02, 0.3));
  assert.ok(Math.max(...cough) > 0.8 && Math.min(...cough) < 0.2);
  assert.equal(sputter(0.9, 3, 0.3), 1);
  assert.equal(sputter(FEED_STOP, 3, 0.3), 0);
});

test('leak, stuck motor and hot patches turn with the round, and scrub exactly', () => {
  const p = t => Math.max(0, 0.9 - 0.15 * (t - 4));
  const loader = battle([blinded({ stuck_main: 0.6 }), event('torpedo_tank_breach', 5, { section: 'fwd_tank', side: 3, radius_m: 0.08, pressure: 1, fuel_kg: 300, push: [0, 0, 1], blinded: true })],
    tumbling(2, t => ({ p: p(t), thr: p(t) > 0.15 ? 0.5 * p(t) : 0, fwd: [1, 0, 0], hot: [['guidance', 3, 1700, 2, 0.4]] })));
  const at = t => { const fx = renderer(t * 10); const d = drawn(fx, loader, t); fx.dispose(); return d; };
  const early = at(6.3), body = 2 * 2.3;
  assert.equal(early.plumes, 2, 'the motor and the leak');
  const axis = i => new THREE.Vector3().fromArray(early.axes, 3 * i);
  const cold = [0, 1].find(i => early.light[2 * i] < 0), hot = 1 - cold;
  // side 3 of a body with its nose at angle a and up +z is a + 90 degrees
  near(axis(cold).normalize(), new THREE.Vector3(-Math.sin(body), Math.cos(body), 0), 0.02);
  assert.ok(axis(hot).normalize().dot(new THREE.Vector3(-Math.cos(body), -Math.sin(body), 0)) > 0.99, 'exhaust behind the drawn nose, not along the course');
  assert.ok(early.marks.some(m => m[0] === 100 + patchCode('guidance', 3) && m[2] === 2));
  assert.equal(at(14).plumes, 0, 'empty tanks: no motor, no leak');
  const fx = renderer(63);
  const first = drawn(fx, loader, 6.3);
  drawn(fx, loader, 11); drawn(fx, loader, 2);
  assert.deepEqual(drawn(fx, loader, 6.3), first);
  assert.deepEqual(first, early);
  fx.dispose();
});

test('stuck thrusters keep burning on a blind round', () => {
  const ribbons = stuck_rcs => {
    const loader = battle([blinded({ stuck_rcs })], tumbling(1, t => stuck_rcs ? { rcs: [-Math.sin(t - 4.5), Math.cos(t - 4.5), 0] } : {}));
    const fx = renderer(63), n = drawn(fx, loader, 6.3).ribbons;
    fx.dispose();
    return n;
  };
  assert.ok(ribbons(1) > ribbons(0));
});

test('a tank explosion ends the round in a short flash; without fuel only wreckage flies', () => {
  assert.ok(burstSize(2950) < 1.5 && burstSize(10) > 0.2 && burstSize(0) === 0);
  for (const [type, cause] of [['pd_torpedo_destroyed', 'tank_explosion'], ['torpedo_intercepted', 'fragments'], ['torpedo_intercepted', 'collision']]) {
    for (const fuel_kg of [0, 1500]) {
      // Stamped at the start of its second, but it happened 0.6 s into it
      const loader = battle([event(type, 6, { cause, fuel_kg, position: [66000, 0, 0] })], undefined, 6), fx = renderer(66);
      const before = drawn(fx, loader, 6.5), tr = fx.timeline.torpedoes.get('torp');
      assert.ok(Math.abs(tr.end - 6.6) < 1e-6 && tr.visible && before.plumes === 0);
      const flash = drawn(fx, loader, 6.65);
      assert.equal(tr.visible, false);
      assert.ok(flash.ribbons > 15, 'fragments');
      assert.equal(flash.flashes > 0, fuel_kg > 0);
      assert.equal(drawn(fx, loader, 6.6 + BURST_S + 0.05).ribbons, 0, 'nothing hangs about');
      assert.deepEqual(drawn(fx, loader, 6.65), flash);
      fx.dispose();
    }
  }
});

test('a round that spins itself apart leaves its rear half behind and flies on as the front half', () => {
  // Spins up at 10 rad/s2 from T+4 and breaks at 25 rad/s, half way through the tick after T+6
  const w = t => Math.min(25, 10 * (t - 4)), a = t => t < 6.5 ? 5 * (t - 4) ** 2 : 31.25 + 25 * (t - 6.5);
  const frame = t => t < 4 ? {} : { nose: [Math.cos(a(t)), Math.sin(a(t)), 0], up: [0, 0, 1],
    ...(t > 4 ? { disabled: true, spin: [0, 0, w(t)], thr: t < 7 ? 0.5 : t === 7 ? 0.25 : 0, fwd: [1, 0, 0] } : {}) };
  const loader = battle([blinded({ stuck_main: 0.5 }), event('torpedo_damage', 6, { what: 'breakup', spin: 25 })], frame);
  const fx = renderer(65);
  fx.manager.camera.position.set(65, 1, 3);
  const before = drawn(fx, loader, 6.45), { broken } = fx.timeline.torpedoes.get('torp').body;
  assert.ok(Math.abs(broken.t - 6.5) < 1e-6, `breaks at ${broken.t}`);
  near(broken.nose, new THREE.Vector3(Math.cos(31.25), Math.sin(31.25), 0), 1e-3);
  assert.equal(before.plumes, 1);
  assert.equal(fx.bodies.mesh.count, 1);
  const after = drawn(fx, loader, 6.55), side = i => fx.bodies.geometry.attributes.aUnit.getX(i);
  assert.equal(after.plumes, 0, 'the motor is out');
  assert.equal(fx.bodies.mesh.count, 2);
  assert.deepEqual([side(0), side(1)], [1 + 4, 1 + 8], 'the front half, then the rear');
  drawn(fx, loader, 11.5);
  assert.equal(fx.bodies.mesh.count, 1, 'the rear half is gone');
  assert.deepEqual(drawn(fx, loader, 6.55), after);
  fx.dispose();
  // Both halves start out where the whole round was, and the rear leaves against the front
  const q = new THREE.Quaternion(), out = new THREE.Vector3();
  near(frontOrigin(broken, 0, broken.nose, out), new THREE.Vector3());
  near(rearOrigin(broken, 0, q, out), new THREE.Vector3());
  assert.ok(rearOrigin(broken, 0.5, q, out).dot(broken.fling) < 0 && out.length() > 10);
  // In the end the recorded place is the centre of the front half
  near(frontOrigin(broken, 9, broken.nose, out), broken.nose.clone().multiplyScalar(-BREAK.front));
});

test('older recordings: no body, the arc ring at the seeker kill, no jets', () => {
  const loader = battle([event('pd_torpedo_disabled', 4, {})], t => t > 4 ? { disabled: true } : {});
  const fx = renderer(41);
  const ring = drawn(fx, loader, 4.1), tr = fx.timeline.torpedoes.get('torp');
  assert.equal(tr.body, null);
  assert.ok(ring.flashes > 0);
  assert.equal(ring.plumes, 0);
  assert.ok(ring.marks.every(m => m.every(x => x === 0)));
  fx.dispose();
});

test('the decision index lists what happened to a torpedo', () => {
  const index = new DecisionIndex([{ event_id: 'd', event_type: 'captain_decision', ship_id: 'beta', timestamp: 0, data: {} },
    ...['torpedo_damage', 'torpedo_tank_breach', 'torpedo_bump'].map((type, i) => ({ ...event(type, 1 + i, { decision_id: 'd', what: 'motor', section: 'aft_tank' }), event_id: type }))]);
  assert.deepEqual(index.detail('d', 9).outcomes.map(e => e.event_type), ['torpedo_damage', 'torpedo_tank_breach', 'torpedo_bump']);
  assert.match(describeEvent(event('torpedo_tank_breach', 1, { section: 'aft_tank' })), /fuel leaks from its rear tank/);
});

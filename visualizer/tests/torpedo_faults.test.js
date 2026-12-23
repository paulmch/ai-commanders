import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { BattleLoader } from '../src/BattleLoader.js';
import { Projectiles } from '../src/render/Projectiles.js';
import { faultOf } from '../src/render/WeaponTimeline.js';
import { ENGINE } from '../src/render/TorpedoRcs.js';
import { TORPEDO_R } from '../src/render/TorpedoModel.js';
import { misfireLevel, misfireLength, leakLevel, jetPlace, LEAK_S, MISFIRE_MAX_S } from '../src/render/TorpedoFaults.js';

const event = (event_type, timestamp, data) => ({ event_type, timestamp, ship_id: 'beta', data: { torpedo_id: 'torp', ...data } });
const misfire = (push = [0, 1, 0], kick_ms = 60) => event('pd_torpedo_disabled', 2.4, { kick_ms, push });
const breach = (push = [0, 0, 1]) => event('torpedo_tank_breach', 3.2, { kick_ms: 80, vented_kg: 20, push });

function battle(...faults) {
  const loader = new BattleLoader();
  const ship = x => ({ pos: [x, 0, 0], vel: [0, 0, 0], fwd: [1, 0, 0] });
  const ships = { alpha: ship(0), beta: ship(400000) };
  loader.simTrace = Array.from({ length: 16 }, (_, t) => ({ t, ships, torpedoes: t ? [{ id: 'torp', pos: [t * 10000, 0, 0], vel: [10000, 0, 0],
    source: 'alpha', target: 'beta', dv_remaining: 4, disabled: false }] : [] }));
  loader.events = [event('torpedo_launched', 0, { delta_v_kps: 14 }), ...faults];
  loader.buildProjectileHitMap(); loader.buildLastProjectileStates();
  loader.buildTorpedoTimeline(); loader.buildPDBeamSegments();
  return loader;
}

function renderer() {
  const camera = new THREE.PerspectiveCamera();
  camera.position.set(26, 1, 6);
  return new Projectiles({ scene: new THREE.Scene(), camera, ships: new Map() });
}
const drawn = (fx, loader, t) => {
  fx.update(loader, t);
  const plume = fx.plumes, n = plume.count;
  return { plumes: n, ribbons: fx.ribbons.count, axes: Array.from(plume.geometry.attributes.aAxis.array.slice(0, 3 * n)),
    from: Array.from(plume.geometry.attributes.aFrom.array.slice(0, 3 * n)),
    lines: Array.from(fx.ribbons.geometry.attributes.aTo.array.slice(0, 3 * fx.ribbons.count)) };
};

test('a fault without a recorded push has no jet (older recordings)', () => {
  assert.equal(faultOf(event('pd_torpedo_disabled', 1, {})), null);
  assert.equal(faultOf(event('pd_torpedo_disabled', 1, { kick_ms: 30 })), null);
  assert.equal(faultOf(event('pd_torpedo_disabled', 1, { kick_ms: 0, push: [1, 0, 0] })), null);
  assert.equal(faultOf(misfire()).size, 1);
  assert.equal(faultOf(breach()).size, 0.5);
});

test('the misfire is a short run of spurts, and the leak only ever gets weaker', () => {
  for (const size of [0, 0.5, 1]) {
    assert.ok(misfireLength(size) <= MISFIRE_MAX_S);
    const levels = Array.from({ length: 400 }, (_, i) => misfireLevel(i * misfireLength(size) / 400, size, 0.37));
    assert.ok(Math.max(...levels) > 0.5 && levels.every(x => x >= 0 && x <= 1));
    let spurts = 0;
    for (let i = 1; i < levels.length; i++) if (levels[i] > 0 && !levels[i - 1]) spurts++;
    assert.ok(spurts >= 3 && spurts <= 5, `${spurts} spurts`);
    assert.equal(misfireLevel(misfireLength(size), size, 0.37), 0);
  }
  assert.equal(leakLevel(-0.1), 0);
  for (let t = 0.05; t < LEAK_S; t += 0.05) assert.ok(leakLevel(t + 0.05) <= leakLevel(t) + 1e-12, `grows at ${t}`);
  assert.ok(leakLevel(3) < 0.25 && leakLevel(3) > 0.05);
  assert.equal(leakLevel(LEAK_S), 0);
});

test('a jet leaves the body on the side opposite the push', () => {
  const q = new THREE.Quaternion();
  const bell = jetPlace([0, 0, 1], q, false);
  assert.ok(bell.dir.z < -0.99 && bell.at.z === ENGINE.pivot - ENGINE.bell);
  assert.equal(jetPlace([0, 0, -1], q, false).at.z, 1);
  const side = jetPlace([1, 0, 0], q, false);
  assert.ok(side.dir.x < -0.99 && Math.abs(side.at.x + TORPEDO_R) < 1e-9);
  const tank = jetPlace([0, 1, 0], q, true);
  assert.ok(tank.at.y < 0 && tank.at.z > -0.4 && tank.at.z < -0.115, 'out of the white tank stage');
});

test('misfire and leak are drawn, turn with the tumbling round, and scrub exactly', () => {
  const loader = battle(misfire(), breach()), quiet = battle(misfire(undefined, 0)), fx = renderer(), still = renderer();
  try {
    let burst = null;
    for (let t = 2.4; t < 2.4 + MISFIRE_MAX_S && !burst; t += 0.02) {
      const d = drawn(fx, loader, t);
      if (d.plumes) burst = { t, d };
    }
    assert.ok(burst, 'the motor misfires');
    assert.ok(burst.d.axes[1] < -0.9, 'exhaust against the push');
    assert.equal(drawn(still, quiet, burst.t).plumes, 0);
    const cook = drawn(fx, loader, 3.3), later = drawn(fx, loader, 6);
    assert.equal(cook.plumes, 1);
    assert.equal(later.plumes, 0, 'the cook-off is over');
    assert.ok(later.ribbons > drawn(still, quiet, 6).ribbons, 'the cold leak runs on');
    assert.deepEqual(drawn(fx, loader, burst.t), burst.d);
    assert.deepEqual(drawn(fx, loader, 3.3), cook);
    // A viewer that jumped straight there draws the same picture
    const jump = renderer();
    assert.deepEqual(drawn(jump, loader, 6), later);
    jump.dispose();
    assert.equal(drawn(fx, loader, 3.2 + LEAK_S + 1.5).ribbons, drawn(still, quiet, 3.2 + LEAK_S + 1.5).ribbons, 'and ends');
  } finally { fx.dispose(); still.dispose(); }
});

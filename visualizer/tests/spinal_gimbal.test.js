// The fixed gun in the bow swings in its gimbal, and the shot leaves along the
// barrel as it is drawn (HullRigs.spinalAim / poseSpinal, Projectiles.localMuzzle).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import * as THREE from 'three';
import { BattleLoader } from '../src/BattleLoader.js';
import { hullQuat } from '../src/HullFrame.js';
import { spinalAim, poseSpinal } from '../src/render/HullRigs.js';
import { arcsFor } from '../src/render/TurretArcs.js';
import { Projectiles } from '../src/render/Projectiles.js';
import { assembleHull, hullSize } from '../src/render/Hulls.js';
import { SceneManager } from '../src/SceneManager.js';
import { markBox } from '../src/render/DamageFX.js';
import { SPINAL_PUSH } from '../scripts/export_hull_mounts.mjs';

const DEG = Math.PI / 180, Z = new THREE.Vector3(0, 0, 1);
const spinalOf = type => arcsFor(type)?.mounts.find(m => m.kind === 'spinal');
const load = name => {
  const l = new BattleLoader();
  l.parse(JSON.parse(gunzipSync(readFileSync(new URL(`../../data/recordings/${name}.json.gz`, import.meta.url)))));
  return l;
};

// (a paid battle flown long before the viewer could show it, and the demo)
for (const name of ['showcase_fleet_battle', 'opus_vs_neon_relay']) {
  test(`${name}: the barrel lies along every shot as it leaves`, () => {
    const l = load(name), at = new Map(l.simTrace.map(f => [f.t, f]));
    const q = new THREE.Quaternion(), aim = new THREE.Vector3(), again = new THREE.Vector3(), dir = new THREE.Vector3();
    let shots = 0, wide = 0;
    for (const e of l.events) {
      if (e.event_type !== 'shot_fired' || e.data.is_turreted) continue;
      const s = at.get(e.timestamp)?.ships[e.ship_id], arc = spinalOf(l.ships[e.ship_id].type);
      if (!s?.up || e.timestamp >= l.duration) continue;
      dir.fromArray(e.data.fire_direction.replace(/[()]/g, '').split(',').map(Number)).normalize();
      dir.applyQuaternion(q.fromArray(hullQuat(s.fwd, s.up)).invert());
      spinalAim(l, e.ship_id, arc, e.timestamp, null, null, aim);
      assert.ok(aim.angleTo(dir) < 1.2 * DEG, `${e.ship_id} at ${e.timestamp}: ${aim.angleTo(dir) / DEG} deg off the barrel`);
      assert.ok(aim.angleTo(Z) < arc.gimbal + 0.6 * DEG);
      // seeking away and back gives the same pose
      spinalAim(l, e.ship_id, arc, 7.3, null, null, again);
      assert.deepEqual(spinalAim(l, e.ship_id, arc, e.timestamp, null, null, again).toArray(), aim.toArray());
      shots++;
      if (dir.angleTo(Z) > 10 * DEG) wide++;
    }
    assert.ok(shots > 100 && wide > 40, `${shots} shots, ${wide} of them wide`);
  });
}

test('barrel and slug share one muzzle at any swing', () => {
  const muzzle = new THREE.Vector3(0, 0, 6), joint = new THREE.Vector3(0, 0, 5);
  const ud = { size: { width: 2, length: 10 }, spinalMuzzle: muzzle, spinalJoint: joint, spinalGun: new THREE.Object3D() };
  const pick = Object.create(Projectiles.prototype);
  for (const [az, el] of [[0, 0], [30, 0], [0, -30], [-14, 14]]) {
    const dir = new THREE.Vector3(Math.sin(az * DEG) * Math.cos(el * DEG), Math.sin(el * DEG), Math.cos(az * DEG) * Math.cos(el * DEG));
    poseSpinal(ud, dir);
    const tip = ud.spinalGun.localToWorld(muzzle.clone());
    const out = pick.localMuzzle({ userData: ud }, { spinal: true }, dir, { pos: new THREE.Vector3(), dir: new THREE.Vector3() });
    assert.ok(tip.distanceTo(out.pos) < 1e-9 && out.dir.distanceTo(dir) < 1e-9);
    assert.ok(ud.spinalGun.localToWorld(joint.clone()).distanceTo(joint) < 1e-9, 'the joint stays put');
  }
});

test('recordings without mount aims: followed inside the gimbal, held at its edge, let go astern', () => {
  const arc = { index: 0, gimbal: 30 * DEG }, out = new THREE.Vector3();
  const at = deg => spinalAim(null, 's', arc, 5, { position: new THREE.Vector3() },
    new THREE.Vector3(Math.sin(deg * DEG), 0, Math.cos(deg * DEG)).multiplyScalar(300), out).angleTo(Z) / DEG;
  assert.ok(Math.abs(at(12) - 12) < 1e-6);
  assert.ok(Math.abs(at(75) - 30) < 1e-6);
  assert.ok(at(179) < 1.2);
  let last = 0;
  for (let d = 1; d < 180; d++) { const a = at(d); assert.ok(Math.abs(a - last) < 1.1, `jump at ${d}`); last = a; }
  assert.deepEqual(spinalAim(null, 's', arc, 5, null, null, out).toArray(), [0, 0, 1]);
});

test('the limits are the engine\'s: 30 degrees, the siege gun 20', () => {
  for (const type of ['destroyer', 'cruiser', 'battlecruiser', 'battleship', 'dreadnought']) assert.ok(Math.abs(spinalOf(type).gimbal - 30 * DEG) < 1e-9, type);
  assert.ok(Math.abs(spinalOf('dreadnought_siege').gimbal - 20 * DEG) < 1e-9);
});

test('a proper length of barrel ahead of the ball, and nothing of the hull in its way at full swing', () => {
  const mat = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }), ray = new THREE.Raycaster();
  for (const type of Object.keys(SPINAL_PUSH)) {
    const size = hullSize(type), k = assembleHull(type, size, SceneManager.prototype.getEngineConfig.call(null, type, size), 1234, 'alpha');
    const gun = k.parts.find(p => p.spinal), r = gun.geom.userData.coils.radius;
    const reach = k.spinalMuzzle.z - k.spinalJoint.z;
    assert.ok(reach > 5.5 * r && reach > 0.095 * k.L, `${type}: ${(reach / r).toFixed(1)} radii of barrel`);
    // every coil stands clear of the ball
    for (const z of gun.geom.userData.coils.offsets) assert.ok(k.spinalMuzzle.z + z > k.spinalJoint.z + 1.3 * r, `${type}: coil in the ball`);
    const hull = k.parts.filter(p => !p.spinal).map(p => new THREE.Mesh(p.geom, mat));
    const limit = spinalOf(type).gimbal, q = new THREE.Quaternion(), dir = new THREE.Vector3(), from = new THREE.Vector3();
    for (let i = 0; i < 16; i++) {
      const a = i * Math.PI / 8;
      dir.set(Math.sin(limit) * Math.cos(a), Math.sin(limit) * Math.sin(a), Math.cos(limit));
      q.setFromUnitVectors(Z, dir);
      for (let j = 0; j < 8; j++) {
        const b = j * Math.PI / 4;
        // (1.05 r: the widest coil pack)
        from.set(1.05 * r * Math.cos(b), 1.05 * r * Math.sin(b), 1.6 * r).applyQuaternion(q).add(k.spinalJoint);
        ray.set(from, dir); ray.far = reach - 1.6 * r;
        assert.equal(ray.intersectObjects(hull, false)[0], undefined, `${type}: the barrel strikes the hull at ${i * 22.5} deg`);
      }
    }
  }
});

test('the drawn length of a gun is not the simulation\'s business', () => {
  const data = JSON.parse(readFileSync(new URL('../../data/hull_mounts.json', import.meta.url)));
  for (const [type, z] of Object.entries(SPINAL_PUSH)) {
    const h = data.hulls[type], m = h.mounts.find(e => e.kind === 'spinal');
    assert.ok(Math.abs(m.pos[0] - z * h.length_m) < 0.006 && m.pos[1] === 0 && m.pos[2] === 0, type);
    // nor do hit marks move with it
    const size = hullSize(type), k = assembleHull(type, size, SceneManager.prototype.getEngineConfig.call(null, type, size), 1234, 'alpha');
    assert.ok(Math.abs(markBox(k.parts.filter(p => !p.spinal), type).max.z - z * k.L) < 1e-3 * k.L, `${type}: hit marks`);
  }
});

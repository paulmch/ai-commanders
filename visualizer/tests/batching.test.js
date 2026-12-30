import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { batchRigidParts, syncRigidBatch } from '../src/render/RigidBatch.js';
import { coilgunGeometry, coilgunMesh, gatherBarrels, barrelDetail, packCharge } from '../src/render/Coilgun.js';
import { coilCharge, barrelHeat, AFTERGLOW } from '../src/render/GunLooks.js';

// Three parts of one material: two on the hull, one on a turret two groups deep
function ship() {
  const root = new THREE.Group();
  const mat = new THREE.MeshStandardMaterial(), other = new THREE.MeshStandardMaterial();
  const box = (m = mat) => new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1).toNonIndexed(), m);
  const a = box(), b = box(), c = box(), single = box(other);
  const mount = new THREE.Group(), yaw = new THREE.Group();
  mount.position.set(5, 0, 0);
  mount.add(yaw);
  yaw.add(c);
  root.add(a, b, mount, single);
  root.userData.parts = [{ geom: a.geometry, mat: 'hull' }];
  root.position.set(900, -300, 4000);
  root.scale.setScalar(0.016);
  return { root, a, b, c, mount, yaw, single, mat, other };
}

test('parts sharing a material become one draw; the sources stay for raycasts', () => {
  const s = ship();
  const before = [...s.c.geometry.attributes.position.array];
  const batch = batchRigidParts(s.root);
  assert.equal(batch.meshes.length, 1);
  assert.equal(batch.meshes[0].geometry.attributes.position.count, 36 * 3);
  assert.deepEqual([s.a, s.b, s.c, s.single].map(m => m.visible), [false, false, false, true]);
  // hidden parts are still there, unchanged, reading from the merged array
  assert.deepEqual([...s.c.geometry.attributes.position.array], before);
  assert.equal(s.c.geometry.attributes.position.array.buffer, batch.meshes[0].geometry.attributes.position.array.buffer);
  const ray = new THREE.Raycaster(new THREE.Vector3(900 + 5 * 0.016, -300, 4001), new THREE.Vector3(0, 0, -1));
  s.root.updateMatrixWorld(true);
  assert.equal(ray.intersectObjects([s.a, s.b, s.c, batch.meshes[0]], false)[0]?.object, s.c);
});

test('the batch follows turret poses, hidden groups and swapped materials', () => {
  const s = ship();
  const { skeleton, parts } = batchRigidParts(s.root);
  const pose = (m) => new THREE.Matrix4().fromArray(skeleton.boneMatrices, parts.indexOf(m) * 16);
  const tick = () => { syncRigidBatch(s.root); s.root.updateMatrixWorld(true); skeleton.update(); };
  s.yaw.rotation.y = Math.PI / 2;
  tick();
  // relative to the ship: no trace of its world position or scale
  const p = new THREE.Vector3(0, 0, 1).applyMatrix4(pose(s.c));
  assert.ok(p.distanceTo(new THREE.Vector3(6, 0, 0)) < 1e-6, `${p.toArray()}`);
  const version = skeleton.boneTexture.version;
  tick();
  assert.equal(skeleton.boneTexture.version, version, 'nothing moved: nothing uploaded');
  s.c.userData.rigValue = () => 0.75;              // a number for the part's shader
  tick();
  assert.equal(skeleton.boneMatrices[parts.indexOf(s.c) * 16 + 3], 0.75);
  s.mount.visible = false;                         // a turret torn off
  tick();
  assert.equal(skeleton.boneMatrices[parts.indexOf(s.c) * 16 + 5], 0);
  s.mount.visible = true;
  s.a.material = s.other;                          // a holed panel wears its own material
  tick();
  assert.equal(s.a.visible, true);
  assert.equal(pose(s.a).determinant(), 0);
  s.a.material = s.mat;
  tick();
  assert.equal(s.a.visible, false);
  assert.ok(pose(s.a).determinant() > 0.9);
});

test('all turret barrels of a ship are one draw, each with its own charge and one shared detail switch', () => {
  const root = new THREE.Group(), mats = {}, barrels = [];
  const small = coilgunGeometry(1, 0.08), big = coilgunGeometry(2, 0.2, { heavy: true });
  for (const g of [small, small, big, big]) {
    const mesh = coilgunMesh(g, () => {}, mats);
    barrels.push(mesh);
    root.add(mesh);
  }
  const spinal = coilgunMesh(coilgunGeometry(6, 0.5, { spinal: true }), () => {});
  root.add(spinal);
  assert.equal(new Set(barrels.map(b => b.material)).size, 1);
  assert.notEqual(spinal.material, barrels[0].material, 'the spinal gun keeps its own (it slides in the shader)');
  const level = i => barrels.map(b => b.geometry.userData.levels[i].count);
  const batch = batchRigidParts(root);
  gatherBarrels(root);
  assert.equal(batch.meshes.length, 1);
  const { geometry } = batch.meshes[0], full = level(0).reduce((a, b) => a + b);
  assert.deepEqual(root.userData.barrelModels, [geometry]);
  const partsDrawn = () => {
    const { start, count } = geometry.drawRange, seen = new Map();
    for (let i = start; i < start + count; i++) {
      const bone = geometry.attributes.skinIndex.getX(geometry.index.getX(i));
      seen.set(bone, (seen.get(bone) || 0) + 1);
    }
    return [...seen.values()];
  };
  barrelDetail(geometry, 1000);
  assert.equal(geometry.drawRange.count, full);
  assert.deepEqual(partsDrawn(), level(0), 'near: every barrel in full, once');
  barrelDetail(geometry, 60);
  assert.deepEqual(partsDrawn(), level(1), 'further off: half the sides');
  barrelDetail(geometry, 1);
  assert.deepEqual(partsDrawn(), level(2), 'far: a quarter');
  assert.deepEqual(level(2), level(0).map(n => n / 4));
  // one barrel fires: only its own number moves
  const { skeleton, parts } = batch;
  coilCharge(-0.1, 0.8, barrels[2].userData.coils.drive);
  root.updateMatrixWorld(true);
  skeleton.update();
  barrels.forEach((b, i) => assert.equal(skeleton.boneMatrices[parts.indexOf(b) * 16 + 3] !== 0, i === 2));
});

test('a barrel packs its charge, afterglow and heat into one exact float', () => {
  // the GLSL unpacking of Coilgun.js, in doubles
  const bands = (n) => {
    if (n >= 0) return AFTERGLOW.map(v => Math.floor(n / 4096) / 4095 * v);
    const high = [262144, 4096, 64, 1].map(d => Math.floor(-n / d));
    return high.map((h, i) => (h - 64 * (i ? high[i - 1] : 0)) * 1.3 / 63);
  };
  const drive = new THREE.Vector4(0, 0, 0, 0), after = new THREE.Vector2();
  assert.equal(packCharge(drive, after), 0);
  for (const cls of [0, 1]) {
    for (let age = -0.8; age < 2; age += 0.013) {
      coilCharge(age, 0.8, drive);
      after.set(barrelHeat(age, cls), 0);
      const n = packCharge(drive, after);
      assert.equal(Math.fround(n), n);
      bands(n).forEach((v, i) => assert.ok(Math.abs(v - drive.getComponent(i)) < 0.0105, `band ${i} at ${age}`));
      assert.ok(Math.abs((n > 0 ? n % 4096 / 4095 : 0) - after.x) < 2e-4);
    }
  }
});

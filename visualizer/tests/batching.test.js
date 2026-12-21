import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { batchRigidParts, syncRigidBatch } from '../src/render/RigidBatch.js';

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

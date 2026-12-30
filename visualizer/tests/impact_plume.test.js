// What a round throws up where it strikes: vapour and a torn sheet of molten armour, in vacuum
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as THREE from 'three';
import { CURTAIN_LAG_S, CURTAIN_SPEED, ImpactPlume, PLUME_LIFE_S } from '../src/render/ImpactPlume.js';
import { blastKinds } from '../src/render/Explosion.js';

const src = readFileSync(new URL('../src/render/ImpactPlume.js', import.meta.url), 'utf8');
const near = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);

test('the plume of a hit stands on the plate and leans the way the round went', () => {
  const N = new THREE.Vector3(0.2, 0.9, -0.3).normalize(), z = new THREE.Vector3(0, 0, 1), x = new THREE.Vector3(1, 0, 0);
  const square = new ImpactPlume({ dir: N, along: N.clone().negate(), scale: 1, reach: 4 });
  near(z.clone().applyQuaternion(square.mesh.quaternion).dot(N), 1);
  assert.equal(square.uniforms.uAlong.value.x, 0, 'a square hit favours no side');
  const travel = new THREE.Vector3(1, -0.4, 0.1).normalize(), slant = new ImpactPlume({ dir: N, along: travel, scale: 1, reach: 4 });
  near(z.clone().applyQuaternion(slant.mesh.quaternion).dot(N), 1);
  assert.ok(slant.uniforms.uAlong.value.x > 0.3 && slant.uniforms.uAlong.value.x <= 0.9);
  const flat = travel.clone().addScaledVector(N, -travel.dot(N)).normalize();
  near(x.applyQuaternion(slant.mesh.quaternion).dot(flat), 1);
  for (const along of [undefined, null]) assert.ok(new ImpactPlume({ dir: N, along, scale: 1, reach: 4 }).mesh.quaternion.toArray().every(Number.isFinite));
});

test('it is a function of its age alone: one mesh, one draw, no state', () => {
  const p = new ImpactPlume({ dir: new THREE.Vector3(0, 1, 0), scale: 2, reach: 4, seed: 0.4 });
  assert.ok(p.mesh.isMesh && !p.mesh.children.length && !Array.isArray(p.mesh.material));
  const at = (t, big) => { p.setAge(t, big); return [p.mesh.visible, p.uniforms.uAge.value]; };
  const first = at(0.2);
  assert.deepEqual(at(-0.1)[0], false);
  assert.deepEqual(at(PLUME_LIFE_S)[0], false);
  assert.deepEqual(at(0.2, false)[0], false, 'too small to be seen: no draw');
  assert.deepEqual(at(0.2), first, 'the same after a seek');
  const q = new ImpactPlume({ dir: new THREE.Vector3(0, 1, 0), scale: 2, reach: 4, seed: 0.9 });
  assert.equal(p.mesh.geometry, q.mesh.geometry, 'the mesh is shared');
  const lite = new ImpactPlume({ dir: new THREE.Vector3(0, 1, 0), scale: 2, reach: 4, lite: true });
  assert.ok(lite.mesh.geometry.index.count < 0.6 * p.mesh.geometry.index.count, 'phones get fewer triangles');
});

test('in vacuum: straight lines at constant speed, and no fireball', () => {
  // nothing in the shader slows the sheet down: the way is speed times time
  assert.match(src, /dir \* speed \* t;/);
  assert.ok(!/exp\(-[^)]*\) *\* *(speed|dir)|uDrag/.test(src.slice(src.indexOf('const VERTEX'), src.indexOf('const FRAGMENT'))));
  assert.ok(CURTAIN_SPEED[1] > 5 * CURTAIN_SPEED[0] && CURTAIN_LAG_S < 0.2);
  const K = blastKinds();
  for (const k of ['impact', 'pierce', 'kineticStrike', 'breach']) {
    assert.ok(K[k].ringR > 0 && K[k].ringLife > 0, `${k}: vapour`);
    assert.ok(K[k].ringR / K[k].ringLife > 2, `${k}: the vapour opens fast`);
  }
  assert.equal(K.impact.puffs, 0, 'a stopped round burns nothing');
});

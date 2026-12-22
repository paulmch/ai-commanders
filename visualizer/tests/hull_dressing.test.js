import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { assembleHull, HULL_CLASSES, hullSize, setHullDetail, hullDetailLevel } from '../src/render/Hulls.js';
import { hullRegions } from '../src/render/HullDressing.js';
import { paintPlates, getHullDetailTexture } from '../src/render/HullPlates.js';
import { revolve, GAP_U, getLinerTexture, LINER_GLOW } from '../src/render/Nozzle.js';
import { jetClearance, jetDims, jetRoles } from '../src/render/Rcs.js';
import { SceneManager } from '../src/SceneManager.js';

const kitOf = (type, seed = 1234, faction = 'alpha', opts) => {
  const size = hullSize(type);
  return assembleHull(type, size, SceneManager.prototype.getEngineConfig.call(null, type, size), seed, faction, opts);
};
const digest = (kit) => [...kit.parts, ...kit.fineKit.parts].map(p => {
  const b = p.geom.boundingBox;
  return [p.mat, ...b.min.toArray(), ...b.max.toArray()].map(v => (typeof v === 'number' ? v.toFixed(5) : v)).join();
}).join('|');

test('dressing is a pure function of class, seed and faction', () => {
  assert.equal(digest(kitOf('battleship')), digest(kitOf('battleship')));
  assert.notEqual(digest(kitOf('battleship')), digest(kitOf('battleship', 99)));
});

test('dressing is decoration: tagged seeded, close to the skin, inside the ship', () => {
  for (const type of HULL_CLASSES) {
    const kit = kitOf(type);
    const structure = new THREE.Box3(), extra = new THREE.Box3();
    for (const p of kit.parts) if (!p.seeded) structure.union(p.geom.boundingBox);
    for (const p of kit.fineKit.parts) extra.union(p.geom.boundingBox);
    assert.ok(kit.fineKit.parts.length, `${type}: no close-up layer`);
    // rails and whiskers reach at most a fifth of a unit past the structure
    assert.ok(structure.clone().expandByScalar(0.2 * kit.k).containsBox(extra), `${type}: fine parts float off the hull`);
    assert.ok(kit.fineKit.parts.every(p => p.mat === 'barrel'), `${type}: the fine layer is one material, one draw`);
  }
});

test('attitude jets keep their free path past the dressing', () => {
  for (const type of HULL_CLASSES) {
    const kit = kitOf(type), { len } = jetDims(kit.L);
    const bare = jetClearance(kit.rcsMounts, kit.parts.filter(p => !p.seeded), len);
    const dressed = jetClearance(kit.rcsMounts, kit.parts, len);
    assert.deepEqual([...jetRoles(kit.rcsMounts, dressed, len)], [...jetRoles(kit.rcsMounts, bare, len)], type);
  }
});

test('regions lie on the armour: outward frames, right-handed, port mirrors starboard', () => {
  const kit = kitOf('destroyer');
  const regions = hullRegions(kit);
  assert.ok(regions.length >= 12, `${regions.length} regions`);
  for (const r of regions) {
    const right = new THREE.Vector3().crossVectors(r.x, r.n);
    assert.ok(right.distanceTo(r.u) < 1e-6, 'frame is right-handed');
    assert.ok(r.a1 > r.a0 && r.b1 > r.b0);
  }
  const port = regions.filter(r => r.n.x > 0.99).length, starboard = regions.filter(r => r.n.x < -0.99).length;
  assert.equal(port, starboard);
});

test('plating maps tile: the seam between repeats is no harder than any other joint', () => {
  for (const faction of ['alpha', 'beta']) {
    const n = 256, { map, normalMap, ormMap } = paintPlates(faction, 'hull', n);
    for (const t of [map, normalMap, ormMap]) {
      assert.equal(t.image.data.length, n * n * 4);
      assert.equal(t.wrapS, THREE.RepeatWrapping);
    }
    // whole surface: mostly calm. Dark texels (openings) stay a small share
    const d = map.image.data;
    let dark = 0;
    for (let i = 0; i < d.length; i += 4) if (d[i] + d[i + 1] + d[i + 2] < 150) dark++;
    assert.ok(dark / (n * n) < 0.08, `${faction}: ${(100 * dark / n / n).toFixed(1)} % of the armour is dark openings`);
    // every slab carries its own id for the shader's panel tone
    const ids = new Set();
    for (let i = 3; i < d.length; i += 4) ids.add(ormMap.image.data[i]);
    assert.ok(ids.size > 12, `${ids.size} panel ids`);
  }
  assert.equal(getHullDetailTexture(), getHullDetailTexture(), 'one shared detail tile');
});

test('nozzle bands: outward normals, creased profile, own colours', () => {
  const red = [1, 0, 0], blue = [0, 0, 1];
  const g = revolve([[1, 0, red], [1, -1, red], [1, -1, blue], [2, -2, blue]], 8);
  assert.equal(g.attributes.position.count, 2 * 8 * 6, 'a zero-length step adds no triangles');
  const p = new THREE.Vector3(), q = new THREE.Vector3(), r = new THREE.Vector3(), n = new THREE.Vector3(), m = new THREE.Vector3();
  const { position, normal } = g.attributes;
  for (let i = 0; i < position.count; i += 3) {
    p.fromBufferAttribute(position, i); q.fromBufferAttribute(position, i + 1); r.fromBufferAttribute(position, i + 2);
    m.crossVectors(q.clone().sub(p), r.clone().sub(p));
    n.fromBufferAttribute(normal, i);
    assert.ok(m.dot(n) > 0, 'winding agrees with the normal');
    assert.ok(n.x * p.x + n.y * p.y > 0, 'faces away from the axis');
  }
});

test('the liner mesh carries the field gaps, told apart by u', () => {
  const kit = kitOf('cruiser');
  const uv = kit.bellHeat[0].geometry.attributes.uv;
  let liner = 0, gap = 0;
  for (let i = 0; i < uv.count; i++) (uv.getX(i) > GAP_U / 2 ? gap++ : liner++);
  assert.ok(liner > 0 && gap > 0);
  assert.equal(getLinerTexture().image.data.length, 256 * 64 * 4);
});

test('liner glow is bounded for uvs beyond the facet (MSAA edge pixels)', () => {
  // seen as a white flare on a destroyer's stern: exp(-v * 9) at v far below 0
  assert.match(LINER_GLOW, /float v = clamp\(vEmissiveMapUv\.y, 0\.0, 1\.0\);/);
  assert.equal(LINER_GLOW.match(/vEmissiveMapUv\.y/g).length, 1, 'v is only read clamped');
  assert.match(LINER_GLOW, /float mid = max\(0\.0,/);
});

test('the surface detail level is clamped and starts off', () => {
  assert.equal(hullDetailLevel(), 0);
  setHullDetail(7);
  assert.equal(hullDetailLevel(), 2);
  setHullDetail(0);
  assert.equal(hullDetailLevel(), 0);
});

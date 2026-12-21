import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { breachBurn, reactorPulseAt } from '../src/DamageTimeline.js';
import { labelPlates, plateField, shardPixels } from '../src/render/DamageLook.js';
import {
  WOUND, alongAngle, craterTier, decalFrame, packWounds, petalCount, tornPetals, woundGeometry, woundLook, woundVertices
} from '../src/render/Craters.js';
import { projectCraterTriangles } from '../src/render/DamageFX.js';
import { ARCS, ARC_POINTS, FIRE_CAP, arcGeometry, fireGeometry, sparkGeometry, strikeArcs } from '../src/render/HullFire.js';

const near = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const V = (x, y, z) => new THREE.Vector3(x, y, z);

test('a wound frame is orthonormal and its long axis can follow the round', () => {
  for (const n of [V(0, 0, 1), V(1, 0, 0), V(-0.9, 0.1, 0.3), V(0, -2, 0)]) {
    const { T, B, N } = decalFrame(n, 0.7);
    for (const v of [T, B, N]) near(dot(v, v), 1, 1e-9);
    near(dot(T, B), 0, 1e-9); near(dot(T, N), 0, 1e-9); near(dot(B, N), 0, 1e-9);
    // a slanting round: T is its direction laid onto the plate
    const dir = V(0.5, -0.4, -0.76).normalize().toArray();
    const along = decalFrame(n, alongAngle(n, dir));
    const flat = dir.map((x, i) => x - dot(dir, along.N) * along.N[i]);
    near(dot(along.T, flat) / Math.hypot(...flat), 1, 1e-9);
  }
  assert.equal(alongAngle(V(0, 0, 1), [0, 0, -1]), null, 'a square hit has no direction');
});

test('the wound follows the hit: gouge, dent, breach, scorch', () => {
  const hit = (o) => ({ kind: 'slug', severity: 0.8, penetrated: false, seed: 5, ...o });
  const graze = woundLook(hit({ strike: 'graze' }), 0.2, 2), dent = woundLook(hit(), 1, 2);
  const hole = woundLook(hit({ penetrated: true }), 1, 2), slant = woundLook(hit({ penetrated: true }), 0.4, 2);
  const torpedo = woundLook(hit({ kind: 'torpedo', penetrated: true }), 1, 2);
  assert.deepEqual([graze, dent, hole].map(w => w.kind), [WOUND.gouge, WOUND.dent, WOUND.breach]);
  assert.equal(woundLook(hit({ kind: 'scorch' }), 1, 2).hole, 0, 'blast wash opens nothing');
  assert.ok(graze.stretch > 3 && dent.stretch === 1 && slant.stretch > 1.5);
  assert.ok(torpedo.radius * torpedo.hole > 1.3 * hole.radius * hole.hole, 'a penetrator leaves the bigger hole');
  for (const w of [graze, dent, hole, slant, torpedo]) {
    assert.ok(w.hole * w.stretch * 1.2 < 1, 'the ragged rim stays inside its decal');
  }
});

test('bent-out plate is rooted on the drawn plating and never hangs in space', () => {
  const geom = new THREE.BoxGeometry(2, 2, 8).toNonIndexed();
  geom.computeBoundingBox();
  const parts = [{ geom }];
  const look = { kind: WOUND.breach, radius: 0.5, hole: 0.3, stretch: 1 };
  const build = (x) => {
    const p = V(x, 1, 0), n = V(0, 1, 0);
    const decal = projectCraterTriangles(parts, p, n, 0.4, look.radius, 0.35, 0.001);
    return { decal, petals: tornPetals(decal, decalFrame(n, 0.4), look, 99, 11) };
  };
  const { decal, petals } = build(0);
  assert.ok(petals.pos.length > 0 && petals.pos.length % 27 === 0 && petals.pos.length <= 11 * 27);
  for (let i = 1; i < petals.pos.length; i += 3) {
    assert.ok(petals.pos[i] > 0.98 && petals.pos[i] < 1 + look.radius * look.hole * 1.3, 'from the plate up, no further than the hole is wide');
  }
  assert.deepEqual(build(0).petals, petals, 'seeded');
  // half the hole hangs over the edge: no petals out there
  const edge = build(0.98).petals;
  assert.ok(edge.pos.length < petals.pos.length);
  for (let i = 0; i < edge.pos.length; i += 27) assert.ok(edge.pos[i] < 1.1);
  assert.ok(petalCount({ hullDetail: 0 }) < petalCount({ hullDetail: 2 }));

  // the batch grows, skips empty slots and draws exactly what is in it
  const w = woundVertices(decal, decalFrame(V(0, 1, 0), 0.4), look, { t: 3, sev: 0.7, seed: 11 }, petals);
  const g = woundGeometry(4);
  const n = packWounds(g, [null, w, null, w]);
  assert.equal(n, 2 * w.pos.length / 3);
  assert.equal(g.drawRange.count, n);
  assert.ok(g.attributes.position.count >= n && g.attributes.aNor.count === g.attributes.position.count);
  const kinds = new Set(Array.from({ length: n }, (_, i) => g.attributes.aCrater.getW(i)));
  assert.deepEqual([...kinds].sort(), [WOUND.breach, WOUND.breach + 8]);
  assert.equal(packWounds(g, [null]), 0);
  assert.equal(g.drawRange.count, 0);
});

test('low quality looks straight down and skips the inner sheets', () => {
  const u = { uParallax: { value: 9 }, uLayers: { value: 9 } };
  craterTier(u, { hullDetail: 0 });
  assert.deepEqual([u.uParallax.value, u.uLayers.value], [0, 1]);
  craterTier(u, { hullDetail: 1 });
  assert.deepEqual([u.uParallax.value, u.uLayers.value], [1, 2]);
});

test('a breach catches fire, starves, and takes again in a failing ship', () => {
  const m = { penetrated: true, vent: 'atmo', severity: 0.8, seed: 77 };
  assert.equal(breachBurn(m, -1), 0);
  assert.equal(breachBurn(m, 0), 0);
  assert.equal(breachBurn({ ...m, penetrated: false }, 2, 1), 0);
  assert.ok(breachBurn(m, 1) > 0.3);
  assert.equal(breachBurn(m, 60), 0, 'nothing left to burn');
  let last = Infinity;
  for (let t = 0.6; t < 60; t += 0.4) { const b = breachBurn(m, t); assert.ok(b <= last && b <= 1); last = b; }
  assert.ok(breachBurn(m, 60, 0.95) > 0.4 && breachBurn(m, 60, 0.95) > breachBurn(m, 60, 0.6));
  assert.ok(breachBurn({ ...m, vent: 'fuel' }, 12) > breachBurn({ ...m, vent: 'coolant' }, 12));
});

test('the casing beats faster toward the end, on the same beat from any seek', () => {
  const sd = { dyingStart: 10, deathTime: 30, dyingEvent: null };
  assert.equal(reactorPulseAt(sd, 9.9), 0);
  assert.equal(reactorPulseAt(sd, 30), 0);
  assert.equal(reactorPulseAt({ dyingStart: null, deathTime: null }, 5), 0);
  const beats = (a, b) => {
    let n = 0;
    for (let t = a; t < b; t += 0.01) {
      const x = reactorPulseAt(sd, t);
      assert.ok(x >= 0 && x <= 1);
      if (x > 0.5 && reactorPulseAt(sd, t - 0.01) <= 0.5) n++;
    }
    return n;
  };
  assert.ok(beats(25, 29.9) > 1.5 * beats(11, 15.9));
  // live mode does not know the end yet
  assert.ok(Number.isFinite(reactorPulseAt({ dyingStart: 10, deathTime: null, dyingEvent: { t: 10, fuse: null } }, 12)));
});

test('arcs: struck anew on every beat, a pure function of time, dark at level 0', () => {
  const feet = [{ p: V(0, 1, 0), n: V(0, 1, 0), rim: 0.1 }, { p: V(1, 0, 2), n: V(1, 0, 0), rim: 0 }];
  const g = arcGeometry(), h = arcGeometry();
  assert.equal(g.attributes.position.count, ARCS * ARC_POINTS * 2);
  assert.equal(strikeArcs(g, feet, 42, 5, 0, 2), false);
  assert.equal(strikeArcs(g, [], 42, 5, 1, 2), false);
  let lit = 0;
  for (let t = 5; t < 8; t += 1 / 88) {
    if (strikeArcs(g, feet, 42, t, 1, 2)) lit++;
    for (const x of g.attributes.position.array) assert.ok(Number.isFinite(x) && Math.abs(x) < 4);
  }
  assert.ok(lit > 60);
  strikeArcs(h, feet, 42, 6.3, 1, 2);
  strikeArcs(g, feet, 42, 6.3, 1, 2);
  // (unlit arcs keep stale points, their zero direction hides them)
  assert.deepEqual(g.attributes.aDir.array, h.attributes.aDir.array);
});

test('fire and sparks are bounded, and lighter on phones', () => {
  const full = fireGeometry(FIRE_CAP), phone = fireGeometry(FIRE_CAP, true);
  assert.equal(full.instanceCount, 0);
  assert.ok(phone.index.count < 0.5 * full.index.count);
  assert.ok(full.index.count / 3 * FIRE_CAP < 2000, 'triangles of a ship burning everywhere');
  assert.ok(full.userData.tongueIndices < full.index.count);
  assert.equal(sparkGeometry(10).index.count, 60);
});

test('plates are labelled from the drawn joints, across the tile border', () => {
  // two vertical joints: the area left of the first and right of the second is one plate
  const n = 32, f = labelPlates((x) => (x === 8 || x === 20 ? 1 : 0), n);
  assert.equal(f[8], 0);
  assert.equal(f[20 + 5 * n], 0);
  assert.equal(f[2], f[30 + 9 * n], 'the plate wraps');
  assert.notEqual(f[2], f[12]);
  for (const v of f) assert.ok(v === 0 || (v >= 0.36 && v <= 1));
  assert.ok(plateField(null).image.data[0] > 0, 'without maps: one neutral plate');
  const a = shardPixels(48, 3);
  assert.deepEqual(a, shardPixels(48, 3));
  assert.notDeepEqual(a, shardPixels(48, 4));
});

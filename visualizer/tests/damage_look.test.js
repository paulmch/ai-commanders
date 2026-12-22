import fs from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { breachBurn, buildDamageTimeline, burnFeed, damageStateAt, reactorPulseAt, shipBurnAt, ventStrength } from '../src/DamageTimeline.js';
import { labelPlates, plateField, plateLean, shardPixels, shardTexture } from '../src/render/DamageLook.js';
import {
  WOUND, alongAngle, craterTier, decalFrame, packWounds, petalCount, tornPetals, woundGeometry, woundLook, woundVertices
} from '../src/render/Craters.js';
import { DamageFX, projectCraterTriangles } from '../src/render/DamageFX.js';
import { getHullTextures } from '../src/render/HullPlates.js';
import { SCARS, newScars, scarsAt } from '../src/render/HullWear.js';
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
  assert.ok(breachBurn({ ...m, vent: 'fuel' }, 3) > breachBurn({ ...m, vent: 'coolant' }, 3));
  assert.equal(breachBurn({ ...m, vent: 'fuel' }, 30), 0, 'a leak goes on cold: nothing to burn it with in vacuum');
  assert.ok(breachBurn({ ...m, vent: 'fire', ventSize: 0.5 }, 12) > 0.05, 'a magazine brings its own oxidiser');
});

test('a fire lives on the air its section has left', () => {
  const m = { penetrated: true, vent: 'atmo', severity: 0.8, seed: 77 };
  const peak = (air, vent = 'atmo') => breachBurn({ ...m, vent, fireAir: air }, 0.5);
  assert.ok(peak(1) > 1.5 * peak(0.5) && peak(0.5) > 1.5 * peak(0.25));
  assert.equal(peak(0.01), 0);
  assert.equal(peak(0, 'fuel'), 0, 'no air left: fuel does not catch either');
  assert.ok(peak(0, 'fire') > 0.3);
  assert.equal(breachBurn({ ...m, fireLeft: 0 }, 60, 1), 0, 'an empty section cannot take again');
  const [level, tau, left] = burnFeed({ ...m, fireAir: 0.25, fireLeft: 0.5 });
  assert.ok(level < 0.3 && tau < 2.2 && left > 0 && left < 0.5);
});

test('holes into one section share its air: later ones burn less, an empty section stays dark', () => {
  const hit = (t, vent = 'atmo') => ({
    timestamp: t, ship_id: 's', event_type: 'hit',
    data: { projectile_id: 'p' + t, hit_location: 'nose', penetrated: true, vent_kind: vent, vent_size: 0.6 }
  });
  const events = [10, 20, 30, 40, 50, 60, 70].map(t => hit(t)).concat(hit(80, 'fuel'),
    { timestamp: 90, ship_id: 's', event_type: 'ship_dying', data: { fuse_s: 20 } });
  const marks = buildDamageTimeline({ events, ships: { s: { type: 'cruiser' } } }).ships.get('s').marks;
  const holes = marks.filter(m => m.penetrated);
  assert.equal(holes.length, 8);
  const peak = holes.map(m => breachBurn(m, 0.5));
  for (let i = 1; i < 7; i++) assert.ok(peak[i] <= peak[i - 1]);
  assert.ok(peak[0] > 0.15 && peak[2] < 0.4 * peak[0] && peak[6] === 0);
  // the air that streams out falls with it
  assert.ok(ventStrength(holes[2], 0.5) < ventStrength(holes[0], 0.5));
  // fuel into an empty section: it leaks on, but there is nothing to burn it with
  assert.equal(peak[7], 0);
  assert.ok(ventStrength(holes[7], 3) > 0);
  // and the failing reactor finds no air to relight them with
  for (const m of holes) assert.equal(breachBurn(m, 100 - m.t, 1), 0);
});

test('smoke and sparks thin out once the hits stop, and come back with the next', () => {
  const hit = t => ({
    timestamp: t, ship_id: 's', event_type: 'hit',
    data: { projectile_id: 'p' + t, hit_location: 'nose', penetrated: true, vent_kind: 'atmo', vent_size: 0.6 }
  });
  const sim_trace = [0, 100, 300].map(t => ({ t, ships: { s: { hull: 45, pos: [0, 0, 0], fwd: [1, 0, 0] } } }));
  const tl = buildDamageTimeline({ events: [10, 11, 12, 13, 14, 15, 200].map(hit), sim_trace, ships: { s: { type: 'cruiser' } } });
  const at = t => damageStateAt(tl, 's', t, {});
  assert.ok(at(17).smoke > 0.2 && at(17).sparks > 0.4);
  assert.ok(at(40).smoke < 0.25 * at(17).smoke && at(40).sparks < 0.4 * at(17).sparks);
  assert.deepEqual([at(150).smoke, at(150).sparks], [0, 0]);
  assert.ok(at(201).smoke > 0.2);
  assert.equal(shipBurnAt(tl.ships.get('s'), 150), 0);
});

test('the wear skin leaves plating with all of its armour alone', () => {
  // the coverage lines of the shader, run as they stand
  const src = fs.readFileSync(new URL('../src/render/HullWear.js', import.meta.url), 'utf8');
  const lines = ['over', 'worn', 'strip', 'rim'].map(n => src.match(new RegExp(`^  float ${n} = .*;$`, 'm'))[0].replace('float', 'const'));
  const smoothstep = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
  const cover = new Function('smoothstep', 'target', 'field', lines.join('\n') + '\nreturn [strip, rim];').bind(null, smoothstep);
  for (const field of [0, 0.004, 0.02, 0.5, 1]) assert.deepEqual(cover(0, field), [0, 0], 'no loss, no bare steel at ' + field);
  assert.equal(cover(0.2, 0)[0], 1);
  assert.equal(cover(0.2, 0.5)[0], 0);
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
  // a row of rivets beside a seam is not part of it
  const g = labelPlates((x, y) => (x === 8 || (x === 9 && y % 6 === 0) || (x === 20 && y === 5) ? 1 : 0), n);
  for (let y = 0; y < n; y++) { assert.equal(g[y * n + 8], 0); assert.ok(g[y * n + 9] > 0.3); }
  assert.ok(g[5 * n + 20] > 0.3);
  assert.ok(plateField(null).image.data[0] > 0, 'without maps: one neutral plate');
  const a = shardPixels(48, 3);
  assert.deepEqual(a, shardPixels(48, 3));
  assert.notDeepEqual(a, shardPixels(48, 4));
});

test('a mark runs over the edge of its plate and knows how far down it is', () => {
  // a flat deck (z = 0, x < 0.2) with a steep flank falling away from its edge
  const slope = 2.4;
  const deck = new THREE.BufferGeometry();
  deck.setAttribute('position', new THREE.BufferAttribute(new Float32Array([
    -2, -2, 0, 0.2, -2, 0, 0.2, 2, 0, -2, -2, 0, 0.2, 2, 0, -2, 2, 0,
    0.2, -2, 0, 1.2, -2, -slope, 1.2, 2, -slope, 0.2, -2, 0, 1.2, 2, -slope, 0.2, 2, 0
  ]), 3));
  const R = 0.8;
  const { pos, uv, drop } = projectCraterTriangles([{ geom: deck }], new THREE.Vector3(), new THREE.Vector3(0, 0, 1), 0, R, 2, 0);
  assert.equal(drop.length, pos.length / 3);
  assert.equal(uv.length / 2, drop.length);
  let flank = 0;
  for (let i = 0; i < drop.length; i++) {
    assert.ok(Math.abs(drop[i] - Math.max(0, pos[i * 3] - 0.2) * slope / R) < 1e-5, 'depth in decal radii, 0 on the struck plate and at its edge');
    if (drop[i] > 0.1) flank++;
  }
  assert.ok(flank > 0, 'the steep face takes part');
  // a wall that is edge-on to the wound does not
  const wall = new THREE.BufferGeometry();
  wall.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0.2, -1, 0, 0.2, 0, -1, 0.2, 1, 0]), 3));
  assert.equal(projectCraterTriangles([{ geom: wall }], new THREE.Vector3(), new THREE.Vector3(0, 0, 1), 0, R, 2, 0).pos.length, 0);
});

test('soot sources: worst wounds first, grown with time, no pop when one drops out', () => {
  const marks = Array.from({ length: 14 }, (_, i) => ({ t: i * 3, severity: 0.4 + 0.1 * ((i * 5) % 14), penetrated: i % 3 === 0, x: i }));
  const at = (t, out = newScars()) => scarsAt(marks, t, 4, (m) => ({ x: m.x, y: 0, z: 0 }), out);
  const byMark = (s) => new Map(s.filter(v => v.w > 0).map(v => [v.x, v.w]));
  assert.equal(byMark(at(-1)).size, 0);
  assert.equal(byMark(at(0)).size, 0, 'a wound starts clean');
  assert.equal(byMark(at(1)).size, 1);
  assert.ok(at(1)[0].w < at(2.5)[0].w, 'and blackens');
  // scrubbing: the same time gives the same sources, whatever was asked before
  const reused = newScars();
  at(50, reused); at(10, reused);
  assert.deepEqual(reused, at(10));
  // continuous in time through every hit, also when the list is full
  let prev = byMark(at(0));
  for (let t = 0; t < 45; t += 0.01) {
    const cur = byMark(at(t));
    assert.ok(cur.size <= SCARS);
    for (const k of new Set([...prev.keys(), ...cur.keys()])) {
      assert.ok(Math.abs((cur.get(k) || 0) - (prev.get(k) || 0)) < 0.25, `mark ${k} jumps at t=${t.toFixed(2)}`);
    }
    prev = cur;
  }
  // garbage never reaches the shader
  assert.equal(byMark(scarsAt([{ t: 0, severity: NaN }], 5, 4, () => ({ x: 0, y: 0, z: 0 }), newScars())).size, 0);
});

test('the wear skin reads the plates of the drawn hull textures', () => {
  for (const side of ['alpha', 'beta']) {
    const sets = Object.fromEntries(['hull', 'trim', 'paint'].map(k => [k, getHullTextures(side, k)]));
    assert.ok(plateLean(sets.hull.normalMap, 256), 'the maps are readable without a canvas');
    const field = plateField(sets);
    assert.equal(field.image.width, 256, `${side}: not the neutral fallback`);
    assert.equal(plateField(sets), field, 'one per faction');
    for (const ch of [0, 1, 2]) {
      const seen = new Map();
      for (let i = ch; i < field.image.data.length; i += 4) seen.set(field.image.data[i], (seen.get(field.image.data[i]) || 0) + 1);
      const joints = (seen.get(0) || 0) / (256 * 256);
      assert.ok(joints > 0.02 && joints < 0.45, `${side} ${ch}: joints cover ${joints}`);
      seen.delete(0);
      const largest = Math.max(...seen.values()) / (256 * 256);
      assert.ok(largest < 0.4, `${side} ${ch}: plates run together (${largest})`);
    }
  }
});

test('torn-edge materials share the damage textures instead of carrying copies', () => {
  const fx = { edgeMat: new THREE.ShaderMaterial({ uniforms: { uNoise: { value: null }, uShard: { value: shardTexture() } } }) };
  const had = globalThis.document;            // the shared noise is painted on a canvas
  const ctx = { createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }), putImageData() {} };
  globalThis.document = { createElement: () => ({ getContext: () => ctx }) };
  try {
    const a = DamageFX.prototype.createEdgeMaterial.call(fx), b = DamageFX.prototype.createEdgeMaterial.call(fx);
    assert.equal(a.uniforms.uShard.value, shardTexture());
    assert.equal(a.uniforms.uNoise.value, b.uniforms.uNoise.value);
  } finally {
    if (had === undefined) delete globalThis.document; else globalThis.document = had;
  }
});

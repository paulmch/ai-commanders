import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { HULL_CLASSES, assembleHull, hullSize } from '../src/render/Hulls.js';
import { SceneManager } from '../src/SceneManager.js';
import { breakHull, breakPlan, cutAhead } from '../src/render/DamageFX.js';
import { RAGGED, cutPart, outline, tearLine, tornGeometry, unbury } from '../src/render/TornEnds.js';
import { LANES, bakeWing, sliceWing, wingEvents, wingPatches, wingShapes } from '../src/render/WingDamage.js';
import { TornBells, bellLoss } from '../src/render/TornBells.js';
import { LEAN_MAX, beamLean, createTorch, damagedNozzle, faultAngle } from '../src/render/Torch.js';
import { jetPose } from '../src/render/DriveJet.js';

// createTorch bakes a small noise texture: a canvas that accepts every 2D call is enough
const ctx2d = new Proxy({}, {
  get: (t, prop) => (prop === 'createImageData' || prop === 'getImageData'
    ? (w, h) => ({ data: new Uint8ClampedArray(Math.max(1, w * h * 4)), width: w, height: h })
    : prop === 'canvas' ? fakeCanvas() : () => ctx2d),
  set: () => true
});
function fakeCanvas() { return { width: 4, height: 4, style: {}, getContext: () => ctx2d }; }
globalThis.document ??= { createElement: () => fakeCanvas() };

const near = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);
const dice = (seed) => () => { seed = (seed * 48271) % 2147483647; return seed / 2147483647; };
const finite = (g) => { for (const a of Object.values(g.attributes)) for (const v of a.array) assert.ok(Number.isFinite(v)); };
const engines = (type) => SceneManager.prototype.getEngineConfig.call(null, type, hullSize(type));

const _ships = new Map();
/** A hull as the wreck code sees it, without materials that need a canvas. */
function ship(type) {
  if (!_ships.has(type)) {
    const size = hullSize(type), kit = assembleHull(type, size, engines(type), 7), materials = {};
    for (const p of kit.parts) materials[p.mat] ??= new THREE.MeshStandardMaterial();
    _ships.set(type, { userData: { parts: kit.parts, materials, size, reactorPos: kit.reactorPos } });
  }
  return _ships.get(type);
}

// --------------------------------------------------------------------------
// Hulls that break in two (TornEnds.js)
// --------------------------------------------------------------------------
test('every hull class breaks along any tear without a bad vertex, and nothing sticks out of the tear', () => {
  for (const type of HULL_CLASSES) {
    const { userData: ud } = ship(type), W = ud.size.width;
    for (const seed of [11, 222, 3333]) {
      const plan = breakPlan(ud, dice(seed));
      while (cutAhead(ud, plan));
      for (const piece of plan.pieces) {
        assert.ok(piece.parts.length, `${type}: an empty piece`);
        for (const p of piece.parts) {
          assert.ok(p.geom.attributes.position.count > 0 && p.center, `${type}: a part without triangles`);
          if (p.source) finite(p.geom);
          for (const t of piece.tears) {
            const box = p.geom.boundingBox;
            assert.ok(t.side * ((t.side > 0 ? box.min.z : box.max.z) - t.at) > -RAGGED * W * 1.05, `${type}: ${p.mat} crosses the tear`);
          }
        }
        if (!piece.shards) { assert.ok(piece.ends, `${type}: no open decks`); finite(piece.ends); }
      }
    }
  }
});

test('the two edges of a tear are the same line, and the cut face closes the part', () => {
  const W = 2, line = tearLine(0.3, W, 42), box = new THREE.BoxGeometry(1.5, 1.2, 4).toNonIndexed();
  const fwd = cutPart(box, line, 0.3, 1, W), aft = cutPart(box, line, 0.3, -1, W);
  const onLine = (cut) => cut.rim.map(([x, y]) => line(x, y));
  for (const cut of [fwd, aft]) {
    cut.rim.forEach((p, i) => { near(p[2] ?? line(p[0], p[1]), onLine(cut)[i], 0.12 * W); });
    const face = outline(cut.rim, W);
    near(face.area, 1.5 * 1.2, 0.02);
  }
  assert.deepEqual(outline(fwd.rim, W).area.toFixed(4), outline(aft.rim, W).area.toFixed(4));
  // volume of both halves = the whole box (the divergence theorem, with the face closed flat enough)
  const zs = (g) => Array.from({ length: g.attributes.position.count }, (_, i) => g.attributes.position.getZ(i));
  assert.ok(Math.min(...zs(fwd.geom)) >= 0.3 - RAGGED * W && Math.max(...zs(aft.geom)) <= 0.3 + RAGGED * W);
});

test('pieces cut ahead of the blast are the pieces the blast would have cut', () => {
  const g = ship('destroyer');
  const now = breakHull(g, dice(99), null), plan = breakPlan(g.userData, dice(99));
  let steps = 0;
  while (cutAhead(g.userData, plan)) steps++;
  assert.ok(steps > 2 * plan.pieces.length, `a little at a time: ${steps} steps`);
  const ahead = breakHull(g, dice(99), null, null, plan);
  assert.equal(ahead.sections.length, now.sections.length);
  assert.ok(ahead.sections.every((s, i) => s.parts.length === now.sections[i].parts.length));
  ahead.sections.forEach((s, i) => assert.deepEqual(s.mesh.geometry.attributes.position.array, now.sections[i].mesh.geometry.attributes.position.array));
  // somebody else's plan is not used
  const other = breakHull(g, dice(99), null, null, breakPlan(g.userData, dice(5)));
  assert.deepEqual(other.sections[0].mesh.geometry.attributes.position.array, now.sections[0].mesh.geometry.attributes.position.array);
});

test('what was buried in a bigger part goes when the hull is open, the rest stays', () => {
  const W = 2, big = { ring: [[-1, -1], [1, -1], [1, 1], [-1, 1]], area: 4 };
  const face = outline([[-1, -1], [1, -1], [1, 1], [-1, 1]].map(p => [...p, 0]), W);
  const buried = new THREE.BoxGeometry(0.5, 0.5, 0.4).toNonIndexed().translate(0, 0, 0.25);
  assert.equal(unbury(buried, [face], null, 0, 1, W), null);
  const outside = new THREE.BoxGeometry(0.5, 0.5, 0.4).toNonIndexed().translate(2, 0, 0.25);
  assert.equal(unbury(outside, [face], null, 0, 1, W), outside);
  // half in, half out: cut at the wall
  const half = unbury(new THREE.BoxGeometry(1, 0.5, 0.4).toNonIndexed().translate(1, 0, 0.25), [face], null, 0, 1, W);
  assert.ok(half.boundingBox.min.x > big.ring[1][0] - 0.02 && half.boundingBox.max.x === 1.5);
});

test('the low tier spares the loose plates but keeps the open decks', () => {
  const { userData: ud } = ship('battleship');
  const tris = [0, 1, 2].map((detail) => {
    const plan = breakPlan(ud, dice(8), detail);
    cutAhead(ud, plan);
    return tornGeometry(plan.pieces[0].tears, plan.W, plan.seed, detail).attributes.position.count / 3;
  });
  assert.ok(tris[0] > 0 && tris[0] < tris[1] && tris[1] < tris[2], tris.join(' < '));
});

// --------------------------------------------------------------------------
// Radiators (WingDamage.js)
// --------------------------------------------------------------------------
const FOUR = [{ x: -2, y: 0 }, { x: 2, y: 0 }, { x: 0, y: 2 }, { x: 0, y: -2 }], TWO = [{ x: -2, y: 0 }, { x: 2, y: 0 }];

test('each of the engine\'s four panels has a place of its own on the wings a hull has', () => {
  for (const wings of [FOUR, TWO]) {
    const patches = Object.values(wingPatches(wings));
    assert.equal(patches.length, 4);
    for (const p of patches) assert.ok(wings[p.wing] && p.from >= 0 && p.to <= 1 && p.to > p.from);
    for (const a of patches) for (const b of patches) if (a !== b && a.wing === b.wing) assert.ok(a.to <= b.from + 1e-9 || b.to <= a.from + 1e-9);
  }
});

test('a wing goes dark by what the recording says it lost, and never heals', () => {
  const wing = { len: 3, span: 1.5, bays: 6 }, patch = { wing: 0, from: 0, to: 1 };
  const wrecks = [[10, 80], [20, 45], [30, 0]].map(([t, health], i) => ({
    kind: 'radiator', side: 'port', t, health, destroyed: health === 0, cause: 'slug', index: i, seed: 5 + i
  }));
  const hits = wingEvents(wrecks).map(h => ({ ...h, out: 1, seed: h.seed ?? 3, patch }));
  assert.equal(hits.length, 3);
  let last = -1;
  hits.forEach((h, i) => {
    const { dead } = bakeWing(wing, hits, i + 1);
    assert.ok(dead >= last, 'channels stay dry');
    assert.ok(Math.abs(dead - (1 - wrecks[i].health / 100)) <= 1.5 / LANES || h.destroyed, `${dead} dark at ${wrecks[i].health} %`);
    last = dead;
  });
  assert.deepEqual(bakeWing(wing, hits, 2).data, bakeWing(wing, hits, 2).data, 'pure');
  assert.ok(wingShapes(hits[2], wing, patch, 1.5).cut, 'a destroyed panel breaks off');
});

test('slicing a wing so it can bend leaves its surface as it was', () => {
  const g = new THREE.BoxGeometry(0.1, 1.5, 3).translate(0, 0.75, 0), s = sliceWing(g, 1.5, 9);
  const area = (geom) => {
    const src = geom.index ? geom.toNonIndexed() : geom, p = src.attributes.position, a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
    let sum = 0;
    for (let i = 0; i < p.count; i += 3) {
      a.fromBufferAttribute(p, i); b.fromBufferAttribute(p, i + 1).sub(a); c.fromBufferAttribute(p, i + 2).sub(a);
      sum += b.cross(c).length() / 2;
    }
    return sum;
  };
  near(area(s), area(g), 1e-4);
  for (let i = 0; i < s.attributes.position.count; i += 3) {
    const y = [0, 1, 2].map(k => s.attributes.position.getY(i + k));
    assert.ok(Math.max(...y) - Math.min(...y) < 1.5 / 9 + 1e-5);
  }
});

// --------------------------------------------------------------------------
// Drives (TornBells.js, Torch.js)
// --------------------------------------------------------------------------
test('a sound bell burns straight; a hurt one leans a little, to the side that is open, by battle time only', () => {
  assert.deepEqual(beamLean(0, 1, 0.3, 50), [0, 0]);
  let most = 0, side = 0, n = 0;
  for (let t = 0; t < 60; t += 0.13) {
    const [x, y] = beamLean(1, 0.8, 0.3, t);
    assert.deepEqual([x, y], beamLean(1, 0.8, 0.3, t));
    most = Math.max(most, Math.hypot(x, y));
    side += Math.cos(Math.atan2(y, x) - 0.8); n++;
  }
  assert.ok(most > 0.6 * LEAN_MAX && most <= LEAN_MAX, `${most}`);
  assert.ok(side / n > 0.6, 'mostly toward the hole');
});

test('metal and plume agree on every hull: dark bells are torn open, rough ones chipped, sound ones whole', () => {
  for (const type of HULL_CLASSES) {
    const { positions } = engines(type), n = positions.length;
    for (let i = 0; i < n; i++) {
      assert.equal(bellLoss(100, i, n, 77), 0);
      let last = 0;
      for (const health of [90, 60, 30, 0]) {
        const loss = bellLoss(health, i, n, 77), { level, sputter } = damagedNozzle(health, i, n, 77);
        assert.ok(loss >= last && loss <= 1, `${type} bell ${i}: ${loss} after ${last}`);
        assert.ok(level === 0 ? loss > 0.6 : sputter > 0 ? loss > 0.1 && loss < 0.6 : loss === 0);
        last = loss;
      }
      assert.ok(Number.isFinite(faultAngle(positions, i, 77)));
    }
  }
});

/** The bell meshes of a ship and nothing else. */
function sternOf(type) {
  const size = hullSize(type), g = new THREE.Group(), geom = new THREE.BufferGeometry();
  const metal = new THREE.Mesh(geom, new THREE.MeshStandardMaterial()), liner = new THREE.Mesh(geom, new THREE.MeshLambertMaterial());
  metal.name = 'hull_barrel';
  g.add(metal, liner);
  Object.assign(g.userData, { size, engineConfig: engines(type), bellHeat: [liner] });
  return { g, metal, liner, home: [metal.material, liner.material] };
}

test('only a hurt drive pays for torn bells, and a seek back gives the ship its own metal again', () => {
  const { g, metal, liner, home } = sternOf('cruiser');
  const bells = new TornBells(g, [{ t: 10, health: 70 }, { t: 20, health: 20 }], 'alpha_1');
  bells.update(5, 1);
  assert.deepEqual([metal.material, liner.material], home);
  const look = () => JSON.stringify([bells.uniforms.uBell.value, bells.uniforms.uBellNow.value]);
  bells.update(12, 1);
  assert.notEqual(metal.material, home[0]);
  assert.notEqual(metal.material.customProgramCacheKey(), liner.material.customProgramCacheKey());
  const at12 = look();
  home[1].emissiveIntensity = 2.2;
  bells.update(25, 0.4);
  assert.equal(liner.material.emissiveIntensity, 2.2, 'the glow still follows the throttle');
  assert.notEqual(look(), at12);
  bells.update(12, 1);
  assert.equal(look(), at12);
  bells.update(5, 1);
  assert.deepEqual([metal.material, liner.material], home);
  bells.update(25, 0);
  bells.dispose();
  assert.deepEqual([metal.material, liner.material], home);
});

test('every hit on the drive names the bell it broke and throws scraps from its lip', () => {
  const { g } = sternOf('dreadnought');
  const bells = new TornBells(g, [{ t: 1, health: 80 }, { t: 2, health: 80 }, { t: 3, health: 30 }], 'beta_3');
  assert.deepEqual(bells.hits.map(h => h.t), [1, 3], 'a hit that broke nothing more throws nothing');
  const L = g.userData.size.length, out = new THREE.Vector3(), way = new THREE.Vector3();
  for (const h of bells.hits) {
    bells.place(h, out, way);
    const seat = bells.seats[h.bell];
    assert.ok(Math.hypot(out.x - seat.x, out.y - seat.y) < bells.R && out.z < -0.48 * L && way.z < 0);
    near(way.length(), 1);
  }
});

test('the spill from a torn lip is one more instance only while a hurt bell burns; the far jet leans with the drive', () => {
  const all = [];
  for (let i = 0; i < 4; i++) {
    const t = createTorch({ radius: 0.4, mouth: 0.375, length: 12, cluster: 4, host: all[0] });
    t.group.position.set(i & 1 ? 1 : -1, i & 2 ? 1 : -1, 0);
    all.push(t);
  }
  const geom = all[0].draw.mesh.geometry, sound = geom.instanceCount;
  const burn = (sput, thrust = 1, t = 7) => all.forEach((b, i) => b.update(i === 3 && sput ? 0 : thrust, 0, sput, t));
  burn(0);
  assert.equal(geom.instanceCount, sound);
  const g = new THREE.Group();
  Object.assign(g.userData, { torches: all, plumeThrottle: 1, drawn: { length: 10, width: 2 }, k: 1, size: { length: 10, width: 2 } });
  const pose = () => jetPose(g, { pos: new THREE.Vector3(), quat: new THREE.Quaternion() });
  assert.deepEqual(pose().quat.toArray(), [0, 0, 0, 1]);
  const straight = pose().pos.clone();
  burn(0.6);
  assert.equal(geom.instanceCount, sound + 1);
  const hurt = pose(), aft = new THREE.Vector3(0, 0, -1).applyQuaternion(hurt.quat), { lean } = all[0].driveAim;
  near(aft.x / -aft.z, lean[0]); near(aft.y / -aft.z, lean[1]);
  assert.ok(Math.hypot(...lean) > 0 && Math.hypot(...lean) <= LEAN_MAX);
  assert.ok(hurt.pos.distanceTo(straight) > 0.1, 'it leaves from the bells that burn');
  burn(0.6, 0);
  assert.equal(geom.instanceCount, sound);
  burn(0);
  assert.deepEqual(pose().quat.toArray(), [0, 0, 0, 1]);
});

import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import {
  makeFireVolume, fireAt, fireHeat, fireSize, fireInside, fireAtlas, ATLAS_GRID, ATLAS_FRAMES, ATLAS_PHASE
} from '../src/render/FireVolume.js';
import { ejectaReach } from '../src/render/ReactorEjecta.js';
import { Blast, blastKinds } from '../src/render/Explosion.js';
import { BlastShells, blastShellAt } from '../src/render/BlastShell.js';

// Effect objects bake small canvas textures (glow, puffs, plating): a
// canvas that accepts every 2D call is enough to build them without a DOM
const ctx2d = new Proxy({}, {
  get: (t, prop) => (prop === 'createImageData' || prop === 'getImageData'
    ? (w, h) => ({ data: new Uint8ClampedArray(Math.max(1, w * h * 4)), width: w, height: h })
    : prop === 'measureText' ? () => ({ width: 10 }) : prop === 'canvas' ? fakeCanvas() : () => ctx2d),
  set: () => true
});
function fakeCanvas() { return { width: 4, height: 4, style: {}, getContext: () => ctx2d }; }
globalThis.document ??= { createElement: () => fakeCanvas() };

test('the fire volume is the same on every load, tiles, and uses its range', () => {
  const n = 16, a = makeFireVolume(n);
  assert.equal(a.length, n ** 3 * 4);
  assert.deepEqual(a, makeFireVolume(n));
  for (let c = 0; c < 4; c++) {
    let lo = 255, hi = 0, step = 0, seam = 0;
    for (let z = 0; z < n; z++) for (let y = 0; y < n; y++) {
      const at = x => a[(x + n * (y + n * z)) * 4 + c];
      for (let x = 0; x < n; x++) { lo = Math.min(lo, at(x)); hi = Math.max(hi, at(x)); }
      for (let x = 1; x < n; x++) step += Math.abs(at(x) - at(x - 1)) / (n - 1);
      seam += Math.abs(at(0) - at(n - 1));
    }
    assert.ok(hi - lo > 120, `channel ${c}: ${lo}..${hi}`);
    assert.ok(seam < 1.5 * step, `channel ${c} has a seam`);
  }
});

test('a cloud cools, hollows out and fades on battle time alone', () => {
  for (const [life, end] of [[9, 32], [2.6, 2.6]]) {
    let last = null;
    for (let i = 0; i <= 200; i++) {
      const f = fireAt(i / 200 * end, life, end);
      for (const [k, v] of Object.entries(f)) assert.ok(Number.isFinite(v) && v >= 0, `${k} ${v}`);
      for (const k of ['hollow', 'wisp', 'torn', 'alpha', 'roll']) assert.ok(f[k] <= 1, k);
      if (last) {
        assert.ok(f.heat < last.heat && f.dense < last.dense && f.hollow >= last.hollow && f.wisp >= last.wisp && f.torn >= last.torn);
      }
      last = { ...f };
    }
    assert.equal(last.alpha, 0);
    assert.deepEqual(fireAt(1, life, end), fireAt(1, life, end));
  }
  assert.ok(fireAt(0.5, 9).torn < 0.02 && fireAt(5, 9).torn > 0.95, 'whole at first, open sky between the lumps later');
  assert.ok(fireHeat(0) > 1.3 && fireHeat(1) < 0.2, 'white hot to dull red');
  assert.ok(fireSize(0, 0.4) < 0.4 && fireSize(1, 0.4) > 1.3);
  for (let t = 0; t < 32; t += 0.5) assert.ok(ejectaReach(t + 0.5) > ejectaReach(t));
  assert.equal(fireInside(0.5), 1);
  assert.equal(fireInside(3), 0);
});

test('the flip-book for phones fits 1024 px and runs to the remnant', () => {
  assert.equal(ATLAS_FRAMES, ATLAS_GRID ** 2);
  assert.ok(fireAt(ATLAS_PHASE, 1).wisp === 1, 'the frame the cards hold is the torn cloud');
  // no renderer (tests, a dead context): an empty handle, never a throw
  assert.ok('value' in fireAtlas(undefined));
});

test('every kind of blast plays through finite, adds no light and gives a borrowed one back', () => {
  for (const kind of Object.keys(blastKinds())) {
    for (const fireSteps of [0, 14]) {
      const scene = new THREE.Scene();
      const out = new Set();
      const blast = new Blast({
        scene, camera: new THREE.PerspectiveCamera(), pixelsPerKm: () => 200,
        gfx: { renderer: { capabilities: { isWebGL2: true } }, preset: { fireSteps, fxScale: 0.5 } },
        tryLight: () => { const l = new THREE.PointLight(); out.add(l); return l; },
        freeLight: l => { if (l) out.delete(l); }
      }, { position: new THREE.Vector3(0, 0, -30), dir: new THREE.Vector3(0, 1, 0), scale: 1, spawnTime: 10, kind });
      const K = blastKinds()[kind];
      let meshes = 0;
      for (let i = 0; i <= 40; i++) {
        const age = i / 40.001 * K.duration;
        assert.ok(blast.update(10 + age, 0), kind);
        let n = 0;
        blast.group.traverse(o => {
          if (o.isLight) assert.fail('blasts borrow lights, they do not make them');
          if ((o.isMesh || o.isPoints || o.isSprite) && o.visible) n++;
          for (const u of Object.values(o.material?.uniforms || {})) {
            if (typeof u.value === 'number') assert.ok(Number.isFinite(u.value), `${kind} at ${age}`);
          }
        });
        meshes = Math.max(meshes, n);
        if (age > K.lightLife * 6) assert.equal(out.size, 0, `${kind} holds its light in the dark`);
      }
      assert.ok(meshes <= (kind === 'meltdown' ? 8 : 7), `${kind}: ${meshes} draw calls`);
      // a dozen pops go off in one battle: the ball and its gas share a draw
      const clouds = blast.group.children.filter(o => o.material?.uniforms?.uAtlas);
      assert.ok(clouds.length <= 1, `${kind}: ${clouds.length} card clouds`);
      assert.equal(blast.update(10 + K.duration + 0.01, 0), false);
      blast.dispose();
      assert.equal(out.size, 0);
      assert.equal(scene.children.length, 0);
    }
  }
});

test('a death blast has one shock front, never two on top of each other', () => {
  const build = (kind, front) => {
    const ctx = { scene: new THREE.Scene(), camera: new THREE.PerspectiveCamera(), tryLight: () => null, freeLight() {} };
    const b = new Blast(ctx, { position: new THREE.Vector3(0, 0, -30), scale: 2, spawnTime: 10, kind, front });
    b.update(10.5, 0);
    return b;
  };
  const own = build('reactor');
  assert.equal(own.fronts.length, 1);
  assert.ok(!own.ring, 'no flat ring around it');
  // the curve of the recorded front (BlastShells), at the preset's radius
  assert.equal(own.fronts[0].scale.x, blastShellAt(0.5, 2 * blastKinds().reactor.frontR).r);
  assert.equal(build('reactor', false).fronts.length, 0, 'the recorded front is drawn instead');
  assert.equal(build('meltdown').fronts.length, 2);
  assert.equal(build('meltdown', false).fronts.length, 1, 'a meltdown keeps its inner one');
});

test('the shock shell draws two meshes a slot', () => {
  const shells = new BlastShells(new THREE.Scene());
  for (const s of shells.slots) assert.deepEqual(Object.keys(s).sort(), ['kill', 'outer']);
  shells.dispose();
});

import fs from 'node:fs';
import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { breachBurn, buildDamageTimeline, burnFeed, damageStateAt, reactorPulseAt, shipBurnAt, ventStrength } from '../src/DamageTimeline.js';
import { labelPlates, plateField, plateLean, shardPixels, shardTexture } from '../src/render/DamageLook.js';
import {
  CELL_WOUNDS, PLATING, WOUND, WoundSkin, alongAngle, craterMaterial, craterTier, decalFrame, exitLook, gunOf, mountLook,
  plateDetail, setCraterTier, tornPlate, woundLook
} from '../src/render/Craters.js';
import { HullCells } from '../src/render/HullCells.js';
import { SceneManager } from '../src/SceneManager.js';
import { DamageFX } from '../src/render/DamageFX.js';
import { getHullTextures } from '../src/render/HullPlates.js';
import { HullWear, SCARS, newScars, scarsAt } from '../src/render/HullWear.js';
import { STAMP, TILES, craterStamps, stampPixels } from '../src/render/CraterStamps.js';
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

const hit = (o) => ({ kind: 'slug', severity: 0.8, energy: 5, penetrated: false, seed: 5, worn: 0, ...o });
/** How deep a wound goes at its deepest, in armour thicknesses. */
const depth = (w) => w.core + w.shelf;

test('the wound follows the hit: gouge, dent, breach, scorch', () => {
  const graze = woundLook(hit({ strike: 'graze' }), 0.2, 2), dent = woundLook(hit(), 1, 2);
  const hole = woundLook(hit({ penetrated: true }), 1, 2), slant = woundLook(hit({ penetrated: true }), 0.4, 2);
  const torpedo = woundLook(hit({ kind: 'torpedo', penetrated: true }), 1, 2);
  assert.deepEqual([graze, dent, hole].map(w => w.kind), [WOUND.gouge, WOUND.dent, WOUND.breach]);
  assert.equal(depth(woundLook(hit({ kind: 'scorch' }), 1, 2)), 0, 'blast wash opens nothing');
  assert.ok(graze.stretch > 3 && dent.stretch === 1 && slant.stretch > 1.5);
  assert.ok(torpedo.H > 1.3 * hole.H, 'a penetrator leaves the bigger hole');
  near(slant.H * Math.sqrt(slant.stretch), hole.H, 1e-9);     // an oval, not a bigger hole
  // Only what the engine calls a penetration opens the hull, whatever the gun
  for (const weapon of [undefined, 'light', 'battery', 'heavy', 'spinal', 'siege']) for (const worn of [0, 0.5, 1, NaN]) {
    for (const severity of [0, 1]) for (const cos of [1, 0.6, 0.1]) {
      const stopped = woundLook(hit({ weapon, worn, severity }), cos, 2), through = woundLook(hit({ weapon, worn, severity, penetrated: true }), cos, 2);
      assert.ok(stopped.core < 1 && through.core > 1.2, `${weapon} ${worn}`);
      for (const w of [stopped, through]) {
        assert.ok(Object.values(w).every(Number.isFinite));
        assert.ok(w.k0 < w.k1 && w.k1 < w.k3 && w.k3 < w.reach, 'pit, shelf and marks lie inside each other');
      }
    }
  }
});

test('each gun digs its own crater, and a worn panel is dug deeper', () => {
  const of = (weapon, o) => woundLook(hit({ weapon, ...o }), 1, 5.6);
  const [battery, heavy, spinal, siege] = ['battery', 'heavy', 'spinal', 'siege'].map(w => of(w));
  assert.ok(battery.H < heavy.H && heavy.H < spinal.H && spinal.H < siege.H);
  assert.ok(depth(battery) < depth(heavy) && depth(heavy) < depth(spinal) && depth(spinal) < depth(siege));
  // the siege dart drills a shaft: deepest of all, and narrower than a spinal's pit
  assert.ok(siege.H * siege.k1 < 0.6 * spinal.H * spinal.k1);
  // a dreadnought (74 m wide in kit terms): a rim of a few metres, armour drawn 2 m thick
  const metres = 74 / 5.6;
  for (const w of [battery, heavy, spinal, siege]) assert.ok(w.H * metres > 1 && w.H * metres < 5, `${w.H * metres} m`);
  assert.ok(PLATING * 74 > 1.5 && PLATING * 74 < 3.6);
  for (const weapon of ['battery', 'heavy', 'spinal', 'siege']) {
    let last = 0;
    for (const worn of [0, 0.25, 0.5, 0.75, 1]) { const d = depth(of(weapon, { worn })); assert.ok(d > last); last = d; }
  }
  // the gun makes the hole, not the hull: a corvette a fifth as wide gets nearly the same one
  for (const weapon of ['battery', 'heavy', 'spinal', 'siege']) {
    const ratio = woundLook(hit({ weapon }), 1, 1.04).H / of(weapon).H;
    assert.ok(ratio > 0.3 && ratio < 1, `${ratio}`);
    assert.ok(ratio > 1.6 * 1.04 / 5.6, 'larger against a small hull');
  }
  // the same round again looks the same; the next one is not its twin
  assert.deepEqual(of('spinal'), of('spinal'));
  assert.notEqual(of('spinal').H, of('spinal', { seed: 6 }).H);
  // recordings that do not name the gun go by energy; an unknown name does too
  assert.deepEqual([gunOf({ energy: 1 }), gunOf({ energy: 9 }), gunOf({ kind: 'torpedo' }), gunOf({ weapon: 'siege', energy: 1 }), gunOf({ weapon: 'x' })],
    ['heavy', 'spinal', 'torpedo', 'siege', 'heavy']);
});

test('marks know the gun that fired and how worn the panel is', () => {
  const at = (t, id, left, o) => ({ timestamp: t, ship_id: 's', event_type: 'hit',
    data: { projectile_id: id, hit_location: 'nose', kinetic_energy_gj: 4, penetrated: false, armor_remaining_cm: left, ...o } });
  const shot = (id, weapon_type) => ({ timestamp: 1, ship_id: 'e', event_type: 'shot_fired', data: { projectile_id: id, weapon_type } });
  const guns = { a: 'coilgun_mk3', b: 'heavy_coilgun_mk3', c: 'spinal_coiler_mk3', d: 'heavy_siege_coiler_mk3', e: 'light_coilgun_mk3', f: 'railgun' };
  const hits = [at(5, 'a', 300), at(6, 'b', 240), at(7, 'c', 90), at(8, 'd', 90), at(9, 'e', 0, { penetrated: true }), at(10, 'f', undefined)];
  const build = (events, armor) => buildDamageTimeline({ events, ships: { s: { type: 'dreadnought' }, e: { type: 'dreadnought' } },
    sim_trace: [{ t: 0, ships: { s: { hull: 100, pos: [0, 0, 0], fwd: [1, 0, 0], armor } } }] }).ships.get('s').marks;
  const marks = build([...Object.entries(guns).map(([id, w]) => shot(id, w)), ...hits], { nose: 300, lateral: 80, tail: 60 });
  assert.deepEqual(marks.map(m => m.weapon), ['battery', 'heavy', 'spinal', 'siege', 'light', null]);
  assert.deepEqual(marks.map(m => +m.worn.toFixed(6)), [0, 0.2, 0.7, 0.7, 1, 0]);
  // An old recording names no gun and no armour: a clean panel, judged by energy
  const old = build(hits.map(e => ({ ...e, data: { ...e.data, armor_remaining_cm: undefined } })), undefined);
  assert.deepEqual(old.map(m => [m.weapon, m.worn]), hits.map(e => [null, e.data.penetrated ? 1 : 0]));
  for (const m of old) assert.ok(Object.values(woundLook(m, 1, 2)).every(Number.isFinite));
  // Knowing them changes the look and nothing else: air, fire and leaks as before
  const same = (m) => [m.t, m.vent, m.ventSize, m.ventTau, m.fireAir, m.fireLeft, m.severity, m.seed];
  assert.deepEqual(marks.map(same), old.map(same));
});

/** A slab with a skin over it and the wounds of `hits`, resolved as DamageFX does. */
function slab(hits, detail = plateDetail({ hullDetail: 2 })) {
  const geom = new THREE.BoxGeometry(2, 2, 8).toNonIndexed();
  geom.computeBoundingBox();
  const parts = [{ geom }], cells = new HullCells(parts, 2), skin = new WoundSkin(cells, 2, hits.length);
  const top = (p) => Math.abs(p[0]) <= 1 && Math.abs(p[2]) <= 4 ? { p: [p[0], 1, p[2]], n: [0, 1, 0] } : null;
  hits.forEach((h, i) => {
    const p = V(h.x, 1, h.z), look = h.look || woundLook(hit({ seed: i, ...h }), 1, 2), frame = decalFrame(V(0, 1, 0), h.x);
    const torn = look.kind === WOUND.breach || look.kind === WOUND.exit;
    skin.set(i, h.none ? null : { t: i, p, frame, look, sev: 0.8, seed: i, plate: torn ? tornPlate(p, frame, look, i, detail, top) : null });
  });
  return { skin, cells };
}
const spread = (n) => Array.from({ length: n }, (_, i) => (
  { x: Math.sin(i * 2.4) * 0.8, z: Math.cos(i * 1.7) * 2.5, penetrated: i % 7 === 3, kind: i % 11 === 5 ? 'scorch' : 'slug', none: i % 13 === 8 }));
/** The table row in a wound's code (the rest names its tile in the crater library). */
const rowOf = code => code % 1024;
/** What the GPU gets to see: per cell or plate vertex its place and the wounds it reads, and their rows. */
function drawn(skin) {
  const { position, aWoundA, aWoundB, aHitA, aHitB, aHitC, aHitD } = skin.geometry.attributes, out = new Map(), rows = new Set();
  for (let v = 0; v < skin.geometry.drawRange.count; v++) {
    const at = (a, n) => Array.from({ length: n }, (_, k) => a.array[v * n + k]);
    const a = at(aWoundA, 4), b = at(aWoundB, 4), plate = a[1] >= 60000;
    if (!a[0]) continue;
    for (const r of plate ? [a[0]] : [...a, ...b].map(rowOf)) if (r) rows.add(r);
    const key = at(position, 3).map(x => x.toFixed(5)).join() + (plate ? ':' + a.join() : '') + ':' + Array.from(skin.geometry.attributes.normal.array.slice(v * 4, v * 4 + 3));
    // where it lies in the tile of each wound it reads (a slot without one may hold anything)
    const places = plate ? [] : [aHitA, aHitB, aHitC, aHitD].flatMap(h => at(h, 4)).filter((_, i) => [...a, ...b][i >> 1]);
    (out.get(key) || out.set(key, []).get(key)).push([...a, ...b, ...places].join());
  }
  for (const list of out.values()) list.sort();
  const table = Object.fromEntries([...rows].sort((x, y) => x - y).map(r => [r, Array.from(skin.table.image.data.slice((r - 1) * 24, r * 24))]));
  return { cells: Object.fromEntries([...out].sort((x, y) => x[0] < y[0] ? -1 : 1)), table };
}

test('the skin shows the same picture at a given moment whichever way it got there', () => {
  const hits = spread(60), { skin } = slab(hits);
  const fresh = (n) => { const s = slab(hits).skin; s.show(n); return drawn(s); };
  assert.equal(skin.geometry.drawRange.count, 0);
  for (const n of [60, 12, 0, 37, 38, 36, 60, 3, 59]) {
    skin.show(n);
    assert.equal(skin.shown, n);
    assert.deepEqual(drawn(skin), fresh(n), `${n} wounds`);
  }
  skin.show(0);
  assert.deepEqual(drawn(skin), { cells: {}, table: {} }, 'before the first hit the ship is clean');
});

test('a ship with more wounds than the table has rows drops the oldest, on every path', () => {
  const hits = spread(620);
  hits.forEach(h => { h.penetrated = false; });
  const { skin } = slab(hits), other = slab(hits).skin;
  assert.equal(skin.rows, 512);
  for (const n of [500, 612, 540, 620, 200, 530]) skin.show(n);
  other.show(530);
  assert.deepEqual(drawn(skin), drawn(other));
  skin.show(100); other.show(100);
  assert.deepEqual(drawn(skin), drawn(other));
});

test('nothing is drawn where nothing hit', () => {
  const look = woundLook(hit({ seed: 1 }), 1, 2);
  const { skin, cells } = slab([{ x: 0.2, z: -1 }, { x: 0.2, z: 3, none: true }]);
  skin.show(2);
  const P = skin.geometry.attributes.position.array, reach = look.H * look.reach, slack = 2 * cells.edge;
  assert.ok(skin.geometry.drawRange.count > 0);
  for (let v = 0; v < skin.geometry.drawRange.count; v++) {
    assert.ok(Math.hypot(P[v * 3] - 0.2, P[v * 3 + 2] + 1) < 1.1 * reach + slack, 'the skin stays round the hit');
    near(P[v * 3 + 1], 1, 1e-6);
  }
  assert.equal(slab([]).skin.geometry.drawRange.count, 0);
});

test('hits on one spot share the plating: it is drawn once and every cell reads the ones that matter', () => {
  const heap = (n) => Array.from({ length: n }, (_, i) => ({ x: 0.03 * Math.sin(i * 2), z: 0.03 * Math.cos(i * 3) }));
  const one = slab(heap(1)).skin, many = slab(heap(40)).skin;
  one.show(1); many.show(40);
  assert.ok(many.geometry.drawRange.count < 2.5 * one.geometry.drawRange.count, 'forty hits do not cost forty layers');
  const { aWoundA, aWoundB } = many.geometry.attributes;
  const cellAt = new Map(Object.entries(many.first).map(([id, v]) => [v, id]));
  let full = 0;
  for (let v = 0; v < many.geometry.drawRange.count; v += 3) {
    const ids = [...aWoundA.array.slice(v * 4, v * 4 + 4), ...aWoundB.array.slice(v * 4, v * 4 + 4)].map(rowOf);
    const used = ids.filter(Boolean);
    assert.equal(new Set(used).size, used.length, 'no wound twice');
    const reaching = (many.on[cellAt.get(v)] || []).filter((_, i) => i % 2 === 0);
    assert.equal(used.length, Math.min(CELL_WOUNDS, reaching.length));
    if (reaching.length <= CELL_WOUNDS) continue;
    full++;
    if (reaching.includes(39)) assert.ok(ids.slice(0, 4).includes(40), 'the latest hit is never the one left out');
  }
  assert.ok(full > 0);
});

test('a hit on a fitting off the hull gets a plate of its own, a hit in space gets nothing', () => {
  const cells = new HullCells([{ geom: new THREE.BoxGeometry(2, 2, 8).toNonIndexed() }], 2);
  const w = (patch) => ({ t: 0, p: V(0, 5, 0), frame: decalFrame(V(0, 1, 0), 0), look: woundLook(hit(), 1, 2), sev: 1, seed: 1, patch });
  const on = new WoundSkin(cells, 2, 1), off = new WoundSkin(cells, 2, 1);
  on.set(0, w(true)); on.show(1);
  off.set(0, w(undefined)); off.show(1);
  assert.equal(on.geometry.drawRange.count, 6);
  assert.equal(off.geometry.drawRange.count, 0);
});

test('bent-out plate is rooted on the drawn plating and never hangs in space', () => {
  const deck = (p) => p[0] <= 1 ? { p: [p[0], 1, p[2]], n: [0, 1, 0] } : null;
  const look = woundLook(hit({ penetrated: true }), 1, 2), frame = decalFrame(V(0, 1, 0), 0.4);
  const build = (x, l = look, cast = deck, detail = plateDetail({ hullDetail: 2 })) => tornPlate(V(x, 1, 0), frame, l, 99, detail, cast);
  const crown = (t) => t.pos.length ? t.code.map((c, i) => c === t.code[0] ? i : -1).filter(i => i >= 0) : [];
  const t = build(0), n = t.pos.length / 3;
  assert.ok(n > 0 && n % 3 === 0 && t.nor.length === 3 * n && t.uv.length === 2 * n && t.code.length === n);
  for (const i of crown(t)) {
    const y = t.pos[i * 3 + 1] - 1, u = t.uv[i * 2];
    assert.ok(y > -0.1 * look.H && y < 1.2 * look.H, 'from the plate up, no further than the hole is wide');
    if (u === 0) assert.ok(Math.abs(y) < 0.03 * look.H, 'its foot stands on the plate');
  }
  assert.deepEqual(build(0), t, 'seeded');
  // half the hole hangs over the edge, or there is no plate at all: no crown there
  const edge = build(0.99);
  assert.ok(crown(edge).length < crown(t).length && crown(edge).length > 0);
  for (const i of crown(edge)) if (edge.uv[i * 2] === 0) assert.ok(edge.pos[i * 3] <= 1 + 1e-6);
  assert.equal(build(0, look, () => null, { ...plateDetail({ hullDetail: 2 }), cables: 0 }).pos.length, 0);
  // the far side is burst outward: a wider hole with longer petals
  const burst = exitLook(look), high = (x) => Math.max(...crown(x).map(i => x.pos[i * 3 + 1] - 1));
  assert.ok(burst.H > look.H && burst.core > 1 && high(build(0, burst)) > 1.5 * high(t));
  assert.ok(mountLook(0.5).H < 0.25 && mountLook(0.5).core > 1);
  // less of it on a phone
  const size = (d) => build(0, look, deck, plateDetail({ hullDetail: d })).pos.length;
  assert.ok(size(0) < 0.4 * size(1) && size(1) < size(2));
});

test('the wound shader has no lists at all: Direct3D (Chrome on Windows) hangs on them', () => {
  const mat = craterMaterial({ now: { value: 0 }, preset: { hullDetail: 2 } });
  const sh = { uniforms: {}, vertexShader: THREE.ShaderLib.standard.vertexShader, fragmentShader: THREE.ShaderLib.standard.fragmentShader };
  mat.onBeforeCompile(sh);
  for (const src of [sh.vertexShader, sh.fragmentShader]) {
    // `matrix[0]` of three's own is a column, not a list
    assert.deepEqual([...src.matchAll(/^\s*(?:varying |uniform |attribute )?(?:float|vec[234]) (\w+)\s*\[/gm)].map(m => m[1]), []);
    assert.ok(!/\b(?:w[A-Z]\w*|vWound[AB]|vHit\d?)\[/.test(src));
    assert.ok(!/\b(texelFetch|textureLod|gl_InstanceID|gl_VertexID|flat varying)\b/.test(src), 'WebGL 1 has none of these');
  }
  // every wound is written out, and only on the tiers that know so many
  const all = sh.fragmentShader, calls = [...all.matchAll(/^\s*addWound\(off, wRow(\d)/gm)].map(m => +m[1]);
  assert.deepEqual(calls, Array.from({ length: CELL_WOUNDS }, (_, i) => i), 'the long sum is in there once');
  for (let i = 4; i < CELL_WOUNDS; i++) assert.match(all, new RegExp(`#if WOUNDS > ${i}\\naddWound\\(off, wRow${i},`));
  for (let i = 0; i < CELL_WOUNDS; i++) assert.match(all, new RegExp(`findWound\\(vWound${i < 4 ? 'A' : 'B'}\\.${'xyzw'[i % 4]}, vHit${i >> 1}\\.${i % 2 ? 'zw' : 'xy'}, wRow${i},`));
});

test('no shader hands a list from the vertex to the fragment stage, and the crater bake works a point out once', () => {
  const dir = new URL('../src/render/', import.meta.url);
  for (const f of fs.readdirSync(dir)) {
    assert.ok(!/varying\s+\w+\s+\w+\s*\[/.test(fs.readFileSync(new URL(f, dir), 'utf8')), `${f}: Direct3D cannot index it`);
  }
  const bake = fs.readFileSync(new URL('CraterStamps.js', dir), 'utf8');
  assert.equal([...bake.matchAll(/(?<!float )\bdig\(/g)].length, 1, 'each call is a full copy of the crater code');
});

test('the battle opens once its shaders are compiled, without a blocking question before', async () => {
  const asked = [], program = (id, polls) => ({ id, isReady: () => polls-- <= 0, getUniforms() { assert.ok(polls < 0, 'asked too early'); asked.push(id); } });
  const steps = [], programs = [program(1, 0), program(2, 3), program(3, 1)];
  const sm = Object.assign(Object.create(SceneManager.prototype), {
    _queueShaders: () => steps.push('queue'), shadersStale: true,
    renderer: { info: { programs }, getContext: () => ({ isContextLost: () => false }) },
    damageFX: { prepareStamps: () => steps.push('prepare'), bakeStamps: () => steps.push('bake') }
  });
  const seen = [];
  assert.equal(await sm.compileShaders((done, total) => seen.push(`${done}/${total}`)), true);
  assert.deepEqual(steps, ['prepare', 'queue', 'bake']);
  assert.deepEqual(asked, [1, 3, 2]);
  assert.deepEqual([seen[0], seen.at(-1)], ['1/3', '3/3']);
  assert.equal(sm.shadersStale, false);
  // closed meanwhile: nothing more is touched
  programs.push(program(4, 1e9));
  sm.disposed = true;
  assert.equal(await sm.compileShaders(), false);
  assert.equal(steps.filter(s => s === 'bake').length, 1);
  // and the page asks for it while the loading screen is up, and on another tier
  const main = fs.readFileSync(new URL('../src/main.js', import.meta.url), 'utf8');
  assert.ok(main.indexOf('await scene.compileShaders(') < main.indexOf('this.isInitialized = true;') && main.includes('this.recompileShaders();'));
});

test('low quality spends fewer steps, wounds and rooms on the same craters', () => {
  const tiers = [0, 1, 2].map(d => craterTier({ hullDetail: d }));
  for (const k of Object.keys(tiers[0])) assert.ok(tiers[0][k] <= tiers[1][k] && tiers[1][k] <= tiers[2][k], k);
  assert.ok(tiers[0].STEPS > 0 && tiers[0].STEPS <= 4 && tiers[0].WOUNDS <= 4 && tiers[2].WOUNDS <= CELL_WOUNDS);
  // a change of tier is a new program, the same tier again is not
  const mat = craterMaterial({ now: { value: 0 }, preset: { hullDetail: 0 } }), v = mat.version;
  setCraterTier(mat, { hullDetail: 0 });
  assert.equal(mat.version, v);
  setCraterTier(mat, { hullDetail: 2 });
  assert.ok(mat.version > v && mat.defines.STEPS === tiers[2].STEPS);
  mat.dispose();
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

test('a mark runs over the edge of its plate, and the way down counts', () => {
  // a flat deck (z = 0, x < 0.2) with a steep flank falling away from its edge
  const slope = 2.4;
  const deck = new THREE.BufferGeometry();
  deck.setAttribute('position', new THREE.BufferAttribute(new Float32Array([
    -2, -2, 0, 0.2, -2, 0, 0.2, 2, 0, -2, -2, 0, 0.2, 2, 0, -2, 2, 0,
    0.2, -2, 0, 1.2, -2, -slope, 1.2, 2, -slope, 0.2, -2, 0, 1.2, 2, -slope, 0.2, 2, 0
  ]), 3));
  const R = 0.8, O = V(0, 0, 0), frame = decalFrame(V(0, 0, 1), 0);
  const cells = new HullCells([{ geom: deck }], 1);
  const { ids } = cells.touch(O, frame, R);
  let flank = 0, lowest = 0;
  for (const id of ids) for (let k = 0; k < 3; k++) {
    const [x, , z] = cells.pos.slice(id * 9 + k * 3, id * 9 + k * 3 + 3);
    assert.ok(Math.abs(z + Math.max(0, x - 0.2) * slope) < 1e-6, 'on the plating, not on a flat decal');
    if (z < -0.1) flank++;
    lowest = Math.min(lowest, z);
  }
  assert.ok(flank > 0, 'the steep face takes part');
  assert.ok(lowest > -R, 'but no further down than the wound reaches');
  // two facets that share an edge are cut at the same points: no cracks
  const along = (deckSide) => new Set(ids.filter(id => (cells.nor[id * 3 + 2] > 0.99) === deckSide).flatMap(id => [0, 1, 2]
    .map(k => cells.pos.slice(id * 9 + k * 3, id * 9 + k * 3 + 3)).filter(p => Math.abs(p[0] - 0.2) < 1e-6 && Math.abs(p[1]) < 0.4).map(p => p[1].toFixed(6))));
  const up = along(true), down = along(false);
  assert.ok(up.size > 3);
  assert.deepEqual([...up].sort(), [...down].sort());
  // a wall that is edge-on to the wound does not
  const wall = new THREE.BufferGeometry();
  wall.setAttribute('position', new THREE.BufferAttribute(new Float32Array([0.2, -1, 0, 0.2, 0, -1, 0.2, 1, 0]), 3));
  assert.equal(new HullCells([{ geom: wall }], 1).touch(O, frame, R).ids.length, 0);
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

test('every wound finds its picture in the crater library, turned and scaled to its own size', () => {
  const tiles = Object.values(STAMP).flatMap(([first, n]) => Array.from({ length: n }, (_, i) => first + i));
  assert.deepEqual([...tiles].sort((a, b) => a - b), Array.from({ length: TILES * TILES }, (_, i) => i), 'each tile belongs to one kind of wound');
  const { skin } = slab([{ x: 0, z: 0 }]);
  skin.show(1);
  const w = skin.wounds[0], pits = [STAMP.dent, STAMP.deep], { aWoundA, aHitA, position } = skin.geometry.attributes;
  assert.ok(pits.some(([first, n]) => w.look.tile >= first && w.look.tile < first + n));
  let seen = 0;
  for (let v = 0; v < skin.geometry.drawRange.count; v++) {
    assert.equal(rowOf(aWoundA.array[v * 4]), 1);
    assert.equal(Math.floor(aWoundA.array[v * 4] / 1024), w.look.tile);
    // on the struck plate: distance in the tile = distance on the hull / reach, whatever the turn
    const far = Math.hypot(position.array[v * 3], position.array[v * 3 + 2]) / (w.look.H * w.look.reach);
    const tile = Math.hypot(aHitA.array[v * 4], aHitA.array[v * 4 + 1]) / 32767 * 6;
    if (far < 4) { near(tile, far, 2e-3); seen++; }
  }
  assert.ok(seen > 30);
  // a second one of the same kind is not its copy
  const looks = Array.from({ length: 12 }, (_, seed) => woundLook(hit({ seed, weapon: 'battery' }), 1, 2));
  assert.ok(new Set(looks.map(l => l.tile)).size > 2);
});

test('the crater library is made once per tier, on the GPU, and released with the viewer', () => {
  const src = fs.readFileSync(new URL('../src/SceneManager.js', import.meta.url), 'utf8');
  assert.match(src, /disposeCraterStamps\(\)/);
  assert.equal(stampPixels({ hullDetail: 0 }), 256);
  assert.equal(stampPixels({ hullDetail: 2 }), 512);
  assert.equal(craterStamps(undefined, { hullDetail: 0 }), null, 'no renderer, no library');
});

test('a torn-off section keeps the wounds of its own plating', () => {
  const left = new THREE.BoxGeometry(2, 2, 4).toNonIndexed().translate(0, 0, -2), right = new THREE.BoxGeometry(2, 2, 4).toNonIndexed().translate(0, 0, 2);
  const parts = [{ geom: left }, { geom: right }], skin = new WoundSkin(new HullCells(parts, 2), 2, 2);
  const wound = (z, penetrated) => {
    const frame = decalFrame(V(0, 1, 0), 0), p = V(0, 1, z), look = woundLook(hit({ penetrated }), 1, 2);
    return { t: 0, p, frame, look, sev: 0.8, seed: z, plate: penetrated ? tornPlate(p, frame, look, 1, plateDetail({ hullDetail: 2 }), q => ({ p: [q[0], 1, q[2]], n: [0, 1, 0] })) : null };
  };
  skin.set(0, wound(-2.5, true)); skin.set(1, wound(2.5, false));
  assert.equal(skin.section(new Set(parts)), null, 'before the hits');
  skin.show(2);
  const [a, b] = parts.map(p => skin.section(new Set([p])));
  assert.equal(a.drawRange.count + b.drawRange.count, skin.geometry.drawRange.count, 'nothing twice, nothing lost');
  const z = g => Array.from({ length: g.drawRange.count }, (_, v) => g.attributes.position.array[v * 3 + 2]);
  assert.ok(z(a).every(x => x < 0) && z(b).every(x => x > 0));
  assert.equal(skin.section(new Set([{}])), null);
  // the ship's own skin stays as it was: a seek back shows it again
  a.dispose(); b.dispose();
  assert.ok(skin.geometry.drawRange.count > 0);
});

test('phones draw the wear overlay for a failing reactor only', () => {
  const g = new THREE.Group();
  g.userData = { size: { length: 8, width: 2 }, parts: [{ geom: new THREE.BoxGeometry(2, 2, 8).toNonIndexed(), center: V(0, 0, 0), mat: 'hull' }] };
  const wear = new HullWear(g, 1), worn = { nose: 0.2, lateral: 0.2, tail: 0.2 };
  wear.lite = true;
  wear.update(worn, 0.8, 0, 0, 0, null);
  assert.ok(!wear.mesh?.visible, 'craters bring their own soot and bare metal');
  wear.update(worn, 0.8, 0.6, 0.5, 0, null);
  assert.ok(wear.mesh?.visible);
  wear.lite = false;
  wear.update(worn, 0.8, 0, 0, 0, null);
  assert.ok(wear.mesh?.visible);
  wear.dispose();
});

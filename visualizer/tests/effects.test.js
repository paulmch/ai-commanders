import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import * as THREE from 'three';
import {
  buildDamageTimeline, impactPreset, impactScale, craterHeat, buildWrecks, wrecksAt, armorStateAt,
  detonationTime, reactorFailureAt, reactorPulseRate, lastHitAt, GRAZE_DEG, hullWearAt
} from '../src/DamageTimeline.js';
import { strikeSpallDir, DamageFX, PREPARE_S, breakHull } from '../src/render/DamageFX.js';
import { shipStateAt, localBasis } from '../src/DamageTimeline.js';
import { blastKinds, blastLook } from '../src/render/Explosion.js';
import { CURTAIN_ANGLE, CURTAIN_SPREAD, SparkBurst, StreakBurst, aimFragment } from '../src/render/Particles.js';
import { WOUND } from '../src/render/Craters.js';
import {
  WeaponTimeline, DUD_REACH_KM, DUD_P, dudSkims, SPINAL_MUZZLE, spinalMuzzleInto
} from '../src/render/WeaponTimeline.js';
import { Projectiles } from '../src/render/Projectiles.js';
import { torpedoEntry } from '../src/render/TorpedoContact.js';
import { BattleLoader } from '../src/BattleLoader.js';
import { hullQuat } from '../src/HullFrame.js';
import { trueK } from '../src/render/Scale.js';
import { selectEngagements, ENGAGE_HOT_S, SHOT_MEMORY_S } from '../src/render/TargetingLines.js';
import { factionSeed } from '../src/render/WeaponBatches.js';
import { threatLabel, detonationLabel, hitFlash, THREAT_IMMINENT_S } from '../src/ContactOverlay.js';
import { torchCough } from '../src/render/Torch.js';
import { HULL_CLASSES, assembleHull, hullSize } from '../src/render/Hulls.js';
import { SceneManager } from '../src/SceneManager.js';
import { wearSectionWeights, HullWear } from '../src/render/HullWear.js';
import { FIRE_CAP } from '../src/render/HullFire.js';

const near = (a, b, eps = 1e-6) => assert.ok(Math.abs(a - b) < eps, `${a} != ${b}`);

// --------------------------------------------------------------------------
// Strike presets: kinetic torpedoes are not warheads
// --------------------------------------------------------------------------
test('the warhead fireball is chosen only for a recorded explosive yield', () => {
  assert.equal(impactPreset({ kind: 'torpedo', explosive: 0, penetrated: false }), 'kineticStrike');
  assert.equal(impactPreset({ kind: 'torpedo', explosive: 0, penetrated: true }), 'breach');
  assert.equal(impactPreset({ kind: 'torpedo', explosive: 12, penetrated: false }), 'warhead');
  assert.equal(impactPreset({ kind: 'torpedo', explosive: 12, penetrated: true }), 'warhead');
  assert.equal(impactPreset({ kind: 'slug', penetrated: true, angle: 80 }), 'pierce');
  assert.equal(impactPreset({ kind: 'slug', penetrated: false, angle: GRAZE_DEG + 1 }), 'graze');
  assert.equal(impactPreset({ kind: 'slug', penetrated: false, angle: 10 }), 'impact');
  assert.equal(impactPreset({ kind: 'pop' }), null);
  // every preset exists and fits the respawn window DamageFX replays
  const kinds = blastKinds();
  for (const k of ['kineticStrike', 'breach', 'pierce', 'graze', 'impact', 'warhead']) {
    assert.ok(kinds[k], k);
    assert.ok(kinds[k].duration <= 6, `${k} outlives the strike window`);
  }
  // a stopped penetrator has no fireball
  assert.equal(kinds.kineticStrike.fireR, 0);
  // no plasma front on cook-offs (death-spiral secondaries, wrecked mounts):
  // at their size it read as a hard glass bubble around white bars
  assert.ok(!kinds.secondary.ringR && !kinds.cookoff.ringR);
  for (const k of ['secondary', 'reactor', 'meltdown', 'warhead']) {
    assert.ok(kinds[k].streakW <= 0.024, `${k} streaks are bars`);
  }
});

test('kinetic strikes are capped to the struck hull; warheads keep their size', () => {
  const strike = { kind: 'torpedo', explosive: 0, penetrated: false, energy: 24 };
  const corvetteW = 1.04, dreadW = 5.6;
  assert.ok(impactScale(strike, corvetteW) <= 0.35 * corvetteW + 1e-9);
  assert.ok(impactScale(strike, dreadW) > impactScale(strike, corvetteW));
  const legacy = { kind: 'torpedo', explosive: 24, penetrated: false, energy: 24 };
  assert.ok(impactScale(legacy, corvetteW) >= 1.4);
  const slug = { kind: 'slug', penetrated: false, angle: 5, energy: 3 };
  assert.ok(impactScale(slug, corvetteW) <= 0.3 * corvetteW + 1e-9);
});

// --------------------------------------------------------------------------
// Damage timeline: torpedo breach detection, ordnance lookup, legacy warheads
// --------------------------------------------------------------------------
function fleetRecording() {
  const trace = [];
  for (let t = 0; t <= 40; t++) {
    trace.push({
      t,
      ships: {
        alpha_1: { pos: [0, 0, 0], vel: [0, 0, 0], fwd: [1, 0, 0], hull: 100, armor: { nose: 200, lateral: 40, tail: 40 } },
        beta_1: {
          pos: [100000, 0, 0], vel: [-500, 0, 0], fwd: [-1, 0, 0], hull: t < 20 ? 100 : 60,
          armor: { nose: 200, lateral: t < 10 ? 40 : 10, tail: 40 },
          dying: t >= 25 && t < 33, destroyed: t >= 33
        }
      },
      torpedoes: t <= 5 ? [{ id: 'torp_a', pos: [90000 - t * 1000, 0, 0], target: 'beta_1', source: 'alpha_1' }] : []
    });
  }
  const events = [
    { timestamp: 0, event_type: 'torpedo_launched', ship_id: 'alpha_1', data: { torpedo_id: 'torp_a', target_id: 'beta_1', warhead_gj: 0 } },
    { timestamp: 0, event_type: 'torpedo_launched', ship_id: 'alpha_1', data: { torpedo_id: 'torp_w', target_id: 'beta_1', warhead_gj: 20 } },
    // v3: the breach is named by the round's id
    { timestamp: 6, event_type: 'torpedo_impact', ship_id: 'alpha_1', data: { torpedo_id: 'torp_a', target_id: 'beta_1', total_damage_gj: 24, kinetic_damage_gj: 24, explosive_damage_gj: 0, hit_location: 'nose' } },
    { timestamp: 6, event_type: 'armor_damage', ship_id: 'beta_1', data: { torpedo_id: 'torp_a', damage_gj: 24, penetrated: false, source: 'kinetic' } },
    { timestamp: 6, event_type: 'torpedo_impact', ship_id: 'alpha_1', data: { torpedo_id: 'torp_b', target_id: 'beta_1', total_damage_gj: 30, kinetic_damage_gj: 30, explosive_damage_gj: 0, hit_location: 'nose' } },
    { timestamp: 6, event_type: 'damage_taken', ship_id: 'beta_1', data: { torpedo_id: 'torp_b', damage_gj: 30 } },
    { timestamp: 7, event_type: 'torpedo_impact', ship_id: 'alpha_1', data: { torpedo_id: 'torp_c', target_id: 'beta_1', total_damage_gj: 30, hit_location: 'lateral' } },
    { timestamp: 7, event_type: 'penetration', ship_id: 'beta_1', data: { ordnance_id: 'torp_c', location: 'lateral' } },
    // legacy: no explosive split, launched with a warhead
    { timestamp: 8, event_type: 'torpedo_impact', ship_id: 'alpha_1', data: { torpedo_id: 'torp_w', target_id: 'beta_1', total_damage_gj: 20, hit_location: 'nose' } },
    { timestamp: 9, event_type: 'hit', ship_id: 'beta_1', data: { source_ship_id: 'alpha_1', projectile_id: 'p1', hit_location: 'lateral', kinetic_energy_gj: 3, impact_angle_deg: 70, penetrated: false } },
    { timestamp: 25, event_type: 'ship_dying', ship_id: 'beta_1', data: { detonation_in_s: 12 } }
  ];
  return { events, sim_trace: trace };
}

test('same-tick hits flash according to impact energy and scar according to the matched armour event', () => {
  const rec = fleetRecording();
  const event = (event_type, data, ship_id = 'beta_1', timestamp = 9) => ({ event_type, data, ship_id, timestamp });
  rec.events = [
    event('armor_damage', { ordnance_id: 'p2', absorbed_gj: 6 }),
    event('hit', { projectile_id: 'p1', kinetic_energy_gj: 6 }),
    event('hit', { projectile_id: 'p2', kinetic_energy_gj: 6 }),
    event('armor_damage', { projectile_id: 'p1', absorbed_gj: 0 }),
    event('armor_damage', { ordnance_id: 'p1', absorbed_gj: 6 }, 'alpha_1'),
    event('armor_damage', { ordnance_id: 'p1', absorbed_gj: 6 }, 'beta_1', 10)
  ];
  const tl = buildDamageTimeline(rec, { impactTime: () => 8.8 });
  const a = tl.byOrdnance.get('p1'), b = tl.byOrdnance.get('p2');
  assert.equal(a.t, 8.8);
  assert.equal(a.absorbed, 0);
  assert.equal(b.absorbed, 6);
  assert.equal(a.impactGain, b.impactGain);
  assert.ok(a.debris < b.debris && a.severity < b.severity);
  assert.ok(craterHeat(0, a.severity) < craterHeat(0, b.severity));
  assert.ok(craterHeat(5, a.severity) < craterHeat(5, b.severity));
});

test('torpedo armour is matched to the target, with a total-energy fallback for mixed and legacy hits', () => {
  const rec = fleetRecording();
  const old = buildDamageTimeline(rec);
  for (const id of ['torp_a', 'torp_w']) {
    rec.events.push({ timestamp: id === 'torp_a' ? 6 : 8, event_type: 'armor_damage',
      ship_id: 'beta_1', data: { torpedo_id: id, absorbed_gj: 2 } });
  }
  const updated = buildDamageTimeline(rec);
  const a = updated.byOrdnance.get('torp_a'), w = updated.byOrdnance.get('torp_w');
  assert.equal(a.absorbed, 2);
  assert.ok(a.severity < old.byOrdnance.get('torp_a').severity);
  assert.equal(w.severity, old.byOrdnance.get('torp_w').severity);
});

test('impact presets stay deterministic and within budget from zero through extreme replay values', () => {
  const rec = fleetRecording();
  rec.events = [0, 1, 6, 24, 1e30, undefined, NaN].map((energy, i) => ({
    timestamp: 9, event_type: 'hit', ship_id: 'beta_1',
    data: { projectile_id: 'p' + i, kinetic_energy_gj: energy }
  }));
  const marks = buildDamageTimeline(rec).marks;
  assert.equal(marks[0].energy, 0);
  assert.equal(marks[5].impactGain, marks[1].impactGain);
  assert.equal(marks[6].impactGain, marks[1].impactGain);
  const original = structuredClone(blastKinds().impact);
  const looks = marks.map(m => blastLook(m.strike, m.impactGain));
  for (let i = 1; i < 5; i++) {
    const a = looks[i - 1], b = looks[i];
    assert.ok(a.flash < b.flash && a.light < b.light && a.core.level < b.core.level);
    assert.ok(a.sparks <= b.sparks && b.sparks <= original.sparks);
    assert.equal(b.duration, original.duration);
    assert.ok(marks[i].severity <= 1.8 && marks[i].debris <= 32);
  }
  assert.ok(looks[1].sparks < looks[3].sparks && looks[1].streaks < looks[3].streaks);
  assert.deepEqual(blastKinds().impact, original);
  assert.equal(blastLook('reactor'), blastKinds().reactor);
});

test('torpedo marks read their breach from the round\'s own events and carry the strike preset', () => {
  const tl = buildDamageTimeline(fleetRecording());
  const a = tl.byOrdnance.get('torp_a'), b = tl.byOrdnance.get('torp_b');
  const c = tl.byOrdnance.get('torp_c'), w = tl.byOrdnance.get('torp_w');
  assert.equal(a.penetrated, false);
  assert.equal(a.strike, 'kineticStrike');
  assert.equal(b.penetrated, true, 'hull damage straight from the round: armour already gone');
  assert.equal(b.strike, 'breach');
  assert.equal(c.penetrated, true, 'penetration event naming the round');
  assert.equal(w.explosive, 20, 'legacy warhead round');
  assert.equal(w.strike, 'warhead');
  const slug = tl.byOrdnance.get('p1');
  assert.equal(slug.kind, 'slug');
  assert.equal(slug.strike, 'graze');
  // v3 hits name the shooter as source_ship_id: the aim comes from its bearing
  assert.ok(Math.abs(slug.approach[0]) + Math.abs(slug.approach[1]) + Math.abs(slug.approach[2]) > 0);
});

test('armour fractions per section, countdown and last hit are pure functions of time', () => {
  const tl = buildDamageTimeline(fleetRecording());
  const a = armorStateAt(tl, 'beta_1', 5);
  assert.deepEqual([a.nose, a.lateral, a.tail], [1, 1, 1]);
  const b = armorStateAt(tl, 'beta_1', 9.5);
  near(b.lateral, (40 + (10 - 40) * 0.5) / 40);
  near(armorStateAt(tl, 'beta_1', 30).lateral, 0.25);
  // a ship the trace never gives armour stays pristine
  assert.equal(armorStateAt(tl, 'nobody', 30).lateral, 1);

  const sd = tl.ships.get('beta_1');
  assert.equal(detonationTime(sd), 33, 'replay: the recorded death');
  assert.equal(detonationTime({ ...sd, deathTime: null }), 37, 'live: the ship_dying fuse');
  assert.equal(detonationTime(tl.ships.get('alpha_1')), null);

  assert.equal(lastHitAt(sd, 5.9), -Infinity);
  assert.equal(lastHitAt(sd, 6.5), 6);
  assert.ok(lastHitAt(sd, 12) >= 9);
});

test('the warning indicator quickens toward detonation', () => {
  assert.ok(reactorPulseRate(0) > reactorPulseRate(5));
  assert.ok(reactorPulseRate(5) > reactorPulseRate(25));
});

test('thermal front widens right up to detonation for short, long, live and drift fuses', () => {
  for (const [sd, death, end] of [
    [{ dyingStart: 10, deathTime: 10.7 }, null, 10.7],
    [{ dyingStart: 10, deathTime: 90 }, null, 90],
    [{ dyingStart: 10, deathTime: null, dyingEvent: { t: 9, fuse: 12 } }, null, 21],
    [{ dyingStart: null, deathTime: 10 }, { time: 10 }, 15]
  ]) {
    const sample = t => reactorFailureAt(sd, t, death);
    const cold = sample(9.99);
    assert.deepEqual(cold, { age: 0, progress: 0, reach: 0, heat: 0 });
    let last = cold;
    for (let i = 0; i < 100; i++) {
      const now = 10 + (end - 10) * i / 100;
      const w = sample(now);
      near(w.progress, i / 100);
      assert.ok(w.reach > last.reach && w.reach < 0.151);
      assert.ok(w.heat > last.heat && w.heat <= 1);
      last = w;
    }
    assert.ok(last.heat > 0.95 && last.reach > 0.14);
    assert.deepEqual(sample(end), cold);
    assert.deepEqual(sample(10 + (end - 10) * 99 / 100), last);
  }
  assert.equal(reactorFailureAt({}, 9, { time: 10, reactorCause: true }).heat, 0);
  assert.equal(reactorFailureAt({}, 10, { time: 10, reactorCause: true }).heat, 0);
  for (const t of [NaN, Infinity, -Infinity, 0, 37, 100000]) {
    const w = reactorFailureAt({ dyingStart: 3, deathTime: null }, t);
    assert.ok(Object.values(w).every(Number.isFinite));
    assert.ok(w.heat < 1 && w.reach < 0.15);
  }
});

// DamageFX without a renderer: just enough state to resolve marks on a hull
// and collect the blasts it would spawn
function boxShip(L, W) {
  const g = new THREE.Group();
  const geom = new THREE.BoxGeometry(W, W, L).toNonIndexed();
  g.userData = { size: { length: L, width: W }, parts: [{ geom, center: new THREE.Vector3(), mat: 'hull' }] };
  return g;
}
function stubFx(rec, groups) {
  const blasts = [];
  const scene = new THREE.Scene();
  const sm = { ships: groups, scene, SCALE: 0.001, _spawnBlast: (o) => { blasts.push(o); return o; } };
  const fx = Object.create(DamageFX.prototype);
  Object.assign(fx, {
    sm, scene, SCALE: 0.001, views: new Map(), shipIds: [], blastSpawned: new Set(),
    planeGeom: new THREE.PlaneGeometry(1, 1),
    craterMat: new THREE.MeshBasicMaterial(), ventMat: new THREE.MeshBasicMaterial(),
    raycaster: new THREE.Raycaster(), probe: new THREE.Mesh(undefined, new THREE.MeshBasicMaterial({ side: THREE.DoubleSide })),
    _cands: [], _hits: [], _st: { pos: [0, 0, 0], vel: [0, 0, 0], fwd: [0, 0, 1], hull: 1, dying: false, destroyed: false },
    _keptWear: new Map(), spall: { hide() {}, flush() {} }, spallOwner: [],
    timeline: buildDamageTimeline(rec)
  });
  fx.probe.updateMatrixWorld();
  return { fx, blasts };
}

test('slug and torpedo flight, craters and flashes share the recorded sub-step contact', () => {
  const rec = fleetRecording();
  rec.sim_trace[5].projectiles = [
    { id: 'p', pos: [90000, 0, 0], vel: [20000, 0, 0], target: 'beta_1', source: 'alpha_1' }
  ];
  const contact = { impact_position: [97000, 0, 0], impact_time_s: 5.3125, hit_location: 'nose' };
  rec.events = [
    { timestamp: 5, ship_id: 'beta_1', event_type: 'hit', data: { projectile_id: 'p', ...contact } },
    { timestamp: 5, ship_id: 'alpha_1', event_type: 'torpedo_impact',
      data: { torpedo_id: 'torp_a', target_id: 'beta_1', ...contact } }
  ];
  const loader = new BattleLoader().parse(rec), timeline = new WeaponTimeline(loader);
  const { fx } = stubFx(rec, new Map());
  fx.setRecording(loader);
  assert.deepEqual(loader.getVisualImpacts(5, 5.3), []);
  assert.equal(loader.getVisualImpacts(5.3, 5.32).length, 1);
  assert.deepEqual(loader.getTorpedoMomentsInRange(5.3, 5.32)[0].position, contact.impact_position);
  assert.deepEqual(loader.getExtrapolatedTorpedoes(contact.impact_time_s)[0].position, contact.impact_position);
  for (const tr of [timeline.slugs.get('p'), timeline.torpedoes.get('torp_a')]) {
    assert.equal(tr.end, contact.impact_time_s);
    assert.deepEqual(tr.impact, contact.impact_position);
    assert.equal(fx.timeline.byOrdnance.get(tr.id).t, tr.end);
    assert.equal(timeline.moments.find(m => m.kind === 'hit' && m.track === tr).time, tr.end);
  }
});

test('a sweeping torpedo stops on its leading surface, including a sideways contact on a narrow fitting', () => {
  const { bodies } = new Projectiles({ scene: new THREE.Scene() });
  const plate = new THREE.BoxGeometry(8, 8, 1).translate(0, 0, -0.5);
  plate.computeBoundingBox();
  const entry = { p: new THREE.Vector3(), n: new THREE.Vector3(0, 0, 1) };
  const travel = new THREE.Vector3(0, 0, -1), turn = new THREE.Quaternion();
  const scale = 1.15;
  for (const pitch of [0, Math.PI * 0.5, 2.8, Math.PI]) {
    turn.setFromAxisAngle(new THREE.Vector3(0, 1, 0), pitch);
    const hit = torpedoEntry([{ geom: plate }], bodies, entry, travel, turn, scale);
    const centre = hit.p.clone().add(hit.bodyOffset);
    assert.ok(Math.abs(hit.p.z) < 1e-6 && hit.n.z > 0.999);
    // Independent check against every vertex, including the gimbal's local offset.
    let nearest = Infinity;
    const v = new THREE.Vector3();
    for (const [g, pivot] of [[bodies.geometry, 0], [bodies.bellGeometry, bodies.pivot.z]]) {
      const positions = g.getAttribute('position');
      for (let i = 0; i < positions.count; i++) {
        v.fromBufferAttribute(positions, i);
        v.z += pivot;
        nearest = Math.min(nearest, centre.z + v.applyQuaternion(turn).z * scale);
      }
    }
    assert.ok(Math.abs(nearest) < 0.0001, 'no gap or vertex through the plate');
  }
  // This strut lies between the seeker and the thruster rings. A handful
  // of rays from the extremes of the body would miss it entirely.
  const strut = new THREE.BoxGeometry(0.06, 0.4, 0.5).translate(0.21, 0, 0.25).toNonIndexed();
  strut.computeBoundingBox();
  turn.setFromAxisAngle(new THREE.Vector3(0, 1, 0), Math.PI / 2);
  const hit = torpedoEntry([{ geom: plate }, { geom: strut }], bodies, entry, travel, turn, 1);
  assert.ok(Math.abs(hit.p.z - 0.5) < 1e-6);
  assert.ok(hit.p.x >= 0.18 && hit.p.x <= 0.24);
});

test('a short shot reappears when the displayed muzzle clears the opposing hull', () => {
  const groups = new Map([['a', boxShip(8, 1.76)], ['b', boxShip(8, 1.76)]]);
  const weapons = new Projectiles({ scene: new THREE.Scene(), ships: groups });
  const ship = z => ({ pos: [0, 0, z], vel: [0, 0, 0], fwd: [0, 0, 1], up: [0, 1, 0] });
  const slug = { id: 'p', source: 'a', target: 'b', pos: [0, 0, 0], vel: [0, 0, 6000] };
  weapons.prepare(new BattleLoader().parse({
    sim_trace: [0, 1].map(t => ({ t, ships: { a: ship(0), b: ship(6000) }, projectiles: t ? [] : [slug] })),
    events: [{ timestamp: 0, ship_id: 'a', event_type: 'shot_fired',
      data: { projectile_id: 'p', weapon_name: 'spinal coilgun' } }]
  }));
  for (const k of [1, trueK('destroyer'), 1]) {
    for (const g of groups.values()) Object.assign(g.userData, {
      shipType: 'destroyer', k, trueLengthKm: 8 * trueK('destroyer'),
      drawn: { length: 8 * k, width: 1.76 * k }
    });
    const point = weapons.positionAt('slug', 'p', 0.1, new THREE.Vector3());
    if (k === 1) assert.equal(point, null);
    else assert.ok(point.z > 0 && point.z < 1);
  }
});

test('Opus vs. Sol strikes the exposed face of the rolled hull at true and cinematic scales', () => {
  const url = new URL('../../data/recordings/opus_vs_sol_relay.json.gz', import.meta.url);
  const loader = new BattleLoader().parse(JSON.parse(gunzipSync(readFileSync(url))));
  const groups = new Map();
  for (const id of ['alpha_1', 'alpha_5']) {
    const type = loader.ships[id].type, size = hullSize(type);
    let seed = 0;
    for (const c of id) seed = (seed * 31 + c.charCodeAt(0)) | 0;
    const kit = assembleHull(type, size, SceneManager.prototype.getEngineConfig.call(null, type, size), seed, 'alpha');
    const g = new THREE.Group();
    g.userData = { shipType: type, size, parts: kit.parts };
    groups.set(id, g);
  }
  const { fx } = stubFx(loader.sourceData, groups);
  fx.setRecording(loader);
  const weapons = fx.sm.weapons = new Projectiles(fx.sm);
  fx.sm.damageFX = fx;
  weapons.prepare(loader);
  for (const id of ['torp_beta_1_0045', 'torp_beta_1_0046', 'proj_beta_5_0406']) {
    const m = fx.timeline.byOrdnance.get(id), view = fx.view(m.shipId);
    const torp = m.kind === 'torpedo';
    const tr = (torp ? weapons.timeline.torpedoes : weapons.timeline.slugs).get(id);
    const frame = new THREE.Quaternion().fromArray(hullQuat(m.shipFwd, m.shipUp)).invert();
    const { p, n, bodyOffset } = view.resolve(m);
    const incoming = new THREE.Vector3(...m.hitDir);
    assert.ok(n.dot(incoming) <= 0, id);
    assert.ok((torp ? p.y : p.x) > 0, id + ' is on the incoming side');
    const first = view._cast(p.clone().addScaledVector(incoming, -2 * view.L), incoming);
    assert.ok(first.p.distanceTo(p) < 1e-5, id + ' has no intervening plating');
    if (torp) assert.ok(bodyOffset.length() > 0.1, 'the casing touches before its centre');
    for (const k of [1, trueK(view.group.userData.shipType), 1]) {
      fx.sm.kOf = () => k;
      const dt = 1e-8, point = new THREE.Vector3();
      weapons.positionAt(torp ? 'torpedo' : 'slug', id, tr.end - dt, point);
      point.sub(new THREE.Vector3(...m.shipPos).multiplyScalar(0.001)).divideScalar(k);
      if (torp) point.sub(bodyOffset);
      assert.ok(point.applyQuaternion(frame).distanceTo(p) < 0.0001, id + ' meets its scar');
      assert.equal(weapons.positionAt(m.kind, id, tr.end, point), null);
    }
  }
});

test('all hull classes open their coolant ports on the heated skin, in order, and rewind cleanly', () => {
  for (const type of HULL_CLASSES) {
    const size = hullSize(type);
    const kit = assembleHull(type, size, SceneManager.prototype.getEngineConfig.call(null, type, size), 1234);
    const g = new THREE.Group();
    g.userData = { size, parts: kit.parts, reactorPos: kit.reactorPos };
    const { fx } = stubFx(fleetRecording(), new Map([['beta_1', g]]));
    const view = fx.view('beta_1');
    const rz = kit.reactorPos.z;
    let px = 1;
    fx.sm.fxCtx = { pixelsPerKm: () => px / size.width };
    const phase = t => reactorFailureAt(view.sd, t);
    view._updateReactorVents(phase(32));
    assert.equal(view.reactorVents, undefined, 'no allocation for a tiny contact');
    px = 110;
    const counts = [];
    for (const t of [25.65, 27.8, 30, 32.95]) {
      const w = phase(t);
      view._updateReactorVents(w);
      const mesh = view.reactorVents;
      assert.ok(mesh.visible && mesh.parent === g, type);
      counts.push(mesh.count);
      for (let k = 0; k < mesh.count; k++) {
        const m = new THREE.Matrix4();
        mesh.getMatrixAt(k, m);
        const point = new THREE.Vector3().setFromMatrixPosition(m);
        const dir = new THREE.Vector3().setFromMatrixColumn(m, 1).normalize();
        const radial = point.clone().setZ(0).normalize();
        assert.ok(Math.abs(point.z - rz) < w.reach * size.length, type + ' within the hot band');
        assert.ok(dir.dot(radial) > 0, type + ' outwards');
        const block = view._cast(point, dir);
        assert.ok(!block || block.p.distanceTo(point) > size.width * 0.99, type + ' clear path');
        // Compare with a fresh cast from outside the hull at this station.
        const hit = view._cast(point.clone().addScaledVector(radial, 0.02 * size.width), radial.negate());
        assert.ok(hit && point.distanceTo(hit.p) < size.width * 0.01, type + ' on the surface');
        const flow = mesh.geometry.attributes.aFlow.getY(k);
        assert.ok(flow > 0 && flow <= w.heat + 1e-6);
      }
    }
    assert.ok(counts[0] === 1 && counts.slice(1).every((n, i) => n > counts[i]), type + ' ' + counts);
    const mesh = view.reactorVents, flow = mesh.geometry.attributes.aFlow;
    const full = flow.array.slice();
    view._updateReactorVents(phase(33));
    assert.equal(mesh.visible, false);
    view._updateReactorVents(phase(25.65));
    assert.equal(mesh.count, 1);
    view._updateReactorVents(phase(32.95));
    assert.deepEqual(flow.array, full);
    view._updateReactorVents(phase(24));
    assert.equal(mesh.visible, false);
    view.dispose();
    assert.equal(mesh.parent, null);
  }
});

test('breach fire: freshest holes first, bounded, starved with its section, same after a seek', () => {
  // the first hole empties most of the bow; the magazine holes burn on their own oxidiser
  const events = Array.from({ length: 30 }, (_, i) => ({
    timestamp: i + 1, ship_id: 'beta_1', event_type: 'hit',
    data: { projectile_id: 'p' + i, hit_location: 'nose', penetrated: true, vent_kind: i < 10 ? 'atmo' : 'fire', vent_size: 0.6 }
  }));
  const { fx } = stubFx({ events }, new Map([['beta_1', boxShip(8, 2)]]));
  let pixels = 200;
  fx.sm.fxCtx = { pixelsPerKm: () => pixels };
  const view = fx.view('beta_1');
  const cold = { heat: 0 }, failing = { heat: 0.95 };
  const draw = (t, w = cold) => {
    view._rewind(t);
    view.resolveUpTo(t);
    view._updateFire(t, w);
    const g = view.fire?.geometry, n = view.fire?.visible ? g.instanceCount : 0;
    return { n, root: g?.attributes.aRoot.array.slice(0, n * 4), up: g?.attributes.aUp.array.slice(0, n * 4), range: g?.drawRange.count };
  };
  draw(1.5);
  assert.equal(view.fire, undefined, 'no material (or no hole in view): nothing is built');
  fx.fireMat = new THREE.MeshBasicMaterial();
  assert.equal(draw(0.5).n, 0);
  const one = draw(1.9);
  assert.equal(one.n, 1);
  assert.ok(one.root[3] > 0 && one.up[3] > 0 && one.up[3] <= 1);
  const late = draw(8.9);
  assert.ok(late.n < 3 && (late.n === 0 || late.up[3] < 0.35 * one.up[3]), 'the eighth hole in the same section has little to burn');
  const many = draw(30.5);
  assert.ok(many.n > 3 && many.n <= FIRE_CAP);
  assert.ok(many.up[3] > many.up[(many.n - 1) * 4 + 3], 'the last hole burns hardest');
  assert.equal(draw(200).n, 0, 'burnt out');
  assert.ok(draw(200, failing).n <= FIRE_CAP);
  assert.deepEqual(draw(1.9), one);
  assert.deepEqual(draw(30.5), many);
  pixels = 1;
  assert.equal(draw(30.5).n, 0, 'nothing drawn on a dot');
});

test('vent batches shrink with distance and age, skip sealed slots and rebuild on rewind', () => {
  const events = Array.from({ length: 60 }, (_, i) => ({
    timestamp: i + 1, ship_id: 'beta_1', event_type: 'hit',
    data: { projectile_id: 'p' + i, hit_location: 'nose', penetrated: true, vent_kind: 'fuel',
      vent_size: 0.6, vent_tau_s: 0.7, vent_local_dir: [0, 0, -1] }
  }));
  const { fx } = stubFx({ events }, new Map([['beta_1', boxShip(8, 2)]]));
  let pixels = 40;
  fx.sm.fxCtx = { pixelsPerKm: () => pixels };
  fx.sm.gfx = { mobile: true };
  const view = fx.view('beta_1');
  const mesh = view.vents;
  function draw(t) {
    view._rewind(t);
    view.resolveUpTo(t);
    view._updateVents(t);
    return {
      count: mesh.count, visible: mesh.visible, indices: mesh.geometry.drawRange.count,
      matrix: mesh.instanceMatrix.array.slice(0, mesh.count * 16),
      props: view.ventAttr.array.slice(0, mesh.count * view.ventAttr.itemSize),
      flow: view.flowAttr.array.slice(0, mesh.count * view.flowAttr.itemSize)
    };
  }
  assert.equal(draw(0.9).visible, false);
  const first = draw(1.2);
  assert.equal(first.count, 1);
  assert.ok(first.flow[1] > 0);
  const normal = view.ventSlots[0].res.n;
  const axis = new THREE.Vector3().fromArray(first.matrix, 4).normalize();
  assert.ok(axis.dot(normal) >= 0.19, 'a backward telemetry vector cannot vent inside the hull');
  assert.equal(draw(2.2).count, 2);
  assert.equal(draw(49.2).count, 2);
  assert.equal(draw(60.2).count, 2);
  const mist = draw(60.93).indices;
  assert.equal(draw(61.8).count, 1);
  assert.ok(mesh.geometry.drawRange.count < mist && mist < first.indices);
  assert.equal(draw(63).visible, false);
  assert.deepEqual(draw(1.2), first);
  pixels = 8;
  assert.equal(draw(1.2).indices, mist);
  pixels = 0.1;
  assert.equal(draw(1.2).visible, false);
  pixels = 40;
  assert.deepEqual(draw(1.2), first);
});

test('the plating carries one wound per hit, and a hole on the far side only where a round came through', () => {
  const hitAt = (t, o) => ({ timestamp: t, ship_id: 'beta_1', event_type: 'hit', data: { projectile_id: 'p' + t, hit_location: 'lateral',
    kinetic_energy_gj: 6, penetrated: false, hit_local_pos: [1, 0.1 * t, 0], hit_local_dir: [-1, 0, 0], ...o } });
  const events = [hitAt(2), hitAt(4, { penetrated: true, through_penetration: false }), hitAt(6, { penetrated: true, through_penetration: true }), hitAt(8)];
  const { fx } = stubFx({ events }, new Map([['beta_1', boxShip(8, 2)], ['alpha_1', boxShip(8, 2)]]));
  const view = fx.view('beta_1'), clean = fx.view('alpha_1');
  const at = (t) => { view.resolveUpTo(t); return view.skin.wounds.slice(0, view.skin.shown); };
  assert.equal(at(1).length, 0);
  assert.deepEqual(at(5).map(w => w.look.kind), [WOUND.dent, WOUND.breach], 'stopped inside: no hole on the other side');
  const all = at(20), exits = all.filter(w => w.look.kind === WOUND.exit);
  assert.equal(all.length, 5);
  assert.equal(exits.length, 1);
  const entry = all[2];
  assert.ok(entry.p.x > 0.99 && exits[0].p.x < -0.99, 'out through the opposite side');
  assert.ok(exits[0].t > entry.t && exits[0].t < entry.t + 0.5 && exits[0].look.H > entry.look.H);
  assert.ok(exits[0].frame.N[0] < -0.99, 'bent outward');
  // back and forth: what is drawn follows the clock, and a wound never changes
  const drawn = view.skin.geometry.drawRange.count, list = view.skin.geometry.attributes.aWoundA.array.slice();
  assert.equal(at(3).length, 1);
  at(20);
  assert.equal(view.skin.geometry.drawRange.count, drawn);
  assert.deepEqual(view.skin.geometry.attributes.aWoundA.array, list);
  assert.equal(clean, null, 'the ship nobody hit has no skin at all');
});

test('a frame costs nothing for damage that is already there, and hulls out of the picture wait', () => {
  // (the skin of every ship was once cut anew in every frame: 150 ms on a desktop, a slide show on a phone)
  const hitAt = (ship, t) => ({ timestamp: t, ship_id: ship, event_type: 'hit', data: { projectile_id: ship + t, hit_location: 'lateral',
    kinetic_energy_gj: 6, penetrated: t % 2 === 0, hit_local_pos: [1, 0.05 * t, 0], hit_local_dir: [-1, 0, 0] } });
  const events = [];
  for (let t = 3; t < 23; t++) events.push(hitAt('beta_1', t), hitAt('alpha_1', t));
  const { fx } = stubFx({ events }, new Map([['beta_1', boxShip(8, 2)], ['alpha_1', boxShip(8, 2)]]));
  const camera = new THREE.PerspectiveCamera(50, 2, 0.01, 1e5);
  Object.assign(fx.sm, { camera, viewport: { width: 800, height: 400 }, gfx: { preset: { hullDetail: 0, fleetPixels: 64 } } });
  const ids = ['beta_1', 'alpha_1'], [beta, alpha] = ids.map(id => fx.view(id));
  const count = { cut: 0, whole: 0 };
  for (const [v, x] of [[beta, 0], [alpha, 500]]) {
    v.group.position.set(x, 0, 0);
    v.group.userData.drawn = { length: 8, width: 2 };
    const newSkin = v._newSkin.bind(v), make = v._makeWound.bind(v);
    v._newSkin = () => { count.whole++; newSkin(); };
    v._makeWound = () => { count.cut++; make(); };
  }
  const look = (x) => { camera.position.set(x, 0, 20); camera.lookAt(x, 0, 0); };
  // what DamageFX.update and ShipView.update do about the plating
  const frame = (t) => {
    count.cut = count.whole = 0;
    fx.shipIds = ids;
    fx._aimFrustum();
    fx.woundsMade = 0;
    for (const v of [beta, alpha]) v.updateSkin(t);
    fx._prepare(t + PREPARE_S);
  };
  look(0);
  for (let t = 0; t < 30; t += 0.05) {
    frame(t);
    assert.equal(count.whole, 0, 'no skin is started over');
    assert.ok(count.cut <= 1, `one wound a frame at most, not ${count.cut} (t = ${t})`);
    assert.equal(alpha.craters.visible, false);
  }
  assert.equal(beta.skin.shown, beta.woundList.length);
  assert.equal(alpha.skin.shown, 0, 'nobody looks');
  assert.equal(alpha.woundsSet, alpha.woundList.length, 'but ready for the moment somebody does');
  look(500);
  frame(30);
  assert.equal(count.cut, 0);
  assert.equal(alpha.skin.shown, alpha.woundList.length);
  assert.equal(alpha.craters.visible, true);
  assert.equal(beta.craters.visible, false);
  // far off the hull is one merged shape without a skin
  camera.position.set(500, 0, 5000);
  frame(30);
  assert.equal(alpha.craters.visible, false);
  // another graphics tier: once
  fx.sm.gfx.preset = { hullDetail: 2, fleetPixels: 32 };
  look(500);
  frame(30);
  assert.equal(count.whole, 2);
  frame(30);
  assert.equal(count.whole, 0);
});

test('what a hit throws up flies in straight lines at constant speed, most of it in one thin funnel', () => {
  const N = new THREE.Vector3(0.3, 0.9, -0.2).normalize(), d = new THREE.Vector3();
  let i = 0, sheet = 0;
  for (let a = 0.05; a < 3.1; a += 0.13) for (let b = 0; b < 6.2; b += 0.37, i++) {
    d.set(Math.sin(a) * Math.cos(b), Math.sin(a) * Math.sin(b), Math.cos(a));
    const inSheet = aimFragment(d, N, 0.9, i, true);
    near(d.length(), 1, 1e-6);
    if (!inSheet) continue;
    sheet++;
    assert.ok(Math.abs(Math.acos(d.dot(N)) - CURTAIN_ANGLE) <= CURTAIN_SPREAD + 1e-6);
  }
  assert.ok(sheet > 0.6 * i && sheet < 0.7 * i);
  assert.ok(CURTAIN_ANGLE + CURTAIN_SPREAD < Math.PI / 2, 'off the plate, never into it');
  const K = blastKinds();
  for (const k of ['impact', 'pierce', 'kineticStrike', 'breach']) assert.equal(K[k].curtain, true, k);
  assert.ok(!K.reactor.curtain && !K.exitJet.curtain);
  for (const Burst of [SparkBurst, StreakBurst]) {
    const o = { count: 40, speed: [1, 2], life: [1, 2], size: 1, width: 1, trail: 0.1, dir: N, cone: 0.9, curtain: true, drag: 0 };
    const roll = (s) => () => (s = (s * 16807) % 2147483647) / 2147483647;
    const had = globalThis.document;
    globalThis.document = { createElement: () => ({ getContext: () => new Proxy({}, { get: (_, k) => k === 'createImageData' || k === 'getImageData' ? (w, h) => ({ data: new Uint8ClampedArray(4 * 256 * 256) }) : () => ({ addColorStop() {} }), set: () => true }) }) };
    try {
      const [a, b] = [new Burst({ ...o, rnd: roll(7) }), new Burst({ ...o, rnd: roll(7) })];
      const vel = (x) => x.object.geometry.attributes.aVel.array;
      assert.deepEqual(vel(a), vel(b), 'seeded');
      assert.equal(a.material.uniforms.uDrag.value, 0, 'nothing slows it down');
    } finally { globalThis.document = had; }
  }
});

test('strike blasts sit on the drawn hull at the crater and ride with the struck ship', () => {
  const L = 8, W = 2;
  const rec = fleetRecording();
  const { fx, blasts } = stubFx(rec, new Map([['beta_1', boxShip(L, W)], ['alpha_1', boxShip(L, W)]]));
  assert.equal(fx.ownsImpacts(), true);
  fx._updateBlasts(9.5);
  const strikes = blasts.filter(b => ['kineticStrike', 'breach', 'warhead', 'graze'].includes(b.kind));
  assert.deepEqual(strikes.map(b => b.kind).sort(), ['breach', 'breach', 'graze', 'kineticStrike', 'warhead']);
  const local = new THREE.Vector3();
  for (const b of strikes) {
    const st = shipStateAt(rec.sim_trace, 'beta_1', b.spawnTime);
    const B = localBasis(st.fwd);
    local.copy(b.position).sub(new THREE.Vector3(...st.pos).multiplyScalar(0.001));
    const lx = local.x * B.x[0] + local.y * B.x[1] + local.z * B.x[2];
    const ly = local.x * B.y[0] + local.y * B.y[1] + local.z * B.y[2];
    const lz = local.x * B.z[0] + local.y * B.z[1] + local.z * B.z[2];
    // distance from the box skin (the displayed hull), not the recorded impact point
    const skin = Math.max(Math.abs(lx) - W / 2, Math.abs(ly) - W / 2, Math.abs(lz) - L / 2);
    assert.ok(Math.abs(skin) < 0.2 * W, `${b.kind} ${skin} off the hull`);
    near(b.baseVel.x, -0.5);                       // carried with the ship (km/s)
    near(b.dir.length(), 1);
    assert.ok(b.scale <= 0.35 * W + 1e-9 || b.kind === 'warhead');
  }
  // a second pass inside the window spawns nothing new
  const n = blasts.length;
  fx._updateBlasts(9.6);
  assert.equal(blasts.length, n);
  // the instant flash finds the same crater
  const P = new THREE.Vector3(), N = new THREE.Vector3();
  const m = fx.surfaceFor('torp_a', P, N);
  assert.equal(m.ordnanceId, 'torp_a');
  near(N.length(), 1);
  assert.equal(fx.surfaceFor('nope', P, N), null);
});

// --------------------------------------------------------------------------
// Wrecked mounts
// --------------------------------------------------------------------------
test('a destroyed battery maps onto the gun that never fires again', () => {
  const shots = new Map([['s', new Map([['weapon_1', [10, 20, 30]], ['weapon_2', [12, 22, 50]], ['weapon_3', [5]]])]]);
  const events = [
    { timestamp: 31, event_type: 'module_destroyed', ship_id: 's', data: { module_name: 'Coilgun Battery' } },
    { timestamp: 40, event_type: 'module_destroyed', ship_id: 's', data: { module_name: 'Coilgun Battery' } },
    { timestamp: 41, event_type: 'module_destroyed', ship_id: 's', data: { module_name: 'Spinal Coiler Mount' } },
    { timestamp: 42, event_type: 'radiator_damaged', ship_id: 's', data: { radiator_position: 'tail_port', destroyed: true } },
    { timestamp: 43, event_type: 'module_destroyed', ship_id: 's', data: { module_name: 'Crew Quarters' } }
  ];
  const w = buildWrecks(events, shots).get('s');
  assert.deepEqual(w.map(x => [x.kind, x.slot ?? x.side ?? null]), [
    ['gun', 'weapon_1'],        // fired until 30, silent after
    ['gun', 'weapon_3'],        // weapon_2 still fires at 50
    ['spinal', null],
    ['radiator', 'port']
  ]);
  assert.equal(w[3].destroyed, true);
  assert.equal(wrecksAt({ wrecks: w }, 40.5).length, 2);
  assert.equal(wrecksAt({ wrecks: w }, 0).length, 0);
});

// --------------------------------------------------------------------------
// Spall direction
// --------------------------------------------------------------------------
test('spall leaves a breach along the normal and skids along the plating on a graze', () => {
  const N = new THREE.Vector3(0, 1, 0);
  // attacker straight ahead of a ship facing +z, round arriving 60 deg off the normal
  const base = { shipFwd: [0, 0, 1], approach: [0, Math.cos(Math.PI / 3), Math.sin(Math.PI / 3)] };
  const out = new THREE.Vector3();
  strikeSpallDir({ ...base, strike: 'breach' }, N, out);
  near(out.y, 1);
  strikeSpallDir({ ...base, strike: 'graze' }, N, out);
  assert.ok(out.z < -0.8 && out.y > 0, `graze ${out.toArray()}`);   // along the travel (-z), off the skin
  strikeSpallDir({ ...base, strike: 'impact' }, N, out);
  near(out.length(), 1);
  assert.ok(out.y > 0.5 && out.z < 0, `impact cone between normal and mirror ${out.toArray()}`);
});

// --------------------------------------------------------------------------
// Weapon timeline: threats, duds, fire index
// --------------------------------------------------------------------------
function threatLoader() {
  const loader = new BattleLoader();
  const ship = (x, vx) => ({ pos: [x, 0, 0], vel: [vx, 0, 0], fwd: [1, 0, 0] });
  loader.simTrace = [];
  for (let t = 0; t <= 6; t++) {
    loader.simTrace.push({
      t,
      ships: { alpha: ship(0, 0), beta: ship(100000, 0) },
      torpedoes: [
        { id: 't1', pos: [10000 * t, 0, 0], vel: [10000, 0, 0], source: 'alpha', target: 'beta', dv_remaining: 5 },
        { id: 't2', pos: [5000 * t, 0, 0], vel: [5000, 0, 0], source: 'alpha', target: 'beta', dv_remaining: 5, disabled: t >= 3 }
      ]
    });
  }
  loader.events = [
    { timestamp: 0, event_type: 'torpedo_launched', ship_id: 'alpha', data: { torpedo_id: 't1', target_id: 'beta' } },
    { timestamp: 0, event_type: 'torpedo_launched', ship_id: 'alpha', data: { torpedo_id: 't2', target_id: 'beta' } },
    { timestamp: 1, event_type: 'shot_fired', ship_id: 'beta', data: { target_id: 'alpha', weapon_slot: 'weapon_0' } },
    { timestamp: 3, event_type: 'pd_torpedo_disabled', ship_id: 'beta', data: { torpedo_id: 't2' } },
    { timestamp: 6, event_type: 'torpedo_miss', ship_id: 'alpha', data: { torpedo_id: 't1', target_id: 'beta', closest_approach_km: 0.005, hit_probability: 0.98 } }
  ];
  loader.buildProjectileHitMap(); loader.buildLastProjectileStates(); loader.buildTorpedoTimeline();
  return loader;
}

test('incoming torpedoes: count, soonest closing ETA and seeker-blinded rounds', () => {
  const tl = new WeaponTimeline(threatLoader());
  const at2 = tl.threatsAt(2).get('beta');
  assert.equal(at2.count, 2);
  assert.equal(at2.live, 2);
  near(at2.eta, (100000 - 20000) / 10000, 1e-6);
  near(at2.rangeKm, 80);
  // a seeker-blinded round still closing keeps counting: it coasts on and can strike
  const at4 = tl.threatsAt(4).get('beta');
  assert.equal(at4.count, 2);
  assert.equal(at4.live, 1);
  assert.equal(at4.blind, 1);
  assert.equal(tl.threatsAt(2).get('alpha'), undefined);
  // reuse of the output map does not leak entries
  const out = new Map([['stale', {}]]);
  tl.threatsAt(2, out);
  assert.ok(!out.has('stale'));
  assert.equal(threatLabel(at2), '2 TORP · 8s');
  assert.equal(threatLabel({ count: 0, live: 0, blind: 0 }), '');
  assert.ok(at2.eta < THREAT_IMMINENT_S);
});

test('a hit-roll failure inside the hull is a dud moment; shots and launches are indexed', () => {
  const tl = new WeaponTimeline(threatLoader());
  const dud = tl.moments.filter(m => m.kind === 'dud');
  assert.equal(dud.length, 1);
  assert.equal(dud[0].target, 'beta');
  assert.equal(dud[0].probability, 0.98);
  near(dud[0].closestKm, 0.005);
  assert.equal(tl.lastFire('beta', 0.5), null);
  assert.equal(tl.lastFire('beta', 1).target, 'alpha');
  assert.equal(tl.lastFire('alpha', 10).torpedo, true);
});

// --------------------------------------------------------------------------
// Engagement lines
// --------------------------------------------------------------------------
test('engagement lines: fire-control target first, then recent fire, then orders', () => {
  const ships = [
    { id: 'a1', faction: 'alpha', alive: true, tgt: 'b1' },
    { id: 'a2', faction: 'alpha', alive: true, tgt: null },
    { id: 'a3', faction: 'alpha', alive: true, tgt: null },
    { id: 'a4', faction: 'alpha', alive: true, tgt: 'a1' },      // own side: dropped
    { id: 'a5', faction: 'alpha', alive: false, tgt: 'b1' },     // dying shooter: dropped
    { id: 'b1', faction: 'beta', alive: true, tgt: 'a9' },       // dead target: dropped
    { id: 'b2', faction: 'beta', alive: true, tgt: null }
  ];
  const fire = {
    a1: { t: 99.5, target: 'b1', torpedo: false },
    a2: { t: 100 - SHOT_MEMORY_S - 1, target: 'b1', torpedo: false },   // too old
    a3: { t: 50, target: 'b2', torpedo: true }                          // a launch is remembered longer
  };
  const pairs = selectEngagements(ships, id => fire[id] || null, 100, id => (id === 'a2' || id === 'b2' ? (id === 'a2' ? 'b2' : 'a1') : null));
  const byFrom = Object.fromEntries(pairs.map(p => [p.from, p]));
  assert.deepEqual(Object.keys(byFrom).sort(), ['a1', 'a2', 'a3', 'b2']);
  assert.equal(byFrom.a1.to, 'b1');
  near(byFrom.a1.heat, (1 - 0.5 / ENGAGE_HOT_S) ** 2);
  assert.equal(byFrom.a2.to, 'b2', 'orders when the last shot is stale');
  assert.equal(byFrom.a2.heat, 0);
  assert.equal(byFrom.a3.to, 'b2');
  assert.equal(byFrom.b2.to, 'a1');
});

test('faction folds into a ribbon seed without losing the seed', () => {
  for (const [f, code] of [['alpha', 1], ['beta', 2], [undefined, 0]]) {
    const w = factionSeed(0.375, f);
    assert.equal(Math.floor(w * 0.5 + 0.001), code);
    near(w - 2 * code, 0.375);
  }
  near(factionSeed(1.25, 'beta') - 4, 0.25);
});

// --------------------------------------------------------------------------
// HUD helpers, torch cough, wear sections
// --------------------------------------------------------------------------
test('countdown, hit flash and torch cough are deterministic in battle time', () => {
  assert.equal(detonationLabel(6.2), 'DETONATION 7s');
  assert.equal(detonationLabel(-0.5), 'DETONATION 0s');
  assert.equal(detonationLabel(NaN), 'REACTOR UNSTABLE');
  assert.equal(hitFlash(-0.1), 0);
  assert.equal(hitFlash(0), 1);
  assert.ok(hitFlash(0.5) > hitFlash(1.0));
  assert.equal(hitFlash(2), 0);
  for (const t of [0, 0.11, 12.345, 300]) {
    const c = torchCough(t);
    assert.ok(c >= 0 && c <= 1);
    assert.equal(torchCough(t), c);
  }
  // it actually coughs: some dropouts over a few seconds
  let peak = 0;
  for (let t = 0; t < 5; t += 0.05) peak = Math.max(peak, torchCough(t));
  assert.ok(peak > 0.5);
});

test('wear sections follow the sim: bow-facing plating is nose, flanks lateral, aft tail', () => {
  const [n1, l1, t1] = wearSectionWeights(1, 0.9);
  assert.ok(n1 > 0.95 && t1 === 0);
  const [n2, l2, t2] = wearSectionWeights(0, 0);
  assert.ok(l2 > 0.99 && n2 === 0 && t2 === 0);
  const [, , t3] = wearSectionWeights(-1, -0.9);
  assert.ok(t3 > 0.95);
  for (const w of [wearSectionWeights(0.5, 0.6), wearSectionWeights(-0.4, -0.2)]) near(w[0] + w[1] + w[2], 1);
  assert.ok(l1 >= 0);
});

// --------------------------------------------------------------------------
// Duds against the drawn hull
// --------------------------------------------------------------------------
test('a miss is a dud when it passed inside the drawn hull, not inside a fixed 50 m', () => {
  const loader = new BattleLoader();
  const ids = ['near', 'flank', 'wide', 'nocpa', 'nocpa_lo'];
  loader.simTrace = [0, 1, 2].map(t => ({
    t,
    ships: { alpha: { pos: [0, 0, 0], vel: [0, 0, 0], fwd: [1, 0, 0] }, beta: { pos: [30000, 0, 0], vel: [0, 0, 0], fwd: [1, 0, 0] } },
    torpedoes: ids.map(id => ({ id, pos: [10000 * t, 0, 0], vel: [10000, 0, 0], source: 'alpha', target: 'beta', dv_remaining: 5 }))
  }));
  const miss = (id, data) => ({ timestamp: 2, event_type: 'torpedo_miss', ship_id: 'alpha', data: { torpedo_id: id, target_id: 'beta', ...data } });
  loader.events = [
    ...ids.map(id => ({ timestamp: 0, event_type: 'torpedo_launched', ship_id: 'alpha', data: { torpedo_id: id, target_id: 'beta' } })),
    // torpedo.json t=105: a failed 0.83 roll 100 m out, deep inside a drawn corvette
    miss('near', { closest_approach_km: 0.09995, hit_probability: 0.83 }),
    miss('flank', { closest_approach_km: 3, hit_probability: 0 }),
    miss('wide', { closest_approach_km: 40, hit_probability: 0 }),
    miss('nocpa', { hit_probability: 0.83 }),
    miss('nocpa_lo', { hit_probability: 0.2 })
  ];
  loader.buildProjectileHitMap(); loader.buildLastProjectileStates(); loader.buildTorpedoTimeline();
  const tl = new WeaponTimeline(loader);
  const duds = new Map(tl.moments.filter(m => m.kind === 'dud').map(m => [m.track.id, m]));
  assert.deepEqual([...duds.keys()].sort(), ['flank', 'near', 'nocpa']);
  assert.ok(DUD_REACH_KM > 2.6 * 8 / 2, 'reach covers the drawn dreadnought half-length');
  // drawn radius toward the round, km (scene units): corvette flank 0.52, dreadnought bow 10.4
  const corvette = 0.13 * 8 / 2, dreadBow = 2.6 * 8 / 2;
  assert.equal(dudSkims(duds.get('near'), corvette), true);
  assert.equal(dudSkims(duds.get('flank'), corvette), false, 'cleared the drawn corvette');
  assert.equal(dudSkims(duds.get('flank'), dreadBow), true, 'through the drawn dreadnought');
  // no closest approach recorded: the failed roll's P(hit) decides
  assert.equal(dudSkims(duds.get('nocpa'), corvette), true);
  assert.equal(dudSkims({ closestKm: null, probability: DUD_P - 0.01 }, corvette), false);
});

// --------------------------------------------------------------------------
// Spinal muzzles
// --------------------------------------------------------------------------
test('spinal muzzle: the hull kit\'s own point first, else the per-class table', () => {
  // on the axis, as the hull kit builds it (Hulls.js exports the same point)
  assert.deepEqual(SPINAL_MUZZLE.dreadnought, [0, 0.74]);
  const W = 5.6, L = 20.8;
  const muzzle = (ud) => Projectiles.prototype.localMuzzle.call({ s3: new THREE.Vector3() },
    { userData: { size: { length: L, width: W }, ...ud } }, { spinal: true }, new THREE.Vector3(0, 0, 1),
    { pos: new THREE.Vector3(), dir: new THREE.Vector3() }).pos;
  near(muzzle({ shipType: 'dreadnought' }).distanceTo(new THREE.Vector3(0, 0, 0.74 * L)), 0);
  near(muzzle({ shipType: 'frigate' }).distanceTo(new THREE.Vector3(0, 0, 0.65 * L)), 0);
  const kit = new THREE.Vector3(0, -1.1, 14.2);
  near(muzzle({ shipType: 'dreadnought', spinalMuzzle: kit }).distanceTo(kit), 0);
  // the wrecked-mount scorch reads the same point
  near(spinalMuzzleInto({ shipType: 'dreadnought', spinalMuzzle: kit }, W, L, new THREE.Vector3()).distanceTo(kit), 0);
  near(spinalMuzzleInto({ shipType: 'battleship' }, W, L, new THREE.Vector3()).z, 0.6 * L);
});

// --------------------------------------------------------------------------
// Hull wear: finite uniforms, kept across live rebuilds, carried into the breakup
// --------------------------------------------------------------------------
const finiteUniforms = (w) => {
  for (const [k, u] of Object.entries(w.uniforms)) {
    const v = u.value;
    if (typeof v === 'number') assert.ok(Number.isFinite(v), `${k} = ${v}`);
    else if (v?.isVector3) assert.ok(v.toArray().every(Number.isFinite), `${k} = ${v.toArray()}`);
  }
};
// a drawn hull with a dummy noise texture (the real one needs a canvas)
function wornShip(L, W) {
  const g = boxShip(L, W);
  g.userData.parts.push({ geom: new THREE.BoxGeometry(W * 0.5, W * 0.5, L * 0.2).translate(0, 0, L * 0.3), center: new THREE.Vector3(0, 0, L * 0.3), mat: 'hull' });
  g.userData.materials = { hull: new THREE.MeshStandardMaterial() };
  return g;
}
const seedNoise = (w) => { w.uniforms.uWearNoise.value ||= new THREE.Texture(); return w; };

test('a dying hull carries the recorded armour and local heat until breakup', () => {
  const tl = buildDamageTimeline(fleetRecording());
  const hurt = hullWearAt(tl, 'beta_1', 15);
  near(hurt.armor.lateral, 0.25);
  assert.equal(hurt.heat, 0);
  assert.equal(hurt.reach, 0);
  const dying = hullWearAt(tl, 'beta_1', 30);
  near(dying.progress, 5 / 8);
  assert.ok(dying.reach > 0.08 && dying.reach < 0.15);
  assert.ok(dying.heat > 0 && dying.heat <= 1);
  for (const w of [hurt, dying, hullWearAt(tl, 'alpha_1', 30)]) {
    for (const v of [w.soot, w.heat, w.reach, w.armor.nose, w.armor.lateral, w.armor.tail]) assert.ok(Number.isFinite(v));
  }
});

test('HullWear uniforms stay finite for damaged, dying and garbage inputs', () => {
  const w = seedNoise(new HullWear(wornShip(8, 2), 11));
  assert.equal(w.update({ nose: 1, lateral: 0.25, tail: 1 }, 0.2, 0, 0), true);
  finiteUniforms(w);
  near(w.uniforms.uLoss.value.y, 0.75);
  w.update({ nose: 0.5, lateral: 0.1, tail: 0.9 }, 0.85, 0.7, 0.125);
  finiteUniforms(w);
  near(w.uniforms.uReach.value, 1);
  near(w.uniforms.uHeat.value, 0.7);
  w.update({ nose: NaN, lateral: undefined, tail: Infinity }, NaN, Infinity, NaN);
  finiteUniforms(w);
  assert.equal(w.uniforms.uReach.value, 0);
  // nothing to show: hidden, still finite
  assert.equal(w.update({ nose: 1, lateral: 1, tail: 1 }, 0, 0, 0.25), false);
  assert.equal(w.mesh.visible, false);
  finiteUniforms(w);
});

test('ship views keep their wear skin across a live-mode rebuild', () => {
  const rec = fleetRecording();
  const ships = new Map([['beta_1', wornShip(8, 2)], ['alpha_1', wornShip(8, 2)]]);
  const { fx } = stubFx(rec, ships);
  const loader = { events: rec.events, simTrace: rec.sim_trace };
  fx.setRecording(loader);
  const wear = seedNoise(fx.view('beta_1').wear);
  wear.update({ nose: 1, lateral: 0.25, tail: 1 }, 0.3, 0, 0.25);
  const mesh = wear.mesh;
  assert.ok(mesh && mesh.parent === ships.get('beta_1'));
  // a 2 s live append: same skin, same merged geometry, still on the hull
  fx.setRecording(loader);
  assert.equal(fx.view('beta_1').wear, wear);
  assert.equal(wear.mesh, mesh);
  assert.equal(mesh.parent, ships.get('beta_1'));
  // a ship whose drawn group was replaced gets a fresh skin; the old one is released
  ships.set('beta_1', wornShip(8, 2));
  fx.setRecording(loader);
  assert.equal(wear.mesh, null);
  assert.notEqual(fx.view('beta_1').wear, wear);
  assert.equal(fx._keptWear.size, 0);
});

test('torn sections carry the hulk\'s wear instead of clean livery', () => {
  const rec = fleetRecording();
  const g = wornShip(8, 2);
  g.userData.reactorPos = new THREE.Vector3(0, 0, -2.4);
  const { fx } = stubFx(rec, new Map([['beta_1', g]]));
  seedNoise(fx.view('beta_1').wear);
  const wear = fx.wearAt('beta_1', 32.95);
  assert.ok(wear.soot > 0);
  near(wear.armor.lateral, 0.25);
  assert.equal(wear.skin, fx.view('beta_1').wear);
  const partsBefore = g.userData.parts.map(p => p.geom.attributes.position.array.slice());
  let seed = 3;
  const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  const broken = breakHull(g, rnd, null, wear);
  assert.ok(broken.sections.length >= 1);
  for (const sec of broken.sections) {
    assert.ok(sec.wear, 'section has a wear skin');
    assert.equal(sec.wear.parent, sec.mesh);
    const u = sec.wear.userData.uniforms;
    near(u.uOrigin.value.distanceTo(sec.center), 0);
    near(u.uLoss.value.y, 0.75);
    near(u.uSoot.value, wear.soot);
    near(u.uHeat.value, wear.heat);
    near(u.uReach.value, wear.reach * 8);
    near(u.uReactorZ.value, -2.4);
    near(sec.wear.userData.heat, wear.heat);
    assert.equal(u.uWearNoise.value, wear.skin.uniforms.uWearNoise.value, 'shared noise, not a re-uploaded clone');
    assert.notEqual(u.uLoss.value, wear.skin.uniforms.uLoss.value);
    // noise stays in ship-local coordinates: the skin is offset by the section centroid
    sec.wear.geometry.computeBoundingBox();
    const bb = sec.wear.geometry.boundingBox;
    assert.ok(bb.min.z < 0 && bb.max.z > 0, 'skin geometry centred like the section');
  }
  // the hull kit's own geometry is untouched
  g.userData.parts.forEach((p, i) => assert.deepEqual(p.geom.attributes.position.array, partsBefore[i]));
  // a pristine hulk carries nothing over
  const clean = breakHull(g, rnd, null, { armor: { nose: 1, lateral: 1, tail: 1 }, soot: 0, skin: fx.view('beta_1').wear });
  for (const sec of clean.sections) assert.equal(sec.wear, null);
});

test('a dud skids on the drawn plating: the hull raycast follows the group pose', () => {
  const g = boxShip(8, 2);
  g.position.set(5, 0, 0);
  g.rotation.set(0, Math.PI / 2, 0);          // long axis along world x
  const { fx } = stubFx(fleetRecording(), new Map([['beta_1', g]]));
  const P = new THREE.Vector3(), N = new THREE.Vector3();
  assert.equal(fx.hullSurface('beta_1', new THREE.Vector3(7, 10, 0), new THREE.Vector3(0, -1, 0), P, N), true);
  near(P.y, 1); near(P.x, 7); near(N.y, 1);
  // along the (rotated) long axis the bow face is 4 out
  assert.equal(fx.hullSurface('beta_1', new THREE.Vector3(20, 0, 0), new THREE.Vector3(-1, 0, 0), P, N), true);
  near(P.x, 9); near(N.x, 1);
  // a ray that clears the hull, and a ship that is not drawn
  assert.equal(fx.hullSurface('beta_1', new THREE.Vector3(30, 10, 0), new THREE.Vector3(0, -1, 0), P, N), false);
  assert.equal(fx.hullSurface('nobody', new THREE.Vector3(7, 10, 0), new THREE.Vector3(0, -1, 0), P, N), false);
});

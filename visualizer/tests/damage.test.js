import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildDamageTimeline, damageStateAt, marksUpTo, craterHeat, ventStrength, ventLife,
  shipStateAt, worldToLocalDir, localToWorldDir, localBasis
} from '../src/DamageTimeline.js';
import { visualImpactTime } from '../src/render/DamageFX.js';

// Two ships on the x axis: alpha at the origin facing +x, beta 100 km out
// facing back at it. Beta's hull fails from t=20, it dies spiralling at 30.
function recording() {
  const trace = [];
  for (let t = 0; t <= 40; t++) {
    const bHull = t < 12 ? 100 : t < 20 ? 60 : t < 30 ? 30 : 20;
    trace.push({
      t,
      ships: {
        alpha: { pos: [0, 0, 0], vel: [0, 0, 0], fwd: [1, 0, 0], hull: 100 },
        beta: {
          pos: [100000, 0, 0], vel: [-500, 0, 0], fwd: [-1, 0, 0], hull: bHull,
          dying: t >= 30 && t < 36, destroyed: t >= 36
        }
      },
      torpedoes: t === 9 ? [{ id: 'torp_1', pos: [90000, 0, 20000] }] : []
    });
  }
  const events = [
    { timestamp: 5, event_type: 'hit', ship_id: 'beta',
      data: { shooter_id: 'alpha', hit_location: 'nose', kinetic_energy_gj: 3, penetrated: false, projectile_id: 'p1' } },
    { timestamp: 11, event_type: 'hit', ship_id: 'beta',
      data: { shooter_id: 'alpha', hit_location: 'lateral', kinetic_energy_gj: 8, penetrated: true, critical_hit: true } },
    { timestamp: 11, event_type: 'module_damaged', ship_id: 'beta', data: { module_name: 'Crew Quarters', damage_gj: 2 } },
    { timestamp: 10, event_type: 'torpedo_impact', ship_id: 'alpha',
      data: { torpedo_id: 'torp_1', target_id: 'beta', total_damage_gj: 24.5, hit_location: 'lateral' } },
    { timestamp: 10, event_type: 'armor_damage', ship_id: 'beta',
      data: { location: 'lateral', damage_gj: 24.5, penetrated: true, source: 'kinetic' } },
    { timestamp: 10, event_type: 'module_destroyed', ship_id: 'beta', data: { module_name: 'Main Fuel Tank' } },
    // a hit on the other ship, never penetrating
    { timestamp: 15, event_type: 'hit', ship_id: 'alpha',
      data: { shooter_id: 'beta', hit_location: 'nose', kinetic_energy_gj: 1, penetrated: false } }
  ];
  return { events, sim_trace: trace };
}

test('hits and torpedo strikes become marks on the ship that was hit', () => {
  const tl = buildDamageTimeline(recording());
  const beta = tl.ships.get('beta');
  const combat = beta.marks.filter(m => m.kind === 'slug' || m.kind === 'torpedo');
  assert.deepEqual(combat.map(m => [m.kind, m.t, m.section]), [
    ['slug', 5, 'nose'], ['torpedo', 10, 'lateral'], ['slug', 11, 'lateral']
  ]);
  assert.equal(tl.ships.get('alpha').marks.length, 1);
  // torpedo breach is read from the same-tick kinetic armour event
  const torp = combat[1];
  assert.equal(torp.penetrated, true);
  assert.equal(torp.vent, 'fuel');
  const slug = combat[2];
  assert.equal(slug.vent, 'atmo');       // crew quarters breached
  assert.equal(combat[0].vent, null);    // armour held: scorch, no venting
  // marks are globally time sorted and uniquely identified
  const ts = tl.marks.map(m => m.t);
  assert.deepEqual(ts, [...ts].sort((a, b) => a - b));
  assert.equal(new Set(tl.marks.map(m => m.uid)).size, tl.marks.length);
});

test('aim follows the attacker bearing in the ship frame', () => {
  const tl = buildDamageTimeline(recording());
  const [nose] = tl.ships.get('beta').marks;
  // alpha is dead ahead of beta (beta faces -x toward it)
  assert.ok(nose.approach[2] > 0.99, `approach ${nose.approach}`);
  assert.equal(nose.aim.end, 1);
  // the torpedo came in from +z world = beta's local +x flank
  const torp = tl.ships.get('beta').marks.find(m => m.kind === 'torpedo');
  assert.equal(torp.aim.end, 0);
  assert.ok(torp.approach[0] > 0.5, `approach ${torp.approach}`);
  // local basis matches three.js lookAt(fwd) with +Y up
  const B = localBasis([-1, 0, 0]);
  assert.deepEqual(B.z, [-1, 0, 0]);
  assert.deepEqual(B.x.map(v => Math.round(v)), [0, 0, 1]);
  const w = localToWorldDir([-1, 0, 0], worldToLocalDir([-1, 0, 0], [0.6, 0.8, 0]));
  assert.ok(Math.abs(w[0] - 0.6) < 1e-9 && Math.abs(w[1] - 0.8) < 1e-9);
});

test('the timeline is deterministic: rebuilding yields identical marks', () => {
  const strip = (tl) => tl.marks.map(m => ({
    uid: m.uid, t: m.t, kind: m.kind, seed: m.seed, aim: m.aim, severity: m.severity,
    vent: m.vent, ventSize: m.ventSize, debris: m.debris
  }));
  assert.deepEqual(strip(buildDamageTimeline(recording())), strip(buildDamageTimeline(recording())));
});

test('damage state is a pure function of time, so scrubbing back removes damage', () => {
  const tl = buildDamageTimeline(recording());
  const late = damageStateAt(tl, 'beta', 33);
  const early = damageStateAt(tl, 'beta', 4);
  const again = damageStateAt(tl, 'beta', 33);
  assert.deepEqual(late, again);
  assert.equal(early.count, 0);
  assert.equal(early.breaches, 0);
  assert.equal(early.smoke, 0);
  assert.equal(early.sparks, 0);
  assert.equal(late.count, 3);
  assert.ok(late.breaches >= 2);
  assert.equal(late.dying, true);
  assert.equal(late.smoke, 1);
  assert.equal(late.sparks, 1);
  // hull 60%: sparks/flicker begin, smoke not yet heavy; hull 30%: smoking
  const mid = damageStateAt(tl, 'beta', 15);
  const worse = damageStateAt(tl, 'beta', 25);
  assert.ok(mid.sparks > 0 && mid.sparks < 1);
  assert.ok(worse.smoke > mid.smoke);
  assert.equal(damageStateAt(tl, 'alpha', 33).smoke, 0);
  assert.equal(marksUpTo(tl.ships.get('beta').marks, 10.5), 2);
});

test('a critical reactor never invents remote damage or consumes compartment air', () => {
  const tl = buildDamageTimeline(recording());
  const sd = tl.ships.get('beta');
  assert.equal(sd.dyingStart, 30);
  assert.equal(sd.deathTime, 36);
  assert.equal(sd.marks.filter(m => ['breach', 'pop', 'secondary'].includes(m.kind)).length, 0);
  assert.equal(damageStateAt(tl, 'beta', 35).breaches, damageStateAt(tl, 'beta', 29).breaches);
});

test('craters cool to black and vents bleed down', () => {
  assert.equal(craterHeat(-1), 0);
  assert.ok(craterHeat(0.2) > 1.0, 'white hot on impact');
  assert.ok(craterHeat(3) > 0.3 && craterHeat(3) < 0.9, 'orange after a few seconds');
  assert.ok(craterHeat(12) > 0 && craterHeat(12) < 0.15, 'dull ember at 12 s');
  assert.equal(craterHeat(30), 0, 'cold scorch');
  for (let a = 0.5; a < 20; a += 0.5) assert.ok(craterHeat(a + 0.5) <= craterHeat(a));
  const tl = buildDamageTimeline(recording());
  const breach = tl.ships.get('beta').marks.find(m => m.kind === 'torpedo');
  assert.equal(ventStrength(breach, -0.1), 0);
  assert.ok(ventStrength(breach, 1) > 0.5);
  assert.ok(ventStrength(breach, 10) < ventStrength(breach, 1));
  assert.equal(ventStrength(breach, ventLife(breach) + 1), 0);
  const scorch = tl.ships.get('beta').marks[0];
  assert.equal(ventStrength(scorch, 1), 0);
});

test('ship pose lerps between trace frames and flags switch at their frame', () => {
  const rec = recording();
  const st = shipStateAt(rec.sim_trace, 'beta', 29.5);
  assert.equal(st.pos[0], 100000);
  assert.equal(st.dying, false);
  assert.equal(shipStateAt(rec.sim_trace, 'beta', 30).dying, true);
  assert.ok(Math.abs(shipStateAt(rec.sim_trace, 'beta', 11.5).hull - 0.8) < 1e-9);
});

test('coilgun marks use the travel-adjusted impact time when known', () => {
  const loader = {
    projectileHits: new Map([['p1', { impact_position: [1000, 0, 0] }]]),
    lastProjectileState: new Map([['p1', { time: 4, pos: [0, 0, 0], vel: [2000, 0, 0] }]])
  };
  const e = recording().events[0];
  assert.equal(visualImpactTime(loader, e), 4.5);
  const tl = buildDamageTimeline(recording(), { impactTime: (ev) => visualImpactTime(loader, ev) });
  assert.equal(tl.ships.get('beta').marks[0].t, 4.5);
  assert.equal(visualImpactTime(loader, recording().events[1]), 11);
});

test('a backward seek replays the vent slots that later holes took over', async () => {
  const { rewindStart } = await import('../src/render/DamageFX.js');
  // 60 marks, every other one vents: 30 vents > a 20-slot vent buffer
  const marks = Array.from({ length: 60 }, (_, i) => ({ t: i, index: i, vent: i % 2 ? 'atmo' : null }));
  const vents = marks.filter(m => m.vent);
  // resolved through t=59; seek back to t=30.5: vents 1,3,...,29 (15) all
  // must be rewritten, the oldest being mark 1
  assert.equal(rewindStart(vents, 30.5, 60, 20), 1);
  // seek back to t=50.5: 25 vents so far, slots hold the last 20 -> from vent #5 (mark 11)
  assert.equal(rewindStart(vents, 50.5, 60, 20), 11);
  // before the first vent nothing is in the slots; a mark not resolved yet stays so
  assert.equal(rewindStart(vents, 0.5, 60, 20), 60);
  assert.equal(rewindStart(vents, 50.5, 7, 20), 7);
  // nothing wraps: keep going from where we are
  assert.equal(rewindStart(vents, 50.5, 60, 40), 60);
  assert.equal(rewindStart([], 40.5, 60, 40), 60);
});

test('the wound skin lies on a pointy wedge prow with zero overhang', async () => {
  const THREE = await import('three');
  const { HullKit } = await import('../src/render/Hulls.js');
  const { HullCells, CELL_EDGE } = await import('../src/render/HullCells.js');
  const { decalFrame } = await import('../src/render/Craters.js');
  const W = 2;
  const kit = new HullKit({ length: 10, width: W }, 42);
  const prow = kit.prow('hull', 1, 0.8, 3, 4);
  prow.computeBoundingBox();
  const bb = prow.boundingBox;
  // Hit right near the pointy tip of the wedge prow on the angled port-nose face
  const center = new THREE.Vector3(0.18, 0.15, bb.max.z - 0.15);
  const normal = new THREE.Vector3(0.75, 0.35, 0.56).normalize();
  const cells = new HullCells([{ geom: prow }], W);
  const { ids, near } = cells.touch(center, decalFrame(normal, 0.4), 0.9);
  assert.ok(ids.length > 4 && near.length === ids.length, 'the prow is cut into cells');
  assert.ok(near.every(d => d >= 0 && d < 0.9));
  // Every cell is a piece of a prow facet: its corners lie in the facet's
  // plane and inside the facet, it faces the way the facet does
  const P = prow.attributes.position, tris = [];
  for (let i = 0; i < P.count; i += 3) {
    const t = new THREE.Triangle(...[0, 1, 2].map(k => new THREE.Vector3().fromBufferAttribute(P, i + k)));
    if (t.getArea() > 1e-9) tris.push(t);
  }
  const v = new THREE.Vector3(), q = new THREE.Vector3(), n = new THREE.Vector3();
  let area = 0;
  for (const id of ids) {
    const corner = [0, 1, 2].map(k => new THREE.Vector3().fromArray(cells.pos, id * 9 + k * 3));
    const own = new THREE.Triangle(...corner);
    const home = tris.find(t => corner.every(c => t.closestPointToPoint(v.copy(c), q).distanceTo(c) < 1e-6)
      && t.getNormal(n).dot(own.getNormal(new THREE.Vector3())) > 0.999);
    assert.ok(home, `cell ${id} hangs off the prow`);
    n.fromArray(cells.nor, id * 3);
    assert.ok(n.dot(own.getNormal(new THREE.Vector3())) > 0.999 && n.dot(normal) > 0, 'turned towards the hit');
    for (let k = 0; k < 3; k++) assert.ok(corner[k].distanceTo(corner[(k + 1) % 3]) <= W * CELL_EDGE + 1e-9);
    area += own.getArea();
  }
  assert.ok(area > 0.05);
  // the same cells serve the next hit there, and nothing is cut twice
  const count = cells.count;
  assert.deepEqual(cells.touch(center, decalFrame(normal, 0.4), 0.9), { ids, near });
  assert.equal(cells.count, count);
  prow.dispose();
});

test('recorded physical breach vent metadata overrides heuristic vent kind, tau, and direction', () => {
  const rec = recording();
  rec.events.push({
    timestamp: 10,
    event_type: 'penetration',
    ship_id: 'beta',
    data: {
      location: 'lateral',
      remaining_energy_gj: 7.5,
      ordnance_id: 'torp_1',
      vent_kind: 'coolant',
      vent_tau_s: 42.5,
      vent_size: 0.78,
      vent_local_dir: [0, 1, 0.1],
      vent_axial: -0.25,
    },
  });
  const tl = buildDamageTimeline(rec);
  const m = tl.ships.get('beta').marks.find(x => x.ordnanceId === 'torp_1');
  assert.ok(m, 'torpedo mark exists');
  assert.equal(m.vent, 'coolant');
  assert.equal(m.ventSize, 0.78);
  assert.equal(m.ventTau, 42.5);
  assert.deepEqual(m.ventDir, [0, 1, 0.1]);
  assert.ok(Math.abs(m.aim.azimuth - Math.PI / 2) < 1e-6);
  assert.ok(Math.abs(m.aim.axial - (-0.25)) < 1e-6);
});

test('recorded 3D hit_local_pos and hit_local_dir align craters and through-penetration exits', () => {
  const rec = recording();
  rec.events[0].data.hit_local_pos = [0.6, 0.8, 0.4];
  rec.events[0].data.hit_local_dir = [-0.4, -0.5, -0.768];
  rec.events[0].data.hit_flank = 'nose';
  rec.events.push({
    timestamp: 10,
    event_type: 'penetration',
    ship_id: 'beta',
    data: {
      location: 'lateral',
      remaining_energy_gj: 12.0,
      ordnance_id: 'torp_1',
      hit_local_pos: [1.0, 0.0, 0.2],
      hit_local_dir: [-0.866, 0.0, -0.5],
      hit_axial: 0.1,
      through_penetration: true,
    },
  });
  const tl = buildDamageTimeline(rec);
  const slug = tl.ships.get('beta').marks.find(x => x.ordnanceId === 'p1');
  assert.deepEqual(slug.hitPos, [0.6, 0.8, 0.4]);
  assert.deepEqual(slug.hitDir, [-0.4, -0.5, -0.768]);
  const torp = tl.ships.get('beta').marks.find(x => x.ordnanceId === 'torp_1');
  assert.equal(torp.throughPenetration, true);
  assert.deepEqual(torp.hitDir, [-0.866, 0.0, -0.5]);
  assert.ok(Math.abs(torp.aim.axial - 0.1) < 1e-6);
});

import test from 'node:test';
import assert from 'node:assert/strict';
import { buildDamageTimeline, ventLife, ventStrength } from '../src/DamageTimeline.js';
import { FLOW_STEP_S, ventGeometry, writeVentFlow } from '../src/render/VentPlume.js';

const hole = (t, id, fields = {}, ship_id = 's') => ({
  timestamp: t, event_type: 'hit', ship_id,
  data: { projectile_id: id, hit_location: 'nose', penetrated: true, vent_kind: 'atmo',
    vent_size: 0.75, vent_tau_s: 18.5, ...fields }
});
const loss = (t, name, extra = {}) => ({
  timestamp: t, event_type: 'module_destroyed', ship_id: 's', data: { module_name: name }, ...extra
});
function history(events, opts) {
  const rec = { events, ships: { s: { type: 'battleship' } } };
  const original = JSON.stringify(rec);
  const tl = buildDamageTimeline(rec, opts);
  assert.equal(JSON.stringify(rec), original, 'the recorded battle is read-only');
  return id => tl.byOrdnance.get(id);
}

test('air snaps open, falls rapidly, seals smoothly and stays sealed', () => {
  const m = history([hole(2, 'a')])('a');
  const s = age => ventStrength(m, age);
  assert.equal(s(-1), 0);
  assert.equal(s(0), 0);
  assert.ok(s(0.05) > 0.65);
  assert.ok(s(1.2) < 0.4 * s(0.05));
  assert.ok(s(3) > 0 && s(3) < 0.1 * s(0.05));
  assert.ok(ventLife(m) > 3 && ventLife(m) < 6);
  for (let t = 0.05; t < 6; t += 0.025) assert.ok(s(t + 0.025) <= s(t));
  assert.equal(s(ventLife(m)), 0);
  assert.equal(s(100), 0);
  assert.equal(m.ventTau, 18.5);
  assert.equal(m.ventSize, 0.75);
});

test('a wisp keeps the supply it had at launch, even on a direct seek into a fading leak', () => {
  const air = history([hole(2, 'a')])('a');
  const tank = history([hole(2, 'b', { vent_kind: 'fuel' })])('b');
  const geometry = ventGeometry(2, true);
  const { aFlow } = geometry.attributes;
  for (const mark of [air, tank]) {
    writeVentFlow(aFlow, 0, mark, 1);
    const now = aFlow.getY(0), earlier = aFlow.getZ(0), oldest = aFlow.getW(0);
    assert.ok(0 < now && now < earlier && earlier < oldest);
    writeVentFlow(aFlow, 1, mark, 1 - FLOW_STEP_S);
    assert.equal(aFlow.getY(1), earlier);
    assert.equal(aFlow.getZ(1), oldest);
    writeVentFlow(aFlow, 0, mark, 0.1);
    assert.equal(aFlow.getZ(0), aFlow.getW(0), 'the opening caps pre-impact samples');
    writeVentFlow(aFlow, 0, mark, 1);
    assert.equal(aFlow.getW(0), oldest);
  }
  geometry.dispose();
});

test('new holes tap only the air left in the struck section, even from another flank', () => {
  const get = history([
    hole(46, 'b', { hit_location: 'lateral', armor_panel: 'port_fwd' }),
    hole(1, 'a'), hole(100, 'c', { hit_location: 'lateral', hit_axial: 0.32 }),
    hole(47, 'mid', { hit_location: 'lateral', hit_local_pos: [1, 0, 0] }),
    hole(48, 'aft', { hit_location: 'tail' }), hole(49, 'other', {}, 's2')
  ]);
  assert.equal(get('a').ventPressure, 1);
  assert.ok(get('b').ventPressure > 0.25 && get('b').ventPressure < 0.4);
  assert.ok(get('c').ventPressure < get('b').ventPressure);
  assert.ok(ventLife(get('c')) < ventLife(get('b')) && ventLife(get('b')) < ventLife(get('a')));
  for (const id of ['mid', 'aft', 'other']) assert.equal(get(id).ventPressure, 1);
});

test('the destroying hit gets the first rush, later hits find only residual air', () => {
  const get = history([loss(9, 'Forward Hull Section'), hole(9, 'first'), hole(20, 'again'), hole(21, 'third')],
    { impactTime: e => e.timestamp + 0.61 });
  assert.equal(get('first').ventPressure, 1);
  assert.ok(get('again').ventPressure > 0 && get('again').ventPressure < 0.1);
  assert.equal(ventLife(get('third')), 0);
  assert.equal(ventStrength(get('third'), 0.1), 0);
  const prior = history([loss(1, 'Forward Hull Section'), hole(6, 'one'), hole(8, 'two')]);
  assert.ok(prior('one').ventPressure < 0.1);
  assert.ok(prior('two').ventPressure < prior('one').ventPressure);
});

test('internal spaces use the class layout, mere damage and exterior fittings do not empty them', () => {
  const get = history([
    loss(1, 'Forward Hull Section', { event_type: 'module_damaged' }),
    loss(2, 'Bridge Armored Bulkhead Forward'), loss(3, 'Primary Sensor Array'),
    loss(3, 'Command Bridge'), hole(5, 'fore'), hole(6, 'mid', { hit_location: 'lateral', hit_axial: 0 })
  ]);
  assert.equal(get('fore').ventPressure, 1);
  assert.equal(get('mid').ventPressure, 0.3);
});

test('a simultaneous volley shares one supply independent of the order of the holes', () => {
  const events = [hole(1, 'big'), hole(1, 'small', { vent_size: 0.45 }), hole(3, 'later')];
  const a = history(events), b = history(events.slice().reverse());
  for (const id of ['big', 'small', 'later']) assert.equal(a(id).ventPressure, b(id).ventPressure);
  assert.equal(a('big').ventPressure, a('small').ventPressure);
  assert.ok(ventStrength(a('big'), 0.05) + ventStrength(a('small'), 0.05) <= 1);
  assert.ok(a('later').ventPressure < 0.2);
});

test('a centreline hit belongs to the middle even on two-band armour', () => {
  const get = history([
    loss(3, 'Central Hull Section'),
    hole(5, 'mid', { hit_location: 'lateral', armor_panel: 'port_fwd', hit_axial: 0.02 }),
    hole(6, 'bow')
  ]);
  assert.ok(get('mid').ventPressure < 0.1);
  assert.equal(get('bow').ventPressure, 1);
});

test('legacy hits, stopped rounds and independent tank leaks respect the pressure history', () => {
  const get = history([
    { timestamp: 1, ship_id: 's', event_type: 'penetration', data: { vent_kind: 'atmo' } },
    hole(1, 'stopped', { penetrated: false, vent_kind: null }),
    hole(2, 'old', { vent_kind: null }), loss(2, 'Forward Hull Section'),
    hole(7, 'tank', { vent_kind: 'fuel' }), hole(20, 'coolant', { vent_kind: 'coolant' }),
    hole(30, 'old2', { vent_kind: null })
  ]);
  assert.equal(get('stopped').vent, null);
  assert.equal(get('old').ventPressure, 1);
  assert.ok(get('old2').ventPressure < 0.1);
  for (const id of ['tank', 'coolant']) {
    assert.ok(ventStrength(get(id), 1) > 0.5);
    assert.ok(ventLife(get(id)) > 30);
  }
});

test('only a penetrating round can inherit an anonymous breach from the same tick', () => {
  const atImpact = (event_type, data) => ({ timestamp: 1, ship_id: 's', event_type, data });
  const get = history([
    atImpact('penetration', { vent_kind: 'atmo', vent_size: 0.8, through_penetration: true }),
    atImpact('hit', { projectile_id: 'unknown', hit_location: 'nose' }),
    atImpact('armor_damage', { torpedo_id: 'stopped', source: 'kinetic', penetrated: false }),
    atImpact('torpedo_impact', { torpedo_id: 'stopped', hit_location: 'nose' }),
    hole(1, 'breach', { vent_kind: null }),
    hole(5, 'later')
  ]);
  for (const id of ['unknown', 'stopped']) {
    assert.equal(get(id).vent, null, id);
    assert.ok(!get(id).throughPenetration, id);
  }
  assert.equal(get('breach').ventSize, 0.8);
  assert.equal(get('breach').throughPenetration, true);
  assert.equal(get('breach').ventPressure, 1);
  assert.ok(get('later').ventPressure > 0.3);
});

test('a named penetration still supplies its own vent if a legacy hit omits the flag', () => {
  const get = history([
    { timestamp: 1, ship_id: 's', event_type: 'penetration', data: { ordnance_id: 'p', vent_kind: 'coolant' } },
    { timestamp: 1, ship_id: 's', event_type: 'hit', data: { projectile_id: 'p' } }
  ]);
  assert.equal(get('p').vent, 'coolant');
});

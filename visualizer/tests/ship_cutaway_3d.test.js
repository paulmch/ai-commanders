import test from 'node:test';
import assert from 'node:assert/strict';
import { getModules3DForShipType } from '../src/shipModules.js';
import {
  CUTAWAY_MODES,
  CUTAWAY_PRESETS,
  ShipCutaway3D,
  buildArmorShellGeometry,
  computeModuleHitFlash,
  panelHealth,
  projectPoint3D,
  reactorBlastRadius,
  resolveImpactGeometry,
} from '../src/ShipCutaway3D.js';

const ALL_CLASSES = [
  'corvette',
  'frigate',
  'destroyer',
  'cruiser',
  'cruiser_torpedo',
  'battlecruiser',
  'battleship',
  'dreadnought',
  'dreadnought_siege',
];

test('SHIP_MODULES_3D provides 3D coordinates, 6-side bulkheads, and band counts for all 9 classes', () => {
  for (const cls of ALL_CLASSES) {
    const spec = getModules3DForShipType(cls);
    assert.ok(spec && spec.modules.length > 10, `${cls} should have 3D modules`);
    const expectedBands = ['corvette', 'frigate', 'destroyer'].includes(cls) ? 2 : 3;
    assert.equal(spec.bands.length, expectedBands, `${cls} lateral band count`);

    const bridge = spec.modules.find((m) => m.type === 'bridge');
    const reactor = spec.modules.find((m) => m.type === 'reactor' && m.name.includes('Main'));
    assert.ok(bridge, `${cls} bridge`);
    assert.ok(reactor, `${cls} main reactor`);
    assert.ok(Math.abs(bridge.x) <= 0.3, `${cls} bridge centered (${bridge.x})`);
    assert.ok(reactor.x < -0.35, `${cls} reactor aft near drive (${reactor.x})`);

    const bulkheads = spec.modules.filter((m) => m.type === 'armor');
    assert.equal(bulkheads.length, 12, `${cls} should have 6 bridge + 6 reactor bulkheads`);
    for (const bh of bulkheads) {
      assert.ok(Array.isArray(bh.n) && bh.n.length === 3, `${cls} ${bh.name} normal`);
    }
  }
});

test('buildArmorShellGeometry produces 8-panel small belt and 12-panel large belt plus nose/tail caps', () => {
  const smallIds = new Set(buildArmorShellGeometry(['fwd', 'aft']).map((p) => p.id));
  assert.equal(smallIds.size, 10); // nose + tail + 4x2
  assert.ok(smallIds.has('port_fwd') && smallIds.has('ventral_aft') && !smallIds.has('port_mid'));

  const largeIds = new Set(buildArmorShellGeometry(['fwd', 'mid', 'aft']).map((p) => p.id));
  assert.equal(largeIds.size, 14); // nose + tail + 4x3
  assert.ok(largeIds.has('starboard_mid') && largeIds.has('dorsal_aft') && largeIds.has('nose') && largeIds.has('tail'));
});

test('panelHealth resolves sectioned panels, breached plates, and legacy aggregate fallback', () => {
  const damageState = {
    armor: { nose: 100, lateral: 20, tail: 30 },
    initialArmor: { nose: 100, lateral: 40, tail: 30 },
    armorPanels: { port_fwd: 0, port_aft: 40, starboard_fwd: 20 },
    initialArmorPanels: { port_fwd: 40, port_aft: 40, starboard_fwd: 40 },
  };
  const breached = panelHealth('port_fwd', damageState);
  assert.equal(breached.breached, true);
  assert.equal(breached.pct, 0);

  const half = panelHealth('starboard_fwd', damageState);
  assert.equal(half.breached, false);
  assert.equal(half.pct, 0.5);

  const legacy = panelHealth('port_fwd', {
    armor: { nose: 100, lateral: 10, tail: 30 },
    initialArmor: { nose: 100, lateral: 40, tail: 30 },
  });
  assert.equal(legacy.pct, 0.25);
});

test('every ship in SHIP_MODULES_3D exports space-filling 3D compartment box half-extents (hx, hy, hz)', () => {
  for (const st of ['corvette', 'frigate', 'destroyer', 'cruiser', 'cruiser_torpedo', 'battlecruiser', 'battleship', 'dreadnought', 'dreadnought_siege']) {
    const spec = getModules3DForShipType(st);
    assert.ok(spec && spec.modules.length > 0, st);
    for (const m of spec.modules) {
      assert.ok(m.hx > 0 && m.hy > 0 && m.hz > 0, `${st}/${m.name} missing 3D box extents`);
    }
  }
});

test('ShipCutaway3D projects finite coords across all presets and renders all 3 modes cleanly', () => {
  for (const [name, p] of Object.entries(CUTAWAY_PRESETS)) {
    const out = projectPoint3D(1, -0.5, 0.5, p.yaw, p.pitch, 248, 172);
    assert.ok(Number.isFinite(out.sx) && Number.isFinite(out.sy) && Number.isFinite(out.depth), name);
  }

  let drawCalls = 0;
  const fakeCtx = {
    save() {},
    restore() {},
    setTransform() {},
    clearRect() {},
    createRadialGradient() { return { addColorStop() {} }; },
    fillRect() { drawCalls++; },
    strokeRect() { drawCalls++; },
    beginPath() {},
    moveTo() {},
    lineTo() {},
    closePath() {},
    arc() {},
    fill() { drawCalls++; },
    stroke() { drawCalls++; },
    setLineDash() {},
    fillText() { drawCalls++; },
  };
  const fakeCanvas = {
    width: 248,
    height: 172,
    classList: { add() {}, remove() {} },
    getContext() { return fakeCtx; },
    getBoundingClientRect() { return { left: 0, top: 0, width: 248, height: 172 }; },
    addEventListener() {},
  };
  const fakeTooltip = { textContent: '', className: '' };
  globalThis.window = { devicePixelRatio: 1 };

  const view = new ShipCutaway3D(fakeCanvas, { tooltipEl: fakeTooltip });
  const dmg = {
    armor: { nose: 150, lateral: 30, tail: 40 },
    initialArmor: { nose: 150, lateral: 45, tail: 40 },
    armorPanels: {
      port_fwd: 0, port_mid: 20, port_aft: 45,
      starboard_fwd: 45, starboard_mid: 45, starboard_aft: 45,
      dorsal_fwd: 45, dorsal_mid: 45, dorsal_aft: 45,
      ventral_fwd: 45, ventral_mid: 45, ventral_aft: 45,
    },
    initialArmorPanels: {
      port_fwd: 45, port_mid: 45, port_aft: 45,
      starboard_fwd: 45, starboard_mid: 45, starboard_aft: 45,
      dorsal_fwd: 45, dorsal_mid: 45, dorsal_aft: 45,
      ventral_fwd: 45, ventral_mid: 45, ventral_aft: 45,
    },
    modules: {
      'Bridge Armored Bulkhead Port': { status: 'destroyed', health: 0 },
      'Command Bridge': { status: 'damaged', health: 55 },
    },
  };
  const marks = [
    { t: 12, penetrated: true, hitSpec: { pos: [1, 0, 0.15], dir: [-1, 0, 0], through: true } },
    { t: 15, penetrated: false, hitSpec: { pos: [0, 1, -0.2], dir: [0, -1, 0], through: false } },
  ];

  for (const mode of CUTAWAY_MODES) {
    drawCalls = 0;
    view.setMode(mode);
    view.update('alpha_1', 'cruiser', dmg, marks, 20);
    assert.ok(drawCalls > 20, `mode ${mode} should draw hull & internals (${drawCalls})`);
  }
});

test('the cutaway projects escaping air outward and removes the strokes after sealing', () => {
  const view = Object.assign(Object.create(ShipCutaway3D.prototype), { mode: 'armor', yaw: 0, pitch: 0 });
  const geom = resolveImpactGeometry({ kind: 'slug', penetrated: true, hitPos: [0, 0, 1] });
  const imp = { ...geom, ventDir: [0, 0, 1], age: 0.3, air: 0.62 };
  const open = view._projectImpactShower(imp, 330, 210);
  assert.ok(open.airStreaks.length > 0);
  assert.ok(open.airStreaks.every(s => s.head.sx > s.tail.sx));
  const project = (age, air) => view._projectImpactShower({ ...imp, age, air }, 330, 210).airStreaks;
  assert.deepEqual(project(0, 1), [], 'no pre-existing spray at the instant of impact');
  const dim = project(imp.age, imp.air / 4);
  for (const [k, stroke] of open.airStreaks.entries()) {
    assert.deepEqual(dim[k].head, stroke.head);
    assert.deepEqual(dim[k].tail, stroke.tail);
    assert.equal(dim[k].alpha, stroke.alpha / 4);
  }
  const first = project(0.04, 1), next = project(0.06, 1);
  assert.equal(first.length, 1);
  assert.equal(next.length, 1);
  assert.ok(next[0].head.sx > first[0].head.sx && next[0].alpha < first[0].alpha);
  assert.deepEqual(view._projectImpactShower({ ...imp, air: 0 }, 330, 210).airStreaks, []);
  assert.deepEqual(view._projectImpactShower(imp, 330, 210).airStreaks, open.airStreaks);
});

test('resolveImpactGeometry handles DamageTimeline physHit, legacy aim fallback, and skips scorch/pop', () => {
  // Real DamageTimeline mark shape (physHit + hitPos/hitDir)
  const physMark = {
    t: 42.5,
    kind: 'slug',
    penetrated: true,
    energy: 4.5,
    seed: 123456,
    physHit: { pos: [1.0, 0.0, 0.05], dir: [-1.0, 0.0, 0.0], through: true, flank: 'port' },
    throughPenetration: true,
  };
  const g1 = resolveImpactGeometry(physMark);
  assert.ok(g1, 'physHit mark should resolve');
  assert.equal(g1.penetrated, true);
  assert.equal(g1.through, true);
  // Port (+1 in hit_local_pos) maps to -Y in cutaway coords, dir into hull goes +Y (starboard)
  assert.ok(g1.entry[1] < -0.4, `port entry should have negative Y (${g1.entry[1]})`);
  assert.ok(g1.dir[1] > 0.8, `port-to-starboard ray should have +Y dir (${g1.dir[1]})`);

  // Legacy recording mark (aim + approach only, no physHit)
  const legacyMark = {
    t: 55.0,
    kind: 'torpedo',
    penetrated: true,
    energy: 14.0,
    section: 'lateral',
    aim: { end: 0, azimuth: 0, radial: 1, axial: 0.1 },
    approach: [1, 0, 0],
  };
  const g2 = resolveImpactGeometry(legacyMark);
  assert.ok(g2, 'legacy aim mark should resolve');
  assert.equal(g2.isTorpedo, true);
  assert.ok(g2.coneRad > 0.8, 'torpedo cone should be wider (~52 deg)');

  // Ambient scorch/pop marks should be skipped
  assert.equal(resolveImpactGeometry({ t: 10, kind: 'scorch', aim: { end: 0, azimuth: 0, axial: 0 } }), null);
  assert.equal(resolveImpactGeometry({ t: 10, kind: 'pop', aim: { end: 0, azimuth: 0, axial: 0 } }), null);
});

test('computeModuleHitFlash illuminates struck compartments in 3D cone and decays over time', () => {
  const spec = getModules3DForShipType('cruiser');
  const bridge = spec.modules.find((m) => m.type === 'bridge');
  const reactor = spec.modules.find((m) => m.type === 'reactor' && m.name.includes('Main'));
  assert.ok(bridge && reactor);

  // Port broadside penetrating right through the midship bridge
  const imp = resolveImpactGeometry({
    t: 10.0,
    kind: 'slug',
    penetrated: true,
    energy: 4.5,
    physHit: { pos: [1.0, 0.0, bridge.x], dir: [-1.0, 0.0, 0.0], through: false, flank: 'port' },
  });

  const flashBridgeFresh = computeModuleHitFlash(bridge, [{ ...imp, age: 0.25 }]);
  const flashReactorFresh = computeModuleHitFlash(reactor, [{ ...imp, age: 0.25 }]);
  const flashBridgeOld = computeModuleHitFlash(bridge, [{ ...imp, age: 3.0 }]);

  assert.ok(flashBridgeFresh > 0.4, `struck bridge should flash brightly (${flashBridgeFresh})`);
  assert.equal(flashReactorFresh, 0, `distant aft reactor should not flash (${flashReactorFresh})`);
  assert.equal(flashBridgeOld, 0, 'flash should decay to 0 after 2.4s');
});

test('ShipCutaway3D renders active 3D spall shower streaks on fresh penetrating hits', () => {
  let strokeCalls = 0;
  const fakeCtx = {
    save() {},
    restore() {},
    setTransform() {},
    clearRect() {},
    createRadialGradient() { return { addColorStop() {} }; },
    fillRect() {},
    strokeRect() {},
    beginPath() {},
    moveTo() {},
    lineTo() {},
    closePath() {},
    arc() {},
    fill() {},
    stroke() { strokeCalls++; },
    setLineDash() {},
    fillText() {},
  };
  const fakeCanvas = {
    width: 248,
    height: 172,
    classList: { add() {}, remove() {} },
    getContext() { return fakeCtx; },
    getBoundingClientRect() { return { left: 0, top: 0, width: 248, height: 172 }; },
    addEventListener() {},
  };
  globalThis.window = { devicePixelRatio: 1 };

  const view = new ShipCutaway3D(fakeCanvas, {});
  view.autoRotate = false;
  view.setMode('xray');
  strokeCalls = 0;
  view.update('alpha_1', 'battleship', null, [], 50.0);
  const baseStrokes = strokeCalls;

  strokeCalls = 0;
  const freshHit = [
    {
      t: 49.65,
      kind: 'slug',
      penetrated: true,
      energy: 4.5,
      seed: 9991,
      physHit: { pos: [1.0, 0.0, 0.05], dir: [-1.0, 0.0, 0.0], through: true, flank: 'port' },
    },
  ];
  view.update('alpha_1', 'battleship', null, freshHit, 50.0);
  const hitStrokes = strokeCalls;

  assert.ok(
    hitStrokes - baseStrokes >= 18,
    `fresh penetrating hit should draw cone + spall shower streaks (+${hitStrokes - baseStrokes} strokes)`
  );
});

test('reactor heat widens in place and the white flash starts at the same point in the cutaway', () => {
  const view = Object.assign(Object.create(ShipCutaway3D.prototype), { yaw: 0.41, pitch: 0.12 });
  const gradients = [];
  const ctx = new Proxy({
    createRadialGradient(x, y, inner, cx, cy, r) {
      const stops = [];
      gradients.push({ x, y, r, stops });
      return { addColorStop: (t, color) => stops.push(color) };
    }
  }, { get: (obj, key) => obj[key] ?? (() => {}) });
  const pos = [-1.12, 0, 0];
  view._drawReactorMeltdown(ctx, pos, 0.35, 0.01, 248, 172);
  view._drawReactorMeltdown(ctx, pos, 0.99, 0.99, 248, 172);
  const [early, late] = gradients;
  assert.ok(late.r > early.r);
  const center = g => [g.x, g.y];
  assert.deepEqual(center(early), center(late));
  const flash = age => {
    gradients.length = 0;
    view._drawReactorBlast(ctx, pos, age, 248, 172);
    return gradients.find(g => g.stops.includes('rgba(255,255,255,1)'));
  };
  assert.deepEqual(center(flash(0.04)), center(late));
  assert.equal(flash(0.6), undefined);
  assert.deepEqual(center(flash(0)), center(late));
});

test('reactor detonation blast sweeps outward from reactor, turns all modules red/destroyed, and draws blast rays', () => {
  assert.equal(reactorBlastRadius(-1), -1);
  assert.equal(reactorBlastRadius(0), 0);
  const rMid = reactorBlastRadius(0.25);
  const rFull = reactorBlastRadius(1.2);
  assert.ok(rMid > 1.5 && rMid < 3.2, `mid-blast radius should sweep across midship (${rMid})`);
  assert.ok(rFull > 3.8, `full blast radius should engulf entire hull (${rFull})`);

  let strokeCalls = 0;
  let gradCalls = 0;
  const fakeCtx = {
    save() {},
    restore() {},
    setTransform() {},
    clearRect() {},
    createRadialGradient() { gradCalls++; return { addColorStop() {} }; },
    fillRect() {},
    strokeRect() {},
    beginPath() {},
    moveTo() {},
    lineTo() {},
    closePath() {},
    arc() {},
    fill() {},
    stroke() { strokeCalls++; },
    setLineDash() {},
    fillText() {},
  };
  const fakeCanvas = {
    width: 248,
    height: 172,
    classList: { add() {}, remove() {} },
    getContext() { return fakeCtx; },
    getBoundingClientRect() { return { left: 0, top: 0, width: 248, height: 172 }; },
    addEventListener() {},
  };
  const fakeTooltip = { textContent: '', className: '' };
  globalThis.window = { devicePixelRatio: 1 };

  const view = new ShipCutaway3D(fakeCanvas, { tooltipEl: fakeTooltip });
  view.autoRotate = false;
  view.setMode('xray');

  // Baseline intact ship
  strokeCalls = 0;
  gradCalls = 0;
  view.update('beta_2', 'battleship', null, [], 100.0, null);
  const baseStrokes = strokeCalls;

  // Mid-blast (0.35s after detonation): fireball + shockwave rings + 32 3D blast rays
  strokeCalls = 0;
  gradCalls = 0;
  view.update('beta_2', 'battleship', null, [], 108.35, {
    dying: false,
    destroyed: true,
    detTime: 108.0,
    blastAge: 0.35,
    ttd: null,
  });
  assert.ok(strokeCalls - baseStrokes >= 24, `reactor blast should add 3D blast rays & shockwave rings (+${strokeCalls - baseStrokes})`);
  assert.ok(gradCalls >= 2, `reactor blast should render fireball gradient (${gradCalls})`);
  assert.match(fakeTooltip.textContent, /REACTOR DETONATED/);

  // After full wavefront sweep (1.5s): every single module in _hitMods must be destroyed
  view.update('beta_2', 'battleship', null, [], 109.5, {
    dying: false,
    destroyed: true,
    detTime: 108.0,
    blastAge: 1.5,
    ttd: null,
  });
  assert.ok(view._hitMods.length > 15);
  for (const m of view._hitMods) {
    assert.equal(m.status, 'destroyed', `${m.name} should turn red/destroyed after reactor detonation`);
    assert.equal(m.hp, 0);
  }
});

test('named cutaway presets face the labeled side and keep the broadside in frame', () => {
  for (const [name, point] of [['port', [0, -1, 0]], ['stbd', [0, 1, 0]], ['bow', [1, 0, 0]], ['top', [0, 0, 1]]]) {
    const { yaw, pitch } = CUTAWAY_PRESETS[name];
    assert.ok(projectPoint3D(...point, yaw, pitch, 248, 172).depth > 0.95, name);
    for (const x of [-1.62, 1.62]) {
      const { sx } = projectPoint3D(x, 0, 0, yaw, pitch, 248, 172);
      assert.ok(sx > 0 && sx < 248);
    }
  }
});

test('broadside armor labels show each visible plate once and clear the axial hit path', () => {
  const width = 810, height = 368;
  for (const side of ['port', 'stbd']) {
    const view = CUTAWAY_PRESETS[side];
    const project = v => projectPoint3D(...v, view.yaw, view.pitch, width, height).depth;
    const items = buildArmorShellGeometry(['fwd', 'mid', 'aft']).map(panel => ({
      kind: 'panel', panel, facing: project(panel.normal), depth: project(panel.center),
      health: panelHealth(panel.id, { armor: { lateral: 41.3 } }),
    })).sort((a, b) => a.depth - b.depth);
    const labels = [];
    const ctx = {
      save() {}, restore() {},
      fillRect(x, y, w, h) { assert.ok(y + h < height / 2 || y > height / 2); },
      fillText(text) { labels.push(text); },
    };
    ShipCutaway3D.prototype._drawPlateLabels.call(view, ctx, items, width, height);
    assert.deepEqual(labels.sort(), ['41.3 cm', '41.3 cm', '41.3 cm',
      ...['AFT', 'FWD', 'MID'].map(band => side.toUpperCase() + ' ' + band)]);
  }
});

test('recorded side entries near the bow retain their flank and direction', () => {
  const hit = resolveImpactGeometry({ kind: 'slug', physHit: {
    pos: [-1, 0, 0.95], dir: [0.2, 0, 0.98], flank: 'starboard',
  } }, getModules3DForShipType('destroyer'));
  assert.ok(hit.dir[0] > 0 && hit.dir[1] < 0);
  assert.equal(hit.outNormal[0], 0);
  assert.ok(hit.outNormal[1] > 0.99);
});

test('the hull ledger respects the playhead for frame and event damage, including reverse seeks', async () => {
  const { BattleLoader } = await import('../src/BattleLoader.js');
  const loader = new BattleLoader();
  const module_name = 'Command Bridge';
  const frame = (t, health) => ({ t, ships: { a: {
    armor: { nose: health }, armor_panels: { port_fwd: health }, modules: { [module_name]: { health } },
  } } });
  loader.parse({
    alpha_fleet: { ships: [{ ship_id: 'a', ship_type: 'destroyer' }] },
    beta_fleet: { ships: [] }, sim_trace: [frame(0, 100), frame(1, 0)],
    events: [
      { timestamp: 0.6, event_type: 'module_damaged', ship_id: 'a', data: { module_name, health_pct: 41 } },
      { timestamp: 0.7, event_type: 'armor_damage', ship_id: 'a', data: { armor_panel: 'port_fwd', remaining_cm: 8 } },
    ],
  });
  const at = t => loader.getShipDamageAt('a', t);
  assert.equal(at(1).modules[module_name].status, 'destroyed');
  assert.equal(at(0.8).modules[module_name].health, 41);
  assert.equal(at(0.8).armorPanels.port_fwd, 8);
  assert.equal(at(0.4).modules[module_name].health, 100);
  assert.equal(at(0.4).armorPanels.port_fwd, 100);
  assert.equal(at(0.4).armor.nose, 100);
});

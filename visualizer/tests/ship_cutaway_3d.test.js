import test from 'node:test';
import assert from 'node:assert/strict';
import { getModules3DForShipType } from '../src/shipModules.js';
import {
  CUTAWAY_MODES,
  CUTAWAY_PRESETS,
  ShipCutaway3D,
  buildArmorShellGeometry,
  panelHealth,
  projectPoint3D,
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

import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { SceneManager } from '../src/SceneManager.js';
import { impactReadout } from '../src/HullInspector.js';
import { FleetHulls, fleetGeometry } from '../src/render/FleetHull.js';
import { HULL_CLASSES, hullSize, assembleHull, HullKit, shadeHull } from '../src/render/Hulls.js';
import { GraphicsSettings, isMobileDevice, MOBILE_PRESETS, resolveQuality, supportsHDR } from '../src/render/Quality.js';
import { projectFormation } from '../src/DraftSplash.js';
import { approachProjection, groupCaption } from '../src/ApproachPlot.js';
import { layoutTactical, waveLabel } from '../src/TacticalLayout.js';
import { shotPose } from '../src/DirectorCamera.js';

test('phones and tablets start light, with bounded presets even on a manual upgrade', () => {
  const touch = { navigator: { maxTouchPoints: 5 }, screen: { width: 1366, height: 1024 } };
  assert.ok(isMobileDevice(touch));
  assert.ok(isMobileDevice({ matchMedia: () => ({ matches: true }) }));
  assert.ok(isMobileDevice({ navigator: { userAgentData: { mobile: true } } }));
  assert.equal(isMobileDevice({ navigator: { maxTouchPoints: 0 }, screen: touch.screen }), false);
  assert.equal(resolveQuality({ rendererName: 'PowerVR', mobile: true }), 'low');
  assert.equal(resolveQuality({ mobile: true, stored: 'high' }), 'high');
  assert.equal(resolveQuality({ mobile: true, stored: 'high', param: 'low' }), 'low');
  assert.equal(resolveQuality({ mobile: true, param: 'high' }), 'high');
  for (const preset of Object.values(MOBILE_PRESETS)) {
    assert.equal(preset.msaa, 0);
    assert.ok(preset.fxaa);
    // where a phone starts; the governor goes past it only at a steady 60 fps
    assert.ok(preset.pixelRatioCap <= 1.25 && preset.pixelRatioMax <= 2);
    assert.ok(preset.compactHdr);
  }
  // no shadow map where a phone starts; 1K drew combs of false shadow on a hull close up
  assert.equal(MOBILE_PRESETS.low.shadows, false);
  assert.ok(MOBILE_PRESETS.medium.shadowMapSize <= 1536 && MOBILE_PRESETS.high.shadowMapSize <= 2048);
});

test('half float needs color-buffer support, not just texture sampling', () => {
  const support = (...names) => supportsHDR({ extensions: { has: name => names.includes(name) } });
  assert.equal(supportsHDR({}), false);
  assert.equal(support('OES_texture_half_float'), false);
  assert.equal(support('EXT_color_buffer_float'), true);
  assert.equal(support('EXT_color_buffer_half_float'), true);
});

test('high quality on WebGL 1 only enables effects with supported framebuffer attachments', () => {
  const extensions = new Set(['EXT_color_buffer_half_float', 'OES_texture_half_float']);
  const renderer = { capabilities: { isWebGL2: false }, extensions, getPixelRatio: () => 1 };
  const limited = new GraphicsSettings(renderer);
  limited.set('high', { persist: false });
  assert.equal(limited.hdr, false);
  assert.equal(limited.preset.ao, false);
  assert.equal(limited.preset.godRays, false);
  assert.equal(limited.preset.shadows, true);
  extensions.add('OES_texture_half_float_linear');
  extensions.add('WEBGL_depth_texture');
  const capable = new GraphicsSettings(renderer);
  capable.set('high', { persist: false });
  assert.equal(capable.hdr, true);
  assert.equal(capable.preset.ao, true);
  assert.equal(capable.preset.godRays, true);
});

test('every fleet model keeps the kit silhouette with a fraction of its geometry', () => {
  for (const type of HULL_CLASSES) {
    const size = hullSize(type);
    const kit = assembleHull(type, size, SceneManager.prototype.getEngineConfig(type, size), 555);
    const g = fleetGeometry(kit.parts, size, 'alpha');
    g.computeBoundingBox();
    const span = g.boundingBox.getSize(new THREE.Vector3());
    assert.ok(span.z >= size.length * 0.9 && span.x >= size.width * 0.8, type);
    const vertices = kit.parts.reduce((n, p) => n + p.geom.attributes.position.count, 0);
    assert.ok(g.attributes.position.count < vertices * 0.4, type);
    assert.equal(g.attributes.normal.count, g.attributes.position.count, type);
    assert.equal(g.attributes.color.count, g.attributes.position.count, type);
    assert.ok(g.attributes.position.array.every(Number.isFinite), type);
    // the bow gun stays a round tube, not a square beam
    if (kit.spinalMuzzle) {
      const p = g.attributes.position, around = new Set();
      for (let i = 0; i < p.count; i++) if (p.getZ(i) > kit.spinalMuzzle.z - 0.01 * size.length && Math.hypot(p.getX(i), p.getY(i)) > 1e-6) around.add(Math.round(Math.atan2(p.getY(i), p.getX(i)) * 8 / Math.PI) & 15);
      assert.equal(around.size, 8, `${type}: ${around.size} corners`);
    }
  }
});

test('the fleet draw shares like hulls and restores the original ships, including hidden ones', () => {
  const scene = new THREE.Scene(), fleet = new FleetHulls(scene);
  const camera = new THREE.PerspectiveCamera(55, 1, 0.001, 2000);
  const make = z => {
    const ship = new THREE.Group();
    ship.position.z = z;
    const size = { length: 1, width: 0.25 };
    Object.assign(ship.userData, {
      size, drawn: size, shipType: 'frigate', faction: 'alpha', hullFraction: 1,
      driveRadius: 0.1, plumeLength: 3, plumeThrottle: 1, torches: [{ group: { visible: true } }],
      parts: [{ geom: new THREE.BoxGeometry(0.25, 0.25, 1).toNonIndexed(), mat: 'paint' }]
    });
    return ship;
  };
  const a = make(-100), b = make(-90), near = make(-1), lost = make(-20);
  lost.visible = false;
  b.userData.plumeThrottle = 0;
  const ships = [a, b, near, lost];
  fleet.begin(ships, camera, 800, 64);
  assert.deepEqual(ships.map(s => s.visible), [false, false, true, false]);
  assert.equal(a.userData.fleetHull.geometry, b.userData.fleetHull.geometry);
  assert.ok(a.userData.fleetHull.children[0].visible);
  assert.ok(!b.userData.fleetHull.children[0].visible);
  assert.equal(near.userData.fleetHull, undefined);
  assert.equal(lost.userData.fleetHull, undefined);
  fleet.end();
  assert.deepEqual(ships.map(s => s.visible), [true, true, true, false]);
  a.position.z = -1;
  fleet.begin(ships, camera, 800, 64);
  assert.ok(a.visible && !a.userData.fleetHull.visible);
  fleet.end();
});

test('retained plate coordinates share the batch, while detached debris can move independently', () => {
  const kit = new HullKit(hullSize('frigate'), 314);
  kit.box('hull', 1, 1, 2, 0, 0, 0);
  kit.box('hull', 1, 1, 3, 0, 0, 3);
  const group = new THREE.Group();
  const snapshots = kit.parts.map(p => p.geom.attributes.position.array.slice());
  kit._mergeInto(group, { hull: new THREE.MeshStandardMaterial() }, true);
  const mesh = group.children[0];
  assert.ok(mesh.userData.kitSurface);
  for (const [i, p] of kit.parts.entries()) {
    const positions = p.geom.attributes.position.array;
    assert.equal(positions.buffer, mesh.geometry.attributes.position.array.buffer);
    p.geom.clone().translate(42, 42, 42);
    assert.deepEqual(positions, snapshots[i]);
  }
});

test('the plated finish only reads PBR inputs on standard hulls', () => {
  const shade = key => {
    const source = { fragmentShader: THREE.ShaderLib[key].fragmentShader };
    shadeHull(source);
    return source.fragmentShader;
  };
  assert.doesNotMatch(shade('lambert'), /roughnessFactor|plateORM/);
  assert.match(shade('standard'), /float metalnessFactor = metalness \* plateORM\.b/);
});

test('draft formation shows vertical separation, symmetry and extreme offsets without clipping', () => {
  const roster = [[0, 0, -20], [0, 0, 20], [200, 80, 2], [-200, 0, -150]].map(offset_km => ({ offset_km }));
  const a = projectFormation(roster, 'alpha'), b = projectFormation(roster, 'beta');
  assert.ok(a[0].y > a[1].y);
  assert.equal(a[0].base, a[1].base);
  for (const [i, p] of a.entries()) {
    assert.equal(p.x, -b[i].x);
    assert.ok(Math.abs(p.x) <= 68 && Math.max(Math.abs(p.y), Math.abs(p.base)) <= 41.0001);
  }
  assert.deepEqual(projectFormation([], 'alpha'), []);
});

test('the approach plot preserves kilometre scale and separates four labels at intercept', () => {
  for (const [width, height] of [[320, 212], [390, 344], [530, 192], [1024, 600]]) {
    const v = approachProjection({ minX: -3425, maxX: 3425, minY: -350, maxY: 350 }, width, height);
    assert.ok(Math.abs(v.x(100) - v.x(0) - (v.y(0) - v.y(100))) < 1e-8);
    assert.ok(v.x(-3425) > 0 && v.x(3425) < width);
    const boxes = [];
    for (const alpha of [true, false]) for (const above of [true, false]) {
      const b = groupCaption(v, { alpha, above, x: v.x(0), y: v.y(0) }, 104, boxes);
      assert.ok(b && b.y > v.header && b.y + b.h < height - v.footer);
      assert.ok(!boxes.some(o => overlap(o, b)));
      boxes.push(b);
    }
  }
});

const overlap = (a, b) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;

test('portrait contacts and waves leave the flight corridor clear and show immediate arrivals', () => {
  const view = { width: 320, height: 500 };
  const ships = ['alpha', 'beta'].map((id, i) => ({ id, faction: id, name: id, x: 32 + 256 * i, y: 250, r: 12 }));
  const text = waveLabel({ count: 4, later: 8, eta: 16 }, 'Colossus-2', true);
  assert.equal(text, '4 TORP › Colossus-2 · 16s');
  const waves = [90, 160, 230].map(x => ({ x, y: 250, tx: 32, text, key: String(x) }));
  const result = layoutTactical({ view, ships, waves });
  const boxes = [{ x: 32, y: 226, w: 256, h: 48 }];
  for (const { box } of [...result.ships.values(), ...result.waves]) {
    assert.ok(box && box.x >= 0 && box.x + box.w <= view.width);
    assert.ok(!boxes.some(b => overlap(b, box)));
    boxes.push(box);
  }
});

test('narrow inspector shows the impact time and keeps small angular changes legible', () => {
  assert.deepEqual(impactReadout(null).effects, []);
  const hit = { t: 148, energy: 23.8, penetrated: true, physHit: { panel: 'nose', dv: 1.0826, spin: 0.0008 } };
  assert.deepEqual(impactReadout(hit), {
    title: 'T+148s · NOSE · Breach', effects: ['23.8 GJ', 'Δv 1.08 m/s', 'Δω 0.0008°/s']
  });
  assert.equal(impactReadout({ t: 0.125 }, 2).title, 'T+0.13s · 2 hits · HULL · Stopped');
});

test('the portrait director keeps the subject on screen through flybys and shots down the firing line', () => {
  const world = {
    ids: ['s', 't'], pos: id => new THREE.Vector3(id === 's' ? 0 : 20, 0, 0),
    fwd: () => new THREE.Vector3(1, 0, 0), length: () => 1, thrust: () => 0, deathTime: () => Infinity,
    faction: id => id === 's' ? 'alpha' : 'beta', fov: 55, aspect: 0.45, widthShare: 0.88
  };
  const camera = new THREE.PerspectiveCamera(world.fov, world.aspect, 0.001, 500);
  for (const type of ['flyby', 'shoulder', 'orbit', 'chase', 'runin']) {
    for (const t of [0, 3, 6]) {
      const p = shotPose({ type, t: 4, t0: 0, t1: 6, subject: 's', target: 't', attacker: 't' }, t, world);
      camera.position.copy(p.position);
      camera.lookAt(p.target);
      camera.updateMatrixWorld();
      for (const x of [-0.5, 0, 0.5]) {
        const end = new THREE.Vector3(x, 0, 0).project(camera);
        assert.ok(Math.abs(end.x) < 1 && Math.abs(end.y) < 1 && Math.abs(end.z) < 1, type + ' @ ' + t);
      }
    }
  }
});

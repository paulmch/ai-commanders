import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { CameraController, shipViewDistance } from '../src/CameraController.js';
import { SceneManager } from '../src/SceneManager.js';
import { pickShip } from '../src/ContactOverlay.js';
import { avoidBlockers, OffscreenIndicators } from '../src/OffscreenIndicators.js';
import { shipStatus } from '../src/MobileReplay.js';
import { lastHitAt, lastImpactAt } from '../src/DamageTimeline.js';

function trackingRig() {
  const ship = new THREE.Group();
  ship.userData.drawn = { length: 1, width: 0.24 };
  ship.rotation.y = Math.PI / 2;
  const camera = new THREE.PerspectiveCamera(55, 390 / 586, 0.001, 800000);
  const controls = { target: new THREE.Vector3(), update() { camera.lookAt(this.target); } };
  const scene = Object.assign(Object.create(SceneManager.prototype), {
    ships: new Map([['s', ship]]), camera, controls,
    destroyedShips: new Set(), destructionEffects: [], currentTime: 0,
    viewport: { left: 3, top: 60, width: 390, height: 586 },
    framingLength: () => ship.userData.drawn.length,
    deathBlastExtent: () => 6
  });
  const cam = new CameraController(camera, controls, scene);
  const states = { s: { forward: [1, 0, 0] } };
  cam.setDirector(true);
  cam.focusOnShip('s', states);
  cam.setMode('orbit', 's');
  const distance = () => camera.position.distanceTo(controls.target);
  const resize = (width, height) => {
    const prev = camera.aspect;
    Object.assign(scene.viewport, { width, height });
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    cam.resizeView(prev, { orbitWidth: 1 });
  };
  return { ship, scene, states, cam, camera, controls, resize, distance };
}

function near(a, b) { assert.ok(Math.abs(a - b) < 1e-8, a + ' vs ' + b); }

test('a tapped ship stays centered through fast motion and arbitrary forward/backward seeks', () => {
  const { cam, camera, scene, ship, states, controls, distance } = trackingRig();
  assert.equal(controls.enablePan, false);
  assert.equal(cam.directorState().hold, 'ship');
  const start = distance();
  for (const t of [0, 0.1, 765, 712, 9.5]) {
    scene.currentTime = t;
    ship.position.set(t * 3.5, 65 * Math.cos(t), -123);
    cam.update(states, { time: t, orbitWidth: 1 });
    controls.update();
    camera.updateMatrixWorld();
    near(distance(), start);
    const center = ship.position.clone().project(camera);
    near(center.x, 0);
    near(center.y, 0);
    for (const z of [-0.55, 0.55]) {
      const end = ship.localToWorld(new THREE.Vector3(0, 0, z)).project(camera);
      assert.ok(Math.abs(end.x) < 0.95 && Math.abs(end.y) < 0.95);
    }
  }
  cam.setMode('free');
  assert.equal(controls.enablePan, true);
  assert.equal(cam.directorState().hold, null);
});

test('portrait tracking makes room for the first rush of air and restores pinch on rewind', () => {
  const { cam, camera, scene, states, controls, distance } = trackingRig();
  const air = { t: 10, vent: 'atmo', ventSize: 0.75 };
  const marks = [air, { ...air, t: 20, ventPressure: 0.08 }];
  scene.damageFX = { timeline: { ships: new Map([['s', { marks }]]) } };
  const seek = t => {
    scene.currentTime = t;
    cam.update(states, { time: t, orbitWidth: 1 });
    controls.update();
    return distance();
  };
  const start = seek(9);
  const peak = seek(10.5);
  assert.ok(peak > start * 1.2 && peak < start * 1.31);
  near(seek(13), start);
  near(seek(20.5), start);
  near(seek(10.5), peak);
  camera.position.lerp(controls.target, 0.25);
  near(seek(9), start * 0.75);
});

test('drawers and rotation preserve pinch zoom, including after a scale switch', () => {
  const { resize, camera, distance, cam, states, ship } = trackingRig();
  camera.position.multiplyScalar(1.3);
  const pinched = distance();
  for (const [w, h] of [[390, 236], [844, 218], [454, 266], [320, 310], [390, 586]]) {
    resize(w, h);
    cam.update(states);
    const expected = shipViewDistance(1, 55, w / h);
    if (w <= h) near(distance(), expected * 1.3);
    assert.ok(distance() >= expected * 0.56);
  }
  near(distance(), pinched);
  // A true -> cinematic switch has already adjusted the orbit in scene km.
  camera.position.multiplyScalar(60);
  ship.userData.drawn.length *= 60;
  cam.update(states);
  near(distance(), pinched * 60);
  ship.userData.drawn.length /= 60;
  camera.position.multiplyScalar(1 / 60);
  cam.update(states);
  near(distance(), pinched);
});

test('wreck drift and blast framing are sampled at the playhead and reverse on rewind', () => {
  const { cam, scene, states, ship, controls, distance } = trackingRig();
  const start = distance();
  scene.destructionEffects.push({ shipId: 's', basePos: new THREE.Vector3(10, 0, 0),
    driftVel: new THREE.Vector3(2, 1, 0), spawnTime: 10, driftDuration: 2 });
  scene.destroyedShips.add('s');
  states.s.destroyed = true;
  scene.currentTime = 11;
  cam.update(states);
  assert.deepEqual(controls.target.toArray(), [12, 1, 0]);
  near(distance(), start);
  scene.currentTime = 14;
  cam.update(states);
  assert.deepEqual(controls.target.toArray(), [18, 4, 0]);
  assert.ok(distance() > start * 5);
  const widest = distance();
  scene.currentTime = 21.5;
  cam.update(states);
  assert.ok(distance() < widest && distance() > start);
  scene.currentTime = 14;
  cam.update(states);
  near(distance(), widest);
  states.s.destroyed = false;
  scene.destroyedShips.clear();
  scene.destructionEffects.length = 0;
  scene.currentTime = 9;
  ship.position.set(-11, 0, 0);
  cam.update(states);
  near(distance(), start);
  assert.ok(controls.target.equals(ship.position));
});

test('phone indicators slide clear of a close bow and stern without changing bearing', () => {
  const { scene, camera, ship, states } = trackingRig();
  camera.position.set(0, 0, 2);
  camera.lookAt(0, 0, 0);
  const overlay = Object.assign(Object.create(OffscreenIndicators.prototype), {
    root: {}, enabled: true, scratch: new THREE.Vector3(), chevrons: new Map(), blockers: () => []
  });
  const move = (edge) => {
    overlay.update(scene, states, {}, 's');
    return avoidBlockers(edge, overlay._blockers, 22, 24, overlay._touchBounds);
  };
  const left = { x: 22, y: 293, angle: Math.PI };
  const right = { x: 368, y: 293, angle: 0 };
  for (const edge of [left, right]) {
    const shifted = move(edge);
    assert.equal(shifted.x, edge.x);
    assert.equal(shifted.angle, edge.angle);
    assert.ok(Math.abs(shifted.y - edge.y) > 40);
  }
  ship.rotation.y = 0;
  assert.equal(move(left), left, 'looking down the hull leaves the edges free');
  ship.rotation.y = Math.PI / 2;
  camera.position.z = 100;
  assert.equal(move(right), right, 'fleet range leaves the edges free');
});

test('a full-width alert row sends the arrow around the nearest free corner', () => {
  const bounds = { left: 22, top: 22, right: 546, bottom: 126 };
  const row = { left: 2, top: -8, right: 566, bottom: 50 };
  const first = { left: 0, top: 56, right: 63, bottom: 101 };
  const arrow = avoidBlockers({ x: 155, y: 22, angle: -2.7 }, [row, first], 22, 24, bounds);
  assert.equal(arrow.x, bounds.left);
  assert.equal(arrow.angle, -2.7);
  assert.ok(arrow.y > first.bottom && arrow.y <= bounds.bottom);
  const second = { left: 0, top: 76, right: 63, bottom: 160 };
  const crowded = avoidBlockers({ x: 155, y: 22, angle: -2.7 }, [row, first, second], 22, 24, bounds);
  assert.ok(crowded.x > first.right && crowded.y > row.bottom);
});

test('direct tap uses the projected hull segment, canvas offset and touch allowance', () => {
  const { scene, camera, ship } = trackingRig();
  camera.position.set(0, 0, 2);
  camera.lookAt(0, 0, 0);
  const x = 198, y = 353;
  assert.equal(pickShip(scene, x + 120, y, 22), 's');
  assert.equal(pickShip(scene, x, y - 60, 22), null);
  ship.rotation.y = 0; // degenerate segment seen head on
  camera.position.z = 100;
  assert.equal(pickShip(scene, x + 20, y, 22), 's');
  assert.equal(pickShip(scene, x + 20, y, 8), null);
  ship.visible = false;
  assert.equal(pickShip(scene, x, y, 22), null);
  ship.visible = true;
  scene.destroyedShips.add('s');
  assert.equal(pickShip(scene, x, y, 22), null);
  scene.destroyedShips.clear();
  ship.position.z = 200;
  assert.equal(pickShip(scene, x, y, 22), null);
});

test('the mobile status reports the most urgent recorded event, including rewinds', () => {
  const moving = { velocity: [3000, 4000, 0], thrust: 0.75 };
  const threat = { count: 4, eta: 7.5 };
  const slug = { t: 4, kind: 'slug', penetrated: true, physHit: { panel: 'port_aft' } };
  const round = { t: 12, kind: 'torpedo', section: 'tail' };
  const sd = { marks: [slug, { kind: 'heat', t: 6 }, round] };
  assert.equal(lastImpactAt(sd, 12), round);
  assert.equal(lastHitAt(sd, 7), 4);
  assert.equal(lastImpactAt(sd, 3.9), null);
  assert.equal(lastHitAt(null, 4), -Infinity);
  assert.equal(shipStatus(moving, {}, null, null, 2).text, '75% thrust · 5.0 km/s');
  assert.equal(shipStatus(moving, {}, slug, threat, 3).text, '4 inbound · 8s');
  assert.equal(shipStatus(moving, {}, slug, threat, 6).text, 'Breach · port aft');
  assert.equal(shipStatus(moving, {}, slug, threat, 7).level, 'critical');
  assert.equal(shipStatus(moving, { dying: true, ttd: 4.1 }, slug, threat, 4).text, 'Reactor critical · 5s');
  assert.equal(shipStatus({ destroyed: true }, { dying: true }, slug, threat, 4).level, 'lost');
});

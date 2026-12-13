import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { ShipCutaway3D } from '../src/ShipCutaway3D.js';
import { ApproachView } from '../src/ApproachView.js';
import { frameMeter } from '../src/FrameMeter.js';
import { DebrisSet } from '../src/render/DamageFX.js';
import { uploadPrefix } from '../src/render/DynamicBuffer.js';
import { shadeHull } from '../src/render/Hulls.js';

test('phone meter counts frame intervals and drops time spent away from the replay', () => {
  const label = {};
  const meter = frameMeter(label);
  for (let t = 0; t <= 1600; t += 20) meter.frame(t);
  for (let t = 1650; t <= 2000; t += 50) meter.frame(t);
  assert.equal(label.textContent, '44.0 FPS · P95 50 ms');
  assert.equal(label.hidden, false);
  meter.frame(15000);
  assert.equal(label.hidden, true);
  for (let t = 16000; t <= 18000; t += 40) meter.frame(t);
  assert.equal(label.textContent, '25.0 FPS · P95 40 ms');
  meter.reset();
  assert.equal(label.hidden, true);
});

test('closing a drawer never resizes or paints a hidden high-DPI canvas', () => {
  const canvas = {
    width: 496, height: 344,
    getBoundingClientRect: () => ({ width: 0, height: 0 }),
    getContext: () => assert.fail('hidden approach drew')
  };
  const ctx = { save: () => assert.fail('hidden cutaway drew') };
  const prev = globalThis.window;
  globalThis.window = { devicePixelRatio: 2.75 };
  try {
    for (let i = 0; i < 6; i++) {
      ShipCutaway3D.prototype.render.call({ canvas, ctx });
      ApproachView.prototype.draw.call({ els: { canvas }, model: {} });
      assert.deepEqual([canvas.width, canvas.height], [496, 344]);
    }
  } finally {
    if (prev === undefined) delete globalThis.window;
    else globalThis.window = prev;
  }
});

test('sparse debris blocks survive expiry, rewind and reuse without drawing empty capacity', () => {
  const fx = { chunkGeom: new THREE.IcosahedronGeometry(), debrisMat: new THREE.MeshStandardMaterial() };
  const pool = new DebrisSet(fx, 4096);
  const p = new THREE.Vector3(1, 0, 0);
  const emit = i => pool.set(i, p, 0, p, 3, p, 1, 1, 1, 1, 1);
  assert.equal(pool.mesh.count, 0);
  emit(64); emit(2); pool.flush();
  assert.equal(pool.mesh.count, 65);
  pool.hide(2); pool.flush();
  assert.equal(pool.mesh.count, 65);
  emit(3); pool.hide(64); pool.flush();
  assert.equal(pool.mesh.count, 4);
  pool.hide(3); pool.flush();
  assert.equal(pool.mesh.count, 0);
  emit(4095); pool.flush();
  assert.equal(pool.mesh.count, 4096);
  pool.dispose();
});

test('a rebuilt batch queues just the current instances, in attribute components', () => {
  const attr = new THREE.InstancedBufferAttribute(new Float32Array(4096 * 4), 4);
  uploadPrefix(attr, 200);
  uploadPrefix(attr, 3);
  assert.deepEqual(attr.updateRanges, [{ start: 0, count: 12 }]);
  uploadPrefix(attr, 0);
  assert.deepEqual(attr.updateRanges, []);
  uploadPrefix(attr, 48);
  assert.deepEqual(attr.updateRanges, [{ start: 0, count: 192 }]);
});

test('only the hull point-light loop skips black and out-of-range lights', () => {
  const shader = { fragmentShader: THREE.ShaderLib.standard.fragmentShader };
  const original = THREE.ShaderChunk.lights_fragment_begin;
  shadeHull(shader);
  assert.match(shader.fragmentShader, /if \(pointLight.color != vec3\(0.0\)\) \{\s+getPointLightInfo/);
  assert.match(shader.fragmentShader, /if \(directLight.visible\) \{ RE_Direct/);
  assert.ok(shader.fragmentShader.includes(original.slice(original.indexOf('#if ( NUM_SPOT_LIGHTS'))));
  assert.equal(THREE.ShaderChunk.lights_fragment_begin, original);
});

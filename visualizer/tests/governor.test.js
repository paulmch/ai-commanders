import test from 'node:test';
import assert from 'node:assert/strict';
import { FrameGovernor, SCALE_STEPS } from '../src/render/FrameGovernor.js';
import { GraphicsSettings, QUALITY_PRESETS, MOBILE_PRESETS, leanPreset } from '../src/render/Quality.js';

const run = (g, ms, seconds, cpu = 3, limits = { min: 0.6, max: 1.6 }) => {
  const verdicts = [];
  for (let t = 0; t < seconds * 1000; t += ms) {
    const v = g.frame(ms, cpu, limits);
    if (v) verdicts.push(v);
  }
  return verdicts;
};

const LEAN = { min: 0.6, max: 1, lean: true };

test('a GPU-bound picture loses resolution step by step, then the extras, never the tier', () => {
  const g = new FrameGovernor();
  assert.deepEqual(run(g, 40, 120, 3, LEAN), ['scale', 'scale', 'scale', 'scale', 'lean']);
  assert.equal(g.scale, 0.6);
  assert.ok(g.lean);
  // and gets them back, the extras first, once the machine has time again
  assert.deepEqual(run(g, 16.7, 60, 3, LEAN), ['lean', 'scale', 'scale', 'scale', 'scale']);
  assert.ok(!g.lean && g.scale === 1);
  // a tier the viewer picked keeps its extras
  const picked = new FrameGovernor();
  assert.deepEqual(run(picked, 40, 120), ['scale', 'scale', 'scale', 'scale']);
});

test('only a picture that hardly moves is worth the pause another tier costs', () => {
  const g = new FrameGovernor(), v = run(g, 100, 40, 3, LEAN);
  assert.deepEqual(v.slice(0, 6), ['scale', 'scale', 'scale', 'scale', 'lean', 'tier']);
  // a short hiccup in between starts the count again
  const h = new FrameGovernor();
  run(h, 40, 30, 3, LEAN);
  for (let i = 0; i < 20; i++) assert.deepEqual([...run(h, 100, 9, 3, LEAN), ...run(h, 30, 1.5, 3, LEAN)], []);
});

test('a CPU-bound page keeps its resolution: fewer pixels would not help', () => {
  const g = new FrameGovernor();
  assert.deepEqual(run(g, 40, 20, 36), []);
  assert.equal(g.scale, 1);
});

test('a steady 60 fps sharpens up to the limit and stays there', () => {
  const g = new FrameGovernor();
  run(g, 16.7, 60, 3, { min: 0.6, max: 1.45 });
  assert.equal(g.scale, 1.45);
  assert.deepEqual(run(g, 16.7, 60, 3, { min: 0.6, max: 1.45 }), []);
});

test('single long frames and time spent in another tab never move the scale', () => {
  const g = new FrameGovernor();
  for (let i = 0; i < 400; i++) assert.equal(g.frame(i % 9 ? 18.5 : 90, 2), null);
  for (let i = 0; i < 100; i++) assert.equal(g.frame(5000, 2), null);
  assert.equal(g.scale, 1);
});

test('the scale settles instead of pumping between two steps', () => {
  // this device holds 60 fps up to scale 1 and drops to 40 fps above it
  const g = new FrameGovernor();
  let changes = 0;
  const every = [];
  for (let t = 0; t < 600000;) {
    const ms = g.scale > 1 ? 25 : 16.7;
    if (g.frame(ms, 3, { min: 0.6, max: 1.6 })) { changes++; every.push(t); }
    t += ms;
  }
  assert.ok(changes <= 18, `${changes} changes in ten minutes`);
  assert.ok(every.at(-1) - every.at(-3) > 60000, 'retries thin out');
});

test('settings apply the scale to the pixel ratio and only lower a detected tier', () => {
  const make = name => ({
    pr: 1, getContext: () => ({ getExtension: () => null, getParameter: () => name, RENDERER: 0x1F01 }),
    getPixelRatio() { return this.pr; }, setPixelRatio(v) { this.pr = v; }
  });
  const prev = globalThis.devicePixelRatio;
  globalThis.devicePixelRatio = 2;
  try {
    const r = make('NVIDIA GeForce'), g = new GraphicsSettings(r);
    assert.equal(g.level, 'high');
    let resized = 0;
    const told = [];
    g.onChange((level, preset) => told.push([level, preset]));
    for (let i = 0; i < 24 * 30; i++) if (g.measure(45, 4)) resized++;
    assert.equal(resized, 5);
    assert.equal(g.level, 'high', 'a slow battle is not stopped for other shaders');
    assert.deepEqual(told, [['high', leanPreset(QUALITY_PRESETS.high)]]);
    assert.equal(g.preset, g.preset, 'one object per tier');
    // the next battle opens lighter, and at full quality when this one recovers first
    g.dispose();
    assert.equal(new GraphicsSettings(make('NVIDIA GeForce')).level, 'medium');
    for (let i = 0; i < 24 * 60; i++) g.measure(16.7, 4);
    assert.equal(g.preset, QUALITY_PRESETS.high);
    g.dispose();
    assert.equal(new GraphicsSettings(make('NVIDIA GeForce')).level, 'high');
    for (let i = 0; i < 24 * 30; i++) g.measure(100, 4);
    assert.notEqual(g.level, 'high');
    assert.ok(r.pr <= QUALITY_PRESETS[g.level].pixelRatioCap);
    g.set('high', { persist: false });               // picked by the viewer
    assert.equal(r.pr, QUALITY_PRESETS.high.pixelRatioCap);
    for (let i = 0; i < 24 * 30; i++) g.measure(45, 4);
    assert.equal(g.level, 'high');
    assert.ok(Math.abs(r.pr - QUALITY_PRESETS.high.pixelRatioCap * SCALE_STEPS[0]) < 1e-9);
  } finally {
    globalThis.devicePixelRatio = prev;
  }
  for (const p of Object.values(MOBILE_PRESETS)) assert.ok(p.pixelRatioMax > p.pixelRatioCap);
  // the lean picture may not change what a ship or an effect compiles
  for (const p of [...Object.values(MOBILE_PRESETS), ...Object.values(QUALITY_PRESETS)]) {
    const lean = leanPreset(p);
    for (const k of ['shadows', 'hullDetail', 'plumeDetail', 'fireSteps', 'fxScale', 'compactHdr', 'skySize', 'starCount']) assert.equal(lean[k], p[k], k);
  }
});

// What a ship's own guns do to it: short puffs of the drive, and thrusters
// that answer the kick instead of joining it (src/render/GunKick.js).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { BattleLoader } from '../src/BattleLoader.js';
import { Interpolator } from '../src/Interpolator.js';
import { PUFF_THROTTLE, markShots, puffEnd } from '../src/render/GunKick.js';
import { plumeAfterglow } from '../src/render/Torch.js';
import { ATTITUDE, MODE_RCS, buildShipKinematics } from '../src/render/Rcs.js';

const near = (a, b, msg) => assert.ok(Math.abs(a - b) < 1e-9, `${msg ?? ''} ${a} != ${b}`);

/** One coasting ship per second: thrust and yaw rate (rad/s) of the tick that ends on each frame. */
function track(thrust, yaw = [], t0 = 100) {
  return thrust.map((th, i) => ({
    t: t0 + i,
    ships: { s: { pos: [0, 0, 0], vel: [0, 0, 0], fwd: [0, 0, 1], up: [0, 1, 0], thrust: th, hull: 100,
      omega: [0, yaw[i] ?? 0, 0], turn: th > 0 ? 'tv' : 'rcs' } }
  }));
}
const shot = t => ({ event_type: 'shot_fired', ship_id: 's', timestamp: t, data: { recoil: [0.1, 0.02, 0] } });
function drive(trace, t) {
  const i = Math.min(trace.length - 2, Math.floor(t - trace[0].t));
  return Interpolator.interpolateShips(trace[i], trace[i + 1], t - trace[i].t).s;
}

test('a puff against a kick burns at token throttle for its part of the tick', () => {
  const trace = track([0, 0, 0.01, 0, 0]), text = JSON.stringify(trace);
  markShots(trace, [shot(101)]);
  assert.equal(JSON.stringify(trace), text, 'the recording is not written to');
  near(puffEnd(trace[2].ships.s), 101.2);
  for (const t of [101.01, 101.1, 101.19]) assert.equal(drive(trace, t).throttle, PUFF_THROTTLE, `lit at ${t}`);
  for (const t of [100.5, 101, 101.21, 101.9, 102, 102.4, 103]) assert.equal(drive(trace, t).throttle, 0, `dark at ${t}`);
  // the bells cool from the moment it went out, straight through the next frame
  const glow = t => { const s = drive(trace, t); return plumeAfterglow(s.throttleFrom, s.throttle, s.throttleAge); };
  let last = glow(101.21);
  assert.ok(last > 0.1);
  for (let t = 101.25; t < 102.9; t += 0.05) {
    const now = glow(t);
    assert.ok(now <= last, `afterglow rises at ${t}`);
    last = now;
  }
});

test('other low throttles stay as recorded', () => {
  const held = track([0, 0, 0.03, 0.03, 0.03]);      // a burn held back by the interlock that starts at a shot
  markShots(held, [shot(101)]);
  assert.equal(drive(held, 101.9).throttle, 0.03);
  const quiet = track([0, 0, 0.01, 0, 0]);            // nobody fired
  markShots(quiet, []);
  assert.equal(drive(quiet, 101.1).throttle, 0.01);
  const burn = track([0.6, 0.6, 0.03, 0, 0]);         // a real burn running out
  markShots(burn, [shot(101)]);
  assert.equal(drive(burn, 101.9).throttle, 0.03);
  const token = track([0.05, 0.05, 0.05, 0, 0]);      // a whole tick at token throttle
  markShots(token, [shot(101)]);
  assert.equal(drive(token, 101.9).throttle, 0.05);
});

test('thrusters answer a kick, they never push along with it', () => {
  const rcs = ATTITUDE.battlecruiser.rcs * Math.PI / 180;
  const yaw = i => 3 * i + 1;
  const demand = (w, fired, thrust = w.map(() => 0)) => {
    const trace = track(thrust, w);
    markShots(trace, fired.map(shot));
    const k = buildShipKinematics(trace, 's', 'battlecruiser');
    return w.map((_, i) => k.dem[yaw(i)]);
  };
  // stopped by the drive within the tick
  const puff = demand([0, 0, 16 * rcs, 0, 0], [101], [0, 0, 0.02, 0, 0]);
  assert.equal(puff[1], 0);
  assert.ok(puff[2] < -0.5);
  // worked off by the RCS alone
  const slow = demand([0, 0, 3 * rcs, 2 * rcs, rcs, 0], [101]);
  assert.equal(slow[1], 0);
  for (const i of [2, 3, 4]) assert.ok(slow[i] < -0.9);
  // smaller than the RCS authority, gone in one tick
  const small = demand([0, 0, 0.8 * rcs, 0, 0], [101]);
  assert.equal(small[1], 0);
  assert.ok(small[2] < -0.5);
  // a shot on the very tick the answer flies
  const twice = demand([0, 0, 16 * rcs, 0, 0], [101, 102], [0, 0, 0.02, 0, 0]);
  assert.deepEqual(twice, puff);
  // the ship's own turn at a shot stays its own
  const turn = [0, 0, rcs, 2 * rcs, 3 * rcs, 3 * rcs];
  assert.deepEqual(demand(turn, [101, 102]), demand(turn, []));
  assert.ok(demand(turn, [101])[1] > 0.9);
});

test('a battle flown before guns had a kick is left alone', () => {
  const rec = read('opus_vs_neon_relay'), type = {};
  for (const f of [rec.alpha_fleet, rec.beta_fleet]) for (const s of f.ships) type[s.ship_id] = s.ship_type;
  const plan = () => Object.keys(type).map(id => buildShipKinematics(rec.sim_trace, id, type[id]));
  const before = plan();
  markShots(rec.sim_trace, rec.events);
  assert.deepEqual(plan(), before);
  assert.ok(rec.sim_trace.every(f => Object.values(f.ships).every(s => Number.isNaN(puffEnd(s)))));
});

const read = name => JSON.parse(gunzipSync(readFileSync(new URL(`../../data/recordings/${name}.json.gz`, import.meta.url))));

test('fleet demo: the bow gun of TIS Valiant, a flash of the drive, then the jets', () => {
  const l = new BattleLoader();
  l.parse(read('showcase_fleet_battle'));
  const at = t => Interpolator.getInterpolatedState(l.getFrameAt(t)).ships.alpha_2;
  assert.ok(l.events.some(e => e.event_type === 'shot_fired' && e.ship_id === 'alpha_2' && e.timestamp === 102));
  assert.equal(at(101.9).throttle, 0);
  assert.equal(at(102.2).throttle, PUFF_THROTTLE);
  assert.equal(at(102.5).throttle, 0);
  const k = buildShipKinematics(l.simTrace, 'alpha_2', 'battlecruiser');
  const i = l.simTrace.findIndex(f => f.t === 102), w = j => l.simTrace[j].ships.alpha_2.omega;
  const along = j => [0, 1, 2].reduce((s, c) => s + k.dem[3 * j + c] * (w(i + 1)[c] - w(i)[c]), 0);
  assert.equal(along(i), 0);
  assert.ok(k.mode[i + 1] === MODE_RCS && along(i + 1) < 0);
  const puffs = l.simTrace.reduce((n, f) => n + Object.values(f.ships).filter(s => puffEnd(s) >= 0).length, 0);
  assert.equal(puffs, 68);
});

test('live mode finds the same puffs as the finished recording', () => {
  const rec = read('torpedo_attack_run_demo'), whole = new BattleLoader(), live = new BattleLoader();
  whole.parse(structuredClone(rec));
  const cut = (a, b, key) => list => list.filter(x => x[key] > a && x[key] <= b);
  const chunk = (a, b) => structuredClone({ ...rec, sim_trace: cut(a, b, 't')(rec.sim_trace), events: cut(a, b, 'timestamp')(rec.events) });
  live.parse(chunk(-1, 60));
  for (let t = 60; t < 140; t += 1) live.appendLiveData(chunk(t, t + 1));
  const puffs = l => l.simTrace.flatMap(f => Object.entries(f.ships).filter(([, s]) => puffEnd(s) >= 0).map(([id, s]) => `${id}@${puffEnd(s)}`));
  assert.ok(puffs(whole).length >= 4);
  assert.deepEqual(puffs(live), puffs(whole));
});

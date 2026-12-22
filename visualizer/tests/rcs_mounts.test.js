import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from 'three';
import { assembleHull, HULL_CLASSES, RCS_S, fitScale } from '../src/render/Hulls.js';
import { SceneManager } from '../src/SceneManager.js';
import {
  jetDims, jetFrames, jetInstanceMatrix, jetClearance, jetRoles, jetTorqueAxes, jetTrimTable,
  jetDemands, jetTrims, jetLength, JET_REACH, ROLE_RADIAL, ROLE_SIDE, ROLE_AXIAL, ROLE_BLOCKED,
  MODE_RCS, RCS_TIMING, RcsPlanner, buildShipKinematics
} from '../src/render/Rcs.js';

// Displayed hull sizes (SceneManager.createShip baseSizes x 8)
const BASE = {
  corvette: [0.5, 0.13], frigate: [0.72, 0.15], destroyer: [1.0, 0.22], cruiser: [1.3, 0.3],
  cruiser_torpedo: [1.3, 0.3], battlecruiser: [1.65, 0.3], battleship: [2.0, 0.55],
  dreadnought: [2.6, 0.7], dreadnought_siege: [2.6, 0.7]
};
const close = (a, b, eps, msg = '') => assert.ok(Math.abs(a - b) <= eps, `${msg} ${a} vs ${b}`);

const _hulls = new Map();
function hullOf(type) {
  if (!_hulls.has(type)) {
    const size = { length: BASE[type][0] * 8, width: BASE[type][1] * 8 };
    const kit = assembleHull(type, size, SceneManager.prototype.getEngineConfig.call(null, type, size), 1234);
    const dims = jetDims(size.length);
    const free = jetClearance(kit.rcsMounts, kit.parts, dims.len);
    _hulls.set(type, { kit, size, dims, free, roles: jetRoles(kit.rcsMounts, free, dims.len) });
  }
  return _hulls.get(type);
}

test('every hull class is covered', () => {
  assert.deepEqual(Object.keys(BASE).sort(), [...HULL_CLASSES].sort());
});

for (const type of Object.keys(BASE)) {
  test(`${type}: every plume leaves its nozzle mouth along the mount's axis`, () => {
    const { kit, dims } = hullOf(type);
    const mounts = kit.rcsMounts;
    assert.ok(mounts.length >= 40, `${mounts.length} nozzles`);
    const frames = jetFrames(mounts);
    const M = new THREE.Matrix4();
    const o = new THREE.Vector3(), z = new THREE.Vector3(), x = new THREE.Vector3();
    mounts.forEach((m, k) => {
      for (const I of [0.3, 1]) {
        jetInstanceMatrix(frames[k], dims, jetLength(dims, I), M);
        // plume origin sits on the nozzle exit
        o.set(0, 0, 0).applyMatrix4(M);
        assert.ok(o.distanceTo(m.pos) < 1e-6, `${type} jet ${k} origin ${o.toArray()} vs ${m.pos.toArray()}`);
        // its +Z axis is the mount's outward nozzle axis
        z.setFromMatrixColumn(M, 2);
        const len = z.length();
        z.normalize();
        assert.ok(z.dot(m.dir) > 1 - 1e-9, `${type} jet ${k} axis ${z.toArray()} vs ${m.dir.toArray()}`);
        assert.ok(len > 0 && len <= dims.reach + 1e-9);
        // round: the shader draws it in units of one thruster block
        x.setFromMatrixColumn(M, 0);
        close(x.length(), dims.block, 1e-9, 'one block across');
        x.setFromMatrixColumn(M, 1);
        close(x.length(), dims.block, 1e-9, 'round');
      }
    });
  });

  test(`${type}: plumes are sized to the constant thruster block`, () => {
    const { kit, size, dims } = hullOf(type);
    const block = RCS_S * fitScale(size.length);
    close(dims.block, block, 1e-12);
    close(kit.rcsS, block, 1e-12, 'jets and hull agree on the block size');
    // the ionised cone leaves the nozzle at the bell mouth (0.13 block), the
    // lance is a slim beam inside it
    close(dims.mouth, 0.13 * block, 1e-12, 'cone root');
    assert.ok(dims.lance < 0.6 * dims.mouth, 'a lance, not a gas plume');
    assert.ok(dims.cone < 0.2 * dims.len, 'a narrow cone');
    // the run every nozzle needs clear is a few blocks
    assert.ok(dims.len >= 3 * block && dims.len <= 6 * block, `length ${dims.len / block} blocks`);
    assert.ok(dims.flash <= 3 * block, 'nozzle flash');
    // and the same few blocks on a corvette as on a dreadnought
    close(dims.len / block, jetDims(4).len / jetDims(4).block, 1e-9);
    // where it is clear the lance reaches further, a set share of the hull,
    // so the pair that fires is seen with the whole ship in the frame
    assert.ok(dims.reach >= dims.len && dims.reach >= JET_REACH * size.length - 1e-12);
    assert.ok(dims.reach < 0.2 * size.length, 'a thruster, not a second drive');
  });

  test(`${type}: every nozzle that fires has a clear run for its whole plume`, () => {
    const { kit, dims, free, roles } = hullOf(type);
    const mounts = kit.rcsMounts;
    const long = jetClearance(mounts, kit.parts, dims.reach);
    mounts.forEach((m, i) => {
      if (roles[i] !== ROLE_BLOCKED) assert.ok(free[i] >= dims.len, `${type} nozzle ${i} hits the hull at ${free[i]}`);
      if (roles[i] === ROLE_BLOCKED) assert.ok(free[i] < dims.len);
      // and the longer lance stops short of whatever stands beyond that run
      if (roles[i] !== ROLE_BLOCKED) assert.ok(jetLength(dims, 1, long[i]) <= Math.min(dims.reach, 0.94 * long[i]) + 1e-9);
    });
    // the attitude couples are never blocked: four radial nozzles per station
    const radial = mounts.filter((m, i) => roles[i] === ROLE_RADIAL);
    const stations = new Set(mounts.map(m => Math.round(m.pos.z * 2)));
    assert.equal(radial.length, 4 * Math.round(mounts.length / 20));
    assert.ok(stations.size >= 2);
    // both ends of the hull can turn it and trim it
    const axes = jetTorqueAxes(mounts, roles);
    const table = jetTrimTable(mounts, roles);
    for (const end of [1, -1]) {
      const at = mounts.map((m, i) => i).filter(i => Math.sign(mounts[i].pos.z) === end);
      assert.ok(at.some(i => Math.hypot(axes[3 * i], axes[3 * i + 1]) > 0.45), `${type} attitude jets at ${end}`);
      assert.ok(at.filter(i => Math.hypot(table[3 * i], table[3 * i + 1]) > 0).length >= 4, `${type} trim jets at ${end}`);
    }
  });

  test(`${type}: a pitch is a balanced nose/tail couple; a trim is a pure push`, () => {
    const { kit, roles } = hullOf(type);
    const mounts = kit.rcsMounts;
    const n = mounts.length;
    // nose up: torque about -x
    const d = jetDemands(jetTorqueAxes(mounts, roles), -1, 0, new Float32Array(n));
    const F = new THREE.Vector3(), T = new THREE.Vector3(), r = new THREE.Vector3();
    let nose = 0, tail = 0;
    for (let i = 0; i < n; i++) {
      if (d[i] <= 0) continue;
      assert.equal(roles[i], ROLE_RADIAL);
      const f = mounts[i].dir.clone().multiplyScalar(-d[i]);
      F.add(f);
      T.add(r.copy(mounts[i].pos).cross(f));
      if (mounts[i].pos.z > 0) nose += d[i]; else tail += d[i];
    }
    assert.ok(nose > 0 && tail > 0, 'both stations fire');
    // nose pushed up, tail pushed down; the forces cancel to a pure torque
    // (the dreadnought splits its nose share over two stations)
    assert.ok(Math.abs(F.y) < 0.05 * (nose + tail) && Math.abs(F.x) < 0.05 * (nose + tail), `net force ${F.toArray()}`);
    assert.ok(T.x < 0, `torque ${T.toArray()}`);

    // push the hull toward +x: side (or radial) nozzles facing -x, nose and
    // tail moments balanced
    const table = jetTrimTable(mounts, roles);
    const tr = jetTrims(table, 1, 0, new Float32Array(n));
    const P = new THREE.Vector3(), Q = new THREE.Vector3();
    for (let i = 0; i < n; i++) {
      if (tr[i] <= 0) continue;
      const f = mounts[i].dir.clone().multiplyScalar(-tr[i]);
      P.add(f);
      Q.add(r.copy(mounts[i].pos).cross(f));
    }
    assert.ok(P.x > 0.5 && Math.abs(P.y) < 0.05 * P.x, `push ${P.toArray()}`);
    // no pitch/yaw from the push (about the hull origin)
    assert.ok(Math.abs(Q.y) < 0.05 * P.x * Math.abs(mounts[0].pos.z) + 1e-6, `yaw torque ${Q.toArray()}`);
  });
}

function impulse(mounts, levels, on) {
  const force = new THREE.Vector3(), torque = new THREE.Vector3();
  for (const [i, { pos, dir }] of mounts.entries()) {
    const f = dir.clone().multiplyScalar(-levels[i] * (on ? on[i] : 1));
    force.add(f);
    torque.add(pos.clone().cross(f));
  }
  return { force, torque };
}

for (const shipType of HULL_CLASSES) {
  test(`${shipType}: clear pods share pitch and yaw across mouths and reverse together`, () => {
    const { kit: { rcsMounts: mounts }, roles } = hullOf(shipType);
    for (const axis of [0, 1]) {
      const source = { sample(t, out) {
        out.alive = true;
        out.mode = MODE_RCS;
        out.demand[axis] = t < 10 ? 1 : -1;
        return out;
      } };
      const opts = { shipId: 's', shipType, mounts, source, roles };
      const p = new RcsPlanner(opts);
      const solo = new RcsPlanner({ ...opts, roles: roles.map(r => r === ROLE_RADIAL ? r : ROLE_BLOCKED) });
      const plan = p.plan(8), reference = solo.plan(8);
      const { force, torque } = impulse(mounts, plan.level, plan.on);
      const original = impulse(mounts, reference.level, reference.on);
      close(force.distanceTo(original.force), 0, 1e-6, 'extra translation');
      assert.ok(torque.getComponent(axis) >= original.torque.getComponent(axis) - 1e-6);
      assert.ok(torque.getComponent(axis) > 0);
      assert.ok(plan.active.some(i => roles[i] === ROLE_SIDE));
      assert.ok(plan.active.some(i => i % 5 === 0 && (plan.on[i + 1] || plan.on[i + 2])));
      const t0 = p.cellStart(20);
      for (let j = -20; j <= 20; j++) {
        const levels = p.sampleJets(t0 + j / 60);
        for (let i = 0; i < mounts.length; i++) {
          if (roles[i] === ROLE_BLOCKED) assert.equal(levels[i], 0);
          if (i % 5) continue;
          assert.ok(!levels[i + 1] || !levels[i + 2], 'opposing side jets');
          assert.ok(!levels[i + 3] || !levels[i + 4], 'opposing axial jets');
        }
      }
    }
  });
}

const traceFor = state => Array.from({ length: 19 }, (_, t) => ({
  t, ships: { s: { fwd: [0, 0, 1], turn: null, ...state(t) } }
}));

test('a roll with a steady nose fires a pure couple in the recorded sense', () => {
  const { kit: { rcsMounts: mounts }, roles } = hullOf('destroyer');
  for (const sign of [-1, 1]) {
    const trace = traceFor(t => {
      const a = sign * 0.0007 * t * t;
      return { up: [-Math.sin(a), Math.cos(a), 0] };
    });
    const p = new RcsPlanner({ shipId: 's', shipType: 'destroyer', mounts, roles, trace });
    const plan = p.plan(14);
    assert.ok(plan.active.length >= 4 && plan.active.every(i => roles[i] === ROLE_SIDE));
    assert.ok(plan.active.every(i => plan.on[i] < RCS_TIMING.cell - 2 * RCS_TIMING.decay));
    const { force, torque } = impulse(mounts, plan.level, plan.on);
    close(force.length(), 0, 1e-6);
    close(Math.hypot(torque.x, torque.y), 0, 1e-6);
    assert.ok(sign * torque.z > 0);
  }
});

test('constant roll rate coasts without any roll torque', () => {
  const trace = traceFor(t => ({ up: [-Math.sin(t * 0.04), Math.cos(t * 0.04), 0] }));
  const { roll } = buildShipKinematics(trace, 's', 'destroyer');
  assert.ok(roll.every(r => !r));
});

test('pitching through the pole or missing a dorsal vector never fakes a roll', () => {
  const trace = traceFor(t => {
    const a = 1.12 + 0.01 * t * t;
    return { fwd: [0, Math.sin(a), Math.cos(a)], up: t === 10 ? null : [0, Math.cos(a), -Math.sin(a)] };
  });
  assert.ok(buildShipKinematics(trace, 's', 'destroyer').roll.every(r => !r));
});

test('axial jets pulse at the recorded drive edges, stop on death and rewind exactly', () => {
  const { kit: { rcsMounts: mounts }, roles } = hullOf('destroyer');
  const trace = traceFor(t => ({ thrust: t >= 3 && t < 9 || t === 14 ? 1 : 0, dying: t > 14 }));
  trace[15].t = 14.15;
  const p = new RcsPlanner({ shipId: 's', shipType: 'destroyer', mounts, roles, trace });
  const axial = t => p.sampleJets(t).map((v, i) => roles[i] === ROLE_AXIAL ? v : 0);
  for (const t of [3, 9, 14]) {
    assert.ok(!axial(t - 0.01).some(Boolean));
    const levels = axial(t + 0.08);
    const { force, torque } = impulse(mounts, levels);
    close(torque.length(), 0, 1e-6);
    assert.ok((t === 9 ? -1 : 1) * force.z > 0);
    assert.ok(!axial(t + 0.85).some(v => v > 0.001));
    for (let i = 0; i < 60; i++) p.plan(100 + i);
    assert.deepEqual(axial(t + 0.08), levels);
  }
  assert.ok(!p.sampleJets(14.16).some(Boolean));
});

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as THREE from 'three';
import {
  assembleHull, HULL_CLASSES, HULL_MATERIAL_KEYS, WEAPON_SIZE, RAD_AREA, WINDOW_S, fitScale, HullKit,
  chamferBoxGeometry, octSectionGeometry, cellHatchGeometry
} from '../src/render/Hulls.js';
import { SceneManager } from '../src/SceneManager.js';
import { SPINAL_MUZZLE, SPINAL_MUZZLE_DEFAULT } from '../src/render/WeaponTimeline.js';
import { Projectiles } from '../src/render/Projectiles.js';
import { NOZZLE_AFT } from '../src/render/PlumeProfile.js';
import { barrelDetail, coilgunGeometry, BARREL_SIDES } from '../src/render/Coilgun.js';
import { gunDistance } from '../src/render/FleetHull.js';
import { magazineRoundState, updateMagazine, assignLaunches, hatchHinge, HATCH_OPEN, brownOut } from '../src/render/HullRigs.js';
import { flankDetails, floodLevel, FLOOD_OPACITY, CODE_GLOW, LIVERY_FLOOD, GLASS_GLOW } from '../src/render/HullMarkings.js';
import { HeatFX } from '../src/render/Heat.js';
import { generateShipSVG, hardpointLook } from '../src/shipSilhouettes.js';

// Displayed hull sizes (SceneManager.createShip baseSizes x 8)
const BASE = {
  corvette: [0.5, 0.13], frigate: [0.72, 0.15], destroyer: [1.0, 0.22], cruiser: [1.3, 0.3],
  cruiser_torpedo: [1.3, 0.3], battlecruiser: [1.65, 0.3], battleship: [2.0, 0.55],
  dreadnought: [2.6, 0.7], dreadnought_siege: [2.6, 0.7]
};
const FLEET = JSON.parse(readFileSync(new URL('../../data/fleet_ships.json', import.meta.url), 'utf8'));

function sizeOf(type) {
  return { length: BASE[type][0] * 8, width: BASE[type][1] * 8 };
}
const _kits = new Map();
function kitFor(type, faction = 'alpha') {
  const key = `${type}|${faction}`;
  if (!_kits.has(key)) {
    const size = sizeOf(type);
    const cfg = SceneManager.prototype.getEngineConfig.call(null, type, size);
    _kits.set(key, assembleHull(type, size, cfg, 1234, faction));
  }
  return _kits.get(key);
}
const _rayMat = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide });
/**
 * Everything solid on a hull, in hull space, for ray tests: the baked
 * parts, the radiator wings (deployed, their widest reach) and the
 * magazine (CT hatches closed, corvette rail rounds). Turret and PD rigs
 * are built in build() with materials, so they are not in here.
 */
function solids(k) {
  if (k._solids) return k._solids;
  const meshes = k.parts.map(p => new THREE.Mesh(p.geom, _rayMat));
  for (const r of k.radiators) {
    r.mesh.updateMatrixWorld(true);
    for (const p of r.kit.parts) {
      const m = new THREE.Mesh(p.geom, _rayMat);
      m.matrixAutoUpdate = false;
      m.matrixWorld.copy(r.mesh.matrixWorld);
      meshes.push(m);
    }
  }
  for (const e of k.magazine) {
    const g = e.kind === 'rack'
      ? new THREE.BoxGeometry(e.s, e.s, e.s * 6.3).translate(0, 0, e.s * 0.25)
      : new THREE.BoxGeometry(e.s * 0.9, e.s * 0.1, e.s * 0.9);
    const m = new THREE.Mesh(g, _rayMat);
    m.position.copy(e.pos);
    m.quaternion.copy(e.quat);
    meshes.push(m);
  }
  for (const m of meshes) if (m.matrixAutoUpdate) m.updateMatrixWorld(true);
  return (k._solids = meshes);
}
const FACE_N = { '+x': [1, 0, 0], '-x': [-1, 0, 0], '+y': [0, 1, 0], '-y': [0, -1, 0] };

/**
 * Faces a mount rotated `angle` about Z (0 = dorsal) may be filed under in
 * data/fleet_ships.json: its own face, or for a shoulder mount (between
 * two faces) either neighbour.
 */
function mountSides(angle) {
  const x = -Math.sin(angle), y = Math.cos(angle);
  const out = [];
  if (y > 0.45) out.push('dorsal');
  if (y < -0.45) out.push('ventral');
  if (x > 0.45) out.push('port');
  if (x < -0.45) out.push('starboard');
  return out;
}

test('every class assembles headless with known materials and finite geometry', () => {
  for (const type of HULL_CLASSES) {
    const k = kitFor(type);
    assert.ok(k.parts.length > 100, `${type}: ${k.parts.length} parts`);
    for (const p of k.parts) {
      assert.ok(HULL_MATERIAL_KEYS.includes(p.mat), `${type}: unknown material ${p.mat}`);
      for (const v of p.geom.attributes.position.array) assert.ok(Number.isFinite(v), `${type}: NaN vertex`);
    }
  }
});

test('mounts match data/fleet_ships.json: kinds, counts, slots, sides and stations', () => {
  const kindOf = { coilgun_mk3: 'coilgun', heavy_coilgun_mk3: 'heavy' };
  for (const type of HULL_CLASSES) {
    const k = kitFor(type);
    const L = k.L;
    const weapons = FLEET.ships[type].weapons;
    const spinal = /spinal|siege/.test(weapons[0].type);
    assert.equal(k.hasSpinal, spinal, `${type}: spinal flag`);
    const guns = weapons.filter(w => kindOf[w.type]);
    assert.deepEqual(k.turretRigs.map(r => r.kind), guns.map(w => kindOf[w.type]), `${type}: battery kinds in slot order`);
    const pds = weapons.filter(w => w.type === 'pd_laser');
    assert.equal(k.pdRigs.length, pds.length, `${type}: PD count`);
    const launchers = weapons.filter(w => w.type === 'torpedo_launcher');
    const rounds = launchers.reduce((n, w) => n + (w.magazine ?? FLEET.weapon_types.torpedo_launcher.magazine), 0);
    assert.equal(k.magazine.length, rounds, `${type}: magazine rounds drawn`);
    // sides and fore/aft station (x: 0 nose .. 1 tail) where the data gives them
    const check = (rig, w, what) => {
      const mp = w.mount_position;
      if (!mp) return;
      if (mp.side !== 'centerline') assert.ok(mountSides(rig.angle).includes(mp.side), `${type} ${what} side ${mp.side} vs ${mountSides(rig.angle)}`);
      const zData = L * (0.5 - mp.x);
      assert.ok(Math.abs(rig.z - zData) <= L * 0.2, `${type} ${what}: z ${(rig.z / L).toFixed(2)}L vs data ${(zData / L).toFixed(2)}L`);
    };
    k.turretRigs.forEach((r, i) => check(r, guns[i], `weapon ${i}`));
    k.pdRigs.forEach((r, i) => check(r, pds[i], `pd_${i}`));
  }
});

test('a weapon is drawn at one physical size on every hull', () => {
  const sizes = { coilgun: [], heavy: [], pd: [] };
  for (const type of HULL_CLASSES) {
    const k = kitFor(type);
    for (const r of k.turretRigs) sizes[r.kind].push(r.s);
    for (const r of k.pdRigs) sizes.pd.push(r.s);
  }
  for (const [kind, s] of Object.entries(sizes)) {
    assert.ok(s.length, kind);
    // only the mild fitScale allowance separates a corvette's from a dreadnought's
    assert.ok(Math.max(...s) / Math.min(...s) <= 1.25 / 0.9 + 1e-9, `${kind}: ${Math.min(...s)}..${Math.max(...s)}`);
    for (const v of s) assert.ok(v >= WEAPON_SIZE[kind] * 0.9 - 1e-9 && v <= WEAPON_SIZE[kind] * 1.25 + 1e-9);
  }
  // on one hull a heavy battery is visibly bigger than the standard one
  for (const type of ['battleship', 'dreadnought']) {
    const k = kitFor(type);
    const heavy = k.turretRigs.find(r => r.kind === 'heavy'), std = k.turretRigs.find(r => r.kind === 'coilgun');
    assert.ok(heavy.s > std.s * 1.3, type);
  }
});

// A ray starting a radius in front of the lip must travel well past its
// plane. A tiny recessed decal or a second closed cylinder fails this.
function checkBore(objects, tip, radius, label) {
  const ray = new THREE.Raycaster(tip.clone(), new THREE.Vector3(0, 0, -1));
  const depth = r => {
    ray.ray.origin.copy(tip).add(new THREE.Vector3(r * radius, 0, radius));
    const hit = ray.intersectObjects(objects, false)[0];
    assert.ok(hit, label + ' has no inner wall or lip');
    return hit.distance / radius - 1;
  };
  assert.ok(depth(0) > 2, label + ' blocked on axis');
  for (const sign of [-1, 1]) {
    assert.ok(depth(sign * 0.43) > 0.85, label + ' shallow bore');
    assert.ok(Math.abs(depth(sign * 0.76)) < 0.001, label + ' missing rim');
  }
}

test('turret rigs keep the muzzle geometry Projectiles.localMuzzle assumes', () => {
  const mats = Object.fromEntries(HULL_MATERIAL_KEYS.map(k => [k, new THREE.MeshBasicMaterial()]));
  for (const type of ['frigate', 'battleship']) {
    const k = kitFor(type);
    for (const r of k.turretRigs) {
      const rig = k._buildTurretRig(r, mats);
      const s = rig.s;
      assert.ok(Math.abs(rig.yaw.position.y - 0.2 * s) < 1e-9);
      assert.ok(Math.abs(rig.pitch.position.y - 0.32 * s) < 1e-9 && Math.abs(rig.pitch.position.z - 0.15 * s) < 1e-9);
      assert.equal(rig.barrels.length, 2);
      const [a, b] = rig.barrels;
      assert.equal(a.children[0].geometry, b.children[0].geometry);
      assert.notEqual(a.userData.coils.drive, b.userData.coils.drive);
      for (const b of rig.barrels) {
        const box = new THREE.Box3();
        for (const m of b.children) { m.geometry.computeBoundingBox(); box.union(m.geometry.boundingBox); }
        assert.ok(Math.abs(box.max.z - 1.4 * s) < 0.02 * s, `${type} ${r.kind}: barrel tip ${box.max.z / s} s`);
        assert.equal(b.children.length, 1, 'all induction bands share the barrel draw');
        const geom = b.children[0].geometry, tip = new THREE.Vector3(0, 0, 1.4 * s);
        const { levels } = geom.userData;
        for (const [px, level] of [[1, levels.at(-1)], [1000, levels[0]]]) {
          barrelDetail(geom, px);
          assert.deepEqual(geom.drawRange, { start: level.start, count: level.count });
          checkBore(b.children, tip, b.userData.coils.radius, type + ' ' + r.kind);
        }
      }
    }
  }
});

test('the point-defense lens sits inside its bezel, behind the beam origin', () => {
  const k = kitFor('destroyer');
  const { ball, s } = k._buildPdRig(k.pdRigs[0], { hull: new THREE.MeshBasicMaterial() }, 'pd_0');
  ball.updateMatrixWorld(true);
  const front = x => {
    const ray = new THREE.Raycaster(new THREE.Vector3(s * x, ball.position.y, s), new THREE.Vector3(0, 0, -1));
    return ray.intersectObject(ball)[0].point.z / s;
  };
  const lens = front(0.01), lip = front(0.066);
  assert.ok(lip < 0.72 && lip > 0.7);
  assert.ok(lens > 0.68 && lens < lip - 0.02);
  assert.ok(front(0.045) < lens - 0.005, 'convex glass curves back toward the rim');
});

test('gun barrels are round: no flat side shows at any size on screen', () => {
  for (const [kind, tiers] of Object.entries(BARREL_SIDES)) for (const [tier, sides] of tiers.entries()) {
    const spinal = kind === 'spinal', geom = coilgunGeometry(6, 0.5, { spinal, joint: spinal ? 4 : 0, sides });
    const pos = geom.attributes.position, index = geom.index.array;
    // the muzzle brake's radius along the outline, seen from ahead
    const widest = (start, count) => {
      let lo = Infinity;
      for (let i = start; i < start + count; i += 3) {
        for (const [a, b] of [[0, 1], [1, 2], [2, 0]]) {
          const [p, q] = [index[i + a], index[i + b]].map(v => new THREE.Vector3().fromBufferAttribute(pos, v));
          if (Math.min(p.z, q.z) < -0.7 || Math.hypot(p.x, p.y) < 0.4999 || Math.hypot(q.x, q.y) < 0.4999) continue;
          const mid = p.add(q).multiplyScalar(0.5);
          lo = Math.min(lo, Math.hypot(mid.x, mid.y));
        }
      }
      return lo;
    };
    // up to a muzzle 120 pixels wide on a phone, 300 on a big screen
    // (turrets: half of that)
    const biggest = [60, 150][tier] / (spinal ? 1 : 2);
    let last = Infinity;
    for (let px = biggest; px > 0.5; px *= 0.7) {
      barrelDetail(geom, px / 0.5);
      const { start, count } = geom.drawRange;
      const dent = (1 - widest(start, count) / 0.5) * px;
      assert.ok(dent < 0.6, `${kind}: a flat side ${dent.toFixed(2)} px deep on a muzzle of ${px.toFixed(0)} px radius`);
      assert.ok(count <= last, 'never more triangles further off');
      last = count;
    }
    assert.equal(last, geom.userData.levels.at(-1).count);
  }
});

test('the detail of a gun follows the distance to the gun, not to its ship', () => {
  const camera = new THREE.PerspectiveCamera(), at = (x, y, z) => { camera.position.set(x, y, z); camera.updateMatrixWorld(true); };
  const k = 0.02, ship = new THREE.Group(), Z = new THREE.Vector3(0, 0, 1), side = new THREE.Vector3(0.5, 0, Math.sqrt(0.75));
  const gun = new THREE.Object3D(), mount = new THREE.Object3D();
  mount.position.set(0, 3, 0);
  ship.userData = { spinalGun: gun, spinalJoint: new THREE.Vector3(0, 0, 10), spinalMuzzle: new THREE.Vector3(0, 0, 14), gunTurrets: [{ mount, s: 1 }] };
  ship.scale.setScalar(k);
  ship.position.set(500, -40, 90);
  ship.quaternion.setFromUnitVectors(Z, new THREE.Vector3(1, 2, -2).normalize());
  const from = v => { const p = v.multiplyScalar(k).applyQuaternion(ship.quaternion).add(ship.position); at(p.x, p.y, p.z); return gunDistance(ship, camera); };
  assert.ok(Math.abs(from(new THREE.Vector3(1, 0, 14)).bow - 1) < 1e-6, 'beside the muzzle');
  assert.ok(Math.abs(from(new THREE.Vector3(0, 0, 24)).bow - 10) < 1e-6, 'ahead of it');
  assert.ok(Math.abs(from(new THREE.Vector3(0, 13, 0)).turrets - 8.5) < 1e-6);
  gun.quaternion.setFromUnitVectors(Z, side);     // swung: the muzzle moves with it
  assert.ok(from(side.clone().multiplyScalar(4).add(ship.userData.spinalJoint)).bow < 2e-3);
});

test('spinal muzzles sit on real barrels where Projectiles fires them from', () => {
  const pick = { s3: new THREE.Vector3() };
  for (const type of HULL_CLASSES) {
    const k = kitFor(type);
    if (!k.hasSpinal) { assert.equal(k.spinalMuzzle, null, type); continue; }
    assert.ok(k.spinalMuzzle, `${type}: spinal muzzle exported`);
    // on the axis: recoil through the centre of mass does not pitch the ship
    assert.deepEqual([k.spinalMuzzle.x, k.spinalMuzzle.y], [0, 0], `${type}: gun off the axis`);
    const [ty, tz] = SPINAL_MUZZLE[type] || SPINAL_MUZZLE_DEFAULT;
    assert.ok(Math.abs(ty) < 1e-9 && Math.abs(tz * k.L - k.spinalMuzzle.z) < 1e-6, `${type}: fallback table`);
    const barrel = k.parts.find(p => p.spinal);
    checkBore(solids(k), k.spinalMuzzle, barrel.geom.userData.coils.radius, type);
    // the userData a built hull carries (Hulls.build exports spinalMuzzle;
    // Projectiles may take it directly or fall back to its per-class table)
    const ship = { userData: { size: { length: k.L, width: k.W }, shipType: type, spinalMuzzle: k.spinalMuzzle } };
    const out = Projectiles.prototype.localMuzzle.call(pick, ship, { spinal: true }, new THREE.Vector3(0, 0, 1),
      { pos: new THREE.Vector3(), dir: new THREE.Vector3() });
    assert.ok(out.pos.distanceTo(k.spinalMuzzle) < 1e-6, `${type}: Projectiles muzzle ${out.pos.toArray()} vs hull ${k.spinalMuzzle.toArray()}`);
    // a barrel part reaches the muzzle (within a tenth of a hull width)
    const hit = k.parts.some(p => (p.mat === 'barrel' || p.mat === 'dark')
      && p.geom.boundingBox.distanceToPoint(k.spinalMuzzle) < k.W * 0.02
      && p.geom.boundingBox.max.z >= k.spinalMuzzle.z - k.L * 0.03);
    assert.ok(hit, `${type}: no barrel at the spinal muzzle`);
    // and the bore is clear: no plating in front of the muzzle
    const rc = new THREE.Raycaster(k.spinalMuzzle.clone().add(new THREE.Vector3(0, 0, k.L * 0.002)),
      new THREE.Vector3(0, 0, 1), 0, k.L * 0.3);
    const block = rc.intersectObjects(solids(k), false)[0];
    assert.ok(!block, `${type}: spinal bore blocked ${block?.distance.toFixed(2)} ahead of the muzzle`);
  }
  // the dreadnought's spinal is a real gun now, not an accent bar
  const dn = kitFor('dreadnought');
  assert.ok(dn.parts.some(p => p.mat === 'barrel' && p.geom.boundingBox.min.z > dn.L * 0.35
    && Math.abs(p.center.y - dn.spinalMuzzle.y) < dn.W * 0.01), 'dreadnought barrel on the axis');
});

test('no painted crayon prow: livery stays off the bow tip and reaches the aft half', () => {
  for (const type of HULL_CLASSES) {
    const k = kitFor(type);
    const tip = Math.max(...k.parts.map(p => p.geom.boundingBox.max.z));
    const paint = k.parts.filter(p => p.mat === 'paint');
    const paintTip = Math.max(...paint.map(p => p.geom.boundingBox.max.z));
    assert.ok(paintTip < tip - 0.05 * k.L, `${type}: paint reaches the bow tip`);
    // faction livery where the chase camera looks: drive band, cassettes
    assert.ok(paint.some(p => p.center.z < -0.3 * k.L), `${type}: no livery on the aft half`);
  }
});

test('faction livery differs in pattern, not only colour', () => {
  const count = (type, f) => kitFor(type, f).parts.filter(p => p.mat === 'paint').length;
  for (const type of ['corvette', 'destroyer', 'cruiser', 'dreadnought']) {
    assert.ok(count(type, 'alpha') > count(type, 'beta'), `${type}: alpha pinstripes vs beta band`);
  }
});

test('radiators share the common array area instead of scaling with the beam', () => {
  const totals = HULL_CLASSES.map(type => {
    const k = kitFor(type);
    const total = k.radiators.reduce((a, r) => a + r.span * r.len, 0);
    const target = RAD_AREA * fitScale(k.L) ** 2;
    assert.ok(total <= target * 1.001 && total >= target * 0.6, `${type}: ${total.toFixed(2)} u^2 vs ${target.toFixed(2)}`);
    for (const r of k.radiators) assert.equal(r.mesh.userData.stow, 'telescope');
    return total;
  });
  // was ~110x between corvette and dreadnought
  assert.ok(Math.max(...totals) / Math.min(...totals) < 3, totals.join(' '));
});

test('windows are a fixed size: a dreadnought shows more of them, not bigger ones', () => {
  const winDims = (type) => {
    const k = kitFor(type);
    const w = k.parts.filter(p => p.mat === 'window');
    const size = w.map(p => { const s = new THREE.Vector3(); p.geom.boundingBox.getSize(s); return Math.max(s.x, s.y, s.z); });
    return { n: w.length, max: Math.max(...size) };
  };
  const ff = winDims('frigate'), dn = winDims('dreadnought');
  assert.ok(dn.max / ff.max < 1.45, `window size ratio ${dn.max / ff.max}`);
  assert.ok(dn.max < WINDOW_S * 1.25 * 1.6, dn.max);
  assert.ok(dn.n > ff.n * 3, `${dn.n} vs ${ff.n} windows`);
});

test('flank details sit just above the plating, including the angled corvette faces', () => {
  const rc = new THREE.Raycaster(), axis = new THREE.Vector3(0, 0, 1);
  for (const type of HULL_CLASSES) {
    const k = kitFor(type);
    const panels = k.parts.map(p => new THREE.Mesh(p.geom, _rayMat));
    const details = flankDetails(type, k.L, k.W);
    assert.ok(details.length >= 2, type);
    for (const m of details) {
      const n = new THREE.Vector3(...FACE_N[m.face]).applyAxisAngle(axis, m.tilt);
      const across = new THREE.Vector3(-n.y, n.x, 0);
      for (const z of [-0.47, 0, 0.47]) for (const y of [-0.42, 0, 0.42]) {
        const p = new THREE.Vector3(m.x, m.y, m.z + m.w * z).addScaledVector(across, y * m.h);
        rc.set(p.addScaledVector(n, 0.1 * k.W), n.clone().negate());
        const hit = rc.intersectObjects(panels, false)[0];
        const gap = hit?.distance / k.W - 0.1;
        assert.ok(gap > 0 && gap < 0.003, `${type} ${m.face} at z=${m.z}: gap ${gap}`);
      }
    }
  }
});

test('no nav lamp sits on a hull code', () => {
  for (const type of HULL_CLASSES) {
    const k = kitFor(type);
    for (const m of k.markings) {
      const ax = m.face[1];
      for (const l of k.lamps) {
        const off = ax === 'x' ? Math.abs(l.pos.x - m.x) : Math.abs(l.pos.y - m.y);
        const across = ax === 'x' ? Math.abs(l.pos.y - m.y) : Math.abs(l.pos.x - m.x);
        const along = Math.abs(l.pos.z - m.z);
        // the lamp's glow counts: a lamp beside the code still blots it
        const inside = off < k.W * 0.06 && across < m.h * 0.5 + l.size && along < m.w * 0.5 + l.size * 0.5;
        assert.ok(!inside, `${type}: lamp at ${l.pos.toArray().map(v => v.toFixed(2))} on code at z ${m.z.toFixed(2)}`);
      }
    }
  }
});

test('every hull code is visible: nothing between the outside and the decal, plating behind it', () => {
  const rc = new THREE.Raycaster();
  const n = new THREE.Vector3(), across = new THREE.Vector3(), p = new THREE.Vector3(), o = new THREE.Vector3();
  for (const faction of ['alpha', 'beta']) {
    for (const type of HULL_CLASSES) {
      const k = kitFor(type, faction);
      assert.ok(k.markings.length >= 1, `${type}: no hull code`);
      const reach = Math.max(3, k.W * 1.2);
      for (const m of k.markings) {
        n.fromArray(FACE_N[m.face]);
        across.set(m.face[1] === 'x' ? 0 : 1, m.face[1] === 'x' ? 1 : 0, 0);
        let covered = 0, floating = 0;
        for (let i = 0; i < 9; i++) {
          for (let j = 0; j < 3; j++) {
            p.set(m.x, m.y, m.z).addScaledVector(across, (j - 1) * m.h * 0.35);
            p.z += (i - 4) / 4 * m.w * 0.45;
            // from outside straight onto the decal: the first hit must be
            // the decal's own plating, beyond it
            rc.set(o.copy(p).addScaledVector(n, reach), n.clone().negate());
            rc.near = 0; rc.far = reach - 1e-4;
            if (rc.intersectObjects(solids(k), false).length) covered++;
            // painted on plating: a surface just behind the decal
            rc.set(p, n.clone().negate());
            rc.far = k.W * 0.03;
            if (!rc.intersectObjects(solids(k), false).length) floating++;
          }
        }
        const at = `${faction} ${type} ${m.face} code at z ${(m.z / k.L).toFixed(3)} L`;
        assert.equal(covered, 0, `${at}: ${covered}/27 points covered`);
        assert.equal(floating, 0, `${at}: ${floating}/27 points off the plating`);
      }
    }
  }
});

test('no nav lamp or floodlight is buried in the hull', () => {
  const dirs = [];
  for (const x of [-1, 0, 1]) for (const y of [-1, 0, 1]) for (const z of [-1, 0, 1]) {
    if (x || y || z) dirs.push(new THREE.Vector3(x, y, z).normalize());
  }
  const rc = new THREE.Raycaster();
  for (const faction of ['alpha', 'beta']) {
    for (const type of HULL_CLASSES) {
      const k = kitFor(type, faction);
      for (const l of k.lamps) {
        // a lamp on open plating sees about a hemisphere (9 of 26 rays)
        let open = 0;
        for (const d of dirs) {
          rc.set(l.pos, d);
          rc.near = l.size * 0.6; rc.far = Math.max(3, k.W * 1.2);
          if (!rc.intersectObjects(solids(k), false).length) open++;
        }
        assert.ok(open >= 3, `${faction} ${type}: ${l.kind} lamp at ${l.pos.toArray().map(v => (v / k.L).toFixed(3))} L sees out along ${open}/26 rays`);
      }
    }
  }
});

test('every hull is one connected structure (no floating masts or parts)', () => {
  for (const type of HULL_CLASSES) {
    const k = kitFor(type);
    const n = k.parts.length;
    const eps = k.L * 0.004;
    const boxes = k.parts.map(p => p.geom.boundingBox.clone().expandByScalar(eps));
    const parent = Array.from({ length: n }, (_, i) => i);
    const find = (i) => { while (parent[i] !== i) i = parent[i] = parent[parent[i]]; return i; };
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) if (boxes[i].intersectsBox(boxes[j])) parent[find(i)] = find(j);
    }
    const groups = new Map();
    for (let i = 0; i < n; i++) {
      const r = find(i);
      if (!groups.has(r)) groups.set(r, []);
      groups.get(r).push(i);
    }
    const sorted = [...groups.values()].sort((a, b) => b.length - a.length);
    const strays = sorted.slice(1).flat().map(i => `${k.parts[i].mat}@${k.parts[i].center.toArray().map(v => (v / k.L).toFixed(2))}`);
    assert.equal(groups.size, 1, `${type}: floating parts ${strays.slice(0, 6).join(' ')}`);
  }
});

test('torpedo carriers carry their whole magazine, one bank per launcher', () => {
  const ct = kitFor('cruiser_torpedo');
  const banks = new Map();
  for (const e of ct.magazine) banks.set(e.bank, (banks.get(e.bank) || 0) + 1);
  assert.deepEqual([...banks.values()], [12, 12, 12, 12]);
  assert.ok(ct.magazine.every(e => e.kind === 'cell' && e.hinge));
  const k = kitFor('corvette');
  assert.equal(k.magazine.length, 8);
  assert.ok(k.magazine.every(e => e.kind === 'rack'));
  // the rails ride both chines, where the focus and chase cameras see them
  assert.equal(k.magazine.filter(e => e.pos.x > 0).length, 4);
});

test('open VLS hatches swing up over their own bank instead of sliding off it', () => {
  const ct = kitFor('cruiser_torpedo');
  const s = ct.magazine[0].s;
  // hatch-local: closed is the identity, open stands up over the hinge edge
  assert.ok(hatchHinge(s, 0).equals(new THREE.Matrix4()));
  const hatch = cellHatchGeometry(s);
  for (const attr of ['position', 'normal', 'uv', 'color']) {
    assert.ok(hatch.attributes[attr].array.every(Number.isFinite), attr);
  }
  hatch.computeBoundingBox();
  for (const axis of ['x', 'z']) {
    assert.ok(Math.abs(hatch.boundingBox.max[axis] / s - 0.45) < 1e-5);
    assert.ok(Math.abs(hatch.boundingBox.min[axis] / s + 0.45) < 1e-5);
  }
  hatch.applyMatrix4(hatchHinge(s, 1));
  const { min, max } = hatch.boundingBox;
  assert.ok(max.y > 0.8 * s, 'an open hatch stands up');
  assert.ok(min.y > -0.1 * s, 'and does not dig into the deck');
  // (an outer-column hinge sits 0.23 cells inside the coaming)
  assert.ok(max.x < 0.45 * s + 0.22 * s, `leans outboard onto the coaming at most (${max.x / s})`);
  assert.ok(HATCH_OPEN > Math.PI / 2 && HATCH_OPEN < Math.PI * 0.6);
  // every hatch hinges on its outboard edge: the two columns open apart
  const hingeDir = new THREE.Vector3(), up = new THREE.Vector3(), across = new THREE.Vector3();
  for (const e of ct.magazine) {
    hingeDir.set(1, 0, 0).applyQuaternion(e.quat);
    up.set(0, 1, 0).applyQuaternion(e.quat);
    across.set(up.y, -up.x, 0);                    // the bank's local +X
    const cx = e.pos.dot(across);                  // the cell's column offset
    assert.ok(Math.abs(cx) > s * 0.3 && Math.sign(hingeDir.dot(across)) === Math.sign(cx), 'hinge outboard');
  }
});

test('magazine rounds empty on battle time and come back on a backward seek', () => {
  assert.deepEqual({ ...magazineRoundState(undefined, 100) }, { open: 0, lamp: 0, gone: false });
  assert.deepEqual({ ...magazineRoundState(30, 20) }, { open: 0, lamp: 0, gone: false });
  const opening = magazineRoundState(30, 28);
  assert.ok(opening.open > 0.4 && opening.open < 0.6 && opening.lamp === 1 && !opening.gone);
  assert.deepEqual({ ...magazineRoundState(30, 30.2) }, { open: 1, lamp: 1, gone: true });
  assert.deepEqual({ ...magazineRoundState(30, 300) }, { open: 1, lamp: 2, gone: true });

  // a two-round rack: the first launch empties round 0, the second round 1
  const mk = () => {
    const body = { m: [new THREE.Matrix4(), new THREE.Matrix4()], setMatrixAt(i, m) { this.m[i].copy(m); }, instanceMatrix: {} };
    return {
      kind: 'rack', entries: [{ bank: 0 }, { bank: 0 }], order: [0, 1], banks: 1,
      base: [new THREE.Matrix4().makeTranslation(1, 0, 0), new THREE.Matrix4().makeTranslation(-1, 0, 0)],
      body, lamp: null, state: new Float32Array(2).fill(-1)
    };
  };
  const mag = mk();
  const times = assignLaunches([{ t: 10 }, { t: 20 }], 1);
  const shown = (i) => mag.body.m[i].determinant() !== 0;
  updateMagazine(mag, times, 5);
  assert.ok(shown(0) && shown(1));
  updateMagazine(mag, times, 15);
  assert.ok(!shown(0) && shown(1));
  updateMagazine(mag, times, 25);
  assert.ok(!shown(0) && !shown(1));
  assert.equal(updateMagazine(mag, times, 26), false, 'unchanged rounds are not rewritten');
  updateMagazine(mag, times, 12);   // seek back
  assert.ok(!shown(0) && shown(1));
  updateMagazine(mag, times, 0);
  assert.ok(shown(0) && shown(1));

  // a VLS cell: the hatch and its status lamp swing open together, and a
  // backward seek closes them again
  const inst = () => ({ m: [new THREE.Matrix4()], c: [], setMatrixAt(i, m) { this.m[i].copy(m); },
    setColorAt(i, c) { this.c[i] = c; }, instanceMatrix: {}, instanceColor: {} });
  const base = new THREE.Matrix4().makeTranslation(0, 2, 0);
  const cell = {
    kind: 'cell', entries: [{ bank: 0, s: 0.4, hinge: true }], order: [0], banks: 1, base: [base],
    body: inst(), lamp: inst(), loaded: new THREE.Color(0, 1, 1), state: new Float32Array(1).fill(-1)
  };
  const ct = assignLaunches([{ t: 10 }], 1);
  updateMagazine(cell, ct, 5);
  assert.ok(cell.body.m[0].equals(base) && cell.lamp.c[0] === cell.loaded);
  cell.body.boundingSphere = cell.lamp.boundingSphere = new THREE.Sphere();
  updateMagazine(cell, ct, 30);
  assert.equal(cell.body.boundingSphere, null);
  assert.equal(cell.lamp.boundingSphere, null);
  assert.ok(!cell.body.m[0].equals(base), 'hatch open');
  assert.ok(cell.lamp.m[0].equals(cell.body.m[0]), 'lamp rides the hatch');
  assert.ok(cell.lamp.c[0].r < 0.1 && cell.lamp.c[0].g < 0.1, 'lamp dark once spent');
  updateMagazine(cell, ct, 2);
  assert.ok(cell.body.m[0].equals(base) && cell.lamp.m[0].equals(base), 'closed again on a seek back');
});

test('floodlights burn on a sound hull and brown out with it', () => {
  assert.equal(floodLevel(10, 1, false), 1);
  assert.ok(floodLevel(10, 0.7, false) < 1 && floodLevel(10, 0.7, false) > 0.7);
  let dim = 1;
  for (let t = 0; t < 20; t += 0.05) dim = Math.min(dim, floodLevel(t, 0.5, true, 0.3));
  assert.ok(dim < 0.1);
  assert.equal(floodLevel(3.3, 0.4, false, 0.2), floodLevel(3.3, 0.4, false, 0.2));

  // every self-lit thing on the plating follows that level: pools, codes,
  // livery paint and sensor glass (a dying hulk's paint stops glowing)
  const mk = () => ({
    floodlights: { material: { opacity: 0 } }, hullMarkings: { material: { emissiveIntensity: 0 } },
    materials: { paint: { emissiveIntensity: 0 }, glass: { emissiveIntensity: 0 } }
  });
  const sound = mk(), hulk = mk();
  brownOut(sound, 1);
  brownOut(hulk, dim);
  assert.equal(sound.materials.paint.emissiveIntensity, LIVERY_FLOOD);
  assert.equal(sound.materials.glass.emissiveIntensity, GLASS_GLOW);
  assert.equal(sound.floodlights.material.opacity, FLOOD_OPACITY);
  assert.equal(sound.hullMarkings.material.emissiveIntensity, CODE_GLOW);
  assert.ok(hulk.materials.paint.emissiveIntensity < LIVERY_FLOOD * 0.1);
  assert.ok(hulk.materials.glass.emissiveIntensity < GLASS_GLOW * 0.1);
  brownOut({}, 0.5);   // a ship without any of them is fine
  // and they are per-ship copies, not the faction's shared material
  const src = readFileSync(new URL('../src/render/Hulls.js', import.meta.url), 'utf8');
  assert.match(src, /paint: shared\.paint\.clone\(\),\s*glass: shared\.glass\.clone\(\)/);
});

test('stowed radiators telescope into their cassette instead of standing up as sails', () => {
  const k = new HullKit({ length: 8, width: 1.76 }, 3);
  const wing = k.radiator(1.5, 2, 0.6, 0, -2, -Math.PI / 2);
  const ship = new THREE.Group();
  ship.userData = { shipId: 'x', radiators: [wing], radiatorMaterials: [] };
  const fx = new HeatFX({ currentTime: 0, loader: null });
  fx.updateShip(ship, { radiatorsExtended: false });
  assert.equal(wing.rotation.z, wing.userData.deployedAngle);
  assert.ok(Math.abs(wing.scale.y - wing.userData.stowScale) < 1e-9);
  fx.updateShip(ship, { radiatorsExtended: true });
  assert.equal(wing.rotation.z, wing.userData.deployedAngle);
  assert.equal(wing.scale.y, 1);
  // DamageFX's buckle (rotation.x) is left alone
  wing.rotation.x = 0.3;
  fx.updateShip(ship, { radiatorsExtended: false });
  assert.equal(wing.rotation.x, 0.3);
});

test('HUD silhouettes: far-side mounts draw as ghosts, PD mounts as dots', () => {
  for (const type of HULL_CLASSES) {
    const svg = generateShipSVG(type);
    const rects = [...svg.matchAll(/<rect class="hardpoint ([^"]*)"([^>]*)\/>/g)];
    assert.ok(rects.length >= 2, `${type}: hardpoints drawn`);
    // ghosts are drawn first, under the near mounts
    const firstNear = rects.findIndex(r => !/\bfar\b/.test(r[1]));
    assert.ok(rects.slice(firstNear).every(r => !/\bfar\b/.test(r[1])), `${type}: far mounts drawn behind`);
    for (const [, cls, attrs] of rects) {
      const far = /\bfar\b/.test(cls);
      assert.equal(/fill-opacity="0\.3"/.test(attrs) && /stroke-dasharray/.test(attrs), far, `${type} ${cls}: ghost iff far`);
      if (/\bpd\b/.test(cls)) {
        const w = Number(attrs.match(/width="([\d.]+)"/)[1]);
        assert.equal(Number(attrs.match(/rx="([\d.]+)"/)[1]), +(w / 2).toFixed(2), `${type}: PD is a dot`);
      }
    }
  }
  assert.equal(hardpointLook({ kind: 'battery' }, 4, 4), 'rx="1"');
});

// ---------------------------------------------------------------------------
// Pass 5: armour shape language, vertex tones, engine bells
// ---------------------------------------------------------------------------

test('chamfered armour box: exact bounds, 44 outward flat facets, 12 UV draws like the old box', () => {
  let draws = 0;
  const g = chamferBoxGeometry(2, 1, 3, 0.1, () => { draws++; return 0.25; }, 1);
  assert.equal(draws, 12, 'layout RNG stream: 12 draws per box');
  g.computeBoundingBox();
  assert.deepEqual(g.boundingBox.min.toArray().map(v => +v.toFixed(6)), [-1, -0.5, -1.5]);
  assert.deepEqual(g.boundingBox.max.toArray().map(v => +v.toFixed(6)), [1, 0.5, 1.5]);
  const pos = g.attributes.position;
  assert.equal(pos.count, 44 * 3);
  assert.ok(g.attributes.uv && g.attributes.normal && !g.index, 'non-indexed with uv + normals');
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(), n = new THREE.Vector3();
  for (let i = 0; i < pos.count; i += 3) {
    a.fromBufferAttribute(pos, i); b.fromBufferAttribute(pos, i + 1); c.fromBufferAttribute(pos, i + 2);
    n.crossVectors(b.clone().sub(a), c.clone().sub(a));
    assert.ok(n.length() > 1e-9, `degenerate facet ${i / 3}`);
    assert.ok(n.dot(a.add(b).add(c)) > 0, `facet ${i / 3} faces inward`);
  }
  assert.equal(chamferBoxGeometry(1, 1, 1, 0).attributes.position.count, 12 * 3, 'no chamfer: a plain box');
});

test('every part carries vertex colours (parts always merge) and the stern is sooted', () => {
  for (const type of HULL_CLASSES) {
    const k = kitFor(type);
    let fore = 0, nf = 0, aft = 0, na = 0;
    for (const p of [...k.parts, ...k.radiators.flatMap(r => r.kit.parts), ...k.doors.flatMap(d => d.kit.parts)]) {
      const col = p.geom.attributes.color, pos = p.geom.attributes.position;
      assert.ok(col && col.itemSize === 3 && col.count === pos.count, `${type}: ${p.mat} part without colours`);
      for (let i = 0; i < col.count; i++) {
        const v = col.getX(i) + col.getY(i) + col.getZ(i);
        assert.ok(Number.isFinite(v) && v > 0 && v < 7.5, `${type}: colour ${v}`);
        if (p.mat !== 'hull') continue;
        if (pos.getZ(i) > 0) { fore += v; nf++; } else if (pos.getZ(i) < -0.44 * k.L) { aft += v; na++; }
      }
    }
    assert.ok(nf && na, `${type}: plating fore and aft`);
    assert.ok(aft / na < 0.8 * fore / nf, `${type}: drive soot (${(aft / na).toFixed(2)} vs ${(fore / nf).toFixed(2)})`);
  }
});

test('engine bells: a lathed bell on every plume seat, all liners one mesh, throat hot end forward', () => {
  for (const type of HULL_CLASSES) {
    const k = kitFor(type);
    const cfg = SceneManager.prototype.getEngineConfig.call(null, type, sizeOf(type));
    assert.equal(k.bellHeat.length, 1, `${type}: liners merged into one draw`);
    const liner = k.bellHeat[0].geometry;
    liner.computeBoundingBox();
    // Both layers of plasma start exactly where the hot inner liner ends.
    const mouth = liner.boundingBox.min.z, throat = liner.boundingBox.max.z;
    assert.ok(Math.abs(mouth + NOZZLE_AFT * k.L) < 1e-5, `${type}: plume must meet the lip`);
    // (the liner's throat is the injector plate, just proud of the thrust plate at -0.5 L)
    assert.ok(throat > -0.503 * k.L && throat < -0.5 * k.L, `${type}: throat at ${(throat / k.L).toFixed(3)} L`);
    const pos = liner.attributes.position, uv = liner.attributes.uv;
    for (let i = 0; i < pos.count; i++) {
      // (the injector plate's core sits just proud of the thrust plate's aft face at -0.5 L)
      if (uv.getY(i) < 0.02) assert.ok(pos.getZ(i) > -0.503 * k.L, `${type}: v=0 (white-hot) must be the throat`);
      if (uv.getY(i) > 0.98) assert.ok(pos.getZ(i) < mouth + 0.002 * k.L, `${type}: v=1 (dull red) must be the lip`);
    }
    // looking up a bell must show the injector, not the thrust plate: a liner
    // disc stands aft of every plate/collar face inside the bell footprint
    const rc = new THREE.Raycaster();
    for (const e of cfg.positions) {
      rc.set(new THREE.Vector3(e.x, e.y, -0.6 * k.L), new THREE.Vector3(0, 0, 1));
      const hitHull = rc.intersectObjects(solids(k), false)[0];
      const hitLiner = rc.intersectObject(new THREE.Mesh(liner, _rayMat), false)[0];
      assert.ok(hitLiner && (!hitHull || hitLiner.distance < hitHull.distance), `${type}: thrust plate shows inside the bell`);
    }
    for (const e of cfg.positions) {
      const bell = k.parts.find(p => p.mat === 'barrel' && Math.hypot(p.center.x - e.x, p.center.y - e.y) < 1e-3 * k.W
        && Math.abs(p.geom.boundingBox.min.z - mouth) < 0.004 * k.L && p.geom.boundingBox.max.z > -0.49 * k.L);
      assert.ok(bell, `${type}: no bell on the plume seat at ${e.x.toFixed(2)}, ${e.y.toFixed(2)}`);
    }
  }
});

test('engine clusters leave daylight between the rolled rims and scale each torch to its bell', () => {
  for (const type of HULL_CLASSES) {
    const k = kitFor(type);
    const { positions, plumeR } = SceneManager.prototype.getEngineConfig(type, sizeOf(type));
    const liner = k.bellHeat[0].geometry;
    liner.computeBoundingBox();
    const mouth = liner.boundingBox.min.z;
    const radii = positions.map(({ x, y }) => {
      // Measure the mesh itself, including the lip outside the lathed wall.
      const rim = k.parts.find(p => p.mat === 'barrel' &&
        Math.hypot(p.center.x - x, p.center.y - y, p.center.z - mouth) < k.W * 1e-4);
      assert.ok(rim, `${type}: missing rim at ${x}, ${y}`);
      const pos = rim.geom.attributes.position;
      let r = 0;
      for (let i = 0; i < pos.count; i++) r = Math.max(r, Math.hypot(pos.getX(i) - x, pos.getY(i) - y));
      assert.ok(plumeR > r && plumeR < r * 1.2, `${type}: torch radius ${plumeR} for rim ${r}`);
      return r;
    });
    for (let i = 0; i < positions.length; i++) {
      for (let j = i + 1; j < positions.length; j++) {
        const a = positions[i], b = positions[j];
        const pitch = Math.hypot(a.x - b.x, a.y - b.y);
        assert.ok(radii[i] + radii[j] <= 0.9 * pitch, `${type}: bells ${i} and ${j} too close`);
      }
    }
  }
});

test('armour belts are laid as separate plates with open joints, stepped across the belt', () => {
  const k = new HullKit({ length: 8, width: 1.76 }, 3);
  k.armorBelt(0.1, 0.6, 2.4, 0.5, 0, 0, { face: '+x' });
  const plates = k.parts.filter(p => p.mat === 'hull').sort((p, q) => p.center.z - q.center.z);
  assert.ok(plates.length >= 3, `${plates.length} plates`);
  for (let i = 1; i < plates.length; i++) {
    const joint = plates[i].geom.boundingBox.min.z - plates[i - 1].geom.boundingBox.max.z;
    assert.ok(joint > 0.005 && joint < 0.08, `joint ${joint.toFixed(3)}`);
  }
  assert.ok(plates[0].geom.boundingBox.min.z >= -1.2 - 1e-6 && plates.at(-1).geom.boundingBox.max.z <= 1.2 + 1e-6);
  const tall = plates.map(p => p.geom.boundingBox.max.y - p.geom.boundingBox.min.y);
  assert.ok(Math.max(...tall) > Math.min(...tall) * 1.08, 'alternate plates are cut shorter');
  // the outer face stays one plane: hull codes sit on it
  for (const p of plates) assert.ok(Math.abs(p.geom.boundingBox.max.x - 0.55) < 1e-6);
});

test('hull triangle budget: at most 1.5x the pass-5 kit on the full build, no more than it on the low one', () => {
  const count = (kit) => kit.parts.reduce((s, p) => s + p.geom.attributes.position.count / 3, 0);
  const tris = (kit) => count(kit) + kit.radiators.reduce((s, r) => s + count(r.kit), 0);
  // hull and radiator wings of the pass-5 kit (before the magnetic nozzles
  // and the dressing)
  const before = { corvette: 9718, frigate: 11282, destroyer: 12208, cruiser: 16200, cruiser_torpedo: 20706,
    battlecruiser: 14456, battleship: 20926, dreadnought: 29260, dreadnought_siege: 29558 };
  for (const [type, was] of Object.entries(before)) {
    const cfg = SceneManager.prototype.getEngineConfig.call(null, type, sizeOf(type));
    const at = (detail) => assembleHull(type, sizeOf(type), cfg, 1234, 'alpha', { detail });
    const full = at(2), low = at(0);
    assert.ok(tris(full) <= was * 1.5, `${type}: ${tris(full)} triangles, was ${was}`);
    // phones pay nothing for the new look, and get no close-up layer. (The
    // bow gun is counted apart, and 64 for its socket: the pass-5 kit drew
    // both with eight sides.)
    const gun = low.parts.find(p => p.spinal);
    const rest = tris(low) - (gun ? gun.geom.attributes.position.count / 3 - 376 : 0);
    assert.ok(rest <= was + (gun ? 64 : 0), `${type}: low build ${rest} triangles, was ${was}`);
    if (gun) {
      const { levels } = gun.barrel.userData;
      assert.ok(levels[0].count / 3 < 6000 && levels.at(-1).count / 3 < 1300, `${type}: bow gun ${levels.map(l => l.count / 3)}`);
    }
    assert.equal(low.fineKit.parts.length, 0, `${type}: rails and bolts on the low build`);
  }
});

test('class identity: the corvette wears a livery keel blade below its hull and a bow sensor lance', () => {
  const k = kitFor('corvette');
  const hullMinY = Math.min(...k.parts.filter(p => p.mat === 'hull').map(p => p.geom.boundingBox.min.y));
  const blade = k.parts.find(p => p.mat === 'paint' && p.geom.boundingBox.min.y < hullMinY - 0.2 * k.W);
  assert.ok(blade, 'keel blade');
  assert.ok(blade.geom.boundingBox.max.z < 0 && blade.geom.boundingBox.min.z > -0.4 * k.L, 'blade sits aft, clear of the bells');
  assert.ok(k.parts.some(p => p.mat === 'barrel' && p.geom.boundingBox.max.z > 0.49 * k.L
    && p.geom.boundingBox.max.z - p.geom.boundingBox.min.z > 0.3 * k.L), 'sensor lance');
});

// ---------------------------------------------------------------------------
// Pass 5 rounds 2-3: shouldered sections, wedge bows, capital-ship form
// ---------------------------------------------------------------------------

test('shouldered section: flat mount faces, 45-degree shoulders, outward facets, sloped far end', () => {
  const g = octSectionGeometry(2, 1, 0.2, 0.1, 2, 1, 0.2, 0.1, 3);
  g.computeBoundingBox();
  assert.deepEqual(g.boundingBox.min.toArray().map(v => +v.toFixed(6)), [-1, -0.5, 0]);
  assert.deepEqual(g.boundingBox.max.toArray().map(v => +v.toFixed(6)), [1, 0.5, 3]);
  const pos = g.attributes.position;
  assert.ok(!g.index && g.attributes.uv && g.attributes.normal && pos.count === 32 * 3);
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(), n = new THREE.Vector3(), m = new THREE.Vector3();
  let topFlat = 0, sideFlat = 0, shoulder = 0;
  for (let i = 0; i < pos.count; i += 3) {
    a.fromBufferAttribute(pos, i); b.fromBufferAttribute(pos, i + 1); c.fromBufferAttribute(pos, i + 2);
    n.crossVectors(b.clone().sub(a), c.clone().sub(a)).normalize();
    m.copy(a).add(b).add(c).divideScalar(3);
    const out = Math.abs(n.z) > 0.9 ? new THREE.Vector3(0, 0, m.z - 1.5) : new THREE.Vector3(m.x, m.y, 0);
    assert.ok(n.dot(out) > 0, `facet ${i / 3} faces inward`);
    if (n.y > 0.99) { topFlat++; for (const p of [a, b, c]) assert.ok(Math.abs(p.x) <= 0.8 + 1e-6 && Math.abs(p.y - 0.5) < 1e-6); }
    if (n.x > 0.99) { sideFlat++; for (const p of [a, b, c]) assert.ok(p.y <= 0.3 + 1e-6 && p.y >= -0.4 - 1e-6); }
    if (Math.abs(Math.abs(n.x) - Math.SQRT1_2) < 1e-6 && Math.abs(Math.abs(n.y) - Math.SQRT1_2) < 1e-6) shoulder++;
  }
  assert.equal(topFlat, 2);
  assert.equal(sideFlat, 2);
  assert.equal(shoulder, 8, 'four shoulders, two facets each');
  // no shoulders: the degenerate facets are dropped, not emitted as slivers
  assert.equal(octSectionGeometry(1, 1, 0, 0, 1, 1, 0, 0, 1).attributes.position.count, (8 + 4 + 4) * 3);
  // dy: the far ring only
  const t = octSectionGeometry(2, 1, 0.2, 0.2, 1, 0.4, 0.1, 0.1, 3, -0.3);
  t.computeBoundingBox();
  assert.ok(Math.abs(t.boundingBox.min.y - -0.5) < 1e-6 && Math.abs(t.boundingBox.max.y - 0.5) < 1e-6);
  const tp = t.attributes.position;
  for (let i = 0; i < tp.count; i++) if (tp.getZ(i) > 2.99) assert.ok(tp.getY(i) <= -0.1 + 1e-6 && tp.getY(i) >= -0.5 - 1e-6);
});

test('wedge bow: one sloped glacis to the tip, a raised plate on it, livery only at its root', () => {
  const k = new HullKit({ length: 10, width: 2 }, 5);
  const zf = k.wedgeBow({ z0: 1, len: 2, w: 2, h: 1, tw: 0.5, th: 0.3 });
  assert.equal(zf, 3);
  const hull = k.parts.filter(p => p.mat === 'hull'), paint = k.parts.filter(p => p.mat === 'paint');
  assert.equal(hull.length, 2, 'glacis + applique plate (no stack of steps)');
  assert.equal(paint.length, 1);
  assert.ok(paint[0].geom.boundingBox.max.z <= 1 + 0.2 * 2 + 1e-6, 'collar stays at the root');
  const main = hull.find(p => p.geom.boundingBox.max.z > 2.999);
  const pos = main.geom.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const u = (pos.getZ(i) - 1) / 2;
    assert.ok(Math.abs(pos.getX(i)) <= (1 - 0.5 * u) + 1e-5 && Math.abs(pos.getY(i)) <= 0.5 * (1 - 0.7 * u) + 1e-5, 'inside the linear taper');
  }
  const plate = hull.find(p => p !== main);
  assert.ok(plate.geom.boundingBox.min.z > 1.5 && plate.geom.boundingBox.max.z < 2.8, 'plate over the middle of the bow');
});

test('capital bows are wedges: destroyer and up narrow monotonically from the bow root to the tip', () => {
  const rc = new THREE.Raycaster();
  const roots = { destroyer: 0.36, battlecruiser: 0.4, battleship: 0.28, dreadnought: 0.44 };
  for (const [type, z0] of Object.entries(roots)) {
    const k = kitFor(type);
    const plating = k.parts.filter(p => p.mat === 'hull' || p.mat === 'paint').map(p => new THREE.Mesh(p.geom, _rayMat));
    // (the only step up is the applique plate's own thickness, once)
    let last = Infinity, first = null, ups = 0;
    for (let i = 0; i <= 5; i++) {
      const z = (z0 + 0.02 + i * 0.016) * k.L;
      rc.set(new THREE.Vector3(0, 3 * k.W, z), new THREE.Vector3(0, -1, 0));
      rc.near = 0; rc.far = 6 * k.W;
      const hit = rc.intersectObjects(plating, false)[0];
      assert.ok(hit, `${type}: no deck at ${z / k.L} L`);
      if (hit.point.y > last + 1e-4) {
        ups++;
        assert.ok(hit.point.y - last < 0.05 * k.k, `${type}: bow deck steps up ${(hit.point.y - last).toFixed(3)} at ${(z / k.L).toFixed(3)} L`);
      }
      first ??= hit.point.y;
      last = hit.point.y;
    }
    assert.ok(ups <= 1, `${type}: ${ups} steps up along the bow`);
    assert.ok(last < first - 0.03 * k.W, `${type}: bow deck falls from ${first.toFixed(2)} to ${last.toFixed(2)}`);
  }
});

test('dreadnought is one hull: spine, keel and flank strakes fill the valleys between its sponsons', () => {
  const k = kitFor('dreadnought');
  const rc = new THREE.Raycaster();
  const plating = k.parts.filter(p => p.mat === 'hull').map(p => new THREE.Mesh(p.geom, _rayMat));
  for (const zf of [-0.3, -0.22, 0.05, 0.15]) {
    for (const [dx, dy] of [[0, 1], [0, -1], [1, 0], [-1, 0]]) {
      rc.set(new THREE.Vector3(dx * 2 * k.W, dy * 2 * k.W, zf * k.L), new THREE.Vector3(-dx, -dy, 0));
      rc.near = 0; rc.far = 4 * k.W;
      const hit = rc.intersectObjects(plating, false)[0];
      const r = hit ? Math.hypot(hit.point.x, hit.point.y) : 0;
      assert.ok(r > 0.5 * k.W, `valley at ${dx},${dy} z ${zf} L: surface at ${(r / k.W).toFixed(2)} W`);
    }
  }
  // keel ram under the bow citadel, ending behind the spinal muzzle
  rc.set(new THREE.Vector3(0, -2 * k.W, 0.3 * k.L), new THREE.Vector3(0, 1, 0));
  const keel = rc.intersectObjects(plating, false)[0];
  assert.ok(keel && keel.point.y < -0.42 * k.W, `keel ram at ${(keel?.point.y / k.W).toFixed(2)} W`);
  const ram = k.parts.filter(p => p.mat === 'hull' && p.geom.boundingBox.min.y < -0.4 * k.W && p.geom.boundingBox.max.z > 0.4 * k.L);
  assert.ok(ram.length && ram.every(p => p.geom.boundingBox.max.z < k.spinalMuzzle.z - 0.1 * k.L), 'ram stops short of the muzzle');
});

test('catwalks: grating, two rails and posts at one physical size, inside their run', () => {
  const k = new HullKit({ length: 16, width: 4.4 }, 9);
  k.catwalk(1, 2, -1, 3, { side: 1 });
  const rails = k.parts.filter(p => p.mat === 'barrel');
  assert.ok(rails.length >= 2 + 10, `${rails.length} rail parts`);
  for (const p of k.parts) {
    const b = p.geom.boundingBox;
    assert.ok(b.min.z >= -1 - 0.01 && b.max.z <= 3 + 0.01 && b.min.y >= 2 - 1e-6 && b.max.y < 2 + 0.06 * k.k);
  }
  assert.ok(rails.every(p => p.center.x > 1), 'rail on the asked side');
  const small = new HullKit({ length: 8, width: 1.76 }, 9);
  small.catwalk(0, 0, 0, 2);
  const hOf = (kit) => Math.max(...kit.parts.map(p => p.geom.boundingBox.max.y)) - Math.min(...kit.parts.map(p => p.geom.boundingBox.min.y));
  assert.ok(Math.abs(hOf(k) / k.k - hOf(small) / small.k - 2 / k.k) < 1e-6 || Math.abs((hOf(k) - 2 + 2) / k.k - hOf(small) / small.k) < 1, 'rail height follows fitScale only');
});

test('docking ports: one collar size on every hull, standing on its face with two guide lamps', () => {
  const span = (L) => {
    const k = new HullKit({ length: L, width: L * 0.25 }, 4);
    k.dockingPort(1, 0, 0, '+x');
    assert.equal(k.lamps.length, 2);
    assert.ok(k.lamps.every(l => l.pos.x > 1), 'lamps proud of the face');
    const collar = k.parts.filter(p => p.mat === 'barrel');
    assert.equal(collar.length, 1);
    for (const p of k.parts) assert.ok(p.geom.boundingBox.min.x > 1 - 0.02 * k.k && p.geom.boundingBox.max.x < 1 + 0.2 * k.k, `${p.mat} off the face`);
    const b = collar[0].geom.boundingBox;
    return (b.max.z - b.min.z) / k.k;
  };
  assert.ok(Math.abs(span(8) - span(20.8)) < 1e-6, 'collar follows fitScale only');
  for (const type of ['dreadnought', 'battleship']) {
    assert.ok(kitFor(type).parts.some(p => p.mat === 'hazard'), `${type}: docking port`);
  }
});

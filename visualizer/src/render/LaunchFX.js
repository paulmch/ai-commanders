import * as THREE from 'three';
import { sampleTrack } from './WeaponTimeline.js';
import { RIBBON, FLASH, GLINT_TINT } from './WeaponShaders.js';
import { ENGINE } from './TorpedoRcs.js';
import { TORPEDO_R } from './TorpedoModel.js';
import { thrown } from './GunLooks.js';
import { random, coastOffset } from './Discharge.js';

/**
 * The launch as a small ballet, drawn over what the recording says the unit
 * does (LaunchSequence.js places it, TorpedoRcs.js turns it):
 *
 *   1. the cell lights up behind its opening hatch, then pushes the unit out
 *      in a burst of cold gas and frost - grey, sunlit, the one soft moment
 *   2. it drifts and turns on hard little plasma jets, its running lights
 *      blinking in turn down the salvo, the sun sliding along its flank
 *   3. the bell crackles, a star and a ring, and the torch snaps out; a thin
 *      violet trail hangs in the launcher's frame as it pulls away
 *
 * Pure functions of battle time and the round's seed; no state.
 */
const Y = new THREE.Vector3(0, 1, 0), X = new THREE.Vector3(1, 0, 0);
const _o = new THREE.Vector3(), _ej = new THREE.Vector3(), _u = new THREE.Vector3(), _v = new THREE.Vector3();
const _p = new THREE.Vector3(), _q = new THREE.Vector3(), _w = new THREE.Vector3(), _h = new THREE.Vector3();
const _quat = new THREE.Quaternion(), _still = new THREE.Vector3();
const smoothstep = THREE.MathUtils.smoothstep;

/** The cell lamps come on as the hatch cracks (HullRigs opens it from 2.5 s before). */
export const CELL_LEAD_S = 2.1;
/** Frost hangs around this long after the push. */
export const FROST_S = 2.6;
/** The bell crackles this long before the torch lights. */
export const SPARK_LEAD_S = 0.45;
/** The unit's running lights go dark this long after ignition. */
export const LAMPS_OFF_S = 5;
/** The trail is drawn while the unit is this close to its light-off (s), and is this old at its end. */
export const TRAIL_S = 16;
const TRAIL_LIFE_S = 3.4;

function frame(dir) {
  _u.crossVectors(Math.abs(dir.y) < 0.9 ? Y : X, dir).normalize();
  _v.crossVectors(dir, _u);
}
const radial = (phi, out) => out.copy(_u).multiplyScalar(Math.cos(phi)).addScaledVector(_v, Math.sin(phi));

/**
 * Where round `L` leaves its hull as drawn now: the cell or rail into _o, the
 * way out into _ej. The port's recorded body axes are forward, port, dorsal;
 * the kit uses port, dorsal, forward.
 */
function port(fx, L, ship, nose) {
  const [forward, side, dorsal] = L.ejectPos;
  _o.set(side, dorsal, forward).multiplyScalar(0.001 * fx.hullMag(ship)).applyQuaternion(ship.quaternion).add(ship.position);
  _ej.copy(nose);
  if (L.ejectDir) _ej.set(L.ejectDir[1], L.ejectDir[2], L.ejectDir[0]).applyQuaternion(ship.quaternion).normalize();
}

/** 0..1: how much of the launch detail the hull's size on screen can carry. */
function nearness(fx, ship) {
  return ship?.visible ? smoothstep((ship.userData.drawn?.length ?? 0) / fx.pixelAt(ship.position), 60, 160) : 0;
}

/** Running light of a unit at time t, 0..1: a quick double blink, each round of a salvo a beat behind the last. */
export function runningLight(t, tr) {
  if (!tr.launch?.state || !(t < (tr.ignitionAt ?? Infinity) + LAMPS_OFF_S)) return 0;
  const f = (((t - (tr.salvoIndex || 0) * 0.16) / 1.28) % 1 + 1) % 1 * 1.28;
  const blink = (a) => Math.max(0, 1 - Math.abs(f - a) / 0.055);
  return Math.max(blink(0.06), 0.8 * blink(0.24));
}

/** The lit cell, from the hatch cracking open until the well has gone dark. `age` < 0 before the push. */
export function drawCell(fx, m, age) {
  const L = m.track.launch, ship = fx.manager.ships.get(L.ship);
  const near = nearness(fx, ship), cell = ship?.userData.magazine;
  if (near <= 0 || cell?.kind !== 'cell' || ship.userData.dyingNow) return;
  const s = cell.entries[0].s * fx.shipK(ship);
  port(fx, L, ship, fx.dir);
  // (the hatch's place in hull_mounts is just above the seat of the well)
  _p.copy(_o).addScaledVector(_ej, -0.045 * s);
  const wake = smoothstep(age, -CELL_LEAD_S, -1.3);
  const flicker = age < -1.3 ? 0.65 + 0.35 * Math.sign(Math.sin(age * 61 + m.seed * 9)) : 1;   // tubes striking
  const level = age < 0 ? 0.85 * wake * flicker : 0.35 * smoothstep(FROST_S - age, 0, 1.6) + 2.1 * Math.exp(-age * 5);
  fx.flashes.add(_p, _ej, 0.33 * s, level * near, FLASH.WELL, m.seed);
  // It spills onto the raised hatch
  _p.addScaledVector(_ej, 0.35 * s);
  fx.offerPop(_p, (age < 0 ? 0.6 * wake : 5 * Math.exp(-age * 5)) * near, 1.6 * cell.entries[0].s * 3, fx.shipK(ship));
}

/** The push: gas out of the rim, torn vapour, frost that glitters as it tumbles. */
export function drawRelease(fx, m, age, dir) {
  const L = m.track.launch, ship = fx.manager.ships.get(L.ship);
  const near = nearness(fx, ship);
  if (near <= 0) return;
  port(fx, L, ship, dir);
  const uk = fx.torpK(m.track, m.time, _o), seed = m.seed;
  const rail = ship.userData.magazine?.kind === 'rack';
  const rim = 0.17 * uk;
  if (rail && age < 0.12) {
    // Clamps let go at both ends of the rail
    for (let z = -0.42; z < 1; z += 0.84) {
      _p.copy(_o).addScaledVector(dir, z * uk);
      fx.flashes.add(_p, _ej, 0.42 * uk, 1.5 * (1 - age / 0.12) * near, FLASH.GLINT, GLINT_TINT.sun);
    }
  }
  coastOffset(fx, L.ship, m.time, _o);
  frame(_ej);
  const jets = Math.ceil((rail ? 6 : 9) * fx.fxScale);
  for (let i = 0; i < jets; i++) {
    const life = 0.42 + 0.35 * random(seed, i * 4), f = age / life;
    if (f >= 1) continue;
    radial((i + random(seed, i * 4 + 1) * 0.7) * Math.PI * 2 / jets, _w);
    _p.copy(_o).addScaledVector(_w, rim);
    if (rail) _p.addScaledVector(dir, (i % 2 ? 0.42 : -0.42) * uk);
    _w.multiplyScalar(0.55 + 0.6 * random(seed, i * 4 + 2)).addScaledVector(_ej, rail ? 0.25 : 0.8).normalize();
    const len = uk * (0.35 + (1.0 + 0.9 * random(seed, i * 4 + 3)) * thrown(f));
    _p.addScaledVector(_w, 0.25 * f * len);
    _q.copy(_p).addScaledVector(_w, len);
    fx.ribbons.add(_p, _q, 0.27 * len, 1.15 * near, RIBBON.GAS, random(seed, i + 90), f, f);
  }
  // Two sheets of vapour roll off the mouth and tear
  if (age < 1.2) {
    const f = age / 1.2;
    for (let i = 0; i < 2; i++) {
      radial(Math.PI * (i + random(seed, 95)), _w).multiplyScalar(0.35).addScaledVector(_ej, 0.6);
      _p.copy(_o).addScaledVector(_w, uk * (0.2 + 1.7 * thrown(f, 2.2)));
      fx.flashes.add(_p, _ej, uk * (0.3 + 1.0 * thrown(f, 2.2)), 0.5 * (1 - f) * (1 - f) * smoothstep(age, 0, 0.05) * near,
        FLASH.VAPOUR + 0.97 * f, random(seed, 96 + i));
    }
  }
  const flakes = Math.ceil(34 * fx.fxScale);
  for (let i = 0; i < flakes; i++) {
    const life = FROST_S * (0.45 + 0.55 * random(seed, 100 + i * 6));
    if (age >= life) continue;
    const f = age / life;
    radial(random(seed, 101 + i * 6) * Math.PI * 2, _w).multiplyScalar(0.15 + 0.9 * random(seed, 102 + i * 6))
      .addScaledVector(_ej, 0.3 + 0.8 * random(seed, 103 + i * 6));
    const run = uk * (0.3 + 3.4 * random(seed, 104 + i * 6) * (1 - Math.exp(-1.5 * age)) + 0.25 * age);
    const spin = Math.sin(age * (7 + 9 * random(seed, 105 + i * 6)) + i);
    const blink = spin * spin * spin * spin;
    _p.copy(_o).addScaledVector(_w, run);
    radial(age * 5 + i, _h);
    _q.copy(_p).addScaledVector(_h, 0.034 * uk);
    fx.ribbons.add(_p, _q, 0.0045 * uk, (0.3 + 2.4 * blink) * (1 - f) * near, RIBBON.FROST, seed, 0.35 * f, 0.35 * f);
  }
}

/** Sun sliding along a turning cylinder: a hard glint where the mirror angle comes round. */
export function drawSunGlint(fx, tr, at, axis, scale, vis) {
  const sun = fx.manager.environment?.sunDir;
  if (!sun || vis <= 0) return;
  _h.copy(fx.manager.camera.position).sub(at).normalize().add(sun);
  if (_h.lengthSq() < 1e-4) return;
  _h.normalize();
  const lean = _h.dot(axis) / 0.055;
  if (Math.abs(lean) > 2.6 || shadowed(fx, tr, at, sun)) return;
  _w.copy(_h).addScaledVector(axis, -_h.dot(axis)).normalize();
  _p.copy(at).addScaledVector(_w, TORPEDO_R * scale).addScaledVector(axis, 0.15 * scale);
  fx.flashes.add(_p, axis, 0.42 * scale, 1.25 * Math.exp(-lean * lean) * vis, FLASH.GLINT, GLINT_TINT.sun);
}

/** The launcher's hull (a cylinder is close enough) stands between the unit and the sun. */
function shadowed(fx, tr, at, sun) {
  const ship = fx.manager.ships.get(tr.launch?.ship), size = ship?.userData.drawn;
  if (!ship?.visible || !size) return false;
  _quat.copy(ship.quaternion).invert();
  _p.copy(at).sub(ship.position).applyQuaternion(_quat);
  _q.copy(sun).applyQuaternion(_quat);
  const a = _q.x * _q.x + _q.y * _q.y, b = _p.x * _q.x + _p.y * _q.y;
  if (b >= 0 || a < 1e-6) return false;
  const t = -b / a, x = _p.x + _q.x * t, y = _p.y + _q.y * t, R = 0.42 * size.width;
  return x * x + y * y < R * R && Math.abs(_p.z + _q.z * t) < 0.5 * size.length;
}

/** The two running-light lenses, top and bottom. */
export function drawLamps(fx, tr, at, up, axis, scale, lamp, vis) {
  if (lamp * vis <= 0.02) return;
  const tint = tr.faction === 'beta' ? GLINT_TINT.beta : GLINT_TINT.alpha;
  for (let side = -1; side < 2; side += 2) {
    _p.copy(at).addScaledVector(axis, 0.345 * scale).addScaledVector(up, side * (TORPEDO_R + 0.025) * scale);
    fx.flashes.add(_p, axis, 0.3 * scale, 1.5 * lamp * vis, FLASH.GLINT, tint);
  }
}

/** The bell just before light-off: bolts hopping round the throat, a glint that grows. `lead` counts down to 0. */
export function drawCrackle(fx, tr, nozzle, axis, scale, lead, vis) {
  const u = 1 - lead / SPARK_LEAD_S, step = Math.floor(fx.time * 32);
  frame(axis);
  const n = Math.ceil(4 * fx.fxScale);
  for (let i = 0; i < n; i++) {
    const s = tr.seed + step * 0.0713 + i * 0.317;
    if (random(s, 0) > 0.3 + 0.6 * u) continue;
    const phi = random(s, 1) * Math.PI * 2;
    radial(phi, _w);
    _p.copy(nozzle).addScaledVector(axis, -0.12 * scale).addScaledVector(_w, ENGINE.exitRadius * 0.5 * scale);
    radial(phi + 2.4 * (random(s, 2) - 0.5), _w).addScaledVector(axis, 0.5 + 1.6 * random(s, 3)).normalize();
    _q.copy(nozzle).addScaledVector(_w, (0.14 + 0.26 * random(s, 4)) * scale);
    fx.ribbons.add(_p, _q, 0.3 * _p.distanceTo(_q), (0.5 + 0.7 * u) * vis, RIBBON.ARC, random(s, 5), 1, 1);
  }
  fx.flashes.add(nozzle, axis, (0.12 + 0.34 * u * u) * scale, 0.9 * u * vis, FLASH.GLINT, GLINT_TINT.plasma);
}

/** Light-off at the bell: a star, two rings blown down the exhaust, cold sparks. */
export function drawIgnition(fx, tr, nozzle, axis, scale, age, vis) {
  if (vis <= 0) return;
  const star = Math.exp(-age * 13);
  fx.flashes.add(nozzle, axis, (0.9 + 2.2 * age) * scale, 2.4 * star * vis, FLASH.GLINT, GLINT_TINT.plasma);
  for (let i = 0; i < 2; i++) {
    const f = (age - 0.03 - 0.06 * i) / (0.4 - 0.08 * i);
    if (f <= 0 || f >= 1) continue;
    const out = thrown(f), g = 1 - f;
    _p.copy(nozzle).addScaledVector(axis, (0.15 + (1.5 - 0.7 * i) * out) * scale);
    fx.flashes.add(_p, axis, (0.16 + (0.62 - 0.16 * i) * out) * scale / 0.76, 1.2 * g * Math.sqrt(g) * vis,
      FLASH.RING + 0.45 * f, random(tr.seed, 7 + i));
  }
  fx.sparks(nozzle, axis, _still, age, 0.42, 0.42 * scale, tr.seed + 0.7, Math.ceil(12 * fx.fxScale), 0.8 * vis, 2.4, RIBBON.FROST);
}

/**
 * Thin trail from light-off: the path it has burned, seen from the frame of
 * the ship it left (so a launcher moving sideways at km/s does not smear it),
 * drawn off the same stretched points as the unit itself.
 */
export function drawTrail(fx, tr, time, nozzle, scale, vis) {
  const since = time - tr.ignitionAt;
  if (!(since > 0.05) || since > TRAIL_S || vis <= 0) return;
  const track = fx.timeline.ships.get(tr.launch.ship);
  if (!track) return;
  if (!tr.driftVel) {
    if (!sampleTrack(track, tr.ignitionAt, fx.shipSample)) return;
    tr.driftVel = new THREE.Vector3().fromArray(fx.shipSample.vel).multiplyScalar(0.001);
  }
  const life = Math.min(TRAIL_LIFE_S, since), segments = fx.fxScale < 0.6 ? 6 : 12;
  const strength = 0.8 * vis * smoothstep(since, 0, 0.6) * smoothstep(TRAIL_S - since, 0, 5);
  _p.copy(nozzle);
  let prev = 0;
  for (let i = 1; i <= segments; i++) {
    // closer together near the unit, where the bend of the first turn shows
    const back = life * (i / segments) ** 1.5, t = time - back;
    fx.timeline.sample(tr, t, fx.history);
    fx.point(_q, fx.history);
    fx.torpPoint(tr, t, _q, fx.history);
    fx.noseAt(tr, t, fx.history, _w);
    _q.addScaledVector(_w, (ENGINE.pivot - ENGINE.bell) * scale).addScaledVector(tr.driftVel, back);
    fx.ribbons.add(_p, _q, 0.11 * scale, strength, RIBBON.TRAIL, tr.seed, prev / TRAIL_LIFE_S, back / TRAIL_LIFE_S);
    _p.copy(_q);
    prev = back;
  }
}

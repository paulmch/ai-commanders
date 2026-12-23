import * as THREE from 'three';
import { RIBBON, FLASH, GLINT_TINT, MOTOR_GLOW } from './WeaponShaders.js';
import { ENGINE } from './TorpedoRcs.js';
import { TORPEDO_R } from './TorpedoModel.js';
import { random } from './Discharge.js';

/**
 * What a point-defence laser does to a round besides blinding it, drawn from
 * the recorded events (docs/pass-5-recording-additions.md, "Laser faults on
 * torpedoes"):
 *
 *   misfire (`pd_torpedo_disabled`)  the burning electronics open motor and
 *     valves at random: a few hard spurts of the motor's own exhaust, out of
 *     whichever end or side pushes the round the way it was really thrown
 *   leak (`torpedo_tank_breach`)     the beam melts through the tank skin: the
 *     fuel behind it cooks off in a white-hot fan toward the laser, then the
 *     rest runs out cold, thinner and thinner
 *
 * Both jets leave the body opposite the recorded push and are fixed to the
 * body, so they sweep round with a tumbling round. In vacuum: straight fans and
 * streaks, no cloud that hangs behind. Pure functions of battle time and the
 * round's seed. Recordings without `push` show no jet.
 */
export const MISFIRE_MIN_S = 0.35, MISFIRE_MAX_S = 0.9;
/** The hottest part of a tank breach; the cold leak goes on for LEAK_S. */
export const COOKOFF_S = 0.7;
export const LEAK_S = 7;
/** Where a side jet leaves the body (body z, display units): guidance bay, middle of the tank. */
const BAY_Z = 0.46, TANK_Z = -0.25;
const FLAKE_S = 1.1;

const smoothstep = THREE.MathUtils.smoothstep;
const _dir = new THREE.Vector3(), _at = new THREE.Vector3(), _p = new THREE.Vector3(), _q = new THREE.Vector3();
const _side = new THREE.Vector3(), _up = new THREE.Vector3(), _quat = new THREE.Quaternion();

/** How long the motor misfires (s). */
export const misfireLength = size => MISFIRE_MIN_S + (MISFIRE_MAX_S - MISFIRE_MIN_S) * size;

/** Strength 0..1 of the misfiring motor: hard spurts with gaps, the last one weak. */
export function misfireLevel(age, size, seed) {
  const life = misfireLength(size);
  if (!(age >= 0) || age >= life) return 0;
  const n = 3 + Math.round(2 * size), slot = life / n, i = Math.floor(age / slot);
  const f = (age - i * slot) / slot, open = 0.45 + 0.4 * random(seed, 11 + i);
  if (f >= open) return 0;
  return smoothstep(f, 0, 0.1) * (1 - smoothstep(f, open - 0.16, open)) * (0.6 + 0.4 * random(seed, 21 + i)) * (1 - 0.45 * i / n);
}

/** Pressure left behind the hole, 0..1: most of it goes in the first second. */
export function leakLevel(age) {
  if (!(age >= 0) || age >= LEAK_S) return 0;
  return smoothstep(age, 0, 0.05) * (0.5 * Math.exp(-age * 2.2) + 0.5 * Math.exp(-age * 0.42)) * (1 - smoothstep(age, LEAK_S - 2, LEAK_S));
}

/** Body-frame direction and origin (unscaled display units) of the jet that gave `push`. */
export function jetPlace(push, bodyQ, tank) {
  const dir = new THREE.Vector3().fromArray(push).negate().normalize().applyQuaternion(_quat.copy(bodyQ).invert());
  const at = new THREE.Vector3();
  if (!tank && dir.z < -0.6) at.set(0, 0, ENGINE.pivot - ENGINE.bell);        // out of the bell
  else if (!tank && dir.z > 0.8) at.set(0, 0, 1.0);                           // out of the nose
  else {
    at.set(dir.x, dir.y, 0);
    if (at.lengthSq() < 1e-6) at.set(1, 0, 0);
    at.normalize().multiplyScalar(TORPEDO_R).setZ(tank ? TANK_Z : BAY_Z);
  }
  return { dir, at };
}

/** The jet in the body frame it left in, worked out once from the attitude at the event. */
function placed(fx, tr, fault, tank) {
  if (!fault.jet) {
    fx.timeline.sample(tr, fault.t, fx.probe);
    fx.noseAt(tr, fault.t, fx.probe, _dir);
    fault.jet = jetPlace(fault.push, fx.bodyRotation(tr, fault.t, _dir), tank);
  }
  return fault.jet;
}

/**
 * `at` is the round's centre, `nose` its axis before any tumble, `scale` its
 * draw scale, `opacity` the fade of a missed round. Leaves fx.bodyQ changed.
 */
export function drawFaults(fx, tr, time, at, nose, scale, bodyPx, opacity) {
  const { misfire, leak } = tr;
  if (misfire && time >= misfire.t && time < misfire.t + misfireLength(misfire.size)) {
    const jet = placed(fx, tr, misfire, false);
    const level = misfireLevel(time - misfire.t, misfire.size, tr.seed);
    if (level > 0) {
      out(fx, tr, time, at, nose, scale, jet);
      const size = 0.45 + 0.55 * misfire.size;
      fx.motorFan(_at, _dir, ENGINE.exitRadius * (jet.at.z < 0 ? 1 : 0.6), 6.5 * size * (0.4 + 0.6 * level), 1.15 * level * opacity, tr.seed + 0.41, scale, 2.6);
    }
  }
  if (leak && time >= leak.t && time < leak.t + LEAK_S + FLAKE_S) drawLeak(fx, tr, time, at, nose, scale, smoothstep(bodyPx, 5, 16) * opacity, opacity);
}

/** World origin (_at) and direction (_dir) of a jet fixed to the body at `time`. */
function out(fx, tr, time, at, nose, scale, jet) {
  const q = fx.bodyRotation(tr, time, nose);
  _dir.copy(jet.dir).applyQuaternion(q);
  _at.copy(jet.at).multiplyScalar(scale).applyQuaternion(q).add(at);
}

function drawLeak(fx, tr, time, at, nose, scale, near, opacity) {
  const leak = tr.leak, age = time - leak.t, seed = tr.seed + 0.23;
  const jet = placed(fx, tr, leak, true);
  const level = leakLevel(age), size = 0.5 + 0.5 * leak.size;
  out(fx, tr, time, at, nose, scale, jet);
  // Cook-off: what sat behind the hole burns through it at once
  const hot = age < COOKOFF_S ? smoothstep(age, 0, 0.04) * (1 - smoothstep(age, 0.12, COOKOFF_S)) : 0;
  if (hot > 0) fx.motorFan(_at, _dir, 0.05, 5 * size * (0.35 + 0.65 * hot), 1.2 * hot * opacity, seed, scale, 2.8);
  if (near <= 0.01) return;
  // The torn edge, white hot and cooling
  fx.flashes.add(_at, _dir, (0.10 + 0.16 * hot) * scale, 1.5 * Math.exp(-age * 1.3) * near, FLASH.GLOW, MOTOR_GLOW);
  if (level > 0.01) {
    // Cold fuel in sunlight: a needle and a few streaks that spread from it
    _side.set(0, 0, 1).applyQuaternion(fx.bodyQ);
    _up.crossVectors(_dir, _side).normalize();
    _side.crossVectors(_up, _dir).normalize();
    const streaks = Math.max(2, Math.ceil(5 * fx.fxScale));
    for (let i = 0; i < streaks; i++) {
      const a = (i + random(seed, 30 + i)) * Math.PI * 2 / streaks, lean = i ? 0.1 + 0.24 * random(seed, 40 + i) : 0;
      const flutter = 0.82 + 0.18 * Math.sin(age * (17 + 9 * random(seed, 50 + i)) + i * 2.1);
      const len = scale * size * (i ? 1.6 + 1.5 * random(seed, 60 + i) : 3.6) * Math.sqrt(level) * flutter;
      _q.copy(_dir).addScaledVector(_side, lean * Math.cos(a)).addScaledVector(_up, lean * Math.sin(a)).normalize();
      _q.multiplyScalar(len).add(_at);
      fx.ribbons.add(_at, _q, (i ? 0.2 : 0.15) * len, 2.4 * Math.min(1, 0.25 + level) * near, RIBBON.GAS, random(seed, 70 + i), 0.06, 0.06);
    }
  }
  // Frozen fuel thrown off with it: every flake flies straight on from where the hole pointed when it left
  const flakes = Math.ceil(30 * fx.fxScale);
  for (let i = 0; i < flakes; i++) {
    const u = random(seed, 100 + i * 5), born = leak.t + (LEAK_S - 1) * u * u * u, gone = time - born;
    const life = FLAKE_S * (0.5 + 0.5 * random(seed, 101 + i * 5));
    if (gone < 0 || gone >= life) continue;
    out(fx, tr, born, at, nose, scale, jet);
    _p.set(random(seed, 102 + i * 5) - 0.5, random(seed, 103 + i * 5) - 0.5, random(seed, 104 + i * 5) - 0.5);
    _dir.addScaledVector(_p, 0.55).normalize();
    _p.copy(_at).addScaledVector(_dir, scale * gone * (4 + 5 * random(seed, 104 + i * 5)));
    _q.copy(_p).addScaledVector(_dir, 0.09 * scale);
    fx.ribbons.add(_p, _q, 0.006 * scale, 2.2 * (1 - gone / life) * near, RIBBON.FROST, random(seed, 101 + i * 5), 0.3 * gone / life, 0.3 * gone / life);
  }
  if (age < 0.25) {
    out(fx, tr, time, at, nose, scale, jet);
    fx.flashes.add(_at, _dir, (0.7 + 2 * age) * scale, 1.8 * (1 - age / 0.25) * near, FLASH.GLINT, GLINT_TINT.sun);
  }
}

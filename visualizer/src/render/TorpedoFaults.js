import * as THREE from 'three';
import { RIBBON, FLASH, GLINT_TINT, MOTOR_GLOW } from './WeaponShaders.js';
import { FAN } from './MotorPlume.js';
import { JET_COUNT } from './TorpedoRcs.js';
import { KIT_M, facePlace, pressureAt, sputter } from './TorpedoBody.js';
import { random } from './Discharge.js';

/**
 * What comes out of a broken torpedo, drawn from its recorded state
 * (TorpedoBody.js):
 *
 *   stuck thrusters  the valves of a blind round that never close again
 *   leak             cold hydrogen out of the hole in the tank, as strong as the
 *                    pressure behind it; a hole in the tank's front dome vents
 *                    through the wrecked nose
 *   burnt through    a short spray of molten skin where a beam breaks in
 *   burst            the fuel goes up: a hard flash and fast fragments
 *   breakup          it spun itself apart: a puff of the last fuel, a few shards
 *
 * In vacuum: gas flies apart in straight lines and is gone, fragments never
 * slow down, nothing billows or hangs behind. Everything is a pure function of
 * battle time and the round's seed. Sizes are kit units (`k` scene km per
 * unit), fixed to the body as it is posed in fx.bodyQ.
 */
export const BURST_S = 1.1;
export const SPRAY_S = 0.42;
/** The rear half of a broken round is drawn this long (it leaves at some 150 m/s). */
export const REAR_S = 4;
const FLAKE_S = 0.4;

const smoothstep = THREE.MathUtils.smoothstep;
const _dir = new THREE.Vector3(), _at = new THREE.Vector3(), _p = new THREE.Vector3(), _q = new THREE.Vector3();
const _none = new THREE.Vector3();

/** Strength 0..1 of a leak at tank pressure p (the flow falls with the pressure, the picture with its square root). */
export const leakLevel = p => p > 0.004 ? Math.sqrt(Math.min(1, p)) : 0;

/** Size of a round's explosion against that of one ton of fuel. */
export const burstSize = fuelKg => Math.cbrt(Math.max(0, fuelKg) / 1000);

function scatter(out, seed, n) {
  const z = random(seed, n) * 2 - 1, a = random(seed, n + 1) * Math.PI * 2, r = Math.sqrt(1 - z * z);
  return out.set(r * Math.cos(a), r * Math.sin(a), z);
}

/** Every open leak of the round centred at `at`. `near` fades what only reads close by. */
export function drawLeaks(fx, tr, time, at, k, near, opacity) {
  for (let i = 0; i < tr.body.leaks.length; i++) {
    const leak = tr.body.leaks[i], age = time - leak.t;
    if (age < 0) continue;
    const p = pressureAt(tr.body, time), level = leakLevel(p) * smoothstep(age, 0, 0.04);
    if (level <= 0) continue;
    const seed = tr.seed + 0.23 + i * 0.37, neck = Math.max(0.016, leak.radius / KIT_M);
    _dir.copy(leak.normal).applyQuaternion(fx.bodyQ);
    _at.copy(leak.at).multiplyScalar(k).applyQuaternion(fx.bodyQ).add(at);
    // Free expansion opens it wide; what is left behind the hole sets how far it is seen
    const length = (1.1 + 16 * neck + 2.2 * p) * level, radius = neck + length * FAN * 0.7;
    fx.plumes.add(_at, _dir, length * k, neck * k, radius * k, -0.85 * level * near * opacity, seed);
    // Ice thrown out with it, straight and fast
    const flakes = Math.ceil(16 * fx.fxScale * level);
    for (let n = 0; n < flakes; n++) {
      const life = FLAKE_S * (0.4 + 0.6 * random(seed, n * 4)), f = (time / life + random(seed, n * 4 + 1)) % 1;
      scatter(_p, seed + Math.floor(time / life + random(seed, n * 4 + 1)) * 0.0137, n * 4 + 2).multiplyScalar(0.45).add(_dir).normalize();
      _q.copy(_at).addScaledVector(_p, length * (0.1 + 1.3 * f) * k);
      _p.multiplyScalar(0.05 * k).add(_q);
      fx.ribbons.add(_q, _p, 0.004 * k, 0.9 * level * (1 - f) * near * opacity, RIBBON.FROST, random(seed, n), 0.4 * f, 0.4 * f);
    }
  }
}

/** Thrusters that no valve closes any more: they burn without a break until the pressure is gone. */
export function drawStuckThrusters(fx, tr, time, vis, k) {
  const s = tr.body.stuck;
  if (!s || time < s.from || time >= s.to) return;
  const level = 0.8 * sputter(pressureAt(tr.body, time), time, tr.seed + 0.6);
  _dir.copy(s.push).applyQuaternion(fx.bodyQ);
  const lv = fx.thrusterLevels(_dir, _none);
  for (let j = 0; j < JET_COUNT; j++) {
    if (j < 4 ? s.aft : s.fore) fx.thrusterJet(tr, j, lv[j] * level, 1, vis, k);
  }
}

/** A beam breaks through the skin: melted metal flies back out of the hole. fx.bodyQ holds the round's attitude. */
export function drawSpray(fx, m, age, at, velocity, k) {
  if (age >= SPRAY_S) return;
  const { normal, at: spot } = facePlace(m.section, m.face);
  _dir.copy(normal).applyQuaternion(fx.bodyQ);
  _at.copy(spot).multiplyScalar(k).applyQuaternion(fx.bodyQ).add(at);
  const left = 1 - age / SPRAY_S;
  fx.flashes.add(_at, _dir, (0.16 + 0.5 * age) * k, 1.5 * left * left, FLASH.HIT, m.seed);
  fx.sparks(_at, _dir, velocity, age, SPRAY_S, 0.55 * k, m.seed, 26, 1.1 * left, 1.6);
}

/**
 * The fuel goes up. A flash of a few hundredths of a second, a shell of hot gas
 * that thins out as fast as it opens, and the round in pieces: many small fast
 * ones, a few heavy slow ones. `at` is where the round would be by now, `pixel`
 * the size of a pixel there.
 */
export function drawBurst(fx, m, age, at, k, pixel) {
  if (age >= BURST_S) return;
  const size = burstSize(m.fuelKg), seed = m.seed + 0.51;
  const R = Math.max(5 * size * k, 3 * Math.sqrt(size) * pixel);
  _dir.set(0, 0, 1);
  if (size > 0) {
    fx.flashes.add(at, _dir, R * (0.9 + 6 * age), 3 * Math.exp(-age * 34), FLASH.FLASH, seed);
    const f = age / 0.26;
    if (f < 1) {
      const thin = (1 - f) ** 3;
      fx.flashes.add(at, _dir, R * (0.6 + 1.9 * f), 0.75 * thin, FLASH.GLOW, MOTOR_GLOW);
      fx.flashes.add(at, _dir, R * (0.5 + 1.6 * f), 0.55 * thin, FLASH.PLASMA + 0.2 + 0.75 * f, random(seed, 3));
    }
  }
  const count = Math.ceil((m.shards ?? 26 + 34 * Math.min(1, size)) * fx.fxScale), quick = 0.35 + 0.65 * Math.min(1.4, size);
  for (let i = 0; i < count; i++) {
    const heavy = i % 7 === 0, life = BURST_S * (heavy ? 1 : 0.35 + 0.5 * random(seed, i * 6));
    if (age >= life) continue;
    scatter(_p, seed, i * 6 + 1);
    // Straight lines at constant speed (kit units a second)
    const speed = quick * (heavy ? 5 + 9 * random(seed, i * 6 + 3) : 16 * Math.pow(9, random(seed, i * 6 + 3)));
    const left = 1 - age / life, f = 1 - left;
    _at.copy(at).addScaledVector(_p, speed * age * k);
    _q.copy(_at).addScaledVector(_p, -Math.min(speed * age, speed * 0.016 + 0.08) * k);
    const tumble = heavy ? 0.65 + 0.35 * Math.sin(age * (22 + 30 * random(seed, i * 6 + 4)) + i) : 1;
    fx.ribbons.add(_at, _q, (heavy ? 0.032 : 0.014) * k, 1.7 * tumble * Math.sqrt(left), i % 5 === 3 ? RIBBON.FROST : RIBBON.SPARK, random(seed, i), 0.75 * f, 0.75 * f);
  }
  if (size > 0) fx.flashes.add(at, _dir, Math.max(0.5 * R, 2 * pixel), 1.4 * Math.exp(-age * 16), FLASH.GLINT, GLINT_TINT.sun);
}

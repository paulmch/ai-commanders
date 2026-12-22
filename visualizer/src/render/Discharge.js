import * as THREE from 'three';
import { sampleTrack } from './WeaponTimeline.js';
import { RIBBON, FLASH } from './WeaponShaders.js';
import { MUZZLE_LOOK, coilCharge, barrelHeat, muzzleCharge, muzzlePop, plasmaPuff } from './GunLooks.js';
import { recoil } from './HullRigs.js';

/**
 * A plasma-driven gun charging and firing (GunLooks.js has the idea and the
 * numbers). Projectiles works out where the bore is; these functions only add
 * instances to its shared batches, so a broadside costs no extra draws.
 *
 * Everything is a pure function of the shot's age and seed: a paused frame
 * holds its cloud and a seek finds it again.
 */
const Y = new THREE.Vector3(0, 1, 0), X = new THREE.Vector3(1, 0, 0);
const _p = new THREE.Vector3(), _q = new THREE.Vector3(), _r = new THREE.Vector3(), _s = new THREE.Vector3();
const _u = new THREE.Vector3(), _v = new THREE.Vector3(), _w = new THREE.Vector3(), _still = new THREE.Vector3();
const _gas = {};

/** Hash of (seed, n) in 0..1. */
export const random = (seed, n) => { const x = Math.sin(seed * 127.1 + n * 311.7) * 43758.5453; return x - Math.floor(x); };

/** Two unit axes square to `dir`, into _u and _v. */
function frame(dir) {
  _u.crossVectors(Math.abs(dir.y) < 0.9 ? Y : X, dir).normalize();
  _v.crossVectors(dir, _u);
}
/** out = the unit radial at angle `phi` round the current frame. */
const radial = (phi, out) => out.copy(_u).multiplyScalar(Math.cos(phi)).addScaledVector(_v, Math.sin(phi));

/**
 * Add to `out` how far a thing that coasts on from ship `id`'s velocity at
 * time t0 has fallen behind (or run ahead of) that ship by now. A burning
 * ship sweeps away from what it threw off.
 */
export function coastOffset(fx, id, t0, out) {
  const track = fx.timeline.ships.get(id);
  if (!track || !sampleTrack(track, t0, fx.shipSample) || !sampleTrack(track, fx.time, fx.history)) return out;
  const p = fx.shipSample.pos, v = fx.shipSample.vel, h = fx.history.pos, age = fx.time - t0;
  out.x += (p[0] + v[0] * age - h[0]) * 0.001;
  out.y += (p[1] + v[1] * age - h[1]) * 0.001;
  out.z += (p[2] + v[2] * age - h[2]) * 0.001;
  return out;
}

/**
 * The barrel itself, from the build-up to the cooling metal. `at` is the
 * bore, `dir` the way it points, `k` the hull's draw scale. The band
 * brightness goes to the mesh (Coilgun.js); the field around it is drawn here.
 */
export function drawCharge(fx, coils, at, dir, age, cls, k, seed) {
  const look = MUZZLE_LOOK[cls] || MUZZLE_LOOK[0];
  const { drive, after, radius, offsets } = coils;
  coilCharge(age, look.charge, drive);
  if (after) after.set(barrelHeat(age, cls), look.kick * radius * recoil(age));
  fx.charged.push(coils);
  if (age >= 0) return;
  // Soft spill in the existing flash batch, even with mobile bloom off.
  // Cap the pixel floor in barrel radii so distant salvos fade away.
  const r = radius * k, pixel = fx.pixelAt(at);
  const halo = Math.min(9 * r, Math.max(2.6 * r, pixel * 6));
  const gain = 0.42 + 1.1 * Math.min(1, pixel * 3 / r);
  for (let i = 0; i < offsets.length; i++) {
    const power = drive.getComponent(i);
    if (power < 0.02) continue;
    _p.copy(at).addScaledVector(dir, offsets[i] * k);
    fx.flashes.add(_p, dir, halo, gain * power, FLASH.COIL, Math.min(0.98, power));
  }
  if (drive.w > 0) fx.flashes.add(at, dir, halo, 0.8 * gain * drive.w, FLASH.COIL, Math.min(0.98, drive.w));
  // The plasma reaches the crown: the bore fills with light just before release
  const u = muzzleCharge(age, 1.6 * look.ionize);
  if (u > 0) {
    _p.copy(at).addScaledVector(dir, -0.35 * r * (1 - u));
    fx.flashes.add(_p, dir, r * (0.8 + 0.5 * u), 0.75 * u * u, FLASH.PLASMA + 0.45 - 0.2 * u, seed);
  }
}

/** The shot: `age` runs from -look.ionize to the last wisp of the cloud. */
export function drawDischarge(fx, m, ship, at, dir, age, cls, k, bore) {
  const look = MUZZLE_LOOK[cls] || MUZZLE_LOOK[0], seed = m.seed;
  // Sized to the hull: what fits a dreadnought would swallow a frigate.
  const hullK = THREE.MathUtils.clamp((ship.userData.size?.width || 5.6) / 5.6, 0.4, 1);
  const size = look.size * hullK * k;
  // At arm's length keep it tight enough to see the barrel run back.
  const cam = fx.manager.camera;
  const share = 0.5 * size * cam.projectionMatrix.elements[5] / Math.max(cam.near, cam.position.distanceTo(at));
  const macro = THREE.MathUtils.smoothstep(share, 0.085, 0.32);
  const S = size * (1 - 0.3 * macro);
  if (age < 0) {
    fx.offerPop(at, 0.05 * muzzleCharge(age, look.ionize) * look.light, look.reach * 0.75 * hullK, k);
    return;
  }
  const px = fx.pixelAt(at);
  // Fine structure only where there are pixels to show it
  const near = THREE.MathUtils.smoothstep(S / px, 3, 9);
  const rb = Math.max(bore * k, 0.05 * S);

  // White-hot at the crown for a few frames; at fleet range this is the whole shot
  const pop = 1 - age / (0.5 * look.jetLife + 0.05);
  if (pop > 0) {
    _p.copy(at).addScaledVector(dir, 0.12 * S);
    fx.flashes.add(_p, dir, Math.max(S * (0.34 + 2.2 * age), px * (3 + 1.2 * cls)), (1.6 - 0.95 * macro) * pop * pop, FLASH.PLASMA + 0.25 * (1 - pop), seed);
  }
  // The jet behind the slug: out to its full length within three frames
  if (age < look.jetLife) {
    const f = age / look.jetLife, run = Math.min(1, 0.45 + age / 0.09);
    _q.copy(at).addScaledVector(dir, S * look.jet * run);
    fx.ribbons.add(at, _q, Math.max(S * 0.36 * run, rb), 1.0, RIBBON.JET, seed, f, f);
  }
  // The cloud goes on shining on the hull after the flash
  const ember = 0.07 * Math.max(0, 1 - age / look.cloudLife) ** 3;
  fx.offerPop(at, Math.max(muzzlePop(age, 0.3), ember) * look.light * (1 - 0.6 * macro), look.reach * hullK, k);
  if (near <= 0) return;

  // Everything else is thrown clear and coasts on as the ship moves away
  const free = coastOffset(fx, m.ship, m.time, _s.copy(at));
  frame(dir);
  // A weak device draws every other body, a little brighter
  const step = fx.fxScale < 0.6 ? 2 : 1, gain = (step > 1 ? 0.95 : 0.70) * near * (1 - 0.68 * macro);
  for (let i = 0; i < look.puffs; i += step) {
    plasmaPuff((i + 0.8 * random(seed, i)) / look.puffs, age, look, _gas);
    if (_gas.gain <= 0) continue;
    radial(i * 2.4 + 6.28 * seed + random(seed, 20 + i), _w);
    _w.multiplyScalar(0.05 + 0.22 * random(seed, 40 + i)).add(dir);
    _p.copy(free).addScaledVector(_w, S * _gas.along);
    fx.flashes.add(_p, _w, S * _gas.radius, gain * _gas.gain, FLASH.PLASMA + _gas.cool, random(seed, 60 + i));
  }
  // Muzzle brake: the same gas out of the sides, shorter and sooner gone
  _r.copy(at).addScaledVector(dir, -1.6 * rb);
  free.sub(at).add(_r);
  const ventLife = 0.8 * look.jetLife;
  for (let i = 0; i < look.vents; i++) {
    radial(i * Math.PI / (look.vents / 2), _w).addScaledVector(dir, 0.38).normalize();
    if (age < ventLife) {
      const f = age / ventLife;
      _q.copy(_r).addScaledVector(_w, S * 0.9 * Math.min(1, 0.4 + age / 0.08));
      fx.ribbons.add(_r, _q, S * 0.55, 0.75 * near, RIBBON.JET, 2 + random(seed, 80 + i), f, f);
    }
    if (step > 1 && i % 2) continue;
    plasmaPuff(0.30 + 0.25 * random(seed, 84 + i), age * 1.25, look, _gas);
    _p.copy(free).addScaledVector(_w, 0.55 * S * _gas.along);
    fx.flashes.add(_p, _w, 0.55 * S * _gas.radius, 0.8 * gain * _gas.gain, FLASH.PLASMA + _gas.cool, random(seed, 88 + i));
  }
  fx.sparks(at, dir, _still, age, 0.34 + 0.08 * cls, S * 0.62, seed + 0.31, Math.ceil(look.sparks * fx.fxScale), 0.7 * near, 3.4, RIBBON.FROST);
}

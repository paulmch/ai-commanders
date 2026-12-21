import * as THREE from 'three';
import { sampleTrack } from './WeaponTimeline.js';
import { RIBBON, FLASH, GLINT_TINT } from './WeaponShaders.js';
import { MUZZLE_LOOK, coilCharge, barrelHeat, muzzleCharge, muzzlePop, thrown } from './GunLooks.js';
import { recoil } from './HullRigs.js';

/**
 * What a magnetic cannon looks like as it charges and fires. Projectiles
 * works out where the bore is; these functions only add instances to its
 * shared batches, so a broadside costs no extra draws.
 *
 * Everything is a pure function of the shot's age and seed. Bolts hop to a
 * new path HOPS times a second of BATTLE time: the hop index is part of
 * their seed, so a paused frame holds its bolts and a seek finds them again.
 */
const HOPS = 30;
const Y = new THREE.Vector3(0, 1, 0), X = new THREE.Vector3(1, 0, 0);
const _p = new THREE.Vector3(), _q = new THREE.Vector3(), _r = new THREE.Vector3(), _s = new THREE.Vector3();
const _u = new THREE.Vector3(), _v = new THREE.Vector3(), _w = new THREE.Vector3(), _still = new THREE.Vector3();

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
  const near = THREE.MathUtils.smoothstep(r / pixel, 1.2, 3);
  if (near <= 0) return;
  frame(dir);
  // Field bolts crawl along the jacket from sleeve to sleeve
  const step = Math.floor(fx.time * HOPS * 0.8);
  const bolts = Math.ceil(look.field * fx.fxScale);
  for (let i = 0; i < bolts; i++) {
    const s = seed + step * 0.0371, j = i % 3;
    const power = Math.min(drive.getComponent(j), drive.getComponent(j + 1));
    if (power < 0.1 || random(s, i * 5) < 0.35) continue;
    const phi = random(s, i * 5 + 1) * Math.PI * 2, z0 = offsets[j], z1 = offsets[j + 1] ?? 0;
    radial(phi, _w);
    _p.copy(at).addScaledVector(dir, z0 * k).addScaledVector(_w, 1.12 * r);
    radial(phi + 1.5 * (random(s, i * 5 + 2) - 0.5), _w);
    _q.copy(at).addScaledVector(dir, z1 * k).addScaledVector(_w, 1.12 * r);
    fx.ribbons.add(_p, _q, 0.6 * r, 1.0 * Math.min(1, power * 1.6) * near, RIBBON.ARC, random(s, i * 5 + 3), 0, 0);
  }
  // The surge: one ring runs up the barrel and reaches the crown at release
  const run = 1 + age / (0.3 * look.charge);
  if (run > 0) {
    _p.copy(at).addScaledVector(dir, offsets[0] * k * (1 - run * run));
    fx.flashes.add(_p, dir, (2.7 - 0.5 * run) * r, 0.9 * run * near, FLASH.RING, seed);
  }
  // Light gathers in the bore, drawn in from all round the crown
  const u = muzzleCharge(age, 1.6 * look.ionize);
  if (u <= 0) return;
  fx.flashes.add(at, dir, r * (1.2 + 3.4 * u), 1.1 * u * near, FLASH.GLINT, GLINT_TINT.plasma);
  for (let i = 0; i < 6; i++) {
    const f = (u * 1.7 + random(seed, 40 + i)) % 1;
    radial((i + random(seed, 50 + i)) * Math.PI / 3, _w).addScaledVector(dir, 0.9 * random(seed, 60 + i));
    _p.copy(at).addScaledVector(_w, 3.4 * r * (1 - f));
    _q.copy(at).addScaledVector(_w, 3.4 * r * Math.min(1, 1.2 - f));
    fx.ribbons.add(_p, _q, 0.035 * r, 0.8 * u * f * near, RIBBON.FROST, seed, 0.45, 0.45);
  }
}

/** The shot: `age` runs from -look.ionize to the last thread of the channel. */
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
  const near = THREE.MathUtils.smoothstep(S / px, 5, 14);
  const rb = Math.max(bore * k, 0.05 * S);
  frame(dir);

  // The needle: gone in a few frames, longest and thickest at the first
  if (age < look.lanceLife) {
    const f = age / look.lanceLife, g = 1 - f;
    _p.copy(at).addScaledVector(dir, S * look.lance * (0.72 + 0.28 * thrown(f)));
    fx.ribbons.add(at, _p, Math.max(S * 0.17, rb * 1.5), 1.7 * g * Math.sqrt(g), RIBBON.LANCE, seed, f, f);
  }
  // One hard star in the bore; at fleet range this is the whole shot
  const pop = 1 - age / (0.6 * look.lanceLife + 0.05);
  if (pop > 0) {
    fx.flashes.add(at, dir, Math.max(S * (0.85 + 2.4 * age), px * (3.5 + 1.5 * cls)), 2.3 * pop * pop, FLASH.GLINT, GLINT_TINT.plasma);
    fx.flashes.add(at, dir, Math.max(S * 0.34, px * 2), 1.1 * pop * pop * pop, FLASH.GLOW, seed);
  }
  fx.offerPop(at, muzzlePop(age, 0.3) * look.light * (1 - 0.6 * macro), look.reach * hullK, k);

  // The rest is thrown clear and coasts on as the ship moves away
  const free = coastOffset(fx, m.ship, m.time, _s.copy(at));
  for (let i = 0; i < look.rings; i++) {
    const life = look.ringLife * (1 - 0.13 * i), f = (age - 0.035 * i) / life;
    if (f <= 0 || f >= 1) continue;
    const out = thrown(f), g = 1 - f;
    _p.copy(free).addScaledVector(dir, S * (0.06 + look.roll * (1 - 0.27 * i) * out));
    fx.flashes.add(_p, dir, Math.max(rb * 1.4, S * look.ring * (0.22 + 0.78 * out) * (1 - 0.14 * i)) / 0.76,
      (1.6 - 0.25 * i) * g * g, FLASH.RING + 0.45 * f, random(seed, 70 + i));
  }
  if (near <= 0) return;

  // Bolts fork off the crown: some earth on the barrel, some reach for nothing
  if (age < look.arcLife) {
    const f = age / look.arcLife, step = Math.floor(fx.time * HOPS);
    const n = Math.ceil(look.arcs * fx.fxScale);
    for (let i = 0; i < n; i++) {
      const s = seed + step * 0.0713 + i * 0.317;
      if (random(s, 0) < 0.12 + 0.75 * f) continue;
      const phi = random(s, 1) * Math.PI * 2, len = random(s, 2);
      radial(phi, _w);
      _p.copy(at).addScaledVector(_w, rb).addScaledVector(dir, -0.4 * rb);
      const back = i % 3 === 0;
      if (back) {
        radial(phi + 2.2 * (random(s, 3) - 0.5), _w);
        _q.copy(at).addScaledVector(dir, -rb * (4 + 7 * len)).addScaledVector(_w, rb * 1.2);
      } else {
        _w.multiplyScalar(0.55 + random(s, 4)).addScaledVector(dir, 1.3 * random(s, 5) - 0.35).normalize();
        _q.copy(_p).addScaledVector(_w, S * (0.2 + 0.42 * len) * (1 - 0.45 * f));
      }
      fx.ribbons.add(_p, _q, 0.26 * _p.distanceTo(_q), (1.25 - 0.8 * f) * near, RIBBON.ARC, random(s, 6), back ? 0 : 1, back ? 0 : 1);
    }
  }
  // Muzzle brake: short plasma jets to the sides, the ships' thruster look
  if (age < 0.15) {
    const phase = age < 0.02 ? 0.3 + 35 * age : 1 + Math.max(0, age - 0.05) / 0.1;
    _r.copy(at).addScaledVector(dir, -1.6 * rb);
    for (let i = 0; i < look.vents; i++) {
      radial(i * Math.PI / (look.vents / 2), _w).addScaledVector(dir, 0.35).normalize();
      _q.copy(_r).addScaledVector(_w, S * 0.42);
      fx.ribbons.add(_r, _q, S * 0.085, 1.1 * near, RIBBON.THRUSTER, seed, phase, phase);
    }
  }
  fx.sparks(at, dir, _still, age, 0.34 + 0.08 * cls, S * 0.62, seed + 0.31, Math.ceil(look.sparks * fx.fxScale), 0.9 * near, 3.4, RIBBON.FROST);

  // The channel along the shot line, shearing apart as it fades
  if (age < look.threadLife) {
    const f = age / look.threadLife;
    const strands = cls >= 2 ? 2 : 1;
    for (let i = 0; i < strands; i++) {
      const len = look.thread * (1 - 0.42 * i) * (0.6 + 0.4 * thrown(f));
      _p.copy(free).addScaledVector(dir, S * (0.1 + 0.5 * f));
      _q.copy(_p).addScaledVector(dir, S * len);
      fx.ribbons.add(_p, _q, S * look.threadW * (0.3 + 1.1 * Math.sqrt(f)) * (1 + 0.5 * i), 0.95 * near,
        RIBBON.SHEATH, random(seed, 80 + i), f, f);
    }
  }
}

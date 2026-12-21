/**
 * Coilgun looks by gun class (WeaponTimeline.shotClass: 0 battery, 1 heavy
 * battery, 2 spinal coiler, 3 siege coiler). Plain data + pure functions,
 * shared by render/Projectiles.js, render/Discharge.js and the tests.
 *
 * Tracer: `width` is the streak half-width in scene units (the ribbon
 * shader floors it at ~1 px and caps it at 3 + 1.5 * class px), `length`
 * scales the virtual-shutter streak, `gain` its HDR level, `head` / `headPx`
 * size the small star riding the slug.
 */
export const SLUG_LOOK = [
  { width: 0.045, length: 1.0, gain: 1.0, head: 0.10, headPx: 2.0 },
  { width: 0.06, length: 1.3, gain: 1.12, head: 0.13, headPx: 2.5 },
  { width: 0.085, length: 1.8, gain: 1.3, head: 0.19, headPx: 3.2 },
  { width: 0.11, length: 2.3, gain: 1.5, head: 0.25, headPx: 4.0 }
];

/**
 * Coil discharge, drawn by render/Discharge.js. No smoke: there is no powder.
 * A pulse of field throws the slug out, the bore spits a needle of plasma,
 * rings of trapped field roll away down range and what is left is a thin
 * ionised thread that shears apart. Lengths are multiples of `size` (kit
 * units, times the hull factor); times are battle seconds.
 *
 *   size    the discharge's unit length
 *   lance   length and life of the needle down the firing axis
 *   rings   how many magnetic rings leave the bore; `ring` their final
 *           radius, `roll` how far they travel, `ringLife` how long
 *   arcs    bolts forking off the crown; `arcLife` how long they crawl
 *   thread  length and life of the ionised channel, `threadW` its half-width
 *   vents   side jets out of the muzzle brake (2 port/starboard, 4 all round)
 *   sparks  cold sparks thrown forward
 *   light / reach  peak intensity and range of the light it throws
 *   charge  build-up along the barrel; `ionize` the glint at the crown
 *   field   bolts crawling between the sleeves while it charges
 *   kick    recoil stroke of a spinal barrel in bore radii (turret barrels
 *           run back in HullRigs)
 */
export const MUZZLE_LOOK = [
  { size: 0.9, lance: 3.6, lanceLife: 0.11, rings: 1, ring: 0.42, roll: 1.7, ringLife: 0.30,
    arcs: 4, arcLife: 0.16, thread: 5, threadW: 0.16, threadLife: 0.55, vents: 2, sparks: 5,
    light: 22, reach: 14, charge: 0.68, ionize: 0.12, field: 2, kick: 0 },
  { size: 1.2, lance: 4.0, lanceLife: 0.13, rings: 2, ring: 0.48, roll: 2.0, ringLife: 0.38,
    arcs: 6, arcLife: 0.24, thread: 5.5, threadW: 0.17, threadLife: 0.75, vents: 2, sparks: 8,
    light: 34, reach: 18, charge: 0.84, ionize: 0.15, field: 3, kick: 0 },
  { size: 3.0, lance: 3.8, lanceLife: 0.18, rings: 3, ring: 0.52, roll: 2.1, ringLife: 0.62,
    arcs: 9, arcLife: 0.42, thread: 5, threadW: 0.15, threadLife: 1.3, vents: 4, sparks: 14,
    light: 60, reach: 28, charge: 1.04, ionize: 0.18, field: 5, kick: 1.5 },
  { size: 4.0, lance: 4.4, lanceLife: 0.24, rings: 4, ring: 0.60, roll: 2.5, ringLife: 0.85,
    arcs: 13, arcLife: 0.62, thread: 5.5, threadW: 0.15, threadLife: 1.7, vents: 4, sparks: 20,
    light: 90, reach: 36, charge: 1.28, ionize: 0.24, field: 7, kick: 1.8 }
];

/** Maximum pre-fire coil charge lookahead (s) across all gun classes. */
export const MUZZLE_CHARGE_MAX = Math.max(...MUZZLE_LOOK.map(look => look.charge));
export const COIL_AFTERGLOW = 0.36;
/** What the three sleeves and the bore still hold the instant after a shot. */
export const AFTERGLOW = [0.26, 0.36, 0.5, 0.86];

const smooth = x => x <= 0 ? 0 : x >= 1 ? 1 : x * x * (3 - 2 * x);
// A moving peak leaves each sleeve holding a dimmer charge. All three
// brighten again just as the light reaches the inside of the muzzle.
function sleeve(t, surge) {
  return smooth(t / 0.23) * (0.82 - 0.66 * smooth((t - 0.23) / 0.26) + surge);
}

/** Intensities from breech to bore, sampled directly for pause and seeks. */
export function coilCharge(age, duration, out) {
  if (!(duration > 0) || !(age > -duration && age < COIL_AFTERGLOW)) return out.set(0, 0, 0, 0);
  if (age >= 0) {
    const tail = (1 - age / COIL_AFTERGLOW) ** 3;
    return out.fromArray(AFTERGLOW).multiplyScalar(tail);
  }
  const t = 1 + age / duration;
  const surge = 0.47 * smooth((t - 0.77) / 0.23);
  return out.set(sleeve(t, surge), sleeve(t - 0.23, surge), sleeve(t - 0.44, surge),
    1.25 * smooth((t - 0.65) / 0.35));
}

/** Pool lights the muzzle flashes of one frame may borrow. */
export const POP_LIGHTS = 2;

/**
 * Light-pop envelope 0..1 of a muzzle flash `age` seconds old: full at the
 * shot, gone well before the flash sprite (a pop, not a lamp). Pure in
 * battle time.
 */
export function muzzlePop(age, life) {
  if (!(age >= 0) || age >= life) return 0;
  const f = 1 - age / life;
  return f * f * f * f;
}

/**
 * Pre-fire magnetic coil charge envelope 0..1 for `age` in [-chargeDur, 0).
 * Ramps quadratically right into ignition; 0 outside the pre-fire window.
 */
export function muzzleCharge(age, chargeDur) {
  if (!(chargeDur > 0) || !(age < 0) || age < -chargeDur) return 0;
  const u = 1 + age / chargeDur;
  return u * u;
}

/**
 * Metal of a barrel after its shot, 0..1: hot the instant the slug leaves,
 * then through orange to a dull red over a couple of seconds (Coilgun.js
 * turns this into colour). The bigger the gun, the longer it holds.
 */
export function barrelHeat(age, cls = 0) {
  if (!(age >= 0)) return 0;
  const life = BARREL_COOL[cls] ?? BARREL_COOL[0];
  return age >= life ? 0 : (1 - age / life) ** 1.7;
}
export const BARREL_COOL = [1.1, 1.5, 2.4, 3.2];

/** Last instant (s after the shot) at which a gun of class `cls` still shows anything. */
export const muzzleEnd = MUZZLE_LOOK.map((look, cls) =>
  Math.max(look.threadLife, look.ringLife, look.arcLife, BARREL_COOL[cls], COIL_AFTERGLOW));

/** Fast out, slow to stop: share 0..1 of its run a thrown thing has covered at `f` 0..1 of its life. */
export function thrown(f, drag = 3.2) {
  if (!(f > 0)) return 0;
  return (1 - Math.exp(-Math.min(1, f) * drag)) / (1 - Math.exp(-drag));
}

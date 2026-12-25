import * as THREE from 'three';
import { getNoiseTexture, getGlowTexture, mulberry32 } from './Textures.js';
import { SparkBurst, StreakBurst, Flare } from './Particles.js';
import { ejectaReach, reactorEjecta, updateEjecta } from './ReactorEjecta.js';
import { FireBall, FirePuffs, fireAt, fireInside, fireSize, disposeFire } from './FireVolume.js';
import { blastShellAt, shockFront, setShockFront, FRONT_HOT, FRONT_COOL, SHELL_EXPAND_S, SHELL_LIFE_S, SHELL_LEVEL } from './BlastShell.js';
import { blastCloseDim } from './CloseRange.js';
import { buildDebrisChunks } from './Hulls.js';
import { breakHull } from './DamageFX.js';
import { WRECK_DRIFT_S, wreckDriftS } from '../DamageTimeline.js';

export { WRECK_DRIFT_S };

/**
 * Blasts and ship destruction.
 *
 * A reactor goes in four acts, all on battle time (age = now - spawnTime), so
 * scrubbing the timeline replays the same detonation:
 *   1  flash      a pinpoint with spikes (Particles.Flare) while the glare
 *                 clips the frame (PostFX reactorExposure), over in ~0.5 s;
 *                 the better the reactor's condition, the stronger (`power`)
 *   2  shock      the plasma front running out to the recorded radius
 *                 (BlastShell.js)
 *   3  fireball   a ray-marched cloud (FireVolume.js) with burning fingers
 *                 (ReactorEjecta.js), cooling from the outside in
 *   4  aftermath  the cloud torn open into drifting lumps, then filaments,
 *                 embers with long trails, wreckage, small cook-offs
 * The small blasts speak the same language: a hard flash, sparks drawn as
 * trails, and puffs of the same fire on cards.
 */

const ADDITIVE = {
  transparent: true,
  depthWrite: false,
  blending: THREE.CustomBlending,
  blendSrc: THREE.OneFactor,
  blendDst: THREE.OneFactor,
  blendEquation: THREE.AddEquation
};

// The plasma of a weapon hit racing out over the plating: a thin edge, bright
// in some arcs and nearly dark in others, with streamers trailing back
// inwards; drawn on an annulus, so its empty middle costs nothing.
function ringMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: {
      uNoise: { value: getNoiseTexture() },
      uAge: { value: 0 }, uIntensity: { value: 1 }, uSeed: { value: 0 },
      uNew: { value: new THREE.Color(0.65, 1.25, 2.4) }, uOld: { value: new THREE.Color(1.4, 0.35, 0.08) }
    },
    vertexShader: /* glsl */`
      varying vec2 vP;
      varying float vNear;
      #include <common>
      #include <logdepthbuf_pars_vertex>
      void main() {
        vP = position.xy;
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vNear = length(mv.xyz) / max(length(modelMatrix[0].xyz), 1e-9);
        gl_Position = projectionMatrix * mv;
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: /* glsl */`
      uniform sampler2D uNoise;
      uniform float uAge, uIntensity, uSeed;
      uniform vec3 uNew, uOld;
      varying vec2 vP;
      varying float vNear;
      #include <logdepthbuf_pars_fragment>
      float sq(float x) { return x * x; }
      void main() {
        #include <logdepthbuf_fragment>
        float r = length(vP);
        vec2 dir = vP / max(r, 1e-4);
        // Noise by direction, barely by radius: it draws streamers.
        vec3 a = texture2D(uNoise, dir * 0.43 + uSeed).rgb;
        vec3 b = texture2D(uNoise, dir * 1.7 + (r - 0.8 * uAge) * 0.16 * a.rg - uSeed).rgb;
        float front = 0.90 + (a.g - 0.5) * 0.04 + (b.r - 0.5) * 0.045;
        float x = r - front;
        float rim = exp(-sq(x / (0.005 + 0.010 * b.b))) + 0.30 * exp(-sq(x / 0.026));       // x * x: pow(<0, 2.0) is NaN on some GPUs
        float wake = step(x, 0.0) * exp(min(x, 0.0) / (0.03 + 0.13 * a.b)) * smoothstep(0.44, 0.72, b.g) * 0.32;
        float gaps = smoothstep(0.38 + 0.18 * uAge, 0.66, a.r * 0.6 + b.b * 0.4);
        vec3 color = mix(uNew, uOld, clamp(uAge - x * 2.2, 0.0, 1.0));
        float ends = (1.0 - smoothstep(0.97, 1.0, r)) * smoothstep(0.42, 0.55, r);
        // a front sweeping past the lens thins out instead of barring the view
        ends *= smoothstep(0.30, 1.40, vNear);
        gl_FragColor = vec4(color * (rim + wake) * gaps * uIntensity * ends, 1.0);
      }`,
    side: THREE.DoubleSide, ...ADDITIVE
  });
}

let _ringGeom = null;
function ringGeometry() { return _ringGeom ||= new THREE.RingGeometry(0.42, 1, 72, 1); }

/** Shared geometry, the fire volume and its atlas (viewer reload, lost context). */
export function disposeBlastGeometries() {
  _ringGeom?.dispose();
  disposeFire();
}

const within = (range, t) => range[0] + (range[1] - range[0]) * t;
const Z_AXIS = new THREE.Vector3(0, 0, 1);
/** Radius on screen (px) up to which a fireball is only a card, and from which it is only ray-marched. */
export const FIRE_CARD_PX = 26, FIRE_MARCH_PX = 46;

const _dq = new THREE.Quaternion();
const _dv = new THREE.Vector3();
const _dc = new THREE.Vector3();
const WRECK_LIFE = 40;       // big hull sections and the debris cloud linger

/**
 * Battle time at which the latest destruction sequence in `deathInfo`
 * (BattleLoader.buildDeathInfo) has fully played out: drift + wreck life.
 */
export function latestWreckEnd(deathInfo) {
  let end = -Infinity;
  for (const d of Object.values(deathInfo || {})) {
    end = Math.max(end, (d.time ?? 0) + wreckDriftS(d) + WRECK_LIFE);
  }
  return end;
}
const SHARD_FADE = [17, 22]; // small chunks fade out
// Blasts born on a hull's skin: spall puffs are thrown along the surface normal
const SURFACE_KINDS = new Set(['impact', 'pop', 'graze', 'pierce', 'kineticStrike', 'breach', 'cookoff', 'exitJet']);

/** Blast presets (exported for tests: kinds and their durations). */
export function blastKinds() { return KINDS; }

/** Radius of the ring on the plating at `p` of its life, as a share of the preset's ringR. */
function ringReach(p) { return 0.03 + 0.97 * (1 - Math.exp(-4.6 * p)) / (1 - Math.exp(-4.6)); }

/**
 * Radius (same unit as `scale`) a blast of this kind still visibly draws
 * `age` seconds after it spawns: the fireball and the plasma front, each
 * counted only while it is above `floor` of its peak brightness (the same
 * curves Blast.update animates - keep the two in step). Sparks and streaks
 * are points, and a reactor's remnant is a faint veil: not counted. For
 * anything that frames a blast (the director's pull-back).
 */
export function blastExtent(kind, scale, age, floor = 0.25) {
  const K = KINDS[kind];
  if (!K || !(age >= 0) || age > K.duration) return 0;
  const s = scale;
  let r = 0;
  if (K.fireR > 0 && age < K.fireLife) {
    const p = age / K.fireLife;
    if (1 - p >= floor) r = s * K.fireR * (K.fans ? ejectaReach(age) : fireSize(p, K.fireGrow));
  }
  if (K.frontR > 0) {
    const f = blastShellAt(age, s * K.frontR, {}, ...K.frontS);
    if (f.level * (1 - f.cool) >= floor) r = Math.max(r, f.r);
  }
  if (K.ringR > 0 && age < K.ringLife) {
    const p = age / K.ringLife;
    if ((1 - p) * (1 - p) >= floor) r = Math.max(r, 0.9 * s * K.ringR * ringReach(p));
  }
  return r;
}

/** Largest blastExtent between two ages (sampled every 0.25 s). */
export function blastExtentOver(kind, scale, fromAge, toAge, floor = 0.25) {
  let r = 0;
  for (let a = Math.max(0, fromAge); a <= toAge + 1e-9; a += 0.25) r = Math.max(r, blastExtent(kind, scale, a, floor));
  return r;
}

// ---------------------------------------------------------------------------
// Blast
// ---------------------------------------------------------------------------
// flash, flashFade   halo level and decay of the flash; flashR its size
// core               the pinpoint: level (HDR), life
// fireR .. fireLife  fireball: radius, growth over its life, seconds
// frontR, frontS     plasma front, a sphere: radius, [expansion, life] in s
// ringR, ringLife    plasma front along the plating
// sparks             points;  streaks  fragments drawing `trail` seconds of path
// puffs              cards of the same fire thrown out with the spall
// cone               0 all round .. 1 along the surface normal
// curtain            most of the spall leaves as one thin funnel (Particles.js aimFragment)
const KINDS = {
  // Fusion reactor breach - the ship-killer
  reactor: {
    duration: 32, flash: 5.0, flashFade: 0.11, flashR: 5.5,
    core: { life: 0.16, level: 26 },
    fireR: 1.35, fireLife: 9, fireGrow: 0, fans: true,
    // 5.4: where the recorded front ends when SceneManager sizes the blast by it
    frontR: 5.4, frontS: [SHELL_EXPAND_S, SHELL_LIFE_S],
    sparks: 620, sparkSpeed: [0.6, 6.5], sparkLife: [2.5, 13], sparkSize: 0.020,
    streaks: 210, streakSpeed: [0.9, 8], streakLife: [2.4, 14], trail: 0.75, streakW: 0.013,
    puffs: 0,
    light: 23, lightLife: 1.5
  },
  // A thermal meltdown burns hotter and ionises the escaping gas: the same
  // four acts in electric blue and violet, faster, behind a
  // double front.
  meltdown: {
    duration: 32, flash: 6.0, flashFade: 0.13, flashR: 6.5,
    core: { life: 0.19, level: 32 },
    fireR: 1.55, fireLife: 9.5, fireGrow: 0, fans: true, hue: 1,
    frontR: 6.2, frontS: [SHELL_EXPAND_S, SHELL_LIFE_S], fronts: 2,
    sparks: 760, sparkSpeed: [0.8, 9], sparkLife: [2.5, 12], sparkSize: 0.021,
    streaks: 260, streakSpeed: [1.4, 12], streakLife: [2.0, 12], trail: 0.70, streakW: 0.013,
    puffs: 0,
    light: 29, lightLife: 1.8
  },
  // Torpedo warhead: penetrator flash, fast plasma front, brief fireball
  warhead: {
    duration: 5.5, flash: 3.4, flashFade: 0.13, screenFlash: 0.10, flashR: 3.4,
    core: { life: 0.12, level: 16 },
    fireR: 2.1, fireGrow: 0.35, fireLife: 3.6,
    frontR: 6.5, frontS: [0.55, 1.6],
    sparks: 420, sparkSpeed: [2, 14], sparkLife: [0.8, 3.5], sparkSize: 0.045,
    streaks: 150, streakSpeed: [4, 16], streakLife: [0.6, 2.8], trail: 0.16, streakW: 0.022,
    puffs: 7, puffSize: [0.7, 1.3], puffSpeed: [0.9, 2.4], puffLife: 3.6,
    light: 14, lightLife: 0.9
  },
  // Coilgun slug on armour: spall cone, molten spray, glowing crater
  impact: {
    duration: 3.0, flash: 3.8, flashFade: 0.075, screenFlash: 0.0, flashR: 1.7,
    core: { life: 0.08, level: 12 },
    fireR: 0,
    ringR: 2.0, ringLife: 0.42,
    sparks: 260, sparkSpeed: [3, 18], sparkLife: [0.35, 1.9], sparkSize: 0.036,
    streaks: 170, streakSpeed: [6, 24], streakLife: [0.25, 1.3], trail: 0.10, streakW: 0.009,
    puffs: 3, puffSize: [0.35, 0.65], puffSpeed: [0.7, 1.8], puffLife: 1.7,
    light: 6, lightLife: 0.35, crater: true, cone: 0.9, curtain: true
  },
  // Slug skidding off the plating far from the normal: a fan of sparks
  // along the surface and a shallow gouge, hardly any vapour
  graze: {
    duration: 2.0, flash: 2.2, flashFade: 0.07, screenFlash: 0.0, flashR: 1.1,
    core: { life: 0.06, level: 7 },
    fireR: 0,
    sparks: 170, sparkSpeed: [3, 14], sparkLife: [0.3, 1.4], sparkSize: 0.030,
    streaks: 130, streakSpeed: [4, 16], streakLife: [0.25, 1.1], trail: 0.11, streakW: 0.009,
    puffs: 1, puffSize: [0.3, 0.5], puffSpeed: [0.4, 0.9], puffLife: 1.1,
    light: 3, lightLife: 0.3, crater: true, craterK: 0.55, cone: 0.92
  },
  // Slug through the armour: entry flash, a spall jet blown back out of
  // the hole and a brief fire inside it
  pierce: {
    duration: 3.0, flash: 4.2, flashFade: 0.09, screenFlash: 0.0, flashR: 1.9,
    core: { life: 0.10, level: 14 },
    fireR: 0.95, fireGrow: 0.35, fireLife: 1.5, jet: 1,
    ringR: 1.4, ringLife: 0.35,
    sparks: 280, sparkSpeed: [4, 22], sparkLife: [0.4, 2.2], sparkSize: 0.036,
    streaks: 200, streakSpeed: [8, 30], streakLife: [0.3, 1.5], trail: 0.11, streakW: 0.009,
    puffs: 3, puffSize: [0.35, 0.65], puffSpeed: [0.8, 2.0], puffLife: 2.0,
    light: 6, lightLife: 0.45, crater: true, cone: 0.95, curtain: true
  },
  // Kinetic torpedo stopped by the armour: a white flash, a plume of
  // vaporised armour blown off the plating and a spall cone - no fireball:
  // there is no explosive.
  kineticStrike: {
    duration: 3.2, flash: 4.4, flashFade: 0.10, screenFlash: 0.04, flashR: 2.6,
    core: { life: 0.12, level: 18 },
    fireR: 0,
    ringR: 3.8, ringLife: 0.6,
    sparks: 420, sparkSpeed: [3, 18], sparkLife: [0.4, 2.6], sparkSize: 0.038,
    streaks: 220, streakSpeed: [5, 24], streakLife: [0.3, 1.9], trail: 0.12, streakW: 0.011,
    puffs: 7, puffSize: [0.45, 0.95], puffSpeed: [0.9, 2.6], puffLife: 2.2,
    light: 12, lightLife: 0.35, crater: true, cone: 0.85, curtain: true
  },
  // Kinetic torpedo through the armour: entry flash, a jet of spall and
  // vapour blown back out of the hole and a small fire inside it (the
  // venting that follows is DamageFX's)
  breach: {
    duration: 4.0, flash: 4.6, flashFade: 0.11, screenFlash: 0.06, flashR: 2.8,
    core: { life: 0.13, level: 18 },
    fireR: 1.6, fireGrow: 0.35, fireLife: 2.2, jet: 1,
    ringR: 3.0, ringLife: 0.55,
    sparks: 420, sparkSpeed: [3, 18], sparkLife: [0.5, 2.8], sparkSize: 0.038,
    streaks: 230, streakSpeed: [5, 24], streakLife: [0.4, 2.1], trail: 0.13, streakW: 0.011,
    puffs: 6, puffSize: [0.4, 0.9], puffSpeed: [0.8, 2.2], puffLife: 2.6,
    light: 13, lightLife: 0.55, crater: true, cone: 0.93, curtain: true
  },
  // A penetrating torpedo coming out of the far side of a narrow hull: a
  // tight, fast jet of plasma, spall and fire along its line of flight
  exitJet: {
    duration: 3.4, flash: 3.4, flashFade: 0.10, screenFlash: 0.0, flashR: 1.8,
    core: { life: 0.10, level: 13 },
    fireR: 1.4, fireGrow: 0.5, fireLife: 1.5, jet: 1,
    sparks: 320, sparkSpeed: [6, 26], sparkLife: [0.4, 2.4], sparkSize: 0.036,
    streaks: 210, streakSpeed: [10, 34], streakLife: [0.3, 1.6], trail: 0.12, streakW: 0.010,
    puffs: 5, puffSize: [0.35, 0.8], puffSpeed: [1.4, 3.6], puffLife: 1.8,
    light: 7, lightLife: 0.4, cone: 0.96
  },
  // Cook-off: munitions or a fuel cell going up on a chunk (death-spiral
  // secondaries, wrecked mounts). A small hard flash and a rolling little
  // fireball; no shock front, which at this size read as a glass bubble.
  secondary: {
    duration: 4.0, flash: 2.4, flashFade: 0.09, screenFlash: 0.0, flashR: 1.7,
    core: { life: 0.07, level: 9 },
    fireR: 1.05, fireGrow: 0.45, fireLife: 2.6,
    sparks: 170, sparkSpeed: [1.5, 8], sparkLife: [0.6, 3], sparkSize: 0.030,
    streaks: 60, streakSpeed: [2, 9], streakLife: [0.5, 2.2], trail: 0.20, streakW: 0.015,
    puffs: 4, puffSize: [0.35, 0.65], puffSpeed: [0.6, 1.5], puffLife: 2.8,
    light: 6, lightLife: 0.7
  },
  // Magazine cook-off (recorded magazine_cookoff): stored rounds burning
  // off through the flank - a hard flash, a jet of fire and burning debris
  // thrown out along the hull normal, a longer-lived fireball than a mount
  cookoff: {
    duration: 5.5, flash: 3.4, flashFade: 0.13, screenFlash: 0.06, flashR: 2.6,
    core: { life: 0.11, level: 15 },
    fireR: 2.0, fireGrow: 0.4, fireLife: 3.4, jet: 0.7,
    sparks: 420, sparkSpeed: [2, 13], sparkLife: [0.8, 3.6], sparkSize: 0.040,
    streaks: 200, streakSpeed: [3, 15], streakLife: [0.6, 2.9], trail: 0.16, streakW: 0.020,
    puffs: 9, puffSize: [0.5, 1.1], puffSpeed: [0.8, 2.6], puffLife: 4.0,
    light: 11, lightLife: 0.9, cone: 0.6
  },
  // Hull fire pop on a dying ship
  pop: {
    duration: 1.6, flash: 1.6, flashFade: 0.08, screenFlash: 0.0, flashR: 1.0,
    core: { life: 0.05, level: 6 },
    fireR: 0,
    sparks: 90, sparkSpeed: [1.5, 7], sparkLife: [0.4, 1.4], sparkSize: 0.028,
    streaks: 36, streakSpeed: [2, 8], streakLife: [0.3, 1.1], trail: 0.13, streakW: 0.014,
    puffs: 2, puffSize: [0.35, 0.6], puffSpeed: [0.4, 1.1], puffLife: 1.3,
    light: 2, lightLife: 0.4, cone: 0.7
  },
  // Laser ablation while a PD beam dwells: a spit of sparks, no gas
  ablate: {
    duration: 0.8, flash: 1.2, flashFade: 0.07, screenFlash: 0.0, flashR: 0.7,
    core: { life: 0.05, level: 4 },
    fireR: 0,
    sparks: 50, sparkSpeed: [1.5, 6], sparkLife: [0.3, 0.8], sparkSize: 0.026,
    streaks: 20, streakSpeed: [2, 6], streakLife: [0.2, 0.7], trail: 0.10, streakW: 0.012,
    puffs: 0,
    light: 0, lightLife: 0.3, cone: 0.7
  }
};

/** Per-hit copy. Keep the preset's shape, lifetime and peak particle budget
 * intact so the same event still reads correctly after seeking. */
export function blastLook(kind, gain, power = 1) {
  const k = KINDS[kind] || KINDS.secondary;
  // a reactor's flash and the light it throws on other hulls; the cloud and
  // the wreck are the same whatever state it was in
  if (power < 1) return { ...k, light: k.light * power, flash: k.flash * power, core: k.core && { life: k.core.life * (0.5 + 0.5 * power), level: k.core.level * power } };
  if (!Number.isFinite(gain)) return k;
  const count = n => n ? Math.max(1, Math.round(n * Math.min(1, gain))) : 0;
  return {
    ...k, sparks: count(k.sparks), streaks: count(k.streaks), puffs: count(k.puffs),
    light: k.light * gain, flash: k.flash * gain, flashFade: k.flashFade * (0.55 + 0.45 * gain),
    screenFlash: (k.screenFlash || 0) * Math.min(1, gain),
    core: k.core && { ...k.core, level: k.core.level * gain }
  };
}

export class Blast {
  /**
   * @param {Object} ctx  { scene, tryLight, freeLight, postfx, camera }
   * @param {Object} o    { position (Vector3), scale, spawnTime, kind,
   *                        dir (Vector3, optional spall direction),
   *                        baseVel (Vector3, optional inherited velocity) }
   *
   * Draw scale (render/Scale.js). `scale` and the KINDS table are in kit
   * units; the blast is drawn at k scene km per kit unit, re-read every
   * update (never baked: in auto mode k follows the camera):
   *   o.shipId   the hull it belongs to: k = ctx.kOf(shipId)
   *   o.real     already at real size (the reactor blast): k = 1
   *   neither    a free effect: k = ctx.kAt(its position)
   * With o.anchor (Vector3: the hull centre at spawn time, real position)
   * `position` is read as anchor + a kit-unit offset, and the offset is
   * drawn at the hull's k too. o.kitVel (Vector3) is a velocity in kit
   * units/s on top of baseVel (wreck chunks).
   */
  constructor(ctx, o) {
    this.ctx = ctx;
    this.kind = o.kind;
    const hullK = o.shipId && ctx.kOf ? () => ctx.kOf(o.shipId) : null;
    this.sizeK = o.real ? null : hullK || (ctx.kAt ? () => ctx.kAt(this.group.position) : null);
    this.posK = o.anchor ? hullK : null;
    this.anchor = o.anchor ? o.anchor.clone() : null;
    this.offset = o.anchor ? o.position.clone().sub(o.anchor) : null;
    this.kitVel = o.kitVel ? o.kitVel.clone() : null;
    this.k = 1;
    this.power = o.power ?? 1;      // strength of a reactor's flash (DamageTimeline.reactorFlashPower)
    const K = blastLook(o.kind, o.impactGain, this.power);
    this.K = K;
    this.scale = o.scale;
    this.spawnTime = o.spawnTime;
    this.duration = K.duration;
    const rnd = mulberry32(Math.floor((o.spawnTime * 977 + o.position.x * 13) % 100000));
    this.rnd = rnd;
    this.seed = rnd() * 10;
    const s = o.scale;

    this.group = new THREE.Group();
    this.group.position.copy(o.position);
    this.baseVel = o.baseVel ? o.baseVel.clone() : new THREE.Vector3();
    this.origin = o.position.clone();
    ctx.scene.add(this.group);
    this._place(0);

    const surface = SURFACE_KINDS.has(o.kind);
    const dir = o.dir ? o.dir.clone().normalize() : null;
    const preset = ctx.gfx?.preset;
    const hue = K.hue || 0;

    // Flash: a pinpoint, its halo and its spikes in one card
    this.flash = new Flare({
      tint: hue ? [0.62, 0.78, 1.5] : K.fans ? [0.80, 0.92, 1.25] : [1, 0.90, 0.72],
      spin: surface ? rnd() * Math.PI : 0.12, wide: K.fans ? 1 : 0.25, star: K.fans ? 1 : 0.8
    });
    this.flashScale = s * (K.flashR ?? 1.1);
    this.group.add(this.flash.mesh);

    // Fire. Every fireball has a card; one that is big enough on screen is
    // ray-marched instead on the tiers that pay for it (_updateFire).
    if (K.fireR > 0) {
      const jet = dir ? K.jet || 0 : 0;
      if ((preset?.fireSteps || 0) > 0) {
        this.fire = new FireBall(ctx.gfx, { seed: this.seed, hue, jet, dir: jet ? dir : null });
        this.group.add(this.fire.mesh);
      }
      const lean = 0.5 * jet * s * K.fireR;       // a jet's card stands off the hull
      const card = { life: K.fireLife, turn: rnd() * 6.283, seed: rnd() };
      if (K.fans) card.size = 1;
      else Object.assign(card, { size: s * K.fireR * (1 - 0.25 * jet), grow: K.fireGrow });
      if (lean) Object.assign(card, { x: dir.x * lean, y: dir.y * lean, z: dir.z * lean });
      // One draw for the ball and the gas around it
      this.card = new FirePuffs(ctx.gfx, [...this._puffs(dir, surface), card], {
        hue, warm: surface ? 0.8 : 0.9, ball: true, fixed: K.fans, fade: K.fans ? [1, K.duration / K.fireLife] : null
      });
      this.card.mesh.renderOrder = 35;
      this.group.add(this.card.mesh);
    } else if (K.puffs > 0) {
      this.puffs = new FirePuffs(ctx.gfx, this._puffs(dir, surface), { hue, warm: surface ? 0.8 : 0.9 });
      this.group.add(this.puffs.mesh);
    }
    // Plasma front: a sphere in the open, a ring over the plating on a hull
    this.fronts = [];
    for (let i = o.front === false ? 1 : 0; i < (K.frontR ? K.fronts || 1 : 0); i++) {
      const front = shockFront(hue ? [0.70, 1.05, 2.5] : FRONT_HOT, hue ? [0.60, 0.12, 1.15] : FRONT_COOL);
      front.userData.share = i ? 0.60 : 1;
      this.fronts.push(front);
      this.group.add(front);
    }
    if (K.ringR && dir) {
      this.ring = new THREE.Mesh(ringGeometry(), ringMaterial());
      this.ring.quaternion.setFromUnitVectors(Z_AXIS, dir);
      this.ring.material.uniforms.uSeed.value = this.seed;
      this.ring.renderOrder = 36;
      this.ring.frustumCulled = false;
      this.group.add(this.ring);
    }

    // Counts thin out with the graphics tier from here on: everything above
    // draws from the same random numbers on every device.
    if (K.fans) {
      this.fans = reactorEjecta(rnd, o.axis, (preset?.fxScale ?? 1) * (ctx.mobile ? 0.7 : 1), hue);
      this.group.add(this.fans);
    }
    const share = (preset?.fxScale ?? 1) * (ctx.mobile && K.fans ? 0.7 : 1);
    // Nothing slows a fragment down out here. (A reactor's own debris is held
    // back so the cloud stays in frame.)
    const drag = K.fans ? 0.45 : 0;
    this.sparks = new SparkBurst({
      count: Math.ceil(K.sparks * share), speed: K.sparkSpeed.map(v => v * s), life: K.sparkLife,
      size: K.sparkSize * s, drag, spread: s * 0.25, rnd,
      warm: hue ? [0.5, 0.8, 1.9] : undefined, cool: hue ? [0.25, 0.06, 0.55] : undefined,
      dir, cone: K.cone ?? 0, curtain: K.curtain, intensity: 1.3
    });
    this.sparks.object.renderOrder = 37;
    this.group.add(this.sparks.object);
    this.streaks = new StreakBurst({
      count: Math.ceil(K.streaks * share), speed: K.streakSpeed.map(v => v * s), life: K.streakLife,
      trail: K.trail, width: K.streakW * s, drag: drag && 0.5, spread: s * 0.2, rnd,
      hot: hue ? [1.5, 2.1, 3.0] : K.fans ? [2.3, 1.45, 0.70] : undefined,
      warm: hue ? [0.45, 0.65, 2.0] : K.fans ? [1.7, 0.55, 0.12] : undefined,
      cool: hue ? [0.30, 0.06, 0.70] : undefined,
      dir, cone: K.cone ?? 0, curtain: K.curtain, intensity: 1.4
    });
    this.streaks.object.renderOrder = 38;
    this.group.add(this.streaks.object);

    // Crater glow: a hot spot that cools over the blast duration
    if (K.crater) {
      this.crater = new THREE.Sprite(new THREE.SpriteMaterial({
        map: getGlowTexture(), color: new THREE.Color(2.4, 0.9, 0.3),
        transparent: true, opacity: 1, blending: THREE.AdditiveBlending, depthWrite: false
      }));
      this.crater.scale.setScalar(s * (K.craterK ?? 0.9));
      this.crater.renderOrder = 34;
      this.group.add(this.crater);
    }

    // Weapon flash scaled by camera distance. PostFX samples reactor
    // exposure directly from battle time. This is only for a blast
    // happening now, not one re-created by a timeline seek
    const spawnAge = ctx.now ? ctx.now() - o.spawnTime : 0;
    this.fresh = spawnAge < 0.5;
    if (K.screenFlash > 0 && ctx.postfx && this.fresh) {
      const d = ctx.camera.position.distanceTo(this.group.position);
      const near = s * 40 * this.k;
      const amt = K.screenFlash * Math.min(1, (near / Math.max(d, 1)) ** 1.2);
      ctx.postfx.triggerFlash(amt);
    }
    this.light = null;
    this.update(ctx.now ? ctx.now() : o.spawnTime, 0);
  }

  /** The gas thrown out with the spall: a few cards of fire, along the surface normal on a hull. */
  _puffs(dir, surface) {
    const { K, scale: s, rnd } = this;
    const out = [], d = new THREE.Vector3();
    for (let i = 0; i < K.puffs; i++) {
      d.set(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).normalize();
      if (dir && surface) d.lerp(dir, 0.35 + 0.6 * (K.cone ?? 0.5) * rnd()).normalize();
      const speed = s * within(K.puffSpeed, rnd()), from = s * 0.18 * Math.cbrt(rnd());
      out.push({
        x: d.x * from, y: d.y * from, z: d.z * from, vx: d.x * speed, vy: d.y * speed, vz: d.z * speed,
        size: s * within(K.puffSize, rnd()), delay: 0.12 * rnd(), life: K.puffLife * (0.55 + 0.45 * rnd()),
        grow: 0.8, turn: rnd() * 6.283, seed: rnd()
      });
    }
    return out;
  }

  /** @returns {boolean} still alive */
  update(now, wallTime) {
    const age = now - this.spawnTime;
    const K = this.K, s = this.scale;
    if (age < 0) { this.group.visible = false; return true; }
    if (age > this.duration) return false;
    this.group.visible = true;
    const k = this._place(age);
    const pixels = (this.ctx.pixelsPerKm?.(this.group.position) ?? Infinity) * k;
    const camPos = this.ctx.camera?.position;
    const sun = this.ctx.scene?.userData?.sun?.dir || null;

    // Flash: instant, then a fast decay. Up close the card would fill the
    // frame, so its size is capped by the camera distance and the fire,
    // front and sparks carry the rest of the blast.
    const cap = camPos ? camPos.distanceTo(this.group.position) * 0.4 / k : Infinity;
    this.flash.set(Math.min(cap, this.flashScale * (0.75 + 0.6 * Math.min(1, age / 0.08) + age)),
      K.core ? K.core.level * Math.exp(-age / K.core.life) : 0, K.flash * Math.exp(-age / K.flashFade));

    const eye = camPos ? camPos.distanceTo(this.group.position) / k : Infinity;
    if (this.card) this._updateFire(age, pixels, sun, eye);
    this.puffs?.setAge(age, 1, sun);
    for (const front of this.fronts) {
      const share = front.userData.share;
      setShockFront(front, blastShellAt(age, s * K.frontR * share, this._s ||= {}, ...K.frontS), SHELL_LEVEL, this.seed * share);
    }
    if (this.ring) {
      const p = Math.min(1, age / K.ringLife), u = this.ring.material.uniforms;
      this.ring.visible = p < 1;
      this.ring.scale.setScalar(s * K.ringR * ringReach(p));
      u.uAge.value = p;
      u.uIntensity.value = 1.6 * (1 - p) * (1 - p) * Math.min(1, age / 0.05);
    }
    this.sparks.setAge(age);
    this.streaks.setAge(age);
    // The additive spark/streak burst piles into a white blowout when the
    // camera sits a few blast radii away; fleet range is unchanged
    const dim = camPos ? blastCloseDim(camPos.distanceTo(this.group.position), s * k) : 1;
    this.sparks.material.uniforms.uIntensity.value = (K.fans ? 1.1 : 1.3) * dim;
    this.streaks.material.uniforms.uIntensity.value = (K.fans ? 1.2 : 1.5) * dim;
    if (this.crater) {
      const p = Math.min(1, age / this.duration);
      // white-hot for the first instants, orange, then a dull red ember
      // (the crater decal carries the heat on for many seconds after)
      const hot = Math.exp(-age / 0.16);
      this.crater.material.opacity = Math.pow(1 - p, 1.5);
      this.crater.material.color.setRGB(2.4 * (1 - p * 0.55) + 1.2 * hot, 0.9 * (1 - p * 0.85) + 2.2 * hot, 0.3 * (1 - p) + 2.1 * hot);
    }
    this._updateLight(age, k);
    return true;
  }

  /**
   * The fireball: ray-marched while it covers enough pixels to show it, the
   * same cloud on a card below that, cross-faded in between.
   */
  _updateFire(age, pixels, sun, eye) {
    const K = this.K;
    const f = fireAt(age, K.fireLife, K.fans ? K.duration : K.fireLife, this._f ||= {});
    const radius = this.scale * K.fireR * (K.fans ? ejectaReach(age) : fireSize(f.phase, K.fireGrow));
    const px = pixels * radius;
    const near = this.fire ? THREE.MathUtils.smoothstep(px, FIRE_CARD_PX, FIRE_MARCH_PX) : 0;
    const inside = fireInside(eye / radius);
    this.fire?.set(f, radius, near, sun, px, inside);
    if (K.fans) {
      this.card.mesh.scale.setScalar(radius);
      updateEjecta(this.fans, age, K.fireLife, radius, pixels, 1 - 0.6 * inside);
    }
    const alpha = (1 - near) * (1 - 0.75 * inside);
    this.card.setAge(age, K.puffs > 0 ? 1 : alpha, sun, K.puffs > 0 ? alpha : 1);
  }

  /**
   * Pool light, in world space. Borrowed only while it shines: a reactor's
   * remnant outlives its light by half a minute, and the pool is small.
   */
  _updateLight(age, k) {
    const K = this.K, s = this.scale;
    const lit = K.light > 0 && age < K.lightLife * 6;
    if (lit && !this.light && !this._dark) {
      this.light = this.ctx.tryLight(K.hue ? 0xffeef8 : 0xffd2a0, 0, s * 60, K.fans ? 4 : 0);
      this._dark = !this.light;     // the pool was dry: no light popping on halfway
    } else if (!lit && this.light) {
      this.ctx.freeLight(this.light);
      this.light = null;
    }
    if (!this.light) return;
    if (K.fans) {
      const white = Math.exp(-age * 3);
      if (K.hue) this.light.color.setRGB(0.35 + white * 0.65, 0.45 + white * 0.55, 1);
      else this.light.color.setRGB(1, 0.35 + white * 0.65, 0.082 + white * 0.918);
    }
    // inverse-square: the same light on a hull drawn k times the size
    this.light.position.copy(this.group.position);
    this.light.distance = s * 60 * k;
    this.light.intensity = K.light * s * s * k * k * Math.exp(-age / K.lightLife);
  }

  /** Position and draw scale for `age` (see the constructor); returns k. */
  _place(age) {
    const pk = this.posK ? this.posK() : 1;
    if (this.anchor) this.origin.copy(this.anchor).addScaledVector(this.offset, pk);
    this.group.position.copy(this.origin).addScaledVector(this.baseVel, age);
    if (this.kitVel) this.group.position.addScaledVector(this.kitVel, age * pk);
    const k = this.sizeK ? this.sizeK() : 1;
    this.k = k;
    this.group.scale.setScalar(k);
    return k;
  }

  dispose() {
    this.ctx.scene.remove(this.group);
    this.flash.dispose();
    this.fire?.dispose();
    this.card?.dispose();
    this.puffs?.dispose();
    if (this.fans) { this.fans.geometry.dispose(); this.fans.material.dispose(); }
    for (const front of this.fronts) front.material.dispose();
    this.ring?.material.dispose();
    this.sparks.dispose();
    this.streaks.dispose();
    if (this.crater) this.crater.material.dispose();
    this.ctx.freeLight(this.light);
    this.light = null;
  }
}

// ---------------------------------------------------------------------------
// Ship destruction: drift (dying hulk) -> reactor breach -> hull breakup
// ---------------------------------------------------------------------------
// A tiny shard costs a draw per paint, lamp and hull material. Draw it
// with its dominant surface in one pass. Keep every plate for a close-up.
function fragment(mesh) {
  const { material: plates, geometry } = mesh;
  if (!geometry.boundingSphere) geometry.computeBoundingSphere();
  const main = geometry.groups.reduce((a, b) => b.count > a.count ? b : a);
  return { mesh, plates, dominant: plates[main.materialIndex], radius: geometry.boundingSphere.radius };
}

function fragmentHeat(piece, pixels, heat, opacity) {
  const { mesh, plates, dominant, radius } = piece;
  mesh.material = pixels * radius < 14 ? dominant : plates;
  for (const m of plates) {
    m.emissiveIntensity = heat;
    m.opacity = opacity;
  }
}

export class ShipDestruction {
  /**
   * @param {Object} ctx  { scene, tryLight, freeLight, postfx, camera, spawnBlast(o) }
   * @param {Object} o    { shipGroup, shipId, position (Vector3 scene units),
   *                        driftVel (Vector3 scene units/s), driftDuration,
   *                        scale, blastScale, spawnTime }
   *
   * `scale` sizes everything that belongs to the hull (chunk kicks,
   * embers) in kit units; all of it is drawn at the hull's live draw scale
   * (render/Scale.js: the wreck pieces sit in groups anchored on the
   * wreck's real, coasting centre and scaled by k each frame). `blastScale`
   * sizes the reactor blast itself, which is real (SceneManager fits it to
   * the engine's blast radius) and is not scaled with the hull.
   */
  constructor(ctx, o) {
    this.ctx = ctx;
    this.shipId = o.shipId;
    this.shipGroup = o.shipGroup;
    this.basePos = o.position.clone();
    this.driftVel = o.driftVel.clone();
    this.driftDuration = o.driftDuration;
    this.scale = o.scale;
    this.blastScale = o.blastScale ?? o.scale;
    this.spawnTime = o.spawnTime;
    this.meltdown = !!o.meltdown;   // overheat: detonates as the 'meltdown' blast
    this.flashPower = o.flashPower ?? 1;
    this.totalDuration = this.driftDuration + WRECK_LIFE;
    this.rnd = mulberry32(Math.floor(o.spawnTime * 131 + 7));
    const rnd = this.rnd;

    this.tumbleAxis = new THREE.Vector3(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).normalize();
    this.tumbleRate = 0.08 + rnd() * 0.14;
    this.initialOrientation = this.shipGroup?.quaternion.clone() || new THREE.Quaternion();
    this.tumble = new THREE.Quaternion();
    this.ignited = false;
    this.chunks = [];
    this.chunkGroup = null;
    this.secondaries = [];   // {t, chunk, fired, offset}
    this.sections = [];      // big torn hull sections (glowing edges)
    this.cloud = null;       // instanced debris cloud
    this.embers = null;      // long-lived ember sparks
    this.hulkPos = this.basePos.clone();
  }

  _ignite() {
    this.ignited = true;
    // Anchor to the recorded detonation time, not the frame that noticed
    // it, so a timeline jump past a death lands mid-sequence
    const now = this.spawnTime + this.driftDuration;
    const g = this.shipGroup;
    const rnd = this.rnd;
    // Detonation point: the reactor, on the drifted, tumbled hulk
    const origin = this.basePos.clone().addScaledVector(this.driftVel, this.driftDuration);
    // the reactor, as a kit-unit offset from the hull centre (world axes)
    const reactorOff = new THREE.Vector3();
    if (g) {
      this.tumble.setFromAxisAngle(this.tumbleAxis, this.tumbleRate * this.driftDuration);
      g.quaternion.copy(this.initialOrientation).multiply(this.tumble);
      reactorOff.copy(g.userData.reactorPos || reactorOff).applyQuaternion(g.quaternion);
    }
    this.wreckOrigin = origin;
    this.reactorOff = reactorOff;
    this.blastPos = origin.clone().addScaledVector(reactorOff, this._k());

    // With real-size hulls the recorded front (BlastShells) runs exactly where
    // the blast's own would: one of them is enough.
    const kind = this.meltdown ? 'meltdown' : 'reactor';
    const recorded = (this.ctx.damage || this.ctx.scene.userData.damageFX)?.timeline?.blasts?.find(b => b.shipId === this.shipId);
    const front = !(recorded && Math.abs(KINDS[kind].frontR * this.blastScale / recorded.radius - 1) < 0.25);
    this.ctx.spawnBlast({
      position: origin.clone().add(reactorOff), anchor: origin, shipId: this.shipId, real: true, front,
      scale: this.blastScale, spawnTime: now, kind, power: this.flashPower,
      baseVel: this.driftVel,
      axis: new THREE.Vector3(0, 0, 1).applyQuaternion(g?.quaternion || new THREE.Quaternion())
    });

    // Hull breakup: the reactor end shreds into chunks, the rest tears into
    // one or two big sections with glowing edges that tumble apart slowly
    if (g) {
      this.chunkGroup = new THREE.Group();
      this.ctx.scene.add(this.chunkGroup);
      const reactorLocal = g.userData.reactorPos || new THREE.Vector3();
      const L = g.userData.size?.length || this.scale;
      const fx = this.ctx.damage || this.ctx.scene.userData.damageFX || null;
      // wear just before the reactor let go (scrub-exact, from the timeline)
      const wear = fx?.wearAt?.(this.shipId, now - 0.05) || null;
      const broken = fx ? breakHull(g, rnd, fx, wear) : null;
      const chunks = broken ? broken.shards : buildDebrisChunks(g, 9 + Math.floor(rnd() * 4), rnd);
      if (broken) {
        const axis = new THREE.Vector3(0, 0, 1).applyQuaternion(g.quaternion);
        for (const sec of broken.sections) {
          // (pieces live in chunkGroup: kit units from the wreck centre)
          const worldCenter = sec.center.clone().applyQuaternion(g.quaternion);
          const away = sec.center.z >= reactorLocal.z ? 1 : -1;
          const kick = this.scale * (0.04 + 0.05 * rnd());
          const lateral = new THREE.Vector3(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).normalize().multiplyScalar(kick * 0.7);
          const vel = new THREE.Vector3().addScaledVector(axis, away * kick * (sec.cutHi > 1e5 ? 1.4 : 0.6)).add(lateral);
          const spinAxis = new THREE.Vector3(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).normalize();
          sec.mesh.position.copy(worldCenter);
          sec.mesh.quaternion.copy(g.quaternion);
          this.chunkGroup.add(sec.mesh);
          const entry = {
            ...fragment(sec.mesh), overlay: sec.overlay, wear: sec.wear, p0: worldCenter, vel, q0: g.quaternion.clone(),
            spinAxis, spinRate: 0.05 + 0.2 * rnd(), heat: 0.9 + 0.4 * rnd()
          };
          this.sections.push(entry);
          // fires along the torn edge
          const tear = new THREE.Vector3(0, 0, sec.cutLo - sec.center.z);
          for (let k = 0; k < 2; k++) {
            this.secondaries.push({
              t: 0.8 + rnd() * 6.0, chunk: entry,
              offset: tear.clone().add(new THREE.Vector3((rnd() - 0.5) * L * 0.08, (rnd() - 0.5) * L * 0.08, 0)),
              scale: this.scale * (0.18 + rnd() * 0.15), kind: rnd() < 0.5 ? 'secondary' : 'pop', fired: false
            });
          }
        }
        this._buildCloud(fx, g, origin, reactorLocal, now, rnd);
      }
      for (const c of chunks) {
        const worldCenter = c.center.clone().applyQuaternion(g.quaternion);
        const radial = c.center.clone().sub(reactorLocal);
        const dist = Math.max(radial.length(), L * 0.05);
        radial.normalize().applyQuaternion(g.quaternion);
        // closer to the reactor = harder kick; smaller pieces fly faster
        const kick = this.scale * (0.12 + 0.5 / (1 + dist / (L * 0.25))) * (0.7 + rnd() * 0.6) / Math.max(0.6, c.size / (L * 0.08));
        const vel = new THREE.Vector3()
          .addScaledVector(radial, kick)
          .add(new THREE.Vector3(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).multiplyScalar(kick * 0.35));
        const spinAxis = new THREE.Vector3(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).normalize();
        const spinRate = (0.4 + rnd() * 1.6) * (L * 0.15 / Math.max(c.size, L * 0.03));
        c.mesh.position.copy(worldCenter);
        c.mesh.quaternion.copy(g.quaternion);
        this.chunkGroup.add(c.mesh);
        this.chunks.push({
          ...fragment(c.mesh), p0: worldCenter, vel, q0: g.quaternion.clone(), spinAxis, spinRate: Math.min(spinRate, 3.0),
          heat: 0.8 + rnd() * 0.8, size: c.size
        });
      }
      // Cook-offs on a few chunks over the next seconds
      const n = 3 + Math.floor(rnd() * 4);
      for (let i = 0; i < n && this.chunks.length; i++) {
        this.secondaries.push({
          t: 0.5 + rnd() * 5.0,
          chunk: this.chunks[Math.floor(rnd() * this.chunks.length)],
          scale: this.scale * (0.3 + rnd() * 0.3),
          fired: false
        });
      }
      g.visible = false;
    }
  }

  /**
   * Instanced debris cloud (hundreds of glowing fragments thrown from the
   * reactor end) plus long-lived embers drifting with the wreck.
   */
  _buildCloud(fx, g, origin, reactorLocal, t0, rnd) {
    const L = g.userData.size?.length || this.scale;
    const W = g.userData.size?.width || L * 0.22;
    const n = Math.round(160 + 40 * (this.scale / 6));
    const cloud = fx.createDebrisSet(n);
    const p = new THREE.Vector3(), v = new THREE.Vector3(), axis = new THREE.Vector3(), dir = new THREE.Vector3();
    for (let i = 0; i < n; i++) {
      // born inside the hull, clustered around the reactor
      const local = new THREE.Vector3((rnd() - 0.5) * W * 0.8, (rnd() - 0.5) * W * 0.8,
        reactorLocal.z + (rnd() - 0.35) * L * (0.25 + 0.6 * rnd()));
      p.copy(local).applyQuaternion(g.quaternion);   // kit units from the wreck centre
      dir.copy(local).sub(reactorLocal);
      if (dir.lengthSq() < 1e-6) dir.set(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5);
      dir.normalize().add(new THREE.Vector3(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).multiplyScalar(0.8)).normalize()
        .applyQuaternion(g.quaternion);
      const speed = this.scale * (0.05 + 0.6 * Math.pow(rnd(), 2.2));
      v.copy(dir).multiplyScalar(speed);
      axis.set(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).normalize();
      const size = L * (0.005 + 0.022 * Math.pow(rnd(), 2.5));
      const flat = rnd() < 0.45;
      cloud.set(i, p, t0, v, 18 + 20 * rnd(), axis, 0.5 + 4 * rnd(),
        size * (flat ? 1.6 : 1), size * (flat ? 0.25 : 0.85), size * (flat ? 1.2 : 1), 0.9 + 1.1 * rnd());
    }
    cloud.flush();
    this.cloud = cloud;

    const share = this.ctx.gfx?.preset?.fxScale ?? 1;
    this.embers = new SparkBurst({
      count: Math.ceil(520 * share), speed: [0.05 * this.scale, 0.55 * this.scale], life: [3, 16],
      size: 0.036 * this.scale, drag: 0.12, spread: L * 0.12, rnd,
      hot: [2.4, 1.6, 0.8], warm: [1.8, 0.6, 0.12], cool: [0.35, 0.05, 0.0], intensity: 1.0
    });
    // A few dozen burning fragments that leave long arcs of light behind
    this.arcs = new StreakBurst({
      count: Math.ceil(90 * share), speed: [0.10 * this.scale, 1.5 * this.scale], life: [2.5, 11],
      trail: 1.3, width: 0.016 * this.scale, drag: 0.14, spread: L * 0.10, rnd,
      hot: [2.6, 1.7, 0.85], warm: [1.8, 0.55, 0.10], cool: [0.45, 0.06, 0.01], intensity: 1.2
    });
    this.emberGroup = new THREE.Group();
    this.emberGroup.add(this.embers.object, this.arcs.object);
    this.ctx.scene.add(this.emberGroup);
  }

  /**
   * @param {number} now       battle time
   * @param {number} delta     wall delta (for the hulk tumble)
   * @param {number} wallTime  wall clock (torch turbulence)
   * @returns {boolean} alive
   */
  update(now, delta, wallTime) {
    const age = now - this.spawnTime;
    const blastAge = age - this.driftDuration;
    const g = this.shipGroup;
    if (age < 0) return true;
    if (blastAge > WRECK_LIFE) return false;

    if (blastAge < 0) {
      // DamageFX heats and vents the coasting hull on the same clock.
      this.hulkPos.copy(this.basePos).addScaledVector(this.driftVel, age);
      if (g) {
        g.visible = true;
        g.position.copy(this.hulkPos);
        this.tumble.setFromAxisAngle(this.tumbleAxis, this.tumbleRate * age);
        g.quaternion.copy(this.initialOrientation).multiply(this.tumble);
      }
      return true;
    }

    if (!this.ignited) this._ignite();
    // The wreck's real centre coasts on; everything that was part of the
    // hull is drawn round it at the hull's draw scale for this frame
    const k = this._k();
    const centre = _dc.copy(this.wreckOrigin).addScaledVector(this.driftVel, blastAge);
    const pixels = (this.ctx.pixelsPerKm?.(centre) ?? Infinity) * k;
    this.blastPos.copy(centre).addScaledVector(this.reactorOff, k);
    if (this.chunkGroup) {
      this.chunkGroup.position.copy(centre);
      this.chunkGroup.scale.setScalar(k);
    }
    if (this.cloud) {
      this.cloud.mesh.position.copy(centre);
      this.cloud.mesh.scale.setScalar(k);
    }

    // Chunks: ballistic, tumbling, cooling from orange-hot to dark
    const fade = blastAge > SHARD_FADE[0] ? Math.max(0, 1 - (blastAge - SHARD_FADE[0]) / (SHARD_FADE[1] - SHARD_FADE[0])) : 1;
    const q = _dq;
    for (const c of this.chunks) {
      c.mesh.visible = fade > 0;
      c.mesh.position.copy(c.p0).addScaledVector(c.vel, blastAge);
      q.setFromAxisAngle(c.spinAxis, c.spinRate * blastAge);
      c.mesh.quaternion.copy(c.q0).multiply(q);
      // white-hot edges cool to a dull ember glow over ~10 s
      const heat = c.heat * (0.75 * Math.exp(-blastAge / 1.6) + 0.25 * Math.exp(-blastAge / 6));
      fragmentHeat(c, pixels, heat * 0.22, fade);
    }
    // Big sections: slow tumble, torn edges glow and cool, long linger
    const secFade = blastAge > WRECK_LIFE - 6 ? Math.max(0, (WRECK_LIFE - blastAge) / 6) : 1;
    for (const sec of this.sections) {
      sec.mesh.position.copy(sec.p0).addScaledVector(sec.vel, blastAge);
      q.setFromAxisAngle(sec.spinAxis, sec.spinRate * blastAge);
      sec.mesh.quaternion.copy(sec.q0).multiply(q);
      const heat = sec.heat * (1.5 * Math.exp(-blastAge / 2.2) + 0.75 * Math.exp(-blastAge / 11));
      fragmentHeat(sec, pixels, heat * 0.03, secFade);
      if (sec.overlay) {
        sec.overlay.material.uniforms.uHeat.value = heat;
        sec.overlay.material.uniforms.uFade.value = secFade;
      }
      if (sec.wear) {
        // Metal over the core cools in place on the separating wreck.
        sec.wear.material.opacity = secFade;
        sec.wear.userData.uniforms.uHeat.value = sec.wear.userData.heat * Math.exp(-blastAge / 3.2);
      }
    }
    if (this.embers) {
      this.emberGroup.position.copy(this.blastPos);
      this.emberGroup.scale.setScalar(k);
      this.embers.setAge(blastAge);
      this.arcs.setAge(blastAge);
    }
    for (const s of this.secondaries) {
      if (s.fired || s.t > blastAge) continue;
      s.fired = true;
      const kind = s.kind || 'secondary';
      if (blastAge - s.t < KINDS[kind].duration) {
        // on its chunk: a kit-unit offset from the wreck centre at that time
        const anchor = this.wreckOrigin.clone().addScaledVector(this.driftVel, s.t);
        const pos = s.chunk.p0.clone().addScaledVector(s.chunk.vel, s.t);
        if (s.offset) {
          q.setFromAxisAngle(s.chunk.spinAxis, s.chunk.spinRate * s.t);
          _dv.copy(s.offset).applyQuaternion(q).applyQuaternion(s.chunk.q0);
          pos.add(_dv);
        }
        this.ctx.spawnBlast({ position: pos.add(anchor), anchor, shipId: this.shipId, scale: s.scale,
          spawnTime: this.spawnTime + this.driftDuration + s.t, kind, baseVel: this.driftVel, kitVel: s.chunk.vel });
      }
    }
    return true;
  }

  /** Draw scale of the hull this wreck was (scene km per kit unit, live). */
  _k() {
    return this.shipGroup?.userData.k ?? this.ctx.kOf?.(this.shipId) ?? 1;
  }

  /** World position of the wreck centre (camera framing, beams). */
  get position() {
    return this.ignited && this.blastPos ? this.blastPos : this.hulkPos;
  }

  dispose() {
    if (this.chunkGroup) {
      this.ctx.scene.remove(this.chunkGroup);
      for (const c of [...this.chunks, ...this.sections]) {
        c.mesh.geometry.dispose();
        for (const m of c.plates) m.dispose();
        if (c.overlay) { c.overlay.geometry.dispose(); c.overlay.material.dispose(); }
        if (c.wear) { c.wear.geometry.dispose(); c.wear.material.dispose(); }
      }
    }
    if (this.cloud) this.cloud.dispose();
    if (this.embers) {
      this.ctx.scene.remove(this.emberGroup);
      this.embers.dispose();
      this.arcs.dispose();
    }
    if (this.shipGroup) this.shipGroup.visible = false;
  }
}

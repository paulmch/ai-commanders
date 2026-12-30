import * as THREE from 'three';
import { projectileImpactTime } from '../BattleLoader.js';
import * as BufferGeometryUtils from 'three/addons/utils/BufferGeometryUtils.js';
import {
  buildDamageTimeline, shipStateAt, marksUpTo, damageStateAt, ventLife, localBasis,
  hash01, SPALL_LIFE, impactScale, hullWearAt, washAt, worldToLocalDir, reactorPulseAt, breachBurn, burnFeed, shipBurnAt
} from '../DamageTimeline.js';
import { getNoiseTexture, getPuffTexture, getGlowTexture, mulberry32 } from './Textures.js';
import { VENT_TYPE, ventGeometry, ventMaterial, writeVentFlow, setVentDrawRange } from './VentPlume.js';
import { buildDebrisChunks } from './Hulls.js';
import { HullWear, createWearMaterial, newScars, scarsAt } from './HullWear.js';
import { HEAT_GLSL, damageClock, disposeDamageTextures, shardTexture } from './DamageLook.js';
import {
  aimCraters, alongAngle, bindCraterStamps, blankSkin, craterMaterial, decalFrame, exitLook, mountLook, plateDetail, setCraterTier, tornPlate, woundLook, WOUND, WoundSkin
} from './Craters.js';
import { prepareCraterStamps } from './CraterStamps.js';
import { HullCells } from './HullCells.js';
import { tooSmall } from './FleetHull.js';
import {
  ARC_HZ, FIRE_CAP, arcGeometry, arcMaterial, fireGeometry, fireMaterial, sparkGeometry, sparkMaterial, strikeArcs
} from './HullFire.js';
import { bakeScale, FREE_TRUE_K, trueK } from './Scale.js';
import { hullQuat } from '../HullFrame.js';
import { torpedoEntry } from './TorpedoContact.js';
import { spinalMuzzleInto } from './WeaponTimeline.js';
import { arcsFor } from './TurretArcs.js';
import { deployProgress, easeDeploy } from './Heat.js';
import { SPRAY_S, WingDamage, warmWings, wingEvents } from './WingDamage.js';
import { TornBells, warmBells } from './TornBells.js';
import { BlastShells } from './BlastShell.js';
import { engineStateAt, shipDetonationTime } from '../DamageTimeline.js';
import { RAGGED, SOLID, aimTornEnd, cutPart, outline, tearLine, unbury, tornEndMaterial, tornGeometry } from './TornEnds.js';

/** A penetrating torpedo exits only through less hull than this many beams. */
export const EXIT_MAX_BEAMS = 1.6;
/** Seconds between a torpedo's entry flash and its exit jet. */
export const EXIT_JET_DELAY_S = 0.06;
/** How long before a hit its wound may be worked out (DamageFX._prepare). */
export const PREPARE_S = 4;
/** Where the fire and the sparks of a wound start, in its rim radii. */
const RIM = 0.6;

/** A destroyed mount keeps spitting sparks this long, thinning out. */
export const MOUNT_VENT_S = 26;
const MOUNT_VENT_STEP = 1.15;

/**
 * Spark spits of a destroyed mount: the k-th one fires at this battle time
 * after the mount died, or -1 when the thinning vent skips it. Pure.
 */
export function mountVentTime(seed, k) {
  const n = Math.floor(MOUNT_VENT_S / MOUNT_VENT_STEP);
  if (k < 0 || k >= n) return -1;
  if (hash01(seed, 4100 + k) > 1 - 0.85 * (k / n)) return -1;
  return 0.7 + k * MOUNT_VENT_STEP + 0.6 * hash01(seed, 4200 + k);
}

/**
 * Persistent battle damage: everything that stays on or around a hull
 * after a hit lands (the instant impact flash belongs to the projectile
 * renderer).
 *
 *  - glowing craters that cool from white-orange to black scorch
 *  - instanced spall chunks thrown off the impact, cooling as they tumble
 *  - venting jets from breaches (atmosphere / fuel / coolant) that bleed down
 *  - electrical sparks and arcs, failing lights on a badly hurt hull
 *  - a smoke-and-ember trail behind heavily damaged ships
 *  - holed, drained and torn-off radiator wings (WingDamage.js; event-driven
 *    where the recording names the panel: radiator_damaged)
 *  - wrecked mounts: a destroyed gun battery loses its cradle and barrels,
 *    cooks off once and keeps a scorched crater on its ring
 *  - the persistent part of every weapon hit (kinetic strike, breach,
 *    pierce, graze, legacy warhead), on the displayed hull at the crater
 *  - cumulative hull wear (HullWear): armour stripped per section, soot,
 *    a local hot spot and escaping coolant as the reactor fails
 *  - hull breakup helpers for ShipDestruction: 2-3 big sections with
 *    glowing torn edges, an instanced debris cloud
 *
 * Every visual is a pure function of battle time: the DamageTimeline says
 * what exists at t, shaders hide what hasn't happened yet, so scrubbing
 * backward removes damage and seeking forward lands mid-sequence.
 */

const PREMULT = {
  transparent: true, depthWrite: false, blending: THREE.CustomBlending,
  blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendEquation: THREE.AddEquation
};
const ADDITIVE = {
  transparent: true, depthWrite: false, blending: THREE.CustomBlending,
  blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, blendEquation: THREE.AddEquation
};

// Axial offset (lengths from the core), azimuth, fraction of fuse elapsed.
// The inner seals fail first. Leave dark gaps between the larger ruptures.
const REACTOR_PORTS = [
  [ 0.000,  1.97, 0.00], [ 0.011, -1.12, 0.10],
  [-0.022,  0.22, 0.25], [ 0.038, -2.95, 0.39],
  [-0.034, -0.56, 0.55], [ 0.061,  1.12, 0.66],
  [-0.056,  2.71, 0.76], [ 0.087, -1.96, 0.87]
];
const VENT_CAP = 40;
const SPARK_EMITTERS = 8;
const SPARKS_PER = 14;
const SMOKE_DT = 0.1;
const SMOKE_LIFE = 6.5;
const SMOKE_CAP = 72;
const SPALL_BLOCK = 32;
const SPALL_BLOCKS = 128;
// Longest-lived strike preset (legacy warhead, 5.5 s) plus margin: the
// window in which a strike blast is (re)spawned at its recorded age
const STRIKE_WINDOW = 6;
const WRECK_CAP = 12;
/** Frozen vapour round a hole: how much of what comes out of it settles there. */
const VENT_FROST = { atmo: 0.9, coolant: 0.8, fuel: 0.65 };
/** A round that came out again on the far side (older recordings: a torpedo's breach, if the hull is narrow). */
const goesThrough = (m) => m.throughPenetration === true || (m.throughPenetration === undefined && m.strike === 'breach');
// Hull-local outward normal of each radiator side (+X is port in lookAt's frame)

const _v = new THREE.Vector3();
const _v2 = new THREE.Vector3();
const _c = new THREE.Vector3(), _cd = new THREE.Vector3();
const _ho = new THREE.Vector3();
const _hd = new THREE.Vector3();
const _inv = new THREE.Matrix4();
const _q = new THREE.Quaternion();
const _q2 = new THREE.Quaternion();
const _m = new THREE.Matrix4();
const _sphere = new THREE.Sphere();
const _s = new THREE.Vector3();
const _Z = new THREE.Vector3(0, 0, 1);
const _Y = new THREE.Vector3(0, 1, 0);
const _basis = { x: [0, 0, 0], y: [0, 0, 0], z: [0, 0, 0] };

// ---------------------------------------------------------------------------
// Materials (shared across ships: one program each, compiled at warm-up)
// ---------------------------------------------------------------------------
function smokeMaterial(uNow) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uNow, uLife: { value: SMOKE_LIFE },
      uPuff: { value: getPuffTexture(1) }, uGlow: { value: getGlowTexture() }
    },
    vertexShader: /* glsl */`
      attribute vec4 aS0;   // p0.xyz, t0
      attribute vec4 aS1;   // vel.xyz, size
      attribute vec4 aS2;   // seed, ember, level, rot
      uniform float uNow;
      uniform float uLife;
      varying vec2 vUv;
      varying float vA;
      varying float vKind;
      varying float vSeed;
      varying float vAge;
      #include <common>
      #include <logdepthbuf_pars_vertex>
      void main() {
        float age = uNow - aS0.w;
        float f = age / uLife;
        float ember = aS2.y;
        vec3 c = aS0.xyz + aS1.xyz * age;
        float size = aS1.w * (ember > 0.5 ? (1.0 - 0.7 * f) : (0.4 + 1.7 * sqrt(max(f, 0.0))));
        vec4 mv = modelViewMatrix * vec4(c, 1.0);
        float rot = aS2.w + age * (aS2.x - 0.5) * 0.5;
        vec2 q = position.xy;
        q = vec2(q.x * cos(rot) - q.y * sin(rot), q.x * sin(rot) + q.y * cos(rot));
        mv.xy += q * size;
        gl_Position = projectionMatrix * mv;
        vUv = uv;
        vKind = ember;
        vSeed = aS2.x;
        vAge = age;
        // A puff past its life (f > 1) must be hidden by the live test, not
        // by its alpha: pow(1 - f, 1.4) of the negative base is NaN on GPUs,
        // 0 * NaN is NaN, NaN <= 0.002 is false, and the billboard was drawn
        // as a NaN square that bloom grew into black blocks (SwiftShader
        // returns |x|^y and hid it). The base is clamped as well.
        bool live = age >= 0.0 && f <= 1.0;
        float fl = clamp(f, 0.0, 1.0);
        vA = aS2.z * (ember > 0.5 ? exp(-max(age, 0.0) / 0.9) : smoothstep(0.0, 0.06, fl) * pow(1.0 - fl, 1.4));
        if (!live || vA <= 0.002) { vA = 0.0; gl_Position = vec4(0.0, 0.0, -2.0, 1.0); }
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: /* glsl */`
      uniform sampler2D uPuff;
      uniform sampler2D uGlow;
      varying vec2 vUv;
      varying float vA;
      varying float vKind;
      varying float vSeed;
      varying float vAge;
      #include <common>
      #include <logdepthbuf_pars_fragment>
      ${HEAT_GLSL}
      void main() {
        #include <logdepthbuf_fragment>
        if (vKind > 0.5) {
          float g = texture2D(uGlow, vUv).a * vA;
          gl_FragColor = vec4(heatRamp(0.35 + 0.75 * vA) * g * 1.4, 0.0);
          return;
        }
        float a = texture2D(uPuff, vUv).a * vA * 0.32;
        vec3 col = vec3(0.15, 0.18, 0.21) * (0.7 + 0.5 * vSeed);
        col += vec3(0.54, 0.22, 0.08) * exp(-vAge * 3.0);
        gl_FragColor = vec4(col * a, a * 0.75);
      }`,
    ...PREMULT
  });
}

function debrisMaterial(uNow) {
  const mat = new THREE.MeshStandardMaterial({
    color: 0x7d8189, roughness: 0.5, metalness: 0.8, flatShading: true, envMapIntensity: 0.9
  });
  mat.onBeforeCompile = (sh) => {
    sh.uniforms.uNow = uNow;
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', `#include <common>
        attribute vec4 aD0;   // p0.xyz (world), t0
        attribute vec4 aD1;   // vel.xyz (world units/s), life
        attribute vec4 aD2;   // spin axis.xyz, rate
        attribute vec4 aD3;   // shard scale.xyz, heat
        uniform float uNow;
        varying float vDebrisHeat;
        vec3 dmgRot(vec3 v, vec3 k, float a) {
          float c = cos(a), s = sin(a);
          return v * c + cross(k, v) * s + k * dot(k, v) * (1.0 - c);
        }`)
      .replace('#include <begin_vertex>', `
        float dAge = uNow - aD0.w;
        float dOn = step(0.0, dAge) * step(dAge, aD1.w);
        float dShrink = 1.0 - smoothstep(0.7, 1.0, dAge / max(aD1.w, 0.01));
        vec3 transformed = dmgRot(position * aD3.xyz, aD2.xyz, aD2.w * dAge) * (dOn * dShrink)
          + aD0.xyz + aD1.xyz * dAge;
        vDebrisHeat = dOn * aD3.w * exp(-max(dAge, 0.0) / (0.4 + 1.1 * aD3.w));`);
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', `#include <common>
        varying float vDebrisHeat;`)
      .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
        totalEmissiveRadiance += vec3(2.4, 0.85, 0.2) * vDebrisHeat * vDebrisHeat + vec3(0.7, 0.1, 0.02) * vDebrisHeat;`);
  };
  mat.customProgramCacheKey = () => 'damage-debris-v1';
  return mat;
}

/** Additive glow on torn hull edges: same geometry, drawn over the section. */
/** Peak radiance scale of the plume-wash glow (heat ramp x this; scene HDR). */
export const WASH_GLOW = 1.25;

/**
 * Plume-wash glow: drawn over the hull with the hull's own geometry. The
 * face normal comes from screen-space derivatives of the hull-local
 * position, so it follows whatever plating the hull kit builds.
 */
function washMaterial() {
  return new THREE.ShaderMaterial({
    extensions: { derivatives: true },
    uniforms: {
      uNoise: { value: getNoiseTexture() }, uShard: { value: shardTexture() }, uDir: { value: new THREE.Vector3(0, 0, 1) },
      uHeat: { value: 0 }, uSpan: { value: 1 }, uSeed: { value: 0 }, uGain: { value: WASH_GLOW }
    },
    vertexShader: /* glsl */`
      uniform float uSpan;
      varying vec3 vLocal;
      #include <common>
      #include <logdepthbuf_pars_vertex>
      void main() {
        vLocal = position;
        // clear of the skin that carries the craters (Craters.js LIFT)
        vec4 mvPosition = modelViewMatrix * vec4(position + normal * uSpan * 0.003, 1.0);
        gl_Position = projectionMatrix * mvPosition;
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: /* glsl */`
      uniform sampler2D uNoise;
      uniform sampler2D uShard;
      uniform vec3 uDir;
      uniform float uHeat;
      uniform float uSpan;
      uniform float uSeed;
      uniform float uGain;
      varying vec3 vLocal;
      #include <common>
      #include <logdepthbuf_pars_fragment>
      ${HEAT_GLSL}
      void main() {
        #include <logdepthbuf_fragment>
        // face normal from screen-space derivatives; an edge-on facet gives a
        // zero cross product, and normalize(0) is NaN (an additive NaN pixel
        // turns black and bloom grows it into a square): skip those
        vec3 c = cross(dFdx(vLocal), dFdy(vLocal));
        float c2 = dot(c, c);
        if (!(c2 > 1e-30)) discard;
        vec3 n = c * inversesqrt(c2);
        float facing = dot(n, uDir);              // 1 = square to the jet
        if (facing < 0.03) discard;
        // hottest where the jet axis (through the hull centre) meets the plating
        vec3 off = vLocal - uDir * dot(vLocal, uDir);
        float r = length(off) / uSpan;
        float spot = exp(-r * r * 1.5);
        // plating heats unevenly: slab-sized patches and a finer grain
        vec3 an = abs(n);
        vec2 q = ((an.x >= an.y && an.x >= an.z) ? vLocal.zy : an.y >= an.z ? vLocal.zx : vLocal.xy) / uSpan;
        float n1 = texture2D(uNoise, q * 0.27 + uSeed).r;
        vec4 sh = texture2D(uShard, q * 0.42 + uSeed * 1.7);
        float scale = 0.50 + 0.70 * n1 + 0.26 * (sh.g - 0.5) + 0.42 * (1.0 - smoothstep(0.02, 0.15, sh.r)) + 0.3 * (sh.a - 0.3);
        float h = uHeat * pow(facing, 1.3) * (0.22 + 0.78 * spot) * scale;
        if (h < 0.04) discard;
        // a dull-red plate barely shows in sunlight; the glow takes over as it climbs
        gl_FragColor = vec4(heatRamp(h) * smoothstep(0.04, 0.4, h) * uGain, 1.0);
      }`,
    depthFunc: THREE.LessEqualDepth,
    ...ADDITIVE
  });
}

function edgeGlowMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: {
      uNoise: { value: getNoiseTexture() }, uShard: { value: shardTexture() }, uCutLo: { value: -1e6 }, uCutHi: { value: 1e6 },
      uEdgeW: { value: 0.3 }, uHeat: { value: 0 }, uSeed: { value: 0 }, uFade: { value: 1 }
    },
    vertexShader: /* glsl */`
      varying vec3 vLocal;
      #include <common>
      #include <logdepthbuf_pars_vertex>
      void main() {
        vLocal = position;
        vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
        gl_Position = projectionMatrix * mvPosition;
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: /* glsl */`
      uniform sampler2D uNoise;
      uniform sampler2D uShard;
      uniform float uCutLo;
      uniform float uCutHi;
      uniform float uEdgeW;
      uniform float uHeat;
      uniform float uSeed;
      uniform float uFade;
      varying vec3 vLocal;
      #include <logdepthbuf_pars_fragment>
      ${HEAT_GLSL}
      void main() {
        #include <logdepthbuf_fragment>
        float d = min(abs(vLocal.z - uCutLo), abs(vLocal.z - uCutHi));
        float n = texture2D(uNoise, vLocal.xy * 0.45 + vec2(vLocal.z * 0.23, uSeed)).r;
        vec4 sh = texture2D(uShard, vLocal.xy * 0.31 + vec2(uSeed * 1.7, vLocal.z * 0.27));
        float g = exp(-d / (uEdgeW * (0.35 + 0.9 * n + 0.5 * sh.g)));
        float h = uHeat * g * (0.45 + 0.75 * sh.a + 0.5 * (1.0 - smoothstep(0.02, 0.16, sh.r)));
        if (h < 0.02) discard;
        gl_FragColor = vec4(heatRamp(h) * smoothstep(0.02, 0.12, h) * uFade, 1.0);
      }`,
    depthFunc: THREE.LessEqualDepth,
    ...ADDITIVE
  });
}

/** Irregular low-poly shard (indexed so vertex jitter keeps faces closed). */
function chunkGeometry() {
  let g = new THREE.IcosahedronGeometry(1, 0);
  g.deleteAttribute('normal');
  g.deleteAttribute('uv');
  g = BufferGeometryUtils.mergeVertices(g);
  const rnd = mulberry32(4242);
  const p = g.attributes.position;
  for (let i = 0; i < p.count; i++) {
    const k = 0.6 + 0.7 * rnd();
    p.setXYZ(i, p.getX(i) * k, p.getY(i) * (0.5 + 0.6 * rnd()), p.getZ(i) * k);
  }
  g.computeVertexNormals();
  return g;
}

function billboardGeometry(count, attrs) {
  const base = new THREE.PlaneGeometry(1, 1);
  const g = new THREE.InstancedBufferGeometry();
  g.index = base.index;
  g.setAttribute('position', base.attributes.position);
  g.setAttribute('uv', base.attributes.uv);
  for (const name of attrs) g.setAttribute(name, new THREE.InstancedBufferAttribute(new Float32Array(count * 4), 4));
  g.instanceCount = count;
  return g;
}

// ---------------------------------------------------------------------------
// Instanced debris: one InstancedMesh, motion evaluated on the GPU
// ---------------------------------------------------------------------------
export class DebrisSet {
  constructor(fx, capacity) {
    this.capacity = capacity;
    const base = fx.chunkGeom;
    const g = new THREE.BufferGeometry();
    g.index = base.index;
    g.setAttribute('position', base.attributes.position);
    g.setAttribute('normal', base.attributes.normal);
    this.attrs = {};
    for (const name of ['aD0', 'aD1', 'aD2', 'aD3']) {
      const arr = new Float32Array(capacity * 4);
      const a = new THREE.InstancedBufferAttribute(arr, 4);
      a.setUsage(THREE.DynamicDrawUsage);
      g.setAttribute(name, a);
      this.attrs[name] = a;
    }
    // life 0 everywhere = hidden until written
    this.mesh = new THREE.InstancedMesh(g, fx.debrisMat, capacity);
    this.mesh.count = 0;
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 5;
    this.dirtyLo = Infinity;
    this.dirtyHi = -1;
  }

  /** Write instance i: world p0 at spawn time t0, velocity, spin, shard size, heat. */
  set(i, p0, t0, vel, life, axis, rate, sx, sy, sz, heat) {
    const A = this.attrs;
    let o = i * 4;
    A.aD0.array[o] = p0.x; A.aD0.array[o + 1] = p0.y; A.aD0.array[o + 2] = p0.z; A.aD0.array[o + 3] = t0;
    A.aD1.array[o] = vel.x; A.aD1.array[o + 1] = vel.y; A.aD1.array[o + 2] = vel.z; A.aD1.array[o + 3] = life;
    A.aD2.array[o] = axis.x; A.aD2.array[o + 1] = axis.y; A.aD2.array[o + 2] = axis.z; A.aD2.array[o + 3] = rate;
    A.aD3.array[o] = sx; A.aD3.array[o + 1] = sy; A.aD3.array[o + 2] = sz; A.aD3.array[o + 3] = heat;
    if (i >= this.mesh.count) this.mesh.count = i + 1;
    if (i < this.dirtyLo) this.dirtyLo = i;
    if (i > this.dirtyHi) this.dirtyHi = i;
  }

  hide(i) {
    this.attrs.aD1.array[i * 4 + 3] = 0;
    if (i < this.dirtyLo) this.dirtyLo = i;
    if (i > this.dirtyHi) this.dirtyHi = i;
  }

  flush() {
    if (this.dirtyHi < 0) return;
    // Blocks can expire out of order. Keep live indices stable, but never
    // run the debris vertex shader over the unused tail of the pool.
    const life = this.attrs.aD1.array;
    let n = this.mesh.count;
    while (n > 0 && life[n * 4 - 1] === 0) n--;
    this.mesh.count = n;
    for (const a of Object.values(this.attrs)) {
      if (a.addUpdateRange) a.addUpdateRange(this.dirtyLo * 4, (this.dirtyHi - this.dirtyLo + 1) * 4);
      a.needsUpdate = true;
    }
    this.dirtyLo = Infinity;
    this.dirtyHi = -1;
  }

  dispose() {
    this.mesh.geometry.dispose();
    this.mesh.dispose?.();
  }
}

/**
 * First mark index to re-resolve after a backward seek to `t`: vent slots
 * (vent order % ventCap) wrap, so the last `cap` of them up to t are replayed.
 */
export function rewindStart(ventMarks, t, resolved, ventCap) {
  if (ventMarks.length <= ventCap) return resolved;
  const k = marksUpTo(ventMarks, t);
  return k > 0 ? Math.min(resolved, ventMarks[Math.max(0, k - ventCap)].index) : resolved;
}

/** Cosine of the angle a mark's round came in at, from the normal `n` of the plate it struck. */
function incidence(m, n) {
  const d = Array.isArray(m.hitDir) ? m.hitDir : null, l = d ? Math.hypot(...d) : 0;
  return l > 1e-6 ? Math.abs(n.x * d[0] + n.y * d[1] + n.z * d[2]) / l : Math.cos((m.angle || 0) * Math.PI / 180);
}

/** A hull's plating in cells. It depends on the hull kit alone, so it outlives a live-mode timeline rebuild. */
const _cells = new WeakMap();
function cellsOf(group, parts, W) {
  if (!_cells.has(group)) _cells.set(group, new HullCells(parts, W));
  return _cells.get(group);
}

/** Empty smoke ring slot: t0 far in the future (hidden), no stale data. */
function clearSmokeSlot(S0, S1, S2, slot) {
  const o = slot * 4;
  for (let j = 0; j < 4; j++) { S0[o + j] = 0; S1[o + j] = 0; S2[o + j] = 0; }
  S0[o + 3] = 1e9;
}

// ---------------------------------------------------------------------------
// Per-ship view: craters, vents, sparks, arcs, smoke, flicker, radiators
// ---------------------------------------------------------------------------
/**
 * The box hit marks are laid out in: the plating, and the hull's gun as far
 * as the simulation has it, so that marks stay put however long the barrel
 * is drawn.
 */
export function markBox(parts, shipType) {
  const box = new THREE.Box3();
  for (const { geom } of parts) {
    if (!geom.boundingBox) geom.computeBoundingBox();
    box.union(geom.boundingBox);
  }
  const gun = arcsFor(shipType)?.mounts.find(m => m.kind === 'spinal');
  if (gun) box.max.z = Math.max(box.max.z, gun.pos[0] / 1000 / trueK(shipType));
  return box;
}

class ShipView {
  constructor(fx, sd, group) {
    this.fx = fx;
    this.sd = sd;
    this.id = sd.id;
    this.group = group;
    const ud = group.userData;
    this.L = ud.size?.length || 8;
    this.W = ud.size?.width || 1.8;
    this.seed = sd.seed;
    this.resolved = 0;              // marks resolved so far (in time order)
    this.state = {};
    this.ventMarks = sd.marks.filter(m => ventLife(m) > 0);
    // the leaner effect meshes: phones, and the low tier anywhere
    this.lite = !!fx.sm?.gfx?.mobile || fx.sm?.gfx?.preset?.hullDetail === 0;
    this._buildPartIndex();

    // Everything that marks the plating, in time order: hits, the holes on
    // the far side of what went clean through, knocked-out mounts. One skin
    // per ship draws all of it (render/Craters.js). The material is this
    // ship's own (its reactor lights the holes from inside), the program is
    // shared by all of them.
    this.scars = null;
    this.woundList = [
      ...sd.marks.map(m => ({ t: m.t, mark: m })),
      ...sd.marks.filter(goesThrough).map(m => ({ t: m.t + EXIT_JET_DELAY_S, exitOf: m })),
      ...(sd.wrecks || []).map((w, i) => ({ t: w.t, wreck: i, kind: w.kind })).filter(w => w.kind !== 'radiator').slice(0, WRECK_CAP)
    ].sort((a, b) => a.t - b.t);
    this.craterMat = fx.uNow ? fx.newCraterMaterial() : fx.craterMat;   // (no clock: tests without a renderer)
    this.craters = new THREE.Mesh(undefined, this.craterMat);
    this.craters.frustumCulled = false;
    this.craters.renderOrder = 6;
    this.craters.visible = false;
    this.craters.userData.damageFx = true;
    this.craters.onBeforeRender = aimCraters;
    this._newSkin();
    group.add(this.craters);

    // Geometry and slot count are bounded even for long, dense battles.
    if (this.ventMarks.length) {
      const vcap = Math.min(VENT_CAP, this.ventMarks.length);
      this.ventCap = vcap;
      this.ventSlots = [];
      this.ventDrawn = new Array(vcap);
      const vg = ventGeometry(vcap, this.lite);
      this.ventAttr = vg.attributes.aVent;
      this.flowAttr = vg.attributes.aFlow;
      this.vents = new THREE.InstancedMesh(vg, fx.ventMat, vcap);
      this.vents.frustumCulled = false;
      this.vents.renderOrder = 22;
      this.vents.count = 0;
      this.vents.visible = false;
      this.vents.userData.damageFx = true;
      group.add(this.vents);
    }
    this._makeWings();
    this._makeBells();
    this.sparks = null;
    this.arcs = null;
    this.smoke = null;
    this.emitterCount = -1;
    this.arcCycle = -1;
    this.lastNow = -Infinity;
    // the wear skin outlives a live-mode timeline rebuild (DamageFX.setRecording)
    this.wear = fx._takeWear(sd.id, group, sd.seed);
    this.wearIn = { armor: { nose: 1, lateral: 1, tail: 1 } };
    this.wrecks = null;             // resolved mounts (lazy: _assignWrecks)
  }

  /** Start the skin over: at first, and when the graphics tier changes what stands on it. */
  _newSkin() {
    const had = this.skin;
    this.skin = new WoundSkin(cellsOf(this.group, this.parts, this.W), this.W, this.woundList.length);
    this.skinDetail = plateDetail(this.fx.sm?.gfx?.preset);
    this.woundsSet = 0;
    this.craters.geometry.dispose();
    this.craters.geometry = this.skin.geometry;
    had?.dispose();
    const u = this.craterMat.userData.uniforms;
    if (!u) return;
    u.uTable.value = this.skin.table;
    u.uTexel.value.set(1 / this.skin.table.image.width, 1 / this.skin.table.image.height);
    u.uW.value = this.W;
  }

  _buildPartIndex() {
    // The fixed gun swings: marks stay on the plating round it
    this.parts = (this.group.userData.parts || []).filter(p => p.geom?.attributes?.position && !p.spinal);
    this.bbox = markBox(this.parts, this.group.userData.shipType);
    if (!this.parts.length) {
      this.bbox.min.set(-this.W / 2, -this.W / 2, -this.L / 2);
      this.bbox.max.set(this.W / 2, this.W / 2, this.L / 2);
    }
  }

  /** Nearest surface hit along a ship-local ray, or null. */
  _cast(o, d) {
    const fx = this.fx;
    const ray = fx.raycaster.ray;
    ray.origin.copy(o);
    ray.direction.copy(d);
    if (!this.parts.length) return this._castMeshes(o, d);
    const cands = fx._cands;
    cands.length = 0;
    for (let i = 0; i < this.parts.length; i++) {
      const box = this.parts[i].geom.boundingBox;
      // A ray starting inside a part's bounds can meet its surface at
      // once. intersectBox alone returns the far exit in that case, which
      // would let an intervening beam hide the nearest candidate.
      if (box.containsPoint(o)) cands.push(i, 0);
      else if (ray.intersectBox(box, _v2)) cands.push(i, _v2.distanceTo(o));
    }
    // insertion sort by distance (pairs)
    for (let i = 2; i < cands.length; i += 2) {
      const pi = cands[i], pd = cands[i + 1];
      let j = i - 2;
      while (j >= 0 && cands[j + 1] > pd) { cands[j + 2] = cands[j]; cands[j + 3] = cands[j + 1]; j -= 2; }
      cands[j + 2] = pi; cands[j + 3] = pd;
    }
    let best = null;
    const hits = fx._hits;
    for (let i = 0; i < cands.length; i += 2) {
      if (best && cands[i + 1] > best.distance) break;
      hits.length = 0;
      fx.probe.geometry = this.parts[cands[i]].geom;
      fx.probe.raycast(fx.raycaster, hits);
      for (const h of hits) if (!best || h.distance < best.distance) best = h;
    }
    if (!best) return null;
    const n = best.face ? best.face.normal.clone() : d.clone().negate();
    if (n.dot(d) > 0) n.negate();
    return { p: best.point.clone(), n };
  }

  _castMeshes(o, d) {
    const g = this.group;
    g.updateWorldMatrix(true, true);
    const meshes = [];
    g.traverse(c => { if (c.isMesh && !c.isInstancedMesh && !c.userData.damageFx && c.parent === g) meshes.push(c); });
    const rc = this.fx.raycaster;
    rc.ray.origin.copy(o).applyMatrix4(g.matrixWorld);
    rc.ray.direction.copy(d).transformDirection(g.matrixWorld);
    const hits = rc.intersectObjects(meshes, false);
    if (!hits.length) return null;
    const h = hits[0];
    const p = g.worldToLocal(h.point.clone());
    const n = h.face ? h.face.normal.clone() : d.clone().negate();
    if (n.dot(d) > 0) n.negate();
    return { p, n };
  }

  /** Surface point + normal (ship-local) for a mark; cached on the mark. */
  resolve(m) {
    if (m._res && m._resGroup === this.group) return m._res;
    let fitting = null;
    if (m.fitting && m.ordnanceId) {
      if (!this.wrecks && this.sd.wrecks?.length) this._assignWrecks();
      fitting = this.wrecks?.find(x => x.ordnanceId === m.ordnanceId && x.local);
    }
    const bb = this.bbox;
    const ca = Math.cos(m.aim.azimuth), sa = Math.sin(m.aim.azimuth);
    const hx = Math.max(Math.abs(bb.min.x), bb.max.x), hy = Math.max(Math.abs(bb.min.y), bb.max.y);
    const o = new THREE.Vector3(), d = new THREE.Vector3();
    let hit = null;
    const len = bb.max.z - bb.min.z, mid = (bb.max.z + bb.min.z) / 2;
    const aim = new THREE.Vector3();
    const ray = m.hitDir && d.fromArray(m.hitDir).lengthSq() > 1e-6;
    if (ray) d.normalize();
    const incoming = () => this._cast(o.copy(aim).addScaledVector(d, -(len + hx + hy + 1)), d);
    if (fitting) {
      // A damaged mount can be on the far side of the hull. Keep its
      // wreck there, but stop the incoming round on intervening plating.
      aim.copy(fitting.local);
      const skin = ray && incoming();
      if (skin && o.subVectors(skin.p, aim).dot(d) < 0) hit = skin;
      else if (!ray || fitting.normal.dot(d) <= 0) hit = { p: aim, n: fitting.normal.clone() };
    }
    if (!hit && ray) {
      // Use the physical contact as a point on the incoming line. A
      // cylindrical hit can miss a narrower prow, so slide the line
      // toward the axis without ever reversing the direction of travel.
      const [x, y, z] = m.hitPos || [ca * m.aim.radial, sa * m.aim.radial, 2 * m.aim.axial];
      for (const shrink of [1, 0.65, 0.3, 0]) {
        aim.set(x * hx * shrink, y * hy * shrink, mid + z * len * 0.5 * shrink);
        hit = incoming();
        if (hit) break;
      }
    }
    if (!hit && m.aim.end !== 0) {
      for (const shrink of [1, 0.55, 0.2]) {
        const r = m.aim.radial * shrink;
        o.set(ca * r * hx, sa * r * hy, m.aim.end > 0 ? bb.max.z + 1 : bb.min.z - 1);
        d.set(0, 0, -m.aim.end);
        hit = this._cast(o, d);
        if (hit) break;
      }
    } else if (!hit) {
      for (const shrink of [1, 0.7, 0.4, 0]) {
        const z = mid + m.aim.axial * len * shrink;
        o.set(ca * (hx + 1), sa * (hy + 1), z);
        d.set(-ca, -sa, 0);
        hit = this._cast(o, d);
        if (hit) break;
      }
      if (!hit) {
        // Slender hulls (e.g. frigate waist/taper): aim inward toward the hull centre
        o.set(ca * (hx + 1), sa * (hy + 1), mid + m.aim.axial * len * 0.5);
        d.set(-o.x, -o.y, mid - o.z).normalize();
        hit = this._cast(o, d);
      }
    }
    if (!hit) {
      // fall back to the bounding box skin
      hit = { p: new THREE.Vector3(ca * hx * 0.9, sa * hy * 0.9, (bb.max.z + bb.min.z) / 2 + m.aim.axial * (bb.max.z - bb.min.z)),
        n: new THREE.Vector3(ca, sa, 0) };
    }
    if (m.kind === 'torpedo' && ray && this.parts.length) {
      // The tumbling model can lead with the tank or bell. Leave the
      // damage on the plate and place the body centre behind that point.
      const weapons = this.fx.sm.weapons;
      const pose = weapons?.impactRotation?.(m.ordnanceId);
      if (pose && weapons.bodies) {
        const hull = new THREE.Quaternion().fromArray(hullQuat(m.shipFwd, m.shipUp));
        const local = hull.clone().invert().multiply(pose);
        const ratio = FREE_TRUE_K / trueK(this.group.userData.shipType);
        hit = torpedoEntry(this.parts, weapons.bodies, hit, d.fromArray(m.hitDir).normalize(), local, ratio, weapons.brokenAt?.(m.ordnanceId));
        hit.bodyOffset?.applyQuaternion(hull);
      }
    }
    m._res = hit;
    m._resGroup = this.group;
    return hit;
  }

  /**
   * Drive plume wash (recorded plume_wash): the plating that faces the
   * emitter's jet glows on the hull itself - an additive overlay on the
   * hull kit's own part geometry, hottest where the jet axis meets the
   * hull and falling off across the facing. Heat and jet direction are a
   * pure function of battle time (washAt + the trace); after the exit the
   * glow stays on the plating it heated and cools there.
   */
  _applyWash(now) {
    if (!this.sd.washes?.length) return;
    const w = washAt(this.sd, now, this._wash || (this._wash = {}));
    if (w.heat <= 0) { if (this.washGroup) this.washGroup.visible = false; return; }
    const fx = this.fx, trace = fx.timeline.trace;
    const a = shipStateAt(trace, this.id, w.t, fx._st);
    if (!a) return;
    const ap = a.pos.slice(), af = a.fwd.slice(), au = a.up ? a.up.slice() : null;
    const b = shipStateAt(trace, w.source, w.t, fx._st);
    if (!b) return;
    const dx = b.pos[0] - ap[0], dy = b.pos[1] - ap[1], dz = b.pos[2] - ap[2];
    const l = Math.hypot(dx, dy, dz) || 1;
    const d = worldToLocalDir(af, [dx / l, dy / l, dz / l], au);
    if (!this.washGroup) {
      this.washMat = washMaterial();
      this.washMat.uniforms.uSeed.value = (this.seed % 977) / 977;
      this.washGroup = new THREE.Group();
      this.washGroup.userData.damageFx = true;
      // Reuse the kit's static batches. They contain exactly the original
      // parts in hull space, without a separate draw for every fitting.
      for (const surface of this.group.children) {
        if (!surface.userData.kitSurface) continue;
        const mesh = new THREE.Mesh(surface.geometry, this.washMat);
        mesh.renderOrder = 7;
        mesh.userData.damageFx = true;
        mesh.castShadow = false;
        if (surface === this.group.userData.spinalGun) {
          mesh.matrixAutoUpdate = false;
          mesh.matrix = surface.matrix;   // swings with the barrel
        }
        this.washGroup.add(mesh);
      }
      this.group.add(this.washGroup);
    }
    this.washGroup.visible = true;
    const u = this.washMat.uniforms;
    u.uDir.value.set(d[0], d[1], d[2]).normalize();
    u.uHeat.value = w.heat;
    u.uSpan.value = this.W * 0.8;
  }

  /**
   * Where a round that entered at `res` (hull-local point + outward
   * normal) comes out of the far side: follows the recorded 3D penetration
   * direction `m.hitDir` when available (else straight along `-res.n` for
   * legacy recordings). Returns {p, n, face} with n pointing out of the exit
   * and `face` the normal of the plate there, or null when the hull is too
   * deep along that line.
   */
  exitPoint(res, m = null) {
    let travel = null;
    if (m && Array.isArray(m.hitDir) && m.hitDir.length === 3) {
      const td = new THREE.Vector3(m.hitDir[0], m.hitDir[1], m.hitDir[2]);
      if (td.lengthSq() > 1e-6) travel = td.normalize();
    }
    if (travel) {
      const o = new THREE.Vector3().copy(res.p).addScaledVector(travel, (this.L + this.W) * 2);
      const hit = this._cast(o, travel.clone().negate());
      if (!hit) return null;
      const depth = hit.p.distanceTo(res.p);
      if (depth < this.W * 0.18 || depth > (this.L + this.W) * 1.05) return null;
      return { p: hit.p, n: travel, face: hit.n };
    }
    const o = new THREE.Vector3().copy(res.p).addScaledVector(res.n, -(this.L + this.W) * 2);
    const hit = this._cast(o, res.n.clone());
    if (!hit) return null;
    const depth = hit.p.distanceTo(res.p);
    if (depth < this.W * 0.2 || depth > this.W * EXIT_MAX_BEAMS) return null;
    return { p: hit.p, n: res.n.clone().negate(), face: hit.n };
  }

  /**
   * Resolve (and write instance data for) every mark up to time t. `skin`
   * false leaves the plating as it was: nobody can see it now, and it
   * catches up in one go when somebody does (WoundSkin.show).
   */
  resolveUpTo(t, skin = true) {
    const marks = this.sd.marks;
    while (this.resolved < marks.length && marks[this.resolved].t <= t) {
      const m = marks[this.resolved++];
      const res = this.resolve(m);
      if (m.vent && this.vents) {
        const i = this.ventMarks.indexOf(m);
        if (i >= 0) this.ventSlots[i % this.ventCap] = { mark: m, res, end: m.t + ventLife(m) };
      }
    }
    if (!skin) return;
    const n = marksUpTo(this.woundList, t);
    while (this.woundsSet < n) { this._makeWound(); this.fx.woundsMade++; }
    this.skin.show(n);
  }

  _makeWound() { this.skin.set(this.woundsSet, this._woundOf(this.woundList[this.woundsSet++])); }

  /** Work out the next wound ahead of its hit, if it comes before `t` (DamageFX._prepare). */
  prepareNext(t) {
    if (!(this.woundList[this.woundsSet]?.t <= t)) return false;
    this._makeWound();
    return true;
  }

  /** Is this hull in the picture, and large enough that it is drawn with its plating? */
  _seen() {
    const { sm, frustum } = this.fx, ud = this.group.userData;
    if (!frustum || !ud.drawn) return true;     // (tests: no camera)
    if (!this.group.visible) return false;
    _sphere.center.copy(this.group.position);
    _sphere.radius = ud.drawn.length * 0.75;
    return frustum.intersectsSphere(_sphere) && !tooSmall(this.group, sm.camera, sm.viewport.height, sm.gfx.preset.fleetPixels);
  }

  /** What one entry of the wound list has done to the plating (WoundSkin.set), or null. */
  _woundOf(e) {
    const W = this.W, spin = (seed, k) => hash01(seed, k) * Math.PI * 2;
    if (e.wreck !== undefined) {
      if (!this.wrecks) this._assignWrecks();
      const w = this.wrecks.find(x => x.index === e.wreck && x.local);
      if (!w) return null;
      // knocked out: its ring torn open. Struck but working: burnt.
      const look = w.hitOnly ? { ...woundLook({ kind: 'scorch', severity: 0.3 }, 1, W), H: w.size * 1.1 } : mountLook(w.size);
      return this._wound(w.local, w.normal, spin(this.seed, 1450 + e.wreck), look,
        { t: w.t, sev: w.hitOnly ? 0.9 : 1.5, seed: w.seed, patch: w.onRig || undefined });
    }
    const m = e.mark || e.exitOf, res = this.resolve(m);
    const dir = Array.isArray(m.hitDir) ? m.hitDir : null;
    const dl = dir ? Math.hypot(...dir) : 0;
    if (e.exitOf) {
      const ex = this.exitPoint(res, m);
      if (!ex || !m._wound) return null;
      return this._wound(ex.p, ex.face, alongAngle(ex.face, ex.n.toArray()) ?? spin(m.seed, 13), exitLook(m._wound.look),
        { t: e.t, sev: m.severity, seed: m.seed + 5, burn: burnFeed(m), frost: 0.6 });
    }
    const N = res.n, cosI = incidence(m, N);
    // The long axis of an oblique hit lies along its direction of travel
    const along = dl > 1e-6 ? alongAngle(N, dir.map(x => x / dl)) : null;
    const wound = this._wound(res.p, N, along ?? spin(m.seed, 11), woundLook(m, cosI, W),
      { t: m.t, sev: m.severity, seed: m.seed, burn: burnFeed(m), frost: VENT_FROST[m.vent] || 0, patch: !!m.fitting || undefined });
    m._wound = wound;
    return wound;
  }

  /** Where the soot comes from at `t`: the ship's worst wounds (HullWear.scarsAt). */
  _scars(t) {
    this._scarPoint ||= (m) => this.resolve(m).p;
    return scarsAt(this.sd.marks, t, this.W, this._scarPoint, this.scars ||= newScars());
  }

  /** One wound at a hull-local point, with the bent plate that stands on it. */
  _wound(p, n, angle, look, info) {
    const frame = decalFrame(n, angle);
    const torn = look.kind === WOUND.breach || look.kind === WOUND.exit;
    const plate = torn && this.parts.length ? tornPlate(p, frame, look, info.seed, this.skinDetail, (o, N, far) => {
      const hit = this._cast(_c.fromArray(o), _cd.set(-N[0], -N[1], -N[2]));
      return hit && hit.p.distanceTo(_c) < far ? { p: hit.p.toArray(), n: hit.n.toArray() } : null;
    }) : null;
    // (rim and T: fire starts here)
    return { ...info, p, frame, look, plate, seed: hash01(info.seed, 12) * 97, rim: look.H * RIM, T: frame.T };
  }

  _writeVent(slot, m, res) {
    const W = this.W;
    // jet axis: when the recording carries the physical breach thrust normal
    // (m.ventDir), align the escaping gas plume with the real thrust vector
    // while keeping it outward from the hull facet; legacy recordings use a
    // seeded jitter around the surface normal.
    if (Array.isArray(m.ventDir) && m.ventDir.length === 3) {
      _v2.set(m.ventDir[0], m.ventDir[1], m.ventDir[2]);
      if (_v2.lengthSq() > 1e-6) {
        _v2.normalize();
        // Preserve the tangential component, even if the recorded panel
        // normal points into a sloping facet of the detailed render mesh.
        const dot = _v2.dot(res.n);
        if (dot < 0.2) _v2.addScaledVector(res.n, 0.21 - dot).normalize();
      } else {
        _v2.copy(res.n);
      }
    } else {
      _v.set(hash01(m.seed, 21) - 0.5, hash01(m.seed, 22) - 0.5, hash01(m.seed, 23) - 0.5).multiplyScalar(0.7);
      _v2.copy(res.n).add(_v).normalize();
    }
    _q.setFromUnitVectors(_Y, _v2);
    const peak = Math.min(1, m.ventSize) * (m.ventPressure ?? 1);
    const len = W * (0.52 + 0.76 * Math.min(1, m.ventSize)) * (m.vent === 'fire' ? 0.58 : 1);
    _v.copy(res.p).addScaledVector(res.n, W * 0.006);
    _m.compose(_v, _q, _s.setScalar(len));
    this.vents.setMatrixAt(slot, _m);
    this.ventAttr.setXYZW(slot, hash01(m.seed, 24), peak, VENT_TYPE[m.vent] ?? 0, m.fireAir ?? 1);
  }

  _beamPixels() {
    return (this.fx.sm?.fxCtx?.pixelsPerKm?.(this.group.position) ?? Infinity)
      * (this.group.userData.k ?? 1) * this.W;
  }

  _buildReactorVents() {
    const geom = ventGeometry(REACTOR_PORTS.length, this.lite);
    const mesh = new THREE.InstancedMesh(geom, this.fx.ventMat, REACTOR_PORTS.length);
    mesh.name = 'reactor_vents';
    mesh.userData.damageFx = true;
    mesh.frustumCulled = false;
    mesh.renderOrder = 23;
    const start = [];
    const coreZ = this.wear.uniforms.uReactorZ.value;
    for (let i = 0; i < REACTOR_PORTS.length; i++) {
      const [offset, az, threshold] = REACTOR_PORTS[i];
      const seed = hash01(this.seed, 6840, i);
      // Cast on the exact slice the float32 instance matrix will use. A
      // rounding difference at a thin panel edge can hide an entire port.
      const z = Math.fround(coreZ + this.L * (offset + 0.008 * (seed - 0.5)));
      // The short hulls have open trusses and gaps between engine bells.
      // Try a neighbouring angle at the same station, never vent from air.
      for (const turn of [0, 0.37, -0.48]) {
        const a = az + turn + 0.48 * (seed - 0.5);
        const radial = new THREE.Vector3(Math.cos(a), Math.sin(a), 0);
        const o = radial.clone().multiplyScalar(2 * this.W).setZ(z);
        const hit = this._cast(o, radial.clone().negate());
        if (!hit || hit.n.dot(radial) < 0.14 ||
            hit.p.dot(radial) < 0 || hit.p.dot(radial) > this.W * 0.71) continue;
        // Bias toward the surface normal, with a different escape angle
        // down each opened seam.
        const axis = hit.n.clone().lerp(radial, 0.43);
        axis.z += 0.84 * (hash01(this.seed, 6841, i) - 0.5);
        axis.normalize();
        // A truss or neighbouring bell can block an oblique stream.
        // Try the radial escape path, then move to the next opening.
        const outlet = hit.p.addScaledVector(radial, 0.002 * this.W);
        const block = this._cast(outlet, axis);
        if (block && block.p.distanceTo(outlet) < this.W) {
          if (this._cast(outlet, radial)) continue;
          axis.copy(radial);
        }
        _q.setFromUnitVectors(_Y, axis);
        const len = this.W * (0.42 + 0.48 * seed);
        _m.compose(outlet, _q, _s.setScalar(len));
        mesh.setMatrixAt(start.length, _m);
        geom.attributes.aVent.setXYZW(start.length, seed, 1, VENT_TYPE.reactor, 0);
        start.push(threshold);
        break;
      }
    }
    this.reactorStarts = start;
    this.reactorVents = mesh;
    this.group.add(mesh);
  }

  _updateReactorVents(w) {
    const px = w.heat ? this._beamPixels() : 0;
    if (px < 2) {
      if (this.reactorVents) this.reactorVents.visible = false;
      return;
    }
    if (!this.reactorVents) this._buildReactorVents();
    const mesh = this.reactorVents, g = mesh.geometry;
    const flow = g.attributes.aFlow;
    mesh.count = 0;
    for (const start of this.reactorStarts) {
      if (w.progress <= start) break;
      const open = Math.min(1, (w.progress - start) / 0.10);
      // Each newly failed seal starts its own spray at the metal.
      const age = w.age * (w.progress - start) / w.progress;
      flow.setXYZW(mesh.count++, age, open * w.heat, 0, 0);
    }
    mesh.visible = mesh.count > 0;
    flow.needsUpdate = true;
    g.setDrawRange(0, px < 14 ? g.userData.streamCount :
      px < 42 || w.heat <= 0.38 ? g.userData.mistCount : g.index.count);
  }

  _updateVents(now) {
    // Age is relative to the impact, avoiding float32 cancellation on
    // long replays. Only the flow samples per opening change each frame.
    const mesh = this.vents, g = mesh.geometry;
    mesh.visible = false;
    mesh.count = 0;
    const px = this._beamPixels();
    if (px < 2) return;
    let youngest = Infinity, changed = false;
    for (const { mark, end, res } of this.ventSlots) {
      if (now <= mark.t || now >= end) continue;
      const slot = mesh.count++;
      if (this.ventDrawn[slot] !== mark) {
        this._writeVent(slot, mark, res);
        this.ventDrawn[slot] = mark;
        changed = true;
      }
      const age = now - mark.t;
      youngest = Math.min(youngest, age);
      writeVentFlow(this.flowAttr, slot, mark, age);
    }
    if (!mesh.count) return;
    // Drop the fast flecks and expanding front as each phase ends or
    // becomes too small to see. Stale ring slots cost no vertex work.
    setVentDrawRange(g, youngest, px);
    if (changed) {
      mesh.instanceMatrix.needsUpdate = true;
      this.ventAttr.needsUpdate = true;
    }
    this.flowAttr.needsUpdate = true;
    mesh.visible = true;
  }

  // -- sparks & arcs ----------------------------------------------------------
  _ensureSparks() {
    if (this.sparks) return;
    const mat = this.fx.sparkMat.clone();
    mat.uniforms.uNow = this.fx.uNow;
    mat.uniforms.uSize.value = this.W * 0.0026;
    mat.uniforms.uSpeed.value = this.W * 0.85;
    this.sparks = new THREE.Mesh(sparkGeometry(SPARK_EMITTERS * SPARKS_PER), mat);
    if (this.lite) this.sparks.geometry.setDrawRange(0, SPARK_EMITTERS * SPARKS_PER * 3);   // half of them
    this.sparks.frustumCulled = false;
    this.sparks.renderOrder = 26;
    this.sparks.userData.damageFx = true;
    this.group.add(this.sparks);

    this.arcMat = arcMaterial(this.fx.uNow);
    this.arcMat.uniforms.uWidth.value = this.W * 0.010;
    this.arcs = new THREE.Mesh(arcGeometry(), this.arcMat);
    this.arcs.frustumCulled = false;
    this.arcs.renderOrder = 27;
    this.arcs.userData.damageFx = true;
    this.group.add(this.arcs);
    this.emitters = [];
  }

  /** Spark emitters: the most recent breaches, else the heaviest wounds. */
  _updateEmitters(count) {
    if (count === this.emitterCount) return;
    this.emitterCount = count;
    const marks = this.sd.marks;
    const pick = [];
    for (let i = count - 1; i >= 0 && pick.length < SPARK_EMITTERS; i--) if (marks[i].penetrated) pick.push(marks[i]);
    if (pick.length < SPARK_EMITTERS) {
      const rest = [];
      for (let i = 0; i < count; i++) if (!marks[i].penetrated) rest.push(marks[i]);
      rest.sort((a, b) => b.severity - a.severity || a.index - b.index);
      for (const m of rest) { if (pick.length >= SPARK_EMITTERS) break; pick.push(m); }
    }
    this.emitters = pick.map(m => { const at = this.resolve(m); return { p: at.p, n: at.n, rim: woundLook(m, incidence(m, at.n), this.W).H * RIM }; });
    // with no wound yet, sparks come from seeded spots on the flanks
    if (!this.emitters.length) {
      for (let e = 0; e < 3; e++) {
        const fake = {
          aim: { end: 0, azimuth: hash01(this.seed, 300, e) * Math.PI * 2, radial: 1, axial: (hash01(this.seed, 301, e) - 0.5) * 0.7 },
          _res: null
        };
        this.emitters.push(this.resolve(fake));
      }
    }
    const g = this.sparks.geometry;
    const pos = g.attributes.position.array, nor = g.attributes.aNorm.array, P = g.attributes.aP.array;
    for (let e = 0; e < SPARK_EMITTERS; e++) {
      const em = this.emitters[e % this.emitters.length];
      const active = e < this.emitters.length ? 1 : 0;
      const period = 0.9 + 2.2 * hash01(this.seed, 400, e);
      for (let k = 0; k < SPARKS_PER; k++) {
        for (let c = 0; c < 4; c++) {
          const i = (k * SPARK_EMITTERS + e) * 4 + c;   // (half a draw range still serves every wound)
          pos[i * 3] = em.p.x; pos[i * 3 + 1] = em.p.y; pos[i * 3 + 2] = em.p.z;
          nor[i * 3] = em.n.x; nor[i * 3 + 1] = em.n.y; nor[i * 3 + 2] = em.n.z;
          P[i * 4] = hash01(this.seed, 500 + e, k) * 50;
          P[i * 4 + 1] = e + 1;
          P[i * 4 + 2] = period;
          P[i * 4 + 3] = active;
        }
      }
    }
    g.attributes.position.needsUpdate = true;
    g.attributes.aNorm.needsUpdate = true;
    g.attributes.aP.needsUpdate = true;
    this.arcCycle = -1;
  }

  _updateArcs(now, level) {
    // (each arc strikes on its own beat: refresh whenever one of them does)
    const cycle = Math.floor(now * ARC_HZ * 8);
    if (cycle === this.arcCycle && this.arcLevel === level) return;
    this.arcCycle = cycle;
    this.arcLevel = level;
    this.arcs.visible = strikeArcs(this.arcs.geometry, this.emitters, this.seed, cycle / (ARC_HZ * 8), level, this.W);
  }

  // -- fire ---------------------------------------------------------------
  /**
   * Burning gas at every hole that still has air to feed it, freshest
   * first. In a failing ship old breaches take again where a section kept
   * its air (DamageTimeline.breachBurn), and at the very end flames break
   * out of the reactor's own seams.
   */
  _updateFire(now, w) {
    let n = 0;
    const marks = this.sd.marks;
    const px = this.fx.fireMat ? this._beamPixels() : 0;
    if (px >= 9) {
      for (let i = Math.min(this.resolved, marks.length) - 1; i >= 0 && n < FIRE_CAP; i--) {
        const m = marks[i];
        if (!m.penetrated || now <= m.t) continue;
        const burn = breachBurn(m, now - m.t, w.heat);
        const wound = m._wound;
        if (!burn || !wound?.rim) continue;
        const { p, n: N } = m._res, T = wound.T;
        this._writeFire(n++, p.x, p.y, p.z, wound.rim, N.x, N.y, N.z, burn, T[0], T[1], T[2], hash01(m.seed, 62) * 50);
      }
      const seams = this.reactorVents?.visible ? THREE.MathUtils.smoothstep(w.heat, 0.62, 0.92) : 0;
      if (seams > 0) {
        const M = this.reactorVents.instanceMatrix.array;
        for (let i = 0; i < this.reactorVents.count && n < FIRE_CAP; i++) {
          const o = i * 16, l = Math.hypot(M[o + 4], M[o + 5], M[o + 6]) || 1;
          const lx = Math.hypot(M[o], M[o + 1], M[o + 2]) || 1;
          this._writeFire(n++, M[o + 12], M[o + 13], M[o + 14], this.W * 0.05, M[o + 4] / l, M[o + 5] / l, M[o + 6] / l,
            seams, M[o] / lx, M[o + 1] / lx, M[o + 2] / lx, hash01(this.seed, 63, i) * 50);
        }
      }
    }
    if (!this.fire) return;
    this.fire.visible = n > 0;
    const g = this.fire.geometry;
    g.instanceCount = n;
    if (!n) return;
    g.setDrawRange(0, px < 60 ? g.userData.tongueIndices : Infinity);
    for (const name of ['aRoot', 'aUp', 'aLick']) g.attributes[name].needsUpdate = true;
  }

  _writeFire(i, px, py, pz, rim, nx, ny, nz, burn, tx, ty, tz, seed) {
    if (!this.fire) {
      this.fire = new THREE.Mesh(fireGeometry(FIRE_CAP, this.lite), this.fx.fireMat);
      this.fire.frustumCulled = false;
      this.fire.renderOrder = 24;
      this.fire.userData.damageFx = true;
      this.group.add(this.fire);
    }
    const A = this.fire.geometry.attributes;
    A.aRoot.setXYZW(i, px, py, pz, rim);
    A.aUp.setXYZW(i, nx, ny, nz, burn);
    A.aLick.setXYZW(i, tx, ty, tz, seed);
  }

  // -- smoke trail ------------------------------------------------------------
  _ensureSmoke() {
    if (this.smoke) return;
    const g = billboardGeometry(SMOKE_CAP, ['aS0', 'aS1', 'aS2']);
    for (let i = 0; i < SMOKE_CAP; i++) g.attributes.aS0.array[i * 4 + 3] = 1e9;
    this.smoke = new THREE.Mesh(g, this.fx.smokeMat);
    this.smoke.frustumCulled = false;
    this.smoke.renderOrder = 18;
    this.fx.scene.add(this.smoke);
    this.smokeK = new Float64Array(SMOKE_CAP).fill(NaN);
  }

  _updateSmoke(now) {
    const fx = this.fx;
    const kHi = Math.floor(now / SMOKE_DT);
    const kLo = Math.max(0, Math.ceil((now - SMOKE_LIFE) / SMOKE_DT));
    if (!this.smoke) {
      // only build the trail once this ship actually smokes
      if (this.state.smoke <= 0) return;
      this._ensureSmoke();
    }
    const g = this.smoke.geometry;
    const S0 = g.attributes.aS0.array, S1 = g.attributes.aS1.array, S2 = g.attributes.aS2.array;
    let dirty = false;
    // Puffs leave the wound in hull-kit units, drawn at the hull's draw
    // scale (render/Scale.js). The ring is world-space, so when that scale
    // moves (auto mode: the camera) every slot is written again: the
    // buffers stay a pure function of `now` and the scale, never of when
    // a puff happened to be emitted.
    const hk = bakeScale(this.group.userData.k ?? 1);   // (snapped: see Scale.bakeScale)
    if (hk !== this.smokeHullK) {
      this.smokeHullK = hk;
      for (let slot = 0; slot < SMOKE_CAP; slot++) {
        if (Number.isNaN(this.smokeK[slot])) continue;
        this.smokeK[slot] = NaN;
        clearSmokeSlot(S0, S1, S2, slot);
        dirty = true;
      }
    }
    // The window holds fewer puffs than the ring has slots: a slot whose
    // puff has left the window (older than SMOKE_LIFE, or ahead of a
    // backward seek) is cleared, so the buffers are a pure function of
    // `now` whatever the seek path, and no expired puff is left for the
    // shader to cull.
    for (let slot = 0; slot < SMOKE_CAP; slot++) {
      const k = this.smokeK[slot];
      if (Number.isNaN(k) || (k >= kLo && k <= kHi)) continue;
      this.smokeK[slot] = NaN;
      clearSmokeSlot(S0, S1, S2, slot);
      dirty = true;
    }
    for (let k = kLo; k <= kHi; k++) {
      const slot = k % SMOKE_CAP;
      if (this.smokeK[slot] === k) continue;
      this.smokeK[slot] = k;
      dirty = true;
      const o = slot * 4;
      clearSmokeSlot(S0, S1, S2, slot);   // hidden unless emitted below
      const tk = k * SMOKE_DT;
      const ds = damageStateAt(fx.timeline, this.id, tk, fx._ds);
      if (ds.destroyed || ds.smoke <= 0) continue;
      const u = hash01(this.seed, k, 31);
      const ember = hash01(this.seed, k, 32) < 0.28;
      // glowing embers only while a breach burns
      if (ember ? hash01(this.seed, k, 40) > 2.5 * shipBurnAt(this.sd, tk) : u > 0.35 + 0.65 * ds.smoke) continue;
      const st = shipStateAt(fx.timeline.trace, this.id, tk, fx._st);
      if (!st) continue;
      // source: a recent breach if any, else a seeded flank spot
      const n = ds.count;
      let res = null;
      if (n > 0) {
        let pickIdx = -1;
        const h = hash01(this.seed, k, 33);
        for (let i = n - 1, seen = 0; i >= 0 && seen < 6; i--) {
          if (this.sd.marks[i].penetrated) { pickIdx = i; if (h < 0.55) break; seen++; }
        }
        if (pickIdx < 0) pickIdx = Math.floor(h * n);
        res = this.resolve(this.sd.marks[pickIdx]);
      } else {
        res = this.emitters?.[0] || null;
      }
      const B = localBasis(st.fwd, _basis, st.up);
      const lp = res ? res.p : _v.set(0, 0, 0);
      const ln = res ? res.n : _v2.set(1, 0, 0);
      const SC = fx.SCALE;
      const wx = st.pos[0] * SC + (B.x[0] * lp.x + B.y[0] * lp.y + B.z[0] * lp.z) * hk;
      const wy = st.pos[1] * SC + (B.x[1] * lp.x + B.y[1] * lp.y + B.z[1] * lp.z) * hk;
      const wz = st.pos[2] * SC + (B.x[2] * lp.x + B.y[2] * lp.y + B.z[2] * lp.z) * hk;
      const nx = B.x[0] * ln.x + B.y[0] * ln.y + B.z[0] * ln.z;
      const ny = B.x[1] * ln.x + B.y[1] * ln.y + B.z[1] * ln.z;
      const nz = B.x[2] * ln.x + B.y[2] * ln.y + B.z[2] * ln.z;
      // Ejecta retain the ship's velocity as they spread away from the
      // wound. A fixed drag fraction left a string of beads in vacuum.
      const Wd = this.W * hk;   // the beam as drawn (scene km)
      const out = Wd * (0.12 + 0.3 * hash01(this.seed, k, 34));
      const jx = (hash01(this.seed, k, 35) - 0.5) * Wd * 0.2;
      const jy = (hash01(this.seed, k, 36) - 0.5) * Wd * 0.2;
      const jz = (hash01(this.seed, k, 37) - 0.5) * Wd * 0.2;
      S0[o] = wx; S0[o + 1] = wy; S0[o + 2] = wz; S0[o + 3] = tk;
      S1[o] = st.vel[0] * SC + nx * out + jx;
      S1[o + 1] = st.vel[1] * SC + ny * out + jy;
      S1[o + 2] = st.vel[2] * SC + nz * out + jz;
      S1[o + 3] = ember ? Wd * (0.016 + 0.018 * u) : Wd * (0.2 + 0.25 * u) * (0.6 + 0.4 * ds.smoke);
      S2[o] = hash01(this.seed, k, 38);
      S2[o + 1] = ember ? 1 : 0;
      S2[o + 2] = ember ? 1 : 0.35 + 0.5 * ds.smoke;
      S2[o + 3] = hash01(this.seed, k, 39) * 6.283;
    }
    if (dirty) {
      g.attributes.aS0.needsUpdate = true;
      g.attributes.aS1.needsUpdate = true;
      g.attributes.aS2.needsUpdate = true;
    }
  }

  // -- flicker / radiators ----------------------------------------------------
  _applyFlicker(now, level) {
    const ud = this.group.userData;
    if (level <= 0) return;
    const blink = hash01(this.seed, Math.floor(now * 7), 41);
    let mul = 1 - 0.5 * level;
    if (blink < 0.3 * level) mul *= 0.12;
    else if (blink > 1 - 0.1 * level) mul *= 1.5;
    if (ud.materials?.window) ud.materials.window.emissiveIntensity *= mul;
    // nav lamps brown out on their own (HullLights, from hull + dying)
  }

  /**
   * Radiator wings (render/WingDamage.js): the recorded panel hits, or on
   * recordings that name no panel the hull's damage level, hole them, run
   * their coolant dry and break them off.
   */
  _makeWings() {
    const { fx, sd, id } = this;
    const recorded = !!fx.timeline.namesFittings;
    const levels = recorded ? [] : sd.marks.map(m => ({ t: m.t, level: damageStateAt(fx.timeline, id, m.t + 1e-3, {}).radiator }));
    const heat = fx.sm?.heat?.timeline?.(id);
    const telemetry = heat && (heat.hasRad || heat.flips.length || heat.hasRadOut);
    this.wings = new WingDamage(this.group, wingEvents(sd.wrecks, { recorded, levels, seed: this.seed }), {
      seed: this.seed, shadows: !!fx.sm?.gfx?.preset?.shadows, slices: this.lite ? 4 : 9,
      deployAt: (t) => telemetry ? easeDeploy(deployProgress(heat, t)) : 0
    });
    for (const h of this.wings.hits) { h.shipId = id; h.uid = `${id}#r${h.index}`; }
  }

  /** The bells of a drive that was hit (render/TornBells.js). */
  _makeBells() {
    this.bells?.dispose();
    this.bells = new TornBells(this.group, this.sd.engine, this.id);
    for (const h of this.bells.hits) { h.shipId = this.id; h.uid = `${this.id}#e${h.index}`; }
  }

  _applyRadiators(now) {
    if (!this.wings.hits.length) return;
    this.wings.update(now);
    const { fx, id } = this;
    this.wings.updatePieces(now, {
      scene: fx.scene, k: fx.sm?.kOf?.(id) ?? 1,
      stateAt: (t) => {
        const st = shipStateAt(fx.timeline.trace, id, t, fx._st);
        return st && {
          position: new THREE.Vector3(...st.pos).multiplyScalar(fx.SCALE), velocity: new THREE.Vector3(...st.vel).multiplyScalar(fx.SCALE),
          quaternion: new THREE.Quaternion().fromArray(hullQuat(st.fwd, st.up))
        };
      }
    });
  }

  // -- wrecked mounts -----------------------------------------------------------
  /**
   * Resolve the timeline's wrecks onto this hull once: gun batteries onto
   * their turret rig (by the inferred weapon slot, else a seeded free one),
   * the spinal mount onto its muzzle. Each gets a hull-local scorch point; guns keep their rig.
   */
  _assignWrecks() {
    const ud = this.group.userData;
    const list = this.sd.wrecks || [];
    const guns = ud.gunTurrets || [];
    const used = new Set();
    const Zl = new THREE.Vector3(0, 0, 1);
    this.wrecks = [];
    list.forEach((w, i) => {
      const e = { t: w.t, kind: w.kind, destroyed: !!w.destroyed, rig: null, local: null, normal: null, size: 0,
        slump: (hash01(this.seed, 1200 + i) - 0.5) * 2.2, uid: `${this.id}#w${i}`,
        index: i, hitOnly: !!w.hit, mount: !!w.mount, seed: (this.seed + 7919 * (i + 1)) >>> 0, ordnanceId: w.ordnanceId || null };
      if (w.kind === 'pd') {
        // PD dome by turret name (pd_N), else by index: scorch on the ball
        const pds = ud.pdTurrets || [], mounts = ud.pdMounts || [];
        let k = mounts.findIndex(p => p.name === w.slot);
        if (k < 0 && mounts.length) k = (w.index || 0) % mounts.length;
        if (k >= 0) {
          const p = mounts[k].pos;
          e.rig = pds.find(r => r.name === mounts[k].name) || null;
          e.pd = true;
          e.normal = new THREE.Vector3(p.x, p.y, 0);
          if (e.normal.lengthSq() < 1e-6) e.normal.set(0, 1, 0); else e.normal.normalize();
          e.size = Math.max(this.W * 0.055, (e.rig?.s || 0.4) * 0.42);
          e.local = new THREE.Vector3(p.x, p.y, p.z).addScaledVector(e.normal, e.size * 0.06);
          e.onRig = true;
        }
      } else if (w.kind === 'launcher') {
        // Torpedo tube: its launch door when the hull has them, else a
        // seeded point on the flank
        const doors = ud.launchDoors || [];
        const door = doors.find(d => d.bank === w.index) || (doors.length ? doors[(w.index || 0) % doors.length] : null);
        if (door?.closed) {
          e.normal = new THREE.Vector3(door.closed.x, door.closed.y, 0);
          if (e.normal.lengthSq() < 1e-6) e.normal.set(0, 1, 0); else e.normal.normalize();
          // Raycast inward onto the actual launcher box skin so the scorch sits flush
          const castO = door.closed.clone().addScaledVector(e.normal, this.W * 0.25);
          const castD = e.normal.clone().negate();
          const hit = this._cast(castO, castD);
          if (hit) { e.local = hit.p.clone(); e.normal = hit.n.clone(); }
          else e.local = door.closed.clone();
        } else {
          const az = hash01(this.seed, 1500 + (w.index || 0)) * Math.PI * 2;
          const z = (hash01(this.seed, 1600 + (w.index || 0)) - 0.4) * this.L * 0.5;
          const hit = this._cast(new THREE.Vector3(Math.cos(az) * this.W * 2, Math.sin(az) * this.W * 2, z),
            new THREE.Vector3(-Math.cos(az), -Math.sin(az), 0));
          if (hit) { e.local = hit.p.clone(); e.normal = hit.n.clone(); }
        }
        e.size = this.W * 0.13;
      } else if (w.kind === 'gun' && guns.length) {
        // a mount_damaged event names its slot: several events may strike
        // the same rig, and a hit that leaves it working does not claim it
        let rig = w.slot ? guns.find(r => r.slot === w.slot && (w.mount || !used.has(r))) : null;
        if (!rig && w.mount) rig = guns[(w.index || 0) % guns.length];
        if (!rig) {
          const free = guns.filter(r => !used.has(r));
          if (free.length) rig = free[Math.floor(hash01(this.seed, 1300 + i) * free.length)];
        }
        if (rig?.mount) {
          if (!e.hitOnly) used.add(rig);
          e.rig = rig;
          const rz = rig.mount.rotation.z;
          e.normal = new THREE.Vector3(-Math.sin(rz), Math.cos(rz), 0);
          e.local = rig.mount.position.clone().addScaledVector(e.normal, (rig.s || 0.5) * 0.14);
          e.size = (rig.s || 0.5) * 0.48;
          e.onRig = true;
        }
      } else if (w.kind === 'spinal') {
        // Snap spinal mount scorch onto actual hull/muzzle geometry: hulls
        // without a spinal barrel (e.g. cruiser_torpedo) must never place a
        // decal at the fallback muzzle point floating ahead of the nose.
        const muzzle = ud.spinalMuzzle ? spinalMuzzleInto(ud, this.W, this.L, new THREE.Vector3()) : null;
        const castO = muzzle
          ? new THREE.Vector3(muzzle.x, muzzle.y, Math.max(muzzle.z, this.bbox.max.z) + 0.5)
          : new THREE.Vector3(0, 0, this.bbox.max.z + 1.0);
        const hit = this._cast(castO, new THREE.Vector3(0, 0, -1));
        if (hit) {
          e.local = hit.p.clone();
          e.normal = hit.n.clone();
          e.size = this.W * 0.14;
        }
      }
      if (e.local || e.rig) this.wrecks.push(e);
    });
  }

  /** Wrecked gun mounts: cradle and barrels gone, the housing slumped. */
  _applyWrecks(now) {
    if (!this.sd.wrecks?.length) return;
    if (!this.wrecks) this._assignWrecks();
    for (const e of this.wrecks) {
      if (!e.rig || e.hitOnly) continue;
      const gone = now >= e.t;
      if (e.pd) {
        // dead PD dome: the ball is gone from its cup, the scorch stays
        if (e.rig.ball) e.rig.ball.visible = !gone;
        continue;
      }
      if (e.rig.pitch) e.rig.pitch.visible = !gone;
      // HullRigs re-lays the housing every frame; a dead one stays put
      if (gone && e.rig.yaw) e.rig.yaw.rotation.y = e.slump;
    }
  }

  /** Back to `t`: replay the vent slots that later holes took over (the skin keeps itself, WoundSkin.show). */
  _rewind(t) {
    if (this.vents) this.resolved = rewindStart(this.ventMarks, t, this.resolved, this.ventCap);
  }

  /** The plating at `now`: work only where a wound came or went, and only for a hull somebody can see. */
  updateSkin(now) {
    if (plateDetail(this.fx.sm?.gfx?.preset) !== this.skinDetail) this._newSkin();
    this.seen = this._seen();
    this.resolveUpTo(now + 0.25, this.seen);
    this.craters.visible = this.seen && this.skin.shown > 0;
    if (this.craters.visible) bindCraterStamps(this.craterMat, this.fx.sm?.renderer, this.fx.sm?.gfx?.preset);
  }

  update(now) {
    const fx = this.fx;
    if (now < this.lastNow) this._rewind(now + 0.25);
    this.lastNow = now;
    this.updateSkin(now);
    const st = damageStateAt(fx.timeline, this.id, now, this.state);
    const visible = this.group.visible;
    this._updateSmoke(now);
    if (!visible) {
      if (this.reactorVents) this.reactorVents.visible = false;
      if (this.fire) this.fire.visible = false;
      return;
    }
    if (this.vents) this._updateVents(now);

    // sparks and arcs once the hull is failing
    if (st.sparks > 0.01) {
      this._ensureSparks();
      this._updateEmitters(st.count);
      this.sparks.visible = true;
      this.sparks.material.uniforms.uLevel.value = st.sparks;
      this._updateArcs(now, st.sparks);
    } else if (this.sparks) {
      this.sparks.visible = false;
      this.arcs.visible = false;
    }
    this._applyFlicker(now, st.flicker);
    this._applyWrecks(now);
    this._applyRadiators(now);
    this.bells.update(now, this.group.userData.plumeThrottle || 0);
    this._applyWash(now);

    const death = fx.sm?.deathInfo?.[this.id];
    const w = hullWearAt(fx.timeline, this.id, now, st, this.wearIn, death);
    const pulse = w.heat ? reactorPulseAt(this.sd, now, death) : 0;
    this.wear.lite = fx.sm?.gfx?.preset?.hullDetail === 0;
    this.wear.update(w.armor, w.soot, w.heat, w.reach, pulse, this._scars(now));
    if (this.craterMat.userData.uniforms) {
      setCraterTier(this.craterMat, fx.sm?.gfx?.preset);
      this.craterMat.userData.uniforms.uFail.value = w.heat * (0.8 + 0.2 * pulse);
    }
    this._updateReactorVents(w);
    this._updateFire(now, w);
  }

  dispose() {
    if (this.washGroup) { this.group.remove(this.washGroup); this.washMat.dispose(); this.washGroup = null; }
    this.group.remove(this.craters);
    this.skin.dispose();
    if (this.craterMat !== this.fx.craterMat) this.craterMat.dispose();
    for (const mesh of [this.vents, this.reactorVents]) {
      if (!mesh) continue;
      this.group.remove(mesh);
      mesh.geometry.dispose();
      mesh.dispose();
    }
    if (this.sparks) {
      this.group.remove(this.sparks);
      this.sparks.geometry.dispose();
      this.sparks.material.dispose();
      this.group.remove(this.arcs);
      this.arcs.geometry.dispose();
      this.arcMat.dispose();
    }
    if (this.fire) { this.group.remove(this.fire); this.fire.geometry.dispose(); }
    if (this.smoke) { this.fx.scene.remove(this.smoke); this.smoke.geometry.dispose(); }
    this.wings.dispose();
    this.bells.dispose();
    this.wear?.dispose();
    for (const e of this.wrecks || []) if (e.rig?.pitch) e.rig.pitch.visible = true;
  }
}

/** The way the round of a mark was going when it struck (world, unit): away from the attacker. */
export function strikeTravel(m, out) {
  const B = localBasis(m.shipFwd || [0, 0, 1], _basis, m.shipUp);
  const a = m.approach || [0, 0, 1];
  return out.set(
    -(B.x[0] * a[0] + B.y[0] * a[1] + B.z[0] * a[2]),
    -(B.x[1] * a[0] + B.y[1] * a[1] + B.z[1] * a[2]),
    -(B.x[2] * a[0] + B.y[2] * a[1] + B.z[2] * a[2])).normalize();
}

/**
 * World direction a strike's spall leaves along: out of a breach the jet
 * follows the normal; a grazing slug skids along the plating; otherwise
 * the cone sits between the normal and the mirrored approach.
 * @param {Object} m   hit mark (approach is ship-local, toward the attacker)
 * @param {THREE.Vector3} N  world surface normal
 */
export function strikeSpallDir(m, N, out) {
  strikeTravel(m, _v2);
  const dn = _v2.dot(N);
  if (m.strike === 'pierce' || m.strike === 'breach') return out.copy(N);
  if (m.strike === 'graze') {
    out.copy(_v2).addScaledVector(N, -dn);
    if (out.lengthSq() < 1e-6) return out.copy(N);
    return out.normalize().addScaledVector(N, 0.3).normalize();
  }
  out.copy(_v2).addScaledVector(N, -2 * dn);   // mirrored approach
  return out.multiplyScalar(0.6).add(N).normalize();
}

// ---------------------------------------------------------------------------
// DamageFX: owner
// ---------------------------------------------------------------------------
export class DamageFX {
  /** @param {SceneManager} sm */
  constructor(sm) {
    this.sm = sm;
    this.scene = sm.scene;
    this.SCALE = sm.SCALE;
    this.timeline = null;
    this.views = new Map();
    this._keptWear = new Map();   // ship id -> HullWear kept across setRecording
    this.shipIds = [];
    this.uNow = damageClock;
    this.uNow.value = 0;
    this.lastNow = -Infinity;

    this.planeGeom = new THREE.PlaneGeometry(1, 1);
    this.chunkGeom = chunkGeometry();
    this.craterMat = this.newCraterMaterial();   // keeps the program alive between ships
    this.ventMat = ventMaterial();
    this.sparkMat = sparkMaterial(this.uNow);
    this.fireMat = fireMaterial(this.uNow);
    this.smokeMat = smokeMaterial(this.uNow);
    this.debrisMat = debrisMaterial(this.uNow);
    this.edgeMat = edgeGlowMaterial();

    this.raycaster = new THREE.Raycaster();
    this.probe = new THREE.Mesh(undefined, new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }));
    this.probe.updateMatrixWorld();
    this._cands = [];
    this._hits = [];
    this.woundsMade = 0;     // this frame (_prepare)
    this.cutPlans = new Map();
    this._ds = {};
    this._st = { pos: [0, 0, 0], vel: [0, 0, 0], fwd: [0, 0, 1], hull: 1, dying: false, destroyed: false };

    // Spall: one world-space instanced set, block-allocated per mark
    this.spall = new DebrisSet(this, SPALL_BLOCK * SPALL_BLOCKS);
    this.scene.add(this.spall.mesh);
    this.spallOwner = new Array(SPALL_BLOCKS).fill(null);

    this.blastSpawned = new Set();
    this.shells = new BlastShells(this.scene);   // reactor blast reach (render/BlastShell.js)
    this._addWarmObjects();
    // ShipDestruction finds the breakup helpers through its fx context
    this.scene.userData.damageFX = this;
  }

  /** Wound material for one ship: own uniforms, one shared program. */
  newCraterMaterial() {
    return craterMaterial({ now: this.uNow, sun: this.scene?.userData?.sun, preset: this.sm?.gfx?.preset });
  }

  /** Visible dummies so SceneManager.warmUp() compiles every program once. */
  _addWarmObjects() {
    const far = new THREE.Vector3(0, -40000, 0);
    const warm = new THREE.Group();
    warm.position.copy(far);
    this.prepareStamps();
    warm.add(new THREE.Mesh(blankSkin(), this.craterMat));
    const vg = ventGeometry(1);
    warm.add(new THREE.InstancedMesh(vg, this.ventMat, 1));
    warm.add(new THREE.Mesh(sparkGeometry(1), this.sparkMat));
    const fg = fireGeometry(1);
    fg.instanceCount = 1;
    warm.add(new THREE.Mesh(fg, this.fireMat));
    warm.add(new THREE.Mesh(billboardGeometry(1, ['aS0', 'aS1', 'aS2']), this.smokeMat));
    warm.add(new THREE.Mesh(this.planeGeom, this.edgeMat));
    this._warmWear = createWearMaterial(new HullWear(warm).uniforms);
    this.planeGeom.setAttribute('aConduct', new THREE.BufferAttribute(new Uint8Array(this.planeGeom.attributes.position.count * 4), 4, true));
    warm.add(new THREE.Mesh(this.planeGeom, this._warmWear));
    warm.add(new THREE.Mesh(arcGeometry(), this._warmArc = arcMaterial(this.uNow)));
    warm.add(this.shells.warmMesh());
    warm.add(...(this._warmWings = [...warmWings(), ...warmBells()]));
    warm.add(new THREE.Mesh(blankSkin(), this._warmEnds = tornEndMaterial({ detail: this.sm.gfx?.preset?.hullDetail ?? 2 })));
    warm.traverse(o => { o.frustumCulled = false; });
    this.scene.add(warm);
    this._warm = warm;
  }

  /** The crater library, made while the battle loads: queue its shaders, and bake it once they are compiled (SceneManager.compileShaders). */
  prepareStamps() { prepareCraterStamps(this.sm.renderer, this.sm.gfx?.preset); }
  bakeStamps() {
    bindCraterStamps(this.craterMat, this.sm.renderer, this.sm.gfx?.preset);
  }

  /**
   * (Re)build the damage timeline from a loaded recording. Called after
   * load and after live-mode appends; resolved surface points survive
   * rebuilds via a cache keyed by mark identity.
   */
  setRecording(loader) {
    this.loader = loader;
    const cache = new Map();
    if (this.timeline) {
      for (const m of this.timeline.marks) if (m._res) cache.set(this._markKey(m), { res: m._res, group: m._resGroup });
    }
    const impactTime = (e) => visualImpactTime(loader, e);
    const rec = { events: loader.events || [], sim_trace: loader.simTrace || [], ships: loader.ships };
    this.cutPlans = new Map();   // ship id -> breakPlan of a hull about to blow up (_cutAhead)
    this.timeline = buildDamageTimeline(rec, { impactTime });
    for (const m of this.timeline.marks) {
      const c = cache.get(this._markKey(m));
      if (c) { m._res = c.res; m._resGroup = c.group; }
    }
    // Keep each ship's wear skin: its merged overlay geometry depends only on
    // the hull kit, and rebuilding every one on each 2 s live append was a
    // periodic hitch. Only its uniforms follow the new timeline.
    for (const v of this.views.values()) {
      if (v.wear) { this._keptWear.set(v.id, v.wear); v.wear = null; }
      v.dispose();
    }
    this.views.clear();
    for (const [id, w] of this._keptWear) {
      if (this.sm.ships.get(id) !== w.group) { w.dispose(); this._keptWear.delete(id); }
    }
    this.shipIds = [...this.timeline.ships.keys()];
    for (let b = 0; b < SPALL_BLOCKS; b++) this._freeSpall(b);
    this.spall.flush();
    this.sm._clearBlasts?.('damage');
    this.blastSpawned.clear();
    this.lastNow = -Infinity;
  }

  /** A ship view's wear skin: the one kept across setRecording when it is still on `group`. */
  _takeWear(id, group, seed) {
    const kept = this._keptWear.get(id);
    this._keptWear.delete(id);
    if (kept && kept.group === group && kept.seed === seed) return kept;
    kept?.dispose();
    return new HullWear(group, seed);
  }

  _markKey(m) {
    return `${m.shipId}|${m.kind}|${m.t.toFixed(3)}|${m.section}|${m.index}`;
  }

  view(shipId) {
    const g = this.sm.ships.get(shipId);
    if (!g || !this.timeline) return null;
    let v = this.views.get(shipId);
    if (v && v.group === g) return v;
    if (v) v.dispose();
    const sd = this.timeline.ships.get(shipId);
    if (!sd) return null;
    v = new ShipView(this, sd, g);
    this.views.set(shipId, v);
    return v;
  }

  /**
   * World position + normal of a mark at its impact time (scene units).
   * The mark is a hull-kit point: `k` is the scene km per kit unit it is
   * placed at - by default the hull's draw scale this frame (render/
   * Scale.js), so the point lies on the hull as it is drawn now.
   */
  markWorld(m, res, outP, outN, k = this.sm.kOf?.(m.shipId) ?? 1) {
    const SC = this.SCALE;
    const B = localBasis(m.shipFwd, _basis, m.shipUp);
    const p = res.p, n = res.n;
    const sp = m.shipPos || [0, 0, 0];
    outP.set(
      sp[0] * SC + (B.x[0] * p.x + B.y[0] * p.y + B.z[0] * p.z) * k,
      sp[1] * SC + (B.x[1] * p.x + B.y[1] * p.y + B.z[1] * p.z) * k,
      sp[2] * SC + (B.x[2] * p.x + B.y[2] * p.y + B.z[2] * p.z) * k);
    outN.set(
      B.x[0] * n.x + B.y[0] * n.y + B.z[0] * n.z,
      B.x[1] * n.x + B.y[1] * n.y + B.z[1] * n.z,
      B.x[2] * n.x + B.y[2] * n.y + B.z[2] * n.z).normalize();
  }

  _freeSpall(b) {
    const m = this.spallOwner[b];
    if (m) m._spallBlock = -1;
    this.spallOwner[b] = null;
    for (let i = 0; i < SPALL_BLOCK; i++) this.spall.hide(b * SPALL_BLOCK + i);
  }

  _allocSpall(m, view) {
    let b = this.spallOwner.indexOf(null);
    if (b < 0) return;
    this.spallOwner[b] = m;
    m._spallBlock = b;
    const res = view.resolve(m);
    const P = new THREE.Vector3(), N = new THREE.Vector3();
    // Spall is world-space but belongs to the hull: placed, thrown and
    // sized at the hull's draw scale, and written again when that changes
    const hk = bakeScale(this.sm.kOf?.(m.shipId) ?? 1);   // (snapped: see Scale.bakeScale)
    m._spallK = hk;
    this.markWorld(m, res, P, N, hk);
    const SC = this.SCALE;
    const baseVel = new THREE.Vector3(m.shipVel[0] * SC, m.shipVel[1] * SC, m.shipVel[2] * SC);
    const W = view.W * hk;
    const tangent = new THREE.Vector3();
    const dir = new THREE.Vector3();
    const vel = new THREE.Vector3();
    const axis = new THREE.Vector3();
    // Out of the crater itself comes `debris`; the shock that runs through the
    // plate shakes paint and scale off the skin all round it as well, slowly
    // and straight up
    const count = Math.min(SPALL_BLOCK, m.debris), shaken = m.kind === 'scorch' ? 0 : Math.min(SPALL_BLOCK - count, 6 + Math.round(9 * m.severity));
    const rim = woundLook(m, incidence(m, res.n), view.W).H * hk;
    const spread = m.kind === 'torpedo' ? 0.9 : 0.7;
    const speedK = W * (m.kind === 'torpedo' ? 1.3 : 0.8) * (0.7 + 0.35 * m.severity);
    for (let i = 0; i < SPALL_BLOCK; i++) {
      const idx = b * SPALL_BLOCK + i;
      if (i >= count + shaken) { this.spall.hide(idx); continue; }
      const r = (k) => hash01(m.seed, 2000 + i, k);
      if (i >= count) {
        tangent.set(r(1) - 0.5, r(2) - 0.5, r(3) - 0.5);
        tangent.addScaledVector(N, -tangent.dot(N)).normalize();
        const far = rim * (1.2 + 2.4 * r(4)), size = rim * (0.05 + 0.16 * Math.pow(r(8), 2));
        _v.copy(P).addScaledVector(tangent, far).addScaledVector(N, W * 0.004);
        vel.copy(baseVel).addScaledVector(N, speedK * (0.05 + 0.30 * r(5)) * rim / far).addScaledVector(tangent, speedK * 0.10 * r(6));
        axis.set(r(5) - 0.5, r(6) - 0.5, r(7) - 0.5).normalize();
        this.spall.set(idx, _v, m.t + 0.012 * far / rim, vel, SPALL_LIFE * (0.4 + 0.5 * r(10)), axis, 1 + 7 * r(12), size, size * 0.10, size * (0.5 + 0.5 * r(9)), 0);
        continue;
      }
      tangent.set(r(1) - 0.5, r(2) - 0.5, r(3) - 0.5).multiplyScalar(2 * spread);
      dir.copy(N).add(tangent).normalize();
      const sp = speedK * (0.25 + 1.1 * Math.pow(r(4), 1.6));
      vel.copy(baseVel).addScaledVector(dir, sp);
      axis.set(r(5) - 0.5, r(6) - 0.5, r(7) - 0.5).normalize();
      // Spall is torn plating: mostly thin flakes a few metres across on
      // the (8x oversize) hull, a few chunkier bits; only a handful leave
      // glowing, and they cool to bare metal within a second or so.
      const size = W * (0.0015 + 0.0050 * Math.pow(r(8), 3)) * (0.8 + 0.4 * m.severity);
      const flat = r(9) < 0.7;
      _v.copy(P).addScaledVector(N, W * 0.02);
      const life = SPALL_LIFE * (0.55 + 0.45 * r(10));
      const hot = r(11);
      const heat = (m.kind === 'slug' ? 0.15 + 0.4 * hot * hot : 0.3 + 0.55 * hot * hot);
      this.spall.set(idx, _v, m.t, vel, life, axis, 1 + 5 * r(12),
        size * (flat ? 1.7 : 0.9), size * (flat ? 0.12 + 0.16 * r(13) : 0.5), size * (flat ? 0.35 + 0.6 * r(14) : 0.7), heat);
    }
  }

  _updateSpall(now) {
    const marks = this.timeline.marks;
    // free blocks whose mark is outside its flight window
    for (let b = 0; b < SPALL_BLOCKS; b++) {
      const m = this.spallOwner[b];
      if (m && (m.t > now || now - m.t > SPALL_LIFE || bakeScale(this.sm.kOf?.(m.shipId) ?? 1) !== m._spallK)) this._freeSpall(b);
    }
    // allocate for marks in flight
    let lo = marksUpTo(marks, now - SPALL_LIFE);
    const hi = marksUpTo(marks, now);
    for (let i = lo; i < hi; i++) {
      const m = marks[i];
      if (m._spallBlock >= 0 || !(m.debris > 0)) continue;
      const v = this.view(m.shipId);
      if (!v) continue;
      this._allocSpall(m, v);
    }
    for (const v of this.views.values()) {
      for (const h of v.wings.hits) if (h.t <= now && now - h.t <= SPALL_LIFE && !(h._spallBlock >= 0)) this._allocSpray(h, v, v.wings);
      for (const h of v.bells.hits) if (h.t <= now && now - h.t <= SPALL_LIFE && !(h._spallBlock >= 0)) this._allocSpray(h, v, v.bells);
    }
    this.spall.flush();
  }

  /**
   * What a struck radiator throws off: scraps of fin, and drops of molten
   * coolant out of the cut channels until the loop is shut off. The drops
   * leave from where the wing is at that moment, straight and at constant
   * speed, and cool on the way.
   */
  _allocSpray(h, v, fitting) {
    const b = this.spallOwner.indexOf(null);
    if (b < 0) return;
    this.spallOwner[b] = h;
    h._spallBlock = b;
    const hk = h._spallK = bakeScale(this.sm.kOf?.(h.shipId) ?? 1), W = v.W * hk, SC = this.SCALE;
    const at = fitting.place(h, new THREE.Vector3(), _ho), nose = _ho.clone(), away = new THREE.Vector3(), axis = new THREE.Vector3(), vel = new THREE.Vector3();
    const bell = fitting === v.bells, width = bell ? v.bells.R : h.r;
    const wingOut = bell ? new THREE.Vector3(nose.x, nose.y, 0).normalize() : new THREE.Vector3(at.x, at.y, 0).normalize();
    // stowed, the wing is a pack in its cassette and the coolant is drained;
    // off a bell run drops of its own molten lip
    const drops = bell || h.out > 0.5 ? Math.min(22, 8 + Math.round(26 * h.lost)) : 0, scraps = Math.min(SPALL_BLOCK - drops, 4 + Math.round(9 * h.lost));
    for (let i = 0; i < SPALL_BLOCK; i++) {
      const idx = b * SPALL_BLOCK + i, r = (k) => hash01(h.seed, 5000 + i, k);
      const drop = i < drops, late = drop ? SPRAY_S * (i / drops) ** 1.5 : 0;
      const st = i < drops + scraps ? shipStateAt(this.timeline.trace, h.shipId, h.t + late, this._st) : null;
      if (!st) { this.spall.hide(idx); continue; }
      const B = localBasis(st.fwd, _basis, st.up);
      const turn = (p, out) => out.set(B.x[0] * p.x + B.y[0] * p.y + B.z[0] * p.z, B.x[1] * p.x + B.y[1] * p.y + B.z[1] * p.z, B.x[2] * p.x + B.y[2] * p.y + B.z[2] * p.z);
      away.copy(at).addScaledVector(wingOut, (r(1) - 0.5) * 1.6 * width).setZ(at.z + (r(2) - 0.5) * 1.6 * width);
      turn(away, _v).multiplyScalar(hk);
      _v.x += st.pos[0] * SC; _v.y += st.pos[1] * SC; _v.z += st.pos[2] * SC;
      // drops squirt along the wing out of the stubs, scraps go with the round
      const side = drop ? (r(3) - 0.5) * 1.1 : 0.4 + 0.8 * r(3);
      away.copy(nose).multiplyScalar(side).addScaledVector(wingOut, drop ? 0.35 + 0.9 * r(4) : 0.7 * (r(4) - 0.4)).setZ((r(5) - 0.5) * (drop ? 0.5 : 1.2));
      turn(away, vel).multiplyScalar(W * (drop ? 0.10 + 0.30 * r(6) * (1 - late / SPRAY_S) : 0.12 + 0.5 * r(6) ** 2));
      vel.x += st.vel[0] * SC; vel.y += st.vel[1] * SC; vel.z += st.vel[2] * SC;
      axis.set(r(7) - 0.5, r(8) - 0.5, r(9) - 0.5).normalize();
      const size = drop ? W * (0.0022 + 0.0042 * r(10) ** 2) : W * (0.004 + 0.018 * r(10) ** 2);
      if (drop) this.spall.set(idx, _v, h.t + late, vel, 3.5 + 4 * r(11), axis, 1, size, size, size, 0.9 + 0.7 * r(12));
      else this.spall.set(idx, _v, h.t, vel, SPALL_LIFE * (0.5 + 0.5 * r(11)), axis, 1 + 6 * r(12), size, size * 0.06, size * (0.4 + 1.2 * r(13)), 0.5 * r(14));
    }
  }

  /**
   * Blasts anchored to their recorded times: weapon strikes (on the hull
   * at the mark's crater, carried with the struck ship) and recorded
   * cook-offs. A backward seek clears them and they
   * respawn mid-life from the same times.
   */
  _updateBlasts(now) {
    const marks = this.timeline.marks;
    const lo = marksUpTo(marks, now - STRIKE_WINDOW);
    const hi = marksUpTo(marks, now);
    const SC = this.SCALE;
    for (let i = lo; i < hi; i++) {
      const m = marks[i];
      const kind = m.blast || m.strike;
      if (!kind || this.blastSpawned.has(m.uid)) continue;
      if (m.blast && now - m.t > 4.0) continue;
      const v = this.view(m.shipId);
      if (!v) continue;
      this.blastSpawned.add(m.uid);
      const res = v.resolve(m);
      const P = new THREE.Vector3(), N = new THREE.Vector3();
      // Positions here are kit units about the hull centre (`anchor`, its
      // real position at the mark's time): the Blast draws offset and size
      // at the hull's live draw scale (Explosion.js Blast, render/Scale.js)
      this.markWorld(m, res, P, N, 1);
      const sp = m.shipPos || [0, 0, 0];
      const anchor = new THREE.Vector3(sp[0] * SC, sp[1] * SC, sp[2] * SC);
      const baseVel = new THREE.Vector3(m.shipVel[0] * SC, m.shipVel[1] * SC, m.shipVel[2] * SC);
      if (m.blast) {
        P.addScaledVector(N, v.W * 0.05);
        this.sm._spawnBlast({
          position: P, anchor, shipId: m.shipId, dir: N, kind: m.blast, category: 'damage', spawnTime: m.t,
          scale: v.W * 0.62, baseVel
        });
        continue;
      }
      P.addScaledVector(N, v.W * 0.015);
      this.sm._spawnBlast({
        position: P, anchor, shipId: m.shipId, dir: strikeSpallDir(m, N, new THREE.Vector3()), normal: N, along: strikeTravel(m, new THREE.Vector3()), kind: m.strike, category: 'damage',
        spawnTime: m.t, scale: impactScale(m, v.W), impactGain: m.impactGain, baseVel
      });
      // A round that punches clean through the hull exits out the far side
      // along its true 3D trajectory (or legacy torpedo breach on narrow hulls)
      if (goesThrough(m)) {
        const ex = v.exitPoint(res, m);
        if (ex) {
          const XP = new THREE.Vector3(), XN = new THREE.Vector3();
          this.markWorld(m, ex, XP, XN, 1);
          this.sm._spawnBlast({
            position: XP.addScaledVector(XN, v.W * 0.02), anchor, shipId: m.shipId, dir: XN, kind: 'exitJet', category: 'damage',
            spawnTime: m.t + EXIT_JET_DELAY_S, scale: impactScale(m, v.W) * 0.85, impactGain: m.impactGain, baseVel
          });
        }
      }
    }
    // Mount cook-offs: a destroyed battery / spinal mount goes up once
    for (const v of this.views.values()) {
      if (!v.sd.wrecks?.length) continue;
      if (!v.wrecks) v._assignWrecks();
      for (const e of v.wrecks) {
        if (!e.local || e.t > now) continue;
        // a destroyed fitting (mount_damaged) keeps spitting sparks for a
        // while, thinning out: seeded spits on battle time
        if (e.mount && !e.hitOnly && now - e.t < MOUNT_VENT_S + 1) {
          const k = Math.floor((now - e.t - 0.7) / MOUNT_VENT_STEP);
          for (let j = Math.max(0, k - 1); j <= k; j++) {
            const dt = mountVentTime(e.seed, j);
            const key = `${e.uid}v${j}`;
            if (dt < 0 || now < e.t + dt || now - (e.t + dt) > 0.8 || this.blastSpawned.has(key)) continue;
            this.blastSpawned.add(key);
            this._spawnMountBlast(v, e, e.t + dt, 'ablate', e.size * 1.5);
          }
        }
        if (now - e.t > 4.0 || this.blastSpawned.has(e.uid)) continue;
        this.blastSpawned.add(e.uid);
        // struck but working: a spit of sparks; knocked out: it goes up once
        this._spawnMountBlast(v, e, e.t, e.hitOnly ? 'pop' : 'secondary', e.size * (e.hitOnly ? 1.3 : 0.9));
      }
    }
    // A radiator wing struck while it was out: a flash at the hole
    for (const v of this.views.values()) {
      for (const h of v.wings.hits) {
        if (h.t > now || now - h.t > 4 || h.out < 0.5 || h.cause === 'wash' || this.blastSpawned.has(h.uid)) continue;
        this.blastSpawned.add(h.uid);
        const e = { local: new THREE.Vector3(), normal: new THREE.Vector3(), size: Math.max(h.r, 0.04 * v.W) };
        v.wings.place(h, e.local, e.normal);
        this._spawnMountBlast(v, e, h.t, 'pop', e.size * 2.2);
      }
    }
  }

  /** A blast on a wrecked mount `e` of view `v`, born at battle time `t`. */
  _spawnMountBlast(v, e, t, kind, scale) {
    const SC = this.SCALE;
    const st = shipStateAt(this.timeline.trace, v.id, t, this._st);
    if (!st) return;
    const B = localBasis(st.fwd, _basis, st.up);
    const P = new THREE.Vector3(), N = new THREE.Vector3();
    const toWorld = (l, out, w) => out.set(
      B.x[0] * l.x + B.y[0] * l.y + B.z[0] * l.z + w[0],
      B.x[1] * l.x + B.y[1] * l.y + B.z[1] * l.z + w[1],
      B.x[2] * l.x + B.y[2] * l.y + B.z[2] * l.z + w[2]);
    // (kit units about the hull centre: the Blast applies the draw scale)
    const anchor = new THREE.Vector3(st.pos[0] * SC, st.pos[1] * SC, st.pos[2] * SC);
    toWorld(e.local, P, [anchor.x, anchor.y, anchor.z]);
    toWorld(e.normal, N, [0, 0, 0]).normalize();
    this.sm._spawnBlast({
      position: P.addScaledVector(N, e.size * 0.3), anchor, shipId: v.id, dir: N, kind, category: 'damage', spawnTime: t,
      scale, baseVel: new THREE.Vector3(st.vel[0] * SC, st.vel[1] * SC, st.vel[2] * SC)
    });
  }

  /** Drive damage of a ship at battle time `now` (engineStateAt), or null. */
  engineAt(shipId, now) {
    return engineStateAt(this.timeline?.ships.get(shipId), now);
  }

  /**
   * Hull wear of a ship at battle time `t` (hullWearAt) plus the ship's
   * wear skin to copy it from (`skin`, HullWear.sectionSkin), for the torn
   * sections of its breakup. Null without a recording or a drawn ship.
   */
  wearAt(shipId, t) {
    const sd = this.timeline?.ships.get(shipId);
    const g = this.sm.ships.get(shipId);
    if (!sd || !g) return null;
    const w = hullWearAt(this.timeline, shipId, t, null, {}, this.sm.deathInfo?.[shipId]);
    const v = this.views.get(shipId);
    const live = v && v.group === g && v.wear;
    w.skin = live ? v.wear : new HullWear(g, sd.seed);
    // its own copy: the sections keep the soot of the detonation
    w.scars = live ? scarsAt(sd.marks, t, v.W, (m) => v.resolve(m).p, newScars()) : null;
    return w;
  }

  /**
   * The wounds of a ship on a torn-off section of it (the hull kit parts it is
   * made of), as they were at battle time `t`: a mesh in the hull's axes, or
   * null. The caller disposes of its geometry and material; the table of
   * wounds stays the ship's.
   */
  sectionWounds(shipId, parts, t, keep = null) {
    const v = this.view(shipId), from = v?.craterMat.userData.uniforms;
    if (!from) return null;
    v.resolveUpTo(t);
    const geometry = v.skin.section(new Set(parts), keep);
    if (!geometry) return null;
    const preset = this.sm?.gfx?.preset;
    const material = craterMaterial({ now: from.uNow, sun: this.scene.userData.sun, preset }), u = material.userData.uniforms;
    for (const k of ['uTable', 'uW']) u[k].value = from[k].value;
    u.uTexel.value.copy(from.uTexel.value);
    bindCraterStamps(material, this.sm?.renderer, preset);
    const mesh = new THREE.Mesh(geometry, material);
    mesh.onBeforeRender = aimCraters;
    mesh.frustumCulled = false;
    return mesh;
  }

  /** True once a recording is loaded: hit blasts then come from the damage timeline. */
  ownsImpacts() { return !!this.timeline; }

  /**
   * Where a slug / torpedo struck, on the displayed hull: the crater point
   * of its mark (raycast against the hull kit, cached) in world scene
   * units at the impact time, with the outward surface normal. Returns the
   * mark, or null when the round left no mark (or no ship is drawn).
   */
  surfaceFor(ordnanceId, outP, outN, bodyOffset = null) {
    const m = ordnanceId ? this.timeline?.byOrdnance?.get(ordnanceId) : null;
    if (!m) return null;
    const v = this.view(m.shipId);
    if (!v) return null;
    const res = v.resolve(m);
    this.markWorld(m, res, outP, outN);
    if (bodyOffset) {
      if (res.bodyOffset) bodyOffset.copy(res.bodyOffset);
      else bodyOffset.set(0, 0, 0);
    }
    return m;
  }

  /**
   * First point of a ship's drawn hull along a world-space ray (scene
   * units) from `origin` along unit `dir`, at the ship group's current
   * pose, with the outward surface normal (world). False when the ray
   * misses or the ship is not drawn. (Projectiles.dud: a skid on the
   * plating, never inside it.)
   */
  hullSurface(shipId, origin, dir, outP, outN) {
    const v = this.view(shipId);
    if (!v) return false;
    const g = v.group;
    g.updateWorldMatrix(true, false);
    _inv.copy(g.matrixWorld).invert();
    const hit = v._cast(_ho.copy(origin).applyMatrix4(_inv), _hd.copy(dir).transformDirection(_inv));
    if (!hit) return false;
    outP.copy(hit.p).applyMatrix4(g.matrixWorld);
    outN.copy(hit.n).transformDirection(g.matrixWorld);
    return true;
  }

  /** What the camera sees this frame (settled before the effects are placed, main.js). */
  _aimFrustum() {
    const cam = this.sm?.camera;
    if (!cam?.isCamera || !this.sm.viewport) { this.frustum = null; return; }
    cam.updateMatrixWorld();
    this.frustum = (this.frustum || new THREE.Frustum()).setFromProjectionMatrix(_m.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse));
  }

  /**
   * Cutting the plating for a wound takes a phone the better part of a
   * frame. So wounds are worked out before anybody needs them, one a frame
   * and only on frames that had none to make: first the coming hits on the
   * hulls in the picture, then whatever the others have collected. What is
   * drawn does not depend on it.
   */
  _prepare(t) {
    // a hull that goes up in a moment comes before the wounds of the rest
    for (const id of this.shipIds) if (this.views.get(id) && this._cutAhead(id, t - PREPARE_S / 2)) return;
    if (this.woundsMade) return;
    for (const inPicture of [true, false]) for (const id of this.shipIds) {
      const v = this.views.get(id);
      if (v && v.seen === inPicture && (v.prepareNext(t) || this._cutAhead(id, t))) return;
    }
  }

  /** Cut a piece of a ship that will have blown up by `t`. True if there was one to cut. */
  _cutAhead(id, t) {
    const death = this.sm.deathInfo?.[id], ud = this.views.get(id).group.userData;
    if (!Number.isFinite(death?.time) || !ud.parts?.length || !ud.materials) return false;
    const bang = shipDetonationTime(death, this.timeline.ships.get(id)?.deathTime ?? null);
    if (!(bang <= t) || bang <= this.uNow.value) return false;
    const plan = breakPlan(ud, wreckDice(death.time).rnd, this.sm.gfx?.preset?.hullDetail ?? 2);
    if (this.cutPlans.get(id)?.key !== plan.key) this.cutPlans.set(id, plan);
    return cutAhead(ud, this.cutPlans.get(id));
  }

  /** The pieces of a ship that is breaking up now, if they were cut ahead (breakHull `ahead`). */
  takeCuts(id) {
    const plan = this.cutPlans?.get(id) || null;
    this.cutPlans?.delete(id);                      // (the wreck owns the geometry from here on)
    return plan;
  }

  /** Per-frame: called by SceneManager with the playback time. */
  update(now) {
    if (this._warm) {
      this.scene.remove(this._warm);
      this._warm = null;
    }
    this.uNow.value = now;
    if (!this.timeline) return;
    if (now < this.lastNow - 1e-4) {
      // scrubbed backward: blasts respawn from their recorded times
      this.sm._clearBlasts('damage');
      this.blastSpawned.clear();
    }
    this._aimFrustum();
    this.woundsMade = 0;
    for (let i = 0; i < this.shipIds.length; i++) {
      const v = this.view(this.shipIds[i]);
      if (v) v.update(now);
    }
    this._prepare(now + PREPARE_S);
    this._updateSpall(now);
    this._updateBlasts(now);
    this.shells.update(this.timeline.blasts, now, this.SCALE);
    this.sm._updateBlasts('damage', now);
    this.lastNow = now;
  }

  // -------------------------------------------------------------------------
  // Destruction helpers (used by ShipDestruction)
  // -------------------------------------------------------------------------

  /** Release every view, the spall set and the shared programs (reload). */
  dispose() {
    for (const v of this.views.values()) v.dispose();
    this.views.clear();
    for (const w of this._keptWear.values()) w.dispose();
    this._keptWear.clear();
    for (const m of this._warmWings || []) { m.geometry.dispose(); m.material.dispose(); }
    this.sm._clearBlasts?.('damage');
    this.shells.dispose();
    this.scene.remove(this.spall.mesh);
    this.spall.mesh.dispose();
    this.spall.dispose();
    if (this._warm) { this.scene.remove(this._warm); this._warm = null; }
    for (const m of [this.craterMat, this.ventMat, this.sparkMat, this.fireMat, this._warmArc, this.smokeMat, this.debrisMat, this.edgeMat, this.probe.material, this._warmWear, this._warmEnds]) m.dispose();
    for (const g of [this.planeGeom, this.chunkGeom]) g.dispose();
    disposeDamageTextures();
    if (this.scene.userData.damageFX === this) delete this.scene.userData.damageFX;
    this.timeline = null;
  }

  /** A standalone instanced debris cloud (caller owns and disposes it). */
  createDebrisSet(capacity) {
    const set = new DebrisSet(this, capacity);
    this.scene.add(set.mesh);
    const self = this;
    const dispose = set.dispose.bind(set);
    set.dispose = () => { self.scene.remove(set.mesh); dispose(); };
    return set;
  }

  /** Edge-glow overlay material for a hull section (program shared). */
  createEdgeMaterial() {
    const m = this.edgeMat.clone();
    // The clone brings its own copies of the textures. Point it back at the
    // shared ones: nobody would release the copies.
    m.uniforms.uNoise.value = getNoiseTexture();
    m.uniforms.uShard.value = shardTexture();
    return m;
  }
}

/** Share of the hull's length that is gone where it tore. */
const TEAR_GAP = 0.03;

/** Position-only triangles of the parts close to a cut: what the glow of the torn edges is drawn on. */
function nearCuts(parts, cuts, reach) {
  const out = [];
  for (const { geom } of parts) {
    const p = geom.attributes.position, index = geom.index, n = index ? index.count : p.count;
    const box = geom.boundingBox || (geom.computeBoundingBox(), geom.boundingBox);
    if (!cuts.some(z => box.min.z < z + reach && box.max.z > z - reach)) continue;
    const at = p.array;
    for (let i = 0; i < n; i += 3) {
      const a = (index ? index.getX(i) : i) * 3, b = (index ? index.getX(i + 1) : i + 1) * 3, c = (index ? index.getX(i + 2) : i + 2) * 3;
      const lo = Math.min(at[a + 2], at[b + 2], at[c + 2]) - reach, hi = Math.max(at[a + 2], at[b + 2], at[c + 2]) + reach;
      for (const z of cuts) {
        if (z <= lo || z >= hi) continue;
        out.push(at[a], at[a + 1], at[a + 2], at[b], at[b + 1], at[b + 2], at[c], at[c + 1], at[c + 2]);
        break;
      }
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(out, 3));
  return out.length ? g : null;
}

/** The dice of one wreck, seeded by its death: how it tumbles, and then everything about how it breaks. */
export function wreckDice(time) {
  const rnd = mulberry32(Math.floor(time * 131 + 7));
  const axis = new THREE.Vector3(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).normalize();
  return { rnd, axis, rate: 0.08 + rnd() * 0.14 };
}

/**
 * Where a hull will break: one or two ragged tears ahead of the reactor, from
 * the first four throws of the wreck's dice, so the pieces can be cut before
 * the reactor lets go (DamageFX._prepare). `pieces`: the big ones, then the
 * reactor end, which goes to shards.
 */
export function breakPlan(ud, rnd, detail = 2) {
  const L = ud.size?.length || 8, W = ud.size?.width || 1.8;
  const rz = ud.reactorPos ? ud.reactorPos.z : -0.3 * L;
  const cutA = rz + L * (0.12 + 0.06 * rnd());
  const cutB = cutA + L * (0.3 + 0.14 * rnd());
  const three = rnd() < 0.65;
  const seed = Math.floor(rnd() * 1e4);
  const gap = TEAR_GAP * L / 2;
  /** One tear, seen from one side of it: 1 the forward piece, -1 the aft one. The two edges match. */
  const tear = (z, side, k) => ({ at: z + side * gap, side, line: tearLine(z + side * gap, W, seed + k), faces: [] });
  const pieces = three
    ? [{ tears: [tear(cutA, 1, 0), tear(cutB, -1, 1)], lo: cutA, hi: cutB }, { tears: [tear(cutB, 1, 1)], lo: cutB, hi: 1e6 }]
    : [{ tears: [tear(cutA, 1, 0)], lo: cutA, hi: 1e6 }];
  pieces.push({ tears: [tear(cutA, -1, 0)], shards: true });
  return { key: `${cutA}|${cutB}|${three}|${seed}|${detail}`, L, W, cutA, cutB: three ? cutB : null, seed, detail, pieces };
}

/** Cuts made in one go when a hull is taken apart ahead of time (cutAhead). */
const CUTS_A_STEP = 14;

/** Work out one piece of the plan, a few cuts at a time: `parts`, cut where a tear runs through them, and `ends`, the open decks. */
function* cutSteps(ud, plan, piece) {
  const { W } = plan, { tears } = piece, list = [];
  let cuts = 0;
  for (const p of ud.parts) {
    const box = p.geom.boundingBox || (p.geom.computeBoundingBox(), p.geom.boundingBox);
    let part = p;
    for (const t of tears) {
      const lo = t.side * ((t.side > 0 ? box.min.z : box.max.z) - t.at), hi = t.side * ((t.side > 0 ? box.max.z : box.min.z) - t.at), r = RAGGED * W * 1.02;
      if (lo >= r) continue;                       // clear of the tear
      const cut = hi <= -r ? null : cutPart(part.geom, t.line, t.at, t.side, W);
      if (hi > -r && ++cuts % CUTS_A_STEP === 0) yield;
      if (!cut) { part = null; break; }
      const face = outline(cut.rim, W);
      if (face) t.faces.push(face);
      part = { ...p, geom: cut.geom, source: p, faces: { ...part.faces, [t.at]: face } };
    }
    if (part) list.push(part);
  }
  for (const t of tears) {
    const hollow = t.faces.filter(f => f.area > SOLID * W * W).sort((a, b) => b.area - a.area);
    for (let i = 0; i < list.length; i++) {
      const p = list[i], box = p?.geom.boundingBox;
      if (!p || t.side * ((t.side > 0 ? box.min.z : box.max.z) - t.at) > 0.35 * W) continue;
      const geom = unbury(p.geom, hollow, p.faces?.[t.at], t.at, t.side, W);
      if (geom !== p.geom) list[i] = geom && { ...p, geom, source: p.source || p };
      if (++cuts % (3 * CUTS_A_STEP) === 0) yield;
    }
  }
  yield;
  piece.ends = piece.shards ? null : tornGeometry(tears, W, plan.seed, plan.detail);
  piece.parts = list.filter(Boolean).map(p => p.source
    ? { ...p, center: p.geom.boundingBox.getCenter(new THREE.Vector3()) } : p);
}

/** The piece, with whatever is still to be cut on it. */
function cutPiece(ud, plan, piece) {
  while (!piece.parts) (piece.steps ??= cutSteps(ud, plan, piece)).next();
  return piece;
}

/** Take a hull that is about to break one step further apart. False once all its pieces are cut. */
export function cutAhead(ud, plan) {
  const next = plan.pieces.find(p => !p.parts);
  if (next) (next.steps ??= cutSteps(ud, plan, next)).next();
  return !!next;
}

/**
 * Split a built hull into big sections along the long axis: the reactor end
 * is shredded into small chunks (buildDebrisChunks), the rest breaks into one
 * or two large sections that keep their shape. The plating itself is cut
 * along a ragged line, whichever box of the hull kit it runs through, and the
 * opening shows the decks inside (render/TornEnds.js).
 * `wear` (DamageFX.wearAt at the detonation) carries the hulk's stripped
 * armour, soot and reactor heat onto each section (HullWear.sectionSkin),
 * so a beaten hull does not snap back to clean livery when it breaks up.
 * `ahead`: a breakPlan from the same dice whose pieces are cut already.
 * @returns {null | {sections: [{mesh, center, cutLo, cutHi, overlay, wear, ends, parts, keep}], shards: [{mesh, center, size}]}}
 */
export function breakHull(shipGroup, rnd, fx, wear = null, ahead = null) {
  const ud = shipGroup.userData;
  const mats = ud.materials;
  if (!ud.parts?.length || !mats) return null;
  const detail = fx?.sm?.gfx?.preset?.hullDetail ?? 2;
  let plan = breakPlan(ud, rnd, detail);
  if (ahead?.key === plan.key) plan = ahead;
  const { L, W, cutA, cutB } = plan;
  const sections = [];
  for (const piece of plan.pieces) {
    if (piece.shards) continue;
    const { tears, lo, hi } = piece, list = cutPiece(ud, plan, piece).parts;
    if (!list.length) continue;
    const centroid = new THREE.Vector3();
    for (const p of list) centroid.add(p.center);
    centroid.divideScalar(list.length);
    const byMat = new Map();
    for (const p of list) {
      const g = p.geom.clone();
      g.translate(-centroid.x, -centroid.y, -centroid.z);
      if (!byMat.has(p.mat)) byMat.set(p.mat, []);
      byMat.get(p.mat).push(g);
    }
    const geoms = [], materials = [];
    for (const [k, gs] of byMat) {
      const g = BufferGeometryUtils.mergeGeometries(gs, false);
      if (!g || !mats[k]) continue;
      geoms.push(g);
      const m = mats[k].clone();
      m.transparent = true;
      m.emissive = new THREE.Color(0xff7a30);
      m.emissiveIntensity = 0;
      if (m.emissiveMap) m.emissiveMap = null;
      materials.push(m);
    }
    const merged = geoms.length ? BufferGeometryUtils.mergeGeometries(geoms, true) : null;
    if (!merged) continue;
    const mesh = new THREE.Mesh(merged, materials);
    let overlay = null, ends = null;
    if (fx) {
      const og = nearCuts(list, tears.map(t => t.at), 0.2 * L);
      mesh.renderOrder = 7;
      if (og) {
        og.translate(-centroid.x, -centroid.y, -centroid.z);
        const em = fx.createEdgeMaterial();
        em.uniforms.uCutLo.value = lo - centroid.z;
        em.uniforms.uCutHi.value = hi - centroid.z;
        em.uniforms.uEdgeW.value = L * 0.035;
        em.uniforms.uSeed.value = rnd() * 10;
        overlay = new THREE.Mesh(og, em);
        overlay.renderOrder = 8;
        mesh.add(overlay);
      }
      const eg = piece.ends;
      if (eg) {
        ends = new THREE.Mesh(eg, tornEndMaterial({ sun: fx.scene?.userData?.sun, detail, W, now: fx.uNow }));
        ends.name = 'torn_ends';
        ends.position.copy(centroid).negate();       // (its rooms are laid out in the hull's axes)
        ends.renderOrder = 7.2;
        ends.onBeforeRender = aimTornEnd;
        mesh.add(ends);
      }
    }
    // the hulk's wear, frozen at the detonation, between hull and edge glow
    const skin = wear?.skin ? wear.skin.sectionSkin(list, centroid, wear) : null;
    if (skin) {
      skin.renderOrder = 7.5;
      mesh.add(skin);
    }
    sections.push({
      mesh, center: centroid, cutLo: lo, cutHi: hi, overlay, ends, wear: skin, length: list.length,
      parts: list.map(p => p.source || p), keep: (x, y, z) => tears.every(t => t.side * (z - t.line(x, y)) > 0)
    });
  }
  const aft = cutPiece(ud, plan, plan.pieces.at(-1)).parts;
  const shards = aft.length
    ? buildDebrisChunks({ userData: { parts: aft, materials: mats, size: ud.size } }, 6, rnd)
    : [];
  return { sections, shards, cutA, cutB };
}

/** Travel-adjusted time a coilgun hit lands (as BattleLoader.getVisualImpacts). */
export function visualImpactTime(loader, e) {
  const pid = e.data?.projectile_id;
  if (Number.isFinite(e.data?.impact_time_s)) return e.data.impact_time_s;
  const hit = loader.projectileHits?.get(pid);
  const last = loader.lastProjectileState?.get(pid);
  return hit?.impact_position && last?.vel && last.pos ? projectileImpactTime(hit, last) : e.timestamp;
}

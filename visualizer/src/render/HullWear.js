import * as THREE from 'three';
import * as BufferGeometryUtils from 'three/addons/utils/BufferGeometryUtils.js';
import { getNoiseTexture } from './Textures.js';
import { HEAT_GLSL, damageClock, plateField, shardTexture } from './DamageLook.js';
import { hullLights } from './Hulls.js';

/**
 * Cumulative hull wear, drawn as an overlay skin on the ship group (the
 * hull kit and its shared materials stay untouched):
 *
 *  - armour ablation per recorded section (nose / lateral / tail, as a
 *    fraction of the as-built thickness): paint and plating flake away in
 *    angular patches that grow with the loss and prefer whole plates,
 *    exposing pitted, scratched steel with a bright chipped edge
 *  - blue-black soot thrown out of the worst wounds (scarsAt): dense at the
 *    hole, breaking up into streaks away from it, with a soft haze round
 *    them that deepens with lost integrity. Plating goes there and only
 *    there, so an unhurt part of a beaten ship keeps clean paint: a dark
 *    patch where nothing hit reads as a shadow that nothing casts
 *  - the casing of a failing reactor: frames and joints glow first, then
 *    plate after plate at its own temperature, with a crackling flow in the
 *    hot metal, paint that chars and blisters ahead of the glow, and a beat
 *    that quickens toward the end
 *
 * The plates are the drawn ones (DamageLook.plateField, sampled with the
 * hull's own UVs). Lookups use the face's dominant axis instead of three
 * blended projections: hull facets are flat, so nothing is lost, and the
 * whole skin costs seven fetches instead of nine.
 *
 * The overlay is the hull's own geometry (ship-local `userData.parts`),
 * inflated a hair along the normal and depth-tested LessEqual, lit by the
 * same lights. That is a second hull to draw and to light: the low tier
 * leaves soot and bare plate to the craters' own (Craters.js) and draws it
 * for a failing reactor only (`lite`). Built lazily the first time a ship
 * shows any wear; one
 * shared program (customProgramCacheKey) with per-ship uniforms. Every
 * input is a pure function of battle time, so scrubbing is exact.
 */

// Hull kit material keys the wear skin covers (not windows, accents, bells)
const WEAR_MATS = new Set(['hull', 'trim', 'paint', 'dark']);
/** Below this the overlay stays hidden (and is never built). */
export const WEAR_EPS = 0.015;
// sanitised uniform inputs: a missing or non-finite value means "no wear"
const unit = (x) => (Number.isFinite(x) ? Math.min(1, Math.max(0, x)) : 0);
const lossOf = (remaining) => unit(1 - (Number.isFinite(remaining) ? remaining : 1));

/** Wounds the skin draws soot from. */
export const SCARS = 8;
export const newScars = () => Array.from({ length: SCARS }, () => new THREE.Vector4());
/** Seconds a fresh wound takes to blacken the plating round it. */
const SCAR_GROW = 1.5;
const scarRank = new Float64Array(SCARS + 1), scarMark = new Int32Array(SCARS + 1);

/**
 * The worst wounds of a ship at time `t` as soot sources: hull-local point
 * and radius (0: none). A pure function of the marks and `t`. Radii are
 * measured against the first wound that did not make the list, so one that
 * drops out of it has already shrunk to nothing and never pops.
 * @param {Array} marks  DamageTimeline marks, sorted by time
 * @param {(m) => {x, y, z}} pointOf  where a mark sits on the drawn hull
 * @param {THREE.Vector4[]} out  SCARS vectors, written in place
 */
export function scarsAt(marks, t, W, pointOf, out) {
  scarRank.fill(0);
  for (let i = 0; i < marks.length && marks[i].t <= t; i++) {
    const m = marks[i];
    const s = (m.severity || 0) * (m.penetrated ? 1.25 : 1) * (m.vent ? 1.2 : 1) * Math.min(1, (t - m.t) / SCAR_GROW);
    let k = SCARS;
    if (!(s > scarRank[k])) continue;
    for (; k > 0 && s > scarRank[k - 1]; k--) { scarRank[k] = scarRank[k - 1]; scarMark[k] = scarMark[k - 1]; }
    scarRank[k] = s; scarMark[k] = i;
  }
  const floor = scarRank[SCARS];
  for (let k = 0; k < SCARS; k++) {
    const s = scarRank[k];
    if (!(s > floor)) { out[k].set(0, 0, 0, 0); continue; }
    const p = pointOf(marks[scarMark[k]]);
    out[k].set(p.x, p.y, p.z, W * (0.14 + 0.17 * Math.min(s, 1.8)) * Math.sqrt(1 - floor / s) * Math.min(1, s * 4));
  }
  return out;
}

/**
 * Section weights for a ship-local surface point: nose / lateral / tail.
 * The sim splits armour by impact bearing, so forward-facing plating is
 * nose, aft-facing is tail and the flanks are lateral; plating near either
 * end leans to that end. Mirrors the overlay shader (tests pin it).
 * @param {number} nz   local normal z (+1 faces the bow)
 * @param {number} zf   local z / half length (-1 stern .. +1 bow)
 */
export function wearSectionWeights(nz, zf, out = [0, 0, 0]) {
  const s = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
  const nose = s(0.35, 0.8, nz + 0.3 * s(0.55, 0.95, zf));
  const tail = s(0.35, 0.8, -nz + 0.3 * s(0.55, 0.95, -zf));
  const lat = Math.max(0, 1 - nose - tail);
  const sum = Math.max(1e-3, nose + lat + tail);
  out[0] = nose / sum; out[1] = lat / sum; out[2] = tail / sum;
  return out;
}

// Vary the thermal response across the kit's actual plates, stiffeners and
// recessed machinery. One constant byte per vertex keeps edges on the joints.
const CONDUCTION = { hull: 235, trim: 152, dark: 182, paint: 255 };
// Which channel of the plate field a material's joints are in (DamageLook.plateField)
const PLATE_CHANNEL = { hull: 1, trim: 2, dark: 2, paint: 3 };

/** Merge the wear-covered hull parts into one overlay geometry. */
export function wearGeometry(parts, beam) {
  const list = [];
  for (const p of parts || []) {
    if (p.mat && !WEAR_MATS.has(p.mat)) continue;
    const g = p.geom;
    const pos = g?.attributes?.position, nor = g?.attributes?.normal;
    if (!pos || !nor) continue;
    let b = new THREE.BufferGeometry();
    b.setAttribute('position', pos);
    b.setAttribute('normal', nor);
    b.setAttribute('uv', g.attributes.uv || new THREE.BufferAttribute(new Float32Array(pos.count * 2), 2));
    // Tiny external fittings and mast rods have little contact with the casing.
    const box = g.boundingBox;
    let transfer = CONDUCTION[p.mat] ?? CONDUCTION.hull;
    if (box && beam > 0) {
      const area = (box.max.x - box.min.x) * (box.max.y - box.min.y);
      transfer *= 0.18 + 0.82 * Math.min(1, area / (0.008 * beam * beam));
    }
    const conduct = new Uint8Array(pos.count * 4);
    const channel = PLATE_CHANNEL[p.mat] ?? 1;
    for (let i = 0; i < pos.count; i++) { conduct[i * 4] = transfer; conduct[i * 4 + channel] = 255; }
    b.setAttribute('aConduct', new THREE.BufferAttribute(conduct, 4, true));
    if (g.index) { b.setIndex(g.index); b = b.toNonIndexed(); }
    list.push(b);
  }
  if (!list.length) return null;
  const merged = BufferGeometryUtils.mergeGeometries(list, false);
  return merged || null;
}

const WEAR_VERTEX_PARS = /* glsl */`
  attribute vec4 aConduct;   // contact with the casing, plate field channel
  uniform float uInflate;
  uniform vec3 uOrigin;
  varying vec3 vWearPos;
  varying vec3 vWearNor;
  varying vec2 vPlateUv;
  varying vec4 vConduct;
`;

const WEAR_FRAGMENT_PARS = /* glsl */`
  uniform sampler2D uWearNoise;
  uniform sampler2D uShard;
  uniform sampler2D uPlates;
  uniform vec3 uLoss;
  uniform float uSoot;
  uniform float uHeat;
  uniform float uPulse;
  uniform float uReactorZ;
  uniform float uReach;
  uniform float uHalfL;
  uniform float uFreq;
  uniform float uSeed;
  uniform float uClock;
  uniform vec4 uScar[${SCARS}];   // worst wounds: hull-local point, soot radius
  varying vec3 vWearPos;
  varying vec3 vWearNor;
  varying vec2 vPlateUv;
  varying vec4 vConduct;
  ${HEAT_GLSL}
`;

// Runs after <color_fragment>: decides coverage and albedo of the skin
const WEAR_FRAGMENT_MAIN = /* glsl */`
  vec3 wn = normalize(vWearNor);
  float zf = vWearPos.z / uHalfL;
  float wNose = smoothstep(0.35, 0.8, wn.z + 0.3 * smoothstep(0.55, 0.95, zf));
  float wTail = smoothstep(0.35, 0.8, -wn.z + 0.3 * smoothstep(0.55, 0.95, -zf));
  float wLat = max(0.0, 1.0 - wNose - wTail);
  float loss = (uLoss.x * wNose + uLoss.y * wLat + uLoss.z * wTail) / max(1e-3, wNose + wLat + wTail);

  // In-plane coordinates of the facet; x runs along the hull on every flank
  vec3 an = abs(wn);
  bool side = an.x >= an.y && an.x >= an.z, deck = an.y >= an.z;
  vec2 wq = side ? vWearPos.zy : deck ? vWearPos.zx : vWearPos.xy;
  wq *= uFreq;

  // How deep in the soot of the wounds this point is, and which way the
  // nearest of them lies
  float near = 0.0, most = 0.0;
  vec4 from = vec4(0.0, 0.0, 1.0, 1.0);
  for (int i = 0; i < ${SCARS}; i++) {
    vec3 d = vWearPos - uScar[i].xyz;
    float r2 = uScar[i].w * uScar[i].w;
    float w = r2 / (r2 + dot(d, d) + 1e-6);
    w *= w;
    near += w * (1.0 - near);
    if (w > most) { most = w; from = vec4(d, uScar[i].w); }
  }
  // Away from every wound and from the reactor the plating is as built (most
  // of a hull, and all that follows here is spent on the rest)
  float dz = abs(vWearPos.z - uReactorZ);
  if (near < 0.02 && dz >= uReach) discard;
  vec4 n1 = texture2D(uWearNoise, wq * 0.55 + uSeed);                // hull-sized areas
  // Streaks run outward from that wound. (Explicit level: the direction
  // jumps where two wounds meet, and an implicit one would draw the seam.)
  vec2 out2 = side ? from.zy : deck ? from.zx : from.xy;
  float outR = length(out2);
  vec2 outD = out2 / max(outR, 1e-4);
  float pix = length(fwidth(vWearPos)) * 512.0;
  vec4 ray = texture2DLodEXT(uWearNoise, outD * 0.62 + uSeed + outR * uFreq * 0.10, clamp(log2(max(pix * 0.62 / max(outR, 1e-3), 1e-3)), 0.0, 7.0));
  vec4 n2 = texture2D(uWearNoise, wq * 4.3 - uSeed * 1.3);           // ragged edges, pitting
  vec4 streak = texture2D(uWearNoise, wq * vec2(0.62, 5.4) + uSeed * 0.7);
  vec4 shard = texture2D(uShard, wq * 2.3 + uSeed * 1.9);
  float plate = dot(texture2D(uPlates, vPlateUv).rgb, vConduct.yzw);
  float seam = 1.0 - smoothstep(0.06, 0.26, plate);
  // a joint belongs to no plate: neutral, or the seams would strip first everywhere
  float id = mix(0.5, clamp((plate - 0.36) * 1.5625, 0.0, 1.0), smoothstep(0.20, 0.45, plate));

  // Patch field: the plating goes where the field falls under the loss.
  // Whole plates lean one way, cells give the edge its corners.
  float raw = 0.80 * (n1.b - 0.5) + 0.5 * (n1.r - 0.5) + 0.52 * (id - 0.5) + 0.13 * (n2.g - 0.5) + 0.12 * (shard.g - 0.5) - 0.42 * near;
  float field = smoothstep(-0.27, 0.27, raw);
  // Thickness lost is not area lost: even a section ablated to nothing
  // keeps islands of plating and paint
  float target = pow(loss, 1.3) * 0.84 * smoothstep(0.05, 0.40, near);
  // (the field is 0 over whole areas: without the wear gate a section with
  // all of its armour left would strip there, as 0 is not under 0)
  float over = target - field;
  float worn = smoothstep(0.0, 0.03, target);
  float strip = smoothstep(-0.008, 0.012, over) * worn;
  float rim = smoothstep(-0.07, -0.008, over) * (1.0 - strip) * worn;
  float chip = strip * (1.0 - smoothstep(0.012, 0.055, over));       // bright broken edge of the coat
  // Soot: solid at the wound, streaks further out, a soft haze round them.
  // Joints hold more of it.
  float thrown = smoothstep(0.13, 0.58, near + (ray.b * 0.5 + ray.g * 0.5 - 0.5) * 5.0 * sqrt(max(near, 0.0)) * (1.0 - near));
  float haze = smoothstep(0.50, 0.78, n1.g + 0.25 * near) * 0.30 * smoothstep(0.06, 0.26, near);
  float soot = clamp(thrown * (0.55 + 0.45 * uSoot) + uSoot * haze, 0.0, 1.0) * (0.86 + 0.14 * seam);
  // Baked on in flecks that follow the grain of the plate: an even black
  // gradient would read as a shadow. The wound's own soot is in its crater.
  soot *= smoothstep(0.10, 0.62, soot + 0.55 * (shard.b - 0.5) + 0.45 * (shard.a - 0.3)) * 0.82;
  // ablated armour: heat-darkened, pitted steel, scratched, joints still open
  float grit = shard.b;
  // (bluish on purpose: the warm sun turns a neutral grey olive beside the paint)
  vec3 bare = mix(vec3(0.058, 0.064, 0.078), vec3(0.150, 0.166, 0.200), clamp(grit * grit * 0.3 + 0.8 * (id - 0.5) + 0.42, 0.0, 1.0));
  bare *= 1.0 - 0.45 * smoothstep(0.48, 0.70, streak.b);
  bare += vec3(0.17, 0.165, 0.16) * smoothstep(0.62, 0.74, shard.a) * smoothstep(0.42, 0.62, n1.r);
  bare = mix(bare, vec3(0.265, 0.285, 0.33), chip * 0.75);
  bare *= 1.0 - 0.55 * seam;
  vec3 temper = mix(vec3(0.060, 0.062, 0.070), vec3(0.046, 0.057, 0.105), smoothstep(0.3, 0.7, n2.r));
  vec3 sootC = vec3(0.0140, 0.0155, 0.0195);
  wearStrip = strip;
  float a = clamp(strip * 0.95 + (rim * 0.5 + soot * 0.86) * (1.0 - strip), 0.0, 0.96);
  vec3 skin = mix(mix(sootC, temper, rim / max(1e-3, rim + 2.0 * soot)), bare * (1.0 - 0.8 * thrown), strip);

  // Heat soaks into metal from the casing out. Distance imposes a hard
  // limit even on stripped plating and on the smallest hulls.
  if (dz < uReach) {
    float x = dz / max(0.0001, uReach);
    float away = vWearPos.z > uReactorZ ? 1.0 : -1.0;
    float stock = vConduct.x * (1.0 - 0.46 * smoothstep(0.18, 0.35, length(vWearPos.xy) * uFreq));
    // Hot metal flows outward from the core in two layers that never line up
    vec4 flow = texture2D(uShard, wq * 1.7 + vec2(-away * uClock * 0.034, uClock * 0.006));
    vec4 flow2 = texture2D(uShard, wq * 3.9 + vec2(-away * uClock * 0.071, -uClock * 0.011) + 0.37);
    float vein = flow.a * 0.6 + flow2.a * 0.4;
    // Each plate takes the heat its own way: thick ones lag, thin ones lead
    float lag = (id - 0.5) * 0.62 + (n1.r - 0.5) * 0.75 + (shard.g - 0.5) * 0.10;
    float front = clamp(0.84 + lag, 0.38, 1.0);
    float y = x / front;
    float temp = max(0.0, 1.0 - y * (0.62 + 0.38 * y)) * (0.97 + 0.42 * lag);
    // Joints and the frames under the skin carry it further and sooner
    float hoop = abs(fract((vWearPos.z - uReactorZ) * uFreq * 5.2 + 0.5) - 0.5);
    float frame = max(seam, 0.8 * (1.0 - smoothstep(0.03, 0.075, hoop)));
    float lead = max(0.0, 1.0 - x * (0.35 + 0.65 * x));
    temp = max(temp, frame * lead * (0.80 + 0.3 * n2.g));
    temp *= 0.80 + 0.46 * vein;
    // Fine cracks open in the scale where the plate is about to go
    temp += 0.16 * temp * (1.0 - smoothstep(0.0, 0.13, shard.r)) * smoothstep(0.35, 0.8, temp);
    temp *= uHeat * stock * (1.0 + 0.20 * uPulse * (1.0 - x * x)) * 1.22 * (1.0 - smoothstep(0.90, 1.0, x));
    wearEmission = heatRamp(temp) * smoothstep(0.05, 0.2, temp);
    // Ahead of the glow the paint, numbers and all, chars and lifts in blisters
    float scale = smoothstep(0.045, 0.13, temp);
    float blister = scale * (1.0 - smoothstep(0.24, 0.44, temp));
    float dome = smoothstep(0.06, 0.34, shard.r);
    vec3 charC = mix(vec3(0.010, 0.009, 0.0085), vec3(0.075, 0.066, 0.058), blister * dome * (0.35 + 0.65 * shard.g));
    wearEmission += vec3(1.5, 0.24, 0.028) * blister * (1.0 - smoothstep(0.0, 0.10, shard.r)) * step(0.52, shard.g) * (0.4 + 0.6 * uPulse);
    skin = mix(skin, charC, scale * 0.94);
    a = max(a, scale * (0.88 - 0.2 * smoothstep(0.5, 1.0, temp)));
  }
  if (a < 0.004) discard;
  diffuseColor = vec4(skin, a * diffuseColor.a);   // .a = material opacity
`;

/**
 * The overlay skin of one ship. `update` sets the wear and returns false
 * while there is nothing to show (and nothing has been built).
 */
export class HullWear {
  /**
   * @param {THREE.Group} group  ship group (hull kit with userData.parts)
   * @param {number} seed        stable per-ship seed
   */
  constructor(group, seed = 0) {
    this.group = group;
    const ud = group.userData;
    this.L = ud.size?.length || 8;
    this.W = ud.size?.width || 1.8;
    this.seed = seed;
    this.mesh = null;
    this.failed = false;
    this.lite = false;                 // low tier: the reactor's glow only
    this.uniforms = {
      uWearNoise: { value: null },     // shared noise, fetched on first build
      uShard: { value: shardTexture() },
      uPlates: { value: plateField(ud.materials) },
      uClock: damageClock,             // battle time, one object for every skin
      uPulse: { value: 0 },
      uLoss: { value: new THREE.Vector3() },
      uSoot: { value: 0 },
      uHeat: { value: 0 },
      uReactorZ: { value: ud.reactorPos?.z ?? -0.3 * this.L },
      uReach: { value: 0 },
      uScar: { value: newScars() },
      uHalfL: { value: this.L * 0.5 },
      uFreq: { value: 0.45 / this.W },
      uSeed: { value: (seed % 997) * 0.0137 },
      uInflate: { value: this.W * 0.0035 },
      uOrigin: { value: new THREE.Vector3() }   // geometry offset from ship-local (torn sections)
    };
  }

  _build() {
    const geom = wearGeometry(this.group.userData.parts, this.W);
    if (!geom) { this.failed = true; return; }
    this.uniforms.uWearNoise.value ||= getNoiseTexture();
    this.material = createWearMaterial(this.uniforms);
    this.mesh = new THREE.Mesh(geom, this.material);
    this.mesh.name = 'hull_wear';
    this.mesh.renderOrder = 5;          // under crater decals (6) and vents
    this.mesh.frustumCulled = false;
    this.mesh.userData.damageFx = true; // not a hull part for DamageFX raycasts
    this.group.add(this.mesh);
  }

  /**
   * @param {{nose, lateral, tail}} armor  remaining fraction per section (0..1)
   * @param {number} soot  0..1
   * @param {number} heat  0..1 temperature over the reactor
   * @param {number} reach  distance from the reactor as a fraction of length
   * @param {number} pulse  0..1 beat of the failing reactor (reactorPulseAt)
   * @param {THREE.Vector4[]} scars  soot sources (scarsAt), copied
   * @returns {boolean} whether the overlay is drawn this frame
   */
  update(armor, soot, heat, reach, pulse = 0, scars = null) {
    // Every uniform stays finite whatever the caller passes: GLSL ES leaves
    // NaN undefined, and a driver that propagates it would paint the skin
    // black or NaN (which bloom then smears across the frame)
    const u = this.uniforms;
    u.uLoss.value.set(lossOf(armor?.nose), lossOf(armor?.lateral), lossOf(armor?.tail));
    u.uSoot.value = unit(soot);
    u.uHeat.value = unit(heat);
    u.uReach.value = unit(reach) * this.L;
    u.uPulse.value = unit(pulse);
    setScars(u, scars);
    const L = u.uLoss.value;
    const any = (this.lite ? u.uHeat.value : Math.max(L.x, L.y, L.z, u.uSoot.value, u.uHeat.value)) > WEAR_EPS;
    if (!any) { if (this.mesh) this.mesh.visible = false; return false; }
    if (!this.mesh && !this.failed) this._build();
    if (!this.mesh) return false;
    this.mesh.visible = true;
    return true;
  }

  /**
   * A frozen copy of this skin for a torn hull section (ShipDestruction):
   * uOrigin keeps plating, damage and the hot metal in the original hull
   * coordinates so they stay attached to the right piece as it cools.
   * @param {Array} parts   hull kit parts of the section (ship-local)
   * @param {THREE.Vector3} origin  the section's ship-local centroid
   * @param {{armor, soot, reach, heat}} wear  wear at the detonation (hullWearAt)
   */
  sectionSkin(parts, origin, wear) {
    const a = wear?.armor;
    const loss = [lossOf(a?.nose), lossOf(a?.lateral), lossOf(a?.tail)];
    const soot = unit(wear?.soot);
    if ((this.lite ? unit(wear?.heat) : Math.max(...loss, soot, unit(wear?.heat))) <= WEAR_EPS) return null;
    const geom = wearGeometry(parts, this.W);
    if (!geom) return null;
    geom.translate(-origin.x, -origin.y, -origin.z);
    const u = {};
    // own vectors, shared noise texture (a cloned Texture would re-upload)
    for (const [k, v] of Object.entries(this.uniforms)) u[k] = v === damageClock ? v : { value: v.value?.isVector3 ? v.value.clone() : v.value };
    u.uScar = { value: newScars() };
    setScars(u, wear.scars);
    u.uLoss.value.set(...loss);
    u.uSoot.value = soot;
    u.uHeat.value = unit(wear.heat);
    u.uReach.value = unit(wear.reach) * this.L;
    u.uOrigin.value.copy(origin);
    const mesh = new THREE.Mesh(geom, createWearMaterial(u));
    mesh.name = 'hull_wear_section';
    mesh.frustumCulled = false;
    mesh.userData.uniforms = u;
    mesh.userData.heat = u.uHeat.value;
    return mesh;
  }

  dispose() {
    if (!this.mesh) return;
    this.group.remove(this.mesh);
    this.mesh.geometry.dispose();
    this.material.dispose();
    this.mesh = null;
  }
}

function setScars(u, scars) {
  for (let i = 0; i < SCARS; i++) {
    const s = scars?.[i], ok = s && Number.isFinite(s.x + s.y + s.z + s.w);
    if (ok) u.uScar.value[i].copy(s); else u.uScar.value[i].set(0, 0, 0, 0);
  }
}

/** The shared-program wear material bound to `uniforms` (one per ship). */
export function createWearMaterial(uniforms) {
  if (!uniforms.uWearNoise.value) uniforms.uWearNoise.value = getNoiseTexture();
  const mat = new THREE.MeshStandardMaterial({
    color: 0xffffff, roughness: 0.9, metalness: 0.15, envMapIntensity: 0.6,
    emissive: 0x000000, transparent: true, depthWrite: false, depthFunc: THREE.LessEqualDepth
  });
  mat.extensions = { derivatives: true, shaderTextureLOD: true };     // (WebGL 1 only)
  mat.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, uniforms);
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', `#include <common>\n${WEAR_VERTEX_PARS}`)
      .replace('#include <begin_vertex>', `#include <begin_vertex>
        vWearPos = position + uOrigin;
        vWearNor = normal;
        vPlateUv = uv;
        vConduct = aConduct;
        transformed += normal * uInflate;`);
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', `#include <common>\n${WEAR_FRAGMENT_PARS}`)
      .replace('#include <color_fragment>', `#include <color_fragment>
        float wearStrip = 0.0;
        vec3 wearEmission = vec3(0.0);
        {
          ${WEAR_FRAGMENT_MAIN}
        }`)
      .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
        roughnessFactor = mix(0.95, 0.52, wearStrip);`)
      .replace('#include <metalnessmap_fragment>', `#include <metalnessmap_fragment>
        metalnessFactor = mix(0.12, 0.7, wearStrip);`)
      .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
        totalEmissiveRadiance += wearEmission;`)
      .replace('#include <lights_fragment_begin>', hullLights);
  };
  mat.customProgramCacheKey = () => 'hull-wear-v7';
  return mat;
}

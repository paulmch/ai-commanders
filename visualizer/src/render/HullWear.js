import * as THREE from 'three';
import * as BufferGeometryUtils from 'three/addons/utils/BufferGeometryUtils.js';
import { getNoiseTexture } from './Textures.js';

/**
 * Cumulative hull wear, drawn as an overlay skin on the ship group (the
 * hull kit and its shared materials stay untouched):
 *
 *  - armour ablation per recorded section (nose / lateral / tail, as a
 *    fraction of the as-built thickness): paint and plating strip away in
 *    noise-shaped patches that grow with the loss, exposing pitted, dull
 *    bare structure ringed with soot
 *  - soot and scorching that spreads with lost hull integrity, so a beaten
 *    ship reads darker even at fleet range
 *  - local heat conduction through the plating over a failing reactor
 *
 * The overlay is the hull's own geometry (ship-local `userData.parts`),
 * inflated a hair along the normal and depth-tested LessEqual, lit by the
 * same lights. Built lazily the first time a ship shows any wear; one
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
    // Tiny external fittings and mast rods have little contact with the casing.
    const box = g.boundingBox;
    let transfer = CONDUCTION[p.mat] ?? CONDUCTION.hull;
    if (box && beam > 0) {
      const area = (box.max.x - box.min.x) * (box.max.y - box.min.y);
      transfer *= 0.18 + 0.82 * Math.min(1, area / (0.008 * beam * beam));
    }
    const conduct = new Uint8Array(pos.count).fill(transfer);
    b.setAttribute('aConduct', new THREE.BufferAttribute(conduct, 1, true));
    if (g.index) { b.setIndex(g.index); b = b.toNonIndexed(); }
    list.push(b);
  }
  if (!list.length) return null;
  const merged = BufferGeometryUtils.mergeGeometries(list, false);
  return merged || null;
}

const WEAR_VERTEX_PARS = /* glsl */`
  attribute float aConduct;
  uniform float uInflate;
  uniform vec3 uOrigin;
  varying vec3 vWearPos;
  varying vec3 vWearNor;
  varying float vConduct;
`;

const WEAR_FRAGMENT_PARS = /* glsl */`
  uniform sampler2D uWearNoise;
  uniform vec3 uLoss;
  uniform float uSoot;
  uniform float uHeat;
  uniform float uReactorZ;
  uniform float uReach;
  uniform float uHalfL;
  uniform float uFreq;
  uniform float uSeed;
  varying vec3 vWearPos;
  varying vec3 vWearNor;
  varying float vConduct;
  vec4 wearTri(vec3 p, vec3 n) {
    vec3 w = abs(n);
    w = w * w;
    w /= (w.x + w.y + w.z + 1e-5);
    return texture2D(uWearNoise, p.yz) * w.x + texture2D(uWearNoise, p.xz) * w.y + texture2D(uWearNoise, p.xy) * w.z;
  }
`;

// Runs after <color_fragment>: decides coverage and albedo of the skin
const WEAR_FRAGMENT_MAIN = /* glsl */`
  vec3 wn = normalize(vWearNor);
  float zf = vWearPos.z / uHalfL;
  float wNose = smoothstep(0.35, 0.8, wn.z + 0.3 * smoothstep(0.55, 0.95, zf));
  float wTail = smoothstep(0.35, 0.8, -wn.z + 0.3 * smoothstep(0.55, 0.95, -zf));
  float wLat = max(0.0, 1.0 - wNose - wTail);
  float loss = (uLoss.x * wNose + uLoss.y * wLat + uLoss.z * wTail) / max(1e-3, wNose + wLat + wTail);
  vec3 wp = vWearPos * uFreq;
  vec4 n1 = wearTri(wp + uSeed, wn);                 // big patches (hull-width blobs)
  vec4 n2 = wearTri(wp * 4.0 - uSeed * 1.3, wn);     // ragged edges, pitting
  vec4 n3 = wearTri(wp * 1.7 + uSeed * 0.7, wn);     // soot blotches
  // patch field, remapped so the stripped area tracks the section's loss;
  // the plating strips where the field falls under it
  float field = smoothstep(0.28, 0.72, n1.b * 0.6 + n1.r * 0.4 + (n2.g - 0.5) * 0.22);
  // Thickness lost is not area lost: even a section ablated to nothing
  // keeps islands of plating and paint
  float target = pow(loss, 1.3) * 0.86;
  float strip = smoothstep(field - 0.04, field + 0.02, target);
  float rim = smoothstep(field - 0.16, field - 0.03, target) * (1.0 - strip);
  float soot = uSoot * smoothstep(0.42, 0.7, n3.b * 0.8 + n2.r * 0.35);
  // ablated armour: heat-darkened, pitted steel; the patch edges carry
  // bronze-to-blue temper colours and soot
  vec3 bare = mix(vec3(0.05, 0.048, 0.046), vec3(0.15, 0.14, 0.13), smoothstep(0.4, 0.8, n2.b)) * (0.85 + 0.3 * n1.g);
  // burn blotches and bright gouged metal break up a fully stripped flank
  bare = mix(bare, vec3(0.022, 0.019, 0.017), smoothstep(0.55, 0.8, n3.b) * 0.75);
  float gouge = (1.0 - smoothstep(0.0, 0.025, abs(n2.a - 0.5))) * smoothstep(0.4, 0.6, n1.r);
  bare += vec3(0.16, 0.155, 0.15) * gouge;
  vec3 temper = mix(vec3(0.2, 0.11, 0.045), vec3(0.06, 0.07, 0.15), smoothstep(0.3, 0.7, n2.r));
  vec3 sootC = vec3(0.025, 0.022, 0.02);
  wearStrip = strip;
  float a = clamp(strip * 0.94 + (rim * 0.7 + soot * 0.78) * (1.0 - strip), 0.0, 0.96);
  // Heat soaks into metal from the casing out. The leading edge follows
  // broad variations in plate thickness. Distance imposes a hard limit
  // even on completely stripped plating and on the smallest hulls.
  float dz = abs(vWearPos.z - uReactorZ);
  if (dz < uReach) {
    float depth = length(wp.xy);
    float stock = vConduct * (1.0 - 0.46 * smoothstep(0.18, 0.35, depth));
    float thickness = (n1.r - 0.5) * 0.86 + (n3.b - 0.5) * 0.48 + (n2.g - 0.5) * 0.18;
    float front = clamp(0.94 + thickness * 0.74, 0.55, 1.0);
    float band = 1.0 - smoothstep(0.045, front, dz / max(0.0001, uReach));
    float hot = stock * max(0.0, 0.93 + thickness * 1.65 + strip * 0.08);
    float temp = clamp(uHeat * hot * band, 0.0, 1.0);
    // Tempered red steel, cherry, amber, then white at the hottest points.
    vec3 glow = vec3(1.05, 0.043, 0.009) * smoothstep(0.06, 0.52, temp);
    glow += vec3(2.15, 0.57, 0.043) * smoothstep(0.40, 0.84, temp);
    glow += vec3(3.30, 2.45, 0.90) * smoothstep(0.78, 1.0, temp);
    wearEmission = glow * (0.57 + 0.78 * n2.b);
    a = max(a, 0.79 * smoothstep(0.04, 0.44, temp));
  }
  if (a < 0.004) discard;
  vec3 skin = mix(sootC, temper, rim / max(1e-3, rim + soot));
  diffuseColor = vec4(mix(skin, bare, strip), a * diffuseColor.a);   // .a = material opacity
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
    this.uniforms = {
      uWearNoise: { value: null },     // shared noise, fetched on first build
      uLoss: { value: new THREE.Vector3() },
      uSoot: { value: 0 },
      uHeat: { value: 0 },
      uReactorZ: { value: ud.reactorPos?.z ?? -0.3 * this.L },
      uReach: { value: 0 },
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
   * @returns {boolean} whether the overlay is drawn this frame
   */
  update(armor, soot, heat, reach) {
    // Every uniform stays finite whatever the caller passes: GLSL ES leaves
    // NaN undefined, and a driver that propagates it would paint the skin
    // black or NaN (which bloom then smears across the frame)
    const u = this.uniforms;
    u.uLoss.value.set(lossOf(armor?.nose), lossOf(armor?.lateral), lossOf(armor?.tail));
    u.uSoot.value = unit(soot);
    u.uHeat.value = unit(heat);
    u.uReach.value = unit(reach) * this.L;
    const L = u.uLoss.value;
    const any = Math.max(L.x, L.y, L.z, u.uSoot.value, u.uHeat.value) > WEAR_EPS;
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
    if (Math.max(...loss, soot, unit(wear?.heat)) <= WEAR_EPS) return null;
    const geom = wearGeometry(parts, this.W);
    if (!geom) return null;
    geom.translate(-origin.x, -origin.y, -origin.z);
    const u = {};
    // own vectors, shared noise texture (a cloned Texture would re-upload)
    for (const [k, v] of Object.entries(this.uniforms)) u[k] = { value: v.value?.isVector3 ? v.value.clone() : v.value };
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

/** The shared-program wear material bound to `uniforms` (one per ship). */
export function createWearMaterial(uniforms) {
  if (!uniforms.uWearNoise.value) uniforms.uWearNoise.value = getNoiseTexture();
  const mat = new THREE.MeshStandardMaterial({
    color: 0xffffff, roughness: 0.9, metalness: 0.15, envMapIntensity: 0.6,
    emissive: 0x000000, transparent: true, depthWrite: false, depthFunc: THREE.LessEqualDepth
  });
  mat.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, uniforms);
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', `#include <common>\n${WEAR_VERTEX_PARS}`)
      .replace('#include <begin_vertex>', `#include <begin_vertex>
        vWearPos = position + uOrigin;
        vWearNor = normal;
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
        roughnessFactor = mix(0.95, 0.58, wearStrip);`)
      .replace('#include <metalnessmap_fragment>', `#include <metalnessmap_fragment>
        metalnessFactor = mix(0.12, 0.7, wearStrip);`)
      .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
        totalEmissiveRadiance += wearEmission;`);
  };
  mat.customProgramCacheKey = () => 'hull-wear-v3';
  return mat;
}

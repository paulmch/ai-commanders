import * as THREE from 'three';
import { getNoiseTexture } from './Textures.js';
import { HEAT_GLSL, shardTexture } from './DamageLook.js';
import { hash01 } from '../DamageTimeline.js';

/**
 * Wounds in the plating: one conformal decal mesh per ship, shaded as holes
 * you look INTO.
 *
 * Every decal vertex carries the wound's own frame, so the fragment shader
 * can follow the eye ray into the plate and find where it lands, in closed
 * form: a dent is a bowl through the armour layers, a breach is a shaft with
 * two torn inner sheets, walls with frames and decks, and a burning floor.
 * What the ray meets is lit by the sun shaft that falls through the opening,
 * by its own heat and by the fire inside. No geometry is needed for the hole.
 * The plate that was bent outward is real: a few triangles per breach, in
 * the same draw call.
 *
 * On the low tier the ray goes straight down (uParallax 0) and the inner
 * structure is left out: the same outline, ledges and colours, without the
 * depth cue.
 */

/** Wound kinds as the shader reads them (aCrater.w); petals add PETAL. */
export const WOUND = { dent: 0, breach: 1, scorch: 2, gouge: 3 };
const PETAL = 8;
/** Decal radius against the visible hole: room for scratches, soot and temper colours. */
const REACH = 1.4;

/** Orthonormal decal frame (T, B, N) of a surface normal, T turned by `angle`. */
export function decalFrame(normal, angle) {
  const nl = Math.hypot(normal.x, normal.y, normal.z) || 1;
  const N = [normal.x / nl, normal.y / nl, normal.z / nl];
  const flat = Math.abs(N[0]) < 0.85;
  const r = flat ? [1, 0, 0] : [0, 1, 0];
  let t = [r[1] * N[2] - r[2] * N[1], r[2] * N[0] - r[0] * N[2], r[0] * N[1] - r[1] * N[0]];
  const tl = Math.hypot(...t) || 1;
  t = t.map(x => x / tl);
  const b = [N[1] * t[2] - N[2] * t[1], N[2] * t[0] - N[0] * t[2], N[0] * t[1] - N[1] * t[0]];
  const c = Math.cos(angle), s = Math.sin(angle);
  return {
    T: [t[0] * c + b[0] * s, t[1] * c + b[1] * s, t[2] * c + b[2] * s],
    B: [-t[0] * s + b[0] * c, -t[1] * s + b[1] * c, -t[2] * s + b[2] * c],
    N
  };
}

/** The `angle` that points a decal's T along `dir` on the plate, or null for a square hit. */
export function alongAngle(normal, dir) {
  const { T, B } = decalFrame(normal, 0);
  const x = T[0] * dir[0] + T[1] * dir[1] + T[2] * dir[2];
  const y = B[0] * dir[0] + B[1] * dir[1] + B[2] * dir[2];
  return Math.hypot(x, y) > 0.08 ? Math.atan2(y, x) : null;
}

/**
 * Shape of a mark's wound on a hull `W` wide.
 * @param {number} cosI  cosine of the incidence on the drawn plate (1 = square)
 * @returns {{kind, radius, hole, stretch}} radius of the decal in kit units,
 *   hole as a fraction of it, stretch along the direction of travel
 */
export function woundLook(m, cosI, W) {
  const size = 0.7 + 0.9 * m.severity;
  if (m.kind === 'scorch') return { kind: WOUND.scorch, radius: W * 0.24 * size, hole: 0, stretch: 1 };
  const graze = m.strike === 'graze' || (m.kind === 'slug' && !m.penetrated && cosI < 0.42);
  if (graze) return { kind: WOUND.gouge, radius: W * 0.2 * size, hole: 0.085, stretch: 5.2 };
  const base = m.kind === 'torpedo' ? 0.15 : m.kind === 'cookoff' ? 0.19 : 0.095;
  // An oblique round cuts an oval. A heavy penetrator less so than a slug.
  const stretch = Math.min(m.kind === 'slug' ? 2.1 : 1.45, 1 / Math.max(0.3, cosI));
  return {
    kind: m.penetrated ? WOUND.breach : WOUND.dent,
    radius: W * base * size * REACH * Math.sqrt(stretch),
    hole: (m.penetrated ? 0.27 : 0.23) * (0.9 + 0.2 * hash01(m.seed, 71)) / Math.sqrt(stretch),
    stretch
  };
}

/** Topmost surface point (null where the decal has no plating) under decal coordinate (x, y) in -1..1. */
function surfaceUnder(decal, x, y, out) {
  const { pos, uv, drop } = decal;
  const u = x * 0.5 + 0.5, v = y * 0.5 + 0.5;
  let top = Infinity;
  for (let i = 0; i + 5 < uv.length; i += 6) {
    const ax = uv[i], ay = uv[i + 1], bx = uv[i + 2] - ax, by = uv[i + 3] - ay, cx = uv[i + 4] - ax, cy = uv[i + 5] - ay;
    const d = bx * cy - cx * by;
    if (Math.abs(d) < 1e-12) continue;
    const px = u - ax, py = v - ay;
    const s = (px * cy - cx * py) / d, t = (bx * py - px * by) / d;
    if (s < -1e-4 || t < -1e-4 || s + t > 1.0001) continue;
    const j = i / 2, h = drop[j] + (drop[j + 1] - drop[j]) * s + (drop[j + 2] - drop[j]) * t;
    if (h >= top) continue;
    top = h;
    const p = j * 3;
    for (let k = 0; k < 3; k++) out[k] = pos[p + k] + (pos[p + 3 + k] - pos[p + k]) * s + (pos[p + 6 + k] - pos[p + k]) * t;
  }
  return top < Infinity ? out : null;
}

/**
 * Plate bent outward round a breach: tapered, twice-folded strips rooted on
 * the drawn plating at the rim (none where the rim hangs over an edge).
 * Three triangles each. Returns {pos, uv (along, across), nor}.
 */
export function tornPetals(decal, frame, look, seed, count) {
  const pos = [], uv = [], nor = [];
  const { T, B, N } = frame, R = look.radius, H = look.hole;
  const root = [0, 0, 0];
  const at = (o, r, z, side, w, c, s) => [0, 1, 2].map(k =>
    o[k] + (T[k] * c + B[k] * s) * r * R + (B[k] * c - T[k] * s) * side * w * R + N[k] * z * R);
  const tri = (a, b, c, ua, ub, uc) => {
    const e = [0, 1, 2].map(k => b[k] - a[k]), f = [0, 1, 2].map(k => c[k] - a[k]);
    let n = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]];
    const l = Math.hypot(...n);
    if (l < 1e-14) return;
    n = n.map(x => x / l);
    for (const [p, q] of [[a, ua], [b, ub], [c, uc]]) { pos.push(...p); uv.push(...q); nor.push(...n); }
  };
  for (let i = 0; i < count; i++) {
    const r = (k) => hash01(seed, 7100 + i, k);
    if (r(0) < 0.16) continue;                       // a few were blown clean off
    const a = (i + 0.75 * (r(1) - 0.5)) / count * Math.PI * 2;
    const c = Math.cos(a), s = Math.sin(a);
    const rim = H * (0.9 + 0.16 * r(2));
    if (!surfaceUnder(decal, c * rim * look.stretch, s * rim, root)) continue;
    // `at` steps along the true in-plane direction of the stretched rim
    const w = H * Math.PI / count * (0.75 + 0.5 * r(3));
    const lift = H * (0.3 + 0.55 * r(4)), lean = H * (0.12 + 0.3 * r(5)), curl = r(6);
    const A = at(root, -0.01, -0.012, -1, w, c, s), Bp = at(root, -0.01, -0.012, 1, w, c, s);
    const C = at(root, lean * 0.45, lift * 0.62, -1, w * 0.68, c, s), D = at(root, lean * 0.45, lift * 0.62, 1, w * 0.62, c, s);
    const E = at(root, lean * (0.8 + 0.9 * curl), lift * (1.1 - 0.25 * curl), (r(7) - 0.5) * 1.4, w, c, s);
    tri(A, Bp, D, [0, -1], [0, 1], [0.6, 1]);
    tri(A, D, C, [0, -1], [0.6, 1], [0.6, -1]);
    tri(C, D, E, [0.6, -1], [0.6, 1], [1, 0]);
  }
  return { pos, uv, nor };
}

// A torn fitting: a short flare, nothing behind it to take again
const NO_BURN = [0.3, 1.5, 0];

/** One wound's vertices in the layout of WOUND_ATTRIBUTES. `burn`: DamageTimeline.burnFeed. */
export function woundVertices(decal, frame, look, { t, sev, seed, burn = NO_BURN }, petals = null) {
  const n = decal.pos.length / 3, m = petals ? petals.pos.length / 3 : 0;
  const pos = new Float32Array((n + m) * 3), uv = new Float32Array((n + m) * 2);
  const info = new Float32Array((n + m) * 4), tan = new Float32Array((n + m) * 4), nor = new Float32Array((n + m) * 4);
  const drop = new Float32Array(n + m);   // (petals: 0)
  const feed = new Float32Array((n + m) * 3);
  drop.set(decal.drop);
  pos.set(decal.pos); uv.set(decal.uv);
  if (m) { pos.set(petals.pos, n * 3); uv.set(petals.uv, n * 2); }
  for (let i = 0; i < n + m; i++) {
    const petal = i >= n, o = i * 4;
    info[o] = t; info[o + 1] = sev; info[o + 2] = seed; info[o + 3] = look.kind + (petal ? PETAL : 0);
    tan[o + 3] = look.hole;
    nor[o + 3] = look.stretch;
    feed.set(burn, i * 3);
    for (let k = 0; k < 3; k++) {
      tan[o + k] = frame.T[k];
      nor[o + k] = petal ? petals.nor[(i - n) * 3 + k] : frame.N[k];
    }
  }
  return { pos, uv, drop, aCrater: info, aTan: tan, aNor: nor, aBurn: feed };
}

/** Buffer attributes of a wound mesh: name in the slot, attribute name, item size. */
export const WOUND_ATTRIBUTES = [['pos', 'position', 3], ['uv', 'uv', 2], ['drop', 'aDrop', 1], ['aCrater', 'aCrater', 4], ['aTan', 'aTan', 4], ['aNor', 'aNor', 4], ['aBurn', 'aBurn', 3]];

export function woundGeometry(capacity) {
  const g = new THREE.BufferGeometry();
  for (const [, name, size] of WOUND_ATTRIBUTES) g.setAttribute(name, new THREE.BufferAttribute(new Float32Array(capacity * size), size));
  g.setDrawRange(0, 0);
  return g;
}

/** Pack wounds (null entries skipped) into `g`, growing it when needed. Returns the vertex count. */
export function packWounds(g, wounds) {
  let total = 0;
  for (const s of wounds) if (s) total += s.pos.length / 3;
  let cap = g.attributes.position.count;
  if (total > cap) {
    while (cap < total) cap *= 2;
    // three keeps one GPU buffer per attribute object: release the small ones
    g.dispose();
    for (const [, name, size] of WOUND_ATTRIBUTES) g.setAttribute(name, new THREE.BufferAttribute(new Float32Array(cap * size), size));
  }
  let v = 0;
  for (const s of wounds) {
    if (!s) continue;
    for (const [key, name, size] of WOUND_ATTRIBUTES) g.attributes[name].array.set(s[key], v * size);
    v += s.pos.length / 3;
  }
  for (const [, name] of WOUND_ATTRIBUTES) g.attributes[name].needsUpdate = true;
  g.setDrawRange(0, total);
  return total;
}

// ---------------------------------------------------------------------------
// Material
// ---------------------------------------------------------------------------
const VERTEX = /* glsl */`
  attribute vec4 aCrater;   // t0, severity, seed, kind (+8: a petal)
  attribute vec4 aTan;      // decal T (travel direction), hole radius / decal radius
  attribute vec4 aNor;      // decal N, or the petal's own normal; stretch along T
  attribute float aDrop;    // depth below the struck plate, in decal radii
  attribute vec3 aBurn;     // fire: level at the start, e-folding (s), level in a failing ship
  uniform float uNow;
  uniform float uFail;
  uniform vec3 uSun;
  varying vec2 vUv;
  varying vec4 vInfo;
  varying vec3 vShape;      // hole, stretch, age
  varying vec3 vEye;        // toward the camera and the sun, in the wound's frame
  varying vec3 vSun;
  varying float vDrop;
  varying float vFlick;     // firelight. Hashed here: per pixel, the rounding of
                            // an interpolated seed would flip the hash at random
  varying vec2 vBurn;       // fire inside now, light from below in a failing ship
  #include <common>
  #include <logdepthbuf_pars_vertex>
  ${HEAT_GLSL}
  void main() {
    vUv = uv;
    vDrop = aDrop;
    vFlick = dmgFlicker(uNow, aCrater.z);
    vInfo = aCrater;
    vShape = vec3(aTan.w, aNor.w, uNow - aCrater.x);
    // DamageTimeline.breachBurn, brighter: down here it is seen from close by
    float again = uFail * uFail * aBurn.z;
    vBurn = vec2(clamp(max(1.8 * aBurn.x * exp(-max(vShape.z, 0.0) / max(aBurn.y, 0.05)), 1.1 * again), 0.0, 1.0), again);
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    // (v * M is the transpose: view space back into the hull's own axes)
    mat3 toView = mat3(modelViewMatrix);
    vec3 eye = -mv.xyz * toView;
    vec3 sun = (mat3(viewMatrix) * uSun) * toView;
    vec3 b = cross(aNor.xyz, aTan.xyz);
    vEye = vec3(dot(eye, aTan.xyz), dot(eye, b), dot(eye, aNor.xyz));
    vSun = vec3(dot(sun, aTan.xyz), dot(sun, b), dot(sun, aNor.xyz));
    gl_Position = projectionMatrix * mv;
    if (vShape.z < 0.0) gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
    #include <logdepthbuf_vertex>
  }`;

const FRAGMENT = /* glsl */`
  uniform sampler2D uNoise;
  uniform sampler2D uShard;
  uniform float uNow;
  uniform float uParallax;
  uniform float uLayers;
  uniform vec3 uSunColor;
  uniform vec3 uAmbient;
  varying vec2 vUv;
  varying vec4 vInfo;
  varying vec3 vShape;
  varying vec3 vEye;
  varying vec3 vSun;
  varying float vDrop;
  varying float vFlick;
  varying vec2 vBurn;
  #include <common>
  #include <logdepthbuf_pars_fragment>
  ${HEAT_GLSL}

  // The cool sky light that fills the hulls' shadow side (Environment
  // ENV_FILL), caught by torn metal: a cold wound keeps its outline.
  vec3 coolLight(vec3 n, vec3 eye, vec3 sun) {
    float graze = 1.0 - clamp(dot(n, eye), 0.0, 1.0);
    return vec3(0.30, 0.42, 0.66) * (0.30 + 1.5 * graze * graze) * (0.65 - 0.35 * dot(n, sun));
  }

  // Lookups below sit in branches, where implicit derivatives are undefined
  // (some GPUs then pick a random mip per pixel: a dot pattern). The level is
  // taken from the footprint of one pixel on the decal instead.
  float gPix;
  vec4 shardAt(vec2 at, float scale) { return texture2DLodEXT(uShard, at, clamp(log2(max(gPix * scale, 1e-6)), 0.0, 8.0)); }
  vec4 noiseAt(vec2 at, float scale) { return texture2DLodEXT(uNoise, at, clamp(log2(max(gPix * scale * 0.5, 1e-6)), 0.0, 7.0)); }

  // Ragged radius of one torn layer toward direction d
  float tornRim(vec2 d, float layer, float seed) {
    vec4 cell = shardAt(d * 0.17 + vec2(seed * 0.071 + layer * 0.37, seed * 0.113 - layer * 0.21), 0.6);
    return 0.70 + 0.44 * cell.g + 0.16 * (cell.a - 0.3);
  }

  void main() {
    #include <logdepthbuf_fragment>
    float seed = vInfo.z, sev = vInfo.y, kind = vInfo.w, age = vShape.z;
    float heat = craterHeatF(age, sev);
    vec3 eye = dmgDir(vEye), sun = dmgDir(vSun);
    gPix = max(length(dFdx(vUv)), length(dFdy(vUv))) * 1024.0;   // texels of a 512 map per pixel, at two decal units

    if (kind > 7.5) {
      // Bent-out plate: scorched steel, bright where it tore, lit from
      // below by whatever burns in the hole
      vec4 grit = shardAt(vUv * vec2(0.09, 0.07) + seed * 0.13, 0.05);
      float edge = max(abs(vUv.y), vUv.x);
      if (edge > 0.93 + 0.4 * (grit.g - 0.5)) discard;
      float side = eye.z >= 0.0 ? 1.0 : -1.0;
      float lit = max(0.0, sun.z * side);
      vec3 steel = mix(vec3(0.040, 0.041, 0.047), vec3(0.20, 0.19, 0.185), grit.b * grit.b);
      steel = mix(steel, vec3(0.045, 0.062, 0.12), 0.45 * vUv.x);          // tempered blue at the tip
      steel += vec3(0.26, 0.25, 0.24) * smoothstep(0.70, 0.92, edge) * grit.b;
      vec3 col = steel * (uSunColor * lit + uAmbient * (0.9 + 0.5 * side * eye.z));
      col += (0.05 + 0.22 * smoothstep(0.55, 0.95, edge)) * coolLight(vec3(0.0, 0.0, side), eye, sun);
      float root = 1.0 - vUv.x;
      float h = heat * (0.55 + 0.35 * root + 0.35 * smoothstep(0.5, 1.0, edge)) * (0.7 + 0.6 * grit.b);
      float below = vBurn.y * vFlick * root * root;
      col += heatRamp(h) * smoothstep(0.03, 0.15, h) + steel * vec3(9.0, 2.6, 0.5) * below;
      gl_FragColor = vec4(col, 1.0);
      return;
    }

    // Over an edge of the plate the mark runs on down the next face: the way
    // down counts as distance from the wound
    vec2 p = vUv * 2.0 - 1.0;
    float drop = abs(vDrop);
    p *= 1.0 + 0.9 * drop / max(length(p), 0.08);
    float reach = length(p);
    if (reach > 1.0) discard;
    float stretch = max(vShape.y, 1.0);
    float breach = step(0.5, kind) * step(kind, 1.5);
    float scorch = step(1.5, kind) * step(kind, 2.5);
    float gouge = step(2.5, kind);
    float H = max(vShape.x, 0.0005);
    vec2 squash = vec2(1.0 / stretch, 1.0);
    vec2 q = p * squash;
    float r0 = length(q);
    vec2 d0 = r0 > 1e-4 ? q / r0 : vec2(1.0, 0.0);
    vec4 n = noiseAt(vUv * 0.9 + vec2(seed * 0.137, seed * 0.291), 0.45);
    vec4 grit = shardAt(vUv * 0.62 + vec2(seed * 0.071, -seed * 0.113), 0.31);
    float R0 = H * tornRim(d0, 0.0, seed) * (1.0 - scorch);
    float aa = clamp(fwidth(r0), 0.0012, 0.06);
    float inside = 1.0 - smoothstep(R0 - aa, R0 + aa, r0);

    // Fire inside: a breach burns while its compartment has air. Embers
    // light the bottom a little longer, then the hole is dark.
    float ember = breach * exp(-age / (5.0 + 5.0 * sev));
    float burn = max(breach * vBurn.x * vFlick, 0.06 * ember);

    vec3 sunLight = uSunColor * smoothstep(0.02, 0.12, sun.z);
    vec3 outCol = vec3(0.0);
    float outA = 0.0;

    // ---- the plate round the hole -----------------------------------------
    if (inside < 0.999) {
      float k = r0 / max(R0, H * 0.7);                       // 1 at the rim
      float flatLit = max(sun.z, 0.0);
      // Soot, thrown out in streaks and further downstream of the round
      vec4 ray = shardAt(d0 * 0.53 + vec2(seed * 0.17, r0 * 0.05), 0.53 / max(r0, 0.05));
      vec4 fan = noiseAt(d0 * 0.21 + seed * 0.19, 0.21 / max(r0, 0.05));
      vec2 drift = p - vec2(0.16 * min(stretch - 0.6, 1.0), 0.0);
      float far = length(drift) + (0.5 - fan.g) * 0.85 + (0.42 - ray.a) * 0.38;
      float soot = (1.0 - smoothstep(0.10, 0.80, far)) * (1.0 - smoothstep(0.8, 1.0, reach));
      soot *= 0.50 + 0.55 * smoothstep(0.30, 0.62, ray.a) + 0.2 * (n.b - 0.5);
      // Blast wash leaves blistered paint, no hole: flakes, not a disc
      float flake = smoothstep(0.35, 0.65, grit.g * 0.6 + n.r * 0.6);
      soot = mix(soot, soot * (0.35 + 0.75 * flake), scorch);
      outA = clamp(soot * 0.74, 0.0, 0.8);
      outCol = vec3(0.0140, 0.0150, 0.0180) * (flatLit * uSunColor + uAmbient) * outA;

      // Paint blown off round the hole: bare plate with a chipped border
      float bareR = 1.32 + 0.55 * ray.g + 0.35 * (grit.g - 0.5);
      float bare = smoothstep(bareR + 0.04, bareR - 0.04, k) * (1.0 - scorch);
      float chipped = bare * smoothstep(bareR - 0.16, bareR - 0.04, k);
      vec3 plate = mix(vec3(0.050, 0.049, 0.050), vec3(0.17, 0.165, 0.16), grit.b * grit.b) + 0.16 * chipped;
      outCol = mix(outCol, plate * (sunLight * flatLit + uAmbient * 1.5), bare * 0.9);
      outA = mix(outA, 1.0, bare * 0.9);

      // Temper colours where the steel was hot: straw, purple, then blue
      float hue = k + (n.g - 0.5) * 0.9 + (grit.g - 0.5) * 0.25;
      vec3 temper = mix(vec3(0.055, 0.085, 0.19), vec3(0.15, 0.055, 0.13), smoothstep(1.35, 1.85, hue));
      temper = mix(temper, vec3(0.21, 0.150, 0.088), smoothstep(1.8, 2.3, hue));
      float tempered = smoothstep(1.12, 1.4, k) * (1.0 - smoothstep(2.1, 3.0, hue)) * (1.0 - scorch)
                     * (1.0 - 0.75 * soot) * clamp(1.0 - heat, 0.0, 1.0);
      float ta = 0.4 * tempered;
      outCol = mix(outCol, temper * (sunLight * flatLit + uAmbient * 1.2), ta);
      outA = mix(outA, 1.0, ta);

      // Spall scratches: bright metal cut radially by what flew out
      vec2 cut = mix(d0 * 1.55, vec2(p.y * 5.0, p.x * 0.16), gouge);
      vec4 sc = shardAt(cut + vec2(seed * 0.29, seed * 0.43), mix(1.55 / max(r0, 0.05), 5.0, gouge));
      float reachS = 1.35 + 2.6 * ray.g * ray.g;
      float scratch = smoothstep(0.60, 0.72, sc.a) * smoothstep(1.0, 1.15, k) * (1.0 - smoothstep(reachS * 0.55, reachS, k)) * (1.0 - scorch);
      scratch *= 0.35 + 0.75 * grit.b;
      vec3 bright = vec3(0.40, 0.385, 0.37) * (sunLight * flatLit + uAmbient * 1.4);
      outCol = mix(outCol, bright, scratch * 0.85);
      outA = mix(outA, 1.0, scratch * 0.85);

      // Slag lip: melted plate pushed up round the rim, facets catch the sun
      float width = 0.20 + 0.32 * ray.g;
      float lip = smoothstep(0.96, 1.0, k) * (1.0 - smoothstep(1.0 + width * 0.6, 1.0 + width, k + 0.25 * (grit.a - 0.4))) * (1.0 - scorch);
      float ridge = 1.0 - abs(k - 1.0 - width * 0.42) / max(width, 0.05);
      vec3 ln = vec3(d0 * clamp((k - 1.0 - width * 0.42) * 5.0, -0.85, 0.85) + (grit.ga - 0.5) * 0.7, 0.62);
      ln *= inversesqrt(max(dot(ln, ln), 1e-6));
      vec3 lipCol = mix(vec3(0.05, 0.053, 0.066), vec3(0.20, 0.19, 0.185), grit.b * grit.b);
      lipCol = lipCol * (uSunColor * max(dot(ln, sun), 0.0) + uAmbient * 1.3)
             + (0.04 + 0.20 * grit.b * max(ridge, 0.0)) * coolLight(ln, eye, sun);
      float la = clamp(lip * 1.4, 0.0, 1.0);
      outCol = mix(outCol, lipCol, la);
      outA = mix(outA, 1.0, la);

      // Heat: white at the torn edge, breaking up into melt runs and drops
      float run = smoothstep(0.42, 0.78, sc.a * 0.7 + n.r * 0.55);
      float near = exp(-max(k - 1.0, 0.0) * (1.9 - 0.5 * min(heat, 1.0)));
      float hot = heat * mix(near * (0.48 + 0.42 * run + 0.42 * max(ridge, 0.0) * la), (1.0 - smoothstep(0.05, 0.75, reach)) * (0.30 + 0.8 * flake), scorch);
      hot += 0.55 * heat * scratch * near;
      hot = max(hot, la * smoothstep(1.16, 1.0, k) * (0.25 + 0.5 * grit.b) * 0.62 * burn);   // fire licks the rim
      vec3 glow = heatRamp(hot) * smoothstep(0.03, 0.16, hot);
      outCol += glow * (1.0 - smoothstep(0.86, 1.0, reach));
    }

    // ---- down the hole ----------------------------------------------------
    if (inside > 0.001) {
      vec2 slope = -eye.xy * squash / max(eye.z, 0.22) * uParallax;   // sideways per unit of depth
      vec2 shaft = sun.xy * squash / max(sun.z, 0.18) * uParallax;    // and back up to the sun
      float g = 0.45 + 1.1 * grit.b * grit.b;
      float a2 = dot(slope, slope), ab = dot(q, slope), rr = r0 * r0;
      vec3 col;
      if (breach < 0.5) {
        // Bowl through the armour: z = D (1 - r^2 / R^2) met by the eye ray
        float D = H * mix(0.72, 0.5, gouge);
        float w = D / max(R0 * R0, 1e-7);
        float A = w * a2, B = 2.0 * w * ab + 1.0, C = w * rr - D;
        float z = clamp(-2.0 * C / max(B + sqrt(max(B * B - 4.0 * A * C, 0.0)), 0.05), 0.0, D);
        vec2 qi = q + slope * z;
        float f = z / D;                                        // 0 rim .. 1 floor
        vec4 slag = shardAt(qi * (0.13 / H) + seed * 0.21, 0.13 / H);
        // The cut runs through layer after layer: a dark joint between them
        float ply = fract(f * 3.6 + 0.35 * (slag.g - 0.5));
        float joint = smoothstep(0.0, 0.10, ply) * (1.0 - smoothstep(0.86, 1.0, ply));
        float wallF = 1.0 - smoothstep(0.72, 0.92, f);
        joint = mix(1.0, joint, wallF);
        vec3 bn = vec3(-2.0 * w * qi + (slag.ga - 0.5) * 0.8, 1.0);
        bn *= inversesqrt(max(dot(bn, bn), 1e-6));
        float lit = max(dot(bn, sun), 0.0) * (1.0 - smoothstep(R0 * 0.88, R0 * 1.04, length(qi + shaft * z)));
        vec3 metal = mix(vec3(0.085, 0.082, 0.082), vec3(0.25, 0.24, 0.23), wallF * ply) * g * mix(0.25, 1.0, joint);
        col = metal * (sunLight * lit + uAmbient * (1.25 - 0.7 * f) + coolLight(bn, eye, sun) * (0.9 - 0.5 * f));
        // Cooling crust: plates go dark first, the cracks between them last
        float crack = 1.0 - smoothstep(0.02, 0.20, slag.r);
        float h = heat * (0.52 + 0.50 * f + 0.42 * crack * f + 0.30 * (slag.b - 0.5) - 0.22 * (1.0 - joint));
        col += heatRamp(h) * smoothstep(0.03, 0.16, h);
      } else {
        // Shaft: the outer plate's cut edge, two torn sheets, then the walls
        float zEdge = 0.16 * H, z1 = 0.50 * H, z2 = 1.05 * H;
        vec2 q0 = q + slope * zEdge, q1 = q + slope * z1, q2 = q + slope * z2;
        float r1 = length(q1), r2 = length(q2);
        float R1 = H * 0.90 * tornRim(r1 > 1e-4 ? q1 / r1 : d0, 3.0, seed);
        float R2 = H * 0.80 * tornRim(r2 > 1e-4 ? q2 / r2 : d0, 7.0, seed);
        float past0 = smoothstep(R0 - aa, R0 + aa, length(q0));
        float on1 = smoothstep(R1 - aa, R1 + aa, r1) * (1.0 - past0);
        float cut1 = smoothstep(R1 - aa, R1 + aa, length(q1 + slope * zEdge * (0.22 + 0.5 * grit.b))) * (1.0 - past0) * (1.0 - on1);
        float left = (1.0 - past0) * (1.0 - on1) * (1.0 - cut1) * step(1.5, uLayers);
        float on2 = smoothstep(R2 - aa, R2 + aa, r2) * left;
        float cut2 = smoothstep(R2 - aa, R2 + aa, length(q2 + slope * zEdge * (0.22 + 0.5 * grit.b))) * left * (1.0 - on2 / max(left, 1e-4));
        // Shaft wall: radius W0 met at depth zw, or the floor at zb
        float W0 = 1.22 * H, zb = 3.1 * H;
        float disc = max(ab * ab - a2 * (rr - W0 * W0), 0.0);
        float zw = a2 > 1e-5 ? (sqrt(disc) - ab) / max(a2, 1e-5) : 1e3;
        float z = min(zw, zb);
        vec2 qw = q + slope * z;
        float onWall = step(zw, zb);
        float ang = atan(qw.y, qw.x + 1e-5);
        float deepF = clamp(z / zb, 0.0, 1.0);
        // Frames run down the wall, decks run round it; pipes on the floor
        float ribs = smoothstep(0.30, 0.38, abs(fract(ang * 1.4324 + seed) - 0.5));
        float deck = smoothstep(0.33, 0.40, abs(fract(z / H * 1.15 + 0.2) - 0.5));
        vec2 fl = abs(fract(qw * (0.95 / H) + seed) - 0.5);
        float pipes = max(smoothstep(0.30, 0.36, fl.x), smoothstep(0.38, 0.43, fl.y));
        float strut = mix(pipes, max(ribs, deck), onWall);
        // Firelight comes from the bottom of the shaft and falls off upward
        vec3 fire = vec3(3.6, 1.05, 0.17) * burn;
        float sunIn = 1.0 - smoothstep(R0 * 0.80, R0 * 1.02, length(qw + shaft * z));
        vec3 inner = mix(vec3(0.030, 0.029, 0.030), vec3(0.19, 0.185, 0.18), strut) * g;
        col = inner * (sunLight * sunIn * (0.35 + 0.65 * max(sun.z, 0.0)) + uAmbient * 0.6 * (1.0 - deepF)
                       + fire * (0.18 + 2.2 * deepF * deepF));
        // Flames between the frames, embers in what is left of the floor
        vec4 lick = shardAt(mix(qw * (0.17 / H) + vec2(seed, uNow * 0.09), vec2(ang * 0.26 + seed, z / H * 0.13 + uNow * 0.17), onWall), 0.3 / H);
        vec4 roll = noiseAt(qw * (0.42 / H) + vec2(seed * 0.3 - uNow * 0.05, -uNow * 0.13), 0.42 / H);
        float flame = smoothstep(0.52, 0.80, lick.a * 0.55 + roll.r * 0.75 - 0.24 * (1.0 - deepF)) * (1.0 - 0.8 * strut) * deepF;
        col += heatRamp(0.95 * flame) * burn * smoothstep(0.0, 0.3, flame) * 1.2;
        float hi = heat * (0.42 + 0.5 * deepF) * (0.55 + 0.9 * roll.g) + 0.36 * ember * smoothstep(0.50, 0.72, roll.r) * deepF;
        col += heatRamp(hi) * smoothstep(0.04, 0.16, hi) * (1.0 - 0.45 * strut);
        // Sheets: dark plate with a sunlit, still hot cut edge
        vec3 ls1 = sunLight * max(sun.z, 0.0) * (1.0 - smoothstep(R0 * 0.88, R0 * 1.02, length(q1 + shaft * z1)));
        vec3 ls2 = sunLight * max(sun.z, 0.0) * (1.0 - smoothstep(R1 * 0.88, R1 * 1.02, length(q2 + shaft * z2)));
        float hs = heat * (0.34 + 0.55 * n.g + 0.40 * (grit.b - 0.3)), he = heat * 1.12;
        vec3 sheetC = vec3(0.12, 0.117, 0.117) * g;
        vec3 edgeC = vec3(0.34, 0.32, 0.30) * g * (0.4 + 0.9 * n.r) * (sunLight * 0.55 * max(dot(vec3(-d0 * 0.95, 0.3), sun), 0.0) + uAmbient * 1.5 + coolLight(vec3(-d0 * 0.95, 0.3), eye, sun))
                   + heatRamp(he) * smoothstep(0.03, 0.15, he);
        col = mix(col, sheetC * (ls2 + uAmbient * 0.7 + fire * 0.10) + heatRamp(hs) * smoothstep(0.03, 0.15, hs), on2);
        col = mix(col, edgeC + fire * 0.16 * (0.3 + n.g), cut2);
        col = mix(col, sheetC * (ls1 + uAmbient) + heatRamp(hs * 0.92) * smoothstep(0.03, 0.15, hs), on1);
        col = mix(col, edgeC + fire * 0.10 * (0.3 + n.g), cut1);
        col = mix(col, edgeC + fire * 0.05, past0);
      }
      outCol = mix(outCol, col, inside);
      outA = mix(outA, 1.0, inside);
    }
    if (outA + outCol.r < 0.004) discard;
    gl_FragColor = vec4(outCol, outA) * (1.0 - smoothstep(0.35, 0.68, drop));
  }`;

/**
 * @param {Object} o  {now: shared battle-time uniform, sun: {dir, color} | undefined}
 */
export function craterMaterial({ now, sun } = {}) {
  // Radiance of a white plate square to the sun is intensity / pi (Environment.SUN_INTENSITY)
  const c = sun?.color || new THREE.Color(1, 0.93, 0.82);
  return new THREE.ShaderMaterial({
    extensions: { derivatives: true, shaderTextureLOD: true },
    uniforms: {
      uNow: now, uNoise: { value: getNoiseTexture() }, uShard: { value: shardTexture() },
      uParallax: { value: 1 }, uLayers: { value: 2 }, uFail: { value: 0 },
      uSun: { value: sun?.dir || new THREE.Vector3(0.62, 0.42, 0.28).normalize() },
      uSunColor: { value: new THREE.Vector3(c.r, c.g, c.b).multiplyScalar(1.4) },
      uAmbient: { value: new THREE.Vector3(0.125, 0.142, 0.18) }
    },
    vertexShader: VERTEX,
    fragmentShader: FRAGMENT,
    side: THREE.DoubleSide,
    transparent: true, depthWrite: false, blending: THREE.CustomBlending,
    blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendEquation: THREE.AddEquation
  });
}

/** Inner sheets and parallax of a quality tier (render/Quality.js `hullDetail`). */
export function craterTier(uniforms, preset) {
  const d = preset?.hullDetail ?? 2;
  uniforms.uParallax.value = d > 0 ? 1 : 0;
  uniforms.uLayers.value = d > 0 ? 2 : 1;
}

/** Bent-out plates per breach on a tier. */
export const petalCount = (preset) => [4, 8, 11][preset?.hullDetail ?? 2];

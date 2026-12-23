import * as THREE from 'three';
import { mulberry32 } from './Textures.js';
import { isMobileDevice } from './Quality.js';

/**
 * Shared look of everything that is hot, torn or burnt (craters, hull wear,
 * reactor casing, plume wash, radiators, fire):
 *
 *  - HEAT_GLSL       one black-body ramp, so every glowing piece of metal in
 *                    the viewer cools through the same colours
 *  - shardTexture()  crisp cellular detail. The fbm noise of Textures.js has
 *                    no edges in it, which is why damage drawn from it alone
 *                    reads as a smudge; torn plate needs corners
 *  - plateField()    where the drawn hull's own plates and joints are, read
 *                    back from its normal maps, so soot, stripped armour and
 *                    heat follow the plating instead of floating over it
 *  - damageClock     battle time as one shared uniform
 */

/** Battle time for damage shaders (DamageFX.update): scrubbing moves it, nothing else does. */
export const damageClock = { value: 0 };

/**
 * heatRamp: 0 cold, 0.15 the first dull red, 0.35 cherry, 0.6 orange,
 * 0.9 yellow, 1.4 white. HDR: bloom picks it up from about 0.6 on.
 * craterHeatF mirrors DamageTimeline.craterHeat.
 */
export const HEAT_GLSL = /* glsl */`
  vec3 heatRamp(float h) {
    vec3 c = vec3(0.16, 0.006, 0.0012) * clamp(h * 6.667, 0.0, 1.0);
    c = mix(c, vec3(0.86, 0.066, 0.008), clamp((h - 0.15) * 5.0, 0.0, 1.0));
    c = mix(c, vec3(1.95, 0.47, 0.045), clamp((h - 0.35) * 4.0, 0.0, 1.0));
    c = mix(c, vec3(2.85, 1.48, 0.34), clamp((h - 0.6) * 3.333, 0.0, 1.0));
    return mix(c, vec3(3.7, 3.2, 2.45), clamp((h - 0.9) * 2.0, 0.0, 1.0));
  }
  float craterHeatF(float age, float sev) {
    float k = 0.75 + 0.35 * min(sev, 1.6);
    float peak = 0.55 + 0.45 * min(sev, 1.35);
    float h = 1.15 * exp(-age / (1.4 * k)) + 0.45 * exp(-age / (8.0 * k));
    h *= peak * min(1.0, age / 0.05 + 0.2);
    return (age < 0.0 || age > 24.0 * k) ? 0.0 : h;
  }
  float dmgHash(float n) { return fract(sin(n * 12.9898 + 4.1414) * 43758.5453); }
  // x * x: never pow(x, 2.0) on a base that can go negative - GLSL leaves
  // pow(x < 0, y) undefined: NaN on desktop GPUs (|x|^y on SwiftShader), and
  // one NaN pixel in the HDR target is smeared into black squares by bloom
  float dmgSq(float x) { return x * x; }
  // unit vector, or the fallback axis where the input has no length
  vec3 dmgDir(vec3 v) {
    float l = dot(v, v);
    return l > 1e-20 ? v * inversesqrt(max(l, 1e-20)) : vec3(0.0, 0.0, 1.0);
  }
  // Firelight: two incommensurate beats and a hard drop now and then
  float dmgFlicker(float t, float seed) {
    float a = sin(t * 11.3 + seed * 5.1) * sin(t * 7.1 + seed * 2.3);
    float b = dmgHash(floor(t * 9.0) + seed * 17.0);
    return 0.72 + 0.28 * a - 0.34 * step(0.86, b);
  }
`;

/** Heat ramp value of metal at a known temperature: nothing below 800 K, dull red at 900, white at 2000. */
const KELVIN_STOPS = [[800, 0], [900, 0.15], [1100, 0.35], [1400, 0.6], [1700, 0.9], [2000, 1.4]];
export function kelvinHeat(k) {
  for (let i = KELVIN_STOPS.length - 1; i > 0; i--) {
    const [k0, h0] = KELVIN_STOPS[i - 1], [k1, h1] = KELVIN_STOPS[i];
    if (k >= k0) return h0 + (h1 - h0) * Math.min(1, (k - k0) / (k1 - k0));
  }
  return 0;
}
export const KELVIN_GLSL = /* glsl */`
  float kelvinHeat(float k) {
    return ${KELVIN_STOPS.slice(1).map(([k1, h1], i) => {
    const [k0, h0] = KELVIN_STOPS[i];
    return `${(h1 - h0).toFixed(3)} * clamp((k - ${k0.toFixed(1)}) / ${(k1 - k0).toFixed(1)}, 0.0, 1.0)`;
  }).join('\n      + ')};
  }
`;

// ---------------------------------------------------------------------------
// Shards: tileable cellular texture
// ---------------------------------------------------------------------------
const CELLS = 12;

/** Smooth tileable value noise in 0..1 on an n x n lattice. */
function lattice(n, rnd) {
  const g = new Float32Array(n * n);
  for (let i = 0; i < g.length; i++) g[i] = rnd();
  const s = (t) => t * t * (3 - 2 * t);
  return (u, v) => {
    const x = u * n, y = v * n;
    const x0 = Math.floor(x), y0 = Math.floor(y);
    const fx = s(x - x0), fy = s(y - y0);
    const at = (a, b) => g[(((b % n) + n) % n) * n + (((a % n) + n) % n)];
    const a = at(x0, y0) + (at(x0 + 1, y0) - at(x0, y0)) * fx;
    const b = at(x0, y0 + 1) + (at(x0 + 1, y0 + 1) - at(x0, y0 + 1)) * fx;
    return a + (b - a) * fy;
  };
}

/**
 * RGBA8 pixels of the shard field, size x size, tileable:
 *   R  distance to the nearest cell border (0 = on the crack)
 *   G  one random value per cell: angular flakes, torn teeth
 *   B  metal grit (fine, high contrast)
 *   A  ridged filaments, bright on the ridge: scratches, crackle, threads
 */
export function shardPixels(size, seed = 90210) {
  const rnd = mulberry32(seed);
  const px = [], py = [], id = [];
  for (let i = 0; i < CELLS * CELLS; i++) {
    px.push((i % CELLS) + 0.12 + 0.76 * rnd());
    py.push(Math.floor(i / CELLS) + 0.12 + 0.76 * rnd());
    id.push(rnd());
  }
  const grit = [lattice(64, rnd), lattice(28, rnd)];
  const warp = [lattice(5, rnd), lattice(5, rnd)];
  const ridge = [lattice(6, rnd), lattice(13, rnd), lattice(29, rnd)];
  const out = new Uint8Array(size * size * 4);
  const byte = (x) => Math.max(0, Math.min(255, Math.round(x * 255)));
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const u = (x + 0.5) / size, v = (y + 0.5) / size;
      const cx = u * CELLS, cy = v * CELLS;
      const ix = Math.floor(cx), iy = Math.floor(cy);
      let f1 = 1e9, f2 = 1e9, best = 0;
      for (let j = -1; j <= 1; j++) {
        for (let i = -1; i <= 1; i++) {
          const wx = ((ix + i) % CELLS + CELLS) % CELLS, wy = ((iy + j) % CELLS + CELLS) % CELLS;
          const k = wy * CELLS + wx;
          const dx = px[k] + (ix + i - wx) - cx, dy = py[k] + (iy + j - wy) - cy;
          const d = dx * dx + dy * dy;
          if (d < f1) { f2 = f1; f1 = d; best = id[k]; } else if (d < f2) f2 = d;
        }
      }
      const g = grit[0](u, v) * 0.6 + grit[1](u, v) * 0.4;
      const wu = u + (warp[0](u, v) - 0.5) * 0.11, wv = v + (warp[1](u, v) - 0.5) * 0.11;
      let r = 0;
      for (let k = 0; k < 3; k++) {
        const n = 1 - Math.abs(2 * ridge[k](wu, wv) - 1);
        r += n * n * [0.55, 0.3, 0.15][k];
      }
      const o = (y * size + x) * 4;
      out[o] = byte((Math.sqrt(f2) - Math.sqrt(f1)) * 1.5);
      out[o + 1] = byte(best);
      out[o + 2] = byte(0.5 + (g - 0.5) * 1.7);
      out[o + 3] = byte(r);
    }
  }
  return out;
}

function dataTexture(pixels, size) {
  const t = new THREE.DataTexture(pixels, size, size, THREE.RGBAFormat, THREE.UnsignedByteType);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.magFilter = THREE.LinearFilter;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.generateMipmaps = true;
  t.needsUpdate = true;
  return t;
}

let _shards = null;
export function shardTexture() {
  if (!_shards) {
    const size = isMobileDevice() ? 256 : 512;
    _shards = dataTexture(shardPixels(size), size);
  }
  return _shards;
}

// ---------------------------------------------------------------------------
// Plate field: seams and a value per plate, for hull / trim / livery at once
// ---------------------------------------------------------------------------
const FIELD = 256;
/** A surface that leans more than this belongs to a joint (HullPlates bevels: 0.15 up). */
const JOINT = 0.1;
const RUN = 12;

/**
 * Label the plates of one tile. `slope(x, y)` is how far the drawn normal
 * leans at a texel; joints lean, plate does not. Every connected flat area
 * gets one value in 0.36..1, joints are 0. Tileable: labels wrap.
 * Fasteners lean too, and a row of them beside a seam would give it teeth:
 * only a straight run of RUN texels is a joint, the rest joins the plate.
 */
export function labelPlates(slope, n, seed = 7) {
  const out = new Float32Array(n * n), lean = new Uint8Array(n * n);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) if (slope(x, y) > JOINT) lean[y * n + x] = 1;
  const near = (k, j) => {
    const x = k % n, y = (k / n) | 0;
    return j === 0 ? y * n + (x + 1) % n : j === 1 ? y * n + (x + n - 1) % n : j === 2 ? ((y + 1) % n) * n + x : ((y + n - 1) % n) * n + x;
  };
  const rnd = mulberry32(seed);
  const stack = [];
  for (let i = 0; i < n * n; i++) {
    if (lean[i] || out[i]) continue;
    const v = Math.fround(0.36 + 0.64 * rnd());
    stack.push(i);
    out[i] = v;
    while (stack.length) {
      const k = stack.pop();
      for (let j = 0; j < 4; j++) {
        const o = near(k, j);
        if (!lean[o] && !out[o]) { out[o] = v; stack.push(o); }
      }
    }
  }
  // the long straight runs, across the tile's edge as well
  const joint = new Uint8Array(n * n);
  for (let line = 0; line < n; line++) for (const [first, step] of [[line * n, 1], [line, n]]) {
    for (let from = 0, i = 0; i <= 2 * n; i++) {
      if (i < 2 * n && lean[first + (i % n) * step]) continue;
      if (i - from >= RUN) for (let k = from; k < i; k++) joint[first + (k % n) * step] = 1;
      from = i + 1;
    }
  }
  // and what leans without being one takes the value of the plate it sits on
  let todo = [];
  for (let i = 0; i < n * n; i++) if (lean[i] && !joint[i]) todo.push(i);
  while (todo.length) {
    const found = [];
    for (const i of todo) for (let j = 0; j < 4; j++) if (out[near(i, j)]) { found.push(i, out[near(i, j)]); break; }
    if (!found.length) break;                // (closed in by joints: stays 0)
    for (let k = 0; k < found.length; k += 2) out[found[k]] = found[k + 1];
    todo = todo.filter(i => !out[i]);
  }
  return out;
}

/**
 * Lean of a painted normal map (0 flat .. 1) at n x n, row 0 = v 0, or null
 * when its pixels cannot be read. Each texel keeps the strongest lean of the
 * block it covers: a joint two pixels wide must not average away, or the
 * plates on both sides of it become one.
 */
export function plateLean(tex, n) {
  const { data, width: w, height: h } = tex?.image || {};
  if (!data || !(w >= n) || !(h >= n) || data.length < w * h * 4) return null;
  const kx = w / n, ky = h / n, out = new Float32Array(n * n);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const o = (y * w + x) * 4, k = ((y / ky) | 0) * n + ((x / kx) | 0);
    const a = data[o] - 128, b = data[o + 1] - 128, lean = a * a + b * b;
    if (lean > out[k]) out[k] = lean;
  }
  for (let k = 0; k < out.length; k++) out[k] = Math.sqrt(out[k]) / 127;
  return out;
}

const _fields = new Map();
let _flat = null;

/**
 * Plate field of a ship's materials: R armour, G mechanical trim, B livery.
 * One small texture per faction, read back once from the maps the hull kit
 * draws with (HullPlates), so a change of the plating layout is followed by
 * itself. Without readable maps everything is one neutral plate.
 */
export function plateField(materials) {
  const maps = ['hull', 'trim', 'paint'].map(k => materials?.[k]?.normalMap);
  const key = maps[0];
  if (key && _fields.has(key)) return _fields.get(key);
  const px = maps.map(t => plateLean(t, FIELD));
  if (!px[0]) return _flat ||= dataTexture(new Uint8Array([168, 168, 168, 255]), 1);
  const n = FIELD, data = new Uint8Array(n * n * 4).fill(255);
  px.forEach((p, ch) => {
    if (!p) p = px[0];
    const f = labelPlates((x, y) => p[y * n + x], n, 40 + ch);
    for (let i = 0; i < n * n; i++) data[i * 4 + ch] = Math.round(f[i] * 255);
  });
  const t = dataTexture(data, n);
  _fields.set(key, t);
  return t;
}

/** Release the GPU copies (the CPU data stays for the next upload). */
export function disposeDamageTextures() {
  _shards?.dispose();
  _flat?.dispose();
  for (const t of _fields.values()) t.dispose();
}

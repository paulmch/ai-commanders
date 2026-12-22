import * as THREE from 'three';
import { mulberry32 } from './Textures.js';

/**
 * Volumetric fire: one cloud, drawn two ways.
 *
 *   FireBall       the cloud ray-marched inside its bounding sphere (medium
 *                  and high, while it is big enough on screen to be worth it)
 *   FirePuffs      camera-facing cards of the SAME cloud from a small
 *                  flip-book atlas (small or distant fire on every tier, all
 *                  of it on phones)
 *
 * The atlas is not an asset. The marcher bakes it once at load into a
 * 1024 x 1024 RGBA8 target: 16 moments of the cloud's life, holding
 * temperature, sunlight and coverage rather than colour. The cards run the
 * marcher's own colour ramp on top, so both cool in step, a meltdown burns
 * violet from the same frames, and the switch between them can cross-fade.
 *
 * Nothing here keeps state: age in, picture out, so a seek shows the same
 * cloud as playing up to it.
 */

// ---------------------------------------------------------------------------
// Noise volume
// ---------------------------------------------------------------------------
const VOL = 48;

/** Tileable gradient noise (n cells per side) on a size^3 grid, about 0..1. */
function gradientField(size, n, rnd) {
  const g = new Float32Array(n * n * n * 3);
  for (let i = 0; i < g.length; i += 3) {
    const z = rnd() * 2 - 1, a = rnd() * Math.PI * 2, r = Math.sqrt(1 - z * z);
    g[i] = r * Math.cos(a); g[i + 1] = r * Math.sin(a); g[i + 2] = z;
  }
  const cell = new Int32Array(size), next = new Int32Array(size);
  const frac = new Float32Array(size), ease = new Float32Array(size);
  for (let i = 0; i < size; i++) {
    const f = i * n / size;
    cell[i] = Math.floor(f); next[i] = (cell[i] + 1) % n;
    const t = frac[i] = f - cell[i];
    ease[i] = t * t * t * (t * (t * 6 - 15) + 10);
  }
  const dot = (ix, iy, iz, x, y, z) => {
    const i = ((iz * n + iy) * n + ix) * 3;
    return g[i] * x + g[i + 1] * y + g[i + 2] * z;
  };
  const out = new Float32Array(size * size * size);
  let o = 0;
  for (let k = 0; k < size; k++) {
    const z0 = cell[k], z1 = next[k], tz = frac[k], wz = ease[k];
    for (let j = 0; j < size; j++) {
      const y0 = cell[j], y1 = next[j], ty = frac[j], wy = ease[j];
      for (let i = 0; i < size; i++) {
        const x0 = cell[i], x1 = next[i], tx = frac[i], wx = ease[i];
        const a = dot(x0, y0, z0, tx, ty, tz), b = dot(x1, y0, z0, tx - 1, ty, tz);
        const c = dot(x0, y1, z0, tx, ty - 1, tz), d = dot(x1, y1, z0, tx - 1, ty - 1, tz);
        const e = dot(x0, y0, z1, tx, ty, tz - 1), f = dot(x1, y0, z1, tx - 1, ty, tz - 1);
        const h = dot(x0, y1, z1, tx, ty - 1, tz - 1), l = dot(x1, y1, z1, tx - 1, ty - 1, tz - 1);
        const near = a + (b - a) * wx + ((c + (d - c) * wx) - (a + (b - a) * wx)) * wy;
        const far = e + (f - e) * wx + ((h + (l - h) * wx) - (e + (f - e) * wx)) * wy;
        out[o++] = 0.5 + 0.72 * (near + (far - near) * wz);
      }
    }
  }
  return out;
}

/** Tileable cellular noise: 1 at a cell's feature point, 0 a cell away. Round lobes, sharp creases. */
function cellField(size, n, rnd) {
  const pts = new Float32Array(n * n * n * 3);
  for (let i = 0; i < pts.length; i++) pts[i] = rnd();
  const out = new Float32Array(size * size * size);
  const step = n / size;
  let o = 0;
  for (let k = 0; k < size; k++) {
    const z = k * step, cz = Math.floor(z);
    for (let j = 0; j < size; j++) {
      const y = j * step, cy = Math.floor(y);
      for (let i = 0; i < size; i++) {
        const x = i * step, cx = Math.floor(x);
        let best = 1;
        for (let dz = -1; dz <= 1; dz++) {
          const iz = cz + dz, wz = (iz + n) % n;
          for (let dy = -1; dy <= 1; dy++) {
            const iy = cy + dy, row = (wz * n + (iy + n) % n) * n;
            for (let dx = -1; dx <= 1; dx++) {
              const ix = cx + dx, p = (row + (ix + n) % n) * 3;
              const ex = ix + pts[p] - x, ey = iy + pts[p + 1] - y, ez = iz + pts[p + 2] - z;
              const d = ex * ex + ey * ey + ez * ez;
              if (d < best) best = d;
            }
          }
        }
        out[o++] = 1 - Math.sqrt(best);
      }
    }
  }
  return out;
}

/**
 * RGBA noise volume for the cloud, period 1:
 *   R  billows: three octaves of cellular lobes (cauliflower)
 *   G  soft low-frequency noise     A  a second, independent one
 *   B  filaments: ridged noise, bright along thin curved sheets
 */
export function makeFireVolume(size = VOL) {
  const rnd = mulberry32(90210);
  // The fields tile, so a finer octave is the same field read in bigger
  // strides (shifted): a phone builds this at load, and only four count.
  const cells = cellField(size, 4, rnd), soft = gradientField(size, 3, rnd);
  const other = gradientField(size, 4, rnd), sheets = gradientField(size, 5, rnd);
  const at = (field, x, y, z, k, o) =>
    field[(((z * k + o) % size) * size + (y * k + 2 * o) % size) * size + (x * k + 3 * o) % size];
  const out = new Uint8Array(size * size * size * 4);
  const byte = v => Math.max(0, Math.min(255, Math.round(v * 255)));
  const ridge = v => { const r = Math.max(0, 1 - Math.abs(v - 0.5) * 4.4); return r * r; };
  let i = 0;
  for (let z = 0; z < size; z++) {
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const lobes = 0.60 * at(cells, x, y, z, 1, 0) + 0.27 * at(cells, x, y, z, 2, 11) + 0.13 * at(cells, x, y, z, 4, 5);
        out[i++] = byte(lobes * 1.45 - 0.12);
        out[i++] = byte(0.68 * at(soft, x, y, z, 1, 0) + 0.32 * at(soft, x, y, z, 2, 7));
        out[i++] = byte(0.66 * ridge(at(sheets, x, y, z, 1, 0)) + 0.34 * ridge(at(sheets, x, y, z, 2, 13)));
        out[i++] = byte(at(other, x, y, z, 1, 0));
      }
    }
  }
  return out;
}

let _vol = null;
/** Shared uniform: the noise volume, null until the first fire is built (SceneManager.warmUp). */
export const fireVolumeUniform = { value: null };
/** 3D texture on WebGL 2; on WebGL 1 a strip of slices (see fireVol below). */
function fireVolume(webgl2) {
  if (_vol) return _vol;
  const data = makeFireVolume(VOL);
  if (webgl2) {
    _vol = new THREE.Data3DTexture(data, VOL, VOL, VOL);
    _vol.wrapS = _vol.wrapT = _vol.wrapR = THREE.RepeatWrapping;
    _vol.unpackAlignment = 1;
  } else {
    _vol = new THREE.DataTexture(data, VOL, VOL * VOL);
  }
  _vol.format = THREE.RGBAFormat;
  _vol.type = THREE.UnsignedByteType;
  _vol.minFilter = _vol.magFilter = THREE.LinearFilter;
  _vol.needsUpdate = true;
  fireVolumeUniform.value = _vol;
  return _vol;
}

// ---------------------------------------------------------------------------
// The cloud
// ---------------------------------------------------------------------------
export const VOLUME_GLSL = /* glsl */`
  #if __VERSION__ >= 300
  uniform highp sampler3D uVol;
  vec4 fireVol(vec3 p) { return texture(uVol, p); }
  #else
  uniform highp sampler2D uVol;
  vec4 fireVol(vec3 p) {
    const float n = ${VOL}.0;
    vec3 v = fract(p) * (n - 1.0);
    float z = floor(v.z);
    vec2 uv = vec2((v.x + 0.5) / n, (v.y + 0.5 + z * n) / (n * n));
    return mix(texture2D(uVol, uv), texture2D(uVol, uv + vec2(0.0, 1.0 / n)), v.z - z);
  }
  #endif
`;

// Temperature -> light: 0 soot, 0.35 dull red, 0.5 orange, 0.7 yellow, 1 white
// heat. `hue` crosses to the ionised ramp of a meltdown: violet, blue, cyan.
// The stops are what ACES needs to end up at those colours (it lifts and
// bleaches bright saturated light, so they look too red on paper); only the
// hottest third passes the bloom threshold (1.3).
const RAMP_GLSL = /* glsl */`
  vec3 fireRamp(float t, float hue) {
    vec3 c = vec3(0.10, 0.012, 0.003) * smoothstep(0.05, 0.24, t);
    c = mix(c, vec3(0.42, 0.036, 0.004), smoothstep(0.20, 0.37, t));
    c = mix(c, vec3(1.05, 0.125, 0.008), smoothstep(0.34, 0.54, t));
    c = mix(c, vec3(1.95, 0.48, 0.030), smoothstep(0.51, 0.72, t));
    c = mix(c, vec3(3.70, 1.65, 0.32), smoothstep(0.70, 0.93, t));
    c = mix(c, vec3(4.80, 4.20, 3.70), smoothstep(0.92, 1.22, t));
    if (hue <= 0.0) return c;
    vec3 h = vec3(0.045, 0.010, 0.095) * smoothstep(0.05, 0.24, t);
    h = mix(h, vec3(0.13, 0.026, 0.34), smoothstep(0.20, 0.37, t));
    h = mix(h, vec3(0.13, 0.090, 1.05), smoothstep(0.34, 0.52, t));
    h = mix(h, vec3(0.16, 0.42, 2.10), smoothstep(0.50, 0.70, t));
    h = mix(h, vec3(0.75, 1.75, 3.80), smoothstep(0.68, 0.92, t));
    h = mix(h, vec3(3.30, 4.10, 5.00), smoothstep(0.92, 1.22, t));
    return mix(c, h, hue);
  }
  // Gas too cool to shine: the sun on one side, the fire's own light from
  // within, and long after, the faint line emission of a remnant - rose
  // outside, blue-green in the middle (violet all through for a meltdown).
  vec3 fireSoot(vec3 sunColor, float lit, float heat, float r2, float wisp, float hue) {
    vec3 c = sunColor * (vec3(0.0035, 0.0038, 0.0045) + vec3(0.052, 0.042, 0.034) * lit)
           + mix(vec3(0.075, 0.009, 0.001), vec3(0.012, 0.010, 0.090), hue) * heat * heat * exp(-2.0 * r2);
    vec3 glow = mix(mix(vec3(0.008, 0.040, 0.062), vec3(0.105, 0.018, 0.016), smoothstep(0.08, 0.50, r2)),
                    mix(vec3(0.008, 0.050, 0.100), vec3(0.050, 0.014, 0.115), smoothstep(0.08, 0.50, r2)), hue);
    return mix(c, c * 0.5 + glow, wisp);
  }
`;

// The cloud at p inside its unit sphere: x density, y temperature (before
// cooling), z how much gas stands between here and the sun.
const FIELD_GLSL = /* glsl */`
  uniform vec3 uSeedV;
  uniform float uRoll;      // how far the billows have rolled over
  uniform float uHollow;    // 0 solid .. 1 a shell round an emptied middle
  uniform float uWisp;      // 0 cloud .. 1 only filaments left
  uniform float uTorn;      // 0 whole .. 1 open sky between separate lumps
  uniform float uJet;       // 0 ball .. 1 blown out along +z
  uniform vec3 uSun;        // towards the sun, in the cloud's own frame
  // Coarse shape only: low-frequency lobes, stretched along the radius so the
  // surface breaks into fingers pushing outward, not into pebbles.
  float fireShape(vec3 p, float r, vec4 a) {
    float edge = 0.64 + 0.16 * uTorn + 0.78 * (a.r - 0.52) + 0.75 * (a.g - 0.5);
    float cone = smoothstep(-0.30, 0.85, p.z / max(r, 1e-4));
    edge *= mix(1.0, 0.24 + 0.86 * cone * cone, uJet);
    return (edge - r) * 4.2;
  }
  // Turned off the axes: gradient noise is boxy along its own lattice, and
  // the flip-book looks straight down one.
  const mat3 TILT = mat3(0.68, 0.45, -0.58, -0.71, 0.60, -0.37, 0.18, 0.66, 0.73);
  vec4 fireCoarse(vec3 p, float r) {
    return fireVol(TILT * p * (0.17 + 0.19 / (0.45 + r)) + uSeedV);
  }
  vec3 fireField(vec3 p) {
    float r = length(p);
    vec3 n = p / max(r, 1e-4);
    vec4 a = fireCoarse(p, r);
    float shape = fireShape(p, r, a);
    // nothing the detail could add reaches out here
    if (shape < -1.35) return vec3(0.0);
    // Detail is carried outward and bent by the coarse field: it curls.
    // As it tears, the same pattern is read more slowly: the lumps drift apart.
    vec3 q = p * (0.80 - 0.20 * uTorn) + (a.gba - 0.5) * (0.16 + 0.34 * uRoll) - n * 0.17 * uRoll + uSeedV.yzx;
    vec4 b = fireVol(q);
    vec4 c = fireVol(q * 2.63 + (b.gba - 0.5) * 0.16 - n * 0.21 * uRoll);
    // How deep under the ragged surface this point lies.
    float bump = 1.9 * (b.r - 0.50) + 0.85 * (c.r - 0.50);
    float deep = shape + bump;
    // Tearing: what lies between the lobes thins out first, then all but
    // their cores, the outskirts before the middle. Uneven on a large scale,
    // so one side opens before the other.
    float open = uTorn * (1.0 - 0.22 * uWisp);      // the last filaments spread into the gaps again
    float lump = 4.2 * (b.r + 0.80 * (a.g - 0.5) + 0.45 * (c.r - 0.5) - mix(-0.45, 0.55 + 0.38 * r, open));
    float whole = deep;
    deep = min(deep, lump);
    float d = smoothstep(0.0, 0.42 + 0.22 * uTorn, deep) * (1.0 - smoothstep(0.90, 1.0, r));
    // The hot middle empties into the shell that carries the mass away.
    float inner = smoothstep(0.10, 0.70, r + 0.40 * (b.g - 0.5) + 0.12 * (c.g - 0.5));
    d *= mix(1.0, inner, uHollow);
    // Long after: only the filaments still shine, in the thinned-out gas.
    float strand = smoothstep(0.30, 0.85, b.b + 0.40 * c.b);
    d *= mix(1.0, 0.02 + 1.3 * strand, uWisp);
    // It cools from the outside in: a crust of soot over hot gas. The creases
    // between the lobes stay open to the heat underneath, which is what makes
    // fire look like fire. A torn-off lump has a crust and
    // a core of its own, and some are still blazing when others have gone dark.
    float own = mix(0.26 * min(whole, 1.8), 0.05 * min(whole, 1.8) + 0.30 * min(deep, 1.3) + 0.8 * (a.a - 0.44) + 1.3 * (b.a - 0.46), uTorn);
    float t = 0.42 + own + 0.62 * (0.52 - b.r) + (0.34 + 0.14 * uTorn) * (0.5 - c.r) - (0.52 + 0.25 * uTorn) * (r - 0.35);
    // One coarse look towards the sun is enough to give the soot a lit side.
    float sun = 0.0;
    if (d > 0.01) {
      vec3 ps = p + uSun * 0.17;
      float rs = length(ps);
      sun = smoothstep(-0.7, 1.5, fireShape(ps, rs, fireCoarse(ps, rs)) + 0.8 * bump);
    }
    return vec3(d, t, sun);
  }
`;

// March from the lens (or the near side of the sphere) to the far side.
// `at` is where the ray leaves the unit sphere's mesh, rd its direction and
// `lens` the distance back to the eye. Everything is measured from `at`,
// which is of order one, so a small cloud hundreds of km away stays exact.
const MARCH_GLSL = /* glsl */`
  #ifndef FIRE_MAX_STEPS
  #define FIRE_MAX_STEPS 32
  #endif
  uniform float uSteps;
  uniform float uDense;     // optical density of the cloud
  uniform float uHeat;      // cooling: scales temperature
  uniform float uClear;     // clear air round the lens (unit sphere radii)
  uniform float uFrame;     // battle time in 60ths: moves the dither, so it averages out in motion
  bool fireSpan(vec3 at, vec3 rd, float lens, out vec2 span) {
    float b = dot(at, rd);
    float h = 1.0 - (dot(at, at) - b * b);
    span = vec2(0.0);
    if (h <= 0.0) return false;
    h = sqrt(max(h, 0.0));
    span = vec2(max(-b - h, -lens), -b + h);
    return span.y > span.x;
  }
  float fireDither(vec2 px) { return fract(52.9829189 * fract(dot(px, vec2(0.06711056, 0.00583715))) + 0.61803399 * uFrame); }
`;

// ---------------------------------------------------------------------------
// Ray-marched ball
// ---------------------------------------------------------------------------
const ballVertex = /* glsl */`
  varying vec3 vAt;
  varying vec3 vEye;
  #include <common>
  #include <logdepthbuf_pars_vertex>
  void main() {
    // The mesh circumscribes the unit sphere, far faces only: one sample per
    // pixel, and it still draws with the camera inside the cloud.
    vAt = position;
    vec3 t = modelViewMatrix[3].xyz;
    vec3 m0 = modelViewMatrix[0].xyz;
    vEye = -(t * mat3(modelViewMatrix)) / max(dot(m0, m0), 1e-20);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    #include <logdepthbuf_vertex>
  }`;

const ballFragment = /* glsl */`
  uniform float uHue;
  uniform float uAlpha;
  uniform float uGain;
  uniform vec3 uSunColor;
  varying vec3 vAt;
  varying vec3 vEye;
  #include <common>
  #include <logdepthbuf_pars_fragment>
  ${VOLUME_GLSL}
  ${FIELD_GLSL}
  ${MARCH_GLSL}
  ${RAMP_GLSL}
  void main() {
    #include <logdepthbuf_fragment>
    vec3 ray = vAt - vEye;
    float lens = max(length(ray), 1e-5);
    ray /= lens;
    vec2 span;
    if (!fireSpan(vAt, ray, lens, span)) discard;
    float n = clamp(ceil(uSteps * (span.y - span.x) / 1.7), 5.0, float(FIRE_MAX_STEPS));
    float dt = (span.y - span.x) / n;
    // While the cloud is thick a full step would jump past its surface and
    // show as contour lines: long strides to find it, short ones inside.
    float fine = dt * clamp(0.55 / (uDense * dt), 0.30, 1.0);
    float s = span.x + dt * fireDither(gl_FragCoord.xy), took = dt;
    vec3 light = vec3(0.0);
    float through = 1.0, where = 0.0;
    for (int i = 0; i < FIRE_MAX_STEPS; i++) {
      if (s > span.y || through < 0.03) break;
      vec3 p = vAt + ray * s;
      vec3 f = fireField(p);
      f.x *= smoothstep(0.0, uClear, s + lens);
      if (f.x > 0.01) {
        if (took > fine * 1.01) {       // just ran into it: back up and creep
          s -= dt - fine;
          took = fine;
          continue;
        }
        float a = 1.0 - exp(-f.x * uDense * took);
        float heat = clamp(f.y * uHeat, 0.0, 1.3);
        float r2 = dot(p, p);
        vec3 soot = fireSoot(uSunColor, (1.0 - f.z) * (1.0 - f.z), uHeat, r2, uWisp, uHue);
        light += through * a * (fireRamp(heat, uHue) * uGain + soot * (1.0 - smoothstep(0.2, 0.7, heat)));
        where += through * a * (s + lens);
        through *= 1.0 - a;
      } else took = dt;
      s += took;
    }
    // (the march stops at 97 %: call that opaque, or a wreck full of hot
    // sparks still shows through the thick of it)
    float cover = min(1.0, (1.0 - through) / 0.965);
    if (cover < 0.004) discard;
    gl_FragColor = vec4(light * uAlpha, cover * uAlpha);
    #if defined(USE_LOGDEPTHBUF) && defined(USE_LOGDEPTHBUF_EXT)
      // Depth-test where the gas is, not at the back of the sphere: a wreck
      // in front of the cloud stays in front, one inside sinks into it.
      gl_FragDepthEXT = log2(1.0 + max(vFragDepth - 1.0, 0.0) * where / max(cover * lens, 1e-6)) * logDepthBufFC * 0.5;
    #endif
  }`;

/** Premultiplied: fire adds light, soot covers what is behind it. */
const OVER = {
  transparent: true, depthWrite: false, blending: THREE.CustomBlending, blendEquation: THREE.AddEquation,
  blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor
};

let _ballGeom = null;
function ballGeometry() {
  // Circumscribed: the flat faces of the hull must not cut the sphere.
  return _ballGeom ||= new THREE.IcosahedronGeometry(1.04, 2);
}

function shapeUniforms() {
  return {
    uVol: { value: _vol }, uSeedV: { value: new THREE.Vector3() }, uRoll: { value: 0 }, uHollow: { value: 0 },
    uWisp: { value: 0 }, uTorn: { value: 0 }, uJet: { value: 0 }, uSun: { value: new THREE.Vector3(0.6, 0.6, 0.5) },
    uSteps: { value: 24 }, uDense: { value: 8 }, uHeat: { value: 1 }, uClear: { value: 0.001 }, uFrame: { value: 0 }
  };
}

const _q = new THREE.Quaternion();
const seedVector = (seed, out) => out.set(seed * 0.371 % 1, seed * 0.713 % 1, seed * 0.177 % 1);

export class FireBall {
  /** @param {Object} o  { seed, hue 0..1, jet 0..1, dir (Vector3: +z of a jet) } */
  constructor(gfx, o) {
    fireVolume(gfx.renderer.capabilities.isWebGL2);
    this.material = new THREE.ShaderMaterial({
      uniforms: {
        ...shapeUniforms(), uHue: { value: o.hue || 0 }, uAlpha: { value: 1 }, uGain: { value: 1 },
        uSunColor: { value: new THREE.Color(1, 0.93, 0.82) }
      },
      vertexShader: ballVertex, fragmentShader: ballFragment, side: THREE.BackSide, ...OVER
    });
    this.steps = gfx.preset.fireSteps || 14;
    this.material.uniforms.uJet.value = o.jet || 0;
    seedVector(o.seed, this.material.uniforms.uSeedV.value);
    this.mesh = new THREE.Mesh(ballGeometry(), this.material);
    if (o.dir) this.mesh.quaternion.setFromUnitVectors(Z, o.dir);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 35;
  }

  /**
   * @param {Object} f  fireAt() state; `radius` in the parent's units, `pixels` on screen; sun: world direction
   * @param {number} inside  fireInside(): how far the lens is into the cloud
   */
  set(f, radius, alpha, sun, pixels = 300, inside = 0) {
    this.mesh.visible = alpha > 0.004;
    if (!this.mesh.visible) return;
    this.mesh.scale.setScalar(Math.max(radius, 1e-6));
    const u = this.material.uniforms;
    u.uRoll.value = f.roll; u.uHollow.value = f.hollow; u.uWisp.value = f.wisp;
    u.uAlpha.value = alpha * f.alpha;
    // Round the lens the cloud is torn wide open and soon gone, or a close
    // camera would look at a wall of one colour for seconds.
    u.uTorn.value = Math.max(f.torn, inside * (0.90 + 0.10 * smooth(0, 0.22, f.phase)));
    u.uAlpha.value *= 1 - inside * smooth(0.08, 0.30, f.phase);
    u.uDense.value = f.dense; u.uHeat.value = f.heat * (1 - 0.55 * inside); u.uGain.value = f.gain * (1 - 0.40 * inside);
    u.uFrame.value = Math.round(f.age * 60) % 987;
    u.uClear.value = 0.55 + 0.45 * inside;
    // Steps where they show: fewer on a small ball, and fewer again on one
    // that fills the view, where every step costs a screenful. The last thin
    // haze is large and has no edges to resolve.
    u.uSteps.value = this.steps * (pixels < 80 ? 0.6 : pixels > 700 ? 0.7 : 1) * (1 - 0.45 * f.wisp);
    if (sun) u.uSun.value.copy(sun).applyQuaternion(_q.copy(this.mesh.quaternion).invert());
  }

  dispose() { this.material.dispose(); }
}
const Z = new THREE.Vector3(0, 0, 1);

// ---------------------------------------------------------------------------
// The cloud's life
// ---------------------------------------------------------------------------
const clamp01 = x => Math.min(1, Math.max(0, x));
const smooth = (a, b, x) => { const t = clamp01((x - a) / (b - a)); return t * t * (3 - 2 * t); };

/** Radius of a small fireball over its life, in units of its full size (the cards' vertex shader does the same). */
export function fireSize(phase, grow) { return 0.30 + 0.70 * (1 - Math.exp(-5.5 * phase)) + grow * phase; }

/** Cooling: what a cloud's temperature field is multiplied by. */
export function fireHeat(phase) { return 1.64 * Math.exp(-2.6 * phase) + 0.10 * Math.exp(-0.8 * phase); }

/**
 * 0 with the lens well outside a cloud, 1 inside it; `d` = eye distance in
 * cloud radii. A cloud round the lens opens up (FireBall.set): the middle of
 * a real one is a white frame for seconds, which shows nothing and is hard
 * on light-sensitive viewers.
 */
export function fireInside(d) { return 1 - smooth(1.0, 2.1, d); }

/**
 * State of a cloud at `age` seconds that burns for `life` seconds (its
 * remnant thins out until `end`). Pure; the marcher, the cards and the
 * atlas bake all read it.
 */
export function fireAt(age, life, end = life, out = {}) {
  const p = Math.max(0, age) / life;
  out.phase = p;
  out.age = Math.max(0, age);
  out.roll = 1 - Math.exp(-p * 2.4);
  out.heat = fireHeat(p);
  out.gain = 1 + 0.9 * Math.exp(-age / (0.05 * life));
  out.hollow = smooth(0.10, 0.62, p);
  out.wisp = smooth(0.55, 1.15, p);
  out.torn = smooth(0.03, 0.40, p);
  out.dense = 2.0 + 20 * Math.exp(-p * 2.2);
  out.alpha = clamp01(age / 0.03) * (end > life ? 1 - smooth(life, end, age) : 1 - smooth(0.62, 1, p));
  return out;
}

// ---------------------------------------------------------------------------
// Flip-book atlas
// ---------------------------------------------------------------------------
export const ATLAS_GRID = 4;
export const ATLAS_FRAMES = ATLAS_GRID * ATLAS_GRID;
/** Life phase the last frame shows; the cards hold it from there on. */
export const ATLAS_PHASE = 1.2;
/** Share of a cell's half-width the unit sphere fills (the rest is margin for mip bleed). */
const CELL_FILL = 0.94;
const BAKE_STEPS = 48;

const bakeFragment = /* glsl */`
  precision highp float;
  varying vec2 vUv;
  #include <common>
  ${VOLUME_GLSL}
  ${FIELD_GLSL}
  ${MARCH_GLSL}
  void main() {
    vec2 p = (vUv * 2.0 - 1.0) / ${CELL_FILL.toFixed(2)};
    vec3 at = vec3(p, 0.0), ray = vec3(0.0, 0.0, -1.0);
    vec2 span;
    gl_FragColor = vec4(0.0);
    if (!fireSpan(at, ray, 4.0, span)) return;
    float dt = (span.y - span.x) / uSteps;
    float s = span.x + dt * (0.25 + 0.5 * fireDither(gl_FragCoord.xy));     // baked grain would show on every card
    float through = 1.0;
    vec3 sum = vec3(0.0);
    for (int i = 0; i < FIRE_MAX_STEPS; i++) {
      if (float(i) >= uSteps || through < 0.03) break;
      vec3 q = at + ray * s;
      vec3 f = fireField(q);
      if (f.x > 0.01) {
        float a = through * (1.0 - exp(-f.x * uDense * dt));
        // Temperature as the marcher sees it, but before cooling. Weighted to
        // the front, where its colour comes from.
        sum += a * vec3(clamp(f.y, 0.0, 1.0), 1.0 - f.z, 1.0);
        through -= a;
      }
      s += dt;
    }
    gl_FragColor = vec4(sum.xy, 0.0, 1.0 - through);
  }`;

let _atlas = null;       // { rt, renderer }
let _atlasTex = { value: null };

/**
 * The flip-book, baked on first use (SceneManager.warmUp at load). Also after
 * a lost WebGL context: disposeFire() drops it, the next blast rebakes.
 */
export function fireAtlas(gfx) {
  const renderer = gfx?.renderer;
  if (!renderer?.setRenderTarget || !renderer.capabilities) return _atlasTex;
  if (_atlas?.renderer === renderer) return _atlasTex;
  // A CPU rasteriser bakes a quarter of the texels: still finer than it draws.
  const size = gfx.software ? 512 : 1024;
  _atlas?.rt.dispose();
  const rt = new THREE.WebGLRenderTarget(size, size, {
    depthBuffer: false, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter
  });
  fireVolume(renderer.capabilities.isWebGL2);
  const material = new THREE.ShaderMaterial({
    uniforms: shapeUniforms(), depthTest: false, depthWrite: false, blending: THREE.NoBlending,
    defines: { FIRE_MAX_STEPS: BAKE_STEPS },
    vertexShader: /* glsl */`
      varying vec2 vUv;
      void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`,
    fragmentShader: bakeFragment
  });
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material);
  quad.frustumCulled = false;
  const scene = new THREE.Scene(), camera = new THREE.Camera();
  scene.add(quad);
  const u = material.uniforms;
  u.uSteps.value = gfx.software ? 14 : gfx.mobile ? 30 : BAKE_STEPS;
  u.uSun.value.set(0, 0, 1);           // lit from the viewer's side; the cards turn it
  seedVector(4.2, u.uSeedV.value);
  const target = renderer.getRenderTarget(), auto = renderer.autoClear;
  const cell = size / ATLAS_GRID, f = {};
  renderer.autoClear = false;
  rt.texture.generateMipmaps = false;  // once, after the last cell
  for (let i = 0; i < ATLAS_FRAMES; i++) {
    if (i === ATLAS_FRAMES - 1) rt.texture.generateMipmaps = true;
    fireAt(i / (ATLAS_FRAMES - 1) * ATLAS_PHASE, 1, 1, f);
    u.uRoll.value = f.roll; u.uHollow.value = f.hollow; u.uWisp.value = f.wisp; u.uDense.value = f.dense;
    u.uTorn.value = f.torn;
    rt.viewport.set(i % ATLAS_GRID * cell, Math.floor(i / ATLAS_GRID) * cell, cell, cell);
    rt.scissor.copy(rt.viewport);
    rt.scissorTest = true;
    renderer.setRenderTarget(rt);
    renderer.render(scene, camera);
  }
  rt.viewport.set(0, 0, size, size);
  rt.scissorTest = false;
  renderer.setRenderTarget(target);
  renderer.autoClear = auto;
  quad.geometry.dispose();
  material.dispose();
  _atlas = { rt, renderer };
  _atlasTex.value = rt.texture;
  return _atlasTex;
}

/** Drop the GPU copies (viewer reload, lost context). */
export function disposeFire() {
  _ballGeom?.dispose();
  _vol?.dispose();
  // Let go of the renderer too: a closed battle must be collectible.
  _atlas?.rt.dispose();
  _atlas = _atlasTex.value = null;
}

// ---------------------------------------------------------------------------
// Cards
// ---------------------------------------------------------------------------
const puffVertex = /* glsl */`
  attribute vec4 aFrom;     // start (blast units), size
  attribute vec4 aVel;      // velocity, delay
  attribute vec4 aLook;     // life, growth, turn, seed
  uniform float uAge;
  uniform float uDrag;
  uniform vec3 uSunWorld;
  uniform float uFixed;     // 1: the size is set from outside (a reactor's cloud)
  uniform vec2 uFade;       // life phases it fades between
  uniform float uWarm;      // temperature of the gas at birth
  uniform vec2 uBall;       // the instance that is the fireball itself (-1: none), its alpha
  varying vec2 vCell;
  varying vec3 vLife;       // phase, alpha, temperature at birth
  varying vec3 vSun;        // sunlight in the card's plane
  #include <common>
  #include <logdepthbuf_pars_vertex>
  void main() {
    float age = uAge - aVel.w;
    float p = max(age, 0.0) / aLook.x;
    vec3 at = aFrom.xyz + aVel.xyz * (1.0 - exp(-uDrag * max(age, 0.0))) / uDrag;
    vec4 mv = modelViewMatrix * vec4(at, 1.0);
    float scale = length(modelMatrix[0].xyz);
    float size = aFrom.w * scale * mix(0.30 + (1.0 - exp(-p * 5.5)) * 0.7 + aLook.y * p, 1.0, uFixed);   // fireSize()
    // A card seen from inside would be a wall across the lens: it thins out
    // and stands back as the camera closes in.
    float near = smoothstep(0.35, 1.5, -mv.z / max(size, 1e-6));
    float turn = aLook.z + (aLook.w - 0.5) * 0.35 * p;
    vec2 cs = vec2(cos(turn), sin(turn));
    vec2 c = position.xy * vec2(aLook.w > 0.5 ? 1.0 : -1.0, 1.0);
    mv.xy += vec2(c.x * cs.x - c.y * cs.y, c.x * cs.y + c.y * cs.x) * size;
    gl_Position = projectionMatrix * mv;
    vCell = position.xy;
    bool ball = float(gl_InstanceID) == uBall.x;
    float shown = near * step(0.0, age) * smoothstep(0.0, 0.03, age) * (1.0 - smoothstep(uFade.x, uFade.y, p));
    vLife = vec3(p, shown * (ball ? uBall.y : 1.0), ball ? 1.0 : uWarm);
    vec3 sun = (viewMatrix * vec4(uSunWorld, 0.0)).xyz;
    vSun = vec3(dot(sun.xy, cs) * (aLook.w > 0.5 ? 1.0 : -1.0), dot(sun.xy, vec2(-cs.y, cs.x)), sun.z);
    if (age < 0.0 || p >= uFade.y) gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
    #include <logdepthbuf_vertex>
  }`;

const puffFragment = /* glsl */`
  uniform sampler2D uAtlas;
  uniform float uHue;
  uniform float uAlpha;
  uniform float uGain;
  uniform vec3 uSunColor;
  varying vec2 vCell;
  varying vec3 vLife;
  varying vec3 vSun;
  #include <common>
  #include <logdepthbuf_pars_fragment>
  ${RAMP_GLSL}
  vec4 cell(vec2 q, float i) {
    vec2 c = vec2(mod(i, ${ATLAS_GRID}.0), floor(i / ${ATLAS_GRID}.0));
    return texture2D(uAtlas, (c + 0.5 + 0.5 * q) / ${ATLAS_GRID}.0);
  }
  void main() {
    #include <logdepthbuf_fragment>
    float r2 = dot(vCell, vCell);
    if (r2 >= 1.0) discard;
    float x = min(vLife.x / ${ATLAS_PHASE.toFixed(2)}, 1.0) * ${ATLAS_FRAMES - 1}.0;
    float i = min(floor(x), ${ATLAS_FRAMES - 2}.0);
    vec2 q = vCell * ${CELL_FILL.toFixed(2)};
    vec4 s = mix(cell(q, i), cell(q, i + 1.0), x - i);
    float p = vLife.x;
    float cooling = vLife.z * (1.64 * exp(-2.6 * p) + 0.10 * exp(-0.8 * p));   // fireHeat()
    float cover = max(s.a, 1e-3);
    float heat = clamp(s.r / cover * cooling, 0.0, 1.3);
    // The card is flat: round it off so the soot has a sunlit side.
    vec3 n = vec3(vCell, sqrt(max(1.0 - r2, 0.0)));
    float lit = clamp(0.35 + 0.65 * dot(n, vSun), 0.0, 1.0) * s.g / cover;
    vec3 soot = fireSoot(uSunColor, lit, cooling, r2, smoothstep(0.55, 1.15, p), uHue);
    vec3 col = fireRamp(heat, uHue) * uGain * (1.0 + 0.9 * exp(-20.0 * p)) + soot * (1.0 - smoothstep(0.2, 0.7, heat));
    float a = vLife.y * uAlpha;
    gl_FragColor = vec4(col * s.a * a, s.a * a);
  }`;

/** Puffs drawn by one instanced call: the gas thrown out and, last and on top, the fireball's own card. */
export class FirePuffs {
  /**
   * @param {Array} puffs  [{ x, y, z, size, vx, vy, vz, delay, life, grow, turn, seed }]
   * @param {Object} o     { hue, warm, ball (the last puff is the fireball), gain, fixed (size 1: the mesh is scaled), fade [from, to] in life phases }
   */
  constructor(gfx, puffs, o = {}) {
    const n = puffs.length;
    const from = new Float32Array(n * 4), vel = new Float32Array(n * 4), look = new Float32Array(n * 4);
    puffs.forEach((p, i) => {
      from.set([p.x || 0, p.y || 0, p.z || 0, p.size], i * 4);
      vel.set([p.vx || 0, p.vy || 0, p.vz || 0, p.delay || 0], i * 4);
      look.set([p.life, p.grow || 0, p.turn || 0, p.seed ?? 0.5], i * 4);
    });
    const quad = new THREE.PlaneGeometry(2, 2);
    const g = new THREE.InstancedBufferGeometry();
    g.index = quad.index;
    g.setAttribute('position', quad.attributes.position);
    g.setAttribute('aFrom', new THREE.InstancedBufferAttribute(from, 4));
    g.setAttribute('aVel', new THREE.InstancedBufferAttribute(vel, 4));
    g.setAttribute('aLook', new THREE.InstancedBufferAttribute(look, 4));
    g.instanceCount = n;
    this.material = new THREE.ShaderMaterial({
      uniforms: {
        uAtlas: fireAtlas(gfx), uAge: { value: -1 }, uDrag: { value: 0.55 }, uHue: { value: o.hue || 0 },
        uAlpha: { value: 1 }, uGain: { value: o.gain ?? 1 }, uWarm: { value: o.warm ?? 1 },
        uBall: { value: new THREE.Vector2(o.ball ? n - 1 : -1, 1) },
        uFixed: { value: o.fixed ? 1 : 0 }, uFade: { value: new THREE.Vector2(o.fade?.[0] ?? 0.62, o.fade?.[1] ?? 1) },
        uSunWorld: { value: new THREE.Vector3(0.6, 0.6, 0.5) }, uSunColor: { value: new THREE.Color(1, 0.93, 0.82) }
      },
      vertexShader: puffVertex, fragmentShader: puffFragment, ...OVER
    });
    this.mesh = new THREE.Mesh(g, this.material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 34;
    this.end = puffs.reduce((e, p) => Math.max(e, (p.delay || 0) + p.life), 0) * Math.max(1, o.fade?.[1] ?? 1);
  }

  /** `ball`: alpha of the fireball's card while the marched one takes over from it. */
  setAge(age, alpha = 1, sun = null, ball = 1) {
    this.mesh.visible = age >= 0 && age < this.end && alpha > 0.004;
    if (!this.mesh.visible) return;
    this.material.uniforms.uAge.value = age;
    this.material.uniforms.uAlpha.value = alpha;
    this.material.uniforms.uBall.value.y = ball;
    if (sun) this.material.uniforms.uSunWorld.value.copy(sun);
  }

  dispose() { this.mesh.geometry.dispose(); this.material.dispose(); }
}

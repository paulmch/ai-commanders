import * as THREE from 'three';
import { getNoiseTexture } from './Textures.js';
import { getGraphicsSettings } from './Quality.js';
import { Ribbon } from './Trails.js';
import { PLUME_RAY_GLSL } from './PlumeProfile.js';

/**
 * Fusion torch exhaust: magnetically confined, star-hot plasma. White in
 * the bell, blue-white in the shock train, electric blue and then violet
 * where it thins out. Never smoke, never orange (a failing drive excepted).
 *
 * One drive is ONE instanced draw, whatever its number of bells. Each
 * instance is a tight bounding cone whose fragments integrate an analytic
 * emission field along the view ray, in the drive's own frame (nozzle plane
 * at z = 0, exhaust down -Z):
 *
 *   bell  one per nozzle, short and slim: the light standing inside the
 *         bell, the incandescent root, the standing shock train (lozenges
 *         strung on the axis, the oblique shocks crossing between them) and
 *         the bell's own blue sheath.
 *   body  one per cluster, wide and long: the exhausts of all the bells
 *         merged into a single column. It fades in where the bells' sheaths
 *         meet, so the nozzles stay distinct and the plume downstream is one
 *         thing. Drawing the wide, dim part once instead of once per bell is
 *         also what keeps the overdraw of an eight-bell drive down.
 *
 * The smooth layers are Gaussian tubes: a ray through one has a closed-form
 * line integral (erf), so there is no ray-march and no banding. The chord is
 * cut into a few sub-chords only to sample the axial decay along it. The
 * crisp parts (lozenges, shock lines, filaments) are evaluated once, where
 * the ray passes closest to the axis; they fade out toward an end-on view,
 * where that point means nothing, and the light inside the bells and the
 * glare on the nozzle plane take over. Intensities are side-on centreline
 * radiance in scene HDR units (bloom starts at 1.3).
 *
 * The exhaust leaves at 10,256 km/s, so to the eye the plume is a rigid
 * lance down the thrust axis: it swings with the hull (no sweep, no lag) and
 * its length and brightness follow the throttle the engine produced this
 * instant. What reads as speed is texture: filaments long along the axis,
 * scrolling several plume lengths per second on the wall clock (FLOW_RATE: a
 * feature moves about its own length per frame, so none can be followed),
 * over shock cells that stand still. Beyond the flame the plume continues as
 * the spear (render/DriveJet.js); render/PlumeProfile.js states how the two
 * add up to one field.
 *
 * Wall-clock time only scrolls the filaments; length, width, colour, the
 * ignition flash and its pressure ring, the afterglow and the dying-drive
 * cough are functions of the throttle and of battle time.
 */

/** Shock cells aft of the nozzle after which the standing train is gone: past it the plume only fades. */
export const TORCH_CORE_CELLS = 5.5;
/** Where the first shock stands, in cells. */
const FIRST_SHOCK = 0.62;
/** e-folding lengths of core, sheath and halo, in cells. */
const DECAY = [1.3, 2.3, 2.8];
/** Gaussian radii of the three layers at the lip and their growth per cell, in column radii. */
const WIDTH0 = [0.34, 0.56, 0.62];
const WIDTH1 = [0.05, 0.17, 0.30];
const v3 = (a) => `vec3(${a.map(x => x.toFixed(4)).join(', ')})`;

const vertexShader = /* glsl */`
  attribute vec4 aGeo;     // column centre x, y; column radius at the lip; length
  attribute vec4 aGas;     // bounding cone radius at the lip, its slope; shock cell; onset
  attribute vec4 aLight;   // core, sheath, halo; light inside the bell
  attribute vec4 aState;   // shock strength, sickness, pressure ring phase, seed
  uniform float uPixelWorld;
  varying vec3 vPos;
  varying vec3 vCam;
  varying vec4 vCone;      // bounding cone radius, slope, length; camera inside
  varying vec4 vGas;       // column radius, shock cell, onset, seed
  varying vec4 vLight;
  varying vec3 vState;
  #include <common>
  #include <logdepthbuf_pars_vertex>

  void main() {
    // Three supplies the inverse transpose of the linear model-view
    // transform. A row vector undoes rotation and scale in one multiply.
    vCam = -modelViewMatrix[3].xyz * normalMatrix - vec3(aGeo.xy, 0.0);
    // Room for the pixel floor of the core and sheath at fleet range
    // (triangle inequality: covers every point of the cone)
    float px = 2.4 * uPixelWorld;
    float R0 = aGas.x + px * length(vCam);
    float TB = aGas.y + px;
    float s = -position.z * aGeo.w;
    // 1.04: the twelve-sided proxy circumscribes the analytic cone
    vec3 lp = vec3(position.xy * (1.04 * (R0 + TB * s)), -s);
    vPos = lp;
    vGas = vec4(aGeo.z, aGas.zw, aState.w);
    vLight = aLight;
    vState = aState.xyz;
    // Camera inside the cone: the front faces are behind it, so the back
    // faces carry the plume instead (see the fragment shader)
    float sc = -vCam.z;
    float margin = 0.3 + 0.3 * aGeo.z;
    float inside = (sc > -margin && sc < aGeo.w + margin
      && length(vCam.xy) < 1.04 * (R0 + TB * clamp(sc, 0.0, aGeo.w)) + margin) ? 1.0 : 0.0;
    vCone = vec4(R0, TB, aGeo.w, inside);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(lp + vec3(aGeo.xy, 0.0), 1.0);
    #include <logdepthbuf_vertex>
  }
`;

const fragmentShader = /* glsl */`
  uniform sampler2D uNoise;
  uniform vec2 uFlow;    // filament scroll phases (wall clock, wrapped on the CPU)
  uniform vec4 uStreak;  // filament scale across (x, y) and along (z, w), in column radii
  uniform int uSeg;      // sub-chords; also stands for the tier (2 = one noise fetch)
  uniform float uPixelWorld;
  uniform vec3 uCore;
  uniform vec3 uSheath;
  uniform vec3 uEdge;
  varying vec3 vPos;
  varying vec3 vCam;
  varying vec4 vCone;
  varying vec4 vGas;
  varying vec4 vLight;
  varying vec3 vState;
  #include <common>
  #include <logdepthbuf_pars_fragment>
  ${PLUME_RAY_GLSL}

  vec4 streakNoise(vec2 p, float lod) {
    #if __VERSION__ >= 300
      return textureLod(uNoise, p, lod);
    #else
      return texture2D(uNoise, p, -8.0);
    #endif
  }
  // Abramowitz-Stegun 7.1.27, |error| < 5e-4, no exp; three layers at once
  vec3 erfa(vec3 x) {
    vec3 a = abs(x);
    vec3 d = 1.0 + a * (0.278393 + a * (0.230389 + a * (0.000972 + a * 0.078108)));
    d *= d; d *= d;
    return sign(x) * (1.0 - 1.0 / d);
  }

  void main() {
    // Convex cone: exactly one face per pixel - front faces from outside,
    // back faces once the camera is inside the plume
    if (gl_FrontFacing == (vCone.w > 0.5)) discard;
    #include <logdepthbuf_fragment>

    vec3 ro = vCam;
    vec3 toFrag = vPos - ro;
    float reach = max(length(toFrag), 1e-9);
    vec3 rd = toFrag / reach;
    float t0, t1;
    plumeChord(ro, rd, vCone.x, vCone.y, vCone.z, t0, t1);
    plumeDepth(t0, reach);

    float m = vGas.x, lam = vGas.y, seed = vGas.w, len = vCone.z;
    float dd = max(dot(rd.xy, rd.xy), 1e-6);
    float sinT = sqrt(dd);
    float tc = -dot(ro.xy, rd.xy) / dd;          // closest approach to the axis
    vec2 qc = ro.xy + rd.xy * tc;
    float d2 = dot(qc, qc);
    float tm = clamp(tc, t0, t1);
    float sm = max(-(ro.z + rd.z * tm), 0.0);
    vec2 qm = ro.xy + rd.xy * tm;
    float rm = length(qm);
    float px = uPixelWorld * max(tm, 0.01);
    float xm = sm / lam;

    // Filaments: ridges of two noise octaves, long in the flow direction and
    // narrow across it, scrolling aft at incommensurate rates. Across the
    // plume they follow the signed distance from the axis, so toward an
    // end-on view they converge on the vanishing point like the plume does.
    float lat = dot(qm, vec2(-rd.y, rd.x)) / sinT;
    float lod = clamp(log2(max(px * 90.0 / m, 1.0)), 0.0, 7.0);
    vec4 nA = streakNoise(vec2(lat / (m * uStreak.x) + seed, sm / (m * uStreak.z) - uFlow.x), lod);
    float n1 = nA.r;
    float n2 = uSeg > 2 ? streakNoise(vec2(lat / (m * uStreak.y) + seed * 1.7 + 0.37, sm / (m * uStreak.w) - uFlow.y), lod).g : nA.g;
    float ra = 1.0 - abs(2.0 * n1 - 1.0), rb = 1.0 - abs(2.0 * n2 - 1.0);
    float fil = ra * ra * ra * 0.9 + rb * rb * rb * rb * 1.1;
    float rough = smoothstep(0.1, 1.6, xm);
    float ragged = 1.0 + (n1 + n2 - 1.0) * 0.7 * rough;   // the edge of the column is not a ruled line

    // Smooth layers: closed-form Gaussian columns over a few sub-chords
    vec3 sum = vec3(0.0);
    float dt = (t1 - t0) / float(uSeg);
    for (int i = 0; i < 4; i++) {
      if (i >= uSeg) break;
      float a = t0 + dt * float(i), b = a + dt;
      float te = clamp(tc, a, b);
      float s = max(-(ro.z + rd.z * te), 0.0);
      float x = s / lam;
      vec3 w = m * (${v3(WIDTH0)} + ${v3(WIDTH1)} * x);
      w.yz *= ragged;
      w = max(w, px * vec3(0.7, 1.0, 1.2));
      vec3 k = sinT / w;
      float env = smoothstep(0.0, vGas.z, s) * (1.0 - smoothstep(0.4, 1.0, s / len));
      // a lens standing in the exhaust sees the ship, not a veil of the gas around it
      float near = te * max(sinT, 0.3) / (2.6 * w.z);
      env *= 1.0 - exp(-near * near);
      sum += env * exp(-x / ${v3(DECAY)} - d2 / (w * w)) * (erfa((b - tc) * k) - erfa((a - tc) * k));
    }
    // An oblique view of a long plume is deeper, but must not whiten the
    // whole body; straight down the axis the wide layers are a haze.
    sum *= 0.5 / sinT * sqrt(max(sinT, 0.2));
    sum.yz *= mix(0.14, 1.0, smoothstep(0.05, 0.6, sinT));
    vec3 I = vLight.xyz * sum;

    // (the merged body starts where the bells' own light has cooled)
    float glow = vLight.w;
    float cool = 1.0 - (glow > 0.0 ? 0.8 : 0.12) * exp(-1.5 * xm);
    vec3 col = mix(uCore, uSheath * 1.2, cool) * (I.x * mix(1.0, 0.55 + 0.75 * fil, rough));
    col += mix(uSheath, uEdge, 0.6 * smoothstep(0.4, 5.0, xm)) * (I.y * mix(1.0, 0.22 + 1.35 * fil, 0.9 * rough));
    col += uEdge * (I.z * mix(1.0, 0.3 + 1.4 * n2, rough));

    // The standing shock train: bright lozenges strung on the axis, each
    // with a hard upstream edge and a decaying wake, and the oblique shocks
    // that cross at every one of them
    float side = smoothstep(0.08, 0.35, sinT) * step(t0, tc) * step(tc, t1);
    // (a shock streaming past the lens would only be a white slab)
    float strung = vState.x * side * smoothstep(4.0, 15.0, tm * sinT / m);
    if (strung > 0.004) {
      float c = fract(xm - ${FIRST_SHOCK.toFixed(3)});
      float mid = 1.0 - abs(2.0 * c - 1.0);              // 0 at a shock, 1 halfway to the next
      float train = strung * exp(-0.42 * xm) * (1.0 - smoothstep(${(TORCH_CORE_CELLS - 1.5).toFixed(2)}, ${TORCH_CORE_CELLS.toFixed(2)}, xm));
      float knot = max(exp(-4.2 * c), smoothstep(0.88, 1.0, c));
      float rl = max(m * (0.10 + 0.52 * (1.0 - mid)), 0.9 * px);
      float h = max(1.0 - rm * rm / (rl * rl), 0.0);
      float bow = mid * (2.0 - mid);                     // the oblique shock bulges between two crossings
      float e = (rm - 0.8 * m * bow) / (0.09 * m + 0.8 * px);
      float flick = 0.86 + 0.28 * n2;                    // the plasma shivers, the shocks stand still
      col += mix(uCore, uSheath * 1.1, 0.16 * xm) * (train * knot * h * sqrt(max(h, 0.0)) * flick);
      col += mix(uSheath, vec3(0.7, 0.9, 1.0), 0.45) * (0.15 * train * exp(-e * e) * (1.2 - 0.8 * mid) * (0.3 + 0.7 * fil));
    }

    // Light at and inside the bell
    if (glow > 0.0) {
      // The incandescent root: a column the width of the mouth that runs on
      // up into the throat, narrowing with the bell. Rays that pass its
      // axis inside the bell only see it through the open mouth.
      float su = -(ro.z + rd.z * tc) / m;
      vec2 qp = ro.xy - rd.xy * (ro.z / (abs(rd.z) > 1e-4 ? rd.z : 1e-4));
      float open = su > 0.0 ? step(tc, t1) : step(-2.0, su) * step(0.0, rd.z) * (1.0 - smoothstep(0.86, 1.0, length(qp) / m));
      float h = clamp(1.0 - d2 / (m * m * max(0.86 + 0.36 * min(su, 0.0), 0.1)), 0.0, 1.0);
      float sideOn = smoothstep(0.08, 0.35, sinT) * step(t0, tc);
      // Without a plume (cutoff, pilot light) only a cooling haze is left.
      float lit = step(1e-4, vLight.x);
      col += mix(uCore, uSheath, 0.75 * (1.0 - h)) * (glow * lit * h * sqrt(max(h, 0.0)) * exp(-4.0 * max(su, 0.0) * m / lam) * open * sideOn);
      // Looking up the bell: three depths of the gas filling it, brighter
      // and narrower toward the throat, with real parallax between them.
      // The hull's own liner glows behind this, and adds to it.
      if (rd.z > 0.03 && ro.z < 0.0) {
        vec2 q0 = ro.xy - rd.xy * (ro.z / rd.z), g = rd.xy * (m / rd.z);
        vec2 q1 = q0 + 0.35 * g, q2 = q0 + g, q3 = q0 + 1.7 * g;
        float lip = 1.0 - smoothstep(0.88, 1.03, length(q0) / m);
        vec3 e = exp(-vec3(dot(q1, q1), dot(q2, q2), dot(q3, q3)) / (m * m) * vec3(1.9, 4.2, 14.0));
        col += lip * glow * (mix(uEdge, uSheath, 0.4 + 0.6 * lit) * 0.55 * e.x + mix(uSheath, uCore, 0.5 * lit) * 0.6 * e.y + mix(uSheath, uCore, 0.35 + 0.65 * lit) * 1.2 * e.z);
      }
    }

    // Straight up the exhaust: a glare on the nozzle plane, with a ring and
    // rays (noise around a circle: no seam, no atan)
    float axis = smoothstep(0.965, 0.999, rd.z) * step(ro.z, 0.0);
    if (axis > 0.0 && glow <= 0.0) {
      vec2 q0 = ro.xy - rd.xy * (ro.z / rd.z);
      float r = length(q0) / m;
      vec2 n = q0 / (m * max(r, 1e-3));
      float ray = streakNoise(n * 0.55 + seed, 0.0).b * 0.65 + streakNoise(n * 1.3 - seed, 0.0).g * 0.35;
      ray = smoothstep(0.44, 0.66, ray);
      float ring = (r - 1.75) / (r < 1.75 ? 0.12 : 0.05);      // soft inside, crisp outside, like a lens
      col += axis * vLight.x * (uCore * (0.8 * exp(-1.6 * r * r) + 1.5 * ray * exp(-2.4 * r)) + uSheath * (3.2 * (0.25 + ray) * exp(-1.15 * r) + 0.35 * exp(-ring * ring)));
    }

    // Light-off: a thin pressure ring runs out and aft
    if (vState.z > 0.0) {
      float u = vState.z;
      float rz = abs(rd.z) > 0.02 ? rd.z : 0.02;
      float tr = -(ro.z + m * 0.9 * u) / rz;
      vec2 qr = ro.xy + rd.xy * tr;
      float e = (length(qr) - m * (1.0 + 0.85 * u)) / (m * 0.07 + 0.9 * px);
      col += step(0.0, tr) * mix(uCore, uSheath, 0.6) * (1.5 * exp(-1.5 * u - e * e) * min(1.0 / abs(rz), 3.0));
    }

    // Soft ceiling, by the brightest channel so the hue survives
    float lum = max(col.r, max(col.g, col.b));
    // A failing drive: contaminated, lopsided, burning orange
    if (vState.y > 0.0) {
      float lop = clamp(1.0 + vState.y * 1.3 * dot(qm, vec2(cos(seed * 6.28), sin(seed * 6.28))) / m, 0.15, 2.2);
      lum *= lop * mix(1.0, 0.45 + 1.1 * fil, vState.y);
      lum *= 1.0 - 0.35 * vState.y;
      col = mix(col * lop, lum * mix(vec3(1.0, 0.24, 0.03), vec3(1.0, 0.68, 0.36), clamp(0.4 * lum, 0.0, 1.0)), min(3.0 * vState.y, 1.0));
    }
    const float CAP = 4.0;
    col *= CAP * (1.0 - exp(-lum / CAP)) / max(lum, 1e-4);
    // the cone's own wall never shows: whatever is left of a layer dies there
    float edge = 1.0 - smoothstep(0.7, 1.0, rm / (vCone.x + vCone.y * sm));
    gl_FragColor = vec4(col * mix(1.0, edge, side), 1.0);
  }
`;

let _coneGeom = null;
/** Unit bounding cone, z 0 .. -1, capped; the vertex shader shapes it. */
function coneGeometry() {
  if (_coneGeom) return _coneGeom;
  const g = new THREE.CylinderGeometry(1, 1, 1, 12, 1, false);
  g.rotateX(Math.PI / 2);
  g.translate(0, 0, -0.5);
  _coneGeom = g;
  return g;
}

// Shared by every torch: noise, sub-chord count (tier)
const shared = {
  uNoise: { value: null },
  uSeg: { value: 4 }
};
/** Sub-chords per `plumeDetail`: the same plume, sampled more or less finely. */
const SEGMENTS = [2, 3, 4];

const coughHash = (k) => { const x = Math.sin(k * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); };

/** Grid (battle s) of a failing drive's dropouts, and the share of each step spent switching. */
export const COUGH_STEP_S = 0.09;
export const COUGH_EDGE = 0.3;

/**
 * Failing-drive cough 0..1 at battle time t: seeded dropouts on a fast
 * grid (COUGH_STEP_S), each switched in the first COUGH_EDGE of its step -
 * a torch that stutters, since a 10,000 km/s jet cannot fade slowly - so a
 * sputtering torch is a pure function of the timeline. 1 = the plume all
 * but cuts out.
 */
export function torchCough(t) {
  const u = t / COUGH_STEP_S, k = Math.floor(u), f = Math.min(1, (u - k) / COUGH_EDGE);
  const level = (i) => { const h = coughHash(i); return h > 0.55 ? (h - 0.55) / 0.45 : 0.15 * h; };
  const s = f * f * (3 - 2 * f);
  return level(k - 1) + (level(k) - level(k - 1)) * s;
}

const smooth01 = (x) => { const c = Math.max(0, Math.min(1, x)); return c * c * (3 - 2 * c); };
/** The shader's radiance ceiling per column (max channel, scene HDR). */
export const TORCH_CAP = 4.0;

/** Side-on centreline radiance of one column (a bell or the merged body) `s` kit units aft: the shader's axial profile. */
function columnCentreline(s, c) {
  if (!(c.len > 0) || s < 0 || s > c.len) return 0;
  const x = s / c.lam;
  const env = smooth01(s / c.onset) * (1 - smooth01((s / c.len - 0.4) / 0.6));
  let lum = 0;
  for (let i = 0; i < 3; i++) lum += c.I[i] * env * Math.exp(-x / DECAY[i]);
  if (c.shocks > 0) {
    const y = x - FIRST_SHOCK, f = y - Math.floor(y), mid = 1 - Math.abs(2 * f - 1);
    const train = c.shocks * Math.exp(-0.42 * x) * (1 - smooth01((x - (TORCH_CORE_CELLS - 1.5)) / 1.5));
    const e = 0.8 * mid * (2 - mid) / 0.09;
    lum += train * Math.max(Math.exp(-4.2 * f), smooth01((f - 0.88) / 0.12)) + 0.15 * train * Math.exp(-e * e) * (1.2 - 0.8 * mid);
  }
  lum += c.glow * Math.exp(-4 * x);
  return TORCH_CAP * (1 - Math.exp(-lum / TORCH_CAP));
}

/**
 * Side-on centreline radiance (max channel, scene HDR, after the ceiling)
 * of ONE bell `s` kit units aft of its nozzle plane, without the filaments:
 * the JS twin of the fragment shader's axial profile. `p` is a torch's
 * current profile (torch.profile()). Used by tests/plume.test.js to check
 * that torch + spear is one continuous field.
 */
export function torchCentreline(s, p) { return columnCentreline(s, p); }

/** The same for the merged body of the drive the torch belongs to (0 for a single nozzle). */
export function torchBodyCentreline(s, p) { return p.body ? columnCentreline(s, p.body) : 0; }

/** End of the shock train (kit units aft of the nozzle) of a torch profile: past it the plume only fades. */
export function torchCoreEnd(p) { return TORCH_CORE_CELLS * p.lam; }

/**
 * Side-on centreline radiance at full throttle for ONE nozzle (scene HDR
 * units; bloom threshold ~1.3): `core`, `sheath`, `halo` layers, `flare`
 * the incandescent root and the light in the bell, `shocks` the first
 * standing shock. Only the root and the shocks cross the bloom threshold -
 * the body of the plume stays a visible blue gradient.
 */
export const TORCH_LEVELS = { core: 1.35, sheath: 0.5, halo: 0.12, flare: 2.8, shocks: 2.8 };
/** The merged body of a cluster, whatever its size. */
export const BODY_LEVELS = { core: 0.46, sheath: 0.54, halo: 0.13 };

/**
 * Per-nozzle level scale for a drive of `cluster` bells: along a typical
 * view ray about n^0.3 cores and n^0.6 of the tight sheaths overlap, so the
 * cluster as a whole keeps the look of one drive instead of summing to white.
 */
export function clusterLevels(cluster = 1) {
  const n = Math.max(1, cluster);
  return { core: Math.pow(n, -0.3), wide: Math.pow(n, -0.6) };
}

/**
 * Plume shape at a throttle 0..1: an idle torch is a short violet flicker,
 * full burn a long white-cored lance. `cell` is the shock spacing: the
 * train stretches with the pressure, so the throttle can be read off it.
 */
export function plumeShape(thrust) {
  const th = Math.pow(Math.max(0, Math.min(1, thrust)), 0.85);
  return {
    length: 0.14 + 0.86 * th,
    width: 0.72 + 0.28 * th,
    core: 0.22 + 0.78 * th,
    wide: 0.28 + 0.72 * th,
    cell: 0.38 + 0.62 * th
  };
}

/** Ignition flash: a throttle step this large (0..1) saturates it; it dies away in IGNITION_S battle seconds. */
export const IGNITION_STEP = 0.5;
export const IGNITION_S = 0.22;
/** Ignition: throat flare, core and shock knots flare up by 1 + these at the step. */
export const IGNITION_FLARE = 1.8;
export const IGNITION_CORE = 0.55;
export const IGNITION_KNOTS = 1.2;

/**
 * Light-off flash 0..1 `age` battle seconds after the throttle stepped from
 * `from` to `to` (Interpolator: the recorded throttle is piecewise
 * constant, the engine's own 1 s tick). The whole plume is at its new
 * length on the step itself; this only flares the throat and the shock
 * knots for a blink. A cutoff is instant and dark: no transient. Pure.
 */
export function plumeIgnition(from, to, age) {
  if (!(age >= 0) || !(to > from)) return 0;
  return Math.min(1, (to - from) / IGNITION_STEP) * Math.exp(-age / IGNITION_S);
}

/** Extra core/sheath level of a dying drive at full sputter (x 1 + this), at low throttle: a failing drive never outshines a sound one. */
export const DYING_GASP = 1.6;

/**
 * One bell of a damaged drive (recorded `mount_damaged`, kind engine):
 * some bells are dark, the rest burn harder and rough to make up the thrust
 * the ship still has. Which bells die is seeded per ship, and a bell that is
 * dark at one damage level stays dark at every higher one. Pure.
 *
 * @param {number} health  engine health 0-100 (100 = intact)
 * @param {number} i       bell index, @param {number} n bells in the drive
 * @param {number} seed    per-ship seed
 * @returns out {level, sputter}: thrust multiplier (0 = dark) and cough 0..1
 */
export function damagedNozzle(health, i, n, seed, out = { level: 1, sputter: 0 }) {
  const dmg = Math.max(0, Math.min(1, 1 - health / 100));
  out.level = 1; out.sputter = 0;
  if (dmg <= 0 || n <= 0) return out;
  const dead = health <= 0 ? n : Math.min(n - 1, Math.round(dmg * n * 0.85));
  // rank of this bell in the seeded death order
  const h = (k) => coughHash(seed * 0.001 + k * 7.31);
  let rank = 0;
  for (let k = 0; k < n; k++) if (h(k) < h(i) || (h(k) === h(i) && k < i)) rank++;
  if (rank < dead) { out.level = 0; return out; }
  out.level = Math.min(1.35, n / (n - dead));
  out.sputter = Math.min(0.85, 0.25 + 0.7 * dmg + 0.2 * h(i + 31));
  return out;
}

/** Afterglow in the bell when the drive is cut: e-folding time (battle s). */
export const AFTERGLOW_S = 0.24;
/** A living ship's idle drive keeps a pilot light in the throat (units of the flare). */
export const PILOT_LEVEL = 0.1;

/**
 * Plasma left standing in the bell 0..1, `age` battle seconds after the
 * throttle went from `from` to `to`. The plume itself is gone on the step;
 * only the light inside the bell dies away. Pure.
 */
export function plumeAfterglow(from, to, age) {
  if (!(age >= 0) || !(from > to) || !(to < 0.015)) return 0;
  return Math.sqrt(Math.min(1, from)) * Math.exp(-age / AFTERGLOW_S);
}

/** Filament scroll (texture tiles per wall-clock second) and scale (column radii) by tint. */
export const FLOW_RATE = { fusion: [4.3, 7.1], chemical: [0.4, 0.7] };
const STREAK = { fusion: [5.2, 3.1, 58, 37], chemical: [7, 5, 44, 44 / 2.1] };

/** Filament phases at wall-clock time `time` (wrapped, so float precision never degrades). */
export function flowPhase(time, rate, out = [0, 0]) {
  const a = (time * rate[0]) % 1, b = (time * rate[1]) % 1;
  out[0] = a < 0 ? a + 1 : a; out[1] = b < 0 ? b + 1 : b;
  return out;
}
const _flow = [0, 0];

/** The instanced draw all the bells of one drive share, plus the merged body in the last slot. */
class DriveDraw {
  constructor(bells, material) {
    const cone = coneGeometry();
    const g = new THREE.InstancedBufferGeometry();
    g.index = cone.index;
    g.setAttribute('position', cone.attributes.position);
    this.bells = bells;
    this.count = bells + (bells > 1 ? 1 : 0);
    for (const name of ['aGeo', 'aGas', 'aLight', 'aState']) {
      this[name] = new THREE.InstancedBufferAttribute(new Float32Array(this.count * 4), 4);
      this[name].setUsage(THREE.DynamicDrawUsage);
      g.setAttribute(name, this[name]);
    }
    g.instanceCount = this.count;
    this.material = material;
    this.torches = [];
    this.mesh = new THREE.Mesh(g, material);
    this.mesh.name = 'drivePlume';
    // The vertex shader places and stretches the shared cylinder
    this.mesh.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, -0.5), 1);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 20;
    // Sub-chord count follows the graphics tier (read-only use of Quality.js)
    this.mesh.onBeforeRender = (renderer) => {
      const seg = SEGMENTS[getGraphicsSettings(renderer).preset.plumeDetail] ?? 4;
      if (shared.uSeg.value !== seg) shared.uSeg.value = seg;
    };
  }

  /** Column `c` into slot i; a dark one collapses to a point and shades nothing. */
  write(i, x, y, c) {
    const k = i * 4, lit = c.len > 0;
    const { aGeo, aGas, aLight, aState } = this;
    aGeo.array[k] = x; aGeo.array[k + 1] = y; aGeo.array[k + 2] = c.r; aGeo.array[k + 3] = lit ? c.len : 0;
    aGas.array[k] = lit ? c.R0 : 0; aGas.array[k + 1] = lit ? c.slope : 0; aGas.array[k + 2] = c.lam; aGas.array[k + 3] = c.onset;
    aLight.array[k] = c.I[0]; aLight.array[k + 1] = c.I[1]; aLight.array[k + 2] = c.I[2]; aLight.array[k + 3] = c.glow;
    aState.array[k] = c.shocks; aState.array[k + 1] = c.sick; aState.array[k + 2] = c.ring; aState.array[k + 3] = c.seed;
    aGeo.needsUpdate = aGas.needsUpdate = aLight.needsUpdate = aState.needsUpdate = true;
  }
}

const newColumn = (r, seed) => ({ r, seed, len: 0, R0: 0, slope: 0, lam: 1, onset: 0.1, I: [0, 0, 0], glow: 0, shocks: 0, sick: 0, ring: 0 });

/** An unlit column: nothing of the last burn stays behind, so a scrub back to a dark drive finds the same state. */
function dark(c, r) {
  c.r = r;
  c.len = c.R0 = c.slope = c.glow = c.shocks = c.sick = c.ring = 0;
  c.I[0] = c.I[1] = c.I[2] = 0;
  c.lam = 1; c.onset = 0.1;
}

/** Bounding cone of a lit column: 2.1 halo radii at the far end, the lip (and the pressure ring) at the near one. */
function bound(c) {
  const x = c.len / c.lam;
  const far = 2.1 * c.r * (WIDTH0[2] + WIDTH1[2] * x);
  c.R0 = c.r * (1.06 + (c.ring > 0 ? 0.85 * c.ring + 0.25 : 0));
  c.slope = Math.max(0.02, (Math.max(far, c.R0) - c.R0) / c.len);
}

/**
 * @param {Object} opts
 *   radius    - characteristic plasma radius (kit units)
 *   mouth     - clear radius inside the bell lip (kit units)
 *   length    - nominal plume length at 100% thrust
 *   light     - optional THREE.PointLight (budgeted by the caller)
 *   tint      - 'fusion' (white/blue) | 'chemical' (white/orange, vents)
 *   intensity - overall level scale
 *   cluster   - number of bells in the drive this nozzle belongs to
 *   host      - the first torch of the same drive: this bell joins its draw
 */
export function createTorch({ radius, mouth = radius * 0.75, length, light = null, tint = 'fusion', intensity = 1, cluster = 1, phase: cellPhase = null, driveR = null, lightOffset = null, host = null }) {
  const group = new THREE.Group();
  const fusion = tint === 'fusion';
  const I = intensity;
  const k = clusterLevels(cluster);
  const effDriveR = driveR ?? (radius * Math.sqrt(Math.max(1, cluster)));
  // Where the plume ends. The bright stretch is its first quarter; the rest
  // is the body thinning out, so the falloff lands inside a hull-framing shot
  const reach = length * (fusion ? 0.62 : 1.0);
  const levels = {
    core: TORCH_LEVELS.core * I * k.core,
    sheath: TORCH_LEVELS.sheath * I * k.wide,
    halo: TORCH_LEVELS.halo * I * k.wide,
    flare: TORCH_LEVELS.flare * Math.min(1, I) * k.core,
    shocks: TORCH_LEVELS.shocks * I * k.core * (fusion ? 1 : 0.35)
  };
  // Shock spacing at full burn: about six mouth radii, on small hulls less,
  // so that the whole train stands within the plume
  const cell = Math.min(6.2 * mouth, reach / (cluster > 1 ? 9 : 7)) * (0.97 + 0.06 * (cellPhase ?? 0.5));
  const seed = ((cellPhase ?? 0.5) * 7.13 + mouth) % 1;
  const column = newColumn(mouth, seed);

  let draw = host?.draw ?? null;
  if (!draw) {
    shared.uNoise.value = getNoiseTexture();
    draw = new DriveDraw(Math.max(1, cluster), new THREE.ShaderMaterial({
      uniforms: {
        uNoise: shared.uNoise,
        uFlow: { value: new THREE.Vector2() },
        uStreak: { value: new THREE.Vector4(...STREAK[fusion ? 'fusion' : 'chemical']) },
        uSeg: shared.uSeg,
        uPixelWorld: Ribbon.pixelWorld,
        uCore: { value: new THREE.Color(...(fusion ? [0.86, 0.94, 1.0] : [1.0, 0.94, 0.82])) },
        uSheath: { value: new THREE.Color(...(fusion ? [0.045, 0.29, 1.0] : [1.0, 0.52, 0.18])) },
        uEdge: { value: new THREE.Color(...(fusion ? [0.30, 0.12, 1.0] : [0.8, 0.24, 0.1])) }
      },
      vertexShader,
      fragmentShader,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      blending: THREE.CustomBlending,
      blendSrc: THREE.OneFactor,
      blendDst: THREE.OneFactor,
      blendEquation: THREE.AddEquation
    }));
    // One pass for both faces: the shader keeps exactly one of them
    draw.material.forceSinglePass = true;
    group.add(draw.mesh);
    draw.home = group;
    draw.body = cluster > 1 ? newColumn(mouth, 0.41) : null;
    draw.bodyReach = reach;
  }
  const slot = draw.torches.length;
  const u = draw.material.uniforms;

  const _wp = new THREE.Vector3();
  const _side = new THREE.Vector3();
  const lightReach = light ? light.distance : 0;   // kit units, as borrowed
  const flowRate = FLOW_RATE[fusion ? 'fusion' : 'chemical'];
  let lightK = 0;

  const torch = {
    group,
    light,
    levels,
    draw,
    mouth,
    lit: false,
    thrust: 0, level: 0, sick: 0, surge: 0,   // what this bell feeds into the merged body
    column,
    /**
     * Bound the drive's draw for culling, once its bells are updated.
     * `shipDistance` is in the same kit units as the nozzle. With the camera
     * position, the ship's stern light also moves to the camera's side.
     */
    fitBounds(shipDistance, camera = null) {
      if (!group.visible) return;
      if (light && camera && light.intensity > 0) torch.placeLight(camera);
      if (draw.home !== group) return;
      let len = 0, wide = 0;
      const each = (c, off) => {
        if (!(c.len > 0)) return;
        len = Math.max(len, c.len);
        wide = Math.max(wide, off + 1.04 * (c.R0 + c.slope * c.len));
      };
      for (const t of draw.torches) each(t.column, Math.hypot(t.group.position.x - group.position.x, t.group.position.y - group.position.y));
      if (draw.body) each(draw.body, draw.bodyOffset || 0);
      // Triangle inequality bounds length(vCam - (0,0,z)) even with the
      // ship offscreen, the camera in the plume or the pixel floor dominant.
      const pad = 2.6 * u.uPixelWorld.value * (shipDistance + group.position.length() + wide + len);
      const s = draw.mesh.boundingSphere;
      s.center.set(0, 0, -0.5 * len);
      s.radius = Math.hypot(0.5 * len + 0.1, wide + pad);
      draw.mesh.frustumCulled = true;
    },
    /** How badly the drive burns, 0 (sound) .. 1: render/DriveJet.js tints the spear with it. */
    get driveSick() { return (draw.body ?? column).sick; },
    /** This frame's axial profile, in the torch's kit units (torchCentreline). */
    profile() {
      const c = column, b = draw.body;
      const own = torch.lit ? c.len : 0, merged = b ? b.len : 0;
      return { ...c, I: [...c.I], len: own, reach: Math.max(own, merged), r0: radius, flare: c.glow,
        body: merged > 0 ? { ...b, I: [...b.I] } : null };
    },
    /**
     * @param {number} thrust       0..1: the throttle the engine produces at
     *                              this battle time (a step, not eased)
     * @param {number} time         wall-clock seconds: filament scroll only
     * @param {number} sputter      0..1 extra flicker (dying drives)
     * @param {number} sputterTime  battle seconds driving the sputter, so a
     *                              paused or scrubbed frame always shows the
     *                              same cough (falls back to `time`)
     * @param {number} surge        0..1 ignition flash (plumeIgnition)
     * @param {number} ember        0..1 light left in a dark bell: the
     *                              afterglow of a cutoff or the pilot light
     */
    update(thrust, time, sputter = 0, sputterTime = undefined, surge = 0, ember = 0) {
      const burning = thrust >= 0.015;
      const sg = burning ? Math.max(0, Math.min(1, surge || 0)) : 0;
      const c = column;
      torch.lit = burning;
      torch.thrust = burning ? thrust : 0;
      torch.level = torch.sick = 0;
      torch.surge = sg;
      if (burning) {
        // Steady: a healthy torch has no slow variation. A failing drive
        // burns rough and over-rich between its dropouts, so a hulk limping
        // at a few percent throttle still shows its torch stuttering
        let level = 1, gasp = 1;
        if (sputter > 0) {
          level = 1 - sputter * 0.75 * torchCough((sputterTime ?? time) + 0.37 * slot);
          gasp = 1 + DYING_GASP * sputter * (1 - Math.min(1, thrust));
        }
        const shape = plumeShape(thrust);
        // The cells snap out from the throat to their stations
        c.lam = cell * shape.cell * (1 - 0.4 * sg);
        c.len = Math.min(reach, (TORCH_CORE_CELLS + 1.2) * cell * shape.cell) * (0.85 + 0.15 * level);
        c.r = mouth * (0.86 + 0.14 * shape.width);
        c.onset = 0.35 * mouth;
        const wide = shape.wide * level * gasp;
        c.I[0] = levels.core * shape.core * level * gasp * (1 + IGNITION_CORE * sg);
        c.I[1] = levels.sheath * wide;
        c.I[2] = levels.halo * wide;
        c.shocks = levels.shocks * shape.core * level * gasp * (1 + IGNITION_KNOTS * sg);
        c.glow = levels.flare * (0.25 + 0.75 * Math.min(1, thrust * 1.3 * gasp * gasp)) * level * (1 + IGNITION_FLARE * sg);
        torch.level = shape.wide * level * gasp;
        torch.sick = c.sick = sputter > 0 ? Math.min(1, 1.25 * sputter) : 0;
        c.ring = cluster > 1 ? 0 : ringPhase(sg);
      } else if (ember > 0.02) {
        // only the light inside the bell
        c.lam = 1.2 * mouth; c.len = 2 * mouth; c.r = mouth; c.onset = 0.35 * mouth;
        c.I[0] = c.I[1] = c.I[2] = c.shocks = c.sick = c.ring = 0;
        c.glow = levels.flare * Math.min(1, ember);
      } else dark(c, mouth);
      const shown = c.len > 0;
      if (shown) {
        bound(c);
        flowPhase(time, flowRate, _flow);
        u.uFlow.value.set(_flow[0], _flow[1]);
      }
      const at = group.position, home = draw.home.position;
      if (shown || group.visible || draw.home.visible) draw.write(slot, at.x - home.x, at.y - home.y, c);
      group.visible = shown;
      if (draw.body) mergeBody(draw, home);
      // The first bell carries the draw: it stays up while any bell is lit
      if (draw.torches.some(t => t.column.len > 0)) draw.home.visible = true;
      else if (draw.home !== group) draw.home.visible = false;

      if (light) {
        if (!burning) light.intensity = 0;
        else {
          // A pool light lives in world space: carry the hull's draw scale
          // (render/Scale.js) into its offset, reach and - inverse-square -
          // its intensity, scaled by the drive ring radius^2 so a dreadnought's
          // 8-bell cluster casts the same plasma bounce on its stern as a corvette.
          group.updateWorldMatrix(true, false);
          const e = group.matrixWorld.elements;
          lightK = Math.hypot(e[8], e[9], e[10]);
          _side.set(0, 0, 0);
          setLight();
          if (lightReach > 0) light.distance = lightReach * lightK;
          const shape = plumeShape(thrust);
          const cough = sputter > 0 ? 1 - sputter * 0.75 * torchCough(sputterTime ?? time) : 1;
          light.intensity = (0.2 + 0.8 * shape.wide) * LIGHT_LEVEL * effDriveR * effDriveR * I * cough * (1 + 0.8 * sg) * lightK * lightK;
        }
      }
    },
    /**
     * Rim light. One light on the drive axis can never reach the flanks (it
     * lies behind the surfaces it should graze), so it stands beside the
     * plume, on the side the camera sees: the hull is edged by its own torch
     * from the bow as well. Pure function of the two positions.
     */
    placeLight(camera) {
      const e = group.matrixWorld.elements;
      const ax = e[8] / lightK, ay = e[9] / lightK, az = e[10] / lightK;
      _side.set(camera.x - e[12], camera.y - e[13], camera.z - e[14]);
      const along = _side.x * ax + _side.y * ay + _side.z * az;
      const dist = _side.length();
      _side.x -= along * ax; _side.y -= along * ay; _side.z -= along * az;
      // no side to prefer straight up or down the axis: ease back onto it
      const off = _side.length();
      const want = LIGHT_ASIDE * effDriveR * lightK * smooth01(off / Math.max(0.25 * dist, 1e-9));
      if (off > 1e-9) _side.multiplyScalar(want / off); else _side.set(0, 0, 0);
      setLight();
    },
    dispose() {
      if (draw.home !== group) return;   // the drive's draw goes with its first bell
      draw.material.dispose();           // (the cone and the noise are shared)
      draw.mesh.geometry.dispose();
    }
  };
  function setLight() {
    _wp.set(lightOffset ? lightOffset.x : 0, lightOffset ? lightOffset.y : 0, -Math.max(radius * 3.4, effDriveR * 1.45));
    light.position.copy(_wp.applyMatrix4(group.matrixWorld)).add(_side);
  }
  draw.torches.push(torch);
  return torch;
}

/** Stern light: level per (drive radius)^2, and how far beside the axis it stands (drive radii). */
const LIGHT_LEVEL = 170;
const LIGHT_ASIDE = 5;

/** The pressure ring's phase (0 = none): it leaves the lip at light-off and is spent after three flash times. */
function ringPhase(surge) {
  return surge > 0.045 ? 0.02 - Math.log(Math.min(1, surge)) : 0;
}

/** The merged body, from the bells as updated so far this frame (the last one leaves it complete). */
function mergeBody(draw, home) {
  const b = draw.body, all = draw.torches, n = all.length;
  if (draw.seen !== n) {
    // centre and radius of the cluster, once every bell sits on its seat
    let x = 0, y = 0;
    for (const t of all) { x += t.group.position.x / n; y += t.group.position.y / n; }
    draw.radius = 0;
    for (const t of all) draw.radius = Math.max(draw.radius, Math.hypot(t.group.position.x - x, t.group.position.y - y) + t.mouth);
    draw.cx = x; draw.cy = y; draw.seen = n;
    draw.bodyOffset = Math.hypot(x - home.x, y - home.y);
  }
  let level = 0, sick = 0, thrust = 0, surge = 0, lit = 0;   // (sickness of the bells that burn)
  for (const t of all) {
    level += t.level / n; sick += t.sick;
    if (t.lit) { thrust += t.thrust; lit++; }
    surge = Math.max(surge, t.surge);
  }
  if (lit === 0) dark(b, draw.radius);
  else {
    b.len = draw.bodyReach * plumeShape(thrust / lit).length;
    b.lam = 0.1 * b.len;
    b.r = draw.radius;
    b.onset = 2.6 * draw.radius;
    b.ring = ringPhase(surge);
    b.I[0] = BODY_LEVELS.core * level * level;
    b.I[1] = BODY_LEVELS.sheath * level;
    b.I[2] = BODY_LEVELS.halo * level;
    b.sick = sick / lit;
    bound(b);
  }
  draw.write(draw.bells, draw.cx - home.x, draw.cy - home.y, b);
}

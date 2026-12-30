import * as THREE from 'three';
import { getNoiseTexture } from './Textures.js';
import { getGraphicsSettings } from './Quality.js';
import { Ribbon } from './Trails.js';
import { PLUME_RAY_GLSL } from './PlumeProfile.js';

/**
 * Fusion torch exhaust in vacuum: 300 TW carried by under six kilograms of
 * plasma a second (58.56 MN at 10,256 km/s; a dreadnought's seven engines a
 * sixth more). White in the bell, blue-white
 * down the lance, electric blue and then violet where it thins out. Never
 * smoke, never orange (a failing drive excepted).
 *
 * There is NO shock train. Mach diamonds are an atmosphere squeezing a jet
 * back again and again; out here nothing pushes on the exhaust. It leaves the
 * magnetic nozzle as a beam, every particle flies on in a straight line, and
 * the column only widens and fades from the lip on. tests/torch.test.js pins
 * that: no second maximum anywhere along the axis.
 *
 * One drive is ONE instanced draw, whatever its number of bells. Each
 * instance is a tight bounding cone whose fragments integrate an analytic
 * emission field along the view ray, in the drive's own frame (nozzle plane
 * at z = 0, exhaust down -Z):
 *
 *   bell  one per nozzle, slim: the light standing inside the bell, the
 *         incandescent root, the white core and the bell's own blue sheath.
 *   body  one per cluster, wide and long: the exhausts of all the bells
 *         merged into a single lance. It fades in where the bells' sheaths
 *         meet, so the nozzles stay distinct and the plume downstream is one
 *         thing. Drawing the wide, dim part once instead of once per bell is
 *         also what keeps the overdraw of an eight-bell drive down.
 *
 * The layers are Gaussian tubes: a ray through one has a closed-form line
 * integral (erf), so there is no ray-march and no banding. The chord is cut
 * into a few sub-chords only to sample the axial fall along it. The filaments
 * (plasma still strung along the field lines it left on) are evaluated once,
 * where the ray passes closest to the axis; they fan out with the beam.
 * Toward an end-on view the light inside the bells and the glare on the
 * nozzle plane take over. Intensities are side-on centreline radiance in
 * scene HDR units (bloom starts at 1.3).
 *
 * To the eye the plume is a rigid lance down the thrust axis: it swings with
 * the hull (no sweep, no lag) and its length and brightness follow the
 * throttle the engine produced this instant. What reads as speed is texture:
 * filaments long along the axis, scrolling several plume lengths per second
 * on the wall clock (FLOW_RATE: a feature moves about its own length per
 * frame, so none can be followed). Beyond the flame the plume continues as
 * the spear (render/DriveJet.js); render/PlumeProfile.js states how the two
 * add up to one field.
 *
 * Wall-clock time only scrolls the filaments; length, width, colour, the
 * ignition flash, the afterglow and the dying-drive cough are functions of
 * the throttle and of battle time.
 */

/**
 * Side-on fall of core, sheath and halo: (1 + x)^-FALL, x in fall lengths aft
 * of the lip. A beam opening in straight lines thins as a power of the
 * distance, not exponentially: bright at the nozzle and a very long tail.
 */
export const FALL = [1.75, 1.4, 1.25];
/** Gaussian radii of the three layers at the lip and their growth per fall length, in column radii. */
const WIDTH0 = [0.34, 0.56, 0.62];
const WIDTH1 = [0.04, 0.11, 0.17];
const v3 = (a) => `vec3(${a.map(x => x.toFixed(4)).join(', ')})`;

const vertexShader = /* glsl */`
  attribute vec4 aGeo;     // column centre x, y; column radius at the lip; length
  attribute vec4 aGas;     // bounding cone radius at the lip, its slope; fall length; onset
  attribute vec4 aLight;   // core, sheath, halo; light inside the bell
  attribute vec4 aState;   // sickness, seed; lean of the beam (kit units sideways per unit aft)
  uniform float uPixelWorld;
  varying vec3 vPos;
  varying vec3 vCam;
  varying vec4 vCone;      // bounding cone radius, slope, length; camera inside
  varying vec4 vGas;       // column radius, fall length, onset, seed
  varying vec4 vLight;
  varying vec3 vSick;      // sickness; the side it spills to
  #include <common>
  #include <logdepthbuf_pars_vertex>

  void main() {
    // Three supplies the inverse transpose of the linear model-view
    // transform. A row vector undoes rotation and scale in one multiply.
    vCam = -modelViewMatrix[3].xyz * normalMatrix - vec3(aGeo.xy, 0.0);
    // The beam of a hurt bell leans. Sheared back upright here, once for the
    // camera and once for the cone, the rest never knows: rays stay rays.
    vCam.xy += aState.zw * vCam.z;
    // Room for the pixel floor of the core and sheath at fleet range
    // (triangle inequality: covers every point of the cone)
    float px = 2.4 * uPixelWorld;
    float R0 = aGas.x + px * length(vCam);
    float TB = aGas.y + px;
    float s = -position.z * aGeo.w;
    // 1.04: the twelve-sided proxy circumscribes the analytic cone
    vec3 lp = vec3(position.xy * (1.04 * (R0 + TB * s)), -s);
    vPos = lp;
    vGas = vec4(aGeo.z, aGas.zw, aState.y);
    vLight = aLight;
    vSick = vec3(aState.x, aState.zw / max(length(aState.zw), 1e-5));
    // Camera inside the cone: the front faces are behind it, so the back
    // faces carry the plume instead (see the fragment shader)
    float sc = -vCam.z;
    float margin = 0.3 + 0.3 * aGeo.z;
    float inside = (sc > -margin && sc < aGeo.w + margin
      && length(vCam.xy) < 1.04 * (R0 + TB * clamp(sc, 0.0, aGeo.w)) + margin) ? 1.0 : 0.0;
    vCone = vec4(R0, TB, aGeo.w, inside);
    gl_Position = projectionMatrix * modelViewMatrix * vec4(lp + vec3(aGeo.xy - aState.zw * lp.z, 0.0), 1.0);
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
  varying vec3 vSick;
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
    // plume they follow the signed distance from the axis in beam widths:
    // straight lines that fan out from the bell with the gas, and converge on
    // the vanishing point toward an end-on view.
    float lat = dot(qm, vec2(-rd.y, rd.x)) / (sinT * (1.0 + ${(WIDTH1[1] / WIDTH0[1]).toFixed(4)} * xm));
    float lod = clamp(log2(max(px * 90.0 / m, 1.0)), 0.0, 7.0);
    vec4 nA = streakNoise(vec2(lat / (m * uStreak.x) + seed, sm / (m * uStreak.z) - uFlow.x), lod);
    float n1 = nA.r;
    float n2 = uSeg > 2 ? streakNoise(vec2(lat / (m * uStreak.y) + seed * 1.7 + 0.37, sm / (m * uStreak.w) - uFlow.y), lod).g : nA.g;
    float ra = 1.0 - abs(2.0 * n1 - 1.0), rb = 1.0 - abs(2.0 * n2 - 1.0);
    float fil = ra * ra * ra * 0.9 + rb * rb * rb * rb * 1.1;
    float rough = smoothstep(0.1, 1.6, xm);
    float sick = vSick.x;
    float ragged = 1.0 + (n1 + n2 - 1.0) * (0.3 + 1.3 * sick) * rough;   // the edge of the column is not a ruled line
    // A hurt bell does not hold its beam together: broad strands, each in its
    // own place across the beam, with gaps between them that open aft
    vec4 strand = vec4(0.0);
    float torn = 1.0;
    if (sick > 0.0) {
      strand = streakNoise(vec2(lat / (m * 5.0) + seed * 5.3, sm / (m * 150.0) - uFlow.x), lod);
      torn = mix(1.0, 0.04 + 1.7 * smoothstep(0.43, 0.58, 0.6 * strand.r + 0.4 * strand.g), min(1.3 * sick, 1.0) * smoothstep(0.1, 1.2, xm));
    }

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
      sum += env * exp(-log(1.0 + x) * ${v3(FALL)} - d2 / (w * w)) * (erfa((b - tc) * k) - erfa((a - tc) * k));
    }
    // An oblique view of a long plume is deeper, but must not whiten the
    // whole body; straight down the axis the wide layers are a haze.
    sum *= 0.5 / sinT * sqrt(max(sinT, 0.2));
    sum.yz *= mix(0.14, 1.0, smoothstep(0.05, 0.6, sinT));
    sum *= torn;
    vec3 I = vLight.xyz * sum;

    // (the merged body starts where the bells' own light has cooled)
    float glow = vLight.w;
    float cool = 1.0 - (glow > 0.0 ? 0.8 : 0.12) * exp(-1.5 * xm);
    vec3 col = mix(uCore, uSheath * 1.2, cool) * (I.x * mix(1.0, 0.55 + 0.75 * fil, rough));
    col += mix(uSheath, uEdge, 0.6 * smoothstep(0.4, 5.0, xm)) * (I.y * mix(1.0, 0.22 + 1.35 * fil, 0.9 * rough));
    col += uEdge * (I.z * mix(1.0, 0.3 + 1.4 * n2, rough));

    // (the crisp parts need a point of closest approach inside the plume)
    float side = smoothstep(0.08, 0.35, sinT) * step(t0, tc) * step(tc, t1);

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

    // Soft ceiling, by the brightest channel so the hue survives
    float lum = max(col.r, max(col.g, col.b));
    // A hurt bell: heavier on the side it spills to, and there the beam licks
    // the wall and burns with the metal it boils off, orange among the blue
    if (sick > 0.0) {
      float off = dot(qm, vSick.yz) / (m * (1.0 + 0.2 * xm));
      float lop = clamp(1.0 + sick * 0.9 * off, 0.2, 2.0) * mix(1.0, 0.65 + 0.7 * fil, sick);
      // (a strand is dirty or it is not: half and half would be pink)
      float dirt = smoothstep(0.44, 0.60, 0.20 * sick + 0.26 * off * sick + 1.5 * (strand.b - 0.5) + 0.27) * min(3.0 * sick, 1.0);
      lum *= lop;
      col = mix(col * lop, lum * mix(vec3(1.0, 0.24, 0.03), vec3(1.0, 0.68, 0.36), clamp(0.4 * lum, 0.0, 1.0)), dirt);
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

/** Smooth seeded wandering, -1..1, about one turn per unit of `u`. */
function wander(u) {
  const k = Math.floor(u), f = u - k, s = f * f * (3 - 2 * f);
  return 2 * (coughHash(k + 57) * (1 - s) + coughHash(k + 58) * s) - 1;
}

/** Furthest a hurt bell's beam leans off the thrust axis: sideways per unit aft (6 degrees). */
export const LEAN_MAX = 0.105;

/**
 * Lean of a hurt bell's beam at battle time `t`. The hole in its field is on
 * one side (`angle`), so the beam spills that way, and it hunts about as the
 * coils that are left fight for it. A sound bell's is exactly zero. Pure.
 */
export function beamLean(sick, angle, seed, t, out = [0, 0]) {
  if (!(sick > 0)) { out[0] = out[1] = 0; return out; }
  const r = LEAN_MAX * Math.min(1, sick) * (0.62 + 0.38 * wander(t * 2.3 + seed * 91));
  const a = angle + 0.8 * wander(t * 1.4 + seed * 53 + 400);
  out[0] = Math.cos(a) * r; out[1] = Math.sin(a) * r;
  return out;
}

/** The side of bell `i` its damage is on (radians round the axis): mostly outward, where the shot came from. */
export function faultAngle(positions, i, seed = 0) {
  let x = 0, y = 0;
  for (const p of positions) { x += p.x / positions.length; y += p.y / positions.length; }
  const dx = positions[i].x - x, dy = positions[i].y - y, h = coughHash(seed * 0.0137 + i * 3.77 + 900);
  return Math.hypot(dx, dy) < 1e-6 ? h * Math.PI * 2 : Math.atan2(dy, dx) + (h - 0.5) * 1.5;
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
  for (let i = 0; i < 3; i++) lum += c.I[i] * env * Math.pow(1 + x, -FALL[i]);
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

/**
 * Side-on centreline radiance at full throttle for ONE nozzle (scene HDR
 * units; bloom threshold ~1.3): `core`, `sheath`, `halo` layers, `flare`
 * the incandescent root and the light in the bell. The core crosses the
 * bloom threshold for a short stretch behind the lip; from there the plume is
 * a visible blue gradient.
 */
export const TORCH_LEVELS = { core: 1.35, sheath: 0.5, halo: 0.12, flare: 2.8 };
/** The merged body of a cluster, whatever its size. */
export const BODY_LEVELS = { core: 0.46, sheath: 0.54, halo: 0.13 };

/** Lengths in shares of the nominal plume length: a bell's own beam, the merged lance. */
const BELL_REACH = 0.36;
const BODY_REACH = 1.15;
/** Fall length of a bell's beam (mouth radii) and of the merged lance (share of its length). */
const BELL_FALL = 9;
const BODY_FALL = 0.09;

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
 * full burn a long white-cored lance.
 */
export function plumeShape(thrust) {
  const th = Math.pow(Math.max(0, Math.min(1, thrust)), 0.85);
  return {
    length: 0.14 + 0.86 * th,
    width: 0.72 + 0.28 * th,
    core: 0.22 + 0.78 * th,
    wide: 0.28 + 0.72 * th
  };
}

/** Ignition flash: a throttle step this large (0..1) saturates it; it dies away in IGNITION_S battle seconds. */
export const IGNITION_STEP = 0.5;
export const IGNITION_S = 0.22;
/** Ignition: throat flare and core flare up by 1 + these at the step. */
export const IGNITION_FLARE = 1.8;
export const IGNITION_CORE = 0.55;

/**
 * Light-off flash 0..1 `age` battle seconds after the throttle stepped from
 * `from` to `to` (Interpolator: the recorded throttle is piecewise
 * constant, the engine's own 1 s tick). The whole plume is at its new
 * length on the step itself; this only flares the throat and the
 * core for a blink. A cutoff is instant and dark: no transient. Pure.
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
    this.sound = bells + (bells > 1 ? 1 : 0);       // the bells and their merged body
    this.count = this.sound + 1;                    // and what spills out of a torn one
    for (const name of ['aGeo', 'aGas', 'aLight', 'aState']) {
      this[name] = new THREE.InstancedBufferAttribute(new Float32Array(this.count * 4), 4);
      this[name].setUsage(THREE.DynamicDrawUsage);
      g.setAttribute(name, this[name]);
    }
    g.instanceCount = this.sound;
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
    aState.array[k] = c.sick; aState.array[k + 1] = c.seed; aState.array[k + 2] = c.lean[0]; aState.array[k + 3] = c.lean[1];
    aGeo.needsUpdate = aGas.needsUpdate = aLight.needsUpdate = aState.needsUpdate = true;
  }
}

const newColumn = (r, seed) => ({ r, seed, len: 0, R0: 0, slope: 0, lam: 1, onset: 0.1, I: [0, 0, 0], glow: 0, sick: 0, lean: [0, 0] });

/** An unlit column: nothing of the last burn stays behind, so a scrub back to a dark drive finds the same state. */
function dark(c, r) {
  c.r = r;
  c.len = c.R0 = c.slope = c.glow = c.sick = 0;
  c.I[0] = c.I[1] = c.I[2] = c.lean[0] = c.lean[1] = 0;
  c.lam = 1; c.onset = 0.1;
}

/** Bounding cone of a lit column: 1.8 halo radii at the far end, the lip at the near one. */
function bound(c) {
  const x = c.len / c.lam;
  const far = 1.8 * c.r * (WIDTH0[2] + WIDTH1[2] * x) * (1 + 0.45 * c.sick);
  c.R0 = c.r * 1.06;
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
export function createTorch({ radius, mouth = radius * 0.75, length, light = null, tint = 'fusion', intensity = 1, cluster = 1, phase = null, driveR = null, lightOffset = null, host = null }) {
  const group = new THREE.Group();
  const fusion = tint === 'fusion';
  const I = intensity;
  const k = clusterLevels(cluster);
  const effDriveR = driveR ?? (radius * Math.sqrt(Math.max(1, cluster)));
  // Where a bell's own beam has spread into the merged one, and where the
  // drawn lance ends (the spear carries on from there, render/DriveJet.js)
  const reach = length * (fusion && cluster > 1 ? BELL_REACH : 1);
  const levels = {
    core: TORCH_LEVELS.core * I * k.core,
    sheath: TORCH_LEVELS.sheath * I * k.wide,
    halo: TORCH_LEVELS.halo * I * k.wide,
    flare: TORCH_LEVELS.flare * Math.min(1, I) * k.core
  };
  const fall = Math.min(BELL_FALL * mouth, reach / 7);
  const seed = ((phase ?? 0.5) * 7.13 + mouth) % 1;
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
    draw.bodyReach = length * BODY_REACH;
    draw.leak = newColumn(mouth, 0.73);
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
    /** Which side of this bell gives way when it is hurt (faultAngle). */
    fault: slot * 2.4,
    thrust: 0, level: 0, sick: 0,   // what this bell feeds into the merged body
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
        wide = Math.max(wide, off + 1.04 * (c.R0 + c.slope * c.len) + Math.hypot(c.lean[0], c.lean[1]) * c.len);
      };
      for (const t of draw.torches) each(t.column, Math.hypot(t.group.position.x - group.position.x, t.group.position.y - group.position.y));
      if (draw.body) each(draw.body, draw.bodyOffset || 0);
      each(draw.leak, draw.radius || mouth);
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
    /** Where the whole drive's exhaust goes: {lean, x, y} (kit units; the spear follows it). */
    get driveAim() { return draw.body ? { lean: draw.body.lean, x: draw.bodyX ?? 0, y: draw.bodyY ?? 0 } : { lean: column.lean, x: group.position.x, y: group.position.y }; },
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
        c.lam = fall * (0.4 + 0.6 * shape.length);
        c.len = reach * shape.length * (0.85 + 0.15 * level);
        c.r = mouth * (0.86 + 0.14 * shape.width);
        c.onset = 0.35 * mouth;
        const wide = shape.wide * level * gasp;
        c.I[0] = levels.core * shape.core * level * gasp * (1 + IGNITION_CORE * sg);
        c.I[1] = levels.sheath * wide;
        c.I[2] = levels.halo * wide;
        c.glow = levels.flare * (0.25 + 0.75 * Math.min(1, thrust * 1.3 * gasp * gasp)) * level * (1 + IGNITION_FLARE * sg);
        torch.level = shape.wide * level * gasp;
        torch.sick = c.sick = sputter > 0 ? Math.min(1, 1.25 * sputter) : 0;
        beamLean(c.sick, torch.fault, seed, sputterTime ?? time, c.lean);
      } else if (ember > 0.02) {
        // only the light inside the bell
        c.lam = 1.2 * mouth; c.len = 2 * mouth; c.r = mouth; c.onset = 0.35 * mouth;
        c.I[0] = c.I[1] = c.I[2] = c.sick = c.lean[0] = c.lean[1] = 0;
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
      spill(draw, home, sputterTime ?? time);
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
  }
  let level = 0, sick = 0, thrust = 0, lit = 0;   // (sickness of the bells that burn)
  let x = 0, y = 0, lx = 0, ly = 0;
  for (const t of all) {
    level += t.level / n; sick += t.sick;
    if (t.lit) {
      thrust += t.thrust; lit++;
      x += t.group.position.x; y += t.group.position.y; lx += t.column.lean[0]; ly += t.column.lean[1];
    }
  }
  // with bells dark the lance stands where the burning ones are
  const some = lit > 0 && lit < n, cx = some ? x / lit : draw.cx, cy = some ? y / lit : draw.cy;
  draw.bodyX = cx; draw.bodyY = cy;
  draw.bodyOffset = Math.hypot(cx - home.x, cy - home.y);
  if (lit === 0) dark(b, draw.radius);
  else {
    b.len = draw.bodyReach * plumeShape(thrust / lit).length;
    b.lam = BODY_FALL * b.len;
    b.r = draw.radius * (some ? 0.55 + 0.45 * Math.sqrt(lit / n) : 1);
    b.onset = 2.6 * draw.radius;
    b.I[0] = BODY_LEVELS.core * level * level;
    b.I[1] = BODY_LEVELS.sheath * level;
    b.I[2] = BODY_LEVELS.halo * level;
    b.sick = sick / lit;
    b.lean[0] = lx / lit; b.lean[1] = ly / lit;
    bound(b);
  }
  draw.write(draw.bells, cx - home.x, cy - home.y, b);
}

/**
 * What a torn lip lets go: a short dirty tongue out of the worst burning
 * bell, off to the side its damage is on. It spits rather than burns.
 */
function spill(draw, home, t) {
  const c = draw.leak;
  let worst = null;
  for (const b of draw.torches) if (b.lit && b.sick > (worst?.sick ?? 0)) worst = b;
  const was = c.len;
  if (!worst) {
    if (!was) return;
    dark(c, draw.torches[0].mouth);
    for (const a of [draw.aGeo, draw.aGas, draw.aLight, draw.aState]) { a.array.fill(0, 4 * draw.sound); a.needsUpdate = true; }
  } else {
    const m = worst.mouth, cs = Math.cos(worst.fault), sn = Math.sin(worst.fault), { sick } = worst;
    const spit = worst.level * sick * Math.max(0.12, 0.6 + 0.75 * wander(t * 7.1 + 9));
    c.r = 0.5 * m; c.lam = 1.5 * m; c.onset = 0.3 * m; c.glow = 0; c.sick = Math.min(1, 0.55 + 0.5 * sick);
    c.len = m * (4.5 + 5 * worst.thrust) * (0.75 + 0.25 * Math.min(1, spit));
    c.I[0] = 0.9 * spit; c.I[1] = 1.0 * spit; c.I[2] = 0.3 * spit;
    const out = 0.62 + 0.14 * wander(t * 3.7 + 71);
    c.lean[0] = cs * out; c.lean[1] = sn * out;
    bound(c);
    draw.write(draw.sound, worst.group.position.x + 0.72 * m * cs - home.x, worst.group.position.y + 0.72 * m * sn - home.y, c);
  }
  draw.mesh.geometry.instanceCount = worst ? draw.count : draw.sound;
}

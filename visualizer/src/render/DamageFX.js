import * as THREE from 'three';
import * as BufferGeometryUtils from 'three/addons/utils/BufferGeometryUtils.js';
import {
  buildDamageTimeline, shipStateAt, marksUpTo, damageStateAt, ventLife, ventStrength, localBasis,
  hash01, SPALL_LIFE, impactScale, hullWearAt, washAt, worldToLocalDir
} from '../DamageTimeline.js';
import { getNoiseTexture, getPuffTexture, getGlowTexture, getStarTexture, mulberry32 } from './Textures.js';
import { buildDebrisChunks } from './Hulls.js';
import { HullWear, createWearMaterial } from './HullWear.js';
import { bakeScale } from './Scale.js';
import { spinalMuzzleInto } from './WeaponTimeline.js';
import { BlastShells } from './BlastShell.js';
import { engineStateAt } from '../DamageTimeline.js';

/** A penetrating torpedo exits only through less hull than this many beams. */
export const EXIT_MAX_BEAMS = 1.6;
/** Seconds between a torpedo's entry flash and its exit jet. */
export const EXIT_JET_DELAY_S = 0.06;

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
 *  - scorched, buckled radiator wings (event-driven where the recording
 *    names the wing: radiator_damaged)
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

const HEAT_GLSL = /* glsl */`
  vec3 heatRamp(float h) {
    vec3 c1 = vec3(0.65, 0.04, 0.008);
    vec3 c2 = vec3(1.95, 0.42, 0.05);
    vec3 c3 = vec3(2.85, 1.65, 0.55);
    vec3 c4 = vec3(3.8, 3.4, 2.9);
    if (h < 0.2) return c1 * (h / 0.2);
    if (h < 0.55) return mix(c1, c2, (h - 0.2) / 0.35);
    if (h < 1.0) return mix(c2, c3, (h - 0.55) / 0.45);
    return mix(c3, c4, clamp((h - 1.0) / 0.5, 0.0, 1.0));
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
`;

const VENT_TYPE = { atmo: 0, fuel: 1, coolant: 2, fire: 3, reactor: 4 };
// Axial offset (lengths from the core), azimuth, fraction of fuse elapsed.
// The inner seals fail first. Leave dark gaps between the larger ruptures.
const REACTOR_PORTS = [
  [ 0.000,  1.97, 0.00], [ 0.011, -1.12, 0.10],
  [-0.022,  0.22, 0.25], [ 0.038, -2.95, 0.39],
  [-0.034, -0.56, 0.55], [ 0.061,  1.12, 0.66],
  [-0.056,  2.71, 0.76], [ 0.087, -1.96, 0.87]
];
const CRATER_CAP = 192;
const VENT_CAP = 40;
const SPARK_EMITTERS = 8;
const SPARKS_PER = 14;
const ARCS = 4;
const ARC_SEGS = 7;
const SMOKE_DT = 0.1;
const SMOKE_LIFE = 6.5;
const SMOKE_CAP = 72;
const SPALL_BLOCK = 32;
const SPALL_BLOCKS = 128;
// Longest-lived strike preset (legacy warhead, 5.5 s) plus margin: the
// window in which a strike blast is (re)spawned at its recorded age
const STRIKE_WINDOW = 6;
const WRECK_CAP = 12;
// Hull-local outward normal of each radiator side (+X is port in lookAt's frame)
const RADIATOR_SIDE = { dorsal: [0, 1], ventral: [0, -1], port: [1, 0], starboard: [-1, 0] };

const _v = new THREE.Vector3();
const _v2 = new THREE.Vector3();
const _ho = new THREE.Vector3();
const _hd = new THREE.Vector3();
const _inv = new THREE.Matrix4();
const _q = new THREE.Quaternion();
const _q2 = new THREE.Quaternion();
const _m = new THREE.Matrix4();
const _s = new THREE.Vector3();
const _Z = new THREE.Vector3(0, 0, 1);
const _Y = new THREE.Vector3(0, 1, 0);
const _basis = { x: [0, 0, 0], y: [0, 0, 0], z: [0, 0, 0] };

// ---------------------------------------------------------------------------
// Materials (shared across ships: one program each, compiled at warm-up)
// ---------------------------------------------------------------------------
function craterMaterial(uNow, { instanced = true } = {}) {
  const mvExpr = instanced
    ? 'modelViewMatrix * instanceMatrix * vec4(position, 1.0)'
    : 'modelViewMatrix * vec4(position, 1.0)';
  return new THREE.ShaderMaterial({
    uniforms: { uNow, uNoise: { value: getNoiseTexture() } },
    vertexShader: /* glsl */`
      attribute vec4 aCrater;   // t0, severity, seed, breached
      uniform float uNow;
      varying vec2 vUv;
      varying vec4 vInfo;
      varying float vAge;
      #include <common>
      #include <logdepthbuf_pars_vertex>
      void main() {
        vUv = uv;
        vInfo = aCrater;
        vAge = uNow - aCrater.x;
        vec4 mv = ${mvExpr};
        gl_Position = projectionMatrix * mv;
        if (vAge < 0.0) gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: /* glsl */`
      uniform sampler2D uNoise;
      varying vec2 vUv;
      varying vec4 vInfo;
      varying float vAge;
      #include <logdepthbuf_pars_fragment>
      ${HEAT_GLSL}
      void main() {
        #include <logdepthbuf_fragment>
        vec2 p = vUv * 2.0 - 1.0;
        float seed = vInfo.z;
        vec4 n = texture2D(uNoise, vUv * 0.55 + vec2(seed * 0.137, seed * 0.291));
        vec4 m = texture2D(uNoise, vUv * 1.7 + vec2(seed * 0.071, -seed * 0.113));
        float r = length(p);
        float ang = atan(p.y, p.x);
        // splash lobes: radius perturbed per direction (tileable noise wraps at +-pi)
        float lobes = texture2D(uNoise, vec2(ang * 0.15915 + seed * 0.131, seed * 0.293)).r;
        float lobes2 = texture2D(uNoise, vec2(ang * 0.31831 - seed * 0.07, 0.5 + seed * 0.11)).g;
        float rr = r / (0.45 + 0.35 * n.r + 0.45 * lobes * lobes2);
        if (rr > 1.0) discard;
        float breached = step(0.5, vInfo.w);
        // soot flung out in radial streaks, ragged at the edge
        float streak = 0.55 + 0.45 * sin(ang * (5.0 + floor(seed * 5.0)) + m.g * 7.0);
        float soot = (1.0 - smoothstep(0.05, 1.0, rr)) * (0.6 + 0.4 * m.b) * mix(1.0, streak, smoothstep(0.3, 0.85, rr));
        float bowl = 1.0 - smoothstep(0.2, 0.42, rr);
        float hole = breached * (1.0 - smoothstep(0.14, 0.22, rr + (n.g - 0.5) * 0.12));
        float a = clamp(soot * 0.92 + bowl * 0.25 + hole, 0.0, 0.98);
        // molten splash that shrinks back into the bowl as it cools, a
        // glowing lip, and a white-hot rim round a breach
        float heat = craterHeatF(vAge, vInfo.y);
        float spread = 0.3 + 0.45 * clamp(heat, 0.0, 1.2);
        float core = 1.0 - smoothstep(0.0, spread, rr);
        float lip = exp(-dmgSq((rr - 0.38) / 0.1)) * smoothstep(0.25, 0.7, m.r + 0.25 * m.g);
        // the breach rim glows in torn molten segments with radial slag veins
        float rim = breached * exp(-dmgSq((rr - 0.22) / 0.065)) * smoothstep(0.26, 0.62, m.g * 0.8 + n.b * 0.5);
        float veins = breached * exp(-dmgSq((rr - 0.34) / 0.14)) * smoothstep(0.66, 0.86, abs(sin(ang * 7.0 + m.r * 5.0)) * m.b);
        float mask = max(core * (0.58 + 0.72 * m.r) * (1.0 - hole * 0.85), max(lip * (0.55 + 0.95 * m.r), max(rim * 1.45, veins * 0.9)));
        float h = heat * mask;
        vec3 glow = heatRamp(h) * smoothstep(0.015, 0.1, h);
        // gouged bare metal round the bowl catches a little light
        float gouge = exp(-dmgSq((rr - 0.5) / 0.12)) * (0.4 + 0.6 * m.g) * (1.0 - hole);
        glow += vec3(0.07, 0.07, 0.078) * gouge;
        gl_FragColor = vec4(glow, a * (1.0 - 0.5 * gouge));
      }`,
    side: instanced ? THREE.DoubleSide : THREE.FrontSide,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2,
    ...PREMULT
  });
}

// One draw per venting hull. Each instance has a short stream, a detached
// front of expanding vapour and a spray of faster condensate. Their centres
// travel in three dimensions. Only the soft cross sections face the camera.
function ventGeometry(capacity, mobile = false) {
  const pos = [], uv = [], index = [];
  const counts = mobile ? [10, 10, 8] : [14, 16, 16];
  for (const [family, count] of counts.entries()) {
    for (let i = 0; i < count; i++) {
      const k = pos.length / 3;
      const tag = family + (i + 0.5) / count;
      pos.push(-1, -1, tag, 1, -1, tag, 1, 1, tag, -1, 1, tag);
      const u = hash01(721, family, i), v = hash01(417, family, i);
      uv.push(u, v, u, v, u, v, u, v);
      index.push(k, k + 1, k + 2, k, k + 2, k + 3);
    }
  }
  const g = new THREE.InstancedBufferGeometry();
  g.userData.streamCount = counts[0] * 6;
  g.userData.mistCount = (counts[0] + counts[1]) * 6;
  g.setIndex(index);
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setAttribute('aFlow', new THREE.InstancedBufferAttribute(new Float32Array(capacity * 2), 2)
    .setUsage(THREE.DynamicDrawUsage));
  g.setAttribute('aVent', new THREE.InstancedBufferAttribute(new Float32Array(capacity * 3), 3));
  return g;
}

function ventMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: { uNoise: { value: getNoiseTexture() } },
    vertexShader: /* glsl */`
      attribute vec2 aFlow;  // age, flow at the mouth
      attribute vec3 aVent;  // seed, opening pressure x area, contents
      varying vec4 vField;
      varying vec4 vTint;
      #include <common>
      #include <logdepthbuf_pars_vertex>
      void main() {
        float age = aFlow.x;
        float flow = aFlow.y;
        float tag = position.z;
        bool steam = aVent.z > 3.5;
        if (age <= 0.0 || (!steam && ((tag >= 1.0 && age > 1.75) || (tag >= 2.0 && age > 0.87)))) {
          gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
          return;
        }
        float seed = aVent.x;
        float peak = aVent.y;
        float kind = aVent.z;
        float f = fract(tag);
        vec2 rnd = fract(uv + seed * vec2(1.0, 3.19));
        float angle = 6.283185 * rnd.x;
        vec2 radial = vec2(cos(angle), sin(angle));
        vec3 col = kind < 0.5 ? vec3(0.63, 0.82, 1.0)
                 : kind < 1.5 ? vec3(0.42, 0.91, 1.0)
                 : kind < 2.5 ? vec3(1.0, 0.82, 0.51)
                 : vec3(2.1, 0.48, 0.09);
        float y, spread, radius, stretch, density;
        if (steam) {
          // Boiling coolant, replenished until breakup. Hot, narrow roots,
          // then distinct translucent knots travelling out in a loose fan.
          bool fleck = tag >= 2.0;
          float vent = 0.76 + 0.16 * sin(age * (6.1 + seed) + 32.0 * seed)
                            + 0.08 * sin(age * 15.3 + 9.0 * seed);
          float strength = flow * vent;
          float t = fract(f + age * (0.84 + seed * 0.31 + (fleck ? 1.4 : 0.0)));
          float u = tag < 1.0 ? f * f * 0.6 : t;
          y = u * (0.20 + 1.62 * flow) * (0.74 + 0.46 * rnd.x);
          spread = y * (0.035 + (tag < 1.0 ? 0.12 : 0.30) * rnd.y);
          radius = (0.015 + y * (0.16 + 0.16 * rnd.x)) * (0.62 + 0.57 * strength);
          stretch = (0.028 + 0.10 * u) * (0.28 + strength);
          float warmth = exp(-y * 5.2);
          col = mix(vec3(0.52, 0.65, 0.79), vec3(2.4, 0.66, 0.12), warmth);
          // As containment fails the gas right against the metal becomes
          // incandescent. The expanding fringe stays cool and transparent.
          float runaway = smoothstep(0.69, 0.98, flow);
          col += mix(vec3(1.8, 1.55, 0.88), vec3(3.2, 3.8, 4.5), runaway)
               * exp(-y * (19.0 - 11.0 * runaway)) * flow;
          density = strength * (0.52 + 0.46 * rnd.y) * (1.0 - smoothstep(0.02, 0.90, u));
          if (tag < 1.0) density *= 0.84 * (1.0 - smoothstep(0.08, 0.6, u));
          else density *= 0.57 * smoothstep(0.01, 0.23, u);
          if (fleck) {
            radius = 0.003 + 0.006 * rnd.y;
            stretch = 0.012 + 0.033 * rnd.x;
            col = mix(vec3(5.2, 2.5, 0.78), vec3(1.3, 0.17, 0.018), t);
            density *= 2.5 * smoothstep(0.38, 0.84, flow);
          }
        } else if (tag < 1.0) {
          // A moving pressure front reaches the tip before the stream
          // can span its full length. The throat then narrows as it seals.
          float head = sqrt(max(0.0, flow));
          float u = f * f;
          y = u * (0.32 + 1.42 * head);
          spread = y * (0.018 + 0.082 * rnd.y) * sin(11.0 * age - y * 8.0 + angle);
          radius = (0.028 + 0.21 * y) * (0.52 + 0.64 * head);
          stretch = 0.038 + 0.17 * f * head;
          density = flow * (0.55 + 0.45 * rnd.y) * (1.0 - u) * smoothstep(0.0, 0.12, age * 5.0 - y);
          col += vec3(0.88, 0.74, 0.56) * exp(-y * 9.0 - age * 0.48);
          // A long-lived punctured tank settles into a faint, narrow spray.
          if (kind > 0.5 && kind < 2.5) {
            float jet = 0.38 + 0.62 * exp(-age * 0.65);
            y *= jet;
            spread *= jet;
            radius *= jet;
            stretch *= jet;
            density *= jet;
          }
        } else {
          // The first impulse runs ahead of the leak, thinning as the
          // cloud expands. A spent compartment cannot launch a fresh fan.
          bool ice = tag >= 2.0;
          float flight = max(0.0, age - f * (ice ? 0.16 : 0.34));
          float speed = (0.45 + 0.96 * rnd.y) * (ice ? 3.85 : 2.65);
          y = flight * speed * (0.38 + 0.8 * peak) * (kind < 0.5 ? 1.0 : 0.62);
          spread = y * (0.055 + f * (ice ? 0.42 : 0.3));
          radius = ice ? 0.0045 + 0.005 * rnd.y : min(0.64, 0.034 + y * (0.16 + 0.15 * rnd.x));
          stretch = ice ? 0.012 + 0.016 * rnd.y : radius * 0.35;
          float fade = 1.0 - smoothstep(0.24, ice ? 0.71 : 1.41, flight);
          density = peak * smoothstep(0.0, 0.09, flight) * fade * (ice ? 1.05 : 0.78) / (1.0 + y * y * (ice ? 0.29 : 0.91));
          if (kind > 0.5) density *= kind > 2.5 ? 0.26 : 0.42;
          if (ice) col += vec3(0.37, 0.45, 0.58);
        }
        mat4 m = modelViewMatrix * instanceMatrix;
        vec4 mv = m * vec4(radial.x * spread, y, radial.y * spread, 1.0);
        float scale = length(m[1].xyz);
        vec2 axis = tag >= 1.0 ? mv.xy - m[3].xy : m[1].xy;
        float projected = length(axis);
        axis = projected > 0.00001 ? axis / projected : vec2(0.0, 1.0);
        projected = length(m[1].xy);
        vec2 halfSize = vec2(radius * scale);
        halfSize.y += stretch * projected;
        vec2 corner = position.xy * halfSize;
        mv.xy += vec2(axis.y, -axis.x) * corner.x + axis * corner.y;
        // End-on billows overlap more. Ease off before they blow out.
        density *= 0.46 + 0.54 * projected / max(0.00001, scale);
        // Never paint a wall of fog across a camera passing through gas.
        float extent = max(projectionMatrix[0].x, projectionMatrix[1].y) * halfSize.x;
        density *= smoothstep(0.76, 2.1, -mv.z / max(extent, 0.00001));
        vField = vec4(position.xy, rnd + vec2(0.037 * age, -0.15 * age + 0.11 * y));
        vTint = vec4(col, density);
        gl_Position = projectionMatrix * mv;
        if (age <= 0.0 || density < 0.001) gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: /* glsl */`
      uniform sampler2D uNoise;
      varying vec4 vField;
      varying vec4 vTint;
      #include <logdepthbuf_pars_fragment>
      void main() {
        #include <logdepthbuf_fragment>
        vec2 p = vField.xy;
        vec3 n = texture2D(uNoise, vField.zw + p * 0.32).rgb;
        p += (n.gb - 0.5) * 0.44;
        float r2 = dot(p, p);
        float mist = (1.0 - smoothstep(0.03, 0.92, r2)) *
          smoothstep(0.18, 0.78, n.r * 0.74 + n.g * 0.43 - r2 * 0.16);
        float a = min(1.0, vTint.a * mist);
        gl_FragColor = vec4(vTint.rgb * a * (0.69 + 0.64 * n.b), a * 0.72);
      }`,
    ...PREMULT
  });
}

function sparkMaterial(uNow) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uNow, uLevel: { value: 0 }, uSize: { value: 0.1 }, uSpeed: { value: 1 },
      uMap: { value: getStarTexture() }
    },
    vertexShader: /* glsl */`
      attribute vec3 aNorm;
      attribute vec4 aP;       // seed, emitter, period, weight
      uniform float uNow;
      uniform float uLevel;
      uniform float uSize;
      uniform float uSpeed;
      varying vec3 vColor;
      varying float vAlpha;
      #include <common>
      #include <logdepthbuf_pars_vertex>
      ${HEAT_GLSL}
      void main() {
        float P = aP.z;
        float tt = uNow + aP.y * 0.618 * P;
        float cyc = floor(tt / P);
        float a = tt - cyc * P;
        float gate = step(dmgHash(aP.y * 17.0 + cyc * 3.7), uLevel * aP.w * 0.9);
        float life = 0.3 + 0.4 * dmgHash(aP.x * 91.0 + cyc);
        float la = a - dmgHash(aP.x * 13.0 + cyc * 1.3) * 0.12;
        vec3 rnd = vec3(dmgHash(aP.x * 7.1 + cyc * 1.7), dmgHash(aP.x * 3.3 + cyc * 2.9), dmgHash(aP.x * 5.9 + cyc * 4.3)) * 2.0 - 1.0;
        vec3 dir = normalize(aNorm * 1.15 + rnd);
        float speed = uSpeed * (0.25 + dmgHash(aP.x * 2.3 + cyc * 5.1));
        float fl = max(la, 0.0);
        vec3 p = position + dir * speed * (1.0 - exp(-3.0 * fl)) / 3.0;
        float f = clamp(la / life, 0.0, 1.0);
        vAlpha = gate * step(0.0, la) * step(la, life) * (1.0 - f);
        vColor = mix(vec3(2.0, 2.4, 3.4), vec3(2.2, 0.95, 0.3), smoothstep(0.05, 0.5, f));
        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        gl_Position = projectionMatrix * mv;
        // (uSize is hull-kit units: scaled with the hull's draw scale)
        gl_PointSize = max(1.5, uSize * length(modelMatrix[0].xyz) * (1.0 - 0.5 * f) * (400.0 / max(1e-4, -mv.z)));
        if (vAlpha <= 0.0) gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: /* glsl */`
      uniform sampler2D uMap;
      varying vec3 vColor;
      varying float vAlpha;
      #include <logdepthbuf_pars_fragment>
      void main() {
        #include <logdepthbuf_fragment>
        float a = texture2D(uMap, gl_PointCoord).a * vAlpha;
        gl_FragColor = vec4(vColor * a, 1.0);
      }`,
    ...ADDITIVE
  });
}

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
      #include <logdepthbuf_pars_fragment>
      void main() {
        #include <logdepthbuf_fragment>
        if (vKind > 0.5) {
          float g = texture2D(uGlow, vUv).a * vA;
          gl_FragColor = vec4(vec3(2.4, 0.95, 0.25) * g, 0.0);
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
      uNoise: { value: getNoiseTexture() }, uDir: { value: new THREE.Vector3(0, 0, 1) },
      uHeat: { value: 0 }, uSpan: { value: 1 }, uSeed: { value: 0 }, uGain: { value: WASH_GLOW }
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
        float n1 = texture2D(uNoise, vLocal.xy * 0.33 + vec2(vLocal.z * 0.19, uSeed)).r;
        float n2 = texture2D(uNoise, vLocal.zy * 0.9 + vec2(uSeed * 1.7, 0.3)).g;
        float h = uHeat * pow(facing, 1.3) * (0.22 + 0.78 * spot) * (0.5 + 0.75 * n1 + 0.3 * n2);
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
      uNoise: { value: getNoiseTexture() }, uCutLo: { value: -1e6 }, uCutHi: { value: 1e6 },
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
        float n2 = texture2D(uNoise, vLocal.zx * 0.8 + vec2(uSeed * 1.7, 0.3)).g;
        float g = exp(-d / (uEdgeW * (0.45 + 1.1 * n)));
        float h = uHeat * g * (0.35 + 1.3 * n2);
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
 * First mark index to re-resolve after a backward seek to `t`: crater slots
 * (mark.index % craterCap) and vent slots (vent order % ventCap) wrap
 * independently, so each must replay its last `cap` entries up to t.
 */
export function rewindStart(marks, ventMarks, t, resolved, craterCap, ventCap) {
  let start = resolved;
  if (marks.length > craterCap) start = Math.min(start, Math.max(0, marksUpTo(marks, t) - craterCap));
  if (ventMarks.length > ventCap) {
    const k = marksUpTo(ventMarks, t);
    if (k > 0) start = Math.min(start, ventMarks[Math.max(0, k - ventCap)].index);
  }
  return Math.min(resolved, start);
}

/** Empty smoke ring slot: t0 far in the future (hidden), no stale data. */
function clearSmokeSlot(S0, S1, S2, slot) {
  const o = slot * 4;
  for (let j = 0; j < 4; j++) { S0[o + j] = 0; S1[o + j] = 0; S2[o + j] = 0; }
  S0[o + 3] = 1e9;
}

/** Clip a 3D polygon (array of [x, y, z]) against the half-space sign * p[axis] <= limit. */
function clipPolyPlane(poly, axis, sign, limit) {
  const n = poly.length;
  if (n < 3) return [];
  const out = [];
  let a = poly[n - 1];
  let da = limit - sign * a[axis];
  for (let i = 0; i < n; i++) {
    const b = poly[i];
    const db = limit - sign * b[axis];
    if (db >= 0) {
      if (da < 0) {
        const t = da / (da - db);
        out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]);
      }
      out.push(b);
    } else if (da >= 0) {
      const t = da / (da - db);
      out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]);
    }
    a = b;
    da = db;
  }
  return out;
}

/**
 * Project a crater decal onto the hull's own triangle mesh via Sutherland-Hodgman
 * clipping against the oriented decal box [-radius, +radius]^2 x [-depth, +depth].
 * Every emitted vertex lies strictly on an outward-facing hull facet (lifted by
 * tiny `eps` along that facet's own normal), so craters wrap cleanly around bevels
 * and pointy prows and never float past sharp edges into empty space.
 */
export function projectCraterTriangles(parts, center, normal, angle, radius, depth, eps, { allowFallback = false } = {}) {
  let nx = normal.x, ny = normal.y, nz = normal.z;
  const nl = Math.hypot(nx, ny, nz) || 1;
  nx /= nl; ny /= nl; nz /= nl;
  // Build orthonormal tangent frame (T, B, N) rotated by `angle`
  const rx = Math.abs(nx) < 0.85 ? 1 : 0, ry = Math.abs(nx) < 0.85 ? 0 : 1, rz = 0;
  let t0x = ry * nz - rz * ny, t0y = rz * nx - rx * nz, t0z = rx * ny - ry * nx;
  const t0l = Math.hypot(t0x, t0y, t0z) || 1;
  t0x /= t0l; t0y /= t0l; t0z /= t0l;
  const b0x = ny * t0z - nz * t0y, b0y = nz * t0x - nx * t0z, b0z = nx * t0y - ny * t0x;
  const ca = Math.cos(angle), sa = Math.sin(angle);
  const tx = t0x * ca + b0x * sa, ty = t0y * ca + b0y * sa, tz = t0z * ca + b0z * sa;
  const bx = -t0x * sa + b0x * ca, by = -t0y * sa + b0y * ca, bz = -t0z * sa + b0z * ca;

  const cx = center.x, cy = center.y, cz = center.z;
  const hx = Math.abs(tx) * radius + Math.abs(bx) * radius + Math.abs(nx) * depth;
  const hy = Math.abs(ty) * radius + Math.abs(by) * radius + Math.abs(ny) * depth;
  const hz = Math.abs(tz) * radius + Math.abs(bz) * radius + Math.abs(nz) * depth;
  const minX = cx - hx, maxX = cx + hx;
  const minY = cy - hy, maxY = cy + hy;
  const minZ = cz - hz, maxZ = cz + hz;

  const posOut = [];
  const uvOut = [];
  const invR = 0.5 / Math.max(radius, 1e-6);

  for (let pi = 0; pi < (parts?.length || 0); pi++) {
    const geom = parts[pi].geom;
    const pos = geom?.attributes?.position;
    if (!pos) continue;
    const bb = geom.boundingBox;
    if (bb && (bb.max.x < minX || bb.min.x > maxX || bb.max.y < minY || bb.min.y > maxY || bb.max.z < minZ || bb.min.z > maxZ)) {
      continue;
    }
    const idx = geom.index;
    const triCount = idx ? Math.floor(idx.count / 3) : Math.floor(pos.count / 3);
    const arr = pos.array;
    const iarr = idx ? idx.array : null;
    for (let ti = 0; ti < triCount; ti++) {
      const i0 = (iarr ? iarr[ti * 3] : ti * 3) * 3;
      const i1 = (iarr ? iarr[ti * 3 + 1] : ti * 3 + 1) * 3;
      const i2 = (iarr ? iarr[ti * 3 + 2] : ti * 3 + 2) * 3;
      const x0 = arr[i0], y0 = arr[i0 + 1], z0 = arr[i0 + 2];
      const x1 = arr[i1], y1 = arr[i1 + 1], z1 = arr[i1 + 2];
      const x2 = arr[i2], y2 = arr[i2 + 1], z2 = arr[i2 + 2];
      if (Math.max(x0, x1, x2) < minX || Math.min(x0, x1, x2) > maxX
        || Math.max(y0, y1, y2) < minY || Math.min(y0, y1, y2) > maxY
        || Math.max(z0, z1, z2) < minZ || Math.min(z0, z1, z2) > maxZ) continue;
      // Outward triangle normal; skip back-facing or nearly perpendicular facets
      const e1x = x1 - x0, e1y = y1 - y0, e1z = z1 - z0;
      const e2x = x2 - x0, e2y = y2 - y0, e2z = z2 - z0;
      let tnx = e1y * e2z - e1z * e2y;
      let tny = e1z * e2x - e1x * e2z;
      let tnz = e1x * e2y - e1y * e2x;
      const tnl = Math.hypot(tnx, tny, tnz);
      if (tnl < 1e-10) continue;
      tnx /= tnl; tny /= tnl; tnz /= tnl;
      // Skip back-facing or steep grazing facets (> ~56 deg) so craters wrap
      // cleanly over 45-deg chamfers without stretching along near-parallel faces
      if (tnx * nx + tny * ny + tnz * nz < 0.55) continue;

      // Transform triangle into decal-local coordinates
      const d0x = x0 - cx, d0y = y0 - cy, d0z = z0 - cz;
      const d1x = x1 - cx, d1y = y1 - cy, d1z = z1 - cz;
      const d2x = x2 - cx, d2y = y2 - cy, d2z = z2 - cz;
      let poly = [
        [d0x * tx + d0y * ty + d0z * tz, d0x * bx + d0y * by + d0z * bz, d0x * nx + d0y * ny + d0z * nz],
        [d1x * tx + d1y * ty + d1z * tz, d1x * bx + d1y * by + d1z * bz, d1x * nx + d1y * ny + d1z * nz],
        [d2x * tx + d2y * ty + d2z * tz, d2x * bx + d2y * by + d2z * bz, d2x * nx + d2y * ny + d2z * nz]
      ];
      poly = clipPolyPlane(poly, 0, 1, radius);
      poly = clipPolyPlane(poly, 0, -1, radius);
      poly = clipPolyPlane(poly, 1, 1, radius);
      poly = clipPolyPlane(poly, 1, -1, radius);
      poly = clipPolyPlane(poly, 2, 1, depth);
      poly = clipPolyPlane(poly, 2, -1, depth);
      if (poly.length < 3) continue;

      const ox = tnx * eps, oy = tny * eps, oz = tnz * eps;
      const emit = (v) => {
        posOut.push(
          cx + tx * v[0] + bx * v[1] + nx * v[2] + ox,
          cy + ty * v[0] + by * v[1] + ny * v[2] + oy,
          cz + tz * v[0] + bz * v[1] + nz * v[2] + oz
        );
        uvOut.push(v[0] * invR + 0.5, v[1] * invR + 0.5);
      };
      for (let k = 1; k < poly.length - 1; k++) {
        emit(poly[0]);
        emit(poly[k]);
        emit(poly[k + 1]);
      }
    }
  }

  // Fallback only for hits on external fittings not in `parts` (or bare test
  // mocks with no part meshes); hull marks with no intersecting triangles are
  // dropped rather than rendered as floating quads in empty space.
  if (!posOut.length && (allowFallback || !parts || !parts.length)) {
    const r = radius * 0.55;
    const ox = nx * eps, oy = ny * eps, oz = nz * eps;
    const q = (sx, sy) => [
      cx + tx * sx * r + bx * sy * r + ox,
      cy + ty * sx * r + by * sy * r + oy,
      cz + tz * sx * r + bz * sy * r + oz
    ];
    const p00 = q(-1, -1), p10 = q(1, -1), p11 = q(1, 1), p01 = q(-1, 1);
    posOut.push(...p00, ...p10, ...p11, ...p00, ...p11, ...p01);
    uvOut.push(0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1);
  }
  return { pos: new Float32Array(posOut), uv: new Float32Array(uvOut) };
}

// ---------------------------------------------------------------------------
// Per-ship view: craters, vents, sparks, arcs, smoke, flicker, radiators
// ---------------------------------------------------------------------------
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
    this._buildPartIndex();

    // Craters: single conformal hull-projected decal mesh per ship
    const cap = Math.max(1, Math.min(CRATER_CAP, sd.marks.length));
    this.craterCap = cap;
    this.craterSlots = new Array(cap).fill(null);
    this.craterVertCap = 256;
    this.craterVertCount = 0;
    const cg = new THREE.BufferGeometry();
    cg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(this.craterVertCap * 3), 3));
    cg.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(this.craterVertCap * 2), 2));
    cg.setAttribute('aCrater', new THREE.BufferAttribute(new Float32Array(this.craterVertCap * 4), 4));
    cg.setDrawRange(0, 0);
    this.craters = new THREE.Mesh(cg, fx.craterDecalMat || fx.craterMat);
    this.craters.frustumCulled = false;
    this.craters.renderOrder = 6;
    this.craters.visible = false;
    this.craters.userData.damageFx = true;
    group.add(this.craters);

    // Geometry and slot count are bounded even for long, dense battles.
    if (this.ventMarks.length) {
      const vcap = Math.min(VENT_CAP, this.ventMarks.length);
      this.ventCap = vcap;
      this.ventSlots = [];
      this.ventDrawn = new Array(vcap);
      const vg = ventGeometry(vcap, fx.sm?.gfx?.mobile);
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

  _buildPartIndex() {
    const parts = this.group.userData.parts || [];
    this.parts = [];
    this.bbox = new THREE.Box3();
    for (const p of parts) {
      const pos = p.geom?.attributes?.position;
      if (!pos) continue;
      if (!p.geom.boundingBox) p.geom.computeBoundingBox();
      this.parts.push(p);
      this.bbox.union(p.geom.boundingBox);
    }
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
    if (m.fitting && m.ordnanceId) {
      // a hit that struck an external fitting lands on that mount
      if (!this.wrecks && this.sd.wrecks?.length) this._assignWrecks();
      const e = this.wrecks?.find(x => x.ordnanceId === m.ordnanceId && x.local);
      if (e) {
        m._res = { p: e.local.clone(), n: e.normal.clone() };
        m._resGroup = this.group;
        return m._res;
      }
    }
    const bb = this.bbox;
    const ca = Math.cos(m.aim.azimuth), sa = Math.sin(m.aim.azimuth);
    const hx = Math.max(Math.abs(bb.min.x), bb.max.x), hy = Math.max(Math.abs(bb.min.y), bb.max.y);
    const o = new THREE.Vector3(), d = new THREE.Vector3();
    let hit = null;
    // When the recording carries exact 3D body-frame impact geometry (hitPos +
    // hitDir), cast along the actual incoming ray through that hull point so
    // the crater, vent, and damage cone share one exact strike location.
    if (Array.isArray(m.hitPos) && Array.isArray(m.hitDir)) {
      const len = bb.max.z - bb.min.z;
      const mid = (bb.max.z + bb.min.z) / 2;
      d.set(m.hitDir[0], m.hitDir[1], m.hitDir[2]);
      if (d.lengthSq() > 1e-6) {
        d.normalize();
        const standOff = len + hx + hy + 1;
        for (const shrink of [1, 0.65, 0.3]) {
          const tx = m.hitPos[0] * hx * shrink;
          const ty = m.hitPos[1] * hy * shrink;
          const tz = mid + m.hitPos[2] * (len * 0.5) * shrink;
          o.set(tx - d.x * standOff, ty - d.y * standOff, tz - d.z * standOff);
          hit = this._cast(o, d);
          if (hit) break;
        }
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
      const len = bb.max.z - bb.min.z;
      const mid = (bb.max.z + bb.min.z) / 2;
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
   * legacy recordings). Returns {p, n} with n pointing out of the exit, or
   * null when the hull is too deep along that line.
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
      return { p: hit.p, n: travel };
    }
    const o = new THREE.Vector3().copy(res.p).addScaledVector(res.n, -(this.L + this.W) * 2);
    const hit = this._cast(o, res.n.clone());
    if (!hit) return null;
    const depth = hit.p.distanceTo(res.p);
    if (depth < this.W * 0.2 || depth > this.W * EXIT_MAX_BEAMS) return null;
    return { p: hit.p, n: res.n.clone().negate() };
  }

  /** Resolve (and write instance data for) every mark up to time t. */
  resolveUpTo(t) {
    const marks = this.sd.marks;
    let wroteCrater = false;
    while (this.resolved < marks.length && marks[this.resolved].t <= t) {
      const m = marks[this.resolved++];
      const res = this.resolve(m);
      this._writeCrater(m, res);
      wroteCrater = true;
      if (m.vent && this.vents) {
        const i = this.ventMarks.indexOf(m);
        if (i >= 0) this.ventSlots[i % this.ventCap] = { mark: m, res, end: m.t + ventLife(m) };
      }
    }
    if (wroteCrater) this._rebuildCraterGeometry();
  }

  _writeCrater(m, res) {
    const slot = m.index % this.craterCap;
    const W = this.W;
    // ~1.6x the first-pass size so wounds still read once the ship is a few
    // dozen pixels long; a torpedo strike gouges wider than a slug
    const radius = W * (m.kind === 'torpedo' ? 0.15 : m.kind === 'scorch' ? 0.2 :
      m.kind === 'cookoff' ? 0.19 : 0.095) * (0.7 + 0.9 * m.severity);
    let decal = m._decal && m._decalGroup === this.group ? m._decal : null;
    if (!decal) {
      const angle = hash01(m.seed, 11) * Math.PI * 2;
      const depth = Math.max(radius * 0.85, W * 0.08);
      const eps = Math.max(W * 0.0018, 1e-4);
      decal = projectCraterTriangles(this.parts, res.p, res.n, angle, radius, depth, eps, { allowFallback: !!m.fitting });
      m._decal = decal;
      m._decalGroup = this.group;
    }
    this.craterSlots[slot] = {
      pos: decal.pos,
      uv: decal.uv,
      t: m.t,
      sev: m.severity,
      seed: hash01(m.seed, 12) * 97.0,
      breached: m.penetrated ? 1 : 0
    };
  }

  _rebuildCraterGeometry() {
    let total = 0;
    for (let i = 0; i < this.craterSlots.length; i++) {
      const s = this.craterSlots[i];
      if (s) total += s.pos.length / 3;
    }
    this.craterVertCount = total;
    const cg = this.craters.geometry;
    if (total === 0) {
      cg.setDrawRange(0, 0);
      return;
    }
    if (total > this.craterVertCap) {
      let cap = this.craterVertCap;
      while (cap < total) cap *= 2;
      this.craterVertCap = cap;
      cg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(cap * 3), 3));
      cg.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(cap * 2), 2));
      cg.setAttribute('aCrater', new THREE.BufferAttribute(new Float32Array(cap * 4), 4));
    }
    const posArr = cg.attributes.position.array;
    const uvArr = cg.attributes.uv.array;
    const infoArr = cg.attributes.aCrater.array;
    let vOff = 0;
    for (let i = 0; i < this.craterSlots.length; i++) {
      const s = this.craterSlots[i];
      if (!s) continue;
      const n = s.pos.length / 3;
      posArr.set(s.pos, vOff * 3);
      uvArr.set(s.uv, vOff * 2);
      for (let k = 0; k < n; k++) {
        const o = (vOff + k) * 4;
        infoArr[o] = s.t;
        infoArr[o + 1] = s.sev;
        infoArr[o + 2] = s.seed;
        infoArr[o + 3] = s.breached;
      }
      vOff += n;
    }
    cg.attributes.position.needsUpdate = true;
    cg.attributes.uv.needsUpdate = true;
    cg.attributes.aCrater.needsUpdate = true;
    cg.setDrawRange(0, total);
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
    this.ventAttr.setXYZ(slot, hash01(m.seed, 24), peak, VENT_TYPE[m.vent] ?? 0);
  }

  _beamPixels() {
    return (this.fx.sm?.fxCtx?.pixelsPerKm?.(this.group.position) ?? Infinity)
      * (this.group.userData.k ?? 1) * this.W;
  }

  _buildReactorVents() {
    const geom = ventGeometry(REACTOR_PORTS.length, this.fx.sm?.gfx?.mobile);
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
        geom.attributes.aVent.setXYZ(start.length, seed, 1, VENT_TYPE.reactor);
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
      flow.setXY(mesh.count++, w.age, open * w.heat);
    }
    mesh.visible = mesh.count > 0;
    flow.needsUpdate = true;
    g.setDrawRange(0, px < 14 ? g.userData.streamCount :
      px < 42 || w.heat <= 0.38 ? g.userData.mistCount : g.index.count);
  }

  _updateVents(now) {
    // Age is relative to the impact, avoiding float32 cancellation on
    // long replays. Only the two live scalars per opening change each frame.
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
      this.flowAttr.setXY(slot, age, ventStrength(mark, age));
    }
    if (!mesh.count) return;
    // Drop the fast flecks and expanding front as each phase ends or
    // becomes too small to see. Stale ring slots cost no vertex work.
    const { streamCount, mistCount } = g.userData;
    g.setDrawRange(0, youngest > 1.75 ? streamCount : youngest > 0.87 || px < 32 ? mistCount : g.index.count);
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
    const n = SPARK_EMITTERS * SPARKS_PER;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
    g.setAttribute('aNorm', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
    g.setAttribute('aP', new THREE.BufferAttribute(new Float32Array(n * 4), 4));
    const mat = this.fx.sparkMat.clone();
    mat.uniforms.uNow = this.fx.uNow;
    mat.uniforms.uMap.value = getStarTexture();
    mat.uniforms.uSize.value = this.W * 0.05;
    mat.uniforms.uSpeed.value = this.W * 0.55;
    this.sparks = new THREE.Points(g, mat);
    this.sparks.frustumCulled = false;
    this.sparks.renderOrder = 26;
    this.sparks.userData.damageFx = true;
    this.group.add(this.sparks);

    const ag = new THREE.BufferGeometry();
    ag.setAttribute('position', new THREE.BufferAttribute(new Float32Array(ARCS * ARC_SEGS * 2 * 3), 3));
    this.arcMat = new THREE.LineBasicMaterial({
      color: new THREE.Color(2.2, 2.7, 4.2), transparent: true, opacity: 1,
      blending: THREE.AdditiveBlending, depthWrite: false
    });
    this.arcs = new THREE.LineSegments(ag, this.arcMat);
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
    this.emitters = pick.map(m => this.resolve(m));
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
        const i = e * SPARKS_PER + k;
        pos[i * 3] = em.p.x; pos[i * 3 + 1] = em.p.y; pos[i * 3 + 2] = em.p.z;
        nor[i * 3] = em.n.x; nor[i * 3 + 1] = em.n.y; nor[i * 3 + 2] = em.n.z;
        P[i * 4] = hash01(this.seed, 500 + e, k) * 50;
        P[i * 4 + 1] = e + 1;
        P[i * 4 + 2] = period;
        P[i * 4 + 3] = active;
      }
    }
    g.attributes.position.needsUpdate = true;
    g.attributes.aNorm.needsUpdate = true;
    g.attributes.aP.needsUpdate = true;
    this.arcCycle = -1;
  }

  _updateArcs(now, level) {
    const cycle = Math.floor(now * 11);
    if (cycle === this.arcCycle && this.arcLevel === level) return;
    this.arcCycle = cycle;
    this.arcLevel = level;
    const arr = this.arcs.geometry.attributes.position.array;
    const W = this.W;
    let any = false;
    for (let a = 0; a < ARCS; a++) {
      const base = a * ARC_SEGS * 6;
      const em = this.emitters.length ? this.emitters[a % this.emitters.length] : null;
      const cyc = Math.floor(now * 11 + a * 0.37);
      const on = em && hash01(this.seed, 600 + a, cyc) < level * 0.42;
      if (!on) {
        for (let i = 0; i < ARC_SEGS * 6; i++) arr[base + i] = 0;
        continue;
      }
      any = true;
      // tangent frame at the emitter
      _v.set(1, 0, 0);
      if (Math.abs(em.n.x) > 0.8) _v.set(0, 1, 0);
      _v2.crossVectors(em.n, _v).normalize();             // t1
      _v.crossVectors(em.n, _v2).normalize();             // t2
      const th = hash01(this.seed, 700 + a, cyc) * Math.PI * 2;
      const len = W * (0.1 + 0.2 * hash01(this.seed, 800 + a, cyc));
      const dx = Math.cos(th) * len, dy = Math.sin(th) * len;
      let px = em.p.x + em.n.x * W * 0.01, py = em.p.y + em.n.y * W * 0.01, pz = em.p.z + em.n.z * W * 0.01;
      for (let s = 0; s < ARC_SEGS; s++) {
        const u = (s + 1) / ARC_SEGS;
        const bow = Math.sin(Math.PI * u) * len * 0.3;
        const jit = s === ARC_SEGS - 1 ? 0 : (hash01(this.seed, 900 + a * 16 + s, cyc) - 0.5) * len * 0.35;
        const qx = em.p.x + _v2.x * dx * u + _v.x * (dy * u + jit) + em.n.x * (W * 0.01 + bow);
        const qy = em.p.y + _v2.y * dx * u + _v.y * (dy * u + jit) + em.n.y * (W * 0.01 + bow);
        const qz = em.p.z + _v2.z * dx * u + _v.z * (dy * u + jit) + em.n.z * (W * 0.01 + bow);
        const o = base + s * 6;
        arr[o] = px; arr[o + 1] = py; arr[o + 2] = pz;
        arr[o + 3] = qx; arr[o + 4] = qy; arr[o + 5] = qz;
        px = qx; py = qy; pz = qz;
      }
    }
    this.arcs.visible = any;
    this.arcs.geometry.attributes.position.needsUpdate = true;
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
      if (!ember && u > 0.35 + 0.65 * ds.smoke) continue;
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
      S1[o + 3] = ember ? Wd * (0.05 + 0.05 * u) : Wd * (0.2 + 0.25 * u) * (0.6 + 0.4 * ds.smoke);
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
   * Radiator wings: recorded radiator_damaged events buckle and scorch the
   * named wing from their time on (harder when destroyed); on recordings
   * without them, wings buckle with the hull's damage level as before.
   */
  _applyRadiators(level, now) {
    const ud = this.group.userData;
    const panels = ud.radiators || [];
    if (!panels.length) return;
    // event damage per wing at `now`: 0 none, 1 damaged, 2 destroyed
    let hit = 0;
    const evt = this._radEvt || (this._radEvt = new Array(panels.length).fill(0));
    evt.fill(0);
    for (const w of this.wrecks || []) {
      if (w.kind !== 'radiator' || w.panel < 0 || now < w.t) continue;
      evt[w.panel] = Math.max(evt[w.panel], w.destroyed ? 2 : 1);
      hit = hit * 3 + evt[w.panel] + 1;
    }
    if (!this.radDamage) {
      if (level <= 0 && !hit) return;
      const orig = ud.radiatorMaterials?.[0];
      if (!orig) return;
      const clone = orig.clone();
      this.radDamage = { orig, clone, meshes: [], level: -1, hit: -1, bent: new Array(panels.length).fill(false) };
      panels.forEach((panel, i) => {
        panel.traverse(c => { if (c.isMesh && c.material === orig) this.radDamage.meshes.push({ mesh: c, panel: i }); });
      });
    }
    const R = this.radDamage;
    const k = Math.min(1, Math.max(level, hit ? 0.75 : 0));
    if (Math.abs(level - R.level) > 1e-3 || hit !== R.hit) {
      // which wings are hit and how far they buckle: a pure function of
      // level and the recorded wing hits up to now
      R.level = level;
      R.hit = hit;
      for (let i = 0; i < panels.length; i++) {
        const byLevel = hash01(this.seed, 1000 + i) < level * 0.9;
        R.bent[i] = byLevel || evt[i] > 0;
        const h = hash01(this.seed, 1100 + i);
        const amount = evt[i] === 2 ? 1.25 : evt[i] === 1 ? Math.max(level, 0.7) : level;
        panels[i].rotation.x = R.bent[i] ? (h < 0.5 ? -1 : 1) * (0.12 + 0.3 * h) * amount : 0;
      }
      for (const e of R.meshes) e.mesh.material = R.bent[e.panel] ? R.clone : R.orig;
      // severed coolant loop: the wing goes cold and scorched while the
      // rest of the array keeps glowing
      R.clone.color.setRGB(1 - 0.6 * k, 1 - 0.66 * k, 1 - 0.7 * k);
    }
    R.clone.emissiveIntensity = R.orig.emissiveIntensity * (1 - 0.85 * k);
    R.clone.emissive.copy(R.orig.emissive);   // glow hue follows rad_out (render/Heat.js)
  }

  // -- wrecked mounts -----------------------------------------------------------
  /**
   * Resolve the timeline's wrecks onto this hull once: gun batteries onto
   * their turret rig (by the inferred weapon slot, else a seeded free one),
   * the spinal mount onto its muzzle, radiator hits onto the wing on the
   * named side. Each gets a hull-local scorch point; guns keep their rig.
   */
  _assignWrecks() {
    const ud = this.group.userData;
    const list = this.sd.wrecks || [];
    const guns = ud.gunTurrets || [];
    const panels = ud.radiators || [];
    const used = new Set();
    const Zl = new THREE.Vector3(0, 0, 1);
    this.wrecks = [];
    list.forEach((w, i) => {
      const e = { t: w.t, kind: w.kind, destroyed: !!w.destroyed, rig: null, panel: -1, local: null, normal: null, size: 0,
        slump: (hash01(this.seed, 1200 + i) - 0.5) * 2.2, uid: `${this.id}#w${i}`,
        hitOnly: !!w.hit, mount: !!w.mount, seed: (this.seed + 7919 * (i + 1)) >>> 0, ordnanceId: w.ordnanceId || null };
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
      } else if (w.kind === 'radiator' && panels.length) {
        const [sx, sy] = RADIATOR_SIDE[w.side] || RADIATOR_SIDE.dorsal;
        let best = -1, bd = -Infinity;
        panels.forEach((p, k) => {
          const l = Math.hypot(p.position.x, p.position.y) || 1;
          const d = (p.position.x * sx + p.position.y * sy) / l + (w.end === 'tail' ? -0.1 : 0.1) * Math.sign(p.position.z);
          if (d > bd) { bd = d; best = k; }
        });
        e.panel = best;
      }
      if (e.local || e.rig || e.panel >= 0) this.wrecks.push(e);
    });
    // scorch decals on the wrecked mounts (projected conformally onto the hull
    // where possible so no scorch ever floats off a nose, edge, or removed gun)
    const decals = this.wrecks.filter(e => e.local);
    if (decals.length) {
      const n = Math.min(WRECK_CAP, decals.length);
      const eps = Math.max(this.W * 0.002, 1e-4);
      const chunks = [];
      let totalVerts = 0;
      for (let i = 0; i < n; i++) {
        const e = decals[i];
        const angle = hash01(this.seed, 1450 + i) * Math.PI * 2;
        const depth = Math.max(e.size * 0.85, this.W * 0.08);
        const dec = projectCraterTriangles(this.parts, e.local, e.normal, angle, e.size, depth, eps, { allowFallback: !!e.onRig });
        if (!dec.pos.length) continue;
        chunks.push({ pos: dec.pos, uv: dec.uv, t: e.t, seed: hash01(this.seed, 1400 + i) * 97 });
        totalVerts += dec.pos.length / 3;
      }
      if (totalVerts > 0) {
        const pos = new Float32Array(totalVerts * 3);
        const uv = new Float32Array(totalVerts * 2);
        const info = new Float32Array(totalVerts * 4);
        let vOff = 0;
        for (const ch of chunks) {
          const vn = ch.pos.length / 3;
          pos.set(ch.pos, vOff * 3);
          uv.set(ch.uv, vOff * 2);
          for (let k = 0; k < vn; k++) {
            const o = (vOff + k) * 4;
            info[o] = ch.t; info[o + 1] = 1.5; info[o + 2] = ch.seed; info[o + 3] = 1;
          }
          vOff += vn;
        }
        const g = new THREE.BufferGeometry();
        g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
        g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
        g.setAttribute('aCrater', new THREE.BufferAttribute(info, 4));
        this.scorch = new THREE.Mesh(g, this.fx.craterDecalMat || this.fx.craterMat);
        this.scorch.frustumCulled = false;
        this.scorch.renderOrder = 6;
        this.scorch.userData.damageFx = true;
        this.group.add(this.scorch);
      }
    }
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

  /**
   * Backward seek: crater (192) and vent (40) slots wrap independently, so
   * rewrite from the oldest mark whose slot a later mark may have taken -
   * the last `cap` marks of each kind up to t. Future marks left in the
   * other slots are hidden until their impact time.
   */
  _rewind(t) {
    this.resolved = rewindStart(this.sd.marks, this.ventMarks, t, this.resolved,
      this.craterCap, this.vents ? this.ventCap : Infinity);
  }

  update(now) {
    const fx = this.fx;
    if (now < this.lastNow) this._rewind(now + 0.25);
    this.lastNow = now;
    this.resolveUpTo(now + 0.25);
    const st = damageStateAt(fx.timeline, this.id, now, this.state);
    const visible = this.group.visible;
    this._updateSmoke(now);
    if (!visible) {
      if (this.reactorVents) this.reactorVents.visible = false;
      return;
    }
    this.craters.visible = this.craterVertCount > 0;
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
    this._applyRadiators(st.radiator, now);
    this._applyWash(now);

    const w = hullWearAt(fx.timeline, this.id, now, st, this.wearIn, fx.sm?.deathInfo?.[this.id]);
    this.wear.update(w.armor, w.soot, w.heat, w.reach);
    this._updateReactorVents(w);
  }

  dispose() {
    if (this.washGroup) { this.group.remove(this.washGroup); this.washMat.dispose(); this.washGroup = null; }
    this.group.remove(this.craters);
    this.craters.geometry.dispose();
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
    if (this.smoke) { this.fx.scene.remove(this.smoke); this.smoke.geometry.dispose(); }
    if (this.radDamage) {
      for (const e of this.radDamage.meshes) e.mesh.material = this.radDamage.orig;
      for (const p of this.group.userData.radiators || []) p.rotation.x = 0;
      this.radDamage.clone.dispose();
    }
    this.wear?.dispose();
    if (this.scorch) { this.group.remove(this.scorch); this.scorch.geometry.dispose(); }
    for (const e of this.wrecks || []) if (e.rig?.pitch) e.rig.pitch.visible = true;
  }
}

/**
 * World direction a strike's spall leaves along: out of a breach the jet
 * follows the normal; a grazing slug skids along the plating; otherwise
 * the cone sits between the normal and the mirrored approach.
 * @param {Object} m   hit mark (approach is ship-local, toward the attacker)
 * @param {THREE.Vector3} N  world surface normal
 */
export function strikeSpallDir(m, N, out) {
  const B = localBasis(m.shipFwd || [0, 0, 1], _basis, m.shipUp);
  const a = m.approach || [0, 0, 1];
  // incoming travel direction (world): away from the attacker
  _v2.set(
    -(B.x[0] * a[0] + B.y[0] * a[1] + B.z[0] * a[2]),
    -(B.x[1] * a[0] + B.y[1] * a[1] + B.z[1] * a[2]),
    -(B.x[2] * a[0] + B.y[2] * a[1] + B.z[2] * a[2]));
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
    this.uNow = { value: 0 };
    this.lastNow = -Infinity;

    this.planeGeom = new THREE.PlaneGeometry(1, 1);
    this.chunkGeom = chunkGeometry();
    this.craterMat = craterMaterial(this.uNow, { instanced: true });
    this.craterDecalMat = craterMaterial(this.uNow, { instanced: false });
    this.ventMat = ventMaterial();
    this.sparkMat = sparkMaterial(this.uNow);
    this.smokeMat = smokeMaterial(this.uNow);
    this.debrisMat = debrisMaterial(this.uNow);
    this.edgeMat = edgeGlowMaterial();

    this.raycaster = new THREE.Raycaster();
    this.probe = new THREE.Mesh(undefined, new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }));
    this.probe.updateMatrixWorld();
    this._cands = [];
    this._hits = [];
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

  /** Visible dummies so SceneManager.warmUp() compiles every program once. */
  _addWarmObjects() {
    const far = new THREE.Vector3(0, -40000, 0);
    const warm = new THREE.Group();
    warm.position.copy(far);
    const cg = new THREE.InstancedBufferGeometry();
    cg.index = this.planeGeom.index;
    cg.setAttribute('position', this.planeGeom.attributes.position);
    cg.setAttribute('uv', this.planeGeom.attributes.uv);
    cg.setAttribute('aCrater', new THREE.InstancedBufferAttribute(new Float32Array(4), 4));
    warm.add(new THREE.InstancedMesh(cg, this.craterMat, 1));
    const cdg = new THREE.BufferGeometry();
    cdg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(9), 3));
    cdg.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(6), 2));
    cdg.setAttribute('aCrater', new THREE.BufferAttribute(new Float32Array(12), 4));
    warm.add(new THREE.Mesh(cdg, this.craterDecalMat));
    const vg = ventGeometry(1);
    warm.add(new THREE.InstancedMesh(vg, this.ventMat, 1));
    const sg = new THREE.BufferGeometry();
    sg.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3), 3));
    sg.setAttribute('aNorm', new THREE.BufferAttribute(new Float32Array(3), 3));
    sg.setAttribute('aP', new THREE.BufferAttribute(new Float32Array(4), 4));
    warm.add(new THREE.Points(sg, this.sparkMat));
    warm.add(new THREE.Mesh(billboardGeometry(1, ['aS0', 'aS1', 'aS2']), this.smokeMat));
    warm.add(new THREE.Mesh(this.planeGeom, this.edgeMat));
    this._warmWear = createWearMaterial(new HullWear(warm).uniforms);
    this.planeGeom.setAttribute('aConduct', new THREE.BufferAttribute(new Uint8Array(this.planeGeom.attributes.position.count), 1, true));
    warm.add(new THREE.Mesh(this.planeGeom, this._warmWear));
    const ag = new THREE.BufferGeometry();
    ag.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
    warm.add(new THREE.LineSegments(ag, new THREE.LineBasicMaterial({ transparent: true, blending: THREE.AdditiveBlending, depthWrite: false })));
    warm.add(this.shells.warmMesh());
    warm.traverse(o => { o.frustumCulled = false; });
    this.scene.add(warm);
    this._warm = warm;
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
    const count = Math.min(SPALL_BLOCK, m.debris);
    const spread = m.kind === 'torpedo' ? 0.9 : 0.7;
    const speedK = W * (m.kind === 'torpedo' ? 1.3 : 0.8) * (0.7 + 0.35 * m.severity);
    for (let i = 0; i < SPALL_BLOCK; i++) {
      const idx = b * SPALL_BLOCK + i;
      if (i >= count) { this.spall.hide(idx); continue; }
      const r = (k) => hash01(m.seed, 2000 + i, k);
      tangent.set(r(1) - 0.5, r(2) - 0.5, r(3) - 0.5).multiplyScalar(2 * spread);
      dir.copy(N).add(tangent).normalize();
      const sp = speedK * (0.25 + 1.1 * Math.pow(r(4), 1.6));
      vel.copy(baseVel).addScaledVector(dir, sp);
      axis.set(r(5) - 0.5, r(6) - 0.5, r(7) - 0.5).normalize();
      // Spall is torn plating: mostly thin flakes a few metres across on
      // the (8x oversize) hull, a few chunkier bits; only a handful leave
      // glowing, and they cool to bare metal within a second or so.
      const size = W * (0.0025 + 0.009 * Math.pow(r(8), 2.4)) * (0.8 + 0.4 * m.severity);
      const flat = r(9) < 0.7;
      _v.copy(P).addScaledVector(N, W * 0.02);
      const life = SPALL_LIFE * (0.55 + 0.45 * r(10));
      const hot = r(11);
      const heat = (m.kind === 'slug' ? 0.15 + 0.4 * hot * hot : 0.3 + 0.55 * hot * hot);
      this.spall.set(idx, _v, m.t, vel, life, axis, 1 + 5 * r(12),
        size * (flat ? 1.4 : 0.8), size * (flat ? 0.16 + 0.18 * r(13) : 0.6), size * (flat ? 1.0 : 0.8), heat);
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
    this.spall.flush();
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
        position: P, anchor, shipId: m.shipId, dir: strikeSpallDir(m, N, new THREE.Vector3()), kind: m.strike, category: 'damage',
        spawnTime: m.t, scale: impactScale(m, v.W), impactGain: m.impactGain, baseVel
      });
      // A round that punches clean through the hull exits out the far side
      // along its true 3D trajectory (or legacy torpedo breach on narrow hulls)
      const shouldExit = m.throughPenetration === true
        || (m.throughPenetration === undefined && m.strike === 'breach');
      if (shouldExit) {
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
    w.skin = v && v.group === g && v.wear ? v.wear : new HullWear(g, sd.seed);
    return w;
  }

  /** True once a recording is loaded: hit blasts then come from the damage timeline. */
  ownsImpacts() { return !!this.timeline; }

  /**
   * Where a slug / torpedo struck, on the displayed hull: the crater point
   * of its mark (raycast against the hull kit, cached) in world scene
   * units at the impact time, with the outward surface normal. Returns the
   * mark, or null when the round left no mark (or no ship is drawn).
   */
  surfaceFor(ordnanceId, outP, outN) {
    const m = ordnanceId ? this.timeline?.byOrdnance?.get(ordnanceId) : null;
    if (!m) return null;
    const v = this.view(m.shipId);
    if (!v) return null;
    this.markWorld(m, v.resolve(m), outP, outN);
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
    for (let i = 0; i < this.shipIds.length; i++) {
      const v = this.view(this.shipIds[i]);
      if (v) v.update(now);
    }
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
    this.sm._clearBlasts?.('damage');
    this.shells.dispose();
    this.scene.remove(this.spall.mesh);
    this.spall.mesh.dispose();
    this.spall.dispose();
    if (this._warm) { this.scene.remove(this._warm); this._warm = null; }
    for (const m of [this.craterMat, this.craterDecalMat, this.ventMat, this.sparkMat, this.smokeMat, this.debrisMat, this.edgeMat, this.probe.material, this._warmWear]) m.dispose();
    for (const g of [this.planeGeom, this.chunkGeom]) g.dispose();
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
    m.uniforms.uNoise.value = getNoiseTexture();
    return m;
  }
}

/**
 * Split a built hull into big sections along the long axis with ragged
 * cuts: the reactor end is shredded into small chunks (buildDebrisChunks),
 * the rest breaks into one or two large sections that keep their shape.
 * `wear` (DamageFX.wearAt at the detonation) carries the hulk's stripped
 * armour, soot and reactor heat onto each section (HullWear.sectionSkin),
 * so a beaten hull does not snap back to clean livery when it breaks up.
 * @returns {null | {sections: [{mesh, center, cutLo, cutHi, overlay, wear}], shards: [{mesh, center, size}]}}
 */
export function breakHull(shipGroup, rnd, fx, wear = null) {
  const ud = shipGroup.userData;
  const parts = ud.parts || [];
  const mats = ud.materials;
  if (!parts.length || !mats) return null;
  const L = ud.size?.length || 8, W = ud.size?.width || 1.8;
  const rz = ud.reactorPos ? ud.reactorPos.z : -0.3 * L;
  const cutA = rz + L * (0.12 + 0.06 * rnd());
  const cutB = cutA + L * (0.3 + 0.14 * rnd());
  const three = rnd() < 0.65;
  const phase = rnd() * 10;
  const ragged = (p) => (Math.sin(p.center.x * 9.1 / W + phase) + Math.cos(p.center.y * 7.3 / W + phase * 1.3)) * 0.03 * L;
  const aft = [], mid = [], bow = [];
  for (const p of parts) {
    const z = p.center.z + ragged(p);
    // parts right at a tear are vaporised
    const dA = Math.abs(z - cutA), dB = three ? Math.abs(z - cutB) : Infinity;
    if (Math.min(dA, dB) < L * 0.025 && rnd() < 0.55) continue;
    if (z < cutA) aft.push(p);
    else if (three && z < cutB) mid.push(p);
    else bow.push(p);
  }
  const sections = [];
  const make = (list, lo, hi) => {
    if (!list.length) return;
    const centroid = new THREE.Vector3();
    for (const p of list) centroid.add(p.center);
    centroid.divideScalar(list.length);
    const byMat = new Map();
    const all = [];
    for (const p of list) {
      const g = p.geom.clone();
      g.translate(-centroid.x, -centroid.y, -centroid.z);
      if (!byMat.has(p.mat)) byMat.set(p.mat, []);
      byMat.get(p.mat).push(g);
      const bare = new THREE.BufferGeometry();
      bare.setAttribute('position', (g.index ? g.toNonIndexed() : g).attributes.position);
      all.push(bare);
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
    if (!merged) return;
    const mesh = new THREE.Mesh(merged, materials);
    let overlay = null;
    const og = BufferGeometryUtils.mergeGeometries(all, false);
    if (og && fx) {
      const em = fx.createEdgeMaterial();
      em.uniforms.uCutLo.value = lo - centroid.z;
      em.uniforms.uCutHi.value = hi - centroid.z;
      em.uniforms.uEdgeW.value = L * 0.035;
      em.uniforms.uSeed.value = rnd() * 10;
      overlay = new THREE.Mesh(og, em);
      overlay.renderOrder = 8;
      mesh.renderOrder = 7;
      mesh.add(overlay);
    }
    // the hulk's wear, frozen at the detonation, between hull and edge glow
    const skin = wear?.skin ? wear.skin.sectionSkin(list, centroid, wear) : null;
    if (skin) {
      skin.renderOrder = 7.5;
      mesh.add(skin);
    }
    sections.push({ mesh, center: centroid, cutLo: lo, cutHi: hi, overlay, wear: skin, length: list.length });
  };
  if (three) {
    make(mid, cutA, cutB);
    make(bow, cutB, 1e6);
  } else {
    make(bow, cutA, 1e6);
  }
  const shards = aft.length
    ? buildDebrisChunks({ userData: { parts: aft, materials: mats, size: ud.size } }, 6, rnd)
    : [];
  return { sections, shards, cutA, cutB: three ? cutB : null };
}

/** Travel-adjusted time a coilgun hit lands (as BattleLoader.getVisualImpacts). */
export function visualImpactTime(loader, e) {
  const pid = e.data?.projectile_id;
  if (!pid || !loader.projectileHits || !loader.lastProjectileState) return e.timestamp;
  const hit = loader.projectileHits.get(pid);
  const last = loader.lastProjectileState.get(pid);
  if (!hit?.impact_position || !last?.vel || !last.pos) return e.timestamp;
  const dx = hit.impact_position[0] - last.pos[0];
  const dy = hit.impact_position[1] - last.pos[1];
  const dz = hit.impact_position[2] - last.pos[2];
  const speed = Math.hypot(last.vel[0], last.vel[1], last.vel[2]);
  const travel = speed > 0 ? Math.hypot(dx, dy, dz) / speed : 1.0;
  return last.time + travel;
}

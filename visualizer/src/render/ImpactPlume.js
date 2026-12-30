import * as THREE from 'three';
import { HEAT_GLSL, shardTexture } from './DamageLook.js';
import { CURTAIN_ANGLE } from './Particles.js';

/**
 * What a round throws up in the instant it strikes armour, in vacuum:
 *
 *  - vapour: metal and slug that went straight to gas. A thin dome that opens
 *    many times faster than anything solid, blue-white, and is gone within a
 *    tenth of a second or two as it thins out
 *  - the ejecta curtain: molten armour leaving the rim of the growing crater
 *    along a funnel. Every bit of it flies on in a straight line at the speed
 *    it left with, the fast ones first, so the sheet stretches, thins, tears
 *    into threads and the threads into drops, and cools from white to a dull
 *    red and then to grey dust in the sunlight. No air: nothing billows,
 *    nothing slows down, nothing hangs about
 *
 * A slanting round throws most of it on along its own way. One mesh and one
 * draw for a hit; all motion comes from the age alone (seek-safe).
 */

/** Speed of the fastest and the slowest of the sheet, in blast scales per second. */
export const CURTAIN_SPEED = [0.55, 8.5];
/** Seconds the crater goes on throwing: the slow material leaves last. */
export const CURTAIN_LAG_S = 0.09;
export const PLUME_LIFE_S = 2.4;

/** Rows and spokes of the funnel and of the dome (x, y: round the axis, z: 0 slow .. 1 fast, w: which). */
const DETAIL = [[36, 5, 16, 4], [60, 8, 24, 5]];
const _geometry = [];
function plumeGeometry(level) {
  if (_geometry[level]) return _geometry[level];
  const [ca, cu, da, du] = DETAIL[level], at = [], index = [];
  const sheet = (spokes, rows, part) => {
    const first = at.length / 4;
    for (let j = 0; j <= rows; j++) for (let i = 0; i <= spokes; i++) {
      const a = i / spokes * Math.PI * 2;
      at.push(Math.cos(a), Math.sin(a), j / rows, part);
    }
    for (let j = 0; j < rows; j++) for (let i = 0; i < spokes; i++) {
      const p = first + j * (spokes + 1) + i, q = p + spokes + 1;
      index.push(p, p + 1, q, p + 1, q + 1, q);
    }
  };
  sheet(ca, cu, 0);
  sheet(da, du, 1);
  const g = new THREE.BufferGeometry();
  // (three wants a position; the shader works every place out itself)
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(at.length / 4 * 3), 3));
  g.setAttribute('aAt', new THREE.BufferAttribute(new Float32Array(at), 4));
  g.setIndex(index);
  return _geometry[level] = g;
}

const VERTEX = /* glsl */`
  attribute vec4 aAt;
  uniform float uAge, uScale, uSeed, uReach;
  uniform vec2 uAlong;        // how much further it flies along the round's way (x) than back
  varying vec4 vAt;
  varying vec3 vNormalV;
  varying vec3 vToEye;
  varying float vSlow, vRagged;
  #include <common>
  #include <logdepthbuf_pars_vertex>
  float wave(float n, float s) { return sin(n * atan(aAt.y, aAt.x) + s); }
  void main() {
    vAt = aAt;
    vec2 way = aAt.xy;
    float ahead = way.x * uAlong.x;
    vec3 p, n;
    if (aAt.w < 0.5) {
      // Funnel: steeper for the fast, no two spokes alike
      float u = aAt.z, ragged = 0.55 * wave(3.0, uSeed) + 0.30 * wave(7.0, uSeed * 2.3) + 0.25 * wave(12.0, uSeed * 3.1);
      float lean = ${CURTAIN_ANGLE.toFixed(2)} - 0.10 * u + 0.085 * ragged + 0.25 * ahead;
      float speed = mix(${CURTAIN_SPEED[0].toFixed(2)}, ${CURTAIN_SPEED[1].toFixed(2)}, u * u) * (1.0 + 0.24 * ragged * u + 0.55 * ahead);
      float t = max(uAge - ${CURTAIN_LAG_S.toFixed(3)} * (1.0 - u) * (1.0 - u), 0.0);
      vec3 dir = vec3(way * sin(lean), cos(lean));
      p = vec3(way * 0.16 * (0.6 + 0.4 * min(uAge * 20.0, 1.0)), 0.0) + dir * speed * t;
      n = vec3(way * cos(lean), -sin(lean));
      vSlow = 1.0 - u;
      vRagged = ragged;
    } else {
      // Dome of vapour, flat against the plating
      float a = aAt.z * 1.5;
      vec3 dir = vec3(way * sin(a), cos(a));
      p = dir * uReach * uAge * (1.0 + 0.35 * ahead);
      n = dir;
      vSlow = vRagged = 0.0;
    }
    vec4 mv = modelViewMatrix * vec4(p * uScale, 1.0);
    vNormalV = normalMatrix * n;
    vToEye = -mv.xyz;
    gl_Position = projectionMatrix * mv;
    #include <logdepthbuf_vertex>
  }`;

const FRAGMENT = /* glsl */`
  uniform sampler2D uShard;
  uniform float uAge, uSeed, uGain, uLife;
  uniform vec3 uSunlit;
  varying vec4 vAt;
  varying vec3 vNormalV;
  varying vec3 vToEye;
  varying float vSlow, vRagged;
  #include <common>
  #include <logdepthbuf_pars_fragment>
  ${HEAT_GLSL}
  void main() {
    #include <logdepthbuf_fragment>
    vec2 way = dmgDir(vec3(vAt.xy, 0.0)).xy;
    float facing = abs(dot(dmgDir(vNormalV), dmgDir(vToEye)));
    if (vAt.w > 0.5) {
      // Gas: brightest where one looks through most of it, thinner as the cube of its size
      vec4 s = texture2D(uShard, way * 0.33 + uSeed);
      float thin = 1.0 / (1.0 + dmgSq(uAge / 0.035) * (1.0 + uAge / 0.035));
      float body = facing * facing * (0.55 + 0.9 * s.a * (1.0 - facing)) + 0.25 * (1.0 - facing) * s.a;
      float edge = 1.0 - smoothstep(0.80, 1.0, vAt.z);
      vec3 c = mix(vec3(1.10, 1.45, 2.3), vec3(1.25, 0.46, 0.55), clamp(uAge / 0.11, 0.0, 1.0));
      gl_FragColor = vec4(c * body * thin * edge * 1.5 * uGain, 0.0);
      return;
    }
    // Threads along the flight, torn across it: a pattern of launch direction
    // and speed, so it travels with the metal and never slides over it
    float u = 1.0 - vSlow;
    vec4 a = texture2D(uShard, way * (1.35 + 0.06 * u) + uSeed);
    vec4 b = texture2D(uShard, way * 3.10 + vec2(1.9, -1.3) * u + uSeed * 1.7);
    float body = 0.44 * a.a + 0.24 * b.a + 0.18 * b.b + 0.13 + 0.11 * vRagged;
    float torn = 1.0 - exp(-uAge * (4.0 + 7.0 * u));
    float cut = mix(0.16, 0.66, torn);
    float metal = smoothstep(cut, cut + 0.12, body);
    // the sheet thins as it opens; edge-on one looks through more of it
    float spread = uAge * mix(2.2, 9.0, u);
    float depth = metal * 3.2 / (1.0 + spread * spread * 0.75) / max(facing, 0.25);
    depth *= smoothstep(0.0, 0.10, vSlow + 0.02) * smoothstep(0.0, 0.08, u + 0.5 * uAge) * (1.0 - smoothstep(0.35, 0.9, uAge / uLife));
    float alpha = 1.0 - exp(-depth);
    if (alpha < 0.004) discard;
    // thick drops keep their heat, threads lose it
    float heat = 1.55 * exp(-uAge / (0.13 + 0.34 * b.g + 0.26 * vSlow)) * (0.65 + 0.5 * metal);
    vec3 glow = heatRamp(heat) * smoothstep(0.04, 0.22, heat) * uGain;
    vec3 dust = vec3(0.115, 0.108, 0.102) * uSunlit * (0.6 + 0.8 * b.b);
    gl_FragColor = vec4((glow + dust) * alpha, alpha * (1.0 - 0.6 * clamp(heat, 0.0, 1.0)));
  }`;

const _x = new THREE.Vector3(), _y = new THREE.Vector3(), _m = new THREE.Matrix4();

export class ImpactPlume {
  /**
   * @param {Object} o  { dir: outward axis (unit), along: the round's travel or null,
   *   scale: blast scale, reach: dome radius after a second (blast scales), gain, seed, sun: {color}, lite }
   */
  constructor(o) {
    const u = this.uniforms = {
      uShard: { value: shardTexture() }, uAge: { value: 0 }, uScale: { value: o.scale }, uSeed: { value: (o.seed || 0) * 0.137 },
      uReach: { value: o.reach }, uAlong: { value: new THREE.Vector2() }, uGain: { value: Math.min(1.4, 0.55 + 0.45 * (o.gain ?? 1)) },
      uLife: { value: PLUME_LIFE_S }, uSunlit: { value: new THREE.Color(1.3, 1.2, 1.05) }
    };
    this.material = new THREE.ShaderMaterial({
      uniforms: u, vertexShader: VERTEX, fragmentShader: FRAGMENT, side: THREE.DoubleSide, transparent: true, depthWrite: false,
      blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendEquation: THREE.AddEquation
    });
    this.material.forceSinglePass = true;
    this.mesh = new THREE.Mesh(plumeGeometry(o.lite ? 0 : 1), this.material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 36;
    // x: along the plate the way the round went
    const z = o.dir, along = o.along ? _x.copy(o.along).addScaledVector(z, -o.along.dot(z)) : _x.set(0, 0, 0);
    const slant = along.length();
    if (slant < 0.05) along.set(Math.abs(z.x) < 0.8 ? 1 : 0, Math.abs(z.x) < 0.8 ? 0 : 1, 0).addScaledVector(z, -along.dot(z));
    along.normalize();
    _y.crossVectors(z, along);
    this.mesh.quaternion.setFromRotationMatrix(_m.makeBasis(along, _y, z));
    u.uAlong.value.x = slant < 0.05 ? 0 : Math.min(0.9, slant * slant);
  }

  /** @param {number} age seconds since the hit; @param {boolean} big large enough on screen to be seen */
  setAge(age, big = true) {
    this.mesh.visible = big && age >= 0 && age < PLUME_LIFE_S;
    this.uniforms.uAge.value = age;
  }

  dispose() { this.material.dispose(); }
}

/** Release the shared meshes (viewer reload, lost context). */
export function disposeImpactPlumes() { for (const g of _geometry) g?.dispose(); }

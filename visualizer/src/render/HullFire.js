import * as THREE from 'three';
import { getNoiseTexture } from './Textures.js';
import { HEAT_GLSL, shardTexture } from './DamageLook.js';
import { hash01 } from '../DamageTimeline.js';

/**
 * What burns, sparks and arcs at a ship's wounds. Everything here is small
 * and hugs the plating: thin strips and hairlines, no soft billboards, so
 * the look is crisp and the overdraw stays low.
 *
 *  - fire:   sheets of burning gas that well up out of a breach, bend over
 *            and lick along the hull, blue at the root, gold at the tips,
 *            with embers thrown clear. One instance per burning hole.
 *  - arcs:   jagged live current crawling from the torn rim over the plate
 *  - sparks: short streaks along their own line of flight
 *
 * All of it is a pure function of battle time and the ship's seed.
 */

/** Burning holes drawn per ship, the freshest and fiercest first. */
export const FIRE_CAP = 14;
const TONGUES = 9, TONGUE_ROWS = 6, EMBERS = 9;

/** Flame strips (tag 0..1) and embers (tag 1..2) of one hole. */
export function fireGeometry(capacity, mobile = false) {
  const pos = [], index = [];
  const tongues = mobile ? 4 : TONGUES, rows = mobile ? 4 : TONGUE_ROWS, embers = mobile ? 4 : EMBERS;
  for (let i = 0; i < tongues; i++) {
    const k = pos.length / 3, tag = (i + 0.5) / tongues;
    for (let r = 0; r <= rows; r++) pos.push(-1, r / rows, tag, 1, r / rows, tag);
    for (let r = 0; r < rows; r++) {
      const o = k + r * 2;
      index.push(o, o + 1, o + 3, o, o + 3, o + 2);
    }
  }
  const tongueIndices = index.length;
  for (let i = 0; i < embers; i++) {
    const k = pos.length / 3, tag = 1 + (i + 0.5) / embers;
    pos.push(-1, 0, tag, 1, 0, tag, 1, 1, tag, -1, 1, tag);
    index.push(k, k + 1, k + 2, k, k + 2, k + 3);
  }
  const g = new THREE.InstancedBufferGeometry();
  g.userData.tongueIndices = tongueIndices;
  g.setIndex(index);
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  // p.xyz + rim radius; plate normal + burn 0..1; lick direction + seed
  for (const name of ['aRoot', 'aUp', 'aLick']) {
    g.setAttribute(name, new THREE.InstancedBufferAttribute(new Float32Array(capacity * 4), 4).setUsage(THREE.DynamicDrawUsage));
  }
  g.instanceCount = 0;
  return g;
}

export function fireMaterial(uNow) {
  return new THREE.ShaderMaterial({
    uniforms: { uNow, uNoise: { value: getNoiseTexture() }, uShard: { value: shardTexture() } },
    vertexShader: /* glsl */`
      attribute vec4 aRoot;
      attribute vec4 aUp;
      attribute vec4 aLick;
      uniform float uNow;
      varying vec4 vFlame;     // across, along, seed, strength
      varying vec2 vKind;      // ember heat (0 = flame), age of the tongue
      #include <common>
      #include <logdepthbuf_pars_vertex>
      ${HEAT_GLSL}
      void main() {
        float tag = position.z, R = aRoot.w, burn = aUp.w, seed = aLick.w;
        bool ember = tag > 1.0;
        float f = fract(tag);
        // Each tongue lives for its own beat, then another takes its place
        float period = ember ? 1.1 + 0.9 * dmgHash(f * 31.0 + seed) : 0.55 + 0.5 * dmgHash(f * 17.0 + seed);
        float phase = uNow / period + f * 5.3 + seed;
        float cyc = floor(phase), t = phase - cyc;
        float k = seed * 3.1 + f * 57.0 + cyc * 1.37;
        float h1 = dmgHash(k), h2 = dmgHash(k + 11.3), h3 = dmgHash(k + 23.9), h4 = dmgHash(k + 41.7);
        vec3 N = aUp.xyz, T = aLick.xyz, B = cross(N, T);
        float ang = 6.283185 * (f + 0.16 * (h1 - 0.5)) ;
        vec3 rimDir = T * cos(ang) + B * sin(ang);
        // The sheet follows the plate downstream of the round
        vec3 along = dmgDir(rimDir * 0.75 + T * (0.55 + 0.5 * h2) + B * (h3 - 0.5) * 0.7);
        vec3 p, d;
        float u = position.y, strength, width;
        if (ember) {
          float fl = t * period;
          vec3 dir = dmgDir(N * (0.55 + h1) + along * (0.4 + 0.9 * h2) + B * (h4 - 0.5));
          float v = R * (1.3 + 3.4 * h3);
          float tail = min(fl, 0.055 + 0.05 * h1);
          p = aRoot.xyz + rimDir * R * 0.5 + dir * v * (fl - tail * (1.0 - u));
          d = dir;
          width = R * (0.016 + 0.018 * h4);
          strength = step(h2, burn * 1.15) * (1.0 - t) * smoothstep(0.0, 0.04, t);
          vKind = vec2(1.25 * (1.0 - t) + 0.12, t);
        } else {
          float grow = t * (2.0 - t);
          float len = R * (0.9 + 2.3 * h2) * (0.35 + 0.65 * burn) * (0.45 + 0.75 * grow);
          float lift = R * (0.28 + 0.62 * h3) * (0.5 + 0.5 * burn);
          float lp = 1.0 - (1.0 - u) * (1.0 - u);
          float wob = sin(u * 5.0 - uNow * 9.0 + k) * 0.10 * u;
          p = aRoot.xyz + rimDir * R * 0.62 + N * (lift * lp + R * 0.02)
            + along * len * (u * 0.55 + 0.45 * u * u) + cross(N, along) * len * wob;
          d = N * lift * 2.0 * (1.0 - u) + along * len * (0.55 + 0.9 * u);
          width = R * (0.20 + 0.22 * h4) * (0.30 + 1.75 * u - 0.75 * u * u);
          strength = burn * smoothstep(0.0, 0.16, t) * (1.0 - smoothstep(0.55, 1.0, t)) * (0.55 + 0.6 * h1);
          strength *= step(h3 * 0.75, burn);
          vKind = vec2(0.0, t);
        }
        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        vec3 dv = mat3(modelViewMatrix) * d;
        // The strip turns about its own line to face the eye
        vec3 side = cross(dmgDir(dv), dmgDir(-mv.xyz));
        float s = length(side);
        float scale = length(modelViewMatrix[0].xyz);
        // never thinner than about a pixel, but dimmer instead
        float px = -mv.z / max(projectionMatrix[1].y * 520.0, 1.0);
        float w = width * scale, wide = max(w, px * 0.8);
        mv.xyz += (s > 1e-4 ? side / max(s, 1e-4) : vec3(1.0, 0.0, 0.0)) * position.x * wide;
        strength *= w / max(wide, 1e-9);
        if (!ember) strength *= 0.35 + 0.65 * smoothstep(0.08, 0.5, s);
        vFlame = vec4(position.x, u, h1 * 7.0 + seed + f * 3.0, strength);
        gl_Position = projectionMatrix * mv;
        if (strength < 0.004) gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: /* glsl */`
      uniform float uNow;
      uniform sampler2D uNoise;
      uniform sampler2D uShard;
      varying vec4 vFlame;
      varying vec2 vKind;
      #include <common>
      #include <logdepthbuf_pars_fragment>
      ${HEAT_GLSL}
      void main() {
        #include <logdepthbuf_fragment>
        float x = vFlame.x, y = vFlame.y, a = vFlame.w;
        if (vKind.x > 0.0) {
          float w = 0.25 + 0.75 * y;
          float body = max(0.0, 1.0 - x * x / (w * w)) * smoothstep(0.0, 0.7, y) * (1.0 - smoothstep(0.80, 1.0, y));
          gl_FragColor = vec4(heatRamp(vKind.x) * body * a * 1.5, 0.0);
          return;
        }
        // Gas runs out along the sheet; its edge is torn, not blurred
        float n = texture2D(uNoise, vec2(x * 0.11 + vFlame.z * 0.37, y * 0.30 - uNow * 0.62)).r;
        float fil = texture2D(uShard, vec2(x * 0.16 + vFlame.z * 0.53 + 0.05 * n, y * 0.11 - uNow * 0.27)).a;
        float body = 0.60 * n + 0.72 * fil - 0.36 * x * x - 0.42 * y * y - 0.14 * vKind.y - 0.04;
        float flame = smoothstep(0.08, 0.26, body) * (1.0 - smoothstep(0.62, 1.0, abs(x))) * smoothstep(0.0, 0.12, y) * (1.0 - smoothstep(0.85, 1.0, y));
        float hot = smoothstep(0.26, 0.62, body);
        if (flame * a < 0.004) discard;
        // blue where it leaves the metal, then gold, deep orange at the tips
        vec3 col = mix(vec3(1.25, 0.235, 0.022), vec3(2.3, 1.02, 0.20), hot * (1.0 - 0.6 * y));
        col = mix(col, vec3(0.72, 0.07, 0.008), smoothstep(0.45, 1.0, y) * (1.0 - hot));
        float root = 1.0 - smoothstep(0.04, 0.30, y + 0.16 * (fil - 0.4));
        col = mix(col, vec3(0.10, 0.26, 1.05), root * 0.8);
        gl_FragColor = vec4(col * flame * a * (0.35 + 0.65 * hot) * (0.35 + 0.65 * smoothstep(0.05, 0.42, y)), 0.0);
      }`,
    side: THREE.DoubleSide, transparent: true, depthWrite: false,
    blending: THREE.AdditiveBlending, premultipliedAlpha: true
  });
}

// ---------------------------------------------------------------------------
// Sparks: streaks along the line of flight
// ---------------------------------------------------------------------------
/** `count` four-vertex streaks; position.x across, position.y tail to head. */
export function sparkGeometry(count) {
  const g = new THREE.BufferGeometry();
  const n = count * 4;
  const corner = new Float32Array(n * 2), index = [];
  for (let i = 0; i < count; i++) {
    corner.set([-1, 0, 1, 0, 1, 1, -1, 1], i * 8);
    index.push(i * 4, i * 4 + 1, i * 4 + 2, i * 4, i * 4 + 2, i * 4 + 3);
  }
  g.setIndex(index);
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
  g.setAttribute('aCorner', new THREE.BufferAttribute(corner, 2));
  g.setAttribute('aNorm', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
  g.setAttribute('aP', new THREE.BufferAttribute(new Float32Array(n * 4), 4));
  return g;
}

export function sparkMaterial(uNow) {
  return new THREE.ShaderMaterial({
    uniforms: { uNow, uLevel: { value: 0 }, uSize: { value: 0.1 }, uSpeed: { value: 1 } },
    vertexShader: /* glsl */`
      attribute vec2 aCorner;
      attribute vec3 aNorm;
      attribute vec4 aP;       // seed, emitter, period, weight
      uniform float uNow;
      uniform float uLevel;
      uniform float uSize;
      uniform float uSpeed;
      varying vec3 vColor;
      varying vec2 vAt;
      #include <common>
      #include <logdepthbuf_pars_vertex>
      ${HEAT_GLSL}
      void main() {
        float P = aP.z;
        float tt = uNow + aP.y * 0.618 * P;
        float cyc = floor(tt / P);
        float a = tt - cyc * P;
        float gate = step(dmgHash(aP.y * 17.0 + cyc * 3.7), uLevel * aP.w * 0.9);
        float life = 0.25 + 0.55 * dmgHash(aP.x * 91.0 + cyc);
        float la = a - dmgHash(aP.x * 13.0 + cyc * 1.3) * 0.12;
        vec3 rnd = vec3(dmgHash(aP.x * 7.1 + cyc * 1.7), dmgHash(aP.x * 3.3 + cyc * 2.9), dmgHash(aP.x * 5.9 + cyc * 4.3)) * 2.0 - 1.0;
        vec3 dir = dmgDir(aNorm * 1.05 + rnd);
        float speed = uSpeed * (0.35 + 1.5 * dmgSq(dmgHash(aP.x * 2.3 + cyc * 5.1)));
        // head and tail of the streak on the same flight, nothing slows it
        float fl = max(la - (1.0 - aCorner.y) * 0.085, 0.0);
        vec3 p = position + dir * speed * fl;
        float f = clamp(la / life, 0.0, 1.0);
        float alpha = gate * step(0.0, la) * step(la, life) * (1.0 - f * f);
        vColor = mix(vec3(3.2, 3.4, 4.0), heatRamp(1.15 - 0.95 * f), smoothstep(0.0, 0.22, f)) * alpha;
        vAt = aCorner;
        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        vec3 dv = mat3(modelViewMatrix) * dir;
        vec3 side = cross(dmgDir(dv), dmgDir(-mv.xyz));
        float s = length(side);
        float w = uSize * length(modelViewMatrix[0].xyz);
        float wide = max(w, -mv.z / max(projectionMatrix[1].y * 520.0, 1.0));
        vColor *= w / max(wide, 1e-9);
        mv.xyz += (s > 1e-4 ? side / max(s, 1e-4) : vec3(1.0, 0.0, 0.0)) * aCorner.x * wide;
        gl_Position = projectionMatrix * mv;
        if (alpha <= 0.0) gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: /* glsl */`
      varying vec3 vColor;
      varying vec2 vAt;
      #include <logdepthbuf_pars_fragment>
      void main() {
        #include <logdepthbuf_fragment>
        // a drop: round head, thinning tail
        float w = 0.22 + 0.78 * vAt.y;
        float body = max(0.0, 1.0 - vAt.x * vAt.x / (w * w)) * vAt.y * (1.0 - smoothstep(0.80, 1.0, vAt.y + 0.10 * vAt.x * vAt.x));
        gl_FragColor = vec4(vColor * body * 1.6, 0.0);
      }`,
    side: THREE.DoubleSide, transparent: true, depthWrite: false,
    blending: THREE.AdditiveBlending, premultipliedAlpha: true
  });
}

// ---------------------------------------------------------------------------
// Arcs: jagged ribbons, re-struck ARC_HZ times a second
// ---------------------------------------------------------------------------
export const ARCS = 5, ARC_POINTS = 11, ARC_HZ = 11;

/** ARCS ribbons of ARC_POINTS points; two vertices per point. */
export function arcGeometry() {
  const n = ARCS * ARC_POINTS * 2, index = [];
  for (let a = 0; a < ARCS; a++) {
    for (let i = 0; i + 1 < ARC_POINTS; i++) {
      const o = (a * ARC_POINTS + i) * 2;
      index.push(o, o + 1, o + 3, o, o + 3, o + 2);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setIndex(index);
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
  g.setAttribute('aDir', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
  const at = new Float32Array(n * 3);
  for (let a = 0, v = 0; a < ARCS; a++) {
    for (let i = 0; i < ARC_POINTS; i++) for (const side of [-1, 1]) { at.set([side, i / (ARC_POINTS - 1), a], v * 3); v++; }
  }
  g.setAttribute('aAt', new THREE.BufferAttribute(at, 3));   // across, along, arc number
  return g;
}

export function arcMaterial(uNow) {
  return new THREE.ShaderMaterial({
    uniforms: { uNow, uWidth: { value: 0.03 } },
    vertexShader: /* glsl */`
      attribute vec3 aDir;
      attribute vec3 aAt;
      uniform float uNow;
      uniform float uWidth;
      varying vec3 vArc;
      #include <common>
      #include <logdepthbuf_pars_vertex>
      ${HEAT_GLSL}
      void main() {
        vec4 mv = modelViewMatrix * vec4(position, 1.0);
        vec3 dv = mat3(modelViewMatrix) * aDir;
        vec3 side = cross(dmgDir(dv), dmgDir(-mv.xyz));
        float s = length(side);
        // brightest as it strikes, gone before the next one
        float t = fract(uNow * ${ARC_HZ}.0 + aAt.z * 0.37);
        float level = (1.0 - 0.75 * t) * (0.8 + 0.2 * sin(uNow * 190.0 + aAt.z * 2.0));
        float w = uWidth * length(modelViewMatrix[0].xyz);
        float wide = max(w, -2.6 * mv.z / max(projectionMatrix[1].y * 520.0, 1.0));
        mv.xyz += (s > 1e-4 ? side / max(s, 1e-4) : vec3(1.0, 0.0, 0.0)) * aAt.x * wide;
        vArc = vec3(aAt.xy, level * clamp(w / max(wide, 1e-9), 0.25, 1.0));
        gl_Position = projectionMatrix * mv;
        if (dot(aDir, aDir) < 1e-20) gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: /* glsl */`
      varying vec3 vArc;
      #include <logdepthbuf_pars_fragment>
      void main() {
        #include <logdepthbuf_fragment>
        float x = abs(vArc.x);
        // white thread in a violet-blue sheath, a hot spot at both feet
        float foot = 1.0 - smoothstep(0.0, 0.14, min(vArc.y, 1.0 - vArc.y));
        float thread = 1.0 - smoothstep(0.05, 0.17 + 0.22 * foot, x);
        float sheath = (1.0 - x) * (1.0 - x);
        vec3 col = vec3(3.8, 4.3, 5.6) * thread + vec3(0.22, 0.30, 1.25) * sheath * sheath * (0.6 + 1.4 * foot);
        gl_FragColor = vec4(col * vArc.z, 0.0);
      }`,
    side: THREE.DoubleSide, transparent: true, depthWrite: false,
    blending: THREE.AdditiveBlending, premultipliedAlpha: true
  });
}

const _t1 = [0, 0, 0], _t2 = [0, 0, 0];

/**
 * Strike the arcs of battle time `now` into `g`: each springs from the rim
 * of a wound, hops along the plate and earths itself a little way off.
 * @param {Array<{p, n, rim}>} feet  wounds (hull-local point, normal, rim radius)
 * @returns {boolean} whether any arc burns
 */
export function strikeArcs(g, feet, seed, now, level, W) {
  const pos = g.attributes.position.array, dir = g.attributes.aDir.array;
  let any = false;
  for (let a = 0; a < ARCS; a++) {
    const base = a * ARC_POINTS * 6;
    const em = feet.length ? feet[a % feet.length] : null;
    const cyc = Math.floor(now * ARC_HZ + a * 0.37);
    if (!em || hash01(seed, 600 + a, cyc) >= level * 0.5) { dir.fill(0, base, base + ARC_POINTS * 6); continue; }
    any = true;
    const { p, n } = em;
    // tangent frame at the wound
    const flat = Math.abs(n.x) > 0.8;
    const rx = flat ? 0 : 1, ry = flat ? 1 : 0;
    _t1[0] = -n.z * ry; _t1[1] = n.z * rx; _t1[2] = n.x * ry - n.y * rx;
    const l = Math.hypot(_t1[0], _t1[1], _t1[2]) || 1;
    for (let k = 0; k < 3; k++) _t1[k] /= l;
    _t2[0] = n.y * _t1[2] - n.z * _t1[1]; _t2[1] = n.z * _t1[0] - n.x * _t1[2]; _t2[2] = n.x * _t1[1] - n.y * _t1[0];
    // The foot crawls round the rim from strike to strike
    const walk = hash01(seed, 700 + a) * 6.283 + now * (hash01(seed, 710 + a) < 0.5 ? -1.6 : 1.6);
    const rim = em.rim || W * 0.03;
    const hop = W * (0.05 + 0.13 * hash01(seed, 800 + a, cyc));
    const turn = (hash01(seed, 820 + a, cyc) - 0.5) * 1.7;
    const c0 = Math.cos(walk), s0 = Math.sin(walk), c1 = Math.cos(walk + turn), s1 = Math.sin(walk + turn);
    let lx = 0, ly = 0, lz = 0;
    for (let i = 0; i < ARC_POINTS; i++) {
      const u = i / (ARC_POINTS - 1), end = i === 0 || i === ARC_POINTS - 1;
      const j1 = end ? 0 : (hash01(seed, 900 + a * 32 + i, cyc) - 0.5) * hop * 0.42;
      const j2 = end ? 0 : (hash01(seed, 1100 + a * 32 + i, cyc) - 0.5) * hop * 0.42;
      const x = rim * c0 + hop * c1 * u - s1 * j1, y = rim * s0 + hop * s1 * u + c1 * j1;
      const h = W * 0.006 + Math.sin(Math.PI * u) * hop * 0.24 + Math.max(0, j2 * 0.6);
      const o = base + i * 6;
      const qx = p.x + _t1[0] * x + _t2[0] * y + n.x * h;
      const qy = p.y + _t1[1] * x + _t2[1] * y + n.y * h;
      const qz = p.z + _t1[2] * x + _t2[2] * y + n.z * h;
      pos[o] = pos[o + 3] = qx; pos[o + 1] = pos[o + 4] = qy; pos[o + 2] = pos[o + 5] = qz;
      if (i > 0) {
        // a joint points along the segment that reaches it, the foot along the first
        for (const b of i === 1 ? [o - 6, o] : [o]) {
          dir[b] = dir[b + 3] = qx - lx; dir[b + 1] = dir[b + 4] = qy - ly; dir[b + 2] = dir[b + 5] = qz - lz;
        }
      }
      lx = qx; ly = qy; lz = qz;
    }
  }
  g.attributes.position.needsUpdate = true;
  g.attributes.aDir.needsUpdate = true;
  return any;
}

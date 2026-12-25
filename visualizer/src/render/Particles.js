import * as THREE from 'three';
import { getStarTexture, getStreakTexture } from './Textures.js';
import { Ribbon } from './Trails.js';

/**
 * GPU particle primitives. All motion is evaluated in the vertex shader
 * from per-particle initial state and a single age uniform, so a burst of
 * thousands of particles costs one uniform write per frame and scrubs
 * freely in either direction on the timeline.
 */

const ADDITIVE = {
  transparent: true,
  depthWrite: false,
  blending: THREE.CustomBlending,
  blendSrc: THREE.OneFactor,
  blendDst: THREE.OneFactor,
  blendEquation: THREE.AddEquation
};

// Drag-integrated displacement: v(t) = v0 e^{-kt}, x(t) = v0 (1 - e^{-kt}) / k
const MOTION_GLSL = /* glsl */`
  vec3 dragPos(vec3 v0, float k, float age) {
    return k > 1e-4 ? v0 * (1.0 - exp(-k * age)) / k : v0 * age;
  }
  vec3 dragVel(vec3 v0, float k, float age) {
    return v0 * exp(-k * age);
  }
`;

function randomDirection(rnd, out) {
  const theta = rnd() * Math.PI * 2;
  const phi = Math.acos(2 * rnd() - 1);
  out.set(Math.sin(phi) * Math.cos(theta), Math.sin(phi) * Math.sin(theta), Math.cos(phi));
  return out;
}

/** Half angle of an ejecta curtain about the blast's axis (radians) and how much it varies. */
export const CURTAIN_ANGLE = 0.86, CURTAIN_SPREAD = 0.13;

/**
 * Turn a random direction `d` into the one the i-th fragment of a burst takes.
 * With `curtain` two in three leave along a thin cone round `axis`: what a
 * hypervelocity hit digs up flies off as one sheet that opens like a funnel.
 * The rest crowd round the axis (`cone` 0..1). Draws no random numbers.
 * @returns {boolean} whether it is part of the curtain
 */
export function aimFragment(d, axis, cone, i, curtain) {
  if (curtain && i % 3) {
    const along = d.dot(axis);
    d.addScaledVector(axis, -along);
    const l = d.length();
    if (l > 1e-4) {
      const a = CURTAIN_ANGLE + CURTAIN_SPREAD * along;
      d.multiplyScalar(Math.sin(a) / l).addScaledVector(axis, Math.cos(a));
      return true;
    }
  }
  // every fourth one flies wide, or a tight cone looks like a broom
  d.lerp(axis, cone * (i % 4 ? 1 : 0.72)).normalize();
  return false;
}

/**
 * Point sparks: hot pinpoints that fly out, slow under drag and cool from
 * white through orange to dark red.
 *
 * @param {Object} o
 *   count, speed [min,max], life [min,max], size (world units at 1 unit
 *   distance scale), drag, spread (initial volume radius), dir (optional
 *   bias direction), cone (0..1 how tightly to follow dir), curtain (aimFragment),
 *   hot, cool colors
 */
/** Widest a streak is drawn, as a view angle (radians): see StreakBurst's vertex shader. */
export const STREAK_MAX_RAD = 0.008;
/** Largest spark sprite (px, before the device pixel ratio): a spark passing the lens is a glint, not a disc. */
export const SPARK_MAX_PX = 40;

/** Share of the speed range a fragment gets from its random number: a curtain stays together. */
const fragmentSpeed = (r, power, sheet) => sheet ? 0.30 + 0.34 * r : Math.pow(r, power);

export class SparkBurst {
  constructor(o) {
    const count = o.count;
    const rnd = o.rnd || Math.random;
    const pos = new Float32Array(count * 3);
    const vel = new Float32Array(count * 3);
    const seed = new Float32Array(count);
    const life = new Float32Array(count);
    const d = new THREE.Vector3();
    const bias = o.dir ? o.dir.clone().normalize() : null;
    for (let i = 0; i < count; i++) {
      randomDirection(rnd, d);
      const sheet = !!bias && aimFragment(d, bias, o.cone ?? 0.6, i, o.curtain);
      const spread = (o.spread || 0) * Math.cbrt(rnd());
      pos[i * 3] = d.x * spread; pos[i * 3 + 1] = d.y * spread; pos[i * 3 + 2] = d.z * spread;
      const s = o.speed[0] + (o.speed[1] - o.speed[0]) * fragmentSpeed(rnd(), 1.5, sheet);
      vel[i * 3] = d.x * s + (o.baseVel?.x || 0);
      vel[i * 3 + 1] = d.y * s + (o.baseVel?.y || 0);
      vel[i * 3 + 2] = d.z * s + (o.baseVel?.z || 0);
      seed[i] = rnd();
      life[i] = o.life[0] + (o.life[1] - o.life[0]) * rnd();
    }
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geom.setAttribute('aVel', new THREE.BufferAttribute(vel, 3));
    geom.setAttribute('aSeed', new THREE.BufferAttribute(seed, 1));
    geom.setAttribute('aLife', new THREE.BufferAttribute(life, 1));

    this.material = new THREE.ShaderMaterial({
      uniforms: {
        uAge: { value: -1 },
        uSize: { value: o.size },
        uDrag: { value: o.drag ?? 0.6 },
        uHot: { value: new THREE.Color(...(o.hot || [1.6, 1.5, 1.4])) },
        uWarm: { value: new THREE.Color(...(o.warm || [1.4, 0.7, 0.25])) },
        uCool: { value: new THREE.Color(...(o.cool || [0.5, 0.08, 0.02])) },
        uMap: { value: getStarTexture() },
        uIntensity: { value: o.intensity ?? 1 },
        uPixelRatio: { value: 1 }
      },
      vertexShader: /* glsl */`
        attribute vec3 aVel;
        attribute float aSeed;
        attribute float aLife;
        uniform float uAge;
        uniform float uSize;
        uniform float uDrag;
        uniform float uPixelRatio;
        uniform vec3 uHot;
        uniform vec3 uWarm;
        uniform vec3 uCool;
        varying vec3 vColor;
        varying float vAlpha;
        ${MOTION_GLSL}
        #include <common>
  #include <logdepthbuf_pars_vertex>
        void main() {
          float age = max(uAge, 0.0);
          float f = clamp(age / aLife, 0.0, 1.0);
          vec3 p = position + dragPos(aVel, uDrag, age);
          // tiny tumble so the cloud isn't a perfect radial burst
          float w = age * (0.8 + aSeed) + aSeed * 6.2831;
          p += vec3(sin(w), cos(w * 1.3), sin(w * 0.7)) * aSeed * 0.03 * uSize;
          vec4 mv = modelViewMatrix * vec4(p, 1.0);
          gl_Position = projectionMatrix * mv;
          float fade = uAge < 0.0 ? 0.0 : (1.0 - f) * (1.0 - f);
          // tumbling chips catch and lose the light
          vAlpha = fade * (0.55 + 0.45 * sin(age * (5.0 + 13.0 * aSeed) + aSeed * 40.0));
          // colour cools with normalised age; a few stay hot longer
          float cool = smoothstep(0.0, 0.55 + aSeed * 0.4, f);
          vColor = mix(mix(uHot, uWarm, smoothstep(0.0, 0.5, cool)), uCool, smoothstep(0.45, 1.0, cool));
          // (sizes are in the object's own units: a burst under a scaled
          // group - a hull's draw scale, render/Scale.js - scales with it)
          float objScale = length(modelMatrix[0].xyz);
          gl_PointSize = clamp(uSize * objScale * (0.55 + aSeed * 0.9) * (1.0 - 0.45 * f) * (400.0 / max(1e-4, -mv.z)), 1.0, ${SPARK_MAX_PX.toFixed(1)}) * uPixelRatio;
          #include <logdepthbuf_vertex>
        }`,
      fragmentShader: /* glsl */`
        uniform sampler2D uMap;
        uniform float uIntensity;
        varying vec3 vColor;
        varying float vAlpha;
        #include <logdepthbuf_pars_fragment>
        void main() {
          #include <logdepthbuf_fragment>
          float a = texture2D(uMap, gl_PointCoord).a * vAlpha;
          gl_FragColor = vec4(vColor * a * uIntensity, 1.0);
        }`,
      ...ADDITIVE
    });
    this.points = new THREE.Points(geom, this.material);
    this.points.frustumCulled = false;
    this.points.renderOrder = 30;
    this.object = this.points;
    this.maxLife = o.life[1];
  }

  setAge(age) {
    this.material.uniforms.uAge.value = age;
    this.points.visible = age >= 0 && age <= this.maxLife;
  }

  dispose() {
    this.points.geometry.dispose();
    this.material.dispose();
  }
}

/**
 * Glowing fragments that draw their own path behind them: each streak runs
 * from where the fragment is to where it was `trail` seconds ago, along the
 * dragged flight path, so a trail is long while the fragment is fast, bunches
 * up as it slows and always points the way it went, from any angle. Instanced
 * quads laid between the two projected ends in the vertex shader.
 */
export class StreakBurst {
  constructor(o) {
    const count = o.count;
    const rnd = o.rnd || Math.random;
    const base = new THREE.PlaneGeometry(1, 1);
    const geom = new THREE.InstancedBufferGeometry();
    geom.index = base.index;
    geom.setAttribute('position', base.attributes.position);
    geom.setAttribute('uv', base.attributes.uv);
    const pos = new Float32Array(count * 3);
    const vel = new Float32Array(count * 3);
    const seed = new Float32Array(count);
    const life = new Float32Array(count);
    const d = new THREE.Vector3();
    const bias = o.dir ? o.dir.clone().normalize() : null;
    for (let i = 0; i < count; i++) {
      randomDirection(rnd, d);
      const sheet = !!bias && aimFragment(d, bias, o.cone ?? 0.6, i, o.curtain);
      const spread = (o.spread || 0) * Math.cbrt(rnd());
      pos[i * 3] = d.x * spread; pos[i * 3 + 1] = d.y * spread; pos[i * 3 + 2] = d.z * spread;
      const s = o.speed[0] + (o.speed[1] - o.speed[0]) * fragmentSpeed(rnd(), 1.3, sheet);
      vel[i * 3] = d.x * s + (o.baseVel?.x || 0);
      vel[i * 3 + 1] = d.y * s + (o.baseVel?.y || 0);
      vel[i * 3 + 2] = d.z * s + (o.baseVel?.z || 0);
      seed[i] = rnd();
      life[i] = o.life[0] + (o.life[1] - o.life[0]) * rnd();
    }
    geom.setAttribute('aPos0', new THREE.InstancedBufferAttribute(pos, 3));
    geom.setAttribute('aVel', new THREE.InstancedBufferAttribute(vel, 3));
    geom.setAttribute('aSeed', new THREE.InstancedBufferAttribute(seed, 1));
    geom.setAttribute('aLife', new THREE.InstancedBufferAttribute(life, 1));
    geom.instanceCount = count;

    this.material = new THREE.ShaderMaterial({
      uniforms: {
        uAge: { value: -1 },
        uTrail: { value: o.trail },
        uPixel: Ribbon.pixelWorld,
        uWidth: { value: o.width },
        uDrag: { value: o.drag ?? 0.5 },
        uHot: { value: new THREE.Color(...(o.hot || [1.8, 1.7, 1.5])) },
        uWarm: { value: new THREE.Color(...(o.warm || [1.5, 0.75, 0.3])) },
        uCool: { value: new THREE.Color(...(o.cool || [0.6, 0.1, 0.03])) },
        uMap: { value: getStreakTexture() },
        uIntensity: { value: o.intensity ?? 1 }
      },
      vertexShader: /* glsl */`
        attribute vec3 aPos0;
        attribute vec3 aVel;
        attribute float aSeed;
        attribute float aLife;
        uniform float uAge;
        uniform float uTrail;
        uniform float uPixel;     // scene units per pixel at unit distance
        uniform float uWidth;
        uniform float uDrag;
        uniform vec3 uHot;
        uniform vec3 uWarm;
        uniform vec3 uCool;
        varying vec2 vUv;
        varying vec3 vColor;
        varying vec3 vCool;
        varying float vAlpha;
        ${MOTION_GLSL}
        #include <common>
  #include <logdepthbuf_pars_vertex>
        void main() {
          float age = max(uAge, 0.0);
          float f = clamp(age / aLife, 0.0, 1.0);
          // never longer than the path flown: trails grow out of the blast
          float then = max(age - uTrail * (0.35 + 1.3 * aSeed), 0.0);
          vec4 B = modelViewMatrix * vec4(aPos0 + dragPos(aVel, uDrag, age), 1.0);
          vec4 A = modelViewMatrix * vec4(aPos0 + dragPos(aVel, uDrag, then), 1.0);
          // clip to the near plane: at real size the lens can sit inside the blast
          float zc = 1.02 * projectionMatrix[3][2] / (1.0 - projectionMatrix[2][2]);
          float cut = step(zc, A.z) * step(zc, B.z);
          float span = B.z - A.z;
          if (A.z > zc && B.z <= zc) A = mix(A, B, clamp((zc - A.z) / min(span, -1e-9), 0.0, 1.0));
          if (B.z > zc && A.z <= zc) B = mix(B, A, clamp((B.z - zc) / max(span, 1e-9), 0.0, 1.0));
          vec2 d = B.xy / max(-B.z, 1e-9) - A.xy / max(-A.z, 1e-9);
          float dl = length(d);
          d = dl > 1e-7 ? d / dl : vec2(1.0, 0.0);
          vec4 pv = mix(A, B, uv.x);
          // A streak is a line of light, not a slab: its width is capped at
          // STREAK_MAX_RAD of view angle (about 5 px on a 720p frame). At
          // real size a camera can sit INSIDE a reactor blast, where the
          // nearest streaks (tens of metres wide) filled the frame with bars.
          // Nor does it thin out below a pixel: it dims instead.
          float dist = max(1e-9, -pv.z);
          float wid = uWidth * (0.6 + aSeed * 0.7) * length(modelMatrix[0].xyz);
          float least = 1.5 * uPixel * dist;
          float cover = clamp(wid / least, 0.35, 1.0);
          wid = clamp(wid, least, max(least, ${STREAK_MAX_RAD.toFixed(4)} * dist));
          pv.xy += (d * position.x * 0.5 + vec2(-d.y, d.x) * position.y) * wid;
          gl_Position = projectionMatrix * pv;
          vUv = uv;
          float fade = uAge < 0.0 ? 0.0 : pow(1.0 - f, 1.4) * smoothstep(0.0, 0.06, age);
          vAlpha = fade * cover * (1.0 - cut);
          float cool = smoothstep(0.0, 0.5 + aSeed * 0.45, f);
          vColor = mix(mix(uHot, uWarm, smoothstep(0.0, 0.5, cool)), uCool, smoothstep(0.5, 1.0, cool));
          vCool = mix(uWarm, uCool, smoothstep(0.0, 0.6, cool));
          if (vAlpha <= 0.002) gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
          #include <logdepthbuf_vertex>
        }`,
      fragmentShader: /* glsl */`
        uniform sampler2D uMap;
        uniform float uIntensity;
        varying vec2 vUv;
        varying vec3 vColor;
        varying vec3 vCool;
        varying float vAlpha;
        #include <logdepthbuf_pars_fragment>
        void main() {
          #include <logdepthbuf_fragment>
          float a = texture2D(uMap, vUv).a * vAlpha;
          // the trail is older, cooler light than its head
          gl_FragColor = vec4(mix(vCool, vColor, vUv.x * vUv.x) * a * uIntensity, 1.0);
        }`,
      side: THREE.DoubleSide,
      ...ADDITIVE
    });
    this.mesh = new THREE.Mesh(geom, this.material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 31;
    this.object = this.mesh;
    this.maxLife = o.life[1];
  }

  setAge(age) {
    this.material.uniforms.uAge.value = age;
    this.mesh.visible = age >= 0 && age <= this.maxLife;
  }

  dispose() {
    this.mesh.geometry.dispose();
    this.material.dispose();
  }
}

/**
 * The flash of a blast: a pinpoint far over white, a halo that falls off like
 * light does (not a disc), four diffraction spikes and, for the big ones, an
 * anamorphic streak. One camera-facing quad.
 */
export class Flare {
  /**
   * @param {Object} o  { tint [r,g,b] halo and spikes, spin (radians), wide 0..1
   *                      anamorphic streak, star 0..1 spikes }
   */
  constructor(o) {
    this.material = new THREE.ShaderMaterial({
      uniforms: {
        uSize: { value: 1 }, uCore: { value: 0 }, uHalo: { value: 0 },
        uTint: { value: new THREE.Color(...o.tint) }, uSpin: { value: o.spin || 0 },
        uWide: { value: o.wide || 0 }, uStar: { value: o.star ?? 1 }
      },
      vertexShader: /* glsl */`
        uniform float uSize;
        varying vec2 vP;
        #include <common>
        #include <logdepthbuf_pars_vertex>
        void main() {
          vec4 mv = modelViewMatrix * vec4(0.0, 0.0, 0.0, 1.0);
          mv.xy += position.xy * uSize * length(modelMatrix[0].xyz);
          vP = position.xy;
          gl_Position = projectionMatrix * mv;
          #include <logdepthbuf_vertex>
        }`,
      fragmentShader: /* glsl */`
        uniform float uCore, uHalo, uSpin, uWide, uStar;
        uniform vec3 uTint;
        varying vec2 vP;
        #include <logdepthbuf_pars_fragment>
        void main() {
          #include <logdepthbuf_fragment>
          float r2 = dot(vP, vP);
          if (r2 >= 1.0) discard;
          float edge = 1.0 - r2;
          float point = 1.0 / (1.0 + r2 * 700.0);
          float halo = 0.30 / (1.0 + r2 * 150.0);
          float c = cos(uSpin), s = sin(uSpin);
          vec2 q = abs(vec2(vP.x * c - vP.y * s, vP.x * s + vP.y * c));
          float star = exp(-q.x * 90.0 - q.y * 6.0) + exp(-q.y * 90.0 - q.x * 6.0);
          float line = exp(-abs(vP.y) * 110.0 - abs(vP.x) * 2.6);
          vec3 col = vec3(uCore * point * point) + uTint * uHalo * (halo + 0.8 * uStar * star + uWide * line);
          gl_FragColor = vec4(col * edge * edge, 1.0);
        }`,
      ...ADDITIVE
    });
    this.mesh = new THREE.Mesh(_flareGeom ||= new THREE.PlaneGeometry(2, 2), this.material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 40;
  }

  /** @param {number} size  half-width; core and halo in HDR units */
  set(size, core, halo) {
    this.mesh.visible = core > 0.01 || halo > 0.004;
    if (!this.mesh.visible) return;
    const u = this.material.uniforms;
    u.uSize.value = size; u.uCore.value = core; u.uHalo.value = halo;
  }

  dispose() { this.material.dispose(); }
}
let _flareGeom = null;

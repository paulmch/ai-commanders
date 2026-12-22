import * as THREE from 'three';
import { getNoiseTexture } from './Textures.js';

/**
 * Fingers of burning material thrown ahead of a reactor's fireball. The
 * casing does not burst evenly: a few jets leave through the torn flanks,
 * each a hot head drawing a smoky trail that widens and cools behind it.
 * Directions live in the hull frame, so an end-on view really does look
 * different from a broadside. One instanced draw of long thin cards; the
 * round cloud they come out of is render/FireVolume.js.
 */

/**
 * Radius of the fireball `age` seconds after the blast, in units of the
 * preset's fireR: a fast start, then the coasting gas thins out slowly.
 * The fingers' heads run at 0.9 to 1.7 times this.
 */
export function ejectaReach(age) {
  return 0.10 + 1.0 * (1 - Math.exp(-3.4 * age)) + 1.9 * (1 - Math.exp(-age / 7));
}

function fingerGeometry(rnd, count) {
  const motion = [], shape = [];
  const dir = new THREE.Vector3(), jets = [];
  const phase = rnd() * 2 * Math.PI;
  // Most of the pressure escapes through the nearer hull flanks, some along the keel.
  for (let i = 0; i < 7; i++) {
    const a = phase + 2 * Math.PI * (i + 0.8 * rnd()) / 7;
    jets.push(new THREE.Vector3(Math.cos(a), Math.sin(a), i < 2 ? (i ? -1.5 : 1.3) : (rnd() - 0.5) * 1.1).normalize());
  }
  // In increasing detail: the first seven are the jets themselves, so a
  // distant view that draws only those keeps the outline.
  for (let i = 0; i < count; i++) {
    const main = i < jets.length;
    dir.set(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).multiplyScalar(main ? 0 : 1.1).add(jets[i % jets.length]).normalize();
    const speed = main ? 1.35 + 0.85 * rnd() : 0.95 + 1.15 * rnd() * rnd();
    motion.push(dir.x, dir.y, dir.z, speed);
    shape.push(main ? 0.085 + 0.045 * rnd() : 0.030 + 0.055 * rnd(), rnd(), main ? 1 : 0.5 + 0.5 * rnd(), main ? 1 : 0);
  }
  const g = new THREE.InstancedBufferGeometry();
  const base = new THREE.PlaneGeometry(2, 1);
  base.translate(0, 0.5, 0);           // y runs 0 (tail) .. 1 (head)
  g.setIndex(base.index);
  g.setAttribute('position', base.attributes.position);
  g.setAttribute('aMotion', new THREE.InstancedBufferAttribute(new Float32Array(motion), 4));
  g.setAttribute('aShape', new THREE.InstancedBufferAttribute(new Float32Array(shape), 4));
  g.userData.full = g.instanceCount = count;
  g.userData.far = jets.length;
  return g;
}

const vertexShader = /* glsl */`
  attribute vec4 aMotion;   // direction, speed
  attribute vec4 aShape;    // width, seed, brightness, main jet
  uniform float uAge;
  uniform float uPhase;
  varying vec2 vPoint;
  varying vec4 vField;      // seed, gain, along, main
  #include <common>
  #include <logdepthbuf_pars_vertex>
  void main() {
    // One unit = the fireball's radius now.
    float head = aMotion.w * (0.80 + 0.20 * smoothstep(0.0, 0.25, uPhase));
    float tail = 0.45 + (head - 0.45) * 0.55 * smoothstep(0.10, 0.7, uPhase);
    float y = position.y;
    float width = aShape.x * (0.8 + 0.9 * uPhase) * (1.0 + 1.5 * (1.0 - y) * (1.0 - y));
    vec4 mv = modelViewMatrix * vec4(aMotion.xyz * mix(tail, head + width * 0.6, y), 1.0);
    vec3 axis = mat3(modelViewMatrix) * aMotion.xyz;
    float scale = length(axis);
    // Turn the card about its axis to face the eye.
    vec3 side = cross(axis / max(scale, 1e-12), mv.xyz);
    float sl = length(side);
    float along = sl / max(length(mv.xyz), 1e-12);
    side = sl > 1e-9 ? side / sl : vec3(1.0, 0.0, 0.0);
    mv.xyz += side * position.x * width * scale;
    // Coming straight at the eye it is a dot inside the fireball; close to
    // the lens it would be a wall.
    float gain = smoothstep(0.08, 0.40, along) * aShape.z;
    gain *= smoothstep(1.2, 4.0, -mv.z / max(1e-9, width * scale));
    vPoint = vec2(position.x, y);
    vField = vec4(aShape.y, gain, (head - tail) / max(width, 1e-3), aShape.w);
    gl_Position = projectionMatrix * mv;
    if (gain < 0.002) gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
    #include <logdepthbuf_vertex>
  }`;

const fragmentShader = /* glsl */`
  uniform sampler2D uNoise;
  uniform float uAge;
  uniform float uPhase;
  uniform float uHue;       // 1: a meltdown's ionised blue
  uniform float uFade;
  varying vec2 vPoint;
  varying vec4 vField;
  #include <common>
  #include <logdepthbuf_pars_fragment>
  void main() {
    #include <logdepthbuf_fragment>
    float u = vPoint.y, seed = vField.x;
    vec2 uv = vec2(vPoint.x * 0.17 + seed * 7.31, u * vField.z * 0.075 + seed * 3.17 - uAge * 0.035);
    vec3 a = texture2D(uNoise, uv).rgb;
    vec3 b = texture2D(uNoise, uv * 2.9 + (a.gb - 0.5) * 0.35).rgb;
    float n = 0.62 * a.g + 0.38 * b.r;
    // Broad where it leaves the cloud, thinning out to a small bright head.
    float v = vPoint.x + (a.r - 0.5) * 1.5 * (1.0 - u) + (b.g - 0.5) * 0.7;
    float half_ = mix(0.80, 0.30, smoothstep(0.0, 0.8, u));
    half_ *= 1.0 - smoothstep(0.86, 1.0, u);
    float body = smoothstep(0.0, 0.34, half_ - abs(v) + (n - 0.52) * (1.5 - 0.8 * u));
    body *= smoothstep(0.0, 0.22, u);
    float heat = 0.58 - 0.22 * u + 0.42 * smoothstep(0.70, 0.95, u) + 0.90 * (n - 0.50) - 1.9 * uPhase + 0.40 * exp(-uAge * 2.0);
    heat = clamp(heat, 0.0, 1.2);
    vec3 hot = vec3(0.30, 0.026, 0.004) * smoothstep(0.08, 0.34, heat);
    hot = mix(hot, vec3(1.15, 0.15, 0.010), smoothstep(0.30, 0.58, heat));
    hot = mix(hot, vec3(3.20, 1.30, 0.22), smoothstep(0.58, 0.95, heat));
    vec3 ion = vec3(0.09, 0.02, 0.26) * smoothstep(0.08, 0.34, heat);
    ion = mix(ion, vec3(0.13, 0.20, 1.55), smoothstep(0.30, 0.58, heat));
    ion = mix(ion, vec3(0.80, 1.80, 3.60), smoothstep(0.58, 0.95, heat));
    vec3 soot = vec3(0.020, 0.017, 0.015) * (0.4 + n);
    float fade = 1.0 - smoothstep(0.35 + 0.25 * seed, 0.80 + 0.2 * seed, uPhase);
    float cover = body * fade * vField.y * uFade;
    float shine = smoothstep(0.12, 0.5, heat);
    vec3 col = mix(soot, mix(hot, ion, uHue), shine);
    gl_FragColor = vec4(col * cover, cover * mix(0.55, 0.75, shine) * (0.4 + 0.6 * vField.w));
  }`;

/** @param {number} detail  share of the fingers to draw (graphics tier) */
export function reactorEjecta(rnd, axis, detail, hue = 0) {
  const mesh = new THREE.Mesh(fingerGeometry(rnd, Math.max(12, Math.round(40 * detail))), new THREE.ShaderMaterial({
    uniforms: {
      uNoise: { value: getNoiseTexture() }, uAge: { value: 0 }, uPhase: { value: 0 }, uHue: { value: hue }, uFade: { value: 1 }
    },
    vertexShader, fragmentShader, transparent: true, depthWrite: false, side: THREE.DoubleSide,
    premultipliedAlpha: true
  }));
  if (axis) mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), axis.clone().normalize());
  mesh.frustumCulled = false;
  mesh.renderOrder = 33;                // under the cloud: they come out of it
  return mesh;
}

/** @param {number} radius  the fireball's radius now; `pixels` on screen per unit; `fade` less with the lens inside */
export function updateEjecta(mesh, age, duration, radius, pixels, fade = 1) {
  mesh.visible = age < duration;
  if (!mesh.visible) return;
  mesh.scale.setScalar(radius);
  const u = mesh.material.uniforms;
  u.uAge.value = age;
  u.uFade.value = fade;
  u.uPhase.value = age / duration;
  const lod = mesh.geometry.userData;
  mesh.geometry.instanceCount = pixels * radius < 14 ? lod.far : lod.full;
}

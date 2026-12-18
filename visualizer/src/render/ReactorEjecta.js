import * as THREE from 'three';
import { getNoiseTexture } from './Textures.js';

/**
 * A ruptured casing throws unequal fans of hot metal and coolant. Each
 * fan shares a launch direction, with faster filaments ahead of the denser
 * material. Directions live in the hull frame, so an end-on view really
 * does look different from a broadside. One instanced draw per blast.
 */
export function ejectaReach(age) {
  // Fast initial expansion, then the coasting material separates.
  return 0.085 + 1.02 * (1 - Math.exp(-age * 3.2)) + 0.29 * age;
}

function fanGeometry(rnd, mobile) {
  const fronts = [];
  const n = 9;
  const phase = rnd() * 2 * Math.PI;
  for (let i = 0; i < n; i++) {
    const a = phase + 2 * Math.PI * (i + 0.87 * rnd()) / n;
    // Most of the pressure escapes through the nearer hull flanks.
    const z = i < 2 ? (i ? -1.7 : 1.4) : (rnd() - 0.5) * 1.1;
    const axis = new THREE.Vector3(Math.cos(a), Math.sin(a), z).normalize();
    fronts.push({ axis, speed: 0.55 + 0.49 * rnd(), spread: 0.14 + 0.35 * rnd() });
  }
  const motion = [], shape = [];
  const dir = new THREE.Vector3();
  // In increasing detail, so a distant view keeps every main plume.
  const counts = mobile ? [1, 2, 4] : [1, 4, 9];
  for (let layer = 0; layer < counts.length; layer++) {
    for (let j = 0; j < counts[layer]; j++) {
      for (const fan of fronts) {
        const dust = layer === 0, streak = layer === 2;
        const jitter = dust ? 0 : fan.spread;
        dir.set(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5)
          .multiplyScalar(2 * jitter).add(fan.axis).normalize();
        const speed = fan.speed * (dust ? 0.46 : streak ? 0.61 + 0.67 * rnd() : 0.44 + 0.55 * rnd());
        const width = dust ? 0.27 + 0.15 * rnd() : streak ? 0.02 + 0.062 * rnd() : 0.098 + 0.16 * rnd();
        const length = dust ? 0.43 : streak ? 0.09 + 0.23 * rnd() : 0.17 + 0.20 * rnd();
        motion.push(dir.x, dir.y, dir.z, speed);
        shape.push(width, length, rnd(), layer);
      }
    }
  }
  const knots = motion.length / 4;
  // Faster ionised gas escapes along the same paths. Use fragments of a
  // front in 3D so it can also be seen from the plane of the blowout.
  for (const fan of fronts) {
    for (let j = 0; j < (mobile ? 2 : 4); j++) {
      dir.set(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5)
        .multiplyScalar(0.52).add(fan.axis).normalize();
      motion.push(dir.x, dir.y, dir.z, 0.45 + 0.34 * rnd());
      shape.push(0.06 + 0.085 * rnd(), 0.14 + 0.20 * rnd(), rnd(), 3);
    }
  }
  const g = new THREE.InstancedBufferGeometry();
  const base = new THREE.PlaneGeometry(2, 2);
  g.setIndex(base.index);
  g.setAttribute('position', base.attributes.position);
  g.setAttribute('aMotion', new THREE.InstancedBufferAttribute(new Float32Array(motion), 4));
  g.setAttribute('aShape', new THREE.InstancedBufferAttribute(new Float32Array(shape), 4));
  g.userData.full = g.instanceCount = motion.length / 4;
  g.userData.near = knots;
  g.userData.medium = n * (counts[0] + counts[1]);
  g.userData.far = n;
  return g;
}

const vertexShader = /* glsl */`
  attribute vec4 aMotion;
  attribute vec4 aShape;
  uniform vec2 uIon;
  uniform float uAge;
  uniform float uPhase;
  varying vec2 vPoint;
  varying vec4 vField;
  #include <common>
  #include <logdepthbuf_pars_vertex>
  void main() {
    float seed = aShape.z;
    float layer = aShape.w;
    float t = uPhase;
    // Model scale is the current distance to the leading ejecta.
    vec3 travel = mat3(modelViewMatrix) * aMotion.xyz;
    float scale = length(travel);
    float len = length(travel.xy);
    vec2 axis = len > 0.00001 ? travel.xy / len : vec2(0.0, 1.0);
    float along = len / max(0.00001, scale);
    float disperse = 1.0 - exp(-uAge * (0.81 + 0.73 * seed));
    float radius = aMotion.w * (0.71 + 0.26 * disperse + t * 0.48);
    bool ion = layer > 2.5;
    if (ion) radius = aMotion.w * uIon.x;
    vec4 mv = modelViewMatrix[3];
    mv.xyz += travel * radius;
    float width = aShape.x * scale * (0.61 + 0.77 * disperse)
                + scale * 0.052 * disperse * layer;
    float extent = mix(width, aShape.y * scale * (0.92 + 0.44 * disperse), along);
    if (ion) {
      width = scale * uIon.x * aShape.x;
      extent = mix(width, scale * uIon.x * aShape.y, along);
    }
    mv.xy += axis * position.y * extent + vec2(axis.y, -axis.x) * position.x * width;
    float gain = (0.48 + 0.52 * along) * smoothstep(0.0, 0.08 + seed * 0.15, uAge);
    if (ion) gain *= uIon.y;
    float span = max(width, extent * 0.62) * max(projectionMatrix[0].x, projectionMatrix[1].y);
    gain *= smoothstep(0.7, 2.4, -mv.z / max(0.00001, span));
    vPoint = position.xy;
    vField = vec4(seed, layer, gain, radius);
    gl_Position = projectionMatrix * mv;
    if (gain < 0.001) gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
    #include <logdepthbuf_vertex>
  }`;

const fragmentShader = /* glsl */`
  uniform sampler2D uNoise;
  uniform float uAge;
  uniform float uPhase;
  uniform float uHot;
  varying vec2 vPoint;
  varying vec4 vField;
  #include <logdepthbuf_pars_fragment>
  void main() {
    #include <logdepthbuf_fragment>
    float seed = vField.x, layer = vField.y, t = uPhase;
    // Hot streaks expand sideways as they cool. Domain warping breaks
    // them up into cloudy knots, with hotter edges backlighting the dust.
    vec2 p = vPoint;
    float head = p.y * 0.5 + 0.5;
    float boil = 1.0 - exp(-uAge * 1.85);
    vec2 uv = vec2(7.21, 2.43) * seed + p * vec2(0.71, 0.29 + 0.26 * boil) - vec2(0.03, 0.14) * uAge;
    vec3 a = texture2D(uNoise, uv).rgb;
    vec3 b = texture2D(uNoise, uv * 2.57 + a.gb * 0.35 + t * 0.64).rgb;
    vec3 c = texture2D(uNoise, uv * 7.3 + b.gr * 0.61).rgb;
    vec2 q = p + (a.gb - 0.5) * 0.84 + (b.rg - 0.5) * 0.46;
    float d = dot(q, q);
    float edge = (1.0 - smoothstep(0.11, 0.88, dot(p, p))) * (1.0 - smoothstep(0.03, 0.95, d));
    float field = 0.43 * a.r + 0.34 * b.b + 0.23 * c.b;
    float density = smoothstep(0.415, 0.63, field + 0.057 * edge - 0.13 * t);
    if (layer > 2.5) {
      // A faint silver-blue edge ahead of the hot knots. Keep plenty of
      // negative space between neighbouring patches of ionised vapour.
      float x = (q.y - 0.33 + 0.22 * q.x * q.x) / 0.19;
      float crest = exp(-x * x);
      vec3 ion = mix(vec3(0.18, 0.36, 0.68), vec3(0.74, 1.09, 1.52), density * head);
      gl_FragColor = vec4(ion * edge * density * vField.z * (0.117 + 0.29 * crest), 0.0);
      return;
    }
    float fire = clamp(0.39 + 0.43 * density + 0.22 * seed + 0.38 * (c.g - 0.5)
                        - 0.20 * head - 0.14 * vField.w - 0.54 * t + uHot, 0.0, 1.0);
    // The thin turbulent front lights first. The dense heart of each
    // plume is increasingly opaque as it moves away from the core.
    vec3 col = mix(vec3(0.032, 0.038, 0.048), vec3(0.47, 0.052, 0.006), smoothstep(0.24, 0.59, fire));
    col += vec3(1.43, 0.45, 0.078) * smoothstep(0.47, 0.77, fire);
    col += vec3(1.38, 1.64, 1.61) * smoothstep(0.68, 0.95, fire);
    float fade = 1.0 - smoothstep(0.14, 0.66 + 0.34 * seed, t);
    float alpha = edge * (0.17 + 0.83 * density) * fade * vField.z;
    // Leave openings between the ejecta as the inner cloud dissipates.
    float clear = smoothstep(0.15, 0.48, t);
    alpha *= mix(1.0, smoothstep(0.06, 0.62, vField.w + 0.31 * p.y), clear);
    float light = (0.32 + 1.13 * c.b) * (0.59 + 0.32 * layer);
    gl_FragColor = vec4(col * light * alpha, alpha * (0.76 - layer * 0.23));
  }`;

export function reactorEjecta(rnd, axis, mobile) {
  const mesh = new THREE.Mesh(fanGeometry(rnd, mobile), new THREE.ShaderMaterial({
    uniforms: {
      uNoise: { value: getNoiseTexture() }, uAge: { value: 0 },
      uPhase: { value: 0 }, uHot: { value: 0 }, uIon: { value: new THREE.Vector2() }
    },
    vertexShader, fragmentShader, transparent: true, depthWrite: false,
    premultipliedAlpha: true
  }));
  if (axis) mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), axis.clone().normalize());
  mesh.frustumCulled = false;
  mesh.renderOrder = 36;
  return mesh;
}

export function updateEjecta(mesh, age, duration, radius, pixels, hot, front, level) {
  mesh.visible = age < duration;
  if (!mesh.visible) return;
  const scale = radius * ejectaReach(age);
  mesh.scale.setScalar(scale);
  const u = mesh.material.uniforms;
  u.uAge.value = age;
  u.uPhase.value = age / duration;
  u.uHot.value = (hot ? 0.34 : 0.20) * Math.exp(-age / 0.51);
  u.uIon.value.set(front / Math.max(scale, 0.00001), level);
  const lod = mesh.geometry.userData;
  const px = pixels * scale;
  mesh.geometry.instanceCount = px < 9 ? lod.far : px < 38 ? lod.medium : level < 0.005 ? lod.near : lod.full;
}

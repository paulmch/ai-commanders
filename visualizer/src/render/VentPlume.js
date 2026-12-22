import * as THREE from 'three';
import { FLAME_AIR_S, hash01, ventStrength, VENT_OPEN_S } from '../DamageTimeline.js';
import { getNoiseTexture } from './Textures.js';
import { shardTexture } from './DamageLook.js';

/**
 * Gas leaving a breach at speed: a bright needle at the metal, a fan of fine
 * threads that spreads from it, thin streaks torn off the fan, and frost that
 * drifts on, glinting, long after the gas has thinned out. By contents: air
 * is white ice, coolant a slower cyan mist, fuel a pale blue jet, a burning
 * magazine orange, reactor seals white hot at the metal. Fuel burns only in
 * the first seconds, while the section's own air streams out with it: past
 * that there is no oxygen, and the leak runs on cold.
 */
export const VENT_TYPE = { atmo: 0, fuel: 1, coolant: 2, fire: 3, reactor: 4 };

// Only the initial rupture casts a wide front of mist and ice.
const MIST_END_S = 1.75;
const ICE_END_S = 0.87;

// Two intervals cover the longest continuously emitted wisp (0.63 s).
export const FLOW_STEP_S = 0.32;
function densityAt(mark, age) {
  const flow = ventStrength(mark, age);
  // A pierced tank can leak for minutes. Only its initial spray is dense.
  return mark.vent === 'fuel' || mark.vent === 'coolant'
    ? flow * (0.41 + 0.59 * Math.exp(-age * 1.1)) : flow;
}

// Reconstruct the supply at emission from battle time, including on seek.
// The shader gates births before the hole opens, so the first sample on
// the decay curve is the earliest useful value.
export function writeVentFlow(attr, slot, mark, age) {
  attr.setXYZW(slot, age, densityAt(mark, age),
    densityAt(mark, Math.max(VENT_OPEN_S, age - FLOW_STEP_S)),
    densityAt(mark, Math.max(VENT_OPEN_S, age - 2 * FLOW_STEP_S)));
}

// One instance per hole. The first ribbon is the needle, the others carry the
// thread fan. The rest are separate 3D trajectories: streaks and frost.
// Keep the short-lived families last so they can be dropped as a group.
export function ventGeometry(capacity, mobile = false) {
  const pos = [], uv = [], index = [];
  // Ribbons, wisps, the initial cloud and its faster ice grains.
  const counts = mobile ? [3, 11, 10, 8] : [4, 24, 18, 20];
  for (const [family, count] of counts.entries()) {
    for (let i = 0; i < count; i++) {
      const k = pos.length / 3;
      const tag = family - 1 + (i + 0.5) / count;
      pos.push(-1, -1, tag, 1, -1, tag, 1, 1, tag, -1, 1, tag);
      const u = hash01(721, family, i), v = hash01(417, family, i);
      uv.push(u, v, u, v, u, v, u, v);
      index.push(k, k + 1, k + 2, k, k + 2, k + 3);
    }
  }
  // Pack the flow samples to fit eight attributes including the instance matrix.
  const g = new THREE.InstancedBufferGeometry();
  g.userData.streamCount = (counts[0] + counts[1]) * 6;
  g.userData.mistCount = g.userData.streamCount + counts[2] * 6;
  g.setIndex(index);
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setAttribute('aFlow', new THREE.InstancedBufferAttribute(new Float32Array(capacity * 4), 4)
    .setUsage(THREE.DynamicDrawUsage));
  g.setAttribute('aVent', new THREE.InstancedBufferAttribute(new Float32Array(capacity * 4), 4));
  return g;
}

export function setVentDrawRange(g, youngest, beamPixels) {
  const { streamCount, mistCount } = g.userData;
  g.setDrawRange(0, youngest >= MIST_END_S ? streamCount :
    youngest >= ICE_END_S || beamPixels < 32 ? mistCount : g.index.count);
}

const vertexShader = /* glsl */`
  attribute vec4 aFlow;  // age, flow now and at two earlier times
  attribute vec4 aVent;  // seed, opening pressure x area, contents, air to burn with
  varying vec4 vField;
  varying vec4 vTint;
  varying vec4 vJet;
  varying float vHeat;
  #include <common>
  #include <logdepthbuf_pars_vertex>

  // The key changes only when a parcel is born. Its direction, speed and
  // texture stay fixed throughout the flight, even when the supply falls.
  vec4 launch(float cycle) {
    vec4 r = fract(vec4(uv, aVent.x, cycle) * vec4(17.1, 19.3, 23.7, 0.1031)
                 + cycle * vec4(0.38197, 0.75488, 0.56984, 0.3162));
    r += dot(r, r.wzxy + 17.37);
    return fract((r.xxyz + r.yzzw) * r.wzyx);
  }
  float supply(float flight) {
    float x = min(2.0, flight / ${FLOW_STEP_S});
    return mix(mix(aFlow.y, aFlow.z, min(x, 1.0)), aFlow.w, max(0.0, x - 1.0));
  }
  void main() {
    float age = aFlow.x, flow = aFlow.y;
    float seed = aVent.x, peak = aVent.y, kind = aVent.z;
    bool steam = kind > 3.5;
    bool tank = kind > 0.5 && kind < 2.5;
    float tag = position.z, f = fract(tag);
    bool core = tag < 0.0;
    bool surge = tag >= 1.0 && !steam;
    if (age <= 0.0 || (surge && age >= (tag >= 2.0 ? ${ICE_END_S} : ${MIST_END_S}))) {
      gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
      return;
    }

    // Different holes and different parcels have different flight times.
    // Stratify the starts so a thin stream stays continuous at low detail.
    // Two wisps in five are frost: slow, small and long-lived.
    bool frost = !core && !surge && fract(uv.y * 7.31 + f * 3.7) > 0.6;
    float period = (0.42 + 0.21 * fract(uv.x + seed)) * (frost ? 3.4 : 1.0);
    float phase = age / period + f;
    vec4 rnd = launch((core || surge) ? 0.0 : floor(phase));
    bool ice = tag >= 2.0 || frost;
    float angle = 6.283185 * rnd.x;
    float power = 0.44 + 0.74 * peak;
    float distanceScale = power * (tank ? 0.69 : steam ? 0.34 + 0.57 * flow : 1.0);
    float slope, y, radius, stretch = 0.0, weight, shape = 0.0;
    vec3 col = kind < 0.5 ? vec3(0.74, 0.87, 1.0)
             : kind < 1.5 ? vec3(0.44, 0.70, 1.0)
             : kind < 2.5 ? vec3(0.16, 0.86, 0.98)
             : steam ? vec3(0.62, 0.74, 0.86) : vec3(2.1, 0.52, 0.09);
    vHeat = steam ? flow : 0.0;
    if (core) {
      // Continuous flow very close to the skin, sampled at the time the
      // gas left. Ribbon 0 is the needle, the others the fan.
      bool needle = f < 0.17;   // (the first of three or four)
      float speed = distanceScale * (1.90 + 1.43 * rnd.y) * (needle ? 0.72 : 1.0);
      float u = position.y * 0.5 + 0.5;
      float flight = u * 0.56;
      y = speed * flight;
      slope = needle ? 0.0 : (f - 0.60) * (tank ? 0.30 : 0.42);
      radius = needle ? 0.011 + y * 0.020 : 0.012 + y * (tank ? 0.23 : 0.19) * (0.8 + 0.5 * rnd.z);
      weight = (steam ? flow : supply(flight)) * (needle ? 1.6 : tank ? 0.80 : 0.92);
      shape = needle ? -2.0 : -1.0;
      vField = vec4(position.x * radius, radius, u, age - flight);
    } else {
      if (surge) {
        float delay = (ice ? 0.16 : 0.34) * f * (0.53 + 0.47 * rnd.w);
        float flight = max(0.0, age - delay);
        float speed = (1.62 + 2.05 * rnd.y) * (ice ? 1.46 : 1.0);
        y = flight * speed * distanceScale;
        slope = (0.05 + 0.45 * rnd.z) * (ice ? 1.24 : 1.0);
        float fade = smoothstep(0.0, 0.057, flight)
                   * (1.0 - smoothstep(0.27, ice ? 0.71 : 1.41, flight));
        weight = peak * fade * (kind < 0.5 ? 1.0 : tank ? 0.51 : 0.28);
      } else {
        float t = fract(phase);
        float flight = t * period;
        float born = age - flight;
        y = flight * distanceScale * (1.70 + 1.96 * rnd.y) * (frost ? 0.62 : 1.25);
        slope = (0.03 + 0.24 * rnd.z) * (frost ? 1.5 : tank ? 0.83 : 1.0);
        float fade = smoothstep(0.0, ${VENT_OPEN_S}, born) * smoothstep(0.0, frost ? 0.04 : 0.14, t)
                   * (1.0 - smoothstep(0.49, 1.0, t));
        weight = (steam ? flow : supply(flight)) * fade;
      }
      // A packet's cross-section grows with distance, diluting the light
      // from the same amount of vapor. Frost keeps its glint: each grain
      // turns in the sun at its own rate.
      if (ice) {
        radius = 0.0034 + 0.0045 * rnd.y;
        stretch = surge ? 0.012 + 0.03 * rnd.w : 0.0015;
        float turn = sin(age * (5.0 + 17.0 * rnd.w) + 6.283185 * rnd.z);
        float glint = turn * turn;
        glint *= glint; glint *= glint;
        weight *= (surge ? 1.5 : 1.25) * (surge ? 1.0 : 0.22 + 2.6 * glint) / (1.0 + y * y * 0.32);
        col += vec3(0.39, 0.44, 0.54);
        shape = 1.0;
      } else if (surge || tank || (!steam && fract(uv.x * 5.3 + f * 2.9) > 0.45)) {
        // the first cloud, tank mist and the body of the stream: soft, torn
        // by the noise. Threads alone are thinner than a pixel on a phone.
        float width = 1.0 + y * (surge ? 1.49 : 2.10);
        radius = min(0.41, 0.021 + y * (surge ? 0.17 : 0.10) * (0.65 + 0.81 * rnd.w));
        stretch = 0.026 + y * (0.17 + 0.24 * rnd.y);
        weight *= (surge ? 1.25 : 1.35) * (0.50 + 0.8 * rnd.z) / (width * width);
      } else {
        // threads torn off the fan: long, thin and straight
        float width = 1.0 + y * 1.25;
        radius = 0.0042 + y * 0.0085 * (0.5 + rnd.w);
        stretch = 0.05 + y * (0.12 + 0.20 * rnd.y);
        weight *= 1.05 * (0.35 + 0.9 * rnd.z) / (width * width);
        shape = 0.5;
      }
      vField = vec4(position.xy, rnd.zw);
      // Leaking fuel catches a little way out, blue then gold, as long as
      // air left the section with it
      if (kind > 0.5 && kind < 1.5 && !ice) {
        float air = aVent.w * exp(-age / ${FLAME_AIR_S.toFixed(1)});
        float lit = smoothstep(0.16, 0.34, y + 0.12 * rnd.y) * smoothstep(0.08, 0.40, air);
        col = mix(col, mix(vec3(0.24, 0.52, 1.7), vec3(2.2, 0.72, 0.13), smoothstep(0.30, 0.72, y + 0.2 * rnd.w)), lit);
      }
    }
    vJet = vec4(rnd.xy, y, shape);

    if (steam && !core) {
      // Reactor vents stay hot at the metal and throw incandescent flecks.
      if (ice) {
        col = mix(vec3(5.2, 2.5, 0.78), vec3(1.3, 0.17, 0.018), min(1.0, y));
        weight *= 2.2 * smoothstep(0.38, 0.84, flow);
      } else {
        col = mix(col, vec3(2.4, 0.66, 0.12), exp(-y * 5.2));
      }
    }

    mat4 m = modelViewMatrix * instanceMatrix;
    float scale = length(m[1].xyz);
    vec3 ray = mat3(m) * vec3(cos(angle) * slope, 1.0, sin(angle) * slope);
    vec4 mv = m[3] + vec4(ray * y, 0.0);
    // Project the whole ray from the breach. This also gives an off-centre
    // stream the correct foreshortening when viewed almost end-on.
    vec2 projected = ray.xy + ray.z * m[3].xy / max(0.00001, -m[3].z);
    float span = length(projected);
    vec2 axis = span > 0.00001 ? projected / span : vec2(0.0, 1.0);
    float side = min(1.0, span / max(0.00001, scale));
    mv.xy += vec2(axis.y, -axis.x) * position.x * radius * scale;
    if (!core) mv.xy += axis * position.y * (radius + stretch * side) * scale;

    // Limit overlap end-on and fade through a camera inside the plume.
    float extent = max(projectionMatrix[0].x, projectionMatrix[1].y) * radius * scale;
    weight *= (0.36 + 0.64 * side) * smoothstep(0.76, 2.1, -mv.z / max(extent, 0.00001));
    vTint = vec4(col, weight);
    gl_Position = projectionMatrix * mv;
    if (!core && weight < 0.001) gl_Position = vec4(0.0, 0.0, -2.0, 1.0);
    #include <logdepthbuf_vertex>
  }`;

const fragmentShader = /* glsl */`
  uniform sampler2D uNoise;
  uniform sampler2D uShard;
  varying vec4 vField;
  varying vec4 vTint;
  varying vec4 vJet;
  varying float vHeat;
  #include <logdepthbuf_pars_fragment>

  void main() {
    #include <logdepthbuf_fragment>
    vec3 col = vTint.rgb;
    float a = vTint.a;
    if (vJet.w < -0.25) {
      float y = vJet.z;
      // Measure across the widening cone without a diagonal seam. The
      // threads are carried out by the flow, never across it: a parcel
      // keeps the coordinate it was born with.
      float x = vField.x / max(0.0001, vField.y);
      float born = vField.w;
      if (vJet.w < -1.5) {
        // needle: a solid bright core that thins out along its length
        a *= (1.0 - x * x) * (1.0 - x * x) * (1.0 - smoothstep(0.10, 1.0, vField.z)) * smoothstep(0.0, 0.05, vField.z + 0.012) * smoothstep(0.0, ${VENT_OPEN_S}, born);
        a *= 0.75 + 0.5 * texture2D(uShard, vec2(vJet.x, -1.9 * born)).a;
        col += vec3(0.62, 0.60, 0.56);
      } else {
        float s1 = texture2D(uShard, vJet.xy + vec2(0.30 * x, -0.46 * born)).a;
        float s2 = texture2D(uShard, vJet.yx + vec2(0.71 * x, -0.83 * born)).a;
        float puff = texture2D(uNoise, vec2(0.2 * x + vJet.x, -1.35 * born)).g;
        float thread = smoothstep(0.30, 0.78, 0.62 * s1 + 0.50 * s2);
        float width = 1.0 + 2.5 * y;
        a *= (0.15 + 1.65 * thread * thread) * (0.35 + 1.3 * puff) / (width * width);
        a *= (1.0 - smoothstep(0.35, 1.0, abs(x) + 0.35 * (s2 - 0.4))) * smoothstep(0.0, ${VENT_OPEN_S}, born)
           * (1.0 - smoothstep(0.30, 1.0, vField.z + 0.25 * (puff - 0.5)));
      }
      if (vHeat > 0.0) {
        float runaway = smoothstep(0.69, 0.98, vHeat);
        col = mix(col, vec3(2.4, 0.66, 0.12), exp(-y * 5.2));
        col += mix(vec3(1.8, 1.55, 0.88), vec3(3.2, 3.8, 4.5), runaway)
             * exp(-y * (19.0 - 11.0 * runaway));
      } else {
        col += vec3(0.86, 0.80, 0.70) * exp(-y * 12.0);
      }
    } else {
      vec2 p = vField.xy;
      float r2 = dot(p, p);
      if (vJet.w > 0.75) {
        a *= 1.0 - smoothstep(0.0, 0.87, r2);
      } else if (vJet.w > 0.25) {
        // bright at the head, tapering behind
        float across = 1.0 - p.x * p.x;
        a *= across * across * (1.0 - p.y * p.y) * (0.55 + 0.45 * p.y);
      } else {
        vec3 n = texture2D(uNoise, vField.zw + p * vec2(0.79, 0.28)).rgb;
        float fine = texture2D(uShard, vField.wz + p * vec2(0.55, 0.12)).a;
        float fiber = smoothstep(0.30, 0.78, 0.45 * n.r + 0.25 * n.g + 0.42 * fine);
        a *= (1.0 - smoothstep(0.0, 0.92, r2)) * (0.05 + 1.35 * fiber * fiber);
      }
    }
    gl_FragColor = vec4(col * a, 0.0);
  }`;

export function ventMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: { uNoise: { value: getNoiseTexture() }, uShard: { value: shardTexture() } },
    vertexShader, fragmentShader,
    transparent: true, depthWrite: false,
    blending: THREE.AdditiveBlending, premultipliedAlpha: true
  });
}

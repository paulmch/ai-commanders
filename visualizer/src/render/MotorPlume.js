/**
 * Exhaust of a torpedo's motor in vacuum. The round is no small fusion torch:
 * 12 g at 8 km/s exhaust (data/fleet_ships.json) is tens of kilograms of gas a
 * second, hotter and lighter than any propellant flown today - an exotic
 * chemical engine burning to glowing hydrogen.
 *
 * With nothing outside to hold it, that gas does not stay in a needle and
 * does not pinch into shock cells: it turns outward round the lip of the bell
 * and flies on in straight lines for good. So the plume is a fan. Everything
 * is written in the two coordinates of such a flow: `u`, which streamline
 * (0 on the axis, 1 the last one round the lip; constant along the way), and
 * `s`, how far the fan has opened since the lip (1 there). Density falls as
 * 1/s^2: a small hot root, a clear cone, and a thin veil that is soon only a
 * tint in front of the stars. No second maximum, no clock.
 *
 * The mesh bounds the exhaust. Only its far faces are drawn, so each ray
 * contributes once, including when the camera orbits INTO the plume. `uSteps`
 * (WeaponBatches.MotorPlumes.setDetail) spends fewer samples on a phone; the
 * field is smooth enough that the picture stays the same.
 */
/** Half-opening of the last streamline round the lip (tangent of ~31 degrees). */
export const FAN = 0.6;
/** Share of the fan's opening filled by the hot heart, the cone and the veil (1/e). */
export const FAN_WIDTH = [0.14, 0.36, 0.72];
/** Side-on fall of the three with the opening s: s^-FAN_FALL. */
export const FAN_FALL = [0.92, 1.05, 1.0];
/** Colours: hydrogen leaking cold (ice in sunlight), then burnt: white-hot at the lip, hydrogen rose, and a mauve veil. */
export const FAN_COLD = [0.62, 0.76, 0.98];
export const FAN_HOT = [3.9, 3.5, 3.4], FAN_WARM = [2.4, 1.35, 1.5], FAN_CONE = [1.1, 0.50, 0.78], FAN_VEIL = [0.36, 0.20, 0.52];
/** Shared by the volume and the far strip (WeaponShaders.js): light per layer on streamline u at opening s, side on. */
export const FAN_GLSL = /* glsl */`
  vec3 fanLayers(float u, float s) {
    vec3 w = vec3(${FAN_WIDTH.map(x => (1 / (x * x)).toFixed(3)).join(', ')});
    return exp(-w * (u * u) - log(max(s, 1.0)) * vec3(${FAN_FALL.map(x => x.toFixed(3)).join(', ')}));
  }
  vec3 fanColor(vec3 l, float s) {
    vec3 hot = mix(vec3(${FAN_HOT.map(x => x.toFixed(3)).join(', ')}), vec3(${FAN_WARM.map(x => x.toFixed(3)).join(', ')}), smoothstep(1.0, 7.0, s));
    return hot * l.x + vec3(${FAN_CONE.map(x => x.toFixed(3)).join(', ')}) * l.y + vec3(${FAN_VEIL.map(x => x.toFixed(3)).join(', ')}) * l.z;
  }
`;
/** Samples along a ray at plumeDetail 0 / 1 / 2. */
export const PLUME_STEPS = [7, 11, 16];
export const plumeVertex = /* glsl */`
  attribute vec3 aFrom;
  attribute vec3 aAxis;
  attribute vec3 aSize; // length, radius at bell, radius at tail
  attribute vec2 aLight; // brightness (below 0: cold gas), seed
  varying vec3 vEye, vExit;
  varying vec4 vProfile;
  #include <common>
  #include <logdepthbuf_pars_vertex>
  void main() {
    // Work in plume lengths, with +z along the recorded bell axis. Keep
    // the direction independent of the difference of two distant points.
    vec3 side = cross(abs(aAxis.z) < 0.9 ? vec3(0,0,1) : vec3(0,1,0), aAxis);
    side *= inversesqrt(max(1e-8, dot(side, side)));
    mat3 basis = mat3(side, cross(aAxis, side), aAxis);
    float r0 = aSize.y / aSize.x;
    float slope = (aSize.z - aSize.y) / aSize.x;
    vProfile = vec4(r0, slope, aLight.x, aLight.y * 6.28318);
    // The polygon circumscribes the analytic cone, including between vertices.
    vExit = vec3(position.xy * (r0 + position.z*slope), position.z);
    vEye = ((cameraPosition - aFrom) * basis) / aSize.x;
    vec3 p = (viewMatrix * vec4(aFrom, 1.0)).xyz + mat3(viewMatrix)*basis*vExit*aSize.x;
    gl_Position = projectionMatrix * vec4(p, 1.0);
    #include <logdepthbuf_vertex>
  }
`;

export const plumeFragment = /* glsl */`
  uniform float uSteps;
  varying vec3 vEye, vExit;
  varying vec4 vProfile;
  #include <common>
  #include <logdepthbuf_pars_fragment>
  ${FAN_GLSL}
  // Clip the segment from the back face toward the eye to the two end
  // planes. Dividing by the local radius maps the cone to a unit cylinder.
  // Intersect in that space and undo the perspective divide. This also
  // handles rays parallel to the axis or to the cone wall.
  vec2 interval(vec3 ray, float reach, float r0, float slope) {
    if (ray.z > 0.000001) reach = min(reach, (1.0 - vExit.z) / ray.z);
    if (ray.z < -0.000001) reach = min(reach, -vExit.z / ray.z);
    vec3 end = vExit + ray * reach;
    float ra = r0 + slope*vExit.z;
    float rb = r0 + slope*end.z;
    vec2 a = vExit.xy / ra;
    vec2 d = end.xy / rb - a;
    float len2 = dot(d,d);
    if (len2 < 1e-10) return vec2(0.0, dot(a,a) <= 1.0 ? reach : 0.0);
    float mid = -dot(a,d) / len2;
    vec2 nearest = a + mid*d;
    float span = sqrt(max(0.0, (1.0 - dot(nearest, nearest)) / len2));
    vec2 u = clamp(mid + vec2(-span, span), 0.0, 1.0);
    return reach * ra * u / mix(vec2(rb), vec2(ra), u);
  }

  vec3 emission(vec3 p) {
    float x = clamp(p.z, 0.0, 1.0);
    float edge = vProfile.x + vProfile.y * x;     // the last streamline round the lip
    float s = edge / vProfile.x, rho = length(p.xy);
    float u = rho / edge;
    // Streaks: the bell feeds the fan unevenly round its rim, and what leaves
    // together stays together. Straight rays, standing still.
    vec2 d = p.xy / max(rho, 1e-6);
    float ray = sin(d.x * 9.0 + vProfile.w) * sin(d.y * 11.0 - 2.0 * vProfile.w);
    // (each layer divided by its own width: the levels are side-on light)
    vec3 l = fanLayers(u, s) / (edge * vec3(${FAN_WIDTH.map(x => x.toFixed(3)).join(', ')}) * 1.77245);
    l.yz *= 1.0 + 0.55 * ray * smoothstep(0.12, 0.5, u);
    vec3 light = vProfile.z < 0.0 ? vec3(${FAN_COLD.join(', ')}) * dot(l, vec3(0.9, 0.5, 0.3)) : fanColor(l, s);
    return light * (1.0 - smoothstep(0.35, 1.0, x)) * (1.0 - smoothstep(0.8, 1.0, u));
  }

  void main() {
    vec3 delta = vEye - vExit;
    float reach = max(1e-7, length(delta));
    vec3 ray = delta / reach;
    vec2 bounds = interval(ray, reach, vProfile.x, vProfile.y);
    float span = bounds.y - bounds.x;
    if (span <= 0.0) discard;
    vec3 start = vExit + ray * bounds.x;
    vec3 stepVec = ray * span;
    // Spend more samples at the narrow, bright end of an oblique ray.
    float dr = vProfile.y * stepVec.z;
    float bias = dr / (vProfile.x + vProfile.y*start.z + max(0.0, dr));
    // Let the camera pass through the exhaust without filling the whole
    // frame with the light immediately in front of the lens.
    float eyeDist = max(length(vEye), 1e-5);
    float inside = (1.0 - smoothstep(0.0, 0.94, eyeDist)) * smoothstep(0.70, 0.97, vEye.z / eyeDist);
    vec3 sum = vec3(0.0);
    for (int i = 0; i < ${PLUME_STEPS[2]}; i++) {
      if (float(i) >= uSteps) break;
      float u = (float(i) + 0.5) / uSteps;
      float s = u + bias*u*(u-1.0);
      float toEye = reach - bounds.x - s * span;
      float weight = mix(1.0, 0.35*smoothstep(0.06, 0.75, toEye/eyeDist), inside);
      sum += emission(start + s*stepVec) * (1.0 + bias*(2.0*u-1.0)) * weight;
    }
    // Compress the longer optical path when looking directly into the fan.
    float gain = inversesqrt(1.0 + 9.0*ray.z*ray.z*ray.z*ray.z);
    gl_FragColor = vec4(sum * (abs(vProfile.z) * span * gain / uSteps), 1.0);
    #if defined(USE_LOGDEPTHBUF) && defined(USE_LOGDEPTHBUF_EXT)
      // Depth-test at the near side of the gas rather than the back cap.
      float depth = (vFragDepth-1.0) * max(0.0, 1.0 - bounds.y/reach);
      gl_FragDepthEXT = log2(1.0 + depth) * logDepthBufFC * 0.5;
    #endif
  }
`;

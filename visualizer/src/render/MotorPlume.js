// The mesh bounds the exhaust. Only its far faces are drawn, so each ray
// contributes once, including when the camera orbits INTO the plume.
export const plumeVertex = /* glsl */`
  attribute vec3 aFrom;
  attribute vec3 aAxis;
  attribute vec3 aSize; // length, radius at bell, radius at tail
  attribute vec2 aLight;
  uniform float uTime;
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
    vProfile = vec4(r0, slope, aLight.x, 1.0 + 0.025*sin(uTime*6.0 + aLight.y*37.0));
    // The polygon circumscribes the analytic cone, including between vertices.
    vExit = vec3(position.xy * (r0 + position.z*slope), position.z);
    vEye = ((cameraPosition - aFrom) * basis) / aSize.x;
    vec3 p = (viewMatrix * vec4(aFrom, 1.0)).xyz + mat3(viewMatrix)*basis*vExit*aSize.x;
    gl_Position = projectionMatrix * vec4(p, 1.0);
    #include <logdepthbuf_vertex>
  }
`;

export const plumeFragment = /* glsl */`
  varying vec3 vEye, vExit;
  varying vec4 vProfile;
  #include <common>
  #include <logdepthbuf_pars_fragment>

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
    float spread = vProfile.y * x;
    vec3 w = vProfile.x + spread * vec3(0.17, 0.43, 1.0);
    vec3 rr = dot(p.xy,p.xy) / (w*w);
    // Normalise each Gaussian by its width. Integrating across it keeps
    // the side-on brightness of the white core, blue mist and amber skirt.
    vec3 density = vec3(0.837, 0.91, 1.07) / w
      * exp(-vec3(2.2, 2.6, 3.6)*rr - vec3(8.5, 5.2, 4.1)*x);
    vec3 hot = mix(vec3(2.3,2.6,3.2), vec3(0.36,1.2,2.9), smoothstep(0.0,0.27,x));
    vec3 vapor = mix(vec3(0.92,0.32,0.09), vec3(0.34,0.26,0.85), exp(-6.8*rr.z));
    vec3 light = hot*density.x*vProfile.w + vec3(0.16,0.49,0.95)*density.y + 0.66*vapor*density.z;
    return light * (1.0 - smoothstep(0.40, 1.0, x)) * (1.0 - smoothstep(0.46, 1.0, rr.z));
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
    const int STEPS = 16;
    vec3 sum = vec3(0.0);
    for (int i = 0; i < STEPS; i++) {
      float u = (float(i) + 0.5) / float(STEPS);
      float s = u + bias*u*(u-1.0);
      float toEye = reach - bounds.x - s * span;
      float weight = mix(1.0, 0.35*smoothstep(0.06, 0.75, toEye/eyeDist), inside);
      sum += emission(start + s*stepVec) * (1.0 + bias*(2.0*u-1.0)) * weight;
    }
    // Compress the longer optical path when looking directly into the jet.
    float gain = inversesqrt(1.0 + 9.0*ray.z*ray.z*ray.z*ray.z);
    gl_FragColor = vec4(sum * (vProfile.z * span * gain / float(STEPS)), 1.0);
    #if defined(USE_LOGDEPTHBUF) && defined(USE_LOGDEPTHBUF_EXT)
      // Depth-test at the near side of the gas rather than the back cap.
      float depth = (vFragDepth-1.0) * max(0.0, 1.0 - bounds.y/reach);
      gl_FragDepthEXT = log2(1.0 + depth) * logDepthBufFC * 0.5;
    #endif
  }
`;

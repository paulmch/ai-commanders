import * as THREE from 'three';
import { uploadPrefix } from './DynamicBuffer.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { Ribbon } from './Trails.js';
import { RCS_LAYOUT, ENGINE } from './TorpedoRcs.js';
import { plumeVertex, plumeFragment } from './MotorPlume.js';

const additive = {
  transparent: true, depthWrite: false, side: THREE.DoubleSide,
  blending: THREE.CustomBlending, blendSrc: THREE.OneFactor,
  blendDst: THREE.OneFactor, blendEquation: THREE.AddEquation
};

/**
 * Ribbon seed with the firing faction folded in: kinds that tint by side
 * (slug tracer halo and wake, engagement line) decode it as
 * code = floor(w / 2) - 0 neutral, 1 alpha, 2 beta - and seed = w - 2 code.
 */
export function factionSeed(seed, faction) {
  const s = seed - Math.floor(seed);
  return s + (faction === 'alpha' ? 2 : faction === 'beta' ? 4 : 0);
}

/** Near-plane margin of the ribbon clip (ribbonVertex: zc = -RIBBON_NEAR_K * near). */
export const RIBBON_NEAR_K = 1.02;

/**
 * JS mirror of ribbonVertex's clip and widening direction, for tests:
 * view-space ends `from`/`to` ({x,y,z}, camera looking down -z) and the
 * camera near distance. Null when the whole segment is behind the near
 * plane, else the visible run [u0, u1] of 0..1, its clipped ends a/b and
 * the unit on-screen direction {x, y} the strip is widened across.
 */
export function ribbonClip(from, to, near) {
  const zc = -RIBBON_NEAR_K * near;
  if (from.z > zc && to.z > zc) return null;
  const u0 = from.z > zc ? (zc - from.z) / (to.z - from.z) : 0;
  const u1 = to.z > zc ? (zc - from.z) / (to.z - from.z) : 1;
  const at = (u) => ({ x: from.x + (to.x - from.x) * u, y: from.y + (to.y - from.y) * u, z: from.z + (to.z - from.z) * u });
  const a = at(u0), b = at(u1);
  let dx = b.x / -b.z - a.x / -a.z, dy = b.y / -b.z - a.y / -a.z;
  const len = Math.hypot(dx, dy);
  if (len > 1e-7) { dx /= len; dy /= len; } else { dx = 1; dy = 0; }
  return { u0, u1, a, b, dir: { x: dx, y: dy } };
}

// A near end-on strip can cover an MSAA sample without covering the pixel
// centre. Interpolate inside the covered area so the exhaust falloff isn't
// evaluated backwards past the nozzle. WebGL 1 uses a single-sample target.
const ribbonVaryings = /* glsl */`
  #if __VERSION__ >= 300
    #define RIBBON_VARYING centroid varying
  #else
    #define RIBBON_VARYING varying
  #endif
  RIBBON_VARYING vec2 vUv;
  RIBBON_VARYING vec4 vStyle;
  RIBBON_VARYING float vAge;
  RIBBON_VARYING float vCover;
  RIBBON_VARYING float vPx;
`;

// One draw for all streaks, curved trail segments, distant plumes, PD ribbons
// and torpedo RCS jets. Kinds: 0 slug tracer, 1 slug wake, 2 PD beam,
// 3 motor plume, 4 spark, 5 retarget dash, 7 RCS jet,
// 8 engagement line (fleet range: who is shooting at whom).
const ribbonVertex = /* glsl */`
  attribute vec3 aFrom;
  attribute vec3 aTo;
  attribute vec4 aStyle; // width, intensity, kind, seed
  attribute vec2 aAge;   // trail age at each endpoint
  uniform float uPixelWorld;
  ${ribbonVaryings}
  #include <common>
  #include <logdepthbuf_pars_vertex>
  void main() {
    vec3 from = (viewMatrix * vec4(aFrom, 1.0)).xyz;
    vec3 to = (viewMatrix * vec4(aTo, 1.0)).xyz;
    // Clip the segment to just in front of the near plane, in view space
    // (ribbonClip below mirrors this). A ribbon with an end behind the
    // camera - a beam passing beside it, its turret behind it - otherwise
    // interpolates the near end's pixel-floor width into a wedge hundreds
    // of pixels wide. [u0, u1] is the visible part of the 0..1 run.
    float zc = -${RIBBON_NEAR_K.toFixed(2)} * projectionMatrix[3][2] / (projectionMatrix[2][2] - 1.0);
    if (from.z > zc && to.z > zc) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);   // wholly behind: degenerate, off screen
      return;
    }
    float u0 = from.z > zc ? (zc - from.z) / (to.z - from.z) : 0.0;
    float u1 = to.z > zc ? (zc - from.z) / (to.z - from.z) : 1.0;
    vec3 a = mix(from, to, u0), b = mix(from, to, u1);
    float u = mix(u0, u1, uv.x);
    vec3 p = mix(a, b, uv.x);
    // Widen across the line as it runs ON SCREEN (the perspective-divided
    // ends), not across its view-space xy: for a line receding in depth the
    // two differ, and the strip thinned to a sub-pixel sliver that beads.
    vec2 d = b.xy / -b.z - a.xy / -a.z;
    float spanPx = length(d) / uPixelWorld;
    d = length(d) > 1e-7 ? normalize(d) : vec2(1.0, 0.0);
    float pixel = uPixelWorld * max(0.01, -p.z);
    float kind = aStyle.z;
    bool plume = kind > 2.5 && kind < 3.5;
    bool engage = kind > 7.5;
    bool jet = kind > 6.5 && !engage;
    // Half-width floor >= 1 px: a narrower strip rasterises as beads.
    // Slug tracers (kind 0) carry their gun class in aAge: heavier rounds
    // keep a fatter streak at the pixel floor (battery 1.1 px .. siege
    // 2.15 px half-width) and are allowed a fatter one up close (3 .. 7.5 px)
    bool slug = kind < 0.5;
    float floorPx = slug ? 1.1 + 0.35 * aAge.x : kind < 1.5 ? 1.0 : kind < 2.5 ? 0.6 : plume ? 1.2 : engage ? 0.75 : jet ? 0.7 : 1.0;
    float capPx = plume ? 4096.0 : engage ? 2.2 : jet ? 16.0 : kind > 5.5 ? 24.0 : kind > 1.5 && kind < 2.5 ? 2.2
      : slug ? 3.0 + 1.5 * aAge.x : 3.0;
    float width = max(pixel * floorPx, min(aStyle.x, pixel * capPx));
    // Thin effects retain a controlled subpixel contribution at fleet scale.
    float minCover = kind < 0.5 ? 0.5 : kind < 1.5 ? 0.07 : kind < 2.5 ? 0.35 : engage ? 1.0 : jet ? 0.1 : kind > 5.5 ? 0.12 : 0.3;
    vCover = max(minCover, min(1.0, aStyle.x / width));
    // Let the round bell marker take over as the strip turns end-on.
    if (plume) vCover *= smoothstep(0.0, 1.0, spanPx);
    // Half-width in pixels: the fragment keeps the bright core >= ~1.5 px
    // wide so a thin line never alternates hit/miss (beading) along its run.
    vPx = width / pixel;
    // Restrict the motor strip to the expanding cone, with room for
    // antialiasing at the nozzle. Interpolate transverse distance inside
    // this trapezoid so the shader can follow uninterrupted radial lines.
    // RCS jets are tight at the nozzle and fan out as the gas expands.
    // A slug is a hot bead drawing a thinning streak behind it.
    float taper = plume ? mix(min(1.0, max(1.6*aAge.x, 3.0/vPx)), 1.0, u)
      : jet ? mix(0.3, 1.0, sqrt(u))
      : slug && vPx > 1.6 ? mix(1.0, 0.4, smoothstep(0.08, 1.0, u)) : 1.0;
    p.xy += vec2(-d.y, d.x) * position.y * 2.0 * width * taper;
    gl_Position = projectionMatrix * vec4(p, 1.0);
    vUv = vec2(u, plume ? 0.5 + position.y * taper : uv.y);
    vStyle = aStyle;
    vAge = mix(aAge.x, aAge.y, u);
    #include <logdepthbuf_vertex>
  }
`;

const ribbonFragment = /* glsl */`
  uniform float uTime;
  ${ribbonVaryings}
  #include <common>
  #include <logdepthbuf_pars_fragment>
  void main() {
    #include <logdepthbuf_fragment>
    // Guard the exponential profiles against subpixel rounding at the ends.
    float x = clamp(vUv.x, 0.0, 1.0); // hot head / nozzle -> tail
    float y = min(abs(vUv.y * 2.0 - 1.0), 1.0);
    float aa = 0.5 * vPx * vPx;
    float core = exp(-y*y*min(30.0, aa));
    float halo = exp(-y*y*min(4.0, aa)) * (1.0-y*smoothstep(1.0, 3.0, vPx));
    float ends = smoothstep(0.0, 0.025, x) * (1.0-smoothstep(0.75, 1.0, x));
    vec3 color;
    float kind = vStyle.z;
    // firing side folded into the seed (factionSeed): 0 neutral, 1 alpha, 2 beta
    float side = floor(vStyle.w * 0.5 + 0.001);
    float seed = vStyle.w - 2.0 * side;
    if (kind < 0.5) {
      // White-hot core for every slug; the halo carries the firing side
      vec3 edge = side < 0.5 ? mix(vec3(1.6,0.36,0.055), vec3(0.06,0.6,0.85), smoothstep(0.2,1.0,x))
        : side < 1.5 ? mix(vec3(0.25,0.95,1.9), vec3(0.04,0.4,1.1), smoothstep(0.2,1.0,x))
        : mix(vec3(1.9,0.62,0.08), vec3(1.1,0.2,0.03), smoothstep(0.2,1.0,x));
      // Hypervelocity slug: a white-hot head a few widths long, then a
      // streak that cools and thins out behind it. vAge is the gun class
      // (0 battery, 1 heavy, 2 spinal, 3 siege): bigger guns throw a hotter,
      // longer bead; spinal and siege rounds drag a beaded ionisation sheath.
      float cls = vAge;
      float head = exp(-x * (11.0 - 2.0 * cls));
      float tail = pow(max(1.0 - x, 0.0), 0.7);
      vec3 hot = mix(vec3(3.8,3.3,2.75), vec3(3.5,3.7,4.2), smoothstep(1.5, 2.5, cls));
      color = hot * core * (0.34 * tail + (1.28 + 0.32 * cls) * head)
        + edge * halo * (0.78 + 0.28 * cls) * (0.58 * tail + 0.68 * head);
      if (cls > 1.5) {
        float beads = pow(0.5 + 0.5 * sin(x * 34.0 + seed * 40.0), 6.0);
        color += edge * halo * beads * tail * 1.05;
      }
      color *= ends;
    } else if (kind < 1.5) {
      // Slug wake: ionised track cooling from straw-white to the side's tint
      float cooling = pow(max(0.0,1.0-vAge),1.6);
      float wisps = 0.75+0.25*sin(x*13.0 + seed*51.0 - uTime*2.0);
      vec3 cold = side < 0.5 ? vec3(0.04,0.26,0.4) : side < 1.5 ? vec3(0.03,0.3,0.7) : vec3(0.55,0.13,0.02);
      color = mix(cold,vec3(1.0,0.72,0.4),cooling*cooling)
        * (core*0.6 + halo*0.5) * cooling * wisps;
    } else if (kind < 2.5) {
      // PD continuous-dwell laser: razor-sharp incandescent mint-white core
      // wrapped in a vivid emerald-cyan inner sheath and deep jade diffraction
      // halo, with subtle high-frequency coherent modulation along the beam.
      float flick = 0.88 + 0.12 * sin(uTime*47.0 + seed*91.0) * sin(uTime*13.0 + seed*37.0);
      float pulse = 0.92 + 0.08 * sin(x * 90.0 - uTime * 36.0 + seed * 57.0);
      float thin = exp(-y*y*min(140.0, aa*4.5));
      // Several turrets share a line of fire: keep pixel-floor beams slim.
      float slim = mix(0.62, 1.0, smoothstep(0.7, 2.0, vPx));
      color = (vec3(1.5,3.6,1.9)*thin + vec3(0.05,2.25,0.55)*core*0.78 + vec3(0.02,0.92,0.40)*halo*0.62)*flick*pulse*slim;
    } else if (kind < 3.5) {
      // Vacuum burn. Each layer expands continuously from the same
      // aperture. The hot centre fades first, leaving a translucent fan.
      float spread = (1.0 - vAge) * x;
      float fan = vAge + spread;
      float r = y / max(fan, 1.6/vPx);
      float a = y / max(vAge + 0.17*spread, 1.1/vPx);
      float b = y / max(vAge + 0.43*spread, 1.4/vPx);
      float hot = exp(-2.2*a*a - 8.5*x);
      float mist = exp(-2.6*b*b - 5.2*x);
      float veil = exp(-3.6*r*r - 4.1*x);

      // Keep every cross-section smooth. Angular noise separates into
      // visible stripes as the cone widens, so only vary the throat light.
      hot *= 1.0 + 0.025*sin(uTime*6.0 + seed*37.0 - 2.0*x);
      vec3 light = mix(vec3(2.3,2.6,3.2), vec3(0.36,1.2,2.9), smoothstep(0.0,0.27,x));
      vec3 vapor = mix(vec3(0.92,0.32,0.09), vec3(0.34,0.26,0.85), exp(-6.8*r*r));
      color = hot*light + mist*vec3(0.16,0.49,0.95) + veil*vapor*0.66;
      color *= (1.0 - smoothstep(0.40, 1.0, x)) * (1.0 - smoothstep(0.68, 1.0, r));
    } else if (kind < 4.5) {
      color = mix(vec3(2.5,2.15,1.65),vec3(1.0,0.16,0.015),vAge)*core*ends;
    } else if (kind < 5.5) {
      float dash = smoothstep(0.25,0.4,fract(x*32.0));
      color = vec3(0.08,0.55,0.5)*halo*dash;
    } else if (kind > 7.5) {
      // Engagement line: a thin faction-coloured dash marching from the
      // shooter to its target; aAge carries the dash count for the length
      float dash = smoothstep(0.3, 0.42, fract(x * vAge - uTime * 1.2)) * (1.0 - smoothstep(0.8, 0.92, fract(x * vAge - uTime * 1.2)));
      vec3 tint = side < 1.5 ? vec3(0.16,0.82,1.0) : vec3(1.0,0.54,0.24);
      color = tint * core * (0.35 + 0.65 * dash) * smoothstep(0.0, 0.04, x) * (1.0 - smoothstep(0.9, 1.0, x));
    } else {
      // RCS jet: white-hot at the nozzle, cooling to pale blue as it thins
      float fall = exp(-x*2.2) * smoothstep(0.0,0.04,x) * (1.0-smoothstep(0.5,1.0,x));
      color = (vec3(2.6,2.8,3.2)*core*exp(-x*1.8) + vec3(0.45,0.75,1.6)*halo) * fall;
    }
    gl_FragColor = vec4(color * vStyle.y * vCover, 1.0);
  }
`;

const flashVertex = /* glsl */`
  attribute vec3 aCenter;
  attribute vec3 aAxis;
  attribute vec4 aStyle; // radius, intensity, kind, seed
  uniform float uPixelWorld;
  varying vec2 vUv;
  varying vec4 vStyle;
  varying float vCover;
  varying vec4 vBodyHot;
  #include <common>
  #include <logdepthbuf_pars_vertex>
  void main() {
    vec3 p = (viewMatrix * vec4(aCenter,1.0)).xyz;
    float pixel = uPixelWorld * max(0.01,-p.z);
    bool puff = aStyle.z > 3.5;
    float r = max(aStyle.x,pixel*(puff ? 1.0 : 2.0));
    // Coil glow and RCS puffs keep their energy at the pixel floor, so
    // they fade out with range instead of growing into dots.
    vCover = puff ? min(1.0, aStyle.x*aStyle.x/(r*r)) : 1.0;
    if (aStyle.z < 0.5) {
      vec3 n = normalize(aAxis);
      vec3 right = normalize(cross(n, abs(n.y) < 0.9 ? vec3(0.0,1.0,0.0) : vec3(1.0,0.0,0.0)));
      vec3 up = cross(n,right);
      p += mat3(viewMatrix) * (right*position.x + up*position.y)*2.0*r;
    } else {
      p.xy += position.xy*2.0*r;
    }
    gl_Position = projectionMatrix * vec4(p,1.0);
    vUv = uv * 2.0 - 1.0;
    vStyle = aStyle;
    vBodyHot = vec4(0.0);
    // A plasma puff's rotation and colour are constant across its quad.
    // Rotate the sampling coordinates here, keeping the full footprint,
    // filament detail and HDR precision even for a screen-filling flash.
    if (aStyle.z > 6.5) {
      float cool = clamp(aStyle.z - 7.0, 0.0, 1.0);
      float spin = fract(aStyle.w * 19.7) > 0.5 ? 1.0 : -1.0;
      float ang = aStyle.w * 6.28318 + cool * 0.95 * spin;
      float ca = cos(ang), sa = sin(ang);
      vUv = mat2(ca, -sa, sa, ca) * vUv;
      vec3 ion = mix(vec3(0.24, 0.95, 2.25), vec3(0.46, 0.38, 1.55), smoothstep(0.10, 0.72, cool));
      vec3 body = mix(ion, vec3(0.22, 0.42, 0.78), smoothstep(0.45, 1.0, cool));
      vBodyHot = vec4(body * (1.18 - 0.48 * cool), 1.35 * (1.0 - cool) * (1.0 - cool));
    }
    #include <logdepthbuf_vertex>
  }
`;

const flashFragment = /* glsl */`
  varying vec2 vUv;
  varying vec4 vStyle;
  varying float vCover;
  varying vec4 vBodyHot;
  #include <common>
  #include <logdepthbuf_pars_fragment>
  void main() {
    #include <logdepthbuf_fragment>
    vec2 p = vUv;
    float r = length(p);
    if (vStyle.z > 6.5) {
      // The same flash batch carries clouds as 7 + cooling fraction.
      float cool = clamp(vStyle.z - 7.0, 0.0, 1.0);
      float seed = vStyle.w;
      vec2 q = p;
      vec2 warp = vec2(
        sin(q.y * 3.1 + seed * 41.0 + cool * 2.0) + 0.45 * cos(q.x * 5.2 - seed * 23.0),
        cos(q.x * 3.3 - seed * 37.0 + cool * 1.8) + 0.45 * sin(q.y * 5.0 + seed * 29.0)
      ) * (0.14 + 0.10 * cool);
      vec2 w = q + warp;
      float r2 = dot(w, w);
      float n1 = 0.5 + 0.5 * sin(w.x * 4.0 + seed * 13.0) * cos(w.y * 3.9 - seed * 17.0);
      float n2 = 0.5 + 0.5 * sin((w.x + w.y) * 6.8 - seed * 31.0) * sin((w.x - w.y) * 6.4 + seed * 53.0);
      float wisp = 0.52 + 0.30 * n1 + 0.22 * n2;
      float edge = 1.0 - smoothstep(0.22, 1.0, r);
      float cloud = exp(-r2 * (2.25 - 0.65 * cool)) * edge * wisp;
      float veins = smoothstep(0.58, 0.94, n1 * 0.55 + n2 * 0.55) * exp(-r2 * 2.8) * (1.0 - cool * 0.68);
      vec3 col = vec3(2.8, 3.3, 4.0) * (exp(-r2 * 10.0) * vBodyHot.a)
        + vBodyHot.rgb * cloud + vec3(0.65, 1.45, 2.65) * veins * 0.58;
      gl_FragColor = vec4(col * vStyle.y * vCover, 1.0);
      return;
    }
    // White-hot kernel, warm bloom skirt; the skirt carries most of the
    // visible size so a flash reads at a glance, not only through bloom.
    float core = exp(-r*r*22.0);
    float halo = exp(-r*r*5.0)*(1.0-smoothstep(0.6,1.0,r));
    vec3 col = vec3(3.0,2.7,2.2)*core + vec3(1.3,0.5,0.16)*halo*0.55;
    if (vStyle.z < 0.5) {
      float angle = atan(p.y,p.x);
      float arc = pow(0.5+0.5*sin(angle*7.0+vStyle.w*73.0),3.0);
      float rq = (r-0.67)*24.0;   // a product: pow(<0, 2.0) is NaN on some GPUs
      float ring = exp(-rq*rq)*(0.3+0.7*arc);
      col = vec3(2.6,3.2,3.6)*exp(-r*r*45.0) + vec3(0.16,1.15,1.9)*ring + vec3(0.06,0.3,0.6)*halo*0.5;
    } else if (vStyle.z > 5.5) {
      // PD laser glint (emitter lens, ablation burn spot): blazing white-mint
      // kernel, vivid emerald halo, and crisp 4-point optical diffraction spikes
      float spikes = pow(max(0.0, 1.0 - abs(p.x * p.y) * 75.0), 3.0) * exp(-r * 5.2);
      col = vec3(2.9,3.6,3.0)*exp(-r*r*16.0)
        + vec3(0.14,1.65,0.52)*exp(-r*r*3.6)*(1.0-smoothstep(0.55,1.0,r))*0.85
        + vec3(0.65,2.4,1.1)*spikes*0.65;
    } else if (vStyle.z > 4.5) {
      // RCS nozzle glow / exhaust puff: white kernel in a cold blue skirt
      col = vec3(1.9,2.1,2.5)*exp(-r*r*10.0)
        + vec3(0.3,0.55,1.1)*exp(-r*r*3.2)*(1.0-smoothstep(0.55,1.0,r))*0.75;
    } else if (vStyle.z > 3.5) {
      // Induction field. Keep a saturated blue edge distinct from the
      // much brighter white discharge and green PD lasers.
      col = vec3(0.06, 0.84, 2.5) * core + vec3(0.012, 0.26, 1.05) * halo;
    } else if (vStyle.z > 1.5) {
      float rays = pow(max(0.0,1.0-abs(p.x*p.y)*60.0),3.0)*exp(-r*5.0);
      col += vec3(1.6,0.95,0.4)*rays;
    }
    gl_FragColor = vec4(col*vStyle.y*vCover,1.0);
  }
`;

// Torpedo marker at fleet range: a filled faction arrowhead pointing along
// the round's screen-space heading, with a dark outline so it reads against
// bright nebula and explosions - unlike the Tracks checkpoint diamond.
const markerVertex = /* glsl */`
  attribute vec3 aCenter;
  attribute vec3 aAxis;
  attribute vec4 aStyle; // half-size px, intensity, side (0 alpha / 1 beta), unused
  uniform float uPixelWorld;
  varying vec2 vUv;
  varying vec4 vStyle;
  #include <common>
  #include <logdepthbuf_pars_vertex>
  void main() {
    vec3 p = (viewMatrix * vec4(aCenter, 1.0)).xyz;
    float pixel = uPixelWorld * max(0.01, -p.z);
    vec3 ax = mat3(viewMatrix) * aAxis;
    vec2 d = length(ax.xy) > 1e-6 ? normalize(ax.xy) : vec2(0.0, 1.0);
    vec2 q = position.xy * 2.0 * aStyle.x * pixel;
    p.xy += q.x * vec2(d.y, -d.x) + q.y * d;
    gl_Position = projectionMatrix * vec4(p, 1.0);
    vUv = uv;
    vStyle = aStyle;
    #include <logdepthbuf_vertex>
  }
`;

const markerFragment = /* glsl */`
  varying vec2 vUv;
  varying vec4 vStyle;
  #include <common>
  #include <logdepthbuf_pars_fragment>
  float cross2(vec2 a, vec2 b) { return a.x * b.y - a.y * b.x; }
  float segDist(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a, ba = b - a;
    return length(pa - ba * clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0));
  }
  bool inTri(vec2 p, vec2 a, vec2 b, vec2 c) {
    float s1 = cross2(b - a, p - a), s2 = cross2(c - b, p - b), s3 = cross2(a - c, p - c);
    return (s1 >= 0.0 && s2 >= 0.0 && s3 >= 0.0) || (s1 <= 0.0 && s2 <= 0.0 && s3 <= 0.0);
  }
  void main() {
    #include <logdepthbuf_fragment>
    vec2 p = vUv * 2.0 - 1.0;
    // dart: tip, right wing, notch, left wing (+y = heading)
    vec2 T = vec2(0.0, 0.92), R = vec2(0.62, -0.62), N = vec2(0.0, -0.22), L = vec2(-0.62, -0.62);
    float d = min(min(segDist(p, T, R), segDist(p, R, N)), min(segDist(p, N, L), segDist(p, L, T)));
    bool inside = inTri(p, T, R, N) || inTri(p, T, N, L);
    float px = 1.0 / max(1.0, vStyle.x);           // one pixel in quad units
    float fill = inside ? 1.0 : 1.0 - smoothstep(0.0, px, d);
    float outline = 1.0 - smoothstep(px * 1.0, px * 2.2, d);
    vec3 tint = vStyle.z < 0.5 ? vec3(0.16,0.82,1.0) : vec3(1.0,0.54,0.24);
    float a = max(fill, outline * 0.75) * vStyle.y;
    gl_FragColor = vec4(tint * 1.25 * fill * vStyle.y, a);
  }
`;

const premultiplied = {
  transparent: true, depthWrite: false, side: THREE.DoubleSide,
  blending: THREE.CustomBlending, blendSrc: THREE.OneFactor,
  blendDst: THREE.OneMinusSrcAlphaFactor, blendEquation: THREE.AddEquation
};

/** Reusable instance buffers. Resizes only when a new peak exceeds capacity. */
class EffectBatch {
  constructor(scene, fields, vertexShader, fragmentShader, capacity, blending = additive) {
    this.fields = fields;
    this.capacity = capacity;
    this.count = 0;
    this.material = new THREE.ShaderMaterial({
      uniforms: { uTime: { value: 0 }, uPixelWorld: Ribbon.pixelWorld },
      vertexShader, fragmentShader, ...blending
    });
    this.geometry = this.allocate(capacity);
    this.mesh = new THREE.Mesh(this.geometry, this.material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 24;
    scene.add(this.mesh);
  }

  primitive() { return new THREE.PlaneGeometry(1, 1); }

  allocate(capacity) {
    const shape = this.primitive();
    const g = new THREE.InstancedBufferGeometry();
    g.index = shape.index;
    g.setAttribute('position', shape.attributes.position);
    g.setAttribute('uv', shape.attributes.uv);
    for (const name in this.fields) {
      g.setAttribute(name, new THREE.InstancedBufferAttribute(new Float32Array(capacity * this.fields[name]), this.fields[name]).setUsage(THREE.DynamicDrawUsage));
    }
    g.instanceCount = 0;
    return g;
  }

  reserve() {
    if (this.count < this.capacity) return;
    this.capacity *= 2;
    const next = this.allocate(this.capacity);
    for (const name in this.fields) next.attributes[name].array.set(this.geometry.attributes[name].array);
    this.geometry.dispose();
    this.geometry = next;
    this.mesh.geometry = next;
  }

  begin(time) { this.count = 0; this.material.uniforms.uTime.value = time; }
  end() {
    this.geometry.instanceCount = this.count;
    this.mesh.visible = this.count > 0;
    if (!this.count) return;
    for (const name in this.fields) uploadPrefix(this.geometry.attributes[name], this.count);
  }
  dispose() { this.mesh.removeFromParent(); this.geometry.dispose(); this.material.dispose(); }
}

export class MotorPlumes extends EffectBatch {
  constructor(scene) {
    super(scene, { aFrom: 3, aAxis: 3, aSize: 3, aLight: 2 },
      plumeVertex, plumeFragment, 32, { ...additive, side: THREE.BackSide });
  }

  primitive() {
    const sides = 16, radius = 1 / Math.cos(Math.PI / sides);
    return new THREE.CylinderGeometry(radius, radius, 1, sides)
      .translate(0, 0.5, 0).rotateX(Math.PI / 2);
  }

  add(from, axis, length, neck, radius, gain, seed) {
    if (!(length > 0 && neck > 0 && gain > 0)) return;
    this.reserve();
    const i = this.count++, a = this.geometry.attributes;
    a.aFrom.setXYZ(i, from.x, from.y, from.z);
    a.aAxis.setXYZ(i, axis.x, axis.y, axis.z);
    a.aSize.setXYZ(i, length, neck, radius);
    a.aLight.setXY(i, gain, seed);
  }
}

export class WeaponRibbons extends EffectBatch {
  constructor(scene) {
    super(scene, { aFrom: 3, aTo: 3, aStyle: 4, aAge: 2 }, ribbonVertex, ribbonFragment, 2048);
  }
  add(from, to, width, intensity, kind, seed = 0, age0 = 0, age1 = 0) {
    if (intensity <= 0 || from.distanceToSquared(to) < 1e-12) return;
    this.reserve();
    const i = this.count++, a = this.geometry.attributes;
    a.aFrom.setXYZ(i, from.x, from.y, from.z);
    a.aTo.setXYZ(i, to.x, to.y, to.z);
    a.aStyle.setXYZW(i, width, intensity, kind, seed);
    a.aAge.setXY(i, age0, age1);
  }
}

export class WeaponFlashes extends EffectBatch {
  constructor(scene) {
    super(scene, { aCenter: 3, aAxis: 3, aStyle: 4 }, flashVertex, flashFragment, 128);
    this.mesh.renderOrder = 25;
  }
  add(center, axis, radius, intensity, kind = 1, seed = 0) {
    if (intensity <= 0) return;
    this.reserve();
    const i = this.count++, a = this.geometry.attributes;
    a.aCenter.setXYZ(i, center.x, center.y, center.z);
    a.aAxis.setXYZ(i, axis.x, axis.y, axis.z);
    a.aStyle.setXYZW(i, radius, intensity, kind, seed);
  }
}

/** Fleet-range torpedo markers (arrowheads), drawn over the additive effects. */
export class WeaponMarkers extends EffectBatch {
  constructor(scene) {
    super(scene, { aCenter: 3, aAxis: 3, aStyle: 4 }, markerVertex, markerFragment, 64, premultiplied);
    this.mesh.renderOrder = 26;
  }
  /** @param {string} faction 'alpha' | 'beta'; halfPx marker half-size in pixels */
  add(center, axis, intensity, faction, halfPx = 7) {
    if (intensity <= 0) return;
    this.reserve();
    const i = this.count++, a = this.geometry.attributes;
    a.aCenter.setXYZ(i, center.x, center.y, center.z);
    a.aAxis.setXYZ(i, axis.x, axis.y, axis.z);
    a.aStyle.setXYZW(i, halfPx, Math.min(1, intensity), faction === 'beta' ? 1 : 0, 0);
  }
}

/** Vertex-coloured, non-indexed part list merged into one geometry. */
function partList() {
  const parts = [];
  const part = (geometry, color, x = 0, y = 0, z = 0) => {
    const g = geometry.index ? geometry.toNonIndexed() : geometry;
    if (g !== geometry) geometry.dispose();
    g.translate(x, y, z);
    const c = new THREE.Color(color), colors = new Float32Array(g.attributes.position.count * 3);
    for (let i = 0; i < colors.length; i += 3) { colors[i] = c.r; colors[i + 1] = c.g; colors[i + 2] = c.b; }
    g.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    parts.push(g);
  };
  const merge = () => {
    const merged = mergeGeometries(parts);
    for (const p of parts) p.dispose();
    return merged;
  };
  return { part, merge };
}

const TORPEDO_R = 0.13;

/**
 * Space torpedo, body frame +Z nose (display units, ~1.95 long with the
 * bell): no fins - there is no air to bite. Ogive penetrator nose with a
 * seeker window, a clean propellant tank, an aft thrust frame carrying the
 * gimbal mount, and two rings of four recessed RCS nozzles at RCS_LAYOUT
 * that trim the course and slew the body. The engine
 * bell is a separate instanced mesh so it can gimbal.
 */
function torpedoGeometry(capacity) {
  const { part, merge } = partList();
  const R = TORPEDO_R;
  const cyl = (rTop, rBottom, len, seg = 24) =>
    new THREE.CylinderGeometry(rTop, rBottom, len, seg, 1, true).rotateX(Math.PI / 2);
  // Propellant tank (z -0.48..0.32) and the denser penetrator section ahead of it
  part(cyl(R, R, 0.8), 0xa7afb8, 0, 0, -0.08);
  part(cyl(R, R, 0.28), 0x6a737d, 0, 0, 0.46);
  // Ceramic tank jacket, dark expansion joints and copper service collars.
  for (const z of [-0.38, 0.21, 0.29, 0.52]) {
    part(cyl(R + 0.002, R + 0.002, 0.035, 32), 0x18202d, 0, 0, z);
    part(cyl(R + 0.003, R + 0.003, 0.013, 32), 0xe59a42, 0, 0, z + 0.021);
  }
  for (let k = 0; k < 8; k++) {
    const a = k * Math.PI / 4;
    part(new THREE.BoxGeometry(0.015, 0.008, 0.20).rotateZ(a), 0x52493c,
      0.117 * Math.cos(a), 0.117 * Math.sin(a), -0.57);
  }
  // Ogive nose (z 0.60..1.0) closing onto the seeker window
  const ogive = [];
  for (let i = 0; i <= 12; i++) {
    const u = i / 12;
    ogive.push(new THREE.Vector2(Math.max(0.03, R * Math.pow(1 - u * u, 0.62)), 0.6 + 0.4 * u));
  }
  part(new THREE.LatheGeometry(ogive, 24).rotateX(Math.PI / 2), 0x5e6772);
  part(new THREE.SphereGeometry(0.036, 12, 8).scale(1, 1, 0.75), 0x12303f, 0, 0, 0.995);
  // Aft thrust frame, bulkhead and gimbal mount (bell hangs off ENGINE.pivot)
  part(cyl(R, 0.116, 0.16), 0x49515b, 0, 0, -0.56);
  part(new THREE.CircleGeometry(0.116, 24).rotateX(Math.PI), 0x262b31, 0, 0, -0.64);
  part(new THREE.CylinderGeometry(0.048, 0.058, 0.035, 16).rotateX(Math.PI / 2), 0x3a3f46, 0, 0, ENGINE.pivot + 0.0175);
  // Panel seams and one cable raceway along +X (the quads sit clear of it)
  for (const z of [-0.48, 0.32, 0.6]) part(new THREE.TorusGeometry(R + 0.001, 0.005, 4, 32), 0x7d858d, 0, 0, z);
  part(new THREE.BoxGeometry(0.022, 0.018, 0.74), 0xc2a978, R + 0.008, 0, -0.08);
  // The RCS jet starts at the lip. Leave the mouth open and turn the
  // inside wall back down into a shadowed recess within the housing.
  const out = RCS_LAYOUT.radius;
  const facets = 16, mouth = 0.012, rim = 0.016, depth = 0.016;
  for (const z of RCS_LAYOUT.rings) {
    for (let k = 0; k < 4; k++) {
      const phi = RCS_LAYOUT.phase + k * Math.PI / 2, c = Math.cos(phi), s = Math.sin(phi);
      part(new THREE.BoxGeometry(0.04, 0.05, 0.075).rotateZ(phi), 0x646c75, c * (R + 0.008), s * (R + 0.008), z);
      const nozzle = (g, color) => part(g.rotateZ(phi - Math.PI / 2), color, c * out, s * out, z);
      nozzle(new THREE.LatheGeometry([
        new THREE.Vector2(0.013, -0.019), new THREE.Vector2(0.011, -0.013),
        new THREE.Vector2(rim, -0.003), new THREE.Vector2(rim, 0)
      ], facets), 0x414953);
      nozzle(new THREE.RingGeometry(mouth, rim, facets).rotateX(-Math.PI / 2), 0xbe9470);
      nozzle(new THREE.LatheGeometry([
        new THREE.Vector2(mouth, 0), new THREE.Vector2(0.006, -depth)
      ], facets), 0x191521);
      nozzle(new THREE.CircleGeometry(0.006, facets).rotateX(-Math.PI / 2).translate(0, -depth, 0), 0x010104);
    }
  }
  const g = merge();
  for (const name of ['aScorchA', 'aScorchB']) {
    g.setAttribute(name, new THREE.InstancedBufferAttribute(new Float32Array(4 * capacity), 4)
      .setUsage(THREE.DynamicDrawUsage));
  }
  return g;
}

// Shade the metal in model space so the far side hides each patch. Narrow
// white contact, orange centre, wider dull red stain as the light dies away.
function shadeScorch(shader) {
  const varyings = 'varying vec3 vSkin; varying vec4 vScorchA, vScorchB;\n';
  shader.vertexShader = varyings + 'attribute vec4 aScorchA, aScorchB;\n' +
    shader.vertexShader.replace('#include <begin_vertex>', `
      #include <begin_vertex>
      vSkin = position;
      vScorchA = aScorchA;
      vScorchB = aScorchB;
    `);
  shader.fragmentShader = varyings + `
    vec3 scorch(vec4 patchData) {
      if (patchData.w <= 0.0) return vec3(0.0);
      vec3 offset = vSkin - patchData.xyz;
      float h = patchData.w;
      float rr = dot(offset, offset) / (0.002 + 0.005*h);
      float hot = h*h*h;
      return vec3(1.7, 0.025, 0.002)*h*h*exp(-rr)
           + vec3(2.1, 0.42, 0.015)*hot*exp(-3.5*rr)
           + vec3(2.5, 2.5, 1.6)*hot*hot*exp(-22.0*rr);
    }
  ` + shader.fragmentShader.replace('#include <emissivemap_fragment>', `
    #include <emissivemap_fragment>
    totalEmissiveRadiance += max(scorch(vScorchA), scorch(vScorchB));
  `);
}

/** Engine bell hanging from its gimbal pivot at the origin, exit toward -Z. */
function bellGeometry(capacity) {
  const { part, merge } = partList();
  const L = ENGINE.bell, throat = 0.034, exit = ENGINE.exitRadius;
  // The wall, raised bands and cold pivot share a draw, with different
  // responses to heat. A negative value marks the recessed aperture.
  const metal = (g, color, response, z = 0) => {
    g.setAttribute('aResponse', new THREE.BufferAttribute(
      new Float32Array(g.attributes.position.count).fill(response), 1));
    part(g, color, 0, 0, z);
  };
  const pts = [];
  for (let i = 0; i <= 12; i++) {
    const u = i / 12;  // exit (u=0) -> throat (u=1): parabolic bell contour
    pts.push(new THREE.Vector2(Math.sqrt(exit * exit + (throat * throat - exit * exit) * u), -L * (1 - u)));
  }
  metal(new THREE.LatheGeometry(pts, 32).rotateX(Math.PI / 2), 0x5e4d3f, 1);
  for (let i = 1; i < 6; i++) {
    const u = i / 6;
    const r = Math.sqrt(exit * exit + (throat * throat - exit * exit) * u);
    metal(new THREE.TorusGeometry(r, 0.0035, 6, 32), 0xb3754c, 0.42, -L * (1 - u));
  }
  metal(new THREE.TorusGeometry(exit, 0.005, 6, 32), 0x8a7663, 0.6, -L);
  metal(new THREE.SphereGeometry(0.046, 12, 8), 0x3b3f45, 0, -0.02);
  metal(new THREE.CircleGeometry(exit * 0.95, 32).rotateX(Math.PI), 0x110b09, -1, -L + 0.012);
  const g = merge();
  g.setAttribute('aBellState', new THREE.InstancedBufferAttribute(new Float32Array(2 * capacity), 2)
    .setUsage(THREE.DynamicDrawUsage));
  return g;
}

// Keep the emission on the moving metal itself. The aperture is lit only
// while powered. The wall cools independently and remains visible on coast.
function shadeBell(shader) {
  shader.vertexShader = `
    attribute float aResponse;
    attribute vec2 aBellState;
    varying vec2 vBell;
  ` + shader.vertexShader.replace('#include <begin_vertex>', `
    #include <begin_vertex>
    float along = clamp(-position.z / ${ENGINE.bell}, 0.0, 1.0);
    float wall = aBellState.x * max(aResponse, 0.0) * (1.0 - 0.56*along*along);
    vBell = vec2(wall, aResponse < 0.0 ? aBellState.y : 0.0);
  `);
  shader.fragmentShader = 'varying vec2 vBell;\n' + shader.fragmentShader.replace('#include <opaque_fragment>', `
    float h = vBell.x;
    float h2 = h*h;
    vec3 ember = vec3(1.52, 0.082*h2*h2, 0.001*h2) * h2;
    ember *= 0.42 + 0.58 * abs(dot(normal, geometryViewDir));
    outgoingLight *= mix(vec3(1.0), vec3(0.65, 0.16, 0.11), smoothstep(0.08, 0.55, h));
    outgoingLight += ember + vBell.y * vec3(2.3, 2.6, 3.2);
    #include <opaque_fragment>
  `);
}

const NEG_Z = new THREE.Vector3(0, 0, -1);
const UNIT = new THREE.Vector3(1, 1, 1);

export class TorpedoBodies {
  constructor(scene, capacity = 64) {
    this.scene = scene;
    this.geometry = torpedoGeometry(capacity);
    this.bellGeometry = bellGeometry(capacity);
    this.material = new THREE.MeshStandardMaterial({ vertexColors: true, metalness: 0.72, roughness: 0.36 });
    this.material.onBeforeCompile = shadeScorch;
    // One untransformed copy for placing decals on the rendered surface.
    this.skin = new THREE.Mesh(this.geometry, this.material);
    this.ray = new THREE.Raycaster();
    this.hits = [];
    this.bellMaterial = new THREE.MeshStandardMaterial({
      vertexColors: true, metalness: 0.6, roughness: 0.45, side: THREE.DoubleSide
    });
    this.bellMaterial.onBeforeCompile = shadeBell;
    this.capacity = capacity;
    this.mesh = this.instanced(this.geometry, this.material, capacity);
    this.bell = this.instanced(this.bellGeometry, this.bellMaterial, capacity);
    this.pose = new THREE.Matrix4();
    this.local = new THREE.Matrix4();
    this.pivot = new THREE.Vector3(0, 0, ENGINE.pivot);
    this.tilt = new THREE.Quaternion();
    this.v = new THREE.Vector3();
    this.s = new THREE.Vector3(1, 1, 1);
  }

  instanced(geometry, material, capacity, prev = null) {
    const mesh = new THREE.InstancedMesh(geometry, material, capacity);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.frustumCulled = false;
    mesh.count = 0;
    if (prev) {
      mesh.instanceMatrix.array.set(prev.instanceMatrix.array);
      mesh.count = prev.count;
      prev.removeFromParent(); prev.dispose();
    }
    this.scene.add(mesh);
    return mesh;
  }

  begin() { this.mesh.count = 0; this.bell.count = 0; }

  scorch(i, localDir, heat, out) {
    const ray = this.ray.ray;
    ray.origin.set(0, 0, 0.11).addScaledVector(localDir, -2);
    ray.direction.copy(localDir);
    this.hits.length = 0;
    this.skin.raycast(this.ray, this.hits);
    if (!this.hits.length) return false;
    let first = this.hits[0];
    for (const hit of this.hits) if (hit.distance < first.distance) first = hit;
    out.copy(first.point);
    const { aScorchA: a, aScorchB: b } = this.geometry.attributes;
    const slot = a.getW(i) <= b.getW(i) ? a : b;
    if (slot.getW(i) < heat) slot.setXYZW(i, out.x, out.y, out.z, heat);
    return true;
  }

  /**
   * One torpedo: body pose (position + orientation quaternion, +Z nose) and
   * the gimbal deflection as body-local x/y components of the bell tilt
   * (radians; the bell exit swings toward that side). `scale` is the draw
   * scale (scene km per kit unit, render/Scale.js): the body is modelled
   * in kit units like the hulls.
   */
  add(position, quaternion, tiltX = 0, tiltY = 0, scale = 1, heat = 0, aperture = 0) {
    if (this.mesh.count === this.capacity) {
      this.capacity *= 2;
      const body = this.geometry;
      this.skin.geometry = this.geometry = torpedoGeometry(this.capacity);
      for (const name of ['aScorchA', 'aScorchB']) {
        this.geometry.attributes[name].array.set(body.attributes[name].array);
      }
      body.dispose();
      this.mesh = this.instanced(this.geometry, this.material, this.capacity, this.mesh);
      const old = this.bellGeometry;
      this.bellGeometry = bellGeometry(this.capacity);
      this.bellGeometry.attributes.aBellState.array.set(old.attributes.aBellState.array);
      old.dispose();
      this.bell = this.instanced(this.bellGeometry, this.bellMaterial, this.capacity, this.bell);
    }
    this.pose.compose(position, quaternion, scale === 1 ? UNIT : this.s.setScalar(scale));
    const i = this.mesh.count++;
    this.mesh.setMatrixAt(i, this.pose);
    this.geometry.attributes.aScorchA.setXYZW(i, 0, 0, 0, 0);
    this.geometry.attributes.aScorchB.setXYZW(i, 0, 0, 0, 0);
    const angle = Math.hypot(tiltX, tiltY);
    if (angle > 1e-6) {
      const k = Math.sin(angle) / angle;
      this.tilt.setFromUnitVectors(NEG_Z, this.v.set(tiltX * k, tiltY * k, -Math.cos(angle)));
    } else {
      this.tilt.identity();
    }
    this.local.compose(this.pivot, this.tilt, UNIT).premultiply(this.pose);
    this.bell.setMatrixAt(i, this.local);
    this.bellGeometry.attributes.aBellState.setXY(i, heat, aperture);
    this.bell.count = this.mesh.count;
    return i;
  }

  end() {
    const n = this.mesh.count;
    this.mesh.visible = this.bell.visible = n > 0;
    if (!n) return;
    uploadPrefix(this.geometry.attributes.aScorchA, n);
    uploadPrefix(this.geometry.attributes.aScorchB, n);
    uploadPrefix(this.bellGeometry.attributes.aBellState, n);
    uploadPrefix(this.mesh.instanceMatrix, n);
    uploadPrefix(this.bell.instanceMatrix, n);
  }

  dispose() {
    for (const m of [this.mesh, this.bell]) { m.removeFromParent(); m.dispose(); }
    this.geometry.dispose(); this.bellGeometry.dispose();
    this.material.dispose(); this.bellMaterial.dispose();
  }
}

/**
 * GLSL of the shared weapon batches (WeaponBatches.js): one program for every
 * streak, one for every flash, one for the fleet-range arrowheads. Which
 * picture a quad shows is its `kind` (RIBBON / FLASH below), so a whole fleet
 * action stays three draws however many different effects it holds.
 *
 * House style. Everything electric is drawn THIN: a core a pixel or two wide
 * that is far brighter than the bloom threshold, a narrow coloured sheath and
 * black space right beside it. The guns are the exception: they drive the slug
 * with plasma, and that plasma leaves the bore as a body of gas (JET, PLASMA).
 * It is torn into filaments and opens up without ever slowing down, because
 * nothing out there stops it. The palette is one family from the coils to the
 * thrusters: cyan-white where it is hottest, blue, then violet as it thins
 * out. Torpedo motors burn hydrogen rose instead (MotorPlume.js).
 */
import { FAN_GLSL } from './MotorPlume.js';

/** Ribbon kinds (aStyle.z of WeaponRibbons). `aAge` means what the note says. */
export const RIBBON = {
  TRACER: 0,    // slug streak; age = gun class
  WAKE: 1,      // slug's ionised track; age = age at each end
  BEAM: 2,      // point-defence beam; age = half-width at the target, spread there (PdBeam.js)
  PLUME: 3,     // motor exhaust too small for the volume; age = neck / tail width
  SPARK: 4,     // hot fragment; age = cooling 0..1
  RETARGET: 5,  // retarget dash
  THRUSTER: 7,  // plasma thruster pulse; age = 0..1 snapping out, 1..2 collapsing
  ENGAGE: 8,    // fleet-range engagement line; age = dash count
  JET: 9,       // plasma out of a gun's bore (seed + 2: out of a vent), fanning out; age = 0..1 through its life
  ARC: 10,      // electrical bolt; age = 0 bridges two points, 1 free end
  FROST: 12,    // tumbling ice flake / cold spark; age = cooling 0..1
  GAS: 13       // cold-gas streamer; age = 0..1 through its life
};

/** Flash kinds (aStyle.z of WeaponFlashes). Rings, vapour and plasma add their age fraction. */
export const FLASH = {
  WELL: -1,       // lit interior of an open launch cell (oriented disc)
  RING: 0,        // magnetic ring seen in perspective: 0 fresh .. 0.45 breaking up
  FLASH: 1, HIT: 2,
  GLINT: 3,       // hard little star; seed carries the tint (GLINT_TINT)
  COIL: 4,        // induction glow; seed fraction = charge (violet -> blue-white)
  GLOW: 5,        // soft glow: cold blue (drive wash on plating), or seed MOTOR_GLOW: a lit motor's bell from afar
  LENS: 6,        // point-defence emitter
  VAPOUR: 7,      // cold gas: 7 fresh .. 7.98 gone
  PLASMA: 8       // a gun's plasma set free: 8 white-hot .. 8.98 gone
};

/** `seed` offsets of a GLINT: the side code of factionSeed, plus sunlight. */
export const GLINT_TINT = { plasma: 0, alpha: 2, beta: 4, sun: 6 };

/** `seed` of a GLOW that stands for a burning torpedo motor (above every side code). */
export const MOTOR_GLOW = 8;

/** Near-plane margin of the ribbon clip (ribbonVertex: zc = -RIBBON_NEAR_K * near). */
export const RIBBON_NEAR_K = 1.02;

/** Half-pictures from the centre at which a beam is cut (1 = the edge). */
export const SIDE_MARGIN = 3;

/** A beam's light runs on past the round it hits for this many spot radii. */
export const BEAM_PAST = 3;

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
  // Beam only. Its two ends differ in width a hundredfold on screen, so what
  // has to be exact along the run is divided per fragment:
  // offset across, half-width of the strip, size of a pixel, real half-width
  RIBBON_VARYING vec4 vBeam;
`;

export const ribbonVertex = /* glsl */`
  attribute vec3 aFrom;
  attribute vec3 aTo;
  attribute vec4 aStyle; // width, intensity, kind, seed
  attribute vec2 aAge;   // trail age at each endpoint (beam: half-width and spread at aTo)
  uniform float uPixelWorld;
  ${ribbonVaryings}
  #include <common>
  #include <logdepthbuf_pars_vertex>
  void main() {
    vec3 from = (viewMatrix * vec4(aFrom, 1.0)).xyz;
    vec3 to = (viewMatrix * vec4(aTo, 1.0)).xyz;
    bool beam = aStyle.z > 1.5 && aStyle.z < 2.5;
    // Light that misses the round runs on past it (BEAM_PAST) and fades there.
    float hit = 1.0;
    if (beam) {
      float run = distance(from, to), past = min(${BEAM_PAST.toFixed(1)} * aAge.x, run);
      hit = run / (run + past);
      to = from + (to - from) / hit;
    }
    // Clip the segment to just in front of the near plane, in view space
    // (ribbonClip mirrors this). A ribbon with an end behind the camera - a
    // beam passing beside it, its turret behind it - otherwise interpolates
    // the near end's pixel-floor width into a wedge hundreds of pixels wide.
    // [u0, u1] is the visible part of the 0..1 run.
    float zc = -${RIBBON_NEAR_K.toFixed(2)} * projectionMatrix[3][2] / (projectionMatrix[2][2] - 1.0);
    if (from.z > zc && to.z > zc) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);   // wholly behind: degenerate, off screen
      return;
    }
    float u0 = from.z > zc ? (zc - from.z) / (to.z - from.z) : 0.0;
    float u1 = to.z > zc ? (zc - from.z) / (to.z - from.z) : 1.0;
    if (beam) {
      // Cut a beam a little outside the picture too (sideClip mirrors this).
      // With its target behind the camera the near clip alone leaves a strip
      // millions of pixels long, and the beam vanished in rounding.
      vec4 ca = projectionMatrix * vec4(from, 1.0), cb = projectionMatrix * vec4(to, 1.0);
      vec4 fa = ${SIDE_MARGIN.toFixed(1)} * ca.w + vec4(ca.x, -ca.x, ca.y, -ca.y);
      vec4 fb = ${SIDE_MARGIN.toFixed(1)} * cb.w + vec4(cb.x, -cb.x, cb.y, -cb.y);
      for (int i = 0; i < 4; i++) {
        float f0 = i == 0 ? fa.x : i == 1 ? fa.y : i == 2 ? fa.z : fa.w;
        float f1 = i == 0 ? fb.x : i == 1 ? fb.y : i == 2 ? fb.z : fb.w;
        if (f0 < 0.0 && f1 < 0.0) u1 = -1.0;
        else if (f0 < 0.0) u0 = max(u0, f0 / (f0 - f1));
        else if (f1 < 0.0) u1 = min(u1, f0 / (f0 - f1));
      }
      if (u1 <= u0) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
      }
    }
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
    bool slug = kind < 0.5;
    bool plume = kind > 2.5 && kind < 3.5;
    bool jet = kind > 6.5 && kind < 7.5;
    bool engage = kind > 7.5 && kind < 8.5;
    // Shapes with their own profile: jet, arc, gas. The strip is
    // only the canvas, so it may be as wide as they need.
    bool shaped = kind > 8.5 && kind < 10.5 || kind > 12.5 && kind < 13.5;
    // Half-width floor >= 1 px: a narrower strip rasterises as beads.
    // Slug tracers carry their gun class in aAge: heavier rounds keep a
    // fatter streak at the pixel floor (battery 1.1 px .. siege 2.15 px
    // half-width) and are allowed a fatter one up close (3 .. 7.5 px).
    float floorPx = slug ? 1.1 + 0.35 * aAge.x : beam ? 1.6 * mix(1.0, clamp(sqrt(max(aAge.y, 0.0)), 0.8, 1.7), u) : plume ? 1.2 : engage ? 0.75 : jet || shaped ? 1.3 : 1.0;
    float capPx = plume || shaped || jet ? 4096.0 : engage ? 2.2 : beam ? 220.0
      : slug ? 3.0 + 1.5 * aAge.x : 3.0;
    float real = beam ? mix(aStyle.x, aAge.x, u / hit) : aStyle.x;
    float width = max(pixel * floorPx, min(real, pixel * capPx));
    // Thin effects retain a controlled subpixel contribution at fleet scale.
    float minCover = slug ? 0.5 : kind < 1.5 ? 0.07 : beam ? 1.0 : engage ? 1.0 : shaped || jet ? 0.1 : 0.3;
    vCover = max(minCover, min(1.0, aStyle.x / width));
    // Let the round bell marker take over as the strip turns end-on.
    if (plume) vCover *= smoothstep(0.0, 1.0, spanPx);
    // So do a gun's puffs for its jet, which would turn into a bar.
    if (kind > 8.5 && kind < 9.5) vCover *= smoothstep(0.5, 1.8, spanPx * pixel / width);
    // Half-width in pixels: the fragment keeps the bright core >= ~1.5 px
    // wide so a thin line never alternates hit/miss (beading) along its run.
    vPx = width / pixel;
    // Restrict the motor strip to the expanding cone, with room for
    // antialiasing at the nozzle. Interpolate transverse distance inside
    // this trapezoid so the shader can follow uninterrupted radial lines.
    // A slug is a hard head drawing a streak that thins to a point.
    float taper = plume ? mix(min(1.0, max(1.6*aAge.x, 3.0/vPx)), 1.0, u)
      : slug && vPx > 1.6 ? mix(1.0, 0.22, smoothstep(0.0, 1.0, u)) : 1.0;
    p.xy += vec2(-d.y, d.x) * position.y * 2.0 * width * taper;
    gl_Position = projectionMatrix * vec4(p, 1.0);
    vUv = vec2(u, plume ? 0.5 + position.y * taper : uv.y);
    vStyle = aStyle;
    vBeam = beam ? vec4(position.y * 2.0 * width, width, pixel, real) : vec4(0.0, 1.0, 1.0, 1.0);
    // A beam: negative on its way, 0..1 past the hit; and how far it has spread
    if (beam) vUv = vec2((u - hit) / max(1.0 - hit, 1e-7), mix(1.0, aAge.y, u / hit));
    // A beam counts its run in beam widths from the lens, so the shimmer
    // has one size on the hull whether the round is 1 or 200 km out.
    vAge = beam ? u / hit * distance(aFrom, aTo) / max(aStyle.x, 1e-9) : mix(aAge.x, aAge.y, u);
    #include <logdepthbuf_vertex>
  }
`;

export const ribbonFragment = /* glsl */`
  uniform float uTime;
  ${ribbonVaryings}
  #include <common>
  #include <logdepthbuf_pars_fragment>

  float hash1(float n) { return fract(sin(n * 12.9898) * 43758.5453); }
  ${FAN_GLSL}
  // Value noise in one dimension: straight runs between random points for a
  // bolt, eased ones for gas.
  float jag(float x, float s) {
    float i = floor(x);
    return mix(hash1(i + s), hash1(i + 1.0 + s), x - i) * 2.0 - 1.0;
  }
  float soft(float x, float s) {
    float i = floor(x), f = x - i;
    return mix(hash1(i + s), hash1(i + 1.0 + s), f*f*(3.0 - 2.0*f));
  }
  // Centre line of a bolt across the strip, pinned where it starts and,
  // for a bridging one, where it lands.
  float bolt(float x, float s, float freed) {
    float pin = mix(4.0*x*(1.0 - x), min(1.0, x*2.6), freed);
    return pin * (0.44*jag(x*4.0, s) + 0.21*jag(x*11.0, s + 31.0) + 0.09*jag(x*27.0, s + 63.0));
  }
  // Distance to a curve in pixels, whatever its slope on screen
  float px(float g) { return abs(g) / max(length(vec2(dFdx(g), dFdy(g))), 1e-5); }

  void main() {
    #include <logdepthbuf_fragment>
    // Guard the exponential profiles against subpixel rounding at the ends.
    float x = clamp(vUv.x, 0.0, 1.0); // hot head / nozzle -> tail
    float v = clamp(vUv.y * 2.0 - 1.0, -1.0, 1.0);
    float y = abs(v);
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
      // Hypervelocity slug: a hard white head and a needle that runs from the
      // side's bright tint to its deep one and thins to nothing. vAge is the
      // gun class (0 battery .. 3 siege): bigger guns throw a longer head and
      // carry a violet corona that hugs it.
      float cls = vAge;
      vec3 near = side < 0.5 ? vec3(0.8,0.9,1.1) : side < 1.5 ? vec3(0.22,1.0,2.1) : vec3(2.2,0.74,0.14);
      vec3 far = side < 0.5 ? vec3(0.1,0.3,0.6) : side < 1.5 ? vec3(0.03,0.2,1.05) : vec3(0.95,0.09,0.03);
      float head = exp(-x * (13.0 - 2.2 * cls));
      float left = 1.0 - x;
      vec3 tint = mix(near, far, smoothstep(0.0, 0.7, x));
      vec3 hot = mix(vec3(3.9,3.8,3.7), tint * 1.7, smoothstep(0.03, 0.42, x));
      color = hot * core * ((1.55 + 0.35 * cls) * head + 0.5 * left * left)
        + tint * halo * (0.62 * head + 0.34 * left * left * left);
      if (cls > 1.5) color += vec3(0.5,0.26,1.7) * halo * exp(-x * 5.0) * 0.7;
      color *= smoothstep(0.0, 0.012, x);
    } else if (kind < 1.5) {
      // Slug wake: a hairline of ionised gas in the side's tint
      float cooling = max(0.0, 1.0 - vAge);
      cooling *= cooling;
      float wisps = 0.8+0.2*sin(x*13.0 + seed*51.0 - uTime*2.0);
      vec3 cold = side < 0.5 ? vec3(0.05,0.24,0.5) : side < 1.5 ? vec3(0.04,0.27,0.85) : vec3(0.72,0.15,0.05);
      color = mix(cold, vec3(0.75,0.8,1.0), cooling*cooling*0.7)
        * (core*0.6 + halo*0.28) * cooling * wisps;
    } else if (kind < 2.5) {
      // Point-defence beam: a column of light as wide as the real one, from
      // the turret's mirror to the spot on the round, round a hairline core
      // with packets of light running out from the lens. The same power on
      // more width is dimmer. vAge counts beam widths from the lens; the
      // packets fade out before they alias.
      float seen = 1.0 - smoothstep(0.04, 0.2, fwidth(vAge) / 90.0);
      float run = vAge * 0.07 - uTime * 30.0 + seed * 40.0;
      float wave = 0.5 + 0.5 * sin(run);
      float packet = wave * wave;
      packet *= packet * seen;
      float live = 1.0 + seen * 0.10 * sin(vAge * 0.31 - uTime * 74.0);
      float spread = vUv.y, px = vBeam.z;
      float across = abs(vBeam.x), wide = vBeam.y / px;   // half-width of the strip in pixels
      float r = min(1.0, across / vBeam.y);
      // At the pixel floor the core is an antialiased line of constant
      // width: its two edge pixels always add up to the same light, where a
      // soft profile swells and shrinks along the run like a string of beads.
      float dpx = across / px;
      float thin = mix(1.0 - smoothstep(0.1, 1.3, dpx), exp(-dpx*dpx/1.1), smoothstep(1.7, 3.5, wide));
      float column = (1.0 - r*r) * smoothstep(1.4, 4.0, wide);
      // Finer than a pixel the beam is a thread, not a girder
      float fine = mix(0.13, 0.85, smoothstep(0.15, 2.2, vBeam.w / px));
      color = (vec3(1.35,2.75,1.75) * thin * (0.72 + 0.85 * packet) * clamp(pow(max(spread, 0.05), -0.8), 0.3, 1.2) * step(vUv.x, 0.0)
        + vec3(0.05,0.70,0.32) * column * (0.24 + 0.2 * packet) * clamp(pow(max(spread, 0.05), -1.3), 0.12, 1.5) * (1.0 - smoothstep(0.0, 1.0, vUv.x))) * live * fine;
    } else if (kind < 3.5) {
      // Motor exhaust seen from too far for the volume: the same fan
      // (render/MotorPlume.js), a strip across it. vAge = neck / tail width.
      float fan = vAge + (1.0 - vAge) * x;
      float u = y / max(fan, 1.6/vPx);
      vec3 l = fanLayers(u, fan / max(vAge, 1e-3));
      // gusts running out along the streamlines, never straight across them
      float lane = v / max(fan, 1.6/vPx) * 2.2 + 7.0, run = x*5.0 - mod(uTime, 97.0)*11.5 + seed*31.0;
      float gust = mix(soft(run, 17.0*floor(lane)), soft(run, 17.0*floor(lane) + 17.0), smoothstep(0.0, 1.0, fract(lane)));
      l.yz *= 1.0 + 1.1 * (gust - 0.5) * smoothstep(0.08, 0.42, u);
      color = fanColor(l, fan / max(vAge, 1e-3));
      color *= (1.0 - smoothstep(0.35, 1.0, x)) * (1.0 - smoothstep(0.8, 1.0, u));
    } else if (kind < 4.5) {
      color = mix(vec3(2.5,2.15,1.65),vec3(1.0,0.16,0.015),vAge)*core*ends;
    } else if (kind < 5.5) {
      float dash = smoothstep(0.25,0.4,fract(x*32.0));
      color = vec3(0.08,0.55,0.5)*halo*dash;
    } else if (kind < 7.5) {
      // Plasma thruster pulse. It snaps out of the nozzle to full length
      // (age 0..1), stands there as a smooth lance inside a thin violet cone, then lets go of the nozzle and collapses
      // outward (age 1..2). Never a puff: nothing here drifts.
      float reach = min(vAge, 1.0), gone = clamp(vAge - 1.0, 0.0, 1.0);
      float front = 1.0 - smoothstep(0.72*reach, reach + 0.001, x);
      float root = gone > 0.0 ? smoothstep(gone*0.85 - 0.12, gone*0.85, x) * (1.0 - gone) : 1.0;
      float lw = max(0.075 + 0.05*x - 0.05*gone, 1.0/vPx);
      float lance = exp(-y*y/(lw*lw)) * exp(-x*2.6) * (1.0 + 0.4*exp(-x*9.0));
      float sw = max(0.17 + 0.2*x, 1.3/vPx);
      float sheath = exp(-y*y/(sw*sw)) * exp(-x*2.9);
      float cone = 0.16 + 0.8*x, r = y / cone, rim = (r - 0.84) * 6.0;
      float shell = (exp(-rim*rim) + 0.22*exp(-r*r*2.5)) * exp(-x*3.6) * smoothstep(2.0, 6.0, vPx);
      color = (vec3(2.7,3.9,4.4)*lance + vec3(0.32,0.52,2.5)*sheath*0.8
        + vec3(0.42,0.2,1.55)*shell*0.42) * front * root;
      color *= 1.0 - smoothstep(0.86, 1.0, y);
    } else if (kind < 8.5) {
      // Engagement line: a thin faction-coloured dash marching from the
      // shooter to its target; aAge carries the dash count for the length
      float dash = smoothstep(0.3, 0.42, fract(x * vAge - uTime * 1.2)) * (1.0 - smoothstep(0.8, 0.92, fract(x * vAge - uTime * 1.2)));
      vec3 tint = side < 1.5 ? vec3(0.16,0.82,1.0) : vec3(1.0,0.54,0.24);
      color = tint * core * (0.35 + 0.65 * dash) * smoothstep(0.0, 0.04, x) * (1.0 - smoothstep(0.9, 1.0, x));
    } else if (kind < 9.5) {
      // Plasma jet. Every filament runs dead straight out of the bore, so it
      // is drawn in the streamline a, not across the strip. Where the fan is
      // narrow the gas is dense and white; spreading alone thins and cools it.
      // The pulse is short: its end leaves the bore as the front runs away.
      float f = clamp(vAge, 0.0, 1.0);
      float cone = 0.12 + 0.88*x;
      float a = v / max(cone, 1.6/vPx);
      float s = floor(seed*331.0);
      float strands = 0.18 + 2.1*soft(a*6.0 + 20.0, s)*soft(a*17.0 + 60.0, s + 11.0);
      float thin = 0.12/cone;
      float hot = side > 0.5 ? 0.0 : exp(-a*a*(9.0 + 40.0*x));
      float body = exp(-a*a*2.6)*(1.0 - smoothstep(0.72, 1.0, abs(a)));
      float dense = sqrt(thin);
      float free = smoothstep(1.15*f - 0.22, 1.15*f + 0.02, x);
      float front = 1.0 - smoothstep(0.1, 1.0, x);
      color = vec3(3.6,4.4,5.2)*hot*mix(1.0, strands, 0.7)*dense
        + mix(vec3(0.34,0.16,1.3), vec3(0.16,0.72,2.6), smoothstep(0.22, 0.6, dense))*body*strands*dense*1.5;
      color *= front*free*(1.0 - f)*sqrt(1.0 - f);
    } else if (kind < 10.5) {
      // Electrical bolt with one fork, drawn in the strip: one quad a bolt
      float s = floor(seed * 997.0);
      float g = v - bolt(x, s, vAge);
      float w = max(0.85, 0.016*vPx), d = px(g)/w;
      float fade = 1.0 - vAge * smoothstep(0.25, 1.0, x);
      float hot = exp(-d*d) * fade;
      float glow = exp(-abs(g)*9.0) * fade;
      float x0 = 0.22 + 0.4*hash1(s + 5.0), fx = x - x0;
      float lean = hash1(s + 9.0) > 0.5 ? 1.0 : -1.0;
      float h = v - bolt(x0, s, vAge) - lean*fx*1.25 - 0.55*fx*jag(x*13.0, s + 90.0);
      float e = px(h)/max(0.8, w*0.7);
      float twig = exp(-e*e) * smoothstep(0.0, 0.015, fx) * (1.0 - smoothstep(0.1, 0.4, fx));
      color = vec3(3.0,3.5,4.6) * (hot + 0.55*twig) + vec3(0.36,0.3,2.1) * glow * 0.42;
      color *= (1.0 - smoothstep(0.8, 1.0, y)) * smoothstep(0.0, 0.01, x) * (1.0 - (1.0 - vAge)*smoothstep(0.99, 1.0, x));
    } else if (kind < 12.5) {
      // Ice flake or cold spark: blue-white, dimming to blue
      color = mix(vec3(2.2,2.7,3.4), vec3(0.2,0.42,1.3), vAge)*core*ends;
    } else if (kind < 13.5) {
      // Cold-gas streamer: hard at the vent, feathering into streaks that
      // run along the flow. Lit by the sun, not glowing, so it stays grey.
      float f = clamp(vAge, 0.0, 1.0);
      float cone = 0.13 + 0.8*sqrt(x);
      float r = y / cone;
      float s = floor(seed*331.0);
      float streak = 0.55 + 0.9*soft(v/cone*5.0 + 9.0, s) * soft(x*5.0 - f*3.0 + 7.0, s + 11.0 + floor(v/cone*3.0 + 5.0));
      float body = exp(-r*r*2.6) * (1.0 - smoothstep(0.7, 1.0, r));
      float along = exp(-x*2.6) * (1.0 - smoothstep(0.55, 1.0, x)) * smoothstep(f*0.9 - 0.25, f*0.9, x);
      color = vec3(0.62,0.74,0.92) * body * streak * along * (1.0 - f);
    }
    gl_FragColor = vec4(color * vStyle.y * vCover, 1.0);
  }
`;

export const flashVertex = /* glsl */`
  attribute vec3 aCenter;
  attribute vec3 aAxis;
  attribute vec4 aStyle; // radius, intensity, kind, seed
  uniform float uPixelWorld;
  varying vec2 vUv;
  varying vec4 vStyle;
  varying float vCover;
  varying float vTilt;
  #include <common>
  #include <logdepthbuf_pars_vertex>
  void main() {
    vec3 p = (viewMatrix * vec4(aCenter,1.0)).xyz;
    float pixel = uPixelWorld * max(0.01,-p.z);
    float kind = aStyle.z;
    bool faint = kind > 2.5;
    float r = max(aStyle.x,pixel*(faint ? 1.0 : 2.0));
    // Glints, coil glow and vapour keep their energy at the pixel floor, so
    // they fade out with range instead of growing into dots.
    vCover = faint ? min(1.0, aStyle.x*aStyle.x/(r*r)) : 1.0;
    vec2 corner = position.xy * 2.0;
    vTilt = 1.0;
    if (kind < 0.5) {
      // A ring or a cell mouth lies across its axis. Draw the ellipse it
      // projects to in a camera-facing quad: seen edge-on, a flat ring is
      // no wider than a hair and flickers, this one keeps its tube.
      vec3 n = mat3(viewMatrix) * aAxis;
      n *= inversesqrt(max(dot(n, n), 1e-12));
      vec3 eye = -p * inversesqrt(max(dot(p, p), 1e-12));
      vTilt = max(abs(dot(n, eye)), 0.06);
      vec2 minor = n.xy - eye.xy * dot(n, eye);
      float m = dot(minor, minor);
      minor = m > 1e-8 ? minor * inversesqrt(max(m, 1e-8)) : vec2(0.0, 1.0);
      corner.y *= min(1.0, vTilt + 0.22);
      p.xy += (vec2(minor.y, -minor.x)*corner.x + minor*corner.y) * r;
    } else if (kind > 7.5) {
      // Freed plasma is drawn out along its flight, and so are its threads
      vec3 n = mat3(viewMatrix) * aAxis;
      n *= inversesqrt(max(dot(n, n), 1e-12));
      float m = length(n.xy);
      vec2 along = m > 1e-4 ? n.xy / m : vec2(0.0, 1.0);
      p.xy += (vec2(along.y, -along.x)*corner.x + along*corner.y*(1.0 + 0.7*m)) * r;
    } else {
      p.xy += corner * r;
    }
    if (kind > 7.5) {
      // Hull and barrel would cut the flat quad along a hard line: draw it
      // from a little nearer (same place on screen). It clears away from a
      // camera inside it.
      float away = max(-p.z, 1e-6);
      vCover *= smoothstep(0.5, 1.7, away/r);
      p *= 1.0 - min(0.3, 0.45*r/away);
    }
    gl_Position = projectionMatrix * vec4(p,1.0);
    vUv = corner;
    vStyle = aStyle;
    // A vapour puff turns as it spreads. Rotate its sampling coordinates
    // here, once per corner.
    if (kind > 6.5 && kind < 7.5) {
      float ang = aStyle.w * 6.28318 + (kind - 7.0) * 0.7;
      float ca = cos(ang), sa = sin(ang);
      vUv = mat2(ca, -sa, sa, ca) * vUv;
    }
    #include <logdepthbuf_vertex>
  }
`;

export const flashFragment = /* glsl */`
  uniform sampler2D uShards;   // DamageLook.shardTexture: ridged threads in alpha
  varying vec2 vUv;
  varying vec4 vStyle;
  varying float vCover;
  varying float vTilt;
  #include <common>
  #include <logdepthbuf_pars_fragment>
  void main() {
    #include <logdepthbuf_fragment>
    vec2 p = vUv;
    float r = length(p);
    float kind = vStyle.z;
    float edge = 1.0 - smoothstep(0.6, 1.0, r);
    vec3 col;
    if (kind < -0.5) {
      // Open launch cell: lamps round the wall, a paler floor
      vec2 q = vec2(p.x, p.y / vTilt);
      float e = length(q), rim = (e - 0.80) * 7.0;
      col = (vec3(1.0,1.75,2.6)*exp(-rim*rim) + vec3(0.34,0.62,1.0)*(1.0 - smoothstep(0.7, 0.98, e)))
        * (1.0 - smoothstep(0.92, 1.0, e));
    } else if (kind < 0.5) {
      // Magnetic ring: a thin tube of trapped plasma. Fresh it is a clean
      // bright hoop; as it ages the hoop breaks into beads and threads.
      float f = clamp(kind * 2.2, 0.0, 1.0);
      vec2 q = vec2(p.x, p.y / vTilt);
      float e = max(length(q), 1e-4);
      vec2 grad = vec2(q.x, q.y / vTilt) / e;
      float off = (e - 0.76) / max(length(grad), 1e-4);
      float ang = atan(q.y, q.x + 1e-6), s = vStyle.w * 73.0;
      float beads = 0.5 + 0.5*sin(ang*9.0 + s + 2.0*sin(ang*2.0 + s));
      float threads = mix(0.8 + 0.2*beads, beads*beads*1.5, f);
      off += f*(0.013*sin(ang*5.0 + s) + 0.010*sin(ang*13.0 - s*1.7));   // frayed, still round
      // A hair-thin shock front, never finer than a pixel, with the field
      // it has swept up trailing off on the inside only
      float fine = (0.012 + 0.016*f) / max(0.8*fwidth(e), 1e-5);
      float tube = off / (0.012 + 0.016*f) * min(1.0, fine);
      float skirt = off * (off > 0.0 ? 26.0 : 6.5);
      // looking along the tube at the ends of the ellipse gathers more light
      float limb = 1.0 + 1.1*(1.0 - vTilt)*smoothstep(0.35, 0.8, abs(q.x));
      vec3 hot = mix(vec3(2.4,3.3,4.2), vec3(0.5,0.42,2.0), f);
      col = (hot*(0.26 + 0.46*min(1.0, fine))*exp(-tube*tube) + mix(vec3(0.14,0.5,1.9), vec3(0.3,0.1,1.0), f)*exp(-skirt*skirt)*0.26)
        * threads * limb * (1.0 - smoothstep(0.92, 1.0, r));
    } else if (kind > 7.5) {
      // Plasma set free by a gun. A ball of light first; as it opens up, the
      // threads it is made of come apart and the thin ones go dark first.
      float f = clamp(kind - 8.0, 0.0, 1.0), s = vStyle.w;
      vec2 o = vec2(s*7.13, s*3.71);
      vec2 q = p*vec2(1.0, 0.72);
      float big = texture2D(uShards, q*0.10 + o).a;
      float fine = texture2D(uShards, q*0.25 + (big - 0.45)*vec2(0.11, -0.08) + o.yx).a;
      float ball = max(1.0 - r*r, 0.0);
      ball *= sqrt(ball);
      float threads = 0.62*big + 0.62*fine;
      float torn = smoothstep(-0.12, 0.40, f);
      float gas = ball*mix(1.0, smoothstep(0.16 + 0.36*f, 1.05, threads + 0.36*ball*(1.0 - f)), torn);
      float heat = gas*(1.0 - f);
      vec3 tint = mix(vec3(0.40,0.20,1.35), vec3(0.18,0.74,2.4), smoothstep(0.02, 0.34, heat));
      col = tint*gas*1.3 + vec3(2.3,2.9,3.4)*heat*heat*(0.35 + 1.5*heat);
    } else if (kind > 6.5) {
      // Cold gas: thin, torn vapour in sunlight. It opens up and is gone.
      float f = clamp(kind - 7.0, 0.0, 1.0), s = vStyle.w;
      vec2 w = p + vec2(sin(p.y*3.4 + s*41.0 + f*2.0), cos(p.x*3.7 - s*37.0 + f*1.8)) * 0.22;
      float n = 0.5 + 0.5*sin(w.x*5.1 + s*13.0)*cos(w.y*4.7 - s*17.0);
      float m = 0.5 + 0.5*sin((w.x + w.y)*8.3 - s*31.0)*sin((w.x - w.y)*7.7 + s*53.0);
      float torn = smoothstep(0.1 + 0.3*f, 1.05 + 0.2*f, 0.62*n + 0.55*m);
      col = vec3(0.52,0.62,0.78) * exp(-dot(w, w)*(2.8 - f)) * edge * (0.36 + 0.75*torn);
    } else if (kind > 5.5) {
      // Point-defence emitter: a pin of light with four hair-thin spikes
      float cross4 = exp(-abs(p.x)*46.0)*exp(-abs(p.y)*3.4) + exp(-abs(p.y)*46.0)*exp(-abs(p.x)*3.4);
      col = vec3(3.0,3.9,3.2)*exp(-r*r*95.0) + (vec3(0.5,2.3,1.0)*cross4*0.75
        + vec3(0.04,0.7,0.26)*exp(-r*r*13.0)*0.4) * edge;
    } else if (kind > 4.5) {
      // Soft glow: exhaust wash piling up on plating, or a motor's bell
      float hot = step(7.5, vStyle.w);
      col = mix(vec3(1.9,2.1,2.5), vec3(2.5,2.1,2.0), hot)*exp(-r*r*10.0)
        + mix(vec3(0.3,0.55,1.1), vec3(1.0,0.36,0.62), hot)*exp(-r*r*3.2)*(1.0-smoothstep(0.55,1.0,r))*0.75;
    } else if (kind > 3.5) {
      // Induction field round a charging coil: violet, blue, then blue-white
      float c = fract(vStyle.w);
      vec3 tint = mix(vec3(0.42,0.08,1.5), vec3(0.05,0.5,2.2), smoothstep(0.12, 0.62, c));
      col = (tint*1.1 + vec3(0.5,0.7,0.5)*c*c)*exp(-r*r*20.0) + tint*0.42*exp(-r*r*5.5)*edge;
    } else if (kind > 2.5) {
      // Hard little star: thruster mouths, running lights, sun on metal
      float code = floor(vStyle.w * 0.5 + 0.001);
      vec3 tint = code < 0.5 ? vec3(0.35,0.95,2.6) : code < 1.5 ? vec3(0.08,0.85,2.4)
        : code < 2.5 ? vec3(2.6,0.62,0.08) : vec3(1.7,1.5,1.25);
      float cross4 = exp(-abs(p.x)*38.0)*exp(-abs(p.y)*4.4) + exp(-abs(p.y)*38.0)*exp(-abs(p.x)*4.4);
      col = (tint*0.7 + vec3(1.9))*exp(-r*r*70.0) + (tint*exp(-r*r*12.0)*0.42 + tint*cross4*0.55)*edge;
    } else {
      // White-hot kernel, warm bloom skirt; the skirt carries most of the
      // visible size so a flash reads at a glance, not only through bloom.
      col = vec3(3.0,2.7,2.2)*exp(-r*r*22.0) + vec3(1.3,0.5,0.16)*exp(-r*r*5.0)*edge*0.55;
      if (kind > 1.5) {
        float rays = pow(max(0.0,1.0-abs(p.x*p.y)*60.0),3.0)*exp(-r*5.0);
        col += vec3(1.6,0.95,0.4)*rays;
      }
    }
    gl_FragColor = vec4(col*vStyle.y*vCover,1.0);
  }
`;

// Torpedo marker at fleet range: a filled faction arrowhead pointing along
// the round's screen-space heading, with a dark outline so it reads against
// bright nebula and explosions - unlike the Tracks checkpoint diamond.
export const markerVertex = /* glsl */`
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

export const markerFragment = /* glsl */`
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

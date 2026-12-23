import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { RCS_LAYOUT, ENGINE } from './TorpedoRcs.js';
import { FACTION_PAINT } from './Textures.js';
import { HEAT_GLSL, KELVIN_GLSL, shardTexture } from './DamageLook.js';
import { BREAK, KIT_M, sectionMiddle } from './TorpedoBody.js';

/**
 * The launched unit: geometry and metal (WeaponBatches.TorpedoBodies draws it
 * instanced). Body frame +Z nose, display units, 1.97 long with the bell.
 *
 * It is a small spacecraft, so no fins. Aft to fore: gimballed bell, open
 * thrust bay with its struts and pressure bottles, a skirt of bare titanium,
 * two tank stages in matt white ceramic tile with a recessed joint between
 * them (the forward one in the owner's colours), and the guidance bay: a
 * silvered mirror from the collar with the forward thruster quads to the
 * seeker dome, against lasers.
 *
 * Geometry carries silhouette and recesses only. Panel seams, hazard stripes and
 * soot are drawn in the shader from the model position, so they cost no
 * triangles and fade out before they alias. `aPart` says what a vertex is
 * made of (PART). FAR_GEOMETRY is the same outline in ~150 triangles for a
 * unit a few pixels long.
 */
export const TORPEDO_R = 0.13;
const PART = { metal: 0, livery: 1, hazard: 2, lamp: 3, glass: 4, ceramic: 5, mirror: 6 };

// Linear albedos
const WHITE = 0xdcdfe2, STEEL = 0x7d8791, GRAPHITE = 0x343b45, DARK = 0x14171c, BRASS = 0xb98d5e;
const TITANIUM = 0x8d8a86, SILVER = 0xf0f2f4;

/** Vertex-coloured, non-indexed part list merged into one geometry. */
function partList(channel) {
  const parts = [];
  const part = (geometry, color, code = 0, x = 0, y = 0, z = 0) => {
    const g = geometry.index ? geometry.toNonIndexed() : geometry;
    if (g !== geometry) geometry.dispose();
    g.translate(x, y, z);
    const n = g.attributes.position.count;
    const c = new THREE.Color(color), colors = new Float32Array(n * 3);
    for (let i = 0; i < colors.length; i += 3) { colors[i] = c.r; colors[i + 1] = c.g; colors[i + 2] = c.b; }
    g.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    g.setAttribute(channel, new THREE.BufferAttribute(new Float32Array(n).fill(code), 1));
    g.deleteAttribute('uv');
    parts.push(g);
  };
  const merge = () => {
    const merged = mergeGeometries(parts);
    for (const p of parts) p.dispose();
    return merged;
  };
  return { part, merge };
}

function perInstance(geometry, name, size, capacity) {
  geometry.setAttribute(name, new THREE.InstancedBufferAttribute(new Float32Array(size * capacity), size)
    .setUsage(THREE.DynamicDrawUsage));
}

/**
 * What lasers did to a round, four slots an instance. Either a hot patch of
 * the recording (TorpedoBody.patchesAt): 100 + patch code, kelvin, state 0..2,
 * radius (m); or, where a recording has none, the contact mark of a beam:
 * model position and heat 0..1.
 */
export const MARKS = ['aMark0', 'aMark1', 'aMark2', 'aMark3'];
function withMarks(g, capacity) {
  for (const name of MARKS) perInstance(g, name, 4, capacity);
  perInstance(g, 'aUnit', 3, capacity);
  return g;
}

/** Surface of revolution through [radius, z] pairs, aft to fore, normals outward. */
function turned(points, sides) {
  return new THREE.LatheGeometry(points.map(([r, z]) => new THREE.Vector2(r, z)), sides).rotateX(Math.PI / 2);
}

export function torpedoGeometry(capacity) {
  const { part, merge } = partList('aPart');
  const R = TORPEDO_R, N = 24;
  const band = (points, color, code) => part(turned(points, N), color, code);
  // Thrust bay: a bulkhead, eight struts and four bottles round the gimbal
  part(new THREE.CircleGeometry(0.112, N).rotateX(Math.PI), DARK, PART.metal, 0, 0, -0.585);
  for (let k = 0; k < 8; k++) {
    const a = (k + 0.5) * Math.PI / 4;
    part(new THREE.BoxGeometry(0.012, 0.012, 0.10).rotateZ(a), STEEL, PART.metal, 0.104 * Math.cos(a), 0.104 * Math.sin(a), -0.632);
  }
  for (let k = 0; k < 4; k++) {
    const a = k * Math.PI / 2;
    part(new THREE.SphereGeometry(0.03, 8, 6), BRASS, PART.metal, 0.07 * Math.cos(a), 0.07 * Math.sin(a), -0.622);
  }
  band([[0.098, -0.69], [0.114, -0.69], [0.114, -0.672], [0.098, -0.672]], STEEL, PART.metal);
  part(new THREE.CylinderGeometry(0.044, 0.056, 0.05, 12).rotateX(Math.PI / 2), GRAPHITE, PART.metal, 0, 0, ENGINE.pivot + 0.03);
  // Aft skirt under the quads
  band([[0.112, -0.585], [0.122, -0.585], [R, -0.565], [R, -0.485]], TITANIUM, PART.metal);
  band([[R - 0.008, -0.485], [R - 0.008, -0.47]], DARK, PART.metal);
  // Tank stage: white ceramic between two machined flanges
  band([[R - 0.008, -0.47], [R, -0.462], [R, -0.40]], STEEL, PART.metal);
  band([[R, -0.40], [R, -0.115]], WHITE, PART.ceramic);
  band([[R, -0.115], [R + 0.006, -0.108], [R + 0.006, -0.082], [R - 0.004, -0.074]], STEEL, PART.metal);
  // Interstage joint: a real recess, bridged by twelve posts
  band([[0.1, -0.076], [0.1, -0.004]], DARK, PART.metal);
  for (let k = 0; k < 12; k++) {
    const a = k * Math.PI / 6;
    part(new THREE.BoxGeometry(0.018, 0.012, 0.074).rotateZ(a), k % 3 ? STEEL : BRASS, PART.metal, 0.112 * Math.cos(a), 0.112 * Math.sin(a), -0.04);
  }
  // Forward stage in the owner's colours
  band([[R - 0.004, -0.006], [R + 0.006, 0.002], [R + 0.006, 0.026], [R, 0.034]], STEEL, PART.metal);
  band([[R, 0.034], [R, 0.075]], WHITE, PART.livery);
  band([[R, 0.075], [R, 0.275]], WHITE, PART.ceramic);
  band([[R, 0.275], [R, 0.375]], WHITE, PART.hazard);
  band([[R, 0.375], [R, 0.395], [R - 0.009, 0.399], [R - 0.009, 0.411], [R, 0.415]], DARK, PART.metal);
  // Collar behind the forward quads, then the nose
  band([[R, 0.415], [R, 0.525]], SILVER, PART.mirror);
  band([[R, 0.525], [R - 0.01, 0.53], [R - 0.01, 0.545], [R, 0.55]], DARK, PART.metal);
  const nose = [[R, 0.55]];
  for (let i = 1; i <= 7; i++) {
    const u = i / 7;
    nose.push([0.062 + (R - 0.062) * Math.pow(1 - u * u, 0.72), 0.58 + 0.34 * u]);
  }
  band(nose, SILVER, PART.mirror);
  band([[0.062, 0.92], [0.066, 0.926], [0.066, 0.94], [0.057, 0.945]], BRASS, PART.metal);
  const dome = [];
  for (let i = 0; i <= 5; i++) {
    const u = i / 5 * Math.PI / 2;
    dome.push([Math.max(0.0005, 0.056 * Math.cos(u)), 0.944 + 0.078 * Math.sin(u)]);
  }
  part(turned(dome, 16), 0x0b2230, PART.glass);
  // Raceways along both sides (clear of the quads at 45 degrees), sensor
  // blisters behind the nose joint and a running light top and bottom
  for (const side of [-1, 1]) {
    // (in two lengths: the round breaks between them)
    for (const [aft, fore] of [[-0.49, BREAK.cut], [BREAK.cut, 0.39]]) {
      part(new THREE.BoxGeometry(0.018, 0.024, fore - aft), STEEL, PART.metal, side * (R + 0.005), 0, (aft + fore) / 2);
    }
    part(new THREE.BoxGeometry(0.03, 0.034, 0.05), GRAPHITE, PART.metal, side * (R - 0.002), 0, 0.60);
    part(new THREE.BoxGeometry(0.034, 0.012, 0.05), GRAPHITE, PART.metal, 0, side * (R + 0.003), 0.345);
    part(new THREE.SphereGeometry(0.0115, 8, 5), WHITE, PART.lamp, 0, side * (R + 0.012), 0.345);
  }
  // Thruster quads. The jet starts at the lip. Leave the mouth open and turn
  // the inside wall back down into a shadowed recess within the housing.
  const out = RCS_LAYOUT.radius, facets = 10;
  const mouth = 0.012, rim = 0.0165, depth = 0.016;
  for (const z of RCS_LAYOUT.rings) {
    for (let k = 0; k < 4; k++) {
      const phi = RCS_LAYOUT.phase + k * Math.PI / 2, c = Math.cos(phi), s = Math.sin(phi);
      part(new THREE.BoxGeometry(0.036, 0.05, 0.08).rotateZ(phi), STEEL, PART.metal, c * (R + 0.008), s * (R + 0.008), z);
      const nozzle = (g, color) => part(g.rotateZ(phi - Math.PI / 2), color, PART.metal, c * out, s * out, z);
      nozzle(new THREE.LatheGeometry([
        new THREE.Vector2(0.012, -0.019), new THREE.Vector2(rim, -0.004), new THREE.Vector2(rim, 0)
      ], facets), GRAPHITE);
      nozzle(new THREE.RingGeometry(mouth, rim, facets).rotateX(-Math.PI / 2), BRASS);
      nozzle(new THREE.LatheGeometry([
        new THREE.Vector2(mouth, 0), new THREE.Vector2(0.006, -depth)
      ], facets), DARK);
      nozzle(new THREE.CircleGeometry(0.006, facets).rotateX(-Math.PI / 2).translate(0, -depth, 0), 0x010104);
    }
  }
  return withMarks(merge(), capacity);
}

/** The outline and livery alone, bell included, for a unit a few pixels long. */
export function farTorpedoGeometry(capacity) {
  const { part, merge } = partList('aPart');
  const R = TORPEDO_R, N = 8;
  const band = (points, color, code) => part(turned(points, N), color, code);
  band([[ENGINE.exitRadius, ENGINE.pivot - ENGINE.bell], [0.04, -0.7], [0.11, -0.66], [R, -0.565], [R, -0.47]], TITANIUM, PART.metal);
  band([[R, -0.47], [R, -0.115]], WHITE, PART.ceramic);
  band([[R, -0.115], [R, 0.034]], GRAPHITE, PART.metal);
  band([[R, 0.034], [R, 0.375]], WHITE, PART.livery);
  band([[R, 0.375], [R, 0.58], [0.105, 0.78], [0.05, 0.95], [0.0005, 1.022]], SILVER, PART.mirror);
  // (marks never written: a far unit shows none. The attributes must still
  // exist, or WebGL reads (0, 0, 0, 1) and lights the whole hull.)
  return withMarks(merge(), capacity);
}

const linear = (rgb) => {
  const c = new THREE.Color().setRGB(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, THREE.SRGBColorSpace);
  return `vec3(${[c.r, c.g, c.b].map(v => v.toFixed(4)).join(', ')})`;
};

const f3 = x => x.toFixed(4);

/**
 * Metal, paint and light of the body. aUnit is (side 1 alpha / 2 beta, plus 4
 * for the front half alone of a round that broke up and 8 for the rear, running
 * light 0..1 or -1 for a round whose electronics are dead, light of its own
 * torch 0..1). Marks are shaded in model space so the far side hides them.
 *
 * A recorded patch goes through three stages: it glows (the shared heat ramp,
 * by its temperature); its mirror blisters or its tiles drop off, down to
 * bare scorched metal; it burns open. A hole shows the inside of the round,
 * worked out per pixel from the view ray, so it has depth and costs no
 * geometry. A nose burnt open from ahead is folded inward in the vertex
 * shader and becomes a crater. Of a broken round, everything past the joint is
 * drawn together into one point just outside it: the bare dome of the tank.
 */
export function shadeBody(shader) {
  shader.uniforms.uShards = { value: shardTexture() };
  const varyings = `
    varying vec3 vSkin, vSkinN, vUnit;
    varying vec4 ${MARKS.map((_, i) => `vMark${i}`).join(', ')};
    varying vec4 vRay;   // body frame, eye to skin; w > 0 inside the crater of a wrecked nose
    varying float vPart, vTorn;
  `;
  shader.vertexShader = varyings + `attribute vec4 ${MARKS.join(', ')}; attribute vec3 aUnit; attribute float aPart;\n` + /* glsl */`
    // Station where a nose burnt open to 'mark' ends
    float noseEnd(vec4 mark, float angle) {
      if (abs(mark.x - 119.0) > 0.5 || mark.z <= 1.0) return 9.0;
      float r = 0.72 * mark.w / ${f3(KIT_M)};
      float u = sqrt(max(0.0, 1.0 - pow(clamp((r - 0.062) / 0.068, 0.0, 0.96), 1.3889)));
      float end = r < 0.062 ? 0.93 : 0.58 + 0.34 * u;
      end += 0.012 * sin(angle * 3.0 + mark.w * 40.0) + 0.009 * sin(angle * 7.0 - mark.w * 90.0);
      return mix(1.03, end, min(1.0, mark.z - 1.0));
    }
  ` + shader.vertexShader
    .replace('#include <beginnormal_vertex>', /* glsl */`
      #include <beginnormal_vertex>
      float skinAngle = atan(position.y, position.x + 1e-6);
      float noseZ = min(min(noseEnd(aMark0, skinAngle), noseEnd(aMark1, skinAngle)), min(noseEnd(aMark2, skinAngle), noseEnd(aMark3, skinAngle)));
      vRay.w = position.z - noseZ;
      if (vRay.w > 0.0) objectNormal.xy = -objectNormal.xy;
      float piece = floor(aUnit.x / 4.0), away = piece < 1.5 ? -1.0 : 1.0;    // 1 front, 2 rear; which way the break looks
      bool torn = piece > 0.5 && (position.z - ${f3(BREAK.cut)}) * away > 0.0005;
      if (torn) objectNormal = vec3(0.0, 0.0, away);
    `)
    .replace('#include <begin_vertex>', /* glsl */`
      #include <begin_vertex>
      vSkin = position;
      if (vRay.w > 0.0) { transformed.z = noseZ - 0.8 * vRay.w; vSkin.z = noseZ; }
      if (torn) transformed = vec3(0.0, 0.0, ${f3(BREAK.cut)} + 0.015 * away);
      vSkinN = normal;
      vUnit = vec3(aUnit.x - 4.0 * piece, aUnit.yz);
      vTorn = piece > 0.5 ? 1.0 : 0.0;
      vPart = aPart;
      ${MARKS.map((name, i) => `vMark${i} = ${name};`).join(' ')}
    `)
    .replace('#include <project_vertex>', /* glsl */`
      #include <project_vertex>
      #ifdef USE_INSTANCING
        vRay.xyz = mvPosition.xyz * (mat3(viewMatrix) * mat3(instanceMatrix));   // (v * M: turned back)
      #else
        vRay.xyz = mvPosition.xyz;
      #endif
    `);
  shader.fragmentShader = varyings + 'uniform sampler2D uShards;\n' + HEAT_GLSL + KELVIN_GLSL + /* glsl */`
    const float TANK_R = ${f3(TORPEDO_R)};
    vec4 grit;          // shards of the skin here (DamageLook.shardTexture)
    float skinK, bare, sooty, hole, domeK;
    vec3 contact;       // glow of a beam's contact mark

    void mark(vec4 m) {
      if (m.x < 50.0) {
        if (m.w <= 0.0) return;
        // narrow white contact, orange centre, wider dull red stain as the light dies away
        vec3 offset = vSkin - m.xyz;
        float h = m.w, rr = dot(offset, offset) / (0.002 + 0.005*h), hot = h*h*h;
        contact = max(contact, vec3(1.7, 0.025, 0.002)*h*h*exp(-rr)
          + vec3(2.1, 0.42, 0.015)*hot*exp(-3.5*rr)
          + vec3(2.5, 2.5, 1.6)*hot*hot*exp(-22.0*rr));
        return;
      }
      float code = m.x - 100.0, section = floor(code / 5.0 + 0.01), face = code - 5.0 * section;
      float r;          // distance from the middle of the patch, in patch radii
      if (face > 3.5) {
        if (section < 2.5) { domeK = max(domeK, m.y); return; }     // the tank's front dome, behind the nose
        r = length(vSkin.xy) * ${f3(KIT_M)} / m.w + 4.0 * (1.0 - smoothstep(0.50, 0.60, vSkin.z));
      } else {
        float middle = section < 0.5 ? ${f3(sectionMiddle('engine'))} : section < 1.5 ? ${f3(sectionMiddle('aft_tank'))} : section < 2.5 ? ${f3(sectionMiddle('fwd_tank'))} : ${f3(sectionMiddle('guidance'))};
        float turn = atan(vSkin.y, vSkin.x + 1e-6) - (face + 1.0) * 1.5707963;
        turn = abs(mod(turn + 3.1415927, 6.2831853) - 3.1415927);
        r = length(vec2(turn * TANK_R, vSkin.z - middle)) * ${f3(KIT_M)} / m.w;
      }
      float ragged = (grit.g - 0.5) * 0.30 + (grit.a - 0.4) * 0.16;
      float open = face > 3.5 ? 0.0 : 0.56 * clamp(m.z - 1.0, 0.0, 1.0);    // (from ahead: the crater)
      float gone = sqrt(clamp(m.z, 0.0, 1.0)) * 0.92;
      float past = max(0.0, r - open);
      skinK = max(skinK, 290.0 + (m.y - 290.0) * exp(-1.5 * past * past));
      bare = max(bare, 1.0 - smoothstep(-0.03, 0.03, r + ragged - gone));
      sooty = max(sooty, (1.0 - smoothstep(gone, gone + 0.35, r + 0.8 * ragged)) * min(1.0, m.z));
      if (open > 0.0) hole = max(hole, open - r - 0.75 * ragged);
    }

    // What shows through a hole: the far wall of the bay with its frames, and the core along the axis
    vec3 inside(vec3 from, vec3 ray) {
      float a = max(dot(ray.xy, ray.xy), 1e-5), b = dot(from.xy, ray.xy), c = dot(from.xy, from.xy);
      float wall = 0.92 * TANK_R, core = 0.034;
      float t = (-b + sqrt(max(b*b - a*(min(c, 0.98*wall*wall) - wall*wall), 0.0))) / a;
      float atCore = b*b - a*(c - core*core);
      bool rod = atCore > 0.0 && b < 0.0;
      if (rod) t = (-b - sqrt(max(atCore, 0.0))) / a;
      vec3 at = from + ray * t;
      float around = atan(at.y, at.x + 1e-6);
      float frame = rod ? 0.25 : 0.25 + 0.75 * max(smoothstep(0.36, 0.46, abs(fract(at.z / 0.075) - 0.5)), smoothstep(0.40, 0.47, abs(fract(around * 1.2732) - 0.5)));
      return vec3(frame / (1.0 + 60.0 * t * t));
    }
  ` + shader.fragmentShader
    .replace('#include <color_fragment>', /* glsl */`
      #include <color_fragment>
      int part = int(floor(vPart + 0.5));
      vec3 livery = vUnit.x > 1.5 ? ${linear(FACTION_PAINT.beta)} : ${linear(FACTION_PAINT.alpha)};
      float around = atan(vSkin.y, vSkin.x + 1e-6) * 0.63661977; // quarter turns
      float blur = max(fwidth(vSkin.z), 1e-5);
      // Machined detail fades out before it is finer than a pixel.
      float detail = 1.0 - smoothstep(0.004, 0.016, blur);
      if (part == 1) diffuseColor.rgb = livery;
      if (part == 2) {
        // Hazard stripes wound round the joint (8 turns' worth: seamless)
        float stripe = abs(fract(around * 2.0 + vSkin.z / 0.10) - 0.5) * 2.0;
        float soften = min(0.5, blur / 0.022);
        diffuseColor.rgb = mix(vec3(0.018), livery * 1.15, smoothstep(0.5 - soften, 0.5 + soften, stripe));
      }
      if (part == 5) {
        // Tiles offset row by row, each a shade apart
        float row = (vSkin.z + 0.40) / 0.095;
        float plate = around * 2.0 + 0.5 * mod(floor(row), 2.0);
        float shade = fract(sin(dot(floor(vec2(row, plate)), vec2(12.99, 78.23))) * 437.5);
        vec2 seam = vec2(abs(fract(row) - 0.5), abs(fract(plate) - 0.5));
        float gap = max(smoothstep(0.5 - 0.022 - blur*8.0, 0.5 - 0.006, seam.x), smoothstep(0.5 - 0.011 - blur*4.0, 0.5 - 0.003, seam.y));
        diffuseColor.rgb *= (0.88 + 0.16 * shade) * (1.0 - 0.66 * gap * detail);
      }
      // Scorching creeps up from the engine
      if (part != 6) diffuseColor.rgb *= 1.0 - 0.5 * (1.0 - smoothstep(-0.62, -0.22, vSkin.z));
      // Laser damage. The shard field runs twice round the body: seamless
      grit = texture2D(uShards, vec2(around * 0.5, vSkin.z * 2.45));
      skinK = domeK = 290.0;
      bare = sooty = 0.0; hole = -1.0;
      contact = vec3(0.0);
      ${MARKS.map((_, i) => `mark(vMark${i});`).join(' ')}
      float crater = smoothstep(0.0, 0.004, vRay.w);
      bare = max(max(bare, crater), vTorn * (1.0 - smoothstep(0.036, 0.046, abs(vSkin.z - ${f3(BREAK.cut)}) + 0.02 * grit.g)));
      float opened = max(smoothstep(-0.02, 0.02, hole), 0.0) * (1.0 - crater);
      vec3 stripped = mix(vec3(0.17, 0.16, 0.155), vec3(0.27, 0.262, 0.255), grit.b) * (0.7 + 0.3 * grit.a);
      diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(0.30, 0.27, 0.25), 0.8 * sooty);
      diffuseColor.rgb = mix(diffuseColor.rgb, stripped, bare);
      diffuseColor.rgb *= (1.0 - opened) * (1.0 - 0.8 * crater);
    `)
    .replace('#include <roughnessmap_fragment>', `
      #include <roughnessmap_fragment>
      roughnessFactor = part == 4 ? 0.08 : part == 5 ? 0.86 : part == 6 ? 0.07 : part == 1 || part == 2 ? 0.55 : roughnessFactor;
      roughnessFactor = mix(roughnessFactor, 0.62, max(bare, 0.7 * sooty));
    `)
    .replace('#include <metalnessmap_fragment>', `
      #include <metalnessmap_fragment>
      if (part != 0) metalnessFactor = part == 6 ? 1.0 : part == 5 ? 0.0 : part == 4 ? 0.0 : 0.08;
      metalnessFactor = mix(metalnessFactor, 0.7, bare) * (1.0 - opened);
    `)
    .replace('#include <emissivemap_fragment>', /* glsl */`
      #include <emissivemap_fragment>
      vec3 lampColor = vUnit.x > 1.5 ? vec3(2.6, 0.55, 0.08) : vec3(0.10, 0.9, 2.5);
      if (part == 3) totalEmissiveRadiance += lampColor * (0.12 + 2.4 * max(vUnit.y, 0.0));
      if (part == 4 && vUnit.y >= 0.0) {
        // The seeker looks out of the dome: a lit iris round a dark eye
        float iris = length(vSkin.xy) / 0.056;
        float ringAt = (iris - 0.52) * 9.0;
        totalEmissiveRadiance += lampColor * (0.34 * exp(-ringAt * ringAt) + 0.03);
      }
      // Its own motor lights the aft hull, facing plates first.
      if (vUnit.z > 0.0) {
        vec3 toFlame = vec3(0.0, 0.0, -1.12) - vSkin;
        float dd = dot(toFlame, toFlame);
        float facing = max(0.0, 0.12 + dot(vSkinN, toFlame) * inversesqrt(max(dd, 1e-6)));
        totalEmissiveRadiance += diffuseColor.rgb * vec3(1.55, 0.95, 1.05) * (vUnit.z * facing / (0.05 + dd));
      }
      totalEmissiveRadiance += contact;
      if (skinK > 700.0 || opened > 0.0 || crater > 0.0) {
        // Bare metal glows a little unevenly; down in the crater only its walls and the tank dome do
        float h = kelvinHeat(skinK * (0.975 + 0.05 * grit.b));
        float deep = max(kelvinHeat(domeK), h * exp(-14.0 * max(vRay.w, 0.0)));
        vec3 glow = heatRamp(mix(h, deep, crater));
        if (opened > 0.0) glow = mix(glow, (heatRamp(0.6 * h) * 0.55 + vec3(0.010, 0.011, 0.013)) * inside(vSkin, normalize(vRay.xyz)), opened);
        totalEmissiveRadiance += glow;
      }
    `)
    // The mirror is laid in panels, each a hair out of line with the next
    .replace('#include <normal_fragment_maps>', /* glsl */`
      #include <normal_fragment_maps>
      vec2 panel = vec2(around * 2.0, (vSkin.z - 0.55) / 0.13);
      if (part == 6) {
        float id = dot(floor(panel), vec2(1.0, 7.0));
        vec3 lean = vec3(dmgHash(id), dmgHash(id + 40.0), dmgHash(id + 80.0)) - 0.5;
        normal = normalize(normal + 0.1 * (1.0 - bare) * lean);
      }
    `)
    // The sun in a mirror is a point of any brightness: keep it out of the bloom
    .replace('#include <lights_fragment_end>', `
      #include <lights_fragment_end>
      if (part == 6) {
        reflectedLight.directSpecular = min(reflectedLight.directSpecular, vec3(1.5));
        // The sky's fill light is spread wide for painted hulls: a mirror shows mostly black, with a bright side
        vec3 sky = reflectedLight.indirectSpecular;
        vec2 seam = 0.5 - abs(fract(panel) - 0.5);
        reflectedLight.indirectSpecular = mix(sky * min(1.6, 0.16 + 2.2 * max(sky.r, max(sky.g, sky.b))), sky, bare)
          * (1.0 - 0.6 * detail * (1.0 - smoothstep(0.012, 0.03, min(seam.x * 0.8, seam.y))));
      }
    `);
}

/** Engine bell hanging from its gimbal pivot at the origin, exit toward -Z. */
export function bellGeometry(capacity) {
  // Response to heat: 1 the outer wall, less for the raised bands, 0 the
  // cold pivot. Negative marks the liner, lit while the engine runs.
  const { part, merge } = partList('aResponse');
  const L = ENGINE.bell, throat = 0.034, exit = ENGINE.exitRadius, N = 24;
  const at = u => Math.sqrt(exit * exit + (throat * throat - exit * exit) * u);  // exit (0) -> throat (1): parabolic contour
  const wall = [], liner = [];
  for (let i = 0; i <= 8; i++) {
    const u = i / 8;
    wall.push([at(u), -L * (1 - u)]);
    liner.push([Math.max(0.012, at(u) - 0.005), -L * (1 - u)]);
  }
  part(turned(wall, N), 0x6b5f58, 1);
  part(turned(liner, N), 0x15100e, -1);
  part(new THREE.CircleGeometry(0.03, 12).rotateX(Math.PI), 0x15100e, -1, 0, 0, -0.008);
  for (let i = 1; i < 5; i++) {
    const u = i / 5, z = -L * (1 - u), r = at(u);
    part(turned([[r, z - 0.006], [r + 0.006, z - 0.002], [r + 0.006, z + 0.002], [r - 0.002, z + 0.006]], N), 0x9a7452, 0.42);
  }
  part(turned([[exit - 0.005, -L], [exit + 0.005, -L], [exit + 0.005, -L + 0.012], [exit - 0.002, -L + 0.014]], N), 0x8a8078, 0.6);
  part(new THREE.SphereGeometry(0.046, 12, 8), 0x3b3f45, 0, 0, 0, -0.02);
  const g = merge();
  perInstance(g, 'aBellState', 2, capacity);
  return g;
}

// Keep the emission on the moving metal itself. The liner is lit only while
// powered. The wall cools independently and remains visible on coast.
export function shadeBell(shader) {
  shader.vertexShader = `
    attribute float aResponse;
    attribute vec2 aBellState;
    varying vec2 vBell;
    varying float vAlong;
  ` + shader.vertexShader.replace('#include <begin_vertex>', `
    #include <begin_vertex>
    vAlong = clamp(-position.z / ${ENGINE.bell}, 0.0, 1.0);
    float wall = aBellState.x * max(aResponse, 0.0) * (1.0 - 0.62*vAlong);
    vBell = vec2(wall, aResponse < 0.0 ? aBellState.y : 0.0);
  `);
  shader.fragmentShader = 'varying vec2 vBell; varying float vAlong;\n' + shader.fragmentShader.replace('#include <opaque_fragment>', /* glsl */`
    float h = vBell.x;
    float h2 = h*h;
    vec3 ember = mix(vec3(0.62, 0.05, 0.02), vec3(1.5, 0.62, 0.24), h2) * h2;
    ember *= 0.42 + 0.58 * abs(dot(normal, geometryViewDir));
    outgoingLight *= mix(vec3(1.0), vec3(0.65, 0.3, 0.26), smoothstep(0.08, 0.55, h));
    // Blue-white at the throat, violet by the lip
    vec3 lining = mix(vec3(2.5, 3.1, 3.9), vec3(0.42, 0.40, 1.7), smoothstep(0.1, 0.95, vAlong));
    outgoingLight += ember + vBell.y * lining;
    #include <opaque_fragment>
  `);
}

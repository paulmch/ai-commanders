import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { RCS_LAYOUT, ENGINE } from './TorpedoRcs.js';
import { FACTION_PAINT } from './Textures.js';

/**
 * The launched unit: geometry and metal (WeaponBatches.TorpedoBodies draws it
 * instanced). Body frame +Z nose, display units, 1.97 long with the bell.
 *
 * It is a small spacecraft, so no fins. Aft to fore: gimballed bell, open
 * thrust bay with its struts and pressure bottles, white tank stage, a
 * recessed interstage joint, the forward stage in the owner's colours, the
 * collar with the forward thruster quads, a graphite nose and the seeker dome.
 *
 * Geometry carries silhouette and recesses only. Panel seams, hazard stripes and
 * soot are drawn in the shader from the model position, so they cost no
 * triangles and fade out before they alias. `aPart` says what a vertex is
 * made of (PART). FAR_GEOMETRY is the same outline in ~150 triangles for a
 * unit a few pixels long.
 */
export const TORPEDO_R = 0.13;
const PART = { metal: 0, livery: 1, hazard: 2, lamp: 3, glass: 4, ceramic: 5 };

// Linear albedos
const WHITE = 0xc9ced4, STEEL = 0x7d8791, GRAPHITE = 0x343b45, DARK = 0x14171c, BRASS = 0xb98d5e;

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
  band([[0.112, -0.585], [0.122, -0.585], [R, -0.565], [R, -0.485]], GRAPHITE, PART.metal);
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
  band([[R, 0.415], [R, 0.525]], GRAPHITE, PART.metal);
  band([[R, 0.525], [R - 0.01, 0.53], [R - 0.01, 0.545], [R, 0.55]], DARK, PART.metal);
  const nose = [[R, 0.55]];
  for (let i = 1; i <= 7; i++) {
    const u = i / 7;
    nose.push([0.062 + (R - 0.062) * Math.pow(1 - u * u, 0.72), 0.58 + 0.34 * u]);
  }
  band(nose, 0x4a535f, PART.metal);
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
    part(new THREE.BoxGeometry(0.018, 0.024, 0.88), STEEL, PART.metal, side * (R + 0.005), 0, -0.05);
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
  const g = merge();
  perInstance(g, 'aScorchA', 4, capacity);
  perInstance(g, 'aScorchB', 4, capacity);
  perInstance(g, 'aUnit', 3, capacity);
  return g;
}

/** The outline and livery alone, bell included, for a unit a few pixels long. */
export function farTorpedoGeometry(capacity) {
  const { part, merge } = partList('aPart');
  const R = TORPEDO_R, N = 8;
  const band = (points, color, code) => part(turned(points, N), color, code);
  band([[ENGINE.exitRadius, ENGINE.pivot - ENGINE.bell], [0.04, -0.7], [0.11, -0.66], [R, -0.565]], GRAPHITE, PART.metal);
  band([[R, -0.565], [R, -0.115]], WHITE, PART.ceramic);
  band([[R, -0.115], [R, 0.034]], GRAPHITE, PART.metal);
  band([[R, 0.034], [R, 0.375]], WHITE, PART.livery);
  band([[R, 0.375], [R, 0.58], [0.105, 0.78], [0.05, 0.95], [0.0005, 1.022]], 0x4a535f, PART.metal);
  const g = merge();
  // (never written: a far unit shows no contact mark. The attributes must
  // still exist, or WebGL reads (0, 0, 0, 1) and lights the whole hull.)
  perInstance(g, 'aScorchA', 4, capacity);
  perInstance(g, 'aScorchB', 4, capacity);
  perInstance(g, 'aUnit', 3, capacity);
  return g;
}

const linear = (rgb) => {
  const c = new THREE.Color().setRGB(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, THREE.SRGBColorSpace);
  return `vec3(${[c.r, c.g, c.b].map(v => v.toFixed(4)).join(', ')})`;
};

/**
 * Metal, paint and light of the body. aUnit is (side 1 alpha / 2 beta, running
 * light 0..1, light of its own torch 0..1). Contact marks are shaded in model
 * space so the far side hides each patch: narrow white contact, orange centre,
 * wider dull red stain as the light dies away.
 */
export function shadeBody(shader) {
  const varyings = `
    varying vec3 vSkin, vSkinN, vUnit;
    varying vec4 vScorchA, vScorchB;
    varying float vPart;
  `;
  shader.vertexShader = varyings + 'attribute vec4 aScorchA, aScorchB; attribute vec3 aUnit; attribute float aPart;\n' +
    shader.vertexShader.replace('#include <begin_vertex>', `
      #include <begin_vertex>
      vSkin = position;
      vSkinN = normal;
      vUnit = aUnit;
      vPart = aPart;
      vScorchA = aScorchA;
      vScorchB = aScorchB;
    `);
  shader.fragmentShader = varyings + /* glsl */`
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
        // Insulated tank wall: plates offset row by row, each a shade apart
        float row = (vSkin.z + 0.40) / 0.095;
        float plate = around * 2.0 + 0.5 * mod(floor(row), 2.0);
        float shade = fract(sin(dot(floor(vec2(row, plate)), vec2(12.99, 78.23))) * 437.5);
        vec2 seam = vec2(abs(fract(row) - 0.5), abs(fract(plate) - 0.5));
        float gap = max(smoothstep(0.5 - 0.022 - blur*8.0, 0.5 - 0.006, seam.x), smoothstep(0.5 - 0.011 - blur*4.0, 0.5 - 0.003, seam.y));
        diffuseColor.rgb *= (0.88 + 0.16 * shade) * (1.0 - 0.66 * gap * detail);
      }
      // Scorching creeps up from the engine
      diffuseColor.rgb *= 1.0 - 0.5 * (1.0 - smoothstep(-0.62, -0.22, vSkin.z));
    `)
    .replace('#include <roughnessmap_fragment>', `
      #include <roughnessmap_fragment>
      roughnessFactor = part == 4 ? 0.08 : part == 5 ? 0.52 : part == 1 || part == 2 ? 0.42 : roughnessFactor;
    `)
    .replace('#include <metalnessmap_fragment>', `
      #include <metalnessmap_fragment>
      if (part != 0) metalnessFactor = part == 4 ? 0.0 : 0.08;
    `)
    .replace('#include <emissivemap_fragment>', /* glsl */`
      #include <emissivemap_fragment>
      vec3 lampColor = vUnit.x > 1.5 ? vec3(2.6, 0.55, 0.08) : vec3(0.10, 0.9, 2.5);
      if (part == 3) totalEmissiveRadiance += lampColor * (0.12 + 2.4 * vUnit.y);
      if (part == 4) {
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
      totalEmissiveRadiance += max(scorch(vScorchA), scorch(vScorchB));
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

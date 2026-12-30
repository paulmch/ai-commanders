import * as THREE from 'three';
import { AFTERGLOW } from './GunLooks.js';

// Linear albedos for the machined edge, heat-stained jacket and ferrite.
const EDGE = [0.45, 0.53, 0.62];
const STEEL = [0.105, 0.137, 0.18];
const JACKET = [0.032, 0.042, 0.058];
const COPPER = [0.20, 0.092, 0.035];
const CORE = [0.025, 0.036, 0.056];
const LINE = [0.23, 0.265, 0.31];

/**
 * Sides of a barrel, near to far. All levels share one ring of vertices (each
 * takes every nth), and barrelDetail draws the coarsest that still looks round.
 */
const STEPS = [1, 2, 4];
export const BARREL_SIDES = { turret: [24, 32], spinal: [48, 64] };   // [phones, all others]
/** How far a flat side may cut inside the true circle, in pixels. */
const FACET_PX = 0.45;

/**
 * One continuous metal profile around +Z, from the breech to the crown,
 * then back INSIDE the barrel. The origin is the recorded muzzle point.
 * The three induction bands, metal shoulders and bore share a draw. UVs
 * store the finish (1..4 for powered bands) and distance across that
 * strip. Plain metal (0) uses the second channel for cavity exposure.
 * `joint`: how far behind the muzzle a fixed gun turns in its bow, where a
 * ball closes the opening at every angle. What lies behind it is never seen
 * and is left out. A fixed gun is big on screen, so it has what a turret
 * barrel only hints at: windings between flanges, coolant and power lines
 * along the tube from coil to coil, a turned lip.
 */
export function coilgunGeometry(length, radius, { heavy = false, spinal = false, joint = 0, sides = BARREL_SIDES[spinal ? 'spinal' : 'turret'][1] } = {}) {
  const positions = [], normals = [], colors = [], uv = [], levels = STEPS.map(() => []);
  const shaft = heavy ? 0.69 : 0.66;
  let z = -length, r = shaft * radius;
  // Each strip has its own normals for a crisp change in finish at a cut;
  // `bend` gives those of a curved profile, [radial, axial] at either end.
  function strip(end, width, tint, band = 0, exposure = 1, endExposure = exposure, bend = null) {
    const z1 = end * length, r1 = width * radius;
    if (joint && z1 <= -joint) { z = z1; r = r1; return; }
    const dz = z1 - z, dr = r1 - r, inv = 1 / Math.hypot(dr, dz);
    const [n0, m0, n1, m1] = bend ?? [dz * inv, -dr * inv, dz * inv, -dr * inv];
    const start = positions.length / 3;
    for (let i = 0; i < sides; i++) {
      const a = (i + 0.5) * 2 * Math.PI / sides;
      const x = Math.cos(a), y = Math.sin(a);
      positions.push(x * r, y * r, z, x * r1, y * r1, z1);
      normals.push(x * n0, y * n0, m0, x * n1, y * n1, m1);
      colors.push(...tint, ...tint);
      uv.push(band, exposure, band, endExposure);
    }
    STEPS.forEach((step, level) => {
      for (let i = 0; i < sides; i += step) {
        const j = start + i * 2, k = start + ((i + step) % sides) * 2;
        levels[level].push(j, k, j + 1);
        if (r1 > 0) levels[level].push(k, k + 1, j + 1);
      }
    });
    z = z1;
    r = r1;
  }
  /** A rounded outer edge from here to (end, width), in `n` strips. */
  function lip(end, width, tint, n) {
    const z0 = z, r0 = r, dz = end * length - z0, dr = r0 - width * radius;
    const normal = t => { const a = Math.cos(t) * dz, b = Math.sin(t) * dr, l = Math.hypot(a, b); return [a / l, b / l]; };
    for (let i = 0; i < n; i++) {
      const t = i / n * Math.PI / 2, u = (i + 1) / n * Math.PI / 2;
      strip((z0 + dz * Math.sin(u)) / length, (r0 - dr * (1 - Math.cos(u))) / radius, tint, 0, 1, 1, [...normal(t), ...normal(u)]);
    }
  }
  /** Lines laid along the tube: too thin to be seen at the coarsest level. */
  function lines(from, to, at, thick, count, tint) {
    const N = 8;
    for (let c = 0; c < count; c++) {
      const a = (c + 0.5) * 2 * Math.PI / count, start = positions.length / 3;
      for (let i = 0; i < N; i++) {
        const b = i * 2 * Math.PI / N, nx = Math.cos(b), ny = Math.sin(b);
        const x = (Math.cos(a) * at + nx * thick) * radius, y = (Math.sin(a) * at + ny * thick) * radius;
        positions.push(x, y, from, x, y, to);
        normals.push(nx, ny, 0, nx, ny, 0);
        colors.push(...tint, ...tint);
        uv.push(0, 1, 0, 1);
        const j = start + i * 2, k = start + ((i + 1) % N) * 2;
        levels[0].push(j, k, j + 1, k, k + 1, j + 1);
        levels[1].push(j, k, j + 1, k, k + 1, j + 1);
      }
    }
  }
  if (!spinal) {
    // The recoil piston slides back under the mantlet with its barrel.
    strip(-0.84, shaft, STEEL);
    strip(-0.82, 1.03, JACKET);
    strip(-0.75, 1.03, JACKET);
    strip(-0.74, 0.9, STEEL);
    strip(-0.72, 0.9, COPPER);
    strip(-0.71, shaft, CORE);
  }
  const collar = heavy ? 1.04 : spinal ? 0.76 : 0.88;
  const centers = spinal ? [-0.8, -0.56, -0.32] : [-0.61, -0.42, -0.23];
  for (let i = 0; i < 3; i++) {
    const center = centers[i];
    const half = spinal ? 0.041 : heavy ? 0.023 : 0.019;
    strip(center - half * 1.6, shaft, JACKET, -2, 0, 1);
    if (spinal) {
      // (flush: a step this small only throws a ragged shadow)
      const rim = half * 0.8;
      strip(center - half * 1.06, collar - 0.02, STEEL);
      strip(center - half, collar, EDGE);
      strip(center - rim, collar, STEEL);
      strip(center + rim, collar, COPPER, i + 1, 0, 1);
      strip(center + half, collar, STEEL);
      strip(center + half * 1.06, collar - 0.02, EDGE);
    } else {
      strip(center - half, collar, STEEL);
      strip(center + half, collar, COPPER, i + 1, 0, 1);
    }
    strip(center + half * 1.6, shaft, STEEL);
  }
  const crown = spinal ? 0.23 : 0.15;
  strip(-crown, shaft, JACKET);
  if (spinal) {
    strip(-crown * 0.84, 0.97, STEEL);
    strip(-crown * 0.81, 1, EDGE);
  } else strip(-crown * 0.81, 1, STEEL);
  strip(-crown * 0.12, 1, JACKET, -1, 0, 1);
  if (spinal) lip(0, 0.88, EDGE, 4);
  else strip(0, 0.91, EDGE);
  strip(0, 0.68, STEEL, -3, 0, 1);
  strip(-crown * 0.1, 0.56, EDGE, 0, 0.94, 0.22);
  strip(-crown * 0.52, 0.56, CORE, 0, 0.14, 0.015);
  strip(-crown * 0.66, 0.52, COPPER, 4, 0.08);
  if (!spinal) strip(-0.45, 0.52, CORE, 0, 0.012, 0.001);
  strip(-0.45, 0, CORE, 0, 0.001);
  if (joint) {
    const R = 1.3, first = 96, last = 30, n = 7;   // the ball, in muzzle radii
    for (let i = 0; i <= n; i++) {
      const at = k => (first + (last - first) * k / n) * Math.PI / 180;
      const a = at(i), b = at(i - 1);
      const end = (R * radius * Math.cos(a) - joint) / length, width = R * Math.sin(a);
      if (i === 0) { z = end * length; r = width * radius; continue; }
      if (end * length <= -joint) { z = end * length; r = width * radius; continue; }
      strip(end, width, STEEL, 0, 1, 1, [Math.sin(b), Math.cos(b), Math.sin(a), Math.cos(a)]);
    }
    // from the ball through the coils to the muzzle brake, ending a little inside each
    const stops = [1.2 * radius - joint, ...centers.flatMap(c => [(c - 0.052) * length, (c + 0.052) * length]), -crown * 0.9 * length];
    for (let i = 0; i < stops.length; i += 2) lines(stops[i], stops[i + 1], heavy ? 0.755 : 0.7, heavy ? 0.06 : 0.045, 6, LINE);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setIndex(levels.flat());
  let start = 0;
  geometry.userData.levels = levels.map((list, i) => {
    const level = { sides: sides / STEPS[i], start, count: list.length };
    start += list.length;
    return level;
  });
  geometry.setDrawRange(0, levels[0].length);
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geometry.userData.coils = { radius, offsets: centers.map(z => z * length) };
  return geometry;
}

/** One level of a barrel as plain triangles, for debris. */
export function barrelTriangles(geometry, level) {
  const { start, count } = geometry.userData.levels[level], g = geometry.clone();
  g.setIndex(new THREE.BufferAttribute(geometry.index.array.slice(start, start + count), 1));
  g.setDrawRange(0, Infinity);
  const plain = g.toNonIndexed();
  plain.userData = { coils: geometry.userData.coils };
  return plain;
}

/** Draw the fewest sides that still look round, without replacing buffers. */
export function barrelDetail(geometry, pixelsPerUnit) {
  const { coils, levels } = geometry.userData;
  const px = coils.radius * pixelsPerUnit;
  let i = levels.length - 1;
  while (i > 0 && px * (1 - Math.cos(Math.PI / levels[i].sides)) > FACET_PX) i--;
  geometry.setDrawRange(levels[i].start, levels[i].count);
}

/**
 * One draw for all turret barrels of a ship (RigidBatch merges what shares a
 * material), so a barrel's state must fit the single number the batch hands
 * each part's shader. It is an exact integer below 2^24: negative while the
 * coils charge (four levels of 6 bits), positive after the shot (12 bits of
 * afterglow, 12 of heat). The recoil needs no room: the whole barrel moves.
 */
const LEVEL_MAX = 1.3;
export function packCharge(drive, after) {
  const q = (v, steps) => Math.round(Math.min(1, Math.max(0, v)) * steps);
  if (after.x > 0) return q(drive.w / AFTERGLOW[3], 4095) * 4096 + q(after.x, 4095);
  let n = 0;
  for (let i = 0; i < 4; i++) n = n * 64 + q(drive.getComponent(i) / LEVEL_MAX, 63);
  return n > 0 ? -n : 0;
}
const unpackCharge = /* glsl */`
  vec4 chargeBands(float n) {
    if (n >= 0.0) return floor(n / 4096.0) / 4095.0 * vec4(${AFTERGLOW.map(v => v.toFixed(3)).join(', ')});
    vec4 high = floor(-n / vec4(262144.0, 4096.0, 64.0, 1.0));
    return (high - 64.0 * vec4(0.0, high.xyz)) * ${(LEVEL_MAX / 63).toFixed(7)};
  }
`;

// Turret barrels of one ship, keyed by its material set
const shared = new WeakMap();

/**
 * After RigidBatch has merged a ship's barrels: sort the index by level, all
 * barrels of the finest first, so barrelDetail can switch all of them at once
 * by draw range.
 */
export function gatherBarrels(ship) {
  const batch = ship.userData.rigidBatch;
  if (!batch) return;
  for (const mesh of batch.meshes) {
    if (!mesh.material.userData.barrels) continue;
    const { geometry } = mesh, all = geometry.index.array;
    const sorted = new all.constructor(all.length), levels = [];
    const parts = batch.parts.filter(p => p.material === mesh.material).map(p => p.geometry);
    let to = 0;
    for (let i = 0; i < STEPS.length; i++) {
      const start = to;
      let at = 0;
      for (const g of parts) {
        const { start: from, count } = g.userData.levels[i];
        sorted.set(all.subarray(at + from, at + from + count), to);
        to += count; at += g.index.count;
      }
      levels.push({ sides: parts[0].userData.levels[i].sides, start, count: to - start });
    }
    geometry.setIndex(new THREE.BufferAttribute(sorted, 1));
    geometry.userData = { coils: { radius: Math.max(...parts.map(g => g.userData.coils.radius)) }, levels };
    geometry.setDrawRange(0, levels[0].count);
    ship.userData.barrelModels = [geometry];
  }
}

/**
 * Per-barrel drive, shared shader program. With `ship` (its material set)
 * the barrel shares one material with the ship's others. Select the band's brightness
 * once per vertex. Shade the recess after environment reflections and the
 * hull's edge light so even a sunlit muzzle has a dark, legible opening.
 */
export function coilgunMesh(geometry, shadeHull, ship = null) {
  const drive = new THREE.Vector4(0, 0, 0, 0);
  // x: heat left in the metal by the last shot, y: recoil stroke (kit units)
  const after = new THREE.Vector2(0, 0);
  const material = shared.get(ship) ?? new THREE.MeshStandardMaterial({
    vertexColors: true, roughness: 0.41, metalness: 0.88, envMapIntensity: 1.14
  });
  if (ship) {
    shared.set(ship, material);
    material.userData.barrels = true;
  }
  if (!Object.hasOwn(material, 'onBeforeCompile')) material.onBeforeCompile = shader => {
    shadeHull(shader);
    shader.uniforms.uCoils = { value: drive };
    shader.uniforms.uAfter = { value: after };
    shader.vertexShader = /* glsl */`
      uniform vec4 uCoils;
      uniform vec2 uAfter;
      varying vec4 vCoil;
      varying float vHeat;
      ${unpackCharge}
    ` + shader.vertexShader.replace('#include <begin_vertex>', /* glsl */`
      #include <begin_vertex>
      vec4 band = max(vec4(0.), 1. - abs(uv.x - vec4(1., 2., 3., 4.)));
      #ifdef USE_SKINNING
        float shot = rigMatrix[0][3];   // packCharge
        vec4 levels = chargeBands(shot);
        vHeat = shot > 0.0 ? mod(shot, 4096.0) / 4095.0 : 0.0;
      #else
        vec4 levels = uCoils;
        vHeat = uAfter.x;
        transformed.z -= uAfter.y;
      #endif
      vCoil = vec4(dot(band, levels), uv.x, uv.y, normal.y);
    `);
    shader.fragmentShader = 'varying vec4 vCoil;\nvarying float vHeat;\n' + shader.fragmentShader.replace('#include <opaque_fragment>', /* glsl */`
      float glow = vCoil.x, finishId = floor(vCoil.y + 0.5), u = vCoil.z;
      // The windings hold the shot's heat, the crown a little of it
      float hot = vHeat * (finishId > 0.0 ? 1.0 : finishId == -1.0 || finishId == -3.0 ? 0.32 : 0.0);
      // Fade the small machined features out before they are subpixel.
      float detail = 1.0 - smoothstep(0.09, 0.32, fwidth(u));
      outgoingLight += 0.13 * diffuseColor.rgb;
      if (finishId == 0.0 || finishId == 4.0) {
        outgoingLight *= u;
      } else if (finishId == -1.0) {
        // Paired recessed vents along the flanks of the muzzle brake.
        float slot = max(abs(vCoil.w) * 0.62, abs(fract(3.0 * u) - 0.5));
        float cut = smoothstep(0.16, 0.24, slot);
        float lip = 1.0 - smoothstep(0.23, 0.31, slot);
        outgoingLight *= mix(1.0, 0.035 + cut * (0.965 + 1.75 * lip), detail);
      } else if (finishId < 0.0) {
        // Concentric cut in the crown and two dark seams on the jacket.
        float seam = finishId == -3.0 ? abs(u - 0.35) : abs(abs(u - 0.5) - 0.32);
        outgoingLight *= mix(1.0, 0.15 + 0.85 * smoothstep(0.035, 0.085, seam), detail);
      } else {
        float gasket = smoothstep(0.30, 0.42, abs(u - 0.5)) * detail;
        outgoingLight *= (1.0 - 0.87 * gasket) * (1.0 - 0.75 * glow);
        glow *= 1.0 - 0.94 * gasket;
        hot *= 1.0 - 0.8 * gasket;
      }
      // Violet as the field builds, blue, then blue-white at the surge
      vec3 field = mix(vec3(0.62, 0.10, 2.2), vec3(0.03, 0.70, 2.6), smoothstep(0.10, 0.55, glow));
      outgoingLight += field * glow + vec3(0.45, 0.75, 0.75) * glow * glow * glow;
      outgoingLight += mix(vec3(0.75, 0.05, 0.01), vec3(2.3, 0.72, 0.12), hot) * hot * hot;
      #include <opaque_fragment>
    `);
  };
  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = 'hull_barrel';
  mesh.userData.kitSurface = true;
  mesh.userData.coils = { ...geometry.userData.coils, drive, after };
  if (ship) mesh.userData.rigValue = () => packCharge(drive, after);
  mesh.castShadow = mesh.receiveShadow = true;
  return mesh;
}

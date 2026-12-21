import * as THREE from 'three';

// Linear albedos for the machined edge, heat-stained jacket and ferrite.
const EDGE = [0.45, 0.53, 0.62];
const STEEL = [0.105, 0.137, 0.18];
const JACKET = [0.032, 0.042, 0.058];
const COPPER = [0.20, 0.092, 0.035];
const CORE = [0.025, 0.036, 0.056];

/**
 * One continuous metal profile around +Z, from the breech to the crown,
 * then back INSIDE the barrel. The origin is the recorded muzzle point.
 * The three induction bands, metal shoulders and bore share a draw. UVs
 * store the finish (1..4 for powered bands) and distance across that
 * strip. Plain metal (0) uses the second channel for cavity exposure.
 */
export function coilgunGeometry(length, radius, { heavy = false, spinal = false } = {}) {
  const sides = spinal ? 10 : 16;
  const positions = [], normals = [], colors = [], uv = [], indices = [], coarse = [];
  const shaft = heavy ? 0.69 : 0.66;
  let z = -length, r = shaft * radius;
  // Each strip has its own normals for a crisp change in finish at a cut.
  function strip(end, width, tint, band = 0, exposure = 1, endExposure = exposure) {
    const z1 = end * length, r1 = width * radius;
    const dz = z1 - z, dr = r1 - r, inv = 1 / Math.hypot(dr, dz);
    const start = positions.length / 3;
    for (let i = 0; i < sides; i++) {
      const a = (i + 0.5) * 2 * Math.PI / sides;
      const x = Math.cos(a), y = Math.sin(a);
      positions.push(x * r, y * r, z, x * r1, y * r1, z1);
      const nx = x * dz * inv, ny = y * dz * inv, nz = -dr * inv;
      normals.push(nx, ny, nz, nx, ny, nz);
      colors.push(...tint, ...tint);
      uv.push(band, exposure, band, endExposure);
    }
    // Both resolutions index the same positions, normals and coil data.
    // The small turret view connects alternate vertices around each ring.
    for (let step = 1; step <= (spinal ? 1 : 2); step++) {
      const list = step === 1 ? indices : coarse;
      for (let i = 0; i < sides; i += step) {
        const j = start + i * 2, k = start + ((i + step) % sides) * 2;
        list.push(j, k, j + 1);
        if (r1 > 0) list.push(k, k + 1, j + 1);
      }
    }
    z = z1;
    r = r1;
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
    strip(center - half, collar, STEEL);
    strip(center + half, collar, COPPER, i + 1, 0, 1);
    strip(center + half * 1.6, shaft, STEEL);
  }
  const crown = spinal ? 0.23 : 0.15;
  strip(-crown, shaft, JACKET);
  strip(-crown * 0.81, 1, STEEL);
  strip(-crown * 0.12, 1, JACKET, -1, 0, 1);
  strip(0, 0.91, EDGE);
  strip(0, 0.68, STEEL, -3, 0, 1);
  strip(-crown * 0.1, 0.56, EDGE, 0, 0.94, 0.22);
  strip(-crown * 0.52, 0.56, CORE, 0, 0.14, 0.015);
  strip(-crown * 0.66, 0.52, COPPER, 4, 0.08);
  if (!spinal) strip(-0.45, 0.52, CORE, 0, 0.012, 0.001);
  strip(-0.45, 0, CORE, 0, 0.001);
  const geometry = new THREE.BufferGeometry();
  geometry.setIndex(indices.concat(coarse));
  geometry.setDrawRange(0, indices.length);
  geometry.userData.fullCount = indices.length;
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  geometry.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  geometry.userData.coils = { radius, offsets: centers.map(z => z * length) };
  return geometry;
}

/** Below a twelve-pixel muzzle, switch indices without replacing buffers. */
export function barrelDetail(geometry, pixelsPerUnit) {
  const { coils, fullCount } = geometry.userData;
  const small = coils.radius * pixelsPerUnit < 6;
  geometry.setDrawRange(small ? fullCount : 0, small ? geometry.index.count - fullCount : fullCount);
}

/**
 * Per-barrel drive, shared shader program. Select the band's brightness
 * once per vertex. Shade the recess after environment reflections and the
 * hull's edge light so even a sunlit muzzle has a dark, legible opening.
 */
export function coilgunMesh(geometry, shadeHull) {
  const drive = new THREE.Vector4(0, 0, 0, 0);
  // x: heat left in the metal by the last shot, y: recoil stroke (kit units)
  const after = new THREE.Vector2(0, 0);
  const material = new THREE.MeshStandardMaterial({
    vertexColors: true, roughness: 0.41, metalness: 0.88, envMapIntensity: 1.14
  });
  material.onBeforeCompile = shader => {
    shadeHull(shader);
    shader.uniforms.uCoils = { value: drive };
    shader.uniforms.uAfter = { value: after };
    shader.vertexShader = /* glsl */`
      uniform vec4 uCoils;
      uniform vec2 uAfter;
      varying vec4 vCoil;
    ` + shader.vertexShader.replace('#include <begin_vertex>', /* glsl */`
      #include <begin_vertex>
      vec4 band = max(vec4(0.), 1. - abs(uv.x - vec4(1., 2., 3., 4.)));
      vCoil = vec4(dot(band, uCoils), uv.x, uv.y, normal.y);
      transformed.z -= uAfter.y;
    `);
    shader.fragmentShader = 'varying vec4 vCoil;\nuniform vec2 uAfter;\n' + shader.fragmentShader.replace('#include <opaque_fragment>', /* glsl */`
      float glow = vCoil.x, finishId = floor(vCoil.y + 0.5), u = vCoil.z;
      // The windings hold the shot's heat, the crown a little of it
      float hot = uAfter.x * (finishId > 0.0 ? 1.0 : finishId == -1.0 || finishId == -3.0 ? 0.55 : 0.0);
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
  mesh.castShadow = mesh.receiveShadow = true;
  return mesh;
}

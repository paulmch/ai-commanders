import * as THREE from 'three';
import { BELL_BORE } from './PlumeProfile.js';

/**
 * Magnetic nozzle of a fusion torch: the metal of one engine bell.
 *
 * There is no combustion chamber here. A plasma this hot never touches the
 * wall; it is held by field coils, so the nozzle is a slender throat inside
 * three fat superconducting rings that step out toward the mouth, tied by
 * struts, fed by thick power cables, with the field showing as a blue glow
 * in the gaps between the rings. The rolled lip is the only part that takes
 * real heat, and it is stained like it.
 *
 * Everything that glows - the liner inside and the gap bands outside - is
 * one mesh per ship on the bellHeat material (LINER_GLOW below), so the
 * glow follows the throttle SceneManager writes into emissiveIntensity.
 *
 * Fixed by others and not to be moved: the mouth plane and centre (the
 * plume starts there), the bore (PlumeProfile.BELL_BORE) and the outer
 * envelope of 1.06 bell radii (bells keep daylight between them).
 */

/** u offset of the gap bands in the liner mesh: how the shader tells them from the liner. */
export const GAP_U = 8;

const DARK = [0.10, 0.10, 0.115];
const WINDING = [1.05, 0.5, 0.27];      // copper-coloured winding pack
const COAT = { alpha: [0.62, 0.67, 0.75], beta: [0.68, 0.57, 0.44] };
// heat stain toward the mouth: straw, purple, blue
const STRAW = [1.5, 1.02, 0.5], PURPLE = [0.72, 0.36, 0.56], BLUE = [0.26, 0.42, 0.86];

/**
 * Surface of revolution about the Z axis, smooth around and creased along
 * the profile (turned metal, not putty). `profile` runs aft (falling z) as
 * [r, z, colour]; two points at the same place make a hard colour step.
 * Non-indexed, with its own vertex colours (HullKit.add keeps them).
 */
export function revolve(profile, sides) {
  const bands = [];
  for (let i = 0; i + 1 < profile.length; i++) {
    const [r0, z0] = profile[i], [r1, z1] = profile[i + 1];
    if (Math.hypot(r1 - r0, z1 - z0) > 1e-7) bands.push(i);
  }
  const count = bands.length * sides * 6;
  const pos = new Float32Array(count * 3), nor = new Float32Array(count * 3), col = new Float32Array(count * 3), uv = new Float32Array(count * 2);
  let o = 0;
  const put = (a, r, z, nr, nz, c, u, v) => {
    const cs = Math.cos(a), sn = Math.sin(a);
    pos.set([cs * r, sn * r, z], o * 3);
    nor.set([cs * nr, sn * nr, nz], o * 3);
    col.set(c, o * 3);
    uv.set([u, v], o * 2);
    o++;
  };
  for (const i of bands) {
    const [r0, z0, c0] = profile[i], [r1, z1, c1] = profile[i + 1];
    const len = Math.hypot(r1 - r0, z1 - z0), nr = (z0 - z1) / len, nz = (r1 - r0) / len;
    for (let s = 0; s < sides; s++) {
      const u0 = s / sides, u1 = (s + 1) / sides, a = u0 * Math.PI * 2, b = u1 * Math.PI * 2;
      put(a, r0, z0, nr, nz, c0, u0, i); put(a, r1, z1, nr, nz, c1, u0, i + 1); put(b, r1, z1, nr, nz, c1, u1, i + 1);
      put(a, r0, z0, nr, nz, c0, u0, i); put(b, r1, z1, nr, nz, c1, u1, i + 1); put(b, r0, z0, nr, nz, c0, u1, i);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(nor, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  return g;
}

// ring n: [start, end, radius] along the nozzle (u: 0 buried throat, 1 mouth; radii in bell radii)
const RINGS = [[0.29, 0.40, 0.80], [0.51, 0.67, 0.96], [0.79, 0.945, 1.05]];
// bare throat wall between the rings: [u0, r0, u1, r1]
const GAPS = [[0.40, 0.50, 0.51, 0.64], [0.67, 0.79, 0.79, 0.88]];

/**
 * Add one nozzle to the kit. `zT` is the buried throat plane, `bl` the bell
 * length (throat to mouth), `zPlate` the thrust plate's aft face, `turn` a
 * phase that keeps the cable runs of neighbouring bells apart.
 * Returns the glowing geometries for the ship's liner mesh.
 */
export function addNozzle(kit, { x, y, R, zT, bl, zPlate, turn = 0, lip = 0.06, detail = 2 }) {
  const lean = detail === 0, sides = lean ? 14 : 20;     // low tier: same silhouette, fewer facets
  const coat = COAT[kit.faction] || COAT.alpha;
  const shade = coat.map(c => c * 0.55);
  const at = (u, r, c) => [r * R, -u * bl, c];
  const prof = [at(0.08, 0.6, DARK), at(RINGS[0][0], 0.6, DARK)];
  RINGS.forEach(([u0, u1, r], n) => {
    const e = 0.014, face = r - 0.05;
    prof.push(at(u0, prof[prof.length - 1][0] / R, shade), at(u0, face, shade), at(u0, face, coat), at(u0 + e, r, coat));
    if (n && !lean) {
      // the winding pack shows through a slot round the housing
      const w0 = u0 + (u1 - u0) * 0.36, w1 = u0 + (u1 - u0) * 0.64;
      prof.push(at(w0, r, coat), at(w0, r, WINDING), at(w1, r, WINDING), at(w1, r, coat));
    }
    prof.push(at(u1 - e, r, coat), at(u1, face, coat), at(u1, face, shade));
    const gap = GAPS[n];
    if (gap) prof.push(at(gap[0], gap[1], shade), at(gap[0], gap[1], DARK), at(gap[2], gap[3], DARK));
  });
  prof.push(at(0.945, 0.985, STRAW), at(0.968, 0.99, PURPLE), at(1, 1, BLUE));
  const seat = kit.xf(x, y, zT);
  kit.add('barrel', revolve(prof, sides), seat);
  const rim = kit.add('barrel', new THREE.TorusGeometry(R, R * lip, lean ? 4 : 5, sides), kit.xf(x, y, zT - bl), [1, 1, 1]);
  // the lip runs from blue at its root to straw on the hot aft edge
  const rp = rim.attributes.position, rc = rim.attributes.color;
  for (let i = 0; i < rp.count; i++) {
    const t = Math.min(1, Math.max(0, (zT - bl + R * lip - rp.getZ(i)) / (2 * R * lip)));
    rc.setXYZ(i, ...BLUE.map((c, k) => c + (STRAW[k] - c) * t * t));
  }

  // struts carry the rings' load past the gaps to the thrust plate
  const pt = (a, r, u) => new THREE.Vector3(x + Math.cos(a) * r * R, y + Math.sin(a) * r * R, zT - bl * u);
  for (let i = 0; i < 6 && !lean; i++) {
    const a = turn + (i + 0.5) / 6 * Math.PI * 2;
    kit.rod('barrel', R * 0.05, pt(a, 0.78, 0.35), pt(a, 1.0, 0.86), { sides: 4, tint: [0.42, 0.44, 0.48] });
  }
  // power cables: out of the plate, over the first ring, into the second
  for (let i = 0; i < 3; i++) {
    const a = turn + i / 3 * Math.PI * 2;
    const curve = new THREE.CatmullRomCurve3([
      pt(a, 1.02, (zT - zPlate) / bl - 0.02), pt(a + 0.05, 1.06, 0.36), pt(a + 0.16, 1.0, 0.46), pt(a + 0.26, 0.86, 0.53)
    ]);
    kit.add('barrel', new THREE.TubeGeometry(curve, 5, R * 0.055, 5), new THREE.Matrix4(), i === 0 ? [0.5, 0.24, 0.12] : DARK);
  }

  // Inner liner (v = 0 at the throat .. 1 at the lip): a thick-walled funnel
  // of its own from a throat a fifth of the mouth wide, so the nozzle reads
  // as deep with a small white core far inside. The throat is closed by a
  // disc just proud of the thrust plate: looking up a bell shows the
  // plasma, never the plating behind it.
  const zI = zPlate - bl * 0.0185, uI = (zT - zI) / bl;
  const pts = Array.from({ length: 9 }, (_, i) => {
    const s = i / 8;
    return new THREE.Vector2(R * (0.2 + (BELL_BORE - 0.2) * (1 - Math.pow(1 - s, 1.6))), (uI + (1 - uI) * s) * bl);
  });
  const liner = new THREE.LatheGeometry(pts, sides).rotateX(-Math.PI / 2).translate(x, y, zT);
  const disc = new THREE.CircleGeometry(R * 0.2, sides).rotateY(Math.PI).translate(x, y, zI);
  const duv = disc.attributes.uv;
  for (let i = 0; i < duv.count; i++) duv.setXY(i, 0.53, 0);
  // field glow in the gaps, a skin over the bare throat wall
  const gaps = GAPS.map(([u0, r0, u1, r1]) => {
    const g = new THREE.CylinderGeometry((r0 + 0.012) * R, (r1 + 0.012) * R, (u1 - u0) * bl, sides, 1, true)
      .rotateX(Math.PI / 2).translate(x, y, zT - (u0 + u1) / 2 * bl);
    const uv = g.attributes.uv;
    for (let i = 0; i < uv.count; i++) uv.setXY(i, GAP_U + uv.getX(i), 0.3 + 0.4 * uv.getY(i));
    return g;
  });
  return [liner, disc, ...gaps];
}

let _linerTex = null;
/**
 * Liner masks (u around, v throat to lip): R the tiled plasma-facing
 * segments, G the hoops over the field coils, which soak up heat.
 */
export function getLinerTexture() {
  if (_linerTex) return _linerTex;
  const w = 256, n = 64, data = new Uint8Array(w * n * 4);
  for (let j = 0; j < n; j++) {
    const row = Math.floor(j / 13), jr = j % 13;
    for (let i = 0; i < w; i++) {
      const cell = Math.floor(i / 16), ir = i % 16;
      const h = Math.sin((cell * 12.9898 + row * 78.233) * 43.7) * 0.5 + 0.5;
      const joint = (jr === 0 && row > 0) || ir === 0 || ir === 15;
      const o = (j * w + i) * 4;
      data[o] = joint ? 96 : 190 + 65 * h;
      data[o + 1] = jr > 4 && jr < 8 ? 255 : jr === 4 || jr === 8 ? 110 : 0;
      data[o + 3] = 255;
    }
  }
  const t = _linerTex = new THREE.DataTexture(data, w, n, THREE.RGBAFormat);
  t.wrapS = THREE.RepeatWrapping;
  t.magFilter = THREE.LinearFilter;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.generateMipmaps = true;
  t.anisotropy = 4;
  t.needsUpdate = true;
  return t;
}

/**
 * Throttle to light. The material's emissive intensity (0.3 idle .. 3.1
 * full burn) is read back as a throttle, because the glow has to change
 * SHAPE with it, not only level: idle is an ember in the throat, full burn
 * fills the funnel to the lip and lights the field gaps outside.
 */
export const LINER_GLOW = /* glsl */`
  {
    float burn = clamp((totalEmissiveRadiance.r - 0.3) / 2.8, 0.0, 1.2);
    vec4 cell = texture2D(emissiveMap, vEmissiveMapUv);
    // MSAA shades a pixel that only clips a facet's edge at a uv beyond it;
    // unclamped, the exponential below turns that into a white-hot dot
    float v = clamp(vEmissiveMapUv.y, 0.0, 1.0);
    if (vEmissiveMapUv.x > ${(GAP_U / 2).toFixed(1)}) {
      float mid = max(0.0, 1.0 - abs(v - 0.5) * 3.0);
      totalEmissiveRadiance = vec3(0.13, 0.42, 1.15) * cell.r * mid * (0.22 + 1.9 * burn);
    } else {
      // idle: an ember in the throat and the coils' standby shimmer
      float reach = exp(-v * mix(9.0, 3.1, min(burn, 1.0)));
      vec3 plasma = mix(vec3(0.16, 0.26, 1.0), vec3(1.0, 1.02, 1.08), reach * reach);
      vec3 hoops = mix(vec3(0.03, 0.10, 0.30), vec3(0.95, 0.30, 0.08), min(burn, 1.0)) * cell.g * (1.0 - reach) * (0.4 + 0.5 * burn);
      totalEmissiveRadiance = plasma * cell.r * cell.r * reach * (0.6 + 1.9 * burn) + hoops;
    }
  }`;

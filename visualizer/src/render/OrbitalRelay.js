import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { getGlowTexture } from './Textures.js';

// Scene units are km. Only the marker grows with distance. The station and
// capture surface have fixed dimensions, even in cinematic ship scale.
export const STATION_RADIUS = 0.62;
const TAU = Math.PI * 2;
const amber = 0xffc857;

// Cell traces and ceramic panel joints live in two small, mipmapped
// textures so they resolve into an even tone as the camera pulls back.
function stationFinish(solar) {
  const size = 128;
  const data = new Uint8Array(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const u = x % 32, v = y % 32;
      const tone = ((x >> 5) * 13 + (y >> 5) * 5) % 7;
      const i = (y * size + x) * 4;
      const edge = u === 0 || v === 0;
      if (solar) {
        const trace = edge ? 88 : x % 8 === 0 ? 31 : 0;
        const blue = 102 + (x + y) * .17 + tone * 4;
        data[i] = 18 + trace + tone * 2;
        data[i + 1] = 45 + trace + tone * 4;
        data[i + 2] = blue + trace * .6;
      } else {
        const seam = edge ? -62 : u === 1 || v === 1 ? 35 : 0;
        const plate = 174 + tone * 5 + seam;
        data[i] = plate;
        data[i + 1] = plate + 5;
        data[i + 2] = plate + 8;
      }
      data[i + 3] = 255;
    }
  }
  const map = new THREE.DataTexture(data, size, size);
  map.colorSpace = THREE.SRGBColorSpace;
  map.generateMipmaps = true;
  map.minFilter = THREE.LinearMipmapLinearFilter;
  map.magFilter = THREE.LinearFilter;
  map.anisotropy = 4;
  map.needsUpdate = true;
  return map;
}

function stationModel() {
  const root = new THREE.Group();
  const drum = new THREE.Group();
  root.add(drum);
  const ceramic = new THREE.MeshStandardMaterial({ map: stationFinish(false), metalness: 0.42, roughness: 0.4 });
  const strut = new THREE.MeshStandardMaterial({ color: 0x45596b, metalness: 0.68, roughness: 0.42 });
  const foil = new THREE.MeshStandardMaterial({ color: 0xe59a43, metalness: 0.66, roughness: 0.32 });
  const cell = new THREE.MeshStandardMaterial({ map: stationFinish(true), metalness: 0.32, roughness: 0.23 });
  const light = new THREE.MeshBasicMaterial({ color: new THREE.Color(3.4, 1.65, 0.44) });
  const window = new THREE.MeshBasicMaterial({ color: new THREE.Color(0.7, 1.7, 2.8) });

  // One draw per finish on each independently moving assembly.
  const parts = new Map();
  function add(mat, geo, x = 0, y = 0, z = 0, rotation = 0) {
    if (!parts.has(mat)) parts.set(mat, []);
    parts.get(mat).push(geo.rotateY(rotation).translate(x, y, z));
  }
  function batch(parent) {
    for (const [material, group] of parts) {
      const mesh = new THREE.Mesh(mergeGeometries(group), material);
      parent.add(mesh);
      for (const g of group) g.dispose();
    }
    parts.clear();
  }
  const box = (m, w, h, d, ...pose) => add(m, new THREE.BoxGeometry(w, h, d), ...pose);
  const hub = (m, r, h, y) => add(m, new THREE.CylinderGeometry(r, r, h, 16), 0, y);
  const ring = (m, r, tube, y) => add(m, new THREE.TorusGeometry(r, tube, 8, 96).rotateX(Math.PI / 2), 0, y);
  hub(strut, 0.046, 0.65, 0);
  hub(ceramic, 0.087, 0.16, 0);
  hub(foil, 0.09, 0.06, 0);
  for (const sign of [-1, 1]) {
    const y = sign * 0.205;
    // Recessed collars, service conduits and a ribbon of observation ports.
    hub(strut, 0.089, 0.012, sign * .059);
    hub(foil, 0.0875, 0.004, sign * .071);
    hub(strut, 0.074, 0.012, sign * .085);
    hub(foil, 0.054, 0.007, sign * .118);
    for (let i = 0; i < 16; i++) {
      const a = i * TAU / 16;
      const radial = (m, w, h, d, r, dy) => box(m, w, h, d, r * Math.sin(a), sign * dy, r * Math.cos(a), a);
      radial(window, 0.016, 0.004, 0.004, 0.088, .059);
      radial(strut, .008, .11, .006, .06, .205);
      if (i % 2 === 0) {
        radial(foil, .004, .064, .005, .048, .11);
        radial(ceramic, .012, .023, .013, .062, .242);
      }
    }
    hub(ceramic, 0.059, 0.133, y);
    hub(foil, 0.064, 0.018, y);
    hub(strut, .0605, .006, sign * .15);
    hub(strut, .0605, .006, sign * .263);
    hub(light, 0.052, 0.006, sign * 0.30);
    hub(strut, 0.008, 0.14, sign * 0.39);
    hub(foil, 0.015, 0.023, sign * 0.442);
    hub(light, 0.011, 0.009, sign * 0.46);
    // Flaring antenna dish, facing away from the core.
    const dish = new THREE.CylinderGeometry(0.112, 0.022, 0.047, 32, 1, true);
    dish.rotateX(sign < 0 ? Math.PI : 0);
    add(ceramic, dish, 0, sign * 0.344);
    ring(foil, 0.112, 0.004, sign * 0.367);
    for (let i = 0; i < 4; i++) {
      const a = i * TAU / 4;
      const brace = new THREE.BoxGeometry(.003, .003, .132).rotateX(-sign * .59);
      add(strut, brace, .055 * Math.sin(a), sign * .405, .055 * Math.cos(a), a);
    }
    box(strut, 1.18, 0.012, 0.018, 0, y);
    for (const side of [-1, 1]) {
      // Split photovoltaic blankets with copper bus bars and edge rails.
      for (let i = 0; i < 10; i++) {
        const x = side * (0.117 + i * 0.052);
        box(foil, 0.003, 0.147, 0.007, x - side * 0.026, y);
        for (const row of [-1, 1]) {
          box(cell, 0.049, 0.064, 0.006, x, y + row * 0.038);
        }
      }
      for (const row of [-1, 1]) box(ceramic, 0.532, 0.006, 0.009, side * 0.35, y + row * 0.074);
      box(strut, .018, .157, .012, side * .086, y);
      box(foil, .012, .15, .009, side * .613, y);
      box(ceramic, .03, .028, .035, side * .079, y);
      box(window, 0.009, 0.01, 0.016, side * 0.61, y);
    }
  }
  ceramic.side = THREE.DoubleSide;
  batch(root);
  for (const sign of [-1, 1]) {
    ring(ceramic, 0.28, 0.012, sign * 0.034);
    ring(foil, 0.294, 0.005, sign * 0.034);
    ring(strut, 0.264, 0.004, sign * .033);
  }
  ring(strut, 0.275, 0.029, 0);
  for (let i = 0; i < 48; i++) {
    const theta = TAU * i / 48;
    const radial = (m, width, height, depth, r, y = 0) =>
      box(m, width, height, depth, r * Math.sin(theta), y, r * Math.cos(theta), theta);
    if (!(i % 6)) {
      radial(strut, 0.018, 0.025, 0.22, 0.16);
      radial(foil, 0.012, 0.006, 0.18, 0.16, 0.014);
      for (const r of [.115, .165, .215]) radial(ceramic, .028, .034, .012, r);
      radial(ceramic, 0.033, 0.10, 0.065, 0.28);
      radial(strut, .04, .044, .014, .31);
      radial(foil, .038, .012, .07, .28, .043);
      radial(strut, .024, .012, .048, .28, .052);
      radial(window, .012, .003, .008, .28, .059);
      radial(light, 0.014, 0.018, 0.006, 0.318);
    } else {
      radial(ceramic, 0.032, 0.045, 0.047, 0.283);
      radial(strut, .029, .016, .004, .308);
      radial(window, 0.019, 0.005, 0.003, 0.31);
    }
  }
  batch(drum);
  return { root, drum, light };
}

// Anti-aliased latitude/longitude marks and a bright grazing rim. The
// overlay fades before the camera enters the volume, so it cannot wash
// over a ship being inspected. Only the front surface is drawn.
function captureSurface(radius, color) {
  return new THREE.Mesh(new THREE.SphereGeometry(radius, 96, 56), new THREE.ShaderMaterial({
    extensions: { derivatives: true },
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    uniforms: { tint: { value: color }, intensity: { value: 1 }, time: { value: 0 } },
    vertexShader: `
      varying vec3 localN, viewN, eye;
      #include <common>
      #include <logdepthbuf_pars_vertex>
      void main() {
        vec4 mv = modelViewMatrix * vec4(position, 1.);
        localN = normal;
        viewN = normalMatrix * normal;
        eye = -mv.xyz;
        gl_Position = projectionMatrix * mv;
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: `
      uniform vec3 tint;
      uniform float intensity, time;
      varying vec3 localN, viewN, eye;
      #include <common>
      #include <logdepthbuf_pars_fragment>
      float hair(float d) {
        float w = max(0.00001, fwidth(d));
        return 1. - smoothstep(0., w, abs(d));
      }
      void main() {
        #include <logdepthbuf_fragment>
        vec3 n = localN / max(length(localN), 1e-6);
        float mu = clamp(dot(viewN, eye) / max(length(viewN) * length(eye), 1e-6), 0., 1.);
        float a = atan(n.x, n.z + 1e-8);
        float rim = exp(-7. * mu);
        float grid = hair(sin(6. * a)) * (1. - smoothstep(.7, 1., abs(n.y)))
                   + hair(sin(6. * asin(clamp(n.y, -1., 1.))));
        float sweep = pow(max(0., cos(a - time * .24)), 16.);
        float ticks = hair(sin(36. * a)) * (1. - smoothstep(.025, .09, abs(n.y)));
        float equator = hair(n.y) * (.40 + .60 * sweep);
        float edge = .65 * rim * rim + .16 * rim + .059 * grid + .32 * ticks + equator;
        gl_FragColor = vec4(tint, intensity * (.003 + edge));
      }`
  }));
}

export class OrbitalRelay {
  constructor(objective, handoff = 0) {
    this.origin = new THREE.Vector3().fromArray(objective.position_km || [0, 0, 0]);
    this.velocity = new THREE.Vector3().fromArray(objective.velocity_kps || [0, 0, 0]);
    this.handoff = handoff;
    this.radius = Math.max(0.001, Number(objective.radius_km ?? 250));
    this.group = new THREE.Group();
    this.group.name = 'orbitalRelayObjective';
    this.tint = new THREE.Color(amber);
    this.surface = captureSurface(this.radius, this.tint);
    this.station = stationModel();
    this.station.root.rotation.set(0.12, -0.24, -0.17);
    this.marker = new THREE.Group();
    const halo = new THREE.Sprite(new THREE.SpriteMaterial({
      map: getGlowTexture(), transparent: true, depthWrite: false, blending: THREE.AdditiveBlending
    }));
    halo.material.color = this.tint;
    this.halo = halo;
    const diamond = new THREE.Mesh(new THREE.OctahedronGeometry(0.12),
      new THREE.MeshBasicMaterial({ color: 0xffebb2, depthWrite: false, transparent: true }));
    this.marker.add(halo, diamond);
    this.group.add(this.station.root, this.surface, this.marker);
    this.move(0);
  }

  move(time) {
    this.group.position.copy(this.origin).addScaledVector(this.velocity, this.handoff + time);
  }

  update(time, state, camera, viewDistance, clean) {
    const live = state?.inWindow;
    const lead = state?.leader;
    this.tint.setHex(lead === 'alpha' ? 0x51dfff : lead === 'beta' ? 0xff8a3c : amber);
    const dist = camera.position.distanceTo(this.group.position);
    const pulse = 0.5 + 0.5 * Math.sin(time * (live ? 3.2 : 1.3));
    const u = this.surface.material.uniforms;
    u.time.value = time;
    u.intensity.value = (live ? 1 + 0.28 * pulse : 0.72)
      * THREE.MathUtils.smoothstep(dist / this.radius, 1, 1.45)
      * THREE.MathUtils.smoothstep(viewDistance / this.radius, 0.18, 0.75);
    this.surface.visible = !clean && u.intensity.value > 0.001;
    this.station.drum.rotation.y = time * 0.075;
    this.station.light.color.copy(this.tint).multiplyScalar(2.5 + 1.5 * pulse);
    const span = 2 * dist * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2);
    this.station.root.visible = span < 500;
    this.marker.visible = !clean && span > 28;
    this.marker.scale.setScalar(span * 0.047);
    this.halo.material.opacity = 0.46 + 0.38 * pulse;
  }
}

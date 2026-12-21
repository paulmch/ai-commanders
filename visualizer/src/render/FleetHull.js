import * as THREE from 'three';
import { plumeShape } from './Torch.js';
import { NOZZLE_AFT } from './PlumeProfile.js';
import { barrelDetail } from './Coilgun.js';

// Below a few dozen pixels projecting the individual lamp cells, hatch
// hinges, decals and turrets mostly produces shimmer. Keep the actual kit's
// large plates, including its stepped profile and faction bands, in one draw.
// The original kit stays intact for posing, hit tests and close-ups.
const FINISH = { hull: 0x929eaf, trim: 0x636e7b, dark: 0x343e4c, barrel: 0x3e4550, hazard: 0xd99842 };
const dim = new THREE.Vector3();
const eye = new THREE.Vector3();

export function fleetGeometry(parts, size, faction) {
  const pos = [], normal = [], color = [];
  const paint = faction === 'beta' ? 0xf46d30 : 0x1baff8;
  const tint = new THREE.Color();
  for (const { geom, mat, seeded, spinal, center } of parts) {
    if (seeded || !(mat in FINISH || mat === 'paint' || mat === 'accent')) continue;
    if (!geom.boundingBox) geom.computeBoundingBox();
    geom.boundingBox.getSize(dim);
    // Area of the largest projected face, so thin stripes and plates
    // survive, but the thousands of sub-pixel fittings don't.
    const face = Math.max(dim.x * dim.y, dim.y * dim.z, dim.z * dim.x);
    const minArea = mat === 'paint' || mat === 'accent' ? 0.01 : mat === 'barrel' ? 0.016 : 0.023;
    if (face < size.length * size.width * minArea) continue;
    // At fleet scale the fixed guns are only a pixel across. Keep the
    // projecting siege barrel in silhouette without its interior or coils.
    if (spinal && dim.z < size.length * 0.2) continue;
    const a = spinal
      ? new THREE.BoxGeometry(dim.x * 0.68, dim.y * 0.68, dim.z).translate(...center.toArray()).toNonIndexed().attributes
      : geom.attributes;
    tint.set(FINISH[mat] ?? paint);
    for (let i = 0; i < a.position.count; i++) {
      const k = i * 3;
      pos.push(a.position.array[k], a.position.array[k + 1], a.position.array[k + 2]);
      normal.push(a.normal.array[k], a.normal.array[k + 1], a.normal.array[k + 2]);
      color.push(tint.r, tint.g, tint.b);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normal, 3));
  geo.setAttribute('color', new THREE.Float32BufferAttribute(color, 3));
  return geo;
}

// At this range the bells merge into one plume. A strip in the plane
// containing the thrust axis and facing the viewer retains the recorded
// orientation. The kilometre-scale DriveJet is drawn separately as usual.
function engineStrip(ud) {
  const material = new THREE.ShaderMaterial({
    uniforms: { uLength: { value: 0 }, uWidth: { value: ud.driveRadius }, uGain: { value: 0 } },
    vertexShader: /* glsl */`
      #include <common>
      #include <logdepthbuf_pars_vertex>
      uniform float uLength, uWidth;
      varying vec2 vJet;
      void main() {
        vec3 eye = -modelViewMatrix[3].xyz;
        vec3 axis = modelViewMatrix[2].xyz;
        vec3 side = cross(eye, axis);
        float len = length(side);
        side = len > 1e-8 ? side / len : vec3(1., 0., 0.);
        float x = uv.x;
        float y = uv.y * 2. - 1.;
        vec3 p = -eye - axis * (x * uLength) + side * y * (uWidth * length(axis) * 2.2);
        vJet = vec2(x, y);
        gl_Position = projectionMatrix * vec4(p, 1.);
        #include <logdepthbuf_vertex>
      }`,
    fragmentShader: /* glsl */`
      #include <common>
      #include <logdepthbuf_pars_fragment>
      uniform float uGain;
      varying vec2 vJet;
      void main() {
        #include <logdepthbuf_fragment>
        // the torch's own palette and falloff (render/Torch.js), its shock
        // train a last faint beading before the hull is lost to the distance
        float x = vJet.x, d = vJet.y * vJet.y;
        float beads = 1. + .55 * cos(119. * x - 3.9) * exp(-8. * x);
        vec3 core = vec3(3.6, 4., 4.3) * beads * exp(-20. * d - 11. * x);
        vec3 sheath = vec3(.08, .5, 1.7) * exp(-6. * d - 4.6 * x);
        vec3 edge = vec3(.12, .06, .4) * exp(-2.6 * d - 3.2 * x);
        gl_FragColor = vec4((core + sheath + edge * (1. - d)) * (1. - x) * uGain, 1.);
      }`,
    side: THREE.DoubleSide, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending
  });
  material.forceSinglePass = true;
  const strip = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), material);
  strip.geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 0, -ud.plumeLength / 2), ud.plumeLength);
  strip.position.z = -ud.size.length * NOZZLE_AFT;
  strip.renderOrder = 20;
  return strip;
}

export class FleetHulls {
  constructor(scene) {
    this.scene = scene;
    this.geometry = new Map();
    this.swapped = [];
  }

  _build(ship) {
    const ud = ship.userData;
    const key = ud.shipType + '/' + ud.faction;
    if (!this.geometry.has(key)) this.geometry.set(key, fleetGeometry(ud.parts, ud.size, ud.faction));
    const mesh = new THREE.Mesh(this.geometry.get(key), new THREE.MeshLambertMaterial({
      vertexColors: true, emissive: ud.faction === 'beta' ? 0x432016 : 0x132b47
    }));
    mesh.name = 'fleetHull';
    mesh.add(engineStrip(ud));
    this.scene.add(mesh);
    return mesh;
  }

  // Swap only during the draw. Simulation, tracks, rig pose, picking and
  // the damage timeline always see the same ship group and visibility.
  begin(ships, camera, height, threshold) {
    const focal = height / (2 * Math.tan(camera.fov * Math.PI / 360));
    camera.updateMatrixWorld();
    for (const ship of ships.values()) {
      if (!ship.visible) continue;
      const ud = ship.userData;
      const depth = -eye.copy(ship.position).applyMatrix4(camera.matrixWorldInverse).z;
      if (depth * threshold <= ud.drawn.length * focal) {
        if (ud.barrelModels) {
          const pixelsPerUnit = focal * ship.scale.x / Math.max(camera.near, depth);
          for (const barrel of ud.barrelModels) barrelDetail(barrel, pixelsPerUnit);
        }
        continue;
      }
      const mesh = ud.fleetHull ??= this._build(ship);
      mesh.position.copy(ship.position);
      mesh.quaternion.copy(ship.quaternion);
      mesh.scale.copy(ship.scale);
      mesh.material.color.setScalar(0.42 + 0.58 * ud.hullFraction);
      mesh.material.emissiveIntensity = ud.dyingNow ? 0.12 : 0.85;
      const strip = mesh.children[0];
      const throttle = ud.plumeThrottle;
      strip.visible = throttle >= 0.015 && ud.torches.some(t => t.group.visible);
      if (strip.visible) {
        const u = strip.material.uniforms;
        u.uLength.value = ud.plumeLength * 0.62 * plumeShape(throttle).length;
        u.uGain.value = Math.sqrt(throttle);
      }
      mesh.visible = true;
      ship.visible = false;
      this.swapped.push(ship);
    }
  }

  end() {
    for (const ship of this.swapped) {
      ship.visible = true;
      ship.userData.fleetHull.visible = false;
    }
    this.swapped.length = 0;
  }
}

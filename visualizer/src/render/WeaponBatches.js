import * as THREE from 'three';
import { uploadPrefix } from './DynamicBuffer.js';
import { Ribbon } from './Trails.js';
import { ENGINE } from './TorpedoRcs.js';
import { plumeVertex, plumeFragment, PLUME_STEPS } from './MotorPlume.js';
import {
  RIBBON_NEAR_K, SIDE_MARGIN, ribbonVertex, ribbonFragment, flashVertex, flashFragment, markerVertex, markerFragment
} from './WeaponShaders.js';
import { shardTexture } from './DamageLook.js';
import { torpedoGeometry, farTorpedoGeometry, bellGeometry, shadeBody, shadeBell, MARKS } from './TorpedoModel.js';

export { RIBBON_NEAR_K };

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

/**
 * JS mirror of the vertex shader's side clip of a beam, for tests: clip-space
 * ends ({x,y,w}) and the run [u0, u1] the near clip left. Null when nothing of
 * it can be in the picture.
 */
export function sideClip(from, to, u0 = 0, u1 = 1) {
  const sides = p => [p.x, -p.x, p.y, -p.y].map(v => SIDE_MARGIN * p.w + v);
  const a = sides(from), b = sides(to);
  for (let i = 0; i < 4; i++) {
    if (a[i] < 0 && b[i] < 0) return null;
    if (a[i] < 0) u0 = Math.max(u0, a[i] / (a[i] - b[i]));
    else if (b[i] < 0) u1 = Math.min(u1, a[i] / (a[i] - b[i]));
  }
  return u1 > u0 ? { u0, u1 } : null;
}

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
    // (WebGL 1 only: the bolts measure their slope on screen)
    this.material.extensions.derivatives = true;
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
    this.material.uniforms.uSteps = { value: PLUME_STEPS[2] };
    this.material.uniforms.uShards = { value: shardTexture() };
  }

  /** Quality.plumeDetail: samples per ray. A uniform, so a tier change compiles nothing. */
  setDetail(level) { this.material.uniforms.uSteps.value = PLUME_STEPS[level] ?? PLUME_STEPS[2]; }

  primitive() {
    const sides = 16, radius = 1 / Math.cos(Math.PI / sides);
    return new THREE.CylinderGeometry(radius, radius, 1, sides)
      .translate(0, 0.5, 0).rotateX(Math.PI / 2);
  }

  /** `gain` below 0: the same fan of cold gas, a leak in sunlight. */
  add(from, axis, length, neck, radius, gain, seed) {
    if (!(length > 0 && neck > 0) || !gain) return;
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
    this.material.uniforms.uShards = { value: shardTexture() };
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

const NEG_Z = new THREE.Vector3(0, 0, -1);
const UNIT = new THREE.Vector3(1, 1, 1);
const GONE = new THREE.Vector3(0, 0, 0);

/**
 * Launched units: body + gimballed bell instanced for the ones that resolve,
 * and one far mesh (TorpedoModel.farTorpedoGeometry) for those a few pixels
 * long. Three draws at most, whatever flies.
 */
export class TorpedoBodies {
  constructor(scene, capacity = 64) {
    this.scene = scene;
    this.geometry = torpedoGeometry(capacity);
    this.bellGeometry = bellGeometry(capacity);
    this.material = new THREE.MeshStandardMaterial({ vertexColors: true, metalness: 0.78, roughness: 0.34 });
    this.material.onBeforeCompile = shadeBody;
    this.material.extensions = { derivatives: true };
    // One untransformed copy for placing decals on the rendered surface.
    this.skin = new THREE.Mesh(this.geometry, this.material);
    this.ray = new THREE.Raycaster();
    this.hits = [];
    this.bellMaterial = new THREE.MeshStandardMaterial({
      vertexColors: true, metalness: 0.6, roughness: 0.45, side: THREE.DoubleSide
    });
    this.bellMaterial.onBeforeCompile = shadeBell;
    this.capacity = capacity;
    this.farCapacity = capacity;
    this.farGeometry = farTorpedoGeometry(capacity);
    this.mesh = this.instanced(this.geometry, this.material, capacity);
    this.bell = this.instanced(this.bellGeometry, this.bellMaterial, capacity);
    this.far = this.instanced(this.farGeometry, this.material, capacity);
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

  begin() { this.mesh.count = 0; this.bell.count = 0; this.far.count = 0; }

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
    const { aMark0: a, aMark1: b } = this.geometry.attributes;
    const slot = a.getW(i) <= b.getW(i) ? a : b;
    if (slot.getW(i) < heat) slot.setXYZW(i, out.x, out.y, out.z, heat);
    return true;
  }

  /** Recorded hot patches of body i (TorpedoBody.patchesAt). */
  patches(i, list) {
    for (let k = 0; k < list.length; k++) {
      const p = list[k];
      this.geometry.attributes[MARKS[k]].setXYZW(i, 100 + p.code, p.kelvin, p.state, p.radius);
    }
  }

  /** A bigger copy of an instanced geometry with this frame's instance data kept. */
  regrow(build, old, names, capacity) {
    const next = build(capacity);
    for (const name of names) next.attributes[name].array.set(old.attributes[name].array);
    old.dispose();
    return next;
  }

  /**
   * One torpedo: body pose (position + orientation quaternion, +Z nose) and
   * the gimbal deflection as body-local x/y components of the bell tilt
   * (radians; the bell exit swings toward that side). `scale` is the draw
   * scale (scene km per kit unit, render/Scale.js): the body is modelled
   * in kit units like the hulls. `side` 1 alpha / 2 beta picks the livery,
   * `lamp` drives the running lights (-1: dead electronics), `glow` the light of its own torch.
   * `half` 1 draws only the front half of a round that broke up, 2 the rear one with the bell.
   */
  add(position, quaternion, tiltX = 0, tiltY = 0, scale = 1, heat = 0, aperture = 0, side = 1, lamp = 0, glow = 0, half = 0) {
    if (this.mesh.count === this.capacity) {
      this.capacity *= 2;
      this.skin.geometry = this.geometry = this.regrow(torpedoGeometry, this.geometry, [...MARKS, 'aUnit'], this.capacity);
      this.mesh = this.instanced(this.geometry, this.material, this.capacity, this.mesh);
      this.bellGeometry = this.regrow(bellGeometry, this.bellGeometry, ['aBellState'], this.capacity);
      this.bell = this.instanced(this.bellGeometry, this.bellMaterial, this.capacity, this.bell);
    }
    this.pose.compose(position, quaternion, scale === 1 ? UNIT : this.s.setScalar(scale));
    const i = this.mesh.count++;
    this.mesh.setMatrixAt(i, this.pose);
    for (const name of MARKS) this.geometry.attributes[name].setXYZW(i, 0, 0, 0, 0);
    this.geometry.attributes.aUnit.setXYZ(i, side + 4 * half, lamp, glow);
    const angle = Math.hypot(tiltX, tiltY);
    if (angle > 1e-6) {
      const k = Math.sin(angle) / angle;
      this.tilt.setFromUnitVectors(NEG_Z, this.v.set(tiltX * k, tiltY * k, -Math.cos(angle)));
    } else {
      this.tilt.identity();
    }
    this.local.compose(this.pivot, this.tilt, half === 1 ? GONE : UNIT).premultiply(this.pose);
    this.bell.setMatrixAt(i, this.local);
    this.bellGeometry.attributes.aBellState.setXY(i, heat, aperture);
    this.bell.count = this.mesh.count;
    return i;
  }

  /** The same unit when it is only a few pixels long: one small mesh, no gimbal. */
  addFar(position, quaternion, scale = 1, side = 1, glow = 0, half = 0) {
    if (this.far.count === this.farCapacity) {
      this.farCapacity *= 2;
      this.farGeometry = this.regrow(farTorpedoGeometry, this.farGeometry, ['aUnit'], this.farCapacity);
      this.far = this.instanced(this.farGeometry, this.material, this.farCapacity, this.far);
    }
    this.pose.compose(position, quaternion, this.s.setScalar(scale));
    const i = this.far.count++;
    this.far.setMatrixAt(i, this.pose);
    this.farGeometry.attributes.aUnit.setXYZ(i, side + 4 * half, 0, glow);
  }

  end() {
    const n = this.mesh.count, far = this.far.count;
    this.mesh.visible = this.bell.visible = n > 0;
    this.far.visible = far > 0;
    if (far) {
      uploadPrefix(this.far.instanceMatrix, far);
      uploadPrefix(this.farGeometry.attributes.aUnit, far);
    }
    if (!n) return;
    for (const name of MARKS) uploadPrefix(this.geometry.attributes[name], n);
    uploadPrefix(this.geometry.attributes.aUnit, n);
    uploadPrefix(this.bellGeometry.attributes.aBellState, n);
    uploadPrefix(this.mesh.instanceMatrix, n);
    uploadPrefix(this.bell.instanceMatrix, n);
  }

  dispose() {
    for (const m of [this.mesh, this.bell, this.far]) { m.removeFromParent(); m.dispose(); }
    this.geometry.dispose(); this.bellGeometry.dispose(); this.farGeometry.dispose();
    this.material.dispose(); this.bellMaterial.dispose();
  }
}

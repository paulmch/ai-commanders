import * as THREE from 'three';
import * as BufferGeometryUtils from 'three/addons/utils/BufferGeometryUtils.js';

/**
 * One draw call per material for a whole ship.
 *
 * Every turret, mantlet and point-defence ball is its own group (HullRigs
 * turns them), so a battleship close-up took five draws per material and a
 * dreadnought over a hundred, twice with the shadow pass. On a phone each of
 * those costs more than the triangles in it. Here all parts that share a
 * material are merged once, and every vertex carries the number of the part
 * it moves with. The parts' poses travel in one small texture per ship,
 * uploaded only on frames where something moved.
 *
 * It rides on three's skinning (one bone per vertex, full weight), so the
 * shadow and depth passes work without a word. The stock chunks blend four
 * bones, sixteen texture reads per vertex; nothing else in the viewer is
 * skinned, so they are replaced by the one-bone form.
 *
 * The source meshes stay in the ship's tree, hidden: raycasts, the wreck
 * break-up, the heat overlay and the track ghosts all still find the real
 * parts, and their arrays are views into the merged ones, not copies.
 */
THREE.ShaderChunk.skinbase_vertex = /* glsl */`
#ifdef USE_SKINNING
  mat4 rigMatrix = getBoneMatrix(skinIndex.x);
#endif`;
THREE.ShaderChunk.skinnormal_vertex = /* glsl */`
#ifdef USE_SKINNING
  objectNormal = mat3(rigMatrix) * objectNormal;
  #ifdef USE_TANGENT
    objectTangent = mat3(rigMatrix) * objectTangent;
  #endif
#endif`;
THREE.ShaderChunk.skinning_vertex = /* glsl */`
#ifdef USE_SKINNING
  transformed = (rigMatrix * vec4(transformed, 1.0)).xyz;
#endif`;

const HIDDEN = new THREE.Matrix4().makeScale(0, 0, 0);
const _m = new THREE.Matrix4();
const noRaycast = () => {};

/** Part poses relative to the ship (double precision, so a hull 500 km out doesn't tremble). */
class RigSkeleton extends THREE.Skeleton {
  constructor(root, parts) {
    super(parts.map(() => new THREE.Bone()));
    this.root = root;
    this.parts = parts;
    this.home = parts.map(p => p.material);
    this.computeBoneTexture();
    this.last = new Float32Array(this.boneMatrices.length).fill(NaN);
  }

  update() {
    const { parts, root, boneMatrices, last } = this;
    for (let i = 0; i < parts.length; i++) {
      let o = parts[i], shown = true;
      _m.copy(o.matrix);
      // a part given another material (a holed radiator) draws itself again
      if (o.material !== this.home[i]) { HIDDEN.toArray(boneMatrices, i * 16); continue; }
      for (o = o.parent; o && o !== root; o = o.parent) {
        shown &&= o.visible;
        _m.premultiply(o.matrix);
      }
      (shown && o ? _m : HIDDEN).toArray(boneMatrices, i * 16);
      // The bottom row of an affine matrix is free: one number per part for
      // its shader (a barrel's coil charge), read as rigMatrix[0][3]
      const value = parts[i].userData.rigValue;
      if (value) boneMatrices[i * 16 + 3] = value();
    }
    let moved = false;
    for (let i = 0; i < parts.length * 16 && !moved; i++) moved = boneMatrices[i] !== last[i];
    if (!moved) return;
    last.set(boneMatrices);
    this.boneTexture.needsUpdate = true;
  }
}

/**
 * Before the draw: parts that wear their own material leave the batch, and
 * come back with the shared one (repaired by a seek).
 */
export function syncRigidBatch(ship) {
  const sk = ship.userData.rigidBatch?.skeleton;
  if (!sk) return;
  for (let i = 0; i < sk.parts.length; i++) sk.parts[i].visible = sk.parts[i].material !== sk.home[i];
}

const batchable = (o) => {
  const m = o.material;
  return o.isMesh && !o.isInstancedMesh && !o.isSkinnedMesh && o.visible && !o.userData.ownDraw &&
    !Array.isArray(m) && m?.isMeshStandardMaterial && !m.transparent && !o.morphTargetInfluences && !o.children.length;
};

const layout = (g) => Object.keys(g.attributes).sort()
  .map(k => k + g.attributes[k].itemSize + g.attributes[k].array.constructor.name).join() + (g.index ? '#' : '');

/** Point `attribute.array` (and any part sharing its buffer) at the merged copy. */
function adopt(views, from, to, offset) {
  views.set(from.buffer, { from, to, offset });
}

/**
 * Merge the rigid parts of a freshly built ship. Returns the batch (with
 * `dispose`), also kept on `ship.userData.rigidBatch`.
 */
export function batchRigidParts(ship) {
  ship.updateMatrixWorld(true);
  const groups = new Map();
  ship.traverse((o) => {
    if (o === ship || !batchable(o)) return;
    const key = o.material.uuid + layout(o.geometry);
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(o);
  });
  const parts = [], jobs = [];
  for (const sources of groups.values()) {
    if (sources.length < 2) continue;          // already one draw
    jobs.push({ sources, first: parts.length });
    parts.push(...sources);
  }
  if (!jobs.length) return null;
  const skeleton = new RigSkeleton(ship, parts);
  const sphere = new THREE.Box3().setFromObject(ship).getBoundingSphere(new THREE.Sphere());
  sphere.applyMatrix4(_m.copy(ship.matrixWorld).invert());
  sphere.radius *= 1.25;                       // barrels swing outside the rest pose
  const views = new Map(), meshes = [];
  for (const { sources, first } of jobs) {
    const geometry = BufferGeometryUtils.mergeGeometries(sources.map(s => s.geometry), false);
    if (!geometry) continue;
    const bone = new Uint8Array(geometry.attributes.position.count);
    let v = 0;
    sources.forEach((s, i) => {
      const n = s.geometry.attributes.position.count;
      bone.fill(first + i, v, v + n);
      for (const [name, attr] of Object.entries(s.geometry.attributes)) {
        const merged = geometry.attributes[name];
        const start = v * attr.itemSize;
        // shared geometry (twin turrets) keeps its first view
        if (!attr.isInterleavedBufferAttribute && !views.has(attr.array.buffer)) {
          adopt(views, attr.array, merged.array, start);
        }
      }
      v += n;
    });
    // Uint8 as a plain float attribute: skinIndex.x is the part number
    geometry.setAttribute('skinIndex', new THREE.BufferAttribute(bone, 1));
    const { material, name, castShadow, receiveShadow, renderOrder } = sources[0];
    const mesh = new THREE.SkinnedMesh(geometry, material);
    mesh.bindMode = 'detached';
    mesh.bind(skeleton, new THREE.Matrix4());
    mesh.boundingSphere = sphere;
    geometry.boundingSphere = sphere;
    Object.assign(mesh, { name: name + '_batch', castShadow, receiveShadow, renderOrder, raycast: noRaycast });
    mesh.userData.damageFx = true;             // the real plating is in the source meshes
    mesh.userData.rigidBatch = true;
    ship.add(mesh);
    meshes.push(mesh);
    for (const s of sources) s.visible = false;
  }
  // The parts now read from the merged arrays; the originals can go.
  const relink = (g) => {
    for (const attr of Object.values(g.attributes)) {
      const w = views.get(attr.array?.buffer);
      if (!w || attr.array.buffer === w.to.buffer) continue;
      const at = w.offset + (attr.array.byteOffset - w.from.byteOffset) / attr.array.BYTES_PER_ELEMENT;
      if (at < w.offset || at + attr.array.length > w.offset + w.from.length) continue;
      attr.array = w.to.subarray(at, at + attr.array.length);
    }
  };
  for (const s of parts) relink(s.geometry);
  for (const p of ship.userData.parts || []) relink(p.geom);
  const batch = { meshes, skeleton, parts, dispose() { skeleton.dispose(); for (const m of meshes) m.geometry.dispose(); } };
  ship.userData.rigidBatch = batch;
  return batch;
}

import * as THREE from 'three';

/** Longest gap (kit units) between contact points along an edge. */
const CONTACT_STEP = 0.05;

// The same hull can receive a volley in one frame. Share the unduplicated
// contact points of the rendered penetrator, thrusters and bell across rounds.
function torpedoSkin(bodies) {
  if (bodies.contactSkin) return bodies.contactSkin;
  const seen = new Set(), cells = new Map();
  let radius = 0, half = 0;
  const p = new THREE.Vector3(), q = new THREE.Vector3();
  for (const [mesh, dz] of [[bodies.geometry, 0], [bodies.bellGeometry, bodies.pivot.z]]) {
    const pos = mesh.getAttribute('position');
    const add = (x, y, z) => {
      // The non-indexed triangles repeat each vertex. Pack three coordinates
      // rounded to 0.0001 kit units into an exact integer for deduplication.
      const key = (Math.round(x * 1e4) * 1e4 + Math.round(y * 1e4)) * 1e5 + Math.round(z * 1e4);
      if (seen.has(key)) return;
      seen.add(key);
      // Partition the casing into short axial slices and quadrants. A
      // triangle landing near the seeker can skip the whole aft section.
      const bin = Math.floor(z * 10) * 4 + (x > 0 ? 2 : 0) + (y > 0 ? 1 : 0);
      if (!cells.has(bin)) cells.set(bin, []);
      cells.get(bin).push(x, y, z);
      radius = Math.max(radius, Math.hypot(x, y));
      half = Math.max(half, Math.abs(z));
    };
    // The tank walls are single long quads: points along their edges stand
    // in for the vertices they do not have, or a strut would pass between.
    for (let i = 0; i < pos.count; i++) {
      p.fromBufferAttribute(pos, i);
      q.fromBufferAttribute(pos, i % 3 === 2 ? i - 2 : i + 1);
      const steps = Math.ceil(p.distanceTo(q) / CONTACT_STEP);
      for (let s = 0; s < steps; s++) {
        const f = s / steps;
        add(p.x + (q.x - p.x) * f, p.y + (q.y - p.y) * f, p.z + (q.z - p.z) * f + dz);
      }
    }
  }
  const groups = [];
  for (const cell of cells.values()) {
    const box = new THREE.Box3().setFromArray(cell);
    const center = box.getCenter(new THREE.Vector3()), h = box.max.sub(center);
    const span = v => Math.abs(v.x) * h.x + Math.abs(v.y) * h.y + Math.abs(v.z) * h.z;
    groups.push({ points: new Float32Array(cell), center, span });
  }
  bodies.contactSkin = { groups, radius, half };
  return bodies.contactSkin;
}

/**
 * Sweep the mesh vertices parallel to the incoming ray, retaining the
 * first point to meet plating. Work in the torpedo's frame at contact:
 * the hull translates along -d and all points share the same ray direction.
 * One set of barycentric tests per nearby triangle, once per impact. Of a
 * round that broke up only what lies ahead of `aft` (model z) is left.
 */
export function torpedoEntry(parts, bodies, entry, direction, rotation, scale, aft = -Infinity) {
  const { groups, radius, half } = torpedoSkin(bodies);
  const inverse = rotation.clone().invert();
  const d = direction.clone().applyQuaternion(inverse);
  // A cylinder enclosing the torpedo bounds its projection onto any axis.
  const extent = n => radius * Math.hypot(n.x, n.y) + half * Math.abs(n.z);
  const pad = new THREE.Vector3(0, 0, half).applyQuaternion(rotation);
  pad.set(Math.abs(pad.x), Math.abs(pad.y), Math.abs(pad.z)).addScalar(radius).multiplyScalar(scale);
  const box = new THREE.Box3();
  const ray = new THREE.Ray(entry.p, direction.clone().negate());
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
  const n = new THREE.Vector3(), u = new THREE.Vector3(), v = new THREE.Vector3(), w = new THREE.Vector3();
  const point = new THREE.Vector3(), normal = new THREE.Vector3();
  let first = 0;
  for (const { geom } of parts) {
    if (!ray.intersectsBox(box.copy(geom.boundingBox).expandByVector(pad))) continue;
    const pos = geom.attributes.position, index = geom.index;
    const count = index ? index.count : pos.count;
    const local = (out, i) => out.fromBufferAttribute(pos, index ? index.getX(i) : i)
      .sub(entry.p).applyQuaternion(inverse).multiplyScalar(1 / scale);
    for (let i = 0; i < count; i += 3) {
      local(a, i);
      local(b, i + 1).sub(a);
      local(c, i + 2).sub(a);
      n.crossVectors(b, c);
      const det = n.dot(d);
      if (Math.abs(det) < 1e-12) continue;
      n.multiplyScalar(1 / det);
      const plane = n.dot(a);
      if (plane - extent(n) >= first) continue;
      // u and v are affine coordinates on the triangle projected along d.
      // Reject a face if the entire torpedo lies outside any of its edges.
      u.crossVectors(c, d).multiplyScalar(1 / det);
      v.crossVectors(d, b).multiplyScalar(1 / det);
      w.addVectors(u, v);
      const u0 = u.dot(a), v0 = v.dot(a);
      if (extent(u) < u0 || extent(v) < v0 || extent(w) < -1 - u0 - v0) continue;
      for (const { points, center, span } of groups) {
        if (plane - n.dot(center) - span(n) >= first
          || u.dot(center) + span(u) < u0 || v.dot(center) + span(v) < v0
          || w.dot(center) - span(w) > 1 + u0 + v0) continue;
        for (let j = 0; j < points.length; j += 3) {
          const x = points[j], y = points[j + 1], z = points[j + 2];
          if (z < aft) continue;
          const travel = plane - (n.x * x + n.y * y + n.z * z);
          if (travel >= first) continue;
          const s = u.x * x + u.y * y + u.z * z - u0;
          if (s < 0 || s > 1) continue;
          const t = v.x * x + v.y * y + v.z * z - v0;
          if (t < 0 || s + t > 1) continue;
          first = travel;
          point.set(x, y, z);
          normal.copy(n);
        }
      }
    }
  }
  if (first === 0) return entry;
  point.applyQuaternion(rotation).multiplyScalar(scale);
  return {
    p: entry.p.clone().add(point).addScaledVector(direction, first * scale),
    n: normal.normalize().negate().applyQuaternion(rotation),
    bodyOffset: point.negate()
  };
}

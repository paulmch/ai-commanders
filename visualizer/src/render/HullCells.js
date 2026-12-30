/**
 * The drawn plating as small cells (pure geometry, no renderer).
 *
 * Battle damage is shaded on a skin laid over the hull. The skin follows the
 * hull kit's own triangles, cut into pieces small enough that each has only a
 * few wounds near it: every point of the plating is drawn once, however many
 * hits lie on top of each other, and all of them can be merged into one
 * eroded surface there (render/Craters.js).
 *
 * Triangles are cut by halving their longest edge until all are short enough,
 * so two that share an edge cut it at the same points and the skin has no
 * cracks. Only the halves a wound comes near are cut further. What has been
 * cut is kept.
 */

/** Longest edge of a cell in hull widths. */
export const CELL_EDGE = 0.085;
/** Facets turned further away from a wound's normal than this take no part (cosine). */
export const FACING_MIN = 0.06;

export class HullCells {
  /**
   * @param {Array} parts  hull kit parts ({geom}, ship-local triangles)
   * @param {number} W     hull width (kit units)
   */
  constructor(parts, W) {
    this.parts = parts || [];
    this.edge = W * CELL_EDGE;
    this.count = 0;
    this.pos = [];        // 9 per cell
    this.nor = [];        // 3 per cell: facet normal
    this.part = [];       // which of `parts` it was cut from, -1: a patch
    this.cut = new Map(); // triangle key -> root of its halves (a node, see _node)
  }

  /** A piece of a triangle: corners, centre and radius, and once needed its cell id or its two halves. */
  _node(a, b, c) {
    const x = (a[0] + b[0] + c[0]) / 3, y = (a[1] + b[1] + c[1]) / 3, z = (a[2] + b[2] + c[2]) / 3;
    let r2 = 0;
    for (const p of [a, b, c]) r2 = Math.max(r2, (p[0] - x) ** 2 + (p[1] - y) ** 2 + (p[2] - z) ** 2);
    return { a, b, c, x, y, z, r: Math.sqrt(r2), id: -1, halves: null };
  }

  _emit(node, n, part) {
    this.part.push(part);
    this.pos.push(...node.a, ...node.b, ...node.c);
    this.nor.push(...n);
    return node.id = this.count++;
  }

  /** The two halves of a piece, or null when it is small enough to be a cell. */
  _halve(node) {
    if (node.halves) return node.halves;
    const d = (p, q) => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2;
    let { a: p, b: q, c: r } = node;
    const pq = d(p, q), qr = d(q, r), rp = d(r, p), most = Math.max(pq, qr, rp);
    if (most <= this.edge * this.edge) return null;
    // turn the longest edge to the front, keeping the winding
    if (most === qr) [p, q, r] = [q, r, p]; else if (most === rp) [p, q, r] = [r, p, q];
    const h = [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2];
    return node.halves = [this._node(p, h, r), this._node(h, q, r)];
  }

  /** A free patch (hits on fittings that are not part of the hull kit): a square of half-size `r`. */
  patch(center, frame, r) {
    const { T, B, N } = frame, c = [center.x, center.y, center.z];
    const at = (u, v) => [0, 1, 2].map(k => c[k] + (T[k] * u + B[k] * v) * r);
    const key = [...c, ...N, r].map(x => x.toFixed(4)).join();
    let ids = this.cut.get(key);
    if (!ids) {
      ids = [[at(-1, -1), at(1, -1), at(1, 1)], [at(-1, -1), at(1, 1), at(-1, 1)]].map(t => this._emit(this._node(...t), N, -1));
      this.cut.set(key, ids);
    }
    return ids;
  }

  /**
   * Cells within a wound's reach.
   * @param {{x,y,z}} center  on the plating
   * @param {{T,B,N}} frame   decal frame, T along the round's travel
   * @param {number} reach    radius across the travel (kit units)
   * @param {number} stretch  and how much longer it is along it
   * @returns {{ids: number[], near: number[]}} cell ids and the distance of
   *   their closest point from the wound, in the wound's own (squashed) measure
   */
  touch(center, frame, reach, stretch = 1) {
    const { T, B, N } = frame, cx = center.x, cy = center.y, cz = center.z;
    const far = reach * stretch;
    const ids = [], near = [];
    const half = [0, 1, 2].map(k => Math.abs(T[k]) * far + (Math.abs(B[k]) + Math.abs(N[k])) * reach);
    const x0 = cx - half[0], x1 = cx + half[0], y0 = cy - half[1], y1 = cy + half[1], z0 = cz - half[2], z1 = cz + half[2];
    for (let pi = 0; pi < this.parts.length; pi++) {
      const geom = this.parts[pi].geom, attr = geom?.attributes?.position;
      if (!attr) continue;
      const bb = geom.boundingBox;
      if (bb && (bb.max.x < x0 || bb.min.x > x1 || bb.max.y < y0 || bb.min.y > y1 || bb.max.z < z0 || bb.min.z > z1)) continue;
      const p = attr.array, idx = geom.index?.array;
      const tris = Math.floor((idx ? idx.length : attr.count) / 3);
      for (let ti = 0; ti < tris; ti++) {
        const a = (idx ? idx[ti * 3] : ti * 3) * 3, b = (idx ? idx[ti * 3 + 1] : ti * 3 + 1) * 3, c = (idx ? idx[ti * 3 + 2] : ti * 3 + 2) * 3;
        if (Math.max(p[a], p[b], p[c]) < x0 || Math.min(p[a], p[b], p[c]) > x1 ||
            Math.max(p[a + 1], p[b + 1], p[c + 1]) < y0 || Math.min(p[a + 1], p[b + 1], p[c + 1]) > y1 ||
            Math.max(p[a + 2], p[b + 2], p[c + 2]) < z0 || Math.min(p[a + 2], p[b + 2], p[c + 2]) > z1) continue;
        const ex = p[b] - p[a], ey = p[b + 1] - p[a + 1], ez = p[b + 2] - p[a + 2];
        const fx = p[c] - p[a], fy = p[c + 1] - p[a + 1], fz = p[c + 2] - p[a + 2];
        let nx = ey * fz - ez * fy, ny = ez * fx - ex * fz, nz = ex * fy - ey * fx;
        const nl = Math.hypot(nx, ny, nz);
        if (nl < 1e-10) continue;
        nx /= nl; ny /= nl; nz /= nl;
        if (nx * N[0] + ny * N[1] + nz * N[2] < FACING_MIN) continue;
        const key = pi * 1048576 + ti;
        let root = this.cut.get(key);
        if (!root) this.cut.set(key, root = this._node([p[a], p[a + 1], p[a + 2]], [p[b], p[b + 1], p[b + 2]], [p[c], p[c + 1], p[c + 2]]));
        const todo = [root];
        while (todo.length) {
          const node = todo.pop(), rad = node.r;
          const dx = node.x - cx, dy = node.y - cy, dz = node.z - cz;
          const u = Math.max(0, Math.abs(dx * T[0] + dy * T[1] + dz * T[2]) - rad) / stretch;
          const v = Math.max(0, Math.abs(dx * B[0] + dy * B[1] + dz * B[2]) - rad);
          const h = Math.max(0, Math.abs(dx * N[0] + dy * N[1] + dz * N[2]) - rad);
          const r = Math.hypot(u, v) + 0.9 * h;      // (Craters.js: the way down counts)
          if (r >= reach) continue;
          const halves = node.id < 0 && this._halve(node);
          if (halves) { todo.push(halves[1], halves[0]); continue; }
          if (node.id < 0) this._emit(node, [nx, ny, nz], pi);
          ids.push(node.id); near.push(r);
        }
      }
    }
    return { ids, near };
  }
}

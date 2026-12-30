import * as THREE from 'three';
import { SUN_INTENSITY } from './Environment.js';
import { HEAT_GLSL, damageClock, shardTexture } from './DamageLook.js';

/**
 * The ends of a hull that broke apart.
 *
 * The hull kit is closed boxes, so a section made of whole ones ends in neat
 * plated walls. Here the plating itself is cut along a ragged surface
 * (`tearLine`), and what the cut opened is closed again by one mesh per
 * section (`tornEnds`):
 *   - the cut face of every box: a rim of armour as thick as it is, and
 *     inside it the ship. The rooms behind the face are not geometry: the
 *     shader follows the eye ray from deck to deck and wall to wall (the
 *     idea of the view through a breach, render/Craters.js), so a face of a
 *     dozen triangles shows real depth for one draw call
 *   - the decks, frames and pipes that stick out of the tear, as geometry,
 *     on the very levels the shader draws
 *
 * A deck is the same few metres high on every hull (one kit unit is about
 * 16 m whatever the class), so the end of a corvette shows a handful of
 * decks and that of a dreadnought a cliff of them.
 */

/** Deck height of a hull `W` kit units wide: a little generous on the big ones, or they would be hatching. */
export function deckPitch(W) { return 0.24 * Math.pow(Math.max(W, 0.2) / 1.76, 0.35); }
/** How far the tear strays from its plane, in hull widths. */
export const RAGGED = 0.16;

const hash = (a, b, c = 0) => {
  const x = Math.sin(a * 12.9898 + b * 78.233 + c * 37.719) * 43758.5453;
  return x - Math.floor(x);
};

/** Where along the ship (z) the hull tore, over its cross-section. */
export function tearLine(at, W, seed) {
  const p = [1, 2, 3, 4].map(k => 6.2832 * hash(seed, k)), lean = [hash(seed, 5) - 0.5, hash(seed, 6) - 0.5];
  return (x, y) => {
    const u = x / W, v = y / W;
    const wave = 0.30 * Math.sin(3.7 * u + p[0]) + 0.26 * Math.cos(4.9 * v + p[1]) + 0.20 * Math.sin(9.1 * u - 7.3 * v + p[2]);
    // teeth: plates and frames let go one by one
    const gx = u * 13 + 40, gy = v * 13 + 40, ix = Math.floor(gx), iy = Math.floor(gy), fx = gx - ix, fy = gy - iy;
    const h = (i, j) => hash(ix + i, iy + j, seed);
    const tooth = (h(0, 0) * (1 - fx) + h(1, 0) * fx) * (1 - fy) + (h(0, 1) * (1 - fx) + h(1, 1) * fx) * fy - 0.5;
    return at + RAGGED * W * Math.max(-1, Math.min(1, wave + 0.42 * (lean[0] * u + lean[1] * v) + 0.60 * tooth));
  };
}

// ---------------------------------------------------------------------------
// Cutting triangles
// ---------------------------------------------------------------------------
/** Split a convex polygon (vertices as flat arrays) by the signed value `f(vertex)`: [f <= 0, f >= 0]. */
export function splitPolygon(poly, f) {
  const below = [], above = [], d = poly.map(f);
  for (let k = 0; k < poly.length; k++) {
    const n = (k + 1) % poly.length, a = poly[k], da = d[k], db = d[n];
    if (da <= 0) below.push(a);
    if (da >= 0) above.push(a);
    if (da * db < 0) {
      const t = da / (da - db), b = poly[n], m = a.map((v, c) => v + (b[c] - v) * t);
      m.cut = true;
      below.push(m); above.push(m);
    }
  }
  return [below, above];
}

/**
 * Triangle soup of a geometry. A cut touches few of its triangles, so only
 * those are read out as flat vertex arrays (`vertex`); `build` takes a list of
 * such arrays and, for everything left as it was, plain vertex numbers.
 */
export function soupOf(geometry) {
  const names = Object.keys(geometry.attributes), src = names.map(k => geometry.attributes[k]), sizes = src.map(a => a.itemSize);
  const start = names.map((_, k) => sizes.slice(0, k).reduce((a, b) => a + b, 0)), arrays = src.map(a => a.array);
  const index = geometry.index?.array, p = geometry.attributes.position.array;
  const at = (i) => index ? index[i] : i;
  return {
    count: index ? index.length : geometry.attributes.position.count, position: start[names.indexOf('position')], normal: start[names.indexOf('normal')],
    /** One coordinate of corner `i`, without reading the rest. */
    coord: (i, c) => p[at(i) * 3 + c],
    vertex(i) {
      const v = [], n = at(i);
      for (let k = 0; k < arrays.length; k++) for (let c = 0; c < sizes[k]; c++) v.push(arrays[k][n * sizes[k] + c]);
      return v;
    },
    build(vertices) {
      const g = new THREE.BufferGeometry(), n = vertices.length;
      for (let k = 0; k < names.length; k++) {
        const size = sizes[k], from = arrays[k], first = start[k], to = new from.constructor(n * size);
        for (let i = 0, o = 0; i < n; i++, o += size) {
          const v = vertices[i];
          if (typeof v === 'number') { const s = at(v) * size; for (let c = 0; c < size; c++) to[o + c] = from[s + c]; } else for (let c = 0; c < size; c++) to[o + c] = v[first + c];
        }
        g.setAttribute(names[k], new THREE.BufferAttribute(to, size, src[k].normalized));
      }
      return g;
    }
  };
}

const fan = (poly, out) => { for (let k = 1; k + 1 < poly.length; k++) out.push(poly[0], poly[k], poly[k + 1]); };

/**
 * One part of the hull kit, cut along a tear. `side` 1 keeps what lies
 * forward of it, -1 what lies aft.
 * @returns {null | {geom, rim: Array<[x, y, z]>}}  rim: where the plating now ends
 */
export function cutPart(geom, line, at, side, W) {
  const soup = soupOf(geom), P = soup.position, N = soup.normal, out = [], rim = [];
  const step = W / 13, reach = RAGGED * W * 1.02;
  const near = (v) => side * (v[P + 2] - at) - reach;
  const left = (v) => side * (v[P + 2] - line(v[P], v[P + 1]));
  for (let i = 0; i < soup.count; i += 3) {
    const a = side * (soup.coord(i, 2) - at), b = side * (soup.coord(i + 1, 2) - at), c = side * (soup.coord(i + 2, 2) - at);
    if (Math.min(a, b, c) >= reach) { out.push(i, i + 1, i + 2); continue; }
    if (Math.max(a, b, c) <= -reach) continue;
    const tri = [soup.vertex(i), soup.vertex(i + 1), soup.vertex(i + 2)];
    // whole up to the band the tear wanders in, thin strips inside it
    const [band, whole] = splitPolygon(tri, near);
    if (whole.length > 2) fan(whole, out);
    const across = Math.abs(tri[0][N]) > Math.abs(tri[0][N + 1]) ? P + 1 : P;
    let rest = band;
    const hi = Math.max(...band.map(v => v[across]));
    for (let x = (Math.floor(Math.min(...band.map(v => v[across])) / step) + 1) * step; rest.length > 2; x += step) {
      const [strip, more] = x < hi ? splitPolygon(rest, v => v[across] - x) : [rest, []];
      const kept = splitPolygon(strip, left)[1];
      if (kept.length > 2) {
        fan(kept, out);
        for (const v of kept) if (Math.abs(left(v)) < 1e-5 * W || v.cut && Math.abs(left(v)) < 0.02 * W) rim.push([v[P], v[P + 1], v[P + 2]]);
      }
      rest = more;
    }
  }
  if (!out.length) return null;
  const g = soup.build(out);
  g.computeBoundingBox();
  return { geom: g, rim };
}

/** The outline of a cut box: its rim seen along the ship, as a convex polygon round the middle. */
export function outline(rim, W) {
  if (rim.length < 3) return null;
  // convex hull (monotone chain): the kit's boxes, prisms and drums all are
  const pts = rim.map(p => [p[0], p[1]]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const turn = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const half = (list) => {
    const h = [];
    for (const p of list) { while (h.length > 1 && turn(h[h.length - 2], h[h.length - 1], p) <= 1e-5 * W * W) h.pop(); h.push(p); }
    h.pop();
    return h;
  };
  const ring = [...half(pts), ...half(pts.reverse())];
  if (ring.length < 3) return null;
  let area = 0, x = 0, y = 0;
  ring.forEach((p, i) => { const q = ring[(i + 1) % ring.length], c = p[0] * q[1] - q[0] * p[1]; area += c / 2; x += (p[0] + q[0]) * c / 6; y += (p[1] + q[1]) * c / 6; });
  if (!(area > 1e-5 * W * W)) return null;
  // the edges as (inward normal, distance), for quick tests
  const edges = new Float64Array(ring.length * 3);
  ring.forEach((p, i) => {
    const q = ring[(i + 1) % ring.length], l = Math.hypot(q[0] - p[0], q[1] - p[1]) || 1, nx = (p[1] - q[1]) / l, ny = (q[0] - p[0]) / l;
    edges.set([nx, ny, nx * p[0] + ny * p[1]], i * 3);
  });
  return { ring, edges, area, x: x / area, y: y / area };
}

/** Is a point inside a convex ring, `margin` clear of its edge? */
function inside(ring, x, y, margin = 0) {
  return ring.every((p, i) => {
    const q = ring[(i + 1) % ring.length], dx = q[0] - p[0], dy = q[1] - p[1];
    return (dx * (y - p[1]) - dy * (x - p[0])) / Math.hypot(dx, dy) > margin;
  });
}

/**
 * The kit's boxes run into each other, and what is buried in a neighbour was
 * never seen. Once the hull is open it would be: plating in the middle of a
 * deck. This drops the triangles near a tear that lie inside a bigger part.
 * @param {THREE.BufferGeometry} geom  one part of the piece
 * @param {Array} faces  the outlines of the hollow parts at that tear
 * @param {?Object} own  the part's own outline
 * @returns {?THREE.BufferGeometry}  `geom` itself when nothing was buried, null when all of it was
 */
export function unbury(geom, faces, own, at, side, W) {
  const others = faces.filter(f => f !== own && (!own || f.area > own.area));
  if (!others.length) return geom;
  const deep = 0.35 * W, margin = 0.002 * W, small = 0.06 * W, soup = soupOf(geom), P = soup.position, out = [];
  let changed = false;
  for (let i = 0; i < soup.count; i += 3) {
    const xa = soup.coord(i, 0), xb = soup.coord(i + 1, 0), xc = soup.coord(i + 2, 0), ya = soup.coord(i, 1), yb = soup.coord(i + 1, 1), yc = soup.coord(i + 2, 1);
    const za = side * (soup.coord(i, 2) - at), zb = side * (soup.coord(i + 1, 2) - at), zc = side * (soup.coord(i + 2, 2) - at);
    let polys = null, gone = Math.min(za, zb, zc) >= deep ? null : false;
    for (let f = 0; f < others.length && gone === false; f++) {
      // most triangles lie clear of an outline or altogether inside it
      const { edges } = others[f];
      let clear = false, within = true;
      for (let e = 0; e < edges.length && !clear; e += 3) {
        const nx = edges[e], ny = edges[e + 1], d = edges[e + 2] + margin;
        const a = nx * xa + ny * ya - d, b = nx * xb + ny * yb - d, c = nx * xc + ny * yc - d;
        clear = a <= 0 && b <= 0 && c <= 0;
        within &&= a >= 0 && b >= 0 && c >= 0;
      }
      if (clear) continue;
      if (Math.max(xa, xb, xc) - Math.min(xa, xb, xc) + Math.max(ya, yb, yc) - Math.min(ya, yb, yc) < small) {
        within = inside(others[f].ring, (xa + xb + xc) / 3, (ya + yb + yc) / 3, margin);
        if (!within) continue;
      }
      if (within && Math.max(za, zb, zc) < deep) { gone = true; break; }
      // it runs out of the bigger part: keep what lies beyond each edge in turn
      polys ??= [[soup.vertex(i), soup.vertex(i + 1), soup.vertex(i + 2)]];
      const next = [];
      for (const poly of polys) {
        const [near, far] = splitPolygon(poly, v => side * (v[P + 2] - at) - deep);
        if (far.length > 2) next.push(far);
        let rest = near;
        for (let e = 0; e < edges.length && rest.length > 2; e += 3) {
          const nx = edges[e], ny = edges[e + 1], d = edges[e + 2] + margin;
          const [beyond, in1] = splitPolygon(rest, v => nx * v[P] + ny * v[P + 1] - d);
          if (beyond.length > 2) next.push(beyond);
          rest = in1;
        }
      }
      polys = next;
    }
    if (gone) changed = true;
    else if (polys) { changed = true; for (const poly of polys) fan(poly, out); } else out.push(i, i + 1, i + 2);
  }
  if (!changed) return geom;
  if (!out.length) return null;
  const g = soup.build(out);
  g.computeBoundingBox();
  return g;
}

/** The stretch of a horizontal line inside a convex ring. */
function chord(ring, y, axis = 1) {
  const o = 1 - axis;
  let lo = Infinity, hi = -Infinity;
  ring.forEach((p, i) => {
    const q = ring[(i + 1) % ring.length];
    if ((p[axis] - y) * (q[axis] - y) > 0 || p[axis] === q[axis]) return;
    const x = p[o] + (q[o] - p[o]) * (y - p[axis]) / (q[axis] - p[axis]);
    lo = Math.min(lo, x); hi = Math.max(hi, x);
  });
  return lo < hi ? [lo, hi] : null;
}

/** Cut faces smaller than this (hull widths squared) are solid metal: pipes, plates, fairings. */
export const SOLID = 0.012;
/** Armour thickness at the rim of a cut face, in hull widths. */
export const BELT = 0.026;

/**
 * Close the cuts of one section.
 * @param {Array} cuts  [{faces: [outline, ...], line, side}] - one outline per cut part
 * @returns {null | THREE.BufferGeometry}  hull axes; attributes position, aFace (normal, kind), aTear
 *   (0 middle .. 1 rim, armour share, seed, how far it sticks out) and aBox (the inside of the hull there)
 */
export function tornGeometry(cuts, W, seed, detail = 2) {
  const pos = [], face = [], tear = [], box = [];
  const pitch = deckPitch(W);
  const add = (p, n, kind, t, b) => { pos.push(...p); face.push(...n, kind); tear.push(...t); box.push(...b); };
  cuts.forEach((cut, c) => {
    const { line, side } = cut, faces = [...cut.faces].sort((a, b) => b.area - a.area);
    const main = [];
    faces.forEach((f, rank) => {
      const hollow = f.area > SOLID * W * W;
      // inside a bigger box: nobody can see it
      if (main.some(m => f.ring.every(p => inside(m.ring, p[0], p[1])))) return;
      if (hollow) main.push(f);
      const out = [0, 0, -side], s = hash(seed, 50 + c, rank);
      const xs = f.ring.map(p => p[0]), ys = f.ring.map(p => p[1]);
      const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
      const radius = Math.min(x1 - x0, y1 - y0) / 2, belt = Math.min(0.5, BELT * W / radius);
      const b = [(x0 + x1) / 2, (y0 + y1) / 2, Math.max((x1 - x0) / 2 - BELT * W, 1e-3), Math.max((y1 - y0) / 2 - BELT * W, 1e-3)];
      // the face follows the tear, a step behind the plating; where faces
      // overlap the bigger one lies in front
      const step = (0.004 + 0.003 * rank) * W, solid = hollow ? 0 : 1;
      const at = (x, y, r) => [x, y, line(x, y) + side * (step + (hollow ? 0.05 * W * (1 - r) : 0))];
      // points along the outline, dense enough to follow the teeth
      const ring = [];
      f.ring.forEach((p, i) => {
        const q = f.ring[(i + 1) % f.ring.length], n = Math.max(1, Math.ceil(Math.hypot(q[0] - p[0], q[1] - p[1]) / (W / 13)));
        for (let k = 0; k < n; k++) ring.push([p[0] + (q[0] - p[0]) * k / n, p[1] + (q[1] - p[1]) * k / n]);
      });
      const levels = hollow ? [1, 1 - belt, 0.5, 0] : [1, 0];
      for (let l = 0; l + 1 < levels.length; l++) {
        const ro = levels[l], ri = levels[l + 1];
        ring.forEach((p, i) => {
          const q = ring[(i + 1) % ring.length];
          const v = [[p, ro], [q, ro], [q, ri], [p, ri]].map(([e, r]) => ({ p: at(f.x + (e[0] - f.x) * r, f.y + (e[1] - f.y) * r, r), r }));
          const quad = ri > 0 ? [0, 1, 2, 0, 2, 3] : [0, 1, 2];
          for (const k of side > 0 ? quad.reverse() : quad) add(v[k].p, out, solid ? 2 : 0, [v[k].r, belt, s, 0], b);
        });
      }
      if (!hollow) return;
      stickOut(f, { line, side, W, pitch, seed: seed + 31 * c + 7 * rank, main, rank, detail }, (p, n, u) => add(p, n, 1, [0, belt, s, u], b));
    });
  });
  if (!pos.length) return null;
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('aFace', new THREE.Float32BufferAttribute(face, 4));
  g.setAttribute('aTear', new THREE.Float32BufferAttribute(tear, 4));
  g.setAttribute('aBox', new THREE.Float32BufferAttribute(box, 4));
  return g;
}

/** Decks, uprights and pipes that reach out of a cut face. `put(position, normal, out 0..1)` */
function stickOut(f, o, put) {
  const { line, side, W, pitch, seed, main, rank, detail } = o;
  const r = (a, b = 0) => hash(seed, a, b), dir = -side;
  const hidden = (x, y) => main.some((m, i) => i < rank && m !== f && inside(m.ring, x, y));
  const quad = (a, b, c, d, n, ua, uc) => { for (const [p, u] of [[a, ua], [b, ua], [c, uc], [a, ua], [c, uc], [d, uc]]) put(p, n, u); };
  /** A plate along `axis` (0: a deck, 1: a bulkhead) at level `y`, torn off unevenly. */
  const plate = (axis, y, thick, far, id) => {
    const c = chord(f.ring, y, 1 - axis);
    if (!c) return;
    const lo = c[0] + BELT * W, hi = c[1] - BELT * W, n = Math.ceil((hi - lo) / (0.8 * pitch));
    if (!(hi > lo)) return;
    const up = axis ? [1, 0, 0] : [0, 1, 0], down = up.map(v => -v);
    const P = (x, z, h) => axis ? [y + h, x, z] : [x, y + h, z];
    const reach = Array.from({ length: n + 1 }, (_, i) => r(id, 300 + (i >> 1)) > 0.36 ? far * (0.2 + 0.8 * r(id, 400 + i) ** 2) : -0.02 * W);
    for (let i = 0; i < n; i++) {
      const xa = lo + (hi - lo) * i / n, xb = lo + (hi - lo) * (i + 1) / n;
      if (reach[i] < 0 && reach[i + 1] < 0) continue;
      if (hidden(...(axis ? [y, xa] : [xa, y]))) continue;
      const [za, zb] = [xa, xb].map(x => line(...(axis ? [y, x] : [x, y])) + side * 0.05 * W);
      const ea = za + dir * (reach[i] + 0.05 * W), eb = zb + dir * (reach[i + 1] + 0.05 * W);
      const bend = far * 0.28 * (r(id, 500 + i) - 0.5), h = thick / 2;
      quad(P(xa, za, h), P(xb, zb, h), P(xb, eb, h + bend), P(xa, ea, h + bend), up, 0, 1);
      quad(P(xa, za, -h), P(xb, zb, -h), P(xb, eb, bend - h), P(xa, ea, bend - h), down, 0, 1);
      quad(P(xa, ea, bend - h), P(xb, eb, bend - h), P(xb, eb, bend + h), P(xa, ea, bend + h), [0, 0, dir], 1, 1);
    }
  };
  const ys = f.ring.map(p => p[1]), xs = f.ring.map(p => p[0]);
  const y0 = Math.min(...ys), y1 = Math.max(...ys), x0 = Math.min(...xs), x1 = Math.max(...xs);
  for (let m = Math.ceil(y0 / pitch), id = 0; m * pitch < y1; m++, id++) {
    const strong = ((m % 3) + 3) % 3 === 0;
    if (r(id, 1) < (strong ? 0.95 : 0.6)) plate(0, m * pitch, (strong ? 0.11 : 0.06) * pitch, (strong ? 0.075 : 0.045) * W, id);
  }
  const wall = pitch * WALLS;
  for (let m = Math.ceil(x0 / wall), id = 50; m * wall < x1; m++, id++) {
    if (r(id, 1) < 0.5) plate(1, m * wall, 0.07 * pitch, 0.045 * W, id);
  }
  // Pipes, cable trunks and frames: thin, long, bent every way
  const count = Math.min(26, Math.round([0, 6, 11][detail] * Math.sqrt(f.area) / (0.5 * W)));
  for (let i = 0; i < count; i++) {
    const a = 6.2832 * r(i, 600), d = Math.sqrt(r(i, 601)) * 0.92;
    const edge = i % 3 === 0;                       // every third one is a frame of the hull skin
    const k = edge ? 1 - BELT * W / Math.max(BELT * 2 * W, Math.sqrt(f.area)) : d;
    const p = f.ring[Math.floor(r(i, 602) * f.ring.length)], q = f.ring[(f.ring.indexOf(p) + 1) % f.ring.length], t = r(i, 603);
    const x = edge ? f.x + (p[0] + (q[0] - p[0]) * t - f.x) * k * 0.97 : f.x + Math.cos(a) * d * (x1 - x0) * 0.42;
    const y = edge ? f.y + (p[1] + (q[1] - p[1]) * t - f.y) * k * 0.97 : f.y + Math.sin(a) * d * (y1 - y0) * 0.42;
    if (!inside(f.ring, x, y) || hidden(x, y)) continue;
    const R = pitch * (edge ? 0.055 : 0.03 + 0.05 * r(i, 604) ** 2), len = W * (edge ? 0.05 + 0.07 * r(i, 605) : 0.03 + 0.12 * r(i, 605) ** 2);
    const bx = len * 0.9 * (r(i, 606) - 0.5), by = len * 0.9 * (r(i, 607) - 0.5), z0 = line(x, y) + side * 0.05 * W;
    const knots = [[x, y, z0], [x + 0.3 * bx, y + 0.3 * by, z0 + dir * (0.05 * W + 0.6 * len)], [x + bx, y + by, z0 + dir * (0.05 * W + len)]];
    for (let s = 0; s < 2; s++) {
      const A = knots[s], B = knots[s + 1];
      for (let j = 0; j < 4; j++) {
        const c0 = Math.cos(j * 1.5708), s0 = Math.sin(j * 1.5708), c1 = Math.cos((j + 1) * 1.5708), s1 = Math.sin((j + 1) * 1.5708);
        const at = (K, c, q2) => [K[0] + R * c, K[1] + R * q2, K[2]];
        quad(at(A, c0, s0), at(A, c1, s1), at(B, c1, s1), at(B, c0, s0), [(c0 + c1) / 1.4142, (s0 + s1) / 1.4142, 0], s / 2, (s + 1) / 2);
      }
    }
  }
}

/** Width of a room in decks. */
const WALLS = 1.9;

// ---------------------------------------------------------------------------
// Material
// ---------------------------------------------------------------------------
const VERTEX = /* glsl */`
  attribute vec4 aFace;
  attribute vec4 aTear;
  attribute vec4 aBox;
  varying vec3 vAt;
  varying vec4 vFace;
  varying vec4 vTear;
  varying vec4 vBox;
  #include <common>
  #include <logdepthbuf_pars_vertex>
  void main() {
    vAt = position; vFace = aFace; vTear = aTear; vBox = aBox;
    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mvPosition;
    #include <logdepthbuf_vertex>
  }`;

const FRAGMENT = /* glsl */`
  uniform sampler2D uShard;
  uniform vec3 uEyeL;
  uniform vec3 uSunL;
  uniform vec3 uSunColor;
  uniform float uNow;
  uniform float uAge;       // seconds since the hull broke
  uniform float uHeat;      // of the torn edges
  uniform float uFade;
  uniform float uPitch;
  uniform float uShardPx;
  varying vec3 vAt;
  varying vec4 vFace;
  varying vec4 vTear;
  varying vec4 vBox;
  #include <common>
  #include <logdepthbuf_pars_fragment>
  ${HEAT_GLSL}

  vec3 metal(vec3 base, vec3 n, vec3 eye) {
    float d = max(dot(n, uSunL), 0.0), g = max(dot(n, dmgDir(uSunL + eye)), 0.0);
    g *= g; g *= g; g *= g;
    return base * (uSunColor * (0.75 * d + 0.45 * g * d) + vec3(0.13, 0.155, 0.20) * (0.75 + 0.25 * n.y));
  }

  // Into the ship from its torn face: rooms on a grid of decks (y), side
  // walls (x) and cross bulkheads (z). The blast went through the first ones
  vec3 rooms(vec3 from, vec3 dir) {
    float away = max(length(uEyeL - from), 1e-3), lod = log2(max(max(length(dFdx(from)), length(dFdy(from))) * 0.13 / uPitch * uShardPx, 1e-6));
    float into = dir.z > 0.0 ? 1.0 : -1.0;
    vec3 room = uPitch * vec3(${WALLS.toFixed(2)}, 1.0, 2.6);
    vec3 way = vec3(dir.x < 0.0 ? min(dir.x, -1e-3) : max(dir.x, 1e-3), dir.y < 0.0 ? min(dir.y, -1e-3) : max(dir.y, 1e-3), dir.z < 0.0 ? min(dir.z, -1e-3) : max(dir.z, 1e-3));
    vec3 ahead = step(vec3(0.0), way);
    vec2 lo = vBox.xy - vBox.zw, hi = vBox.xy + vBox.zw;
    float seed = floor(vTear.z * 64.0 + 0.5), t = 0.0;      // (whole: an interpolated last digit would make the hashes sparkle)
    vec3 cell = floor(from / room);
    vec3 col = vec3(0.0);
    for (int j = 0; j < ROOMS; j++) {
      vec3 tt = ((cell + ahead) * room - from) / way;
      // the hull's own side comes before the next deck
      vec2 skin = (mix(lo, hi, ahead.xy) - from.xy) / way.xy;
      bvec2 shell = lessThanEqual(skin, tt.xy);
      tt.xy = min(tt.xy, max(skin, vec2(t)));
      bool ax = tt.x <= tt.y && tt.x <= tt.z, ay = !ax && tt.y <= tt.z;
      t = ax ? tt.x : ay ? tt.y : tt.z;
      bool outer = ax ? shell.x : ay ? shell.y : false;
      vec3 at = from + way * t;
      vec3 wn = ax ? vec3(1.0 - 2.0 * ahead.x, 0.0, 0.0) : ay ? vec3(0.0, 1.0 - 2.0 * ahead.y, 0.0) : vec3(0.0, 0.0, 1.0 - 2.0 * ahead.z);
      float deep = abs(at.z - from.z) / uPitch, level = floor(at.y / uPitch + 0.5);
      bool strong = outer || (ay && mod(level, 3.0) < 0.5);
      vec2 uv = ax ? at.zy : ay ? at.zx : at.xy;
      vec4 s = texture2DLodEXT(uShard, uv * 0.13 / uPitch + 0.37 * seed, lod + log2(max(1.0 + t / away, 1.0)));
      // gutted: whole walls are missing near the tear, what is left has torn edges
      vec3 which = cell + ahead * abs(wn);
      float wall = dmgHash(dot(which, vec3(3.1, 17.7, 41.3)) + (ax ? 5.0 : ay ? 11.0 : 23.0) + seed);
      float hold = deep * (ay ? 0.55 : 0.34) + (strong ? 0.75 : 0.0) + 1.15 * wall - 0.42 + 0.40 * (s.g - 0.5);
      if (hold < 0.0 && !outer && j < ROOMS - 1) { cell += (2.0 * ahead - 1.0) * abs(wn); continue; }   // (on into the next room)
      float torn = 1.0 - smoothstep(0.0, 0.16, hold);
      // stiffeners up the walls, a conduit along them; joints in the deck
      vec2 bay = abs(fract(uv / uPitch * vec2(1.7, ay ? 0.9 : 1.0) + vec2(0.0, 0.32)) - 0.5);
      float rib = max(smoothstep(0.41, 0.45, bay.x), ay ? 0.0 : 0.8 * smoothstep(0.43, 0.46, bay.y));
      vec3 base = ay ? (wn.y > 0.0 ? vec3(0.115, 0.108, 0.098) : vec3(0.085, 0.090, 0.098)) : ax ? vec3(0.125, 0.130, 0.128) : vec3(0.105, 0.115, 0.128);
      base = mix(base, base * (ay ? 0.7 : 1.45), rib * 0.7);
      // rooms differ: paint, lockers, lagged pipes
      vec3 mid = (cell + 0.5) * room;
      float id = dmgHash(dot(mid / uPitch, vec3(3.7, 17.3, 7.9)) + seed);
      base *= mix(vec3(0.80, 0.92, 1.0), vec3(1.12, 1.0, 0.82), id) * (0.84 + 0.32 * s.b);
      base = mix(base, id > 0.6 ? vec3(0.30, 0.105, 0.030) : vec3(0.17, 0.20, 0.17), 0.6 * step(0.86, s.g) * (1.0 - rib));
      base = mix(base, vec3(0.30, 0.295, 0.28) * (0.4 + s.b), 0.8 * torn);
      base *= 0.42 + 0.58 * smoothstep(0.0, 2.2, deep + 1.2 * s.r);           // soot at the tear
      // Sun: from the wall toward it the ray has to leave through the tear before it meets this room's sides
      float shaft = 0.0;
      if (uSunL.z * into < -0.03) {
        vec3 leave = at + uSunL * ((from.z - at.z) / uSunL.z), half1 = 0.5 * room;
        vec2 off = abs(leave.xy - mid.xy) - half1.xy * (1.0 + 0.9 * exp(-0.9 * deep));
        shaft = (1.0 - smoothstep(-0.10, 0.16, max(off.x, off.y) / uPitch)) * max(dot(wn, uSunL), 0.0);
      }
      // The ship's own lamps die one by one, fires burn out with the air
      float power = exp(-uAge / (14.0 + 60.0 * dmgHash(id * 37.0))), beat = dmgHash(floor(uNow * 9.0) + id * 91.0);
      float lamp = step(0.52, id) * (id > 0.86 ? step(0.4, beat) : 1.0) * smoothstep(0.05, 0.3, power);
      vec3 toLamp = mid + vec3(0.0, 0.32 * uPitch, 0.0) - at;
      vec3 lampC = id > 0.86 ? vec3(0.75, 0.95, 1.25) : id > 0.74 ? vec3(1.5, 0.24, 0.10) : vec3(1.35, 0.85, 0.42);
      float lit = lamp * 4.2 / (1.0 + 7.0 * dot(toLamp, toLamp) / (uPitch * uPitch));
      float burn = step(id, 0.30) * exp(-uAge / (3.0 + 14.0 * id)) * dmgFlicker(uNow, id * 40.0);
      vec3 toFire = mid - vec3(0.0, 0.3 * uPitch, 0.0) - at;
      float glow = burn * 1.5 / (1.0 + 5.0 * dot(toFire, toFire) / (uPitch * uPitch));
      col = base * (uSunColor * shaft + lampC * lit + vec3(3.4, 1.05, 0.20) * glow + vec3(0.24, 0.28, 0.36) * exp(-0.30 * deep));
      float hot = uHeat * (0.60 * torn * exp(-0.8 * deep) + 0.16 * exp(-1.6 * deep) * s.a);
      col += heatRamp(hot) * smoothstep(0.05, 0.2, hot);
      break;
    }
    return col * exp(-0.10 * t / uPitch);
  }

  void main() {
    #include <logdepthbuf_fragment>
    vec3 eye = dmgDir(uEyeL - vAt), n = dmgDir(vFace.xyz);
    vec4 s = texture2D(uShard, (abs(n.z) > 0.7 ? vAt.xy : abs(n.y) > 0.7 ? vAt.xz : vAt.zy) / uPitch * 0.33);
    // some stretches of the tear stay hot longer than others
    float patchy = smoothstep(0.10, 0.75, texture2D(uShard, vAt.xy / uPitch * 0.037 + 0.13 * vAt.z / uPitch).a) * 1.5;
    vec3 col;
    float hot;
    if (vFace.w > 0.5) {
      // solid: a deck edge, a pipe, a fairing cut through
      if (dot(n, eye) < 0.0) n = -n;
      n = dmgDir(n + 0.30 * vec3(s.g - 0.5, s.b - 0.5, s.a - 0.35));
      float tip = vFace.w > 1.5 ? 0.8 : vTear.w;
      col = metal(mix(vec3(0.115, 0.112, 0.108), vec3(0.27, 0.265, 0.25), 0.45 * tip + 0.3 * s.b) * (0.72 + 0.35 * s.g), n, eye);
      hot = uHeat * patchy * (0.03 + 0.75 * tip * tip * tip) * (0.55 + 0.7 * s.a);
    } else {
      // the armour on the rim, layer on layer; inside it the ship
      float in1 = (1.0 - vTear.x) / max(vTear.y, 1e-3) + 0.22 * (s.g - 0.5) + 0.25 * (s.a - 0.35);
      if (in1 < 1.0) {
        float ply = abs(fract(in1 * 1.5 + 0.2) - 0.5) * 2.0;
        n = dmgDir(n + 0.55 * vec3(s.b - 0.5, s.a - 0.35, 0.0) * 0.55);
        col = metal(mix(vec3(0.125, 0.12, 0.112), vec3(0.20, 0.20, 0.205), smoothstep(0.2, 0.8, ply)) * (0.55 + 0.5 * s.b), n, eye);
        hot = uHeat * patchy * (0.62 + 0.25 * s.a) * (1.0 - 0.6 * clamp(in1, 0.0, 1.0));
      } else {
        col = rooms(vAt, -eye);
        hot = 0.0;
      }
    }
    col = col * (1.0 - 0.85 * smoothstep(0.1, 0.45, hot)) + heatRamp(hot) * smoothstep(0.05, 0.2, hot);
    gl_FragColor = vec4(col, uFade);
  }`;

/** Rooms the eye ray is followed through, per quality tier (`hullDetail`). */
const ROOMS = [2, 5, 6];

export function tornEndMaterial({ sun = null, detail = 2, W = 1, now = damageClock } = {}) {
  // (radiance of a white plate square to the sun: Environment.SUN_INTENSITY / pi, as in Craters.js)
  const c = sun?.color || new THREE.Color(1, 0.93, 0.82);
  const uniforms = {
    uShard: { value: shardTexture() }, uEyeL: { value: new THREE.Vector3(0, 0, 1) }, uSunL: { value: new THREE.Vector3(0, 0, 1) },
    uSunColor: { value: new THREE.Color(c.r, c.g, c.b).multiplyScalar(SUN_INTENSITY / Math.PI) }, uNow: now, uAge: { value: 0 }, uHeat: { value: 0 }, uFade: { value: 1 },
    uPitch: { value: deckPitch(W) }, uShardPx: { value: shardTexture().image.width }
  };
  const m = new THREE.ShaderMaterial({ uniforms, defines: { ROOMS: ROOMS[detail] ?? 6 }, vertexShader: VERTEX, fragmentShader: FRAGMENT, transparent: true, side: THREE.DoubleSide, extensions: { derivatives: true, shaderTextureLOD: true } });
  m.userData.sun = sun?.dir || new THREE.Vector3(0.62, 0.42, 0.28).normalize();
  return m;
}

const _inv = new THREE.Matrix4();
/** onBeforeRender of a torn end: the eye and the sun in the wreck's own axes. */
export function aimTornEnd(renderer, scene, camera, geometry, material) {
  _inv.copy(this.matrixWorld).invert();
  material.uniforms.uEyeL.value.setFromMatrixPosition(camera.matrixWorld).applyMatrix4(_inv);
  material.uniforms.uSunL.value.copy(material.userData.sun).transformDirection(_inv);
}

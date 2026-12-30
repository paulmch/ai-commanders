import * as THREE from 'three';
import { mulberry32 } from './Textures.js';
import { flankDetails } from './HullMarkings.js';

/**
 * Surface dressing: the detail level between a thirty-metre armour block
 * and the texture. Runs once per ship after the class builder, so no hull
 * has to place its own pipes.
 *
 * It reads the finished kit instead of being told where things are: every
 * large flat facet of the armour becomes a REGION with its own frame (z
 * runs along the hull, y stands off the surface), everything that already
 * stands on it - turrets, windows, belts, codes, lamps, the paths of the
 * attitude jets - becomes an obstacle, and a few modules are laid into the
 * free space by the rules a yard would follow:
 *
 *   - services run ALONG the hull, in a trench beside an edge, never
 *     across the middle of a plate
 *   - vents and boxes gather at the aft end of a region
 *   - what is left stays bare; most of every facet does
 *
 *   - the biggest facets come first and a triangle budget ends the work, so
 *     a capital ship gets a few large fittings and not confetti
 *
 * Mirrored facets draw the same random numbers, so port matches starboard.
 * Everything is tagged `seeded`: it is decoration, not an occluder of the
 * exported weapon arcs. The smallest class - rails, bolts, whiskers - goes
 * to `kit.fine`, drawn only up close (FleetHull.begin) and never on low.
 */

const EPS = 1e-4;
/** Dressing as a share of the class's own triangles (full build, low tier). */
const SHARE = 0.28, LOW_SHARE = 0.03;
const _v = new THREE.Vector3(), _w = new THREE.Vector3();

/** Large flat quads of the armour: { o, n, u, x, flip, a0, a1, b0, b1, part }. */
export function hullRegions(kit) {
  const k = kit.k, regions = [];
  const P = Array.from({ length: 6 }, () => new THREE.Vector3());
  const n = new THREE.Vector3(), m = new THREE.Vector3(), e = new THREE.Vector3();
  kit.parts.forEach((part, index) => {
    if (part.seeded || part.spinal || (part.mat !== 'hull' && part.mat !== 'trim')) return;
    const pos = part.geom.attributes.position;
    const tris = Math.min(pos.count / 3, 24);           // faces come first in every primitive
    for (let t = 0; t + 1 < tris; t += 2) {
      for (let i = 0; i < 6; i++) P[i].fromBufferAttribute(pos, t * 3 + i);
      n.crossVectors(_v.subVectors(P[1], P[0]), _w.subVectors(P[2], P[0]));
      m.crossVectors(_v.subVectors(P[4], P[3]), _w.subVectors(P[5], P[3]));
      const area = (n.length() + m.length()) / 2;
      if (area < 0.12 * k * k || n.lengthSq() < 1e-12 || m.lengthSq() < 1e-12) continue;
      n.normalize(); m.normalize();
      if (n.dot(m) < 0.999 || Math.abs(n.z) > 0.6) continue;
      // the four corners: triangle one plus the vertex only triangle two has
      const extra = P.slice(3).find(p => p.distanceToSquared(P[0]) > EPS && p.distanceToSquared(P[1]) > EPS && p.distanceToSquared(P[2]) > EPS);
      if (!extra) continue;
      const u = e.set(0, 0, 1).addScaledVector(n, -n.z).normalize().clone();
      const x = new THREE.Vector3().crossVectors(n, u);
      const flip = (Math.abs(x.y) > 0.05 ? x.y : x.x) < 0 ? -1 : 1;
      const o = P[0].clone();
      const a = [], b = [];
      for (const p of [P[0], P[1], P[2], extra]) {
        _v.subVectors(p, o);
        a.push(_v.dot(u)); b.push(_v.dot(x) * flip);
      }
      a.sort((p, q) => p - q); b.sort((p, q) => p - q);
      const r = { o, n: n.clone(), u, x, flip, a0: a[1], a1: a[2], b0: b[1], b1: b[2], index, mat: part.mat };
      if (r.a1 - r.a0 > 0.5 * k && r.b1 - r.b0 > 0.2 * k) regions.push(r);
    }
  });
  return regions;
}

/** Rectangles (region coordinates) that something already stands on. */
function obstacles(kit, regions) {
  const k = kit.k;
  const solids = kit.parts.map((p, index) => ({ box: p.geom.boundingBox, pos: p.geom.attributes.position, index }));
  const add = (cx, cy, cz, hx, hy, hz) => solids.push({
    box: new THREE.Box3(new THREE.Vector3(cx - hx, cy - hy, cz - hz), new THREE.Vector3(cx + hx, cy + hy, cz + hz)), index: -1
  });
  for (const m of kit.markings) add(m.x, m.y, m.z, m.h * 1.2, m.h * 1.2, m.h * 3.4);
  for (const m of flankDetails(kit.shipType, kit.L, kit.W)) add(m.x, m.y, m.z, m.h, m.h * 0.7, m.w * 0.6);
  for (const l of kit.lamps) add(l.pos.x, l.pos.y, l.pos.z, 0.07 * k, 0.07 * k, 0.07 * k);
  for (const r of kit.turretRigs) add(r.x, r.y, r.z, r.s * 0.85, r.s * 0.85, r.s * 0.85);
  for (const r of kit.pdRigs) add(r.x, r.y, r.z, r.s * 0.6, r.s * 0.6, r.s * 0.6);
  for (const m of kit.magazine) add(m.pos.x, m.pos.y, m.pos.z, m.s * 0.7, m.s * 0.7, m.s * 0.7);
  // an attitude jet must keep the free path jetClearance() measures
  const reach = kit.rcsS * 7, wide = kit.rcsS * 0.45;
  for (const { pos, dir } of kit.rcsMounts) {
    add(pos.x + dir.x * reach / 2, pos.y + dir.y * reach / 2, pos.z + dir.z * reach / 2,
      Math.abs(dir.x) * reach / 2 + wide, Math.abs(dir.y) * reach / 2 + wide, Math.abs(dir.z) * reach / 2 + wide);
  }
  const tall = 0.22 * k, flush = 0.004 * k;
  for (const r of regions) {
    r.taken = [];
    // bounds of the region with its headroom, to skip most of the ship
    const bounds = new THREE.Box3();
    for (const a of [r.a0, r.a1]) for (const b of [r.b0, r.b1]) for (const h of [0, tall]) bounds.expandByPoint(place(r, a, b, h, _v));
    for (const s of solids) {
      if (s.index === r.index || !s.box.intersectsBox(bounds)) continue;
      let a0 = Infinity, a1 = -Infinity, b0 = Infinity, b1 = -Infinity, h0 = Infinity, h1 = -Infinity;
      const count = s.pos ? s.pos.count : 8;
      for (let i = 0; i < count; i++) {
        if (s.pos) _v.fromBufferAttribute(s.pos, i);
        else _v.set(i & 1 ? s.box.max.x : s.box.min.x, i & 2 ? s.box.max.y : s.box.min.y, i & 4 ? s.box.max.z : s.box.min.z);
        _v.sub(r.o);
        const a = _v.dot(r.u), b = _v.dot(r.x) * r.flip, h = _v.dot(r.n);
        if (a < a0) a0 = a; if (a > a1) a1 = a;
        if (b < b0) b0 = b; if (b > b1) b1 = b;
        if (h < h0) h0 = h; if (h > h1) h1 = h;
      }
      if (h1 > flush && h0 < tall) r.taken.push([a0, a1, b0, b1]);
    }
  }
}

/** Region coordinates (a along, b across, h off the surface) to the hull. */
function place(r, a, b, h, out = new THREE.Vector3()) {
  return out.copy(r.o).addScaledVector(r.u, a).addScaledVector(r.x, b * r.flip).addScaledVector(r.n, h);
}

function frame(r, a, b) {
  return new THREE.Matrix4().makeBasis(r.x, r.n, r.u).setPosition(place(r, a, b, 0));
}

function isFree(r, a0, a1, b0, b1) {
  for (const t of r.taken) if (a0 < t[1] && a1 > t[0] && b0 < t[3] && b1 > t[2]) return false;
  return true;
}

/**
 * First free len x w slot in the lanes `at` (0 = low edge .. 1 = high
 * edge), scanned from the aft end (or the bow end). Claims it with a margin.
 */
function claim(kit, r, len, w, at, fromBow = false) {
  const pad = 0.035 * kit.k, step = 0.08 * kit.k;
  const A0 = r.a0 + pad * 1.5, A1 = r.a1 - pad * 1.5, B0 = r.b0 + pad, B1 = r.b1 - pad;
  if (A1 - A0 < len || B1 - B0 < w) return null;
  for (const t of at) {
    const b0 = B0 + (B1 - B0 - w) * t;
    for (let s = 0; s <= A1 - A0 - len; s += step) {
      const a0 = fromBow ? A1 - len - s : A0 + s;
      if (!isFree(r, a0 - pad, a0 + len + pad, b0 - pad, b0 + w + pad)) continue;
      r.taken.push([a0 - pad, a0 + len + pad, b0 - pad, b0 + w + pad]);
      return frame(r, a0 + len / 2, b0 + w / 2);
    }
  }
  return null;
}

// ---------------------------------------------------------------------------
// Modules. Local frame: x across, y off the surface, z along the hull.
// ---------------------------------------------------------------------------

const PIPES = {
  alpha: [[0.42, 0.46, 0.53], [0.16, 0.17, 0.2], [0.62, 0.36, 0.2], [0.14, 0.3, 0.42]],
  beta: [[0.4, 0.36, 0.3], [0.17, 0.15, 0.14], [0.58, 0.3, 0.15], [0.5, 0.42, 0.2]]
};
const CLAMP = [0.2, 0.21, 0.24];

/** Lay parts and fine parts of one ship with a shared stream. */
class Dresser {
  constructor(kit, rnd) {
    this.kit = kit;
    this.rnd = rnd;
    this.k = kit.k;
    this.alpha = kit.faction !== 'beta';
    this.pipes = PIPES[kit.faction] || PIPES.alpha;
  }
  pick(list) { return list[Math.floor(this.rnd() * list.length)]; }
  box(P, mat, w, h, d, x, y, z, o = {}) { this.kit.box(mat, w, h, d, x, y, z, { bevel: 0, parent: P, ...o }); }
  /** Pipe along z, five-sided: it is a few centimetres of ship. */
  pipe(P, r, len, x, y, z, tint) {
    const g = new THREE.CylinderGeometry(r, r, len, 5, 1, true).rotateX(Math.PI / 2);
    this.kit.add('barrel', g, this.kit.xf(x, y, z, 0, 0, 0, P), tint);
  }
  /** Smallest class: one bar on the fine layer. */
  bar(P, w, h, d, x, y, z, tint = CLAMP) {
    if (this.kit.fine) this.kit.fineKit.box('barrel', w, h, d, x, y, z, { bevel: 0, parent: P, tint });
  }
  /** Handrail along z on short posts. */
  rail(P, len, x) {
    const k = this.k, t = 0.0045 * k, h = 0.034 * k;
    this.bar(P, t, t, len, x, h, 0, [0.7, 0.62, 0.3]);
    const n = Math.max(1, Math.round(len / (0.16 * k)));
    for (let i = 0; i <= n; i++) this.bar(P, t, h, t, x, h / 2, (i / n - 0.5) * (len - t));
  }

  /** Service trench: two coamings, a dark floor, pipes, clamps and valve boxes. */
  trench(P, len, w) {
    const k = this.k, h = 0.034 * k, c = 0.02 * k;
    this.box(P, 'dark', w, 0.006 * k, len, 0, 0.003 * k, 0, { tint: [0.3, 0.3, 0.33] });
    for (const s of [-1, 1]) this.box(P, 'hull', c, h, len, s * (w - c) / 2, h / 2, 0, { bevel: 0.6 });
    for (const s of [-1, 1]) this.box(P, 'trim', w - c, h * 0.9, c, 0, h * 0.45, s * (len - c) / 2);
    const inner = w - c * 2.6, n = Math.max(2, Math.round(inner / (0.036 * k)));
    for (let i = 0; i < n; i++) {
      this.pipe(P, 0.0125 * k * (0.75 + 0.5 * this.rnd()), len - c * 2, (i + 0.5 - n / 2) * inner / n, 0.017 * k, 0, this.pick(this.pipes));
    }
    const bays = Math.max(1, Math.round(len / (0.42 * k)));
    for (let i = 0; i < bays; i++) {
      const z = ((i + 0.5) / bays - 0.5) * (len - c * 2);
      this.box(P, 'trim', w - c, 0.012 * k, 0.024 * k, 0, 0.032 * k, z);
      if (this.rnd() < 0.45) {
        this.box(P, 'dark', inner * (0.35 + 0.3 * this.rnd()), 0.03 * k, 0.075 * k,
          (this.rnd() - 0.5) * inner * 0.4, 0.024 * k, z + 0.12 * k * (this.rnd() < 0.5 ? -1 : 1), { bevel: 0.4, tint: [0.9, 0.9, 0.95] });
      }
    }
    for (let i = 0; i < bays * 2; i++) this.bar(P, w * 0.7, 0.005 * k, 0.008 * k, 0, 0.031 * k, ((i + 0.25) / (bays * 2) - 0.5) * (len - c * 2));
    this.rail(P, len * 0.96, w / 2 + 0.012 * k);
  }

  /** Louvred vent bank. */
  vents(P, len, w) {
    const k = this.k, n = Math.max(3, Math.min(8, Math.round(len / (0.045 * k))));
    this.box(P, 'trim', w, 0.026 * k, len, 0, 0.013 * k, 0, { bevel: 0.5 });
    this.box(P, 'dark', w * 0.84, 0.003 * k, len * 0.88, 0, 0.0275 * k, 0, { tint: [0.16, 0.16, 0.18] });
    for (let i = 0; i < n; i++) {
      this.box(P, 'hull', w * 0.82, 0.005 * k, 0.03 * k, 0, 0.036 * k, ((i + 0.5) / n - 0.5) * len * 0.86, { rot: [0.62, 0, 0], tint: [0.7, 0.7, 0.72] });
    }
    for (const x of [-1, 1]) for (const z of [-1, 1]) this.bar(P, 0.012 * k, 0.006 * k, 0.012 * k, x * w * 0.455, 0.028 * k, z * len * 0.465);
  }

  /** Flush sensor array: a canted face of dark tiles in a light frame. */
  array(P, len, w) {
    const k = this.k;
    this.box(P, 'trim', w, 0.03 * k, len, 0, 0.015 * k, 0, { bevel: 0.7, tint: [1.5, 1.5, 1.5] });
    const nx = w > 0.2 * k ? 3 : 2, nz = Math.max(2, Math.round(len / w * nx));
    for (let i = 0; i < nx; i++) for (let j = 0; j < nz; j++) {
      const t = 0.8 + 0.35 * this.rnd();
      this.box(P, 'dark', w * 0.8 / nx - 0.006 * k, 0.006 * k, len * 0.84 / nz - 0.006 * k,
        ((i + 0.5) / nx - 0.5) * w * 0.8, 0.032 * k, ((j + 0.5) / nz - 0.5) * len * 0.84, { tint: [2 * t, 2.1 * t, 2.2 * t] });
    }
    this.box(P, 'accent', w * 0.5, 0.004 * k, 0.007 * k, 0, 0.031 * k, len * 0.462);
    this.bar(P, 0.004 * k, 0.16 * k, 0.004 * k, w * 0.44, 0.1 * k, -len * 0.42);
    this.bar(P, 0.004 * k, 0.11 * k, 0.004 * k, w * 0.38, 0.075 * k, -len * 0.42);
  }

  /** Applique plate: extra armour bolted on. Beta's never quite match. */
  plate(P, len, w) {
    const k = this.k, t = this.alpha ? 1.08 : 0.8 + 0.35 * this.rnd();
    const tint = this.alpha ? [t, t, t] : this.rnd() < 0.3 ? [0.62, 0.36, 0.28] : [t, t * 0.97, t * 0.93];
    this.box(P, 'hull', w, 0.024 * k, len, 0, 0.012 * k, 0, { bevel: this.alpha ? 0.8 : 0.4, tint });
    const n = Math.max(3, Math.round(len / (0.09 * k)));
    for (let i = 0; i < n; i++) for (const s of [-1, 1]) {
      this.bar(P, 0.008 * k, 0.005 * k, 0.008 * k, s * (w / 2 - 0.018 * k), 0.0255 * k, ((i + 0.5) / n - 0.5) * (len - 0.03 * k));
    }
  }

  /** Crew hatch with grab bars. */
  hatch(P, s) {
    const k = this.k, up = (y) => this.kit.xf(0, y, 0, Math.PI / 2, 0, 0, P);
    this.kit.drum('trim', s * 0.5, 0.018 * k, 0, { sides: 8, parent: up(0.009 * k) });
    this.kit.drum('hull', s * 0.38, 0.014 * k, 0, { sides: 8, parent: up(0.022 * k) });
    this.box(P, 'accent', s * 0.24, 0.003 * k, 0.008 * k, 0, 0.03 * k, s * 0.2);
    this.bar(P, s * 0.4, 0.006 * k, 0.006 * k, 0, 0.044 * k, -s * 0.12);
    for (const x of [-1, 1]) {
      this.bar(P, 0.006 * k, 0.018 * k, 0.006 * k, x * s * 0.2, 0.036 * k, -s * 0.12);
      this.bar(P, 0.006 * k, 0.03 * k, s * 0.7, x * s * 0.6, 0.03 * k, 0, [0.7, 0.62, 0.3]);
    }
  }

  /** Conduits clipped to the open skin, with a junction box at each end. */
  conduit(P, len) {
    const k = this.k, n = this.alpha ? 2 : 3;
    for (let i = 0; i < n; i++) this.pipe(P, 0.011 * k, len, (i - (n - 1) / 2) * 0.03 * k, 0.014 * k, 0, this.pipes[(i + 1) % this.pipes.length]);
    for (const z of [-1, 1]) this.box(P, 'trim', 0.03 * k * n + 0.03 * k, 0.036 * k, 0.085 * k, 0, 0.018 * k, z * len / 2, { bevel: 0.5 });
    const c = Math.round(len / (0.22 * k));
    for (let i = 1; i < c; i++) this.bar(P, 0.03 * k * n + 0.012 * k, 0.027 * k, 0.012 * k, 0, 0.0135 * k, (i / c - 0.5) * len);
  }

  /** Inset light bar (alpha) - a thin lit line in a dark channel. */
  light(P, len) {
    const k = this.k;
    this.box(P, 'dark', 0.04 * k, 0.012 * k, len, 0, 0.006 * k, 0, { tint: [0.5, 0.5, 0.55] });
    this.box(P, 'accent', 0.011 * k, 0.004 * k, len * 0.94, 0, 0.013 * k, 0);
  }

  /** Strapped-on stores (beta): two tanks under bands. */
  tanks(P, len, w) {
    const k = this.k, r = w * 0.23;
    this.box(P, 'trim', w, 0.012 * k, len * 0.9, 0, 0.006 * k, 0);
    for (const x of [-1, 1]) {
      this.kit.drum('hull', r, len * 0.86, 0, { sides: 10, tint: x > 0 ? [0.8, 0.74, 0.66] : [0.6, 0.36, 0.27], parent: this.kit.xf(x * w * 0.25, r + 0.01 * k, 0, 0, 0, 0, P) });
      for (const z of [-0.26, 0.26]) this.kit.drum('dark', r * 1.08, 0.016 * k, z * len, { sides: 10, open: true, parent: this.kit.xf(x * w * 0.25, r + 0.01 * k, 0, 0, 0, 0, P) });
    }
  }

  /** Watch gallery: two rows of lit panes under a visor, near the ops deck. */
  gallery(P, len, w) {
    const k = this.k, s = this.kit.winS;
    this.box(P, 'trim', w, 0.03 * k, len, 0, 0.015 * k, 0, { bevel: 0.7 });
    this.box(P, 'dark', w * 0.86, 0.004 * k, len * 0.72, 0, 0.031 * k, 0, { tint: [0.35, 0.35, 0.4] });
    const n = Math.max(3, Math.floor(w * 0.8 / (s * 1.75)));
    for (const z of [-1, 1]) for (let i = 0; i < n; i++) {
      const lit = this.rnd() < 0.8;
      this.box(P, lit ? 'window' : 'glass', s * 1.3, 0.006 * k, s * 0.95, (i - (n - 1) / 2) * s * 1.75, 0.033 * k, z * s * 0.75);
    }
    this.box(P, 'hull', w * 0.94, 0.008 * k, 0.05 * k, 0, 0.052 * k, len * 0.36, { rot: [-0.35, 0, 0] });
    this.rail(P, len * 0.9, w / 2 + 0.01 * k);
  }
}

const hash = (...xs) => {
  let h = 2166136261;
  for (const x of xs) h = Math.imul(h ^ Math.round(x * 97), 16777619);
  return h >>> 0;
};

/** Dress an assembled kit in place. Deterministic in (class, seed, faction). */
export function dressHull(kit) {
  const first = kit.parts.length, k = kit.k;
  const regions = hullRegions(kit);
  obstacles(kit, regions);
  // biggest first: they set the composition
  const area = r => (r.a1 - r.a0) * (r.b1 - r.b0);
  regions.sort((p, q) => area(q) - area(p) || p.index - q.index);
  // the kit's own streams must not feel the dressing (turret and debris seeds)
  const streams = [kit.rnd, kit.tintRnd];
  let galleries = 0, seen = first, seenFine = kit.fineKit.parts.length, spent = 0, last = null;
  const tris = (list, from = 0) => { let t = 0; for (let i = from; i < list.length; i++) t += list[i].geom.attributes.position.count / 3; return t; };
  // (how round the bow gun is drawn has no say in how much stands on the hull)
  const budget = tris(kit.parts.filter(p => !p.spinal)) * (kit.detail === 0 ? LOW_SHARE : SHARE);
  for (const r of regions) {
    // stop between mirrored pairs, never between a facet and its twin
    if (spent > budget && Math.abs(area(r) - last) > EPS) break;
    last = area(r);
    const c = place(r, (r.a0 + r.a1) / 2, (r.b0 + r.b1) / 2, 0, _v);
    const rnd = mulberry32(hash(kit.seed & 0xffff, Math.abs(c.x), c.y, c.z, Math.abs(r.n.x), r.n.y));
    kit.rnd = kit.tintRnd = rnd;
    const d = new Dresser(kit, rnd);
    const len = r.a1 - r.a0, wide = r.b1 - r.b0;
    // capital plates get bigger fittings, up to a point
    const q = Math.min(1.7, Math.max(0.85, wide / (0.75 * k)));
    const low = rnd() < 0.5 ? 0 : 1;
    let P;
    // one inhabited gallery a side on the armour nearest the ops deck
    const ops = kit.opsZ;
    if (galleries < 3 && ops !== undefined && r.mat === 'hull' && Math.abs(c.z - ops) < len * 0.5 + 0.4 * k && r.n.y > -0.2) {
      const gw = Math.min(wide * 0.66, 1.1 * k), gl = 0.15 * k;
      if (gw > 0.38 * k && (P = claim(kit, r, gl, gw, [0.5, 0.3, 0.7], true))) { d.gallery(P, gl, gw); galleries++; }
    }
    if (len > 1.1 * k && wide > 0.3 * k) {
      const w = 0.12 * k * q;
      for (const f of [0.62, 0.42, 0.26]) {
        if ((P = claim(kit, r, len * f, w, [low, 1 - low, 0.25, 0.75]))) { d.trench(P, len * f, w); break; }
      }
    }
    if (len > 1.4 * k && wide > 0.28 * k && rnd() < 0.75) {
      const l = Math.min(len * 0.55, 2.6 * k) * (0.7 + 0.3 * rnd());
      if ((P = claim(kit, r, l, 0.13 * k, [1 - low, low]))) d.conduit(P, l - 0.09 * k);
    }
    // the aft cluster: vents, stores or an array, then a hatch beside it
    if (area(r) > 0.45 * k * k) {
      const w = Math.min(0.24 * k * q, wide * 0.55), l = w * (0.9 + 0.7 * rnd());
      const kind = rnd();
      if ((P = claim(kit, r, l, w, [low ? 0.15 : 0.85, 0.5, low ? 0.85 : 0.15]))) {
        if (kind < 0.45) d.vents(P, l, w);
        else if (kind < 0.72 || d.alpha) d.array(P, l, w);
        else d.tanks(P, l, w);
      }
      if (rnd() < 0.7) {
        const s = 0.12 * k;
        if ((P = claim(kit, r, s * 1.4, s * 1.4, [low ? 0.15 : 0.85, 0.5]))) d.hatch(P, s);
      }
    }
    if (area(r) > 0.9 * k * k) {
      const w = Math.min(0.3 * k * q, wide * 0.4), l = w * (1.2 + rnd());
      if ((P = claim(kit, r, l, w, [0.5, 0.3, 0.7], true))) d.plate(P, l, w);
    }
    if (d.alpha && r.mat === 'hull' && len > 0.9 * k && rnd() < 0.6) {
      const l = Math.min(0.55 * k, len * 0.35);
      if ((P = claim(kit, r, l, 0.05 * k, [low, 1 - low], true))) d.light(P, l);
    }
    // the close-up layer counts too: it is drawn when the ship fills the frame
    spent += tris(kit.parts, seen) + tris(kit.fineKit.parts, seenFine);
    seen = kit.parts.length;
    seenFine = kit.fineKit.parts.length;
  }
  [kit.rnd, kit.tintRnd] = streams;
  for (let i = first; i < kit.parts.length; i++) kit.parts[i].seeded = true;
}

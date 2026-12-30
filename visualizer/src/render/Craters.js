import * as THREE from 'three';
import { HEAT_GLSL, shardTexture } from './DamageLook.js';
import { GOUGE_STRETCH, REACH, STAMP, STAMP_GLSL, craterStamps } from './CraterStamps.js';
import { hullLights } from './Hulls.js';
import { hash01 } from '../DamageTimeline.js';

/**
 * What the hits have done to the plating: one skin per ship, laid over the
 * hull's own facets (HullCells), shaded as armour that has really been dug
 * into.
 *
 * The shapes come from a small library of craters worked out once, in detail,
 * on the GPU (CraterStamps.js). A wound picks one of them and turns, mirrors,
 * stretches, scales and deepens it. Every vertex of the skin carries its place
 * in the tiles of the wounds that reach its cell, so a pixel needs one lookup
 * per wound and hardly any arithmetic. All of them are added up to one depth:
 * craters that touch run into each other, and a facing that was hit fifty
 * times is one eroded landscape instead of fifty stickers. Only inside a pit
 * is the eye ray followed down into the relief and the sun's shadow looked up.
 * The rest is the hull's own lighting (MeshStandardMaterial: sun, shadow map,
 * reflections, blasts nearby).
 *
 * Where a wound goes right through, the ray goes on into the ship: decks,
 * frames and bulkheads on a grid fixed to the hull, so two holes side by side
 * look into the same compartment. The spall cone has torn away what stood in
 * its path. It is lit by the sun shaft through the hole, by its own heat, by
 * the fire (DamageTimeline.burnFeed) and by what is left of the lighting.
 *
 * Bent plate and torn cables round a breach are real triangles, in the same
 * draw call.
 */

/** Wound kinds as the shader reads them (table: tangent.w). */
export const WOUND = { dent: 0, breach: 1, scorch: 2, gouge: 3, exit: 4 };
/** Wounds one cell can hold, and what a tier reads of them. */
export const CELL_WOUNDS = 8;
/** Table rows: the newest wounds of a ship (the oldest go first). */
export const TABLE_ROWS = 512;
const TEXELS = 6;
/** aWoundA.y of bent plate and cables: a list entry never gets there. */
const PLATE_CODE = 60000;
const UV_SCALE = 5000;
/** A list entry is row + 1 + this times the tile of the wound. */
export const TILE_CODE = 1024;
/** Tile coordinates a vertex can hold (-6..6 as normalized shorts). */
const HIT_RANGE = 6;
/** Repeats of the shard texture along a rim: the size of the teeth its edge is torn into. */
const TEETH_REPEAT = 1.0;
/** Drawn thickness of the armour in hull widths (2 m on a dreadnought) and its plies. */
export const PLATING = 0.030;
export const PLIES = 4;

/** How far the skin is drawn in front of the plating, in hull widths. */
export const LIFT = 0.0018;

/** Orthonormal decal frame (T, B, N) of a surface normal, T turned by `angle`. */
export function decalFrame(normal, angle) {
  const nl = Math.hypot(normal.x, normal.y, normal.z) || 1;
  const N = [normal.x / nl, normal.y / nl, normal.z / nl];
  const flat = Math.abs(N[0]) < 0.85;
  const r = flat ? [1, 0, 0] : [0, 1, 0];
  let t = [r[1] * N[2] - r[2] * N[1], r[2] * N[0] - r[0] * N[2], r[0] * N[1] - r[1] * N[0]];
  const tl = Math.hypot(...t) || 1;
  t = t.map(x => x / tl);
  const b = [N[1] * t[2] - N[2] * t[1], N[2] * t[0] - N[0] * t[2], N[0] * t[1] - N[1] * t[0]];
  const c = Math.cos(angle), s = Math.sin(angle);
  return {
    T: [t[0] * c + b[0] * s, t[1] * c + b[1] * s, t[2] * c + b[2] * s],
    B: [-t[0] * s + b[0] * c, -t[1] * s + b[1] * c, -t[2] * s + b[2] * c],
    N
  };
}

/** The `angle` that points a decal's T along `dir` on the plate, or null for a square hit. */
export function alongAngle(normal, dir) {
  const { T, B } = decalFrame(normal, 0);
  const x = T[0] * dir[0] + T[1] * dir[1] + T[2] * dir[2];
  const y = B[0] * dir[0] + B[1] * dir[1] + B[2] * dir[2];
  return Math.hypot(x, y) > 0.08 ? Math.atan2(y, x) : null;
}

/**
 * Crater of each gun. A battery slug is light and fast and splashes a broad,
 * shallow bowl; a spinal round digs; the siege coiler's 656 kg dart drills a
 * narrow shaft with a wide spalled dish round it.
 *   size   rim radius against a heavy battery's
 *   core   depth of the pit, in armour thicknesses, falling from k0 to k1 rim radii
 *   shelf  depth of the plies spalled off round it, out to k3
 */
const GUNS = {
  light: { size: 0.72, core: 0.30, k0: 0.0, k1: 1.05, shelf: 0.10, k3: 1.35 },
  battery: { size: 0.92, core: 0.40, k0: 0.0, k1: 1.05, shelf: 0.14, k3: 1.55 },
  heavy: { size: 1.0, core: 0.46, k0: 0.0, k1: 1.05, shelf: 0.16, k3: 1.55 },
  spinal: { size: 1.08, core: 0.70, k0: 0.12, k1: 0.98, shelf: 0.20, k3: 1.65 },
  siege: { size: 1.18, core: 0.92, k0: 0.26, k1: 0.46, shelf: 0.30, k3: 1.60 },
  torpedo: { size: 1.75, core: 0.88, k0: 0.10, k1: 0.95, shelf: 0.30, k3: 1.60 }
};

/** Gun of a mark: what the recording names, else judged by the energy. */
export function gunOf(m) {
  if (GUNS[m.weapon]) return m.weapon;
  if (m.kind === 'torpedo') return 'torpedo';
  return m.energy >= 4 ? 'spinal' : 'heavy';
}

/**
 * Shape of a mark's wound on a hull `W` wide.
 * @param {Object} m     mark; `worn` 0..1 is what its panel had lost with this hit
 * @param {number} cosI  cosine of the incidence on the drawn plate (1 = square)
 * @returns {{kind, tile, H, stretch, reach, core, k0, k1, shelf, k3}} tile of the
 *   library (CraterStamps.js), H rim radius across the travel (kit units),
 *   `stretch` along it, `reach` how far marks go in rim radii, depths in
 *   armour thicknesses
 */
/** Hull width the crater sizes are stated for (a dreadnought, kit units). */
export const CALIBRE_WIDTH = 5.6;
/**
 * A round digs the same hole in any hull: what a dreadnought shrugs off tears
 * a corvette open. Drawn a little less than that, or a corvette would be
 * nothing but crater.
 */
const calibre = (W) => W * Math.pow(CALIBRE_WIDTH / W, 0.4);

const tileOf = (name, seed) => STAMP[name][0] + Math.floor(hash01(seed, 83) * STAMP[name][1]);

export function woundLook(m, cosI, W) {
  const size = 0.7 + 0.9 * m.severity;
  if (m.kind === 'scorch') return { kind: WOUND.scorch, tile: STAMP.scorch[0], H: W * 0.24 * size, stretch: 1, reach: REACH.scorch, core: 0, k0: 0, k1: 1, shelf: 0, k3: 1 };
  const g = GUNS[gunOf(m)], worn = Math.min(1, Math.max(0, m.worn || 0));
  const graze = m.strike === 'graze' || (m.kind === 'slug' && !m.penetrated && cosI < 0.42);
  // A long shallow furrow. On a worn panel even that reaches the deeper plies.
  if (graze) return { kind: WOUND.gouge, tile: STAMP.gouge[0], H: calibre(W) * 0.0185 * size, stretch: GOUGE_STRETCH, reach: REACH.gouge, core: 0.26 + 0.30 * worn, k0: 0, k1: 1.2, shelf: 0.10, k3: 1.7 };
  // An oblique round cuts an oval. A heavy penetrator less so than a slug.
  const stretch = Math.min(m.kind === 'slug' ? 2.1 : 1.45, 1 / Math.max(0.3, cosI));
  const H = calibre(W) * 0.030 * size * (m.kind === 'cookoff' ? 1.6 : g.size) * (0.9 + 0.2 * hash01(m.seed, 71)) / Math.sqrt(stretch);
  if (m.kind === 'cookoff') return { kind: WOUND.exit, tile: tileOf('exit', m.seed), H, stretch, reach: REACH.exit, core: 1.7, k0: 0.80, k1: 1.02, shelf: 0.3, k3: 1.22 };
  const gun = gunOf(m);
  if (m.penetrated) {
    return { kind: WOUND.breach, tile: tileOf(gun === 'siege' ? 'siege' : 'breach', m.seed), H: H * 1.1, stretch, reach: REACH.breach, core: 1.65, k0: gun === 'siege' ? 0.42 : 0.56, k1: 0.98, shelf: 0.30 + 0.2 * worn, k3: 1.7 };
  }
  return { kind: WOUND.dent, tile: tileOf(gun === 'siege' ? 'siege' : gun === 'spinal' || gun === 'torpedo' ? 'deep' : 'dent', m.seed), H, stretch, reach: REACH.dent, core: Math.min(0.94, g.core + 0.38 * worn), k0: g.k0, k1: g.k1, shelf: g.shelf + 0.18 * worn, k3: g.k3 };
}

/** Where a round came out on the far side: a wider hole, bent outward all round. */
export function exitLook(entry) {
  return { kind: WOUND.exit, tile: STAMP.exit[0] + entry.tile % STAMP.exit[1], H: entry.H * 1.3, stretch: 1.15, reach: REACH.exit, core: 1.7, k0: 0.80, k1: 1.05, shelf: 0.15, k3: 1.35 };
}

/** A knocked-out mount: what is left of its ring, `size` across. */
export function mountLook(size) {
  return { kind: WOUND.breach, tile: STAMP.breach[0], H: size * 0.34, stretch: 1, reach: REACH.breach, core: 1.65, k0: 0.6, k1: 1.0, shelf: 0.35, k3: 1.3 };
}

/**
 * Bent plate and torn cables of a breach as triangles.
 * @param {(p, n, far) => {p, n}|null} cast  nearest plating along -n from p
 *   ([x, y, z] arrays): the crown stands on the drawn hull and has a gap
 *   where the rim hangs over an edge
 * @param {{teeth, rows, cables, bends}} detail  of the tier (plateDetail)
 * @returns {{pos, nor, uv, code}} uv: along (0 root .. 1 tip), across
 */
export function tornPlate(center, frame, look, seed, detail, cast) {
  const pos = [], nor = [], uv = [], code = [];
  const { T, B, N } = frame, H = look.H, burst = look.kind === WOUND.exit;
  const c0 = [center.x, center.y, center.z];
  const r = (i, k) => hash01(seed, 7100 + i, k);
  const tri = (a, b, c, ua, ub, uc, kind) => {
    const e = [0, 1, 2].map(k => b[k] - a[k]), f = [0, 1, 2].map(k => c[k] - a[k]);
    const n = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]];
    const l = Math.hypot(...n);
    if (l < 1e-14) return;
    pos.push(...a, ...b, ...c); uv.push(...ua, ...ub, ...uc);
    for (let i = 0; i < 3; i++) { nor.push(n[0] / l, n[1] / l, n[2] / l); code.push(PLATE_CODE + kind); }
  };
  // The crown: a sheet standing on the rim, its height different at every
  // tooth. The shader tears the edge.
  const M = detail.teeth, ring = [];
  // (an exit tears further out than an entry: mostly short stubs, a few long tongues, gaps between)
  const high = burst ? [0.24, 0.72] : [0.16, 0.34], out = burst ? [0.20, 0.42] : [0.14, 0.24];
  const gone = burst ? 0.27 : 0.12, long = burst ? 2.2 : 1;
  for (let i = 0; i < M; i++) {
    const a = (i + 0.5 * (r(i, 0) - 0.5)) / M * Math.PI * 2, c = Math.cos(a), s = Math.sin(a);
    const away = [0, 1, 2].map(k => T[k] * c + B[k] * s);
    const rim = [0, 1, 2].map(k => c0[k] + (T[k] * c * look.stretch + B[k] * s) * H * (0.96 + 0.1 * r(i, 1)));
    const hit = cast(rim.map((x, k) => x + N[k] * 0.8 * H), N, 1.6 * H);
    const drop = hit ? [0, 1, 2].reduce((d, k) => d + (hit.p[k] - rim[k]) * N[k], 0) : 0;
    if (!hit || Math.abs(drop) > (burst ? 0.55 : 0.3) * H || r(i, 2) < gone) { ring.push(null); continue; }     // blown clean off, or no plate there
    const up = H * (high[0] + high[1] * Math.pow(r(i, 3), long)), lean = H * (out[0] + out[1] * r(i, 4)), curl = 0.4 + 0.9 * r(i, 5);
    ring.push(Array.from({ length: detail.rows + 1 }, (_, j) => {
      const f = j / detail.rows;
      const z = up * Math.sin(f * Math.PI * 0.5 * (1 + 0.45 * curl)), x = lean * f * (0.4 + (0.6 + curl) * f);
      return hit.p.map((p, k) => p + N[k] * (z - 0.02 * H) + away[k] * x);
    }));
  }
  for (let i = 0; i < M; i++) {
    const p = ring[i], q = ring[(i + 1) % M];
    if (!p || !q) continue;
    for (let j = 0; j < detail.rows; j++) {
      const v0 = j / detail.rows, v1 = (j + 1) / detail.rows;
      tri(p[j], q[j], q[j + 1], [v0, i / M], [v0, (i + 1) / M], [v1, (i + 1) / M], 0);
      tri(p[j], q[j + 1], p[j + 1], [v0, i / M], [v1, (i + 1) / M], [v1, i / M], 0);
    }
  }
  // Cables and pipe stubs pulled out through the hole. Nothing sags out here:
  // they keep the shape they were left in.
  for (let i = 0; i < detail.cables; i++) {
    const h = (k) => hash01(seed, 7300 + i, k);
    const a = h(0) * Math.PI * 2, stiff = h(1) < 0.4, len = H * (0.7 + 1.1 * h(2)), rad = H * (0.018 + 0.026 * h(3));
    const side = [0, 1, 2].map(k => T[k] * Math.cos(a) + B[k] * Math.sin(a));
    const turn = [0, 1, 2].map(k => T[k] * -Math.sin(a) + B[k] * Math.cos(a));
    const base = c0.map((x, k) => x + (T[k] * Math.cos(a) * look.stretch + B[k] * Math.sin(a)) * H * 0.62 * h(4) - N[k] * 0.1 * H);
    const bend = (h(5) - 0.5) * 2.2, over = stiff ? 0.25 : 1.1 + 0.7 * h(6);
    const at = (f) => base.map((x, k) => x + len * (N[k] * Math.sin(f * over) / over
      + side[k] * (1 - Math.cos(f * over)) / over + turn[k] * bend * f * f * 0.35 * (stiff ? 0.2 : 1)));
    let last = null;
    for (let j = 0; j <= detail.bends; j++) {
      const f = j / detail.bends, p = at(f), q = at(f + 0.02);
      const d = q.map((x, k) => x - p[k]), dl = Math.hypot(...d) || 1;
      const e = [d[1] * turn[2] - d[2] * turn[1], d[2] * turn[0] - d[0] * turn[2], d[0] * turn[1] - d[1] * turn[0]].map(x => x / dl);
      const cs = [0, 1, 2].map(s => p.map((x, k) => x + rad * (turn[k] * Math.cos(s * 2.0944) + e[k] * Math.sin(s * 2.0944))));
      if (last) for (let s = 0; s < 3; s++) {
        const n = (s + 1) % 3, u0 = (j - 1) / detail.bends;
        tri(last[s], cs[n], last[n], [u0, h(7)], [f, h(7)], [u0, h(7)], 1);
        tri(last[s], cs[s], cs[n], [u0, h(7)], [f, h(7)], [f, h(7)], 1);
      }
      last = cs;
    }
  }
  return { pos, nor, uv, code };
}

// (one object per tier: a view compares them to see whether the tier has changed)
const PLATE_DETAIL = [
  { teeth: 9, rows: 1, cables: 1, bends: 3 }, { teeth: 14, rows: 2, cables: 3, bends: 5 }, { teeth: 20, rows: 3, cables: 5, bends: 7 }
];
/** Bent plate and cables per breach on a tier. */
export const plateDetail = (preset) => PLATE_DETAIL[preset?.hullDetail ?? 2];

// ---------------------------------------------------------------------------
// The skin of one ship
// ---------------------------------------------------------------------------
const LISTS = ['aWoundA', 'aWoundB'], HITS = ['aHitA', 'aHitB', 'aHitC', 'aHitD'];
const ATTRIBUTES = [['position', 3, Float32Array], ['normal', 4, Int8Array], ...LISTS.map(n => [n, 4, Uint16Array]), ...HITS.map(n => [n, 4, Int16Array])];
const attribute = (Type, count, size) => new THREE.BufferAttribute(new Type(count * size), size, Type === Int8Array || Type === Int16Array).setUsage(THREE.DynamicDrawUsage);

function skinGeometry(capacity) {
  const g = new THREE.BufferGeometry();
  for (const [name, size, Type] of ATTRIBUTES) {
    g.setAttribute(name, attribute(Type, capacity, size));
  }
  g.setDrawRange(0, 0);
  return g;
}

/** A blank skin (shader warm-up). */
export const blankSkin = () => skinGeometry(3);

const NO_WOUND = { ids: [], near: [] };
const _topScore = new Float64Array(CELL_WOUNDS), _topWound = new Int32Array(CELL_WOUNDS);

/**
 * Table, cells and triangles of one ship's wounds. `show(n)` draws the first
 * `n` wounds of the list it was built with, in time order: a pure function of
 * `n`, whatever was shown before.
 */
export class WoundSkin {
  /**
   * @param {HullCells} cells
   * @param {number} W       hull width (kit units)
   * @param {number} count   wounds the ship will ever have
   */
  constructor(cells, W, count) {
    this.cells = cells;
    this.W = W;
    this.rows = Math.max(1, Math.min(TABLE_ROWS, count));
    this.table = new THREE.DataTexture(new Float32Array(this.rows * TEXELS * 4), TEXELS, this.rows, THREE.RGBAFormat, THREE.FloatType);
    this.table.minFilter = this.table.magFilter = THREE.NearestFilter;
    this.table.generateMipmaps = false;
    this.geometry = skinGeometry(256);
    this.vertices = 0;
    this.first = [];          // cell -> its first vertex
    this.on = [];             // cell -> wound, how near, wound, how near ... oldest first
    this.wounds = [];         // resolved, by index
    this.shown = 0;
    this._spans = [];         // [first vertex, count] rewritten since the last upload
    this._sent = 0;           // vertices whose place is on the GPU already
  }

  _room(n) {
    const g = this.geometry;
    let cap = g.attributes.position.count;
    if (this.vertices + n <= cap) return;
    while (cap < this.vertices + n) cap *= 2;
    // three keeps one GPU buffer per attribute object: release the small ones
    g.dispose();
    for (const [name, size, Type] of ATTRIBUTES) {
      const a = attribute(Type, cap, size);
      a.array.set(g.attributes[name].array);
      g.setAttribute(name, a);
    }
  }

  /** Upload what changed: places once, wound lists in as few runs as is sensible. */
  _upload() {
    if (!this._spans.length) return;
    const runs = [];
    for (const [v, n] of this._spans.sort((a, b) => a[0] - b[0])) {
      const last = runs[runs.length - 1];
      if (last && v <= last[1] + 96) last[1] = Math.max(last[1], v + n); else runs.push([v, v + n]);
    }
    if (runs.length > 40) runs.splice(0, runs.length, [runs[0][0], runs[runs.length - 1][1]]);
    this._spans = [];
    for (const [name, size] of ATTRIBUTES) {
      const a = this.geometry.attributes[name], lists = name.startsWith('aWound') || name.startsWith('aHit');
      if (!lists && this._sent === this.vertices) continue;
      for (const [v, end] of lists ? runs : [[this._sent, this.vertices]]) a.addUpdateRange(v * size, (end - v) * size);
      a.needsUpdate = true;
    }
    this._sent = this.vertices;
  }

  _cell(id) {
    let v = this.first[id];
    if (v !== undefined) return v;
    this._room(3);
    v = this.vertices;
    this.vertices += 3;
    this.first[id] = v;
    const { pos, nor } = this.cells, A = this.geometry.attributes;
    for (let i = 0; i < 3; i++) for (let k = 0; k < 3; k++) {
      const n = nor[id * 3 + k];
      A.position.array[(v + i) * 3 + k] = pos[id * 9 + i * 3 + k];
      A.normal.array[(v + i) * 4 + k] = Math.round(n * 127);
    }
    return v;
  }

  /**
   * Hand over wound `i` of the list (once, in any order). Null: it left no mark.
   * @param {{t, p, frame, look, sev, seed, burn, frost, patch, plate}} w
   *   patch: set for a hit on a fitting outside the hull kit: gets a plate of its own where the hull has none
   */
  set(i, w) {
    if (this.wounds[i]) return;
    if (!w) { this.wounds[i] = NO_WOUND; return; }
    const { look, frame } = w, reach = look.H * look.reach;
    let touched = this.cells.touch(w.p, frame, reach, look.stretch);
    if (!touched.ids.length && (w.patch !== undefined || !this.cells.parts.length)) {
      const ids = this.cells.patch(w.p, frame, look.H * 1.5);
      touched = { ids, near: ids.map(() => 0) };
      w.free = true;
    }
    w.ids = touched.ids; w.near = touched.near.map(x => x / look.H);
    if (w.plate?.pos.length) {
      const n = w.plate.pos.length / 3, v = this.vertices;
      this._room(n);
      this.vertices += n;
      const A = this.geometry.attributes;
      A.position.array.set(w.plate.pos, v * 3);
      for (let j = 0; j < n; j++) for (let k = 0; k < 3; k++) A.normal.array[(v + j) * 4 + k] = Math.round(w.plate.nor[j * 3 + k] * 127);
      w.plateAt = v;
    }
    this.wounds[i] = w;
  }

  _row(i) {
    const w = this.wounds[i];
    if (w === NO_WOUND) return;
    const { look, frame } = w, D = this.table.image.data, o = (i % this.rows) * TEXELS * 4;
    const { u, v } = this._axes(w);
    D.set([
      w.t, w.sev, (look.core + look.shelf) * PLATING * this.W, w.frost || 0,
      u[0], u[1], u[2], w.seed,
      v[0], v[1], v[2], look.H,
      w.p.x, w.p.y, w.p.z, look.reach,
      ...(w.burn || [0, 1, 0]), w.free ? 1 : 0,
      frame.N[0], frame.N[1], frame.N[2], look.kind
    ], o);
    this.table.needsUpdate = true;
  }

  /** Tile coordinates per kit unit along the hull's axes: across the plate, half of all wounds mirrored. */
  _axes(w) {
    if (w.u) return w;
    const { look, frame } = w, k = 1 / (look.H * look.reach), flip = hash01(w.seed, 89) < 0.5 ? -k : k;
    w.u = frame.T.map(x => x * k / look.stretch);
    w.v = frame.B.map(x => x * flip);
    w.n = frame.N.map(x => x * k);
    return w;
  }

  /** Where the corners of a cell lie in the tile of wound `i` (slot `j` of its list). */
  _place(i, j, vertex) {
    const { u, v, n, p } = this._axes(this.wounds[i]), A = this.geometry.attributes;
    const P = A.position.array, out = A[HITS[j >> 1]].array;
    for (let c = vertex; c < vertex + 3; c++) {
      const x = P[c * 3] - p.x, y = P[c * 3 + 1] - p.y, z = P[c * 3 + 2] - p.z;
      let a = x * u[0] + y * u[1] + z * u[2], b = x * v[0] + y * v[1] + z * v[2];
      // Off the struck plate the way down counts too; what stands up above it (a pipe, a rail) is spared
      const h = x * n[0] + y * n[1] + z * n[2], r = Math.hypot(a, b) + 1e-9;
      const far = (h > 0 ? 2.4 * h : -0.9 * h) / r, k = Math.min(1 + far, HIT_RANGE / Math.max(Math.abs(a), Math.abs(b), 1e-9));
      a *= k; b *= k;
      out[c * 4 + (j & 1) * 2] = Math.round(a / HIT_RANGE * 32767);
      out[c * 4 + (j & 1) * 2 + 1] = Math.round(b / HIT_RANGE * 32767);
    }
  }

  /** How much a wound matters to a cell: pits before their surroundings, the freshest always. */
  _score(i, near) {
    if (i >= this.shown - 2) return 100 + i;
    const { look } = this.wounds[i], size = look.H / this.W;
    if (look.kind === WOUND.scorch) return 1 - near + size;
    return near < look.k3 ? 10 + (look.core + look.shelf) * (1 - near / look.k3) + 20 * size : Math.max(0, 1 - (near - look.k3) / (look.reach - look.k3)) + 5 * size;
  }

  /** Name the wounds that matter most to a cell, the first of them first (of two equals the later one). */
  _pick(id) {
    const v = this._cell(id), list = this.on[id];
    let n = 0;
    for (let e = 0; e < list.length; e += 2) {      // (every cell of a hit comes by here: no garbage)
      const i = list[e], score = this._score(i, list[e + 1]);
      let at = n;
      while (at > 0 && score >= _topScore[at - 1]) at--;
      if (at >= CELL_WOUNDS) continue;
      n = Math.min(n + 1, CELL_WOUNDS);
      for (let j = n - 1; j > at; j--) { _topScore[j] = _topScore[j - 1]; _topWound[j] = _topWound[j - 1]; }
      _topScore[at] = score; _topWound[at] = i;
    }
    const A = this.geometry.attributes.aWoundA.array, B = this.geometry.attributes.aWoundB.array;
    for (let j = 0; j < CELL_WOUNDS; j++) {
      const i = _topWound[j], code = j < n ? i % this.rows + 1 + TILE_CODE * this.wounds[i].look.tile : 0, out = j < 4 ? A : B, o = v * 4 + (j & 3);
      out[o] = out[o + 4] = out[o + 8] = code;
      if (j < n) this._place(i, j, v);
    }
    this._spans.push([v, 3]);
  }

  _plate(i, on) {
    const { plate, plateAt: v } = this.wounds[i];
    if (v === undefined) return;
    const A = this.geometry.attributes.aWoundA.array, n = plate.code.length;
    for (let j = 0; j < n; j++) {
      A[(v + j) * 4] = on ? i % this.rows + 1 : 0;
      A[(v + j) * 4 + 1] = plate.code[j];
      A[(v + j) * 4 + 2] = Math.round(plate.uv[j * 2] * UV_SCALE);
      A[(v + j) * 4 + 3] = Math.round(plate.uv[j * 2 + 1] * UV_SCALE);
    }
    this._spans.push([v, n]);
  }

  /** Draw wounds 0..n-1 (all handed over before). */
  show(n) {
    if (n === this.shown) return;
    const before = this.shown, dirty = new Set();
    // Later wounds than the table has rows push out the oldest: then start over
    const over = Math.max(n, before) > this.rows;
    const keep = over ? 0 : Math.min(n, before), first = over ? Math.max(0, n - this.rows) : keep;
    for (let i = over ? Math.max(0, before - this.rows) : keep; i < before; i++) {
      this._plate(i, false);
      for (const id of this.wounds[i].ids) dirty.add(id);
    }
    for (const id of dirty) {
      const list = this.on[id];
      let end = list.length;
      while (end && (over || list[end - 2] >= keep)) end -= 2;
      list.length = end;
    }
    this.shown = n;
    for (let i = first; i < n; i++) {
      this._row(i);
      this._plate(i, true);
      const { ids, near } = this.wounds[i];
      for (let j = 0; j < ids.length; j++) {
        (this.on[ids[j]] ||= []).push(i, near[j]);
        dirty.add(ids[j]);
      }
    }
    // the freshest always show (_score): those that were, and those that are now
    for (const m of [before, n]) for (let i = Math.max(first && over ? first : 0, m - 2); i < Math.min(m, n); i++) for (const id of this.wounds[i].ids) dirty.add(id);
    for (const id of dirty) this._pick(id);
    this.geometry.setDrawRange(0, this.vertices);
    this._upload();
  }

  /**
   * The skin as it stands over some of the hull's parts, as a mesh of its own:
   * a torn-off section takes its wounds along (still in the hull's axes, and
   * read from the same table). Null where nothing hit.
   * @param {Set} parts  hull kit parts
   * @param {?function} keep  (x, y, z) -> whether the section still has that place (a part may be torn in two)
   */
  section(parts, keep = null) {
    const { cells, wounds, shown } = this, runs = [];
    const at = this.geometry.attributes.position.array;
    const has = (id) => {
      if (!parts.has(cells.parts[cells.part[id]])) return false;
      const v = this.first[id] * 3, mid = c => (at[v + c] + at[v + 3 + c] + at[v + 6 + c]) / 3;
      return !keep || keep(mid(0), mid(1), mid(2));
    };
    for (const id in this.on) if (this.on[id].length && has(id)) runs.push([this.first[id], 3]);
    if (!runs.length) return null;
    for (let i = Math.max(0, shown - this.rows); i < shown; i++) {
      const w = wounds[i];
      if (w.plateAt !== undefined && has(w.ids[0])) runs.push([w.plateAt, w.plate.code.length]);
    }
    const g = skinGeometry(runs.reduce((n, r) => n + r[1], 0));
    for (const [name, size] of ATTRIBUTES) {
      const from = this.geometry.attributes[name].array, to = g.attributes[name].array;
      let at = 0;
      for (const [v, n] of runs) { to.set(from.subarray(v * size, (v + n) * size), at); at += n * size; }
    }
    g.setDrawRange(0, g.attributes.position.count);
    return g;
  }

  dispose() {
    this.geometry.dispose();
    this.table.dispose();
  }
}


// ---------------------------------------------------------------------------
// Material
// ---------------------------------------------------------------------------
/**
 * One copy of a piece of shader for each wound a cell knows. Written out, not
 * looped over an array: Chrome and Edge on Windows hand every shader to
 * Direct3D, which cannot index what the vertex stage passes on and unrolls
 * every loop over an array. This skin took it 90 seconds that way, with the
 * page frozen, and then the browser took the 3D view away
 * (scripts/check_windows_viewer.py).
 */
const eachWound = (body) => Array.from({ length: CELL_WOUNDS }, (_, i) =>
  i < 4 ? body(i) : `\n#if WOUNDS > ${i}\n${body(i)}\n#endif\n`).join('\n');
/** Wound i as the vertex stage passes it on: its code, and its place in its tile. */
const codeOf = (i) => `vWound${i < 4 ? 'A' : 'B'}.${'xyzw'[i % 4]}`;
const hitOf = (i) => `vHit${i >> 1}.${i % 2 ? 'zw' : 'xy'}`;

const VERTEX_PARS = /* glsl */`
  uniform float uW;
  ${HEAT_GLSL}
  attribute vec4 aWoundA;    // wounds that reach this cell (table row + 1 + ${TILE_CODE} tile), the
  attribute vec4 aWoundB;    // ones that matter most first; bent plate: row, code, along, across
  attribute vec4 aHitA;      // and where the vertex lies in the tile of each, two by two
  attribute vec4 aHitB;
  #if WOUNDS > 4
    attribute vec4 aHitC;
    attribute vec4 aHitD;
    varying vec4 vWoundB;
  #endif
  varying vec3 vAt;
  varying vec3 vFace;
  varying vec4 vWoundA;
  varying vec4 vHit0;
  varying vec4 vHit1;
  #if WOUNDS > 4
    varying vec4 vHit2;
  #endif
  #if WOUNDS > 6
    varying vec4 vHit3;
  #endif
`;
const VERTEX_MAIN = /* glsl */`
  vAt = position;
  vFace = normal;
  vWoundA = aWoundA;
  vHit0 = aHitA * ${HIT_RANGE.toFixed(1)};
  vHit1 = aHitB * ${HIT_RANGE.toFixed(1)};
  #if WOUNDS > 4
    vWoundB = aWoundB;
    vHit2 = aHitC * ${HIT_RANGE.toFixed(1)};
  #endif
  #if WOUNDS > 6
    vHit3 = aHitD * ${HIT_RANGE.toFixed(1)};
  #endif
`;

const FRAGMENT_PARS = /* glsl */`
  uniform sampler2D uTable;
  uniform sampler2D uShard;
  uniform sampler2D uRelief;     // CraterStamps.js
  uniform sampler2D uSurface;
  uniform float uStampLod;       // log2 of a tile's half width in texels
  uniform vec2 uTexel;           // 1 / table size
  uniform float uShardPx;
  uniform float uNow;
  uniform float uFail;
  uniform float uW;
  uniform vec3 uEyeL;            // camera and sun in the hull's own axes
  uniform vec3 uSunL;
  uniform mat3 uToView;
  uniform vec3 uSunColor;
  varying vec3 vAt;
  varying vec3 vFace;
  varying vec4 vWoundA;
  #if WOUNDS > 4
    varying vec4 vWoundB;
  #endif
  varying vec4 vHit0;
  varying vec4 vHit1;
  #if WOUNDS > 4
    varying vec4 vHit2;
  #endif
  #if WOUNDS > 6
    varying vec4 vHit3;
  #endif
  ${HEAT_GLSL}
  ${STAMP_GLSL}
  #define PLATE (${PLATING.toFixed(4)} * uW)
  #define PLY (PLATE / ${PLIES.toFixed(1)})

  // Of every wound: its table row (0: it leaves the pixel alone), the middle of
  // its tile in the library, its place in the tile with the level of detail and
  // greatest depth, tile coordinates per pixel right and up, and per unit along
  // the hull's axes (inside pits only); what lookAt read of it, its table entry
  // with the age for the time of the hit (negative: nothing of it here)
  ${eachWound(i => `float wRow${i}; vec2 wTile${i}; vec4 wAt${i}, wPix${i}, wRead${i}, wLife${i}; vec3 wAcross${i}, wDown${i};`)}
  // The hole nearest to the pixel
  vec4 hPos, hTan, hBin, hNor, hLife;
  float hRow;
  vec3 gU, gV;                   // the facet's texture axes
  float gLod;
  // What all wounds together leave of the plate at one point
  float gDepth, gCoat, gFilm, gHeat, gGlaze, gSplash, gTone, gRime, gAge;
  vec2 gSlope;                   // of the depth, per pixel right and up
  bool gMoved;                   // went down into a pit, away from the pixel's own place

  vec4 woundTexel(float row, float i) { return texture2DLodEXT(uTable, vec2((i + 0.5) * uTexel.x, (row - 0.5) * uTexel.y), 0.0); }
  vec4 shardAt(vec2 uv, float scale) { return texture2DLodEXT(uShard, uv * scale, clamp(gLod + log2(max(scale, 1e-3)), 0.0, 7.0)); }
  vec2 onFacet(vec3 at) { return vec2(dot(at, gU), dot(at, gV)); }
  float cubeRoot(float x) { return pow(max(x, 0.0), 0.33333); }

  void findWound(float code, vec2 q, out float row, out vec2 tile, out vec4 at, out vec4 px) {
    code = floor(code + 0.5);
    float n = floor(code / ${TILE_CODE.toFixed(1)});
    row = code - ${TILE_CODE.toFixed(1)} * n;
    tile = stampTile(n);
    px = vec4(dFdx(q), dFdy(q));
    at = vec4(q, clamp(0.5 * log2(max(max(dot(px.xy, px.xy), dot(px.zw, px.zw)), 1e-12)) + uStampLod, 0.0, 4.0), 0.0);
  }
  void findWounds() {
    ${eachWound(i => `findWound(${codeOf(i)}, ${hitOf(i)}, wRow${i}, wTile${i}, wAt${i}, wPix${i}); wAcross${i} = wDown${i} = vec3(0.0);`)}
  }

  // First look at the pixel's own place: is there anything, and how deep?
  float mSum, mLift, mDeepest, mBest;
  vec2 mSlope, mRise;
  void lookAt(float row, vec2 tile, inout vec4 where, out vec4 read, out vec4 life) {
    read = vec4(0.5, 0.5, 0.2, 0.0);
    life = vec4(-1.0, 0.0, 0.0, 0.0);
    if (row > 0.5 && max(abs(where.x), abs(where.y)) < 1.0) {
      read = texture2DLodEXT(uRelief, stampAt(tile, where.xy), where.z);
      if (read.a >= 0.012 || abs(read.b - 0.2) >= 0.006) {
        life = woundTexel(row, 0.0);
        life.x = uNow - life.x;
        if (life.x >= 0.0) {                          // (resolved a moment ahead of its hit)
          where.w = life.z;
          float d = max(stampDepth(read.b), 0.0) * life.z;
          mSum += d * d * d;
          gCoat = max(gCoat, read.a);
        }
      }
    }
  }
  void lookAtWounds() {
    mSum = gCoat = 0.0;
    ${eachWound(i => `lookAt(wRow${i}, wTile${i}, wAt${i}, wRead${i}, wLife${i});`)}
    gDepth = cubeRoot(mSum);
  }

  // All wounds together at a point 'off' away from there on the plate. Once in
  // the whole shader: this is the long part
  void addWound(vec3 off, float row, vec2 tile, vec4 px, vec4 where, vec4 s, vec4 life, vec3 across, vec3 down) {
    if (life.x >= 0.0) {
      vec2 q = where.xy + vec2(dot(off, across), dot(off, down)), at = stampAt(tile, q);
      if (gMoved) s = max(abs(q.x), abs(q.y)) < 1.0 ? texture2DLodEXT(uRelief, at, where.z) : vec4(0.5, 0.5, 0.2, 0.0);
      if (s.a >= 0.012 || abs(s.b - 0.2) >= 0.006) {
        float d = stampDepth(s.b) * life.z;
        vec2 g = stampSlope(s.rg) * life.z;
        g = vec2(dot(g, px.xy), dot(g, px.zw));
        if (d > 0.0) { mSum += d * d * d; mSlope += d * d * g; } else if (d < mLift) { mLift = d; mRise = g; }
        gFilm *= 1.0 - 0.95 * min(2.0 * s.a, 1.0) * smoothstep(0.0, 1.2, life.x);
        float hot = craterHeatF(life.x, life.y);
        if (s.a > mBest || hot > 0.03) {
          vec4 m = texture2DLodEXT(uSurface, at, where.z);
          gHeat = max(gHeat, hot * m.r) + 0.3 * min(gHeat, hot * m.r);
          if (s.a > mBest) { mBest = s.a; gGlaze = m.g; gSplash = m.b; gTone = m.a; gAge = life.x; }
        }
        // air that froze on the plate round a breach once it was cold
        if (life.w > 0.0) gRime = max(gRime, life.w * clamp(1.0 - 3.0 * hot, 0.0, 1.0) * smoothstep(0.8, 4.0, life.x) * exp(-life.x / 55.0) * smoothstep(0.16, 0.34, s.a) * (1.0 - smoothstep(0.50, 0.62, s.a)));
        gCoat = max(gCoat, s.a);
        if (life.z > PLATE && d > mDeepest) { mDeepest = d; hRow = row; }
      }
    }
  }
  void gather(vec3 off) {
    mSum = mLift = mBest = 0.0; mDeepest = PLATE * 0.02;
    mSlope = mRise = vec2(0.0);
    gCoat = gHeat = gGlaze = gSplash = gRime = 0.0;
    gFilm = 1.0; gTone = 0.5; gAge = 1e3;
    ${eachWound(i => `addWound(off, wRow${i}, wTile${i}, wPix${i}, wAt${i}, wRead${i}, wLife${i}, wAcross${i}, wDown${i});`)}
    gDepth = cubeRoot(mSum);
    gSlope = mSum > 0.0 ? mSlope / max(gDepth * gDepth, 1e-12) : vec2(0.0);
    // a raised lip only stands where no other wound has dug it away
    float stands = 1.0 - smoothstep(0.0, 0.5 * PLY, gDepth);
    gDepth += mLift * stands;
    gSlope += mRise * stands;
  }
  // Depth of one wound there, cubed
  float cubeAt(vec2 q, vec2 tile, vec4 where) {
    float d = 0.0;
    if (where.w > 0.0 && max(abs(q.x), abs(q.y)) < 1.0) d = max(stampDepth(texture2DLodEXT(uRelief, stampAt(tile, q), where.z).b), 0.0) * where.w;
    return d * d * d;
  }
  float depthAt(vec3 off) {
    float sum = 0.0;
    ${eachWound(i => `sum += cubeAt(wAt${i}.xy + vec2(dot(off, wAcross${i}), dot(off, wDown${i})), wTile${i}, wAt${i});`)}
    return cubeRoot(sum);
  }

  // -- what is left inside --------------------------------------------------
  float fireOf(float row, float age, float seed) {
    vec4 b = woundTexel(row, 4.0);
    float again = uFail * uFail * b.z;
    // DamageTimeline.breachBurn, brighter: down here it is seen from close by
    return clamp(max(1.8 * b.x * exp(-max(age, 0.0) / max(b.y, 0.05)), 1.1 * again), 0.0, 1.0) * dmgFlicker(uNow, seed);
  }
  // Into the ship from 'from' (inner face of the armour) along the eye ray:
  // the hull is a grid of compartments, the spall cone has cleared a way
  vec3 compartments(vec3 from, vec3 dir, float burn) {
    vec3 room = uW * vec3(0.105, 0.058, 0.082);
    vec3 c = hPos.xyz, axis = -hNor.xyz;
    float H = hBin.w, age = hLife.x, sev = hLife.y, seed = hTan.w;
    vec3 way = vec3(dir.x < 0.0 ? min(dir.x, -1e-3) : max(dir.x, 1e-3), dir.y < 0.0 ? min(dir.y, -1e-3) : max(dir.y, 1e-3), dir.z < 0.0 ? min(dir.z, -1e-3) : max(dir.z, 1e-3));
    vec3 ahead = step(vec3(0.0), way);
    float cleared = H * (1.6 + 1.9 * min(sev, 1.4)), t = 0.0;
    vec3 fireAt = c + axis * 0.75 * cleared;
    float warm = craterHeatF(age, sev);
    vec3 col = vec3(0.0);
    for (int j = 0; j < ROOMS; j++) {
      vec3 in0 = from + way * (t + 0.004 * uW);
      vec3 tt = ((floor(in0 / room) + ahead) * room - from) / way;
      bool ax = tt.x <= tt.y && tt.x <= tt.z, ay = !ax && tt.y <= tt.z;
      t = ax ? tt.x : ay ? tt.y : tt.z;
      vec3 at = from + way * t;
      vec3 wn = ax ? vec3(1.0 - 2.0 * ahead.x, 0.0, 0.0) : ay ? vec3(0.0, 1.0 - 2.0 * ahead.y, 0.0) : vec3(0.0, 0.0, 1.0 - 2.0 * ahead.z);
      vec2 uv = ax ? at.zy : ay ? at.zx : at.xy;
      float deep = dot(at - c, axis), off = length(at - c - axis * deep);
      vec4 s = shardAt(uv + 0.37 * seed, 5.0 / uW);
      vec4 fine = shardAt(uv - 0.19 * seed, 19.0 / uW);
      // 1 on the torn edge, less inside the cone
      float edge = off / (0.92 * H + 0.30 * min(deep, cleared)) + 0.85 * (s.g - 0.5) + 0.4 * (s.a - 0.32) + 0.8 * max(0.0, deep - cleared) / H;
      // frames and stringers outlast the plate between them
      vec2 bay = abs(fract(uv / (0.0195 * uW)) - 0.5);
      float rib = smoothstep(0.40, 0.43, max(bay.x, bay.y));
      float solid = max(step(1.0, edge), rib * step(0.52 + 0.3 * s.r, edge));
      if (solid < 0.5 && j < ROOMS - 1) continue;
      float torn = 1.0 - smoothstep(0.0, 0.30, edge - 1.0 + 0.48 * rib);
      vec3 base = mix(ay ? vec3(0.095, 0.094, 0.092) : vec3(0.070, 0.077, 0.088), vec3(0.17, 0.168, 0.165), rib);
      base *= 0.45 + 1.1 * fine.b;
      base = mix(base, s.g > 0.62 ? vec3(0.21, 0.085, 0.022) : vec3(0.12, 0.13, 0.10), 0.7 * step(0.86, fine.g) * (1.0 - rib));   // lagged pipes, lockers
      base = mix(base, vec3(0.30, 0.29, 0.28) * (0.4 + fine.b), 0.8 * torn);
      base *= 1.0 - 0.55 * smoothstep(1.7, 0.8, edge) * (1.0 - torn);                                          // soot along the cone
      // Light: the sun through the hole, the fire, the ship's own lamps
      float sunN = dot(uSunL, -axis);
      vec3 up = at + uSunL * (deep / max(sunN, 0.12)) - c;
      float shaft = sunN > 0.03 ? (1.0 - smoothstep(0.62, 0.95, length(vec2(dot(up, hTan.xyz), dot(up, hBin.xyz))) * hPos.w)) * max(dot(wn, uSunL), 0.0) : 0.0;
      vec3 toFire = fireAt - at;
      float glow = burn * (0.10 + 1.5 / (1.0 + dot(toFire, toFire) / (1.7 * H * H))) * (0.55 + 0.45 * dot(wn, dmgDir(toFire)));
      vec3 cell = floor((at + wn * 0.02 * uW) / room);
      float lampId = dmgHash(dot(cell, vec3(3.7, 17.3, 7.9)) + 0.31);
      float beat = dmgHash(floor(uNow * 11.0) + lampId * 91.0);
      float power = exp(-age / (14.0 + 50.0 * dmgHash(lampId * 37.0)));
      float lamp = step(0.42, lampId) * (lampId > 0.78 ? step(0.35, beat) : 1.0) * smoothstep(0.05, 0.3, power) * (0.35 + 0.65 * power);
      vec3 lampC = lampId > 0.78 ? vec3(0.75, 0.95, 1.25) : lampId > 0.6 ? vec3(1.5, 0.24, 0.10) : vec3(1.35, 0.80, 0.36);
      vec3 mid = (cell + 0.5) * room - at;
      float lit = lamp * 0.85 / (1.0 + 9.0 * dot(mid, mid) / dot(room, room));
      col = base * (uSunColor * shaft + vec3(3.6, 1.05, 0.17) * glow + lampC * lit + vec3(0.030, 0.037, 0.052));
      float hot = warm * (0.25 + 0.75 * torn + 0.45 * smoothstep(0.5, 1.0, deep / cleared)) * (0.55 + 0.8 * s.a) + 0.30 * burn * torn;
      hot += 0.5 * burn * smoothstep(0.55, 0.85, s.a) * smoothstep(0.3, 1.0, deep / cleared);
      col += heatRamp(hot) * smoothstep(0.05, 0.2, hot);
      break;
    }
    return col * exp(-0.16 * t / H);
  }
`;

// Runs in place of <color_fragment>: everything the lighting needs
const FRAGMENT_MAIN = /* glsl */`
  float gRough = 0.9, gMetal = 0.1, gSun = 1.0, gAir = 1.0, gGloss = 1.0, gAlpha = 0.0;
  vec3 gGlow = vec3(0.0), gNormal;
  {
    if (vWoundA.x < 0.5) discard;
    vec3 face = dmgDir(vFace), eye = dmgDir(uEyeL - vAt);
    float facing = dot(face, eye);
    vec3 right = dFdx(vAt), upward = dFdy(vAt);
    float pix = max(length(right), length(upward));
    gLod = log2(max(pix * uShardPx, 1e-6)) - 0.6;
    vec3 an = abs(face);
    bool side = an.x >= an.y && an.x >= an.z, deck = an.y >= an.z;
    gU = side || deck ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    gV = deck && !side ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);

    if (vWoundA.y > ${(PLATE_CODE - 1).toFixed(1)}) {
      // Bent plate and cables
      float row = floor(vWoundA.x + 0.5);
      vec4 life = woundTexel(row, 0.0);
      float age = uNow - life.x, seed = woundTexel(row, 1.0).w;
      if (age < 0.0) discard;
      if (facing < 0.0) face = -face;
      vec2 uv = vWoundA.zw / ${UV_SCALE.toFixed(1)};
      float heat = craterHeatF(age, life.y), fire = fireOf(row, age, seed);
      vec4 grit = shardAt(onFacet(vAt), 21.0 / uW);
      gAlpha = 1.0;
      gNormal = face;
      if (vWoundA.y < ${(PLATE_CODE + 0.5).toFixed(1)}) {
        // Torn along the rim: long teeth between cracks that run nearly to the root
        float round = uv.y * ${TEETH_REPEAT.toFixed(1)};
        vec4 tear = texture2DLodEXT(uShard, vec2(round + 0.05 * uv.x, 0.071 * seed + 0.06 * uv.x), 1.0);
        vec4 nick = texture2DLodEXT(uShard, vec2(round * 3.0, 0.131 * seed + 0.10 * uv.x), 1.0);
        float edge = uv.x - (0.08 + (0.45 + 0.85 * tear.g) * clamp(1.7 * tear.r - 0.02, 0.0, 1.0) + 0.20 * (nick.g - 0.5) + 0.12 * nick.a);
        if (edge > 0.0) discard;
        float lip = smoothstep(-0.10, -0.015, edge);
        // blackened towards the hole, bare and scored further out
        float scored = smoothstep(0.35, 0.75, shardAt(onFacet(vAt), 9.0 / uW).a);
        diffuseColor.rgb = mix(vec3(0.030, 0.029, 0.030), vec3(0.150, 0.155, 0.168), clamp(1.5 * uv.x + 0.45 * scored - 0.25, 0.0, 1.0)) * (0.8 + 0.4 * grit.b) + 0.07 * lip;
        gMetal = 0.55; gRough = 0.48 + 0.3 * grit.b;
        gNormal = dmgDir(face + (tear.g - 0.5) * 0.35 * gU + (nick.g - 0.5) * 0.35 * gV + (scored - 0.4) * 0.12 * gV);
        // hot where it was sheared and bent, at the root; the tongue itself stays dark but for its torn edge
        float h = heat * (1.0 - 0.90 * smoothstep(0.02, 0.50 + 0.25 * tear.g, uv.x) + 0.10 * lip) * (0.75 + 0.5 * scored);
        diffuseColor.rgb *= 1.0 - 0.8 * smoothstep(0.10, 0.45, h);
        gGlow = heatRamp(h) * smoothstep(0.10, 0.32, h) + diffuseColor.rgb * vec3(5.0, 1.45, 0.25) * fire * (1.0 - uv.x) * (1.0 - uv.x);
      } else {
        vec3 wire = uv.y < 0.3 ? vec3(0.26, 0.10, 0.025) : uv.y < 0.62 ? vec3(0.030, 0.031, 0.034) : vec3(0.21, 0.20, 0.19);
        float end = smoothstep(0.72, 0.98, uv.x);
        diffuseColor.rgb = mix(wire, vec3(0.38, 0.20, 0.10), end) * (0.5 + 0.8 * grit.b);
        gMetal = uv.y < 0.62 ? 0.75 * end : 0.8; gRough = 0.55;
        float h = heat * (0.25 + 0.6 * end);
        diffuseColor.rgb *= 1.0 - 0.8 * smoothstep(0.10, 0.45, h);
        gGlow = heatRamp(h) * smoothstep(0.10, 0.32, h) + diffuseColor.rgb * vec3(4.0, 1.2, 0.2) * fire * (1.0 - uv.x);
      }
    } else {
      if (facing <= 0.0) discard;
      findWounds();
      hRow = 0.0;
      lookAtWounds();
      if (gCoat < 0.012) discard;
      vec3 at = vAt, off = vec3(0.0);
      float deep = 0.0, floorAt = 1e3 * PLATE;
      gMoved = false;
      bool open = gDepth >= 0.97 * PLATE;

      // Inside a pit: down into the relief along the eye ray, and what stands
      // between the point reached and the sun
      if (gDepth > 0.10 * PLATE && pix < 0.02 * uW) {
        ${eachWound(i => `if (wAt${i}.w > 0.0) { wAcross${i} = woundTexel(wRow${i}, 1.0).xyz; wDown${i} = woundTexel(wRow${i}, 2.0).xyz; deep = max(deep, wAt${i}.w); }`)}
        vec3 slope = -(eye - face * facing) / max(facing, 0.22);
        #if STEPS > 0
          float dz = min(1.06 * deep, PLATE) / float(STEPS), zp = 0.0, Dp = gDepth, z = PLATE;
          open = true;
          for (int j = 1; j <= STEPS; j++) {
            float zj = dz * float(j), Dj = depthAt(slope * zj);
            if (Dj <= zj) {
              float a = Dp - zp;
              z = zp + dz * clamp(a / max(a + zj - Dj, 1e-6), 0.0, 1.0);
              open = false;
              break;
            }
            zp = zj; Dp = Dj;
          }
          if (open && deep < PLATE) { open = false; z = deep; }
          off = slope * z;
          at += off;
          gMoved = true;
          if (!open) floorAt = z + 0.15 * PLY;
        #endif
      }
      gather(off);
      gDepth = min(gDepth, floorAt);
      if (deep > 0.0) {
        float sunUp = dot(uSunL, face), z0 = min(gDepth, PLATE);
        vec3 climb = (uSunL - face * sunUp) / max(sunUp, 0.12);
        if (!open && sunUp > 0.02 && z0 > 0.3 * PLY) {
          float block = 0.0;
          for (int j = 1; j <= SHADE; j++) {
            float up = z0 * float(j) / float(SHADE + 1);
            block = max(block, (z0 - up - depthAt(off + climb * up)) / PLY);
          }
          gSun = 1.0 - smoothstep(0.10, 0.75, block);
        }
      }

      if (open && hRow > 0.5) {
        hTan = woundTexel(hRow, 1.0); hBin = woundTexel(hRow, 2.0); hPos = woundTexel(hRow, 3.0); hNor = woundTexel(hRow, 5.0);
        hLife = woundTexel(hRow, 0.0);
        hLife.x = uNow - hLife.x;
        diffuseColor.rgb = vec3(0.0);
        gGlow = compartments(at - face * PLATE, -eye, fireOf(hRow, hLife.x, hTan.w));
        gNormal = face; gSun = gAir = gGloss = 0.0; gAlpha = 1.0;
      } else {
        // The relief's slope on this facet, from what it does from pixel to pixel
        vec3 r1 = cross(upward, face), r2 = cross(face, right);
        float det = dot(right, r1);
        vec3 lean = (gSlope.x * r1 + gSlope.y * r2) / (abs(det) > 1e-14 ? det : 1e-14);
        float steep = length(lean);
        lean *= min(1.0, 2.8 / max(steep, 1e-4));
        float wall = smoothstep(0.55, 1.7, steep), z = max(gDepth, 0.0), depth = clamp(z / PLATE, 0.0, 1.0);
        vec4 grit = shardAt(onFacet(at), 23.0 / uW);
        float pit = smoothstep(0.03, 0.40, z / PLY), raised = smoothstep(0.02, 0.35, -gDepth / PLY);

        // The paint ends at a broken edge: sharp as long as a pixel can show it
        float soft = mix(0.018, 0.22, clamp(gLod - 2.2, 0.0, 1.0));
        float bare = smoothstep(0.5 - soft, 0.5 + soft, gCoat + 0.05 * (grit.b - 0.5)) * smoothstep(0.0, 0.12, gAge);
        float chipped = bare * (1.0 - smoothstep(0.5 + soft, 0.56 + soft, gCoat)), soot = 1.0 - gFilm;
        float splash = gSplash * smoothstep(0.0, 0.2, gAge);

        // Skin: scoured steel, tinted where it ran hot. Under it plies of
        // metal and composite in turn; melt has glazed the floor of the pit
        float layer = z / PLY + 1.3 * (gTone - 0.5) + 0.35 * (grit.b - 0.5), metalPly = smoothstep(0.35, 0.65, abs(fract(0.5 * layer + 0.25) - 0.5) * 2.0);
        vec3 skin = vec3(0.225, 0.226, 0.232) * (0.45 + 0.75 * gTone + 0.35 * (grit.b - 0.5));
        float temper = smoothstep(0.56, 0.70, gCoat) * (1.0 - pit);
        skin *= mix(vec3(1.0), mix(vec3(1.12, 0.93, 0.70), vec3(0.74, 0.80, 1.06), smoothstep(0.66, 0.84, gCoat + 0.10 * (gTone - 0.5))), 0.55 * temper);
        vec3 ply = mix(vec3(0.088, 0.081, 0.074), vec3(0.158, 0.158, 0.163), metalPly) * (0.60 + 0.55 * gTone + 0.40 * grit.b);
        // broken laminate shows its thin sheets on edge, here and there
        float sheets = smoothstep(0.25, 0.75, abs(fract(3.0 * layer) - 0.5) * 2.0) * (1.0 - smoothstep(0.10, 0.40, pix / PLY));
        ply *= 1.0 + 0.30 * wall * (sheets - 0.5) * smoothstep(0.35, 0.65, gTone + 0.4 * (grit.a - 0.3));
        ply = mix(ply, vec3(0.092, 0.088, 0.088), 0.65 * gGlaze);
        ply *= mix(1.25, 0.42, smoothstep(0.05, 0.90, depth));
        vec3 metal = mix(skin, ply, pit);
        gMetal = mix(0.34, mix(0.10 + 0.32 * metalPly, 0.42, gGlaze), pit);
        gRough = mix(0.58 + 0.28 * grit.g, mix(0.92 - 0.24 * metalPly, 0.46 + 0.24 * grit.b, gGlaze), pit);
        // the curled rim was molten and is clean
        metal = mix(metal, vec3(0.34, 0.335, 0.33) * (0.7 + 0.5 * grit.b), 0.75 * raised);
        gMetal = mix(gMetal, 0.55, raised); gRough = mix(gRough, 0.44 + 0.2 * grit.g, raised);
        metal *= 1.0 - 0.55 * soot * (1.0 - pit) * (1.0 - raised) * smoothstep(0.62, 0.50, gCoat);
        metal += 0.13 * chipped * grit.b;            // the coat's broken edge

        // Put together, from the paint up
        float a = clamp(0.95 * soot, 0.0, 0.95);
        vec3 c = mix(vec3(0.0165, 0.016, 0.0165), vec3(0.050, 0.042, 0.034), 0.6 * grit.g * (1.0 - soot)) * a;
        c = mix(c, metal, bare); a = mix(a, 1.0, bare);
        gMetal *= bare; gRough = mix(0.93, gRough, bare);
        c = mix(c, vec3(0.34, 0.335, 0.33) * (0.6 + 0.6 * grit.b), 0.9 * splash); a = mix(a, 1.0, 0.9 * splash);
        gMetal = mix(gMetal, 0.6, splash); gRough = mix(gRough, 0.40, splash);
        if (gRime > 0.0) {
          vec4 frost = shardAt(onFacet(vAt), 7.0 / uW);
          float ice = 0.55 * gRime * smoothstep(0.35, 0.70, 0.7 * frost.a + 0.5 * grit.b);
          c = mix(c, vec3(0.62, 0.68, 0.74), 0.75 * ice); a = mix(a, 1.0, 0.75 * ice);
          gMetal *= 1.0 - ice; gRough = mix(gRough, 0.8, ice);
        }
        if (woundTexel(floor(mod(vWoundA.x + 0.5, ${TILE_CODE.toFixed(1)})), 4.0).w > 0.5) a *= max(pit, bare);    // a free patch has no plate round it
        diffuseColor.rgb = c / max(a, 1e-3);
        gAlpha = a;
        gNormal = dmgDir(face + lean * max(bare, splash) + bare * ((grit.g - 0.5) * 0.22 * gU + (grit.r - 0.35) * 0.18 * gV));

        // How much sky a point down there sees
        gAir = 1.0 - 0.72 * depth * (1.0 - 0.3 * wall);
        gGloss = gAir * gAir * (1.0 - 0.65 * wall * bare);      // (a steep little face reflects its neighbour, not the sky)

        // Glowing melt. A pit deep in the armour is hot longest at the bottom
        float hot = gHeat * (0.80 + 0.45 * depth + 0.25 * (grit.b - 0.5));
        diffuseColor.rgb *= 1.0 - 0.90 * smoothstep(0.07, 0.36, hot);
        gGlow = heatRamp(hot) * smoothstep(0.08, 0.30, hot) * max(max(bare, splash), smoothstep(0.25, 0.6, hot));
        if (hRow > 0.5) {
          // firelight on the walls of the hole
          vec4 life = woundTexel(hRow, 0.0);
          gGlow += diffuseColor.rgb * vec3(5.0, 1.45, 0.24) * fireOf(hRow, uNow - life.x, woundTexel(hRow, 1.0).w) * pit * depth;
        }
      }
    }
    if (gAlpha < 0.004 && gGlow.r < 0.004) discard;
  }
`;

const TIERS = [
  { WOUNDS: 4, STEPS: 3, SHADE: 1, ROOMS: 2 },
  { WOUNDS: 6, STEPS: 7, SHADE: 2, ROOMS: 3 },
  { WOUNDS: 8, STEPS: 14, SHADE: 5, ROOMS: 4 }
];

/** Shader work of a quality tier (render/Quality.js `hullDetail`). */
export const craterTier = (preset) => TIERS[preset?.hullDetail ?? 2];

/** Follow a change of the graphics tier. The uniforms and the program cache stay. */
export function setCraterTier(material, preset) {
  const tier = craterTier(preset);
  if (!material.defines || material.userData.tier === tier) return;
  material.userData.tier = tier;
  Object.assign(material.defines, tier);
  material.needsUpdate = true;
}

/** Point a material at the crater library, made now if this renderer has none yet. */
export function bindCraterStamps(material, renderer, preset) {
  const u = material.userData.uniforms, s = u && craterStamps(renderer, preset);
  if (!s || u.uRelief.value === s.relief) return;
  u.uRelief.value = s.relief;
  u.uSurface.value = s.surface;
  u.uStampLod.value = Math.log2(s.px / 2) - 0.35;
}

/**
 * @param {Object} o  {now: shared battle-time uniform, sun: {dir, color} | undefined, preset}
 */
export function craterMaterial({ now, sun, preset } = {}) {
  // Radiance of a white plate square to the sun is intensity / pi (Environment.SUN_INTENSITY)
  const c = sun?.color || new THREE.Color(1, 0.93, 0.82);
  const uniforms = {
    uNow: now, uShard: { value: shardTexture() },
    uRelief: { value: null }, uSurface: { value: null }, uStampLod: { value: 7 },
    uTable: { value: null }, uTexel: { value: new THREE.Vector2(1 / TEXELS, 1) },
    uShardPx: { value: shardTexture().image.width }, uFail: { value: 0 }, uW: { value: 1 },
    uEyeL: { value: new THREE.Vector3(0, 0, 1) }, uSunL: { value: new THREE.Vector3(0, 1, 0) }, uToView: { value: new THREE.Matrix3() },
    uSunColor: { value: new THREE.Vector3(c.r, c.g, c.b).multiplyScalar(1.4) }
  };
  const mat = new THREE.MeshStandardMaterial({
    color: 0xffffff, roughness: 1, metalness: 1, envMapIntensity: 1.15,      // (as the hull's, or the shaded side goes black)
    side: THREE.DoubleSide, transparent: true, blending: THREE.CustomBlending,
    blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendEquation: THREE.AddEquation
  });
  mat.forceSinglePass = true;   // (it writes depth: bent plate hides what is behind it in any order)
  mat.extensions = { derivatives: true, shaderTextureLOD: true };
  mat.defines = { ...mat.defines, ...craterTier(preset) };
  mat.userData = { uniforms, tier: craterTier(preset), sun: sun?.dir || new THREE.Vector3(0.62, 0.42, 0.28).normalize() };
  mat.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, uniforms);
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', `#include <common>\n${VERTEX_PARS}`)
      .replace('#include <begin_vertex>', `#include <begin_vertex>\n${VERTEX_MAIN}`)
      // Lifted off the plating along the eye ray: facets that meet at an edge
      // stay joined (along their normals a line of paint shows between them)
      .replace('#include <project_vertex>', `#include <project_vertex>
        float eyeDist = max(length(mvPosition.xyz), 1e-6);
        float square = max(abs(dot(dmgDir(transformedNormal), mvPosition.xyz / eyeDist)), 0.2);
        mvPosition.xyz *= 1.0 - ${LIFT.toFixed(4)} * uW * length(modelViewMatrix[0].xyz) / (square * eyeDist);
        gl_Position = aWoundA.x < 0.5 ? vec4(0.0, 0.0, -2.0, 1.0) : projectionMatrix * mvPosition;`);
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', `#include <common>\n${FRAGMENT_PARS}`)
      .replace('#include <color_fragment>', FRAGMENT_MAIN)
      .replace('#include <roughnessmap_fragment>', 'float roughnessFactor = gRough;')
      .replace('#include <metalnessmap_fragment>', 'float metalnessFactor = gMetal;')
      .replace('#include <normal_fragment_maps>', 'normal = dmgDir(uToView * gNormal);')
      .replace('#include <emissivemap_fragment>', 'totalEmissiveRadiance = gGlow;')
      .replace('#include <lights_fragment_begin>', hullLights)
      .replace('#include <aomap_fragment>', `reflectedLight.directDiffuse *= gSun;
        reflectedLight.directSpecular *= gSun;
        reflectedLight.indirectDiffuse *= gAir;
        reflectedLight.indirectSpecular *= gGloss;`)
      .replace('#include <opaque_fragment>', 'gl_FragColor = vec4((totalDiffuse + totalSpecular) * gAlpha + totalEmissiveRadiance, gAlpha) * opacity;');
  };
  mat.customProgramCacheKey = () => 'armour-relief-v8';
  return mat;
}

const _inv = new THREE.Matrix4(), _mv = new THREE.Matrix4();
/** Camera and sun in the hull's axes, just before the skin is drawn. */
export function aimCraters(renderer, scene, camera, geometry, material) {
  const u = material.userData.uniforms;
  if (!u) return;
  _inv.copy(this.matrixWorld).invert();
  u.uEyeL.value.setFromMatrixPosition(camera.matrixWorld).applyMatrix4(_inv);
  u.uSunL.value.copy(material.userData.sun).transformDirection(_inv);
  u.uToView.value.getNormalMatrix(_mv.multiplyMatrices(camera.matrixWorldInverse, this.matrixWorld));
}

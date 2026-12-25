import * as THREE from 'three';
import { HEAT_GLSL, shardTexture } from './DamageLook.js';
import { hullLights } from './Hulls.js';
import { hash01 } from '../DamageTimeline.js';

/**
 * What the hits have done to the plating: one skin per ship, laid over the
 * hull's own facets (HullCells), shaded as armour that has really been dug
 * into.
 *
 * Every wound is a few numbers in a small table (one texture row). Every cell
 * of the skin names the wounds that reach it, and the fragment shader adds
 * all of them up to one depth: craters that touch run into each other, and a
 * facing that was hit fifty times is one eroded landscape instead of fifty
 * stickers. The armour is a laminate, metal and composite in turn. It breaks
 * off ply by ply, so the walls of a pit are stepped and the plies line up
 * from one crater to the next. The eye ray is followed down into that relief,
 * the normal comes from its slope and the sun throws shadows inside it. The
 * rest is the hull's own lighting (MeshStandardMaterial: sun, shadow map,
 * reflections, blasts nearby).
 *
 * Where a wound goes right through, the ray goes on into the ship: decks,
 * frames and bulkheads on a grid fixed to the hull, so two holes side by side
 * look into the same compartment. The spall cone has torn away what stood in
 * its path. It is lit by the sun shaft through the hole, by its own heat, by
 * the fire (DamageTimeline.burnFeed) and by what is left of the lighting.
 *
 * Bent plate and torn cables round a breach are real triangles, in the same
 * draw call. On the low tier the relief is not ray-marched (the same shape
 * and plies, seen without the depth cue) and there is less of everything.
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
 * @returns {{kind, H, stretch, reach, core, k0, k1, shelf, k3}} H rim radius
 *   across the travel (kit units), `stretch` along it, `reach` how far marks
 *   go in rim radii, depths in armour thicknesses
 */
export function woundLook(m, cosI, W) {
  const size = 0.7 + 0.9 * m.severity;
  if (m.kind === 'scorch') return { kind: WOUND.scorch, H: W * 0.24 * size, stretch: 1, reach: 1, core: 0, k0: 0, k1: 1, shelf: 0, k3: 1 };
  const g = GUNS[gunOf(m)], worn = Math.min(1, Math.max(0, m.worn || 0));
  const graze = m.strike === 'graze' || (m.kind === 'slug' && !m.penetrated && cosI < 0.42);
  // A long shallow furrow. On a worn panel even that reaches the deeper plies.
  if (graze) return { kind: WOUND.gouge, H: W * 0.0185 * size, stretch: 5.0, reach: 2.6, core: 0.26 + 0.30 * worn, k0: 0, k1: 1.2, shelf: 0.10, k3: 1.7 };
  // An oblique round cuts an oval. A heavy penetrator less so than a slug.
  const stretch = Math.min(m.kind === 'slug' ? 2.1 : 1.45, 1 / Math.max(0.3, cosI));
  const H = W * 0.030 * size * (m.kind === 'cookoff' ? 1.6 : g.size) * (0.9 + 0.2 * hash01(m.seed, 71)) / Math.sqrt(stretch);
  if (m.kind === 'cookoff') return { kind: WOUND.exit, H, stretch, reach: 2.2, core: 1.7, k0: 0.80, k1: 1.02, shelf: 0.3, k3: 1.22 };
  if (m.penetrated) {
    return { kind: WOUND.breach, H: H * 1.1, stretch, reach: 3.0, core: 1.65, k0: gunOf(m) === 'siege' ? 0.42 : 0.56, k1: 0.98, shelf: 0.30 + 0.2 * worn, k3: 1.7 };
  }
  return { kind: WOUND.dent, H, stretch, reach: 3.0, core: Math.min(0.94, g.core + 0.38 * worn), k0: g.k0, k1: g.k1, shelf: g.shelf + 0.18 * worn, k3: g.k3 };
}

/** Where a round came out on the far side: a wider hole, bent outward all round. */
export function exitLook(entry) {
  return { kind: WOUND.exit, H: entry.H * 1.3, stretch: 1.15, reach: 2.2, core: 1.7, k0: 0.80, k1: 1.05, shelf: 0.15, k3: 1.35 };
}

/** A knocked-out mount: what is left of its ring, `size` across. */
export function mountLook(size) {
  return { kind: WOUND.breach, H: size * 0.34, stretch: 1, reach: 2.4, core: 1.65, k0: 0.6, k1: 1.0, shelf: 0.35, k3: 1.3 };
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
const ATTRIBUTES = [['position', 3, Float32Array], ['normal', 4, Int8Array], ['aWoundA', 4, Uint16Array], ['aWoundB', 4, Uint16Array]];

function skinGeometry(capacity) {
  const g = new THREE.BufferGeometry();
  for (const [name, size, Type] of ATTRIBUTES) {
    g.setAttribute(name, new THREE.BufferAttribute(new Type(capacity * size), size, Type === Int8Array).setUsage(THREE.DynamicDrawUsage));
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
      const a = new THREE.BufferAttribute(new Type(cap * size), size, Type === Int8Array).setUsage(THREE.DynamicDrawUsage);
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
      const a = this.geometry.attributes[name], lists = name.startsWith('aWound');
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
    const A = PLATING * this.W;
    D.set([
      w.p.x, w.p.y, w.p.z, look.H,
      frame.T[0] / look.stretch, frame.T[1] / look.stretch, frame.T[2] / look.stretch, look.kind,
      frame.N[0], frame.N[1], frame.N[2], look.k3,
      w.t, w.sev, w.seed, w.frost || 0,
      look.core * A, look.k0, look.k1, look.shelf * A,
      ...(w.burn || [0, 1, 0]), w.free ? 1 : 0
    ], o);
    this.table.needsUpdate = true;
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
      const code = j < n ? _topWound[j] % this.rows + 1 : 0, out = j < 4 ? A : B, o = v * 4 + (j & 3);
      out[o] = out[o + 4] = out[o + 8] = code;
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

  dispose() {
    this.geometry.dispose();
    this.table.dispose();
  }
}

// ---------------------------------------------------------------------------
// Material
// ---------------------------------------------------------------------------
const VERTEX_PARS = /* glsl */`
  uniform float uW;
  ${HEAT_GLSL}
  attribute vec4 aWoundA;    // table rows + 1 of the wounds that reach this cell,
  attribute vec4 aWoundB;    // the ones that matter most first; bent plate: row, code, along, across
  varying vec3 vAt;
  varying vec3 vFace;
  varying vec4 vWoundA;
  #if WOUNDS > 4
    varying vec4 vWoundB;
  #endif
`;
const VERTEX_MAIN = /* glsl */`
  vAt = position;
  vFace = normal;
  vWoundA = aWoundA;
  #if WOUNDS > 4
    vWoundB = aWoundB;
  #endif
`;

const FRAGMENT_PARS = /* glsl */`
  uniform sampler2D uTable;
  uniform sampler2D uShard;
  uniform vec2 uTexel;       // 1 / table size
  uniform float uShardPx;
  uniform float uNow;
  uniform float uFail;
  uniform float uW;
  uniform vec3 uEyeL;        // camera and sun in the hull's own axes
  uniform vec3 uSunL;
  uniform mat3 uToView;
  uniform vec3 uSunColor;
  varying vec3 vAt;
  varying vec3 vFace;
  varying vec4 vWoundA;
  #if WOUNDS > 4
    varying vec4 vWoundB;
  #endif
  ${HEAT_GLSL}
  #define PLATE (${PLATING.toFixed(4)} * uW)
  #define PLY (PLATE / ${PLIES.toFixed(1)})

  vec4 wPos[WOUNDS];         // centre, rim radius (0: no wound here)
  vec4 wTan[WOUNDS];         // along the travel (shortened by the stretch), kind
  vec3 wBin[WOUNDS];
  vec4 wNor[WOUNDS];         // plate normal, shelf radius
  vec4 wLife[WOUNDS];        // age, severity, seed, frost
  vec4 wCut[WOUNDS];         // core depth, from, to; shelf depth
  float wRow[WOUNDS];        // table row
  float wNear[WOUNDS];       // distance from the wound in rim radii
  // The nearest wound and the nearest hole, taken out of the lists above:
  // WebGL 1 cannot look into an array at a computed place
  vec4 nPos, nTan, nNor, nLife, hPos, hTan, hNor, hLife;
  vec3 nBin, hBin;
  float hRow;
  float gDeep;
  vec3 gU, gV;               // the facet's texture axes
  float gLod;
  vec4 gFlake, gSlab;

  vec4 woundTexel(float row, float i) { return texture2DLodEXT(uTable, vec2((i + 0.5) * uTexel.x, (row - 0.5) * uTexel.y), 0.0); }

  void loadWounds() {
    gDeep = 0.0;
    for (int i = 0; i < WOUNDS; i++) {
      #if WOUNDS > 4
        float row = floor((i < 4 ? vWoundA[i] : vWoundB[i - 4]) + 0.5);
      #else
        float row = floor(vWoundA[i] + 0.5);
      #endif
      wRow[i] = row;
      wPos[i] = vec4(0.0);
      wTan[i] = vec4(1.0, 0.0, 0.0, 0.0);
      wBin[i] = vec3(0.0);
      wNor[i] = wLife[i] = wCut[i] = vec4(0.0);
      wNear[i] = 1e3;
      if (row < 0.5) continue;
      vec4 life = woundTexel(row, 3.0);
      if (life.x > uNow) continue;                 // (resolved a moment ahead of its hit)
      wLife[i] = vec4(uNow - life.x, life.yzw);
      wPos[i] = woundTexel(row, 0.0);
      wTan[i] = woundTexel(row, 1.0);
      wNor[i] = woundTexel(row, 2.0);
      wCut[i] = woundTexel(row, 4.0);
      wBin[i] = cross(wNor[i].xyz, dmgDir(wTan[i].xyz));
      gDeep = max(gDeep, wCut[i].x + wCut[i].w);
    }
  }

  // Distance from a wound in its rim radii. Off the struck plate the way down
  // counts too; what stands up above it (a pipe, a rail) is spared.
  float reachOf(vec4 pos, vec4 tan, vec3 bin, vec4 nor, vec3 at) {
    vec3 d = at - pos.xyz;
    float h = dot(d, nor.xyz);
    return (length(vec2(dot(d, tan.xyz), dot(d, bin))) + (h > 0.0 ? 2.4 * h : -0.9 * h)) / pos.w;
  }

  vec4 shardAt(vec2 uv, float scale) { return texture2DLodEXT(uShard, uv * scale, clamp(gLod + log2(max(scale, 1e-3)), 0.0, 7.0)); }
  vec2 onFacet(vec3 at) { return vec2(dot(at, gU), dot(at, gV)); }

  // How deep the armour is gone at a point of the facet: the wounds added up,
  // broken off flake by flake and ply by ply
  float carve(vec3 at) {
    gFlake = shardAt(onFacet(at), 4.6 / uW);
    // whole slabs break away with the flakes: no pit is round for long
    gSlab = shardAt(onFacet(at) + 0.21, 1.7 / uW);
    float rag = 0.46 * (gFlake.g - 0.5) + 0.62 * (gSlab.g - 0.5) + 0.16 * (gFlake.a - 0.32);
    float sum = 0.0;
    for (int i = 0; i < WOUNDS; i++) {
      if (wPos[i].w <= 0.0) continue;
      float k = reachOf(wPos[i], wTan[i], wBin[i], wNor[i], at);
      if (k > 2.2) continue;
      k += rag * min(1.0, 0.35 + k);
      vec4 c = wCut[i];
      float d = c.x * (1.0 - smoothstep(c.y, c.z, k)) + c.w * (1.0 - smoothstep(0.72 * wNor[i].w, wNor[i].w, k));
      sum += d * d * d;
    }
    if (sum < 1e-12) return 0.0;
    float D = pow(max(sum, 0.0), 0.33333);
    D += 1.2 * PLY * (gFlake.g - 0.5) * smoothstep(0.2 * PLY, 1.4 * PLY, D);
    float l = max(D, 0.0) / PLY;
    float f = fract(l);
    return PLY * (floor(l) + 0.80 * smoothstep(0.42, 0.64, f) + 0.20 * f);
  }

  // -- what is left inside --------------------------------------------------
  float fireOf(float row, float age, float seed) {
    vec4 b = woundTexel(row, 5.0);
    float again = uFail * uFail * b.z;
    // DamageTimeline.breachBurn, brighter: down here it is seen from close by
    return clamp(max(1.8 * b.x * exp(-max(age, 0.0) / max(b.y, 0.05)), 1.1 * again), 0.0, 1.0) * dmgFlicker(uNow, seed);
  }
  // Into the ship from 'from' (inner face of the armour) along the eye ray:
  // the hull is a grid of compartments, the spall cone has cleared a way
  vec3 compartments(vec3 from, vec3 dir, float burn) {
    vec3 room = uW * vec3(0.105, 0.058, 0.082);
    vec3 c = hPos.xyz, axis = -hNor.xyz;
    float H = hPos.w, age = hLife.x, sev = hLife.y, seed = hLife.z;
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
      vec3 up = at + uSunL * (deep / max(sunN, 0.12));
      float shaft = sunN > 0.03 ? (1.0 - smoothstep(0.62, 0.95, reachOf(hPos, hTan, hBin, hNor, up))) * max(dot(wn, uSunL), 0.0) : 0.0;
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
  float gRough = 0.9, gMetal = 0.1, gSun = 1.0, gAir = 1.0, gAlpha = 0.0;
  vec3 gGlow = vec3(0.0), gNormal;
  {
    if (vWoundA.x < 0.5) discard;
    vec3 face = dmgDir(vFace), eye = dmgDir(uEyeL - vAt);
    float facing = dot(face, eye);
    float pix = max(length(dFdx(vAt)), length(dFdy(vAt)));
    gLod = log2(max(pix * uShardPx, 1e-6)) - 0.6;
    vec3 an = abs(face);
    bool side = an.x >= an.y && an.x >= an.z, deck = an.y >= an.z;
    gU = side || deck ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    gV = deck && !side ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);

    if (vWoundA.y > ${(PLATE_CODE - 1).toFixed(1)}) {
      // Bent plate and cables
      float row = floor(vWoundA.x + 0.5);
      vec4 life = woundTexel(row, 3.0);
      float age = uNow - life.x;
      if (age < 0.0) discard;
      if (facing < 0.0) face = -face;
      vec2 uv = vWoundA.zw / ${UV_SCALE.toFixed(1)};
      float heat = craterHeatF(age, life.y), fire = fireOf(row, age, life.z);
      vec4 grit = shardAt(onFacet(vAt), 21.0 / uW);
      gAlpha = 1.0;
      gNormal = face;
      if (vWoundA.y < ${(PLATE_CODE + 0.5).toFixed(1)}) {
        // Torn along the rim: long teeth between cracks that run nearly to the root
        float round = uv.y * ${TEETH_REPEAT.toFixed(1)};
        vec4 tear = texture2DLodEXT(uShard, vec2(round + 0.05 * uv.x, 0.071 * life.z + 0.06 * uv.x), 1.0);
        vec4 nick = texture2DLodEXT(uShard, vec2(round * 3.0, 0.131 * life.z + 0.10 * uv.x), 1.0);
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
      loadWounds();
      vec3 t1 = dmgDir(gU - face * dot(gU, face)), t2 = cross(face, t1);

      // Down into the relief along the eye ray
      vec3 at = vAt;
      float D = carve(at), z = D;
      bool open = D >= 0.97 * PLATE;
      #if STEPS > 0
        vec3 slope = -(eye - face * facing) / max(facing, 0.22);
        if (D > 0.02 * PLY && pix < 0.02 * uW) {
          float dz = min(1.06 * gDeep, PLATE) / float(STEPS), zp = 0.0, Dp = D;
          open = true;
          z = PLATE;
          for (int j = 1; j <= STEPS; j++) {
            float zj = dz * float(j), Dj = carve(vAt + slope * zj);
            if (Dj <= zj) {
              float a = Dp - zp;
              z = zp + dz * clamp(a / max(a + zj - Dj, 1e-6), 0.0, 1.0);
              open = false;
              break;
            }
            zp = zj; Dp = Dj;
          }
          if (open && gDeep < PLATE) { open = false; z = gDeep; }
          at = vAt + slope * z;
          D = carve(at);
        }
      #endif
      vec4 flake = gFlake, slab = gSlab;
      float depth = clamp(z / PLATE, 0.0, 1.0);

      // Which wounds lie how near, and the nearest one's direction
      nPos = hPos = vec4(0.0, 0.0, 0.0, 1.0);
      nTan = hTan = vec4(1.0, 0.0, 0.0, 0.0);
      nNor = nLife = hNor = hLife = vec4(0.0);
      nBin = hBin = vec3(0.0);
      hRow = 0.0;
      float kBy = 1e3, kHole = 1e3;
      for (int i = 0; i < WOUNDS; i++) {
        if (wPos[i].w <= 0.0) continue;
        float k = reachOf(wPos[i], wTan[i], wBin[i], wNor[i], at);
        wNear[i] = k;
        if (wTan[i].w < 1.5 || wTan[i].w > 2.5) {
          if (k < kBy) { kBy = k; nPos = wPos[i]; nTan = wTan[i]; nBin = wBin[i]; nNor = wNor[i]; nLife = wLife[i]; }
          if (wCut[i].x > PLATE && k < kHole) { kHole = k; hPos = wPos[i]; hTan = wTan[i]; hBin = wBin[i]; hNor = wNor[i]; hLife = wLife[i]; hRow = wRow[i]; }
        }
      }

      if (open && kHole < 3.0) {
        float fire = fireOf(hRow, hLife.x, hLife.z);
        vec3 from = at;
        #if STEPS == 0
          from = vAt - face * PLATE;
        #else
          from -= face * PLATE;
        #endif
        diffuseColor.rgb = vec3(0.0);
        gGlow = compartments(from, -eye, fire);
        gNormal = face; gSun = 0.0; gAir = 0.0; gAlpha = 1.0;
      } else {
        // Slope of the relief: finer than a pixel it averages out
        float e = max(0.8 * pix, 0.0009 * uW);
        vec2 g = vec2(0.0);
        // (most of a wound is soot on whole plate, and that is flat)
        if (D > 0.0) g = vec2(carve(at + t1 * e) - D, carve(at + t2 * e) - D) / e;
        float steep = length(g);
        g *= min(1.0, 2.6 / max(steep, 1e-4));
        float wall = smoothstep(0.45, 1.5, steep);
        vec4 grit = shardAt(onFacet(at), 23.0 / uW);
        float pit = smoothstep(0.02, 0.35, z / PLY);

        // Rays of soot and splash of the nearest wound
        vec3 d3 = at - nPos.xyz;
        vec2 d2 = vec2(dot(d3, dmgDir(nTan.xyz)), dot(d3, nBin));
        float r2 = max(length(d2), 1e-5);
        d2 /= r2;
        float seedBy = nLife.z;
        vec4 ray = texture2DLodEXT(uShard, d2 * 0.47 + vec2(seedBy * 0.17, seedBy * 0.31), clamp(log2(max(pix * 0.47 * uShardPx / r2, 1e-6)), 0.0, 7.0));

        float bare = 0.0, lip = 0.0, film = 1.0, heat = 0.0, rime = 0.0, blister = 0.0;
        for (int i = 0; i < WOUNDS; i++) {
          if (wPos[i].w <= 0.0) continue;
          float k = wNear[i], age = wLife[i].x, sev = wLife[i].y, hot = craterHeatF(age, sev);
          float blown = smoothstep(0.0, 0.12, age);
          if (wTan[i].w > 1.5 && wTan[i].w < 2.5) {
            // Blast wash leaves blistered paint, no hole: flakes, not a disc
            float peel = smoothstep(0.35, 0.60, flake.g * 0.75 + 0.5 * grit.a);
            film *= 1.0 - 0.75 * blown * peel * (1.0 - smoothstep(0.25, 1.0, k + 0.5 * (flake.a - 0.3)));
            heat = max(heat, hot * (1.0 - smoothstep(0.05, 0.8, k)) * (0.30 + 0.8 * peel));
            continue;
          }
          float k3 = wNor[i].w;
          float kr = k + 0.46 * (flake.g - 0.5) + 0.62 * (slab.g - 0.5) + 0.22 * (grit.a - 0.32);
          float chips = 1.0 - smoothstep(k3 + 0.12, k3 + 0.17, kr + (wTan[i].w > 3.5 ? 0.12 : 0.0));
          bare = max(bare, blown * chips);
          lip = max(lip, blown * chips * smoothstep(k3 + 0.02, k3 + 0.12, kr));
          blister = max(blister, blown * (1.0 - smoothstep(k3 + 0.3, k3 + 0.75, kr)));
          float streak = k == kBy ? 1.5 * (ray.a - 0.32) + 0.9 * (ray.g - 0.5) : 0.0;
          film *= 1.0 - 0.94 * smoothstep(0.0, 1.2, age) * (1.0 - smoothstep(k3 + 0.05, k3 + 1.35, k - 0.9 * streak));
          float fall = k < 1.0 ? 1.0 : exp(-2.3 * (k - 1.0));
          heat = max(heat, hot * fall) + 0.3 * min(heat, hot * fall);
          float cold = clamp(1.0 - 3.0 * hot, 0.0, 1.0);
          rime = max(rime, wLife[i].w * cold * smoothstep(0.8, 4.0, age) * exp(-age / 55.0) * smoothstep(k3 * 0.75, k3 + 0.15, k) * (1.0 - smoothstep(k3 + 0.3, k3 + 1.0, k - 0.7 * streak)));
        }
        float soot = 1.0 - film;

        // The laminate. Floors are broken plate, all much alike, darker the
        // deeper; the steps between them show the plies on edge.
        float layer = z / PLY, metalPly = 1.0 - mod(floor(layer + 0.06), 2.0);
        vec3 ply = mix(mix(vec3(0.050, 0.047, 0.044), vec3(0.150, 0.142, 0.132), grit.b),
          mix(vec3(0.140, 0.149, 0.166), vec3(0.205, 0.215, 0.236), grit.b), metalPly) * (0.62 + 0.76 * flake.g);
        gMetal = 0.62 * metalPly;
        float bright = smoothstep(0.42, 0.66, slab.g + 0.45 * (grit.b - 0.5));
        gRough = mix(0.92, 0.40 + 0.34 * fract(flake.g * 5.3), metalPly);
        gRough = mix(gRough, 0.72, 0.7 * wall * (1.0 - bright));
        float strata = smoothstep(0.30, 0.45, fract(3.0 * layer + 0.35 * (flake.g + grit.a))) * smoothstep(1.0, 0.85, fract(3.0 * layer + 0.35 * (flake.g + grit.a)));
        // (broken, not cut: only here and there a face catches the light, or the steps read as contour lines)
        vec3 edge = mix(vec3(0.045, 0.040, 0.036), vec3(0.36, 0.355, 0.35) * (0.25 + 0.75 * bright), strata) * (0.45 + 0.8 * grit.b);
        ply = mix(ply, mix(edge, vec3(0.125, 0.122, 0.118) * (0.5 + 0.9 * bright), smoothstep(0.10, 0.45, pix / PLY)), 0.8 * wall);
        // the floor of a pit is glazed with melt and burnt black in between
        float burnt = pit * (1.0 - 0.6 * wall) * clamp(1.10 - 0.45 * kBy + 0.35 * depth, 0.0, 1.0);
        ply *= 1.0 - 0.52 * burnt * (0.6 + 0.8 * flake.a);
        ply *= mix(1.40, 0.28, smoothstep(0.10, 0.85, depth));
        gRough = mix(gRough, 0.26, 0.6 * burnt * smoothstep(0.45, 0.75, flake.b));
        // stripped skin round the pits: scoured plate with its paint gone
        float scour = smoothstep(0.15, 0.75, ray.a) * (0.5 + 0.5 * ray.g);   // blasted outward from the hit
        vec3 skin = mix(vec3(0.060, 0.062, 0.069), vec3(0.235, 0.240, 0.252), clamp(0.30 * flake.g + 0.25 * grit.b + 0.75 * (scour - 0.2), 0.0, 1.0));
        vec3 metal = mix(skin, ply, pit);
        gMetal = mix(0.45, gMetal, pit);
        gRough = mix(0.58 + 0.25 * grit.g, gRough, pit);

        // Frozen splash: threads and beads of armour that ran out over the plate
        float k3 = nNor.w, beyond = max(kBy - k3, 0.0);
        float thread = smoothstep(0.56, 0.64, ray.a - 0.16 * beyond) * (1.0 - smoothstep(0.35 + 1.3 * ray.g, 0.55 + 1.5 * ray.g, beyond)) * smoothstep(-0.25, 0.1, kBy - k3);
        thread *= smoothstep(0.30, 0.55, grit.b + 0.25 * (1.0 - beyond));
        float bead = smoothstep(0.40, 0.55, grit.r) * step(0.86 + 0.12 * smoothstep(0.0, 0.9, beyond), grit.g) * step(kBy, k3 + 0.9) * (1.0 - smoothstep(0.0010, 0.0026, pix / uW));
        float splash = kBy < 900.0 ? clamp(max(thread, bead) * (1.0 - pit) * smoothstep(0.0, 0.2, nLife.x), 0.0, 1.0) : 0.0;

        // Put together, from the paint up
        vec3 burntC = mix(vec3(0.017, 0.0165, 0.017), vec3(0.055, 0.045, 0.036), clamp(blister * (0.6 - soot * 0.3) * grit.g, 0.0, 1.0));
        float a = clamp(max(soot * 0.94, 0.62 * blister * step(0.45, flake.g + 0.3 * grit.r)), 0.0, 0.94);
        vec3 c = burntC * a;
        float over = max(bare, pit);
        metal *= 1.0 - 0.60 * soot * (1.0 - pit) * (1.0 - 0.5 * grit.b);
        c = mix(c, metal, over); a = mix(a, 1.0, over);
        gMetal *= over; gRough = mix(0.93, gRough, over);
        c += 0.17 * lip * (1.0 - pit) * grit.b;       // the coat's broken edge
        c = mix(c, vec3(0.30, 0.30, 0.31) * (0.5 + 0.7 * grit.b), 0.9 * splash); a = mix(a, 1.0, 0.9 * splash);
        gMetal = mix(gMetal, 0.85, splash); gRough = mix(gRough, 0.32, splash);
        float ice = 0.38 * rime * smoothstep(0.25, 0.6, ray.a + 0.35 * ray.g) * smoothstep(0.42, 0.70, 0.6 * flake.a + 0.5 * grit.b + 0.25 * grit.a);
        c = mix(c, vec3(0.62, 0.68, 0.74), 0.75 * ice); a = mix(a, 1.0, 0.75 * ice);
        gMetal *= 1.0 - ice; gRough = mix(gRough, 0.8, ice);
        if (woundTexel(floor(vWoundA.x + 0.5), 5.0).w > 0.5) a *= max(pit, bare);    // a free patch has no plate round it
        diffuseColor.rgb = c / max(a, 1e-3);
        gAlpha = a;

        // The rim is pushed up a little: its far side faces away from the hole
        float swell = (1.0 - smoothstep(0.10, 0.45, abs(kBy + 0.3 * (flake.g - 0.5) - k3 - 0.12))) * (1.0 - pit) * bare;
        vec3 outward = dmgDir(d3 - face * dot(d3, face));
        gNormal = face + t1 * g.x + t2 * g.y + outward * swell * 1.4 * clamp((kBy - k3 - 0.12) * 5.0, -0.8, 0.8)
          // every flake broke off at its own angle
          + over * (t1 * (0.9 * pit * (fract(flake.g * 7.31) - 0.5) + (0.14 + 0.30 * pit) * (fract(grit.g * 5.17) - 0.5))
            + t2 * (0.9 * pit * (fract(flake.g * 13.7) - 0.5) + (0.14 + 0.30 * pit) * (fract(grit.g * 9.71) - 0.5)));
        gNormal = dmgDir(gNormal);

        // Shade: what stands between the floor and the sun, and how much sky it sees
        gAir = 1.0 - 0.62 * depth * (1.0 - 0.35 * wall);
        #if SHADE > 0
          float sunUp = dot(uSunL, face);
          if (z > 0.3 * PLY && sunUp > 0.02) {
            vec3 climb = (uSunL - face * sunUp) / max(sunUp, 0.12);
            float block = 0.0;
            for (int j = 1; j <= SHADE; j++) {
              float up = z * float(j) / float(SHADE + 1);
              block = max(block, (z - up - carve(at + climb * up)) / PLY);
            }
            gSun = 1.0 - smoothstep(0.15, 0.7, block);
          }
        #else
          gSun = 1.0 - 0.45 * depth;
        #endif

        // Cooling crust: plates go dark first, the cracks between them and the
        // bottom of the pit last
        float crack = 1.0 - smoothstep(0.02, 0.22, grit.r);
        float hot = heat * (0.42 + 0.62 * depth + 0.40 * crack * (0.4 + 0.6 * pit) + 0.35 * (grit.b - 0.5) - 0.18 * (1.0 - metalPly) * wall);
        hot *= mix(0.45 + 0.75 * max(splash, 0.6 * bare), 1.0, pit);
        diffuseColor.rgb *= 1.0 - 0.90 * smoothstep(0.07, 0.36, hot);
        gGlow = heatRamp(hot) * smoothstep(0.08, 0.30, hot) * max(over, max(splash, smoothstep(0.25, 0.6, heat)));
        if (kHole < 2.0) {
          // firelight on the walls of the hole
          gGlow += diffuseColor.rgb * vec3(5.0, 1.45, 0.24) * fireOf(hRow, hLife.x, hLife.z) * pit * depth * (1.0 - smoothstep(0.7, 1.7, kHole));
        }
      }
    }
    if (gAlpha < 0.004 && gGlow.r < 0.004) discard;
  }
`;

const TIERS = [
  { WOUNDS: 4, STEPS: 0, SHADE: 0, ROOMS: 2 },
  { WOUNDS: 6, STEPS: 9, SHADE: 3, ROOMS: 3 },
  { WOUNDS: 8, STEPS: 16, SHADE: 5, ROOMS: 4 }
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

/**
 * @param {Object} o  {now: shared battle-time uniform, sun: {dir, color} | undefined, preset}
 */
export function craterMaterial({ now, sun, preset } = {}) {
  // Radiance of a white plate square to the sun is intensity / pi (Environment.SUN_INTENSITY)
  const c = sun?.color || new THREE.Color(1, 0.93, 0.82);
  const uniforms = {
    uNow: now, uShard: { value: shardTexture() },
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
        reflectedLight.indirectSpecular *= gAir * gAir;`)
      .replace('#include <opaque_fragment>', 'gl_FragColor = vec4((totalDiffuse + totalSpecular) * gAlpha + totalEmissiveRadiance, gAlpha);');
  };
  mat.customProgramCacheKey = () => 'armour-relief-v5';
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

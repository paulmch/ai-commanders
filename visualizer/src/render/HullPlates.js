import * as THREE from 'three';
import { mulberry32, makeFbm, FACTION_PAINT } from './Textures.js';
import { isMobileDevice } from './Quality.js';

/**
 * Hull plating maps, painted straight into typed arrays (no canvas: row
 * fills are several times faster than fillRect + getImageData, and the
 * painter runs headless in the tests).
 *
 * Every set is three tileable textures sharing one UV lattice:
 *   map        sRGB albedo
 *   normalMap  relief
 *   ormMap     R cavity shading, G roughness, B metalness, A PLATE ID - a
 *              random value per panel. The hull shader (Hulls.shadeHull)
 *              turns it into a tone and sheen step that differs in every
 *              repeat of the tile, so forty metres of armour never show the
 *              same tile twice. (A plain material on these maps, such as a
 *              wreck chunk's clone, ignores that channel.)
 *
 * One tile is ~20-28 m of ship, and it is composed like a ship's side
 * rather than like a wall of bricks: broad calm armour slabs, narrow
 * mechanical strips between the courses, and a few dense pockets. The cues
 * that make plate read as metal instead of plastic - bright worn lips,
 * shaded recesses, soot trailing aft - are all derived from ONE height
 * field in finish(), so they always agree with the relief.
 *
 * The third level of detail (fasteners, service tiles, brushed grain) is
 * the shared getHullDetailTexture(), tiled over all of this by the shader.
 */

/** Repeats of the detail tile across one plate tile (integer: seams line up). */
export const DETAIL_REPEAT = 6;

/**
 * Armour finish per faction (sRGB 0-255). Slabs only ever differ by a shade
 * (coat / soft): a tile that repeats twenty times along a hull must not
 * carry a black slab, or the ship reads as a checkerboard. The dark tones
 * belong to small openings here and to whole structural parts of the kit.
 */
export const FACTION_PLATE = {
  // cool, clean yard finish: near-white ceramic over graphite
  alpha: { coat: [143, 151, 161], soft: [128, 137, 148], mid: [99, 108, 119], dark: [43, 48, 57], bare: [150, 157, 166], primer: [58, 66, 76] },
  // desert coat over gunmetal, patched with whatever was in the yard
  beta: { coat: [148, 130, 103], soft: [134, 117, 93], mid: [107, 95, 80], dark: [55, 52, 50], bare: [158, 150, 139], primer: [104, 57, 38] }
};

/** Little-endian RGBA8 word (every browser three.js runs in is little-endian). */
const word = (r, g, b, a) => ((a & 255) << 24 | (b & 255) << 16 | (g & 255) << 8 | (r & 255)) >>> 0;
const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);

/**
 * A tile being painted. Coordinates are in 1024ths of the tile whatever
 * the resolution; everything wraps. Layers: colour + plate id, surface
 * (roughness, metalness, streak source), height.
 */
class Tile {
  constructor(n) {
    this.n = n;
    this.k = n / 1024;
    this.colour = new Uint32Array(n * n);
    this.surface = new Uint32Array(n * n);
    this.height = new Float32Array(n * n);
  }

  /** One wrapped row span [x0, x1) in texels; null leaves a layer alone. */
  span(y, x0, x1, colour, surface, height) {
    const n = this.n;
    let len = Math.min(n, x1 - x0);
    if (len <= 0) return;
    const row = (((y % n) + n) % n) * n;
    const a = ((x0 % n) + n) % n;
    const first = Math.min(len, n - a);
    len -= first;
    if (colour !== null) { this.colour.fill(colour, row + a, row + a + first); if (len) this.colour.fill(colour, row, row + len); }
    if (surface !== null) { this.surface.fill(surface, row + a, row + a + first); if (len) this.surface.fill(surface, row, row + len); }
    if (height !== null) { this.height.fill(height, row + a, row + a + first); if (len) this.height.fill(height, row, row + len); }
  }

  /** Filled rectangle, optionally with its corners cut at 45 degrees ([x0y0, x1y0, x1y1, x0y1]). */
  rect(x, y, w, h, colour, surface, height, cut = null) {
    const k = this.k;
    const x0 = Math.round(x * k), y0 = Math.round(y * k);
    const x1 = Math.max(x0 + 1, Math.round((x + w) * k)), y1 = Math.max(y0 + 1, Math.round((y + h) * k));
    for (let j = y0; j < y1; j++) {
      let l = x0, r = x1;
      if (cut) {
        const top = j - y0, bottom = y1 - 1 - j;
        l += Math.max(0, cut[0] * k - top, cut[3] * k - bottom) | 0;
        r -= Math.max(0, cut[1] * k - top, cut[2] * k - bottom) | 0;
      }
      this.span(j, l, r, colour, surface, height);
    }
  }

  /** Raised (or sunk) plate: the height ramps from h0 to h1 over `bevel` at its edge. */
  plate(x, y, w, h, colour, surface, h0, h1, bevel, cut = null) {
    this.rect(x, y, w, h, colour, surface, h0, cut);
    const steps = Math.max(1, Math.round(bevel * this.k));
    for (let i = 1; i <= steps; i++) {
      const d = i * bevel / steps;
      const c = cut && cut.map(v => (v ? Math.max(0, v - d * 0.586) : 0));   // the cut face stays parallel
      this.rect(x + d, y + d, w - d * 2, h - d * 2, null, null, h0 + (h1 - h0) * i / steps, c);
    }
  }

  /** Round pipe along u: a half-cylinder in the height field. */
  pipe(x, y, w, d, colour, surface, h0, rise) {
    const k = this.k, rows = Math.max(2, Math.round(d * k));
    const x0 = Math.round(x * k), x1 = Math.round((x + w) * k), y0 = Math.round(y * k);
    for (let j = 0; j < rows; j++) {
      const t = (j + 0.5) / rows * 2 - 1;
      this.span(y0 + j, x0, x1, colour, surface, h0 + rise * Math.sqrt(1 - t * t));
    }
  }

  disc(cx, cy, r, colour, surface, height) {
    const k = this.k, R = Math.max(0.75, r * k), X = cx * k, Y = cy * k;
    for (let j = Math.floor(Y - R); j <= Math.ceil(Y + R); j++) {
      const s = R * R - (j - Y) * (j - Y);
      if (s <= 0) continue;
      const half = Math.sqrt(s);
      this.span(j, Math.round(X - half), Math.max(Math.round(X - half) + 1, Math.round(X + half)), colour, surface, height);
    }
  }
}

/** Separable wrapped box blur of radius r (running sums: cost independent of r). */
function boxBlur(src, n, r) {
  const mid = new Float32Array(n * n), out = new Float32Array(n * n), inv = 1 / (2 * r + 1), m = n - 1;
  for (let y = 0; y < n; y++) {
    const o = y * n;
    let s = 0;
    for (let i = -r; i <= r; i++) s += src[o + (i & m)];
    for (let x = 0; x < n; x++) {
      mid[o + x] = s * inv;
      s += src[o + ((x + r + 1) & m)] - src[o + ((x - r) & m)];
    }
  }
  // (whole rows at a time: walking columns would miss the cache on every read)
  const sum = new Float32Array(n);
  for (let i = -r; i <= r; i++) { const o = (i & m) * n; for (let x = 0; x < n; x++) sum[x] += mid[o + x]; }
  for (let y = 0; y < n; y++) {
    const o = y * n, a = ((y + r + 1) & m) * n, b = ((y - r) & m) * n;
    for (let x = 0; x < n; x++) { out[o + x] = sum[x] * inv; sum[x] += mid[a + x] - mid[b + x]; }
  }
  return out;
}

/** Shared grime field: one low-resolution tileable fbm serves every set. */
let _grime = null;
const GRIME = 256;
function grimeField() {
  return (_grime ||= makeFbm(GRIME, 4, 5, mulberry32(90210), 0.6));
}

/**
 * Turn the painted layers into the three maps. The look of age comes from
 * the height field against its own blur: where the surface stands proud it
 * wears bright, where it is sunk it collects shade and soot, and the soot
 * trails aft (toward -u) off every recess.
 */
function finish(tile, { bare, wear, streak, grime, relief }) {
  const n = tile.n, m = n - 1, H = tile.height;
  const blur = boxBlur(H, n, Math.max(2, Math.round(7 * tile.k)));
  const noise = grimeField(), q = GRIME / n, gm = GRIME - 1;
  const albedo = new Uint8Array(tile.colour.buffer);
  const surf = new Uint8Array(tile.surface.buffer);
  const normal = new Uint8Array(n * n * 4);
  const slope = relief * tile.k * 127;
  // the streaks run in from the neighbouring repeat: start each row warm
  for (let y = 0; y < n; y++) {
    const o = y * n, up = ((y - 1) & m) * n, dn = ((y + 1) & m) * n;
    const ny = ((y * q) | 0) * GRIME, ny2 = ((y * q * 3.0) & gm) * GRIME;
    const lane = clamp(3.4 * noise[((y * 9 * q) & gm) * GRIME + 31] - 1.15, 0, 1);
    let trail = 0;
    for (let pass = 0; pass < 2; pass++) {
      for (let x = pass ? m : m >> 2; x >= 0; x--) {
        const i = o + x, sunk = blur[i] - H[i];
        trail *= 0.985;
        if (sunk > 0.05) trail = Math.max(trail, Math.min(1, (sunk - 0.05) * 5) * lane);
        if (!pass) continue;
        const p = i * 4;
        const g = noise[ny + ((x * q) | 0)], f = noise[ny2 + ((x * q * 3.0) & gm)];
        // worn lips: patchy, so an edge is bright in runs and not outlined
        const lip = clamp((-sunk - 0.035) * 14, 0, 1) * clamp((g * 0.6 + f * 0.7 - 0.62 + wear) * 5, 0, 1);
        const dirt = 1 - grime * (0.9 - g) * 0.55 - streak * trail * (0.4 + 0.6 * f) - 0.05 * (f - 0.5);
        const keep = (1 - lip) * dirt;
        const id = albedo[p + 3];
        albedo[p] = clamp(albedo[p] * keep + bare[0] * lip, 0, 255);
        albedo[p + 1] = clamp(albedo[p + 1] * keep + bare[1] * lip, 0, 255);
        albedo[p + 2] = clamp(albedo[p + 2] * keep + bare[2] * lip, 0, 255);
        albedo[p + 3] = 255;
        const rough = surf[p] + (g - 0.5) * 70 + trail * 34 * streak;
        const metal = surf[p + 1];
        surf[p] = 255 * clamp(1 - Math.max(0, sunk - 0.012) * 2.6, 0.3, 1);
        surf[p + 1] = clamp(rough + (82 - rough) * lip, 40, 250);
        surf[p + 2] = clamp(metal + (190 - metal) * lip, 0, 255);
        surf[p + 3] = id;
        // v runs up the rows (DataTexture is not flipped)
        normal[p] = clamp(127.5 - (H[o + ((x + 1) & m)] - H[o + ((x - 1) & m)]) * slope, 0, 255);
        normal[p + 1] = clamp(127.5 - (H[dn + x] - H[up + x]) * slope, 0, 255);
        normal[p + 2] = 255;
        normal[p + 3] = 255;
      }
    }
  }
  return { map: dataTexture(albedo, n, { srgb: true }), normalMap: dataTexture(normal, n), ormMap: dataTexture(surf, n) };
}

function dataTexture(data, n, { srgb = false, anisotropy = 8 } = {}) {
  const t = new THREE.DataTexture(data, n, n, THREE.RGBAFormat);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.magFilter = THREE.LinearFilter;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.generateMipmaps = true;
  t.anisotropy = anisotropy;
  if (srgb) t.colorSpace = THREE.SRGBColorSpace;
  t.needsUpdate = true;
  return t;
}

// ---------------------------------------------------------------------------
// Painting vocabulary
// ---------------------------------------------------------------------------

/** Heights, 0..1: a bay floor, the gap between slabs, armour, and what stands on it. */
const FLOOR = 0.2, GAP = 0.3, DECK = 0.55;

/** The brush: palette + random stream + tile, with the small fittings as methods. */
class Yard {
  constructor(tile, faction, seed) {
    this.t = tile;
    this.rnd = mulberry32(seed);
    this.p = FACTION_PLATE[faction] || FACTION_PLATE.alpha;
    this.clean = faction !== 'beta';
    this.signal = this.clean ? [70, 190, 225] : [214, 150, 44];
  }

  /** Colour word: `tone` scales it, a fresh random plate id unless one is given. */
  c(rgb, tone = 1, id = null) {
    return word(clamp(rgb[0] * tone, 0, 255), clamp(rgb[1] * tone, 0, 255), clamp(rgb[2] * tone, 0, 255), id ?? (this.rnd() * 256));
  }

  /** Surface word from roughness and metalness, 0..1. */
  s(rough, metal) { return word(rough * 255, metal * 255, 0, 0); }

  pick(...xs) { return xs[Math.floor(this.rnd() * xs.length)]; }
  range(a, b) { return a + this.rnd() * (b - a); }

  /** Fasteners along a line. */
  rivets(x, y, len, vertical, h, step = 30) {
    const c = this.c(this.p.dark, 1.15), s = this.s(0.45, 0.6);
    const n = Math.max(1, Math.floor(len / step));
    for (let i = 0; i <= n; i++) {
      const d = len * i / n;
      this.t.disc(vertical ? x : x + d, vertical ? y + d : y, 2, c, s, h + 0.05);
    }
  }

  /** Narrow engraved line: a panel joint inside a slab. */
  groove(x, y, len, vertical, h) {
    const c = this.c(this.p.mid, 0.72), s = this.s(0.75, 0.2);
    this.t.rect(x, y, vertical ? 3 : len, vertical ? len : 3, c, s, h - 0.06);
  }

  /** Louvred vent: a dark well with bright slats. */
  vent(x, y, w, h, deck) {
    const { t, p } = this;
    t.plate(x, y, w, h, this.c(p.dark, 0.62), this.s(0.8, 0.3), deck, FLOOR, 4);
    const pitch = 10, n = Math.floor((w - 14) / pitch), slat = this.c(p.mid, 1.05), s = this.s(0.42, 0.5);
    for (let i = 0; i < n; i++) t.rect(x + 9 + i * pitch, y + 7, 5, h - 14, slat, s, deck - 0.12);
  }

  /** Access hatch: a proud lid in a dark gasket, with dogs at its rim. */
  hatch(x, y, w, h, deck, tone) {
    const { t, p } = this;
    const cut = [7, 7, 7, 7];
    t.rect(x - 4, y - 4, w + 8, h + 8, this.c(p.dark, 0.8), this.s(0.8, 0.2), deck - 0.16, cut.map(v => v + 2));
    t.plate(x, y, w, h, this.c(p.coat, tone), this.s(0.44, 0.12), deck - 0.05, deck + 0.05, 4, cut);
    const dog = this.c(p.dark, 1.2), s = this.s(0.4, 0.7);
    for (const [dx, dy] of [[0.25, 0], [0.75, 0], [0.25, 1], [0.75, 1]]) t.rect(x + w * dx - 5, y + h * dy - 4, 10, 8, dog, s, deck + 0.1);
  }

  /** Flush phased-array face: a grid of small dark tiles. */
  array(x, y, w, h, deck) {
    const { t, p } = this;
    t.plate(x, y, w, h, this.c(p.dark, 0.8), this.s(0.7, 0.3), deck, deck - 0.14, 3);
    const nx = Math.max(2, Math.round(w / 26)), ny = Math.max(2, Math.round(h / 26));
    const cw = (w - 8) / nx, ch = (h - 8) / ny;
    const s = this.s(0.24, 0.35);
    for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
      t.rect(x + 4 + i * cw + 1.5, y + 4 + j * ch + 1.5, cw - 3, ch - 3,
        this.c(p.dark, this.range(0.95, 1.35)), s, deck - 0.07);
    }
  }

  /** Open machinery bay: pipes and junction boxes on a dark floor. */
  bay(x, y, w, h, deck) {
    const { t, p, rnd } = this;
    t.plate(x, y, w, h, this.c(p.dark, 0.66), this.s(0.78, 0.35), deck, FLOOR, 5);
    let yy = y + 8;
    while (yy < y + h - 12) {
      const d = this.pick(7, 9, 13);
      if (yy + d > y + h - 6) break;
      const metal = this.pick(p.mid, p.bare, p.dark, p.dark);
      t.pipe(x + 6, yy, w - 12, d, this.c(metal, this.range(0.7, 0.95)), this.s(0.36, 0.75), FLOOR, 0.14);
      yy += d + this.pick(4, 6, 12);
    }
    const n = Math.max(1, Math.round(w / 90));
    for (let i = 0; i < n; i++) {
      const bw = this.range(14, 34), bx = x + 10 + (i + rnd() * 0.6) / n * (w - bw - 20);
      t.plate(bx, y + 6, bw, h - 12, this.c(this.pick(p.mid, p.dark), 1.1), this.s(0.5, 0.45), FLOOR + 0.1, FLOOR + 0.26, 3);
    }
  }

  /** Stencil block: bars and ticks (it is mirrored on one flank, so no letters). */
  stencil(x, y, deck, rgb = null) {
    const c = this.c(rgb || (this.clean ? this.p.dark : [214, 204, 184]), 1);
    for (let l = 0, lines = this.pick(1, 2, 2); l < lines; l++) {
      let xx = x;
      for (let i = 0, words = this.pick(2, 3); i < words; i++) {
        const w = this.range(6, 20);
        this.t.rect(xx, y + l * 8, w, 4, c, null, null);
        xx += w + 5;
      }
    }
  }

  /** Warning marks: a short run of diagonal bars. */
  chevrons(x, y, w) {
    const c = this.c(this.signal, 0.85);
    for (let i = 0; i < w; i += 14) for (let j = 0; j < 9; j++) this.t.rect(x + i + j * 0.8, y + j, 6, 1, c, null, null);
  }

  /** A welded repair plate over whatever is there (beta's yard habits). */
  patch(x, y, w, h, deck) {
    const { t, p } = this;
    const rgb = this.pick(p.primer, p.mid, p.bare, [118, 116, 92]);
    t.plate(x, y, w, h, this.c(rgb, this.range(0.8, 1)), this.s(0.62, 0.3), deck + 0.03, deck + 0.1, 3, [this.pick(0, 10), 0, this.pick(0, 10), 0]);
    this.rivets(x + 7, y + 7, w - 14, false, deck + 0.1, 20);
    this.rivets(x + 7, y + h - 7, w - 14, false, deck + 0.1, 20);
  }

  /**
   * One armour slab with its interior. Most of them stay calm: a face that
   * is detailed everywhere has no scale.
   */
  slab(x, y, w, h, finishKey) {
    const { t, p, rnd, clean } = this;
    const rgb = p[finishKey];
    const tone = this.range(0.97, 1.03), deck = DECK + this.range(-0.03, 0.05);
    const rough = clean ? 0.4 : 0.52, metal = 0.1;
    const id = rnd() * 256;
    const col = this.c(rgb, tone, id), sur = this.s(rough + this.range(-0.05, 0.05), metal);
    const g = 3;
    x += g; y += g; w -= g * 2; h -= g * 2;
    // Alpha cuts its armour to a pattern, beta shears it square
    const C = clean ? this.pick(14, 22, 26) : 8, side = rnd() < 0.5;
    const cut = clean ? (side ? [C, 0, C, 0] : [0, C, 0, C]) : [this.pick(0, C), this.pick(0, C), this.pick(0, C), 0];
    t.plate(x, y, w, h, col, sur, GAP, deck, clean ? 6 : 5, cut);
    const kind = rnd();
    const room = w > 130 && h > 90;
    if (room && kind < 0.24) {
      // framed face: a second, thicker plate standing on the first
      const m = 24;
      t.plate(x + m, y + m, w - m * 2, h - m * 2, this.c(rgb, tone * 1.05), this.s(rough - 0.06, metal), deck, deck + 0.09, 5,
        cut.map(v => (v ? v + 4 : clean ? 10 : 0)));
      this.rivets(x + 16, y + 11, w - 32, false, deck, clean ? 46 : 26);
      this.rivets(x + 16, y + h - 11, w - 32, false, deck, clean ? 46 : 26);
    } else if (room && kind < 0.42) {
      // service end: a bay or vent at one end, bare plate for the rest
      const bw = clamp(w * 0.32, 60, 130), bx = side ? x + 26 : x + w - 26 - bw, bh = Math.min(h - 40, 120);
      const by = y + (h - bh) * 0.5;
      if (rnd() < 0.55) this.bay(bx, by, bw, bh, deck);
      else this.vent(bx, by, bw, Math.min(bh, 64), deck);
      this.stencil(side ? bx + bw + 14 : bx - 80, by + 4, deck);
    } else if (room && kind < 0.54) {
      const aw = clamp(w * 0.3, 60, 130), ah = Math.min(h - 44, 90);
      this.array(side ? x + w - aw - 24 : x + 24, y + (h - ah) * 0.5, aw, ah, deck);
    } else if (room && kind < 0.72) {
      const hw = 46, hh = 62, hx = x + w * this.range(0.25, 0.6), hy = y + (h - hh) * 0.5;
      this.hatch(hx, hy, hw, hh, deck, tone);
      this.stencil(hx + hw + 14, hy + 6, deck);
      if (rnd() < 0.4) this.chevrons(hx - 2, hy + hh + 10, 52);
    }
    // joints: one or two across, sometimes one along
    if (kind >= 0.24) {
      for (let i = 1, n = this.pick(2, 2, 3); i < n; i++) {
        const gx = x + w * (i / n + this.range(-0.07, 0.07));
        const other = this.c(rgb, tone * this.range(0.94, 1.05));
        if (kind >= 0.72 && rnd() < 0.6) t.rect(gx, y + 9, x + w - 9 - gx, h - 18, other, null, null, cut.map(v => (v ? Math.max(0, v - 5) : 0)));
        this.groove(gx, y + 7, h - 14, true, deck);
      }
      if (kind >= 0.72 && rnd() < 0.5) this.groove(x + 7, y + h * this.pick(0.33, 0.66), w - 14, false, deck);
    }
    if (!clean && rnd() < 0.55 && room) {
      const pw = this.range(50, 110), ph = this.range(34, 70);
      this.patch(x + this.range(12, w - pw - 12), y + this.range(10, h - ph - 10), pw, ph, deck);
    }
  }

  /** Mechanical strip between two courses: open bays under broken covers. */
  strip(y, h) {
    const { t, p } = this;
    t.rect(0, y, 1024, h, this.c(p.dark, 0.6), this.s(0.8, 0.35), FLOOR);
    const d = (h - 12) / 3;
    for (let i = 0; i < 3; i++) {
      t.pipe(0, y + 5 + i * (d + 1), 1024, d - 1, this.c(i === 1 ? p.mid : p.dark, 1), this.s(0.34, 0.8), FLOOR, 0.12);
    }
    let x = this.range(0, 80);
    const end = x + 1024;
    while (x < end - 30) {
      const w = Math.min(end - x, this.pick(24, 40, 120, 180, 250));
      const kind = this.rnd();
      if (w < 60) t.plate(x, y + 2, w * 0.6, h - 4, this.c(p.mid, 0.9), this.s(0.44, 0.6), FLOOR + 0.1, FLOOR + 0.24, 3);
      else if (kind < 0.62) {
        t.plate(x, y + 2, w - 8, h - 4, this.c(this.clean ? p.mid : p.dark, 1.05), this.s(0.5, 0.35), GAP, DECK - 0.06, 4, [8, 8, 0, 0]);
        this.rivets(x + 10, y + h * 0.5, w - 28, false, DECK - 0.06, 34);
      } else if (kind < 0.8) this.vent(x, y + 3, w - 8, h - 6, GAP + 0.1);
      x += w;
    }
  }
}

/** Armour: three slab courses of unequal height, two mechanical strips. */
function paintHull(yard) {
  const { t, rnd } = yard;
  t.rect(0, 0, 1024, 1024, yard.c(yard.p.dark, 0.5), yard.s(0.8, 0.3), GAP);
  const course = (y, h, n) => {
    // cuts land on the lattice's own edge, so the shader's per-repeat tone
    // step (it changes at u = 0) always falls on a joint
    const cuts = [0];
    for (let i = 1; i < n; i++) cuts.push(Math.round(1024 * (i / n + (rnd() - 0.5) * 0.46 / n) / 8) * 8);
    cuts.push(1024);
    for (let i = 0; i < n; i++) yard.slab(cuts[i], y, cuts[i + 1] - cuts[i], h, rnd() < 0.3 ? 'soft' : 'coat');
  };
  course(0, 226, 3);
  yard.strip(226, 38);
  course(264, 150, 4);
  course(414, 232, 2);
  yard.strip(646, 26);
  course(672, 98, 5);
  course(770, 254, 3);
}

/** Structure: dark, dense, mostly machinery - the contrast the armour needs. */
function paintTrim(yard) {
  const { t, p, rnd } = yard;
  t.rect(0, 0, 1024, 1024, yard.c(p.dark, 0.55), yard.s(0.75, 0.5), GAP);
  let y = 0;
  const rows = [150, 74, 190, 60, 170, 110, 74, 196];
  rows.forEach((h, row) => {
    if (row % 4 === 1 || row === 6) { yard.strip(y, h); y += h; return; }
    let x = 0;
    while (x < 1024) {
      let w = yard.pick(96, 128, 176, 224);
      if (1024 - x - w < 90) w = 1024 - x;
      const kind = rnd(), deck = 0.5 + rnd() * 0.08;
      const rgb = kind < 0.2 ? p.mid : p.dark;
      t.plate(x + 3, y + 3, w - 6, h - 6, yard.c(rgb, yard.range(0.86, 1.2)), yard.s(yard.range(0.38, 0.6), 0.62), GAP, deck, 5,
        yard.clean ? [14, 0, 14, 0] : null);
      if (kind < 0.36) yard.bay(x + 18, y + 18, w - 36, h - 36, deck);
      else if (kind < 0.52) yard.vent(x + 18, y + 20, w - 36, Math.min(h - 40, 70), deck);
      else if (kind < 0.62) yard.array(x + 18, y + 18, w - 36, h - 36, deck);
      else {
        yard.rivets(x + 13, y + 13, w - 26, false, deck, 24);
        yard.rivets(x + 13, y + h - 13, w - 26, false, deck, 24);
        if (kind < 0.8) yard.groove(x + w * 0.5, y + 8, h - 16, true, deck);
      }
      x += w;
    }
    y += h;
  });
}

/** Livery: broad plates of paint. Alpha keeps it immaculate, beta flakes. */
function paintLivery(yard, faction) {
  const { t, p, rnd, clean } = yard;
  const paint = FACTION_PAINT[faction] || FACTION_PAINT.alpha;
  t.rect(0, 0, 1024, 1024, yard.c(p.dark, 0.6), yard.s(0.75, 0.3), GAP);
  for (const [y, h, n] of [[0, 340, 2], [340, 300, 3], [640, 384, 2]]) {
    let x = 0;
    for (let i = 0; i < n; i++) {
      const x1 = i === n - 1 ? 1024 : Math.round(1024 * ((i + 1) / n + (rnd() - 0.5) * 0.12) / 8) * 8;
      const w = x1 - x, deck = DECK + rnd() * 0.04, C = clean ? 26 : 8;
      const tone = 0.86 * yard.range(0.95, 1.05);
      t.plate(x + 3, y + 3, w - 6, h - 6, yard.c(paint, tone), yard.s(clean ? 0.3 : 0.5, 0.08), GAP, deck, 6, i % 2 ? [C, 0, C, 0] : [0, C, 0, C]);
      if (rnd() < 0.7) {
        const m = 26;
        t.plate(x + m, y + m, w - m * 2, h - m * 2, yard.c(paint, tone * 1.04), yard.s(clean ? 0.26 : 0.46, 0.08), deck, deck + 0.07, 5, [C, C, C, C]);
      }
      yard.rivets(x + 15, y + 14, w - 30, false, deck, clean ? 60 : 28);
      if (rnd() < 0.5) yard.stencil(x + 60, y + h - 70, deck, clean ? [226, 238, 246] : [232, 214, 190]);
      if (rnd() < 0.35) yard.hatch(x + w * 0.55, y + h * 0.4, 44, 54, deck, 0.9);
      if (!clean) {
        // flaked patches down to primer and steel, clustered on the plate edges
        for (let c = 0; c < 7; c++) {
          const ex = x + (rnd() < 0.6 ? yard.pick(16, w - 16) : rnd() * w), ey = y + yard.pick(14, h - 14, rnd() * h);
          for (let f = 0; f < 5; f++) {
            const fx = ex + (rnd() - 0.5) * 34, fy = ey + (rnd() - 0.5) * 22, r = 2 + rnd() * 6;
            t.disc(fx, fy, r, yard.c(p.primer, 0.9), yard.s(0.75, 0.1), null);
            t.disc(fx + 1, fy + 1, r * 0.55, yard.c(p.bare, 0.8), yard.s(0.4, 0.6), null);
          }
        }
      }
      x = x1;
    }
  }
}

const _sets = new Map();

/**
 * Plating set of a faction. `variant`: 'hull' (armour), 'trim' (bare
 * structure and machinery) or 'paint' (livery). { map, normalMap, ormMap }.
 */
export function getHullTextures(faction, variant = 'hull') {
  const key = `${faction}:${variant}`;
  let set = _sets.get(key);
  if (!set) _sets.set(key, set = paintPlates(faction, variant));
  return set;
}

/** Paint one set at a resolution (exported for the tests). */
export function paintPlates(faction, variant, size = variant !== 'hull' || isMobileDevice() ? 512 : 1024) {
  const beta = faction === 'beta';
  const yard = new Yard(new Tile(size), faction, (beta ? 7793 : 4261) + { hull: 0, trim: 99, paint: 31 }[variant]);
  if (variant === 'trim') paintTrim(yard);
  else if (variant === 'paint') paintLivery(yard, faction);
  else paintHull(yard);
  return finish(yard.t, {
    bare: yard.p.bare,
    wear: beta ? 0.2 : 0.02,
    streak: beta ? 0.5 : 0.3,
    grime: beta ? 0.55 : 0.3,
    relief: variant === 'trim' ? 3.4 : 3
  });
}

// ---------------------------------------------------------------------------
// The fine layer
// ---------------------------------------------------------------------------

let _detail = null;
/**
 * Close-up surface, shared by every plated material of both sides:
 *   RG  slope of service tiles, fasteners, brushed grain and pitting
 *   B   cavity shade of the same (0.5 = neutral)
 *   A   low-frequency noise the shader stretches into streaks and grime
 * Its mip chain fades to a flat grey, which is what fades the layer with
 * distance: no fine relief is left to shimmer once it is sub-pixel.
 */
export function getHullDetailTexture() {
  if (_detail) return _detail;
  const n = 512, m = n - 1;
  const rnd = mulberry32(5150);
  const H = new Float32Array(n * n).fill(0.5);
  // service tiles: a small irregular grid, a few courses of a few widths
  const rect = (x, y, w, h, v) => {
    for (let j = y; j < y + h; j++) { const o = (j & m) * n; for (let i = x; i < x + w; i++) H[o + (i & m)] = v; }
  };
  for (let y = 0; y < n;) {
    let h = [44, 60, 84, 100][Math.floor(rnd() * 4)];
    if (n - y - h < 40) h = n - y;
    for (let x = 0; x < n;) {
      let w = [40, 64, 96, 148][Math.floor(rnd() * 4)];
      if (n - x - w < 36) w = n - x;
      const lift = 0.55 + rnd() * 0.07;
      rect(x + 1, y + 1, w - 2, h - 2, lift - 0.05);
      rect(x + 2, y + 2, w - 4, h - 4, lift);
      const k = rnd();
      if (k < 0.2 && w > 50) {                       // slotted cover
        for (let i = 0, c = 4; i < c; i++) rect(x + 12, y + 12 + i * 7, w - 24, 3, lift - 0.16);
      } else if (k < 0.34 && w > 50 && h > 50) {     // small access plate
        rect(x + 11, y + 11, w - 22, h - 22, lift - 0.14);
        rect(x + 13, y + 13, w - 26, h - 26, lift + 0.05);
      }
      for (const [fx, fy] of [[6, 6], [w - 8, 6], [6, h - 8], [w - 8, h - 8]]) {   // fasteners
        rect(x + fx - 1, y + fy - 1, 4, 4, lift - 0.1);
        rect(x + fx, y + fy, 2, 2, lift + 0.07);
      }
      x += w;
    }
    y += h;
  }
  const fbm = makeFbm(n, 5, 5, mulberry32(77), 0.58);
  // brushed along the hull: a short running average of white noise per row
  for (let y = 0; y < n; y++) {
    let v = 0;
    const o = y * n, amp = 0.012 + 0.02 * rnd();
    for (let x = -24; x < n; x++) {
      v += ((rnd() - 0.5) - v) * 0.12;
      if (x >= 0) H[o + x] += v * amp * 3 + (rnd() > 0.9985 ? -0.09 : 0);
    }
  }
  const data = new Uint8Array(n * n * 4);
  const soft = boxBlur(H, n, 4);
  for (let y = 0; y < n; y++) {
    const o = y * n, up = ((y - 1) & m) * n, dn = ((y + 1) & m) * n;
    for (let x = 0; x < n; x++) {
      const i = o + x, p = i * 4;
      data[p] = clamp(127.5 - (H[o + ((x + 1) & m)] - H[o + ((x - 1) & m)]) * 420, 0, 255);
      data[p + 1] = clamp(127.5 - (H[dn + x] - H[up + x]) * 420, 0, 255);
      data[p + 2] = clamp(127.5 + (H[i] - soft[i]) * 900, 0, 255);
      data[p + 3] = clamp((fbm[i] - 0.5) * 470 + 127.5, 0, 255);
    }
  }
  _detail = dataTexture(data, n, { anisotropy: 4 });
  return _detail;
}

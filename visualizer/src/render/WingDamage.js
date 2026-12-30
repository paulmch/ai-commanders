import * as THREE from 'three';
import { HEAT_GLSL, damageClock, shardTexture } from './DamageLook.js';
import { radiatorLook } from './Heat.js';
import { soupOf, splitPolygon } from './TornEnds.js';
import { buildShipMaterials, finMaterial } from './Hulls.js';

/**
 * Radiator wings that were shot at.
 *
 * A wing is a thin sheet of coolant channels between a hot root and a cool
 * tip. A round leaves a ragged hole in it, the channels it cut run dry and go
 * dark from the hole outward, then, once the loop is shut off, all the way
 * back to the root, while molten coolant sprays out of the stubs. How much of
 * a wing goes dark is not decoration: it is the cooling the recording says
 * the panel lost (`health_pct`).
 *
 * Everything a wing has lost is baked into ONE small texture per struck wing
 * (`bakeWing`), written once per hit:
 *   R  distance to the nearest torn edge (128 = on it, below = gone)
 *   G  when that edge was torn (it cools)
 *   B  when the coolant channel ran dry (255 = still running); one column of
 *      texels per channel
 *   A  soot and heat tint
 * Fins, frame and shadow read the same texture, so a hole is a hole in all
 * three, however many there are, for one lookup. A struck wing draws itself
 * instead of riding in the ship's batch (render/RigidBatch.js): no extra
 * pass, and an unhurt wing costs nothing.
 *
 * `wingEvents`, `wingShapes` and `bakeWing` are pure functions of the
 * recording, so scrubbing back and forth gives the same wing.
 */

/** Coolant channels per bay of a wing (the lanes of render/Heat.js radiatorLook). */
export const LANES = 16;
/** Rows of the damage texture, root to tip. */
export const ROWS = 64;
/** Distance the R channel covers either side of an edge, in spans. */
export const REACH = 0.12;
/** Seconds the G channel covers, back from the wing's newest hit. */
export const EDGE_S = 20;
/** The B channel: channels can still run dry VALVE_S after the newest hit, and stay readable for DRY_S. */
const VALVE_S = 5, DRY_S = 30;
/** A torn-off wing is drawn for this long. */
export const PIECE_LIFE = 16;
/** How long the cut channels spray (until the loop is shut off). */
export const SPRAY_S = 4;

const SIDES = { dorsal: [0, 1], ventral: [0, -1], port: [1, 0], starboard: [-1, 0] };
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const hash = (a, b, c = 0) => {
  const x = Math.sin(a * 12.9898 + b * 78.233 + c * 37.719) * 43758.5453;
  return x - Math.floor(x);
};

/**
 * Which stretch of which drawn wing each of the engine's four panels is.
 * Hulls draw two or four wings; on a two-winged hull every wing carries two
 * panels side by side.
 * @param {Array<{x, y}>} wings  root positions
 * @returns {Object<string, {wing, from, to}>}  from/to: share of the wing's length
 */
export function wingPatches(wings) {
  const out = {};
  if (!wings.length) return out;
  const room = Math.max(1, Math.ceil(4 / wings.length));
  const used = new Array(wings.length).fill(0);
  const bids = [];
  Object.entries(SIDES).forEach(([side, [sx, sy]], order) => wings.forEach((p, wing) => {
    const l = Math.hypot(p.x, p.y) || 1;
    bids.push({ side, wing, d: Math.round((p.x * sx + p.y * sy) / l * 1000), order });
  }));
  bids.sort((a, b) => b.d - a.d || a.order - b.order || a.wing - b.wing);
  for (const { side, wing } of bids) {
    if (out[side] || used[wing] >= room) continue;
    out[side] = { wing, from: used[wing] / room, to: (used[wing] + 1) / room };
    used[wing]++;
  }
  return out;
}

/**
 * The hits a ship's panels took, in time order: {t, side, cause, lost,
 * health, destroyed}. `lost` is the share of the panel's cooling this hit
 * cost. Recordings that name no panel fall back to the hull's damage level
 * (`levels`: [{t, level}] at each hit): a panel gives way when the level
 * passes its own seeded threshold.
 */
export function wingEvents(wrecks, { recorded = true, levels = [], seed = 1 } = {}) {
  const out = [], left = {};
  const push = (t, side, cause, health, destroyed) => {
    const before = left[side] ?? 1;
    const after = destroyed ? 0 : clamp(health ?? before - 0.35, 0.02, 1);
    if (before <= 0 || !(before - after > 0.004)) return;
    left[side] = after;
    out.push({ t, side, cause, lost: before - after, health: after, destroyed: after <= 0 });
  };
  for (const w of wrecks || []) {
    if (w.kind === 'radiator') push(w.t, SIDES[w.side] ? w.side : 'dorsal', w.cause || 'slug', Number.isFinite(w.health) ? w.health / 100 : null, w.destroyed);
  }
  if (out.length || recorded) return out;
  Object.keys(SIDES).forEach((side, i) => {
    let step = 0;
    for (const { t, level } of levels) {
      if (level <= (0.25 + 0.7 * hash(seed, 1000 + i)) * (1 + 0.5 * step)) continue;
      push(t, side, 'slug', null, false);
      if (++step > 1) break;
    }
  });
  return out.sort((a, b) => a.t - b.t);
}

/**
 * What one hit takes out of a wing, in kit units (x along the wing from its
 * forward end, y out from the root).
 * @param {Object} ev     wingEvents row plus `out` (0 stowed .. 1 deployed), `seed`
 * @param {Object} wing   {len, span}
 * @param {Object} patch  {from, to} of the panel
 * @param {number} x      where along the wing it went through
 * @returns {{holes: Array, cut: ?Object}}
 */
export function wingShapes(ev, wing, patch, x) {
  const { len, span } = wing, s = ev.seed, h = (k) => hash(s, k);
  const x0 = patch.from * len, x1 = patch.to * len, wide = x1 - x0;
  const holes = [];
  // Fins rip along their channels: holes are longer out than along
  const hole = (px, py, r, tall = 1.15 + 0.6 * h(holes.length + 40)) => holes.push({ x: px, y: py, rx: r, ry: r * tall, seed: hash(s, 60 + holes.length) * 40 });
  const spread = (n, about, far, lo, hi) => {
    for (let i = 0; i < n; i++) {
      const a = 6.2832 * h(100 + i), d = far * (0.35 + 0.65 * h(130 + i));
      hole(about[0] + d * Math.cos(a), clamp(about[1] + d * Math.sin(a), 0.06 * span, 0.97 * span), lo + (hi - lo) * h(160 + i) ** 2);
    }
  };
  let cut = null;
  if (ev.cause === 'wash') {
    // A torch burns the sheet back from its tip and blisters what is left
    const keep = ev.destroyed ? 0.16 + 0.12 * h(1) : 1 - 0.75 * (1 - ev.health);
    cut = { x0, x1, y: keep * span, amp: 0.13 * span, melt: true, seed: s };
    for (let i = 0; i < 9; i++) hole(x0 + wide * h(200 + i), keep * span * (0.55 + 0.45 * h(220 + i)), span * (0.012 + 0.05 * h(240 + i) ** 2), 1);
  } else if (ev.cause === 'blast') {
    const n = 5 + Math.round(12 * ev.lost);
    for (let i = 0; i < n; i++) hole(x0 + wide * h(200 + i), span * (0.12 + 0.86 * h(220 + i)), span * (0.008 + 0.045 * h(240 + i) ** 2));
  } else {
    const torp = ev.cause === 'torpedo';
    const r = clamp((torp ? 0.36 : 0.30) * ev.lost * wide, 0.032 * span, Math.min(0.22 * span, 0.34 * wide));
    const y = span * (0.30 + 0.38 * h(2));
    if (ev.out < 0.5) {
      // Stowed, the wing is a pack of nested fins: one round goes through
      // them all, and the wing comes out with the same hole again and again
      for (let i = 0; i < 4; i++) hole(x + 0.12 * r * (h(20 + i) - 0.5), span * (0.17 + 0.05 * h(3) + 0.215 * i), 0.62 * r);
    } else {
      hole(x, y, r);
      spread(torp ? 16 : 3 + Math.round(5 * h(4)), [x, y], (torp ? 3.6 : 2.7) * r, 0.06 * r, 0.30 * r);
      // a big hole rips on to the tip
      if (ev.lost > 0.45 && !ev.destroyed) holes.push({ x, y, rx: 0.42 * r, rip: span * 1.05, lean: 0.5 * (h(5) - 0.5), seed: 40 * h(6) });
    }
  }
  if (ev.destroyed && !cut) cut = { x0, x1, y: span * (0.14 + 0.16 * h(7)), amp: 0.16 * span, melt: false, seed: s };
  // It breaks off with its end rails; now and then one stays behind as a lone strut
  if (cut) {
    cut.lo = patch.from <= 0 && h(8) > 0.3 ? -0.2 * len : x0;
    cut.hi = patch.to >= 1 && h(9) > 0.3 ? 1.2 * len : x1;
  }
  return { holes, cut };
}

/** Signed distance (kit units) to a hole's torn rim: negative inside. */
function holeDistance(o, x, y) {
  if (o.rip) {
    // a wedge from the hole out through the tip, opening as it goes
    const out = clamp((y - o.y) / (o.rip - o.y), 0, 1);
    const mid = o.x + o.lean * (y - o.y) + 0.16 * o.rx * Math.sin(y / o.rx * 2.1 + o.seed);
    return Math.max(Math.abs(x - mid) - o.rx * (0.18 + 1.25 * out), o.y - y);
  }
  const dx = (x - o.x) / o.rx, dy = (y - o.y) / o.ry, d = Math.hypot(dx, dy);
  if (d > 4) return (d - 1.4) * Math.min(o.rx, o.ry);
  const a = Math.atan2(dy, dx);
  const rim = 1 + 0.20 * Math.sin(3 * a + o.seed) + 0.13 * Math.sin(7 * a + 2.3 * o.seed) + 0.08 * Math.sin(13 * a + 4.1 * o.seed);
  return (d - rim) * Math.min(o.rx, o.ry);
}

/** The same for the line a wing broke along: negative beyond it. */
function cutDistance(c, x, y) {
  const u = (x - c.x0) / (c.x1 - c.x0), tooth = c.melt ? 0 : 0.34 * (hash(c.seed, Math.floor(u * 19), 3) - 0.5);
  const line = c.y + c.amp * (0.5 * Math.sin(5.1 * u + c.seed) + 0.32 * Math.sin(12.7 * u + 1.7 * c.seed) + tooth);
  return Math.max(line - y, c.lo - x, x - c.hi);
}

/**
 * Bake the first `n` hits of a wing.
 * @param {Object} wing  {len, span, bays}
 * @param {Array}  hits  wingEvents rows with `out`, `seed`, `patch`
 * @param {number} piece  index of the hit whose broken-off part is wanted instead of the wing, or -1
 * @returns {{data: Uint8Array, width, height, newest, dead: number, holes: Array}}
 */
export function bakeWing(wing, hits, n = hits.length, data = null, piece = -1) {
  const { len, span, bays } = wing, W = bays * LANES, H = ROWS;
  data = data || new Uint8Array(W * H * 4);
  const dry = new Float32Array(W).fill(Infinity), through = new Float32Array(W).fill(Infinity);
  const shapes = [];
  let newest = -Infinity;
  for (let k = 0; k < n; k++) {
    const ev = hits[k], a = Math.round(ev.patch.from * W), b = Math.round(ev.patch.to * W);
    newest = Math.max(newest, ev.t);
    // As many channels run dry as the panel lost of its cooling: the ones nearest the hole
    const alive = [];
    for (let i = a; i < b; i++) if (dry[i] === Infinity) alive.push(i);
    const want = Math.round((1 - ev.health) * (b - a)) - (b - a - alive.length);
    const at = alive.length ? alive[Math.floor((0.12 + 0.76 * hash(ev.seed, 11)) * alive.length)] : (a + b) >> 1;
    const x = (at + 0.5) / W * len, s = wingShapes(ev, wing, ev.patch, x);
    const y = s.holes[0]?.y ?? span * 0.5;
    alive.sort((i, j) => Math.abs(i - at) - Math.abs(j - at) || i - j);
    for (const i of alive.slice(0, Math.max(0, want))) { dry[i] = ev.t; through[i] = Math.abs((i + 0.5) / W * len - x) < (s.holes[0]?.rx ?? 0) ? y : Infinity; }
    ev.x = x; ev.y = y; ev.r = s.holes[0]?.rx ?? 0.05 * span;
    shapes.push({ ev, ...s });
  }
  const soften = 1 / (2 * REACH * span);
  let dead = 0;
  for (let i = 0; i < W; i++) if (dry[i] < Infinity) dead++;
  for (let j = 0; j < H; j++) {
    const y = (j + 0.5) / H * span;
    for (let i = 0; i < W; i++) {
      const x = (i + 0.5) / W * len, o = (j * W + i) * 4;
      let d = REACH * span, t = -Infinity, soot = 0;
      for (let k = 0; k < shapes.length; k++) {
        const { ev, holes, cut } = shapes[k];
        if (piece < 0 || k <= piece) {
          for (const q of holes) {
            const e = holeDistance(q, x, y);
            if (e < d) { d = e; t = ev.t; }
            if (!q.rip) soot = Math.max(soot, 0.85 * clamp(1 - e / (1.6 * q.rx + 0.03 * span), 0, 1));
          }
        }
        if (cut) {
          let e = cutDistance(cut, x, y);
          if (k === piece) e = 0.012 * span - e;                     // the other side of the same line
          else if (piece >= 0) continue;
          if (e < d) { d = e; t = ev.t; }
          soot = Math.max(soot, clamp(1 - e / ((cut.melt ? 0.5 : 0.12) * span), 0, 1) * (cut.melt ? 1 : 0.6));
        }
        if (ev.cause === 'blast' && y > 0 && x > ev.patch.from * len && x < ev.patch.to * len) soot = Math.max(soot, 0.55 * ev.lost + 0.25);
      }
      data[o] = Math.round(255 * clamp(0.5 + d * soften, 0, 1));
      data[o + 1] = t === -Infinity ? 255 : Math.round(255 * clamp((newest - t) / EDGE_S, 0, 1));
      if (dry[i] === Infinity) data[o + 2] = 255;
      else {
        // Past the hole the channel is empty at once; short of it the pump
        // keeps feeding the leak until the loop is shut off
        const at = dry[i] + (piece >= 0 ? 0.1 + 0.4 * hash(i, 5) : y > through[i] ? 0.1 + 0.5 * (y - through[i]) / span : 2.6 + 1.6 * hash(i, 5)) + 0.3 * hash(i, 9);
        data[o + 2] = Math.round(250 * clamp((newest + VALVE_S - at) / DRY_S, 0, 1));
      }
      data[o + 3] = Math.round(255 * clamp(soot, 0, 1));
    }
  }
  return { data, width: W, height: H, newest, dead: dead / W };
}

/**
 * The bend a wing carries after its first `n` hits: where it starts, how
 * far it leans (radians, signed), about which point along the wing, and a
 * ripple. Blasts and torches warp a sheet, a slug only folds what hangs on
 * beyond a big hole.
 */
export function wingBend(wing, hits, n = hits.length) {
  let angle = 0, y = 0.4 * wing.span, z = 0, wide = wing.len, ripple = 0;
  for (let k = 0; k < n; k++) {
    const ev = hits[k], big = ev.lost * (ev.cause === 'slug' ? 0.55 : ev.cause === 'torpedo' ? 0.9 : 1.05);
    const side = hash(ev.seed, 12) < 0.5 ? -1 : 1;
    ripple = Math.min(0.06 * wing.span, ripple + 0.05 * wing.span * big);
    if (big * 0.85 <= Math.abs(angle) || ev.out < 0.5) continue;
    angle = side * Math.min(0.75, big * 0.85);
    y = clamp((ev.y ?? y) - 0.10 * wing.span, 0.1 * wing.span, 0.6 * wing.span);
    z = (ev.x ?? wing.len / 2) - wing.len / 2;
    wide = 0.55 * wing.len * (ev.patch.to - ev.patch.from);
  }
  return { angle, y, z, wide, ripple };
}

/**
 * Cut the triangles of a wing (non-indexed) at `steps` heights, so that its
 * long flat boxes can follow a bend. Every edge that crosses a height is cut
 * at the same point, so the pieces still meet.
 */
export function sliceWing(geometry, span, steps = 9) {
  const soup = soupOf(geometry), y = soup.position + 1, out = [], step = span / steps;
  const fan = (poly) => { for (let k = 1; k + 1 < poly.length; k++) out.push(poly[0], poly[k], poly[k + 1]); };
  for (let i = 0; i < soup.count; i += 3) {
    const a = soup.coord(i, 1), b = soup.coord(i + 1, 1), c = soup.coord(i + 2, 1), hi = Math.max(a, b, c) - 1e-6 * span;
    let h = (Math.floor(Math.min(a, b, c) / step + 1e-6) + 1) * step;
    if (h >= hi) { out.push(i, i + 1, i + 2); continue; }
    let rest = [soup.vertex(i), soup.vertex(i + 1), soup.vertex(i + 2)];
    for (; h < hi && rest.length > 2; h += step) {
      const [below, above] = splitPolygon(rest, v => v[y] - h);
      fan(below);
      rest = above;
    }
    fan(rest);
  }
  return soup.build(out);
}

// ---------------------------------------------------------------------------
// Shaders: a patch over whatever material the wing wears
// ---------------------------------------------------------------------------
const VERTEX_PARS = /* glsl */`
  uniform vec4 uBend;     // where the bend starts (y), angle, its middle (z), 1 / width
  uniform vec3 uWing;     // length, span, ripple
  varying vec2 vWing;
  float wingLean(vec3 p) {
    float d = (p.z - uBend.z) * uBend.w, out1 = max(p.y - uBend.x, 0.0);
    return uBend.y * (0.25 + 0.75 / (1.0 + d * d)) * out1 / (out1 + 0.22 * uWing.y);
  }
`;
const VERTEX_NORMAL = /* glsl */`
  {
    float lean = 1.35 * wingLean(position), cl = cos(lean), sl = sin(lean);
    float wave = uWing.z * 9.0 / uWing.y * cos(9.0 * position.y / uWing.y + 5.0 * position.z / uWing.x + uBend.z);
    objectNormal = vec3(cl * objectNormal.x + sl * objectNormal.y, cl * objectNormal.y - sl * objectNormal.x - wave * objectNormal.x, objectNormal.z);
  }`;
const VERTEX_BEND = /* glsl */`
  vWing = vec2(position.z + 0.5 * uWing.x, position.y);
  {
    float lean = wingLean(position), out1 = max(position.y - uBend.x, 0.0);
    transformed.x += out1 * sin(lean) + uWing.z * sin(9.0 * position.y / uWing.y + 5.0 * position.z / uWing.x + uBend.z) * position.y / uWing.y;
    transformed.y -= out1 * (1.0 - cos(lean));
  }`;
const FRAGMENT_PARS = /* glsl */`
  uniform sampler2D uTear;
  uniform sampler2D uTorn;
  uniform vec3 uWing;
  uniform vec3 uTorn2;    // newest hit, channels along the wing, how far the frame outlasts the fins (spans)
  uniform float uGone;    // 0 .. 1: a torn-off piece breaks up as it is left behind
  uniform float uNowW;
  varying vec2 vWing;
`;
// Everything is decided once, before the lighting
const FRAGMENT_TEAR = /* glsl */`
  vec2 wq = vec2(vWing.x / uWing.x, vWing.y / uWing.y);
  vec4 wd = texture2D(uTear, wq), wn = texture2D(uTorn, vWing * 0.55);
  float wLane = (floor(wq.x * uTorn2.y) + 0.5) / uTorn2.y;
  // torn sheet has corners; a stub of pipe sticks out further than the fins
  float wEdge = (wd.r - 0.5) * ${(2 * REACH).toFixed(3)} + 0.020 * (wn.g - 0.5) + 0.010 * (wn.a - 0.35);
  wEdge += uTorn2.z * (0.12 + 0.88 * fract(sin(floor(wq.x * uTorn2.y * 0.5) * 12.99) * 437.585));
  if (wEdge < 0.0 || wn.g < uGone) discard;
  float wAge = uNowW - uTorn2.x + wd.g * ${EDGE_S.toFixed(1)};
  float wRim = 1.0 - smoothstep(0.0, 0.016, wEdge);
  float wHot = wd.g > 0.995 ? 0.0 : (1.5 * exp(-max(wAge, 0.0) / 1.1) + 0.42 * exp(-max(wAge, 0.0) / 5.0)) * exp(-max(wEdge, 0.0) / 0.022) * (0.55 + 0.9 * wn.b);
  float wRun = texture2D(uTear, vec2(wLane, wq.y)).b;
  // seconds since this channel ran dry; the metal gives up its heat a little later
  float wDry = wRun > 0.99 ? -1.0 : uNowW - uTorn2.x - ${VALVE_S.toFixed(1)} + wRun * ${(DRY_S * 255 / 250).toFixed(3)};
  float wFlow = wDry < 0.0 ? 1.0 : exp(-max(wDry, 0.0) / 1.3);
  float wSoot = wd.a * (0.55 + 0.6 * wn.b);
`;
const FRAGMENT_COLOR = /* glsl */`
  diffuseColor.rgb *= 1.0 - 0.72 * clamp(wSoot, 0.0, 1.0);
  diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.20, 0.196, 0.19) * (0.5 + 0.9 * wn.b), 0.85 * wRim);
`;

/** `material` with the wing's tears in it: a clone, every one of a kind sharing one program. */
export function tornMaterial(material, uniforms, slack) {
  const m = material.clone(), hook = Object.hasOwn(material, 'onBeforeCompile') ? material.onBeforeCompile : null;
  const key = Object.hasOwn(material, 'customProgramCacheKey') ? material.customProgramCacheKey() : 'plain';
  m.defines = { ...(material.defines || {}), WING_TORN: 1 };   // (copy() drops them)
  const own = { ...uniforms, uTorn2: { value: new THREE.Vector3(0, uniforms.uTorn2.value.y, slack) } };
  m.onBeforeCompile = (sh, renderer) => {
    hook?.call(material, sh, renderer);
    Object.assign(sh.uniforms, own);
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', `#include <common>\n${VERTEX_PARS}`)
      .replace('#include <beginnormal_vertex>', `#include <beginnormal_vertex>${VERTEX_NORMAL}`)
      .replace('#include <begin_vertex>', `#include <begin_vertex>${VERTEX_BEND}`);
    const heat = sh.fragmentShader.includes('vec3 heatRamp(') ? '' : HEAT_GLSL;
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', `#include <common>\n${heat}\n${FRAGMENT_PARS}`)
      .replace('#include <logdepthbuf_fragment>', `#include <logdepthbuf_fragment>\n${FRAGMENT_TEAR}`)
      .replace('#include <color_fragment>', `#include <color_fragment>\n${FRAGMENT_COLOR}`)
      .replace('#include <aomap_fragment>', `#include <aomap_fragment>\n  totalEmissiveRadiance += heatRamp(wHot) * smoothstep(0.03, 0.16, wHot);`);
  };
  m.customProgramCacheKey = () => `${key}|torn-wing-v1`;
  m.userData.torn = own;
  return m;
}

/** What the sun's shadow map draws of a torn wing. */
function tornShadow(uniforms) {
  const m = new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking });
  m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, uniforms);
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', `#include <common>\n${VERTEX_PARS}`)
      .replace('#include <begin_vertex>', `#include <begin_vertex>${VERTEX_BEND}`);
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', '#include <common>\nuniform sampler2D uTear;\nuniform vec3 uWing;\nvarying vec2 vWing;')
      .replace('#include <map_fragment>', 'if (texture2D(uTear, vec2(vWing.x / uWing.x, vWing.y / uWing.y)).r < 0.5) discard;');
  };
  m.customProgramCacheKey = () => 'torn-wing-shadow-v1';
  return m;
}

/** One struck wing (or the piece that came off it): its texture, geometry and materials. */
class TornWing {
  /** @param {?TornWing} from  the wing this one broke off: it lends its geometry */
  constructor(panel, wing, { shadows, slices }, from = null) {
    const { len, span, bays } = wing;
    this.wing = wing;
    this.lent = !!from;
    const W = bays * LANES;
    this.texture = new THREE.DataTexture(new Uint8Array(W * ROWS * 4), W, ROWS, THREE.RGBAFormat, THREE.UnsignedByteType);
    this.texture.magFilter = this.texture.minFilter = THREE.LinearFilter;
    this.uniforms = {
      uTear: { value: this.texture }, uTorn: { value: shardTexture() }, uNowW: damageClock,
      uBend: { value: new THREE.Vector4(0, 0, 0, 1) }, uWing: { value: new THREE.Vector3(len, span, 0) },
      uTorn2: { value: new THREE.Vector3(0, W, 0) }, uGone: { value: 0 }
    };
    this.shadow = shadows ? tornShadow(this.uniforms) : null;
    this.parts = from ? [] : panel.children.filter(c => c.isMesh && !c.userData.damageFx).map((mesh) => {
      const home = mesh.userData.wingHome || { material: mesh.material, geometry: mesh.geometry };
      const fins = !!home.material.emissiveMap;
      if (fins) radiatorLook(home.material);
      return { mesh, home, fins, geometry: sliceWing(home.geometry, span, slices), material: tornMaterial(home.material, this.uniforms, fins ? 0 : 0.055) };
    });
    if (!from) return;
    this.parts = from.parts.map((p) => {
      const material = tornMaterial(p.home.material, this.uniforms, p.fins ? 0 : 0.055);
      return { ...p, material, mesh: new THREE.Mesh(p.geometry, material) };
    });
  }

  /** Bake what the first `n` hits did (or the piece hit `piece` broke off). */
  bake(hits, n, piece = -1) {
    const b = bakeWing(this.wing, hits, n, this.texture.image.data, piece);
    this.texture.needsUpdate = true;
    this.bend = wingBend(this.wing, hits, n);
    for (const p of this.parts) p.material.userData.torn.uTorn2.value.x = b.newest;
    return b;
  }

  /** How far out the wing is decides how much of the bend shows; the glow follows the ship's radiators. */
  pose(deploy) {
    const { angle, y, z, wide, ripple } = this.bend, u = this.uniforms;
    u.uBend.value.set(y, angle * deploy, z, 1 / wide);
    u.uWing.value.z = ripple * deploy;
    for (const p of this.parts) {
      if (!p.fins) continue;
      p.material.emissive.copy(p.home.material.emissive);      // hue and level: render/Heat.js
      p.material.emissiveIntensity = p.home.material.emissiveIntensity;
    }
  }

  dispose() {
    this.texture.dispose();
    this.shadow?.dispose();
    for (const p of this.parts) { if (!this.lent) p.geometry.dispose(); p.material.dispose(); }
  }
}

/** All wings of one ship. */
export class WingDamage {
  /**
   * @param {THREE.Group} group  the ship
   * @param {Array} events       wingEvents of it
   * @param {Object} o           {seed, shadows, slices (bands a wing is cut into so that it can bend), deployAt(t) -> 0..1}
   */
  constructor(group, events, { seed = 1, shadows = false, slices = 9, deployAt = null } = {}) {
    this.group = group;
    this.cut = { shadows, slices };
    this.panels = group.userData.radiators || [];
    const patches = wingPatches(this.panels.map(p => p.position));
    this.deployAt = deployAt || (() => 1);
    this.wings = this.panels.map((panel, i) => ({ panel, index: i, hits: [], n: 0, torn: null, pieces: [],
      size: { len: panel.userData.len, span: panel.userData.span, bays: panel.userData.bays } }));
    this.hits = [];
    events.forEach((ev, i) => {
      const patch = patches[ev.side];
      if (!patch || !this.wings[patch.wing].size.len) return;
      const h = { ...ev, patch, wing: patch.wing, index: i, seed: 1 + Math.floor(hash(seed, 77 + i) * 9973), out: this.deployAt(ev.t) };
      this.wings[patch.wing].hits.push(h);
      this.hits.push(h);
    });
    // where each hit went through (bakeWing fills it in)
    for (const w of this.wings) if (w.hits.length) bakeWing(w.size, w.hits);
  }

  update(now) {
    for (const w of this.wings) {
      if (!w.hits.length) continue;
      let n = 0;
      while (n < w.hits.length && w.hits[n].t <= now) n++;
      if (n !== w.n) this._set(w, n);
      if (n) w.torn.pose(this.deployAt(now));
    }
  }

  _set(w, n) {
    w.n = n;
    if (n) {
      w.torn ??= new TornWing(w.panel, w.size, this.cut);
      w.torn.bake(w.hits, n);
    }
    if (!w.torn) return;
    for (const p of w.torn.parts) {
      p.mesh.material = n ? p.material : p.home.material;
      p.mesh.geometry = n ? p.geometry : p.home.geometry;
      if (w.torn.shadow) p.mesh.customDepthMaterial = n ? w.torn.shadow : undefined;
    }
  }

  /** Hull-local place, outward normal and size of a hit's hole. */
  place(h, out = new THREE.Vector3(), normal = null) {
    const p = this.panels[h.wing], { len, span } = this.wings[h.wing].size;
    const open = p.userData.stowScale + (1 - p.userData.stowScale) * h.out;
    const a = p.userData.deployedAngle ?? p.rotation.z;
    const y = clamp(h.y, 0, span) * open;
    out.set(p.position.x - Math.sin(a) * y, p.position.y + Math.cos(a) * y, p.position.z + h.x - len / 2);
    normal?.set(Math.cos(a), Math.sin(a), 0).multiplyScalar(hash(h.seed, 13) < 0.5 ? -1 : 1);
    return out;
  }

  /**
   * The parts of wings that broke off lately. They coast on as the ship was
   * moving when they went, turning over, while the ship burns away from them.
   * @param {Object} o  {scene, k: the ship's draw scale, stateAt(t) -> {position, velocity, quaternion} | null}
   */
  updatePieces(now, { scene, k, stateAt }) {
    for (const w of this.wings) {
      for (let i = 0; i < w.hits.length; i++) {
        const h = w.hits[i], age = now - h.t;
        let piece = w.pieces.find(p => p.hit === h);
        const on = h.destroyed && h.cause !== 'wash' && h.out > 0.5 && age >= 0 && age < PIECE_LIFE && w.torn;
        if (!on) { if (piece) piece.group.visible = false; continue; }
        if (!piece) {
          const st = stateAt(h.t);
          if (!st) continue;
          piece = this._breakOff(w, h, i, st);
          scene.add(piece.group);
          w.pieces.push(piece);
        }
        piece.group.visible = true;
        piece.group.position.copy(piece.from).addScaledVector(piece.velocity, age);
        piece.group.scale.setScalar(k);
        piece.pivot.position.copy(piece.at).addScaledVector(piece.push, age);
        piece.pivot.quaternion.setFromAxisAngle(piece.axis, piece.rate * age).multiply(piece.turn);
        piece.torn.pose(1);
        piece.torn.uniforms.uGone.value = clamp((age - PIECE_LIFE + 5) / 5, 0, 1);
      }
    }
  }

  _breakOff(w, h, i, st) {
    const torn = new TornWing(w.panel, w.size, { ...this.cut, shadows: false }, w.torn);
    torn.bake(w.hits, i + 1, i);
    const { len, span } = w.size, a = w.panel.userData.deployedAngle ?? w.panel.rotation.z, r = (n) => hash(h.seed, 300 + n) - 0.5;
    const middle = new THREE.Vector3(0, 0.62 * span, ((h.patch.from + h.patch.to) / 2 - 0.5) * len);
    const group = new THREE.Group(), pivot = new THREE.Group();
    group.name = 'radiator_piece';
    group.add(pivot);
    for (const p of torn.parts) {
      p.mesh.position.copy(middle).negate();
      p.mesh.frustumCulled = false;
      pivot.add(p.mesh);
    }
    const turn = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), a).premultiply(st.quaternion);
    const out = new THREE.Vector3(-Math.sin(a), Math.cos(a), 0).applyQuaternion(st.quaternion);
    return {
      hit: h, group, pivot, torn, turn, from: st.position, velocity: st.velocity,
      at: middle.applyAxisAngle(new THREE.Vector3(0, 0, 1), a).add(w.panel.position).applyQuaternion(st.quaternion),
      push: out.multiplyScalar(span * (0.10 + 0.10 * hash(h.seed, 310))).add(new THREE.Vector3(r(1), r(2), r(3)).multiplyScalar(0.12 * span)),
      axis: new THREE.Vector3(r(4), r(5), r(6)).normalize(), rate: 0.25 + 0.5 * hash(h.seed, 311)
    };
  }

  dispose() {
    for (const w of this.wings) {
      for (const p of w.pieces) { p.group.removeFromParent(); p.torn.dispose(); }
      w.pieces.length = 0;
      if (w.n) this._set(w, 0);
      w.torn?.dispose();
      w.torn = null;
    }
  }
}

/** Hidden meshes that make SceneManager.warmUp compile the torn wing's two programs at load. */
export function warmWings() {
  const g = new THREE.PlaneGeometry(1, 1);
  g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(12).fill(1), 3));
  const tear = new THREE.DataTexture(new Uint8Array([255, 255, 255, 0]), 1, 1);
  const uniforms = {
    uTear: { value: tear }, uTorn: { value: shardTexture() }, uNowW: damageClock, uBend: { value: new THREE.Vector4(0, 0, 0, 1) },
    uWing: { value: new THREE.Vector3(1, 1, 0) }, uTorn2: { value: new THREE.Vector3(0, 16, 0) }, uGone: { value: 0 }
  };
  const fins = radiatorLook(finMaterial());
  const out = [fins, buildShipMaterials('alpha').barrel].map((m) => new THREE.Mesh(g, tornMaterial(m, uniforms, 0)));
  fins.dispose();
  return out;
}

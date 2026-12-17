import * as THREE from 'three';
import * as BufferGeometryUtils from 'three/addons/utils/BufferGeometryUtils.js';
import { FACTION_PAINT, getFloodTexture } from './Textures.js';

/**
 * Faction livery: painted hull codes ("DD-04") on the flanks, and the
 * hull floodlights that keep them readable on the shadowed side.
 *
 * Each ship gets one small canvas texture with its hull code; every code
 * placement on the hull is a quad baked into ONE decal mesh (one draw
 * call). Quads float a hair off the plating instead of relying on
 * polygonOffset, which the logarithmic depth buffer ignores.
 *
 * Floodlights (Expanse-style hull lighting, no dynamic lights): each is an
 * additive pool quad lying on its face, fanning out from a small lamp
 * (HullLights), all in ONE mesh per ship. The code decal is faintly
 * self-lit as if washed by them. HullRigs dims both with the hull's power
 * (floodLevel) on battle time.
 */

/** Pool opacity at full power. */
export const FLOOD_OPACITY = 0.42;
/** Hull-code self-illumination at full power. */
export const CODE_GLOW = 0.32;
/** Livery self-illumination at full power (the floodlights washing the paint). */
export const LIVERY_FLOOD = 0.23;
/** Sensor glass glow at full power. */
export const GLASS_GLOW = 0.6;

/**
 * Floodlight power 0..1 at battle time t: full on a sound hull, browning
 * out below 55 % (like the windows), mostly dark while dying. Deterministic
 * in (t, phase) so seeks and paused frames agree.
 */
export function floodLevel(t, hull = 1, dying = false, phase = 0) {
  let v = 0.4 + 0.6 * Math.max(0, Math.min(1, hull));
  if (dying || hull < 0.55) {
    const f = Math.sin(t * 6.3 + phase * 9.1) * Math.sin(t * 2.1 + phase * 27.3);
    v *= f > (dying ? 0.2 : 0.55) ? 0.12 : (dying ? 0.35 : 0.85);
  }
  return v;
}

export const CLASS_CODES = {
  corvette: 'K', frigate: 'FF', destroyer: 'DD', cruiser: 'CA', cruiser_torpedo: 'CT',
  battlecruiser: 'CB', battleship: 'BB', dreadnought: 'DN', dreadnought_siege: 'DS'
};

/** Hull code for a ship: class letters + two-digit number from its id. */
export function hullCode(shipType, shipId = '') {
  const prefix = CLASS_CODES[shipType] || 'XX';
  const digits = String(shipId).match(/(\d+)(?!.*\d)/);
  let n;
  if (digits) n = Number(digits[1]) % 100;
  else {
    let h = 0;
    for (const c of String(shipId)) h = (h * 31 + c.charCodeAt(0)) | 0;
    n = 10 + (Math.abs(h) % 90);
  }
  return `${prefix}-${String(n).padStart(2, '0')}`;
}

/** Flank details laid out on the flat faces of each kit. Distances across
 * the ship are fractions of its beam, along it fractions of its length. */
export function flankDetails(type, L, W) {
  const marks = [];
  function pair(row, x, y, z, width, height, tilt = 0) {
    for (const sign of [-1, 1]) {
      const r = (x + 0.0015) * W;
      marks.push({ row, face: sign > 0 ? '+x' : '-x', tilt: sign * tilt,
        x: sign * r * Math.cos(tilt), y: y * W + r * Math.sin(tilt), z: z * L,
        w: width * L, h: height * W });
    }
  }
  const oct = 0.44 * Math.cos(Math.PI / 8);
  switch (type) {
    case 'corvette':
      pair(1, 0.36 * Math.cos(Math.PI / 6), 0, -0.116, 0.052, 0.078, Math.PI / 6);
      pair(2, 0.36 * Math.cos(Math.PI / 6), 0, 0.068, 0.062, 0.065, Math.PI / 6);
      break;
    case 'frigate':
      pair(1, 0.31, -0.106, 0.351, 0.074, 0.078);
      pair(2, 0.31, 0.093, 0.351, 0.074, 0.085);
      break;
    case 'destroyer':
      pair(2, 0.3, 0, 0.346, 0.022, 0.055);
      pair(1, 0.35, 0, -0.01, 0.059, 0.075);
      break;
    case 'cruiser':
      for (const z of [-0.208, -0.098]) pair(1, oct, 0.092, z, 0.03, 0.053);
      pair(2, oct, -0.08, -0.161, 0.032, 0.063);
      break;
    case 'cruiser_torpedo':
      pair(1, oct, -0.11, 0.15, 0.058, 0.054);
      pair(2, oct, 0.11, 0.15, 0.058, 0.054);
      break;
    case 'battlecruiser':
      pair(2, 0.25, 0, 0.381, 0.021, 0.053);
      pair(1, 0.345, 0.105, -0.227, 0.039, 0.047);
      break;
    case 'battleship':
      pair(3, 0.475, 0, 0.248, 0.052, 0.138);
      pair(1, 0.52, 0.1, 0.166, 0.056, 0.054);
      break;
    case 'dreadnought':
    case 'dreadnought_siege':
      pair(3, 0.32, 0, 0.292, 0.061, 0.154);
      for (const z of [-0.154, -0.043]) {
        pair(1, 0.6, 0.102, z, 0.059, 0.067);
        pair(type === 'dreadnought_siege' ? 2 : 1, 0.6, -0.102, z, 0.059, 0.067);
      }
      for (const y of [-0.36, 0.36]) pair(2, 0.52, y + 0.067, -0.274, 0.081, 0.055);
      break;
  }
  return marks;
}

/** Four rows on the same atlas keep the markings in one draw per ship. */
function codeTexture(text, faction) {
  const w = 512, h = 128;
  const c = document.createElement('canvas');
  c.width = w; c.height = h * 4;
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, w, h);
  ctx.font = 'bold 92px "DejaVu Sans Condensed", "Arial Narrow", Arial, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  // Stencil-style dark keyline so the code reads on lit and shadowed plating
  // Faction emblem ahead of the code: alpha a delta, beta a barred ring -
  // a shape, so the side reads without colour
  const bar = FACTION_PAINT[faction] || FACTION_PAINT.alpha;
  const lit = bar.map(c => Math.min(255, c * 1.35 + 30) | 0);
  const ex = h * 0.52, ey = h * 0.44, er = h * 0.3;
  ctx.lineJoin = 'round';
  const emblem = () => {
    ctx.beginPath();
    if (faction === 'beta') {
      ctx.arc(ex, ey, er, 0, Math.PI * 2);
      ctx.moveTo(ex - er * 1.35, ey);
      ctx.lineTo(ex + er * 1.35, ey);
    } else {
      ctx.moveTo(ex + er * 1.15, ey);
      ctx.lineTo(ex - er * 0.9, ey - er);
      ctx.lineTo(ex - er * 0.35, ey);
      ctx.lineTo(ex - er * 0.9, ey + er);
      ctx.closePath();
    }
  };
  emblem();
  ctx.lineWidth = 22;
  ctx.strokeStyle = 'rgba(10,12,14,0.85)';
  ctx.stroke();
  emblem();
  ctx.lineWidth = 11;
  ctx.strokeStyle = `rgb(${lit[0]},${lit[1]},${lit[2]})`;
  ctx.stroke();
  const tx = h + (w - h) / 2, tw = (w - h) * 0.96;
  ctx.lineWidth = 10;
  ctx.strokeStyle = 'rgba(10,12,14,0.85)';
  ctx.strokeText(text, tx, h * 0.44, tw);
  ctx.fillStyle = 'rgb(232,230,220)';
  ctx.fillText(text, tx, h * 0.44, tw);
  ctx.fillStyle = `rgb(${bar[0]},${bar[1]},${bar[2]})`;
  ctx.fillRect(w * 0.08, h * 0.86, w * 0.84, h * 0.1);
  // Inset service gallery with aluminium louvres and brass catches.
  ctx.translate(0, h);
  const rect = (color, x, y, width, height) => {
    ctx.fillStyle = color;
    ctx.fillRect(x, y, width, height);
  };
  const paint = `rgb(${bar.join(',')})`;
  rect('#262e39', 4, 9, 504, 110);
  rect('#818998', 9, 12, 494, 6);
  rect('#131d29', 32, 21, 448, 86);
  for (let i = 0; i < 16; i++) {
    const x = 43 + i * 27;
    rect('#47505c', x, 27, 16, 76);
    rect('#7c8692', x, 27, 4, 76);
  }
  for (const x of [14, 488]) rect('#db9b45', x, 44, 9, 39);
  // Faction flash. The chevrons face the bow on either flank.
  ctx.translate(0, h);
  rect(paint, 158, 29, 346, 55);
  rect('#dce2e4', 158, 94, 346, 6);
  for (const x of [10, 64, 118]) {
    ctx.beginPath();
    ctx.moveTo(x + 33, 18); ctx.lineTo(x, 64); ctx.lineTo(x + 33, 110);
    ctx.strokeStyle = x === 118 ? '#dbdee1' : paint;
    ctx.lineWidth = 19; ctx.stroke();
  }
  // Capital bow pennant, sharing the number on the illuminated hull code.
  ctx.translate(0, h);
  rect(paint, 8, 8, 496, 112);
  rect('#293241', 54, 8, 22, 112);
  rect('#d1d6dc', 98, 8, 8, 112);
  ctx.fillStyle = '#ebe9dc';
  ctx.font = 'bold 114px monospace';
  ctx.save();
  ctx.scale(2.35, 1);
  ctx.fillText(text.slice(-2), 128, 69);
  ctx.restore();
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  return t;
}

/**
 * Build the decal mesh for `placements`: [{x, y, z, w, h, face}] in
 * hull-local space, face '+x' | '-x' | '+y' | '-y'. Returns the mesh.
 */
export function buildMarkings(group, placements, text, faction) {
  if (!placements.length || typeof document === 'undefined') return null;
  const geoms = [];
  for (const p of placements) {
    const g = new THREE.PlaneGeometry(p.w, p.h);
    const uv = g.attributes.uv;
    for (let i = 0; i < uv.count; i++) {
      const u = uv.getX(i);
      uv.setXY(i, p.row === 2 && p.face === '-x' ? 1 - u : u, (3 - (p.row || 0) + uv.getY(i)) / 4);
    }
    // PlaneGeometry faces +Z with the text running along +X. Turn it so
    // it reads left-to-right from whichever side it is painted on.
    if (p.face === '+x') g.rotateY(Math.PI / 2);
    else if (p.face === '-x') g.rotateY(-Math.PI / 2);
    else if (p.face === '+y') { g.rotateX(-Math.PI / 2); g.rotateY(Math.PI / 2); }
    else if (p.face === '-y') { g.rotateX(Math.PI / 2); g.rotateY(-Math.PI / 2); }
    if (p.tilt) g.rotateZ(p.tilt);
    g.translate(p.x, p.y, p.z);
    geoms.push(g);
  }
  const merged = geoms.length === 1 ? geoms[0] : BufferGeometryUtils.mergeGeometries(geoms, false);
  if (geoms.length > 1) for (const g of geoms) g.dispose();
  const map = codeTexture(text, faction);
  const mat = new THREE.MeshStandardMaterial({
    map, alphaTest: 0.4, roughness: 0.55, metalness: 0.15,
    emissive: 0xffffff, emissiveMap: map, emissiveIntensity: CODE_GLOW
  });
  const mesh = new THREE.Mesh(merged, mat);
  mesh.name = 'hull_markings';
  mesh.renderOrder = 2;
  group.add(mesh);
  return mesh;
}

const _FACE = {
  '+x': [1, 0, 0], '-x': [-1, 0, 0], '+y': [0, 1, 0], '-y': [0, -1, 0]
};

/**
 * Build the floodlight pools for `floods`: [{x, y, z, face, len, width,
 * dir}] in hull-local space - a lamp at (x, y, z) on `face` throwing light
 * `len` along the hull toward dir (+1 nose, -1 drive) and `width` across.
 * One additive mesh; returns it (null when there are none or no canvas).
 */
export function buildFloodlights(group, floods) {
  if (!floods.length || typeof document === 'undefined') return null;
  const geoms = [];
  const n = new THREE.Vector3(), along = new THREE.Vector3(), across = new THREE.Vector3();
  const m = new THREE.Matrix4();
  for (const f of floods) {
    n.fromArray(_FACE[f.face] || _FACE['+y']);
    // plane +Y (texture v = 1, the bright end) points back at the lamp
    along.set(0, 0, -(f.dir || 1));
    across.crossVectors(along, n);
    const g = new THREE.PlaneGeometry(f.width, f.len);
    m.makeBasis(across, along, n);
    m.setPosition(f.x + n.x * 0.006, f.y + n.y * 0.006, f.z + (f.dir || 1) * f.len * 0.5);
    g.applyMatrix4(m);
    geoms.push(g);
  }
  const merged = geoms.length === 1 ? geoms[0] : BufferGeometryUtils.mergeGeometries(geoms, false);
  if (geoms.length > 1) for (const g of geoms) g.dispose();
  const mat = new THREE.MeshBasicMaterial({
    map: getFloodTexture(), color: 0xffe2bc, transparent: true, opacity: FLOOD_OPACITY,
    blending: THREE.AdditiveBlending, depthWrite: false
  });
  const mesh = new THREE.Mesh(merged, mat);
  mesh.name = 'hull_floodlights';
  mesh.renderOrder = 3;
  // not plating: DamageFX's hull raycasts skip it
  mesh.userData.damageFx = true;
  group.add(mesh);
  return mesh;
}

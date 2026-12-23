/**
 * ShipCutaway3D - Interactive 3D holographic cutaway & sectioned-armor viewer
 * for the Ship Telemetry inspector panel.
 *
 * Pure Canvas 2D software 3D projection (zero extra WebGL context overhead):
 * - Renders the 3D faceted hull armor shell: nose cap, tail cap, and 4 radial
 *   lateral faces (port / starboard / dorsal / ventral) x 2 axial bands (small
 *   hulls) or 3 axial bands (large hulls), color-coded by live thickness.
 * - Renders all 3D internal modules from SHIP_MODULES_3D (Command Bridge at
 *   center with 6-side armored bulkheads, Main Reactor aft by the drive with
 *   6-side armored bulkheads, dorsal/ventral weapons & PD, magazines, tanks).
 * - Overlays exact 3D impact strikes & penetration rays from DamageTimeline.
 * - Supports click-drag 360° orbit, angle presets, X-RAY / ARMOR / INTERNALS
 *   view modes, and live hover picking on armor panels & internal modules.
 *
 * Body coordinates:
 *   x in [-1, +1]: +1 bow (nose), -1 stern (tail)
 *   y in [-1, +1]: +1 starboard, -1 port
 *   z in [-1, +1]: +1 dorsal (up), -1 ventral (down)
 */
import { getModules3DForShipType } from './shipModules.js';
import { reactorFlash, ventStrength } from './DamageTimeline.js';

export const CUTAWAY_MODES = ['xray', 'armor', 'internals'];

export const CUTAWAY_PRESETS = {
  iso: { yaw: -0.62, pitch: 0.42 },
  port: { yaw: Math.PI, pitch: 0.08 },
  stbd: { yaw: 0, pitch: 0.08 },
  top: { yaw: 0.0, pitch: 1.32 },
  bow: { yaw: Math.PI / 2, pitch: 0.04 },
};

const HALF_L = 1.62;
const HULL_R = 0.56;
const BELT_END = 0.72; // axial extent of lateral belt (in normalized [-1..+1])

/**
 * Rotate a 3D point (x, y, z) by camera yaw (around Z) and pitch (around screen X).
 * Returns camera-space { cx, cy, cz } where +cz points toward the viewer.
 */
export function rotatePoint3D(x, y, z, yaw, pitch) {
  const cyaw = Math.cos(yaw), syaw = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  // Yaw around vertical Z axis: yaw=0 puts +X (bow) to the right, +Y (starboard) toward viewer
  const rx = x * cyaw - y * syaw;
  const ry = x * syaw + y * cyaw;
  const rz = z;
  // Pitch tilts dorsal (+Z) toward viewer
  const cx = rx;
  const cy = rz * cp - ry * sp;
  const cz = rz * sp + ry * cp;
  return { cx, cy, cz };
}

/**
 * Project a 3D point into 2D canvas coordinates.
 */
export function projectPoint3D(x, y, z, yaw, pitch, width, height, fov = 4.6) {
  const { cx, cy, cz } = rotatePoint3D(x, y, z, yaw, pitch);
  const dist = fov - cz;
  const scale = (Math.min(width / 1.86, height) * 0.46 * fov) / Math.max(0.6, dist);
  return {
    sx: width * 0.5 + cx * scale,
    sy: height * 0.5 - cy * scale,
    depth: cz,
    scale,
  };
}

/**
 * Build the 3D faceted armor shell quads/triangles for a hull with 2 or 3 lateral bands.
 * Returns array of { id, label, face, band, verts: [[x,y,z], ...], normal: [nx,ny,nz], center: [x,y,z] }.
 */
export function buildArmorShellGeometry(bands = ['fwd', 'aft']) {
  const isThree = bands.length === 3;
  const bandRanges = isThree
    ? [
        ['fwd', BELT_END * (1 / 3), BELT_END],
        ['mid', -BELT_END * (1 / 3), BELT_END * (1 / 3)],
        ['aft', -BELT_END, -BELT_END * (1 / 3)],
      ]
    : [
        ['fwd', 0.0, BELT_END],
        ['aft', -BELT_END, 0.0],
      ];

  // Radial ring helper: 8-vertex octagon around X axis (angles centered on faces)
  // Face center angles in (y, z) plane:
  //   starboard: 0 deg (+y)
  //   dorsal:   90 deg (+z)
  //   port:    180 deg (-y)
  //   ventral: 270 deg (-z)
  const faceSpecs = [
    { face: 'starboard', label: 'STBD', a0: -Math.PI / 4, a1: Math.PI / 4, n: [0, 1, 0] },
    { face: 'dorsal', label: 'DORS', a0: Math.PI / 4, a1: (3 * Math.PI) / 4, n: [0, 0, 1] },
    { face: 'port', label: 'PORT', a0: (3 * Math.PI) / 4, a1: (5 * Math.PI) / 4, n: [0, -1, 0] },
    { face: 'ventral', label: 'VENT', a0: (5 * Math.PI) / 4, a1: (7 * Math.PI) / 4, n: [0, 0, -1] },
  ];

  // Slight hull taper toward bow & stern for authentic warship silhouette
  const radiusAt = (nx) => {
    const a = Math.abs(nx);
    if (a <= 0.45) return HULL_R;
    if (a <= BELT_END) return HULL_R * (1.0 - 0.14 * ((a - 0.45) / (BELT_END - 0.45)));
    return HULL_R * 0.86;
  };

  const ringPt = (nx, ang, rScale = 1.0) => {
    const r = radiusAt(nx) * rScale;
    return [nx * HALF_L, Math.cos(ang) * r, Math.sin(ang) * r];
  };

  const panels = [];

  // 1. Lateral belt panels (4 radial faces x 2 or 3 axial bands)
  for (const fs of faceSpecs) {
    for (const [band, x0, x1] of bandRanges) {
      const id = `${fs.face}_${band}`;
      const am = 0.5 * (fs.a0 + fs.a1);
      // 2 sub-facets per panel give a curved octagonal hull look while remaining one logical panel
      const subAngles = [
        [fs.a0, am],
        [am, fs.a1],
      ];
      for (let si = 0; si < subAngles.length; si++) {
        const [s0, s1] = subAngles[si];
        const v0 = ringPt(x0, s0);
        const v1 = ringPt(x1, s0);
        const v2 = ringPt(x1, s1);
        const v3 = ringPt(x0, s1);
        const cm = 0.5 * (s0 + s1);
        panels.push({
          id,
          label: `${fs.label} ${band.toUpperCase()}`,
          section: 'lateral',
          face: fs.face,
          band,
          verts: [v0, v1, v2, v3],
          normal: [0, Math.cos(cm), Math.sin(cm)],
          center: [
            0.25 * (v0[0] + v1[0] + v2[0] + v3[0]),
            0.25 * (v0[1] + v1[1] + v2[1] + v3[1]),
            0.25 * (v0[2] + v1[2] + v2[2] + v3[2]),
          ],
        });
      }
    }
  }

  // 2. Nose cap (8 triangular facets converging to a blunt armored prow)
  const noseTip = [HALF_L * 1.04, 0, 0];
  const noseRing = 8;
  for (let i = 0; i < noseRing; i++) {
    const a0 = -Math.PI / 4 + (i * 2 * Math.PI) / noseRing;
    const a1 = -Math.PI / 4 + ((i + 1) * 2 * Math.PI) / noseRing;
    const v0 = ringPt(BELT_END, a0);
    const v1 = ringPt(BELT_END, a1);
    const am = 0.5 * (a0 + a1);
    panels.push({
      id: 'nose',
      label: 'NOSE CAP',
      section: 'nose',
      face: 'nose',
      band: null,
      verts: [v0, noseTip, v1],
      normal: [0.68, Math.cos(am) * 0.73, Math.sin(am) * 0.73],
      center: [
        (v0[0] + noseTip[0] + v1[0]) / 3,
        (v0[1] + noseTip[1] + v1[1]) / 3,
        (v0[2] + noseTip[2] + v1[2]) / 3,
      ],
    });
  }

  // 3. Tail cap (tapered stern drive cowling + flat aft engine ring)
  const tailEnd = -1.0;
  for (let i = 0; i < noseRing; i++) {
    const a0 = -Math.PI / 4 + (i * 2 * Math.PI) / noseRing;
    const a1 = -Math.PI / 4 + ((i + 1) * 2 * Math.PI) / noseRing;
    const v0 = ringPt(-BELT_END, a0);
    const v1 = ringPt(-BELT_END, a1);
    const v2 = ringPt(tailEnd, a1, 0.58);
    const v3 = ringPt(tailEnd, a0, 0.58);
    const am = 0.5 * (a0 + a1);
    panels.push({
      id: 'tail',
      label: 'TAIL CAP',
      section: 'tail',
      face: 'tail',
      band: null,
      verts: [v0, v1, v2, v3],
      normal: [-0.55, Math.cos(am) * 0.83, Math.sin(am) * 0.83],
      center: [
        0.25 * (v0[0] + v1[0] + v2[0] + v3[0]),
        0.25 * (v0[1] + v1[1] + v2[1] + v3[1]),
        0.25 * (v0[2] + v1[2] + v2[2] + v3[2]),
      ],
    });
  }

  return panels;
}

/**
 * Resolve thickness & damage ratio (0..1) for a panel id given damageState.
 */
export function panelHealth(panelId, damageState) {
  if (!damageState) return { cur: 100, init: 100, pct: 1, breached: false };
  const { armor, initialArmor, armorPanels, initialArmorPanels } = damageState;
  if (panelId === 'nose' || panelId === 'tail') {
    const cur = Number(armor?.[panelId] ?? 0);
    const init = Number(initialArmor?.[panelId] ?? cur) || 1;
    const pct = Math.max(0, Math.min(1, cur / init));
    return { cur, init, pct, breached: cur <= 0.05 };
  }
  if (armorPanels && Object.prototype.hasOwnProperty.call(armorPanels, panelId)) {
    const cur = Number(armorPanels[panelId] ?? 0);
    const init = Number(initialArmorPanels?.[panelId] ?? initialArmor?.lateral ?? cur) || 1;
    const pct = Math.max(0, Math.min(1, cur / init));
    return { cur, init, pct, breached: cur <= 0.05 };
  }
  // Legacy recording fallback (no per-panel data): use aggregate lateral
  const cur = Number(armor?.lateral ?? 0);
  const init = Number(initialArmor?.lateral ?? cur) || 1;
  const pct = Math.max(0, Math.min(1, cur / init));
  return { cur, init, pct, breached: cur <= 0.05 };
}

function armorColors(pct, breached) {
  if (breached) {
    return { fill: [255, 24, 88], stroke: 'rgba(255, 42, 102, 0.92)', tag: '#ff2a66' };
  }
  if (pct < 0.25) {
    return { fill: [255, 32, 86], stroke: 'rgba(255, 64, 112, 0.85)', tag: '#ff4070' };
  }
  if (pct < 0.65) {
    return { fill: [255, 152, 24], stroke: 'rgba(255, 174, 56, 0.82)', tag: '#ffae38' };
  }
  if (pct < 0.96) {
    return { fill: [0, 212, 255], stroke: 'rgba(0, 224, 255, 0.65)', tag: '#00d4ff' };
  }
  return { fill: [36, 210, 170], stroke: 'rgba(108, 255, 218, 0.62)', tag: '#65efc5' };
}

function moduleColors(type, status) {
  if (status === 'destroyed') {
    return { rgb: [255, 28, 78], alpha: 0.14, stroke: 'rgba(255, 48, 96, 0.92)', glow: '#ff3060' };
  }
  if (status === 'damaged') {
    return { rgb: [255, 152, 24], alpha: 0.56, stroke: 'rgba(255, 194, 72, 0.96)', glow: '#ff9e1c' };
  }
  switch (type) {
    case 'bridge':
      return { rgb: [0, 232, 255], alpha: 0.72, stroke: '#a6f6ff', glow: '#00e8ff' };
    case 'reactor':
      return { rgb: [255, 198, 42], alpha: 0.76, stroke: '#fff0a8', glow: '#ffc62a' };
    case 'engine':
      return { rgb: [72, 168, 255], alpha: 0.44, stroke: 'rgba(150, 212, 255, 0.85)', glow: '#54b2ff' };
    case 'armor':
      return { rgb: [72, 198, 224], alpha: 0.22, stroke: 'rgba(126, 232, 248, 0.58)', glow: null };
    case 'magazine':
      return { rgb: [255, 118, 56], alpha: 0.48, stroke: 'rgba(255, 178, 136, 0.88)', glow: '#ff7638' };
    case 'weapon':
      return { rgb: [198, 236, 255], alpha: 0.42, stroke: 'rgba(235, 248, 255, 0.82)', glow: null };
    case 'fuel_tank':
      return { rgb: [38, 206, 162], alpha: 0.36, stroke: 'rgba(116, 245, 208, 0.72)', glow: null };
    case 'sensor':
      return { rgb: [164, 134, 255], alpha: 0.42, stroke: 'rgba(214, 196, 255, 0.82)', glow: null };
    case 'crew':
      return { rgb: [98, 168, 212], alpha: 0.30, stroke: 'rgba(156, 212, 245, 0.62)', glow: null };
    case 'cargo':
      return { rgb: [112, 152, 182], alpha: 0.28, stroke: 'rgba(164, 200, 228, 0.56)', glow: null };
    default:
      return { rgb: [92, 138, 168], alpha: 0.26, stroke: 'rgba(148, 194, 220, 0.52)', glow: null };
  }
}

function hullRadiusScale(nx) {
  if (nx > 0.78) {
    const t = Math.min(1, (nx - 0.78) / 0.22);
    return Math.max(0.28, 1 - 0.72 * t);
  }
  if (nx < -0.78) {
    const t = Math.min(1, (-0.78 - nx) / 0.22);
    return Math.max(0.60, 1 - 0.40 * t);
  }
  return 1.0;
}

const BOX_FACES = [
  { verts: [4, 5, 6, 7], n: [1, 0, 0] },   // +X bow
  { verts: [0, 3, 2, 1], n: [-1, 0, 0] },  // -X stern
  { verts: [2, 3, 7, 6], n: [0, 1, 0] },   // +Y starboard
  { verts: [0, 1, 5, 4], n: [0, -1, 0] },  // -Y port
  { verts: [1, 2, 6, 5], n: [0, 0, 1] },   // +Z dorsal
  { verts: [0, 4, 7, 3], n: [0, 0, -1] },  // -Z ventral
];

function pointInPoly2D(px, py, pts) {
  let inside = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const xi = pts[i].sx, yi = pts[i].sy;
    const xj = pts[j].sx, yj = pts[j].sy;
    const intersect = (yi > py) !== (yj > py) && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-9) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function showerHash01(seed, a, b = 0) {
  let h = (
    Math.imul(seed | 0, 0x9e3779b1) ^
    Math.imul(a | 0, 0x85ebca77) ^
    Math.imul(b | 0, 0xc2b2ae3d)
  ) >>> 0;
  h ^= h >>> 15;
  h = Math.imul(h, 0x2c1b3c6d) >>> 0;
  h ^= h >>> 12;
  h = Math.imul(h, 0x297a2d39) >>> 0;
  h ^= h >>> 15;
  return (h >>> 0) / 4294967296;
}

function normalize3(x, y, z) {
  const len = Math.hypot(x, y, z);
  if (len < 1e-6) return [-1, 0, 0];
  return [x / len, y / len, z / len];
}

function orthoBasis(dir) {
  const [dx, dy, dz] = dir;
  const ref = Math.abs(dz) < 0.85 ? [0, 0, 1] : [1, 0, 0];
  // u = normalize(dir x ref)
  const ux = dy * ref[2] - dz * ref[1];
  const uy = dz * ref[0] - dx * ref[2];
  const uz = dx * ref[1] - dy * ref[0];
  const u = normalize3(ux, uy, uz);
  // v = dir x u
  const v = normalize3(
    dy * u[2] - dz * u[1],
    dz * u[0] - dx * u[2],
    dx * u[1] - dy * u[0]
  );
  return { u, v };
}

/**
 * Resolve 3D cutaway entry point, penetration travel vector, and spall cone
 * parameters from any DamageTimeline mark (supporting physHit, hitPos/hitDir,
 * test hitSpec, and legacy aim/approach fallbacks).
 */
export function resolveImpactGeometry(mark, dimensions = null) {
  if (!mark) return null;
  if (mark.kind === 'scorch' || mark.kind === 'pop') return null;

  const spec = mark.physHit || mark.hitSpec || null;
  let rawPos = spec?.pos || mark.hitPos || null;
  if (!rawPos && mark.aim) {
    const az = Number(mark.aim.azimuth || 0);
    const rad = Math.max(0.05, Math.min(1, Number(mark.aim.radial ?? 0.9)));
    if (mark.aim.end === 1) {
      rawPos = [Math.cos(az) * rad, Math.sin(az) * rad, 0.96];
    } else if (mark.aim.end === -1) {
      rawPos = [Math.cos(az) * rad, Math.sin(az) * rad, -0.96];
    } else {
      const ax = Math.max(-0.85, Math.min(0.85, Number(mark.aim.axial || 0) * 2.0));
      rawPos = [Math.cos(az), Math.sin(az), ax];
    }
  }
  if (!rawPos) return null;

  const [hpPort, hpDorsal, hpNose] = rawPos;
  const rScale = hullRadiusScale(hpNose);
  const ix = Math.max(-HALF_L * 1.02, Math.min(HALF_L * 1.04, hpNose * HALF_L));
  const iy = -hpPort * HULL_R * rScale;
  const iz = hpDorsal * HULL_R * rScale;

  const rawDir = spec?.dir || mark.hitDir || null;
  let dir;
  if (rawDir) {
    const [hdPort, hdDorsal, hdNose] = rawDir;
    // Directions are in metres. Convert to the schematic's aspect ratio
    // before projecting the ray across a shortened or widened hull.
    const axialScale = dimensions?.length_m > 0
      ? (2 * HALF_L * dimensions.radius_m) / (dimensions.length_m * HULL_R) : 1;
    dir = normalize3(hdNose * axialScale, -hdPort, hdDorsal);
  } else if (Array.isArray(mark.approach) && mark.approach.length === 3) {
    const [apPort, apDorsal, apNose] = mark.approach;
    dir = normalize3(-apNose, apPort, -apDorsal);
  } else {
    dir = normalize3(-ix * 0.25, -iy, -iz);
  }

  // Ensure penetration vector actually points INTO the hull rather than away
  const inwardDot = dir[0] * (-ix * 0.35) + dir[1] * (-iy) + dir[2] * (-iz);
  if (!rawDir && inwardDot < -0.15 && Math.hypot(iy, iz) > 0.08) {
    dir = [-dir[0], -dir[1], -dir[2]];
  }

  // Outward surface normal for exterior ricochet spark splash
  const cap = spec?.flank ? ['nose', 'tail'].includes(spec.flank) : Math.abs(hpNose) > 0.86;
  const outNormal = cap
    ? normalize3(Math.sign(hpNose) * 0.85, iy * 0.45, iz * 0.45)
    : normalize3(0, iy, iz);

  const penetrated = !!mark.penetrated;
  const through = Boolean(mark.throughPenetration ?? spec?.through);
  const energy = Math.max(0.2, Number(mark.energy ?? 2.0));
  const isTorpedo = mark.kind === 'torpedo';
  const isCookoff = mark.kind === 'cookoff';
  const coneDeg = isCookoff ? 75 : isTorpedo ? 52 : 42;
  const coneRad = (coneDeg * Math.PI) / 180;
  const baseReach = isTorpedo ? 1.02 : Math.min(1.06, 0.56 + 0.14 * Math.log2(1 + energy));
  const rayLen = through ? Math.max(1.18, baseReach * 1.32) : baseReach;
  const seed = Number.isFinite(mark.seed)
    ? mark.seed >>> 0
    : ((Math.round((mark.t || 0) * 1000) * 2654435761) ^ Math.round(ix * 997) ^ Math.round(iy * 613)) >>> 0;

  return {
    entry: [ix, iy, iz],
    dir,
    outNormal,
    penetrated,
    through,
    energy,
    isTorpedo,
    isCookoff,
    coneRad,
    rayLen,
    seed,
    flank: spec?.flank || mark.section || 'lateral',
  };
}

/**
 * Compute transient heat/impact flash intensity (0..1) on a 3D compartment
 * struck by a recent penetrating ray or its 45° internal spall shower.
 */
export function computeModuleHitFlash(mod, impacts) {
  if (!impacts || impacts.length === 0) return 0;
  const mx = mod.x * HALF_L;
  const my = mod.y * HULL_R * 0.92;
  const mz = mod.z * HULL_R * 0.92;
  const hx = (mod.hx ?? (mod.r || 0.12) * 0.7) * HALF_L;
  const hy = (mod.hy ?? (mod.r || 0.12) * 0.9) * HULL_R * 0.92;
  const hz = (mod.hz ?? (mod.r || 0.12) * 0.9) * HULL_R * 0.92;
  const rBox = Math.hypot(hx, hy, hz) * 0.45;

  let maxFlash = 0;
  for (const imp of impacts) {
    if (!imp.penetrated && !imp.backfaceSpall) continue;
    if (imp.age < 0 || imp.age > 2.4) continue;
    const [ix, iy, iz] = imp.entry;
    const [dx, dy, dz] = imp.dir;
    const vx = mx - ix;
    const vy = my - iy;
    const vz = mz - iz;
    const s = vx * dx + vy * dy + vz * dz;
    const hRay = Math.abs(dx) * hx + Math.abs(dy) * hy + Math.abs(dz) * hz;
    const reach = imp.penetrated ? Math.min(imp.rayLen, imp.isCookoff ? 0.55 : imp.rayLen) : 0.45;
    if (s + hRay < -0.02 || s - hRay > reach) continue;
    const perp = Math.hypot(vx - s * dx, vy - s * dy, vz - s * dz);
    const tanCone = Math.min(1.05, Math.tan(imp.coneRad));
    const rCone = 0.03 + Math.max(0, s) * tanCone * 0.72;
    if (perp <= rCone + rBox) {
      const distAtten = 1 - Math.min(0.62, Math.max(0, s) / (reach * 1.35));
      const timeDecay = Math.exp(-imp.age / 0.85);
      const scale = imp.penetrated ? 1.0 : 0.65;
      const flash = Math.min(1, timeDecay * distAtten * scale);
      if (flash > maxFlash) maxFlash = flash;
    }
  }
  return maxFlash;
}

/**
 * Expanding 3D reactor detonation wavefront radius (in cutaway units) at
 * `blastAge` seconds after detonation. Sweeps from the aft reactor across the
 * full hull length (~3.3 units) in ~0.85 s. Returns -1 before detonation.
 */
export function reactorBlastRadius(blastAge) {
  if (!(blastAge >= 0) || !Number.isFinite(blastAge)) return -1;
  return 4.2 * (1 - Math.exp(-blastAge * 3.4));
}

/**
 * Interactive 3D ship cutaway & sectioned-armor hologram controller.
 */
export class ShipCutaway3D {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.ctx = canvas?.getContext?.('2d') || null;
    this.tooltipEl = opts.tooltipEl || null;

    this.shipType = 'destroyer';
    this.shipId = null;
    this.damageState = null;
    this.marks = [];
    this.now = 0;
    this.reactorState = null;

    this.mode = 'xray'; // 'xray' | 'armor' | 'internals'
    this.yaw = CUTAWAY_PRESETS.iso.yaw;
    this.pitch = CUTAWAY_PRESETS.iso.pitch;
    this.autoRotate = true;
    this.lastSpinMs = 0;

    this.dragging = false;
    this.dragX = 0;
    this.dragY = 0;
    this.hoverPos = null; // { x, y } in CSS px
    this.hoveredItem = null;

    this._shellCache = new Map();
    this._hitPolys = [];
    this._hitMods = [];

    if (this.canvas) {
      this._bindEvents();
    }
  }

  _bindEvents() {
    const c = this.canvas;
    c.addEventListener('pointerdown', (e) => {
      if (this.dragging || e.button !== 0) return;
      this.dragging = true;
      this.pointer = e.pointerId;
      this.dragTravel = 0;
      this.hoverPos = null;
      this.autoRotate = false;
      this.dragX = e.clientX;
      this.dragY = e.clientY;
      c.setPointerCapture?.(e.pointerId);
      c.classList.add('dragging');
      this._onSpinStateChange?.(false);
    });
    c.addEventListener('pointermove', (e) => {
      if (this.dragging) {
        if (e.pointerId !== this.pointer) return;
        const dx = e.clientX - this.dragX;
        const dy = e.clientY - this.dragY;
        this.dragTravel += Math.hypot(dx, dy);
        this.dragX = e.clientX;
        this.dragY = e.clientY;
        this.yaw += dx * 0.012;
        this.pitch = Math.max(-1.42, Math.min(1.42, this.pitch + dy * 0.012));
      } else {
        const rect = c.getBoundingClientRect();
        this.hoverPos = { x: e.clientX - rect.left, y: e.clientY - rect.top };
      }
      this.render();
    });
    const endDrag = (e) => {
      if (!this.dragging || e.pointerId !== this.pointer) return;
      this.dragging = false;
      if (c.hasPointerCapture?.(e.pointerId)) c.releasePointerCapture(e.pointerId);
      c.classList.remove('dragging');
      if (e.type === 'pointerup' && this.dragTravel < 7) {
        const rect = c.getBoundingClientRect();
        this.hoverPos = { x: e.clientX - rect.left, y: e.clientY - rect.top };
        const hit = this._pickHover();
        this.pin(hit?.name, hit?.id);
      }
    };
    c.addEventListener('pointerup', endDrag);
    c.addEventListener('pointercancel', endDrag);
    c.addEventListener('lostpointercapture', endDrag);
    c.addEventListener('pointerleave', () => {
      this.hoverPos = null;
      this.render();
    });
  }

  pin(name, panel = null) {
    this.pinnedModule = name && name !== this.pinnedModule ? name : null;
    this.pinnedPanel = panel && panel !== this.pinnedPanel ? panel : null;
    this.hoverPos = null;
    this.onPin?.(this.pinnedModule);
    this.render();
  }

  setMode(mode) {
    if (CUTAWAY_MODES.includes(mode)) {
      this.mode = mode;
      this.pin(null);
    }
  }

  setPreset(presetName) {
    const p = CUTAWAY_PRESETS[presetName];
    if (!p) return;
    this.yaw = p.yaw;
    this.pitch = p.pitch;
    this.autoRotate = false;
    this._onSpinStateChange?.(false);
    this.render();
  }

  toggleAutoRotate() {
    this.autoRotate = !this.autoRotate;
    this.lastSpinMs = performance.now();
    this._onSpinStateChange?.(this.autoRotate);
    this.render();
    return this.autoRotate;
  }

  spin(timestamp) {
    if (!this.autoRotate || this.dragging || timestamp - this.lastSpinMs < 1000 / 30 - 1) return;
    this._advance(timestamp);
    this.render();
  }

  _advance(timestamp) {
    if (this.lastSpinMs > 0) {
      this.yaw += Math.max(0, Math.min(0.1, (timestamp - this.lastSpinMs) / 1000)) * 0.28;
    }
    this.lastSpinMs = timestamp;
  }

  update(shipId, shipType, damageState, marks = [], now = 0, reactorState = null) {
    if (shipId !== this.shipId) {
      this.pinnedModule = this.pinnedPanel = null;
      this.hoverPos = null;
    }
    this.shipId = shipId;
    this.shipType = shipType || 'destroyer';
    this.damageState = damageState;
    this.marks = marks || [];
    this.now = now;
    this.reactorState = reactorState || null;

    if (this.autoRotate && !this.dragging) {
      const tMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
      this._advance(tMs);
    }
    this.render();
  }

  _getShell(bands) {
    const key = bands.join(',');
    if (!this._shellCache.has(key)) {
      this._shellCache.set(key, buildArmorShellGeometry(bands));
    }
    return this._shellCache.get(key);
  }

  render() {
    if (!this.canvas || !this.ctx) return;
    const ctx = this.ctx;
    const rect = this.canvas.getBoundingClientRect();
    // A closed drawer has no CSS size. Falling back to the backing store
    // here would multiply its already-scaled dimensions by DPR every frame.
    if (!rect.width || !rect.height) return;
    const cssW = Math.max(1, Math.round(rect.width));
    const cssH = Math.max(1, Math.round(rect.height));
    const dpr = Math.min(2, window.devicePixelRatio || 1, Math.sqrt(1400000 / (cssW * cssH)));
    const width = Math.round(cssW * dpr), height = Math.round(cssH * dpr);
    if (this.canvas.width !== width) this.canvas.width = width;
    if (this.canvas.height !== height) this.canvas.height = height;

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    // Subtle holographic scan-grid backdrop
    this._drawBackdrop(ctx, cssW, cssH);

    const spec3d = getModules3DForShipType(this.shipType);
    const hasMid =
      (this.damageState?.armorPanels &&
        Object.prototype.hasOwnProperty.call(this.damageState.armorPanels, 'port_mid')) ||
      spec3d.bands.length === 3;
    const bands = hasMid ? ['fwd', 'mid', 'aft'] : ['fwd', 'aft'];
    const shell = this._getShell(bands);

    // Reactor meltdown & detonation blast state
    const rs = this.reactorState;
    const blastAge =
      rs && Number.isFinite(rs.blastAge) && rs.blastAge >= 0
        ? rs.blastAge
        : rs?.destroyed && !rs.heat
          ? 10.0
          : -1;
    const blastR = reactorBlastRadius(blastAge);
    const isDetonated = blastAge >= 0;
    const coreHeat = isDetonated ? 0 : (rs?.heat ?? 0);

    const reactorMod =
      spec3d.modules.find((m) => m.type === 'reactor' && m.name.includes('Main')) ||
      spec3d.modules.find((m) => m.type === 'reactor');
    const reactorPos = reactorMod
      ? [reactorMod.x * HALF_L, reactorMod.y * HULL_R * 0.92, reactorMod.z * HULL_R * 0.92]
      : [-HALF_L * 0.62, 0, 0];
    const [rx, ry, rz] = reactorPos;

    const drawList = [];
    this._hitPolys = [];
    this._hitMods = [];

    // 1. Project hull armor panels
    for (const panel of shell) {
      const pc = panel.center;
      const distR = Math.hypot(pc[0] - rx, pc[1] - ry, pc[2] - rz);
      const swept = isDetonated && blastR >= distR;
      // Subtle outward shatter displacement once the blast wavefront sweeps past
      const drift = swept ? Math.min(0.14, Math.max(0, blastAge - distR * 0.12) * 0.11) : 0;
      const dxOff = drift * panel.normal[0];
      const dyOff = drift * panel.normal[1];
      const dzOff = drift * panel.normal[2];

      const proj = panel.verts.map((v) =>
        projectPoint3D(v[0] + dxOff, v[1] + dyOff, v[2] + dzOff, this.yaw, this.pitch, cssW, cssH)
      );
      const rn = rotatePoint3D(panel.normal[0], panel.normal[1], panel.normal[2], this.yaw, this.pitch);
      const rc = rotatePoint3D(pc[0] + dxOff, pc[1] + dyOff, pc[2] + dzOff, this.yaw, this.pitch);
      const frontFacing = rn.cz >= -0.08;
      let health = panelHealth(panel.id, this.damageState);
      if (swept) {
        health = { cur: 0, init: health.init, pct: 0, breached: true };
      }

      drawList.push({
        kind: 'panel',
        depth: rc.cz,
        panel,
        proj,
        frontFacing,
        light: rn.cy,
        facing: rn.cz,
        health,
      });

      if (frontFacing && this.mode !== 'internals') {
        this._hitPolys.push({
          depth: rc.cz,
          id: panel.id,
          label: panel.label,
          health,
          proj,
        });
      }
    }

    // 1b. Resolve recent 3D impact strikes & spall showers before projecting
    // internal modules so struck compartments receive live thermal hit flashes.
    const resolvedImpacts = [];
    if (this.marks && this.marks.length > 0) {
      const recent = this.marks.slice(-14);
      for (const mark of recent) {
        if (mark.t > this.now) continue;
        const geom = resolveImpactGeometry(mark, spec3d);
        if (!geom) continue;
        const age = Math.max(0, this.now - (mark.t ?? 0));
        if (age > 32) continue;
        // Back-face shock spall: heavy non-penetrating hit on severely degraded armor
        let backfaceSpall = false;
        if (!geom.penetrated && geom.energy >= 1.5 && this.damageState) {
          const panelId = geom.flank === 'nose' || geom.flank === 'tail'
            ? geom.flank
            : `${geom.flank}_${hasMid ? 'mid' : 'fwd'}`;
          const h = panelHealth(mark.physHit?.panel || panelId, this.damageState);
          if (!h.breached && h.pct <= 0.26) backfaceSpall = true;
        }
        const air = mark.vent === 'atmo' ? ventStrength(mark, age) : 0;
        resolvedImpacts.push({ ...geom, age, backfaceSpall, air, ventDir: mark.ventDir });
      }
    }

    // 2. Project space-filling 3D internal compartments (visible in 'xray' and 'internals')
    if (this.mode !== 'armor') {
      const modMap = this.damageState?.modules || {};
      for (const m of spec3d.modules) {
        let st = modMap[m.name]?.status || 'operational';
        let hp = modMap[m.name]?.health ?? (st === 'destroyed' ? 0 : st === 'damaged' ? 50 : 100);
        const mx = m.x * HALF_L;
        const my = m.y * HULL_R * 0.92;
        const mz = m.z * HULL_R * 0.92;

        const dvx = mx - rx;
        const dvy = my - ry;
        const dvz = mz - rz;
        const distR = Math.hypot(dvx, dvy, dvz);
        const swept = isDetonated && blastR >= distR;

        let blastFlash = 0;
        let offset = null;
        if (swept) {
          st = 'destroyed';
          hp = 0;
          const wave = Math.max(0, blastR - distR);
          if (blastAge < 2.6) {
            blastFlash = Math.min(1, Math.exp(-wave * 1.15) * Math.exp(-blastAge / 1.5));
          }
          // Gentle radial scatter outward from reactor core as the ship blows apart
          const scatter = Math.min(0.14, Math.max(0, blastAge - distR * 0.12) * 0.10);
          if (scatter > 1e-4) {
            const [ux, uy, uz] = distR > 0.05 ? [dvx / distR, dvy / distR, dvz / distR] : [0, 0, 1];
            offset = [ux * scatter, uy * scatter, uz * scatter];
          }
        }

        const ox = offset ? mx + offset[0] : mx;
        const oy = offset ? my + offset[1] : my;
        const oz = offset ? mz + offset[2] : mz;
        const p = projectPoint3D(ox, oy, oz, this.yaw, this.pitch, cssW, cssH);
        const radPx = Math.max(3.0, (m.r || 0.12) * p.scale * 0.34);

        const faces = this._projectCompartmentBox(m, cssW, cssH, offset);
        let hitFlash = computeModuleHitFlash(m, resolvedImpacts);
        // The same heat as on the exterior, local to the reactor bay.
        if (coreHeat > 0 && (m.type === 'reactor' || (m.type === 'armor' && m.name.toLowerCase().includes('reactor')))) {
          hitFlash = Math.max(hitFlash, coreHeat * (m.type === 'reactor' ? 0.95 : 0.45));
        }

        drawList.push({
          kind: 'module',
          depth: p.depth,
          mod: m,
          status: st,
          hp,
          p,
          radPx,
          faces,
          hitFlash,
          blastFlash,
          blastSwept: swept,
        });

        this._hitMods.push({
          depth: p.depth,
          name: m.name,
          type: m.type,
          status: st,
          hp,
          sx: p.sx,
          sy: p.sy,
          radPx: Math.max(7, radPx + 3),
          faces,
        });
      }
    }

    // 3. Project recent 3D impact marks, penetration rays & internal spall showers
    const showerOverlays = [];
    for (const imp of resolvedImpacts) {
      const projImp = this._projectImpactShower(imp, cssW, cssH);
      if (imp.age < 3.6 && (imp.penetrated || imp.backfaceSpall)) {
        showerOverlays.push(projImp);
      } else {
        drawList.push({
          kind: 'impact',
          depth: projImp.pIn.depth + 0.08,
          ...projImp,
        });
      }
    }

    // Resolve hover target before drawing so we can highlight it
    const pinned = this.pinnedModule && this._hitMods.find(m => m.name === this.pinnedModule);
    const panel = this.pinnedPanel && this._hitPolys.find(p => p.id === this.pinnedPanel);
    this.hoveredItem = this._pickHover() || (pinned ? { kind: 'module', ...pinned } : panel ? { kind: 'panel', ...panel } : null);
    this._updateTooltip(this.hoveredItem);

    // Painter's algorithm: draw farthest -> nearest
    drawList.sort((a, b) => a.depth - b.depth);

    // Draw glowing stern engine nozzle ring behind aft hull (off once detonated)
    if (!isDetonated) {
      this._drawEngineGlow(ctx, cssW, cssH);
    }

    for (const item of drawList) {
      if (pinned && item.kind !== 'impact') ctx.globalAlpha = 0.34;
      if (item.kind === 'panel') {
        this._drawPanel(ctx, item);
      } else if (item.kind === 'module') {
        this._drawModule(ctx, item);
      } else if (item.kind === 'impact') {
        this._drawImpact(ctx, item);
      }
      ctx.globalAlpha = 1;
    }

    // A selected interior compartment must remain visible through its outer deck.
    if (pinned) {
      const selected = drawList.find(item => item.mod?.name === pinned.name);
      if (selected) {
        this._drawModule(ctx, selected);
        ctx.strokeStyle = '#fff6aa';
        ctx.lineWidth = 2;
        for (const face of selected.faces) {
          ctx.beginPath();
          face.pts.forEach((v, i) => i ? ctx.lineTo(v.sx, v.sy) : ctx.moveTo(v.sx, v.sy));
          ctx.closePath();
          ctx.stroke();
        }
      }
    }

    // Active penetrating spall showers & shock flashes on top of cutaway interior
    showerOverlays.sort((a, b) => a.pIn.depth - b.pIn.depth);
    for (const item of showerOverlays) {
      this._drawImpact(ctx, item);
    }

    // The local hot spot gives way to the detonation.
    if (coreHeat > 0) {
      this._drawReactorMeltdown(ctx, reactorPos, coreHeat, rs.progress, cssW, cssH);
    } else if (isDetonated && blastAge < 4.5) {
      this._drawReactorBlast(ctx, reactorPos, blastAge, cssW, cssH);
    }

    // Draw crisp 3D axis/orientation labels (BOW, STERN, PORT, STBD, DORS)
    this._drawAxisLabels(ctx, cssW, cssH);
    if (pinned) this._drawLocator(ctx, pinned, cssW, cssH);
    if (this.mode === 'armor' && cssW >= 480 && !isDetonated && this.damageState) {
      this._drawPlateLabels(ctx, drawList, cssW, cssH);
    }

    ctx.restore();
  }

  _drawBackdrop(ctx, w, h) {
    const cx = w / 2, cy = h / 2;
    const g = ctx.createRadialGradient(cx, cy, 2, cx, cy, Math.max(w, h) * 0.63);
    g.addColorStop(0, '#133146');
    g.addColorStop(0.65, '#0a1928');
    g.addColorStop(1, '#061120');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);

    const r = Math.min(w * 0.43, h * 0.45);
    ctx.strokeStyle = '#7bbee31c';
    ctx.lineWidth = 0.8;
    ctx.beginPath();
    const step = Math.max(20, r / 5);
    for (let x = cx % step; x < w; x += step) {
      ctx.moveTo(x, 0); ctx.lineTo(x, h);
    }
    for (let y = cy % step; y < h; y += step) {
      ctx.moveTo(0, y); ctx.lineTo(w, y);
    }
    ctx.stroke();
    ctx.strokeStyle = '#88cef42e';
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    for (let i = 0; i < 72; i++) {
      const a = i * Math.PI / 36, x = Math.cos(a), y = Math.sin(a);
      const l = i % 9 === 0 ? 8 : 3;
      ctx.moveTo(cx + r * x, cy + r * y);
      ctx.lineTo(cx + (r + l) * x, cy + (r + l) * y);
    }
    ctx.stroke();
  }

  _drawEngineGlow(ctx, w, h) {
    const p = projectPoint3D(-HALF_L * 1.03, 0, 0, this.yaw, this.pitch, w, h);
    const r = Math.max(4, 0.22 * p.scale);
    const g = ctx.createRadialGradient(p.sx, p.sy, 1, p.sx, p.sy, r * 1.8);
    g.addColorStop(0, 'rgba(110, 200, 255, 0.42)');
    g.addColorStop(1, 'rgba(0, 120, 255, 0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(p.sx, p.sy, r * 1.8, 0, Math.PI * 2);
    ctx.fill();
  }

  _projectCompartmentBox(m, w, h, offset = null) {
    // Space-filling 3D compartment box molded flush inside the tapered octagonal
    // outer hull envelope so adjacent decks/compartments show zero empty air space.
    const inset = m.type === 'armor' ? 0.96 : 0.95;
    const cx = m.x * HALF_L;
    const cy = m.y * HULL_R * 0.92;
    const cz = m.z * HULL_R * 0.92;
    const hx = (m.hx ?? (m.r || 0.12) * 0.7) * HALF_L * inset;
    const hy = (m.hy ?? (m.r || 0.12) * 0.9) * HULL_R * 0.92 * inset;
    const hz = (m.hz ?? (m.r || 0.12) * 0.9) * HULL_R * 0.92 * inset;
    const ox = offset ? offset[0] : 0;
    const oy = offset ? offset[1] : 0;
    const oz = offset ? offset[2] : 0;

    const raw = [
      [cx - hx, cy - hy, cz - hz],
      [cx - hx, cy - hy, cz + hz],
      [cx - hx, cy + hy, cz + hz],
      [cx - hx, cy + hy, cz - hz],
      [cx + hx, cy - hy, cz - hz],
      [cx + hx, cy - hy, cz + hz],
      [cx + hx, cy + hy, cz + hz],
      [cx + hx, cy + hy, cz - hz],
    ];
    // Conform outer corners cleanly to the tapered octagonal hull shell
    const projVerts = raw.map(([vx, vy, vz]) => {
      const rMax = HULL_R * hullRadiusScale(vx / HALF_L) * 0.94;
      const r = Math.hypot(vy, vz);
      let fy = vy;
      let fz = vz;
      if (r > rMax && r > 1e-6) {
        const sc = rMax / r;
        fy *= sc;
        fz *= sc;
      }
      return projectPoint3D(vx + ox, fy + oy, fz + oz, this.yaw, this.pitch, w, h);
    });

    const visibleFaces = [];
    for (const f of BOX_FACES) {
      const rn = rotatePoint3D(f.n[0], f.n[1], f.n[2], this.yaw, this.pitch);
      if (rn.cz < -0.02) continue; // backface cull for crisp solid blocks
      const pts = f.verts.map((idx) => projVerts[idx]);
      const shade = 0.62 + 0.38 * Math.max(0, Math.min(1, rn.cz));
      visibleFaces.push({ pts, shade });
    }
    return visibleFaces;
  }

  _drawPlateLabels(ctx, drawList, width, height) {
    // Use the nearest facet of each plate, leaving the central seam
    // clear for the impact path in broadside views.
    const seen = new Set(), boxes = [];
    ctx.save();
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = '12px "Share Tech Mono", monospace';
    for (let i = drawList.length - 1; i >= 0; i--) {
      const item = drawList[i];
      if (item.kind !== 'panel' || item.panel.section !== 'lateral' || item.facing < 0.6) continue;
      const { panel, health } = item;
      if (seen.has(panel.id)) continue;
      seen.add(panel.id);
      const p = projectPoint3D(...panel.center, this.yaw, this.pitch, width, height);
      const x = p.sx, y = p.sy;
      if (boxes.some(b => Math.abs(b.x - x) < 86 && Math.abs(b.y - y) < 42)) continue;
      boxes.push({ x, y });
      ctx.fillStyle = 'rgba(0, 14, 24, 0.94)';
      ctx.fillRect(x - 40, y - 19, 80, 38);
      ctx.fillStyle = '#d4efff';
      ctx.fillText(panel.label, x, y - 7);
      ctx.fillStyle = health.breached ? '#ff6978' : health.pct < 0.55 ? '#ffc168' : '#70ffd4';
      ctx.fillText(health.breached ? 'BREACHED' : health.cur.toFixed(1) + ' cm', x, y + 8);
    }
    ctx.restore();
  }

  _drawPanel(ctx, item) {
    const { panel, proj, frontFacing, health } = item;
    const colors = armorColors(health.pct, health.breached);
    const isHovered = this.hoveredItem?.kind === 'panel' && this.hoveredItem.id === panel.id;

    ctx.beginPath();
    ctx.moveTo(proj[0].sx, proj[0].sy);
    for (let i = 1; i < proj.length; i++) ctx.lineTo(proj[i].sx, proj[i].sy);
    ctx.closePath();

    if (this.mode === 'internals') {
      // Wireframe hull shell only
      ctx.strokeStyle = frontFacing ? 'rgba(0, 212, 255, 0.24)' : 'rgba(0, 212, 255, 0.08)';
      ctx.lineWidth = frontFacing ? 0.8 : 0.5;
      ctx.stroke();
      return;
    }

    const baseAlpha = this.mode === 'armor'
      ? (frontFacing ? 0.47 + 0.17 * item.light : 0.07)
      : (frontFacing ? (health.pct < 0.95 ? 0.20 : 0.07) : 0.02);

    if (health.breached) {
      // Breached panel: hollow red-dashed frame so internal damage shows through
      ctx.fillStyle = `rgba(${colors.fill[0]}, ${colors.fill[1]}, ${colors.fill[2]}, ${frontFacing ? 0.14 : 0.04})`;
      ctx.fill();
      ctx.save();
      ctx.setLineDash([3, 2]);
      ctx.strokeStyle = isHovered ? '#ffffff' : colors.stroke;
      ctx.lineWidth = isHovered ? 1.8 : 1.1;
      ctx.stroke();
      ctx.restore();
    } else {
      const a = isHovered ? Math.min(0.82, baseAlpha + 0.28) : baseAlpha;
      const fill = colors.fill.join(',');
      if (frontFacing && this.mode === 'armor' && ctx.createLinearGradient) {
        const sheen = ctx.createLinearGradient(proj[0].sx, proj[0].sy, proj[2].sx, proj[2].sy);
        sheen.addColorStop(0, `rgba(${fill}, ${a * 0.52})`);
        sheen.addColorStop(0.45, `rgba(${fill}, ${a})`);
        sheen.addColorStop(1, `rgba(${fill}, ${a * 0.66})`);
        ctx.fillStyle = sheen;
      } else {
        ctx.fillStyle = `rgba(${fill}, ${a})`;
      }
      ctx.fill();
      ctx.strokeStyle = isHovered
        ? '#ffffff'
        : frontFacing
          ? colors.stroke
          : 'rgba(0, 190, 220, 0.12)';
      ctx.lineWidth = isHovered ? 1.6 : frontFacing ? 0.9 : 0.5;
      ctx.stroke();
      if (this.mode === 'armor' && frontFacing && item.facing > 0.22) {
        // Project inset seams on the actual plates, so fittings foreshorten
        // and disappear naturally as the face turns away from the viewer.
        const x = proj.reduce((n, p) => n + p.sx, 0) / proj.length;
        const y = proj.reduce((n, p) => n + p.sy, 0) / proj.length;
        ctx.beginPath();
        for (const p of proj) ctx.lineTo(p.sx * 0.91 + x * 0.09, p.sy * 0.91 + y * 0.09);
        ctx.closePath();
        ctx.strokeStyle = '#03131fb8';
        ctx.lineWidth = 1.15;
        ctx.stroke();
        ctx.fillStyle = '#d7f6ffe0';
        for (const p of proj) ctx.fillRect(p.sx * 0.83 + x * 0.17 - 0.8, p.sy * 0.83 + y * 0.17 - 0.8, 1.6, 1.6);
      }
    }
  }

  _drawModule(ctx, item) {
    const { mod, status, p, radPx, faces, hitFlash = 0, blastFlash = 0, blastSwept = false } = item;
    const c = moduleColors(mod.type, status);
    const isHovered = this.hoveredItem?.kind === 'module' && this.hoveredItem.name === mod.name;
    const xrayDim = this.mode === 'xray' && !mod.critical && status === 'operational' ? 0.82 : 1.0;

    ctx.save();
    if (blastFlash > 0.05) {
      ctx.shadowColor = '#ff384c';
      ctx.shadowBlur = 6 + blastFlash * 12;
    } else if (hitFlash > 0.05) {
      ctx.shadowColor = '#ffbe3b';
      ctx.shadowBlur = 4 + hitFlash * 10;
    } else if (blastSwept) {
      ctx.shadowColor = 'rgba(255, 36, 72, 0.55)';
      ctx.shadowBlur = 4;
    } else if (c.glow && (mod.critical || status === 'damaged') && status !== 'destroyed') {
      ctx.shadowColor = c.glow;
      ctx.shadowBlur = mod.critical ? 3 : 1.5;
    }

    // Draw every visible face of the space-filling 3D compartment block
    if (faces && faces.length > 0) {
      for (const face of faces) {
        const pts = face.pts;
        ctx.beginPath();
        ctx.moveTo(pts[0].sx, pts[0].sy);
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].sx, pts[i].sy);
        ctx.closePath();

        let r = Math.min(255, Math.round(c.rgb[0] * face.shade));
        let g = Math.min(255, Math.round(c.rgb[1] * face.shade));
        let b = Math.min(255, Math.round(c.rgb[2] * face.shade));
        // Blast-swept compartments stay vivid crimson-red so reactor kills pop cleanly
        let baseA = blastSwept ? 0.28 : c.alpha;
        let a = isHovered ? Math.min(0.86, baseA + 0.32) : baseA * xrayDim;

        if (blastFlash > 0.02) {
          // Blazing white-orange-crimson shockwave flash as reactor blast sweeps the bay
          const f = Math.min(1, blastFlash);
          r = 255;
          g = Math.min(255, Math.round(48 + f * 188));
          b = Math.min(255, Math.round(48 + f * f * 165));
          a = Math.min(0.92, a + f * 0.54);
        } else if (hitFlash > 0.02) {
          // Thermal flash pulse as the 3D spall shower tears through this bay
          const f = Math.min(1, hitFlash);
          r = Math.min(255, Math.round(r + (255 - r) * f * 0.85));
          g = Math.min(255, Math.round(g + (216 - g) * f * 0.72));
          b = Math.min(255, Math.round(b + (120 - b) * f * 0.55));
          a = Math.min(0.88, a + f * 0.34);
        }
        ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${a.toFixed(3)})`;
        ctx.fill();

        ctx.strokeStyle = isHovered
          ? '#ffffff'
          : blastFlash > 0.12
            ? `rgba(255, ${Math.round(180 + blastFlash * 75)}, ${Math.round(120 + blastFlash * 120)}, ${Math.min(1, 0.7 + blastFlash * 0.3).toFixed(2)})`
            : hitFlash > 0.12
              ? `rgba(255, 240, 178, ${Math.min(1, 0.55 + hitFlash * 0.45).toFixed(2)})`
              : blastSwept
                ? 'rgba(255, 58, 92, 0.92)'
                : c.stroke;
        ctx.lineWidth = isHovered
          ? 1.5
          : blastFlash > 0.12
            ? 1.2 + blastFlash * 0.7
            : hitFlash > 0.12
              ? 1.1 + hitFlash * 0.6
              : mod.critical
                ? 1.15
                : mod.type === 'armor'
                  ? 0.75
                  : 0.65;
        if (status === 'destroyed' && blastFlash < 0.25) {
          ctx.save();
          ctx.setLineDash([2.5, 2]);
          ctx.stroke();
          ctx.restore();
        } else {
          ctx.stroke();
        }
      }
    }

    // Crisp inner beacon marker on critical cores (Bridge diamond / Reactor hex)
    // so they remain unmistakable right inside their 6-side armored citadels.
    if (mod.critical && status !== 'destroyed') {
      const r = Math.max(3.6, radPx * 0.72);
      ctx.fillStyle = mod.type === 'bridge' ? 'rgba(180, 250, 255, 0.95)' : 'rgba(255, 240, 148, 0.95)';
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.0;
      ctx.beginPath();
      if (mod.type === 'bridge') {
        ctx.moveTo(p.sx, p.sy - r);
        ctx.lineTo(p.sx + r * 0.9, p.sy);
        ctx.lineTo(p.sx, p.sy + r);
        ctx.lineTo(p.sx - r * 0.9, p.sy);
      } else {
        for (let i = 0; i < 6; i++) {
          const a = (i * Math.PI) / 3;
          const px = p.sx + Math.cos(a) * r;
          const py = p.sy + Math.sin(a) * r;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
      }
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }

    ctx.restore();
  }

  _clampPointToHull(x, y, z, margin = 0.98) {
    const cx = Math.max(-HALF_L * 1.02, Math.min(HALF_L * 1.02, x));
    const rMax = HULL_R * hullRadiusScale(cx / HALF_L) * margin;
    const r = Math.hypot(y, z);
    if (r > rMax && r > 1e-6) {
      const sc = rMax / r;
      return [cx, y * sc, z * sc];
    }
    return [cx, y, z];
  }

  _projectImpactShower(imp, w, h) {
    const [ix, iy, iz] = imp.entry;
    const [dx, dy, dz] = imp.dir;
    const pIn = projectPoint3D(ix, iy, iz, this.yaw, this.pitch, w, h);

    let pOut = null;
    let coneRing = null;
    const spallStreaks = [];
    const ricochetStreaks = [];
    // Cold, outward strokes distinguish escaping air from incoming spall.
    // Use the very same pressure curve as the exterior replay.
    const airStreaks = [];
    if (imp.air > 0.02) {
      const d = imp.ventDir;
      const axis = d && Math.hypot(...d) > 0.001 ? normalize3(d[2], -d[0], d[1]) : imp.outNormal;
      const { u, v } = orthoBasis(axis);
      for (let k = 0; k < 8; k++) {
        // The leak dims as the pressure drops. A stroke already in flight
        // keeps the speed and direction it had when it left the hull.
        const period = 0.36 + 0.21 * showerHash01(imp.seed, k, 31);
        const phase = imp.age / period + (k + 0.5) / 8;
        const cycle = Math.floor(phase);
        if (!cycle) continue;
        const f = phase - cycle;
        const key = 32 + 3 * cycle;
        const a = showerHash01(imp.seed, k, key) * Math.PI * 2;
        const spread = 0.06 + 0.32 * showerHash01(imp.seed, k, key + 1);
        const reach = 0.62 + 0.43 * showerHash01(imp.seed, k, key + 2);
        const offset = axis.map((c, i) => reach * (c + spread * (u[i] * Math.cos(a) + v[i] * Math.sin(a))));
        const point = t => projectPoint3D(ix + t * offset[0], iy + t * offset[1], iz + t * offset[2],
          this.yaw, this.pitch, w, h);
        const alpha = imp.air * (1 - f * f) / (1 + reach * f) ** 2;
        airStreaks.push({ tail: point(Math.max(0, f - 0.34)), head: point(f), alpha });
      }
    }

    const showInternal = this.mode !== 'armor';

    if (imp.penetrated) {
      // Primary penetrator ray endpoint (clamped inside hull unless through-penetration)
      let ox = ix + dx * imp.rayLen;
      let oy = iy + dy * imp.rayLen;
      let oz = iz + dz * imp.rayLen;
      if (!imp.through) {
        [ox, oy, oz] = this._clampPointToHull(ox, oy, oz, 0.96);
      }
      pOut = projectPoint3D(ox, oy, oz, this.yaw, this.pitch, w, h);

      if (showInternal && imp.age < 10.0) {
        const { u, v } = orthoBasis(imp.dir);
        const coneLen = Math.min(imp.rayLen * 0.86, 0.92);
        const coneRad = coneLen * Math.tan(imp.coneRad) * 0.68;

        // 3D cone base ring (8 vertices rotating cleanly in 3D space)
        const ringPts = [];
        for (let k = 0; k < 8; k++) {
          const ang = (k * Math.PI * 2) / 8;
          const ca = Math.cos(ang);
          const sa = Math.sin(ang);
          let rx = ix + dx * coneLen + (u[0] * ca + v[0] * sa) * coneRad;
          let ry = iy + dy * coneLen + (u[1] * ca + v[1] * sa) * coneRad;
          let rz = iz + dz * coneLen + (u[2] * ca + v[2] * sa) * coneRad;
          if (!imp.through) {
            [rx, ry, rz] = this._clampPointToHull(rx, ry, rz, 0.95);
          }
          ringPts.push(projectPoint3D(rx, ry, rz, this.yaw, this.pitch, w, h));
        }
        coneRing = ringPts;

        // Deterministic 3D spalling fragment shower blasting across components
        if (imp.age < 3.5) {
          const count = Math.min(26, Math.max(14, Math.round(13 + 3.2 * Math.log2(1 + imp.energy))));
          for (let k = 0; k < count; k++) {
            const phi = showerHash01(imp.seed, k, 1) * Math.PI * 2;
            const rFrac = showerHash01(imp.seed, k, 2);
            const speedMul = 0.72 + 0.65 * showerHash01(imp.seed, k, 3);
            const lifeS = 1.6 + 1.8 * showerHash01(imp.seed, k, 4);
            if (imp.age > lifeS) continue;

            // Denser hot core, full spray out to the 45° / 52° cone boundary
            const theta = Math.pow(rFrac, 0.72) * imp.coneRad;
            const ct = Math.cos(theta);
            const st = Math.sin(theta);
            const cp = Math.cos(phi);
            const sp = Math.sin(phi);
            const fx = dx * ct + (u[0] * cp + v[0] * sp) * st;
            const fy = dy * ct + (u[1] * cp + v[1] * sp) * st;
            const fz = dz * ct + (u[2] * cp + v[2] * sp) * st;

            const maxDist = imp.rayLen * (0.48 + 0.56 * showerHash01(imp.seed, k, 5));
            const prog = 1 - Math.exp(-imp.age * speedMul * 4.4);
            const headD = maxDist * prog;
            const tailLen = Math.min(headD, maxDist * (0.18 + 0.24 * Math.exp(-imp.age * 1.4)));
            const tailD = Math.max(0, headD - tailLen);

            let hx = ix + fx * headD;
            let hy = iy + fy * headD;
            let hz = iz + fz * headD;
            let tx = ix + fx * tailD;
            let ty = iy + fy * tailD;
            let tz = iz + fz * tailD;
            if (!imp.through) {
              [hx, hy, hz] = this._clampPointToHull(hx, hy, hz, 0.95);
              [tx, ty, tz] = this._clampPointToHull(tx, ty, tz, 0.95);
            }
            const heat = Math.max(0, 1 - imp.age / lifeS);
            spallStreaks.push({
              pHead: projectPoint3D(hx, hy, hz, this.yaw, this.pitch, w, h),
              pTail: projectPoint3D(tx, ty, tz, this.yaw, this.pitch, w, h),
              heat,
              hotCore: rFrac < 0.38,
            });
          }
        }
      }
    } else {
      // Exterior ricochet / armor crater spark splash off the outer plate
      if (imp.age < 1.8) {
        const { u, v } = orthoBasis(imp.outNormal);
        const [nx, ny, nz] = imp.outNormal;
        const count = Math.min(12, Math.max(6, Math.round(6 + imp.energy * 1.2)));
        for (let k = 0; k < count; k++) {
          const phi = showerHash01(imp.seed, k, 11) * Math.PI * 2;
          const theta = (0.18 + 0.82 * showerHash01(imp.seed, k, 12)) * (Math.PI * 0.34);
          const lifeS = 0.75 + 0.95 * showerHash01(imp.seed, k, 13);
          if (imp.age > lifeS) continue;
          const ct = Math.cos(theta);
          const st = Math.sin(theta);
          const cp = Math.cos(phi);
          const sp = Math.sin(phi);
          const fx = nx * ct + (u[0] * cp + v[0] * sp) * st;
          const fy = ny * ct + (u[1] * cp + v[1] * sp) * st;
          const fz = nz * ct + (u[2] * cp + v[2] * sp) * st;
          const maxDist = 0.24 + 0.22 * showerHash01(imp.seed, k, 14);
          const prog = 1 - Math.exp(-imp.age * 5.2);
          const headD = maxDist * prog;
          const tailD = Math.max(0, headD - maxDist * 0.35);
          ricochetStreaks.push({
            pHead: projectPoint3D(ix + fx * headD, iy + fy * headD, iz + fz * headD, this.yaw, this.pitch, w, h),
            pTail: projectPoint3D(ix + fx * tailD, iy + fy * tailD, iz + fz * tailD, this.yaw, this.pitch, w, h),
            heat: Math.max(0, 1 - imp.age / lifeS),
          });
        }
      }

      // Back-face shock spall puff inside severely thinned armor (< 25%)
      if (showInternal && imp.backfaceSpall && imp.age < 2.2) {
        const { u, v } = orthoBasis(imp.dir);
        for (let k = 0; k < 9; k++) {
          const phi = showerHash01(imp.seed, k, 21) * Math.PI * 2;
          const theta = showerHash01(imp.seed, k, 22) * (Math.PI * 0.28);
          const lifeS = 1.1 + 1.0 * showerHash01(imp.seed, k, 23);
          if (imp.age > lifeS) continue;
          const ct = Math.cos(theta);
          const st = Math.sin(theta);
          const cp = Math.cos(phi);
          const sp = Math.sin(phi);
          const fx = dx * ct + (u[0] * cp + v[0] * sp) * st;
          const fy = dy * ct + (u[1] * cp + v[1] * sp) * st;
          const fz = dz * ct + (u[2] * cp + v[2] * sp) * st;
          const maxDist = 0.38 * (0.6 + 0.5 * showerHash01(imp.seed, k, 24));
          const prog = 1 - Math.exp(-imp.age * 4.5);
          const headD = maxDist * prog;
          const tailD = Math.max(0, headD - maxDist * 0.3);
          const [hx, hy, hz] = this._clampPointToHull(ix + fx * headD, iy + fy * headD, iz + fz * headD, 0.94);
          const [tx, ty, tz] = this._clampPointToHull(ix + fx * tailD, iy + fy * tailD, iz + fz * tailD, 0.94);
          spallStreaks.push({
            pHead: projectPoint3D(hx, hy, hz, this.yaw, this.pitch, w, h),
            pTail: projectPoint3D(tx, ty, tz, this.yaw, this.pitch, w, h),
            heat: Math.max(0, 1 - imp.age / lifeS) * 0.85,
            hotCore: false,
          });
        }
      }
    }

    return {
      ...imp,
      pIn,
      pOut,
      coneRing,
      spallStreaks,
      airStreaks,
      ricochetStreaks,
    };
  }

  _drawImpact(ctx, item) {
    const {
      pIn,
      pOut,
      coneRing,
      spallStreaks,
      ricochetStreaks,
      penetrated,
      through,
      backfaceSpall,
      age,
    } = item;
    const fade = Math.max(0.22, Math.exp(-age / 24));
    ctx.save();

    for (const { tail, head, alpha } of item.airStreaks) {
      ctx.strokeStyle = `rgba(152, 231, 255, ${Math.min(1, alpha * 1.6)})`;
      ctx.lineWidth = 1 + alpha * 2;
      ctx.beginPath();
      ctx.moveTo(tail.sx, tail.sy);
      ctx.lineTo(head.sx, head.sy);
      ctx.stroke();
    }

    // 1. Volumetric 3D spall cone envelope (rotates cleanly with the 3D ship)
    if (penetrated && coneRing && coneRing.length >= 3) {
      const coneAlpha = Math.min(1, Math.exp(-age / 3.4));
      if (coneAlpha > 0.04) {
        const baseRgb = through ? '255, 58, 102' : '255, 148, 36';
        for (let i = 0; i < coneRing.length; i++) {
          const a = coneRing[i];
          const b = coneRing[(i + 1) % coneRing.length];
          ctx.fillStyle = `rgba(${baseRgb}, ${(0.11 * coneAlpha).toFixed(3)})`;
          ctx.beginPath();
          ctx.moveTo(pIn.sx, pIn.sy);
          ctx.lineTo(a.sx, a.sy);
          ctx.lineTo(b.sx, b.sy);
          ctx.closePath();
          ctx.fill();
        }
        // Subtle 3D cone ribs + base ellipse ring
        ctx.strokeStyle = `rgba(${baseRgb}, ${(0.36 * coneAlpha).toFixed(3)})`;
        ctx.lineWidth = 0.7;
        ctx.beginPath();
        for (let i = 0; i < coneRing.length; i++) {
          const a = coneRing[i];
          if (i % 2 === 0) {
            ctx.moveTo(pIn.sx, pIn.sy);
            ctx.lineTo(a.sx, a.sy);
          }
        }
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(coneRing[0].sx, coneRing[0].sy);
        for (let i = 1; i < coneRing.length; i++) {
          ctx.lineTo(coneRing[i].sx, coneRing[i].sy);
        }
        ctx.closePath();
        ctx.stroke();
      }
    }

    // 2. Primary penetrator trajectory beam
    if (penetrated && pOut) {
      const fresh = Math.exp(-age / 1.4);
      ctx.strokeStyle = through
        ? `rgba(255, 56, 104, ${(0.88 * fade + 0.12 * fresh).toFixed(2)})`
        : `rgba(255, 144, 42, ${(0.82 * fade + 0.18 * fresh).toFixed(2)})`;
      ctx.lineWidth = (through ? 2.0 : 1.5) + fresh * 1.1;
      ctx.beginPath();
      ctx.moveTo(pIn.sx, pIn.sy);
      ctx.lineTo(pOut.sx, pOut.sy);
      ctx.stroke();

      // White-hot inner core during fresh penetration
      if (fresh > 0.08) {
        ctx.strokeStyle = `rgba(255, 248, 224, ${(0.9 * fresh).toFixed(2)})`;
        ctx.lineWidth = 0.9 + fresh * 0.6;
        ctx.beginPath();
        ctx.moveTo(pIn.sx, pIn.sy);
        ctx.lineTo(pOut.sx, pOut.sy);
        ctx.stroke();
      }

      // Through-penetration exit burst flare
      if (through && age < 2.5) {
        const ef = Math.exp(-age / 0.9);
        ctx.fillStyle = `rgba(255, 180, 120, ${(0.85 * ef).toFixed(2)})`;
        ctx.beginPath();
        ctx.arc(pOut.sx, pOut.sy, 2.2 + ef * 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 3. Internal 3D spalling fragment shower (streaks + glowing spark heads)
    if (spallStreaks && spallStreaks.length > 0) {
      ctx.lineCap = 'round';
      for (const s of spallStreaks) {
        const h = s.heat;
        // Cool from white-gold -> blazing amber -> fiery orange -> crimson ember
        const r = 255;
        const g = Math.round(h > 0.65 ? 205 + (h - 0.65) * 140 : 62 + h * 220);
        const b = Math.round(h > 0.72 ? (h - 0.72) * 760 : 18 + h * 35);
        const alpha = Math.min(1, 0.25 + h * 0.85);
        ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(2)})`;
        ctx.lineWidth = s.hotCore ? 1.45 : 1.05;
        ctx.beginPath();
        ctx.moveTo(s.pTail.sx, s.pTail.sy);
        ctx.lineTo(s.pHead.sx, s.pHead.sy);
        ctx.stroke();

        // Crisp glowing fragment head spark
        ctx.fillStyle = h > 0.55
          ? `rgba(255, 250, 220, ${Math.min(1, alpha + 0.12).toFixed(2)})`
          : `rgba(${r}, ${Math.min(255, g + 40)}, ${b}, ${alpha.toFixed(2)})`;
        ctx.beginPath();
        ctx.arc(s.pHead.sx, s.pHead.sy, s.hotCore ? 1.45 : 1.1, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 4. Exterior ricochet spark shower (non-penetrating armor strikes)
    if (ricochetStreaks && ricochetStreaks.length > 0) {
      ctx.lineCap = 'round';
      for (const s of ricochetStreaks) {
        const h = s.heat;
        ctx.strokeStyle = `rgba(255, ${Math.round(170 + h * 80)}, ${Math.round(70 + h * 150)}, ${(0.25 + h * 0.75).toFixed(2)})`;
        ctx.lineWidth = 1.0;
        ctx.beginPath();
        ctx.moveTo(s.pTail.sx, s.pTail.sy);
        ctx.lineTo(s.pHead.sx, s.pHead.sy);
        ctx.stroke();
      }
    }

    // 5. Fresh impact shock ring & entry flash flare
    if (age < 0.75) {
      const f = Math.exp(-age / 0.28);
      const ringR = (penetrated ? 4.5 : 3.0) + (age / 0.75) * (penetrated ? 14 : 8);
      ctx.strokeStyle = penetrated
        ? `rgba(255, 236, 178, ${(0.88 * f).toFixed(2)})`
        : `rgba(255, 214, 128, ${(0.72 * f).toFixed(2)})`;
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.arc(pIn.sx, pIn.sy, ringR, 0, Math.PI * 2);
      ctx.stroke();

      const g = ctx.createRadialGradient(pIn.sx, pIn.sy, 0.5, pIn.sx, pIn.sy, penetrated ? 10 : 6);
      g.addColorStop(0, `rgba(255, 255, 240, ${(0.95 * f).toFixed(2)})`);
      g.addColorStop(0.45, penetrated ? `rgba(255, 148, 42, ${(0.65 * f).toFixed(2)})` : `rgba(255, 200, 90, ${(0.45 * f).toFixed(2)})`);
      g.addColorStop(1, 'rgba(255, 60, 40, 0)');
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.arc(pIn.sx, pIn.sy, penetrated ? 10 : 6, 0, Math.PI * 2);
      ctx.fill();
    }

    // 6. Entry breach / crater dot
    ctx.fillStyle = penetrated
      ? `rgba(255, 78, 102, ${(0.95 * fade).toFixed(2)})`
      : backfaceSpall
        ? `rgba(255, 140, 56, ${(0.88 * fade).toFixed(2)})`
        : `rgba(255, 204, 96, ${(0.78 * fade).toFixed(2)})`;
    ctx.beginPath();
    ctx.arc(pIn.sx, pIn.sy, penetrated ? 2.6 : 1.9, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  _drawReactorMeltdown(ctx, reactorPos, heat, progress, w, h) {
    const p = projectPoint3D(reactorPos[0], reactorPos[1], reactorPos[2], this.yaw, this.pitch, w, h);
    const coreR = Math.max(7, p.scale * (0.105 + 0.28 * progress));
    ctx.save();
    const g = ctx.createRadialGradient(p.sx, p.sy, 1, p.sx, p.sy, coreR * 1.9);
    g.addColorStop(0, `rgba(255, 252, 224, ${(0.88 * heat).toFixed(2)})`);
    g.addColorStop(0.35, `rgba(255, 130, 32, ${(0.68 * heat).toFixed(2)})`);
    g.addColorStop(0.7, `rgba(255, 63, 24, ${(0.38 * heat).toFixed(2)})`);
    g.addColorStop(1, 'rgba(255, 20, 60, 0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(p.sx, p.sy, coreR * 1.9, 0, Math.PI * 2);
    ctx.fill();

    ctx.restore();
  }

  _drawReactorBlast(ctx, reactorPos, blastAge, w, h) {
    const [rx, ry, rz] = reactorPos;
    const pCore = projectPoint3D(rx, ry, rz, this.yaw, this.pitch, w, h);
    const seed = ((Math.round((this.reactorState?.detTime || 0) * 100) * 2654435761) ^ 0x51a7b3) >>> 0;

    ctx.save();

    // 1. Omnidirectional 3D plasma & hull-shatter ejecta rays bursting from reactor core
    if (blastAge < 3.6) {
      ctx.lineCap = 'round';
      const rayCount = 32;
      for (let k = 0; k < rayCount; k++) {
        // Uniform 3D spherical directions (seeded per-ship detonation)
        const u = showerHash01(seed, k, 1) * 2 - 1;
        const phi = showerHash01(seed, k, 2) * Math.PI * 2;
        const s = Math.sqrt(Math.max(0, 1 - u * u));
        const dx = Math.cos(phi) * s;
        const dy = Math.sin(phi) * s;
        const dz = u;

        const lifeS = 1.5 + 2.0 * showerHash01(seed, k, 3);
        if (blastAge > lifeS) continue;
        const speedMul = 0.7 + 0.85 * showerHash01(seed, k, 4);
        const maxDist = 1.35 + 1.45 * showerHash01(seed, k, 5);
        const prog = 1 - Math.exp(-blastAge * speedMul * 3.1);
        const headD = maxDist * prog;
        const tailLen = Math.min(headD, maxDist * (0.24 + 0.28 * Math.exp(-blastAge * 1.1)));
        const tailD = Math.max(0, headD - tailLen);

        const pHead = projectPoint3D(rx + dx * headD, ry + dy * headD, rz + dz * headD, this.yaw, this.pitch, w, h);
        const pTail = projectPoint3D(rx + dx * tailD, ry + dy * tailD, rz + dz * tailD, this.yaw, this.pitch, w, h);
        const heat = Math.max(0, 1 - blastAge / lifeS);

        const r = 255;
        const g = Math.round(heat > 0.62 ? 185 + (heat - 0.62) * 180 : 34 + heat * 240);
        const b = Math.round(heat > 0.7 ? (heat - 0.7) * 820 : 28 + heat * 40);
        const alpha = Math.min(1, 0.2 + heat * 0.88);
        ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(2)})`;
        ctx.lineWidth = heat > 0.5 ? 1.65 : 1.1;
        ctx.beginPath();
        ctx.moveTo(pTail.sx, pTail.sy);
        ctx.lineTo(pHead.sx, pHead.sy);
        ctx.stroke();

        ctx.fillStyle = heat > 0.58
          ? `rgba(255, 250, 224, ${alpha.toFixed(2)})`
          : `rgba(255, ${Math.min(255, g + 35)}, ${b}, ${alpha.toFixed(2)})`;
        ctx.beginPath();
        ctx.arc(pHead.sx, pHead.sy, heat > 0.5 ? 1.6 : 1.15, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 2. Dual expanding shockwave rings sweeping across the cutaway viewport
    if (blastAge < 2.4) {
      const p1 = 1 - Math.exp(-blastAge * 3.2);
      const r1 = Math.max(w, h) * 0.62 * p1;
      const a1 = Math.exp(-blastAge / 0.72);
      if (a1 > 0.03) {
        ctx.strokeStyle = `rgba(255, 244, 198, ${(0.92 * a1).toFixed(2)})`;
        ctx.lineWidth = 2.2 * a1 + 0.6;
        ctx.beginPath();
        ctx.arc(pCore.sx, pCore.sy, r1, 0, Math.PI * 2);
        ctx.stroke();
      }
      const p2 = 1 - Math.exp(-Math.max(0, blastAge - 0.08) * 2.3);
      const r2 = Math.max(w, h) * 0.52 * p2;
      const a2 = Math.exp(-blastAge / 1.05);
      if (a2 > 0.03 && r2 > 3) {
        ctx.strokeStyle = `rgba(255, 62, 92, ${(0.82 * a2).toFixed(2)})`;
        ctx.lineWidth = 1.8 * a2 + 0.5;
        ctx.beginPath();
        ctx.arc(pCore.sx, pCore.sy, r2, 0, Math.PI * 2);
        ctx.stroke();
      }
    }

    // 3. The same white ignition peak as the exterior, centred on the
    // cutaway's reactor and fading into the expanding amber cloud.
    if (blastAge < 2.2) {
      const power = this.reactorState?.flashPower ?? 1;
      const flash = reactorFlash(blastAge, power);
      if (flash > 0) {
        const radius = Math.max(w, h) * 0.42 * power;
        const glare = ctx.createRadialGradient(pCore.sx, pCore.sy, 0, pCore.sx, pCore.sy, radius);
        glare.addColorStop(0.24, 'rgba(255,255,255,' + flash + ')');
        glare.addColorStop(1, 'rgba(206,232,255,0)');
        ctx.fillStyle = glare;
        ctx.beginPath();
        ctx.arc(pCore.sx, pCore.sy, radius, 0, Math.PI * 2);
        ctx.fill();
      }
      const rise = Math.min(1, blastAge / 0.14 + 0.35) * (1 - flash);
      const decay = Math.exp(-blastAge / 0.78);
      const alpha = rise * decay;
      const maxR = Math.max(w, h) * (0.14 + 0.44 * (1 - Math.exp(-blastAge * 3.8)));
      if (alpha > 0.03) {
        const g = ctx.createRadialGradient(pCore.sx, pCore.sy, 1, pCore.sx, pCore.sy, maxR);
        g.addColorStop(0, `rgba(255, 255, 245, ${Math.min(1, 1.05 * alpha).toFixed(2)})`);
        g.addColorStop(0.26, `rgba(255, 206, 86, ${(0.88 * alpha).toFixed(2)})`);
        g.addColorStop(0.56, `rgba(255, 76, 48, ${(0.58 * alpha).toFixed(2)})`);
        g.addColorStop(0.82, `rgba(215, 20, 62, ${(0.26 * alpha).toFixed(2)})`);
        g.addColorStop(1, 'rgba(180, 10, 40, 0)');
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(pCore.sx, pCore.sy, maxR, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    ctx.restore();
  }

  _drawLocator(ctx, entry, w, h) {
    const { sx, sy } = entry;
    const dir = sx > w / 2 ? -1 : 1;
    const y = sy > h / 2 ? 17 : h - 17;
    const label = entry.name;
    const width = Math.min(w * 0.62, label.length * 7.6 + 16);
    const left = y === 17 && w >= 320 && h >= 185 ? 76 : 7; // clear the orientation axes
    const x = Math.min(w - width / 2 - 7, Math.max(width / 2 + left, sx + dir * 44));
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(sx, (sy + y) / 2);
    ctx.lineTo(x, y);
    ctx.strokeStyle = '#ffe397';
    ctx.lineWidth = 1.2;
    ctx.stroke();
    ctx.fillStyle = '#ffd56c';
    ctx.beginPath();
    ctx.arc(sx, sy, 3, 0, 2 * Math.PI);
    ctx.fill();
    ctx.fillStyle = '#08121df5';
    ctx.fillRect(x - width / 2, y - 10, width, 20);
    ctx.fillStyle = '#ffe0a2';
    ctx.font = '600 15px Rajdhani, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(label, x, y + 5, width - 8);
    ctx.restore();
  }

  _drawAxisLabels(ctx, w, h) {
    ctx.save();
    ctx.font = '12px "Share Tech Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    // Move the orientation triad off the shell. Its axes turn with the ship.
    if (w >= 320 && h >= 185) {
      const origin = { x: 37, y: 38 };
      for (const [label, v, color] of [
        ['B', [1, 0, 0], '#61daff'], ['S', [0, 1, 0], '#6ae8bf'], ['D', [0, 0, 1], '#ffc478']
      ]) {
        const { cx, cy } = rotatePoint3D(...v, this.yaw, this.pitch);
        if (cx * cx + cy * cy < 0.08) continue;
        ctx.beginPath();
        ctx.moveTo(origin.x, origin.y);
        ctx.lineTo(origin.x + cx * 21, origin.y - cy * 21);
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.fillStyle = color;
        ctx.fillText(label, origin.x + cx * 29, origin.y - cy * 29);
      }
    }
    for (const [name, side, color] of [['BOW', 1, '#6ddffe'], ['STERN', -1, '#9cbcca']]) {
      const p = projectPoint3D(side * HALF_L * 1.13, 0, 0, this.yaw, this.pitch, w, h);
      if (Math.hypot(p.sx - w / 2, p.sy - h / 2) < Math.min(w, h) * 0.23) continue;
      const x = Math.max(21, Math.min(w - 21, p.sx));
      const y = Math.max(12, Math.min(h - 12, p.sy + (p.sy > h / 2 ? 15 : -15)));
      ctx.fillStyle = '#071523d9';
      ctx.fillRect(x - 20, y - 8, 40, 16);
      ctx.fillStyle = color;
      ctx.fillText(name, x, y + 0.5);
    }
    ctx.restore();
  }

  _pickHover() {
    if (!this.hoverPos) return null;
    const { x, y } = this.hoverPos;

    // In 'internals' or 'xray', check projected 3D compartment faces (nearest depth wins)
    if (this.mode !== 'armor') {
      let bestMod = null, fallback = null;
      for (const m of this._hitMods) {
        const hitFace = m.faces?.some((f) => pointInPoly2D(x, y, f.pts));
        const hitCenter = Math.hypot(x - m.sx, y - m.sy) <= m.radPx;
        if (hitFace && (!bestMod || m.depth > bestMod.depth)) bestMod = m;
        if (hitCenter && (!fallback || m.depth > fallback.depth)) fallback = m;
      }
      if (bestMod || fallback) return { kind: 'module', ...(bestMod || fallback) };
    }

    // Otherwise check front-facing armor panels (nearest depth wins)
    let bestPanel = null;
    for (const poly of this._hitPolys) {
      if (pointInPoly2D(x, y, poly.proj)) {
        if (!bestPanel || poly.depth > bestPanel.depth) {
          bestPanel = { kind: 'panel', ...poly };
        }
      }
    }
    return bestPanel;
  }

  _updateTooltip(item) {
    if (!this.tooltipEl) return;
    if (!item) {
      const rs = this.reactorState;
      const blastAge = rs && Number.isFinite(rs.blastAge) ? rs.blastAge : -1;
      if (blastAge >= 0 || (rs?.destroyed && !rs.heat)) {
        this.tooltipEl.textContent = 'REACTOR DETONATED · ALL SYSTEMS DESTROYED';
        this.tooltipEl.className = 'cutaway-readout critical';
      } else if ((rs?.dying || rs?.heat) && Number.isFinite(rs.ttd)) {
        this.tooltipEl.textContent = `REACTOR CRITICAL · DETONATION IN ${Math.max(0, rs.ttd).toFixed(1)}s`;
        this.tooltipEl.className = 'cutaway-readout critical';
      } else {
        this.tooltipEl.textContent = 'Drag to orbit · Tap to inspect';
        this.tooltipEl.className = 'cutaway-readout';
      }
      return;
    }
    if (item.kind === 'panel') {
      const { cur, init, pct, breached } = item.health;
      const pctStr = `${Math.round(pct * 100)}%`;
      this.tooltipEl.textContent = breached
        ? `${item.label} · BREACHED (0 / ${init.toFixed(0)}cm)`
        : `${item.label} · ${cur.toFixed(1)} / ${init.toFixed(0)}cm (${pctStr})`;
      this.tooltipEl.className = `cutaway-readout ${breached || pct < 0.25 ? 'critical' : pct < 0.65 ? 'damaged' : 'ok'}`;
    } else {
      const st = item.status.toUpperCase();
      this.tooltipEl.textContent = `${item.name.toUpperCase()} · ${st}`;
      this.tooltipEl.className = `cutaway-readout ${item.status === 'destroyed' ? 'critical' : item.status === 'damaged' ? 'damaged' : 'ok'}`;
    }
  }
}

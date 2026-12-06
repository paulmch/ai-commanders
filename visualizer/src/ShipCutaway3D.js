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

export const CUTAWAY_MODES = ['xray', 'armor', 'internals'];

export const CUTAWAY_PRESETS = {
  iso: { yaw: -0.62, pitch: 0.42 },
  port: { yaw: -Math.PI / 2, pitch: 0.14 },
  stbd: { yaw: Math.PI / 2, pitch: 0.14 },
  top: { yaw: 0.0, pitch: 1.32 },
  bow: { yaw: 0.24, pitch: 0.18 },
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
  // Yaw around vertical Z axis: yaw=0 puts +X (bow) to the right, -Y (port) toward viewer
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
  const scale = (Math.min(width, height) * 0.52 * fov) / Math.max(0.6, dist);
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
  return { fill: [0, 255, 148], stroke: 'rgba(0, 255, 156, 0.48)', tag: '#00ff9c' };
}

function moduleColors(type, status) {
  if (status === 'destroyed') {
    return { fill: 'rgba(255, 28, 78, 0.22)', stroke: 'rgba(255, 48, 96, 0.92)', glow: '#ff3060' };
  }
  if (status === 'damaged') {
    return { fill: 'rgba(255, 158, 28, 0.52)', stroke: 'rgba(255, 188, 66, 0.98)', glow: '#ff9e1c' };
  }
  switch (type) {
    case 'bridge':
      return { fill: 'rgba(0, 232, 255, 0.82)', stroke: '#a6f6ff', glow: '#00e8ff' };
    case 'reactor':
      return { fill: 'rgba(255, 198, 42, 0.85)', stroke: '#fff0a8', glow: '#ffc62a' };
    case 'engine':
      return { fill: 'rgba(84, 178, 255, 0.72)', stroke: '#b8e0ff', glow: '#54b2ff' };
    case 'armor':
      return { fill: 'rgba(82, 198, 218, 0.26)', stroke: 'rgba(126, 232, 248, 0.62)', glow: null };
    case 'magazine':
      return { fill: 'rgba(255, 118, 56, 0.64)', stroke: '#ffb088', glow: '#ff7638' };
    case 'weapon':
      return { fill: 'rgba(218, 242, 255, 0.66)', stroke: '#ffffff', glow: null };
    case 'fuel_tank':
      return { fill: 'rgba(46, 212, 168, 0.45)', stroke: 'rgba(116, 245, 208, 0.75)', glow: null };
    case 'sensor':
      return { fill: 'rgba(164, 134, 255, 0.58)', stroke: '#d6c4ff', glow: null };
    default:
      return { fill: 'rgba(104, 146, 172, 0.28)', stroke: 'rgba(148, 194, 220, 0.45)', glow: null };
  }
}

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
      this.dragging = true;
      this.autoRotate = false;
      this.dragX = e.clientX;
      this.dragY = e.clientY;
      c.setPointerCapture?.(e.pointerId);
      c.classList.add('dragging');
      this._onSpinStateChange?.(false);
    });
    c.addEventListener('pointermove', (e) => {
      const rect = c.getBoundingClientRect();
      this.hoverPos = { x: e.clientX - rect.left, y: e.clientY - rect.top };
      if (this.dragging) {
        const dx = e.clientX - this.dragX;
        const dy = e.clientY - this.dragY;
        this.dragX = e.clientX;
        this.dragY = e.clientY;
        this.yaw += dx * 0.012;
        this.pitch = Math.max(-1.42, Math.min(1.42, this.pitch + dy * 0.012));
      }
      this.render();
    });
    const endDrag = (e) => {
      if (!this.dragging) return;
      this.dragging = false;
      c.releasePointerCapture?.(e.pointerId);
      c.classList.remove('dragging');
    };
    c.addEventListener('pointerup', endDrag);
    c.addEventListener('pointercancel', endDrag);
    c.addEventListener('pointerleave', () => {
      this.hoverPos = null;
      this.hoveredItem = null;
      this._updateTooltip(null);
      this.render();
    });
  }

  setMode(mode) {
    if (CUTAWAY_MODES.includes(mode)) {
      this.mode = mode;
      this.render();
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

  update(shipId, shipType, damageState, marks = [], now = 0) {
    this.shipId = shipId;
    this.shipType = shipType || 'destroyer';
    this.damageState = damageState;
    this.marks = marks || [];
    this.now = now;

    if (this.autoRotate && !this.dragging) {
      const tMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
      if (this.lastSpinMs > 0) {
        const dt = Math.min(0.1, (tMs - this.lastSpinMs) / 1000);
        this.yaw += dt * 0.28;
      }
      this.lastSpinMs = tMs;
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
    const cssW = Math.max(160, Math.round(rect.width || this.canvas.width || 248));
    const cssH = Math.max(120, Math.round(rect.height || this.canvas.height || 168));
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    if (this.canvas.width !== cssW * dpr || this.canvas.height !== cssH * dpr) {
      this.canvas.width = cssW * dpr;
      this.canvas.height = cssH * dpr;
    }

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

    const drawList = [];
    this._hitPolys = [];
    this._hitMods = [];

    // 1. Project hull armor panels
    for (const panel of shell) {
      const proj = panel.verts.map((v) =>
        projectPoint3D(v[0], v[1], v[2], this.yaw, this.pitch, cssW, cssH)
      );
      const rn = rotatePoint3D(panel.normal[0], panel.normal[1], panel.normal[2], this.yaw, this.pitch);
      const rc = rotatePoint3D(panel.center[0], panel.center[1], panel.center[2], this.yaw, this.pitch);
      const frontFacing = rn.cz >= -0.08;
      const health = panelHealth(panel.id, this.damageState);

      drawList.push({
        kind: 'panel',
        depth: rc.cz,
        panel,
        proj,
        frontFacing,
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

    // 2. Project 3D internal modules (visible in 'xray' and 'internals' modes)
    if (this.mode !== 'armor') {
      const modMap = this.damageState?.modules || {};
      for (const m of spec3d.modules) {
        const st = modMap[m.name]?.status || 'operational';
        const hp = modMap[m.name]?.health ?? (st === 'destroyed' ? 0 : st === 'damaged' ? 50 : 100);
        const mx = m.x * HALF_L;
        const my = m.y * HULL_R * 0.82;
        const mz = m.z * HULL_R * 0.82;
        const p = projectPoint3D(mx, my, mz, this.yaw, this.pitch, cssW, cssH);
        const radPx = Math.max(2.6, m.r * p.scale * 0.34);

        // Bulkheads render as oriented 3D armor plates around Bridge/Reactor
        let plateProj = null;
        if (m.type === 'armor' && Array.isArray(m.n)) {
          plateProj = this._projectBulkheadPlate(mx, my, mz, m.n, cssW, cssH);
        }

        drawList.push({
          kind: 'module',
          depth: p.depth,
          mod: m,
          status: st,
          hp,
          p,
          radPx,
          plateProj,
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
        });
      }
    }

    // 3. Project recent 3D impact marks & penetration rays from DamageTimeline
    if (this.marks && this.marks.length > 0) {
      const recent = this.marks.slice(-14);
      for (const mark of recent) {
        if (!mark?.hitSpec?.pos) continue;
        const age = Math.max(0, this.now - mark.t);
        const [hpPort, hpDorsal, hpNose] = mark.hitSpec.pos;
        const ix = hpNose * HALF_L;
        const iy = -hpPort * HULL_R;
        const iz = hpDorsal * HULL_R;
        const pIn = projectPoint3D(ix, iy, iz, this.yaw, this.pitch, cssW, cssH);
        let pOut = null;
        if (mark.penetrated && mark.hitSpec.dir) {
          const [hdPort, hdDorsal, hdNose] = mark.hitSpec.dir;
          const travel = mark.hitSpec.through ? 1.05 : 0.62;
          const ox = ix + hdNose * travel;
          const oy = iy - hdPort * travel;
          const oz = iz + hdDorsal * travel;
          pOut = projectPoint3D(ox, oy, oz, this.yaw, this.pitch, cssW, cssH);
        }
        drawList.push({
          kind: 'impact',
          depth: pIn.depth + 0.05,
          pIn,
          pOut,
          penetrated: !!mark.penetrated,
          through: !!mark.hitSpec.through,
          age,
        });
      }
    }

    // Resolve hover target before drawing so we can highlight it
    this.hoveredItem = this._pickHover();
    this._updateTooltip(this.hoveredItem);

    // Painter's algorithm: draw farthest -> nearest
    drawList.sort((a, b) => a.depth - b.depth);

    // Draw glowing stern engine nozzle ring behind aft hull
    this._drawEngineGlow(ctx, cssW, cssH);

    for (const item of drawList) {
      if (item.kind === 'panel') {
        this._drawPanel(ctx, item);
      } else if (item.kind === 'module') {
        this._drawModule(ctx, item);
      } else if (item.kind === 'impact') {
        this._drawImpact(ctx, item);
      }
    }

    // Draw crisp 3D axis/orientation labels (BOW, STERN, PORT, STBD, DORS)
    this._drawAxisLabels(ctx, cssW, cssH);

    ctx.restore();
  }

  _drawBackdrop(ctx, w, h) {
    // Radial tactical glow
    const g = ctx.createRadialGradient(w * 0.5, h * 0.5, 8, w * 0.5, h * 0.5, Math.max(w, h) * 0.62);
    g.addColorStop(0, 'rgba(0, 180, 220, 0.09)');
    g.addColorStop(1, 'rgba(4, 10, 18, 0.0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, h);

    // Faint horizon reticle
    ctx.strokeStyle = 'rgba(0, 212, 255, 0.08)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(8, h * 0.5);
    ctx.lineTo(w - 8, h * 0.5);
    ctx.moveTo(w * 0.5, 8);
    ctx.lineTo(w * 0.5, h - 8);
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

  _projectBulkheadPlate(mx, my, mz, n, w, h) {
    const [nx, ny, nz] = n;
    // Choose two tangent vectors perpendicular to plate normal
    let ux, uy, uz;
    if (Math.abs(nx) > 0.5) {
      ux = 0; uy = 1; uz = 0;
    } else {
      ux = 1; uy = 0; uz = 0;
    }
    const vx = ny * uz - nz * uy;
    const vy = nz * ux - nx * uz;
    const vz = nx * uy - ny * ux;
    const su = Math.abs(nx) > 0.5 ? 0.14 : 0.12;
    const sv = 0.14;
    const corners = [
      [mx - ux * su - vx * sv, my - uy * su - vy * sv, mz - uz * su - vz * sv],
      [mx + ux * su - vx * sv, my + uy * su - vy * sv, mz + uz * su - vz * sv],
      [mx + ux * su + vx * sv, my + uy * su + vy * sv, mz + uz * su + vz * sv],
      [mx - ux * su + vx * sv, my - uy * su + vy * sv, mz - uz * su + vz * sv],
    ];
    return corners.map((c) => projectPoint3D(c[0], c[1], c[2], this.yaw, this.pitch, w, h));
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
      ? (frontFacing ? 0.56 : 0.14)
      : (frontFacing ? (health.pct < 0.95 ? 0.34 : 0.13) : 0.05);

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
      ctx.fillStyle = `rgba(${colors.fill[0]}, ${colors.fill[1]}, ${colors.fill[2]}, ${a})`;
      ctx.fill();
      ctx.strokeStyle = isHovered
        ? '#ffffff'
        : frontFacing
          ? colors.stroke
          : 'rgba(0, 190, 220, 0.12)';
      ctx.lineWidth = isHovered ? 1.6 : frontFacing ? 0.9 : 0.5;
      ctx.stroke();
    }
  }

  _drawModule(ctx, item) {
    const { mod, status, p, radPx, plateProj } = item;
    const c = moduleColors(mod.type, status);
    const isHovered = this.hoveredItem?.kind === 'module' && this.hoveredItem.name === mod.name;

    // Armored citadel bulkhead: render as crisp oriented 3D shield plate
    if (plateProj) {
      ctx.beginPath();
      ctx.moveTo(plateProj[0].sx, plateProj[0].sy);
      for (let i = 1; i < plateProj.length; i++) ctx.lineTo(plateProj[i].sx, plateProj[i].sy);
      ctx.closePath();
      ctx.fillStyle = isHovered ? 'rgba(180, 248, 255, 0.55)' : c.fill;
      ctx.fill();
      ctx.strokeStyle = isHovered ? '#ffffff' : c.stroke;
      ctx.lineWidth = isHovered ? 1.6 : 0.85;
      if (status === 'destroyed') {
        ctx.save();
        ctx.setLineDash([2, 2]);
        ctx.stroke();
        ctx.restore();
      } else {
        ctx.stroke();
      }
      return;
    }

    ctx.save();
    if (c.glow && status !== 'destroyed') {
      ctx.shadowColor = c.glow;
      ctx.shadowBlur = mod.critical ? 9 : 4;
    }

    const r = isHovered ? radPx * 1.35 : radPx;
    ctx.fillStyle = c.fill;
    ctx.strokeStyle = isHovered ? '#ffffff' : c.stroke;
    ctx.lineWidth = isHovered ? 1.8 : mod.critical ? 1.35 : 0.9;

    if (mod.type === 'bridge') {
      // Diamond icon for Command Bridge
      ctx.beginPath();
      ctx.moveTo(p.sx, p.sy - r * 1.25);
      ctx.lineTo(p.sx + r * 1.15, p.sy);
      ctx.lineTo(p.sx, p.sy + r * 1.25);
      ctx.lineTo(p.sx - r * 1.15, p.sy);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    } else if (mod.type === 'reactor') {
      // Hexagon icon for Main/Secondary Reactor
      ctx.beginPath();
      for (let i = 0; i < 6; i++) {
        const a = (i * Math.PI) / 3;
        const px = p.sx + Math.cos(a) * r * 1.2;
        const py = p.sy + Math.sin(a) * r * 1.2;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    } else if (mod.type === 'weapon' || mod.type === 'magazine') {
      // Crisp square/box for weapons & magazines
      const s = r * 0.9;
      ctx.fillRect(p.sx - s, p.sy - s, s * 2, s * 2);
      ctx.strokeRect(p.sx - s, p.sy - s, s * 2, s * 2);
    } else {
      ctx.beginPath();
      ctx.arc(p.sx, p.sy, r * 0.85, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    // Red X over destroyed modules
    if (status === 'destroyed') {
      ctx.shadowBlur = 0;
      ctx.strokeStyle = '#ff3060';
      ctx.lineWidth = 1.2;
      const d = r * 0.75;
      ctx.beginPath();
      ctx.moveTo(p.sx - d, p.sy - d);
      ctx.lineTo(p.sx + d, p.sy + d);
      ctx.moveTo(p.sx + d, p.sy - d);
      ctx.lineTo(p.sx - d, p.sy + d);
      ctx.stroke();
    }

    ctx.restore();
  }

  _drawImpact(ctx, item) {
    const { pIn, pOut, penetrated, through, age } = item;
    const fade = Math.max(0.28, Math.exp(-age / 45));
    ctx.save();
    if (penetrated && pOut) {
      ctx.strokeStyle = through
        ? `rgba(255, 64, 110, ${(0.95 * fade).toFixed(2)})`
        : `rgba(255, 140, 42, ${(0.85 * fade).toFixed(2)})`;
      ctx.lineWidth = through ? 1.8 : 1.3;
      ctx.beginPath();
      ctx.moveTo(pIn.sx, pIn.sy);
      ctx.lineTo(pOut.sx, pOut.sy);
      ctx.stroke();
    }
    ctx.fillStyle = penetrated
      ? `rgba(255, 72, 96, ${(0.95 * fade).toFixed(2)})`
      : `rgba(255, 200, 90, ${(0.75 * fade).toFixed(2)})`;
    ctx.beginPath();
    ctx.arc(pIn.sx, pIn.sy, penetrated ? 2.6 : 1.9, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  _drawAxisLabels(ctx, w, h) {
    const labels = [
      { text: 'BOW', pos: [HALF_L * 1.18, 0, 0], color: 'rgba(0, 212, 255, 0.78)' },
      { text: 'STERN', pos: [-HALF_L * 1.18, 0, 0], color: 'rgba(122, 165, 194, 0.65)' },
      { text: 'P', pos: [0, -HULL_R * 1.34, 0], color: 'rgba(255, 130, 100, 0.68)' },
      { text: 'S', pos: [0, HULL_R * 1.34, 0], color: 'rgba(90, 240, 170, 0.68)' },
      { text: 'D', pos: [0, 0, HULL_R * 1.34], color: 'rgba(160, 210, 255, 0.62)' },
    ];
    ctx.save();
    ctx.font = '9px "Share Tech Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (const l of labels) {
      const p = projectPoint3D(l.pos[0], l.pos[1], l.pos[2], this.yaw, this.pitch, w, h);
      ctx.fillStyle = l.color;
      ctx.fillText(l.text, Math.max(14, Math.min(w - 14, p.sx)), Math.max(10, Math.min(h - 10, p.sy)));
    }
    ctx.restore();
  }

  _pickHover() {
    if (!this.hoverPos) return null;
    const { x, y } = this.hoverPos;

    // In 'internals' or 'xray', prefer internal modules when cursor is directly on one
    if (this.mode !== 'armor') {
      let bestMod = null;
      for (const m of this._hitMods) {
        const d = Math.hypot(x - m.sx, y - m.sy);
        if (d <= m.radPx) {
          if (!bestMod || m.depth > bestMod.depth) {
            bestMod = { kind: 'module', ...m };
          }
        }
      }
      if (bestMod) return bestMod;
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
      this.tooltipEl.textContent = 'DRAG TO ORBIT · HOVER TO INSPECT';
      this.tooltipEl.className = 'cutaway-readout';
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

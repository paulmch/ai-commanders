import { ApproachPlot } from './ApproachPlot.js';

/**
 * Pre-Battle Tactical Orbital Approach View & Live Orbital Relay Scoring.
 *
 * Renders an interactive 2D top-down orbital plot of the pre-battle reactive
 * approach phase (default 6,850 km -> T+0 tactical handoff), including:
 *   - Reconstructed or recorded task-group trajectories (Main + Flank wings)
 *   - Luminous torch-burn segments vs coast arcs, turn waypoints & burn labels
 *   - Animated playhead scrubbing (0 -> handoff_time_s) with active torch cones,
 *     radiator posture indicators, live fleet separation and closing speed
 *   - Orbital Relay Objective capture zone (e.g. 250 km radius) and handoff ring
 *   - Turn-by-turn admiral orders, radiator switches, and tactical rationales
 *
 * Pure helpers (`reconstructApproachTracks`, `sampleTrackAt`, `computeRelayScoreAt`)
 * are exported for deterministic unit testing and live HUD integration.
 */

const G_STANDARD = 9.81;

// Only for old approach recordings that do not carry `ship_point_costs`: the prices of
// that time. Today's come from the recording (src/llm/fleet_draft.py).
export const SHIP_POINT_COSTS = {
  frigate: 7,
  destroyer: 18,
  battlecruiser: 25,
  corvette: 27,
  cruiser: 29,
  battleship: 43,
  dreadnought: 55,
  dreadnought_siege: 56,
  cruiser_torpedo: 121,
};

// Only for recordings without `group_tracks`, whose engine had port and
// starboard the other way round (src/llm/orbital_approach.py, 2026-12-24).
const DIRECTION_PRESETS_ALPHA = {
  coast: [0, 0, 0],
  prograde: [1, 0, 0],
  retrograde: [-1, 0, 0],
  port: [0, -1, 0],
  starboard: [0, 1, 0],
  dorsal: [0, 0, 1],
  ventral: [0, 0, -1],
  oblique_port: [0.70710678, -0.70710678, 0],
  oblique_starboard: [0.70710678, 0.70710678, 0],
  retro_port: [-0.70710678, -0.70710678, 0],
  retro_starboard: [-0.70710678, 0.70710678, 0],
};

/**
 * Resolve a named scenario-frame direction preset or [x, y, z] triple into a
 * normalized direction vector, as the recording's own engine flew it.
 */
export function resolveDirectionPreset(direction, faction) {
  const sign = faction === 'alpha' ? 1 : -1;
  if (Array.isArray(direction) && direction.length === 3) {
    const [x, y, z] = direction.map(Number);
    const m = Math.hypot(x, y, z);
    return m > 1e-6 ? [x / m, y / m, z / m] : [0, 0, 0];
  }
  if (typeof direction === 'string' && direction.trim().startsWith('[')) {
    try {
      const parsed = JSON.parse(direction);
      if (Array.isArray(parsed) && parsed.length === 3) {
        return resolveDirectionPreset(parsed, faction);
      }
    } catch { /* fall through to named lookup */ }
  }
  const key = String(direction || 'coast').trim().toLowerCase().replace(/[-\s]+/g, '_');
  const raw = DIRECTION_PRESETS_ALPHA[key];
  if (!raw) return [0, 0, 0];
  const vx = (raw[0] * sign) || 0;
  const vy = (raw[1] * sign) || 0;
  const vz = raw[2] || 0;
  const m = Math.hypot(vx, vy, vz);
  return m > 1e-6 ? [(vx / m) || 0, (vy / m) || 0, (vz / m) || 0] : [0, 0, 0];
}

function normalizeRadMode(mode) {
  const m = String(mode || 'extended').toLowerCase();
  if (m === 'half' || m === 'partial') return 'partial';
  if (m === 'retracted' || m === 'ret') return 'retracted';
  if (m === 'auto') return 'auto';
  return 'extended';
}

function shortDirectionLabel(dir) {
  const s = String(dir || 'coast').toUpperCase().replace(/_/g, ' ');
  return s
    .replace('OBLIQUE STARBOARD', 'OBL-STBD')
    .replace('OBLIQUE PORT', 'OBL-PORT')
    .replace('RETRO STARBOARD', 'RET-STBD')
    .replace('RETRO PORT', 'RET-PORT')
    .replace('STARBOARD', 'STBD')
    .replace('RETROGRADE', 'RETRO')
    .replace('PROGRADE', 'PRO');
}

function shortRadLabel(mode) {
  const m = normalizeRadMode(mode);
  if (m === 'partial') return 'HALF';
  if (m === 'retracted') return 'RET';
  if (m === 'auto') return 'AUTO';
  return 'EXT';
}

/**
 * Reconstruct (or normalize recorded) per-group approach trajectories from
 * `provenance.approach_phase`. Works both on newly recorded battles with
 * `group_tracks` and on existing recordings that only stored `turns` orders.
 */
export function reconstructApproachTracks(approachPhase, stepS = 5) {
  if (!approachPhase) return null;

  const initialSepKm = Number(approachPhase.initial_separation_km ?? 6850);
  const nominalCloseKps = Number(approachPhase.nominal_closing_kps ?? 7.0);
  const handoffTimeS = Number(approachPhase.handoff_time_s ?? 0);
  const turns = Array.isArray(approachPhase.turns) ? approachPhase.turns : [];

  const groupMeta = [];
  for (const faction of ['alpha', 'beta']) {
    const groupsObj = approachPhase[`${faction}_groups`] || { main: [] };
    for (const [gid, members] of Object.entries(groupsObj)) {
      if (!Array.isArray(members) || members.length === 0) continue;
      groupMeta.push({
        key: `${faction}:${gid}`,
        faction,
        groupId: gid,
        label: `${faction.toUpperCase()} ${gid.toUpperCase()}`,
        members,
      });
    }
  }

  // If the recording already includes sampled group_tracks, normalize them.
  const recorded = approachPhase.group_tracks;
  const tracks = {};

  if (recorded && typeof recorded === 'object' && Object.keys(recorded).length > 0) {
    for (const gm of groupMeta) {
      const rawPts = recorded[gm.key];
      if (!Array.isArray(rawPts) || rawPts.length === 0) continue;
      tracks[gm.key] = {
        ...gm,
        points: rawPts.map(pt => ({
          t: Number(pt.t ?? 0),
          x: Number(pt.pos_km?.[0] ?? pt.x ?? 0),
          y: Number(pt.pos_km?.[1] ?? pt.y ?? 0),
          z: Number(pt.pos_km?.[2] ?? pt.z ?? 0),
          vx: Number(pt.vel_kps?.[0] ?? pt.vx ?? 0),
          vy: Number(pt.vel_kps?.[1] ?? pt.vy ?? 0),
          vz: Number(pt.vel_kps?.[2] ?? pt.vz ?? 0),
          burning: Boolean(pt.burning),
          accelG: Number(pt.accel_g ?? pt.accelG ?? 0),
          dirX: Number(pt.dir?.[0] ?? pt.dirX ?? 0),
          dirY: Number(pt.dir?.[1] ?? pt.dirY ?? 0),
          radMode: normalizeRadMode(pt.rad_mode ?? (pt.rad_ext != null ? (pt.rad_ext > 0.75 ? 'extended' : pt.rad_ext > 0.2 ? 'partial' : 'retracted') : 'extended')),
          heatPct: pt.avg_heat_pct != null ? Number(pt.avg_heat_pct) : null,
          turn: Number(pt.turn ?? 1),
        })),
      };
    }
  }

  // Deterministic physics reconstruction for any group without recorded samples
  const halfSepKm = initialSepKm * 0.5;
  const halfCloseKps = nominalCloseKps * 0.5;
  const dt = Math.max(1, Number(stepS) || 5);

  for (const gm of groupMeta) {
    if (tracks[gm.key]) continue;
    const sign = gm.faction === 'alpha' ? -1 : 1;
    let x = sign * halfSepKm;
    let y = 0;
    let z = 0;
    let vx = -sign * halfCloseKps;
    let vy = 0;
    let vz = 0;
    let radMode = 'extended';

    const points = [{
      t: 0, x, y, z, vx, vy, vz,
      burning: false, accelG: 0, dirX: -sign, dirY: 0,
      radMode, heatPct: null, turn: 1,
    }];

    let simT = 0;
    for (const turnRec of turns) {
      const turnNum = Number(turnRec.turn ?? 1);
      const startS = Number(turnRec.start_s ?? simT);
      const endS = Math.min(
        handoffTimeS > 0 ? handoffTimeS : Infinity,
        Number(turnRec.end_s ?? (startS + Number(approachPhase.turn_duration_s ?? 300)))
      );
      if (endS <= startS) continue;

      const ordersMap = gm.faction === 'alpha' ? turnRec.alpha_orders : turnRec.beta_orders;
      const order = ordersMap?.[gm.groupId] || Object.values(ordersMap || {})[0] || {};
      const appliedG = Number(order.applied_g ?? 0);
      const burnS = Number(order.burn_s ?? 0);
      const dir = resolveDirectionPreset(order.direction_label ?? order.direction ?? 'coast', gm.faction);
      const accelKps2 = (appliedG * G_STANDARD) / 1000.0;
      radMode = normalizeRadMode(order.radiator_mode);
      const swAt = order.switch_at_s != null ? Number(order.switch_at_s) : null;
      const swTo = order.switch_to ? normalizeRadMode(order.switch_to) : null;

      let localT = 0;
      const dur = endS - startS;
      while (localT < dur - 1e-6) {
        // Land cleanly on burn cutoff, switch_at_s, or turn end
        let step = Math.min(dt, dur - localT);
        if (burnS > localT && burnS < localT + step) step = burnS - localT;
        if (swAt !== null && swAt > localT && swAt < localT + step) step = swAt - localT;
        step = Math.max(1e-3, step);

        if (swAt !== null && swTo && localT >= swAt - 1e-6) {
          radMode = swTo;
        }
        const burning = appliedG > 0 && localT < burnS - 1e-6;
        if (burning) {
          const dvx = dir[0] * accelKps2 * step;
          const dvy = dir[1] * accelKps2 * step;
          const dvz = dir[2] * accelKps2 * step;
          x += vx * step + 0.5 * dvx * step;
          y += vy * step + 0.5 * dvy * step;
          z += vz * step + 0.5 * dvz * step;
          vx += dvx;
          vy += dvy;
          vz += dvz;
        } else {
          x += vx * step;
          y += vy * step;
          z += vz * step;
        }
        localT += step;
        simT = startS + localT;
        if (swAt !== null && swTo && localT >= swAt - 1e-6) {
          radMode = swTo;
        }
        points.push({
          t: Number(simT.toFixed(2)),
          x, y, z, vx, vy, vz,
          burning,
          accelG: burning ? appliedG : 0,
          dirX: burning ? dir[0] : (Math.hypot(vx, vy) > 1e-6 ? vx / Math.hypot(vx, vy) : -sign),
          dirY: burning ? dir[1] : (Math.hypot(vx, vy) > 1e-6 ? vy / Math.hypot(vx, vy) : 0),
          radMode,
          heatPct: null,
          turn: turnNum,
        });
      }
      if (handoffTimeS > 0 && simT >= handoffTimeS - 1e-3) break;
    }

    tracks[gm.key] = { ...gm, points };
  }

  // Compute spatial bounds across all tracks + objective + handoff ships
  let minX = -250, maxX = 250, minY = -250, maxY = 250;
  const obj = approachPhase.objective || {};
  const objPos = obj.position_km || [0, 0, 0];
  const objRad = Number(obj.radius_km ?? 250);
  minX = Math.min(minX, objPos[0] - objRad);
  maxX = Math.max(maxX, objPos[0] + objRad);
  minY = Math.min(minY, objPos[1] - objRad);
  maxY = Math.max(maxY, objPos[1] + objRad);

  for (const tr of Object.values(tracks)) {
    for (const p of tr.points) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
  }

  const handoffShips = approachPhase.handoff_ships || {};
  for (const hs of Object.values(handoffShips)) {
    if (Array.isArray(hs.position_km)) {
      const [hx, hy] = hs.position_km;
      if (hx < minX) minX = hx;
      if (hx > maxX) maxX = hx;
      if (hy < minY) minY = hy;
      if (hy > maxY) maxY = hy;
    }
  }

  const durationS = handoffTimeS > 0
    ? handoffTimeS
    : Math.max(1, ...Object.values(tracks).map(tr => tr.points[tr.points.length - 1]?.t ?? 0));

  return {
    durationS,
    tracks,
    groupOrder: groupMeta.map(g => g.key),
    bounds: { minX, maxX, minY, maxY },
    objective: {
      name: obj.name || 'Orbital Relay',
      positionKm: [Number(objPos[0] || 0), Number(objPos[1] || 0), Number(objPos[2] || 0)],
      velocityKps: Array.isArray(obj.velocity_kps) ? obj.velocity_kps.map(Number) : [0, 0, 0],
      radiusKm: objRad,
      scoringWindowS: Number(obj.scoring_window_s ?? 180),
      attackerFaction: obj.attacker_faction || 'alpha',
      holdSpeedKps: obj.hold_speed_kps ?? null,
    },
  };
}

/**
 * Sample a reconstructed track at arbitrary time `t` (linear position/velocity,
 * step burn/radiator state).
 */
export function sampleTrackAt(points, t) {
  if (!Array.isArray(points) || points.length === 0) return null;
  if (t <= points[0].t) return points[0];
  const last = points[points.length - 1];
  if (t >= last.t) return last;

  let lo = 0;
  let hi = points.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (points[mid].t <= t) lo = mid;
    else hi = mid;
  }
  const a = points[lo];
  const b = points[hi];
  const span = Math.max(1e-6, b.t - a.t);
  const f = Math.max(0, Math.min(1, (t - a.t) / span));
  return {
    t,
    x: a.x + (b.x - a.x) * f,
    y: a.y + (b.y - a.y) * f,
    z: a.z + (b.z - a.z) * f,
    vx: a.vx + (b.vx - a.vx) * f,
    vy: a.vy + (b.vy - a.vy) * f,
    vz: a.vz + (b.vz - a.vz) * f,
    burning: b.burning,
    accelG: b.accelG,
    dirX: b.dirX,
    dirY: b.dirY,
    radMode: a.radMode,
    heatPct: a.heatPct != null && b.heatPct != null ? a.heatPct + (b.heatPct - a.heatPct) * f : (b.heatPct ?? a.heatPct),
    turn: b.turn,
  };
}

/**
 * Compute live Orbital Relay Objective status and accumulated operational
 * draft-point-seconds at tactical playback time `currentTime` (scrub-exact).
 */
export function computeRelayScoreAt(simTrace, shipsMeta, approachPhase, currentTime, objectiveResult = null) {
  const obj = approachPhase?.objective || objectiveResult?.objective;
  if (!obj) return null;

  const handoffTimeS = Number(approachPhase?.handoff_time_s ?? 0);
  const missionDeadlineS = Number(
    objectiveResult?.mission_deadline_s ??
    approachPhase?.mission_deadline_s ??
    (handoffTimeS + Number(approachPhase?.remaining_mission_time_s ?? 900))
  );
  const scoringWindowS = Number(obj.scoring_window_s ?? 180);
  const windowStartMissionS = Math.max(0, missionDeadlineS - scoringWindowS);
  const windowStartBattleS = Math.max(0, windowStartMissionS - handoffTimeS);
  const missionTimeS = handoffTimeS + Math.max(0, currentTime);
  const closed = missionTimeS >= missionDeadlineS;
  const inWindow = !closed && missionTimeS >= windowStartMissionS;
  const secondsToWindow = Math.max(0, windowStartMissionS - missionTimeS);
  const secondsRemaining = Math.max(0, missionDeadlineS - missionTimeS);

  const pos0 = obj.position_km || [0, 0, 0];
  const vel = obj.velocity_kps || [0, 0, 0];
  const radiusM = Number(obj.radius_km ?? 250) * 1000;
  const centre = t => [0, 1, 2].map(i => Number(pos0[i] || 0) + Number(vel[i] || 0) * t);
  const costs = approachPhase?.ship_point_costs || SHIP_POINT_COSTS;
  // Faster than this relative to the relay is a fly-by and scores nothing.
  // Older recordings have no limit.
  const holdMps = obj.hold_speed_kps == null ? Infinity : Number(obj.hold_speed_kps) * 1000;
  const presence = (frame, missionT) => {
    const [x, y, z] = centre(missionT);
    const inside = { alpha: 0, beta: 0, alphaCount: 0, betaCount: 0 };
    for (const [id, ship] of Object.entries(frame?.ships || {})) {
      if (!ship || ship.destroyed || ship.dying || ship.surrendered) continue;
      const p = ship.position || ship.pos;
      if (!p || Math.hypot(p[0] - x * 1000, p[1] - y * 1000, p[2] - z * 1000) > radiusM) continue;
      const v = ship.velocity || ship.vel;
      if (v && Math.hypot(...[0, 1, 2].map(i => v[i] - Number(vel[i] || 0) * 1000)) > holdMps) continue;
      const side = shipsMeta?.[id]?.faction || ship.faction || id.split('_')[0];
      if (side !== 'alpha' && side !== 'beta') continue;
      const type = shipsMeta?.[id]?.type || ship.ship_type;
      inside[side] += costs[type] ?? 20;
      inside[side + 'Count']++;
    }
    return inside;
  };

  // Read only completed ticks. A fractional seek must never credit the next
  // frame's arrivals or reveal a future surrender. New traces carry the
  // simulation totals so a seek needs one binary search and one fleet scan.
  const trace = Array.isArray(simTrace) ? simTrace : [];
  const timeAt = i => Number(trace[i].t ?? trace[i].timestamp ?? 0);
  let lo = -1, hi = trace.length;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (timeAt(mid) <= currentTime) lo = mid;
    else hi = mid;
  }
  const last = trace[lo];
  const inside = presence(last, lo < 0 ? missionTimeS : handoffTimeS + timeAt(lo));
  let [alphaPointSeconds, betaPointSeconds] = last?.relay_pt_s || [0, 0];
  if (!last?.relay_pt_s && missionTimeS >= windowStartMissionS) {
    // Older recordings only have positions. Walk back through the window
    // and integrate the same end-of-tick samples as the engine.
    for (let i = lo; i > 0 && timeAt(i) > windowStartBattleS; i--) {
      const dt = Math.min(timeAt(i), missionDeadlineS - handoffTimeS)
        - Math.max(timeAt(i - 1), windowStartBattleS);
      if (dt <= 0) continue;
      const points = presence(trace[i], handoffTimeS + timeAt(i));
      alphaPointSeconds += points.alpha * dt;
      betaPointSeconds += points.beta * dt;
    }
  }
  // Old sims sometimes credited a whole extra tick. Preserve the verdict
  // they actually recorded at the deadline, never in the approach preview.
  if (closed && !last?.relay_pt_s && objectiveResult) {
    alphaPointSeconds = objectiveResult.alpha_point_seconds ?? alphaPointSeconds;
    betaPointSeconds = objectiveResult.beta_point_seconds ?? betaPointSeconds;
  }
  const defender = obj.attacker_faction === 'beta' ? 'alpha' : 'beta';
  const leader = alphaPointSeconds === betaPointSeconds ? 'tied'
    : alphaPointSeconds > betaPointSeconds ? 'alpha' : 'beta';

  return {
    name: obj.name || 'Orbital Relay',
    radiusKm: Number(obj.radius_km ?? 250),
    positionAtKm: centre(missionTimeS),
    closed,
    defender,
    windowProgress: scoringWindowS > 0 ? Math.max(0, 1 - secondsRemaining / scoringWindowS) : 0,
    missionTimeS,
    missionDeadlineS,
    windowStartMissionS,
    windowStartBattleS,
    inWindow,
    secondsToWindow,
    secondsRemaining,
    alphaPointSeconds,
    betaPointSeconds,
    alphaInsidePts: inside.alpha,
    betaInsidePts: inside.beta,
    alphaInsideCount: inside.alphaCount,
    betaInsideCount: inside.betaCount,
    leader,
    finalResult: closed ? objectiveResult : null,
  };
}

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function formatSec(s) {
  const sec = Math.max(0, Math.round(Number(s) || 0));
  const m = Math.floor(sec / 60);
  const r = sec % 60;
  return `${m}:${String(r).padStart(2, '0')}`;
}

export class ApproachView {
  constructor({ overlay, onEnterBattle = null, onOpenChange = null } = {}) {
    this.overlay = overlay;
    this.onEnterBattle = onEnterBattle;
    this.onOpenChange = onOpenChange;

    this.approachPhase = null;
    this.objectiveResult = null;
    this.model = null;
    this.open = false;

    this.currentTime = 0;
    this.playing = false;
    this.autoEnterBattle = false;
    this.speed = 30;
    this._rafId = null;
    this._lastTs = 0;
    this._activeTurnCard = -1;

    this.els = {};
    this._cacheElements();
    this._bindEvents();
  }

  _cacheElements() {
    if (!this.overlay) return;
    const q = (sel) => this.overlay.querySelector(sel);
    this.els = {
      canvas: q('#approachCanvas'),
      closeBtn: q('#approachCloseBtn'),
      enterBattleBtn: q('#approachEnterBattleBtn'),
      playBtn: q('#approachPlayBtn'),
      resetBtn: q('#approachResetBtn'),
      scrubber: q('#approachScrubber'),
      timeReadout: q('#approachTimeReadout'),
      speedGroup: q('#approachSpeedGroup'),
      turnJumps: q('#approachTurnJumps'),
      statsBar: q('#approachStatsBar'),
      turnsList: q('#approachTurnsList'),
      handoffSummary: q('#approachHandoffSummary'),
    };
  }

  _bindEvents() {
    if (!this.overlay) return;
    this.els.closeBtn?.addEventListener('click', () => this.setOpen(false));
    this.els.enterBattleBtn?.addEventListener('click', () => this.enterBattle());
    // Backdrop click closes modal
    this.overlay.addEventListener('click', (e) => {
      if (e.target === this.overlay) this.setOpen(false);
    });
    this.els.playBtn?.addEventListener('click', () => this.togglePlay());
    this.els.resetBtn?.addEventListener('click', () => {
      this.pause();
      this.seek(0);
    });
    this.els.scrubber?.addEventListener('input', (e) => {
      this.pause();
      const frac = Number(e.target.value) / 1000;
      if (this.model) this.seek(frac * this.model.durationS);
    });
    this.els.speedGroup?.addEventListener('click', (e) => {
      const btn = e.target.closest?.('button[data-speed]');
      if (!btn) return;
      this.speed = Number(btn.dataset.speed) || 30;
      for (const b of this.els.speedGroup.querySelectorAll('button[data-speed]')) {
        b.classList.toggle('active', b === btn);
      }
    });
    this._onResize = () => { if (this.open) this.draw(); };
    window.addEventListener('resize', this._onResize);
  }

  /** Load approach_phase & objective_result from the active recording provenance. */
  setData(approachPhase, objectiveResult = null, shipsMeta = null) {
    this.pause();
    this.plot = null;
    this.approachPhase = approachPhase || null;
    this.objectiveResult = objectiveResult || null;
    this.shipsMeta = shipsMeta || {};
    this.model = approachPhase ? reconstructApproachTracks(approachPhase) : null;
    this.currentTime = this.model ? this.model.durationS : 0;
    this._activeTurnCard = -1;

    if (!this.model) {
      this.setOpen(false);
      return false;
    }
    this._renderSidebar();
    this._syncControls();
    if (this.open) this.draw();
    return true;
  }

  hasData() {
    return !!this.model;
  }

  /** One continuous replay from the first approach turn through battle.
   * Reopening the plot later is still a manual inspection. */
  startSequence() {
    if (!this.model) return;
    this.currentTime = 0;
    this.autoEnterBattle = true;
    this.setOpen(true);
    this.play();
  }

  enterBattle() {
    this.setOpen(false);
    this.onEnterBattle?.();
  }

  setOpen(open) {
    const next = Boolean(open && this.model);
    if (this.open === next) return;
    this.open = next;
    if (!next) this.plot = null;
    this.overlay?.classList.toggle('hidden', !next);
    // Keep tab navigation in the plot while the underlying battle is paused.
    for (const el of this.overlay?.parentElement?.children || []) {
      if (el !== this.overlay) el.inert = next;
    }
    if (next) {
      this.previousFocus = this.overlay?.ownerDocument?.activeElement;
      this.overlay?.focus();
      this._syncControls();
      this.draw();
    } else {
      this.autoEnterBattle = false;
      this.pause();
      this.previousFocus?.focus?.();
    }
    this.onOpenChange?.(next);
  }

  toggle() {
    this.setOpen(!this.open);
  }

  play() {
    if (!this.model) return;
    if (this.currentTime >= this.model.durationS - 0.5) {
      this.currentTime = 0;
    }
    this.playing = true;
    this._lastTs = performance.now();
    this._syncControls();
    this._startLoop();
  }

  pause() {
    this.playing = false;
    this._stopLoop();
    this._syncControls();
  }

  togglePlay() {
    if (this.playing) this.pause();
    else this.play();
  }

  seek(t) {
    if (!this.model) return;
    this.currentTime = Math.max(0, Math.min(this.model.durationS, Number(t) || 0));
    this._syncControls();
    this.draw();
  }

  _startLoop() {
    if (this._rafId != null) return;
    this._lastTs = performance.now();
    const tick = (ts) => {
      if (!this.open) {
        this._rafId = null;
        return;
      }
      const dt = Math.min(0.1, (ts - this._lastTs) / 1000);
      this._lastTs = ts;
      if (this.playing && this.model) {
        this.currentTime += dt * this.speed;
        if (this.currentTime >= this.model.durationS) {
          this.currentTime = this.model.durationS;
          this.playing = false;
          if (this.autoEnterBattle) {
            this.enterBattle();
            return;
          }
        }
        this._syncControls();
      }
      this.draw();
      this._rafId = this.playing ? requestAnimationFrame(tick) : null;
    };
    this._rafId = requestAnimationFrame(tick);
  }

  _stopLoop() {
    if (this._rafId != null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
  }

  _syncControls() {
    if (!this.model) return;
    const dur = Math.max(1, this.model.durationS);
    if (this.els.scrubber) {
      this.els.scrubber.value = String(Math.round((this.currentTime / dur) * 1000));
      this.els.scrubber.style.setProperty('--progress', (this.currentTime / dur * 100) + '%');
    }
    if (this.els.playBtn) {
      this.els.playBtn.textContent = this.playing ? '❚❚ PAUSE' : '▶ PLAY';
      this.els.playBtn.classList.toggle('active', this.playing);
    }
    if (this.els.timeReadout) {
      const tMinus = Math.max(0, Math.round(dur - this.currentTime));
      this.els.timeReadout.textContent = tMinus > 0
        ? `T-${formatSec(tMinus)} (${Math.round(this.currentTime)}s / ${Math.round(dur)}s)`
        : `T+0 HANDOFF (${Math.round(dur)}s)`;
    }
    // Highlight active turn card
    const turns = this.approachPhase?.turns || [];
    let activeIdx = turns.length - 1;
    for (let i = 0; i < turns.length; i++) {
      const s = Number(turns[i].start_s ?? 0);
      const e = Number(turns[i].end_s ?? dur);
      if (this.currentTime >= s && this.currentTime < e) {
        activeIdx = i;
        break;
      }
    }
    const jump = this.currentTime >= dur ? turns.length : activeIdx;
    if (this.els.turnJumps) {
      [...this.els.turnJumps.children].forEach((btn, i) => btn.classList.toggle('active', i === jump));
    }
    if (activeIdx !== this._activeTurnCard && this.els.turnsList) {
      this._activeTurnCard = activeIdx;
      const cards = this.els.turnsList.querySelectorAll('.approach-turn-card');
      cards.forEach((c, idx) => c.classList.toggle('active', idx === activeIdx));
      if (this.open) {
        cards[activeIdx]?.scrollIntoView({ block: 'start' });
      }
    }
  }

  _renderSidebar() {
    const ap = this.approachPhase;
    if (!ap || !this.model) return;

    // Header stats chips
    if (this.els.statsBar) {
      const reason = String(ap.handoff_reason || 'handoff').replace(/_/g, ' ').toUpperCase();
      const mainEta = Number(ap.main_body_eta_s ?? 0);
      const chips = [
        `START ${Math.round(ap.initial_separation_km ?? 6850).toLocaleString()} KM`,
        `HANDOFF ${Math.round(ap.handoff_range_km ?? 0)} KM`,
        `V-CLOSE ${Number(ap.closing_speed_at_handoff_kps ?? 0).toFixed(1)} KM/S`,
        `TRIGGER ${reason}`,
        mainEta > 1 ? `MAIN ETA +${Math.round(mainEta)}S` : `DURATION ${Math.round(this.model.durationS)}S`,
      ];
      this.els.statsBar.innerHTML = chips.map(c => `<span class="approach-chip">${escapeHtml(c)}</span>`).join('');
    }

    // Turn jump buttons
    const turns = ap.turns || [];
    if (this.els.turnJumps) {
      const btns = turns.map((tr) =>
        `<button type="button" class="approach-jump-btn" data-seek="${Number(tr.start_s ?? 0)}">T${escapeHtml(tr.turn)}</button>`
      );
      btns.push(`<button type="button" class="approach-jump-btn handoff" data-seek="${this.model.durationS}">T+0</button>`);
      this.els.turnJumps.innerHTML = btns.join('');
      this.els.turnJumps.onclick = (e) => {
        const btn = e.target.closest?.('button[data-seek]');
        if (!btn) return;
        this.pause();
        this.seek(Number(btn.dataset.seek));
      };
    }

    // Turn-by-turn Admiral Orders cards
    if (this.els.turnsList) {
      const renderOrders = (ordersObj, faction) => {
        const entries = Object.entries(ordersObj || {});
        if (entries.length === 0) return '<div class="approach-order-empty">No orders</div>';
        return entries.map(([gid, o]) => {
          const burnStr = Number(o.applied_g ?? 0) > 0
            ? `${Number(o.applied_g).toFixed(2)}g ${shortDirectionLabel(o.direction_label)} · ${Math.round(o.burn_s ?? 0)}s`
            : 'COAST (0g)';
          const radBase = shortRadLabel(o.radiator_mode);
          const radStr = o.switch_at_s != null && o.switch_to
            ? `${radBase} → ${shortRadLabel(o.switch_to)} @ ${Math.round(o.switch_at_s)}s`
            : radBase;
          const rat = o.rationale ? `<div class="approach-rationale">${escapeHtml(o.rationale)}</div>` : '';
          return `
            <div class="approach-order ${faction}">
              <div class="approach-order-top">
                <span class="approach-group-tag">${escapeHtml(gid.toUpperCase())}</span>
                <span class="approach-burn-tag">${escapeHtml(burnStr)}</span>
                <span class="approach-rad-tag">RAD ${escapeHtml(radStr)}</span>
              </div>
              ${rat}
            </div>`;
        }).join('');
      };

      this.els.turnsList.innerHTML = turns.map((tr) => {
        const aNotes = tr.alpha_notes ? `<div class="approach-notes alpha"><b>ALPHA:</b> ${escapeHtml(tr.alpha_notes)}</div>` : '';
        const bNotes = tr.beta_notes ? `<div class="approach-notes beta"><b>BETA:</b> ${escapeHtml(tr.beta_notes)}</div>` : '';
        const trig = tr.handoff_triggered ? `<span class="approach-trigger-pill">HANDOFF TRIGGERED</span>` : '';
        return `
          <div class="approach-turn-card" data-start="${Number(tr.start_s ?? 0)}">
            <div class="approach-turn-hdr">
              <span>TURN ${escapeHtml(tr.turn)} · ${Math.round(tr.start_s ?? 0)}s → ${Math.round(tr.end_s ?? 0)}s</span>
              ${trig}
            </div>
            <div class="approach-turn-grid">
              <div class="approach-faction-col alpha">
                <div class="approach-col-hdr">ALPHA ORDERS${tr.alpha_autopilot ? ' · AUTOPILOT' : ''}</div>
                ${renderOrders(tr.alpha_orders, 'alpha')}
              </div>
              <div class="approach-faction-col beta">
                <div class="approach-col-hdr">BETA ORDERS${tr.beta_autopilot ? ' · AUTOPILOT' : ''}</div>
                ${renderOrders(tr.beta_orders, 'beta')}
              </div>
            </div>
            ${aNotes}${bNotes}
          </div>`;
      }).join('');

      this.els.turnsList.onclick = (e) => {
        const card = e.target.closest?.('.approach-turn-card');
        if (!card) return;
        this.pause();
        this.seek(Number(card.dataset.start));
      };
    }

    // Handoff Ship Thermal/Delta-V & Objective Summary
    if (this.els.handoffSummary) {
      const hShips = Object.entries(ap.handoff_ships || {});
      const defender = this.model.objective.attackerFaction === 'alpha' ? 'Beta' : 'Alpha';
      const objBanner = `<div class="approach-relay-result">
            <span class="relay-icon">◎</span>
            <div>
              <div class="relay-title">${escapeHtml(this.model.objective.name)} (${Math.round(this.model.objective.radiusKm)} km zone)</div>
              <div class="relay-sub">Final ${Math.round(this.model.objective.scoringWindowS)}s${this.model.objective.holdSpeedKps == null ? '' : ` below ${this.model.objective.holdSpeedKps} km/s`} · Most draft-point-seconds wins · ${defender} holds a tie</div>
            </div>
          </div>`;

      const rows = hShips.map(([sid, s]) => {
        const fac = sid.startsWith('alpha') ? 'alpha' : 'beta';
        const radPct = Math.round((Number(s.radiator_extension ?? 0)) * 100);
        const heatPct = Number(s.heat_pct ?? 0).toFixed(1);
        const dv = Number(s.delta_v_used_kps ?? 0).toFixed(2);
        return `
          <tr class="${fac}">
            <td>${escapeHtml(sid)}</td>
            <td>${escapeHtml(String(s.group_id || 'main').toUpperCase())}</td>
            <td>${heatPct}%</td>
            <td>${radPct}%</td>
            <td>${dv} km/s</td>
          </tr>`;
      }).join('');

      this.els.handoffSummary.innerHTML = `
        ${objBanner}
        <div class="approach-handoff-title">T+0 HANDOFF SHIP STATES</div>
        <table class="approach-handoff-table">
          <thead><tr><th>SHIP</th><th>GRP</th><th>HEAT</th><th>RAD</th><th>ΔV</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      `;
    }
  }

  /** Draw the high-DPI 2D orbital tactical map at `this.currentTime`. */
  draw() {
    if (!this.els.canvas || !this.model) return;
    const rect = this.els.canvas.getBoundingClientRect();
    if (rect.width < 50 || rect.height < 50) return;
    const groups = [];
    for (const id of this.model.groupOrder) {
      const track = this.model.tracks[id];
      const cur = sampleTrackAt(track.points, this.currentTime);
      if (!cur) continue;
      const turns = [];
      for (const turn of this.approachPhase.turns || []) {
        const t = Number(turn.start_s || 0);
        if (t > this.currentTime + 0.5) continue;
        const p = sampleTrackAt(track.points, t);
        if (p) turns.push({ x: p.x, y: p.y, number: turn.turn });
      }
      const drive = cur.burning ? ' · ' + cur.accelG.toFixed(1) + 'g' : '';
      groups.push({
        track, cur, turns, alpha: track.faction === 'alpha', main: track.groupId === 'main',
        flank: track.groupId === 'flank', label: track.label + ' · ' + shortRadLabel(cur.radMode) + drive
      });
    }
    this.plot ??= new ApproachPlot();
    this.plot.draw(this.els.canvas, rect, this.model, this.approachPhase, this.currentTime, groups);
  }

  dispose() {
    this._stopLoop();
    if (this._onResize) window.removeEventListener('resize', this._onResize);
  }
}

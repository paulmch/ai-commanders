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
 * normalized direction vector (matching src/llm/orbital_approach.py).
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
  const presence = (frame, missionT) => {
    const [x, y, z] = centre(missionT);
    const inside = { alpha: 0, beta: 0, alphaCount: 0, betaCount: 0 };
    for (const [id, ship] of Object.entries(frame?.ships || {})) {
      if (!ship || ship.destroyed || ship.dying || ship.surrendered) continue;
      const p = ship.position || ship.pos;
      if (!p || Math.hypot(p[0] - x * 1000, p[1] - y * 1000, p[2] - z * 1000) > radiusM) continue;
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
    if (activeIdx !== this._activeTurnCard && this.els.turnsList) {
      this._activeTurnCard = activeIdx;
      const cards = this.els.turnsList.querySelectorAll('.approach-turn-card');
      cards.forEach((c, idx) => c.classList.toggle('active', idx === activeIdx));
      if (this.autoEnterBattle && this.playing) {
        cards[activeIdx]?.scrollIntoView({ block: 'nearest' });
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
        `<button type="button" class="approach-jump-btn" data-seek="${Number(tr.start_s ?? 0)}">T${tr.turn}</button>`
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
              <span>TURN ${tr.turn} · ${Math.round(tr.start_s ?? 0)}s → ${Math.round(tr.end_s ?? 0)}s</span>
              ${trig}
            </div>
            <div class="approach-turn-grid">
              <div class="approach-faction-col alpha">
                <div class="approach-col-hdr">ALPHA ORDERS</div>
                ${renderOrders(tr.alpha_orders, 'alpha')}
              </div>
              <div class="approach-faction-col beta">
                <div class="approach-col-hdr">BETA ORDERS</div>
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
              <div class="relay-sub">Final ${Math.round(this.model.objective.scoringWindowS)}s · Most draft-point-seconds wins · ${defender} holds a tie</div>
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
    const canvas = this.els.canvas;
    if (!canvas || !this.model) return;
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(320, Math.floor(rect.width || canvas.width || 720));
    const cssH = Math.max(240, Math.floor(rect.height || canvas.height || 460));
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr);
      canvas.height = Math.round(cssH * dpr);
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.save();
    ctx.scale(dpr, dpr);

    // Background deep-space tactical radial gradient
    const bg = ctx.createRadialGradient(cssW * 0.5, cssH * 0.5, 20, cssW * 0.5, cssH * 0.5, Math.max(cssW, cssH) * 0.72);
    bg.addColorStop(0, '#091826');
    bg.addColorStop(0.65, '#050d16');
    bg.addColorStop(1, '#030810');
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, cssW, cssH);

    // World-to-screen projection (isotropic km scale, padded)
    const padX = 56;
    const padY = 58;
    const b = this.model.bounds;
    const spanX = Math.max(1200, (b.maxX - b.minX) * 1.16);
    const spanY = Math.max(1000, (b.maxY - b.minY) * 1.38);
    const scale = Math.min((cssW - padX * 2) / spanX, (cssH - padY * 2) / spanY);
    const cxWorld = (b.minX + b.maxX) * 0.5;
    const cyWorld = (b.minY + b.maxY) * 0.5;
    const toX = (wx) => cssW * 0.5 + (wx - cxWorld) * scale;
    const toY = (wy) => cssH * 0.5 - (wy - cyWorld) * scale;

    // 1. Tactical km grid (1000 km major lines)
    const gridKm = spanX > 5000 ? 1000 : 500;
    ctx.strokeStyle = 'rgba(72, 145, 195, 0.11)';
    ctx.lineWidth = 1;
    const gxStart = Math.floor((cxWorld - cssW / (2 * scale)) / gridKm) * gridKm;
    const gxEnd = Math.ceil((cxWorld + cssW / (2 * scale)) / gridKm) * gridKm;
    const gyStart = Math.floor((cyWorld - cssH / (2 * scale)) / gridKm) * gridKm;
    const gyEnd = Math.ceil((cyWorld + cssH / (2 * scale)) / gridKm) * gridKm;

    ctx.beginPath();
    for (let gx = gxStart; gx <= gxEnd; gx += gridKm) {
      const sx = toX(gx);
      ctx.moveTo(sx, 0);
      ctx.lineTo(sx, cssH);
    }
    for (let gy = gyStart; gy <= gyEnd; gy += gridKm) {
      const sy = toY(gy);
      ctx.moveTo(0, sy);
      ctx.lineTo(cssW, sy);
    }
    ctx.stroke();

    // Principal axes through (0, 0)
    ctx.strokeStyle = 'rgba(100, 185, 235, 0.22)';
    ctx.setLineDash([4, 6]);
    ctx.beginPath();
    ctx.moveTo(0, toY(0));
    ctx.lineTo(cssW, toY(0));
    ctx.moveTo(toX(0), 0);
    ctx.lineTo(toX(0), cssH);
    ctx.stroke();
    ctx.setLineDash([]);

    // 2. Orbital Relay Objective capture zone
    const obj = this.model.objective;
    const ox = obj.positionKm[0] + obj.velocityKps[0] * this.currentTime;
    const oy = obj.positionKm[1] + obj.velocityKps[1] * this.currentTime;
    const osx = toX(ox);
    const osy = toY(oy);
    const objPx = Math.max(8, obj.radiusKm * scale);

    const relayGlow = ctx.createRadialGradient(osx, osy, 2, osx, osy, objPx * 1.4);
    relayGlow.addColorStop(0, 'rgba(255, 200, 75, 0.28)');
    relayGlow.addColorStop(0.7, 'rgba(255, 185, 55, 0.10)');
    relayGlow.addColorStop(1, 'rgba(255, 185, 55, 0)');
    ctx.fillStyle = relayGlow;
    ctx.beginPath();
    ctx.arc(osx, osy, objPx * 1.4, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = 'rgba(255, 204, 84, 0.78)';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    ctx.arc(osx, osy, objPx, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    // Relay beacon diamond
    ctx.fillStyle = '#ffd060';
    ctx.beginPath();
    ctx.moveTo(osx, osy - 5);
    ctx.lineTo(osx + 5, osy);
    ctx.lineTo(osx, osy + 5);
    ctx.lineTo(osx - 5, osy);
    ctx.closePath();
    ctx.fill();

    ctx.font = '600 10px "Share Tech Mono", monospace';
    ctx.fillStyle = 'rgba(255, 215, 110, 0.92)';
    ctx.textAlign = 'center';
    ctx.fillText(`${obj.name.toUpperCase()} (${Math.round(obj.radiusKm)} KM)`, osx, osy + objPx + 16);

    // 3. Speed-scaled handoff contact ring (drawn around center when near handoff)
    const handoffKm = Number(this.approachPhase?.handoff_range_km ?? 550);
    const handoffPx = handoffKm * 0.5 * scale;
    ctx.strokeStyle = 'rgba(130, 210, 255, 0.16)';
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 6]);
    ctx.beginPath();
    ctx.arc(osx, osy, handoffPx, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    // 4. Draw each task group's full preview path, active path (burn vs coast), and marker
    const curSamples = {};
    const turns = this.approachPhase?.turns || [];

    for (const key of this.model.groupOrder) {
      const tr = this.model.tracks[key];
      if (!tr || tr.points.length === 0) continue;
      const isAlpha = tr.faction === 'alpha';
      const primary = isAlpha ? '#39d5ff' : '#ff8a3c';
      const glow = isAlpha ? 'rgba(57, 213, 255, 0.35)' : 'rgba(255, 138, 60, 0.35)';
      const faint = isAlpha ? 'rgba(57, 213, 255, 0.22)' : 'rgba(255, 138, 60, 0.22)';

      // Full planned trajectory (faint dashed preview)
      ctx.strokeStyle = faint;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 4]);
      ctx.beginPath();
      tr.points.forEach((p, idx) => {
        const sx = toX(p.x);
        const sy = toY(p.y);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();
      ctx.setLineDash([]);

      // Active trajectory up to currentTime (thick glow on torch burn, crisp thin on coast)
      for (let i = 1; i < tr.points.length; i++) {
        const p0 = tr.points[i - 1];
        const p1 = tr.points[i];
        if (p0.t >= this.currentTime) break;
        const frac = p1.t > this.currentTime ? Math.max(0, (this.currentTime - p0.t) / Math.max(1e-6, p1.t - p0.t)) : 1;
        const ex = p0.x + (p1.x - p0.x) * frac;
        const ey = p0.y + (p1.y - p0.y) * frac;

        if (p1.burning) {
          ctx.strokeStyle = glow;
          ctx.lineWidth = 6;
          ctx.beginPath();
          ctx.moveTo(toX(p0.x), toY(p0.y));
          ctx.lineTo(toX(ex), toY(ey));
          ctx.stroke();

          ctx.strokeStyle = primary;
          ctx.lineWidth = 2.6;
          ctx.beginPath();
          ctx.moveTo(toX(p0.x), toY(p0.y));
          ctx.lineTo(toX(ex), toY(ey));
          ctx.stroke();
        } else {
          ctx.strokeStyle = primary;
          ctx.lineWidth = 1.25;
          ctx.globalAlpha = 0.72;
          ctx.beginPath();
          ctx.moveTo(toX(p0.x), toY(p0.y));
          ctx.lineTo(toX(ex), toY(ey));
          ctx.stroke();
          ctx.globalAlpha = 1;
        }
      }

      // Turn boundary waypoints (T1, T2, T3)
      for (const turnRec of turns) {
        const ts = Number(turnRec.start_s ?? 0);
        if (ts > this.currentTime + 0.5) continue;
        const wp = sampleTrackAt(tr.points, ts);
        if (!wp) continue;
        const wx = toX(wp.x);
        const wy = toY(wp.y);
        ctx.fillStyle = '#07131e';
        ctx.strokeStyle = primary;
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.arc(wx, wy, 3.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        ctx.font = '10px "Share Tech Mono", monospace';
        ctx.fillStyle = isAlpha ? 'rgba(130, 232, 255, 0.78)' : 'rgba(255, 185, 130, 0.78)';
        ctx.textAlign = 'center';
        const labelOffset = (tr.groupId === 'flank' ? 16 : -10) * (isAlpha ? 1 : -1);
        ctx.fillText(`T${turnRec.turn}`, wx, wy + labelOffset);
      }

      // Current animated group marker
      const cur = sampleTrackAt(tr.points, this.currentTime);
      if (!cur) continue;
      curSamples[key] = cur;
      const sx = toX(cur.x);
      const sy = toY(cur.y);

      // Velocity direction angle on screen (note Y is inverted)
      const heading = Math.atan2(-(cur.burning ? cur.dirY : cur.vy), (cur.burning ? cur.dirX : cur.vx));

      // Velocity leader ray (60 s coast preview)
      const predX = toX(cur.x + cur.vx * 60);
      const predY = toY(cur.y + cur.vy * 60);
      ctx.strokeStyle = isAlpha ? 'rgba(57, 213, 255, 0.42)' : 'rgba(255, 138, 60, 0.42)';
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(predX, predY);
      ctx.stroke();
      ctx.setLineDash([]);

      // Active torch plume flare behind chevron when burning
      if (cur.burning && cur.accelG > 0.01) {
        const plumeLen = 14 + Math.min(24, cur.accelG * 16);
        const bx = sx - Math.cos(heading) * plumeLen;
        const by = sy - Math.sin(heading) * plumeLen;
        const pGrad = ctx.createLinearGradient(sx, sy, bx, by);
        pGrad.addColorStop(0, '#ffffff');
        pGrad.addColorStop(0.35, isAlpha ? '#5ce6ff' : '#ffb86b');
        pGrad.addColorStop(1, 'rgba(255, 255, 255, 0)');
        ctx.strokeStyle = pGrad;
        ctx.lineWidth = 5;
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(bx, by);
        ctx.stroke();
        ctx.lineCap = 'butt';
      }

      // Chevron ship-group icon
      ctx.save();
      ctx.translate(sx, sy);
      ctx.rotate(heading);
      ctx.fillStyle = primary;
      ctx.strokeStyle = '#030a12';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(9, 0);
      ctx.lineTo(-6, -5.5);
      ctx.lineTo(-3, 0);
      ctx.lineTo(-6, 5.5);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.restore();

      // Group label + radiator posture badge (flank above, main below to prevent overlaps)
      const radTag = shortRadLabel(cur.radMode);
      const burnTag = cur.burning ? ` · ${cur.accelG.toFixed(1)}g` : '';
      // Narrow plots have no room outside the starting tracks. The turn
      // cards already carry the full radiator and acceleration readouts.
      const compact = cssW < 620;
      const badge = compact ? tr.label : `${tr.label} [${radTag}${burnTag}]`;
      ctx.font = '600 10px "Share Tech Mono", monospace';
      ctx.textAlign = isAlpha ? 'right' : 'left';
      const tw = ctx.measureText(badge).width + 8;
      const tx = isAlpha ? Math.max(tw, sx - 14) : Math.min(cssW - tw, sx + 14);
      const ty = sy + (tr.groupId === 'flank' ? (compact ? -26 : -14) : (compact ? 36 : 20));
      ctx.fillStyle = 'rgba(4, 12, 20, 0.88)';
      ctx.fillRect(isAlpha ? tx - tw + 4 : tx - 4, ty - 9, tw, 13);
      ctx.fillStyle = primary;
      ctx.fillText(badge, tx, ty);
    }

    // 5. At handoff, plot individual handoff ship positions + triggering pair line
    if (this.currentTime >= this.model.durationS - 1.5 && this.approachPhase?.handoff_ships) {
      const hShips = this.approachPhase.handoff_ships;
      const trig = this.approachPhase.triggering_pair;
      if (Array.isArray(trig) && trig.length === 2 && hShips[trig[0]] && hShips[trig[1]]) {
        const pA = hShips[trig[0]].position_km;
        const pB = hShips[trig[1]].position_km;
        ctx.strokeStyle = 'rgba(255, 80, 120, 0.85)';
        ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(toX(pA[0]), toY(pA[1]));
        ctx.lineTo(toX(pB[0]), toY(pB[1]));
        ctx.stroke();
        ctx.setLineDash([]);
      }
      for (const [sid, s] of Object.entries(hShips)) {
        if (!Array.isArray(s.position_km)) continue;
        const sx = toX(s.position_km[0]);
        const sy = toY(s.position_km[1]);
        const isAlpha = sid.startsWith('alpha');
        ctx.fillStyle = isAlpha ? '#9cf0ff' : '#ffc48a';
        ctx.beginPath();
        ctx.arc(sx, sy, 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // 6. Live telemetry HUD overlay (top-left & scale bar bottom-right)
    const aMain = curSamples['alpha:main'] || Object.entries(curSamples).find(([k]) => k.startsWith('alpha:'))?.[1];
    const bMain = curSamples['beta:main'] || Object.entries(curSamples).find(([k]) => k.startsWith('beta:'))?.[1];
    let sepKm = 0;
    let closeKps = 0;
    if (aMain && bMain) {
      const dx = bMain.x - aMain.x;
      const dy = bMain.y - aMain.y;
      const dz = bMain.z - aMain.z;
      sepKm = Math.hypot(dx, dy, dz);
      if (sepKm > 1e-4) {
        closeKps = ((aMain.vx - bMain.vx) * dx + (aMain.vy - bMain.vy) * dy + (aMain.vz - bMain.vz) * dz) / sepKm;
      }
    }
    const activeTurn = aMain?.turn ?? bMain?.turn ?? 1;

    ctx.fillStyle = 'rgba(4, 12, 22, 0.82)';
    ctx.strokeStyle = 'rgba(70, 165, 225, 0.32)';
    ctx.lineWidth = 1;
    ctx.fillRect(14, 14, 245, 58);
    ctx.strokeRect(14, 14, 245, 58);

    ctx.font = '600 11px "Share Tech Mono", monospace';
    ctx.textAlign = 'left';
    ctx.fillStyle = '#7adfff';
    ctx.fillText(`TURN ${activeTurn} / ${this.approachPhase?.num_turns ?? 3}   T-${Math.max(0, Math.round(this.model.durationS - this.currentTime))}s`, 24, 32);
    ctx.fillStyle = '#dcebf5';
    ctx.fillText(`SEP: ${Math.round(sepKm).toLocaleString()} KM   V-CLOSE: ${closeKps.toFixed(2)} KM/S`, 24, 50);
    ctx.font = '10px "Share Tech Mono", monospace';
    ctx.fillStyle = 'rgba(170, 205, 225, 0.72)';
    ctx.fillText('GLOW = TORCH BURN   DASH = COAST', 24, 65);

    // Scale bar (bottom-right)
    const barKm = 1000;
    const barPx = barKm * scale;
    const bx1 = cssW - 22;
    const bx0 = bx1 - barPx;
    const by = cssH - 20;
    ctx.strokeStyle = 'rgba(160, 210, 240, 0.75)';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(bx0, by - 4);
    ctx.lineTo(bx0, by);
    ctx.lineTo(bx1, by);
    ctx.lineTo(bx1, by - 4);
    ctx.stroke();
    ctx.font = '10px "Share Tech Mono", monospace';
    ctx.fillStyle = 'rgba(160, 210, 240, 0.85)';
    ctx.textAlign = 'center';
    ctx.fillText(`${barKm.toLocaleString()} KM`, (bx0 + bx1) * 0.5, by - 6);

    ctx.restore();
  }

  dispose() {
    this._stopLoop();
    if (this._onResize) window.removeEventListener('resize', this._onResize);
  }
}

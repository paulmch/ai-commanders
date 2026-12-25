import * as THREE from 'three';
import { uploadPrefix } from './DynamicBuffer.js';
import { getGlowTexture } from './Textures.js';
import { RCS_S, fitScale } from './Hulls.js';
import { PLUME_RAY_GLSL } from './PlumeProfile.js';
import { Ribbon } from './Trails.js';
import { hullBasis, validUp } from '../HullFrame.js';
import { PUFF_THROTTLE, firedAt, isKick, puffEnd } from './GunKick.js';

/**
 * RCS attitude jets.
 *
 * The sim turns ships with bang-bang attitude control (simulation.py
 * _rotate_ship_toward): full torque until the midpoint, then full reverse
 * torque to stop on the new heading. With the torch lit the main nozzle's
 * thrust vectoring supplies ~95% of that torque; with the torch dark the
 * RCS quads do all of it, ~20x more slowly (CLAUDE.md turn-time table).
 *
 * This module reads the ship's angular acceleration around the playback
 * time out of the recording (`alpha`/`omega`/`turn` when the trace carries
 * them, otherwise a Savitzky-Golay second derivative of the recorded
 * heading), splits the nose/tail couples between clear nozzle mouths
 * and fires them as short pulses: hard and continuous during an RCS-only
 * turn, faint during a torch-vectored one apart from a full-strength kick
 * when a turn starts and when it reverses into braking, and the odd
 * attitude-hold blip otherwise.
 *
 * Evasion (simulation.py EVASIVE: EVADE/WOBBLE/RUN jinks, PRESENT/TANK
 * armour pointing) is flown by swinging the nose and burning the torch, so
 * the jink itself shows as rotation: every time the aim jumps to a new
 * jink the spin is redirected, which fires an attitude kick here even when
 * it doesn't persist, and while a dodging ship's nose sweeps the side
 * nozzles add small lateral trims toward where the nose is heading.
 * The recorded dorsal axis supplies roll independently of nose movement.
 * The longitudinal jets settle the ship at ignition and cutoff.
 *
 * What fires is a small magnetic plasma thruster, the little sibling of the
 * main torch: a hard cyan-white emitter glint in the nozzle, a slim
 * blue-violet lance that only fades on its way out, a thin ionised cone
 * around it that snaps open within a frame and collapses with the valve, and
 * a shimmer of ions that is gone in a quarter of a second. No gas, no smoke.
 *
 * Everything visible at battle time t is a pure function of the recording
 * around t (pulse timing is hashed from battle-time cells, the shimmer is
 * re-derived from its emission slot), so scrubbing and seeking are
 * deterministic and nothing replays from a stale spawn time.
 *
 * Body frame (matches Object3D.lookAt with world +Y up): +Z nose, +X right,
 * +Y up. Mount contract (hulls stream): ship.userData.rcsMounts =
 * [{pos: Vector3 hull-local, dir: Vector3 unit outward nozzle axis}, ...],
 * each the exit of a nozzle on a thruster block of size RCS_S * fitScale(L).
 */

const DEG = Math.PI / 180;

/**
 * Attitude authority per class, deg/s^2, and the turn-rate cap, deg/s, for
 * torch vectoring (tv, wtv) and RCS only (rcs, wrcs)
 * (data/fleet_ships.json attitude_control).
 */
export const ATTITUDE = {
  corvette: { tv: 2.445, rcs: 0.1227, wtv: 14.83, wrcs: 3.32 },
  frigate: { tv: 1.589, rcs: 0.0518, wtv: 11.96, wrcs: 2.16 },
  destroyer: { tv: 0.847, rcs: 0.0221, wtv: 8.73, wrcs: 1.41 },
  cruiser: { tv: 0.454, rcs: 0.0085, wtv: 6.39, wrcs: 0.87 },
  cruiser_torpedo: { tv: 0.454, rcs: 0.0085, wtv: 6.39, wrcs: 0.87 },
  battlecruiser: { tv: 0.454, rcs: 0.0085, wtv: 6.39, wrcs: 0.87 },
  battleship: { tv: 0.265, rcs: 0.0043, wtv: 4.88, wrcs: 0.62 },
  dreadnought: { tv: 0.144, rcs: 0.0017, wtv: 3.61, wrcs: 0.39 },
  dreadnought_siege: { tv: 0.13, rcs: 0.00154, wtv: 3.42, wrcs: 0.37 }
};

export const MODE_NONE = 0;
export const MODE_TV = 1;
export const MODE_RCS = 2;

/**
 * Evasion state per frame: DODGE = the ship is jinking its course (EVADE,
 * WOBBLE, WEAVE, RUN), FACE = it is swinging armour onto a threat (PRESENT, TANK).
 * BRACE holds still and counts as neither - except on a burning order
 * (trace `swing`), where the overlay keeps the burn and swings the thrust
 * axis inside a cone around the burn line: a BRACE there swings armour (or
 * keeps dodging) like TANK.
 */
export const JINK_NONE = 0;
export const JINK_DODGE = 1;
export const JINK_FACE = 2;
const JINK_OF = {
  evade: JINK_DODGE, wobble: JINK_DODGE, weave: JINK_DODGE, run: JINK_DODGE,
  present: JINK_FACE, tank: JINK_FACE
};

/** Jink cue tuning. */
export const JINK = {
  hold: 2,            // frames an evasion state is held across mode flicker
  kick: 0.3,          // s: attitude kick as the spin swings onto a new jink
  kickLevel: 0.8,
  kickCells: 3,       // at most one jink kick per this many cells
  assist: 0.5,        // level of the pulses that follow a jinking weave
  trimOn: 0.3,        // s: lateral trim fired with a jink kick
  trimLevel: 0.55,
  sweep: [0.15, 0.6]  // nose rate (share of the class's cap) where sweep trims fade in
};

/** Pulse timing, battle seconds. */
export const RCS_TIMING = {
  cell: 0.5,          // one pulse decision per cell
  minPulse: 0.1,
  attack: 0.025,
  decay: 0.05,
  kickLookback: 0.75, // demand rise over this window = a turn starting/reversing
  kick: 0.4,          // full-strength pulse that opens a vectored turn / its braking
  rollPulse: 0.34,    // leave a visible gap even on a long, steady roll
  tvGain: 0.3,        // steady RCS level while the torch does the turning
  ionSlot: 1 / 30,    // ion shimmer emission grid
  ionLife: 0.26
};

/**
 * Jet size in thruster-block units (block = RCS_S * fitScale(L), about the
 * same physical size on every hull). `len` is the run every nozzle needs
 * clear of the hull (jetClearance); the lance reaches further where it can,
 * JET_REACH of the hull's length, so a pair firing on a dreadnought still
 * shows which way she turns when the whole ship is in the frame. `lance`,
 * `mouth` and `cone` are radii: of the lance, of the ionised cone at the
 * nozzle (about the bell mouth, 0.13 block) and of the cone at its widest.
 */
export const JET_BLOCKS = { len: 4.5, lance: 0.06, mouth: 0.13, cone: 0.62, flash: 2.6 };
export const JET_REACH = 0.12;

/** Jet dimensions (scene units) for a hull of length L. */
export function jetDims(L) {
  const s = RCS_S * fitScale(L);
  return {
    block: s,
    len: JET_BLOCKS.len * s,
    reach: Math.max(1.3 * JET_BLOCKS.len * s, JET_REACH * L),
    lance: JET_BLOCKS.lance * s,
    mouth: JET_BLOCKS.mouth * s,
    cone: JET_BLOCKS.cone * s,
    flash: JET_BLOCKS.flash * s
  };
}

// Recorded headings are rounded to 4 decimals: sigma of one component
const FWD_SIGMA = 1e-4 / Math.sqrt(12);

// ---------------------------------------------------------------------------
// Deterministic hashing
// ---------------------------------------------------------------------------
export function hash01(a, b = 0, c = 0) {
  let h = Math.imul(a | 0, 0x27d4eb2d) ^ Math.imul((b | 0) + 0x632be5ab, 0x165667b1) ^ Math.imul((c | 0) + 0x5bd1e995, 0x9e3779b1);
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}

export function seedOf(str) {
  let s = 0;
  for (const ch of String(str)) s = (s * 31 + ch.charCodeAt(0)) | 0;
  return s;
}

const smooth = (a, b, x) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

// ---------------------------------------------------------------------------
// Kinematics from the recording
// ---------------------------------------------------------------------------

/** Quadratic Savitzky-Golay weights over 2m+1 samples (unit spacing). */
function sgWeights(m) {
  const N = 2 * m + 1;
  let S2 = 0;
  for (let j = -m; j <= m; j++) S2 += j * j;
  const raw = [];
  let W2 = 0;
  for (let j = -m; j <= m; j++) {
    const w = j * j - S2 / N;
    raw.push(w);
    W2 += w * w;
  }
  const d2 = raw.map(w => 2 * w / W2);
  const d1 = [];
  for (let j = -m; j <= m; j++) d1.push(j / S2);
  return { d1, d2, noise2: Math.sqrt(d2.reduce((a, c) => a + c * c, 0)) };
}
const SG = [null, sgWeights(1), sgWeights(2), sgWeights(3), sgWeights(4)];

/**
 * Smoothing half-width for finite-differenced headings: the narrowest
 * window (1 = plain second difference, which is exactly the impulse the
 * frame-to-frame slerp shows) whose rounding noise stays well under the
 * active actuator's authority - so a dreadnought's 0.0017 deg/s^2 RCS turn
 * still stands out of the 4-decimal heading noise, while torch-vectored
 * turns keep frame-sharp timing.
 */
export function smoothingWindow(aref) {
  for (let m = 1; m <= 4; m++) if (FWD_SIGMA * SG[m].noise2 < 0.1 * aref) return m;
  return 4;
}

// Measure twist after taking out the shortest rotation between headings.
// In particular, pitching through the world pole isn't a roll command.
// The recorder rounds up/fwd to four places. Difference over a wider
// interval on heavy hulls so this noise can't alternate the valves.
function rollDemand(k, authority) {
  const { t, n, alive } = k;
  const step = smoothingWindow(authority);
  const angle = new Float64Array(n), span = new Uint16Array(n);
  const a = new THREE.Vector3(), b = new THREE.Vector3();
  const prev = new THREE.Vector3(), up = new THREE.Vector3();
  const q = new THREE.Quaternion(), cross = new THREE.Vector3();
  for (let i = 0; i < n; i++) {
    b.fromArray(k.fwd, i * 3).normalize();
    up.fromArray(k.up, i * 3);
    up.addScaledVector(b, -up.dot(b)).normalize();
    if (i && alive[i] && alive[i - 1] && up.lengthSq() > 0.9 && prev.lengthSq() > 0.9 && a.dot(b) > 0) {
      prev.applyQuaternion(q.setFromUnitVectors(a, b));
      angle[i] = angle[i - 1] + Math.atan2(cross.crossVectors(prev, up).dot(b), prev.dot(up));
      span[i] = Math.min(2 * step, span[i - 1] + 1);
    }
    a.copy(b);
    prev.copy(up);
  }
  for (let i = step; i < n - step; i++) {
    if (span[i + step] < 2 * step) continue;
    const h0 = t[i] - t[i - step], h1 = t[i + step] - t[i];
    if (!(h0 > 0 && h1 > 0)) continue;
    const dw = (angle[i + step] - angle[i]) / h1 - (angle[i] - angle[i - step]) / h0;
    const accel = 2 * dw / (h0 + h1);
    const noise = 4 * FWD_SIGMA / (h0 * h1);
    if (Math.abs(accel) > noise) k.roll[i] = Math.sign(accel) * Math.min(1, (Math.abs(accel) - noise) / authority);
  }
}

/**
 * Evasion state of one trace frame (JINK_*): the recorder's `evade` field
 * when the trace has it, else the execution mode, else (recordings older
 * than both) an EVASIVE maneuver order.
 */
export function jinkOf(s) {
  if ('evade' in s) {
    if (s.swing && s.evade === 'brace') return JINK_FACE;
    return JINK_OF[s.evade] || JINK_NONE;
  }
  if (s.execution_mode) return JINK_OF[String(s.execution_mode).toLowerCase()] || JINK_NONE;
  return s.maneuver === 'EVASIVE' ? JINK_DODGE : JINK_NONE;
}

/**
 * Per-frame attitude kinematics for one ship.
 * @returns {Object} typed arrays over trace frames: t, fwd (xyz), dem
 *   (world-frame angular acceleration past the noise deadband, divided by
 *   what the active actuator delivers: |dem| = 1 is a full-authority
 *   bang-bang turn), mode (MODE_*), alive, evade (JINK_*, held across
 *   JINK.hold frames of mode flicker), swing (world nose velocity over the
 *   interval starting at the frame, rad/s - what the viewer's slerp shows)
 */
export function buildShipKinematics(trace, shipId, shipType) {
  const n = trace ? trace.length : 0;
  const k = {
    n,
    t: new Float64Array(n),
    fwd: new Float32Array(3 * n),
    up: null,                       // Float32Array(3n) when the trace records `up`
    dem: new Float32Array(3 * n),
    mode: new Int8Array(n),
    alive: new Uint8Array(n),
    evade: new Uint8Array(n),
    swing: new Float32Array(3 * n),
    roll: new Float32Array(n),
    drive: new Int8Array(n)   // nozzle direction at ignition (-Z) or cutoff (+Z)
  };
  const att = ATTITUDE[shipType] || ATTITUDE.destroyer;
  const aTv = (att.tv + att.rcs) * DEG;
  const aRcs = att.rcs * DEG;
  const jink = new Uint8Array(n);
  const present = new Uint8Array(n);
  const recA = new Uint8Array(n);
  const recW = new Uint8Array(n);
  const recAlpha = new Float32Array(3 * n);
  const recOmega = new Float32Array(3 * n);
  const turn = new Int8Array(n).fill(-1);
  const thrust = new Float32Array(n);
  const lit = new Uint8Array(n);
  const fired = new Uint8Array(n);

  for (let i = 0; i < n; i++) {
    const f = trace[i];
    k.t[i] = f.t;
    const s = f.ships ? f.ships[shipId] : null;
    if (!s) { k.fwd[3 * i + 2] = 1; continue; }
    present[i] = 1;
    k.alive[i] = s.destroyed || s.dying ? 0 : 1;
    const fw = s.fwd || [0, 0, 1];
    const l = Math.hypot(fw[0], fw[1], fw[2]) || 1;
    k.fwd[3 * i] = fw[0] / l; k.fwd[3 * i + 1] = fw[1] / l; k.fwd[3 * i + 2] = fw[2] / l;
    if (validUp(s.up)) {
      if (!k.up) k.up = new Float32Array(3 * n);
      k.up[3 * i] = s.up[0]; k.up[3 * i + 1] = s.up[1]; k.up[3 * i + 2] = s.up[2];
    }
    thrust[i] = s.thrust ?? s.throttle ?? 0;
    // (a puff against a gun's kick is no burn to settle the ship for)
    lit[i] = thrust[i] > 0.02 && !(puffEnd(s) >= 0) ? 1 : 0;
    if (i && k.alive[i] && k.alive[i - 1] && lit[i] !== lit[i - 1]) k.drive[i] = lit[i] ? -1 : 1;
    if (Array.isArray(s.alpha)) {
      recA[i] = 1;
      recAlpha[3 * i] = s.alpha[0]; recAlpha[3 * i + 1] = s.alpha[1]; recAlpha[3 * i + 2] = s.alpha[2];
    }
    if (Array.isArray(s.omega)) {
      recW[i] = 1;
      recOmega[3 * i] = s.omega[0]; recOmega[3 * i + 1] = s.omega[1]; recOmega[3 * i + 2] = s.omega[2];
    }
    if ('turn' in s) turn[i] = s.turn === 'rcs' ? MODE_RCS : s.turn === 'tv' ? MODE_TV : MODE_NONE;
    jink[i] = jinkOf(s);
    fired[i] = firedAt(s) ? 1 : 0;
  }

  // Match ROLL_RCS_AUTHORITY_FACTOR in weapon_arcs.py.
  if (k.up) rollDemand(k, 3.3 * aRcs);
  const ok = (j) => j >= 0 && j < n && present[j] && k.alive[j];

  // The sim re-decides evasion every tick and a jinking ship flickers
  // between EVADE and its order's own mode (PADLOCK, HEADING...) every
  // second or two: hold the state across short gaps, a dodge winning over
  // armour pointing
  for (let i = 0; i < n; i++) {
    let e = JINK_NONE;
    for (let j = Math.max(0, i - JINK.hold); j <= Math.min(n - 1, i + JINK.hold) && e !== JINK_DODGE; j++) {
      if (jink[j] === JINK_DODGE || (jink[j] === JINK_FACE && e === JINK_NONE)) e = jink[j];
    }
    k.evade[i] = ok(i) ? e : JINK_NONE;
    if (ok(i) && ok(i + 1)) {
      const h = k.t[i + 1] - k.t[i] || 1;
      for (let c = 0; c < 3; c++) k.swing[3 * i + c] = (k.fwd[3 * (i + 1) + c] - k.fwd[3 * i + c]) / h;
    }
  }
  for (let i = 0; i < n; i++) {
    if (!ok(i)) continue;
    let mode;
    if (turn[i] >= 0) {
      // The recorder's turn/omega describe the interval ending at their
      // frame, while the torque impulse at frame i sits between intervals i
      // and i+1: take the actuator that starts a turn (i+1), else the one
      // that ends it (i), else a neighbour the smoothing bleeds into
      const next = i < n - 1 ? turn[i + 1] : -1;
      const prev = i > 0 ? turn[i - 1] : -1;
      mode = next > 0 ? next : turn[i] > 0 ? turn[i] : prev > 0 ? prev : MODE_NONE;
    } else {
      mode = thrust[i] > 0.02 ? MODE_TV : MODE_RCS;
    }
    k.mode[i] = mode;
  }

  const ax = [0, 0, 0];
  const kick = [0, 0, 0];   // what a gun did to the spin at the previous frame
  for (let i = 0; i < n; i++) {
    if (!ok(i)) continue;
    const mode = k.mode[i];
    const aref = mode === MODE_TV ? aTv : aRcs;
    ax[0] = ax[1] = ax[2] = 0;
    let dead = 1e-6;
    if (ok(i + 1) && recW[i] && recW[i + 1]) {
      // Recorded omega is the rate over the interval ending at its frame
      // (nose change since the previous frame), so the change the viewer's
      // slerp shows at frame i is omega[i+1] - omega[i]; noise-free
      const h = k.t[i + 1] - k.t[i] || 1;
      for (let c = 0; c < 3; c++) ax[c] = (recOmega[3 * (i + 1) + c] - recOmega[3 * i + c]) / h;
      // The ship's own shot turns it too, and no thruster did that: the jets
      // answer from the next frame on, against the kick (an answer that may
      // itself fall on a shot)
      const answer = ax[0] * kick[0] + ax[1] * kick[1] + ax[2] * kick[2] < 0;
      kick[0] = kick[1] = kick[2] = 0;
      if (fired[i] && !answer && thrust[i + 1] <= PUFF_THROTTLE + 1e-6
          && isKick(recOmega, 3 * i, 3 * (i + 1), ok(i + 2) && recW[i + 2] ? 3 * (i + 2) : -1, aRcs * h,
            thrust[i + 1] < PUFF_THROTTLE - 1e-6)) {
        for (let c = 0; c < 3; c++) { kick[c] = ax[c]; ax[c] = 0; }
      }
    } else if (ok(i + 1) && recA[i + 1]) {
      // recorded alpha = change of that omega: one frame late for frame i
      for (let c = 0; c < 3; c++) ax[c] = recAlpha[3 * (i + 1) + c];
    } else {
      // alpha_perp = f x f'' (f' = w x f with w perpendicular to f)
      let m = smoothingWindow(aref);
      while (m > 0) {
        let fits = true;
        for (let j = -m; j <= m; j++) {
          // A vectored turn's torque must not leak into a torch-dark frame's
          // wide window, where it would read as 20-50x the RCS authority
          if (!ok(i + j) || (mode === MODE_RCS && k.mode[i + j] === MODE_TV)) { fits = false; break; }
        }
        if (fits) break;
        m--;
      }
      if (m > 0) {
        const h = (k.t[i + m] - k.t[i - m]) / (2 * m);
        const w = SG[m].d2;
        let f2x = 0, f2y = 0, f2z = 0;
        for (let j = -m; j <= m; j++) {
          const q = 3 * (i + j);
          f2x += w[j + m] * k.fwd[q]; f2y += w[j + m] * k.fwd[q + 1]; f2z += w[j + m] * k.fwd[q + 2];
        }
        const h2 = h * h || 1;
        f2x /= h2; f2y /= h2; f2z /= h2;
        const fx = k.fwd[3 * i], fy = k.fwd[3 * i + 1], fz = k.fwd[3 * i + 2];
        ax[0] = fy * f2z - fz * f2y;
        ax[1] = fz * f2x - fx * f2z;
        ax[2] = fx * f2y - fy * f2x;
        dead = 3 * FWD_SIGMA * SG[m].noise2 / h2;
      }
    }
    // Normalise per frame, so interpolating across a torch-on/off edge
    // never divides a vectored turn's torque by the RCS authority
    const mag = Math.hypot(ax[0], ax[1], ax[2]);
    const raw = mode !== MODE_NONE && mag > dead ? (mag - dead) / aref : 0;
    const sc = raw > 0 ? demandLevel(raw) / mag : 0;
    k.dem[3 * i] = ax[0] * sc; k.dem[3 * i + 1] = ax[1] * sc; k.dem[3 * i + 2] = ax[2] * sc;
  }
  return k;
}

/**
 * Demand magnitude kept for a frame whose angular acceleration is `raw`
 * times the actuator's authority. Up to ~1.2 it is the real bang-bang
 * command. Far above it is not physical: the sim stores the turn rate
 * unsigned, so a wobble aim that crosses sides reverses the spin at full
 * rate within one frame (~0.5 rad/s^2 on a corvette, ~11x authority).
 * Those frames read as one firm transient instead of a max-level strobe.
 */
export function demandLevel(raw) {
  if (raw <= 1.2) return raw;
  if (raw <= 2.5) return 1.2;
  return 0.8;
}

/** Index i with t[i] <= t < t[i+1], clamped at either end. */
function frameAt(k, t) {
  const T = k.t;
  if (t <= T[0]) return 0;
  if (t >= T[k.n - 1]) return k.n - 1;
  let lo = 0, hi = k.n - 1;
  while (lo < hi - 1) {
    const mid = (lo + hi) >> 1;
    if (T[mid] <= t) lo = mid; else hi = mid;
  }
  return lo;
}

/**
 * Kinematic sample at time t. Writes into `out`: alive, mode, jink
 * (JINK_*), evade (jink !== JINK_NONE), fwd [x,y,z] (unit), demand [x,y,z]
 * (world, normalised - see dem above), swing [x,y,z] (world nose velocity,
 * rad/s). The mode comes from whichever bracketing frame contributes more
 * demand.
 */
export function sampleKinematics(k, t, out) {
  out.alive = false;
  out.roll = 0;
  if (!k || k.n === 0) return out;
  const i = frameAt(k, t);
  const span = i + 1 < k.n ? k.t[i + 1] - k.t[i] : 0;
  const f = span > 0 ? Math.max(0, (t - k.t[i]) / span) : 0;
  const j = f > 0 ? i + 1 : i;
  out.alive = !!k.alive[i];     // the interpolator holds frame0 state until the next frame lands
  out.roll = k.roll[i] + (k.roll[j] - k.roll[i]) * f;
  const ei = k.evade[i], ej = k.evade[j];
  out.jink = ei === JINK_DODGE || ej === JINK_DODGE ? JINK_DODGE : ei || ej;
  out.evade = out.jink !== JINK_NONE;
  for (let c = 0; c < 3; c++) out.swing[c] = k.swing[3 * i + c];
  const D = k.dem;
  for (let c = 0; c < 3; c++) out.demand[c] = D[3 * i + c] + (D[3 * j + c] - D[3 * i + c]) * f;
  const wi = (1 - f) * Math.hypot(D[3 * i], D[3 * i + 1], D[3 * i + 2]);
  const wj = f * Math.hypot(D[3 * j], D[3 * j + 1], D[3 * j + 2]);
  out.mode = wi > wj || (wi === wj && f < 0.5) ? k.mode[i] : k.mode[j];
  const fx = k.fwd[3 * i] + (k.fwd[3 * j] - k.fwd[3 * i]) * f;
  const fy = k.fwd[3 * i + 1] + (k.fwd[3 * j + 1] - k.fwd[3 * i + 1]) * f;
  const fz = k.fwd[3 * i + 2] + (k.fwd[3 * j + 2] - k.fwd[3 * i + 2]) * f;
  const l = Math.hypot(fx, fy, fz) || 1;
  out.fwd[0] = fx / l; out.fwd[1] = fy / l; out.fwd[2] = fz / l;
  // recorded roll: lerped (hullBasis squares it against the nose); a frame
  // without it (ship absent) leaves a zero vector, i.e. the lookAt roll
  if (k.up) {
    const U = out._up || (out._up = [0, 0, 0]);
    for (let c = 0; c < 3; c++) U[c] = k.up[3 * i + c] + (k.up[3 * j + c] - k.up[3 * i + c]) * f;
    out.up = U;
  } else out.up = null;
  return out;
}

export function newSample() {
  return {
    alive: false, mode: MODE_NONE, jink: JINK_NONE, evade: false, roll: 0,
    fwd: [0, 0, 1], demand: [0, 0, 0], swing: [0, 0, 0]
  };
}

/**
 * Body axes for a heading, exactly as Object3D.lookAt builds them for a
 * non-camera object with world +Y up: z = fwd, x = up x z, y = z x x.
 */
export function lookAtBasis(fwd, x, y, up = null) {
  if (validUp(up) && hullBasis(fwd, up, x, y)) return;
  let zx = fwd[0], zy = fwd[1], zz = fwd[2];
  let xx = zz, xy = 0, xz = -zx;               // (0,1,0) x z
  if (xx * xx + xz * xz === 0) {
    zz += 0.0001;
    const l = Math.hypot(zx, zy, zz);
    zx /= l; zy /= l; zz /= l;
    xx = zz; xz = -zx;
  }
  const xl = Math.hypot(xx, xy, xz);
  xx /= xl; xy /= xl; xz /= xl;
  x[0] = xx; x[1] = xy; x[2] = xz;
  y[0] = zy * xz - zz * xy;
  y[1] = zz * xx - zx * xz;
  y[2] = zx * xy - zy * xx;
}

/**
 * Torque demand in body pitch/yaw axes (1 = the bang-bang turn at the
 * active actuator's full authority), capped at 1.5.
 * @returns {number[]} out [dx, dy]
 */
export function bodyDemand(sample, out) {
  out[0] = out[1] = 0;
  if (!sample.alive || sample.mode === MODE_NONE) return out;
  const X = _bx, Y = _by;
  lookAtBasis(sample.fwd, X, Y, sample.up);
  const a = sample.demand;
  const tx = a[0] * X[0] + a[1] * X[1] + a[2] * X[2];
  const ty = a[0] * Y[0] + a[1] * Y[1] + a[2] * Y[2];
  const mag = Math.hypot(tx, ty);
  if (mag === 0) return out;
  const sc = Math.min(1.5, mag) / mag;
  out[0] = tx * sc;
  out[1] = ty * sc;
  return out;
}
const _bx = [0, 0, 0], _by = [0, 0, 0];

/**
 * Nose velocity in body x/y (rad/s): the way the nose is sweeping, which
 * is where the torch's thrust is about to point.
 * @returns {number[]} out [sx, sy]
 */
export function bodySwing(sample, out) {
  out[0] = out[1] = 0;
  if (!sample.alive) return out;
  const X = _bx, Y = _by;
  lookAtBasis(sample.fwd, X, Y, sample.up);
  const w = sample.swing;
  out[0] = w[0] * X[0] + w[1] * X[1] + w[2] * X[2];
  out[1] = w[0] * Y[0] + w[1] * Y[1] + w[2] * Y[2];
  return out;
}

// ---------------------------------------------------------------------------
// Jets
// ---------------------------------------------------------------------------
const vx = (v, i) => (Array.isArray(v) ? v[i] : i === 0 ? v.x : i === 1 ? v.y : v.z);

export const ROLE_RADIAL = 0;
export const ROLE_SIDE = 1;
export const ROLE_AXIAL = 2;
export const ROLE_BLOCKED = 3;

/**
 * Free run of each nozzle's plume (scene units, Infinity = clear for at
 * least `len`): the first hit of its axis on the hull's own plating
 * (userData.parts, hull-local; bounding boxes are culled first, so this is
 * a handful of small-part raycasts per nozzle, once per hull).
 * @returns {Float32Array} per mount
 */
export function jetClearance(mounts, parts, len) {
  const out = new Float32Array(mounts.length).fill(Infinity);
  if (!parts || !parts.length) return out;
  const mat = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide });
  const meshes = parts.map(p => {
    if (!p.geom.boundingBox) p.geom.computeBoundingBox();
    return new THREE.Mesh(p.geom, mat);
  });
  const ray = new THREE.Raycaster();
  const o = new THREE.Vector3(), d = new THREE.Vector3(), hb = new THREE.Vector3();
  const hits = [];
  mounts.forEach((m, i) => {
    d.set(vx(m.dir, 0), vx(m.dir, 1), vx(m.dir, 2)).normalize();
    // start just off the bell mouth, clear of the nozzle's own block
    o.set(vx(m.pos, 0), vx(m.pos, 1), vx(m.pos, 2)).addScaledVector(d, len * 0.005);
    ray.set(o, d);
    ray.far = len;
    let best = Infinity;
    for (const mesh of meshes) {
      if (!ray.ray.intersectBox(mesh.geometry.boundingBox, hb) || hb.distanceTo(o) > len) continue;
      hits.length = 0;
      mesh.raycast(ray, hits);
      for (const h of hits) best = Math.min(best, h.distance);
    }
    out[i] = best;
  });
  mat.dispose();
  return out;
}

/**
 * What each nozzle of a thruster block is for, from its geometry: RADIAL
 * (pointing straight out from the hull axis - the attitude couples),
 * SIDE (tangential, along the skin - lateral trims) or AXIAL (fore/aft).
 * With `free` (jetClearance) a nozzle whose plume would run into the hull
 * within `len` - a side nozzle facing a torpedo rail or a launcher bank -
 * is BLOCKED and never fires.
 * @returns {Int8Array} ROLE_* per mount
 */
export function jetRoles(mounts, free = null, len = 0) {
  const out = new Int8Array(mounts.length);
  mounts.forEach((m, i) => {
    if (free && free[i] < len) { out[i] = ROLE_BLOCKED; return; }
    const dx = vx(m.dir, 0), dy = vx(m.dir, 1), dz = vx(m.dir, 2);
    const dl = Math.hypot(dx, dy, dz) || 1;
    if (Math.abs(dz) / dl > 0.7) { out[i] = ROLE_AXIAL; return; }
    const rx = vx(m.pos, 0), ry = vx(m.pos, 1);
    const rl = Math.hypot(rx, ry), ql = Math.hypot(dx, dy);
    out[i] = rl === 0 || (rx * dx + ry * dy) / (rl * ql) > 0.8 ? ROLE_RADIAL : ROLE_SIDE;
  });
  return out;
}

/**
 * Unit torque axis of each attitude jet in the body frame: the reaction
 * force is opposite the nozzle axis, torque = r x F about the hull origin.
 * Use the radial nozzle as the reference for a station's pitch/yaw
 * command. Parallel tangential valves share this command downstream.
 * Only references with at least a third of the best leverage qualify. Axes
 * are unit length rather than leverage-scaled, so the nose and tail
 * stations fire a balanced couple (a pure torque) wherever they sit.
 * The couple's slight roll on hulls whose blocks sit off the diagonal is
 * left in (paired blocks cancel it).
 * @returns {Float32Array} 3 per jet
 */
export function jetTorqueAxes(mounts, roles = jetRoles(mounts)) {
  const out = new Float32Array(mounts.length * 3);
  let best = 0;
  mounts.forEach((m, i) => {
    if (roles[i] !== ROLE_RADIAL) return;
    const rx = vx(m.pos, 0), ry = vx(m.pos, 1), rz = vx(m.pos, 2);
    const dl = Math.hypot(vx(m.dir, 0), vx(m.dir, 1), vx(m.dir, 2)) || 1;
    const Fx = -vx(m.dir, 0) / dl, Fy = -vx(m.dir, 1) / dl, Fz = -vx(m.dir, 2) / dl;
    out[3 * i] = ry * Fz - rz * Fy;
    out[3 * i + 1] = rz * Fx - rx * Fz;
    out[3 * i + 2] = rx * Fy - ry * Fx;
    best = Math.max(best, Math.hypot(out[3 * i], out[3 * i + 1], out[3 * i + 2]));
  });
  // An end of the hull with several stations (the dreadnought's two bow
  // quads) shares its half of the couple between them
  const stations = [new Set(), new Set()];
  const end = (m) => (vx(m.pos, 2) >= 0 ? 0 : 1);
  const lever = (i) => Math.hypot(out[3 * i], out[3 * i + 1], out[3 * i + 2]);
  mounts.forEach((m, i) => {
    if (best > 0 && lever(i) >= best / 3) stations[end(m)].add(Math.round(vx(m.pos, 2) * 1000));
  });
  const share = stations.map(st => Math.min(stations[0].size || 1, stations[1].size || 1) / (st.size || 1));
  for (let i = 0; i < mounts.length; i++) {
    const l = lever(i);
    const sc = best > 0 && l >= best / 3 ? share[end(mounts[i])] / l : 0;
    for (let c = 0; c < 3; c++) out[3 * i + c] *= sc;
  }
  return out;
}

/** Per-jet share of a body pitch/yaw demand: projection onto its torque axis. */
export function jetDemands(axes, dx, dy, out) {
  const n = axes.length / 3;
  for (let i = 0; i < n; i++) out[i] = Math.max(0, axes[3 * i] * dx + axes[3 * i + 1] * dy);
  return out;
}

/**
 * Lateral trim jets: per jet the unit body x/y reaction force and station
 * z (3 per jet), zero force for jets that don't trim. Side nozzles do it;
 * an end of the hull (nose z >= 0, tail z < 0) without any usable ones -
 * the raycast quads, or side nozzles all blocked by fittings - trims with
 * its radial ones.
 * @returns {Float32Array} 3 per jet: fx, fy, z
 */
export function jetTrimTable(mounts, roles = jetRoles(mounts)) {
  const out = new Float32Array(mounts.length * 3);
  const end = (m) => (vx(m.pos, 2) >= 0 ? 0 : 1);
  const sideAt = [false, false];
  mounts.forEach((m, i) => { if (roles[i] === ROLE_SIDE) sideAt[end(m)] = true; });
  mounts.forEach((m, i) => {
    out[3 * i + 2] = vx(m.pos, 2);
    if (roles[i] !== (sideAt[end(m)] ? ROLE_SIDE : ROLE_RADIAL)) return;
    const fx = -vx(m.dir, 0), fy = -vx(m.dir, 1);
    const l = Math.hypot(fx, fy) || 1;
    out[3 * i] = fx / l;
    out[3 * i + 1] = fy / l;
  });
  return out;
}

/**
 * Per-jet share (0..1) of a lateral push along body (ux, uy) (unit): the
 * side nozzles facing away from it, nose and tail weighted so their
 * moments cancel - a pure translation, no torque. Zero when only one end
 * of the hull can push that way.
 */
export function jetTrims(table, ux, uy, out) {
  const n = table.length / 3;
  let mn = 0, mt = 0, best = 0;
  for (let i = 0; i < n; i++) {
    const d = table[3 * i] * ux + table[3 * i + 1] * uy;
    const sh = d > 0.5 ? d : 0;
    out[i] = sh;
    const z = table[3 * i + 2];
    if (z >= 0) mn += sh * z; else mt -= sh * z;
  }
  const kn = mn > mt ? mt / mn : 1;
  const kt = mt > mn ? mn / mt : 1;
  for (let i = 0; i < n; i++) {
    out[i] *= table[3 * i + 2] >= 0 ? kn : kt;
    best = Math.max(best, out[i]);
  }
  if (best > 0) for (let i = 0; i < n; i++) out[i] /= best;
  return out;
}

// Find equivalent valves by geometry, once per hull. No assumption about
// the order of the mounts, or even that a whole pod survived clearance.
function nozzlePairs(mounts, roles) {
  const parallel = [], roll = [], drive = [], axial = [];
  const opposite = new Int16Array(mounts.length).fill(-1);
  const jets = mounts.map(({ pos, dir }, i) => ({
    i, role: roles[i], x: vx(pos, 0), y: vx(pos, 1), z: vx(pos, 2),
    dx: vx(dir, 0), dy: vx(dir, 1), dz: vx(dir, 2)
  }));
  const near = (x, y) => Math.abs(x - y) < 1e-5;
  for (const a of jets) {
    if (a.role === ROLE_RADIAL) {
      // On an X-shaped quad, the adjoining pods each have a tangential
      // nozzle parallel to this radial one. Their roll moments cancel.
      const sides = jets.filter(b => b.role === ROLE_SIDE && near(a.z, b.z) &&
        near(a.dx, b.dx) && near(a.dy, b.dy));
      if (sides.length === 2) {
        const [b, c] = sides;
        if (near((b.x + c.x) * a.dy, (b.y + c.y) * a.dx)) parallel.push([a.i, b.i, c.i]);
      }
      continue;
    }
    if (a.role === ROLE_BLOCKED) continue;
    for (const b of jets) {
      if (b.i <= a.i || b.role !== a.role) continue;
      // Back-to-back valves on the same line of thrust share a pod.
      // A reversal must interrupt the previous valve's fade.
      const reverse = a.role === ROLE_SIDE
        ? near(a.z, b.z) && near(a.dx, -b.dx) && near(a.dy, -b.dy) &&
          near((a.x - b.x) * a.dy, (a.y - b.y) * a.dx)
        : near(a.x, b.x) && near(a.y, b.y) && a.z * b.z > 0 && near(a.dz, -b.dz);
      if (reverse) { opposite[a.i] = b.i; opposite[b.i] = a.i; continue; }
      if (!near(a.x, -b.x) || !near(a.y, -b.y)) continue;
      if (a.role === ROLE_SIDE) {
        if (near(a.z, b.z) && near(a.dx, -b.dx) && near(a.dy, -b.dy)) {
          roll.push([a.i, b.i, Math.sign(a.y * a.dx - a.x * a.dy)]);
        }
      } else if (near(a.dz, b.dz) && near(a.z, b.z)) {
        // Same longitudinal push at opposite corners, no turn.
        drive.push([a.i, b.i, Math.sign(a.dz)]);
      } else if (near(a.dz, -b.dz) && a.z * b.z > 0) {
        // Opposite longitudinal pushes make a pure torque across the
        // beam. Only hulls with a clear path in BOTH directions qualify.
        const r = Math.hypot(a.x, a.y);
        if (r > 0) axial.push([a.i, b.i, -a.y * a.dz / r, a.x * a.dz / r]);
      }
    }
  }
  return { parallel, roll, drive, axial, opposite };
}

/**
 * Default mounts: an RCS quad (up/down/left/right nozzles) at a nose and a
 * tail station. `radius(z, axis)` returns the hull's surface distance from
 * the axis along a body axis at station z (from raycasts), or null.
 */
export function defaultRcsMounts(length, width, zNose = 0.4 * length, zTail = -0.4 * length, radius = null) {
  const mounts = [];
  const dirs = [[0, 1, 0], [0, -1, 0], [1, 0, 0], [-1, 0, 0]];
  for (const z of [zNose, zTail]) {
    for (const d of dirs) {
      const r = (radius && radius(z, d)) || width * 0.3;
      mounts.push({ pos: [d[0] * r, d[1] * r, z], dir: d.slice() });
    }
  }
  return mounts;
}

/** How sharply a jet's demand rose over the kick lookback (0..1). */
export function riseOf(now, prev) {
  return Math.min(1, Math.max(0, (now - prev) * 2.2)) * smooth(0.12, 0.35, now);
}

/**
 * One pulse cell's plan for one jet, from its torque demand sampled around
 * the cell start: `now`, `prev` (kickLookback earlier), `fut` (the smaller
 * of +0.5 s and +1 s: whether the demand persists) and `prevRise` (the
 * strongest rise of ANY jet over the previous two cells - JINK.kickCells
 * while evading - so a turn gets one kick, and spin reversals every frame
 * can't strobe couples at full power) and `jink` (JINK_*: the ship is
 * evading, so a spin swung onto a new jink kicks even though the
 * transient doesn't persist).
 * @returns {{on:number, level:number}} on-time (s, 0 = silent) and level 0..1
 */
export function planJet(j, mode, out = { on: 0, level: 0 }) {
  const P = RCS_TIMING.cell;
  out.on = 0; out.level = 0;
  if (mode === MODE_NONE || j.now <= 0) return out;
  if (mode === MODE_RCS) {
    // Torch dark: the quads do all the turning, duty follows demand; a
    // demand that doesn't persist (a one-frame reversal) fires softer
    const duty = Math.min(1, j.now / 0.7);
    if (duty < 0.15) return out;
    out.level = Math.min(j.now, j.fut) >= 0.25 ? 1 : 0.6;
    out.on = duty > 0.85 ? P : Math.max(RCS_TIMING.minPulse, duty * P);
    return out;
  }
  // Torch vectoring does the turning and the quads only assist. Steering
  // micro-corrections that reverse every frame stay dark; a sustained turn
  // gets one full-strength kick as it starts (or flips into braking) and a
  // faint steady assist after that
  const sustained = Math.min(j.now, j.fut);
  const kicks = riseOf(j.now, j.prev) > 0.5 && j.prevRise <= 0.5;
  if (kicks && sustained >= 0.25) {
    out.level = 1;
    out.on = RCS_TIMING.kick;
    return out;
  }
  if (kicks && j.jink && j.now >= 0.25) {
    // Evading: the aim jumped to a new jink and the spin is being swung
    // onto it - one firm kick, however briefly the sim holds that torque
    out.level = JINK.kickLevel;
    out.on = JINK.kick;
    return out;
  }
  // (a jinking ship's weave reverses every second or two: there the assist
  // follows the demand as it comes rather than only once it holds, and
  // reads a little firmer - the quads are visibly working the weave)
  const duty = 0.45 * (j.jink ? j.now : sustained);
  if (duty < 0.15) return out;
  out.level = j.jink ? JINK.assist : RCS_TIMING.tvGain;
  out.on = Math.max(RCS_TIMING.minPulse, duty * P);
  return out;
}

/** Pulse envelope: fast attack, sustain, quick exponential tail-off. */
export function pulseEnvelope(tau, on) {
  if (on <= 0 || tau < 0) return 0;
  if (tau < on) return Math.min(1, tau / RCS_TIMING.attack);
  return Math.exp(-(tau - on) / RCS_TIMING.decay);
}

// ---------------------------------------------------------------------------
// Per-ship planner: kinematics source + jets + pulse cells
// ---------------------------------------------------------------------------
export class RcsPlanner {
  /**
   * @param {Object} o shipId, shipType, mounts [{pos, dir}], roles
   *   (optional jetRoles, e.g. with the hull's clearance), source
   *   ({sample(t, out)}) or trace
   */
  constructor(o) {
    this.shipId = o.shipId;
    this.shipType = o.shipType;
    this.att = ATTITUDE[o.shipType] || ATTITUDE.destroyer;
    this.seed = seedOf(o.shipId);
    this.phase = hash01(this.seed, 11) * RCS_TIMING.cell;
    this.setMounts(o.mounts, o.roles);
    this.source = o.source || null;
    this.kin = null;
    this.traceRef = null;
    this.traceLen = -1;
    this.cells = new Map();
    this._s = newSample();
    this._s2 = newSample();
    this._d = [0, 0];
    this._w = [0, 0];
    this._pj = { on: 0, level: 0 };
    this._j = { now: 0, prev: 0, fut: 0, prevRise: 0, jink: JINK_NONE };
    if (o.trace) this.setTrace(o.trace);
  }

  setMounts(mounts, roles = null) {
    this.mounts = mounts;
    this.jetCount = mounts.length;
    this.roles = roles || jetRoles(mounts);
    this.axes = jetTorqueAxes(mounts, this.roles);
    this.trimTable = jetTrimTable(mounts, this.roles);
    this.pairs = nozzlePairs(mounts, this.roles);
    this.levels = new Float32Array(this.jetCount);
    this.firing = new Int16Array(this.jetCount);
    this.firingCount = 0;
    this._dem = Array.from({ length: 11 }, () => new Float32Array(this.jetCount));
    this.cells = new Map();
  }

  /** Per-jet demand at time t into `out`; returns the sample's mode/evade. */
  _jetDemandAt(t, out) {
    const s = this.sample(t, this._s);
    bodyDemand(s, this._d);
    jetDemands(this.axes, this._d[0], this._d[1], out);
    return s;
  }

  /** (Re)derive kinematics when the trace object or its length changes. */
  setTrace(trace) {
    if (trace === this.traceRef && trace.length === this.traceLen) return;
    this.traceRef = trace;
    this.traceLen = trace.length;
    this.kin = buildShipKinematics(trace, this.shipId, this.shipType);
    this.cells.clear();
  }

  sample(t, out) {
    if (this.source) return this.source.sample(t, out);
    return sampleKinematics(this.kin, t, out);
  }

  cellIndex(t) { return Math.floor((t - this.phase) / RCS_TIMING.cell); }
  cellStart(c) { return this.phase + c * RCS_TIMING.cell; }

  // Resolve a whole cell at once. A dodge gets the side nozzles first,
  // then roll, then pitch/yaw. Roll can happen with a stationary nose.
  _valves(p, tc, mode, roll, tx, ty, maxOn) {
    const { level, on } = p;
    const pair = (a, b, power, duration) => {
      level[a] = level[b] = power;
      on[a] = on[b] = duration;
    };
    if (!p.trim && Math.abs(roll) > 0.1) {
      const duration = RCS_TIMING.minPulse +
        (RCS_TIMING.rollPulse - RCS_TIMING.minPulse) * Math.min(1, Math.abs(roll));
      for (const [a, b, sense] of this.pairs.roll) {
        if (roll * sense <= 0) continue;
        pair(a, b, Math.min(1, 0.45 + Math.abs(roll)), duration);
        maxOn = Math.max(maxOn, duration);
      }
    } else if (!p.trim) {
      // Split, don't duplicate, the impulse. The two parallel valves
      // share the radial's timing and take a quarter each.
      for (const [radial, a, b] of this.pairs.parallel) {
        if (!on[radial]) continue;
        pair(a, b, level[radial] * 0.25, on[radial]);
        level[radial] *= 0.5;
      }
    }

    // Ignition / cutoff can be partway through a staggered pulse cell.
    // Use the recorded edge itself, never a lookahead into the next burn.
    const k = this.source ? null : this.kin;
    if (k?.n && this.pairs.drive.length) {
      const i = frameAt(k, tc);
      for (let j = k.t[i] < tc ? i + 1 : i; j < k.n && k.t[j] < tc + RCS_TIMING.cell; j++) {
        if (!k.drive[j]) continue;
        for (const [a, b, sense] of this.pairs.drive) {
          if (sense !== k.drive[j]) continue;
          pair(a, b, 0.65, 0.26);
          p.axialStart = k.t[j] - tc;
        }
        break;
      }
    }
    if (p.axialStart == null && (p.kick || mode === MODE_RCS) && maxOn > 0) {
      // Short cross-beam assist on the hardest turns and reversals.
      for (const [a, b, x, y] of this.pairs.axial) {
        const torque = x * tx + y * ty;
        if (torque > 0.45) pair(a, b, Math.min(0.7, torque * 0.68), Math.min(maxOn, 0.24));
      }
    }
    return maxOn;
  }

  /** Pulse plan for cell c: shared start offset, per-jet on-time and level. */
  plan(c) {
    let p = this.cells.get(c);
    if (p) return p;
    const P = RCS_TIMING.cell;
    const n = this.jetCount;
    p = { start: 0, axialStart: null, trim: false, kick: false,
      on: new Float32Array(n), level: new Float32Array(n), active: [] };
    const tc = this.cellStart(c);
    const s = this.sample(tc, this._s);
    if (s.alive) {
      const mode = s.mode;
      const jink = s.jink || JINK_NONE;
      const roll = s.roll || 0;
      const lb = RCS_TIMING.kickLookback;
      const [dn, dp, df1, df2, dq, dqp, dr, drp, dx, dxp, tr] = this._dem;
      this._jetDemandAt(tc, dn);
      const [tx, ty] = this._d;
      this._jetDemandAt(tc - lb, dp);
      this._jetDemandAt(tc + 0.5, df1);
      this._jetDemandAt(tc + 1.0, df2);
      this._jetDemandAt(tc - P, dq);
      this._jetDemandAt(tc - P - lb, dqp);
      this._jetDemandAt(tc - 2 * P, dr);
      this._jetDemandAt(tc - 2 * P - lb, drp);
      let recentRise = 0;
      for (let k = 0; k < n; k++) {
        recentRise = Math.max(recentRise, riseOf(dq[k], dqp[k]), riseOf(dr[k], drp[k]));
      }
      if (jink) {
        // a battleship swinging onto a new jink every second or two would
        // otherwise kick every other cell
        for (let cc = 3; cc <= JINK.kickCells; cc++) {
          this._jetDemandAt(tc - cc * P, dx);
          this._jetDemandAt(tc - cc * P - lb, dxp);
          for (let k = 0; k < n; k++) recentRise = Math.max(recentRise, riseOf(dx[k], dxp[k]));
        }
      }
      const j = this._j;
      j.prevRise = recentRise;
      j.jink = jink;
      let maxOn = 0;
      for (let k = 0; k < n; k++) {
        j.now = dn[k]; j.prev = dp[k]; j.fut = Math.min(df1[k], df2[k]);
        planJet(j, mode, this._pj);
        p.on[k] = this._pj.on;
        p.level[k] = this._pj.level;
        maxOn = Math.max(maxOn, p.on[k]);
        if (mode === MODE_TV && this._pj.on >= JINK.kick && this._pj.level >= JINK.kickLevel) p.kick = true;
      }
      if (jink === JINK_DODGE) {
        // Lateral trims: the side nozzles push toward where the nose is
        // sweeping (the torch's thrust is about to point there) - with
        // each jink kick, and as sparse short pulses while it sweeps fast.
        // The main drive does the dodging; this is the trim layer
        const w = bodySwing(this.sample(tc + 0.4, this._s2), this._w);
        const rate = Math.hypot(w[0], w[1]);
        const cap = (mode === MODE_RCS ? this.att.wrcs : this.att.wtv) * DEG;
        const sweep = smooth(JINK.sweep[0], JINK.sweep[1], rate / cap);
        let on = 0, level = 0;
        if (p.kick && rate > 0) {
          on = JINK.trimOn;
          level = JINK.trimLevel;
        } else if (sweep > 0 && hash01(this.seed, c, 21) < 0.12 + 0.2 * sweep) {
          on = RCS_TIMING.minPulse + 0.08 * sweep;
          level = 0.25 + 0.15 * sweep;
        }
        if (on > 0) {
          jetTrims(this.trimTable, w[0] / rate, w[1] / rate, tr);
          for (let k = 0; k < n; k++) {
            if (tr[k] < 0.05) continue;
            p.trim = true;
            p.on[k] = Math.max(p.on[k], on);
            p.level[k] = Math.max(p.level[k], level * tr[k]);
          }
          maxOn = Math.max(maxOn, on);
        }
      }
      if (maxOn === 0 && Math.abs(roll) <= 0.1) {
        // Attitude hold: an occasional blip on a random couple, more often
        // while the ship holds armour on a threat or jinks
        const rate = jink === JINK_FACE ? 0.25 : jink === JINK_DODGE ? 0.1 : 0.05;
        if (hash01(this.seed, c, 7) < rate) {
          const th = hash01(this.seed, c, 8) * Math.PI * 2;
          const dh = this._dem[0];
          jetDemands(this.axes, Math.cos(th), Math.sin(th), dh);
          for (let k = 0; k < n; k++) {
            if (dh[k] > 0.6) { p.on[k] = RCS_TIMING.minPulse; p.level[k] = 0.5; }
          }
          maxOn = RCS_TIMING.minPulse;
        }
      }
      maxOn = this._valves(p, tc, mode, roll, tx, ty, maxOn);
      p.start = maxOn < P ? (P - maxOn) * hash01(this.seed, c, 3) : 0;
      for (let i = 0; i < n; i++) if (p.on[i] > 0) p.active.push(i);
    }
    this.cells.set(c, p);
    if (this.cells.size > 48) {
      for (const key of this.cells.keys()) {
        if (key < c - 8 || key > c + 8) this.cells.delete(key);
      }
    }
    return p;
  }

  /** Sample only scheduled valves, once per emission slot for the ship. */
  sampleJets(t) {
    const c = this.cellIndex(t);
    const levels = this.levels.fill(0);
    this.firingCount = 0;
    if (!this.source && this.kin?.n && !this.kin.alive[frameAt(this.kin, t)]) return levels;
    for (let cc = c; cc >= c - 1; cc--) {
      const p = this.plan(cc);
      const tau = t - this.cellStart(cc);
      for (const k of p.active) {
        const opposite = this.pairs.opposite[k];
        if (cc !== c && opposite >= 0 && levels[opposite] > 0) continue;
        const start = p.axialStart != null && this.roles[k] === ROLE_AXIAL ? p.axialStart : p.start;
        const e = p.level[k] * pulseEnvelope(tau - start, p.on[k]);
        if (e <= levels[k]) continue;
        if (!levels[k]) this.firing[this.firingCount++] = k;
        levels[k] = e;
      }
    }
    return levels;
  }

  /** Jet k intensity 0..1 at battle time t (no flicker). */
  intensity(t, k) {
    return this.sampleJets(t)[k];
  }

  flicker(t, k) {
    const s = this.seed * 0.001 + k * 1.7;
    return 0.8 + 0.12 * Math.sin(t * 71.3 + s) + 0.08 * Math.sin(t * 157.1 + s * 2.3);
  }
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------
const ADDITIVE = {
  transparent: true,
  depthWrite: false,
  blending: THREE.CustomBlending,
  blendSrc: THREE.OneFactor,
  blendDst: THREE.OneFactor,
  blendEquation: THREE.AddEquation
};

/** Unit bounding cone of one jet, capped, z 0 (nozzle) .. 1; the vertex shader shapes it. */
function jetGeometry() {
  const g = new THREE.CylinderGeometry(1, 1, 1, 8, 1, false);
  g.rotateX(Math.PI / 2);
  g.translate(0, 0, 0.5);
  g.deleteAttribute('normal');
  g.deleteAttribute('uv');
  return g;
}

// The instance frame is one thruster block across and the jet's reach long.
// Shading happens in blocks, with the plume axis down -Z like the torch's,
// so both share the chord and depth code (PlumeProfile.PLUME_RAY_GLSL).
const jetVertex = /* glsl */`
  attribute vec4 aJet;          // intensity, spread of the cone, seed, opening 0..1
  uniform float uPixelWorld;
  varying vec3 vPos;
  varying vec3 vCam;
  varying vec4 vCone;           // bounding radius at the nozzle, slope, length (blocks); camera inside
  varying vec4 vJet;
  varying float vBlock;         // scene units per block
  #include <common>
  #include <logdepthbuf_pars_vertex>
  void main() {
    vec3 X = instanceMatrix[0].xyz, Y = instanceMatrix[1].xyz, Z = instanceMatrix[2].xyz;
    float b = max(length(X), 1e-9), L = max(length(Z), 1e-9), len = L / b;
    vec3 d = cameraPosition - modelMatrix[3].xyz - instanceMatrix[3].xyz;
    vCam = vec3(dot(d, X) / (b * b), dot(d, Y) / (b * b), -dot(d, Z) / (L * b));
    float px = 2.0 * uPixelWorld;
    float R0 = ${(JET_BLOCKS.mouth * 1.25).toFixed(4)} + px * length(vCam);
    float TB = ${(JET_BLOCKS.cone * 1.45).toFixed(4)} * aJet.y / len + px;
    float s = position.z * len;
    vec2 q = position.xy * (1.09 * (R0 + TB * s));     // the octagon circumscribes the cone
    vPos = vec3(q, -s);
    vJet = aJet;
    vBlock = b;
    float sc = -vCam.z;
    float inside = (sc > -0.3 && sc < len + 0.3 && length(vCam.xy) < 1.09 * (R0 + TB * clamp(sc, 0.0, len)) + 0.3) ? 1.0 : 0.0;
    vCone = vec4(R0, TB, len, inside);
    gl_Position = projectionMatrix * modelViewMatrix * instanceMatrix * vec4(q, position.z, 1.0);
    #include <logdepthbuf_vertex>
  }
`;

const jetFragment = /* glsl */`
  uniform float uTime;          // battle time
  uniform float uPixelWorld;
  uniform vec3 uCore;
  uniform vec3 uLance;
  uniform vec3 uIon;
  varying vec3 vPos;
  varying vec3 vCam;
  varying vec4 vCone;
  varying vec4 vJet;
  varying float vBlock;
  #include <common>
  #include <logdepthbuf_pars_fragment>
  ${PLUME_RAY_GLSL}
  void main() {
    if (gl_FrontFacing == (vCone.w > 0.5)) discard;
    #include <logdepthbuf_fragment>
    vec3 toFrag = vPos - vCam;
    float reach = max(length(toFrag), 1e-9);
    vec3 rd = toFrag / reach;
    float t0, t1;
    plumeChord(vCam, rd, vCone.x, vCone.y, vCone.z, t0, t1);
    plumeDepth(t0, reach);
    float dd = max(dot(rd.xy, rd.xy), 1e-6);
    float sinT = sqrt(dd);
    float tm = clamp(-dot(vCam.xy, rd.xy) / dd, t0, t1);
    vec3 q = vCam + rd * tm;
    float s = max(-q.z, 0.0), z = s / vCone.z, r = length(q.xy);
    float px = uPixelWorld * tm;
    // toward an end-on view the ray runs along the jet: a little deeper, never a wash
    float gain = min(1.0 / sinT, 2.2);
    float tip = 1.0 - smoothstep(0.55, 1.0, z);

    // The lance: a slim confined beam. The packets running down it are the
    // emitter's own pulsing, on battle time.
    float w = max(${JET_BLOCKS.lance.toFixed(4)} * (1.0 + 0.6 * z), 0.75 * px);
    float beat = 0.86 + 0.14 * cos(6.28318 * (z * 9.0 - uTime * 13.0 + vJet.z));
    float lance = exp(-r * r / (w * w)) * exp(-2.4 * z) * tip * beat;
    // the root: white where the beam leaves the emitter, gone a block or two out
    float wn = max(${(JET_BLOCKS.lance * 1.7).toFixed(4)}, 0.9 * px);
    float root = exp(-r * r / (wn * wn) - 11.0 * z);
    // the ionised cone: a thin shell, so its edge is brighter than its face
    float open = ${JET_BLOCKS.cone.toFixed(4)} * vJet.y * vJet.w;
    float rc = ${JET_BLOCKS.mouth.toFixed(4)} + open * z * (2.0 - z);
    float e = (r - rc) / (0.035 + 0.12 * rc + 0.7 * px);
    float ion = (exp(-e * e) + 0.3 * exp(-1.5 * r * r / (rc * rc))) * exp(-4.2 * z) * tip;

    vec3 col = mix(uLance, uCore, exp(-9.0 * z)) * (2.4 * lance)
      + uCore * (1.6 * root) + uIon * (0.5 * ion);
    gl_FragColor = vec4(col * (vJet.x * gain * smoothstep(0.0, 0.12, s + 0.06)), 1.0);
  }
`;

const ionVertex = /* glsl */`
  attribute vec4 aPos;          // xyz offset from the mesh origin, w size (<0: emitter glint)
  attribute vec4 aCol;          // rgb premultiplied, w rotation
  uniform float uPixelWorld;
  varying vec2 vUv;
  varying vec3 vCol;
  varying float vKind;
  #include <common>
  #include <logdepthbuf_pars_vertex>
  void main() {
    vec4 mv = modelViewMatrix * vec4(aPos.xyz, 1.0);
    float s = abs(aPos.w);
    // a glint is never lost between pixels: the pair that fires stays readable
    if (aPos.w < 0.0) s = max(s, 7.0 * uPixelWorld * length(mv.xyz));
    float c = cos(aCol.w), sn = sin(aCol.w);
    mv.xy += vec2(c * position.x - sn * position.y, sn * position.x + c * position.y) * s;
    gl_Position = projectionMatrix * mv;
    vUv = uv;
    vCol = aCol.rgb;
    vKind = aPos.w < 0.0 ? 1.0 : 0.0;
    #include <logdepthbuf_vertex>
  }
`;

const ionFragment = /* glsl */`
  uniform sampler2D uGlow;
  varying vec2 vUv;
  varying vec3 vCol;
  varying float vKind;
  #include <logdepthbuf_pars_fragment>
  void main() {
    #include <logdepthbuf_fragment>
    float a;
    if (vKind > 0.5) {
      // hard emitter point with a small cross, like light off a machined edge
      vec2 p = abs(vUv * 2.0 - 1.0);
      float r2 = dot(p, p);
      float fade = max(1.0 - r2, 0.0);
      a = 2.4 * exp(-70.0 * r2) + 0.22 * exp(-9.0 * r2)
        + 0.55 * (exp(-46.0 * p.y - 4.5 * p.x) + 0.6 * exp(-46.0 * p.x - 6.5 * p.y));
      a *= fade * fade;
    } else a = texture2D(uGlow, vUv).a;
    gl_FragColor = vec4(vCol * a, 1.0);
  }
`;

const MAX_JETS = 256;      // one instance per firing jet
const MAX_IONS = 2048;     // ion shimmer + emitter glints
const _zAxis = new THREE.Vector3(0, 0, 1);

/** The emitter's own fast stepping, 1 at rest: three hard levels on a 40 Hz grid of battle time. */
export function emitterStep(t, seed, k) {
  return 1 - 0.13 * Math.floor(3 * hash01(seed, Math.floor(t * 40), k));
}

/**
 * Per-jet frames: hull-local nozzle exit `pos`, outward axis `dir`, the
 * rotation `q` taking the plume's +Z onto it and a lateral basis u, v.
 * A jet instance is compose(pos, q, (block, block, len)) in hull space, so
 * it starts on the nozzle mouth and streams out along the mount's axis.
 */
export function jetFrames(mounts) {
  return mounts.map(m => {
    const pos = new THREE.Vector3(vx(m.pos, 0), vx(m.pos, 1), vx(m.pos, 2));
    const dir = new THREE.Vector3(vx(m.dir, 0), vx(m.dir, 1), vx(m.dir, 2)).normalize();
    const q = new THREE.Quaternion().setFromUnitVectors(_zAxis, dir);
    const u = new THREE.Vector3(1, 0, 0).applyQuaternion(q);
    const v = new THREE.Vector3(0, 1, 0).applyQuaternion(q);
    return { pos, dir, q, u, v };
  });
}

/** Hull-space instance of one jet `len` long: a block across, its origin on the nozzle mouth. */
export function jetInstanceMatrix(frame, dims, len, out, _s = new THREE.Vector3()) {
  return out.compose(frame.pos, frame.q, _s.set(dims.block, dims.block, len));
}

/** Drawn length of a jet at level I (0..1) with `run` clear ahead of the nozzle: it retracts as the valve closes. */
export function jetLength(dims, I, run = Infinity) {
  return Math.min(dims.reach, 0.94 * run) * (0.3 + 0.7 * Math.sqrt(Math.max(0, Math.min(1, I))));
}

/**
 * Scene-side RCS renderer. One instanced draw for every jet in the battle
 * (a small bounding cone each, shaded analytically) and one instanced
 * billboard draw for the ion shimmer and the emitter glints, both
 * positioned relative to the camera so float32 stays precise at battle
 * distances. No lights.
 */
export class RcsSystem {
  constructor(ctx) {
    this.ctx = ctx;
    this.planners = new Map();
    this.sources = new Map();
    this.enabled = true;

    const jetMat = new THREE.ShaderMaterial({
      uniforms: {
        uTime: { value: 0 },
        uPixelWorld: Ribbon.pixelWorld,
        uCore: { value: new THREE.Color(0.72, 0.95, 1.0) },
        uLance: { value: new THREE.Color(0.20, 0.36, 1.0) },
        uIon: { value: new THREE.Color(0.34, 0.22, 1.0) }
      },
      vertexShader: jetVertex,
      fragmentShader: jetFragment,
      side: THREE.DoubleSide,
      ...ADDITIVE
    });
    // One pass for both faces: the shader keeps exactly one of them
    jetMat.forceSinglePass = true;
    const jetGeom = jetGeometry();
    this.jetAttr = new THREE.InstancedBufferAttribute(new Float32Array(MAX_JETS * 4), 4);
    this.jetAttr.setUsage(THREE.DynamicDrawUsage);
    jetGeom.setAttribute('aJet', this.jetAttr);
    this.jets = new THREE.InstancedMesh(jetGeom, jetMat, MAX_JETS);
    this.jets.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.jets.frustumCulled = false;
    this.jets.renderOrder = 22;
    this.jets.count = 0;
    this.jets.name = 'rcsJets';

    const base = new THREE.PlaneGeometry(1, 1);
    const pg = new THREE.InstancedBufferGeometry();
    pg.index = base.index;
    pg.setAttribute('position', base.attributes.position);
    pg.setAttribute('uv', base.attributes.uv);
    this.ionPos = new THREE.InstancedBufferAttribute(new Float32Array(MAX_IONS * 4), 4);
    this.ionCol = new THREE.InstancedBufferAttribute(new Float32Array(MAX_IONS * 4), 4);
    this.ionPos.setUsage(THREE.DynamicDrawUsage);
    this.ionCol.setUsage(THREE.DynamicDrawUsage);
    pg.setAttribute('aPos', this.ionPos);
    pg.setAttribute('aCol', this.ionCol);
    pg.instanceCount = 0;
    const ionMat = new THREE.ShaderMaterial({
      uniforms: {
        uGlow: { value: getGlowTexture() },
        uPixelWorld: Ribbon.pixelWorld
      },
      vertexShader: ionVertex,
      fragmentShader: ionFragment,
      side: THREE.FrontSide,
      ...ADDITIVE
    });
    this.ions = new THREE.Mesh(pg, ionMat);
    this.ions.frustumCulled = false;
    this.ions.renderOrder = 26;
    this.ions.name = 'rcsIons';

    // Visible at construction so SceneManager.warmUp compiles both programs
    ctx.scene.add(this.jets);
    ctx.scene.add(this.ions);

    this._origin = new THREE.Vector3();
    this._m = new THREE.Matrix4();
    this._m2 = new THREE.Matrix4();
    this._shipM = new THREE.Matrix4();
    this._q = new THREE.Quaternion();
    this._qc = new THREE.Quaternion();
    this._qe = new THREE.Quaternion();
    this._v = new THREE.Vector3();
    this._w = new THREE.Vector3();
    this._p = new THREE.Vector3();
    this._s = newSample();
    this._bx = [0, 0, 0];
    this._by = [0, 0, 0];
    this._basis = new THREE.Matrix4();
    this._X = new THREE.Vector3();
    this._Y = new THREE.Vector3();
    this._Z = new THREE.Vector3();
    this._one = new THREE.Vector3(1, 1, 1);
    this._scl = new THREE.Vector3(1, 1, 1);
    this._nj = 0;   // _updateShip's running instance counts
    this._np = 0;
  }

  /**
   * Drive a ship's jets from a scripted source instead of the recording
   * (showroom hulls). source.sample(t, out) fills a newSample()-shaped
   * object; pass null to go back to the trace.
   */
  setSource(shipId, source) {
    if (source) this.sources.set(shipId, source); else this.sources.delete(shipId);
    const p = this.planners.get(shipId);
    if (p) { p.source = source || null; p.cells.clear(); }
  }

  /** Hull-local jets for a ship: the hull's own mounts, else raycast quads. */
  _mountsFor(ship) {
    const ud = ship.userData;
    if (Array.isArray(ud.rcsMounts) && ud.rcsMounts.length) {
      return ud.rcsMounts.map(m => ({
        pos: [vx(m.pos, 0), vx(m.pos, 1), vx(m.pos, 2)],
        dir: new THREE.Vector3(vx(m.dir, 0), vx(m.dir, 1), vx(m.dir, 2)).normalize().toArray()
      }));
    }
    const L = ud.size?.length || 8;
    const W = ud.size?.width || 1.6;
    let meshes = ship.children.filter(c => c.isMesh && c.name.startsWith('hull_'));
    if (!meshes.length) meshes = ship.children.filter(c => c.isMesh);
    const box = new THREE.Box3();
    for (const m of meshes) {
      if (!m.geometry.boundingBox) m.geometry.computeBoundingBox();
      box.union(m.geometry.boundingBox);
    }
    let zN = 0.4 * L, zT = -0.4 * L;
    if (!box.isEmpty()) {
      const len = box.max.z - box.min.z;
      zN = box.max.z - 0.12 * len;
      zT = box.min.z + 0.15 * len;
    }
    const mat = new THREE.MeshBasicMaterial({ side: THREE.DoubleSide });
    const proxies = meshes.map(m => new THREE.Mesh(m.geometry, mat));
    const ray = new THREE.Raycaster();
    const far = W * 4 + 1;
    const radius = (z, d) => {
      if (!proxies.length) return null;
      for (const zz of [z, z * 0.9, z * 0.8]) {
        ray.set(new THREE.Vector3(d[0] * far, d[1] * far, zz), new THREE.Vector3(-d[0], -d[1], 0));
        ray.far = far;
        const hit = ray.intersectObjects(proxies, false)[0];
        if (hit) return (far - hit.distance) + W * 0.015;
      }
      return null;
    };
    const mounts = defaultRcsMounts(L, W, zN, zT, radius);
    mat.dispose();
    return mounts;
  }

  _plannerFor(shipId, ship) {
    let p = this.planners.get(shipId);
    if (p && p.group === ship) return p;
    const mounts = this._mountsFor(ship);
    // Plumes sized from the thruster block, which is one physical size on
    // every hull: a dreadnought's jets match a corvette's. Nozzles whose
    // plume would run into the hull's own fittings never fire
    const dims = jetDims(ship.userData.size?.length || 8);
    const roles = jetRoles(mounts, jetClearance(mounts, ship.userData.parts, dims.len), dims.len);
    // how far the longer lance may reach is its own question: the answer
    // must never change which nozzles the planner has to fire with
    const run = jetClearance(mounts, ship.userData.parts, dims.reach);
    p = new RcsPlanner({ shipId, shipType: ship.userData.shipType, mounts, roles, source: this.sources.get(shipId) });
    p.group = ship;
    p.dims = dims;
    p.run = run;
    p.jetFrames = jetFrames(mounts);
    this.planners.set(shipId, p);
    return p;
  }

  /**
   * @param {Map<string, THREE.Group>} ships  SceneManager.ships
   * @param {Array} trace                     recording sim_trace
   * @param {number} time                     battle time
   */
  update(ships, trace, time) {
    let nj = 0, np = 0;
    const cam = this.ctx.camera;
    this._origin.copy(cam.position);
    this.jets.position.copy(this._origin);
    this.ions.position.copy(this._origin);
    this.jets.material.uniforms.uTime.value = time;

    if (this.enabled && ships) {
      for (const [shipId, ship] of ships) {
        if (!ship.visible) continue;
        const px = (this.ctx.pixelsPerKm?.(ship.position) ?? Infinity) * (ship.userData.k ?? 1);
        const length = ship.userData.size?.length ?? 8;
        // A subpixel pod in the fleet overview needs neither a trace
        // rebuild nor an ion history. Both reconstruct on zooming in.
        if (px * length < 32) continue;
        const planner = this._plannerFor(shipId, ship);
        if (!planner.source) {
          if (!trace || !trace.length) continue;
          planner.setTrace(trace);
        }
        this._updateShip(planner, ship, time, nj, np, px * planner.dims.block);
        nj = this._nj; np = this._np;
      }
    }

    this.jets.count = nj;
    this.jets.visible = nj > 0;
    if (nj > 0) {
      uploadPrefix(this.jets.instanceMatrix, nj);
      uploadPrefix(this.jetAttr, nj);
    }
    this.ions.geometry.instanceCount = np;
    this.ions.visible = np > 0;
    if (np > 0) {
      uploadPrefix(this.ionPos, np);
      uploadPrefix(this.ionCol, np);
    }
  }

  /** Recorded body orientation at time t (lookAt basis of the traced heading). */
  _traceQuat(planner, t, out) {
    const s = planner.sample(t, this._s);
    lookAtBasis(s.fwd, this._bx, this._by, s.up);
    this._X.fromArray(this._bx);
    this._Y.fromArray(this._by);
    this._Z.fromArray(s.fwd);
    this._basis.makeBasis(this._X, this._Y, this._Z);
    return out.setFromRotationMatrix(this._basis);
  }

  /** Write a ship's jets from instance nj and billboards from np; the new counts land in _nj/_np. */
  _updateShip(planner, ship, time, nj, np, blockPx = Infinity) {
    const frames = planner.jetFrames;
    const dims = planner.dims;
    // Mounts and jet sizes are hull-kit units: drawn at the hull's draw
    // scale for this frame (render/Scale.js), like the hull itself
    const hk = ship.userData.k ?? 1;
    this._shipM.compose(ship.position, ship.quaternion, this._scl.setScalar(hk));
    this._shipM.setPosition(
      ship.position.x - this._origin.x,
      ship.position.y - this._origin.y,
      ship.position.z - this._origin.z);

    // --- live jets: lances + emitter glints --------------------------------
    const jm = this.jets.instanceMatrix.array;
    const ja = this.jetAttr.array;
    const pp = this.ionPos.array;
    const pc = this.ionCol.array;
    const levels = planner.sampleJets(time);
    const live = !ship.userData.dyingNow && !ship.userData.destroyed;
    // under a handful of pixels the glint alone says it all
    const drawn = blockPx * dims.reach > 5 * dims.block;
    for (let i = 0; live && i < planner.firingCount; i++) {
      const k = planner.firing[i];
      const I = levels[k];
      if (I < 0.01) continue;
      // Lift quarter-power valves while preserving the sharp cutoff.
      const Ie = I * (1.9 - 0.9 * I) * emitterStep(time, planner.seed, k);
      const fr = frames[k];
      if (drawn && nj < MAX_JETS) {
        jetInstanceMatrix(fr, dims, jetLength(dims, I, planner.run?.[k]), this._m, this._v);
        this._m2.multiplyMatrices(this._shipM, this._m);
        this._m2.toArray(jm, nj * 16);
        ja[nj * 4] = Ie;
        ja[nj * 4 + 1] = planner.roles[k] === ROLE_RADIAL ? 1 : 0.55;   // jets along the plating stay slim enough to clear it
        ja[nj * 4 + 2] = (k * 0.37 + planner.seed * 0.001) % 1;
        ja[nj * 4 + 3] = Math.min(1, 1.6 * I);
        nj++;
      }
      if (np < MAX_IONS) {
        this._p.copy(fr.dir).multiplyScalar(dims.block * 0.05).add(fr.pos).applyMatrix4(this._shipM);
        pp[np * 4] = this._p.x; pp[np * 4 + 1] = this._p.y; pp[np * 4 + 2] = this._p.z;
        pp[np * 4 + 3] = -dims.flash * hk * (0.55 + 0.45 * Ie);
        const g = 1.7 * Ie;
        pc[np * 4] = 0.62 * g; pc[np * 4 + 1] = 0.92 * g; pc[np * 4 + 2] = 1.0 * g;
        pc[np * 4 + 3] = 0;
        np++;
      }
    }

    // --- ion shimmer: re-derived from every emission slot still alive ------
    const dt = RCS_TIMING.ionSlot;
    const life = RCS_TIMING.ionLife;
    const j0 = Math.ceil((time - life) / dt);
    const j1 = Math.floor(time / dt);
    this._nj = nj;
    this._np = np;
    if (j1 < j0 || blockPx < 1.35) return;
    // correction from the traced to the rendered orientation (they differ
    // only if the interpolator smooths differently); applied to past poses
    this._traceQuat(planner, time, this._qc);
    this._qc.invert().premultiply(ship.quaternion);
    // Half-rate shimmer on small pods, still anchored to battle-time slots.
    const stride = blockPx < 3.5 ? 2 : 1;
    for (let j = Math.floor(j1 / stride) * stride; j >= j0 && np < MAX_IONS; j -= stride) {
      const te = j * dt;
      const age = time - te;
      let qReady = false;
      const past = planner.sampleJets(te);
      for (let i = 0; i < planner.firingCount && np < MAX_IONS; i++) {
        const k = planner.firing[i];
        const I = past[k];
        if (I < 0.06) continue;
        // faint pulses (trims, the vectored-turn assist) shed fewer ions
        if (I < 0.5 && hash01(planner.seed, j, k * 5) > 2 * I) continue;
        const h1 = hash01(planner.seed, j, k * 5 + 1);
        const lifeK = life * (0.5 + 0.5 * h1);
        if (age > lifeK) continue;
        if (!qReady) {
          this._traceQuat(planner, te, this._qe);
          this._qe.premultiply(this._qc);
          qReady = true;
        }
        const h2 = hash01(planner.seed, j, k * 5 + 2);
        const h3 = hash01(planner.seed, j, k * 5 + 3);
        const h4 = hash01(planner.seed, j, k * 5 + 4);
        const fr = frames[k];
        // shed along the lance, streaming on down the axis as it spreads
        const f = age / lifeK;
        const out = Math.min(dims.reach, 0.94 * (planner.run?.[k] ?? Infinity)) * (0.3 + 0.55 * h2 + 0.5 * f);
        const ang = h3 * Math.PI * 2;
        const off = dims.cone * (0.15 + 1.1 * f) * h4;
        this._p.copy(fr.pos).addScaledVector(fr.dir, out)
          .addScaledVector(fr.u, Math.cos(ang) * off)
          .addScaledVector(fr.v, Math.sin(ang) * off)
          .applyQuaternion(this._qe).multiplyScalar(hk);
        pp[np * 4] = this._p.x + ship.position.x - this._origin.x;
        pp[np * 4 + 1] = this._p.y + ship.position.y - this._origin.y;
        pp[np * 4 + 2] = this._p.z + ship.position.z - this._origin.z;
        pp[np * 4 + 3] = hk * dims.block * (0.7 + 2.0 * f);
        const a = I * (1 - f) * (1 - f) * 0.26 * stride;
        pc[np * 4] = a * 0.34;
        pc[np * 4 + 1] = a * (0.5 - 0.22 * f);
        pc[np * 4 + 2] = a;
        pc[np * 4 + 3] = 0;
        np++;
      }
    }
    this._np = np;
  }

  dispose() {
    this.ctx.scene.remove(this.jets);
    this.ctx.scene.remove(this.ions);
    this.jets.geometry.dispose();
    this.jets.material.dispose();
    this.ions.geometry.dispose();
    this.ions.material.dispose();
  }
}

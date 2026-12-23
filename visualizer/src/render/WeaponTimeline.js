// Recording-only weapon math. Units here are metres / seconds; the renderer
// converts to kilometres. No clock, random generator, or frame history.
import { buildTorpedoThrusters, tickAt } from './TorpedoRcs.js';
import { interpAttitude, lerpUp } from '../HullFrame.js';
import { localBasis, shipStateAt } from '../DamageTimeline.js';
import { shipHermite } from './LaunchSequence.js';
import { REAL_LENGTH_M } from '../TrackDisplay.js';
import { torpedoBody } from './TorpedoBody.js';

export const ION_LIFE = 1;
export const MISS_LIFE = 6;
/**
 * A torpedo that misses is resolved by the engine at its closest approach
 * and leaves the trace there. The viewer flies it on along its last
 * recorded velocity (engine lit or dark as recorded) for this long, fading
 * out (torpedoMissOpacity): long enough for the eye to follow it past the
 * ship up close, gone before it clutters a fleet view.
 */
export const TORPEDO_MISS_LIFE = 4;
/** A torpedo miss marker ("MISS 2.4 km · TANK DRY") shows this long from the closest approach. */
export const MISS_MARK_S = 4;
/** No marker for a round that never came closer than this to its target (a far cull). */
export const MISS_MARK_MAX_KM = 25;

/** Opacity 1..0 of a missed torpedo `age` s after its miss: monotonic, 0 from TORPEDO_MISS_LIFE. */
export function torpedoMissOpacity(age) {
  if (!(age > 0)) return 1;
  const f = Math.min(1, age / TORPEDO_MISS_LIFE);
  return (1 - f) * (1 - f);
}

/** Opacity of a miss marker `age` s after its closest approach: in fast, out over the last second. */
export function missMarkOpacity(age) {
  if (!(age >= 0) || age >= MISS_MARK_S) return 0;
  return Math.min(1, age / 0.15, (MISS_MARK_S - age) / 1);
}

/**
 * Marker text for a missed torpedo: distance of the closest approach and the
 * cause when the recording gives one (blinded seeker, empty tank, target
 * already dead, culled leaving the battle).
 */
export function missMarkText(cpaKm, cause) {
  const d = !Number.isFinite(cpaKm) ? '' : cpaKm >= 1 ? `${cpaKm.toFixed(1)} km`
    : cpaKm < 0.001 ? '< 1 m' : `${Math.round(cpaKm * 1000)} m`;
  const c = { blinded: 'BLINDED', dry: 'TANK DRY', lost: 'TARGET LOST', left: 'LEFT BATTLE' }[cause];
  return `MISS${d ? ` ${d}` : ''}${c ? ` · ${c}` : ''}`;
}
export const IMPACT_LIFE = 0.46;
/** Loader torpedo moments this module renders itself (main.js skips them). */
export const OWNED_MOMENTS = new Set(['seeker_kill', 'intercepted', 'destroyed', 'burnout']);
export const SHUTTER = 0.085;

/**
 * Body-frame (x forward, y port, z dorsal) vector -> world, for a ship
 * whose recorded nose is `fwd` and dorsal `up` (null: the viewer's
 * implicit roll, nose plus world +Z as near-dorsal). Writes out[0..2].
 */
export function bodyToWorld(fwd, up, v, out = [0, 0, 0]) {
  let fx = fwd?.[0] ?? 1, fy = fwd?.[1] ?? 0, fz = fwd?.[2] ?? 0;
  const fm = Math.hypot(fx, fy, fz) || 1;
  fx /= fm; fy /= fm; fz /= fm;
  let ux = up?.[0] ?? 0, uy = up?.[1] ?? 0, uz = up?.[2] ?? 1;
  let d = ux * fx + uy * fy + uz * fz;
  ux -= d * fx; uy -= d * fy; uz -= d * fz;
  let um = Math.hypot(ux, uy, uz);
  if (um < 1e-6) { ux = -fz; uy = 0; uz = fx; d = 0; um = Math.hypot(ux, uy, uz) || 1; }
  ux /= um; uy /= um; uz /= um;
  // port = up x forward
  const px = uy * fz - uz * fy, py = uz * fx - ux * fz, pz = ux * fy - uy * fx;
  const [x, y, z] = v;
  out[0] = fx * x + px * y + ux * z;
  out[1] = fy * x + py * y + uy * z;
  out[2] = fz * x + pz * y + uz * z;
  return out;
}

/**
 * The launch state of a sequence round (pass-5 torpedo_launched fields) at
 * its launch time `t`, from its ship's recorded state there: at its rack
 * round / cell (eject_pos_m turned with the hull), moving with the ship plus
 * the hull's spin at that point (omega x r) plus eject_speed_mps along
 * eject_dir, nose = the round's nose at rest turned with the hull. The
 * engine's own eject start (src/torpedo_launch.py); the trace's first frame
 * is one tick of straight drift from here. null without the fields.
 */
// Wave-chip ETA model. range / closure is only right for a round already at
// cruise speed: one still on its rack-to-ignition sequence (closure ~0) read
// "27664s", and one in its boost read several times too long. So: a round
// whose torch is lit (or about to light, after `holdS`) accelerates at the
// engine's 12 g up to its cruise closure, then coasts in at that speed. A
// coasting or blinded round keeps range / closure. Display only.
export const ETA_BOOST_MPS2 = 12 * 9.81;
export const ETA_CRUISE_MPS = 12500;          // sprint profile's closure floor
export const ETA_RESERVE_CRUISE_MPS = 8000;   // reserve profile's

/** Seconds until a round `range` m out and closing at `closure` m/s arrives. */
export function torpedoEta(range, closure, boosting, holdS = 0, cruise = ETA_CRUISE_MPS) {
  if (!(range > 0)) return 0;
  const v = Math.max(closure, 0);
  if (!boosting || v >= cruise) return v > 1 ? range / v : Infinity;
  const a = ETA_BOOST_MPS2;
  const coast = v * holdS;                    // drift during the hold, before the torch lights
  const left = Math.max(range - coast, 0);
  const t1 = (cruise - v) / a, d1 = v * t1 + 0.5 * a * t1 * t1;
  const fly = d1 >= left ? (-v + Math.sqrt(v * v + 2 * a * left)) / a : t1 + (left - d1) / cruise;
  return holdS + fly;
}

export function launchState(launch, ship, omega) {
  if (!launch?.ejectPos || !ship) return null;
  const r = bodyToWorld(ship.fwd, ship.up, launch.ejectPos);
  const e = bodyToWorld(ship.fwd, ship.up, launch.ejectDir || [0, 0, 0]);
  const n = bodyToWorld(ship.fwd, ship.up, launch.nose || [1, 0, 0]);
  const w = omega || [0, 0, 0], v = launch.speed ?? 10;
  const spin = [w[1] * r[2] - w[2] * r[1], w[2] * r[0] - w[0] * r[2], w[0] * r[1] - w[1] * r[0]];
  return {
    pos: [ship.pos[0] + r[0], ship.pos[1] + r[1], ship.pos[2] + r[2]],
    vel: [0, 1, 2].map(k => (ship.vel?.[k] || 0) + spin[k] + v * e[k]),
    nose: n
  };
}
/**
 * Torpedo misses that skip off the drawn plating ("duds"). A failed
 * roll at 100 m can be well inside a magnified corvette. Keep misses
 * within DUD_REACH_KM as candidates and test against the current
 * displayed hull size at render time (dudSkims).
 */
export const DUD_REACH_KM = 12;
/** Without a recorded closest approach, a failed roll at this P(hit) or more brushed the hull. */
export const DUD_P = 0.5;

/**
 * Whether dud moment `m` passed inside a drawn hull whose radius toward the
 * round is `radiusKm`: its recorded closest approach, else (no closest
 * approach recorded) a failed roll at P(hit) >= DUD_P.
 */
export function dudSkims(m, radiusKm) {
  if (Number.isFinite(m.closestKm)) return m.closestKm < radiusKm;
  return (m.probability ?? 0) >= DUD_P;
}

// ---------------------------------------------------------------------------
// Drawn flight paths against the drawn hull
//
// Older recordings did not put a gun hit on the hull's surface. A round that
// passes within HIT_TOLERANCE_M = 500 m of the hull (src/firecontrol.py:
// the dispersion envelope) rolls against its conversion probability; a
// success is a `hit` whose recorded impact_position is where the round
// entered that 500 m gate, a failure is a `miss` even when the recorded
// straight line runs through the hull. Recorded positions are therefore
// true, but neither the hit point nor the miss line respects the hull:
// measured on a 524-round gun fight, hit points lie a median 55 m (up to
// about 1.1 km) from the target's axis and 4 in 10 dispersion misses cross
// the real hull. With hulls drawn at real size that would show rounds
// stopping in empty space and passing through ships, so the DRAWN path
// converges on the recorded outcome. Aim hits at the first exposed plating,
// and take misses past the entire drawn hull. At high magnification a slow
// round can spend several seconds crossing that hull, so complete both
// adjustments before arrival and keep the final approach straight.
// ---------------------------------------------------------------------------
/** Seconds of flight over which a drawn path converges on its drawn end. */
export const TERMINAL_BEND_S = 3;
/** Engine hull radius per hull length (src/geometry.py RADIUS_TO_LENGTH_RATIO). */
export const HULL_RADIUS_PER_LENGTH = 1 / 8;
/** A missing slug is drawn at least this many hull radii (+ MISS_CLEAR_M) from the axis. */
export const MISS_CLEAR_RADII = 2.2;
// Allow for the width of the kit's outer plating and a torpedo's casing.
export const SKIM_CLEAR_RADII = 1.8;
export const MISS_CLEAR_M = 4;

/** Hull radii needed to include the frigate's transverse barrels and the
 * siege gun. Both reach a third of a hull length from the axis segment. */
export function clearanceRadii(type, base) {
  return type === 'frigate' || type === 'dreadnought_siege'
    ? Math.max(base, 1 / (3 * HULL_RADIUS_PER_LENGTH)) : base;
}

const smooth01 = (u) => (u <= 0 ? 0 : u >= 1 ? 1 : u * u * (3 - 2 * u));

/**
 * Closest pass of round `tr` to ship track `ship` between t0 and t1, both
 * tracks linear between samples (the round ballistic past its last one):
 * {t, rel: [3] round - ship (m), dir: [3] unit relative travel, axis: [3]
 * ship nose at t}, or null.
 */
export function closestPass(tr, ship, t0, t1) {
  if (!(t1 > t0) || !tr.samples.length || !ship.samples.length) return null;
  const times = [t0, t1];
  for (const smp of ship.samples) if (smp.t > t0 && smp.t < t1) times.push(smp.t);
  for (const smp of tr.samples) if (smp.t > t0 && smp.t < t1) times.push(smp.t);
  times.sort((a, b) => a - b);
  const A = makeSample(), B = makeSample();
  const rel = (t, out) => {
    sampleTrack(tr, t, A); sampleTrack(ship, t, B);
    out[0] = A.pos[0] - B.pos[0]; out[1] = A.pos[1] - B.pos[1]; out[2] = A.pos[2] - B.pos[2];
    return out;
  };
  let best = null;
  let pa = rel(times[0], [0, 0, 0]);
  for (let i = 1; i < times.length; i++) {
    const ta = times[i - 1], tb = times[i];
    const pb = rel(tb, [0, 0, 0]);
    if (tb - ta > 1e-9) {
      const d = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
      const dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
      const u = dd > 0 ? Math.max(0, Math.min(1, -(pa[0] * d[0] + pa[1] * d[1] + pa[2] * d[2]) / dd)) : 0;
      const r = [pa[0] + d[0] * u, pa[1] + d[1] * u, pa[2] + d[2] * u];
      const dist = Math.hypot(r[0], r[1], r[2]);
      if (!best || dist < best.dist) {
        const dl = Math.sqrt(dd);
        best = { t: ta + (tb - ta) * u, speed: dl / (tb - ta), dist, rel: r, dir: dl > 0 ? [d[0] / dl, d[1] / dl, d[2] / dl] : [0, 0, 1] };
      }
    }
    pa = pb;
  }
  if (!best) return null;
  sampleTrack(ship, best.t, B);
  const fl = Math.hypot(B.fwd[0], B.fwd[1], B.fwd[2]) || 1;
  best.axis = [B.fwd[0] / fl, B.fwd[1] / fl, B.fwd[2] / fl];
  return best;
}

/**
 * How a straight pass (closestPass) clears a hull: the engine's capsule -
 * the axis segment of `lengthM` along `pass.axis`, centred on the ship
 * (src/simulation.py _projectile_miss_margin_m). Returns {separation (m,
 * flight line to axis segment), normal: [3] unit, from the axis toward the
 * line}; a line through the axis gets a normal square to both, its side
 * picked by `seed` (0..1).
 */
export function passClearance(pass, lengthM, seed = 0) {
  const r = pass.rel, d = pass.dir, a = pass.axis, h = lengthM / 2;
  const dot = (x, y) => x[0] * y[0] + x[1] * y[1] + x[2] * y[2];
  const da = dot(d, a), denom = 1 - da * da;
  let sAx;
  if (denom < 1e-12) sAx = Math.max(-h, Math.min(h, dot(r, a)));
  else sAx = Math.max(-h, Math.min(h, (dot(r, a) - dot(r, d) * da) / denom));
  const to = [r[0] - a[0] * sAx, r[1] - a[1] * sAx, r[2] - a[2] * sAx];
  const t = -dot(to, d);
  const sep = [to[0] + d[0] * t, to[1] + d[1] * t, to[2] + d[2] * t];
  const q = Math.hypot(sep[0], sep[1], sep[2]);
  if (q > 1e-6) return { separation: q, normal: [sep[0] / q, sep[1] / q, sep[2] / q] };
  // dead through the axis: step aside square to the flight line and the axis
  let n = [d[1] * a[2] - d[2] * a[1], d[2] * a[0] - d[0] * a[2], d[0] * a[1] - d[1] * a[0]];
  let nl = Math.hypot(n[0], n[1], n[2]);
  if (nl < 1e-6) { n = Math.abs(d[1]) < 0.9 ? [-d[2], 0, d[0]] : [0, d[2], -d[1]]; nl = Math.hypot(n[0], n[1], n[2]) || 1; }
  const sign = seed < 0.5 ? 1 : -1;
  return { separation: 0, normal: [sign * n[0] / nl, sign * n[1] / nl, sign * n[2] / nl] };
}

/**
 * Keep the original pass for camera changes. A line well clear of a real
 * hull can pass straight through its magnified bow or stern.
 */
export function missClearance(tr, ship, lengthM, t0, t1, clearRadii = MISS_CLEAR_RADII) {
  const pass = closestPass(tr, ship, t0, t1);
  if (!pass) return null;
  const need = clearRadii * lengthM * HULL_RADIUS_PER_LENGTH + MISS_CLEAR_M;
  return scalePass({ ...pass, seed: tr.seed, start: tr.start, t1: pass.t, lengthM, need, m: 1, d: [0, 0, 0] });
}

/** Recompute the lateral offset and approach only when the draw scale changes. */
function scalePass(ps) {
  const m = Math.max(1, ps.m);
  if (ps.applied === m) return ps;
  ps.applied = m;
  const length = ps.lengthM * m, need = ps.need * m;
  const crossing = ps.speed > 0 ? length / ps.speed : 0;
  ps.t0 = Math.max(ps.start, ps.t1 - Math.max(TERMINAL_BEND_S, 2 * crossing));
  ps.straight = ps.t1 - Math.min(crossing * 0.7, (ps.t1 - ps.t0) * 0.4);
  ps.d.fill(0);
  if (ps.dist > length / 2 + need) return ps;
  const { separation, normal } = passClearance(ps, length, ps.seed);
  const push = need - separation;
  if (push > 0) for (let k = 0; k < 3; k++) ps.d[k] = normal[k] * push;
  return ps;
}

export function seedFor(id) {
  let h = 2166136261;
  for (let i = 0; i < id.length; i++) h = Math.imul(h ^ id.charCodeAt(i), 16777619);
  return (h >>> 0) / 4294967296;
}

export function tracerLength(speed, pixelWorld, age = Infinity) {
  // A virtual shutter, bounded by flight age and a small screen-space floor.
  if (!(speed > 0)) return 0;
  return Math.min(speed * Math.max(0, age), Math.max(speed * SHUTTER, pixelWorld * 7));
}

export function missOpacity(age) {
  const f = Math.max(0, Math.min(1, age / MISS_LIFE));
  return (1 - f) * (1 - f);
}

export function beamPulse(time, start, end, seed) {
  if (time < start || time > end + 1) return 0;
  const envelope = Math.min(1, (time - start) / 0.08 + 0.25, (end + 1 - time) / 0.18);
  const pulse = 0.72 + 0.28 * Math.pow(0.5 + 0.5 * Math.sin(time * 43 + seed * 71), 3);
  return envelope * pulse * (0.94 + 0.06 * Math.sin(time * 113 + seed * 19));
}

export function torpedoPower(a, b, dt, range, closure, disabled = false) {
  // A blind round that records its attitude also records what its motor does
  if (b?.disabled && b.up) return b.thr > 0 ? 0.42 : 0;
  if (disabled || a.disabled) return 0;
  // Thruster telemetry: `b` (the frame that closes this interval) records
  // the main throttle of exactly this tick. An RCS trim also burns fuel, so
  // fuel use alone would light the plume for it.
  if (b && b.thr !== undefined && !(b.thr > 0)) return 0;
  const lit = b && b.thr > 0;
  // Positive telemetry takes precedence even if rounded fuel reads zero.
  if (lit && typeof b.term === 'boolean') return b.term ? 1 : 0.42;
  if (!lit && !(a.dv_remaining > 0)) return 0;
  const burn = dt > 0 ? ((a.dv_remaining ?? 0) - (b.dv_remaining ?? 0)) / dt : 0;
  const phase = String(a.phase || a.guidance_phase || a.guidance_mode || '').toLowerCase();
  if (phase.includes('coast') || a.thrusting === false) return 0;
  if (!lit && burn <= 0.002 && a.thrusting !== true) return 0;
  if (phase.includes('cruise') || phase.includes('intercept')) return 0.42;
  // Old recordings have only fuel consumption. Infer the terminal phase
  // from current geometry, never from a future hit or from render history.
  const terminal = phase.includes('terminal') || phase.includes('proportional')
    || (closure > 0 && (range < 50000 || range / closure < 6
      || (closure >= 12000 && range / closure < 20)));
  return terminal ? 1 : 0.42;
}

// Visual incandescence, in the range 0..1. Cache the colour at tick
// boundaries so a direct seek sees the same afterglow as playback.
const coolBell = (heat, seconds) => heat * Math.exp(-seconds / 5.5);

function bellTick(tr, i, heat, time) {
  const start = i ? tr.samples[i - 1].t : tr.start;
  const from = Math.max(start, tr.ignitionAt ?? start);
  const to = tr.body ? time : Math.min(time, tr.disabledAt);
  if (to <= from) return coolBell(heat, time - start);
  const b = tr.samples[i].state;
  const a = i ? tr.samples[i - 1].state : b;
  if (!torpedoPower(a, b, tr.samples[i].t - start, Infinity, 0)) return coolBell(heat, time - start);
  const level = Math.min(1, b.thr ?? 1);
  const target = 0.6 + 0.4 * level;
  const warm = 1 - Math.exp(-(to - from) * (0.75 + 1.65 * level));
  heat = coolBell(heat, from - start);
  return coolBell(heat + (target - heat) * warm, time - to);
}

export function bellHeatAt(tr, time, tick = tickAt(tr.thrusters, time)) {
  if (time <= tr.start || time < tr.ignitionAt) return 0;
  const n = tr.samples.length;
  if (!tr.bellHeat) {
    tr.bellHeat = new Float32Array(n + 1);
    for (let i = 0; i < n; i++) {
      tr.bellHeat[i + 1] = bellTick(tr, i, tr.bellHeat[i], tr.samples[i].t);
    }
  }
  if (tick < 0) return coolBell(tr.bellHeat[n], time - tr.samples[n - 1].t);
  return bellTick(tr, tick, tr.bellHeat[tick], time);
}

/** Numeric weapon slot ("weapon_2" -> 2) and spinal flag of a shot_fired payload. */
export function shotSlot(d) { return Number(d.weapon_slot?.split('_').at(-1)) || 0; }
export function shotSpinal(d) {
  const n = String(d?.weapon_name || d?.weapon_type || '').toLowerCase();
  return n.includes('spinal') || n.includes('siege');
}

/**
 * Gun class of a shot_fired payload, by weapon name: 0 battery (and light
 * battery), 1 heavy battery, 2 spinal coiler, 3 siege coiler. Recordings
 * without a name read as a battery.
 */
export const GUN_CLASSES = ['battery', 'heavy', 'spinal', 'siege'];
export function shotClass(d) {
  const n = String(d?.weapon_name || d?.weapon_type || '').toLowerCase();
  if (n.includes('siege')) return 3;
  if (n.includes('spinal')) return 2;
  if (n.includes('heavy')) return 1;
  return 0;
}

/**
 * Spinal muzzle per hull: [fraction of hull width below the axis, of length
 * forward]. Fallback for hull kits that do not export their own muzzle
 * point (userData.spinalMuzzle); the entries match the kit's barrels.
 */
export const SPINAL_MUZZLE = {
  cruiser: [-0.42, 0.5], battlecruiser: [-0.245, 0.56], battleship: [-0.335, 0.5],
  dreadnought: [-0.31, 0.56], dreadnought_siege: [-0.2, 0.8]
};
export const SPINAL_MUZZLE_DEFAULT = [-0.31, 0.56];

/**
 * Hull-local spinal muzzle into `out` (a THREE.Vector3): the hull kit's own
 * `userData.spinalMuzzle` when it exports one, else the SPINAL_MUZZLE
 * fractions of the hull's width W and length L.
 */
export function spinalMuzzleInto(ud, W, L, out) {
  const m = ud?.spinalMuzzle;
  if (m && Number.isFinite(m.x) && Number.isFinite(m.y) && Number.isFinite(m.z)) return out.set(m.x, m.y, m.z);
  const [y, z] = SPINAL_MUZZLE[ud?.shipType] || SPINAL_MUZZLE_DEFAULT;
  return out.set(0, W * y, L * z);
}

/** Barrel centres and lip position from the pitch pivot, in units of turret size s. */
export const TWIN_BARREL_X = [-0.2, 0.2];
export const TURRET_MUZZLE_Z = 1.4;

/**
 * Which barrel (0/1) of a twin turret a shot leaves from: the recorded
 * `barrel` when present, else alternating by the shot's sequence number
 * `seq` on that weapon slot. Spinal mounts have one bore (always 0).
 */
export function shotBarrel(d, seq = 0) {
  if (shotSpinal(d || {})) return 0;
  const b = d?.barrel;
  if (b === 0 || b === 1) return b;
  return Math.abs(Math.floor(seq || 0)) % 2;
}

/**
 * Barrel of every shot_fired event, in event order (events sorted by time):
 * a per ship + weapon-slot shot counter feeds the shotBarrel fallback.
 * @returns {Map<Object, number>} event -> barrel
 */
export function assignBarrels(events) {
  const seq = new Map(), out = new Map();
  for (const e of events || []) {
    if (e.event_type !== 'shot_fired') continue;
    const d = e.data || {};
    const key = `${e.ship_id}|${d.weapon_slot}`;
    const n = seq.get(key) || 0;
    seq.set(key, n + 1);
    out.set(e, shotBarrel(d, n));
  }
  return out;
}

export function sampleIndex(samples, time) {
  let lo = 0, hi = samples.length - 1;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (samples[mid].t <= time) lo = mid; else hi = mid - 1;
  }
  return lo;
}

export function makeSample() {
  return { pos: [0, 0, 0], vel: [0, 0, 0], fwd: [0, 0, 1], up: null, _up: [0, 1, 0], state: null, next: null, dt: 0 };
}

/** Writes into caller-owned storage. Position-only callers skip hull attitude interpolation. */
export function sampleTrack(track, time, out, positionOnly = false) {
  const samples = track.samples;
  if (!samples.length) return false;
  const i = sampleIndex(samples, time);
  const a = samples[i], b = samples[Math.min(i + 1, samples.length - 1)];
  const dt = b.t - a.t;
  const f = dt > 0 ? Math.max(0, Math.min(1, (time - a.t) / dt)) : 0;
  const extrapolate = time < a.t || time > b.t;
  for (let k = 0; k < 3; k++) {
    out.pos[k] = extrapolate ? a.state.pos[k] + (a.state.vel?.[k] || 0) * (time - a.t)
      : a.state.pos[k] + (b.state.pos[k] - a.state.pos[k]) * f;
  }
  if (positionOnly) return true;
  for (let k = 0; k < 3; k++) {
    const v = a.state.vel?.[k] || 0;
    out.vel[k] = extrapolate ? v : v + ((b.state.vel?.[k] || 0) - v) * f;
    out.fwd[k] = (a.state.fwd?.[k] ?? (k === 2 ? 1 : 0)) * (1 - f)
      + (b.state.fwd?.[k] ?? (k === 2 ? 1 : 0)) * f;
  }
  // recorded roll (ships of recordings with `up`); null keeps the lookAt roll
  out.up = a.state.up || b.state.up ? lerpUp(a.state.up, b.state.up, f, out._up || (out._up = [0, 1, 0])) : null;
  out.state = a.state;
  out.next = b.state;
  out.sourcePeakKm = a.sourcePeakKm ?? 0;
  out.dt = dt;
  out.f = f;
  return true;
}

export class WeaponTimeline {
  constructor(loader) {
    this.ships = new Map();
    this.slugs = new Map();
    this.torpedoes = new Map();
    this.moments = [];
    // Per ship, time sorted: every shot and torpedo launch with its target
    // (engagement lines brighten on them, and fall back to them for ships
    // whose trace carries no fire-control target)
    this.fire = new Map();
    const trace = this.trace = loader.simTrace || [];
    const events = loader.events || [];
    this.end = trace.at(-1)?.t ?? 0;
    const add = (map, id, t, state) => {
      let tr = map.get(id);
      if (!tr) {
        tr = { id, seed: seedFor(id), samples: [], start: t, end: Infinity, missAt: Infinity, impact: null, disabledAt: Infinity };
        map.set(id, tr);
      }
      tr.samples.push({ t, state });
    };
    for (const f of trace) {
      for (const id in f.ships) add(this.ships, id, f.t, f.ships[id]);
      for (const p of f.projectiles || []) add(this.slugs, p.id, f.t, p);
      for (const p of f.torpedoes || []) {
        add(this.torpedoes, p.id, f.t, p);
        const tr = this.torpedoes.get(p.id), samples = tr.samples;
        tr.faults ||= { stuckRcs: 0, breakAt: null, leaks: [] };
        const previousPeak = samples.at(-2)?.sourcePeakKm;
        if (p.ph || previousPeak !== undefined) {
          const src = f.ships?.[p.source]?.pos;
          const range = src ? Math.hypot(p.pos[0] - src[0], p.pos[1] - src[1], p.pos[2] - src[2]) / 1000 : 0;
          samples.at(-1).sourcePeakKm = Math.max(previousPeak ?? 0, range);
        }
        // Seeker line of sight to a live target in the same frame (the
        // thruster model points a coasting round's nose along it).
        const tg = f.ships?.[p.target];
        if (tg?.pos && p.pos && !tg.destroyed) {
          this.torpedoes.get(p.id).samples.at(-1).los = [tg.pos[0] - p.pos[0], tg.pos[1] - p.pos[1], tg.pos[2] - p.pos[2]];
        }
      }
    }
    const shots = new Map();
    const shotById = new Map();
    const barrels = assignBarrels(events);
    // The frame on which the trace (and so the viewer) shows `shipId` blow
    // up after its ship_destroyed tick `t`: the tick itself when unknown
    const blastTime = (shipId, t) => {
      for (let i = 0; i < trace.length; i++) {
        const f = trace[i];
        if (f.t < t) continue;
        if (f.t - t > 1.5) break;
        if (f.ships?.[shipId]?.destroyed) return f.t;
      }
      return t;
    };
    for (const e of events) {
      const d = e.data || {};
      if ((e.event_type === 'shot_fired' || e.event_type === 'torpedo_launched') && e.ship_id && d.target_id) {
        if (!this.fire.has(e.ship_id)) this.fire.set(e.ship_id, []);
        this.fire.get(e.ship_id).push({ t: e.timestamp, target: d.target_id, torpedo: e.event_type === 'torpedo_launched' });
      }
      if (e.event_type === 'shot_fired') {
        if (!shots.has(e.ship_id)) shots.set(e.ship_id, []);
        shots.get(e.ship_id).push(e);
        if (d.projectile_id) shotById.set(d.projectile_id, e);
        this.moments.push({ time: e.timestamp, kind: 'muzzle', ship: e.ship_id, data: d,
          slot: shotSlot(d), spinal: shotSpinal(d), cls: shotClass(d), barrel: barrels.get(e) ?? 0,
          track: this.slugs.get(d.projectile_id) || null,
          seed: seedFor(`${e.ship_id}|${e.timestamp}|${d.weapon_slot}`) });
      }
      if (e.event_type === 'reactor_blast') {
        // Pass 5: a detonation burns out the seeker of every torpedo inside
        // its blind radius - the same arc as a PD seeker kill, and the
        // round flies on dark (the ones it destroys get torpedo_intercepted)
        // (dated at the frame the viewer shows the detonation, see blastTime)
        const at = blastTime(e.ship_id, e.timestamp) + 0.3;
        for (const id of d.torpedoes_blinded || []) {
          const blind = this.torpedoes.get(id);
          if (!blind) continue;
          blind.disabledAt = Math.min(blind.disabledAt, at);
          this.moments.push({ time: at, kind: 'seeker', track: blind, seed: blind.seed });
        }
      }
      const tr = this.torpedoes.get(d.torpedo_id) || this.slugs.get(d.projectile_id);
      if (!tr) continue;
      if (this.wreck(tr, e)) continue;
      if (e.event_type === 'torpedo_intercepted' && d.cause === 'reactor_blast' && d.blast_ship_id) {
        // killed by a detonation: it pops as the blast goes off, not a tick early
        tr.end = Math.max(e.timestamp, blastTime(d.blast_ship_id, e.timestamp) + 0.12);
        this.moments.push({ time: tr.end, kind: 'pop', track: tr, seed: tr.seed });
        continue;
      }
      if (e.event_type === 'torpedo_launched') {
        tr.start = e.timestamp;
        // Pass-5 launch sequence: which rack round / cell, and how it left
        if (Array.isArray(d.eject_pos_m)) {
          tr.launch = { t: e.timestamp, ship: e.ship_id, mount: d.mount ?? null, round: d.round ?? null,
            ejectPos: d.eject_pos_m, ejectDir: d.eject_dir || null, nose: d.nose || null, speed: d.eject_speed_mps ?? 10 };
        }
        this.moments.push({ time: e.timestamp, kind: 'ignition', track: tr, seed: tr.seed });
      }
      if (e.event_type === 'torpedo_ignition') {
        // the torch lights (start of the tick; the trace's next frame burns)
        tr.ignitionAt = e.timestamp;
        tr.ignition = { gapM: Number.isFinite(d.own_gap_m) ? d.own_gap_m : null, reason: d.reason || null, delay: d.delay_s ?? null };
        this.moments.push({ time: e.timestamp, kind: 'lightoff', track: tr, seed: tr.seed });
      }
      if (e.event_type === 'torpedo_fuel_exhausted') {
        tr.dryAt = Math.min(tr.dryAt ?? Infinity, e.timestamp);
        this.moments.push({ time: e.timestamp, kind: 'burnout', track: tr, seed: tr.seed });
      }
      if (e.event_type === 'torpedo_retargeted') {
        this.moments.push({ time: e.timestamp, kind: 'retarget', track: tr, target: d.new_target_id, seed: tr.seed });
      }
      if (e.event_type === 'pd_torpedo_disabled') {
        tr.disabledAt = e.timestamp;
        tr.faults.stuckRcs = d.stuck_rcs ?? 0;
        this.moments.push({ time: e.timestamp, kind: 'seeker', track: tr, seed: tr.seed });
      }
      if (e.event_type === 'pd_torpedo_destroyed' || e.event_type === 'torpedo_intercepted' || e.event_type === 'pd_slug_destroyed') {
        tr.end = e.timestamp;
        this.moments.push({ time: tr.end, kind: 'pop', track: tr, seed: tr.seed });
      }
      // A round that passed inside the drawn (oversize) hull yet failed
      // its hit roll skips off the plating instead of vanishing inside it
      if (e.event_type === 'torpedo_miss') {
        const cpa = Number.isFinite(d.closest_approach_km) ? d.closest_approach_km : null;
        if (cpa !== null ? cpa < DUD_REACH_KM : (d.hit_probability ?? 0) >= DUD_P) {
          this.moments.push({ time: e.timestamp, kind: 'dud', track: tr, target: d.target_id,
            closestKm: cpa, probability: d.hit_probability ?? null, seed: tr.seed });
        }
      }
    }
    for (const list of this.fire.values()) list.sort((a, b) => a.t - b.t);
    // Keep exactly the loader's travel-adjusted impact timing.
    for (const hit of loader.getVisualImpacts?.(-Infinity, Infinity) || []) {
      const tr = this.slugs.get(hit.projectile_id);
      if (!tr) continue;
      tr.end = hit.timestamp;
      tr.hitShip = hit.target_id;
      tr.impact = hit.impact_position;
      this.moments.push({ time: tr.end, kind: 'hit', track: tr, target: hit.target_id, position: tr.impact, energy: hit.kinetic_energy_gj, seed: tr.seed });
    }
    for (const [id, rec] of loader.torpedoes || []) {
      const tr = this.torpedoes.get(id);
      if (!tr || !rec.outcome || tr.burst) continue;
      const o = rec.outcome;
      tr.end = o.timestamp;
      if (o.type === 'miss') {
        // a miss keeps flying past its closest approach, then fades
        tr.missAt = o.timestamp;
        tr.end = o.timestamp + TORPEDO_MISS_LIFE;
        tr.miss = { target: o.targetId, cpaKm: o.closestApproachKm };
      }
      if (o.type === 'impact') {
        tr.hitShip = o.targetId;
        tr.impact = o.impactPosition ?? loader.getShipPositionAt(o.targetId, o.timestamp);
        this.moments.push({ time: tr.end, kind: 'hit', track: tr, target: o.targetId, position: tr.impact, energy: o.damageGj, seed: tr.seed });
      }
    }
    for (const tr of this.slugs.values()) {
      const first = tr.samples[0], last = tr.samples.at(-1);
      // The firing event (exact by projectile id, else the source's latest
      // shot within 2 s) dates the launch and names the gun it left from.
      let shot = shotById.get(tr.id) || null;
      if (!shot) {
        for (const e of shots.get(first.state.source) || []) {
          if (e.timestamp > first.t) break;
          if (first.t - e.timestamp <= 2) shot = e;
        }
      }
      const launch = shot ? shot.timestamp : first.t - 1;
      tr.source = first.state.source || shot?.ship_id || '';
      tr.shot = shot ? { slot: shot.data?.weapon_slot, index: shotSlot(shot.data || {}), spinal: shotSpinal(shot.data || {}),
        cls: shotClass(shot.data || {}), barrel: barrels.get(shot) ?? 0 } : null;
      tr.start = Math.max(0, launch);
      // A disappearing round without a hit/intercept continues ballistically.
      // Rounds still present at the live edge must not be labelled as misses.
      if (tr.end === Infinity && last.t < this.end) {
        tr.missAt = last.t;
        tr.end = last.t + MISS_LIFE;
      }
    }
    for (const tr of this.torpedoes.values()) {
      // a round that left the trace with no outcome event coasts on and fades too
      if (tr.end === Infinity && tr.samples.at(-1).t < this.end) {
        tr.missAt = tr.samples.at(-1).t;
        tr.end = tr.missAt + TORPEDO_MISS_LIFE;
      }
      this.prependLaunch(tr);
      // Blinded by something that has no event of its own
      const dark = tr.disabledAt === Infinity ? tr.samples.findIndex(s => s.state.disabled && s.state.up) : -1;
      if (dark >= 0) tr.disabledAt = tr.samples[Math.max(0, dark - 1)].t;
      tr.thrusters = buildTorpedoThrusters(tr.samples);
      tr.body = torpedoBody(tr, tr.faults);
      if (tr.body?.broken) this.moments.push({ time: tr.body.broken.t, kind: 'breakup', track: tr, seed: tr.seed });
    }
    // Rounds that did not hit: draw the ones whose recorded line crosses
    // their target's drawn hull clear of it (see missClearance)
    const lengthOf = (id) => REAL_LENGTH_M[loader.ships?.[id]?.type] ?? REAL_LENGTH_M.destroyer;
    const clear = (tr, radii) => {
      if (tr.impact || !Number.isFinite(tr.missAt) || !Number.isFinite(tr.end)) return;
      const last = tr.samples.at(-1);
      const target = last?.state?.target;
      const ship = target ? this.ships.get(target) : null;
      if (!ship) return;
      // (a round still chasing a target that has already blown up has no hull to clear)
      if (ship.samples[sampleIndex(ship.samples, last.t)]?.state?.destroyed) return;
      const clearance = clearanceRadii(loader.ships?.[target]?.type, radii);
      tr.pass = missClearance(tr, ship, lengthOf(target), Math.max(tr.start, last.t - 2), tr.end, clearance);
      if (tr.pass) tr.pass.target = target;
    };
    for (const tr of this.slugs.values()) clear(tr, MISS_CLEAR_RADII);
    for (const tr of this.torpedoes.values()) clear(tr, SKIM_CLEAR_RADII);
    this.moments.sort((a, b) => a.time - b.time);
    this.missMarks = this.buildMissMarks(events);
  }

  /**
   * What broke in a torpedo or blew it up, from recordings that say so
   * (docs/pass-5-recording-additions.md, "The torpedo as a body"). True when
   * the round ends here.
   */
  wreck(tr, e) {
    const d = e.data, seed = tr.seed, t = e.timestamp;
    if (e.event_type === 'torpedo_tank_breach' && d.section) {
      tr.faults.leaks.push({ t, section: d.section, face: d.side, radius: d.radius_m ?? 0.05, p: Math.min(1, d.pressure ?? 1) });
    }
    if (e.event_type === 'torpedo_damage') {
      if (d.what === 'guidance') {
        tr.disabledAt = Math.min(tr.disabledAt, t);
        tr.faults.stuckRcs = d.stuck_rcs ?? 0;
      } else if (d.what === 'breakup') tr.faults.breakAt = t;
      else if (d.what === 'hole') this.moments.push({ time: t, kind: 'burnt', track: tr, section: d.section, face: d.side, seed: seed + t });
    }
    const burst = e.event_type === 'pd_torpedo_destroyed' ? d.cause === 'tank_explosion'
      : e.event_type === 'torpedo_intercepted' && (d.cause === 'collision' || d.cause === 'fragments');
    if (!burst) return false;
    // The event is stamped at the start of its second, its position is where
    // the round was when it blew up: fly it there first.
    const last = tr.samples.at(-1), v = last?.state.vel;
    let ahead = 0;
    if (last && v && Array.isArray(d.position)) {
      const v2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
      if (v2 > 1) ahead = [0, 1, 2].reduce((sum, k) => sum + (d.position[k] - last.state.pos[k]) * v[k], 0) / v2;
    }
    tr.end = Math.max(t, last ? last.t + Math.min(1.5, Math.max(0, ahead)) : t);
    tr.burst = { fuelKg: d.fuel_kg ?? 0 };
    this.moments.push({ time: tr.end, kind: 'burst', track: tr, fuelKg: tr.burst.fuelKg, seed });
    return true;
  }

  /**
   * One marker per torpedo miss near its target: at the closest approach
   * (the engine resolves a miss there; a `left_battle` cull happens later, so
   * its closest point is found on the trace), riding with the target at the
   * offset the round passed it by. Sorted by time. Pure.
   */
  buildMissMarks(events) {
    const reason = new Map();
    for (const e of events) if (e.event_type === 'torpedo_miss' && e.data?.torpedo_id) reason.set(e.data.torpedo_id, e.data.reason || null);
    const marks = [];
    const a = makeSample(), b = makeSample();
    for (const tr of this.torpedoes.values()) {
      if (!tr.miss) continue;
      const ship = this.ships.get(tr.miss.target);
      if (!ship || !tr.samples.length) continue;
      const culled = reason.get(tr.id) === 'left_battle';
      let tCpa = tr.missAt, best = Infinity;
      if (culled) {
        for (const smp of tr.samples) {
          if (smp.t < tr.start || !sampleTrack(ship, smp.t, b) || b.state?.destroyed) continue;
          const d = Math.hypot(smp.state.pos[0] - b.pos[0], smp.state.pos[1] - b.pos[1], smp.state.pos[2] - b.pos[2]);
          if (d < best) { best = d; tCpa = smp.t; }
        }
      }
      const cpaKm = Number.isFinite(tr.miss.cpaKm) && tr.miss.cpaKm >= 0 ? tr.miss.cpaKm : best / 1000;
      if (!(cpaKm <= MISS_MARK_MAX_KM) || (culled && !(best / 1000 <= MISS_MARK_MAX_KM))) continue;
      // the closest point itself: trace frames are a second apart and a round
      // covers kilometres in one, so refine on the straight relative path
      // within a second of the frame (where the engine resolved it)
      this.sample(tr, tCpa, a);
      if (!sampleTrack(ship, tCpa, b)) continue;
      {
        const dr = [0, 1, 2].map(k => a.pos[k] - b.pos[k]), dv = [0, 1, 2].map(k => a.vel[k] - b.vel[k]);
        const v2 = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2];
        const dt = v2 > 1e-6 ? Math.max(-1, Math.min(1, -(dr[0] * dv[0] + dr[1] * dv[1] + dr[2] * dv[2]) / v2)) : 0;
        tCpa = Math.max(tr.start, tCpa + dt);
        this.sample(tr, tCpa, a);
        if (!sampleTrack(ship, tCpa, b)) continue;
      }
      if (b.state?.destroyed) continue;   // nothing left to have missed: the round just coasts out
      const lost = !!b.state?.dying;
      const cause = tCpa >= tr.disabledAt ? 'blinded' : tCpa >= (tr.dryAt ?? Infinity) ? 'dry' : lost ? 'lost' : culled ? 'left' : null;
      marks.push({ t: tCpa, track: tr, target: tr.miss.target, cpaKm, cause, text: missMarkText(cpaKm, cause),
        offset: [a.pos[0] - b.pos[0], a.pos[1] - b.pos[1], a.pos[2] - b.pos[2]] });
    }
    return marks.sort((x, y) => x.t - y.t || (x.track.id < y.track.id ? -1 : 1));
  }

  /**
   * Miss markers showing at `time`: {mark, age, alpha, pos} with pos the
   * marker's world point in metres (target's position + the pass offset).
   * Reuses `out`.
   */
  missMarksAt(time, out = []) {
    out.length = 0;
    const g = this._mg || (this._mg = makeSample());
    for (const mark of this.missMarks || []) {
      if (mark.t > time) break;
      const age = time - mark.t, alpha = missMarkOpacity(age);
      if (!(alpha > 0)) continue;
      const ship = this.ships.get(mark.target);
      if (!ship || !sampleTrack(ship, time, g)) continue;
      out.push({ mark, age, alpha, pos: [g.pos[0] + mark.offset[0], g.pos[1] + mark.offset[1], g.pos[2] + mark.offset[2]] });
    }
    return out;
  }

  /**
   * Torpedoes inbound on each ship at battle time `time`, from the
   * recording alone (range and closure of each round in flight against its
   * own target), so it works the same in replay and live:
   *   Map target id -> {count, live, blind, eta, rangeKm}
   * `live` rounds with an intact seeker, `blind` seeker-killed rounds still
   * closing on it (they coast on and can still strike); `count` = both.
   * `eta` is the soonest closing time in seconds (Infinity when none is
   * closing), `rangeKm` the nearest inbound round.
   */
  threatsAt(time, out = new Map()) {
    out.clear();
    for (const r of this.roundsAt(time, this._tr || (this._tr = []))) {
      let e = out.get(r.target);
      if (!e) out.set(r.target, e = { count: 0, live: 0, blind: 0, eta: Infinity, rangeKm: Infinity });
      e.count++;
      if (r.blind) e.blind++; else e.live++;
      e.rangeKm = Math.min(e.rangeKm, r.range / 1000);
      e.eta = Math.min(e.eta, r.eta);
    }
    return out;
  }

  /**
   * The rounds threatsAt counts, one entry each: {id, target, launch, eta,
   * range (m), blind, track}. `track` is the round's record, whose
   * `position` Projectiles sets to the drawn spot each frame (the torpedo-
   * wave chips, TacticalLayout.groupWaves). Rounds coasting away with a dead
   * seeker are no threat and left out. Reuses `out`.
   */
  roundsAt(time, out = []) {
    out.length = 0;
    const s = this._ts || (this._ts = makeSample()), g = this._tg || (this._tg = makeSample());
    for (const tr of this.torpedoes.values()) {
      if (time < tr.start || time >= tr.end || time >= (tr.missAt ?? Infinity) || !tr.samples.length) continue;
      this.sample(tr, time, s);
      const target = s.state?.target;
      const ship = target ? this.ships.get(target) : null;
      if (!ship || !sampleTrack(ship, time, g) || g.state?.destroyed) continue;
      const dx = g.pos[0] - s.pos[0], dy = g.pos[1] - s.pos[1], dz = g.pos[2] - s.pos[2];
      const range = Math.hypot(dx, dy, dz);
      const closure = range > 0
        ? ((s.vel[0] - g.vel[0]) * dx + (s.vel[1] - g.vel[1]) * dy + (s.vel[2] - g.vel[2]) * dz) / range : 0;
      const blind = time >= tr.disabledAt || !!s.state.disabled;
      if (blind && !(closure > 1)) continue;   // coasting away: no longer a threat
      const cold = Number.isFinite(tr.ignitionAt) && time < tr.ignitionAt;   // still in its launch sequence
      const boosting = !blind && (cold || (s.state.thr ?? 0) > 0);
      const eta = torpedoEta(range, closure, boosting, cold ? tr.ignitionAt - time : 0,
        tr.launch?.profile === 'reserve' ? ETA_RESERVE_CRUISE_MPS : ETA_CRUISE_MPS);
      out.push({ id: tr.id, target, launch: tr.start, eta, range, blind, track: tr });
    }
    return out;
  }

  /** Latest shot / launch of a ship at or before `time` ({t, target, torpedo} or null). */
  lastFire(shipId, time) {
    const list = this.fire.get(shipId);
    if (!list || !list.length || list[0].t > time) return null;
    let lo = 0, hi = list.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (list[mid].t <= time) lo = mid; else hi = mid - 1;
    }
    return list[lo];
  }

  /**
   * Sequence rounds: a sample at the launch itself (the rack round, see
   * launchState) ahead of the trace's first frame, so the round is drawn
   * from its rack at t = launch instead of extrapolated back from 10 m out.
   * A round launched before ignition data existed keeps its samples.
   */
  prependLaunch(tr) {
    if (!tr.launch || !tr.samples.length) return;
    const ship = this.ships.get(tr.launch.ship);
    const sh = ship && makeSample();
    if (!sh || !sampleTrack(ship, tr.launch.t, sh)) return;
    // A sparse recording can put release between two hull samples. Use
    // the hull's displayed curve and rotation to locate the occupied cell.
    shipHermite(ship, tr.launch.t, sh.pos);
    const a = ship.samples[sampleIndex(ship.samples, tr.launch.t)];
    if (tr.launch.t > a.t && sh.dt > 0 && sh.up && sh.state.fwd && sh.next.fwd) {
      interpAttitude(sh.state.fwd, sh.state.up || sh.next.up, sh.next.fwd, sh.next.up || sh.state.up,
        (tr.launch.t - a.t) / sh.dt, sh.fwd, sh.up);
    }
    // (the ship's turn rate over the tick that starts here is stamped on the frame that ends it)
    const ls = launchState(tr.launch, sh, sh.next?.omega || sh.state?.omega || null);
    if (!ls) return;
    const first = tr.samples[0].state;
    if (tr.samples[0].t > tr.launch.t + 1e-6) {
      // Velocity is constant throughout the recorded eject interval, even
      // when the launcher accelerates or changes its spin during that tick.
      if (first.ph === 'eject' && first.vel) ls.vel = first.vel.slice();
      tr.samples.unshift({ t: tr.launch.t, synthetic: true,
        state: { ...first, pos: ls.pos, vel: ls.vel, nose: ls.nose, ph: 'eject', thr: 0, rcs: undefined, fwd: undefined } });
    }
    tr.launch.rackKm = Math.hypot(...tr.launch.ejectPos) / 1000;
    tr.launch.state = ls;
  }

  /**
   * A round's DRAWN state at `time`: the recorded track (ballistic past
   * its last sample), eased over its last TERMINAL_BEND_S seconds onto
   * `tr.impact` - the crater on the drawn hull for a hit (Projectiles
   * keeps it current) - or aside by `tr.pass` for a miss that would cross
   * the hull. At tr.end a hit is exactly on tr.impact.
   */
  sample(tr, time, out) {
    sampleTrack(tr, time, out);
    if (tr.impact && tr.end < Infinity) {
      let end = tr.ballEnd;
      if (!end) {
        // where the recorded track itself would be at the impact time
        const b = this._ball || (this._ball = makeSample());
        sampleTrack(tr, tr.end, b);
        end = tr.ballEnd = b.pos.slice();
        sampleTrack(tr, time, out);
      }
      this.ease(out, time, Math.max(tr.start, tr.end - (tr.bendS ?? TERMINAL_BEND_S)), tr.end - (tr.straightS ?? 0),
        tr.impact[0] - end[0], tr.impact[1] - end[1], tr.impact[2] - end[2]);
      const left = tr.end - time;
      if (tr.entry && left > 0 && left < 2 * tr.straightS) this.approach(tr, time, left, out);
    } else if (tr.pass) {
      const ps = scalePass(tr.pass);
      this.ease(out, time, ps.t0, ps.straight, ps.d[0], ps.d[1], ps.d[2]);
    }
    return out;
  }

  /** Follow the entry ray in the moving hull's frame on final approach.
   * At high magnification even a small turn can sweep a long gun or the
   * ship's bow through a line that is clear at the instant of impact.
   */
  approach(tr, time, left, out) {
    const ship = shipStateAt(this.trace, tr.surfShip, time, this._target ||= makeSample());
    if (!ship) return;
    const { x, y, z } = this._basis = localBasis(ship.fwd, this._basis, ship.up);
    const { point, velocity } = tr.entry;
    const w = smooth01(2 - left / tr.straightS);
    for (let i = 0; i < 3; i++) {
      const v = x[i] * velocity[0] + y[i] * velocity[1] + z[i] * velocity[2];
      const p = x[i] * point[0] + y[i] * point[1] + z[i] * point[2];
      out.pos[i] += w * (ship.pos[i] + p * tr.surfK - v * left - out.pos[i]);
      out.vel[i] += w * (ship.vel[i] + v - out.vel[i]);
    }
  }

  /** out.pos += d * smoothstep((time - t0) / (t1 - t0)), with the matching velocity. */
  ease(out, time, t0, t1, dx, dy, dz) {
    const span = t1 - t0;
    if (time <= t0) return;
    const u = span > 1e-9 ? Math.min(1, (time - t0) / span) : 1;
    const w = smooth01(u), dw = u < 1 && span > 1e-9 ? 6 * u * (1 - u) / span : 0;
    out.pos[0] += dx * w; out.pos[1] += dy * w; out.pos[2] += dz * w;
    out.vel[0] += dx * dw; out.vel[1] += dy * dw; out.vel[2] += dz * dw;
  }
}

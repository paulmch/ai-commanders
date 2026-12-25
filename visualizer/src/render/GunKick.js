/**
 * What a ship's own guns do to it, read back out of the trace.
 *
 * Every slug kicks its ship (src/impact_physics.py gun_recoil). The RCS works
 * the turn off; what would take it too long is stopped by a puff of the main
 * drive at token throttle, lit for the part of the tick it needs
 * (CombatSimulation._recoil_trim). The trace holds one averaged throttle per
 * tick, so a puff of a fifth of a second is recorded as "1 %".
 *
 * markShots() notes both on the trace's own ship states, in a WeakMap: the
 * recording itself is never written to. Only shots that recorded a kick
 * (`recoil`) count: battles flown before guns had one look as they always did.
 */

/** Throttle of a puff (src/sim_types.py MANEUVER_TURN_THROTTLE). */
export const PUFF_THROTTLE = 0.05;
const PART = PUFF_THROTTLE - 0.005;   // the trace rounds to 0.01: below this only part of the tick burned

const marks = new WeakMap();
const mark = state => {
  let m = marks.get(state);
  if (!m) marks.set(state, m = { fired: false, puffEnd: NaN });
  return m;
};

/** Did a gun kick the ship at the time of this frame (its ship state)? */
export const firedAt = state => marks.get(state)?.fired === true;

/** Battle time the puff burned to in the tick that ends on this frame, NaN: no puff. */
export const puffEnd = state => marks.get(state)?.puffEnd ?? NaN;

/**
 * Is the throttle `b` of the tick after a shot a puff? The drive was dark (or
 * at token throttle) before, `b` is below token throttle, and it is not the
 * steady low burn of a drive held back by the interlock: that one goes on.
 */
const isPuff = (a, b, next) => b > 0 && b < PART && b !== next && (!(a > 0) || Math.abs(a - PUFF_THROTTLE) < 0.005);

/**
 * @param {Array} trace   all frames, in order
 * @param {Array} events  the events to mark; marking one again does no harm
 */
export function markShots(trace, events) {
  let i = 0;
  for (const e of events) {
    if (e.event_type !== 'shot_fired' || !e.data?.recoil) continue;
    if (i >= trace.length || trace[i].t > e.timestamp) i = 0;
    if (!(trace[i]?.t <= e.timestamp)) continue;
    let hi = trace.length - 1;
    while (i < hi) {
      const mid = (i + hi + 1) >> 1;
      if (trace[mid].t <= e.timestamp) i = mid; else hi = mid - 1;
    }
    if (trace[i].t !== e.timestamp) continue;
    const id = e.ship_id, now = trace[i].ships?.[id];
    if (!now) continue;
    mark(now).fired = true;
    const end = trace[i + 1]?.ships?.[id], after = trace[i + 2]?.ships?.[id];
    if (!end || !after || end.dying || !isPuff(now.thrust, end.thrust, after.thrust)) continue;
    mark(end).puffEnd = trace[i].t + (trace[i + 1].t - trace[i].t) * end.thrust / PUFF_THROTTLE;
  }
}

/**
 * The drive at battle time `t` between two frames: writes throttle,
 * throttleFrom and throttleAge (the step before it, Interpolator.js) into
 * `out` if a puff has a say in it.
 */
export function puffThrottle(state0, state1, t0, t1, t, out) {
  const end = t > t0 ? puffEnd(state1) : NaN;
  if (end > t0) {
    const lit = t <= end;
    out.throttle = lit ? PUFF_THROTTLE : 0;
    out.throttleFrom = lit ? state0.thrust || 0 : PUFF_THROTTLE;
    out.throttleAge = lit ? t - t0 : t - end;
    return out;
  }
  // The tick after a puff, or its own last instant: the bells have been
  // cooling since the puff went out, not since the frame
  const before = puffEnd(state0);
  if (before >= 0) {
    if (t <= t0) out.throttle = 0;
    const relit = out.throttle > 0;
    out.throttleFrom = relit ? 0 : PUFF_THROTTLE;
    out.throttleAge = t - (relit ? t0 : before);
  }
  return out;
}

// A change of spin the RCS could not have made in the time (its authority,
// with some room for the rounding of the trace)
const BEYOND_RCS = 1.3;

/**
 * Is the change of turn rate at a shot the kick of the gun, not the ship's own
 * doing? Either the RCS could not have done it, or it is undone in the next
 * tick. `w0`, `w1`, `w2` index the recorded turn rates (rad/s, vectors in one
 * flat array) before the shot, after it and a tick later (-1: none); `rcs` is
 * what the RCS can change in a tick, `coasting` false while the drive burns.
 */
export function isKick(w, w0, w1, w2, rcs, coasting) {
  let d2 = 0, back = 0, r2 = 0, left = 0;
  for (let c = 0; c < 3; c++) {
    const d = w[w1 + c] - w[w0 + c];
    d2 += d * d;
    if (w2 < 0) continue;
    const r = w[w2 + c] - w[w1 + c], l = w[w2 + c] - w[w0 + c];
    back += d * r; r2 += r * r; left += l * l;
  }
  if (!(d2 > 1e-10)) return false;
  if (coasting && d2 > (BEYOND_RCS * rcs) ** 2) return true;
  return back < -0.8 * Math.sqrt(d2 * r2) && left < 0.35 ** 2 * d2;
}

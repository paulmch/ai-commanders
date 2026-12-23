import * as THREE from 'three';
import { attitudeAt } from './TorpedoRcs.js';

/**
 * A damaged torpedo as recorded (docs/pass-5-recording-additions.md, "The
 * torpedo as a body"): where its patches sit on the model, how hot they are,
 * how a round nobody steers turns, what its stuck thrusters push and what is
 * left in its tanks. Pure functions of the recording and battle time; the
 * drawing is TorpedoModel.js (skin) and TorpedoFaults.js (jets, explosion).
 *
 * Model frame: +Z nose, +Y the recorded `up`. A track gets `tr.body` only when
 * its frames carry these fields, so older recordings never come here.
 */
/** Metres per display unit of the model, and the model's z of a station (metres from the nozzle exit). */
export const KIT_M = 4.62;
export const stationZ = station => station / KIT_M - 0.945;
/** Station range (m) of each section, in the order of the patch codes. */
export const SECTIONS = { engine: [0, 2.2], aft_tank: [2.2, 4], fwd_tank: [4.35, 6.25], guidance: [6.25, 9.1] };
const NAMES = Object.keys(SECTIONS);
export const FRONT = 4;
export const patchCode = (section, face) => NAMES.indexOf(section) * 5 + (face === 'front' ? FRONT : face);
/** Patches one round can show (TorpedoModel's instance slots). */
export const PATCH_SLOTS = 4;
/** No glow below this (K). */
export const GLOW_K = 800;
const AMBIENT_K = 290;
/** A blind round comes apart when it spins faster than this (rad/s). */
export const BREAK_SPIN = 25;
/**
 * A round breaks at the joint between its tanks. Model z of the break and of
 * the centres of mass: whole and dry, the front half (what the recorded track
 * follows from then on), the rear half.
 */
export const BREAK = { cut: stationZ(4.2), whole: stationZ(5.41), front: stationZ(7.675), rear: stationZ(1.84) };
/** Motor and thrusters stop at this tank pressure. */
export const FEED_STOP = 0.15;

const Z = new THREE.Vector3(0, 0, 1);
const _x = new THREE.Vector3(), _y = new THREE.Vector3(), _z = new THREE.Vector3(), _v = new THREE.Vector3();
const _q = new THREE.Quaternion(), _r = new THREE.Quaternion(), _m = new THREE.Matrix4();
const UNTURNED = new THREE.Quaternion();
const clamp01 = x => Math.min(1, Math.max(0, x));

export const sectionMiddle = section => stationZ((SECTIONS[section][0] + SECTIONS[section][1]) / 2);
/** Radius of the model's skin at z (TorpedoModel's nose curve). */
export const skinRadius = z => z < 0.55 ? 0.13 : 0.062 + 0.068 * Math.pow(Math.max(0, 1 - Math.max(0, (z - 0.58) / 0.34) ** 2), 0.72);

/** The patch a point-defence beam is held on at time t (BattleLoader's dwell `aims`, by start time). */
export function aimAt(aims, t) {
  let i = aims.length - 1;
  while (i > 0 && aims[i].t > t) i--;
  return aims[i];
}

/** Outward normal of a face in the model frame, and the middle of its patch on the skin (display units). */
export function facePlace(section, face) {
  const normal = face === 'front' ? new THREE.Vector3(0, 0, 1)
    : new THREE.Vector3([0, -1, 0, 1][face], [1, 0, -1, 0][face], 0);
  // The way out of the forward tank's front dome is the wrecked nose
  const at = face === 'front' ? new THREE.Vector3(0, 0, 0.9)
    : normal.clone().multiplyScalar(skinRadius(sectionMiddle(section))).setZ(sectionMiddle(section));
  return { normal, at };
}

/** Attitude from the recorded nose and up. */
export function bodyQuat(nose, up, out = new THREE.Quaternion()) {
  _z.fromArray(nose).normalize();
  _x.fromArray(up).cross(_z);
  if (_x.lengthSq() < 1e-8) return out.setFromUnitVectors(Z, _z);
  _x.normalize();
  return out.setFromRotationMatrix(_m.makeBasis(_x, _y.crossVectors(_z, _x), _z));
}

/** Roll (about the nose) that puts the model's +Y on `up`, from the shortest turn of +Z onto the nose. */
function rollOf(nose, up) {
  _q.setFromUnitVectors(Z, nose);
  _x.set(1, 0, 0).applyQuaternion(_q);
  _y.set(0, 1, 0).applyQuaternion(_q);
  return Math.atan2(-up.dot(_x), up.dot(_y));
}

const blind = s => !!(s.disabled && s.nose && s.up);

/**
 * Attitude keys of a blind round: where the guided flight left it, then every
 * recorded frame. `way` is the turn to the next key: about the mean spin, from
 * the spin of one to that of the other, and `rest`, the small rotation the
 * recording ends up away from that. A round spins up evenly between two frames,
 * but one that breaks up (event at `breakAt`) has its last spin from the break on.
 */
export function blindKeys(samples, from, start, breakAt = null) {
  const keys = [{ t: from, q: start.clone(), spin: new THREE.Vector3() }];
  for (const { t, state: s } of samples) {
    if (t > from + 1e-6 && blind(s)) keys.push({ t, q: bodyQuat(s.nose, s.up), spin: new THREE.Vector3().fromArray(s.spin || [0, 0, 0]) });
  }
  for (let i = 0; i < keys.length; i++) {
    const a = keys[i], b = keys[i + 1];
    const dt = b ? b.t - a.t : 1;
    const axis = a.spin.clone().add(b ? b.spin : a.spin).multiplyScalar(0.5);
    if (axis.lengthSq() > 1e-12) axis.normalize(); else axis.copy(Z);
    const w0 = a.spin.dot(axis), w1 = b ? b.spin.dot(axis) : w0;
    let ramp = 1;
    if (b && breakAt !== null && breakAt >= a.t - 1e-6 && breakAt < b.t - 1e-6) {
      // How soon it reaches that spin shows in how fast it was gaining before
      const gain = i ? (w0 - keys[i - 1].spin.length()) / (a.t - keys[i - 1].t) : 0;
      ramp = gain > 1 ? Math.min(0.95, Math.max(0.1, (w1 - w0) / gain / dt)) : 0.6;
      keys.breakT = a.t + ramp * dt;
    }
    const rest = new THREE.Quaternion();
    a.way = { dt, axis, w0, w1, ramp, rest, last: !b };
    if (b) {
      rest.setFromAxisAngle(axis, turned(a.way, 1)).multiply(a.q).invert().premultiply(b.q);
      if (rest.w < 0) rest.set(-rest.x, -rest.y, -rest.z, -rest.w);
    }
  }
  return keys;
}

/** Angle turned about the axis of a key's way after the part f of it. */
function turned({ dt, w0, w1, ramp }, f) {
  const g = Math.min(f, ramp);
  return dt * (w0 * g + (w1 - w0) * g * g / (2 * ramp) + w1 * (f - g));
}

const keyAt = (keys, t) => {
  let lo = 0, hi = keys.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (keys[mid].t <= t) lo = mid; else hi = mid - 1;
  }
  return keys[lo];
};

/** Attitude of a blind round at battle time t. */
export function blindAttitude(keys, t, out) {
  const { q, way, t: t0 } = keyAt(keys, t);
  const f = Math.max(0, (t - t0) / way.dt);
  out.setFromAxisAngle(way.axis, turned(way, f)).multiply(q);
  return way.last ? out : out.premultiply(_r.slerpQuaternions(UNTURNED, way.rest, f));
}

/** Roll of a round that is still steered (it keeps the roll it was launched with). */
export function guidedRoll(body, t, nose) {
  const { ups } = body;
  if (t <= ups[0].t) return body.roll;
  let i = ups.length - 1;
  while (ups[i].t > t) i--;
  const a = ups[i], b = ups[i + 1];
  if (b) _v.lerpVectors(a.up, b.up, (t - a.t) / (b.t - a.t)); else _v.copy(a.up);
  return rollOf(nose, _v);
}

/**
 * The thrusters that stay open on a blind round are fixed to the body, but the
 * recording holds the mean push of each second in the world frame. Turning
 * that mean back by the attitudes it was made of gives the body direction.
 * Which ring it is shows in the turn it causes, unless the motor or a leak
 * turns the round harder.
 */
function stuckThrusters(tr, keys, rings) {
  const push = new THREE.Vector3(), mean = new THREE.Vector3();
  let from = Infinity, to = -Infinity;
  const { samples } = tr;
  for (let i = 1; i < samples.length; i++) {
    const s = samples[i].state, t1 = samples[i].t, t0 = Math.max(samples[i - 1].t, tr.disabledAt);
    if (!s.rcs || !blind(s) || t1 <= t0) continue;
    from = Math.min(from, t0); to = t1;
    mean.set(0, 0, 0);
    for (let k = 0; k < 10; k++) {
      blindAttitude(keys, t0 + (t1 - t0) * (k + 0.5) / 10, _q).invert();
      mean.add(_v.fromArray(s.rcs).applyQuaternion(_q));
    }
    push.addScaledVector(mean, 0.1);
  }
  push.z = 0;
  if (!(push.lengthSq() > 1e-8)) return null;
  push.normalize();
  // Turn of the first second, seen from the body: nose x push for the forward ring
  _v.copy(keys[1]?.spin || keys[0].spin).applyQuaternion(_q.copy(keys[1]?.q || keys[0].q).invert());
  const lever = _v.dot(_x.crossVectors(Z, push));
  return { from, to, push, aft: rings > 1 || lever < 0, fore: rings > 1 || lever >= 0 };
}

/** The bell stays where the gimbal froze: body x/y tilt (rad) of its exit, from the turn it causes. */
function frozenBell(keys) {
  const next = keys[1];
  if (!next) return null;
  _v.copy(next.spin).divideScalar(next.t - keys[0].t).applyQuaternion(_q.copy(next.q).invert());
  // at full thrust a radian would give the round about 150 rad/s2
  const tilt = Math.min(0.087, _v.length() / 150);
  _v.cross(Z);
  return _v.lengthSq() > 1e-8 ? _v.normalize().multiplyScalar(tilt) : null;
}

/**
 * `tr.body` of a torpedo track (WeaponTimeline), or null for a round without a
 * scratch. `faults` are its events: { stuckRcs, breakAt, leaks: [{ t, section, face, radius, p }] }.
 */
export function torpedoBody(tr, faults) {
  const { samples } = tr;
  if (!samples.some(s => s.state.up)) return null;
  const body = { ups: [], roll: 0, keys: null, broken: null, stuck: null, bell: null, leaks: [], pressure: [], hot: new Map() };
  for (const { t, state: s } of samples) {
    if (s.up && !blind(s) && t <= tr.disabledAt) body.ups.push({ t, up: new THREE.Vector3().fromArray(s.up) });
    if (!s.hot) continue;
    body.hot.set(s, s.hot.map(([section, face, kelvin, state, radius]) => (
      { code: patchCode(section, face), kelvin, state, radius })));
  }
  const nose = new THREE.Vector3();
  const steered = t => attitudeAt(tr.thrusters, t, nose);
  const first = samples.find(s => s.t > tr.disabledAt + 1e-6 && blind(s.state));
  if (first) {
    if (!body.ups.length) {
      // Blinded without a warning: turn its first recorded attitude back
      const s = first.state, spin = new THREE.Vector3().fromArray(s.spin || [0, 0, 0]);
      const angle = -0.5 * spin.length() * (first.t - tr.disabledAt);
      _q.setFromAxisAngle(spin.lengthSq() > 0 ? spin.normalize() : Z, angle);
      body.ups.push({ t: tr.disabledAt, up: new THREE.Vector3().fromArray(s.up).applyQuaternion(_q) });
    }
  }
  if (!body.ups.length) return null;
  body.roll = rollOf(steered(body.ups[0].t), body.ups[0].up);
  if (first) {
    steered(tr.disabledAt);
    const roll = guidedRoll(body, tr.disabledAt, nose);
    const start = new THREE.Quaternion().setFromUnitVectors(Z, nose).multiply(_r.setFromAxisAngle(Z, roll));
    body.keys = blindKeys(samples, tr.disabledAt, start, faults.breakAt);
    body.stuck = stuckThrusters(tr, body.keys, faults.stuckRcs);
    const t = body.keys.breakT;
    if (t !== undefined) {
      const q = blindAttitude(body.keys, t, new THREE.Quaternion());
      const spin = body.keys.find(key => key.t > t).spin.clone(), rate = spin.length() || 1;
      const nose = new THREE.Vector3(0, 0, 1).applyQuaternion(q);
      // `fling`: how the nose moves as the joint lets go, model units a second for each unit of lever
      body.broken = { t, q, nose, rate, axis: spin.clone().divideScalar(rate), fling: spin.cross(nose) };
      if (body.stuck) body.stuck.to = Math.min(body.stuck.to, t);
    }
    if (first.state.thr > 0) body.bell = frozenBell(body.keys);
    // A motor stuck in the terminal burn keeps that look
    body.terminal = !!samples.findLast(s => s.t <= tr.disabledAt)?.state.term;
  }
  body.leaks = faults.leaks.map(leak => ({ ...leak, ...facePlace(leak.section, leak.face) }));
  if (body.leaks.length) {
    const opened = body.leaks[0];
    body.pressure.push({ t: opened.t, p: opened.p });
    for (const { t, state: s } of samples) if (t > opened.t + 1e-6) body.pressure.push({ t, p: s.p ?? (blind(s) ? 0 : 1) });
  }
  return body;
}

/**
 * Where the two halves of a broken round are, `age` seconds after it came
 * apart: from the recorded place to the origin of the model (model units,
 * world axes). Each turns about its own centre of mass. The recorded track
 * leaps from the whole round's centre to the front half's; that leap is
 * spread over HALF_SETTLE_S. `settle` 1 leaves it out (contact with a hull).
 */
const HALF_SETTLE_S = 4;
export function frontOrigin(broken, age, nose, out, settle = 0) {
  const left = (1 - THREE.MathUtils.smoothstep(age, 0, HALF_SETTLE_S)) * (1 - settle);
  return out.copy(broken.nose).multiplyScalar(left).addScaledVector(nose, settle - 1).multiplyScalar(BREAK.front);
}
/** The rear half: its attitude goes to `q`. It leaves the front half at the speed both were whirling at. */
export function rearOrigin(broken, age, q, out) {
  q.setFromAxisAngle(broken.axis, broken.rate * age).multiply(broken.q);
  return out.copy(Z).applyQuaternion(q).negate().add(broken.nose).multiplyScalar(BREAK.rear)
    .addScaledVector(broken.fling, (BREAK.rear - BREAK.front) * age);
}

/** Tank pressure 0..1 at t, 1 before any leak. The gas cushion is gone in a fraction of the first second. */
export function pressureAt(body, t) {
  const list = body.pressure;
  if (!list.length || t <= list[0].t) return 1;
  let i = list.length - 1;
  while (list[i].t > t) i--;
  const a = list[i], b = list[i + 1];
  if (!b) return Math.min(1, a.p);
  let f = (t - a.t) / (b.t - a.t);
  if (i === 0) f = 1 - (1 - f) ** 6;
  return Math.min(1, a.p + (b.p - a.p) * f);
}

/** What a stuck motor or thruster still gets out of tanks at pressure p: weaker, then coughing, then nothing. */
export function sputter(p, t, seed) {
  if (p <= FEED_STOP) return 0;
  const rough = 1 - THREE.MathUtils.smoothstep(p, 0.17, 0.36);
  if (!rough) return 1;
  const x = t * 11 + seed * 50, i = Math.floor(x);
  const n = k => { const h = Math.sin(k * 127.1 + seed * 311.7) * 43758.5453; return h - Math.floor(h); };
  const level = n(i) + (n(i + 1) - n(i)) * THREE.MathUtils.smoothstep(x - i, 0.2, 0.8);
  return 1 - rough * clamp01((0.75 - level) * 3);
}

/**
 * Patches of a round to draw at time t between two recorded states: those that
 * glow or are damaged, the worst PATCH_SLOTS of them, into `out`.
 */
export function patchesAt(body, state, next, f, out = []) {
  out.length = 0;
  const a = body.hot.get(state), b = body.hot.get(next);
  const add = (p, k, s, r) => { if (s > 0 || k >= GLOW_K) out.push({ code: p.code, kelvin: k, state: s, radius: r }); };
  for (const p of a || []) {
    const q = b?.find(x => x.code === p.code);
    const k = q ? q.kelvin : AMBIENT_K;
    if (next === state || f <= 0) add(p, p.kelvin, p.state, p.radius);
    else add(p, p.kelvin + (k - p.kelvin) * f, q ? p.state + (q.state - p.state) * f : p.state, q ? p.radius + (q.radius - p.radius) * f : p.radius);
  }
  if (b && f > 0) for (const q of b) if (!a?.some(p => p.code === q.code)) add(q, AMBIENT_K + (q.kelvin - AMBIENT_K) * f, q.state * f, q.radius);
  if (out.length > PATCH_SLOTS) {
    out.sort((p, q) => q.state * 1000 + q.kelvin - p.state * 1000 - p.kelvin || p.code - q.code);
    out.length = PATCH_SLOTS;
  }
  return out;
}

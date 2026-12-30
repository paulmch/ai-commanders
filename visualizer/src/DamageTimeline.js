/**
 * DamageTimeline - pure (no three.js) derivation of every ship's damage
 * history from a recording, so the renderer can ask "what does this ship
 * look like at battle time t?" and get the same answer however the
 * timeline was reached (playback, seek forward, scrub back).
 *
 * A "mark" is one wound on a hull: a coilgun crater, a torpedo breach, or
 * a secondary explosion such as a magazine cook-off.
 * Marks carry everything the renderer needs to place them without any
 * randomness of its own: a seeded aim (section, azimuth, radial/axial
 * fraction), severity, whether it breached the hull (venting), what vented
 * (atmosphere / fuel / reactor coolant, from same-tick module events) and
 * the ship's recorded kinematics at the moment of impact (for spall that
 * flies off in world space).
 *
 * Coordinates: world metres as recorded; ship-local frame is the hull
 * frame of HullFrame.js: +Z nose, +Y dorsal (the recorded `up` when the
 * trace has it, else the viewer's lookAt roll with world-up +Y).
 */

import { hullBasis, interpAttitude, validUp } from './HullFrame.js';
import { Interpolator } from './Interpolator.js';
import { getModules3DForShipType } from './shipModules.js';

/**
 * Resolve both a hit and its effects to the same instant without changing
 * the recording's tick order. Several rounds can land in a tick, and the
 * simulator processes a salvo in launch order, not necessarily arrival order.
 */
export function contactTimes(events) {
  const hits = new Map();
  for (const e of events || []) {
    const data = e?.data;
    if (!Number.isFinite(data?.impact_time_s)) continue;
    const id = data.projectile_id ?? data.torpedo_id;
    if (id != null) hits.set(id, data.impact_time_s);
  }
  return e => Number.isFinite(e.data?.impact_time_s) ? e.data.impact_time_s
    : hits.get(e.data?.ordnance_id) ?? e.timestamp;
}

// ---------------------------------------------------------------------------
// Deterministic hashing
// ---------------------------------------------------------------------------
export function hashString(s) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

/** Integer mix of up to four ints -> uniform float in [0, 1). */
export function hash01(a, b = 0, c = 0, d = 0) {
  let h = (Math.imul(a | 0, 0x9e3779b1) ^ Math.imul(b | 0, 0x85ebca77) ^
    Math.imul(c | 0, 0xc2b2ae3d) ^ Math.imul(d | 0, 0x27d4eb2f)) >>> 0;
  h ^= h >>> 15; h = Math.imul(h, 0x2c1b3c6d) >>> 0;
  h ^= h >>> 12; h = Math.imul(h, 0x297a2d39) >>> 0;
  h ^= h >>> 15;
  return (h >>> 0) / 4294967296;
}

// ---------------------------------------------------------------------------
// Trace kinematics
// ---------------------------------------------------------------------------

/** Index pair bracketing t and the blend between them. */
export function frameBracket(trace, t) {
  const n = trace.length;
  if (!n) return null;
  if (t <= trace[0].t) return { i0: 0, i1: 0, a: 0 };
  if (t >= trace[n - 1].t) return { i0: n - 1, i1: n - 1, a: 0 };
  let lo = 0, hi = n - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (trace[mid].t <= t) lo = mid; else hi = mid;
  }
  const span = trace[hi].t - trace[lo].t;
  return { i0: lo, i1: hi, a: span > 0 ? (t - trace[lo].t) / span : 0 };
}

/**
 * Ship pose at battle time t, interpolated as for the drawn hull. Returns
 * null when the ship is absent. Writes into `out` when given.
 * {pos, vel, fwd (unit), up (unit, or null on recordings without it),
 * hull (0..1), dying, destroyed}
 */
export function shipStateAt(trace, shipId, t, out = null) {
  const b = frameBracket(trace, t);
  if (!b) return null;
  const s0 = trace[b.i0].ships?.[shipId];
  const s1 = trace[b.i1].ships?.[shipId] || s0;
  if (!s0 || !s0.pos) return null;
  const a = b.a;
  const o = out || { pos: [0, 0, 0], vel: [0, 0, 0], fwd: [0, 0, 1], hull: 1, dying: false, destroyed: false };
  for (let k = 0; k < 3; k++) {
    o.pos[k] = s0.pos[k] + ((s1.pos?.[k] ?? s0.pos[k]) - s0.pos[k]) * a;
    const v0 = s0.vel?.[k] ?? 0, v1 = s1.vel?.[k] ?? v0;
    o.vel[k] = v0 + (v1 - v0) * a;
    const f0 = s0.fwd?.[k] ?? (k === 2 ? 1 : 0), f1 = s1.fwd?.[k] ?? f0;
    o.fwd[k] = f0 + (f1 - f0) * a;
  }
  const span = trace[b.i1].t - trace[b.i0].t;
  if (span > 0 && s0.vel && s1.vel && s1.pos) {
    Interpolator.hermiteVec3(s0.pos, s0.vel, s1.pos, s1.vel, span, a, o.pos);
  }
  const up0 = validUp(s0.up), up1 = validUp(s1.up);
  if ((up0 || up1) && s0.fwd && s1.fwd) {
    o.up = o._up || (o._up = [0, 1, 0]);
    interpAttitude(s0.fwd, up0 || up1, s1.fwd, up1 || up0, a, o.fwd, o.up);
  } else {
    const f = s0.fwd && s1.fwd ? Interpolator.slerpVec3(s0.fwd, s1.fwd, a) : o.fwd;
    const fl = Math.hypot(...f) || 1;
    for (let k = 0; k < 3; k++) o.fwd[k] = f[k] / fl;
    o.up = null;
  }
  const h0 = s0.hull ?? 100, h1 = s1.hull ?? h0;
  o.hull = Math.max(0, Math.min(1, (h0 + (h1 - h0) * a) / 100));
  // discrete flags switch at their frame, like the Interpolator
  const cur = a < 1 ? s0 : s1;
  o.dying = !!cur.dying;
  o.destroyed = !!cur.destroyed;
  return o;
}

/**
 * Ship-local basis for a forward vector. With the recorded `up` it is the
 * ship's real frame (HullFrame.hullBasis); without, identical to three.js
 * Object3D.lookAt for a non-camera object with up = +Y:
 * z = fwd, x = normalize(up x z), y = z x x.
 */
export function localBasis(fwd, out = null, up = null) {
  const o = out || { x: [0, 0, 0], y: [0, 0, 0], z: [0, 0, 0] };
  const z = o.z, x = o.x, y = o.y;
  z[0] = fwd[0]; z[1] = fwd[1]; z[2] = fwd[2];
  if (validUp(up)) { hullBasis(z, up, x, y); return o; }
  x[0] = z[2]; x[1] = 0; x[2] = -z[0];      // (0,1,0) x z
  let xl = Math.hypot(x[0], x[2]);
  if (xl < 1e-6) { x[0] = 1; x[2] = 0; xl = 1; }  // looking straight up/down
  x[0] /= xl; x[2] /= xl;
  y[0] = z[1] * x[2] - z[2] * x[1];
  y[1] = z[2] * x[0] - z[0] * x[2];
  y[2] = z[0] * x[1] - z[1] * x[0];
  return o;
}

export function worldToLocalDir(fwd, d, up = null) {
  const B = localBasis(fwd, null, up);
  const dot = (u) => u[0] * d[0] + u[1] * d[1] + u[2] * d[2];
  return [dot(B.x), dot(B.y), dot(B.z)];
}

export function localToWorldDir(fwd, l, up = null) {
  const B = localBasis(fwd, null, up);
  return [
    B.x[0] * l[0] + B.y[0] * l[1] + B.z[0] * l[2],
    B.x[1] * l[0] + B.y[1] * l[1] + B.z[1] * l[2],
    B.x[2] * l[0] + B.y[2] * l[1] + B.z[2] * l[2]
  ];
}

// ---------------------------------------------------------------------------
// Visual curves (shared by renderer and tests)
// ---------------------------------------------------------------------------

/**
 * Crater temperature: white-hot on impact, orange within a few seconds,
 * a dull red ember by ~10 s, black scorch by ~18 s. 0 before impact.
 * Bigger wounds hold their heat longer.
 */
export function craterHeat(age, severity = 1) {
  if (age < 0) return 0;
  const k = 0.75 + 0.35 * Math.min(severity, 1.6);
  const peak = 0.55 + 0.45 * Math.min(severity, 1.35);
  const h = 1.15 * Math.exp(-age / (1.4 * k)) + 0.45 * Math.exp(-age / (8.0 * k));
  return age > 24 * k ? 0 : peak * h * Math.min(1, age / 0.05 + 0.2);
}

const VENT_TAU = { atmo: 16, fuel: 40, coolant: 26, fire: 9 };

// Keep the recorded time constant intact. The visible air cloud also
// depends on which spaces are still pressurised when the plate opens.
export function ventTau(mark) {
  if (Number.isFinite(mark.ventTau) && mark.ventTau > 0) return mark.ventTau;
  return (VENT_TAU[mark.vent] || 16) * (0.7 + 0.6 * (mark.ventSize || 0));
}

/** Seconds a vent keeps running (for scheduling / culling). */
export function ventLife(mark) {
  if (!mark.vent || !(mark.ventSize > 0)) return 0;
  if (mark.vent !== 'atmo') return ventTau(mark) * Math.log(Math.max(1, mark.ventSize / 0.035));
  const pressure = mark.ventPressure ?? 1;
  if (pressure * mark.ventSize < 0.015) return 0;
  const scale = Math.max(0.65, Math.min(1.2, ventTau(mark) / 18));
  return scale * (5.7 - 1.6 * Math.min(1, mark.ventSize)) * (0.25 + 0.75 * Math.sqrt(pressure));
}

export const VENT_OPEN_S = 0.045;

/** Instantaneous outflow at the breach, sampled in battle seconds. */
export function ventStrength(mark, age) {
  if (!mark.vent || age <= 0) return 0;
  const life = ventLife(mark);
  if (age >= life) return 0;
  const opening = Math.min(1, age / VENT_OPEN_S);
  if (mark.vent !== 'atmo') {
    // Tanks and burning magazines have their own supply after isolation.
    const surge = 1 + 0.35 * Math.exp(-age / 0.38);
    return Math.min(1, opening * mark.ventSize * surge * Math.exp(-age / ventTau(mark)));
  }
  // Fast decompression, then a smaller feed from adjoining spaces
  // pinched off by closing bulkheads. No long, constant rocket exhaust.
  const f = age / life;
  const flow = 0.8 * Math.exp(-5.6 * f) + 0.2 * Math.exp(-1.8 * f);
  const seal = Math.max(0, (f - 0.32) / 0.68);
  return opening * Math.min(1, mark.ventSize) * (mark.ventPressure ?? 1)
    * flow * (1 - seal * seal * (3 - 2 * seal));
}

const axialZone = x => x > 1 / 3 ? 'fwd' : x < -1 / 3 ? 'aft' : 'mid';

function airZone(m) {
  const panel = String(m.physHit?.panel ?? '');
  if (panel === 'nose' || m.section === 'nose') return 'fwd';
  if (panel === 'tail' || m.section === 'tail') return 'aft';
  // The smaller hulls have just two armour bands. A hole a little
  // forward of centre can still be in the central compartment.
  if (Number.isFinite(m.physHit?.axial)) return axialZone(2 * m.physHit.axial);
  if (m.hitPos) return axialZone(m.hitPos[2]);
  if (Number.isFinite(m.physVent?.axial)) return axialZone(2 * m.physVent.axial);
  if (panel.endsWith('_fwd')) return 'fwd';
  if (panel.endsWith('_aft')) return 'aft';
  return 'mid'; // no coordinates on early recordings
}

// Visual air supply, per ship. Freeze each opening's share on the timeline
// so skipping, rewinding and live appends need no mutable pressure state.
function assignAirSupply(sd, shipType) {
  const spaces = shipType ? getModules3DForShipType(shipType).modules : [];
  const lostHull = {}, lostRoom = {};
  for (const { t, name, destroyed } of sd.modules) {
    if (!destroyed) continue;
    const hull = /^(forward|central|aft) hull section$/i.exec(name);
    if (hull) {
      const zone = { forward: 'fwd', central: 'mid', aft: 'aft' }[hull[1].toLowerCase()];
      lostHull[zone] = Math.min(lostHull[zone] ?? Infinity, t);
    } else {
      const room = spaces.find(r => r.name === name);
      if (!room || !['crew', 'bridge', 'magazine', 'cargo'].includes(room.type)) continue;
      const zone = axialZone(room.x);
      lostRoom[zone] = Math.min(lostRoom[zone] ?? Infinity, t);
    }
  }
  const capAt = (z, t) => (lostHull[z] < t ? 0.08 : lostRoom[z] < t ? 0.3 : 1);
  assignFireAir(sd, capAt);
  const air = { fwd: 1, mid: 1, aft: 1 };
  const vents = sd.marks.filter(m => m.vent === 'atmo');
  for (let i = 0; i < vents.length;) {
    // All holes opened together share the rush, independent of event order.
    const area = { fwd: 0, mid: 0, aft: 0 };
    const remaining = { ...air };
    let end = i;
    while (end < vents.length && vents[end].t - vents[i].t < 1e-6) {
      const m = vents[end++];
      m.ventZone = airZone(m);
      area[m.ventZone] += m.ventSize;
    }
    for (let j = i; j < end; j++) {
      const m = vents[j], z = m.ventZone;
      // The hit that destroys a compartment releases its air. Only
      // subsequent breaches find a wreck with isolated pockets left.
      const cap = capAt(z, m.eventT);
      m.ventPressure = Math.min(air[z], cap) / Math.max(1, area[z]);
      remaining[z] = Math.min(remaining[z], cap);
    }
    // An intact section can still isolate rooms. Once wrecked it loses
    // the residual pockets much faster on subsequent hits.
    for (const z of ['fwd', 'mid', 'aft']) {
      const drain = remaining[z] <= 0.08 ? 2.2 : 1.4;
      air[z] = remaining[z] * Math.exp(-drain * area[z]);
    }
    i = end;
  }
}

/**
 * The air a fire at each breach can burn: `fireAir` (0..1) is what its
 * section still holds when the hole opens, `fireLeft` its share of what is
 * still there when the ship starts to die. Every hole empties the section,
 * a leaking tank as well: gas from there takes the air along. Same drain as
 * the visible air (assignAirSupply), and frozen on the marks like it.
 */
function assignFireAir(sd, capAt) {
  const holes = sd.marks.filter(m => m.penetrated && m.vent && m.ventSize > 0);
  const dying = sd.dyingStart ?? sd.dyingEvent?.t ?? Infinity;
  const air = { fwd: 1, mid: 1, aft: 1 }, count = { fwd: 0, mid: 0, aft: 0 };
  let left = null;
  const settle = () => {
    left = {};
    for (const z in air) left[z] = Math.min(air[z], capAt(z, dying)) / Math.max(1, count[z]);
  };
  for (let i = 0; i < holes.length;) {
    const t = holes[i].t;
    if (!left && t > dying) settle();
    const group = [];
    while (i < holes.length && holes[i].t - t < 1e-6) group.push(holes[i++]);
    const area = { fwd: 0, mid: 0, aft: 0 };
    for (const m of group) area[airZone(m)] += m.ventSize;
    for (const m of group) {
      const z = airZone(m);
      m.fireAir = Math.min(air[z], capAt(z, m.eventT)) / Math.max(1, area[z]);
      count[z]++;
    }
    for (const z in air) air[z] *= Math.exp(-(air[z] <= 0.08 ? 2.2 : 1.4) * area[z]);
  }
  if (!left) settle();
  for (const m of holes) m.fireLeft = left[airZone(m)];
}

/**
 * Dying-reactor pulse rate (Hz) `ttd` seconds before detonation: ~0.6 Hz
 * with a long fuse, climbing to 4 Hz at the end (f = 0.5 + 3.5 / (ttd + 1)).
 */
export function reactorPulseRate(ttd) {
  return 0.5 + 3.5 / (Math.max(0, ttd) + 1);
}

/**
 * Exterior plate temperature and the maximum distance the heat has travelled
 * either way from the reactor, as a fraction of hull length. Use the actual
 * start and end of this ship's failure, so even a short fuse gets the whole
 * progression. A live trace with no end or fuse warms up without predicting
 * the detonation. The optional dark coast uses the same clock as the blast.
 */
export function reactorFailureAt(sd, now, death = null, out = {}) {
  const end = death ? shipDetonationTime(death, sd?.deathTime) : detonationTime(sd);
  const start = sd?.dyingStart ?? sd?.dyingEvent?.t ?? death?.time;
  out.progress = out.heat = out.reach = out.age = 0;
  if (!Number.isFinite(start) || !Number.isFinite(now) || now < start ||
      (Number.isFinite(end) && now >= end)) return out;
  const age = now - start;
  const f = Number.isFinite(end) ? age / (end - start) : 0.85 * age / (age + 8);
  out.age = age;
  out.progress = f;
  out.reach = 0.032 + 0.118 * f;
  out.heat = 0.34 + 0.39 * f + 0.27 * f * f * f * f;
  return out;
}

/**
 * Beat of the failing reactor, 0..1: the casing brightens with the same
 * quickening rate as the HUD bracket (reactorPulseRate). The phase is the
 * closed integral of that rate over the time left, so a seek lands on the
 * same beat as playback. Without a known end (live) it beats at 0.9 Hz.
 */
export function reactorPulseAt(sd, now, death = null) {
  const end = death ? shipDetonationTime(death, sd?.deathTime) : detonationTime(sd);
  const start = sd?.dyingStart ?? sd?.dyingEvent?.t ?? death?.time;
  if (!Number.isFinite(start) || !Number.isFinite(now) || now < start || now >= (end ?? Infinity)) return 0;
  const left = end - now;
  const cycles = Number.isFinite(end) ? -(0.5 * left + 3.5 * Math.log(left + 1)) : 0.9 * (now - start);
  const x = 0.5 - 0.5 * Math.cos(2 * Math.PI * cycles);
  return x * x * (3 - 2 * x);
}

/**
 * There is nothing to burn with outside the hull. A breach burns only while
 * the ship's own air still streams out past it (e-folding, s, for a full
 * section). Propellant that goes on leaking after that is a cold jet.
 */
export const FLAME_AIR_S = 2.2;
const BURN_PEAK = { atmo: 0.72, fuel: 1, coolant: 0.4, fire: 1 };

/**
 * What feeds the fire at a hole: [level as it opens, e-folding time (s),
 * level it can take again at as the reactor fails]. The one source for the
 * flames (breachBurn) and the glow inside the crater (render/Craters.js).
 * Only a burning magazine carries its own oxidiser: it needs no air, and
 * goes out together with its vent.
 */
export function burnFeed(mark) {
  if (!mark.penetrated) return [0, 1, 0];
  const vent = mark.vent || 'atmo';
  const level = (BURN_PEAK[vent] ?? 0.72) * (0.35 + 0.42 * Math.min(1.6, mark.severity || 0.5));
  const left = (mark.fireLeft ?? 1) * (0.45 + 0.55 * hash01(mark.seed, 61));
  if (vent === 'fire') return [level, 0.65 * ventTau(mark), left];
  const air = mark.fireAir ?? 1;
  return [level * air, FLAME_AIR_S * (0.4 + 0.6 * Math.sqrt(air)), left];
}

/**
 * Fire at a breach `age` seconds after the hit, 0..1: it catches a beat
 * after the plate opens and starves as its compartment empties, so a hole
 * into a section that has lost its air hardly burns at all. In a failing
 * ship (`fail` = reactor heat 0..1) old holes take again where there is air
 * left. Pure function of battle time.
 */
export function breachBurn(mark, age, fail = 0) {
  if (!mark.penetrated || !(age > 0)) return 0;
  const [level, tau, left] = burnFeed(mark);
  const lit = Math.min(1, age / 0.5);
  const again = fail > 0.34 ? Math.min(1, (fail - 0.34) / 0.45) * left : 0;
  const burn = Math.min(1, lit * lit * (3 - 2 * lit) * Math.max(level * Math.exp(-age / tau), again));
  return burn < 0.02 ? 0 : burn;
}

/** What a reactor shot to pieces still puts into its flash; an intact one gives 1. */
export const FLASH_FLOOR = 0.4;

/**
 * Strength of the detonation flash from the health (0..1) of the main reactor
 * just before it let go. An intact one runs away with its whole plasma in the
 * chamber, a holed one has been losing it. Unknown (older recordings): 1.
 */
export function reactorFlashPower(health) {
  return Number.isFinite(health) ? FLASH_FLOOR + (1 - FLASH_FLOOR) * clamp01(health) : 1;
}

/** Whether a recorded module name is the reactor itself, not its bulkheads or the auxiliary one. */
export function isMainReactor(name) {
  return /reactor/i.test(name || '') && !/bulkhead|armou?r|secondary/i.test(name);
}

/**
 * Glare of a reactor breach. At full power peak white holds for 120 ms and
 * clears over ~0.4 s: short, but long enough for the eye at any frame rate. A
 * weaker flash is shorter, never under 80 ms.
 */
export function reactorFlash(age, power = 1) {
  const long = 0.5 + 0.5 * power;
  if (!(age >= 0 && age < 0.56 * long)) return 0;
  const t = Math.max(0, age - 0.12 * long) / (0.17 * long);
  return Math.exp(-t * t);
}

/** Seconds spall debris from a mark stays in flight. */
export const SPALL_LIFE = 14;

/** A coilgun hit this far off the armour normal skids along the plating. */
export const GRAZE_DEG = 60;

/** Fleet-range bracket flash after a weapon hit (ContactOverlay). */
export const HIT_FLASH_S = 1.5;

/**
 * Persistent blast preset (render/Explosion.js KINDS) for a hit mark.
 * Torpedoes are 250 kg kinetic penetrators: only a recorded explosive
 * yield (legacy warhead rounds) gets the warhead fireball; a round the
 * armour stops is a kinetic strike, one that punches through a breach.
 * Coilgun slugs pierce when they penetrate, skid in a spark fan along the
 * plating when grazing, and otherwise crater the armour.
 */
export function impactPreset(m) {
  if (m.kind === 'torpedo') {
    if (m.explosive > 0) return 'warhead';
    return m.penetrated ? 'breach' : 'kineticStrike';
  }
  if (m.kind === 'slug') {
    if (m.penetrated) return 'pierce';
    return (m.angle || 0) > GRAZE_DEG ? 'graze' : 'impact';
  }
  return null;
}

/**
 * Blast scale (scene km) of a hit mark's preset on a hull drawn `W` wide.
 * Kinetic strikes are capped to a fraction of the displayed beam so a
 * stopped penetrator never swallows the ship it bounced off; a warhead
 * keeps its old energy-driven size.
 */
export function impactScale(m, W) {
  const E = Math.max(0.1, recordedEnergy(m.energy, 1));
  const preset = m.strike || impactPreset(m);
  if (preset === 'warhead') return Math.max(1.4, Math.min(3.2, 0.9 * Math.pow(Math.max(E, 8), 0.3)));
  if (preset === 'kineticStrike' || preset === 'breach') return Math.min(0.35 * W, 0.22 * Math.pow(E, 0.4));
  return Math.min(0.3 * W, Math.max(0.12, 0.2 * Math.pow(E, 0.35)));
}

// Art direction for recorded hits. Compress the replay's energy range so a
// small hit stays readable and an outlier can't swamp the particle budget.
function impactStrength(gj) {
  return clamp01(Math.log2(1 + Math.max(0, gj)) / 5);
}

function recordedEnergy(value, fallback) {
  return Number.isFinite(value) && value >= 0 ? value : fallback;
}

// ---------------------------------------------------------------------------
// Timeline
// ---------------------------------------------------------------------------

function ventKind(modules, penetrated) {
  if (!penetrated) return null;
  const names = modules.map(m => m.toLowerCase());
  if (names.some(n => n.includes('reactor'))) return 'coolant';
  if (names.some(n => n.includes('fuel'))) return 'fuel';
  if (names.some(n => n.includes('engine'))) return 'fire';
  return 'atmo';
}

/** Section a hit lands on, normalised. */
function normSection(s) {
  s = (s || '').toLowerCase();
  if (s.startsWith('nose') || s === 'front' || s === 'bow') return 'nose';
  if (s.startsWith('tail') || s === 'aft' || s === 'rear' || s === 'stern') return 'tail';
  return 'lateral';
}

/**
 * Build the per-ship damage timeline.
 *
 * @param {Object} rec   recording-shaped: {events, sim_trace, ships?}
 * @param {Object} opts  impactTime(event) -> visual time of a coilgun hit
 *                       (defaults to the event timestamp)
 * @returns {{trace, ships: Map<string, ShipDamage>, marks: Mark[]}}
 *   marks is every mark of every ship sorted by time.
 */
export function buildDamageTimeline(rec, opts = {}) {
  const events = rec.events || [];
  const trace = rec.sim_trace || rec.simTrace || [];
  const contact = contactTimes(events);
  const impactTime = opts.impactTime || contact;
  const ships = new Map();
  const ensure = (id) => {
    if (!ships.has(id)) {
      ships.set(id, {
        id, seed: hashString(id), marks: [], dyingStart: null, deathTime: null,
        modules: [], firstT: null, armor0: null, dyingEvent: null, wrecks: [],
        engine: [], blastHits: [], cookoffs: [], washes: []
      });
    }
    return ships.get(id);
  };

  // Death spiral windows and as-built armour from the trace
  for (const frame of trace) {
    for (const [id, s] of Object.entries(frame.ships || {})) {
      const sd = ensure(id);
      if (sd.firstT === null) sd.firstT = frame.t;
      if (!sd.armor0 && s.armor) sd.armor0 = { ...s.armor };
      if (s.dying && sd.dyingStart === null && sd.deathTime === null) sd.dyingStart = frame.t;
      if (s.destroyed && sd.deathTime === null) sd.deathTime = frame.t;
    }
  }

  // A last known velocity survives even when both ends of a step miss
  // the hull. The relative velocity supplies the actual incoming ray.
  const roundLast = new Map();
  for (const frame of trace) {
    for (const tp of frame.torpedoes || []) roundLast.set(tp.id, tp);
    for (const p of frame.projectiles || []) roundLast.set(p.id, p);
  }

  // Same-tick bookkeeping: kinetic armour breaches and module hits. A
  // torpedo's breach is read from events naming the round (v3: armour
  // damage / hull damage / penetration carry torpedo_id or ordnance_id),
  // else from the same-tick kinetic armour event of matching energy.
  const kineticPen = [];        // {ship, t, dmg, penetrated}
  const torpPen = new Map();    // torpedo id -> penetrated
  // Match on the recording tick, before interpolating the visual hit time.
  // A volley can put several rounds on the same panel in the same tick.
  const absorbed = new Map();
  const armorKey = (ship, t, id) => JSON.stringify([ship, t, id]);
  const penTicks = [];          // legacy penetration events: {ship, t}
  const penVentByOrdnance = new Map();  // ordnance_id -> physical vent spec
  const penVentsByTick = [];            // {ship, t, spec}
  const penHitByOrdnance = new Map();   // ordnance_id -> physical hit/cone spec
  const penHitsByTick = [];             // {ship, t, spec}
  const warheads = new Map();   // torpedo id -> launch warhead_gj
  const wreckEvents = [];
  const blastEvents = [], reactorBlasts = [], cookoffEvents = [];
  const gunShots = new Map();   // ship -> Map(slot -> [t]) (non-spinal guns)
  const gunOfRound = new Map(); // projectile id -> gun class (gunClass)
  const extractVentSpec = (d) => {
    if (!d || !d.vent_kind) return null;
    const dir = Array.isArray(d.vent_local_dir) && d.vent_local_dir.length === 3
      ? d.vent_local_dir.map(Number) : null;
    return {
      kind: d.vent_kind,
      tau: Number(d.vent_tau_s) || 0,
      size: Number(d.vent_size) || 0,
      dir: dir && dir.every(Number.isFinite) ? dir : null,
      axial: Number.isFinite(d.vent_axial) ? Number(d.vent_axial) : null,
    };
  };
  const extractHitSpec = (d) => {
    if (!d) return null;
    const pos = Array.isArray(d.hit_local_pos) && d.hit_local_pos.length === 3
      ? d.hit_local_pos.map(Number) : null;
    const dir = Array.isArray(d.hit_local_dir) && d.hit_local_dir.length === 3
      ? d.hit_local_dir.map(Number) : null;
    const hasPos = pos && pos.every(Number.isFinite);
    const hasDir = dir && dir.every(Number.isFinite);
    const hasThrough = typeof d.through_penetration === 'boolean';
    if (!hasPos && !hasDir && !hasThrough && !d.armor_panel && !Number.isFinite(d.hit_axial)) return null;
    return {
      panel: d.armor_panel,
      dv: d.impact_dv_ms,
      spin: d.impact_domega_deg_s,
      pos: hasPos ? pos : null,
      dir: hasDir ? dir : null,
      axial: Number.isFinite(d.hit_axial) ? Number(d.hit_axial) : null,
      flank: typeof d.hit_flank === 'string' ? d.hit_flank : null,
      through: hasThrough ? d.through_penetration : undefined,
    };
  };
  for (const e of events) {
    const d = e.data || {};
    const type = e.event_type;
    if (type === 'armor_damage') {
      const id = d.ordnance_id ?? d.projectile_id ?? d.torpedo_id;
      const gj = recordedEnergy(d.absorbed_gj);
      if (id != null && gj !== undefined) absorbed.set(armorKey(e.ship_id, e.timestamp, id), gj);
    }
    if (type === 'shot_fired' && d.projectile_id) gunOfRound.set(d.projectile_id, gunClass(d));
    if (type === 'armor_damage' && d.torpedo_id) {
      torpPen.set(d.torpedo_id, !!torpPen.get(d.torpedo_id) || !!d.penetrated);
    } else if (type === 'armor_damage' && d.source === 'kinetic') {
      kineticPen.push({ ship: e.ship_id, t: e.timestamp, dmg: d.damage_gj, penetrated: !!d.penetrated });
    } else if (type === 'damage_taken' && (d.torpedo_id || d.ordnance_id)) {
      torpPen.set(d.torpedo_id || d.ordnance_id, true);   // armour already gone
    } else if (type === 'penetration') {
      if (d.ordnance_id) torpPen.set(d.ordnance_id, true);
      else penTicks.push({ ship: e.ship_id, t: e.timestamp });
      const vs = extractVentSpec(d);
      if (vs) {
        if (d.ordnance_id) penVentByOrdnance.set(d.ordnance_id, vs);
        else penVentsByTick.push({ ship: e.ship_id, t: e.timestamp, spec: vs });
      }
      const hs = extractHitSpec(d);
      if (hs) {
        if (d.ordnance_id) penHitByOrdnance.set(d.ordnance_id, hs);
        else penHitsByTick.push({ ship: e.ship_id, t: e.timestamp, spec: hs });
      }
    } else if (type === 'torpedo_launched') {
      warheads.set(d.torpedo_id, d.warhead_gj || 0);
    } else if (type === 'ship_dying') {
      ensure(e.ship_id).dyingEvent = { t: e.timestamp, fuse: d.detonation_in_s ?? null };
    } else if (type === 'shot_fired' && d.weapon_slot && !(d.weapon_name || '').toLowerCase().includes('spinal')) {
      if (!gunShots.has(e.ship_id)) gunShots.set(e.ship_id, new Map());
      const slots = gunShots.get(e.ship_id);
      if (!slots.has(d.weapon_slot)) slots.set(d.weapon_slot, []);
      slots.get(d.weapon_slot).push(e.timestamp);
    }
    if (type === 'module_damaged' || type === 'module_destroyed') {
      ensure(e.ship_id).modules.push({
        t: e.timestamp, name: d.module_name || '',
        destroyed: type === 'module_destroyed' || !!d.destroyed || d.health_pct === 0
      });
    }
    if (type === 'module_destroyed' || type === 'radiator_damaged') wreckEvents.push(e);
    // Pass-5 damage events (docs/pass-5-recording-additions.md); all optional
    if (type === 'mount_damaged') {
      if (d.kind === 'engine') {
        ensure(e.ship_id).engine.push({
          t: contact(e), health: d.health_pct ?? (d.destroyed ? 0 : 50),
          thrust: d.thrust_fraction ?? (d.destroyed ? 0 : 1), destroyed: !!d.destroyed
        });
      } else wreckEvents.push(e);
    } else if (type === 'blast_damage') {
      blastEvents.push(e);
      if (d.radiators?.length) wreckEvents.push(e);
    } else if (type === 'reactor_blast') {
      reactorBlasts.push(e);
    } else if (type === 'magazine_cookoff') {
      cookoffEvents.push(e);
    } else if (type === 'plume_wash') {
      // Drive plume wash (pass 5, plume lane): one episode per (emitter,
      // victim) from `enter` through `sustain` samples to `exit`
      if (d.phase === 'enter' || d.phase === 'sustain' || d.phase === 'exit') {
        const sd = ensure(e.ship_id);
        const src = d.source_ship_id || '';
        let ep = null;
        for (let i = sd.washes.length - 1; i >= 0 && !ep; i--) if (sd.washes[i].source === src && sd.washes[i].t1 === null) ep = sd.washes[i];
        if (d.phase === 'enter' || !ep) {
          ep = { source: src, t0: e.timestamp, t1: null, samples: [], peak: 0, section: 'lateral', swept: false };
          sd.washes.push(ep);
        }
        const rate = d.phase === 'exit' ? 0 : Math.max(0, Number(d.heat_rate_gj_s) || 0);
        if (d.phase !== 'exit') ep.samples.push({ t: e.timestamp, rate });
        ep.peak = Math.max(ep.peak, Number(d.peak_heat_rate_gj_s) || 0, rate);
        if (d.hit_location) ep.section = normSection(d.hit_location);
        ep.swept = ep.swept || !!d.swept;
        if (d.phase === 'exit') ep.t1 = e.timestamp;
      }
    }
  }
  // Reactor blasts (pass 5): the detonation's reach, for the shock shell.
  // The trace flags a ship destroyed on the frame AFTER its ship_destroyed
  // event and the viewer blows it up there, so the blast (and everything
  // it does to others) is dated at that frame, not at the event tick.
  const tmpB = { pos: [0, 0, 0], vel: [0, 0, 0], fwd: [0, 0, 1], hull: 1, dying: false, destroyed: false };
  const blastTime = (shipId, t) => blastFrameTime(ships.get(shipId)?.deathTime, t);
  const blasts = reactorBlasts.map((e) => {
    const d = e.data || {};
    // Centre and drift: where the trace has the wreck on the frame the
    // viewer blows it up, coasting on with the wreck's velocity (the engine
    // keeps wrecks coasting), so shell, fireball and debris stay together.
    // Falls back to the event's position when the trace has no such frame.
    const tv = blastTime(e.ship_id, e.timestamp);
    const st = shipStateAt(trace, e.ship_id, tv, tmpB);
    const radius = d.radius_km || 0;
    return {
      t: tv, eventT: e.timestamp, shipId: e.ship_id,
      pos: st ? st.pos.slice() : Array.isArray(d.position) ? d.position.slice() : null,
      vel: st ? st.vel.slice() : [0, 0, 0],
      radius, kill: d.torpedo_kill_radius_km ?? radius * 0.25, blind: d.torpedo_blind_radius_km ?? radius * 0.6,
      yield: d.yield_gj || 0, ships: d.ships_hit || [], destroyed: d.torpedoes_destroyed || [],
      blinded: d.torpedoes_blinded || [], seed: hashString(`${e.ship_id}|blast|${e.timestamp}`)
    };
  }).filter(b => b.pos && b.radius > 0).sort((a, b) => a.t - b.t);
  /** Battle time the front of `sourceId`'s blast (event tick `t`) reaches `distanceKm`. */
  const washTime = (sourceId, t, distanceKm) => {
    const b = blasts.find(x => x.shipId === sourceId && Math.abs(x.eventT - t) < 1e-6);
    return b ? b.t + blastArrival(distanceKm ?? 0, b.radius) : blastTime(sourceId, t);
  };
  // What a blast does to fittings and panels happens when its front arrives
  for (let i = 0; i < wreckEvents.length; i++) {
    const e = wreckEvents[i], d = e.data || {};
    if (e.event_type === 'blast_damage') {
      wreckEvents[i] = { ...e, timestamp: washTime(d.source_ship_id, e.timestamp, d.distance_km) };
    } else if (e.event_type === 'mount_damaged' && d.cause === 'reactor_blast') {
      const hit = blastEvents.find(x => x.ship_id === e.ship_id && Math.abs(x.timestamp - e.timestamp) < 1e-6 &&
        x.data?.source_ship_id === d.source_ship_id);
      wreckEvents[i] = { ...e, timestamp: washTime(d.source_ship_id, e.timestamp, hit?.data?.distance_km) };
    } else if (contact(e) !== e.timestamp) {
      wreckEvents[i] = { ...e, timestamp: contact(e) };
    }
  }
  for (const [id, list] of buildWrecks(wreckEvents, gunShots)) ensure(id).wrecks = list;

  for (const sd of ships.values()) sd.engine.sort((a, b) => a.t - b.t);

  const tmp = { pos: [0, 0, 0], vel: [0, 0, 0], fwd: [0, 0, 1], hull: 1, dying: false, destroyed: false };
  const addMark = (shipId, m, fromWorld) => {
    const sd = ensure(shipId);
    const st = shipStateAt(trace, shipId, m.t, tmp);
    let approach = [0, 0, 1];
    const vel = roundLast.get(m.ordnanceId)?.vel;
    const rel = st && vel ? vel.map((v, k) => v - st.vel[k]) : null;
    const speed = rel && Math.hypot(...rel);
    if (speed > 1e-3) {
      m.incoming = worldToLocalDir(st.fwd, rel.map(v => v / speed), st.up);
      approach = m.incoming.map(v => -v);
      // Older hits used navigation up even when the displayed hull had
      // rolled. Recover that roll from the two transverse bearings. Keep
      // the recorded axial station, eccentricity and vent direction together.
      const old = m.physHit?.dir, d = m.incoming;
      if (m.legacyFrame && old && Math.hypot(old[0], old[1]) > 0.02 && Math.hypot(d[0], d[1]) > 0.02) {
        const roll = Math.atan2(d[1], d[0]) - Math.atan2(old[1], old[0]);
        const c = Math.cos(roll), s = Math.sin(roll);
        const rotate = ([x, y, z]) => [x * c - y * s, x * s + y * c, z];
        if (m.physHit.pos) m.physHit.pos = rotate(m.physHit.pos);
        if (m.physVent?.dir) m.physVent = { ...m.physVent, dir: rotate(m.physVent.dir) };
      }
    } else if (st && fromWorld) {
      const d = [fromWorld[0] - st.pos[0], fromWorld[1] - st.pos[1], fromWorld[2] - st.pos[2]];
      const l = Math.hypot(d[0], d[1], d[2]);
      if (l > 1e-3) approach = worldToLocalDir(st.fwd, [d[0] / l, d[1] / l, d[2] / l], st.up);
    } else if (m.section === 'tail') approach = [0, 0, -1];
    m.approach = approach;
    m.shipPos = st ? st.pos.slice() : null;
    m.shipVel = st ? st.vel.slice() : [0, 0, 0];
    m.shipFwd = st ? st.fwd.slice() : [0, 0, 1];
    m.shipUp = st && st.up ? st.up.slice() : null;
    sd.marks.push(m);
    return m;
  };

  const impactSpecs = (shipId, t, ordnanceId, penetrated, d) => {
    // A named breach is authoritative even in old recordings without a
    // penetration flag. A stopped shot must never borrow an anonymous
    // plume or exit wound from another round in the volley.
    const match = (byId, byTick) => {
      if (ordnanceId && byId.has(ordnanceId)) return byId.get(ordnanceId);
      if (!penetrated) return null;
      return byTick.find(p => p.ship === shipId && Math.abs(p.t - t) < 1e-6)?.spec ?? null;
    };
    const physVent = extractVentSpec(d) || match(penVentByOrdnance, penVentsByTick);
    const base = extractHitSpec(d);
    const pen = match(penHitByOrdnance, penHitsByTick);
    const physHit = (base || pen) ? {
      panel: base?.panel ?? pen?.panel,
      dv: base?.dv ?? pen?.dv,
      spin: base?.spin ?? pen?.spin,
      pos: base?.pos || pen?.pos || null,
      dir: base?.dir || pen?.dir || null,
      axial: base?.axial ?? pen?.axial ?? null,
      flank: base?.flank || pen?.flank || null,
      through: pen?.through !== undefined ? pen.through : base?.through,
    } : null;
    return { physVent, physHit, legacyFrame: !Number.isFinite(d.impact_time_s) };
  };

  for (const e of events) {
    const d = e.data || {};
    if (e.event_type === 'hit') {
      const shooterId = d.shooter_id || d.source_ship_id;
      const shooter = shooterId ? shipStateAt(trace, shooterId, e.timestamp) : null;
      addMark(e.ship_id, {
        t: impactTime(e), eventT: e.timestamp, kind: 'slug',
        section: normSection(d.hit_location),
        energy: recordedEnergy(d.kinetic_energy_gj, 1),
        absorbed: absorbed.get(armorKey(e.ship_id, e.timestamp, d.projectile_id)),
        penetrated: !!d.penetrated, critical: !!d.critical_hit,
        angle: d.impact_angle_deg || 0, ordnanceId: d.projectile_id || null,
        weapon: gunOfRound.get(d.projectile_id) ?? null, armorLeft: d.armor_remaining_cm,
        ...impactSpecs(e.ship_id, e.timestamp, d.projectile_id, d.penetrated, d),
      }, shooter ? shooter.pos : null);
    } else if (e.event_type === 'torpedo_impact') {
      const target = d.target_id || e.ship_id;
      const dmg = recordedEnergy(d.total_damage_gj, recordedEnergy(d.kinetic_damage_gj, 8));
      let pen = torpPen.get(d.torpedo_id);
      if (pen === undefined) {
        const k = kineticPen.find(k => k.ship === target && Math.abs(k.t - e.timestamp) < 1e-6 &&
          Math.abs((k.dmg || 0) - dmg) < 1e-3);
        pen = k ? k.penetrated : penTicks.some(p => p.ship === target && Math.abs(p.t - e.timestamp) < 1e-6);
      }
      // Older recordings carry no explosive split: a round launched with a
      // warhead is an explosive one, everything else a kinetic penetrator
      const explosive = d.explosive_damage_gj ?? ((warheads.get(d.torpedo_id) || 0) > 0 ? dmg : 0);
      addMark(target, {
        t: contact(e), eventT: e.timestamp, kind: 'torpedo',
        section: normSection(d.hit_location),
        energy: dmg, penetrated: !!pen, critical: false, explosive,
        // A kinetic armour event only describes part of a mixed hit.
        absorbed: explosive > 0 ? undefined : absorbed.get(armorKey(target, e.timestamp, d.torpedo_id)),
        speed: d.impact_speed_kps || 0, ordnanceId: d.torpedo_id || null, armorLeft: d.armor_remaining_cm,
        ...impactSpecs(target, e.timestamp, d.torpedo_id, pen, d),
      }, roundLast.get(d.torpedo_id)?.pos || null);
    }
  }

  // A ship caught in a blast: the facing toward the detonation is washed -
  // a field of scorch marks that glow and cool like craters, no spall
  for (const e of blastEvents) {
    const d = e.data || {};
    const intensity = clamp01(d.intensity ?? 0.3);
    const src = blasts.find(b => b.shipId === d.source_ship_id && Math.abs(b.eventT - e.timestamp) < 1e-6);
    const from = src ? src.pos : (shipStateAt(trace, d.source_ship_id, e.timestamp, tmp)?.pos.slice() ?? null);
    const sd = ensure(e.ship_id);
    const arrive = washTime(d.source_ship_id, e.timestamp, d.distance_km);
    sd.blastHits.push({ t: arrive, eventT: e.timestamp, source: d.source_ship_id || null, intensity, distance: d.distance_km ?? null,
      section: d.hit_location ? normSection(d.hit_location) : 'lateral', radiators: (d.radiators || []).length });
    const n = blastScorchCount(intensity);
    for (let i = 0; i < n; i++) {
      addMark(e.ship_id, {
        t: arrive + BLAST_WASH_S * (i / n), eventT: e.timestamp, kind: 'scorch',
        section: d.hit_location ? normSection(d.hit_location) : 'lateral',
        energy: 1 + 9 * intensity, penetrated: false, critical: false, intensity
      }, from);
    }
  }

  // Magazine cook-off: a secondary explosion venting fire from the flank
  for (const e of cookoffEvents) {
    const d = e.data || {};
    const gj = d.secondary_gj ?? 1.5;
    const t = contact(e);
    ensure(e.ship_id).cookoffs.push({ t, gj, torpedoes: d.torpedoes_lost || 0, name: d.module_name || 'magazine' });
    addMark(e.ship_id, {
      t: t + COOKOFF_DELAY_S, eventT: e.timestamp, kind: 'cookoff', section: 'lateral',
      energy: 8 + 4 * gj, penetrated: true, critical: false, forceVent: 'fire',
      physVent: extractVentSpec(d),
    }, null);
  }

  const all = [];
  const byOrdnance = new Map();
  for (const sd of ships.values()) {
    sd.marks.sort((a, b) => a.t - b.t || a.eventT - b.eventT);
    sd.marks.forEach((m, i) => {
      m.shipId = sd.id;
      m.index = i;
      m.uid = `${sd.id}#${i}`;
      m.seed = (Math.imul(sd.seed ^ 0x5bd1e995, 31) + i * 7919) >>> 0;
      finishMark(m, sd);
      if (m.ordnanceId) byOrdnance.set(m.ordnanceId, m);
      all.push(m);
    });
    const shipType = rec.ships?.[sd.id]?.type || rec[`${sd.id}_specs`]?.ship_type
      || rec.alpha_fleet?.ships?.find(s => s.ship_id === sd.id)?.ship_type
      || rec.beta_fleet?.ships?.find(s => s.ship_id === sd.id)?.ship_type;
    assignAirSupply(sd, shipType);
  }
  all.sort((a, b) => a.t - b.t);
  // A fitting struck by a round is hit when that round is seen to land (a
  // slug's visual impact can differ from its hit event's tick)
  for (const sd of ships.values()) {
    sd.cookoffs.sort((a, b) => a.t - b.t);
    for (const w of sd.wrecks) {
      const m = w.ordnanceId ? byOrdnance.get(w.ordnanceId) : null;
      if (!m || m.shipId !== sd.id) continue;
      // the round struck this fitting: its flash, crater and spall sit on
      // the mount, not on a seeded patch of plating. (A radiator wing is hit
      // on the way: render/WingDamage.js holes it, the crater stays on the hull.)
      if (w.kind !== 'radiator') m.fitting = w.kind;
      w.t = m.t;
    }
    sd.wrecks.sort((a, b) => a.t - b.t);
  }
  // Does this engine report hits on radiators and fittings at all? Then a wing it never names is whole.
  const namesFittings = wreckEvents.some(e => e.event_type !== 'module_destroyed') || blastEvents.length > 0;
  return { trace, ships, marks: all, byOrdnance, blasts, namesFittings };
}

/** Seconds the washed plating takes to come up to heat / to cool again. */
export const WASH_RISE_S = 0.8;
export const WASH_COOL_S = 3.5;
/** Episodes this short that were flagged `swept` flare at their peak rate. */
export const WASH_SWEEP_S = 4;

/**
 * Plating heat (the crater heat-ramp scale: ~0.3 dull red, ~0.6 orange,
 * 1 yellow-white, 1.5 white) for a plume wash of `rate` GJ/s: 0.2 GJ/s is a
 * dull red, the demo's 13-16 GJ/s yellow-white, a point-blank 40+ white.
 */
export function washHeat(rate) {
  if (!(rate > 0)) return 0;
  return Math.min(1.6, 0.14 + 0.86 * Math.sqrt(rate / 16));
}

/**
 * Plume wash on a ship at battle time `now`, from its recorded episodes
 * (sd.washes): the hottest one decides. While washed the heat follows the
 * recorded rate (eased between the 5 s samples) and builds over WASH_RISE_S
 * from the entry; after the exit it cools over WASH_COOL_S. A pure function
 * of the events at or before `now`.
 *   -> out {heat, source, section, t (battle time of the jet geometry that
 *           heated the plating: now, or that episode's exit); rate (GJ/s) and
 *           jet (emitter id) of the jet on the hull right now, 0 / null when
 *           the ship is only cooling}
 */
export function washAt(sd, now, out = {}) {
  out.heat = 0; out.rate = 0; out.source = null; out.section = null; out.t = now; out.jet = null;
  const list = sd?.washes;
  if (!list || !list.length) return out;
  for (const w of list) {
    if (now < w.t0 || !w.samples.length) continue;
    const end = w.t1 === null ? Infinity : w.t1;
    const tt = Math.min(now, end);
    // recorded rate at tt: eased between samples, held after the last one
    const S = w.samples;
    let rate = S[S.length - 1].rate;
    for (let i = 0; i < S.length; i++) {
      if (tt <= S[i].t) {
        rate = i === 0 ? S[0].rate : S[i - 1].rate + (S[i].rate - S[i - 1].rate) * ((tt - S[i - 1].t) / Math.max(1e-6, S[i].t - S[i - 1].t));
        break;
      }
    }
    if (w.swept && end - w.t0 <= WASH_SWEEP_S) rate = Math.max(rate, w.peak);   // a brief crossing flares
    let heat = washHeat(rate) * (1 - Math.exp(-(tt - w.t0 + 0.35) / WASH_RISE_S));
    if (now > end) heat *= Math.exp(-(now - end) / WASH_COOL_S);
    // the jet that is on the hull right now (strongest), for the impingement
    if (now <= end && rate > out.rate) { out.rate = rate; out.jet = w.source; }
    if (heat > out.heat) { out.heat = heat; out.source = w.source; out.section = w.section; out.t = tt; }
  }
  if (out.heat < 0.01) { out.heat = 0; out.rate = 0; out.jet = null; }
  return out;
}

/** Seconds a reactor blast's front takes to reach its blast radius. */
export const BLAST_EXPAND_S = 1.1;

/**
 * Battle time a reactor blast recorded at event tick `eventT` is drawn: the
 * trace flags the ship destroyed on the frame AFTER its ship_destroyed
 * event and the viewer blows it up there (`deathTime` = that frame's time).
 * Falls back to the event tick when the trace has no such frame yet.
 */
export function blastFrameTime(deathTime, eventT) {
  return deathTime !== null && deathTime !== undefined && deathTime >= eventT && deathTime - eventT <= 1.5
    ? deathTime : eventT;
}

/** Dark coast before the reactor lets go (non-reactor kill, no sim death spiral). */
export const WRECK_DRIFT_S = 5.0;
/** Seconds the wreck in `death` (BattleLoader.buildDeathInfo entry) coasts before it detonates. */
export function wreckDriftS(death) {
  return death && (death.reactorCause || death.wasDying) ? 0 : WRECK_DRIFT_S;
}

/**
 * Battle time the viewer detonates a ship - the one rule the blast shell,
 * the destruction effect, the camera shake and the director's kill shots
 * share. `death` is the ship's buildDeathInfo entry (or null before the
 * trace has its destroyed frame), `eventT` its ship_destroyed /
 * reactor_blast tick (null for old recordings without the events).
 */
export function shipDetonationTime(death, eventT = null) {
  const frame = death && Number.isFinite(death.time) ? death.time : null;
  if (eventT === null || eventT === undefined) return frame === null ? null : frame + wreckDriftS(death);
  return blastFrameTime(frame, eventT) + (frame === null ? 0 : wreckDriftS(death));
}
/** Radius of the front `age` seconds after the detonation (cubic ease-out, = radius from BLAST_EXPAND_S on). */
export function blastFront(age, radius, expand = BLAST_EXPAND_S) {
  const p = Math.min(1, Math.max(0, age / expand));
  return radius * (0.04 + 0.96 * (1 - (1 - p) * (1 - p) * (1 - p)));
}
/** Seconds after the detonation at which the front reaches `distance` (inverse of blastFront). */
export function blastArrival(distance, radius, expand = BLAST_EXPAND_S) {
  if (!(radius > 0)) return 0;
  const f = Math.min(1, Math.max(0, (distance / radius - 0.04) / 0.96));
  return expand * (1 - Math.cbrt(1 - f));
}

/** Seconds a blast's wash takes to walk across the victim's facing side. */
export const BLAST_WASH_S = 0.35;
/** A magazine goes up a beat after the hit that killed it. */
export const COOKOFF_DELAY_S = 0.25;
/** Scorch marks a blast of `intensity` 0..1 leaves on the facing side. */
export function blastScorchCount(intensity) {
  return 3 + Math.round(9 * clamp01(intensity));
}

/**
 * Drive state of a ship at battle time `now` from its `mount_damaged`
 * (kind engine) events: the latest one at or before `now`, or null while
 * the drive is intact / on recordings without the event.
 *   -> {t, health 0-100, thrust 0-1, destroyed}
 */
export function engineStateAt(sd, now) {
  const list = sd?.engine;
  if (!list || !list.length) return null;
  let cur = null;
  for (let i = 0; i < list.length && list[i].t <= now; i++) cur = list[i];
  return cur;
}

/** Reactor blasts (timeline.blasts) alive at `now`: index range [lo, hi). */
export function blastsAt(blasts, now, life, out = { lo: 0, hi: 0 }) {
  let lo = 0, hi = 0;
  const n = blasts?.length || 0;
  while (lo < n && blasts[lo].t <= now - life) lo++;
  hi = lo;
  while (hi < n && blasts[hi].t <= now) hi++;
  out.lo = lo; out.hi = hi;
  return out;
}

// ---------------------------------------------------------------------------
// Wrecked mounts
// ---------------------------------------------------------------------------

/** Hull side a radiator_position names ('tail_dorsal' -> dorsal). */
function radiatorSide(pos) {
  const p = (pos || '').toLowerCase();
  for (const side of ['dorsal', 'ventral', 'port', 'starboard']) if (p.includes(side)) return side;
  return 'dorsal';
}

/**
 * Mounts knocked out over the battle, per ship, in time order:
 *   {t, kind: 'gun'|'spinal'|'radiator', slot, side, destroyed, name}
 * A destroyed 'Coilgun Battery' / turret names no weapon slot, so the slot
 * is inferred from the guns that never fire again after it: the one that
 * fired last is the one that was knocked out (null when none fired - the
 * renderer then picks a seeded mount). Radiator damage names the wing's
 * side ('tail_port'); a destroyed wing is torn off (`health`, `cause`: render/WingDamage.js).
 *
 * @param {Array} events     module_destroyed / radiator_damaged events, time sorted
 * @param {Map}   gunShots   ship -> Map(weapon slot -> [shot times]), non-spinal guns
 * @returns {Map<string, Array>}
 */
export function buildWrecks(events, gunShots = new Map()) {
  const out = new Map();
  const push = (id, w) => { if (!out.has(id)) out.set(id, []); out.get(id).push(w); };
  const taken = new Map();   // ship -> Set(slot)
  for (const e of events || []) {
    const d = e.data || {};
    const ship = e.ship_id;
    if (e.event_type === 'radiator_damaged') {
      push(ship, { t: e.timestamp, kind: 'radiator', side: radiatorSide(d.radiator_position),
        end: (d.radiator_position || '').toLowerCase().startsWith('nose') ? 'nose' : 'tail',
        destroyed: !!d.destroyed, health: d.health_pct ?? null, name: d.radiator_position || 'radiator',
        ordnanceId: d.ordnance_id || null, cause: d.cause === 'plume_wash' ? 'wash' : (d.ordnance_id || '').startsWith('torp') ? 'torpedo' : 'slug' });
      continue;
    }
    if (e.event_type === 'blast_damage') {
      // panels that were extended when the blast washed over the ship
      for (const r of d.radiators || []) {
        push(ship, { t: e.timestamp, kind: 'radiator', side: radiatorSide(r.radiator_position),
          end: (r.radiator_position || '').toLowerCase().startsWith('nose') ? 'nose' : 'tail',
          destroyed: !!r.destroyed, health: r.health_pct ?? null, name: r.radiator_position || 'radiator', cause: 'blast' });
      }
      continue;
    }
    if (e.event_type === 'mount_damaged') {
      // An external fitting struck (pass 5): the event names the mount, so
      // nothing is inferred. `hit` = damaged but still working: it sparks,
      // the mount stays; destroyed = dead for the rest of the battle.
      if (d.kind !== 'gun' && d.kind !== 'pd' && d.kind !== 'launcher') continue;
      const spinal = d.kind === 'gun' && (d.weapon_name || '').toLowerCase().includes('spinal');
      if (d.kind === 'gun' && d.destroyed && d.slot) {
        if (!taken.has(ship)) taken.set(ship, new Set());
        taken.get(ship).add(d.slot);
      }
      push(ship, { t: e.timestamp, kind: spinal ? 'spinal' : d.kind, slot: d.slot ?? null, index: d.index ?? 0,
        destroyed: !!d.destroyed, hit: !d.destroyed, mount: true, health: d.health_pct ?? (d.destroyed ? 0 : 50),
        cause: d.cause || null, ordnanceId: d.ordnance_id || null, name: d.weapon_name || d.kind });
      continue;
    }
    if (e.event_type !== 'module_destroyed') continue;
    const name = (d.module_name || '').toLowerCase();
    if (name.includes('spinal')) {
      push(ship, { t: e.timestamp, kind: 'spinal', slot: null, name: d.module_name });
    } else if (name.includes('coilgun') || name.includes('turret') || name.includes('battery')) {
      if (!taken.has(ship)) taken.set(ship, new Set());
      const used = taken.get(ship);
      let slot = null, latest = -Infinity;
      for (const [s, times] of gunShots.get(ship) || []) {
        if (used.has(s) || times.some(x => x > e.timestamp + 0.5)) continue;
        const last = times.filter(x => x <= e.timestamp + 0.5).at(-1);
        if (last !== undefined && last > latest) { latest = last; slot = s; }
      }
      if (slot) used.add(slot);
      push(ship, { t: e.timestamp, kind: 'gun', slot, name: d.module_name });
    }
  }
  return out;
}

/** Wrecks of one ship that have happened by `now` (pure filter). */
export function wrecksAt(sd, now) {
  const list = sd?.wrecks;
  if (!list || !list.length) return [];
  return list.filter(w => w.t <= now);
}

// ---------------------------------------------------------------------------
// Armour, countdown, recent hits
// ---------------------------------------------------------------------------

/**
 * Remaining armour per section as a fraction of the as-built thickness
 * (first recorded frame), lerped between frames like shipStateAt.
 * Sections a recording never lists stay at 1. Writes into `out`.
 * {nose, lateral, tail} in 0..1
 */
export function armorStateAt(timeline, shipId, t, out = null) {
  const o = out || { nose: 1, lateral: 1, tail: 1 };
  o.nose = 1; o.lateral = 1; o.tail = 1;
  const sd = timeline?.ships?.get(shipId);
  const a0 = sd?.armor0;
  const b = a0 ? frameBracket(timeline.trace, t) : null;
  if (!b) return o;
  const s0 = timeline.trace[b.i0].ships?.[shipId];
  const s1 = timeline.trace[b.i1].ships?.[shipId] || s0;
  if (!s0?.armor) return o;
  for (const k of ['nose', 'lateral', 'tail']) {
    const init = a0[k];
    if (!(init > 0)) continue;
    const v0 = s0.armor[k] ?? init, v1 = s1?.armor?.[k] ?? v0;
    o[k] = clamp01((v0 + (v1 - v0) * b.a) / init);
  }
  return o;
}

/**
 * Battle time a dying hulk's reactor lets go, or null when the ship never
 * enters the death spiral: the recorded death when the trace has it
 * (replay), else the ship_dying fuse (live, before the end is streamed).
 */
export function detonationTime(sd) {
  if (!sd || (sd.dyingStart === null && !sd.dyingEvent)) return null;
  if (sd.deathTime !== null && sd.deathTime !== undefined) return sd.deathTime;
  const ev = sd.dyingEvent;
  return ev && ev.fuse != null ? ev.t + ev.fuse : null;
}

/**
 * Hull wear at battle time, including the local reactor temperature. Pass
 * the matching damageStateAt result and reuse out on the per-frame path.
 */
export function hullWearAt(timeline, shipId, now, st = null, out = {}, death = null) {
  st = st || damageStateAt(timeline, shipId, now, {});
  out.armor = armorStateAt(timeline, shipId, now, out.armor || null);
  out.soot = clamp01((1 - st.hull) * 1.3 - 0.06 + 0.035 * st.breaches);
  return reactorFailureAt(timeline?.ships?.get(shipId), now, death, out);
}

/** Latest impact in the recording at the playhead. Ignore incidental marks. */
export function lastImpactAt(sd, now) {
  const marks = sd?.marks;
  if (!marks) return null;
  for (let i = marksUpTo(marks, now) - 1; i >= 0; i--) {
    if (marks[i].kind === 'slug' || marks[i].kind === 'torpedo') return marks[i];
  }
  return null;
}

/** Time of the latest slug or torpedo hit on a ship at or before `now` (-Infinity if none). */
export function lastHitAt(sd, now) {
  return lastImpactAt(sd, now)?.t ?? -Infinity;
}

/**
 * Class of the gun a recorded shot came from: its slug decides the shape of
 * the crater (render/Craters.js). Null for a weapon the recording does not name.
 */
export function gunClass(d) {
  const n = String(d?.weapon_type || d?.weapon_name || '').toLowerCase();
  if (n.includes('siege')) return 'siege';
  if (n.includes('spinal')) return 'spinal';
  if (!n.includes('coil')) return null;
  return n.includes('heavy') ? 'heavy' : n.includes('light') ? 'light' : 'battery';
}

/** Severity, aim and vent parameters (all seeded, no Math.random). */
function finishMark(m, sd) {
  const r = (k) => hash01(m.seed, k);
  const E = Math.max(0.05, m.energy);
  // Share of its armour the struck panel has lost, this hit included: a round
  // into a chewed-up panel lands at the bottom of the earlier ones. Older
  // recordings do not say, then every hit finds fresh plate.
  const built = sd.armor0?.[m.section];
  m.worn = m.penetrated ? 1 : built > 0 && Number.isFinite(m.armorLeft) ? clamp01(1 - m.armorLeft / built) : 0;
  m.strike = impactPreset(m);
  if (m.strike) {
    // The short flash follows the whole impact. Give absorbed energy most
    // of the weight for the scar, cooling and loose plates. Retain a visible
    // wound even on a hit through an already stripped panel.
    const hit = impactStrength(m.energy);
    const skin = m.absorbed == null ? hit : 0.75 * impactStrength(m.absorbed) + 0.25 * hit;
    const torp = m.kind === 'torpedo';
    m.impactGain = 0.36 + 0.74 * Math.sqrt(hit);
    m.severity = Math.min(1.8, 0.18 + 1.25 * skin + (torp ? 0.32 : 0) + (m.penetrated ? 0.25 : 0));
    m.debris = 2 + Math.round((torp ? 23 : 12) * skin);
  } else {
    const base = m.kind === 'cookoff' ? 1.15 : m.kind === 'scorch' ? 0.35 + 0.5 * (m.intensity || 0) : 0.45;
    m.severity = Math.min(1.8, base + 0.1 * Math.log2(1 + E) + (m.penetrated ? 0.25 : 0));
    m.debris = m.kind === 'cookoff' ? 26 : m.kind === 'scorch' ? 0 : 4;
  }
  if (m.penetrated) m.debris = Math.min(32, m.debris + 5);

  // Aim: azimuth around the long axis from the attacker's bearing.
  // end: +1 nose cap, -1 tail, 0 flank; radial is the fraction of the
  // half-width off-axis (end caps); axial the fraction of the hull length
  // from the centre (flanks, -0.5 stern .. +0.5 bow).
  const [ax, ay, az] = m.approach;
  const lat = Math.hypot(ax, ay);
  let azimuth = lat > 0.02 ? Math.atan2(ay, ax) : r(1) * Math.PI * 2;
  const jitter = m.kind === 'slug' || m.kind === 'torpedo' ? 0.7 : m.kind === 'scorch' ? 1.0 : Math.PI;
  azimuth += (r(2) - 0.5) * 2 * jitter;
  m.aim = { end: 0, azimuth, radial: 1, axial: 0 };
  if (m.section === 'nose') {
    m.aim.end = 1;
    m.aim.radial = 0.5 * Math.sqrt(r(3));
    m.aim.axial = 0.5;
  } else if (m.section === 'tail') {
    m.aim.end = -1;
    m.aim.radial = 0.35 + 0.6 * r(3);
    m.aim.axial = -0.5;
  } else {
    // Flank hits lean toward the end the shot came from.
    const lean = Math.max(-0.3, Math.min(0.3, az * 0.35));
    const axial = lean + (r(3) - 0.5) * 0.7;
    m.aim.axial = Math.max(-0.4, Math.min(0.42, axial));
  }

  // Exact 3D body-frame strike geometry from the sim (when recorded): aligns
  // both stopped craters and penetrating breaches with the simulated impact
  // point, ray direction, and far-side through-penetration.
  if (m.physHit) {
    if (m.physHit.pos) {
      m.hitPos = m.physHit.pos;
      const [hx, hy, hz] = m.physHit.pos;
      const rLat = Math.hypot(hx, hy);
      if (rLat > 0.05) m.aim.azimuth = Math.atan2(hy, hx);
      if (m.section === 'nose' || m.section === 'tail') {
        m.aim.radial = Math.min(0.85, Math.max(0.05, rLat));
      } else {
        m.aim.axial = Math.max(-0.44, Math.min(0.44, hz * 0.5));
      }
    }
    if (m.section === 'lateral' && Number.isFinite(m.physHit.axial)) {
      m.aim.axial = Math.max(-0.44, Math.min(0.44, m.physHit.axial));
    }
    if (typeof m.physHit.through === 'boolean') {
      m.throughPenetration = m.physHit.through;
    }
  }
  m.hitDir = m.incoming || m.physHit?.dir;

  // What comes out of the hole: physical vent metadata from the sim takes
  // precedence for the type, direction, size and time constant. Older
  // recordings fall back to same-tick module inference.
  if (m.physVent) {
    m.vent = m.physVent.kind;
    m.ventSize = m.physVent.size > 0
      ? m.physVent.size
      : Math.min(1, 0.45 + 0.08 * E);
    if (m.physVent.tau > 0) m.ventTau = m.physVent.tau;
    if (m.physVent.dir) {
      m.ventDir = m.physVent.dir;
      const [vx, vy] = m.physVent.dir;
      if (m.section === 'lateral' && Math.hypot(vx, vy) > 0.05) {
        m.aim.azimuth = Math.atan2(vy, vx);
      }
    }
    if (m.section === 'lateral' && Number.isFinite(m.physVent.axial)) {
      m.aim.axial = Math.max(-0.42, Math.min(0.42, m.physVent.axial));
    }
  } else {
    if (m.forceVent) m.vent = m.forceVent;
    else {
      const near = sd.modules.filter(x => Math.abs(x.t - m.eventT) < 0.51).map(x => x.name);
      m.vent = ventKind(near, m.penetrated);
      m.modules = near;
    }
    m.ventSize = m.vent ? Math.min(1, 0.45 + 0.08 * E) : 0;
  }
  m.blast = m.kind === 'cookoff' ? m.kind : null;
}

/** Marks of one ship with t <= now (binary search on the sorted list). */
export function marksUpTo(marks, now) {
  let lo = 0, hi = marks.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (marks[mid].t <= now) lo = mid + 1; else hi = mid;
  }
  return lo;   // count
}

/**
 * Aggregate damage look of a ship at battle time `now` - a pure function
 * of the timeline and the time, so a backward seek simply yields less.
 * {hull, dying, destroyed, count, breaches, smoke, sparks, flicker, radiator, lateralHits}
 */
const _st = { pos: [0, 0, 0], vel: [0, 0, 0], fwd: [0, 0, 1], hull: 1, dying: false, destroyed: false };

export function damageStateAt(timeline, shipId, now, out = null) {
  const sd = timeline.ships.get(shipId);
  const st = shipStateAt(timeline.trace, shipId, now, _st);
  const hull = st ? st.hull : 1;
  const dying = !!st?.dying;
  out = out || {};
  out.hull = hull; out.dying = dying; out.destroyed = !!st?.destroyed;
  out.count = 0; out.breaches = 0; out.lateralHits = 0;
  out.smoke = 0; out.sparks = 0; out.flicker = 0; out.radiator = 0;
  if (!sd) return out;
  const n = marksUpTo(sd.marks, now);
  out.count = n;
  for (let i = 0; i < n; i++) {
    const m = sd.marks[i];
    if (m.penetrated) out.breaches++;
    if (m.section === 'lateral' && m.kind !== 'scorch') out.lateralHits++;
  }
  const loss = 1 - hull;
  // Smoke and sparks at impact sites still follow those wounds. A reactor
  // warning alone must not light up unrelated parts of the ship.
  // In vacuum neither goes on for ever: the section runs out of gas and the
  // crew cuts the power, so both thin out after the last hit.
  const quiet = n && !dying ? Math.max(0, now - sd.marks[n - 1].t - TRAIL_HOLD_S) : 0;
  out.smoke = clamp01((0.55 - hull) / 0.35 + 0.06 * out.breaches) * fadeOut(quiet, 12);
  out.sparks = clamp01((0.75 - hull) / 0.45 + 0.12 * out.breaches) * fadeOut(quiet, 20);
  out.flicker = dying ? 1 : clamp01((0.6 - hull) / 0.4 + 0.05 * out.breaches);
  out.radiator = clamp01(loss * 1.3 + 0.12 * out.lateralHits - 0.15);
  return out;
}

/** Smoke and sparks hold this long after the last hit before they thin out. */
const TRAIL_HOLD_S = 6;
const fadeOut = (t, tau) => { const f = Math.exp(-t / tau); return f < 0.03 ? 0 : f; };

/** The fiercest fire on a ship's breaches at `now`, 0..1 (its embers fly off with the smoke). */
export function shipBurnAt(sd, now) {
  let burn = 0;
  for (let i = marksUpTo(sd.marks, now) - 1; i >= 0; i--) burn = Math.max(burn, breachBurn(sd.marks[i], now - sd.marks[i].t));
  return burn;
}

function clamp01(x) { return x < 0 ? 0 : x > 1 ? 1 : x; }

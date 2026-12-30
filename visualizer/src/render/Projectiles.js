import * as THREE from 'three';
import { Ribbon } from './Trails.js';
import { trailLifeCap, focusFade } from './CloseRange.js';
import { WeaponRibbons, WeaponFlashes, WeaponMarkers, TorpedoBodies, MotorPlumes, factionSeed } from './WeaponBatches.js';
import { TargetingLines } from './TargetingLines.js';
import {
  WeaponTimeline, makeSample, sampleTrack, seedFor, tracerLength, bellHeatAt,
  missOpacity, beamPulse, torpedoPower, ION_LIFE, IMPACT_LIFE, OWNED_MOMENTS, TWIN_BARREL_X, TURRET_MUZZLE_Z,
  spinalMuzzleInto, dudSkims, TERMINAL_BEND_S, torpedoMissOpacity
} from './WeaponTimeline.js';
import { SLUG_LOOK, MUZZLE_LOOK, MUZZLE_CHARGE_MAX, muzzleEnd, POP_LIGHTS } from './GunLooks.js';
import { RIBBON, FLASH, GLINT_TINT, MOTOR_GLOW } from './WeaponShaders.js';
import { FAN, burnRoughness } from './MotorPlume.js';
import { drawCharge, drawDischarge, random } from './Discharge.js';
import {
  CELL_LEAD_S, FROST_S, SPARK_LEAD_S, runningLight, drawCell, drawRelease, drawSunGlint, drawLamps,
  drawCrackle, drawIgnition
} from './LaunchFX.js';
import { drawLeaks, drawStuckThrusters, drawSpray, drawBurst, BURST_S, REAR_S } from './TorpedoFaults.js';
import { blindAttitude, guidedRoll, patchesAt, pressureAt, sputter, skinRadius, sectionMiddle, aimAt, frontOrigin, rearOrigin, BREAK, BREAK_SPIN } from './TorpedoBody.js';
import { washAt, worldToLocalDir } from '../DamageTimeline.js';
import {
  RCS_LAYOUT, ENGINE, PULSE, JET_COUNT, attitudeAt, jetLevels, makePulses, pulsesAt, tickAt
} from './TorpedoRcs.js';
import { hullQuat, validUp } from '../HullFrame.js';
import { arcsFor, isBlocked, pdPlan, hullExit, shownPdMount } from './TurretArcs.js';
import { GUN_DEPRESSION_DEG } from './MountLimits.js';
import { launchWeight, unitScale, shipHermite, stretchFromShip, NEAR_KM } from './LaunchSequence.js';
import { FREE_TRUE_K, trueK } from './Scale.js';
import { LENS_HALF, spotHalf, beamSpread, biteGain } from './PdBeam.js';
const _shipM = [0, 0, 0], _pM = [0, 0, 0];
const _fwdArr = [0, 0, 1], _quatArr = [0, 0, 0, 1];

const Z = new THREE.Vector3(0, 0, 1);
const Y = new THREE.Vector3(0, 1, 0);
const ORIGIN = new THREE.Vector3();
const X = new THREE.Vector3(1, 0, 0);
const SCALE = 0.001;
const MUZZLE_LIFE = 0.3;
/** A seeker-dead torpedo's end-over-end tumble rate (rad/s, eased in). */
const TUMBLE_RATE = 1.3;
const ROLL_RATE = 1.1;
const SPIN_RATE = Math.hypot(TUMBLE_RATE, ROLL_RATE);
/** The terminal surge lasts this long. */
const TERMINAL_KICK_S = 0.55;
/** What drawBurst shows of a round that spins itself apart with its tanks all but empty. */
const BREAKUP_PUFF = { fuelKg: 5, shards: 9, seed: 0 };
// Keep a small marker at fleet range. Once the opening resolves, the
// emissive mesh and plume provide the light, with no camera-facing halo.
const bellMarker = (scale, pixel) => 1 - THREE.MathUtils.smoothstep(ENGINE.exitRadius * scale / pixel, 0.6, 2.4);
/** PD ablation glow reaches full strength after this much dwell. */
const DWELL_GLOW_S = 1.5;
const SCORCH_FADE_S = 3;
// Longest on-screen wake (px); only bites in close-ups (see trail())
const TRAIL_CAP_PX = 140;
/** How far ahead of `time` a recorded moment can already show (coils charging, a cell lighting up). */
const LEAD_S = Math.max(MUZZLE_CHARGE_MAX, CELL_LEAD_S);
/**
 * RIBBON.THRUSTER phase of a nozzle `age` s into a valve opening `span` s
 * long: snap out, stand. A long burn is a train of hard shots.
 */
const pulsePhase = (age, span) => {
  const shot = PULSE.shot, local = span > 1.5 * shot ? age % shot : age;
  if (span > 1.5 * shot && local > 0.68 * shot) return 1 + (local - 0.68 * shot) / (0.5 * shot);
  return 0.25 + 0.75 * Math.min(1, local / PULSE.snap);
};
/** Body length (px) from which the full model is worth its triangles, by Quality.hullDetail. */
const MODEL_PX = [40, 26, 18];

/**
 * In-flight weapons and the first 460 ms of an impact. All state is evaluated
 * from the recording at the requested time. Persistent hull damage stays in
 * SceneManager/the damage renderer. Shared batches for ribbons, flashes,
 * bodies, close plumes and fleet markers, no per-round lights. Hits land on
 * the crater DamageFX resolves for the round (displayed hull surface), and
 * the fleet-range engagement lines ride the ribbon batch (TargetingLines).
 */
export class Projectiles {
  constructor(manager) {
    this.manager = manager;
    this.ribbons = new WeaponRibbons(manager.scene);
    this.plumes = new MotorPlumes(manager.scene);
    this.flashes = new WeaponFlashes(manager.scene);
    this.markers = new WeaponMarkers(manager.scene);
    this.bodies = new TorpedoBodies(manager.scene);
    this.engagements = new TargetingLines(this);
    // Quality tier: fxScale thins the bolts, sparks and flakes (always the
    // first n of the same seeded list), so every tier fires the same guns.
    this.applyTier(manager.gfx?.preset);
    this.offTier = manager.gfx?.onChange?.((level, preset) => this.applyTier(preset));
    this.travel = new THREE.Vector3(); this.skid = new THREE.Vector3();
    this.a = new THREE.Vector3(); this.b = new THREE.Vector3();
    this.c = new THREE.Vector3(); this.d = new THREE.Vector3();
    this.dir = new THREE.Vector3(); this.vel = new THREE.Vector3();
    this.spark = new THREE.Vector3(); this.sparkEnd = new THREE.Vector3();
    this.axis = new THREE.Vector3(); this.q = new THREE.Quaternion();
    this.e = new THREE.Vector3(); this.u = new THREE.Vector3(); this.liftSample = makeSample();
    this.m4 = new THREE.Matrix4(); this.q2 = new THREE.Quaternion(); this.aim = new THREE.Vector3();
    this.s1 = new THREE.Vector3(); this.s2 = new THREE.Vector3(); this.s3 = new THREE.Vector3();
    this.sample = makeSample(); this.history = makeSample(); this.shipSample = makeSample(); this.probe = makeSample();
    this.t1 = new THREE.Vector3(); this.t2 = new THREE.Vector3(); this.ej = new THREE.Vector3(); this.focus = new THREE.Vector3(); this.viewDist = Infinity;
    this.refVel = new THREE.Vector3();
    // Torpedo thrusters: body frame, bell axis, per-jet scratch
    this.bodyQ = new THREE.Quaternion(); this.rollQ = new THREE.Quaternion();
    this.ex = new THREE.Vector3(); this.ey = new THREE.Vector3(); this.bellAxis = new THREE.Vector3();
    this.patches = []; this.fanEnd = new THREE.Vector3();
    this.jetP = new THREE.Vector3(); this.jetD = new THREE.Vector3(); this.jetQ = new THREE.Vector3();
    this.pulses = makePulses(); this.gimbal = { x: 0, y: 0, z: 0, angle: 0 };
    this.jetLv = new Float32Array(JET_COUNT);
    this.jetSum = new Float32Array(JET_COUNT); this.jetNet = new Float32Array(JET_COUNT);
    this.timeline = null;
    this.time = 0;
    this.charged = [];
    // Muzzle light pops: the strongest flashes of the frame borrow a pool
    // light each (picked from battle time alone, released when none fire)
    this.pops = Array.from({ length: POP_LIGHTS }, () => ({ w: 0, pos: new THREE.Vector3(), reach: 0, light: null }));
  }

  applyTier(preset) {
    this.fxScale = preset?.fxScale ?? 1;
    this.modelPx = MODEL_PX[preset?.hullDetail ?? 2] ?? MODEL_PX[2];
    this.plumes.setDetail(preset?.plumeDetail ?? 2);
  }

  prepare(loader) {
    if (this.trace === loader.simTrace && this.traceCount === loader.simTrace.length
      && this.events === loader.events && this.eventCount === loader.events.length) return;
    // Also rebuild on incremental live append. Geometry/buffers stay pooled.
    this.trace = loader.simTrace; this.traceCount = loader.simTrace.length;
    this.events = loader.events; this.eventCount = loader.events.length;
    this.timeline = new WeaponTimeline(loader);
    this.slugs = Array.from(this.timeline.slugs.values());
    this.torpedoes = Array.from(this.timeline.torpedoes.values());
    const factionOf = (src) => this.manager.ships.get(src)?.userData.faction || String(src || '').split('_')[0];
    for (const tr of this.slugs) {
      tr.position = new THREE.Vector3();
      tr.faction = factionOf(tr.source);
      tr.fseed = factionSeed(tr.seed, tr.faction);
    }
    for (const tr of this.torpedoes) {
      tr.position = new THREE.Vector3();
      tr.shift = new THREE.Vector3();      // drawn centre of a broken round off its recorded place (kit units)
      const src = tr.samples[0]?.state.source || '';
      tr.source = src; tr.lift = true;
      tr.nozzle = new THREE.Vector3();
      tr.exhaust = new THREE.Vector3();
      tr.recordedPhase = tr.samples.some(s => s.state.term !== undefined);
      tr.faction = factionOf(src);
      tr.fseed = factionSeed(tr.seed, tr.faction);
      tr.side = tr.faction === 'beta' ? 2 : 1;
    }
    // Rounds of one salvo blink one after the other
    const salvos = new Map();
    for (const tr of this.torpedoes) {
      if (!tr.launch) continue;
      const key = `${tr.launch.ship}|${tr.launch.t}`;
      tr.salvoIndex = salvos.get(key) ?? 0;
      salvos.set(key, tr.salvoIndex + 1);
    }
    this.beams = (loader.pdBeamSegments || []).map(beam => ({ ...beam,
      visualSeed: seedFor(beam.key), mountSeed: seedFor(`${beam.shipId}|${beam.turret}`)
    }));
    // BattleLoader emits segments in start order, but a long dwell can
    // outlast many later flashes. Prefix maxima let us seek in either
    // direction while retaining the original draw order and cooling marks.
    let latest = -Infinity;
    for (const seg of this.beams) {
      latest = Math.max(latest, seg.end + 1 + SCORCH_FADE_S);
      seg.latestFade = latest;
    }
  }

  update(loader, time) {
    this.prepare(loader);
    this.time = time;
    this.clearCharges();
    // Close-up context for the wakes: orbit target and distance
    const ctl = this.manager.controls;
    this.viewDist = ctl ? this.manager.camera.position.distanceTo(ctl.target) : Infinity;
    if (ctl) this.focus.copy(ctl.target);
    this.ribbons.begin(time); this.plumes.begin(time); this.flashes.begin(time); this.markers.begin(time); this.bodies.begin();
    for (let i = 0; i < this.slugs.length; i++) this.slug(this.slugs[i], time);
    for (let i = 0; i < this.torpedoes.length; i++) this.torpedo(this.torpedoes[i], time);
    let first = 0, end = this.beams.length;
    while (first < end) {
      const mid = (first + end) >>> 1;
      if (this.beams[mid].latestFade < time) first = mid + 1; else end = mid;
    }
    for (let i = first; i < this.beams.length && this.beams[i].start <= time; i++) this.beam(this.beams[i], time);
    const moments = this.timeline.moments;
    // Binary-search the short transient window; a paused/direct-seek frame
    // gets exactly the same instances as continuous playback.
    let lo = 0, hi = moments.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (moments[mid].time < time - 4) lo = mid + 1; else hi = mid;
    }
    for (let i = 0; i < this.pops.length; i++) this.pops[i].w = 0;
    for (let i = lo; i < moments.length && moments[i].time <= time + LEAD_S; i++) this.moment(moments[i], time);
    this.popLights();
    this.plumeWash(time);
    if (!this.manager.cleanView) this.engagements.draw(time);
    this.ribbons.end(); this.plumes.end(); this.flashes.end(); this.markers.end(); this.bodies.end();
  }

  /** The torpedo's actual last attitude, independent of the sampled flight path. */
  impactRotation(id) {
    const tr = this.timeline?.torpedoes.get(id);
    if (!tr || !sampleTrack(tr, tr.end, this.probe)) return null;
    this.noseAt(tr, tr.end, this.probe, this.s3);
    return this.bodyRotation(tr, tr.end, this.s3);
  }

  /** Model z behind which nothing is left of a round that hits (undefined: it is whole). */
  brokenAt(id) {
    const tr = this.timeline?.torpedoes.get(id);
    return tr?.body?.broken?.t < tr?.end ? BREAK.cut : undefined;
  }

  /** Resolve the entry once, then carry it with the drawn scale of the target. */
  surfaceImpact(tr, time = tr.end) {
    if (!tr.impact || !this.manager.damageFX?.surfaceFor) return;
    // On the cinematic scale a slow round can take several seconds to
    // cross the drawn hull. Finish aligning its path before reaching it.
    const id = tr.surfShip || tr.hitShip;
    const shape = this.manager.ships.get(id)?.userData;
    const k = this.manager.kOf?.(id) ?? 1;
    if (tr.closingSpeed === undefined) {
      const target = this.timeline.ships.get(id), v = tr.samples.at(-1).state.vel;
      if (v && target && sampleTrack(target, tr.end, this.shipSample)) {
        const back = this.s1.fromArray(this.shipSample.vel).sub(this.s2.fromArray(v));
        tr.closingSpeed = back.length();
        if (tr.thrusters && tr.disabledAt < tr.end) tr.back = back.clone().normalize();
      } else tr.closingSpeed = 0;
    }
    if (tr.bendK !== k && shape?.size) {
      const crossing = tr.closingSpeed ? shape.size.length * k / (tr.closingSpeed * SCALE) : 0;
      tr.bendS = Math.min(tr.end - tr.start, Math.max(TERMINAL_BEND_S, 2 * crossing));
      tr.straightS = Math.min(0.5 * crossing, 0.3 * tr.bendS);
      tr.bendK = k;
    }
    if (time < tr.end - (tr.bendS ?? TERMINAL_BEND_S) - 0.5) return;
    // The crater sits on the hull as it is DRAWN this frame (render/Scale.js:
    // its draw scale follows the camera in the auto mode), so the point is
    // re-read whenever that scale changes, never baked
    if (tr.surfaced && k === tr.surfK) return;
    const offset = tr.thrusters ? (tr.bodyOffset ??= new THREE.Vector3()) : null;
    const m = this.manager.damageFX.surfaceFor(tr.id, this.s1, this.s2, offset);
    if (!m) return;
    if (!tr.surfaced) tr.impact = [0, 0, 0]; // never write into the recording
    tr.surfaced = true;
    tr.surfShip = m.shipId;
    tr.surfK = this.manager.kOf?.(m.shipId) ?? 1;
    this.s1.multiplyScalar(1 / SCALE).toArray(tr.impact);
    if (!tr.entry && m.hitDir && m.shipPos && tr.closingSpeed) {
      const offsetM = tr.impact.map((p, i) => (p - m.shipPos[i]) / tr.surfK);
      tr.entry = {
        point: worldToLocalDir(m.shipFwd, offsetM, m.shipUp),
        velocity: m.hitDir.map(v => v * tr.closingSpeed)
      };
    }
    if (offset) tr.impactK = tr.surfK * FREE_TRUE_K / trueK(shape?.shipType);
  }

  /** Weight of the final, hull-relative pose of a torpedo. */
  contactWeight(tr, t) {
    if (!tr.surfaced) return 0;
    return THREE.MathUtils.smoothstep(t, Math.max(tr.start, tr.end - (tr.bendS ?? TERMINAL_BEND_S)),
      tr.end - (tr.straightS ?? 0));
  }

  /**
   * A missing round is drawn clear of its target's hull AS DRAWN: tell its
   * pass how many times real size that hull is this frame.
   */
  passScale(tr) {
    const ps = tr.pass;
    if (!ps) return;
    const ud = this.manager.ships.get(ps.target)?.userData;
    const real = ud?.trueLengthKm > 0 && ud.size?.length > 0 ? ud.trueLengthKm / ud.size.length : 0;
    ps.m = real > 0 && ud.k > 0 ? ud.k / real : 1;
  }

  /** Draw scale (scene km per kit unit) of a ship group; 1 on the cinematic scale. */
  shipK(ship) { return ship?.userData.k ?? 1; }
  /** Draw scale of a free-flying round or flash at world point p. */
  freeK(p) { return this.manager.kAt ? this.manager.kAt(p) : 1; }

  pixelAt(p) { return this.manager.camera.position.distanceTo(p) * Ribbon.pixelWorld.value; }
  point(out, sample) { return out.fromArray(sample.pos).multiplyScalar(SCALE); }
  direction(sample) {
    this.dir.fromArray(sample.vel);
    if (this.dir.lengthSq() < 1e-10) this.dir.set(0, 0, 1); else this.dir.normalize();
  }

  /**
   * A torpedo's nose at time t into `out`: the recorded thrust axis with
   * its slews (thruster telemetry), else the velocity of `sample` (older
   * recordings, as before).
   */
  noseAt(tr, t, sample, out) {
    if (tr.body?.keys && t >= tr.disabledAt) return out.copy(Z).applyQuaternion(blindAttitude(tr.body.keys, t, this.rollQ));
    if (tr.thrusters?.tele) return attitudeAt(tr.thrusters, t, out);
    out.fromArray(sample.vel);
    return out.lengthSq() < 1e-10 ? out.set(0, 0, 1) : out.normalize();
  }

  /**
   * Galilean reference velocity (m/s) for a slug's shutter streak and ionised
   * wake at battle time `time`:
   *   - Leaving the shooter (0..1.5 s, fading out by 5 s): shooter's velocity at
   *     launch so the streak and wake stay dead-straight out of the gun barrel
   *     even when the ship is moving at km/s sideways (e.g. orbital approach).
   *   - Arriving at the target (within 1.5 s of impact/pass, fading in from 5 s):
   *     target's velocity so incoming fire streaks straight into the hull.
   *   - Far mid-flight: world frame (0,0,0).
   * Pure function of the recording and battle time (cached per slug track).
   */
  slugRefVelocity(tr, time, out) {
    if (tr.refCached === undefined) {
      tr.refCached = true;
      const srcTrack = tr.source ? this.timeline.ships.get(tr.source) : null;
      if (srcTrack && sampleTrack(srcTrack, tr.start, this.shipSample)) {
        tr.srcVel = [this.shipSample.vel[0], this.shipSample.vel[1], this.shipSample.vel[2]];
      } else {
        tr.srcVel = null;
      }
      const targetId = tr.surfShip || tr.pass?.target || tr.samples[0]?.state?.target || null;
      const tArrive = tr.impact ? tr.end : (tr.pass?.t1 ?? tr.missAt);
      const tgtTrack = targetId && Number.isFinite(tArrive) ? this.timeline.ships.get(targetId) : null;
      if (tgtTrack && sampleTrack(tgtTrack, tArrive, this.shipSample)) {
        tr.tgtVel = [this.shipSample.vel[0], this.shipSample.vel[1], this.shipSample.vel[2]];
        tr.tgtArrive = tArrive;
      } else {
        tr.tgtVel = null;
        tr.tgtArrive = Infinity;
      }
    }
    let wSrc = tr.srcVel ? 1 - THREE.MathUtils.smoothstep(time - tr.start, 1.5, 5.0) : 0;
    let wTgt = tr.tgtVel ? 1 - THREE.MathUtils.smoothstep(Math.abs(tr.tgtArrive - time), 1.5, 5.0) : 0;
    const sum = wSrc + wTgt;
    if (sum > 1) { wSrc /= sum; wTgt /= sum; }
    out.set(0, 0, 0);
    if (wSrc > 0 && tr.srcVel) out.x += tr.srcVel[0] * wSrc, out.y += tr.srcVel[1] * wSrc, out.z += tr.srcVel[2] * wSrc;
    if (wTgt > 0 && tr.tgtVel) out.x += tr.tgtVel[0] * wTgt, out.y += tr.tgtVel[1] * wTgt, out.z += tr.tgtVel[2] * wTgt;
    return out;
  }

  slug(tr, time) {
    tr.visible = time >= tr.start && time < tr.end;
    if (time < tr.start || time > tr.end + ION_LIFE) return;
    if (tr.impact) this.surfaceImpact(tr, time);
    else if (tr.pass) this.passScale(tr);
    const sampleTime = Math.min(time, tr.end);
    this.timeline.sample(tr, sampleTime, this.sample);
    this.point(this.a, this.sample);
    if (!this.muzzleLift(tr, sampleTime, this.a)) {
      tr.visible = false;
      return;
    }
    tr.position.copy(this.a);
    this.slugRefVelocity(tr, sampleTime, this.refVel);
    this.vel.fromArray(this.sample.vel).sub(this.refVel).multiplyScalar(SCALE);
    let speed = this.vel.length();
    if (speed > 1e-6) {
      this.dir.copy(this.vel).divideScalar(speed);
    } else {
      this.direction(this.sample);
      this.vel.fromArray(this.sample.vel).multiplyScalar(SCALE);
      speed = this.vel.length();
    }
    const fade = missOpacity(time - tr.missAt);
    if (tr.visible) {
      // The look follows the gun that fired it (battery / heavy / spinal /
      // siege); rounds without a recorded shot read as battery fire.
      const cls = tr.shot?.cls ?? 0, look = SLUG_LOOK[cls] || SLUG_LOOK[0];
      const px = this.pixelAt(this.a);
      const fk = this.freeK(this.a);   // the glow's size is kit units; its length is the real shutter streak
      const len = Math.min(speed * Math.max(0, time - tr.start), tracerLength(speed, px, time - tr.start) * look.length);
      this.b.copy(this.a).addScaledVector(this.dir, -len);
      this.ribbons.add(this.a, this.b, look.width * fk, fade * look.gain, RIBBON.TRACER, tr.fseed ?? tr.seed, cls, cls);
      // The star on the head shrinks away once the streak is all there is:
      // at fleet range a dot on every line reads as a string of beads.
      const seen = THREE.MathUtils.smoothstep(look.width * fk / px, 0.12, 0.7);
      if (seen > 0) {
        this.flashes.add(this.a, this.dir, Math.max(look.head * 2.2 * fk, px * look.headPx), 0.75 * seen * fade * look.gain,
          FLASH.GLINT, tr.faction === 'beta' ? GLINT_TINT.beta : tr.faction === 'alpha' ? GLINT_TINT.alpha : GLINT_TINT.plasma);
      }
    }
    this.trail(tr, time, sampleTime, fade, this.a, this.sample.vel, this.refVel);
  }

  /** Magnification of a ship's drawn hull over its real size (1 at true scale). */
  hullMag(ship) {
    const ud = ship?.userData;
    if (!ud) return 1;
    const kt = trueK(ud.shipType);
    return kt > 0 && ud.k > 0 ? Math.max(1, ud.k / kt) : 1;
  }

  /**
   * The drawn point of torpedo `tr` at time t, from its real point p (scene
   * km, written in place). A pass-5 sequence round leaves its drawn rack
   * round (LaunchSequence.stretchFromShip: exact at true scale, stretched
   * with a magnified hull); older rounds are lifted out of the hull (lift).
   */
  torpPoint(tr, t, p, sample) {
    if (tr.surfaced && tr.bodyOffset) {
      const w = this.contactWeight(tr, t);
      p.addScaledVector(tr.bodyOffset, w * tr.surfK);
      // On a very distant map a tumbling round can rotate a shoulder
      // through plating before its leading edge arrives. Allow half a
      // radian per displayed body length on the last stretch, with the
      // correction limited to the immediate vicinity of the target.
      if (w && tr.back && t >= tr.disabledAt && t < tr.end) {
        const extra = 4 * (tr.body ? BREAK_SPIN : SPIN_RATE) * tr.impactK - tr.closingSpeed * SCALE;
        if (extra > 0) {
          const limit = 3 * tr.impactK;
          p.addScaledVector(tr.back, w * limit * Math.tanh(extra * (tr.end - t) / limit));
        }
      }
    }
    const L = tr.launch;
    if (!L?.state) return tr.lift ? this.lift(tr, t, p) : p;
    const ship = this.manager.ships.get(L.ship);
    const m = this.hullMag(ship);
    if (!(m > 1 + 1e-9)) return p;
    // Once clear, a later pass by the launcher stays on the recorded track.
    // NEAR_KM + rackKm bounds the peak of the unscaled stretch.
    if (sample.sourcePeakKm >= Math.max(1, L.rackKm) + 2 * (m - 1) * (NEAR_KM + L.rackKm)) return p;
    const track = this.timeline.ships.get(L.ship);
    if (!shipHermite(track, t, _shipM)) return p;
    for (let k = 0; k < 3; k++) { _shipM[k] *= SCALE; _pM[k] = p.getComponent(k); }
    // A short flight between overlapping magnified hulls still ends at
    // its drawn crater or closest pass.
    const arrival = tr.pass?.t1 ?? (tr.impact ? tr.end : Infinity);
    const w = THREE.MathUtils.smoothstep(arrival - t, 0, Math.min(TERMINAL_BEND_S, arrival - tr.start));
    stretchFromShip(_pM, _shipM, L.rackKm, m, sample.sourcePeakKm, w);
    return p.set(_pM[0], _pM[1], _pM[2]);
  }

  /**
   * Draw scale of torpedo `tr`'s model at time t (at drawn point p): the
   * rack round's size through its launch sequence, the free-flight scale
   * after (LaunchSequence.unitScale / launchWeight).
   */
  torpK(tr, t, p) {
    // A round in contact has the same magnification as the hull, so
    // changing the camera scale cannot move its leading edge off the scar.
    let free = this.freeK(p);
    if (tr.impactK) free += (tr.impactK - free) * this.contactWeight(tr, t);
    const L = tr.launch;
    if (!L?.state) return free;
    const w = launchWeight(t, L.t, tr.ignitionAt);
    if (!(w > 0)) return free;
    const unit = unitScale(this.hullMag(this.manager.ships.get(L.ship)));
    return free + (unit - free) * w;
  }

  /**
   * A magnified launcher can hide a fresh torpedo for its first seconds.
   * Push it out along its bearing
   * from the launcher by the displayed hull radius, fading the push to zero
   * by twice that range (monotonic, so the round never appears to stall).
   */
  lift(tr, t, p) {
    if (t - tr.start > 40) return p;
    const ship = this.manager.ships.get(tr.source);
    const track = this.timeline.ships.get(tr.source);
    const size = ship?.userData.drawn || ship?.userData.size;   // the hull as drawn (scene km)
    if (!size || !track || !sampleTrack(track, t, this.liftSample)) return p;
    this.e.fromArray(this.liftSample.pos).multiplyScalar(SCALE);
    this.u.subVectors(p, this.e);
    const dist = this.u.length();
    this.axis.fromArray(this.liftSample.fwd);
    if (this.axis.lengthSq() < 1e-10) this.axis.copy(Z); else this.axis.normalize();
    if (dist > 1e-7) this.u.divideScalar(dist); else this.u.copy(this.axis);
    const c = this.u.dot(this.axis);
    const R = 1 / Math.sqrt((c / (size.length * 0.5)) ** 2 + (1 - c * c) / (size.width * 0.5) ** 2) + 0.15 * this.shipK(ship);
    if (dist >= 2 * R) return p;
    return p.copy(this.e).addScaledVector(this.u, dist + R * (1 - THREE.MathUtils.smoothstep(dist, 0, 2 * R)));
  }

  /**
   * Slugs are recorded leaving the physical ship centre, inside the
   * displayed hull. Offset a fresh round so it leaves
   * the firing gun's muzzle, blending the offset out by four displayed hull
   * half-lengths of flight. Pure function of battle time.
   */
  muzzleLift(tr, t, p) {
    if (!tr.shot || t - tr.start > 30) return p;
    const ship = this.manager.ships.get(tr.source);
    const track = this.timeline.ships.get(tr.source);
    const size = ship?.userData.drawn || ship?.userData.size;   // the hull as drawn (scene km)
    if (!size || !track || !sampleTrack(track, t, this.liftSample, true)) return p;
    const mz = tr.muzzle || (tr.muzzle = this.slugMuzzle(tr, ship, track));
    if (!mz) return p;
    // The barrel points along the firing bearing even if the ship has
    // since turned. Its offset is in kit units at the current draw scale.
    if (!mz.launchOffset) {
      sampleTrack(track, tr.start, this.shipSample);
      this.hullQuaternion(this.shipSample.fwd, this.q2, this.shipSample.up);
      mz.launchOffset = mz.pos.clone().applyQuaternion(this.q2);
      const id = tr.hitShip || tr.pass?.target;
      const target = id && this.timeline.ships.get(id);
      if (target && sampleTrack(target, tr.start, this.probe)) {
        mz.target = id;
        mz.axis = new THREE.Vector3().fromArray(this.probe.fwd).normalize();
        mz.relative = new THREE.Vector3().fromArray(this.shipSample.pos)
          .sub(this.s1.fromArray(this.probe.pos)).multiplyScalar(SCALE);
      }
    }
    // With overlapping fleet icons a barrel can start inside the target.
    // Keep both flashes and the crater but do not draw a tracer or wake
    // flying backwards out of the other ship. Recheck on every zoom.
    if (mz.relative) {
      const u = this.manager.ships.get(mz.target)?.userData;
      if (u?.drawn && u.k > trueK(u.shipType) && mz.relative.lengthSq() < (size.length + u.drawn.length) ** 2) {
        const half = u.drawn.length / 2;
        const r = this.s1.copy(mz.relative).addScaledVector(mz.launchOffset, this.shipK(ship));
        r.addScaledVector(mz.axis, -THREE.MathUtils.clamp(r.dot(mz.axis), -half, half));
        if (r.lengthSq() < (0.8 * u.drawn.width) ** 2) return null;
      }
    }
    this.e.fromArray(this.liftSample.pos).multiplyScalar(SCALE);
    // Keep the slug strictly on the muzzle-tip ray through the close-up zone
    // (4 hull lengths) before easing the muzzle offset out over 4..20 hull
    // lengths, so close-ups never show the slug bending back toward ship centre.
    const distSq = p.distanceToSquared(this.e);
    const hold = Math.min(size.length * 4, 2.0);
    const reach = Math.max(hold + 0.1, size.length * 2, Math.min(size.length * 16, 12.0));
    if (distSq >= reach * reach) return p;
    let w = 1 - THREE.MathUtils.smoothstep(Math.sqrt(distSq), hold, reach);
    // At fleet scale the two enlarged hulls can be less than a length
    // apart. The muzzle offset must be gone for the final approach.
    const arrive = tr.pass?.straight ?? (tr.end - (tr.straightS ?? 0));
    if (t >= arrive) return p;
    if (Number.isFinite(arrive)) w *= THREE.MathUtils.smoothstep(arrive - t, 0,
      Math.min(tr.bendS ?? TERMINAL_BEND_S, arrive - tr.start));
    if (w <= 0) return p;
    return p.addScaledVector(mz.launchOffset, w * this.shipK(ship));
  }

  /** The recorded hull orientation (SceneManager.updateShip's lookAt). */
  hullQuaternion(fwd, out, up = null) {
    this.s1.fromArray(fwd);
    if (this.s1.lengthSq() < 1e-10) return out.identity();
    this.s1.normalize();
    if (validUp(up)) {
      // the ship's recorded roll (HullFrame): same frame as SceneManager
      const q = hullQuat(this.s1.toArray(_fwdArr), up, _quatArr);
      return out.set(q[0], q[1], q[2], q[3]);
    }
    this.m4.lookAt(this.s1, ORIGIN, Y);
    return out.setFromRotationMatrix(this.m4);
  }

  /** Hull-local muzzle point + barrel axis for a slug's firing gun (cached per round). */
  slugMuzzle(tr, ship, track) {
    const first = tr.samples[0];
    if (!first || !sampleTrack(track, tr.start, this.shipSample)) return null;
    // Barrel axis: the round's launch velocity relative to the shooter.
    this.aim.fromArray(first.state.vel || [0, 0, 1]).sub(this.s2.fromArray(this.shipSample.vel));
    this.hullQuaternion(this.shipSample.fwd, this.q2, this.shipSample.up).invert();
    this.aim.applyQuaternion(this.q2);
    if (this.aim.lengthSq() < 1e-10) this.aim.copy(Z); else this.aim.normalize();
    const out = { pos: new THREE.Vector3(), dir: new THREE.Vector3() };
    return this.localMuzzle(ship, tr.shot, this.aim, out);
  }

  /**
   * Hull-local muzzle of a gun (turret rig by weapon slot, else the spinal
   * mount) aimed along hull-local `aim`: the turret's barrel-tip centre for
   * that yaw/pitch, from the rig's fixed mount (never its animated state).
   */
  localMuzzle(ship, shot, aim, out) {
    const ud = ship.userData;
    const W = ud.size.width, L = ud.size.length;
    const rigs = ud.gunTurrets?.length ? ud.gunTurrets : ud.turrets;
    let rig = !shot.spinal && rigs?.length
      ? rigs.find(r => r.slot && r.slot === shot.slot) || rigs[shot.index % rigs.length] : null;
    if (rig?.mount) {
      // Recordings older than the arcs engine fired through the ship: a
      // shot whose line is blocked for its own mount is shown from a
      // battery that has a clear line (the engine never records one now)
      const arcs = arcsFor(ud.shipType);
      const own = arcs?.bySlot.get(rig.slot);
      if (own && isBlocked(own, aim)) {
        const alt = rigs.find(r => { const a = arcs.bySlot.get(r.slot); return r.mount && a && !isBlocked(a, aim); });
        if (alt) rig = alt;
      }
      const s = rig.s || 0.5, rz = rig.mount.rotation.z;
      // aim in the mount frame, clamped to the rig's elevation limits
      const v = this.s3.copy(aim).applyAxisAngle(Z, -rz);
      const yaw = Math.atan2(v.x, v.z);
      const pitch = THREE.MathUtils.clamp(Math.atan2(v.y, Math.hypot(v.x, v.z)), -GUN_DEPRESSION_DEG * Math.PI / 180, Math.PI / 2);
      out.dir.set(Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch));
      // mount > yaw (0, .2s, 0) > pitch (0, .32s, .15s) > barrel tip 1.4s
      out.pos.set(0.15 * s * Math.sin(yaw), 0.52 * s, 0.15 * s * Math.cos(yaw)).addScaledVector(out.dir, TURRET_MUZZLE_Z * s);
      // Twin turret: from the barrel that fired (recorded, else alternating)
      if (rig.barrels?.length === 2) {
        const bx = TWIN_BARREL_X[shot.barrel === 1 ? 1 : 0] * s;
        out.pos.x += bx * Math.cos(yaw);
        out.pos.z -= bx * Math.sin(yaw);
      }
      out.pos.applyAxisAngle(Z, rz).add(rig.mount.position);
      out.dir.applyAxisAngle(Z, rz);
      out.yaw = yaw; out.pitch = pitch; out.rig = rig;
      return out;
    }
    spinalMuzzleInto(ud, W, L, out.pos);
    // Spinal & siege coilers have a nose gimbal (pivot_range_deg): align the
    // muzzle flash, bore jet, and plasma cloud with the round's actual launch
    // direction rather than hardcoding straight-ahead +Z.
    if (aim && aim.lengthSq() > 1e-8 && aim.z > 0.1) out.dir.copy(aim).normalize();
    else out.dir.copy(Z);
    // the whole barrel is laid along it, about its ball in the bow
    const joint = ud.spinalJoint;
    if (joint) out.pos.copy(joint).addScaledVector(out.dir, ud.spinalMuzzle.z - joint.z);
    out.rig = null;
    return out;
  }

  trail(tr, time, newest, intensity, head, velocity, driftVel) {
    let life = ION_LIFE;
    const segments = 12, capPx = TRAIL_CAP_PX;
    if (newest <= Math.max(tr.start, time - life)) return;
    // The head has already been sampled, eased and placed by slug().
    this.c.copy(head);
    // Up close, `life` seconds of wake is tens of km: a laser-like line
    // across the frame. Fade wakes far from the focus and cap the rest to
    // capPx on screen, measured at the trail's point nearest the camera.
    intensity *= focusFade(this.c.distanceTo(this.focus), this.viewDist);
    if (intensity < 0.01) return;
    const vx = velocity[0] - driftVel.x;
    const vy = velocity[1] - driftVel.y;
    const vz = velocity[2] - driftVel.z;
    const speed = Math.hypot(vx, vy, vz) * SCALE;
    if (capPx < Infinity && speed > 0) {
      const cam = this.manager.camera.position;
      this.t1.set(vx, vy, vz).multiplyScalar(-SCALE * life);   // head -> nominal tail
      const len2 = this.t1.lengthSq();
      const s = len2 > 0 ? THREE.MathUtils.clamp(this.t2.subVectors(cam, this.c).dot(this.t1) / len2, 0, 1) : 0;
      this.t2.copy(this.c).addScaledVector(this.t1, s);
      life = trailLifeCap(life, speed, cam.distanceTo(this.t2) * Ribbon.pixelWorld.value, capPx);
    }
    const oldest = Math.max(tr.start, time - life);
    if (newest <= oldest) return;
    const tk = this.freeK(this.c);   // wake width: kit units at the head's draw scale
    let prev = newest;
    for (let i = 1; i <= segments; i++) {
      const t = newest + (oldest - newest) * i / segments;
      this.timeline.sample(tr, t, this.history);
      this.point(this.d, this.history);
      this.muzzleLift(tr, t, this.d);
      this.d.addScaledVector(driftVel, (newest - t) * SCALE);
      this.ribbons.add(this.c, this.d, 0.024 * tk, intensity * 0.42, RIBBON.WAKE,
        tr.fseed ?? tr.seed, (time - prev) / life, (time - t) / life);
      this.c.copy(this.d);
      prev = t;
    }
  }

  // Use the identical roll and tumble for a mesh and for the local
  // coordinates of a cooling mark left by an earlier beam.
  bodyRotation(tr, time, nose) {
    // A recorded attitude, on recordings that have one
    if (tr.body) {
      if (tr.body.keys && time >= tr.disabledAt) return blindAttitude(tr.body.keys, time, this.bodyQ);
      return this.bodyQ.setFromUnitVectors(Z, nose).multiply(this.rollQ.setFromAxisAngle(Z, guidedRoll(tr.body, time, nose)));
    }
    const roll = tr.seed * 6.28 + (time >= tr.disabledAt ? (time - tr.disabledAt) * ROLL_RATE : 0);
    this.bodyQ.setFromUnitVectors(Z, nose).multiply(this.rollQ.setFromAxisAngle(Z, roll));
    if (time >= tr.disabledAt) {
      const dead = time - tr.disabledAt;
      const tumble = TUMBLE_RATE * dead * dead / (dead + 1.2);
      this.bodyQ.multiply(this.rollQ.setFromAxisAngle(X, tumble));
    }
    return this.bodyQ;
  }

  torpedo(tr, time) {
    tr.visible = time >= tr.start && time < tr.end;
    if (!tr.visible) return;
    if (tr.impact) this.surfaceImpact(tr, time);
    else if (tr.pass) this.passScale(tr);
    const st = Math.min(time, tr.end);
    this.timeline.sample(tr, st, this.sample);
    this.point(this.a, this.sample);
    this.torpPoint(tr, st, this.a, this.sample);
    tr.position.copy(this.a);
    this.noseAt(tr, st, this.sample, this.dir);
    const s = this.sample.state;
    const disabled = time >= tr.disabledAt || s.disabled;
    // a miss flies on past its closest approach (as recorded: lit or dark), fading out
    const mf = torpedoMissOpacity(time - tr.missAt);
    const th = tr.thrusters;
    const { body } = tr, blind = !!body?.keys && time >= tr.disabledAt;
    const broken = body?.broken && time >= body.broken.t ? body.broken : null;
    const pressure = body?.leaks.length ? pressureAt(body, st) : 1;
    // (a motor starved of fuel coughs before it goes out)
    const cough = blind ? sputter(pressure, st, tr.seed) : 1;
    const power = cough > 0.02 ? this.burnPower(tr, st, this.sample) : 0;
    tr.power = power;
    this.bodyRotation(tr, time, this.dir);
    if (time >= tr.disabledAt) this.dir.copy(Z).applyQuaternion(this.bodyQ);
    this.ex.copy(X).applyQuaternion(this.bodyQ);
    this.ey.copy(Y).applyQuaternion(this.bodyQ);
    // Thrusters are hardware-sized: they read up close and are gone by
    // the time the whole body is a few pixels (the faction diamond's range).
    // The round is modelled in kit units like the hulls: tk scene km per
    // kit unit here (render/Scale.js: a nominal hull's scale at this point)
    const tk = this.torpK(tr, st, this.a);
    if (body) tr.shift.set(0, 0, 0);
    if (broken) {
      // Only the front half is left, and it turns about its own centre
      frontOrigin(broken, time - broken.t, this.dir, tr.shift, this.contactWeight(tr, st));
      this.a.addScaledVector(tr.shift, tk);
    }
    const bodyPx = 1.8 * tk / this.pixelAt(this.a);
    const vis = disabled && !blind ? 0 : THREE.MathUtils.smoothstep(bodyPx, 5, 16);
    pulsesAt(th, st, tr.seed * PULSE.period, this.pulses, this.gimbal);
    // Gimbal: the bell exit swings toward the side the nose is pushed.
    const g = power > 0 ? this.gimbal.angle : 0;
    const bell = blind ? body.bell : null;
    const gx = bell ? bell.x : g * (this.gimbal.x * this.ex.x + this.gimbal.y * this.ex.y + this.gimbal.z * this.ex.z);
    const gy = bell ? bell.y : g * (this.gimbal.x * this.ey.x + this.gimbal.y * this.ey.y + this.gimbal.z * this.ey.z);
    const tick = tickAt(th, st);
    let thr = th.tele && tick >= 0 ? th.thr[tick] : 1;
    if (blind && tick >= 0) {
      // Losing pressure, the thrust slides from one recorded second to the next
      const later = th.thr[tick + 1];
      if (pressure < 1 && later > 0) thr += (later - thr) * (st - th.start[tick]) / (th.end[tick] - th.start[tick]);
      thr *= cough;
    }
    tr.bodyIndex = -1;
    tr.drawScale = tk;
    // Below modelPx the unit is the far mesh, which carries no contact marks
    tr.detail = THREE.MathUtils.smoothstep(bodyPx, this.modelPx, this.modelPx + 24);
    const lamp = blind ? -1 : disabled ? 0 : runningLight(st, tr);
    // The full marker already represents tiny rounds. Keep the actual
    // model during separation, in clean shots and as the marker fades.
    const separating = tr.launch && time < tr.ignitionAt + 1;
    const near = vis * mf;
    let glow = 0;
    if (power > 0) {
      const lit = time - (tr.ignitionAt ?? -Infinity);
      glow = (0.35 + 0.65 * thr) * (1 + 1.6 * Math.exp(-Math.max(0, lit) * 7)) * burnRoughness(time, tr.seed);
    }
    if (mf > 0.3 && (bodyPx > 8 || separating || this.manager.cleanView)) {
      if (bodyPx > this.modelPx) {
        const heat = bellHeatAt(tr, st, tick);
        tr.bodyIndex = this.bodies.add(this.a, this.bodyQ, gx, gy, tk, heat, power > 0 ? 0.5 + 0.5 * thr : 0, tr.side, lamp, glow, broken ? 1 : 0);
        if (body) this.bodies.patches(tr.bodyIndex, patchesAt(body, this.sample.state, this.sample.next, this.sample.f, this.patches));
        if (broken) this.rearHalf(tr, broken, time - broken.t, tk, heat);
      } else {
        this.bodies.addFar(this.a, this.bodyQ, tk, tr.side, glow, broken ? 1 : 0);
      }
    }
    if (power > 0) {
      const terminal = power > 0.9;
      // A short ignition transient is keyed to the start of the recorded
      // tick. Jumping straight to a re-light gives the same growing fan.
      const rising = th.tele && tick >= 0 && (tick === 0 || !th.thr[tick - 1]);
      // It snaps out past its length and settles.
      const since = rising ? st - th.start[tick] : Infinity;
      const ramp = THREE.MathUtils.smoothstep(since, 0, 0.09) + 0.3 * THREE.MathUtils.smoothstep(since, 0.03, 0.11) * (1 - THREE.MathUtils.smoothstep(since, 0.11, 0.28));
      // Shorten the fan on a trim burn.
      const size = 0.25 + 0.75 * Math.pow(Math.min(1, thr), 0.7);
      // Plume out of the (gimballed) bell exit, along the bell axis.
      const ga = Math.hypot(gx, gy);
      this.bellAxis.copy(this.dir).multiplyScalar(-Math.cos(ga));
      if (ga > 1e-6) this.bellAxis.addScaledVector(this.ex, Math.sin(ga) * gx / ga).addScaledVector(this.ey, Math.sin(ga) * gy / ga);
      this.b.copy(this.a).addScaledVector(this.dir, ENGINE.pivot * tk).addScaledVector(this.bellAxis, ENGINE.bell * tk);
      tr.nozzle.copy(this.b);
      tr.exhaust.copy(this.bellAxis);
      tr.bellTime = time;
      // A world-space path includes the launcher's velocity. Drawing it
      // as exhaust produces a second sideways jet during course changes.
      // Keep both the hot core and the expanding gas on the live bell.
      if (terminal && tr.terminalAt === undefined) this.indexBurns(tr);
      const kick = terminal ? time - tr.terminalAt : Infinity;
      const surge = kick >= 0 ? 1 - THREE.MathUtils.smoothstep(kick, 0, TERMINAL_KICK_S) : 0;
      const length = (terminal ? 9.5 : 6) * size * (1 + 0.17 * surge) * (0.12 + 0.88 * ramp);
      const rough = burnRoughness(time, tr.seed);
      const gain = (terminal ? 1.34 : 1) * (0.5 + 0.5 * size) * mf * (1 + 0.2 * surge) * rough;
      this.motorFan(this.b, this.bellAxis, ENGINE.exitRadius, length, gain, tr.seed, tk,
        terminal ? 3.6 : 2.6, (terminal ? 1.25 : 0.95) * Math.max(size, 0.6) * mf * rough);
    }
    if (near > 0.01) {
      if (body?.leaks.length && !broken) drawLeaks(this, tr, time, this.a, tk, near, mf);
      if (blind) drawStuckThrusters(this, tr, time, near, tk);
      this.rcsJets(tr, time, near, tk);
      drawSunGlint(this, tr, this.a, this.dir, tk, near);
      drawLamps(this, tr, this.a, this.ey, this.dir, tk, Math.max(0, lamp), near);
    }
    // Next to a hull big on screen the unit needs no arrow to be found
    let nearHull = 0;
    if (tr.launch?.state) {
      const ls = this.manager.ships.get(tr.launch.ship);
      if (ls?.visible) nearHull = THREE.MathUtils.smoothstep((ls.userData.drawn?.length ?? 0) / this.pixelAt(ls.position), 40, 120);
      this.nozzle(tk);
      const lead = tr.ignitionAt - time;
      if (lead > 0 && lead < SPARK_LEAD_S && !disabled) drawCrackle(this, tr, this.b, this.axis, tk, lead, near);
    }
    // Small seeker glint keeps an unpowered body readable at mid range.
    this.b.copy(this.a).addScaledVector(this.dir, 1.02 * tk);
    this.flashes.add(this.b, this.dir, 0.07 * tk, (disabled ? 0.1 : 0.4) * mf * (1 - tr.detail), FLASH.GLINT,
      tr.faction === 'beta' ? GLINT_TINT.beta : GLINT_TINT.alpha);
    // Faction arrowhead at fleet range pointing along the round's travel
    // (not the Tracks checkpoint diamond), gone once the body resolves.
    const mark = (1 - THREE.MathUtils.smoothstep(bodyPx, 8, 24)) * (disabled ? 0.4 : 0.9)
      * (1 - nearHull * launchWeight(time, tr.launch?.t ?? -Infinity, tr.ignitionAt));
    if (mark > 0 && !this.manager.cleanView) {
      this.vel.fromArray(this.sample.vel);
      this.markers.add(this.a, this.vel.lengthSq() > 1 ? this.vel : this.dir, mark * mf, tr.faction, disabled ? 5 : 7);
    }
  }

  /** The rear half of a round that broke up, until it is out of the way. */
  rearHalf(tr, broken, age, tk, heat) {
    if (age >= REAR_S) return;
    rearOrigin(broken, age, this.q2, this.b).multiplyScalar(tk).add(tr.position);
    const size = 1 - THREE.MathUtils.smoothstep(age, 0.7 * REAR_S, REAR_S);
    const i = this.bodies.add(this.b, this.q2, tr.body.bell?.x, tr.body.bell?.y, tk * size, heat, 0, tr.side, -1, 0, 2);
    this.bodies.patches(i, this.patches);
  }

  /**
   * The motor's exhaust out of an opening of radius `neck` (kit units, like
   * `length`; `tk` scene km per kit unit). The gas fans out round the lip at one
   * angle, whatever the thrust (render/MotorPlume.js). From afar a dot of
   * `markerPx` pixels and brightness `marker` stands for it.
   */
  motorFan(from, axis, neck, length, gain, seed, tk, markerPx, marker = gain) {
    const radius = neck + length * FAN, pixel = this.pixelAt(from);
    // Resolve the volume even if the projected axis is a single point.
    // Only a distant fan small enough for a fleet marker uses a strip.
    const volume = THREE.MathUtils.smoothstep(radius * tk / pixel, 5, 12);
    this.plumes.add(from, axis, length * tk, neck * tk, radius * tk, gain * volume, seed);
    if (volume < 1) {
      this.fanEnd.copy(from).addScaledVector(axis, length * tk);
      this.ribbons.add(from, this.fanEnd, radius * tk, gain * (1 - volume), RIBBON.PLUME, seed, neck / radius, neck / radius);
    }
    this.flashes.add(from, axis, pixel * markerPx, marker * bellMarker(tk, pixel), FLASH.GLOW, MOTOR_GLOW);
  }

  burnPower(tr, t, probe) {
    const s = probe.state;
    if (tr.body?.keys && t >= tr.disabledAt) {
      if (t >= tr.samples.at(-1).t || t >= tr.body.broken?.t) return 0;
      return probe.next.thr > 0 ? (tr.body.terminal ? 1 : 0.42) : 0;
    }
    if (!s || s.disabled || t >= tr.disabledAt || t < tr.ignitionAt) return 0;
    // The sample ending the tick owns the burn, including the very first
    // tick of a track whose launch predates its first frame.
    if (t >= tr.samples.at(-1).t) return 0;  // no recorded tick after the final sample
    const b = t < tr.samples[0].t ? s : probe.next;
    let range = Infinity, closure = 0;
    const target = this.timeline.ships.get(s.target);
    if (b.term === undefined && target && sampleTrack(target, t, this.shipSample)) {
      this.t1.fromArray(this.shipSample.pos).sub(this.t2.fromArray(probe.pos));
      range = this.t1.length();
      this.t2.fromArray(probe.vel).sub(this.s3.fromArray(this.shipSample.vel));
      closure = range > 0 ? this.t2.dot(this.t1) / range : 0;
    }
    return torpedoPower(s, b, probe.dt, range, closure);
  }

  // Seekable cues come only from lit intervals, never a future outcome.
  indexBurns(tr) {
    const probe = this.termProbe || (this.termProbe = makeSample());
    tr.terminalAt = Infinity;
    tr.firstBurnAt = Infinity;
    for (let i = -1; i < tr.samples.length - 1; i++) {
      const t = i < 0 ? tr.start : tr.samples[i].t;
      if (t >= tr.end || t >= tr.disabledAt) break;
      if (t >= tr.samples[i + 1].t) continue;
      this.timeline.sample(tr, t, probe);
      const power = this.burnPower(tr, t, probe);
      if (power > 0) tr.firstBurnAt = Math.min(t, tr.firstBurnAt);
      if (power > 0.9) {
        tr.terminalAt = t;
        break;
      }
    }
  }

  burnCues(terminal) {
    const cues = [];
    for (const tr of this.torpedoes) {
      if (tr.terminalAt === undefined) this.indexBurns(tr);
      const t = terminal ? tr.terminalAt : tr.firstBurnAt;
      if (Number.isFinite(t)) cues.push({ id: tr.id, t, terminal });
    }
    return cues.sort((a, b) => a.t - b.t);
  }

  // Use the same launcher offset and final surface correction as the mesh.
  burnPose(id, time, position, axis, rotation) {
    const tr = this.timeline?.torpedoes.get(id);
    if (!tr || time < tr.start || time >= tr.end) return false;
    if (tr.impact) this.surfaceImpact(tr, time);
    else if (tr.pass) this.passScale(tr);
    this.timeline.sample(tr, time, this.probe);
    this.point(position, this.probe);
    this.torpPoint(tr, time, position, this.probe);
    this.noseAt(tr, time, this.probe, axis);
    if (rotation) rotation.copy(this.bodyRotation(tr, time, axis));
    return true;
  }

  /** Centre of the (undeflected) bell exit of the unit posed by this.a / this.dir into this.b, exhaust axis into this.axis. */
  nozzle(tk) {
    this.axis.copy(this.dir).negate();
    this.b.copy(this.a).addScaledVector(this.dir, (ENGINE.pivot - ENGINE.bell) * tk);
  }

  /**
   * Share 0..1 of each nozzle's push left at time t once the open pulses are
   * added up, into jetNet. A side burn and a turn can ask for opposite
   * nozzles of one ring at once; that would only cancel out, so the weaker
   * side stays shut and the couple reads.
   */
  netJets(t) {
    const list = this.pulses, lv = this.jetLv, sum = this.jetSum, net = this.jetNet;
    sum.fill(0);
    for (let p = 0; p < list.count; p++) {
      const pulse = list[p];
      if (pulse.start > t || pulse.end <= t) continue;
      jetLevels(this.ex, this.ey, pulse.thrust, pulse.push, lv);
      for (let k = 0; k < JET_COUNT; k++) sum[k] += lv[k] * pulse.level;
    }
    for (let k = 0; k < JET_COUNT; k++) net[k] = sum[k] > 0 ? Math.max(0, 1 - sum[k ^ 2] / sum[k]) : 1;
  }

  /**
   * Thruster quads of the torpedo posed by this.a/dir/ex/ey: every pulse from
   * pulsesAt (translation trims and attitude couples) picks its quads with
   * jetLevels. A pulse is a plasma lance that snaps out of the nozzle in
   * PULSE.snap, stands while the valve is open and collapses outward in
   * PULSE.collapse, with a hard glint in the nozzle's mouth. Nothing drifts
   * away: these are the ships' attitude jets at toy size, not gas puffs.
   */
  rcsJets(tr, time, vis, tk = 1) {
    const list = this.pulses, lv = this.jetLv;
    for (let p = 0; p < list.count; p++) {
      const pulse = list[p];
      if (pulse.start > time) continue;
      const over = time - pulse.end;
      if (over >= PULSE.collapse) continue;
      this.netJets(Math.min(time, pulse.end - 1e-4));
      jetLevels(this.ex, this.ey, pulse.thrust, pulse.push, lv);
      const phase = over > 0 ? 1 + over / PULSE.collapse : pulsePhase(time - pulse.start, pulse.end - pulse.start);
      for (let k = 0; k < JET_COUNT; k++) this.thrusterJet(tr, k, lv[k] * pulse.level * this.jetNet[k], phase, vis, tk);
    }
  }

  /** Share 0..1 each nozzle gives to a push and a turn (world vectors) of the posed torpedo. */
  thrusterLevels(thrust, push) { return jetLevels(this.ex, this.ey, thrust, push, this.jetLv); }

  /** The lance out of nozzle k of the torpedo posed by this.a/dir/ex/ey. */
  thrusterJet(tr, k, level, phase, vis, tk) {
    if (level < 0.05) return;
    const phi = RCS_LAYOUT.phase + (k & 3) * Math.PI / 2;
    this.jetD.copy(this.ex).multiplyScalar(Math.cos(phi)).addScaledVector(this.ey, Math.sin(phi));
    this.jetP.copy(this.a).addScaledVector(this.dir, RCS_LAYOUT.rings[k >> 2] * tk).addScaledVector(this.jetD, RCS_LAYOUT.radius * tk);
    const len = 0.28 + 0.46 * level;
    this.jetQ.copy(this.jetP).addScaledVector(this.jetD, len * tk);
    this.ribbons.add(this.jetP, this.jetQ, 0.27 * len * tk, 1.25 * (0.45 + 0.55 * level) * vis, RIBBON.THRUSTER, tr.seed + k * 0.013, phase, phase);
    const lit = Math.max(0, 1 - Math.max(0, phase - 1) * 2.6);
    this.flashes.add(this.jetP, this.jetD, (0.13 + 0.09 * level) * tk, 1.15 * lit * level * vis, FLASH.GLINT, GLINT_TINT.plasma);
  }

  /** Loader torpedo moments rendered here instead of SceneManager flares. */
  ownsMoment(kind) { return OWNED_MOMENTS.has(kind); }

  /**
   * A round's displayed position at battle time `time`, straight from the
   * recording (no dependence on the last rendered frame): undefined when
   * this is not a round or nothing is loaded, null when not in flight.
   */
  positionAt(type, id, time, out) {
    if (!this.timeline || (type !== 'torpedo' && type !== 'slug' && type !== 'projectile')) return undefined;
    const tr = type === 'torpedo' ? this.timeline.torpedoes.get(id) : this.timeline.slugs.get(id);
    if (!tr || time < tr.start || time >= tr.end) return null;
    if (tr.impact) this.surfaceImpact(tr, time);
    else if (tr.pass) this.passScale(tr);
    this.timeline.sample(tr, time, this.probe);
    this.point(out, this.probe);
    return tr.lift ? this.torpPoint(tr, time, out, this.probe) : this.muzzleLift(tr, time, out);
  }

  position(type, id) {
    if (type !== 'torpedo' && type !== 'slug' && type !== 'projectile') return null;
    const tr = type === 'torpedo' ? this.timeline?.torpedoes.get(id) : this.timeline?.slugs.get(id);
    return tr?.visible ? tr.position : null;
  }

  // Place the patch on the actual displayed triangle. After the beam
  // switches off, evaluate its last contact in the round's local frame.
  scorchAt(tr, seg, time) {
    const at = Math.min(time, seg.end + 1);
    this.timeline.sample(tr, at, this.history);
    this.noseAt(tr, at, this.history, this.axis);
    const q = this.bodyRotation(tr, at, this.axis);
    if (time >= seg.end + 1) {
      const source = this.timeline.ships.get(seg.shipId);
      if (!source || !sampleTrack(source, at, this.shipSample)) return false;
      this.dir.fromArray(this.history.pos).sub(this.t1.fromArray(this.shipSample.pos)).normalize();
    }
    const localDir = this.t1.copy(this.dir).applyQuaternion(this.q2.copy(q).invert());
    const warm = THREE.MathUtils.smoothstep(at - seg.start, 0, DWELL_GLOW_S);
    const fade = 1 - (time - at) / SCORCH_FADE_S;
    const heat = (0.48 + 0.52 * warm) * fade * tr.detail;
    if (!this.bodies.scorch(tr.bodyIndex, localDir, heat, this.d)) return false;
    this.d.applyQuaternion(q);
    return true;
  }

  /**
   * Where a beam along this.dir lands on a round, from the patch it was
   * recorded to be held on: that station of the body, on the side the beam
   * comes from. Offset from the round's centre (kit units, world axes) into out.
   */
  aimPoint(tr, aim, time, out) {
    this.timeline.sample(tr, time, this.history);
    const q = this.bodyRotation(tr, time, this.noseAt(tr, time, this.history, this.axis));
    const from = this.t1.copy(this.dir).negate().applyQuaternion(this.q2.copy(q).invert());
    if (aim.face === 'front' && from.z > 0.15) out.set(0, 0, 0.93);
    else {
      const z = sectionMiddle(aim.section), r = Math.hypot(from.x, from.y) || 1;
      out.set(from.x / r, from.y / r, 0).multiplyScalar(skinRadius(z)).setZ(z);
    }
    out.applyQuaternion(q);
    return tr.body ? out.add(tr.shift) : out;
  }

  beam(seg, time) {
    const torpedo = seg.targetType === 'torpedo';
    const age = time - (seg.end + 1);
    if (age >= 0 && seg.aims) return;      // the heat it left is recorded on the round
    if (age >= 0 && age < SCORCH_FADE_S && torpedo) {
      const tr = this.timeline.torpedoes.get(seg.targetId);
      if (tr?.visible && tr.detail && tr.bodyIndex >= 0) this.scorchAt(tr, seg, time);
      return;
    }
    const intensity = beamPulse(time, seg.start, seg.end, seg.visualSeed);
    if (intensity <= 0) return;
    const ship = this.manager.ships.get(seg.shipId);
    const target = this.position(seg.targetType, seg.targetId);
    if (!ship?.visible || !target) return;
    const W = ship.userData.size?.width || 2, L = ship.userData.size?.length || 8;   // kit units
    const hk = this.shipK(ship);   // the hull's draw scale: mounts are kit-unit points on it
    const seed = seg.visualSeed;
    const tr = torpedo ? this.timeline.torpedoes.get(seg.targetId) : this.timeline.slugs.get(seg.targetId);
    let mount = this.pdMount(seg, ship);
    if (mount) {
      // From the firing PD ball's lens (the ball itself slews onto the round).
      this.a.copy(mount.pos).multiplyScalar(hk).applyQuaternion(ship.quaternion).add(ship.position);
      this.dir.subVectors(target, this.a).normalize();
      let reach = mount.reach;
      // A beam is never drawn through the ship. Checked every frame against
      // the firing mount's arc (the line swings during a dwell). Recordings
      // from the arcs engine never get here: it only fires when clear.
      this.q.copy(ship.quaternion).invert();
      this.s3.copy(this.dir).applyQuaternion(this.q);
      if (mount.arc && isBlocked(mount.arc, this.s3)) {
        // the round has moved behind the hull for this mount: the PD mount
        // that has a clear line right now shows the beam (HullRigs trains
        // that ball on it); with none, the beam starts where its line
        // leaves the hull's bounding ellipsoid
        const pds = arcsFor(ship.userData.shipType)?.pds;
        const name = pds ? shownPdMount(seg.arcTurret ?? seg.turret, pds, this.s3) : null;
        const alt = name ? this.pdMount(seg, ship, name) : null;
        if (alt) {
          mount = alt;
          reach = alt.reach;
          this.a.copy(alt.pos).multiplyScalar(hk).applyQuaternion(ship.quaternion).add(ship.position);
          this.dir.subVectors(target, this.a).normalize();
        } else {
          reach = Math.max(reach, hullExit(mount.pos, this.s3, W, L));
        }
      }
      this.a.addScaledVector(this.dir, reach * hk);
    } else {
      this.a.set((random(seg.mountSeed, 1) - 0.5) * W * 0.85, (random(seg.mountSeed, 2) - 0.5) * W * 0.85, (random(seg.mountSeed, 3) - 0.5) * L * 0.6);
      this.a.multiplyScalar(hk).applyQuaternion(ship.quaternion).add(ship.position);
    }
    this.dir.subVectors(target, this.a).normalize();
    // Burn spot on the facing surface of the round, not hidden at its centre.
    const rk = torpedo ? tr.drawScale : this.freeK(target);
    const aim = seg.aims && aimAt(seg.aims, time);
    if (aim) this.aimPoint(tr, aim, time, this.d);
    const marked = torpedo && tr.detail && tr.bodyIndex >= 0 && (aim ? true : this.scorchAt(tr, seg, time));
    if (!marked && !aim) this.surfaceOffset(tr, torpedo, time, this.d);
    this.d.multiplyScalar(rk);
    this.b.copy(target).add(this.d);
    // As wide as the real one: from the turret's mirror to the spot it covers
    // at this range (positions are true, 1 scene unit = 1 km, hulls may be drawn
    // larger), each end on the scale of what stands there.
    const km = ship.position.distanceTo(target), bite = biteGain(km);
    this.beamRibbon(this.a, this.b, intensity, seed, LENS_HALF * hk, spotHalf(km) * rk, beamSpread(km));
    // A pin of light in the lens. It never outgrows a few pixels' radius
    // at range, so a ship under attack isn't hung with green lanterns.
    const lensPx = this.pixelAt(this.a);
    this.flashes.add(this.a, this.dir, Math.min(0.30 * hk, lensPx * 26), 0.85 * intensity, FLASH.LENS, seed);
    // Where it bites: a white-hot pit, the longer the dwell the hotter,
    // boiling off a thin plume straight back up the beam.
    const marker = !marked ? 1 : aim ? 1 - 0.7 * tr.detail : 1 - tr.detail;
    const dwell = THREE.MathUtils.clamp((time - seg.start) / Math.max(DWELL_GLOW_S, seg.end - seg.start), 0, 1);
    // (lifted off the skin toward the eye, or the round would cut the flash in two)
    this.c.copy(this.b);
    if (aim) this.c.add(this.t1.copy(this.manager.camera.position).sub(this.b).setLength(0.15 * rk));
    this.flashes.add(this.c, this.dir, 0.15 * (1 + 0.8 * dwell) * rk, 0.8 * bite * intensity * (0.5 + 0.9 * dwell) * marker, FLASH.HIT, seed);
    if (marked) {
      this.c.copy(this.b).addScaledVector(this.dir, -(0.16 + 0.22 * dwell) * rk);
      this.ribbons.add(this.b, this.c, 0.075 * rk, 0.9 * bite * intensity * (0.4 + 0.6 * dwell) * tr.detail, RIBBON.GAS, (seed + Math.floor(time * 24) * 0.137) % 1, 0.1, 0.1);
    }
    // Fixed birth cadence, sampled analytically; direct seeks retain spray.
    const cadence = 0.09, tick = Math.floor((time - seg.start) / cadence);
    this.dir.negate();
    for (let j = 0; j < 3; j++) {
      if (tick - j < 0) break;
      const age = time - (seg.start + (tick - j) * cadence);
      if (marked) {
        // Keep the brief spray local to the patch. Extrapolating the last
        // frame's velocity can put sparks behind the bell during a turn.
        this.sparks(this.b, this.dir, ORIGIN, age, 0.14, 0.15 * rk, seed + (tick - j) * 0.013, 3, 0.65 * bite * intensity);
      } else {
        this.timeline.sample(tr, time - age, this.history);
        this.point(this.c, this.history).add(this.d);
        this.vel.fromArray(this.history.vel).multiplyScalar(SCALE);
        this.sparks(this.c, this.dir, this.vel, age, 0.28, 0.4 * rk, seed + (tick - j) * 0.013, 4, bite * intensity);
      }
    }
  }

  /**
   * A PD beam a -> b, always drawn whole: one ribbon from the emitter lens
   * to the burn spot at every camera distance, `from` half-wide at the lens and
   * `to` at the spot (km), `spread` times the mirror there. In a close-up, beams
   * with neither end near the focus fade (focusFade); those of the focused ship
   * or on the focused round stay at full strength along their whole run.
   */
  beamRibbon(a, b, intensity, seed, from, to, spread) {
    intensity *= focusFade(Math.min(a.distanceTo(this.focus), b.distanceTo(this.focus)), this.viewDist);
    if (intensity < 0.01) return;
    this.ribbons.add(a, b, from, intensity, RIBBON.BEAM, seed, to, spread);
  }

  /**
   * Hull-local PD ball centre + lens reach for a dwell segment's turret
   * (hull `pdMounts` by name, else by turret index), or null for hulls
   * without PD mounts (then a seeded hull point is used). Cached per segment.
   */
  pdMount(seg, ship, name = null) {
    // which turret shows this dwell: the recorded one, or on recordings
    // older than the arcs engine a mount with a clear line (TurretArcs)
    pdPlan(this.manager);
    if (name === null && seg.mountShip === ship) return seg.mount;
    const ud = ship.userData;
    const list = ud.pdMounts;
    let mount = null;
    if (list?.length) {
      const turret = name ?? seg.arcTurret ?? seg.turret;
      let i = list.findIndex(p => p.name === turret);
      if (i < 0) {
        const n = Number(String(turret ?? '').split('_').at(-1));
        if (Number.isFinite(n) && n >= 0) i = n % list.length;
      }
      if (i >= 0) {
        const rig = ud.pdTurrets?.find(r => r.name === list[i].name);
        mount = { pos: list[i].pos, reach: 0.72 * (rig?.s ?? 0), arc: arcsFor(ud.shipType)?.bySlot.get(list[i].name) || null };
      }
    }
    if (name !== null) return mount;      // a momentary stand-in: not cached
    seg.mount = mount;
    seg.mountShip = ship;
    return mount;
  }

  /** Offset from a round's track position to where a beam along this.dir
   * first meets the displayed body (torpedo ~ellipsoid 0.9 x 0.16 km). */
  surfaceOffset(tr, torpedo, time, out) {
    if (!torpedo) return out.copy(this.dir).multiplyScalar(-0.04);
    this.timeline.sample(tr, time, this.history);
    this.noseAt(tr, time, this.history, this.axis);
    const c = this.axis.dot(this.dir);
    const r = 1 / Math.sqrt((c / 0.92) ** 2 + (1 - c * c) / 0.17 ** 2);
    return out.copy(this.axis).multiplyScalar(0.11).addScaledVector(this.dir, -r);
  }

  // Reset only the barrels we actually lit. A seek past the entire shot,
  // including when the ship disappears, must leave no residual emission.
  clearCharges() {
    for (const coils of this.charged) {
      coils.drive.setScalar(0);
      coils.after?.set(0, 0);
    }
    this.charged.length = 0;
  }

  /**
   * One recorded shot, from the first coil lighting up to the last thread
   * of ionised gas: finds the bore, then Discharge.js draws it.
   */
  muzzle(m, age) {
    const cls = m.cls ?? (m.spinal ? 2 : 0), look = MUZZLE_LOOK[cls] || MUZZLE_LOOK[0];
    if (age < -look.charge || age > muzzleEnd[cls]) return;
    const ship = this.manager.ships.get(m.ship);
    if (!ship?.visible || (age < 0 && (ship.userData.dyingNow || this.manager.destroyedShips?.has(m.ship)))) return;
    const hk = this.shipK(ship);
    // Hull kits can supply an exact mount without coupling this module to a
    // particular hull revision. Otherwise the firing turret (by weapon slot)
    // or the spinal mount, at the same muzzle the round is lifted from.
    const mounts = ship.userData.weaponMounts;
    const mount = mounts?.[m.data.weapon_slot];
    let bore = 0;
    if (mount?.getWorldPosition) {
      mount.getWorldPosition(this.a); mount.getWorldQuaternion(this.q);
      this.dir.copy(Z).applyQuaternion(this.q);
    } else {
      const mz = this.shotMuzzle(m, ship);
      this.a.copy(mz.pos).multiplyScalar(hk).applyQuaternion(ship.quaternion).add(ship.position);
      this.dir.copy(mz.dir).applyQuaternion(ship.quaternion);
      // Let the turret finish slewing during buildup. Only hold the launch
      // bearing through the final glint and the discharge.
      const rig = mz.rig;
      if (rig?.yaw && rig.pitch && age >= -look.ionize && age <= MUZZLE_LIFE) {
        rig.yawAngle = mz.yaw; rig.pitchAngle = mz.pitch;
        rig.yaw.rotation.y = mz.yaw; rig.pitch.rotation.x = -mz.pitch;
      }
      const barrel = rig?.barrels?.[m.barrel];
      const coils = rig ? barrel?.userData.coils : ship.userData.spinalCoils;
      // The next shot's charge owns a barrel that is still warm from the last.
      if (coils && !(age >= 0 && this.charged.includes(coils) && coils.drive.lengthSq() > 0)) {
        bore = coils.radius;
        if (age < 0) {
          // Follow the displayed metal, including a previous round's
          // recoil. The flash and slug still use the recorded launch ray.
          if (barrel) {
            barrel.localToWorld(this.a.set(0, 0, TURRET_MUZZLE_Z * rig.s));
            this.dir.copy(Z).transformDirection(barrel.matrixWorld);
          } else if (ship.userData.spinalGun) {
            const gun = ship.userData.spinalGun;
            gun.localToWorld(this.a.copy(ship.userData.spinalMuzzle));
            this.dir.copy(Z).transformDirection(gun.matrixWorld);
          } else this.dir.copy(Z).applyQuaternion(ship.quaternion);
        }
        drawCharge(this, coils, this.a, this.dir, age, cls, hk, m.seed);
      }
    }
    if (age >= -look.ionize) drawDischarge(this, m, ship, this.a, this.dir, age, cls, hk, bore);
  }

  /**
   * Drive plume wash (recorded plume_wash) where the jet meets the victim:
   * a bright impingement glow on the plating that faces the emitter and a
   * spray of ablated material streaming on downstream past the hull, both
   * scaled by the recorded heat rate. Seeded births on a fixed cadence, so
   * a paused or scrubbed frame shows the same spray.
   */
  plumeWash(time) {
    const ships = this.manager.damageFX?.timeline?.ships;
    if (!ships) return;
    for (const [id, sd] of ships) {
      if (!sd.washes || !sd.washes.length) continue;
      const w = washAt(sd, time, this.wash || (this.wash = {}));
      if (!(w.rate > 0)) continue;
      const vic = this.manager.ships.get(id), em = this.manager.ships.get(w.jet);
      const size = vic?.userData.drawn || vic?.userData.size;   // the washed hull as drawn (scene km)
      if (!vic?.visible || !em?.visible || !size) continue;
      this.t1.subVectors(em.position, vic.position);
      const dist = this.t1.length();
      if (dist < 1e-6) continue;
      this.t1.divideScalar(dist);                       // toward the emitter
      this.axis.set(0, 0, 1).applyQuaternion(vic.quaternion);
      const c = this.t1.dot(this.axis);
      const R = 1 / Math.sqrt((c / (size.length * 0.5)) ** 2 + (1 - c * c) / (size.width * 0.5) ** 2);
      this.a.copy(vic.position).addScaledVector(this.t1, R * 0.92);
      const k = Math.min(1.6, Math.sqrt(w.rate / 16));
      const seed = seedFor(id);
      const flick = 0.88 + 0.12 * Math.sin(time * 23 + seed * 40);
      // stagnation glow: hot gas piling up against the plating
      this.flashes.add(this.a, this.t1, size.width * (0.55 + 0.4 * k), 0.75 * k * w.heat * flick, FLASH.GLOW, seed);
      this.flashes.add(this.a, this.t1, size.width * 0.3, 1.1 * k * w.heat * flick, 1, seed);
      // ablated plating carried on down the jet, past the hull
      this.t2.copy(this.t1).negate();
      this.s1.set(0, 0, 0);
      const cadence = 0.11, tick = Math.floor(time / cadence);
      for (let j = 0; j < 7; j++) {
        const age = time - (tick - j) * cadence;
        this.sparks(this.a, this.t2, this.s1, age, 0.75, size.width * 2.2 * (0.5 + 0.5 * k), seed + (tick - j) * 0.0137, 5, 0.85 * Math.min(1, k), 2.4);
      }
    }
  }

  /** Offer a muzzle flash for one of the frame's light pops (strongest win). */
  offerPop(pos, w, reach, k = 1) {
    if (w <= 0.02 || !this.manager.tryPointLight) return;
    // Lights fall off by the inverse square: only flashes near the camera's
    // subject are worth one of the two pool lights
    if (pos.distanceTo(this.focus) > Math.max(60 * k, this.viewDist * 1.5)) return;
    let slot = null;
    for (let i = 0; i < this.pops.length; i++) {
      const p = this.pops[i];
      if (w > p.w && (!slot || p.w < slot.w)) slot = p;
    }
    if (!slot) return;
    // (reach and - inverse square - intensity at the hull's draw scale k)
    slot.w = w; slot.reach = reach * k; slot.k2 = k * k; slot.pos.copy(pos);
  }

  /** Drive the pool lights behind the frame's strongest muzzle flashes. */
  popLights() {
    const mgr = this.manager;
    for (let i = 0; i < this.pops.length; i++) {
      const p = this.pops[i];
      if (p.w <= 0) {
        if (p.light) { mgr.freePointLight(p.light); p.light = null; }
        continue;
      }
      if (!p.light) p.light = mgr.tryPointLight?.(0xbfe2ff, 0, p.reach, 2) || null;
      if (!p.light) continue;
      p.light.position.copy(p.pos);
      p.light.distance = p.reach;
      p.light.intensity = p.w * (p.k2 ?? 1);
    }
  }

  releasePops() {
    for (const p of this.pops || []) {
      if (p.light) this.manager.freePointLight?.(p.light);
      p.light = null; p.w = 0;
    }
  }

  /** Hull-local muzzle for a shot_fired moment (cached on the moment). */
  shotMuzzle(m, ship) {
    if (m.muzzleLocal && m.muzzleShip === ship) return m.muzzleLocal;
    const tr = m.track;
    const track = this.timeline.ships.get(m.ship);
    let mz = tr?.shot && track ? (tr.muzzle || (tr.muzzle = this.slugMuzzle(tr, ship, track))) : null;
    if (!mz) {
      // No recorded round: aim at the target's recorded position instead.
      this.aim.copy(Z);
      const target = this.timeline.ships.get(m.data.target_id);
      if (target && track && sampleTrack(target, m.time, this.shipSample) && sampleTrack(track, m.time, this.liftSample)) {
        this.aim.fromArray(this.shipSample.pos).sub(this.s2.fromArray(this.liftSample.pos));
        this.hullQuaternion(this.liftSample.fwd, this.q2, this.liftSample.up).invert();
        this.aim.applyQuaternion(this.q2);
        if (this.aim.lengthSq() < 1e-10) this.aim.copy(Z); else this.aim.normalize();
      }
      mz = this.localMuzzle(ship, { slot: m.data.weapon_slot, index: m.slot, spinal: m.spinal, barrel: m.barrel }, this.aim,
        { pos: new THREE.Vector3(), dir: new THREE.Vector3() });
    }
    m.muzzleLocal = mz;
    m.muzzleShip = ship;
    return mz;
  }

  moment(m, time) {
    const age = time - m.time;
    if (m.kind === 'muzzle') { this.muzzle(m, age); return; }
    if (m.kind === 'ignition' && m.track.launch?.state && age > -CELL_LEAD_S && age < FROST_S) {
      this.dir.copy(Z);
      drawCell(this, m, age);
    } else if (age >= (m.kind === 'burst' || m.kind === 'breakup' ? BURST_S : IMPACT_LIFE) && m.kind !== 'retarget') return;
    if (age < 0) return;
    if (m.kind === 'retarget') {
      const target = this.manager.ships.get(m.target);
      if (m.track.visible && target?.visible) {
        const fade = Math.max(0, 1 - age / 4);
        this.ribbons.add(m.track.position, target.position, 0.025, fade * 0.5, 5, m.seed);
      }
      return;
    }
    if (m.kind === 'hit' && m.track.impact) this.surfaceImpact(m.track);
    // The ignition flash stays on the moving bell during its brief life.
    // Its displayed velocity can be much larger than its recorded velocity
    // while the round is pulling away from a magnified rack.
    const poseTime = m.kind === 'lightoff' ? Math.min(time, m.track.end) : m.time;
    this.timeline.sample(m.track, poseTime, this.sample);
    this.point(this.a, this.sample);
    if (m.track.lift) this.torpPoint(m.track, poseTime, this.a, this.sample); else this.muzzleLift(m.track, poseTime, this.a);
    if (m.track.thrusters) this.noseAt(m.track, poseTime, this.sample, this.dir); else this.direction(this.sample);
    if (m.kind === 'lightoff') { this.lightoff(m, age); return; }
    this.vel.fromArray(this.sample.vel).multiplyScalar(SCALE);
    if (m.kind === 'dud') { this.dud(m, age); return; }
    let mark = null;
    if (m.kind === 'hit') {
      if (m.position) this.a.fromArray(m.position).multiplyScalar(SCALE);
      const target = this.manager.ships.get(m.target);
      const targetTrack = this.timeline.ships.get(m.target);
      // The crater DamageFX resolved for this round: flash, persistent
      // blast, spall and scar all sit on the same spot of the drawn hull
      mark = this.manager.damageFX?.surfaceFor?.(m.track.id, this.e, this.u) || null;
      if (target && targetTrack) {
        sampleTrack(targetTrack, m.time, this.shipSample);
        // Approach in the target's frame: fleet drift must not swing a
        // head-on hit round to the flank (absolute velocity if ~co-moving).
        this.c.fromArray(this.sample.vel).sub(this.d.fromArray(this.shipSample.vel));
        if (this.c.lengthSq() > 1) this.dir.copy(this.c).normalize();
        this.vel.fromArray(this.shipSample.vel).multiplyScalar(SCALE);
        if (!mark) {
          // No mark for this round: project onto the incoming surface of
          // the target as it is drawn (an ellipsoid of its drawn size).
          this.point(this.b, this.shipSample);
          this.axis.fromArray(this.shipSample.fwd).normalize();
          const axial = Math.abs(this.dir.dot(this.axis));
          const drawn = target.userData.drawn || target.userData.size;
          const radius = 1 / Math.sqrt((axial / (drawn.length * 0.5)) ** 2
            + (1 - axial * axial) / (drawn.width * 0.5) ** 2);
          this.a.copy(this.b).addScaledVector(this.dir, -radius);
        }
      }
      this.travel.copy(this.dir);
      if (mark) { this.a.copy(this.e); this.dir.copy(this.u); } else this.dir.negate();
    }
    // Advect the flash with the struck hull / intercepted round.
    this.a.addScaledVector(this.vel, age);
    const k = m.kind, life = 1 - age / IMPACT_LIFE;
    // Sizes below are kit units: drawn at the struck hull's scale for a
    // hit, else at the round's own (render/Scale.js)
    const struck = k === 'hit' ? this.manager.ships.get(m.target) : null;
    const mk = struck ? this.shipK(struck) : this.freeK(this.a);
    this.axis.set(0, 0, 0); // centre already advected; sparks get no base velocity
    if (k === 'ignition' && m.track.launch?.state) { this.release(m, age); return; }
    if (k === 'ignition' || k === 'burnout') {
      // Older recordings use a brief fleet-scale ignition / burnout cue.
      const px = this.pixelAt(this.a);
      const marker = bellMarker(mk, px);
      if (k === 'ignition') {
        // Launch: at the (lifted) tube exit so the hull does not hide it.
        this.flashes.add(this.a, this.dir, 3 * px, 1.6 * Math.exp(-age * 6) * life * marker, 1, m.seed);
        return;
      }
      this.a.addScaledVector(this.dir, (ENGINE.pivot - ENGINE.bell) * mk);
      const stutter = 0.55 + 0.45 * Math.sin(age * 70 + m.seed * 9);
      this.flashes.add(this.a, this.dir, 3 * px, 1.3 * Math.exp(-age * 7) * life * stutter * marker, 1, m.seed);
      return;
    }
    if (k === 'burst') { drawBurst(this, m, age, this.a, mk, this.pixelAt(this.a)); return; }
    if (k === 'breakup') {
      if (!m.track.visible) return;
      // Puff and shards keep the course the whole round had
      const tk = m.track.drawScale;
      this.b.copy(m.track.position).addScaledVector(m.track.body.broken.fling, (BREAK.whole - BREAK.front) * age * tk);
      BREAKUP_PUFF.seed = m.seed;
      drawBurst(this, BREAKUP_PUFF, age, this.b, tk, this.pixelAt(this.b));
      return;
    }
    if (k === 'burnt') {
      if (!m.track.visible) return;
      const tk = m.track.drawScale, at = this.b.copy(m.track.position);
      if (m.track.body) at.addScaledVector(m.track.shift, tk);
      this.timeline.sample(m.track, time, this.sample);
      this.noseAt(m.track, time, this.sample, this.dir);
      this.bodyRotation(m.track, time, this.dir);
      drawSpray(this, m, age, at, this.axis, tk);
      return;
    }
    if (k === 'seeker') {
      // Seeker burned out. What breaks then is recorded and drawn on the round
      // itself (TorpedoFaults.js); older recordings show an arc ring around it.
      if (m.track.body) return;
      this.flashes.add(this.a, this.dir, (0.35 + age * 2.2) * mk, 1.6 * life * life, 0, m.seed);
      this.flashes.add(this.a, this.dir, 0.3 * mk, 1.4 * Math.exp(-age * 12) * life, 1, m.seed);
      this.sparks(this.a, this.dir, this.axis, age, IMPACT_LIFE, 0.5 * mk, m.seed, 14, 1);
      return;
    }
    const energy = mark?.energy ?? (Number.isFinite(m.energy) ? m.energy : 1);
    let scale = (k === 'hit' ? Math.min(2.1, 0.5 + Math.pow(Math.max(0, energy), 0.3) * 0.3) : 0.9) * mk;
    const flash = Math.exp(-age * 9) * life;
    if (k !== 'hit') {
      // Interception: a small sharp pop - a white pinpoint, a thin ring
      // snapping outward and a few fast fragments - nothing like the warm,
      // sustained strike of a round on armour
      this.flashes.add(this.a, this.dir, scale * (0.35 + age * 1.6), flash * 1.6, 2, m.seed);
      this.flashes.add(this.a, this.dir, scale * 0.28, 3.0 * Math.exp(-age * 34), 1, m.seed);
      this.flashes.add(this.a, this.dir, scale * (0.2 + age * 6.5), 1.5 * life * life * life, 0, m.seed);
      this.sparks(this.a, this.dir, this.axis, age, IMPACT_LIFE, scale * 1.5, m.seed, 16, 1);
      return;
    }
    // Hull hit: sized to the struck hull (a stopped penetrator must not
    // swallow a corvette), but never under a few pixels so a hit still
    // reads as a star at fleet range.
    const W = (struck?.userData.drawn || struck?.userData.size)?.width ?? 2 * mk;
    const gain = mark?.impactGain ?? 1;
    scale = Math.min(scale * gain, W * (m.track.lift ? 0.7 : 0.55));
    const px = this.pixelAt(this.a);
    this.flashes.add(this.a, this.dir, Math.max(scale * (0.55 + age * 2.5), px * 4.5 * life), flash * 2.2 * gain, 2, m.seed);
    this.flashes.add(this.a, this.dir, Math.max(scale * 0.3, px * 1.5), 2.5 * gain * Math.exp(-age * 30), 1, m.seed);
    if (mark?.penetrated) {
      // Through the armour: a white-hot spall jet straight back out of the hole
      this.flashes.add(this.a, this.dir, scale * 0.45, 3.2 * gain * Math.exp(-age * 14) * life, 1, m.seed + 0.5);
      this.sparks(this.a, this.dir, this.axis, age, IMPACT_LIFE, scale * 1.3, m.seed, 34, 1, 3.2);
    } else if (mark?.strike === 'graze') {
      // Skid: the spray fans along the plating in the round's direction of travel
      this.skid.copy(this.travel).addScaledVector(this.dir, -this.travel.dot(this.dir));
      if (this.skid.lengthSq() < 1e-6) this.skid.copy(this.dir); else this.skid.normalize().addScaledVector(this.dir, 0.25);
      this.sparks(this.a, this.skid, this.axis, age, IMPACT_LIFE, scale, m.seed, 28, 1, 2.6);
    } else {
      this.sparks(this.a, this.dir, this.axis, age, IMPACT_LIFE, scale, m.seed, 28, 1);
    }
  }

  /**
   * Launch of a sequence round: gas and frost out of its cell or rail
   * (LaunchFX.drawRelease). Seen from fleet range, where the hull is a few
   * pixels, it is one short glint (the salvo cue).
   * this.a / this.dir: the round at the launch moment.
   */
  release(m, age) {
    const ship = this.manager.ships.get(m.track.launch.ship);
    const hullPx = ship ? (ship.userData.drawn?.length ?? 0) / this.pixelAt(ship.position) : 0;
    const near = THREE.MathUtils.smoothstep(hullPx, 30, 90);
    if (near < 1 && age < IMPACT_LIFE) {
      const f = 1 - age / IMPACT_LIFE;
      this.flashes.add(this.a, this.dir, (0.7 + age * 2) * this.freeK(this.a), 1.5 * f * f * (1 - near), FLASH.GLINT, GLINT_TINT.plasma);
    }
    if (near > 0) drawRelease(this, m, age, this.dir);
  }

  /**
   * Light-off. Close by, LaunchFX.drawIgnition; far off, a blink. Nearby
   * racks catch the light through one of the pooled lights.
   */
  lightoff(m, age) {
    const tr = m.track;
    const tk = this.torpK(tr, m.time + age, this.a);
    const life = 1 - age / IMPACT_LIFE;
    if (Math.abs(tr.bellTime - (m.time + age)) < 1e-6) {
      this.b.copy(tr.nozzle);
      this.t1.copy(tr.exhaust);
    } else {
      this.b.copy(this.a).addScaledVector(this.dir, (ENGINE.pivot - ENGINE.bell) * tk);
      this.t1.copy(this.dir).negate();
    }
    const px = this.pixelAt(this.b);
    const marker = bellMarker(tk, px);
    if (marker > 0) this.flashes.add(this.b, this.t1, px * 5, 2.0 * Math.exp(-age * 9) * life * marker, FLASH.GLINT, GLINT_TINT.plasma);
    drawIgnition(this, tr, this.b, this.t1, tk, age, THREE.MathUtils.smoothstep(1.8 * tk / px, 5, 16) * life);
    const gap = tr.ignition?.gapM;
    const ship = this.manager.ships.get(tr.launch?.ship);
    if (ship?.visible && Number.isFinite(gap)) {
      const near = Math.max(0, Math.min(1, (260 - gap) / 200));
      const kt = trueK(ship.userData.shipType), ks = this.shipK(ship);
      if (near > 0 && kt > 0) this.offerPop(this.b, 46 * near * Math.exp(-age * 7), 3 * Math.max(gap, 40) / 1000 / kt, ks);
    }
  }

  /**
   * A torpedo that failed its hit roll inside the drawn hull leaves a
   * spark streak where it skimmed the plating. Misses that cleared the
   * drawn hull show nothing here.
   */
  dud(m, age) {
    const target = this.manager.ships.get(m.target);
    const tt = this.timeline.ships.get(m.target);
    if (!target?.userData.size || !tt || !sampleTrack(tt, m.time, this.shipSample)) return;
    // the hull as drawn (scene km): a pass inside it skims its plating
    const drawn = target.userData.drawn || target.userData.size;
    const L = drawn.length, W = drawn.width;
    this.point(this.b, this.shipSample);
    this.travel.fromArray(this.sample.vel).sub(this.d.fromArray(this.shipSample.vel));
    if (this.travel.lengthSq() < 1) this.travel.copy(this.dir); else this.travel.normalize();
    // radial direction from the hull axis toward the round, square to its travel
    const along = this.c.subVectors(this.a, this.b).dot(this.travel);
    this.u.copy(this.c).addScaledVector(this.travel, -along);
    if (this.u.lengthSq() < 1e-8) this.u.set(0, 1, 0).cross(this.travel);
    if (this.u.lengthSq() < 1e-8) this.u.set(1, 0, 0);
    this.u.normalize();
    this.axis.fromArray(this.shipSample.fwd).normalize();
    const c = Math.abs(this.u.dot(this.axis));
    const R = 1 / Math.sqrt((c / (L * 0.5)) ** 2 + (1 - c * c) / (W * 0.5) ** 2);
    if (!dudSkims(m, R)) return;   // scene units are km: R compares with the recorded CPA
    this.vel.fromArray(this.shipSample.vel).multiplyScalar(SCALE);
    // The skid sits on the drawn plating facing the pass: cast in from
    // outside along -u onto the hull kit (DamageFX), lifted a hair so the
    // flash is never buried in the mesh; else on the hull's ellipse.
    this.c.copy(target.position).addScaledVector(this.u, L + W);
    this.d.copy(this.u).negate();
    if (this.manager.damageFX?.hullSurface?.(m.target, this.c, this.d, this.a, this.e)) {
      this.a.addScaledVector(this.u, W * 0.04);
    } else {
      this.a.copy(this.b).addScaledVector(this.u, R).addScaledVector(this.vel, age);
    }
    this.skid.copy(this.travel).addScaledVector(this.u, 0.2).normalize();
    const life = 1 - age / IMPACT_LIFE, px = this.pixelAt(this.a);
    this.flashes.add(this.a, this.u, Math.max(W * 0.25 * (1 + age * 2), px * 3 * life), 1.6 * Math.exp(-age * 10) * life, 2, m.seed);
    this.axis.set(0, 0, 0);
    this.sparks(this.a, this.skid, this.axis, age, IMPACT_LIFE, W * 0.3, m.seed, 22, 0.9, 3.0);
  }

  sparks(origin, normal, velocity, age, life, scale, seed, count, intensity, bias = 1.1, kind = RIBBON.SPARK) {
    for (let i = 0; i < count; i++) {
      const lifetime = life * (0.55 + random(seed, i * 5) * 0.45);
      if (age >= lifetime) continue;
      const z = random(seed, i * 5 + 1) * 2 - 1, phi = random(seed, i * 5 + 2) * Math.PI * 2;
      const r = Math.sqrt(1 - z * z);
      this.spark.set(r * Math.cos(phi), r * Math.sin(phi), z).addScaledVector(normal, bias).normalize();
      const speed = (1.5 + random(seed, i * 5 + 3) * 8) * scale;
      this.spark.multiplyScalar(speed);
      // (nothing slows it down out here)
      this.sparkEnd.copy(origin).addScaledVector(velocity, age).addScaledVector(this.spark, age);
      this.spark.multiplyScalar(-Math.min(age, kind === RIBBON.FROST ? 0.05 : 0.035)).add(this.sparkEnd);
      this.ribbons.add(this.sparkEnd, this.spark, (kind === RIBBON.FROST ? 0.007 : 0.009) * scale, Math.pow(1 - age / lifetime, 1.5) * intensity, kind, seed, age / lifetime, age / lifetime);
    }
  }

  clear() {
    this.clearCharges();
    this.releasePops();
    this.trace = null; this.timeline = null;
    this.events = null; this.slugs = null; this.torpedoes = null; this.beams = null;
    this.ribbons.begin(0); this.ribbons.end();
    this.plumes.begin(0); this.plumes.end();
    this.flashes.begin(0); this.flashes.end(); this.markers.begin(0); this.markers.end();
    this.bodies.begin(); this.bodies.end();
  }
  dispose() { this.offTier?.(); this.clear(); this.ribbons.dispose(); this.plumes.dispose(); this.flashes.dispose(); this.markers.dispose(); this.bodies.dispose(); }
}

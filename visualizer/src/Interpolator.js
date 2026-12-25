import { validUp, interpAttitude } from './HullFrame.js';
import { puffThrottle } from './render/GunKick.js';
/**
 * Interpolator - Smoothly interpolates between 1Hz simulation frames
 */
export class Interpolator {
  /**
   * Linear interpolation between two values
   */
  static lerp(a, b, t) {
    return a + (b - a) * t;
  }

  /**
   * Linear interpolation for 3D vectors (arrays)
   */
  static lerpVec3(a, b, t) {
    return [
      this.lerp(a[0], b[0], t),
      this.lerp(a[1], b[1], t),
      this.lerp(a[2], b[2], t)
    ];
  }

  /**
   * Cubic Hermite for positions sampled with velocities (h = sample spacing
   * in seconds): C1-continuous across 1 Hz frames, so evasion jinks read as
   * smooth arcs instead of 1 s polyline kinks
   */
  static hermiteVec3(p0, v0, p1, v1, h, t, out = []) {
    const t2 = t * t, t3 = t2 * t;
    const a = 2 * t3 - 3 * t2 + 1, b = (t3 - 2 * t2 + t) * h;
    const c = 3 * t2 - 2 * t3, d = (t3 - t2) * h;
    for (let k = 0; k < 3; k++) out[k] = a * p0[k] + b * v0[k] + c * p1[k] + d * v1[k];
    return out;
  }

  /**
   * Spherical linear interpolation for direction vectors
   * Used for orientation to avoid flipping
   */
  static slerpVec3(a, b, t) {
    // Normalize inputs
    const aMag = Math.sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]);
    const bMag = Math.sqrt(b[0]*b[0] + b[1]*b[1] + b[2]*b[2]);

    if (aMag === 0 || bMag === 0) return a;

    const aNorm = [a[0]/aMag, a[1]/aMag, a[2]/aMag];
    const bNorm = [b[0]/bMag, b[1]/bMag, b[2]/bMag];

    // Dot product
    let dot = aNorm[0]*bNorm[0] + aNorm[1]*bNorm[1] + aNorm[2]*bNorm[2];
    dot = Math.max(-1, Math.min(1, dot)); // Clamp

    // If very close, just lerp
    if (dot > 0.9995) {
      return this.lerpVec3(aNorm, bNorm, t);
    }

    const theta = Math.acos(dot);
    const sinTheta = Math.sin(theta);

    const s0 = Math.sin((1 - t) * theta) / sinTheta;
    const s1 = Math.sin(t * theta) / sinTheta;

    return [
      s0 * aNorm[0] + s1 * bNorm[0],
      s0 * aNorm[1] + s1 * bNorm[1],
      s0 * aNorm[2] + s1 * bNorm[2]
    ];
  }

  /**
   * Interpolate ship states between two frames
   * @param {Object} frame0 - Earlier frame
   * @param {Object} frame1 - Later frame
   * @param {number} alpha - Interpolation factor (0-1)
   * @returns {Object} Interpolated ship states
   */
  static interpolateShips(frame0, frame1, alpha) {
    const result = {};
    // Some recordings begin at the end of the first tick. Back up from
    // that sample at its velocity; a Hermite cubic is only for its interval.
    const before = Math.min(0, alpha) * (frame1.t - frame0.t);
    alpha = Math.max(0, alpha);

    if (!frame0.ships || !frame1.ships) return result;

    for (const [shipId, state0] of Object.entries(frame0.ships)) {
      const state1 = frame1.ships[shipId];
      if (!state1) continue;

      // Discrete state changes take effect at their frame timestamp, not
      // during the preceding interpolation interval.
      const current = alpha < 1 ? state0 : state1;
      if (current.destroyed) {
        result[shipId] = {
          ...current, position: current.pos, velocity: current.vel,
          forward: current.fwd, up: validUp(current.up), interpolated: true
        };
        continue;
      }

      // Slerp nose and roll together. When a frame omits roll (often the
      // opening frame), use the adjacent dorsal axis on that frame too.
      let forward, up = null;
      const up0 = validUp(state0.up), up1 = validUp(state1.up);
      if ((up0 || up1) && state0.fwd && state1.fwd) {
        forward = [0, 0, 1]; up = [0, 1, 0];
        interpAttitude(state0.fwd, up0 || up1, state1.fwd, up1 || up0, alpha, forward, up);
      } else {
        forward = this.slerpVec3(state0.fwd, state1.fwd, alpha);
      }
      result[shipId] = {
        position: before < 0 ? state0.pos.map((p, k) => p + before * (state0.vel?.[k] ?? 0))
          : frame1.t - frame0.t > 0 && state0.vel && state1.vel
          ? this.hermiteVec3(state0.pos, state0.vel, state1.pos, state1.vel, frame1.t - frame0.t, alpha)
          : this.lerpVec3(state0.pos, state1.pos, alpha),
        velocity: this.lerpVec3(state0.vel, state1.vel, alpha),
        forward,
        up,
        // recorded turret aims (weapon-arcs engine): both frames' lists and
        // the blend, slerped per mount by render/TurretArcs.turAim
        tur: Array.isArray(state0.tur) || Array.isArray(state1.tur)
          ? { a: state0.tur || state1.tur, b: state1.tur || state0.tur, f: alpha } : null,
        thrust: this.lerp(state0.thrust || 0, state1.thrust || 0, alpha),
        // throttle slope over this interval (1/s)
        thrustRate: frame1.t - frame0.t > 0 ? ((state1.thrust || 0) - (state0.thrust || 0)) / (frame1.t - frame0.t) : 0,
        // The throttle the engine PRODUCED at this instant: a frame's thrust
        // is the throttle of the tick that ends on it, so it holds over
        // (t0, t1] and steps at t0 - the plume (render/Torch.js, DriveJet.js)
        // lights and cuts in one frame instead of fading over a second.
        // throttleFrom / throttleAge: the step this interval opened with.
        throttle: alpha > 0 ? (state1.thrust || 0) : (state0.thrust || 0),
        throttleFrom: state0.thrust || 0,
        throttleAge: alpha > 0 ? alpha * (frame1.t - frame0.t) : 0,
        // --trace recordings: turn rate (world rad/s). The recorder stamps
        // each interval's rate on the frame that ends it; blending the two
        // keeps it continuous across frames (a jinking ship reverses it)
        omega: Array.isArray(state1.omega)
          ? (Array.isArray(state0.omega) ? this.lerpVec3(state0.omega, state1.omega, alpha) : state1.omega) : null,
        hull: this.lerp(state0.hull ?? 100, state1.hull ?? 100, alpha),
        maneuver: state0.maneuver || 'MAINTAIN',
        destroyed: current.destroyed,
        dying: current.dying || false,
        name: state1.name || shipId,
        interpolated: true
      };
      // ... except that a puff against a gun's kick burns only part of its tick
      puffThrottle(state0, state1, frame0.t, frame1.t, frame0.t + alpha * (frame1.t - frame0.t), result[shipId]);
    }

    return result;
  }

  /**
   * Interpolate projectile states between frames
   * Handles spawning and despawning
   * @param {Array} proj0 - Projectiles in earlier frame
   * @param {Array} proj1 - Projectiles in later frame
   * @param {number} alpha - Interpolation factor
   * @returns {Array} Interpolated projectiles
   */
  static interpolateProjectiles(proj0, proj1, alpha) {
    const result = [];
    const proj0Map = new Map((proj0 || []).map(p => [p.id, p]));
    const proj1Map = new Map((proj1 || []).map(p => [p.id, p]));

    // All projectiles that exist in frame1
    for (const [id, p1] of proj1Map) {
      const p0 = proj0Map.get(id);

      if (p0) {
        // Projectile exists in both frames - interpolate
        result.push({
          id: id,
          position: this.lerpVec3(p0.pos, p1.pos, alpha),
          velocity: p1.vel,
          mass: p1.mass_kg,
          source: p1.source,
          target: p1.target,
          pdEngaged: p1.pd_engaged,
          pdDamage: p1.pd_damage_kg,
          isNew: false
        });
      } else {
        // New projectile - spawn at current position
        result.push({
          id: id,
          position: p1.pos,
          velocity: p1.vel,
          mass: p1.mass_kg,
          source: p1.source,
          target: p1.target,
          pdEngaged: p1.pd_engaged,
          pdDamage: p1.pd_damage_kg,
          isNew: true
        });
      }
    }

    return result;
  }

  /**
   * Interpolate torpedo states between frames
   * Torpedoes carry guidance state the viewer renders: remaining delta-v
   * (thrust plume), accumulated PD heat (seeker stress), disabled flag.
   * @param {Array} torp0 - Torpedoes in earlier frame
   * @param {Array} torp1 - Torpedoes in later frame
   * @param {number} alpha - Interpolation factor
   * @returns {Array} Interpolated torpedoes
   */
  static interpolateTorpedoes(torp0, torp1, alpha) {
    const result = [];
    const t0Map = new Map((torp0 || []).map(t => [t.id, t]));

    for (const t1 of (torp1 || [])) {
      const t0 = t0Map.get(t1.id);
      const dv0 = t0 ? (t0.dv_remaining ?? 0) : (t1.dv_remaining ?? 0);
      const dv1 = t1.dv_remaining ?? 0;

      result.push({
        id: t1.id,
        position: t0 ? this.lerpVec3(t0.pos, t1.pos, alpha) : t1.pos,
        velocity: t1.vel,
        source: t1.source,
        target: t1.target,
        dvRemaining: this.lerp(dv0, dv1, alpha),
        pdHeat: this.lerp(t0 ? (t0.pd_heat_j || 0) : (t1.pd_heat_j || 0), t1.pd_heat_j || 0, alpha),
        disabled: !!t1.disabled,
        // Burning fuel between these frames -> render the exhaust plume
        thrusting: !t1.disabled && (dv0 - dv1) > 0.005,
        isNew: !t0
      });
    }

    return result;
  }

  /**
   * Get fully interpolated state at a given time
   * @param {Object} frameData - Result from BattleLoader.getFrameAt()
   * @param {Object} loader - BattleLoader instance for extrapolation (optional)
   * @returns {Object} Interpolated state
   */
  static getInterpolatedState(frameData, loader = null) {
    if (!frameData) return { ships: {}, projectiles: [], torpedoes: [] };

    const { frame0, frame1, alpha } = frameData;
    const time = this.lerp(frame0.t, frame1.t, alpha);

    // Get interpolated projectiles from sim_trace
    let projectiles = this.interpolateProjectiles(frame0.projectiles, frame1.projectiles, alpha);

    // Add extrapolated projectiles (those heading to impact but no longer in trace)
    if (loader) {
      const extrapolated = loader.getExtrapolatedProjectiles(time);
      for (const ep of extrapolated) {
        // Only add if not already in the projectiles list
        if (!projectiles.find(p => p.id === ep.id)) {
          projectiles.push({
            id: ep.id,
            position: ep.pos,
            velocity: ep.vel,
            mass: ep.mass_kg,
            source: ep.source,
            target: ep.target,
            pdEngaged: false,
            pdDamage: 0,
            isNew: false,
            extrapolated: true
          });
        }
      }
    }

    // Torpedoes from sim_trace, plus extrapolated ones flying their last
    // second toward an impact/miss that happens between trace frames
    let torpedoes = this.interpolateTorpedoes(frame0.torpedoes, frame1.torpedoes, alpha);
    if (loader) {
      const extrapolated = loader.getExtrapolatedTorpedoes(time);
      for (const et of extrapolated) {
        if (!torpedoes.find(t => t.id === et.id)) {
          torpedoes.push(et);
        }
      }
    }

    return {
      ships: this.interpolateShips(frame0, frame1, alpha),
      projectiles: projectiles,
      torpedoes: torpedoes,
      time: time
    };
  }
}

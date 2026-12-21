import * as THREE from 'three';
import { fireVolumeUniform, VOLUME_GLSL } from './FireVolume.js';
import { blastsAt, blastFront, BLAST_EXPAND_S } from '../DamageTimeline.js';

/**
 * The reach of a reactor detonation, drawn from the recorded `reactor_blast`
 * event (timeline.blasts): a plasma front that runs out to exactly
 * `radius_km`, blue-white cooling to violet as it tears into filaments, so a
 * spectator sees which ships and torpedoes were inside it, plus a short,
 * hotter inner sphere at the torpedo kill radius. It is the shock wave of the
 * death blast as well: fireball, ring and remnant are Explosion.js.
 *
 * Everything is a pure function of battle time: the pool is refilled from
 * the timeline every frame, so a seek shows the same shells.
 */

/** Seconds the front takes to reach the blast radius. */
export const SHELL_EXPAND_S = BLAST_EXPAND_S;
/** Seconds the bubble stays visible in all. */
export const SHELL_LIFE_S = 5.0;
/** The torpedo-kill sphere: fast out, gone quickly. */
export const KILL_EXPAND_S = 0.4;
export const KILL_LIFE_S = 1.6;
/** Peak rim radiance (scene HDR units) of the outer front / the kill sphere. */
export const SHELL_LEVEL = 0.75;
export const KILL_LEVEL = 0.45;

/**
 * Outer shell `age` seconds after the detonation: radius (same unit as
 * `radius`), level 0..1 and how far it has cooled 0..1. The radius is
 * monotonic and equals `radius` from SHELL_EXPAND_S on.
 */
export function blastShellAt(age, radius, out = {}, expand = SHELL_EXPAND_S, life = SHELL_LIFE_S) {
  out.r = 0; out.level = 0; out.cool = 0;
  if (!(age >= 0) || age >= life || !(radius > 0)) return out;
  const p = Math.min(1, age / expand);
  out.r = blastFront(age, radius, expand);
  const rise = Math.min(1, age / 0.06);
  const hold = age <= expand ? 1 : Math.exp(-(age - expand) / (0.3 * (life - expand)));
  const tail = 1 - Math.min(1, Math.max(0, (age - (life - 1)) / 1));
  out.level = rise * (age <= expand ? 1 - 0.4 * p : 0.6 * hold) * tail;
  out.cool = Math.min(1, age / (expand + 0.35 * (life - expand)));
  return out;
}

const vertexShader = /* glsl */`
  varying vec3 vNormal;
  varying vec3 vView;
  varying vec3 vLocal;
  #include <common>
  #include <logdepthbuf_pars_vertex>
  void main() {
    vLocal = normalize(position);
    vNormal = normalize(normalMatrix * normal);
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vView = -(viewMatrix * wp).xyz;
    gl_Position = projectionMatrix * viewMatrix * wp;
    #include <logdepthbuf_vertex>
  }
`;

const fragmentShader = /* glsl */`
  uniform vec3 uHot;
  uniform vec3 uCool;
  uniform float uLevel;
  uniform float uCoolK;
  uniform float uSeed;
  varying vec3 vNormal;
  varying vec3 vView;
  varying vec3 vLocal;
  #include <common>
  #include <logdepthbuf_pars_fragment>
  ${VOLUME_GLSL}
  void main() {
    #include <logdepthbuf_fragment>
    float ndv = abs(dot(normalize(vNormal), normalize(vView)));
    // Keep the true front at the recorded radius. A net of filaments lies on
    // it, from a 3D field (no seams, no poles): bright where the sheet is
    // seen edge-on, a faint web across its face, tearing open as it cools.
    vec3 a = fireVol(vLocal * 0.27 + uSeed).rgb;
    vec3 b = fireVol(vLocal * 0.71 + (a - 0.5) * 0.22 + uSeed * 3.1).rgb;
    float web = 0.62 * a.b + 0.55 * b.b;
    float tear = smoothstep(0.10 + 0.22 * uCoolK, 0.62 + 0.10 * uCoolK, web + 0.30 * (a.g - 0.5));
    float centre = 0.13 + 0.16 * a.g;
    float x = (ndv - centre) / (0.030 + 0.075 * b.g);
    float limb = exp(-x * x) * smoothstep(0.0, 0.12, ndv);
    float skin = limb * (0.04 + 1.15 * tear * tear) + 0.040 * tear * tear * tear;
    vec3 col = mix(uHot, uCool, clamp(uCoolK * 1.3 - 0.4 * tear, 0.0, 1.0)) * skin;
    gl_FragColor = vec4(col * uLevel, 1.0);
  }
`;

const ZERO = [0, 0, 0];
let _geom = null;
function shellGeometry() { return _geom || (_geom = new THREE.IcosahedronGeometry(1, 16)); }

function shellMaterial(hot, cool) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uVol: fireVolumeUniform,
      uHot: { value: new THREE.Color(...hot) },
      uCool: { value: new THREE.Color(...cool) },
      uLevel: { value: 0 },
      uCoolK: { value: 0 },
      uSeed: { value: 0 }
    },
    vertexShader, fragmentShader,
    // One layer of light. Back faces keep the front visible from within.
    transparent: true, depthWrite: false, side: THREE.BackSide,
    blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, blendEquation: THREE.AddEquation
  });
}

/** Blasts drawn at once (newest first); each uses an outer and a kill mesh. */
export const SHELL_SLOTS = 6;

export class BlastShells {
  constructor(scene) {
    this.scene = scene;
    this.group = new THREE.Group();
    this.group.userData.damageFx = true;
    this.slots = [];
    for (let i = 0; i < SHELL_SLOTS; i++) {
      const outer = new THREE.Mesh(shellGeometry(), shellMaterial([0.42, 0.95, 2.1], [0.30, 0.085, 0.75]));
      const kill = new THREE.Mesh(shellGeometry(), shellMaterial([1.3, 1.1, 1.0], [1.05, 0.16, 0.03]));
      for (const m of [outer, kill]) {
        m.visible = false; m.frustumCulled = false; m.renderOrder = 35;
        this.group.add(m);
      }
      this.slots.push({ outer, kill });
    }
    scene.add(this.group);
    this._range = { lo: 0, hi: 0 };
    this._s = {};
    this.active = 0;
  }

  /** A mesh carrying the shell program, for the load-time shader warm-up. */
  warmMesh() {
    const m = new THREE.Mesh(shellGeometry(), this.slots[0].outer.material);
    m.frustumCulled = false;
    return m;
  }

  /**
   * @param {Array} blasts  timeline.blasts (sorted by time; pos in metres)
   * @param {number} now    battle time
   * @param {number} scale  metres -> scene units (radii are km = scene units)
   */
  update(blasts, now, scale) {
    const r = blastsAt(blasts, now, SHELL_LIFE_S, this._range);
    let slot = 0;
    for (let i = r.hi - 1; i >= r.lo && slot < SHELL_SLOTS; i--, slot++) {
      const b = blasts[i], S = this.slots[slot], age = now - b.t;
      this._age = age;
      const o = blastShellAt(age, b.radius, this._s);
      this._place(S.outer, b, o, scale, SHELL_LEVEL);
      const k = blastShellAt(age, b.kill, this._s, KILL_EXPAND_S, KILL_LIFE_S);
      this._place(S.kill, b, k, scale, KILL_LEVEL);
    }
    this.active = slot;
    for (; slot < SHELL_SLOTS; slot++) {
      const S = this.slots[slot];
      S.outer.visible = false; S.kill.visible = false;
    }
  }

  _place(mesh, b, s, scale, level) {
    mesh.visible = s.level > 0.004;
    if (!mesh.visible) return;
    // coasts with the wreck (b.vel), like the fireball and the debris
    const age = this._age, v = b.vel || ZERO;
    mesh.position.set((b.pos[0] + v[0] * age) * scale, (b.pos[1] + v[1] * age) * scale, (b.pos[2] + v[2] * age) * scale);
    mesh.scale.setScalar(s.r);
    const u = mesh.material.uniforms;
    u.uLevel.value = s.level * level;
    u.uCoolK.value = s.cool;
    u.uSeed.value = b.seed % 97 / 97;
  }

  dispose() {
    this.scene.remove(this.group);
    for (const S of this.slots) { S.outer.material.dispose(); S.kill.material.dispose(); }
    this.slots = [];
  }
}

import * as THREE from 'three';
import { buildShipMaterials } from './Hulls.js';
import { HEAT_GLSL, shardTexture } from './DamageLook.js';
import { BELL_LENGTH, BELL_THROAT_AFT } from './PlumeProfile.js';
import { damagedNozzle, faultAngle } from './Torch.js';

/**
 * The metal of a hurt drive (recorded `mount_damaged`, kind engine): the
 * bells that died and those that burn rough (Torch.js damagedNozzle), torn
 * open on the side their beam spills to (faultAngle), so metal and plume tell
 * one story.
 *
 * A bell is part of the hull's merged meshes. Nothing is rebuilt when it is
 * hit: the ship's bell metal and its liner get a variant of their material
 * that knows the drive's bells and cuts, bends, burns and heats them. A ship
 * with a sound drive never compiles or pays for it.
 */

/** Most bells a drive has (a dreadnought's seven). */
const BELLS = 8;
/** A fresh tear cools with this e-folding time (battle s). */
const COOL_S = 8;

const VERTEX_PARS = /* glsl */`
  uniform vec4 uBell[${BELLS}];      // centre; how much of it is gone, 0..1; the side that is
  uniform vec4 uBellNow[${BELLS}];   // heat of the tear, light left in the bell, seed
  uniform vec3 uBellGeo;             // radius, throat plane, length (0: no bells)
  varying vec4 vBell;                // across it in radii, along it 0 throat .. 1 mouth, gone
  varying vec4 vBellHow;             // the open side; heat, light
  varying float vBellSeed;`;
const VERTEX_BEND = /* glsl */`
  vBell = vec4(0.0); vBellHow = vec4(1.0, 0.0, 0.0, 1.0); vBellSeed = 0.0;
  {
    float along = (uBellGeo.y - position.z) / max(uBellGeo.z, 1e-6);
    if (uBellGeo.z > 0.0 && along > 0.2) {
      vec4 b = vec4(0.0), now = vec4(0.0);
      float nearest = 1.0e9;
      for (int i = 0; i < ${BELLS}; i++) {
        vec2 d = position.xy - uBell[i].xy;
        float q = dot(d, d);
        if (q < nearest) { nearest = q; b = uBell[i]; now = uBellNow[i]; }
      }
      vec2 r = (position.xy - b.xy) / uBellGeo.x;
      if (b.z > 0.0 && dot(r, r) < 1.7) {
        vec2 side = vec2(cos(b.w), sin(b.w));
        float toward = dot(r, side) / max(length(r), 1e-4);
        // what is left of the lip is folded out beside the hole, and the bell is squashed across it
        float fold = 0.30 * smoothstep(0.0, 0.8, toward) - 0.16 * smoothstep(0.2, 1.0, -toward);
        transformed.xy += r * (uBellGeo.x * b.z * fold * along * along);
        vBell = vec4(r, along, b.z); vBellHow = vec4(side, now.xy); vBellSeed = now.z;
      }
    }
  }`;

const FRAGMENT_PARS = /* glsl */`
  uniform sampler2D uTorn;
  varying vec4 vBell;
  varying vec4 vBellHow;
  varying float vBellSeed;`;
const FRAGMENT_TEAR = /* glsl */`
  float bellLeft = 1.0e3;            // bell lengths to the torn edge
  vec4 bellGrain = vec4(0.5);
  if (vBell.w > 0.0) {
    vec2 r = vBell.xy / max(length(vBell.xy), 1e-4);
    // (by place, not by angle: angles crowd together in the throat and would draw petals)
    bellGrain = texture2D(uTorn, vBell.xy * 0.17 + vBell.z * vec2(0.09, -0.06) + vBellSeed);
    float open = smoothstep(mix(0.80, -0.45, vBell.w), 1.0, dot(r, vBellHow.xy));
    float line = 1.16 - vBell.w * (0.14 + 0.72 * open) - (0.10 + 0.34 * vBell.w) * (bellGrain.g - 0.2);
    bellLeft = line - vBell.z;
    // splinters have been through what still stands
    float hole = texture2D(uTorn, vBell.xy * 0.21 - vBell.z * vec2(0.09, 0.16) + 0.7 * vBellSeed).b;
    bellLeft = min(bellLeft, 0.9 * (1.04 - 0.36 * vBell.w - hole));
    if (bellLeft < 0.0) discard;
  }`;
const FRAGMENT_COLOR = /* glsl */`
  if (vBell.w > 0.0) diffuseColor.rgb *= mix(1.0, 0.16 + 0.5 * bellGrain.b, clamp(vBell.w * 1.5, 0.0, 1.0) * (0.45 + 0.55 * exp(-6.0 * bellLeft)));`;
const FRAGMENT_GLOW = /* glsl */`
  if (vBell.w > 0.0) {
    #ifdef BELL_LINER
      totalEmissiveRadiance *= vBellHow.w;
    #endif
    // only the torn rim is hot, never the inside of the bell
    float bellHot = vBellHow.z * exp(-22.0 * bellLeft) * (0.45 + 0.8 * bellGrain.a) * smoothstep(0.35, 0.7, vBell.z);
    totalEmissiveRadiance += heatRamp(bellHot) * smoothstep(0.03, 0.16, bellHot);
  }`;

/** `material` with the drive's damage in it. */
export function tornBellMaterial(material, uniforms, liner = false) {
  const m = material.clone(), hook = Object.hasOwn(material, 'onBeforeCompile') ? material.onBeforeCompile : null;
  const key = Object.hasOwn(material, 'customProgramCacheKey') ? material.customProgramCacheKey() : 'plain';
  m.defines = { ...(material.defines || {}), ...(liner ? { BELL_LINER: 1 } : {}) };   // (copy() drops them)
  m.side = THREE.DoubleSide;
  m.onBeforeCompile = (sh, renderer) => {
    hook?.call(material, sh, renderer);
    Object.assign(sh.uniforms, uniforms);
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', `#include <common>\n${VERTEX_PARS}`)
      .replace('#include <begin_vertex>', `#include <begin_vertex>${VERTEX_BEND}`);
    const heat = sh.fragmentShader.includes('vec3 heatRamp(') ? '' : HEAT_GLSL;
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', `#include <common>\n${heat}\n${FRAGMENT_PARS}`)
      .replace('#include <logdepthbuf_fragment>', `#include <logdepthbuf_fragment>\n${FRAGMENT_TEAR}`)
      .replace('#include <color_fragment>', `#include <color_fragment>\n${FRAGMENT_COLOR}`)
      .replace('#include <aomap_fragment>', `#include <aomap_fragment>\n${FRAGMENT_GLOW}`);
  };
  m.customProgramCacheKey = () => `${key}|torn-bells-v1${liner ? '-liner' : ''}`;
  return m;
}

const bellUniforms = () => ({
  uBell: { value: Array.from({ length: BELLS }, () => new THREE.Vector4(1e6, 1e6, 0, 0)) },
  uBellNow: { value: Array.from({ length: BELLS }, () => new THREE.Vector4(0, 1, 0, 0)) },
  uBellGeo: { value: new THREE.Vector3(1, 0, 0) },
  uTorn: { value: shardTexture() }
});

const _nz = { level: 1, sputter: 0 };

/**
 * How much of each bell is gone at a drive health: a dead one is torn wide
 * open, one that burns rough has lost a piece of its lip. Pure.
 */
export function bellLoss(health, i, n, seed) {
  const { level, sputter } = damagedNozzle(health, i, n, seed, _nz);
  if (level === 0) return 0.62 + 0.22 * Math.max(0, 1 - health / 60);
  return sputter > 0 ? 0.14 + 0.42 * sputter : 0;
}

/** From the ship's id: the same bells die on every load. */
export function driveSeed(id) {
  let h = 0;
  for (const c of id) h = (h * 31 + c.charCodeAt(0)) | 0;
  return Math.abs(h) % 100000;
}

/** The bells of one ship. */
export class TornBells {
  /**
   * @param {THREE.Group} group  the ship ({size, engineConfig, bellHeat, materials})
   * @param {Array} engine  the timeline's drive hits: [{t, health}], in time order
   */
  constructor(group, engine, id) {
    const ud = group.userData;
    this.group = group;
    this.engine = engine;
    this.seed = driveSeed(id);
    this.seats = ud.engineConfig?.positions || [];
    this.at = -2;            // the hit shown (index into `engine`), -1 before the first
    this.swaps = null;       // [{mesh, home, torn}] while the drive is hurt
    this.R = ud.engineConfig?.bellR || 1;
    const L = ud.size?.length || 8;
    this.throat = -L * BELL_THROAT_AFT;
    this.length = L * BELL_LENGTH;
    /** What each hit broke: {t, bell, lost, seed} for the scraps it throws (DamageFX). */
    this.hits = engine.map((e, k) => {
      const was = k ? engine[k - 1].health : 100;
      let bell = 0, most = 0;
      for (let i = 0; i < this.seats.length; i++) {
        const d = this._loss(e.health, i) - this._loss(was, i);
        if (d > most) { most = d; bell = i; }
      }
      return { t: e.t, index: k, bell, lost: most, seed: this.seed + 31 * k };
    }).filter(h => h.lost > 0);
  }

  _loss(health, i) { return health >= 100 ? 0 : bellLoss(health, i, this.seats.length, this.seed); }

  /** Where hit `h` tore its bell (hull space), and the way the pieces go. */
  place(h, out, normal) {
    const p = this.seats[h.bell], a = faultAngle(this.seats, h.bell, this.seed);
    normal.set(Math.cos(a) * 0.55, Math.sin(a) * 0.55, -0.8).normalize();
    return out.set(p.x + Math.cos(a) * this.R * 0.9, p.y + Math.sin(a) * this.R * 0.9, this.throat - this.length * 0.85);
  }

  /** Bells as they are at battle time `now`, with the drive burning at `throttle`. */
  update(now, throttle = 0) {
    const { engine } = this;
    let k = -1;
    while (k + 1 < engine.length && engine[k + 1].t <= now) k++;
    if (k !== this.at) this._show(k);
    if (!this.swaps) return;
    for (let i = 0; i < this.seats.length; i++) {
      const u = this.uniforms.uBellNow.value[i], loss = this.loss[i];
      if (!loss) continue;
      // white where it was just torn; red for as long as the beam licks it
      const fresh = 0.95 * Math.exp(-(now - this.torn[i]) / COOL_S), licked = this.lit[i] ? 0.30 + 0.38 * throttle : 0;
      u.x = Math.max(fresh, throttle > 0.015 ? licked : 0);
    }
    for (const { home, torn } of this.swaps) torn.emissiveIntensity = home.emissiveIntensity;
  }

  _show(k) {
    this.at = k;
    const n = this.seats.length;
    if (k < 0 || !n) { this._restore(); return; }
    if (!this.swaps) this._swap();
    this.loss = []; this.torn = []; this.lit = [];
    for (let i = 0; i < n; i++) {
      const loss = this._loss(this.engine[k].health, i);
      let since = k;
      while (since > 0 && this._loss(this.engine[since - 1].health, i) > loss - 0.1) since--;
      this.loss.push(loss);
      this.torn.push(this.engine[since].t);
      this.lit.push(damagedNozzle(this.engine[k].health, i, n, this.seed, _nz).level > 0);
      const p = this.seats[i];
      this.uniforms.uBell.value[i].set(p.x, p.y, loss, faultAngle(this.seats, i, this.seed));
      this.uniforms.uBellNow.value[i].set(0, this.lit[i] ? 1 : 0, (this.seed % 97) / 97 + i * 0.37, 0);
    }
  }

  _swap() {
    const ud = this.group.userData;
    this.uniforms ??= bellUniforms();
    this.uniforms.uBellGeo.value.set(this.R, this.throat, this.length);
    const metal = this.group.children.filter(o => o.name === 'hull_barrel');
    this.swaps = [...metal, ...(ud.bellHeat || [])].map((mesh) => {
      const home = mesh.material;
      return { mesh, home, torn: mesh.material = tornBellMaterial(home, this.uniforms, !metal.includes(mesh)) };
    });
  }

  _restore() {
    if (!this.swaps) return;
    for (const { mesh, home, torn } of this.swaps) {
      if (mesh.material === torn) mesh.material = home;
      torn.dispose();
    }
    this.swaps = null;
  }

  dispose() {
    this._restore();
    this.at = -2;
  }
}

/** One of each, for the shader warm-up (DamageFX): programs a drive hit would otherwise compile on impact. */
export function warmBells() {
  const g = new THREE.PlaneGeometry(1, 1);
  g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(12).fill(1), 3));
  const mats = buildShipMaterials('alpha'), uniforms = bellUniforms();
  return [new THREE.Mesh(g, tornBellMaterial(mats.barrel, uniforms)), new THREE.Mesh(g, tornBellMaterial(mats.bellHeat, uniforms, true))];
}

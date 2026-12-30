import * as THREE from 'three';
import * as BufferGeometryUtils from 'three/addons/utils/BufferGeometryUtils.js';
import {
  getRadiatorTextures, getAccentTexture, getHazardTexture, getWindowTexture, mulberry32
} from './Textures.js';
import { dressHull } from './HullDressing.js';
import { addNozzle, revolve, getLinerTexture, LINER_GLOW } from './Nozzle.js';
import { getHullTextures, getHullDetailTexture, DETAIL_REPEAT } from './HullPlates.js';
import { buildHullLights } from './HullLights.js';
import { buildMarkings, buildFloodlights, flankDetails, hullCode, LIVERY_FLOOD, GLASS_GLOW } from './HullMarkings.js';
import { TWIN_BARREL_X, TURRET_MUZZLE_Z } from './WeaponTimeline.js';
import { BARREL_SIDES, barrelTriangles, coilgunGeometry, coilgunMesh } from './Coilgun.js';
import { BELL_THROAT_AFT, BELL_LENGTH, BELL_BORE } from './PlumeProfile.js';
export { updateHullDetails } from './HullRigs.js';

/**
 * Ship hull kit.
 *
 * Every hull is assembled from parts (bevelled plating, drums, trusses,
 * pipes, greebles, turrets...) that are baked into ship-local space with
 * UVs fitted to their physical size, then merged into one mesh per
 * material. A dreadnought is ~600 parts but ~9 draw calls. The part list
 * is kept on the group so the destruction sequence can split the hull
 * back into chunks along real part boundaries.
 *
 * Local frame: nose +Z, drive -Z, dorsal +Y, port +X (SceneManager points
 * +Z down the recorded forward vector with world-up +Y). Sizes in scene km.
 *
 * Besides the merged plating a hull carries a few live parts, each one
 * draw call: coilgun turret rigs, PD ball turrets, torpedo magazines
 * (instanced rack rounds / VLS hatches + status lamps), the nav-lamp cloud
 * (HullLights), the hull-code decals and floodlight pools (HullMarkings).
 *
 * Contract with the rest of the viewer (keep when changing hulls):
 *   userData.rcsMounts    every RCS nozzle {pos, dir} (render/Rcs.js)
 *   userData.gunTurrets   rigs {mount, yaw, pitch, barrels, s, slot}; the
 *                         muzzle sits 1.4 s down the barrels from the pitch
 *                         pivot at (0, 0.52 s, 0.15 s) above the mount
 *                         (Projectiles.localMuzzle) for every mount kind
 *   userData.pdMounts     PD ball centres by turret name pd_N (call order
 *                         matches the recording's pd_fired turret_name)
 *   userData.spinalMuzzle hull-local muzzle of the spinal mount, matching
 *                         Projectiles' SPINAL table
 *   userData.radiators    wing groups: Heat.js owns rotation.z / scale.y,
 *                         a struck wing gets its own geometry and material (WingDamage.js)
 */

const TEXEL = 0.85;   // plating tiles per scene unit
/** Shoulder cut of a main hull section, as a share of its smaller side. */
const SHOULDER = 0.2;
/** Chamfer width against the old rounded-corner radius. */
const CHAMFER = 0.8;
/** Materials that take a per-part tone step / only the drive soot. */
const TONED_MATS = new Set(['hull', 'trim', 'paint', 'dark']);
const SOOTED_MATS = new Set(['barrel']);
/** Bell alloy tints on the 'barrel' gunmetal: heat-bronzed skin, dark lip. */
/** Untinted 'barrel' metal is dark gunmetal; tints on it are plain multiples of bright steel. */
const GUNMETAL = 0.115;
const STEEL_TINT = [0.36, 0.38, 0.42];
const BRONZE_TINT = [0.95, 0.6, 0.34];
const BELL_LIP = 0.06;  // rolled rim thickness in bell radii
/** Hull codes (with their emblem) against the size each class's slot was laid out for. */
const CODE_SCALE = 1.12;
/** Opaque structure that casts and receives shadows (not lamps or glass). */
const SHADOW_MATS = new Set(['hull', 'trim', 'paint', 'dark', 'barrel', 'hazard', 'radiator']);

// ---------------------------------------------------------------------------
// Absolute fitting sizes
//
// Hull lengths are exaggerated per class, but equipment is not: the same
// coilgun battery, PD turret, window, RCS quad or radiator array is drawn
// at one physical size on every hull, so a dreadnought reads big by
// carrying MANY same-size fittings rather than looking like a zoomed-in
// frigate. fitScale() is a mild (L/8)^0.25 allowance so small-hull
// fittings stay legible and big-hull ones don't turn into greebles.
// ---------------------------------------------------------------------------

/** Mount size `s` (scene units) per weapon kind, before fitScale. */
export const WEAPON_SIZE = { coilgun: 0.62, heavy: 0.86, pd: 0.42 };
/**
 * Displayed hull sizes per class in scene units {length, width}; one table
 * for SceneManager.createShip and scripts/export_hull_mounts.mjs (the arcs in
 * data/hull_mounts.json are ray-cast against hulls of exactly this size).
 */
export const HULL_SIZE_SCALE = 8;
export const HULL_BASE_SIZES = {
  corvette: { length: 0.5, width: 0.13 },
  frigate: { length: 0.72, width: 0.15 },
  destroyer: { length: 1.0, width: 0.22 },
  cruiser: { length: 1.3, width: 0.3 },
  cruiser_torpedo: { length: 1.3, width: 0.3 },
  battlecruiser: { length: 1.65, width: 0.3 },
  battleship: { length: 2.0, width: 0.55 },
  dreadnought: { length: 2.6, width: 0.7 },
  dreadnought_siege: { length: 2.6, width: 0.7 }
};
export function hullSize(shipType) {
  const base = HULL_BASE_SIZES[shipType] || HULL_BASE_SIZES.destroyer;
  return { length: base.length * HULL_SIZE_SCALE, width: base.width * HULL_SIZE_SCALE };
}

/** Leave 12% of the closest centre spacing clear between the outer rims.
 * The tightest pair sizes the whole cluster, including its exhaust. */
export function engineBellLayout(width, { count, positions }) {
  let pitch = Infinity;
  for (let i = 0; i < positions.length; i++) {
    const a = positions[i];
    for (let j = i + 1; j < positions.length; j++) {
      const b = positions[j];
      pitch = Math.min(pitch, Math.hypot(a.x - b.x, a.y - b.y));
    }
  }
  // [bell, plume] radius per hull width; the dreadnought's seven sit closer than its beam asks for
  const [bell, plume] = count <= 2 ? [0.16, 0.2] : count <= 4 ? [0.125, 0.155] : count === 7 ? [0.11, 0.134] : [0.09, 0.11];
  const nominal = width * bell;
  const bellR = Math.min(nominal, pitch * 0.44 / (1 + BELL_LIP));
  const plumeR = width * plume * (bellR / nominal);
  return { pitch, bellR, plumeR };
}

/** Deck window height; spacing and count follow from it. */
export const WINDOW_S = 0.038;
/** RCS thruster block size. */
export const RCS_S = 0.15;
/** Sensor mast height. */
export const MAST_H = 0.8;
/** Nav lamp glow size. */
export const LAMP_S = 0.075;
/**
 * Radiator panel area (scene units^2) drawn on every hull: fleet_ships
 * gives the classes the same 60 t LithiumSpray array (the dreadnoughts a
 * sixth more, not drawn), 780 MW at 1500 K,
 * which needs ~1500 m^2 of two-sided panel - ~6.4 u^2 at the ~65x scale
 * the viewer draws hulls at. Split across the class's wings.
 */
export const RAD_AREA = 6.4;
/** Share of the extended span left showing when a wing is stowed. */
export const RADIATOR_STOW = 0.12;

/** Mild size allowance for fittings on a hull of length L. */
export function fitScale(L) {
  return Math.min(1.25, Math.max(0.9, Math.pow(L / 8, 0.25)));
}

// ---------------------------------------------------------------------------
// Materials
// ---------------------------------------------------------------------------
const _sharedMats = new Map();

/** Accent emissive intensity at full hull (SceneManager dims it with damage). */
export const ACCENT_GLOW = 2.35;

// SceneManager drives the window emissiveIntensity (2.6 at full hull); the
// colour carries the level, so windows glow like a warship's portholes
// rather than a liner's promenade deck.
const WINDOW_EMISSIVE = new THREE.Color(0xffdfae).multiplyScalar(0.78);

export { LIVERY_FLOOD };

function factionAccent(faction) {
  return faction === 'alpha' ? 0x2ad2ff : 0xff8a3c;
}

/**
 * Scales on the textures' metalness (1 = the maps as painted). The plate
 * maps paint armour as a dielectric coat (~0.08) with part-metal worn
 * edges, chips and bare replacement plates, so the hull keeps its diffuse
 * colour in shadow and only the wear glints. Trim (bare structure) is part metal,
 * not a mirror: fully metallic structure mostly reflects black sky, so
 * recesses and joints would read as empty space against the starfield.
 *
 * hull / trim / paint / dark / barrel multiply their albedo by the part's
 * vertex colour (HullKit.add): a per-part tone step, drive soot toward the
 * stern and explicit tints (heat-blued bells) - macro variation the tiling
 * maps cannot give.
 */
export const HULL_METALNESS = 1.0;
export const TRIM_METALNESS = 0.6;

// SceneManager keeps a fixed light count to avoid compiling shaders on a
// flash. Three unrolls the whole pool, including empty slots, for every
// fragment. Branch on the uniform colour before doing any lighting maths.
// Only specialise the hull materials, leaving Three's shared chunks intact.
// getPointLightInfo also flags fragments entirely outside the light's
// reach. In a fleet view almost every active light belongs to another ship.
const pointLoop = /(getPointLightInfo\( pointLight,[\s\S]*?)(RE_Direct\([^;]+;)/;
export const hullLights = THREE.ShaderChunk.lights_fragment_begin.replace(pointLoop,
  'if (pointLight.color != vec3(0.0)) {\n$1if (directLight.visible) { $2 }\n}');

/** Close-up finish of every plated material: 0 maps only, 1 fine layer, 2 full (Quality.hullDetail). */
let _hullDetail = 0;
const _plated = new Set();
/** Bound by reference into every plated program, so a tier change needs no rebuild of the maps. */
const _detailMap = { value: null };

/**
 * Switch the fine surface layer for all hulls, built or still to come. The
 * level is a #define, not a branch: phones never compile or bind it.
 */
export function setHullDetail(level) {
  level = Math.min(2, Math.max(0, level | 0));
  if (level === _hullDetail) return;
  _hullDetail = level;
  if (level && !_detailMap.value) _detailMap.value = getHullDetailTexture();
  for (const m of _plated) {
    m.defines.HULL_DETAIL = level;
    m.needsUpdate = true;
  }
}
export function hullDetailLevel() { return _hullDetail; }

const PLATE_PARS = /* glsl */`
#if defined(USE_ROUGHNESSMAP) && defined(USE_NORMALMAP_TANGENTSPACE)
  #define PLATED
  #if HULL_DETAIL > 0
    uniform sampler2D uHullDetail;
  #endif
#endif
`;

/**
 * All plated materials (armour, structure, livery, machinery) share a UV
 * lattice, so each map is fetched once and everything else is arithmetic:
 *
 *  - plate id (ORM map alpha) + the repeat of the tile it sits in give
 *    every panel its own tone and sheen; a sine keeps that continuous
 *    through the texture filter, so nothing sparkles at the joints
 *  - joints go soft with distance: from a few texels per pixel on, the
 *    albedo is read from a coarser mip, so mid range shows shapes, not lines
 *  - long streaks: the detail tile's noise stretched thirty times along u,
 *    which runs along the hull on every flank and deck
 *  - the fine layer (fasteners, service tiles, brushed grain) at
 *    DETAIL_REPEAT to the plate tile. Its strength also follows the plate
 *    id: some panels are tiled over, some are bare metal
 */
const PLATE_SURFACE = /* glsl */`
  #ifdef PLATED
    vec4 plateORM = texture2D(roughnessMap, vRoughnessMapUv);
    vec2 plateSlope = (texture2D(normalMap, vNormalMapUv).rg * 2.0 - 1.0) * normalScale;
    vec2 plateCell = floor(vRoughnessMapUv);
    vec2 plateHash = fract(sin(vec2(dot(plateCell, vec2(12.71, 31.17)), dot(plateCell, vec2(26.95, 18.33)))) * 437.585);
    float plateTone = sin(plateORM.a * 23.0 + plateHash.x * 6.2832);
    float plateSheen = sin(plateORM.a * 31.0 + plateHash.y * 6.2832);
    // big shapes first: whole stretches of hull differ by a shade, panels
    // within them by less
    float plateZone = sin(floor(vRoughnessMapUv.x / 3.0) * 2.4 + 0.7);
    diffuseColor.rgb *= plateORM.r * (1.0 + 0.05 * plateTone + 0.08 * plateZone);
    float roughnessFactor = plateORM.g + 0.07 * plateSheen;
    #if HULL_DETAIL > 0
      vec3 fine = texture2D(uHullDetail, vRoughnessMapUv * ${DETAIL_REPEAT.toFixed(1)}).rgb;
      float streak = texture2D(uHullDetail, vRoughnessMapUv * vec2(0.043, 1.31) + 0.37).a;
      float fineAmount = 0.55 + 0.45 * plateSheen;
      plateSlope += (fine.rg * 2.0 - 1.0) * fineAmount * 0.85;
      float cavity = (fine.b - 0.5) * fineAmount;
      float wash = streak - 0.5;
      #if HULL_DETAIL > 1
        float blotch = texture2D(uHullDetail, vRoughnessMapUv * vec2(0.19, 0.27) + 0.11).a;
        wash += (blotch - 0.5) * 0.7;
      #endif
      diffuseColor.rgb *= 1.0 + 0.62 * cavity + 0.26 * wash;
      roughnessFactor += 0.22 * wash - 0.30 * cavity;
    #endif
    roughnessFactor = roughness * clamp(roughnessFactor, 0.14, 1.0);
    float metalnessFactor = metalness * plateORM.b;
  #else
    #include <roughnessmap_fragment>
    #include <metalnessmap_fragment>
  #endif`;

export function shadeHull(shader) {
  shader.fragmentShader = shader.fragmentShader.replace('#include <lights_fragment_begin>', hullLights);
  // The emissive engine liners use Lambert and have no roughness input.
  if (!shader.fragmentShader.includes('#include <roughnessmap_fragment>')) return;
  if (shader.uniforms) shader.uniforms.uHullDetail = _detailMap;
  shader.fragmentShader = shader.fragmentShader
    .replace('#include <normalmap_pars_fragment>', '#include <normalmap_pars_fragment>\n' + PLATE_PARS)
    .replace(/#include <roughnessmap_fragment>\s+#include <metalnessmap_fragment>/, PLATE_SURFACE)
    .replace('#include <map_fragment>', /* glsl */`
      #ifdef PLATED
        vec2 platePx = fwidth(vMapUv);
        diffuseColor *= texture2D(map, vMapUv, 1.8 * smoothstep(0.004, 0.016, max(platePx.x, platePx.y)));
      #else
        #include <map_fragment>
      #endif`)
    .replace('#include <normal_fragment_maps>', /* glsl */`
      #ifdef PLATED
        normal = normalize(tbn * vec3(plateSlope, 1.0));
      #else
        #include <normal_fragment_maps>
      #endif`)
    // Broad sky bounce on the upward bevels and a warm reflection off
    // the keel. Fall off toward the camera-facing centre of each plate.
    .replace('#include <opaque_fragment>', /* glsl */`
      float grazing = 1.0 - saturate(dot(geometryNormal, geometryViewDir));
      float sheen = grazing * grazing;
      vec3 skyEdge = mix(vec3(0.26, 0.125, 0.054), vec3(0.12, 0.42, 0.80),
                         smoothstep(-0.55, 0.50, geometryNormal.y));
      float finish = 0.26 + (1.0 - roughnessFactor) * 0.72;
      outgoingLight += skyEdge * finish * (0.21 * sheen + 0.79 * sheen * sheen);
      #include <opaque_fragment>`);
}

/** Engine liner: the hull's light loop, and a glow shaped by the throttle (Nozzle.js). */
function shadeLiner(shader) {
  shadeHull(shader);
  shader.fragmentShader = shader.fragmentShader.replace('#include <emissivemap_fragment>', LINER_GLOW);
}

/** Second armour zone of a hull (HullKit.graphite): multiplies the light coat. */
export const GRAPHITE = { alpha: [0.3, 0.33, 0.38], beta: [0.34, 0.33, 0.34] };

/** Bare structure and machinery: trim's maps under a darker coat, so pipes, clamps and bay floors carry relief too. */
export const MACHINERY_COLOR = 0xb9bfc9;

/** A plated material: the three maps of one set + the shared fine layer. */
function plated(set, params) {
  return new THREE.MeshStandardMaterial({
    map: set.map, normalMap: set.normalMap, roughnessMap: set.ormMap, metalnessMap: set.ormMap,
    roughness: 1, vertexColors: true, ...params
  });
}

/**
 * Hull shading for a finished material. (three's copy() drops both the
 * defines and the hook, so a per-ship clone has to come through here too.)
 */
function finishSurface(mat) {
  mat.onBeforeCompile = mat.isMeshLambertMaterial ? shadeLiner : shadeHull;
  if (!mat.roughnessMap || _plated.has(mat)) return;
  mat.defines.HULL_DETAIL = _hullDetail;
  _plated.add(mat);
  mat.addEventListener('dispose', () => _plated.delete(mat));
}

/** The fins of a radiator wing (their glow: render/Heat.js). */
export function finMaterial() {
  const tex = getRadiatorTextures();
  return new THREE.MeshStandardMaterial({
    map: tex.map, emissiveMap: tex.emissiveMap, emissive: 0xffffff, emissiveIntensity: 0,
    normalMap: tex.normalMap, normalScale: new THREE.Vector2(0.65, 0.65),
    roughness: 0.82, metalness: 0.25
  });
}

export function buildShipMaterials(faction) {
  const key = faction;
  if (!_sharedMats.has(key)) {
    const hullT = getHullTextures(faction, 'hull');
    const trimT = getHullTextures(faction, 'trim');
    const paintT = getHullTextures(faction, 'paint');
    _sharedMats.set(key, {
      hull: plated(hullT, { normalScale: new THREE.Vector2(1, 1), metalness: HULL_METALNESS, envMapIntensity: 1.28 }),
      trim: plated(trimT, { normalScale: new THREE.Vector2(1, 1), metalness: TRIM_METALNESS, envMapIntensity: 1.38 }),
      // Faction livery: nose rims, drive bands, radiator cassettes, stripes.
      // Floodlit (a faint emissive copy of the albedo) so the livery still
      // names the side on a shadowed or backlit hull.
      paint: plated(paintT, {
        normalScale: new THREE.Vector2(0.9, 0.9), metalness: 1, envMapIntensity: 1.08,
        emissive: 0xffffff, emissiveMap: paintT.map, emissiveIntensity: LIVERY_FLOOD
      }),
      dark: plated(trimT, { color: MACHINERY_COLOR, normalScale: new THREE.Vector2(1, 1), metalness: TRIM_METALNESS, envMapIntensity: 1.15 }),
      barrel: new THREE.MeshStandardMaterial({
        color: 0x9a9ea5, roughness: 0.36, metalness: 0.95, envMapIntensity: 1.45, vertexColors: true
      }),
      // Launcher rims and magazine clamps
      hazard: new THREE.MeshStandardMaterial({
        map: getHazardTexture().map, roughness: 0.58, metalness: 0.25, envMapIntensity: 0.85
      }),
      // Sensor windows and domes
      glass: new THREE.MeshStandardMaterial({
        color: 0x0c1c27, roughness: 0.08, metalness: 0.68, envMapIntensity: 2.0,
        emissive: 0x0d3550, emissiveIntensity: GLASS_GLOW
      })
    });
  }
  const shared = _sharedMats.get(key);
  const accent = factionAccent(faction);
  // Per-ship emissive materials (damage flicker, dying dimming). Livery
  // and sensor glass are self-lit too, so each ship gets its own copy that
  // HullRigs browns out with the hull (floodLevel), like the codes.
  const mats = {
    ...shared,
    paint: shared.paint.clone(),
    glass: shared.glass.clone(),
    // Accent light strips: lamp cells (getAccentTexture, mean ~0.68 of the
    // peak), glow raised to keep the old read at range
    accent: new THREE.MeshStandardMaterial({
      color: accent, emissive: accent, emissiveIntensity: ACCENT_GLOW, roughness: 0.35, metalness: 0.1,
      map: getAccentTexture().map, emissiveMap: getAccentTexture().emissiveMap
    }),
    window: new THREE.MeshStandardMaterial({
      // dark glass, not a hole: the unlit strip between lamps stays readable
      color: 0x1a1f26, emissive: WINDOW_EMISSIVE, emissiveMap: getWindowTexture(),
      emissiveIntensity: 2.6, roughness: 0.25, metalness: 0.3
    }),
    // Nozzle liners: SceneManager drives the intensity with thrust, the
    // shader turns it into plasma light climbing from throat to lip
    // (Lambert on black: glow only - no specular hot-spot to turn the
    // concave liner into a glossy ball)
    bellHeat: new THREE.MeshLambertMaterial({
      color: 0x000000, emissive: 0xffffff, emissiveMap: getLinerTexture(), emissiveIntensity: 0.0,
      side: THREE.DoubleSide
    })
  };
  for (const mat of Object.values(mats)) finishSurface(mat);
  // Non-enumerable so code iterating the material set only sees materials
  Object.defineProperty(mats, 'faction', { value: faction, enumerable: false });
  return mats;
}

/** Material keys a hull part may use (buildShipMaterials + the radiator). */
export const HULL_MATERIAL_KEYS = ['hull', 'trim', 'paint', 'dark', 'barrel', 'hazard', 'glass', 'accent', 'window', 'bellHeat'];

// ---------------------------------------------------------------------------
// UV fitting: scale unit UVs to physical size so the plating tiles evenly
// ---------------------------------------------------------------------------
function offsetUVs(g, ox, oy, start = 0, count = -1) {
  const uv = g.attributes.uv;
  const end = count < 0 ? uv.count : start + count;
  for (let i = start; i < end; i++) uv.setXY(i, uv.getX(i) + ox, uv.getY(i) + oy);
}

function scaleUVRange(g, start, count, sx, sy) {
  const uv = g.attributes.uv;
  for (let i = start; i < start + count; i++) uv.setXY(i, uv.getX(i) * sx, uv.getY(i) * sy);
}

/** Box faces: px nx (d x h), py ny (w x d), pz nz (w x h). */
function fitBoxUVs(g, w, h, d, rnd, texel = TEXEL) {
  const sizes = [[d, h], [d, h], [w, d], [w, d], [w, h], [w, h]];
  // group vertex ranges: vertices are laid out face by face in BoxGeometry
  const perFace = g.attributes.uv.count / 6;
  for (let f = 0; f < 6; f++) {
    scaleUVRange(g, f * perFace, perFace, sizes[f][0] * texel, sizes[f][1] * texel);
    offsetUVs(g, rnd(), rnd(), f * perFace, perFace);
  }
}

function fitCylinderUVs(g, r, len, rnd, texel = TEXEL) {
  const groups = g.groups.length ? g.groups : [{ start: 0, count: g.index.count }];
  // Torso vertices come first; caps after. Use the index groups to find
  // vertex ranges - torso is group 0.
  const uv = g.attributes.uv;
  const torsoVerts = groups.length > 1 ? Math.min(uv.count, indexRangeMaxVertex(g, groups[0]) + 1) : uv.count;
  scaleUVRange(g, 0, torsoVerts, 2 * Math.PI * r * texel, len * texel);
  if (torsoVerts < uv.count) scaleUVRange(g, torsoVerts, uv.count - torsoVerts, 2 * r * texel, 2 * r * texel);
  offsetUVs(g, rnd(), rnd());
}

function indexRangeMaxVertex(g, group) {
  const idx = g.index.array;
  let m = 0;
  for (let i = group.start; i < group.start + group.count; i++) if (idx[i] > m) m = idx[i];
  return m;
}

/**
 * Frustum between two centred rectangles: w0 x h0 at z = 0 and w1 x h1 at
 * z = len. Non-indexed with flat normals; each face's UVs are fitted to
 * its size. The armour layers of rectangular nose caps.
 */
export function taperBoxGeometry(w0, h0, w1, h1, len, rnd = Math.random, texel = TEXEL) {
  const a = [[-w0 / 2, -h0 / 2, 0], [w0 / 2, -h0 / 2, 0], [w0 / 2, h0 / 2, 0], [-w0 / 2, h0 / 2, 0]];
  const b = [[-w1 / 2, -h1 / 2, len], [w1 / 2, -h1 / 2, len], [w1 / 2, h1 / 2, len], [-w1 / 2, h1 / 2, len]];
  const pos = [], uv = [];
  const quad = (p0, p1, p2, p3, uw, uh) => {
    const ox = rnd(), oy = rnd();
    const u = [[0, 0], [uw, 0], [uw, uh], [0, uh]].map(([x, y]) => [x * texel + ox, y * texel + oy]);
    for (const [i, p] of [[0, p0], [1, p1], [2, p2], [0, p0], [2, p2], [3, p3]]) {
      pos.push(...p);
      uv.push(...u[i]);
    }
  };
  const dist = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
  for (let i = 0; i < 4; i++) {
    const j = (i + 1) % 4;
    quad(a[i], a[j], b[j], b[i], dist(a[i], a[j]), dist(a[i], b[i]));
  }
  quad(b[0], b[1], b[2], b[3], w1, h1);          // front glacis (+Z)
  quad(a[0], a[3], a[2], a[1], h0, w0);          // back (-Z)
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.computeVertexNormals();
  return g;
}

/**
 * Armour box with every edge cut by a flat 45-degree chamfer of width `t`:
 * 6 faces, 12 edge facets, 8 corner triangles (44 triangles, against ~300
 * for the rounded box it replaces). Flat normals, so each facet takes the
 * key light as its own plane - plate, not putty. Non-indexed; face UVs
 * are fitted to physical size with a random offset per face (12 draws of
 * `rnd`, as fitBoxUVs made).
 */
export function chamferBoxGeometry(w, h, d, t, rnd = Math.random, texel = TEXEL) {
  const H = [w / 2, h / 2, d / 2];
  t = Math.min(t, H[0] * 0.98, H[1] * 0.98, H[2] * 0.98);
  const offs = [];
  for (let i = 0; i < 12; i++) offs.push(rnd());
  // Only lengths differ from box to box, so topology, winding and normals
  // are worked out once (a big hull has a thousand of these).
  const T = (_chamferTemplate ||= chamferTemplate());
  const n = t > 0 ? T.length : 36;
  const pos = new Float32Array(n * 3), nor = new Float32Array(n * 3), uv = new Float32Array(n * 2);
  const inner = [H[0] - t, H[1] - t, H[2] - t];
  for (let i = 0; i < n; i++) {
    const v = T[i];
    for (let a = 0; a < 3; a++) {
      pos[i * 3 + a] = v.sign[a] * (v.full[a] ? H[a] : inner[a]);
      nor[i * 3 + a] = v.normal[a];
    }
    const uw = v.u < 0 ? 0 : 2 * inner[v.u], uh = v.v < 0 ? 0 : v.v > 2 ? t * Math.SQRT2 : 2 * inner[v.v];
    uv[i * 2] = v.cu * uw * texel + offs[v.ox];
    uv[i * 2 + 1] = v.cv * uh * texel + offs[v.oy];
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  g.setAttribute('normal', new THREE.BufferAttribute(nor, 3));
  return g;
}

let _chamferTemplate = null;
/**
 * The 132 vertices of a chamfered box: per axis a sign and whether it lies
 * on the outer face or a chamfer width inside it, the facet normal, and
 * which edge lengths its uv runs along (u, v: axis, 3 = across the chamfer,
 * -1 = none). Faces first (36), then edge facets (72), then corners (24).
 */
function chamferTemplate() {
  const out = [];
  const a = new THREE.Vector3(), b = new THREE.Vector3(), n = new THREE.Vector3();
  // any box will do to find the winding
  const at = (c) => new THREE.Vector3(...c.sign.map((s, i) => s * (c.full[i] ? 1 : 0.8)));
  const facet = (corners, order, dir) => {
    const P = corners.map(at);
    n.crossVectors(a.subVectors(P[1], P[0]), b.subVectors(P[2], P[0]));
    const flip = n.dot(new THREE.Vector3(...dir)) < 0;
    const len = Math.hypot(...dir), normal = dir.map(x => x / len);
    for (const i of order) out.push({ ...corners[flip ? (corners.length - i) % corners.length : i], normal });
  };
  const QUAD = [0, 1, 2, 0, 2, 3], CORNERS = [[0, 0], [1, 0], [1, 1], [0, 1]];
  for (let i = 0; i < 3; i++) {
    const j = (i + 1) % 3, k = (i + 2) % 3;
    for (const s of [1, -1]) {
      const f = i * 2 + (s > 0 ? 0 : 1);
      facet(CORNERS.map(([cu, cv]) => {
        const sign = [0, 0, 0], full = [false, false, false];
        sign[i] = s; full[i] = true; sign[j] = cu * 2 - 1; sign[k] = cv * 2 - 1;
        return { sign, full, cu, cv, u: j, v: k, ox: f * 2, oy: f * 2 + 1 };
      }), QUAD, [0, 1, 2].map(x => (x === i ? s : 0)));
    }
  }
  let e = 0;
  for (let i = 0; i < 3; i++) {
    const j = (i + 1) % 3, k = (i + 2) % 3;
    for (const sj of [1, -1]) for (const sk of [1, -1]) {
      const ox = e % 12, oy = (e + 5) % 12;
      e++;
      facet(CORNERS.map(([cu, cv]) => {
        const sign = [0, 0, 0], full = [false, false, false];
        sign[i] = cu * 2 - 1; sign[j] = sj; sign[k] = sk; full[cv ? k : j] = true;
        return { sign, full, cu, cv, u: i, v: 3, ox, oy };
      }), QUAD, [0, 1, 2].map(x => (x === j ? sj : x === k ? sk : 0)));
    }
  }
  for (const sx of [1, -1]) for (const sy of [1, -1]) for (const sz of [1, -1]) {
    facet([0, 1, 2].map(x => ({
      sign: [sx, sy, sz], full: [x === 0, x === 1, x === 2], cu: 0, cv: 0, u: -1, v: -1, ox: 0, oy: 1
    })), [0, 1, 2], [sx, sy, sz]);
  }
  return out;
}

/**
 * Main-hull section: an octagonal frustum from z = 0 to z = len. Each end
 * is a w x h rectangle with its four long edges cut at 45 degrees - `ct`
 * across the two dorsal shoulders, `cb` across the ventral ones - so the
 * section keeps flat top, bottom and side faces for mounts with sloped
 * armour between them. (w0, h0, ct0, cb0) at z = 0, (w1, ...) at z = len,
 * the far end shifted by `dy` (a spine sloping down to a lower deck).
 * Non-indexed, flat normals; plated materials get their UVs from the
 * hull-space projection in HullKit.add.
 */
export function octSectionGeometry(w0, h0, ct0, cb0, w1, h1, ct1, cb1, len, dy = 0) {
  const ring = (w, h, ct, cb, z) => [
    [w / 2, -h / 2 + cb], [w / 2, h / 2 - ct], [w / 2 - ct, h / 2], [-w / 2 + ct, h / 2],
    [-w / 2, h / 2 - ct], [-w / 2, -h / 2 + cb], [-w / 2 + cb, -h / 2], [w / 2 - cb, -h / 2]
  ].map(([x, y]) => new THREE.Vector3(x, y, z));
  const A = ring(w0, h0, ct0, cb0, 0), B = ring(w1, h1, ct1, cb1, len);
  for (const p of B) p.y += dy;                  // far end raised / dropped by dy
  const pos = [], uv = [];
  const a = new THREE.Vector3(), b = new THREE.Vector3(), n = new THREE.Vector3(), mid = new THREE.Vector3();
  const tri = (p0, p1, p2, out) => {
    a.subVectors(p1, p0); b.subVectors(p2, p0); n.crossVectors(a, b);
    if (n.lengthSq() < 1e-14) return;
    const P = n.dot(out) < 0 ? [p0, p2, p1] : [p0, p1, p2];
    for (const p of P) { pos.push(p.x, p.y, p.z); uv.push(p.z, p.x + p.y); }
  };
  const out = new THREE.Vector3();
  for (let i = 0; i < 8; i++) {
    const j = (i + 1) % 8;
    mid.copy(A[i]).add(A[j]).add(B[i]).add(B[j]).multiplyScalar(0.25);
    out.set(mid.x, mid.y, 0);
    tri(A[i], A[j], B[j], out);
    tri(A[i], B[j], B[i], out);
  }
  const zc0 = new THREE.Vector3(0, 0, 0), zc1 = new THREE.Vector3(0, dy, len);
  for (let i = 0; i < 8; i++) {
    const j = (i + 1) % 8;
    tri(zc0, A[i], A[j], out.set(0, 0, -1));
    tri(zc1, B[i], B[j], out.set(0, 0, 1));
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.computeVertexNormals();
  return g;
}

// ---------------------------------------------------------------------------
// Kit
// ---------------------------------------------------------------------------
export class HullKit {
  constructor(size, seed) {
    this.L = size.length;
    this.W = size.width;
    // Plating density: a fixed tile size reads as a fine mosaic on the big
    // hulls, so tiles grow with hull length above a destroyer (8 units) -
    // a dreadnought's plates come out ~1.8x the size of a frigate's.
    this.texel = TEXEL * Math.min(1, Math.pow(8 / this.L, 0.6));
    this.k = fitScale(this.L);
    this.seed = seed;
    this.rnd = mulberry32(seed);
    // Own stream for part tones: tinting never shifts the layout stream
    this.tintRnd = mulberry32((seed ^ 0x5bd1e995) >>> 0);
    this.soot = true;         // darken toward the drive (off for sub-kits)
    this.faction = 'alpha';   // livery pattern (buildHull sets it)
    this.parts = [];          // {geom, mat, center}
    this.detail = 2;          // quality tier the kit is built for (Quality.hullDetail)
    this.fine = true;         // build the close-up layer (rails, bolts, whiskers)
    this.fineKit = null;      // its own kit, one bright-steel mesh (HullDressing)
    this.radiators = [];      // {mesh} separate animated meshes
    this.lamps = [];          // nav lamps {pos, color, kind, size, period, phase, level}
    this.bellHeat = [];       // meshes whose emissive follows thrust
    this.turretRigs = [];     // {s,kind,x,y,z,angle} moving turret parts built in build()
    this.pdRigs = [];         // {s,x,y,z,angle} PD ball turrets built in build()
    this.rcsMounts = [];      // {pos, dir} RCS nozzle exits, hull-local
    this.markings = [];       // hull-code decal placements
    this.floods = [];         // floodlight pools {x,y,z,face,len,width,dir}
    this.magazine = [];       // torpedo rounds {kind,bank,pos,quat,s,hinge}
    this.doors = [];          // {kit, bank, slide} torpedo launch doors
    this.drive = null;        // {shape:'torch'|'box'|'drum', ...} set by the class builder
    this.hasSpinal = false;   // weapon_0 is a spinal mount (turrets start at weapon_1)
    this.spinalMuzzle = null; // hull-local muzzle point of the spinal mount
    this.spinalJoint = null;  // the point in the bow it turns about
    this.barrelModels = new Map(); // one static shape per turret size, independent recoil and charge
    this.reactorPos = new THREE.Vector3(0, 0, -this.L * 0.3);
    this._m = new THREE.Matrix4();
  }

  // -- absolute sizes -------------------------------------------------------
  /** Mount size of a weapon kind ('coilgun' | 'heavy' | 'pd') on this hull. */
  ws(kind) { return WEAPON_SIZE[kind] * this.k; }
  get winS() { return WINDOW_S * this.k; }
  get rcsS() { return RCS_S * this.k; }
  get mastH() { return MAST_H * this.k; }
  get lampS() { return LAMP_S * this.k; }

  /**
   * Wing size for `n` radiator wings sharing RAD_AREA (x fitScale^2), as
   * {span, len}: len/span ~ `aspect`, each clamped to the space the class
   * has for them.
   */
  radiatorSize(n, { maxSpan = Infinity, maxLen = Infinity, aspect = 1.3 } = {}) {
    const area = RAD_AREA * this.k * this.k / n;
    let len = Math.min(maxLen, Math.sqrt(area * aspect));
    let span = Math.min(maxSpan, area / len);
    if (span * len < area * 0.999) len = Math.min(maxLen, area / span);
    return { span, len };
  }

  // -- core add -------------------------------------------------------------
  /** Add a geometry under a transform. `mat` is a material key. */
  add(mat, geom, matrix, tint = null) {
    // RoundedBoxGeometry is non-indexed; mergeGeometries needs all parts
    // alike, so everything goes non-indexed
    if (geom.index) geom = geom.toNonIndexed();
    geom.applyMatrix4(matrix);
    geom.computeBoundingBox();
    if (TONED_MATS.has(mat)) this._projectUVs(geom);
    this._colour(mat, geom, tint);
    const c = new THREE.Vector3();
    geom.boundingBox.getCenter(c);
    this.parts.push({ geom, mat, center: c });
    return geom;
  }

  /**
   * Plating UVs projected in hull space along each facet's dominant axis
   * (u runs along the hull on every flank and deck face): one plate
   * lattice for the whole ship, so neighbouring parts agree on slab size
   * and their joints line up instead of every part tiling on its own.
   */
  _projectUVs(geom) {
    const pos = geom.attributes.position;
    const uv = new Float32Array(pos.count * 2);
    const t = this.texel;
    const p = pos.array;                        // (non-indexed, tightly packed)
    for (let i = 0; i + 8 < p.length; i += 9) {
      const ex = p[i + 3] - p[i], ey = p[i + 4] - p[i + 1], ez = p[i + 5] - p[i + 2];
      const fx = p[i + 6] - p[i], fy = p[i + 7] - p[i + 1], fz = p[i + 8] - p[i + 2];
      const ax = Math.abs(ey * fz - ez * fy), ay = Math.abs(ez * fx - ex * fz), az = Math.abs(ex * fy - ey * fx);
      const face = ax >= ay && ax >= az ? 0 : ay >= az ? 1 : 2;
      for (let j = 0; j < 3; j++) {
        const x = p[i + j * 3], y = p[i + j * 3 + 1], z = p[i + j * 3 + 2], o = (i / 3 + j) * 2;
        uv[o] = (face === 0 ? z : face === 1 ? z + 0.5 : x + 0.21) * t;
        uv[o + 1] = (face === 1 ? x + 0.13 : y + 0.37) * t;
      }
    }
    geom.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  }

  /**
   * Vertex colours (every part carries them, so parts always merge): a
   * per-part tone step on plating, soot building up over the aft fifth of
   * the hull, or an explicit `tint` [r, g, b] multiplier.
   */
  _colour(mat, geom, tint) {
    if (geom.attributes.color) return;      // painted by its builder (Nozzle.js)
    const pos = geom.attributes.position;
    const col = new Float32Array(pos.count * 3);
    let r = 1, g = 1, b = 1;
    const plated = TONED_MATS.has(mat);
    if (tint) [r, g, b] = tint;
    else if (mat === 'barrel') r = g = b = GUNMETAL;
    else if (plated) {
      const t = 1 + (this.tintRnd() - 0.5) * (mat === 'paint' ? 0.16 : 0.31);
      const warm = (this.tintRnd() - 0.5) * 0.04;
      r = t * (1 + warm); g = t; b = t * (1 - warm);
    }
    if (this.finish && mat === 'hull') { r *= this.finish[0]; g *= this.finish[1]; b *= this.finish[2]; }
    const z0 = -this.L * 0.16, z1 = -this.L * 0.5;
    const sootK = this.soot && !tint ? (plated ? 0.5 : SOOTED_MATS.has(mat) ? 0.25 : 0) : 0;
    for (let i = 0; i < pos.count; i++) {
      let k = 1;
      if (sootK) {
        const u = Math.min(1, Math.max(0, (pos.getZ(i) - z0) / (z1 - z0)));
        k = 1 - sootK * u * u * (3 - 2 * u);
      }
      // soot is warm black: blue falls fastest
      col[i * 3] = r * k; col[i * 3 + 1] = g * k; col[i * 3 + 2] = b * (k - (1 - k) * 0.12);
    }
    geom.setAttribute('color', new THREE.BufferAttribute(col, 3));
  }

  /**
   * Lay the parts added by `build` in the graphite finish: the ship's
   * second armour zone. Light armour stands on dark structure, so every
   * class reads as two big values before any detail.
   */
  graphite(build) {
    this.finish = GRAPHITE[this.faction] || GRAPHITE.alpha;
    build();
    this.finish = null;
  }

  /** Compose translate + euler rotation. */
  xf(x, y, z, rx = 0, ry = 0, rz = 0, parent = null) {
    const m = new THREE.Matrix4().makeRotationFromEuler(new THREE.Euler(rx, ry, rz));
    m.setPosition(x, y, z);
    if (parent) m.premultiply(parent);
    return m;
  }

  // -- primitives -----------------------------------------------------------
  /**
   * Plating box, edges cut by flat chamfers (`bevel` = chamfer as a share
   * of half the smallest side). `seg` is kept for callers; chamfers have
   * no segments.
   */
  box(mat, w, h, d, x, y, z, { rot = null, bevel = 0.35, seg = 2, parent = null, tint = null, buried = null } = {}) {
    let g;
    if (bevel > 0) g = chamferBoxGeometry(w, h, d, Math.min(w, h, d) * 0.5 * bevel * CHAMFER, this.rnd, this.texel);
    else {
      g = new THREE.BoxGeometry(w, h, d);
      if (mat === 'window') {
        // Keep the full face UVs, consuming the same offsets as an unlit
        // window so switching a light doesn't rearrange the fittings.
        for (let i = 0; i < 12; i++) this.rnd();
      } else fitBoxUVs(g, w, h, d, this.rnd, this.texel);
      // A bar whose two ends sit inside other parts ('y' or 'z': the axis it
      // runs along) needs four faces, not six. BoxGeometry: x, y, z pairs.
      if (buried) {
        const from = buried === 'y' ? 12 : 24, ix = Array.from(g.index.array);
        ix.splice(from, 12);
        g.setIndex(ix);
      }
    }
    const m = this.xf(x, y, z, ...(rot || [0, 0, 0]), parent);
    return this.add(mat, g, m, tint);
  }

  /**
   * Tapered end cap on a box section (w x h): from the section's end face
   * at zEnd it narrows to (w tw) x (h th) over `len` toward `dir` (+1 the
   * nose, -1 the stern). Turns a brick end into a faired pod.
   */
  endCap(mat, w, h, len, x, y, zEnd, dir, { tw = 0.62, th = 0.62, tint = null } = {}) {
    const g = taperBoxGeometry(w, h, w * tw, h * th, len, this.rnd, this.texel);
    return this.add(mat, g, this.xf(x, y, zEnd, 0, dir < 0 ? Math.PI : 0, 0), tint);
  }

  /** Shoulder cut of a main section (w x h). */
  shoulder(w, h) { return Math.min(w, h) * SHOULDER; }

  /**
   * Main hull section centred at z: flat top / bottom / side faces of a
   * w x h box with sloped shoulders (ct dorsal, cb ventral) between them.
   */
  section(mat, w, h, d, x, y, z, { ct = null, cb = null, tint = null, parent = null } = {}) {
    ct ??= this.shoulder(w, h);
    cb ??= ct;
    for (let i = 0; i < 12; i++) this.rnd();      // the box it replaces drew 12
    return this.add(mat, octSectionGeometry(w, h, ct, cb, w, h, ct, cb, d), this.xf(x, y, z - d / 2, 0, 0, 0, parent), tint);
  }

  /** Tapering section from (w0 x h0) at z0 to (w1 x h1) `len` toward dir. */
  taper(mat, w0, h0, w1, h1, len, x, y, z0,
    { c0 = null, c1 = null, cb0 = null, cb1 = null, dir = 1, dy = 0, tint = null, parent = null } = {}) {
    c0 ??= this.shoulder(w0, h0);
    c1 ??= Math.min(c0 * Math.min(w1 / w0, h1 / h0), Math.min(w1, h1) * 0.45);
    for (let i = 0; i < 12; i++) this.rnd();
    const g = octSectionGeometry(w0, h0, c0, cb0 ?? c0, w1, h1, c1, cb1 ?? c1, len, dy);
    return this.add(mat, g, this.xf(x, y, z0, 0, dir < 0 ? Math.PI : 0, 0, parent), tint);
  }

  /**
   * Wedge bow on a shouldered section (w x h, shoulder c) from z0 over
   * `len`: one sloped glacis narrowing to (w tw) x (h th), a raised
   * applique plate over its middle and a livery collar at its root -
   * sloped armour, not a stack of boxes. Returns the z of the tip face.
   */
  wedgeBow({ z0, len, w, h, c = null, tw = 0.5, th = 0.5, tip = null, rim = true }) {
    c ??= this.shoulder(w, h);
    const lerp = (a, b, u) => a + (b - a) * u;
    const c1 = Math.max(c * Math.min(tw, th), Math.min(w * tw, h * th) * 0.18);
    const at = (u, e = 1, off = 0) => [lerp(w, w * tw, u) * e + off, lerp(h, h * th, u) * e + off, lerp(c, c1, u) * e];
    this.taper('hull', w, h, w * tw, h * th, len, 0, 0, z0, { c0: c, c1 });
    const off = 0.03 * this.k;
    const [aw0, ah0, ac0] = at(0.36, 1.02, off), [aw1, ah1, ac1] = at(0.8, 1.02, off);
    this.taper('hull', aw0, ah0, aw1, ah1, len * 0.44, 0, 0, z0 + len * 0.36, { c0: ac0, c1: ac1 });
    if (rim) {
      const [rw0, rh0, rc0] = at(0, 1.015, off * 0.6), [rw1, rh1, rc1] = at(0.2, 1.015, off * 0.6);
      this.taper('paint', rw0, rh0, rw1, rh1, len * 0.2, 0, 0, z0, { c0: rc0, c1: rc1 });
    }
    const zf = z0 + len;
    const tr = Math.min(w * tw, h * th) * 0.5;
    if (tip === 'lens') {
      const tl = Math.min(len * 0.05, tr * 0.3);
      this.drum('dark', tr * 0.5, tl, zf + tl * 0.2, { sides: 12 });
      this.drum('glass', tr * 0.36, tl, zf + tl * 0.5, { sides: 12 });
    } else if (tip === 'dome') {
      const g = new THREE.SphereGeometry(tr * 0.85, 16, 8, 0, Math.PI * 2, 0, Math.PI / 2);
      g.rotateX(Math.PI / 2);
      this.add('glass', g, this.xf(0, 0, zf - tr * 0.1));
      this.drum('dark', tr * 0.92, len * 0.06, zf - len * 0.01, { sides: 16 });
    }
    return zf;
  }

  /** Drum with its axis along Z. sides=8 gives the octagonal hull look. */
  drum(mat, r, len, z, { x = 0, y = 0, sides = 8, rTop = null, open = false, parent = null, rot = null, sx = 1, sy = 1, tint = null } = {}) {
    const g = new THREE.CylinderGeometry(rTop ?? r, r, len, sides, 1, open);
    if (sides <= 8) g.rotateY(Math.PI / sides);
    fitCylinderUVs(g, r, len, this.rnd, this.texel);
    g.rotateX(Math.PI / 2);
    if (sx !== 1 || sy !== 1) g.scale(sx, sy, 1);
    const m = this.xf(x, y, z, ...(rot || [0, 0, 0]), parent);
    return this.add(mat, g, m, tint);
  }

  /** Thin ring rib around a drum (a slightly larger, very short drum). */
  rib(mat, r, thick, z, { sides = 8, x = 0, y = 0, sx = 1, sy = 1 } = {}) {
    return this.drum(mat, r, thick, z, { sides, x, y, sx, sy });
  }

  /**
   * Flat ring facing aft (-Z) at z: a lit rim on a thrust plate. Phase
   * matches drum() so the ring lines up with an octagonal skirt.
   */
  annulus(mat, rIn, rOut, z, { sides = 8, x = 0, y = 0 } = {}) {
    // drum() puts vertices at -PI/2 (+ PI/sides when sides <= 8) + k 2PI/sides;
    // turning the ring to face -Z maps angle a to PI - a
    const start = sides <= 8 ? -Math.PI / 2 - Math.PI / sides : -Math.PI / 2;
    const g = new THREE.RingGeometry(rIn, rOut, sides, 1, start, Math.PI * 2);
    g.rotateY(Math.PI);
    return this.add(mat, g, this.xf(x, y, z));
  }

  /** Rectangular armour frustum, base (w0 x h0) at z0, front (w1 x h1) at z0+len. */
  taperBox(mat, w0, h0, w1, h1, len, x, y, z0, { parent = null } = {}) {
    const g = taperBoxGeometry(w0, h0, w1, h1, len, this.rnd, this.texel);
    return this.add(mat, g, this.xf(x, y, z0, 0, 0, 0, parent));
  }

  /** Four-sided wedge prow, half-width w / half-height h, apex at +Z. */
  prow(mat, w, h, len, z, { parent = null } = {}) {
    const g = new THREE.ConeGeometry(0.5, len, 4);
    g.rotateY(Math.PI / 4);
    g.rotateX(Math.PI / 2);
    g.scale(w * 2 * Math.SQRT2, h * 2 * Math.SQRT2, 1);
    fitCylinderUVs(g, (w + h) * 0.5, len, this.rnd, this.texel);
    return this.add(mat, g, this.xf(0, 0, z, 0, 0, 0, parent));
  }

  /**
   * Stepped ablative nose cap, from z0 forward over `len`: `layers` armour
   * frusta, each starting a step inside the last one's front face, so the
   * bow reads as stacked plate (Terra Invicta puts half a hull's armour
   * mass in the nose) instead of a painted cone. A thin faction-painted
   * rim rides the first layer - the livery a head-on enemy sees.
   *
   *   round:       r (base radius), sides, sx/sy aspect, taper (tip/base)
   *   rectangular: w, h (base size), tw/th (tip/base per axis)
   *   tip:         'lens' (sensor window), 'dome', or null (bare glacis)
   * Returns the z of the front face.
   */
  noseCap({ z0, len, r = null, w = null, h = null, sides = 8, sx = 1, sy = 1, taper = 0.5, tw = 0.5, th = 0.5,
    layers = 3, step = 0.9, x = 0, y = 0, tip = 'lens', rim = true }) {
    const seg = len / layers;
    const round = r !== null;
    // livery collar: most of the first armour layer on a full (3-layer)
    // cap, a thin rim on the short ones (paint stays off the bow tip)
    const rimU = layers >= 3 ? 0.6 : 0.32;
    const lerp = (a, b, u) => a + (b - a) * u;
    for (let i = 0; i < layers; i++) {
      const u0 = i / layers, u1 = (i + 1) / layers;
      const zA = z0 + i * seg;
      if (round) {
        const rb = r * lerp(1, taper, u0) * (i ? step : 1);
        const rt = r * lerp(1, taper, u1);
        this.drum('hull', rb, seg, zA + seg / 2, { rTop: rt, sides, x, y, sx, sy });
        if (i === 0 && rim) this.drum('paint', rb * 1.025, seg * rimU, zA + seg * rimU / 2, { rTop: lerp(rb, rt, rimU) * 1.025, sides, x, y, sx, sy });
      } else {
        const k0 = i ? step : 1;
        const bw = w * lerp(1, tw, u0) * k0, bh = h * lerp(1, th, u0) * k0;
        const fw = w * lerp(1, tw, u1), fh = h * lerp(1, th, u1);
        this.taperBox('hull', bw, bh, fw, fh, seg, x, y, zA);
        if (i === 0 && rim) {
          const e = 1.03;
          this.taperBox('paint', bw * e, bh * e, lerp(bw, fw, rimU) * e, lerp(bh, fh, rimU) * e, seg * rimU, x, y, zA);
        }
      }
    }
    const zf = z0 + len;
    const tr = round ? r * taper * Math.min(sx, sy) : Math.min(w * tw, h * th) * 0.5;
    if (tip === 'lens') {
      // sensor window set into the glacis, ringed by a dark bezel
      this.drum('dark', tr * 0.5, len * 0.05, zf + len * 0.01, { x, y, sides: 12 });
      this.drum('glass', tr * 0.36, len * 0.05, zf + len * 0.025, { x, y, sides: 12 });
    } else if (tip === 'dome') {
      const g = new THREE.SphereGeometry(tr * 0.85, 16, 8, 0, Math.PI * 2, 0, Math.PI / 2);
      g.rotateX(Math.PI / 2);
      this.add('glass', g, this.xf(x, y, zf - tr * 0.1));
      this.drum('dark', tr * 0.92, len * 0.06, zf - len * 0.01, { x, y, sides: 16 });
    }
    return zf;
  }

  /** Round strut between two hull-local points. */
  rod(mat, r, a, b, { sides = 6, tint = null } = {}) {
    const len = a.distanceTo(b);
    const g = new THREE.CylinderGeometry(r, r, len, sides, 1, false);
    const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize());
    const m = new THREE.Matrix4().compose(a.clone().add(b).multiplyScalar(0.5), q, new THREE.Vector3(1, 1, 1));
    return this.add(mat, g, m, tint);
  }

  /** Solid cone (radar dish, nose cap), axis along +Z. */
  cone(mat, r, len, x, y, z, { rot = null, sides = 12, parent = null } = {}) {
    const g = new THREE.ConeGeometry(r, len, sides);
    fitCylinderUVs(g, r, len, this.rnd, this.texel);
    g.rotateX(Math.PI / 2);
    return this.add(mat, g, this.xf(x, y, z, ...(rot || [0, 0, 0]), parent));
  }

  sphere(mat, r, x, y, z, { parent = null, ws = 12, hs = 8, tint = null } = {}) {
    const g = new THREE.SphereGeometry(r, ws, hs);
    scaleUVRange(g, 0, g.attributes.uv.count, 2 * Math.PI * r * this.texel, Math.PI * r * this.texel);
    return this.add(mat, g, this.xf(x, y, z, 0, 0, 0, parent), tint);
  }

  /** Open truss: four longerons, cross frames, diagonal braces. */
  truss(mat, halfW, len, z, { x = 0, y = 0 } = {}) {
    const t = Math.max(halfW * 0.14, 0.012);
    for (const sx of [-1, 1]) {
      for (const sy of [-1, 1]) {
        this.box(mat, t, t, len, x + sx * halfW, y + sy * halfW, z, { bevel: 0 });
      }
    }
    const frames = Math.max(2, Math.round(len / (halfW * 1.2)));
    for (let i = 0; i < frames; i++) {
      const fz = z - len / 2 + (i + 0.5) * (len / frames);
      this.box(mat, halfW * 2 + t, t, t, x, y + halfW, fz, { bevel: 0 });
      this.box(mat, halfW * 2 + t, t, t, x, y - halfW, fz, { bevel: 0 });
      this.box(mat, t, halfW * 2 + t, t, x + halfW, y, fz, { bevel: 0 });
      this.box(mat, t, halfW * 2 + t, t, x - halfW, y, fz, { bevel: 0 });
      // diagonals on the two side faces
      const dl = Math.hypot(halfW * 2, len / frames) * 0.98;
      const ang = Math.atan2(halfW * 2, len / frames);
      this.box(mat, t * 0.8, t * 0.8, dl, x + halfW, y, fz, { bevel: 0, rot: [ang * (i % 2 ? 1 : -1), 0, 0] });
      this.box(mat, t * 0.8, t * 0.8, dl, x - halfW, y, fz, { bevel: 0, rot: [ang * (i % 2 ? -1 : 1), 0, 0] });
    }
  }

  /** Pipe run along Z on a flank, with clamps. */
  pipe(mat, r, len, x, y, z, { clamps = 3 } = {}) {
    this.drum(mat, r, len, z, { x, y, sides: 10 });
    for (let i = 0; i < clamps; i++) {
      const cz = z - len / 2 + (i + 0.5) * (len / clamps);
      this.drum('dark', r * 1.3, r * 1.2, cz, { x, y, sides: 10 });
    }
  }

  /**
   * Applique armour belt: a raised bevelled slab with a thinner, wider
   * backing plate and chamfered edge strips. `face` is the outward axis.
   */
  armorBelt(w, h, d, x, y, z, { face = '+y', mat = 'hull' } = {}) {
    this.box('trim', w * 1.06, h * 0.45, d * 1.04, x, y, z, { bevel: 0.2 });
    // The slab is laid as separate plates along the hull with open joints
    // down to the backing; alternate plates are cut shorter across the
    // belt, so its edge steps like fitted armour instead of running as
    // one extruded bar.
    const flank = face[1] === 'x';
    const across = flank ? h : w;
    const n = Math.max(2, Math.min(7, Math.round(d / (across * 1.15))));
    const joint = Math.min(0.035 * this.k, d / n * 0.12);
    const oy = face === '+y' ? h * 0.3 : face === '-y' ? -h * 0.3 : 0;
    for (let i = 0; i < n; i++) {
      const zc = z - d / 2 + (i + 0.5) * (d / n);
      const cut = i % 2 ? 0.88 : 1;
      this.box(mat, flank ? w : w * cut, flank ? h * cut : h, d / n - joint, x, y + oy, zc, { bevel: 0.45 });
    }
  }

  /**
   * Greeble field: scatter small machinery boxes/tanks on a plane.
   *   axis: '+y' | '-y' | '+x' | '-x'; level: coordinate of the plane;
   *   uRange/zRange: extents in the in-plane axis and along Z
   */
  greebles(axis, level, uRange, zRange, count, sMin, sMax, { mats = ['trim', 'dark', 'hull'] } = {}) {
    const rnd = this.rnd;
    // seed-scattered clutter: tagged so the class-level arc export
    // (scripts/export_hull_mounts.mjs) can leave it out of the occluders
    const first = this.parts.length;
    for (let i = 0; i <= count; i++) {
      if (i === count) { for (let j = first; j < this.parts.length; j++) this.parts[j].seeded = true; break; }
      const u = uRange[0] + rnd() * (uRange[1] - uRange[0]);
      const zc = zRange[0] + rnd() * (zRange[1] - zRange[0]);
      const a = sMin + rnd() * (sMax - sMin);
      const b = sMin + rnd() * (sMax - sMin) * 1.6;
      const hgt = a * (0.35 + rnd() * 0.8);
      const mat = mats[Math.floor(rnd() * mats.length)];
      const tank = rnd() < 0.22;
      const sign = axis[0] === '+' ? 1 : -1;
      const vertical = axis[1] === 'y';
      const x = vertical ? u : level + sign * hgt * 0.4;
      const y = vertical ? level + sign * hgt * 0.4 : u;
      if (tank) {
        // cylindrical tank lying along Z with end caps
        this.drum(mat, a * 0.5, b, zc, { x, y, sides: 10 });
        this.sphere(mat, a * 0.5, x, y, zc + b / 2, { ws: 10, hs: 6 });
        this.sphere(mat, a * 0.5, x, y, zc - b / 2, { ws: 10, hs: 6 });
      } else if (vertical) {
        this.box(mat, a, hgt, b, x, y, zc, { bevel: 0.25, seg: 1 });
      } else {
        this.box(mat, hgt, a, b, x, y, zc, { bevel: 0.25, seg: 1 });
      }
    }
  }

  /**
   * Coilgun battery: 'coilgun' (Coilgun Battery Mk3) or 'heavy' (Heavy
   * Coilgun Battery Mk3), drawn at the kind's absolute size. Only the
   * static ring (and a heavy battery's armoured barbette) is baked into
   * the hull; the housing (yaw) and barrels (elevation) are built as a rig
   * in build() so the guns can track a target. angle rotates the mount
   * about Z (0 = dorsal, PI = ventral, -PI/2 = port +X, PI/2 = starboard).
   * Rigs take weapon slots in call order (after a spinal mount).
   */
  turret(kind, x, y, z, angle = 0) {
    const s = this.ws(kind);
    const heavy = kind === 'heavy';
    const base0 = this.parts.length;
    const P = this.xf(x, y, z, 0, 0, angle);
    // A heavy battery stands on an armoured barbette that lifts the whole
    // mount (the rig origin moves with it, so muzzles stay consistent)
    const hb = heavy ? s * 0.26 : 0;
    if (heavy) {
      const bar = s * 0.62;
      this.drum('hull', bar, hb + s * 0.12, 0, { sides: 16, parent: this.xf(0, (hb - s * 0.12) / 2, 0, Math.PI / 2, 0, 0, P) });
      this.drum('paint', bar * 1.02, hb * 0.32, 0, { sides: 16, parent: this.xf(0, hb * 0.55, 0, Math.PI / 2, 0, 0, P) });
      this.drum('trim', bar * 1.06, s * 0.05, 0, { sides: 16, parent: this.xf(0, hb, 0, Math.PI / 2, 0, 0, P) });
    }
    const Q = this.xf(0, hb, 0, 0, 0, 0, P);
    this.drum('dark', s * 0.62, s * 0.14, 0, { sides: 14, parent: this.xf(0, s * 0.07, 0, Math.PI / 2, 0, 0, Q) });
    this.drum('trim', s * 0.5, s * 0.1, 0, { sides: 14, parent: this.xf(0, s * 0.17, 0, Math.PI / 2, 0, 0, Q) });
    // base: [first, end) of this mount's own static parts (arc export)
    this.turretRigs.push({ s, kind, x: x - Math.sin(angle) * hb, y: y + Math.cos(angle) * hb, z, angle, base: [base0, this.parts.length] });
  }

  /**
   * PD laser turret: a static barbette baked into the hull and a ball
   * mount (built in build()) that slews onto the torpedo or slug its
   * dwell segment is burning. Rigs are named pd_0, pd_1... in call order,
   * matching the recording's pd_fired turret_name.
   */
  pd(x, y, z, angle = 0, { raise = 0 } = {}) {
    const s = this.ws('pd');
    const base0 = this.parts.length;
    // (x, y, z) is the deck point; a raised mount stands `raise` mount sizes
    // off it on a pedestal so the ball sees past the hull fore and aft
    // (the rig origin moves out with it, like a heavy battery's barbette)
    const hp = raise * s;
    const D = this.xf(x, y, z, 0, 0, angle);
    if (hp > 0) {
      // a stout column on a foot collar (few faces: PD mounts are small)
      this.drum('trim', s * 0.36, s * 0.1, 0, { sides: 8, parent: this.xf(0, s * 0.05, 0, Math.PI / 2, 0, 0, D) });
      this.drum('trim', s * 0.2, hp, 0, { sides: 8, parent: this.xf(0, hp / 2, 0, Math.PI / 2, 0, 0, D) });
    }
    const P = this.xf(0, hp, 0, 0, 0, 0, D);
    this.drum('trim', s * 0.42, s * 0.1, 0, { sides: 12, parent: this.xf(0, s * 0.05, 0, Math.PI / 2, 0, 0, P) });
    this.drum('dark', s * 0.34, s * 0.08, 0, { sides: 12, parent: this.xf(0, s * 0.13, 0, Math.PI / 2, 0, 0, P) });
    this.pdRigs.push({ s, x: x - Math.sin(angle) * hp, y: y + Math.cos(angle) * hp, z, angle, raise, base: [base0, this.parts.length] });
  }

  /** Sensor mast with a lit tip and a couple of dishes. */
  mast(h, x, y, z, lean = 0) {
    const P = this.xf(x, y, z, 0, 0, lean);
    this.drum('dark', h * 0.035, h, 0, { sides: 6, parent: this.xf(0, h / 2, 0, Math.PI / 2, 0, 0, P) });
    this.box('trim', h * 0.16, h * 0.06, h * 0.16, 0, h * 0.55, 0, { bevel: 0.2, parent: P });
    this.cone('trim', h * 0.11, h * 0.05, 0, h * 0.78, h * 0.06, { rot: [-0.4, 0, 0], sides: 10, parent: P });
    this.box('dark', h * 0.05, h * 0.05, h * 0.05, 0, h * 1.02, 0, { bevel: 0, parent: P });
    // Red anti-collision beacon on the mast top
    this.lamp(x - Math.sin(lean) * h * 1.06, y + Math.cos(lean) * h * 1.06, z,
      { color: 0xff2a1a, kind: 'beacon', size: this.lampS * 1.3, period: 2.3, level: 2.2 });
  }

  /**
   * Comms / sensor boom: an open lattice tower standing off the hull with
   * two phased-array panels, a dish and a beacon - the one thing allowed
   * to break a torch ship's skin (see the class notes below).
   */
  boom(h, x, y, z, { lean = 0 } = {}) {
    const P = this.xf(x, y, z, 0, 0, lean);
    const t = h * 0.035, hw = h * 0.07;
    for (const sz of [-1, 1]) {
      for (const sxx of [-1, 1]) this.box('trim', t, h, t, sxx * hw, h / 2, sz * hw, { bevel: 0, parent: P });
    }
    const n = Math.max(3, Math.round(h / (hw * 3)));
    for (let i = 1; i <= n; i++) {
      const yy = (i / (n + 0.4)) * h;
      this.box('trim', hw * 2 + t, t * 0.8, t * 0.8, 0, yy, hw, { bevel: 0, parent: P });
      this.box('trim', hw * 2 + t, t * 0.8, t * 0.8, 0, yy, -hw, { bevel: 0, parent: P });
      this.box('trim', t * 0.8, t * 0.8, hw * 2 + t, hw, yy, 0, { bevel: 0, parent: P });
      this.box('trim', t * 0.8, t * 0.8, hw * 2 + t, -hw, yy, 0, { bevel: 0, parent: P });
    }
    // phased arrays facing fore and aft, a dish on top, a whip
    this.box('dark', h * 0.34, h * 0.22, h * 0.03, 0, h * 0.62, hw + h * 0.03, { bevel: 0.2, parent: P });
    this.box('dark', h * 0.3, h * 0.2, h * 0.03, 0, h * 0.38, -hw - h * 0.03, { bevel: 0.2, parent: P });
    this.box('trim', h * 0.36, h * 0.025, h * 0.05, 0, h * 0.74, hw + h * 0.03, { bevel: 0, parent: P });
    this.cone('trim', h * 0.16, h * 0.06, 0, h * 0.95, h * 0.04, { rot: [-0.5, 0, 0], sides: 14, parent: P });
    this.drum('barrel', h * 0.01, h * 0.4, 0, { sides: 5, parent: this.xf(hw, h * 1.15, 0, Math.PI / 2, 0, 0, P) });
    this.lamp(x - Math.sin(lean) * h * 1.36, y + Math.cos(lean) * h * 1.36, z,
      { color: 0xff2a1a, kind: 'beacon', size: this.lampS * 1.3, period: 2.3, level: 2.2 });
  }

  /**
   * Flush sensor / comms cluster. A torch ship is a tower along its thrust
   * axis - it has no naval bridge superstructure - so command spaces sit
   * inside the hull and only antennas, dishes and arrays break the skin.
   */
  sensorCluster(s, x, y, z) {
    const P = this.xf(x, y, z);
    this.box('trim', s * 1.3, s * 0.1, s * 1.1, 0, s * 0.05, 0, { bevel: 0.2, parent: P });
    this.box('hull', s * 0.7, s * 0.16, s * 0.6, -s * 0.2, s * 0.15, s * 0.15, { bevel: 0.3, parent: P });
    // main dish on a pedestal, looking forward-up
    this.drum('dark', s * 0.05, s * 0.3, 0, { sides: 6, parent: this.xf(s * 0.3, s * 0.25, -s * 0.3, Math.PI / 2, 0, 0, P) });
    this.cone('trim', s * 0.32, s * 0.12, s * 0.3, s * 0.42, -s * 0.3, { rot: [-1.1, 0, 0], sides: 16, parent: P });
    // phased-array panel, canted
    this.box('dark', s * 0.55, s * 0.05, s * 0.4, -s * 0.35, s * 0.3, -s * 0.3, { bevel: 0.2, rot: [0.5, 0, 0.3], parent: P });
    // whip antennas
    this.drum('barrel', s * 0.012, s * 0.9, 0, { sides: 5, parent: this.xf(s * 0.45, s * 0.55, s * 0.35, Math.PI / 2, 0, 0.2, P) });
    this.drum('barrel', s * 0.012, s * 0.7, 0, { sides: 5, parent: this.xf(-s * 0.5, s * 0.45, s * 0.4, Math.PI / 2, 0, -0.3, P) });
    this.box('accent', s * 0.08, s * 0.03, s * 0.08, -s * 0.2, s * 0.24, s * 0.15, { bevel: 0, parent: P });
  }

  /** One deck window, or (30 %, seeded) an unlit one: crews sleep. */
  _window(w, h, d, x, y, z, rot = null) {
    this.box(this.rnd() < 0.3 ? 'dark' : 'window', w, h, d, x, y, z, { bevel: 0, rot });
  }

  /**
   * Deck windows ringing a drum of `sides` at z: decks stack along the
   * thrust axis, so their windows run around the hull, not along it.
   * Windows are a fixed physical size (WINDOW_S); a wider face carries
   * more of them. Faces are numbered from the first one at or after +X,
   * counter-clockwise (octagon: 0 +X, 2 dorsal, 4 -X, 6 ventral).
   */
  deckRing(r, z, { sides = 8, skipFaces = [], s = this.winS, sx = 1, sy = 1 } = {}) {
    const apothem = r * Math.cos(Math.PI / sides);
    const faceW = 2 * r * Math.sin(Math.PI / sides);
    // face-centre angles of drum(): rotated drums (sides <= 8) put a
    // vertex half a face from the axes, unrotated ones put one on -Y
    const phase = sides <= 8 ? ((sides % 4 === 0) ? 0 : Math.PI / sides) : Math.PI / sides;
    const perFace = Math.max(1, Math.floor(faceW * 0.8 / (s * 3.2)));
    for (let k = 0; k < sides; k++) {
      if (skipFaces.includes(k)) continue;
      const a = phase + k * (2 * Math.PI / sides);
      const dx = Math.cos(a), dy = Math.sin(a);
      const tx = -Math.sin(a), ty = Math.cos(a);
      for (let j = 0; j < perFace; j++) {
        const off = (j - (perFace - 1) / 2) * (faceW * 0.8 / perFace);
        const x = (dx * apothem + tx * off) * sx;
        const y = (dy * apothem + ty * off) * sy;
        this._window(s * 1.5, s * 0.35, s, x, y, z, [0, 0, a - Math.PI / 2]);
      }
    }
  }

  /** Deck windows around a rectangular section (w wide, h tall) at z. */
  deckBand(w, h, z, { top = true, bottom = true, sides = true, s = this.winS, c = 0 } = {}) {
    const pitch = s * 3.4;
    // (c: the section's shoulder cut - windows keep to the flat faces)
    const nx = Math.max(1, Math.floor((w - 2 * c) * (c ? 0.9 : 0.8) / pitch));
    const ny = Math.max(1, Math.floor((h - 2 * c) * (c ? 0.88 : 0.75) / pitch));
    for (let i = 0; i < nx; i++) {
      const x = (i - (nx - 1) / 2) * pitch;
      if (top) this._window(s * 1.4, s * 0.35, s, x, h / 2, z);
      if (bottom) this._window(s * 1.4, s * 0.35, s, x, -h / 2, z);
    }
    if (!sides) return;
    for (let j = 0; j < ny; j++) {
      const y = (j - (ny - 1) / 2) * pitch;
      this._window(s * 0.35, s * 1.4, s, w / 2, y, z);
      this._window(s * 0.35, s * 1.4, s, -w / 2, y, z);
    }
  }

  /** Thin band hugging a rectangular section (w x h) at z, in `mat`. */
  frameBand(mat, w, h, z, t, { d = t, c = 0 } = {}) {
    const e = c ? t * 0.3 : t * 0.6;
    this.box(mat, w - 2 * c + e, t, d, 0, h / 2, z, { bevel: 0 });
    this.box(mat, w - 2 * c + e, t, d, 0, -h / 2, z, { bevel: 0 });
    this.box(mat, t, h - 2 * c + e, d, w / 2, 0, z, { bevel: 0 });
    this.box(mat, t, h - 2 * c + e, d, -w / 2, 0, z, { bevel: 0 });
    if (!c) return;
    // the four shoulders of a shouldered section
    for (const sx of [-1, 1]) {
      for (const sy of [-1, 1]) {
        this.box(mat, c * Math.SQRT2 + e, t, d, sx * (w / 2 - c / 2), sy * (h / 2 - c / 2), z,
          { bevel: 0, rot: [0, 0, -sx * sy * Math.PI / 4] });
      }
    }
  }

  /** Thin lit accent band hugging a section (w x h, shoulder c) at z. */
  opsBand(w, h, z, t, c = 0) {
    this.opsZ = z;
    this.frameBand('accent', w, h, z, t, { c });
  }

  /** Lit ops-deck band: a thin accent ring with a window ring beside it. */
  opsDeck(r, z, { sides = 8 } = {}) {
    this.opsZ = z;
    this.rib('accent', r * 1.005, this.winS * 0.5, z + this.winS * 1.2, { sides });
    this.deckRing(r, z, { sides });
  }

  /** Row of lit windows. axis 'x' spaces along Z on an X-facing wall. */
  windows(n, x, y, z, spacing, s, axis = 'x') {
    for (let i = 0; i < n; i++) {
      if (axis === 'x') this.box('window', s * 0.3, s, s * 0.6, x, y, z + i * spacing, { bevel: 0 });
      else this.box('window', s * 0.6, s * 0.3, s, x, y, z + i * spacing, { bevel: 0 });
    }
  }

  /**
   * Catwalk along the hull on a deck (face '+y' | '-y'): a grating strip
   * with a two-bar handrail on posts along its `side` (+1 = toward +X).
   * Rail and posts are a fixed physical size on every hull - with the
   * windows, the human-scale cue on a capital ship.
   */
  catwalk(x, y, z0, z1, { face = '+y', side = 1 } = {}) {
    const u = this.k, sg = face === '-y' ? -1 : 1;
    const len = z1 - z0, zc = (z0 + z1) / 2;
    this.box('trim', 0.075 * u, 0.008 * u, len, x, y + sg * 0.004 * u, zc, { bevel: 0 });
    const rx = x + side * 0.034 * u;
    for (const hgt of [0.02, 0.038]) this.box('barrel', 0.005 * u, 0.005 * u, len, rx, y + sg * hgt * u, zc, { bevel: 0 });
    const n = Math.max(2, Math.round(len / (0.2 * u)));
    for (let i = 0; i <= n; i++) {
      this.box('barrel', 0.006 * u, 0.04 * u, 0.006 * u, rx, y + sg * 0.02 * u, z0 + (i / n) * len, { bevel: 0 });
    }
  }

  /**
   * Docking port on a flat hull face ('+x' | '-x' | '+y' | '-y'): hazard
   * apron, clamp ring, collar and hatch with two guide lamps. One physical
   * size on every hull (a shuttle-sized door: the scale of the plating
   * around it is the point).
   */
  dockingPort(x, y, z, face = '+x') {
    const d = 0.26 * this.k;
    const ang = { '+y': 0, '-y': Math.PI, '+x': -Math.PI / 2, '-x': Math.PI / 2 }[face] ?? 0;
    const P = this.xf(x, y, z, 0, 0, ang);         // local +Y is outward
    const ring = (mat, r, h, yy, sides = 16) =>
      this.drum(mat, r, h, 0, { sides, parent: this.xf(0, yy, 0, Math.PI / 2, 0, 0, P) });
    this.box('hazard', d * 1.5, d * 0.03, d * 1.5, 0, d * 0.012, 0, { bevel: 0, parent: P });
    ring('trim', d * 0.62, d * 0.1, d * 0.05);
    ring('barrel', d * 0.5, d * 0.16, d * 0.09);
    ring('dark', d * 0.37, d * 0.03, d * 0.165, 12);
    for (let i = 0; i < 4; i++) {
      const a = i / 4 * Math.PI * 2 + Math.PI / 4;
      this.box('trim', d * 0.12, d * 0.1, d * 0.2, Math.cos(a) * d * 0.6, d * 0.07, Math.sin(a) * d * 0.6,
        { bevel: 0.3, seg: 1, rot: [0, -a, 0], parent: P });
    }
    for (const sz of [-1, 1]) {
      const p = new THREE.Vector3(0, d * 0.06, sz * d * 0.9).applyMatrix4(P);
      this.lamp(p.x, p.y, p.z, { color: 0x7dffb0, size: this.lampS * 0.7, level: 1.1 });
    }
  }

  /** A nav lamp, drawn by HullLights. color 'faction' = the livery accent. */
  lamp(x, y, z, { color = 0xffffff, kind = 'steady', size = null, period = 1.6, phase = null, level = 1 } = {}) {
    this.lamps.push({
      pos: new THREE.Vector3(x, y, z), color, kind, size: size ?? this.lampS,
      period, phase: phase ?? this.rnd(), level
    });
  }

  /** Port (red, +X) / starboard (green, -X) running lights at a station. */
  runningLights(x, y, z) {
    this.lamp(x, y, z, { color: 0xff2020, size: this.lampS * 1.1, level: 1.5, phase: 0.1 });
    this.lamp(-x, y, z, { color: 0x20ff50, size: this.lampS * 1.1, level: 1.5, phase: 0.6 });
  }

  /** White anti-collision strobe (double flash). */
  strobe(x, y, z, phase = 0) {
    this.lamp(x, y, z, { kind: 'strobe', size: this.lampS * 1.8, period: 1.7, phase, level: 4.0 });
  }

  /** Faction-coloured formation lamp. */
  formationLamp(x, y, z) {
    this.lamp(x, y, z, { color: 'faction', size: this.lampS, level: 1.2 });
  }

  /**
   * Painted livery band around a rectangular section (w x h) at z: four
   * plates standing just proud of the faces, stopping short of the
   * bevelled corners.
   */
  paintBand(w, h, z, t, { top = true, bottom = true, sides = true, c = 0 } = {}) {
    const e = Math.min(w, h) * 0.012 + 0.004;
    const tw = c ? (w - 2 * c) * 0.96 : w * 0.84, sh = c ? (h - 2 * c) * 0.96 : h * 0.8;
    if (top) this.box('paint', tw, e * 2, t, 0, h / 2, z, { bevel: 0.3, seg: 1 });
    if (bottom) this.box('paint', tw, e * 2, t, 0, -h / 2, z, { bevel: 0.3, seg: 1 });
    if (sides) {
      this.box('paint', e * 2, sh, t, w / 2, 0, z, { bevel: 0.3, seg: 1 });
      this.box('paint', e * 2, sh, t, -w / 2, 0, z, { bevel: 0.3, seg: 1 });
    }
    if (c && top && bottom && sides) {
      for (const sx of [-1, 1]) {
        for (const sy of [-1, 1]) {
          this.box('paint', c * Math.SQRT2 * 0.96, e * 2, t, sx * (w / 2 - c / 2), sy * (h / 2 - c / 2), z,
            { bevel: 0.3, seg: 1, rot: [0, 0, -sx * sy * Math.PI / 4] });
        }
      }
    }
  }

  /**
   * Faction livery pattern, readable without colour: alpha wears twin
   * pinstripes, beta one wide band. draw(zCentre, width) paints a band.
   */
  livery(z, t, draw) {
    const first = this.parts.length;
    if (this.faction === 'beta') draw(z, t);
    else {
      draw(z + t * 0.32, t * 0.22);
      draw(z - t * 0.32, t * 0.22);
    }
    // faction paint differs ship to ship: not an occluder of the arc export
    for (let j = first; j < this.parts.length; j++) this.parts[j].seeded = true;
  }

  /**
   * Painted dorsal stripe along the spine (top-down and chase-camera
   * livery), on a deck at height y from z0 to z1. Follows the faction
   * pattern across the beam: alpha two pinstripes, beta one wide stripe.
   */
  spineStripe(y, z0, z1, width, { x = 0 } = {}) {
    const e = 0.012 * this.k;
    const len = z1 - z0, zc = (z0 + z1) / 2;
    const first = this.parts.length;
    if (this.faction === 'beta') this.box('paint', width, e, len, x, y + e / 2, zc, { bevel: 0.3, seg: 1 });
    else {
      for (const sx of [-1, 1]) this.box('paint', width * 0.24, e, len, x + sx * width * 0.32, y + e / 2, zc, { bevel: 0.3, seg: 1 });
    }
    for (let j = first; j < this.parts.length; j++) this.parts[j].seeded = true;
  }

  /**
   * Hull code decal (white on the plating) on a flat face, washed by a
   * hull floodlight just aft of it so it reads on the shadowed side too.
   * flood 'fore' puts the lamp just ahead of the code, shining aft (for a
   * code in a recess whose aft end is walled in), false drops it.
   * hull_design.test.js ray-tests every placement: nothing may stand
   * between the outside and the decal, and plating must be right behind it.
   */
  marking(x, y, z, h, face, { flood = true, scale = CODE_SCALE } = {}) {
    const off = this.W * 0.004;
    const ox = face === '+x' ? off : face === '-x' ? -off : 0;
    const oy = face === '+y' ? off : face === '-y' ? -off : 0;
    h *= scale;
    const w = h * 4;
    this.markings.push({ x: x + ox, y: y + oy, z, w, h, face });
    if (flood === 'fore') this.flood(x, y, z + w * 0.62, face, w * 1.45, h * 2.4, -1);
    else if (flood) this.flood(x, y, z - w * 0.62, face, w * 1.45, h * 2.4, 1);
  }

  /** Both flanks at once. */
  markings2(x, y, z, h, opts) {
    this.marking(x, y, z, h, '+x', opts);
    this.marking(-x, y, z, h, '-x', opts);
  }

  /**
   * Hull floodlight: a small warm lamp on the face `face` at (x, y, z)
   * throwing a pool of light `len` along the face toward `dir` (+1 = the
   * nose) and `width` across. Expanse ships light their own flanks; here
   * it keeps codes and livery readable in shadow. Drawn by HullMarkings.
   */
  flood(x, y, z, face, len, width, dir = 1) {
    const n = { '+x': [1, 0], '-x': [-1, 0], '+y': [0, 1], '-y': [0, -1] }[face] || [0, 1];
    const lift = this.lampS * 0.6;
    this.floods.push({ x, y, z, face, len, width, dir });
    this.lamp(x + n[0] * lift, y + n[1] * lift, z, { color: 0xfff0d8, size: this.lampS * 0.8, level: 1.1 });
  }

  /**
   * RCS quad at a station: four faceted plasma-emitter blocks around the
   * hull at z, each with a radial, two tangential and two axial emitters. rx/ry are
   * the skin offsets of the blocks; diag puts them on the corners
   * (X pattern) instead of the faces (+ pattern). Every nozzle exit is
   * recorded in rcsMounts {pos, dir} for the RCS jet effect.
   */
  rcsStation(z, rx, ry, s, { diag = false } = {}) {
    const dirs = diag
      ? [[1, 1], [-1, 1], [-1, -1], [1, -1]].map(([a, b]) => [a * Math.SQRT1_2, b * Math.SQRT1_2])
      : [[1, 0], [0, 1], [-1, 0], [0, -1]];
    const up = new THREE.Vector3(0, 1, 0);
    const q = new THREE.Quaternion();
    for (const [nx, ny] of dirs) {
      const n = new THREE.Vector3(nx, ny, 0);
      const tan = new THREE.Vector3(-ny, nx, 0);
      const base = diag
        ? new THREE.Vector3(Math.sign(nx) * rx, Math.sign(ny) * ry, z)
        : new THREE.Vector3(nx * rx, ny * ry, z);
      // Block: local +Y outward, +Z along the hull
      const P = new THREE.Matrix4().makeBasis(new THREE.Vector3(ny, -nx, 0), n, new THREE.Vector3(0, 0, 1)).setPosition(base);
      this.box('dark', s, s * 0.5, s * 1.25, 0, s * 0.25, 0, { bevel: 0.6, seg: 1, parent: P });
      this.box('hull', s * 1.15, s * 0.12, s * 1.4, 0, s * 0.04, 0, { bevel: 0.2, seg: 1, parent: P });
      const nozzles = [
        [n, base.clone().addScaledVector(n, s * 0.5)],
        [tan, base.clone().addScaledVector(n, s * 0.27).addScaledVector(tan, s * 0.5)],
        [tan.clone().negate(), base.clone().addScaledVector(n, s * 0.27).addScaledVector(tan, -s * 0.5)],
        [new THREE.Vector3(0, 0, 1), base.clone().addScaledVector(n, s * 0.27).setZ(z + s * 0.625)],
        [new THREE.Vector3(0, 0, -1), base.clone().addScaledVector(n, s * 0.27).setZ(z - s * 0.625)]
      ];
      for (const [dir, seat] of nozzles) {
        // Plasma emitter: a short hexagonal collar, a lit ring just inside
        // its mouth and a dark throat. The visible puff starts at the mouth.
        const len = s * 0.2, r = s * 0.115; //T
        q.setFromUnitVectors(up, dir);
        const m = new THREE.Matrix4().makeRotationFromQuaternion(q).setPosition(seat);
        this.add('barrel', new THREE.CylinderGeometry(r, s * 0.145, len, 6, 1, true).translate(0, len / 2, 0), m, STEEL_TINT);
        // (a hair wider at the foot than the arc masks know: not an occluder)
        this.parts[this.parts.length - 1].seeded = true;
        this.add('accent', new THREE.CylinderGeometry(r, s * 0.085, s * 0.03, 6, 1, true).scale(-1, 1, 1).translate(0, len - s * 0.015, 0), m);
        // Sink the centre of a triangle fan: the throat costs one triangle
        // per facet.
        const recess = new THREE.CircleGeometry(s * 0.085, 6).rotateX(-Math.PI / 2).rotateY(Math.PI / 6).translate(0, len - s * 0.03, 0);
        recess.attributes.position.setY(0, len - s * 0.15);
        recess.computeVertexNormals();
        this.add('barrel', recess, m, [0.05, 0.05, 0.06]);
        this.rcsMounts.push({ pos: seat.addScaledVector(dir, len), dir: dir.clone() });
      }
    }
  }

  /**
   * Torpedo launch door: the geometry added through the returned kit is
   * built as its own mesh that slides by `slide` (hull-local) when open.
   * Launches are dealt to door banks round robin.
   */
  launchDoor(bank, slide) {
    const kit = new HullKit({ length: this.L, width: this.W }, this.rnd() * 1e6);
    this.doors.push({ kit, bank, slide });
    return kit;
  }

  /**
   * One torpedo round of the magazine, visible on the hull until it is
   * fired (HullRigs.updateMagazine, on battle time). Launches are dealt to
   * banks round robin (one bank per launcher, as the doors were) and
   * empty a bank's rounds in call order.
   *   kind 'rack': an external round, body along +Z (corvette rails)
   *   kind 'cell': a VLS hatch at pos, its local +Y the bank's `up`; with
   *                `hinge` it swings up about its local +X edge when its
   *                round fires (HullRigs.HATCH_OPEN: just past upright,
   *                leaning outboard over the coaming) and stays open
   * `matrix` places the round/hatch (hull-local), `s` is the cell size.
   */
  magazineRound(kind, bank, matrix, s, { hinge = false } = {}) {
    const pos = new THREE.Vector3(), quat = new THREE.Quaternion(), scl = new THREE.Vector3();
    matrix.decompose(pos, quat, scl);
    this.magazine.push({ kind, bank, pos, quat, s, hinge });
  }

  /**
   * Hinged heat exchanger: graphite fin banks, headers and raised heat
   * pipes, on a painted cassette. Stowed, the wing telescopes back into
   * the cassette (Heat.js scales it along its span) instead of folding up
   * into a sail.
   */
  radiator(span, len, x, y, z, angle, thickness = null) {
    const t = thickness ?? 0.03 * this.k;
    // Local +Y is the deployed span. A mirrored mount must point outboard.
    if (-Math.sin(angle) * x + Math.cos(angle) * y < 0) angle += Math.PI;
    const wing = new HullKit({ length: this.L, width: this.W }, this.rnd() * 1e6);
    wing.soot = false;
    const bays = Math.max(3, Math.min(7, Math.round(len / span * 3)));
    const bayLen = len / bays;
    const rail = t * 1.8;
    // Separate thin fin cassettes leave real shadow gaps between banks.
    for (let b = 0; b < bays; b++) {
      const bz = -len / 2 + (b + 0.5) * bayLen;
      const g = new THREE.BoxGeometry(t, span * 0.9, bayLen * 0.92);
      const uv = g.attributes.uv;
      for (let i = 0; i < uv.count; i++) {
        if (i < 8) uv.setXY(i, uv.getX(i), 1 - uv.getY(i));
        else uv.setXY(i, 0, 0);
      }
      wing.add('radiator', g, wing.xf(0, span * 0.51, bz));
      // Raised coolant tubes on both faces, running from hot root to cool tip.
      for (const side of [-1, 1]) {
        for (const dz of [-0.3, 0, 0.3]) {
          wing.box('barrel', t * 0.65, span * 0.91, t * 0.65,
            side * t * 0.65, span * 0.51, bz + dz * bayLen, { bevel: 0, buried: 'y' });
        }
      }
      // (all structure in 'barrel': two draws per wing, panel + frame)
      for (let j = 1; j < 12; j++) {
        wing.box('barrel', t * 1.5, span * 0.008, bayLen,
          0, span * (0.06 + j * 0.075), bz, { bevel: 0, buried: 'z' });
      }
    }
    for (let b = 0; b <= bays; b++) {
      wing.box('barrel', rail, span, rail, 0, span / 2, -len / 2 + b * bayLen, { bevel: 0, buried: 'y' });
    }
    for (const sy of [0.035, 0.98]) {
      wing.drum('barrel', rail, len * 1.02, 0, { y: span * sy, sides: 8 });
    }
    const root = new THREE.Group();
    root.name = 'radiator_wing';
    root.position.set(x, y, z);
    root.rotation.z = angle;
    root.userData.deployedAngle = angle;
    root.userData.foldDirection = -Math.sign(Math.sin(angle) || 1) * (y < 0 ? -1 : 1);
    root.userData.stow = 'telescope';
    root.userData.stowScale = RADIATOR_STOW;
    Object.assign(root.userData, { span, len, bays });   // (render/WingDamage.js)
    // Painted cassette the wing retracts into, hinge blocks and the supply
    // manifold joining the exchanger to the hull: faction livery on the
    // aft half where the chase camera sees it.
    const P = this.xf(x, y, z, 0, 0, angle);
    const ch = span * (RADIATOR_STOW + 0.04);
    this.box('paint', t * 6, ch, len * 1.06, 0, ch / 2 - t, 0, { bevel: 0.3, parent: P });
    this.box('trim', t * 7, t * 1.6, len * 1.1, 0, ch, 0, { bevel: 0.2, parent: P });
    this.drum('barrel', t * 2.4, len * 0.96, 0, { sides: 10, parent: this.xf(0, -t * 0.6, 0, 0, 0, 0, P) });
    this.radiators.push({ mesh: root, kit: wing, span, len });
    return root;
  }

  /**
   * Drive section around the engine bells, shaped per class (this.drive):
   *   torch - small hulls: open truss thrust frame, shadow shield and a
   *           bare converter core with magnetic-nozzle rings - a torch
   *           with a ship attached, which the 65 m corvette really is
   *   box   - box-section hulls: armoured engine block flush with the
   *           aft section (w x h)
   *   drum  - drum hulls: octagonal skirt flush with the drum radius r
   * Bells sit where SceneManager.getEngineConfig puts the plumes. Every
   * shape carries the faction livery band and an accent rim on the thrust
   * frame, the identity the chase camera sees.
   */
  driveSection(engineConfig) {
    const L = this.L, W = this.W;
    const d = this.drive || { shape: 'drum', r: W * 0.5 };
    const { positions: seats, pitch, bellR } = engineConfig;
    let ex = 0, ey = 0;
    for (const p of seats) {
      ex = Math.max(ex, Math.abs(p.x) + bellR);
      ey = Math.max(ey, Math.abs(p.y) + bellR);
    }
    const rcsS = this.rcsS;
    if (d.shape === 'torch') {
      const rS = Math.max(Math.hypot(ex, ey) * 1.08, d.r ?? 0);
      const zS = d.z ?? -L * 0.36;
      // Shadow shield between crew and converter, livery on its rim
      this.drum('trim', rS, L * 0.022, zS, { sides: 12 });
      this.livery(zS, L * 0.022, (zc, t) => this.rib('paint', rS * 1.02, t, zc, { sides: 12 }));
      this.drum('hull', rS * 0.86, L * 0.02, zS - L * 0.018, { sides: 12, rTop: rS * 0.95 });
      // Converter core on its truss, coolant loops, warning ring
      const zC = (zS - L * 0.49) / 2;
      const coreLen = zS - L * 0.03 - (-L * 0.475);
      this.drum('hull', rS * 0.36, coreLen, zC - L * 0.01, { sides: 10 });
      this.drum('accent', rS * 0.375, L * 0.008, zC, { sides: 10 });
      for (const sx of [-1, 1]) this.pipe('barrel', rS * 0.05, coreLen * 0.8, sx * rS * 0.48, 0, zC, { clamps: 2 });
      this.truss('trim', rS * 0.62, zS - (-L * 0.488), (zS - L * 0.488) / 2);
      // Thrust frame plate
      this.drum('trim', rS * 0.95, L * 0.018, -L * 0.488, { sides: 12 });
      this.annulus('accent', rS * 0.905, rS * 0.945, -L * 0.4975, { sides: 12 });
      this.rcsStation(zS - L * 0.045, rS * 0.6, rS * 0.6, rcsS, { diag: true });
      this.strobe(0, rS * 1.02, zS, 0.5);
      this.strobe(0, -rS * 1.02, zS, 0.55);
    } else if (d.shape === 'box') {
      const w = Math.max(d.w, ex * 2.1), h = Math.max(d.h, ey * 2.1);
      const c = this.shoulder(w, h);
      this.drum('trim', Math.min(w, h) * 0.32, L * 0.16, -L * 0.355, { sides: 8 });
      // Engine block: a shouldered module behind a sloped front, standing
      // off the hull on its trunk - not the hull box carried on aft
      this.section('hull', w, h, L * 0.087, 0, 0, -L * 0.4415);
      this.taper('hull', w, h, w * 0.74, h * 0.74, L * 0.032, 0, 0, -L * 0.398);
      this.frameBand('trim', w * 1.01, h * 1.01, -L * 0.403, L * 0.012, { c: c * 1.01 });
      this.frameBand('trim', w * 1.01, h * 1.01, -L * 0.478, L * 0.012, { c: c * 1.01 });
      this.livery(-L * 0.441, L * 0.055, (zc, t) => this.paintBand(w, h, zc, t, { c }));
      this.section('trim', w * 0.95, h * 0.95, L * 0.02, 0, 0, -L * 0.49, { ct: c * 0.95 });
      this.frameBand('accent', w * 0.955, h * 0.955, -L * 0.4985, Math.min(w, h) * 0.011, { d: L * 0.004, c: c * 0.955 });
      this.rcsStation(-L * 0.44, w * 0.5 - c * 0.5, h * 0.5 - c * 0.5, rcsS, { diag: true });
      this.strobe(0, h * 0.53, -L * 0.47, 0.5);
      this.strobe(0, -h * 0.53, -L * 0.47, 0.55);
    } else {
      const r = Math.max(d.r, Math.hypot(ex, ey) * 1.05);
      const sides = d.sides ?? 8;
      // Continuous pressure trunk overlaps both the aft hull and the skirt.
      this.drum('trim', r * 0.5, L * 0.16, -L * 0.355, { sides: 8 });
      this.drum('hull', r, L * 0.1, -L * 0.44, { rTop: r * 0.98, sides });
      // sloped shoulder from the skirt in to the trunk
      this.drum('hull', r * 0.98, L * 0.034, -L * 0.373, { rTop: r * 0.6, sides });
      this.rib('trim', r * 1.03, L * 0.012, -L * 0.396, { sides });
      this.rib('trim', r * 1.03, L * 0.012, -L * 0.484, { sides });
      this.livery(-L * 0.44, L * 0.05, (zc, t) => this.rib('paint', r * 1.015, t, zc, { sides }));
      this.drum('trim', r * 0.95, L * 0.02, -L * 0.49, { sides });
      this.annulus('accent', r * 0.915, r * 0.95, -L * 0.5005, { sides });
      const rr = r * Math.cos(Math.PI / sides) * Math.SQRT1_2;
      this.rcsStation(-L * 0.44, rr, rr, rcsS, { diag: true });
      this.strobe(0, r * 1.04, -L * 0.47, 0.5);
      this.strobe(0, -r * 1.04, -L * 0.47, 0.55);
    }
    // Magnetic nozzles (Nozzle.js). The mouth plane and centres are where
    // SceneManager seats the plumes; everything that glows is ONE mesh.
    const zT = -L * BELL_THROAT_AFT, bl = L * BELL_LENGTH;
    const liners = [];
    for (const [i, p] of seats.entries()) {
      liners.push(...addNozzle(this, { x: p.x, y: p.y, R: bellR, zT, bl, zPlate: -L * 0.5, turn: 0.5 + i * 1.1, lip: BELL_LIP, detail: this.detail }));
      // power bus from the skirt to the throat
      this.drum('barrel', bellR * 0.12, L * 0.05, -L * 0.465, { x: p.x * 0.9, y: p.y * 0.9, sides: 6 });
    }
    // Thrust structure between the bells: a cryogen line linking
    // neighbouring throats just proud of the thrust plate, a coil driver on
    // each bell, and - where the bells ring an empty centre - the reactor's
    // exhaust plug. What the chase camera looks at is machinery, not a
    // blank plate with cones on it.
    // (pipes stop at the bell's outer wall where their aft edge meets it -
    // any deeper and the pipe end shows through the liner)
    const zM = zT - bl * 0.345, wall = bellR * 0.79;
    for (let i = 0; i < seats.length; i++) {
      for (let j = i + 1; j < seats.length; j++) {
        const dx = seats[j].x - seats[i].x, dy = seats[j].y - seats[i].y, dist = Math.hypot(dx, dy);
        if (dist > pitch * 1.25 || dist <= wall * 2.05) continue;
        const ux = dx / dist, uy = dy / dist;
        this.rod('barrel', bellR * 0.11,
          new THREE.Vector3(seats[i].x + ux * wall, seats[i].y + uy * wall, zM),
          new THREE.Vector3(seats[j].x - ux * wall, seats[j].y - uy * wall, zM), { sides: 8, tint: STEEL_TINT });
        this.sphere('trim', bellR * 0.17, seats[i].x + dx / 2, seats[i].y + dy / 2, zM, { ws: 6, hs: 4 });
      }
    }
    let cx = 0, cy = 0;
    for (const p of seats) { cx += p.x / seats.length; cy += p.y / seats.length; }
    const rMin = Math.min(...seats.map(p => Math.hypot(p.x - cx, p.y - cy)));
    for (const p of seats) {
      // pump pod hard against each bell's outer wall: inboard on a ring
      // of bells, dorsal on rows and pairs (no inboard room there)
      const r = Math.hypot(p.x - cx, p.y - cy) || 1;
      const perp = rMin > bellR * 2.1 ? [-(p.x - cx) / r, -(p.y - cy) / r] : [0, 1];
      const px = p.x + perp[0] * bellR * 0.98, py = p.y + perp[1] * bellR * 0.98;
      this.drum('trim', bellR * 0.2, L * 0.022, -L * 0.502, { x: px, y: py, sides: 10 });
      this.drum('barrel', bellR * 0.12, L * 0.008, -L * 0.515, { x: px, y: py, sides: 10 });
    }
    if (seats.length >= 5 && rMin > bellR * 2.1) {
      const rc = (rMin - bellR) * 0.78;
      this.drum('trim', rc, L * 0.016, -L * 0.502, { x: cx, y: cy, sides: 12 });
      this.drum('accent', rc * 0.66, L * 0.004, -L * 0.511, { x: cx, y: cy, sides: 12 });
      const plug = new THREE.ConeGeometry(rc * 0.62, L * 0.04, 16);
      plug.rotateX(-Math.PI / 2);                 // apex aft
      this.add('barrel', plug, this.xf(cx, cy, -L * 0.53), BRONZE_TINT);
      for (const u of [0.35, 0.7]) {
        this.add('barrel', new THREE.TorusGeometry(rc * 0.62 * (1 - u) * 1.04, rc * 0.03, 4, 16),
          this.xf(cx, cy, -L * 0.51 - L * 0.04 * u), STEEL_TINT);
      }
    }
    const linerMesh = new THREE.Mesh(BufferGeometryUtils.mergeGeometries(liners, false), null);
    for (const g of liners) g.dispose();
    linerMesh.name = 'hull_bell_liners';
    this.bellHeat.push(linerMesh);
  }

  // -- assembly -------------------------------------------------------------
  /**
   * The bow a fixed gun is built into. An armoured housing grows out of the
   * bow whose front face (h high) is at `z` and ends in a socket; the gun
   * swings in it about a ball (pivot_range_deg: 30 degrees, the siege gun 20;
   * HullRigs.poseSpinal turns the mesh about spinalJoint). `muzzle` is where
   * the barrel ends, `r` its radius there.
   * The gun lies on the hull's axis so its recoil passes through the centre
   * of mass (src/impact_physics.py): in the old keel mount every shot
   * pitched the nose. It is also a hull part, for debris and picking.
   */
  bowGun(z, muzzle, r, h) {
    // Keep the hull's seeded windows and fittings in place. The former
    // shaft, brake and (on capitals) three collar pairs drew two UV offsets
    // per drum, including the siege gun's retained rear section.
    const siege = this.shipType === 'dreadnought_siege';
    const collars = siege || this.shipType === 'dreadnought';
    const drums = siege ? 7 : collars ? 8 : 2;
    for (let i = 0; i < drums * 2; i++) this.rnd();
    if (collars) for (let i = 0; i < 6; i++) this.tintRnd();
    const joint = z + r * 0.9, reach = (muzzle - joint) / r;
    this.spinalMuzzle = new THREE.Vector3(0, 0, muzzle);
    this.spinalJoint = new THREE.Vector3(0, 0, joint);
    // All three coils stand clear of the ball. Only the capital ships
    // carry the full-diameter coil packs.
    const barrel = coilgunGeometry((reach - 1.5) * r / 0.87, r, {
      heavy: collars, spinal: true, joint: reach * r, sides: BARREL_SIDES.spinal[this.detail > 0 ? 1 : 0]
    }).translate(0, 0, muzzle);
    // The part is for debris and picking; `barrel` is what a whole ship draws.
    const geom = barrelTriangles(barrel, 2);
    geom.computeBoundingBox();
    this.parts.push({ geom, mat: 'barrel', center: geom.boundingBox.getCenter(new THREE.Vector3()), spinal: true, barrel });

    // Socket: its rim closes round the ball a little ahead of the joint. The
    // armour is faceted like the hull, what the gun turns in is round.
    const sides = this.detail > 0 ? 48 : 24;
    this.drum('trim', r * 1.72, r * 0.5, joint + r * 0.1, { rTop: r * 1.42, sides });
    const { rnd, tintRnd } = this;   // (nor may the rest shift them)
    this.rnd = this.tintRnd = () => 0.5;
    this.drum('hull', r * 2.05, r * 5, z - r * 2.15, { open: true });
    this.drum('hull', r * 2.05, r * 0.42, z + r * 0.56, { rTop: r * 1.66, open: true });
    this.rnd = rnd; this.tintRnd = tintRnd;
    // the strobe has no centre-line tip to sit on: it stands on the housing
    const top = Math.max(h / 2, r * 2.05 * Math.cos(Math.PI / 8));
    this.strobe(0, top + 0.01 * this.k, z - this.L * 0.012, 0);
  }

  /** Merge the parts into one mesh per material under `group`. */
  _mergeInto(group, mats, retainParts = false) {
    const byMat = new Map();
    for (const p of this.parts) {
      if (p.spinal) {
        const mesh = coilgunMesh(p.barrel, shadeHull);
        group.userData.spinalCoils = mesh.userData.coils;
        group.userData.spinalGun = mesh;
        group.add(mesh);
        continue;
      }
      if (!byMat.has(p.mat)) byMat.set(p.mat, []);
      byMat.get(p.mat).push(p.geom);
    }
    for (const [key, geoms] of byMat) {
      if (!mats[key]) { console.error('hull material missing:', key); continue; }
      const merged = BufferGeometryUtils.mergeGeometries(geoms, false);
      if (!merged) { console.error('hull merge failed for', key); continue; }
      if (retainParts) {
        // Hits and break-up still need the original part boundaries. These
        // non-indexed, read-only attributes are concatenated in input order,
        // so their CPU views can share the merged mesh's backing storage.
        // Detached debris clones a part before applying any transform.
        for (const [name, attr] of Object.entries(merged.attributes)) {
          let offset = 0;
          for (const geom of geoms) {
            const part = geom.attributes[name];
            const end = offset + part.array.length;
            part.array = attr.array.subarray(offset, end);
            offset = end;
          }
        }
      }
      const mesh = new THREE.Mesh(merged, mats[key]);
      mesh.userData.kitSurface = true;
      mesh.name = `hull_${key}`;
      // ready for the sun shadow pass (lights only cost when it is on)
      mesh.castShadow = SHADOW_MATS.has(key);
      mesh.receiveShadow = SHADOW_MATS.has(key);
      group.add(mesh);
    }
  }

  /**
   * Movable turret: mount (static, on the hull) > yaw > pitch (barrels).
   * Both kinds share the muzzle geometry Projectiles assumes (yaw 0.2 s,
   * pitch pivot (0, 0.32 s, 0.15 s), barrel tips 1.4 s out); a heavy
   * battery is bigger (s), wears an armoured glacis and coil sleeves.
   */
  _buildTurretRig(r, mats) {
    const s = r.s;
    const heavy = r.kind === 'heavy';
    const mount = new THREE.Group();
    mount.position.set(r.x, r.y, r.z);
    mount.rotation.z = r.angle;
    const yaw = new THREE.Group();
    yaw.position.y = s * 0.2;
    mount.add(yaw);
    const yk = new HullKit({ length: this.L, width: this.W }, this.rnd() * 1e6);
    yk.soot = false;
    this._gunhouse(yk, s, heavy);
    yk._mergeInto(yaw, mats);
    const pitch = new THREE.Group();
    pitch.position.set(0, s * 0.32, s * 0.15);
    yaw.add(pitch);
    const pk = new HullKit({ length: this.L, width: this.W }, this.rnd() * 1e6);
    pk.soot = false;
    this._cradle(pk, s, heavy);
    pk._mergeInto(pitch, mats);
    // Twin barrels, each its own group so the one that fired recoils
    // (HullRigs) and the round leaves its muzzle (Projectiles)
    if (!this.barrelModels.has(s)) {
      const barrel = coilgunGeometry(s * 1.245, s * (heavy ? 0.105 : 0.094), { heavy, sides: BARREL_SIDES.turret[this.detail > 0 ? 1 : 0] });
      this.barrelModels.set(s, barrel.translate(0, 0, s * TURRET_MUZZLE_Z));
    }
    const barrel = this.barrelModels.get(s);
    const barrels = TWIN_BARREL_X.map((bx) => {
      const g = new THREE.Group();
      g.name = 'turret_barrel';
      g.position.x = bx * s;
      const mesh = coilgunMesh(barrel, shadeHull, mats);
      g.userData.coils = mesh.userData.coils;
      g.add(mesh);
      pitch.add(g);
      return g;
    });
    return { mount, yaw, pitch, barrels, s, kind: r.kind, yawAngle: 0, pitchAngle: 0.12, pitchZ: pitch.position.z, slot: r.slot };
  }

  /**
   * Gunhouse, in turret-local units of s (y 0 = ring, guns pivot at 0.32,
   * z 0.15). A faceted armour shell that opens at the front between two
   * cheeks, so the cradle and the barrels swing in a real slot; capacitor
   * bustle behind, director head on the roof. Stays inside
   * MountLimits.GUN_HOUSING.
   */
  _gunhouse(yk, s, heavy) {
    const S = (...v) => v.map(x => x * s);
    const w = heavy ? 0.98 : 0.86, h = heavy ? 0.42 : 0.38, y = heavy ? 0.29 : 0.28;
    const upright = (yy) => yk.xf(0, yy * s, 0, Math.PI / 2, 0, 0);
    // bearing: dark race under a light clamp ring
    yk.drum('dark', s * 0.5, s * 0.07, 0, { sides: 16, parent: upright(0.035) });
    // shell: back wall to the slot, then the two cheeks
    const zb = -0.46, zs = 0.04, slot = heavy ? 0.33 : 0.31, cheek = w / 2 - slot;
    yk.taper('hull', ...S(w * 0.86, h * 0.88, w, h, zs - zb, 0, y, zb), { c0: s * 0.11, c1: s * 0.12, cb0: s * 0.05, cb1: s * 0.05 });
    for (const x of [-1, 1]) {
      yk.taperBox('hull', ...S(cheek, h, cheek * 0.62, h * 0.5, heavy ? 0.42 : 0.38, x * (slot + cheek / 2), y, zs));
      // applique plate standing off each flank, and a status light on it
      yk.box('hull', ...S(0.035, h * 0.62, 0.36, x * (w / 2 + 0.005), y - 0.02, -0.17), { bevel: this.detail ? 0.8 : 0 });
      yk.box('accent', ...S(0.008, 0.018, 0.2, x * (w / 2 + 0.024), y + 0.05, -0.17), { bevel: 0 });
    }
    // slot floor
    yk.box('dark', ...S(slot * 2, 0.05, 0.34, 0, 0.1, 0.19), { bevel: 0 });
    if (this.detail === 0) return;             // (low: the shell carries the shape)
    // capacitor bustle with its cooling fins
    yk.box('trim', ...S(w * 0.66, h * 0.66, 0.16, 0, y, zb - 0.05), { bevel: 0.5 });
    for (let i = -2; i <= 2; i++) yk.box('dark', ...S(0.026, h * 0.5, 0.05, i * w * 0.12, y, zb - 0.145), { bevel: 0 });
    // roof: livery panel, then the director with its glass eye
    const roof = y + h / 2;
    yk.box('paint', ...S(w * 0.42, 0.022, 0.3, -w * 0.1, roof, -0.2), { bevel: 0.4 });
    yk.box('dark', ...S(0.17, 0.12, 0.2, w * 0.27, roof + 0.05, -0.12), { bevel: 0.5 });
    yk.box('glass', ...S(0.1, 0.05, 0.012, w * 0.27, roof + 0.06, -0.015), { bevel: 0 });
    if (!heavy) return;
    // rangefinder arms out over the flanks
    for (const x of [-1, 1]) {
      yk.box('trim', ...S(0.15, 0.11, 0.2, x * 0.53, roof - 0.04, -0.3), { bevel: 0.5 });
      yk.box('glass', ...S(0.07, 0.05, 0.012, x * 0.55, roof - 0.035, -0.197), { bevel: 0 });
    }
  }

  /** Gun cradle on the trunnions: a cross drum, and a recoil housing round each breech. */
  _cradle(pk, s, heavy) {
    const S = (...v) => v.map(x => x * s);
    const r = heavy ? 0.17 : 0.15;
    const sides = this.detail ? 24 : 12;
    pk.drum('dark', s * r, s * 0.6, 0, { sides, rot: [0, Math.PI / 2, 0] });
    for (const x of TWIN_BARREL_X) {
      pk.box('trim', ...S(0.235, r * 1.75, 0.26, x, 0, 0.17), { bevel: 0.6 });
      pk.drum('dark', s * (heavy ? 0.135 : 0.122), s * 0.07, s * 0.33, { sides, x: x * s });
    }
    pk.box('hull', ...S(0.13, 0.1, 0.3, 0, r * 0.75, 0.13), { bevel: 0.6 });
  }

  /** PD ball mount: one mesh (sphere, armoured hood, emitter housing, lens barrel). */
  _buildPdRig(r, mats, name) {
    const s = r.s;
    const mount = new THREE.Group();
    mount.position.set(r.x, r.y, r.z);
    mount.rotation.z = r.angle;
    const bk = new HullKit({ length: this.L, width: this.W }, this.rnd() * 1e6);
    bk.soot = false;
    const graphite = [0.105, 0.13, 0.17];
    // (low: the same ball with two thirds of the segments)
    const seg = (n) => (this.detail ? n : Math.round(n * 2 / 3));
    bk.sphere('hull', s * 0.3, 0, 0, 0, { ws: seg(18), hs: seg(12), tint: [0.3, 0.33, 0.38] });
    // Armoured hood over the back of the ball: facets, with a turned rim
    const arc = [0, 24, 48, 70, 84].map(a => [Math.sin(a * Math.PI / 180) * s * 0.335, Math.cos(a * Math.PI / 180) * s * 0.335, [1, 1, 1]]);
    arc.push([s * 0.296, s * 0.035, [0.3, 0.32, 0.36]]);
    bk.add('hull', revolve(arc, seg(12)), bk.xf(0, 0, 0, -Math.PI * 0.86, 0, 0));
    // The seams and pivot caps turn with the ball, in the same draw.
    bk.drum('hull', s * 0.301, s * 0.036, 0, { sides: seg(20), open: true, tint: graphite });
    for (const sign of [-1, 1]) {
      bk.drum('hull', s * 0.134, s * 0.046, 0, { sides: seg(12), x: sign * s * 0.279, rot: [0, Math.PI / 2, 0], tint: graphite });
      bk.drum('hull', s * 0.084, s * 0.02, 0, { sides: seg(12), x: sign * s * 0.3, rot: [0, Math.PI / 2, 0] });
    }
    bk.box('hull', s * 0.2, s * 0.2, s * 0.32, 0, 0, s * 0.24, { bevel: 0.55, tint: graphite });
    bk.drum('hull', s * 0.05, s * 0.34, s * 0.49, { sides: 8, open: true, tint: [0.36, 0.42, 0.51] });
    // Sink a convex optic behind the bezel. The glass catches a moving
    // highlight inside the recorded beam origin at 0.72 s.
    const bezel = [[0.048, 0.645], [0.08, 0.659], [0.08, 0.7], [0.073, 0.71],
      [0.059, 0.71], [0.052, 0.701], [0.052, 0.666]].map(([r, z]) => new THREE.Vector2(s * r, s * z));
    bk.add('hull', new THREE.LatheGeometry(bezel, seg(12)).rotateX(Math.PI / 2), bk.xf(0, 0, 0), graphite);
    const lensBase = s * 0.668, lensDepth = s * 0.018;
    const glass = new THREE.SphereGeometry(1, seg(12), 3, 0, Math.PI * 2, 0, Math.PI / 2)
      .scale(s * 0.053, lensDepth, s * 0.053).rotateX(Math.PI / 2);
    const { position, color } = bk.add('hull', glass, bk.xf(0, 0, lensBase), graphite).attributes;
    for (let i = 0; i < position.count; i++) {
      const t = ((position.getZ(i) - lensBase) / lensDepth) ** 4;
      color.setXYZ(i, 0.01 + 0.025 * t, 0.035 + 0.72 * t, 0.09 + 1.5 * t);
    }
    bk.box('hull', s * 0.14, s * 0.06, s * 0.14, s * 0.2, s * 0.2, -s * 0.05, { bevel: 0.3, seg: 1 });
    const geoms = bk.parts.map(p => p.geom);
    const ball = new THREE.Mesh(BufferGeometryUtils.mergeGeometries(geoms, false), mats.hull);
    for (const g of geoms) g.dispose();
    ball.name = `hull_${name}`;
    ball.castShadow = ball.receiveShadow = true;
    ball.position.y = s * 0.3;
    ball.rotation.order = 'YXZ';
    mount.add(ball);
    return { name, mount, ball, s, yawAngle: 0, pitchAngle: 0.4, phase: this.rnd() };
  }

  /**
   * Torpedo magazine meshes: rack rounds and VLS hatches are instanced
   * (one draw call each), status lamps one more. HullRigs empties them on
   * battle time from the torpedo_launched events.
   */
  _buildMagazine(group, mats, faction) {
    if (!this.magazine.length) return null;
    const entries = this.magazine;
    const s = entries[0].s;
    const kind = entries[0].kind;
    let body, lamp = null;
    const n = entries.length;
    if (kind === 'rack') {
      body = new THREE.InstancedMesh(rackRoundGeometry(s), rackRoundMaterial(), n);
    } else {
      body = new THREE.InstancedMesh(cellHatchGeometry(s, this.texel), mats.hull, n);
      // Narrow status lens in the black inset. It rides with the hatch.
      const lg = new THREE.BoxGeometry(s * 0.052, s * 0.012, s * 0.21);
      lg.translate(-s * 0.266, s * 0.054, -s * 0.117);
      lamp = new THREE.InstancedMesh(lg, new THREE.MeshBasicMaterial({ color: 0xffffff }), n);
      lamp.name = 'hull_magazine_lamp';
    }
    body.name = kind === 'rack' ? 'hull_magazine_rack' : 'hull_magazine_hatch';
    body.castShadow = body.receiveShadow = true;
    const base = [];
    const m = new THREE.Matrix4();
    const one = new THREE.Vector3(1, 1, 1);
    const loaded = new THREE.Color(factionAccent(faction));
    entries.forEach((e, i) => {
      m.compose(e.pos, e.quat, one);
      base.push(m.clone());
      body.setMatrixAt(i, m);
      if (lamp) { lamp.setMatrixAt(i, m); lamp.setColorAt(i, loaded); }
    });
    for (const mesh of [body, lamp]) {
      if (!mesh) continue;
      mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      // decorations for DamageFX's hull raycasts are skipped (instanced)
      group.add(mesh);
    }
    if (lamp) lamp.instanceColor.setUsage(THREE.DynamicDrawUsage);
    const banks = entries.reduce((b, e) => Math.max(b, e.bank + 1), 1);
    // order of each round within its bank (call order)
    const seen = new Array(banks).fill(0);
    const order = entries.map(e => seen[e.bank]++);
    return { kind, entries, order, banks, base, body, lamp, loaded, state: new Float32Array(n).fill(-1) };
  }

  build(group, mats) {
    const faction = mats.faction || this.faction || 'alpha';
    this._mergeInto(group, mats, true);
    if (this.fineKit?.parts.length) {
      this.fineKit._mergeInto(group, mats);
      const mesh = group.children[group.children.length - 1];
      mesh.name = 'hull_fine';
      // own draw, so it can be left out at range (FleetHulls.begin); not
      // plating, so hits and scorch marks look through it
      Object.assign(mesh.userData, { ownDraw: true, damageFx: true, kitSurface: false });
      mesh.castShadow = false;
      group.userData.fineDetail = mesh;
      for (const p of this.fineKit.parts) p.geom.dispose();
    }
    if (this.radiators.length) {
      const radiatorMaterial = finMaterial();
      for (const r of this.radiators) {
        r.material = radiatorMaterial;
        r.kit._mergeInto(r.mesh, { ...mats, radiator: radiatorMaterial });
        for (const p of r.kit.parts) p.geom.dispose();
        group.add(r.mesh);
      }
    }
    for (const liner of this.bellHeat) {
      liner.material = mats.bellHeat;
      group.add(liner);
    }
    // Coilgun turrets map onto the weapon slots after a spinal mount
    const turrets = [];
    this.turretRigs.forEach((r, i) => {
      r.slot = `weapon_${i + (this.hasSpinal ? 1 : 0)}`;
      const rig = this._buildTurretRig(r, mats);
      group.add(rig.mount);
      turrets.push(rig);
    });
    const pds = this.pdRigs.map((r, i) => {
      const rig = this._buildPdRig(r, mats, `pd_${i}`);
      group.add(rig.mount);
      return rig;
    });
    const doors = this.doors.map(d => {
      const geoms = d.kit.parts.map(p => p.geom);
      const mesh = new THREE.Mesh(BufferGeometryUtils.mergeGeometries(geoms, false), mats.hull);
      for (const g of geoms) g.dispose();
      mesh.name = 'hull_launch_door';
      mesh.castShadow = mesh.receiveShadow = true;
      group.add(mesh);
      return { mesh, bank: d.bank, slide: d.slide, closed: new THREE.Vector3() };
    });
    const magazine = this._buildMagazine(group, mats, faction);
    // Nav lamps: one Points draw call; 'faction' lamps take the livery accent
    const accent = factionAccent(faction);
    for (const l of this.lamps) if (l.color === 'faction') l.color = accent;
    const lights = buildHullLights(group, this.lamps);
    const type = group.userData.shipType || this.shipType;
    const placements = this.markings.concat(flankDetails(type, this.L, this.W));
    const markings = buildMarkings(group, placements, hullCode(type, group.name), faction);
    const floods = buildFloodlights(group, this.floods);

    group.userData.parts = this.parts;
    group.userData.radiators = this.radiators.map(r => r.mesh);
    group.userData.radiatorMaterials = [...new Set(this.radiators.map(r => r.material))];
    group.userData.bellHeat = this.bellHeat;
    // Lamps are HullLights now; an empty list keeps legacy sprite loops inert
    group.userData.navLights = [];
    group.userData.hullLights = lights;
    group.userData.hullMarkings = markings;
    group.userData.floodlights = floods;
    // `turrets` stays unset so the legacy nearest-enemy loop in
    // SceneManager.updateShip skips; HullRigs drives gunTurrets instead
    group.userData.gunTurrets = turrets;
    group.userData.barrelModels = [...this.barrelModels.values()];
    group.userData.pdTurrets = pds;
    group.userData.pdMounts = pds.map(r => ({
      name: r.name, pos: r.mount.position.clone().add(new THREE.Vector3(0, r.s * 0.3, 0).applyAxisAngle(new THREE.Vector3(0, 0, 1), r.mount.rotation.z))
    }));
    group.userData.launchDoors = doors;
    group.userData.magazine = magazine;
    group.userData.rcsMounts = this.rcsMounts;
    group.userData.reactorPos = this.reactorPos;
    group.userData.spinalMuzzle = this.spinalMuzzle;
    group.userData.spinalJoint = this.spinalJoint;
    group.userData.materials = mats;
  }
}

// ---------------------------------------------------------------------------
// Magazine round geometry (instanced): a stowed Trident on its rail
// ---------------------------------------------------------------------------
// One instanced part, including the reveal around the inset, hinge knuckles
// and the socket for the status lens. Local +X is the existing hinge line.
export function cellHatchGeometry(s, texel = TEXEL) {
  const parts = [];
  function plate(w, h, d, x, y, z, tone, bevel = 0) {
    const g = bevel ? chamferBoxGeometry(w, h, d, bevel, () => 0)
      : new THREE.BoxGeometry(w, h, d).toNonIndexed();
    g.translate(x, y, z).scale(s, s, s);
    const { position: p, uv } = g.attributes;
    const colors = new THREE.BufferAttribute(new Float32Array(p.count * 3), 3);
    for (let i = 0; i < p.count; i++) {
      uv.setXY(i, 0.72 + p.getZ(i) * texel, 0.27 + p.getX(i) * texel);
      colors.setXYZ(i, tone, tone, tone);
    }
    g.setAttribute('color', colors);
    parts.push(g);
  }
  plate(0.9, 0.07, 0.9, 0, -0.015, 0, 0.39, 0.024);
  plate(0.75, 0.032, 0.8, -0.04, 0.034, 0, 0.85, 0.015);
  plate(0.112, 0.008, 0.36, -0.266, 0.051, -0.117, 0.055);
  for (const sign of [-1, 1]) {
    plate(0.11, 0.047, 0.175, 0.386, 0.015, sign * 0.241, 0.68);
  }
  plate(0.058, 0.008, 0.76, 0.215, 0.052, 0, 0.18);
  for (let i = 0; i < 4; i++) plate(0.11, 0.008, 0.021, 0.116, 0.052, 0.12 + i * 0.05, 0.22);
  return BufferGeometryUtils.mergeGeometries(parts, false);
}

let _rackMaterial = null;
function rackRoundMaterial() {
  return _rackMaterial ||= new THREE.MeshStandardMaterial({ vertexColors: true, metalness: 0.7, roughness: 0.38 });
}

/** Torpedo body for a rack: tank, penetrator, ogive nose, bell; length ~s*6. */
function rackRoundGeometry(s) {
  const R = s * 0.5;
  const parts = [];
  const add = (g, color, z) => {
    if (g.index) g = g.toNonIndexed();
    g.rotateX(Math.PI / 2);
    g.translate(0, 0, z);
    const c = new THREE.Color(color);
    const n = g.attributes.position.count;
    const col = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) { col[i * 3] = c.r; col[i * 3 + 1] = c.g; col[i * 3 + 2] = c.b; }
    g.setAttribute('color', new THREE.BufferAttribute(col, 3));
    g.deleteAttribute('uv');
    parts.push(g);
  };
  add(new THREE.CylinderGeometry(R, R, s * 3.6, 14, 1, false), 0xa7afb8, -s * 0.6);
  add(new THREE.CylinderGeometry(R, R, s * 1.2, 14, 1, true), 0x6a737d, s * 1.8);
  const profile = points => new THREE.LatheGeometry(points.map(([r, z]) => new THREE.Vector2(R * r, s * z)), 14);
  add(profile([[1, 2.4], [0.94, 2.68], [0.72, 3.02], [0.38, 3.3]]), 0x626e80, 0);
  add(profile([[0.38, 3.3], [0.24, 3.38], [0, 3.4]]), 0x183754, 0);
  add(profile([[0.56, -2.4], [0.82, -2.9], [0.93, -2.9], [0.64, -2.4]]), 0x262b31, 0);
  for (const z of [-2.26, -1.96, 1.38, 2.32]) {
    add(new THREE.CylinderGeometry(R * 1.015, R * 1.015, s * 0.065, 14, 1, true), 0x303b49, s * z);
  }
  add(new THREE.CylinderGeometry(R * 1.04, R * 1.04, s * 0.12, 14, 1, true), 0xc2a978, s * 1.2);
  return BufferGeometryUtils.mergeGeometries(parts, false);
}

// ---------------------------------------------------------------------------
// Class hulls
//
// Expanse rules: the ship is a tower stacked along its thrust axis. Decks
// are perpendicular to the drive, so windows ring the hull; there is no
// naval bridge superstructure - command spaces are inside, marked by a
// lit ops-deck band near the nose, and only sensors break the skin.
//
// Each class has its own frontal outline (the aspect an enemy sees):
// corvette hex needle, frigate sensor dome on a gun head, destroyer chisel,
// cruiser blunt octagon, torpedo cruiser a short shield cap ringed by its
// launcher banks, battlecruiser a vertical knife, battleship a wide flat
// chisel, dreadnought a stepped citadel over its keel ram. Weapons sit
// where data/fleet_ships.json mounts them (dorsal/ventral/port/starboard,
// fore/aft) and are drawn at their absolute size.
// ---------------------------------------------------------------------------

/** Corvette: torpedo boat - hex hull on a bare torch, 8 rounds on rails. */
function hullCorvette(k) {
  const L = k.L, W = k.W;
  const R = W * 0.36;                          // hex: chines at +-R, flat decks
  const deck = R * Math.cos(Math.PI / 6);      // at +-0.866 R
  k.drum('hull', R, L * 0.64, -L * 0.02, { sides: 6 });
  for (const z of [-L * 0.25, -L * 0.07, L * 0.11]) k.rib('trim', R * 1.03, L * 0.012, z, { sides: 6 });
  k.graphite(() => k.noseCap({ z0: L * 0.3, len: L * 0.15, r: R, sides: 6, taper: 0.3, layers: 3, step: 0.97 }));
  // Raised dorsal spine (machinery, PD, sensors) with the livery stripe
  const spineY = deck + W * 0.035;
  k.box('hull', R * 0.92, W * 0.07, L * 0.42, 0, deck, -L * 0.07, { bevel: 0.4 });
  // (the stripe breaks for the hull code, painted on the bare deck)
  const codeZ = -L * 0.045, codeH = W * 0.09;
  k.spineStripe(spineY, -L * 0.27, codeZ - codeH * 2 - L * 0.008, R * 0.62);
  k.spineStripe(spineY, codeZ + codeH * 2 + L * 0.008, L * 0.12, R * 0.62);
  k.graphite(() => k.box('hull', R * 0.8, W * 0.05, L * 0.3, 0, -deck, -L * 0.08, { bevel: 0.4 }));
  // ops deck forward, crew decks aft
  k.rib('accent', R * 1.012, L * 0.006, L * 0.26, { sides: 6 });
  k.opsZ = L * 0.2;
  for (const z of [L * 0.2, L * 0.02, -L * 0.16]) k.deckRing(R, z, { sides: 6 });
  // Torpedo rails: 2 x 2 rounds on each chine (the 8-round magazine of the
  // nose launcher), noses forward in open cradles. Each round
  // leaves its rail when it is fired (HullRigs), sides alternating.
  const rs = 0.15 * k.k;                       // round diameter (~6.3 rs long)
  const zr = L * 0.17;
  for (const sx of [1, -1]) {
    k.box('trim', rs * 0.5, rs * 2.6, L * 0.2, sx * (R + rs * 0.1), 0, zr, { bevel: 0.3 });
    // Open frames keep the empty rows legible after the rounds depart.
    const x = sx * (R + rs * 1.31);
    k.box('dark', rs * 2.6, rs * 0.13, rs * 4.65, x, 0, zr, { bevel: 0 });
    for (const dz of [-0.07, 0.07]) {
      const z = zr + dz * L;
      for (const edge of [-1, 1]) {
        k.box('trim', rs * 2.62, rs * 0.17, rs * 0.35, x, edge * rs * 1.16, z, { bevel: 0.55 });
        k.box('hazard', rs * 0.32, rs * 0.04, rs * 0.32, x + sx * rs * 0.96, edge * rs * 1.255, z, { bevel: 0 });
      }
      k.box('trim', rs * 0.18, rs * 2.36, rs * 0.32, sx * (R + rs * 2.51), 0, z, { bevel: 0.5 });
      k.box('paint', rs * 0.08, rs * 0.52, rs * 0.26, sx * (R + rs * 2.62), 0, z, { bevel: 0 });
    }
  }
  for (const col of [1.95, 0.8]) {
    for (const row of [0.6, -0.6]) {
      for (const sx of [1, -1]) {
        k.magazineRound('rack', 0, k.xf(sx * (R + rs * col), row * rs, zr), rs);
      }
    }
  }
  // dorsal PD aft (pd_0), sensors, mast
  // one turret: amidships on a tall pedestal, so its hemisphere reaches the
  // nose and the stern past the hull (the ventral hemisphere stays open)
  k.pd(0, W * 0.406, L * 0.12, 0, { raise: 1.2 });
  k.sensorCluster(0.3 * k.k, 0, spineY, L * 0.04);
  k.mast(k.mastH * 0.8, R * 0.28, spineY, -L * 0.125, 0.15);   // aft of the code
  k.greebles('-y', -deck - W * 0.025, [-R * 0.3, R * 0.3], [-L * 0.22, L * 0.04], 6, W * 0.04, W * 0.07);
  k.runningLights(R * 1.02, 0, L * 0.295);
  k.marking(0, spineY, codeZ, codeH, '+y', { scale: 1 });   // (its slot between the stripes is exact)
  k.rcsStation(L * 0.235, R * 0.72, R * 0.46, k.rcsS, { diag: true });
  k.strobe(0, 0, L * 0.455, 0);
  k.formationLamp(0, spineY + W * 0.04, L * 0.12);
  k.formationLamp(0, -deck - W * 0.03, L * 0.0);
  const rad = k.radiatorSize(2, { maxSpan: W * 1.25, maxLen: L * 0.34 });
  const rz = -L * 0.335 + rad.len / 2;
  k.radiator(rad.span, rad.len, R, 0, rz, -Math.PI / 2);
  k.radiator(rad.span, rad.len, -R, 0, rz, Math.PI / 2);
  // Class identity: a swept ventral keel blade in livery (the smallest hull
  // carries the boldest colour) and a long sensor lance over the bow -
  // a torpedo boat reads as a dart, not a small cruiser.
  {
    const g = taperBoxGeometry(W * 0.04, L * 0.24, W * 0.022, L * 0.09, W * 0.34, k.rnd, k.texel);
    const m = k.xf(0, -deck - W * 0.02, -L * 0.19, Math.PI / 2, 0, 0);
    const shear = new THREE.Matrix4();
    shear.elements[6] = 0.75;                    // z += 0.75 y: swept aft going down
    k.add('paint', g, shear.multiply(m));
    k.box('trim', W * 0.07, W * 0.05, L * 0.26, 0, -deck - W * 0.03, -L * 0.19, { bevel: 0.4 });
    const a = new THREE.Vector3(R * 0.2, spineY + W * 0.02, L * 0.1);
    const b = new THREE.Vector3(R * 0.2, spineY + W * 0.02, L * 0.5);
    k.rod('barrel', W * 0.012, a, b);
    k.box('trim', W * 0.05, W * 0.05, L * 0.03, R * 0.2, spineY + W * 0.01, L * 0.125, { bevel: 0.3 });
    k.drum('trim', W * 0.022, L * 0.03, L * 0.45, { x: R * 0.2, y: spineY + W * 0.02, sides: 8 });
    k.drum('glass', W * 0.016, L * 0.012, L * 0.502, { x: R * 0.2, y: spineY + W * 0.02, sides: 8 });
  }
  k.drive = { shape: 'torch', z: -L * 0.35, r: R };
  k.reactorPos.set(0, 0, -L * 0.42);
}

/** Frigate: escort - gun head with a sensor dome on a truss neck, ribbed drum. */
function hullFrigate(k) {
  const L = k.L, W = k.W;
  const hw = W * 0.62, hh = W * 0.56;
  // Sensor head carrying the nose battery (weapon_0)
  const ch = W * 0.07;                         // head shoulders (the gun pad fills the top flat)
  k.section('hull', hw, hh, L * 0.2, 0, 0, L * 0.33, { ct: ch });
  const domeZ = k.wedgeBow({ z0: L * 0.43, len: L * 0.06, w: hw, h: hh, c: ch, tw: 0.78, th: 0.78, tip: 'dome' });
  k.frameBand('trim', hw * 1.02, hh * 1.02, L * 0.235, L * 0.012, { c: ch * 1.02 });
  k.opsBand(hw, hh, L * 0.41, W * 0.012, ch);
  k.deckBand(hw, hh, L * 0.3, { top: false, c: ch });
  k.box('trim', hw * 0.78, W * 0.05, L * 0.12, 0, hh / 2 + W * 0.02, L * 0.34, { bevel: 0.3 });
  k.turret('coilgun', 0, hh / 2 + W * 0.045, L * 0.35);
  k.mast(k.mastH * 0.75, hw * 0.3, hh / 2, L * 0.25, -0.2);
  // Truss neck
  k.truss('trim', W * 0.16, L * 0.15, L * 0.165);
  k.pipe('barrel', W * 0.03, L * 0.16, 0, -W * 0.1, L * 0.165, { clamps: 2 });
  // Ribbed drum body; hull codes on its flank flats
  const R = W * 0.36, ap = R * Math.cos(Math.PI / 8);
  k.graphite(() => k.drum('hull', R, L * 0.47, -L * 0.125));
  for (let i = 0; i < 4; i++) k.rib('trim', R * 1.04, L * 0.012, -L * 0.31 + i * L * 0.13);
  for (let i = 0; i < 3; i++) {
    const z = -L * 0.245 + i * L * 0.13;
    k.deckRing(R, z, { skipFaces: i === 2 ? [0, 4, 6] : [6] });
  }
  // Codes in the slot between the radiator cassette lids (front edge at
  // -0.014 L) and the fore rib (0.074 L); the floodlight sits on the rib
  // and shines aft, since the cassette walls the slot in behind
  k.markings2(ap, 0, L * 0.03, W * 0.09, { flood: 'fore' });
  // Comms boom where the old billboard fin stood
  k.boom(k.mastH * 1.5, 0, ap, -L * 0.02);
  k.spineStripe(ap, -L * 0.33, -L * 0.07, R * 0.5);
  // PD aft: dorsal pd_0, ventral pd_1
  // dorsal aft / ventral forward on raised barbettes: between them every
  // bearing is covered and each sees along the hull to the far end
  k.pd(0, W * 0.333, -L * 0.32, 0, { raise: 0.6 });
  k.pd(0, -W * 0.28, L * 0.32, Math.PI, { raise: 0.6 });
  k.greebles('-y', -ap, [-W * 0.18, W * 0.18], [-L * 0.32, -L * 0.25], 4, W * 0.04, W * 0.08);
  k.greebles('-y', -ap, [-W * 0.18, W * 0.18], [-L * 0.14, L * 0.08], 5, W * 0.04, W * 0.08);
  k.sensorCluster(0.28 * k.k, 0, ap, L * 0.06);
  k.runningLights(hw / 2 + 0.01, 0, L * 0.4);
  k.rcsStation(L * 0.28, hw * 0.5 - ch * 0.5, hh * 0.5 - ch * 0.5, k.rcsS, { diag: true });
  // strobe on the crown of the sensor dome (radius 0.85 x the 0.39 hh tip)
  k.strobe(0, 0, domeZ + hh * 0.39 * 0.75 + k.lampS * 0.3, 0);
  k.formationLamp(0, -ap - W * 0.02, -L * 0.1);
  const rad = k.radiatorSize(2, { maxSpan: W * 1.4, maxLen: L * 0.32 });
  k.radiator(rad.span, rad.len, ap, 0, -L * 0.36 + rad.len / 2 + L * 0.01, -Math.PI / 2);
  k.radiator(rad.span, rad.len, -ap, 0, -L * 0.36 + rad.len / 2 + L * 0.01, Math.PI / 2);
  // Gun head faired back onto the neck truss instead of ending as a brick
  k.taper('hull', hw, hh, hw * 0.56, hh * 0.6, L * 0.045, 0, 0, L * 0.23, { c0: ch, dir: -1 });
  // Escort role: a second array boom under the keel - with the dorsal
  // one, the antenna cross that marks the fleet's air-defence picket
  k.boom(k.mastH * 1.25, 0, -ap, -L * 0.03, { lean: Math.PI });
  k.drive = { shape: 'torch', z: -L * 0.365, r: R };
  k.reactorPos.set(0, 0, -L * 0.42);
}

/** Destroyer: box sections, spinal coiler through the chisel bow. */
function hullDestroyer(k) {
  const L = k.L, W = k.W;
  k.hasSpinal = true;
  const fw = W * 0.6, fh = W * 0.54, aw = W * 0.7, ah = W * 0.62;
  // Shouldered sections (flat faces for the mounts, sloped armour between);
  // the aft hull keeps a squarer keel for the ventral PD and the keel beam
  const cf = k.shoulder(fw, fh), ca = k.shoulder(aw, ah), cab = ca * 0.45;
  k.section('hull', fw, fh, L * 0.32, 0, 0, L * 0.2);
  k.wedgeBow({ z0: L * 0.36, len: L * 0.14, w: fw, h: fh, tw: 0.8, th: 0.42 });
  k.graphite(() => k.section('hull', aw, ah, L * 0.4, 0, 0, -L * 0.16, { cb: cab }));
  k.taper('hull', aw, ah, fw, fh, L * 0.032, 0, 0, L * 0.04, { c0: ca, cb0: cab, c1: cf });
  k.section('trim', aw * 1.03, ah * 1.03, L * 0.03, 0, 0, L * 0.04, { ct: ca * 1.03, cb: cab * 1.03 }); // frame band
  // Spinal coilgun on the axis, muzzle proud of the chisel; keel beam below
  // (WeaponTimeline's SPINAL_MUZZLE default: 0.65 L)
  k.box('accent', W * 0.07, W * 0.04, L * 0.68, 0, -W * 0.31, L * 0.0, { bevel: 0 });
  k.box('trim', W * 0.15, W * 0.1, L * 0.7, 0, -W * 0.29, -L * 0.01, { bevel: 0.3 });
  k.bowGun(L * 0.5, L * 0.65, W * 0.085, fh * 0.42);
  // flank armour + pipes
  for (const sx of [-1, 1]) {
    k.armorBelt(W * 0.06, W * 0.4, L * 0.3, sx * W * 0.36, W * 0.02, -L * 0.2, { face: sx > 0 ? '+x' : '-x' });
    k.armorBelt(W * 0.05, W * 0.32, L * 0.26, sx * W * 0.31, 0, L * 0.18, { face: sx > 0 ? '+x' : '-x', mat: 'paint' });
    k.pipe('barrel', W * 0.02, L * 0.3, sx * W * 0.37, -W * 0.18, -L * 0.18, { clamps: 3 });
  }
  // deck rings: ops deck at the forward section, crew decks aft
  k.opsBand(fw, fh, L * 0.33, W * 0.012, cf);
  k.deckBand(fw, fh, L * 0.29, { bottom: false, c: cf });
  k.deckBand(fw, fh, L * 0.085, { bottom: false, c: cf });
  k.deckBand(aw, ah, -L * 0.07, { bottom: false, c: ca });
  k.deckBand(aw, ah, -L * 0.26, { bottom: false, c: ca });
  // Sensors amidships, no tower
  k.sensorCluster(0.36 * k.k, -W * 0.14, ah / 2, -L * 0.04);
  k.mast(k.mastH, W * 0.2, ah / 2, -L * 0.12, 0.1);
  // weapon_1: dorsal battery behind the spinal mount (weapon_0)
  k.turret('coilgun', 0, fh / 2, L * 0.19);
  // PD aft: dorsal pd_0, ventral pd_1 (clear of the keel beam)
  // dorsal mast on the aft hull, tall enough to look over the battery at
  // the bow and over the engine block astern (and far enough aft to stay
  // out of the battery's field); ventral pedestal off the keel line, clear
  // of the keel beam. Between them no cell of the nose or stern cone is
  // left without a turret (ships meet torpedo salvos nose-on)
  k.pd(0, ah / 2, -L * 0.16, 0, { raise: 1.8 });
  k.pd(W * 0.2, -ah / 2, -L * 0.2, Math.PI, { raise: 0.9 });
  k.spineStripe(ah / 2, -L * 0.35, -L * 0.15, W * 0.22);
  k.greebles('+y', ah / 2, [W * 0.12, W * 0.2], [-L * 0.34, -L * 0.14], 5, W * 0.04, W * 0.07);
  k.greebles('+y', ah / 2, [-W * 0.2, -W * 0.12], [-L * 0.34, -L * 0.14], 5, W * 0.04, W * 0.07);
  k.greebles('+y', fh / 2, [-W * 0.17, -W * 0.07], [L * 0.09, L * 0.13], 3, W * 0.03, W * 0.06);
  k.runningLights(W * 0.405, W * 0.1, -L * 0.1);
  k.markings2(W * 0.335, 0, L * 0.15, W * 0.08);
  k.rcsStation(L * 0.3, fw / 2 - cf / 2, fh / 2 - cf / 2, k.rcsS, { diag: true });
  k.formationLamp(W * 0.2, ah / 2 + 0.02, -L * 0.35);
  k.formationLamp(-W * 0.2, ah / 2 + 0.02, -L * 0.35);
  const rad = k.radiatorSize(2, { maxSpan: W * 1.1, maxLen: L * 0.3 });
  k.radiator(rad.span, rad.len, -W * 0.36, 0, -L * 0.36 + rad.len / 2 + L * 0.015, -Math.PI / 2);
  k.radiator(rad.span, rad.len, W * 0.36, 0, -L * 0.36 + rad.len / 2 + L * 0.015, Math.PI / 2);
  k.drive = { shape: 'box', w: aw * 1.02, h: ah * 1.02 };
  k.reactorPos.set(0, 0, -L * 0.3);
}

/** Cruiser: armoured collar, stepped octagonal bow, ribbed drum, reactor aft. */
function hullCruiser(k, opts = {}) {
  const L = k.L, W = k.W;
  const torpedo = !!opts.torpedo;
  k.hasSpinal = !torpedo;
  const Rc = W * 0.5, R = W * 0.44, ap = R * Math.cos(Math.PI / 8);
  k.drum('trim', Rc, L * 0.16, L * 0.28);
  k.livery(L * 0.285, L * 0.075, (zc, t) => k.rib('paint', Rc * 1.06, t, zc));
  k.opsDeck(Rc, L * 0.215);
  if (torpedo) k.noseCap({ z0: L * 0.36, len: L * 0.09, r: Rc, sides: 8, taper: 0.74, layers: 2, step: 0.96 });
  else k.noseCap({ z0: L * 0.36, len: L * 0.14, r: Rc, sides: 8, taper: 0.42, layers: 3, step: 0.96, tip: null });
  const body = () => k.drum('hull', R, L * 0.5, -L * 0.02);
  if (torpedo) k.graphite(body); else body();
  for (let i = 0; i < 5; i++) k.rib('trim', R * 1.035, L * 0.014, -L * 0.24 + i * L * 0.11);
  // Hull codes sit on the flank flats of one deck ring (no windows there)
  const markRing = 1;
  for (let i = 0; i < 4; i++) {
    const skip = torpedo ? [0, 2, 4, 6] : [6];
    if (i === markRing) skip.push(0, 4);
    k.deckRing(R, -L * 0.185 + i * L * 0.11, { skipFaces: skip });
  }
  if (!torpedo) k.markings2(ap, 0, -L * 0.185 + markRing * L * 0.11, W * 0.075);
  // Reactor drum with warning ring and coolant manifolds
  k.graphite(() => k.drum('hull', W * 0.36, L * 0.14, -L * 0.32));
  k.drum('accent', W * 0.375, L * 0.015, -L * 0.32);
  k.rib('trim', W * 0.38, L * 0.02, -L * 0.26);
  k.rib('trim', W * 0.38, L * 0.02, -L * 0.38);
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * Math.PI * 2;
    k.pipe('barrel', W * 0.022, L * 0.18, Math.cos(a) * W * 0.4, Math.sin(a) * W * 0.4, -L * 0.3, { clamps: 2 });
  }
  if (!torpedo) {
    // Spinal on the axis, out through the nose cap (SPINAL_MUZZLE cruiser: 0.65 L)
    k.box('accent', W * 0.06, W * 0.04, L * 0.7, 0, -W * 0.42, L * 0.05, { bevel: 0 });
    k.box('trim', W * 0.14, W * 0.1, L * 0.72, 0, -W * 0.4, L * 0.03, { bevel: 0.3 });
    k.bowGun(L * 0.5, L * 0.65, W * 0.08, Rc * 0.84);
    // weapon_1 port (+X), weapon_2 starboard (-X) batteries
    k.turret('coilgun', ap, 0, L * 0.15, -Math.PI / 2);
    k.turret('coilgun', -ap, 0, L * 0.15, Math.PI / 2);
    // gun decks: an armoured apron ahead of each flank battery, faired into
    // the collar, and a blast ramp behind it - the batteries sit in the
    // hull's lines instead of standing on a bare drum
    for (const sx of [1, -1]) {
      const P = k.xf(sx * ap, 0, L * 0.15, 0, 0, -sx * Math.PI / 2);
      k.taper('hull', W * 0.3, W * 0.09, W * 0.16, W * 0.02, L * 0.06, 0, W * 0.03, -L * 0.043,
        { c0: W * 0.035, cb0: 0, c1: W * 0.01, cb1: 0, dy: -W * 0.025, dir: -1, parent: P });
      k.taper('hull', W * 0.3, W * 0.09, W * 0.3, W * 0.12, L * 0.012, 0, W * 0.03, L * 0.043,
        { c0: W * 0.035, cb0: 0, c1: W * 0.04, cb1: 0, dy: W * 0.015, parent: P });
    }
    // PD aft: dorsal pd_0, ventral pd_1
    // dorsal on the bow, ventral aft, both raised: full sphere between them
    k.pd(0, W * 0.473, L * 0.36, 0, { raise: 0.6 });
    k.pd(0, -W * 0.45, -L * 0.28, Math.PI, { raise: 0.6 });
    k.spineStripe(ap, -L * 0.26, -L * 0.2, W * 0.2);
  }
  // On the carrier, keep the mast and dishes clear of the moving doors.
  k.sensorCluster(0.4 * k.k, torpedo ? -0.044 * W : 0, ap, L * (torpedo ? -0.18 : 0.06));
  k.mast(k.mastH * 1.1, W * 0.14, ap, L * (torpedo ? -0.18 : -0.03), -0.12);
  k.greebles('+y', ap, [-W * 0.2, W * 0.2], [-L * 0.24, -L * 0.2], 3, W * 0.035, W * 0.07);
  k.greebles('-y', -ap, [-W * 0.2, W * 0.2], [-L * 0.24, -L * 0.12], torpedo ? 6 : 3, W * 0.035, W * 0.07);
  // (the torpedo cruiser's flank banks cover the drum flats: its running
  // lights go on the collar, ahead of the livery band)
  if (torpedo) k.runningLights(Rc * Math.cos(Math.PI / 8) + 0.01, 0, L * 0.34);
  else k.runningLights(ap + 0.01, 0, L * 0.05);
  k.rcsStation(L * 0.172, W * 0.287, W * 0.287, k.rcsS, { diag: true });
  if (torpedo) k.strobe(0, 0, L * 0.452, 0);
  k.formationLamp(0, Rc + 0.02, L * 0.24);
  k.formationLamp(0, -Rc - 0.02, L * 0.24);
  // Four radiator wings in an X around the aft drum
  const rad = k.radiatorSize(4, { maxSpan: W * 0.6, maxLen: L * 0.2 });
  for (const a of [0.785, 2.356, -2.356, -0.785]) {
    k.radiator(rad.span, rad.len, Math.sin(a) * -W * 0.34, Math.cos(a) * W * 0.34, -L * 0.15, a);
  }
  k.drive = { shape: 'drum', r: W * 0.46 };
  k.reactorPos.set(0, 0, -L * 0.32);
}

/**
 * Torpedo cruiser: the cruiser drum wearing four raised VLS banks (one per
 * launcher) of 2 x 6 cells - 48 rounds, the fleet_ships magazine (4 x 12).
 * Each cell's hatch swings up as its round fires and stays open over the
 * dark, empty tube; its status lamp goes from the faction colour to dark.
 * The banks turn the drum's octagon into a cross: a different silhouette
 * from the gun cruiser.
 */
function hullTorpedoCruiser(k) {
  const L = k.L, W = k.W;
  hullCruiser(k, { torpedo: true });
  const R = W * 0.44, ap = R * Math.cos(Math.PI / 8);
  const cs = W * 0.17;                          // cell (hatch) size
  const bank = (z, angle, bi) => {
    const P = k.xf(-Math.sin(angle) * ap, Math.cos(angle) * ap, z, 0, 0, angle);
    const top = W * 0.2;
    k.box('trim', W * 0.62, W * 0.1, L * 0.36, 0, W * 0.03, 0, { bevel: 0.2, parent: P });
    // blast ramp fairing the bank's aft end down to the hull: the banks
    // read as armoured launcher boxes built into the ship, not crates on it
    k.taper('hull', W * 0.5, W * 0.2, W * 0.34, W * 0.06, L * 0.045, 0, W * 0.1, -L * 0.17,
      { c0: W * 0.05, cb0: 0, c1: W * 0.02, cb1: 0, dy: -W * 0.07, dir: -1, parent: P });
    // Sink the face between two sloping shoulders. Three shorter panels
    // break up each long flank and carry the ship's livery onto the bank.
    k.section('trim', W * 0.5, W * 0.13, L * 0.34, 0, W * 0.13, 0,
      { ct: W * 0.04, cb: 0, parent: P });
    for (const ex of [-1, 1]) {
      for (let j = -1; j <= 1; j++) {
        k.box(j === -1 ? 'paint' : 'hull', W * 0.09, W * 0.13, L * 0.108,
          ex * W * 0.27, W * 0.09, j * L * 0.111, { bevel: 0.3, rot: [0, 0, -ex * 0.55], parent: P });
      }
      k.box('hull', W * 0.03, W * 0.033, L * 0.33, ex * W * 0.213, top - W * 0.009, 0, { bevel: 0.45, parent: P });
      for (const ez of [-1, 1]) {
        k.box('hazard', W * 0.023, W * 0.004, L * 0.026, ex * W * 0.213, top + W * 0.009, ez * L * 0.146, { bevel: 0, parent: P });
      }
    }
    k.box('hull', W * 0.022, W * 0.02, L * 0.31, 0, top, 0, { bevel: 0.5, parent: P });
    for (const ez of [-1, 1]) k.box('hull', W * 0.4, W * 0.026, W * 0.035, 0, top - W * 0.004, ez * L * 0.161, { bevel: 0.5, parent: P });
    for (let row = 0; row < 6; row++) {
      for (let col = 0; col < 2; col++) {
        const cx = (col - 0.5) * W * 0.2, cz = (2.5 - row) * L * 0.052;
        const seat = k.xf(cx, top, cz, 0, 0, 0, P);
        k.box('dark', cs * 0.99, cs * 0.04, cs * 1.08, 0, -cs * 0.027, 0, { bevel: 0, parent: seat });
        const rim = new THREE.RingGeometry(cs * 0.285, cs * 0.385, 16).rotateX(-Math.PI / 2);
        k.add('hull', rim, seat, [0.52, 0.55, 0.61]);
        const well = new THREE.CircleGeometry(cs * 0.285, 16).rotateX(-Math.PI / 2);
        well.attributes.position.setY(0, -cs * 0.006);
        well.computeVertexNormals();
        k.add('dark', well, seat, [0.07, 0.07, 0.08]);
        // the hatch (instanced), turned so its hinge edge (local +X) is
        // outboard: the two columns open away from each other
        k.magazineRound('cell', bi, k.xf(cx, top + cs * 0.06, cz, 0, col ? 0 : Math.PI, 0, P), cs, { hinge: true });
      }
    }
  };
  // Dorsal/ventral banks forward, flank banks further aft: the corners
  // clear each other, and the drum's flank flats stay bare between the
  // flank banks (ending 0.11 L) and the collar rib (0.193 L)
  bank(L * 0.04, 0, 0);
  bank(L * 0.04, Math.PI, 1);
  bank(-L * 0.07, -Math.PI / 2, 2);
  bank(-L * 0.07, Math.PI / 2, 3);
  // Hull codes on those bare flats, lit from the collar step (the bank
  // walls the slot in behind them)
  k.markings2(ap, 0, L * 0.148, W * 0.075, { flood: 'fore' });
  // Four PD balls round the collar (pd_0..pd_3)
  const pr = W * 0.48 * Math.SQRT1_2;
  // shoulder mounts between the cell banks, diagonal pairs fore and aft:
  // two turrets bear on every broadside, the bow and the stern
  // the aft pair stands on tall barbettes on the waist so it sees astern
  // over the engine block (a torpedo boat running from a salvo shows its tail)
  const pa = W * 0.245;
  k.pd(W * 0.3345, W * 0.3345, L * 0.36, -Math.PI / 4, { raise: 0.6 });
  k.pd(-pa, pa, -L * 0.32, Math.PI / 4, { raise: 1.8 });
  k.pd(pa, -pa, -L * 0.32, -Math.PI * 0.75, { raise: 1.8 });
  k.pd(-W * 0.3345, -W * 0.3345, L * 0.36, Math.PI * 0.75, { raise: 0.6 });
}

/** Battlecruiser: stretched racer - knife bow, split hull, open waist truss. */
function hullBattlecruiser(k) {
  const L = k.L, W = k.W;
  k.hasSpinal = true;
  const fw = W * 0.5, fh = W * 0.44, aw = W * 0.62, ah = W * 0.54;
  const cf = k.shoulder(fw, fh), ca = k.shoulder(aw, ah);
  k.section('hull', fw, fh, L * 0.38, 0, 0, L * 0.21);
  k.wedgeBow({ z0: L * 0.4, len: L * 0.15, w: fw, h: fh, tw: 0.36, th: 0.7 });
  k.section('trim', fw * 1.04, fh * 1.04, L * 0.03, 0, 0, L * 0.03, { ct: cf * 1.04 });
  k.truss('trim', W * 0.17, L * 0.18, -L * 0.07);
  k.pipe('barrel', W * 0.03, L * 0.19, W * 0.08, -W * 0.06, -L * 0.07, { clamps: 2 });
  k.pipe('barrel', W * 0.03, L * 0.19, -W * 0.08, W * 0.06, -L * 0.07, { clamps: 2 });
  k.graphite(() => k.section('hull', aw, ah, L * 0.26, 0, 0, -L * 0.29));
  k.section('trim', aw * 1.03, ah * 1.03, L * 0.03, 0, 0, -L * 0.16, { ct: ca * 1.03 });
  // Ops deck forward, crew decks along both sections
  k.opsBand(fw, fh, L * 0.37, W * 0.012, cf);
  for (const z of [L * 0.33, L * 0.23, L * 0.11]) k.deckBand(fw, fh, z, { bottom: false, c: cf });
  for (const z of [-L * 0.22, -L * 0.36]) k.deckBand(aw, ah, z, { bottom: false, c: ca });
  // Sensors on the forward hull
  k.sensorCluster(0.36 * k.k, 0, fh / 2, L * 0.27);
  k.mast(k.mastH * 1.1, W * 0.12, fh / 2, L * 0.17, 0);
  // Dorsal spine, keel beam, spinal gun on the axis (SPINAL_MUZZLE battlecruiser: 0.66 L)
  k.box('trim', W * 0.07, W * 0.07, L * 0.7, 0, W * 0.26, -L * 0.02, { bevel: 0.3 });
  k.box('accent', W * 0.06, W * 0.04, L * 0.72, 0, -W * 0.245, L * 0.03, { bevel: 0 });
  k.box('trim', W * 0.13, W * 0.09, L * 0.73, 0, -W * 0.23, L * 0.025, { bevel: 0.3 });
  k.bowGun(L * 0.55, L * 0.66, W * 0.07, fh * 0.7);
  for (const sx of [-1, 1]) {
    k.armorBelt(W * 0.05, W * 0.3, L * 0.34, sx * W * 0.26, 0, L * 0.19, { face: sx > 0 ? '+x' : '-x', mat: 'paint' });
    k.armorBelt(W * 0.05, W * 0.36, L * 0.22, sx * W * 0.32, 0, -L * 0.3, { face: sx > 0 ? '+x' : '-x' });
  }
  // weapon_1 port / weapon_2 starboard batteries on the forward flanks
  k.turret('coilgun', W * 0.285, 0, L * 0.16, -Math.PI / 2);
  k.turret('coilgun', -W * 0.285, 0, L * 0.16, Math.PI / 2);
  // PD aft: dorsal pd_0, ventral pd_1
  // dorsal on the bow, ventral aft, both raised: full sphere between them
  k.pd(0, W * 0.22, L * 0.36, 0, { raise: 0.6 });
  k.pd(0, -W * 0.275, -L * 0.28, Math.PI, { raise: 0.6 });
  k.spineStripe(ah / 2, -L * 0.41, -L * 0.17, W * 0.14, { x: -W * 0.14 });
  k.catwalk(-W * 0.15, fh / 2, L * 0.06, L * 0.36, { side: -1 });
  k.greebles('+y', ah / 2, [W * 0.02, W * 0.17], [-L * 0.41, -L * 0.32], 5, W * 0.035, W * 0.06);
  k.greebles('-y', -ah / 2, [-W * 0.16, W * 0.16], [-L * 0.42, -L * 0.32], 5, W * 0.035, W * 0.06);
  k.runningLights(fw / 2 + 0.01, W * 0.05, L * 0.37);
  k.markings2(W * 0.345, 0, -L * 0.3, W * 0.08);
  k.rcsStation(L * 0.3, fw / 2 - cf / 2, fh / 2 - cf / 2, k.rcsS, { diag: true });
  k.formationLamp(0, W * 0.3, L * 0.02);
  k.formationLamp(0, W * 0.295 + 0.02, -L * 0.3);   // on the dorsal spine (top 0.295 W)
  const rad = k.radiatorSize(2, { maxSpan: W * 0.9, maxLen: L * 0.17 });
  k.radiator(rad.span, rad.len, 0, W * 0.18, -L * 0.07, 0);
  k.radiator(rad.span, rad.len, 0, -W * 0.18, -L * 0.07, Math.PI);
  // The split hull as two faired pods on the waist truss, not two bricks
  k.taper('hull', fw, fh, fw * 0.7, fh * 0.72, L * 0.05, 0, 0, L * 0.02, { dir: -1 });
  k.taper('hull', aw, ah, aw * 0.6, ah * 0.62, L * 0.045, 0, 0, -L * 0.16);
  k.drive = { shape: 'box', w: W * 0.9, h: W * 0.42 };
  k.reactorPos.set(0, 0, -L * 0.32);
}

/** Battleship: broad slab of layered armour, wide flat chisel, heavy batteries. */
function hullBattleship(k) {
  const L = k.L, W = k.W;
  k.hasSpinal = true;
  const sw = W * 0.95, sh = W * 0.48;
  const cs = k.shoulder(sw, sh);
  k.graphite(() => k.section('hull', sw, sh, L * 0.64, 0, 0, -L * 0.04));
  k.wedgeBow({ z0: L * 0.28, len: L * 0.14, w: sw, h: sh, tw: 0.66, th: 0.44 });
  // Layered applique armour slabs
  const top = W * 0.33;
  k.armorBelt(W * 0.74, W * 0.08, L * 0.5, 0, W * 0.27, -L * 0.04, { face: '+y' });
  k.armorBelt(W * 0.74, W * 0.08, L * 0.5, 0, -W * 0.27, -L * 0.06, { face: '-y' });
  for (const sx of [-1, 1]) {
    k.armorBelt(W * 0.06, W * 0.36, L * 0.52, sx * W * 0.49, 0, -L * 0.05, { face: sx > 0 ? '+x' : '-x' });
    k.pipe('barrel', W * 0.02, L * 0.4, sx * W * 0.5, -W * 0.15, -L * 0.1, { clamps: 4 });
  }
  // Deck rings on the flanks (the armour belts leave a gap at each frame)
  k.opsBand(sw, sh, L * 0.255, W * 0.012, cs);
  for (const z of [L * 0.22, L * 0.06, -L * 0.1, -L * 0.24]) {
    k.deckBand(sw, sh, z, { top: false, bottom: false, c: cs });
  }
  // Keel beam; spinal on the axis through the chisel (SPINAL_MUZZLE battleship: 0.6 L)
  k.box('accent', W * 0.06, W * 0.04, L * 0.54, 0, -W * 0.335, 0, { bevel: 0 });
  k.box('trim', W * 0.14, W * 0.1, L * 0.56, 0, -W * 0.32, 0, { bevel: 0.3 });
  k.bowGun(L * 0.42, L * 0.6, W * 0.08, sh * 0.44);
  // Sensor farm aft of the raised battery
  k.sensorCluster(0.5 * k.k, -W * 0.28, top, -L * 0.13);
  k.sensorCluster(0.4 * k.k, W * 0.28, top, -L * 0.13);
  k.mast(k.mastH * 1.2, -W * 0.3, top, -L * 0.2, 0.08);
  k.mast(k.mastH, W * 0.3, top, -L * 0.24, 0.5);
  // Superfiring pair. The stepped armour carries the rear trunnions high
  // enough to clear the forward housing even with the guns depressed.
  const fore = L * 0.17, mid = -L * 0.02, rise = W * 0.24;
  const deck = k.xf(0, top, mid, -Math.PI / 2);
  // The armoured trunk slopes back down between the two sensor pods.
  k.taper('hull', W * 0.24, W * 0.055, W * 0.34, W * 0.21, L * 0.13,
    0, top, -L * 0.2, { dy: W * 0.08 });
  k.taper('trim', W * 0.54, W * 0.59, W * 0.50, W * 0.55, W * 0.06, 0, 0, -W * 0.02, { parent: deck });
  const wall = rise - W * 0.055;
  k.taper('hull', W * 0.49, W * 0.54, W * 0.37, W * 0.41, wall, 0, 0, W * 0.04, { parent: deck });
  k.section('trim', W * 0.39, W * 0.43, W * 0.025, 0, 0, rise - W * 0.01, { parent: deck });
  // Armoured shutters follow the slope of each cheek.
  for (const sx of [-1, 1]) {
    const cheek = k.xf(sx * W * 0.215, top + W * 0.04 + wall / 2, mid, 0, 0, sx * Math.atan2(W * 0.06, wall));
    k.box('trim', W * 0.024, W * 0.105, W * 0.23, 0, 0, 0, { parent: cheek });
    k.box('dark', W * 0.008, W * 0.072, W * 0.2, sx * W * 0.013, 0, 0, { bevel: 0, parent: cheek });
    for (let j = -2; j <= 2; j++) {
      k.box('barrel', W * 0.012, W * 0.075, W * 0.009, sx * W * 0.018, 0, W * 0.036 * j, { bevel: 0, parent: cheek });
    }
  }
  // Ventral gun platforms straddle the keel beam. Carry the smaller
  // battery outboard and down so it can also bear directly over the bow.
  const port = W * 0.29, stbd = -W * 0.365, waist = L * 0.065;
  const down = k.xf(0, 0, 0, Math.PI / 2);
  k.taper('hull', W * 0.39, W * 0.43, W * 0.33, W * 0.35, W * 0.175,
    port, fore, W * 0.16, { parent: down });
  k.taper('hull', W * 0.30, W * 0.53, W * 0.245, W * 0.31, W * 0.27,
    stbd, waist, W * 0.14, { parent: down });
  k.taper('paint', W * 0.245, W * 0.31, W * 0.24, W * 0.29, W * 0.02,
    stbd, waist, W * 0.41, { parent: down });
  k.section('trim', W * 0.25, W * 0.30, W * 0.03, stbd, waist, W * 0.445, { parent: down });
  // Keep the mount order in sync with weapon_1 through weapon_4.
  k.turret('heavy', 0, top, fore);
  k.turret('heavy', port, -top, fore, Math.PI);
  k.turret('heavy', 0, top + rise, mid);
  k.turret('coilgun', stbd, -W * 0.46, waist, Math.PI);
  // three turrets 120 degrees apart: both dorsal shoulders forward and the
  // keel aft, so no bearing is left to a single side (pd_0 port shoulder,
  // pd_1 ventral, pd_2 starboard shoulder)
  k.pd(W * 0.392, W * 0.2265, L * 0.2, -Math.PI / 3, { raise: 0.6 });
  k.pd(0, -W * 0.358, -L * 0.28, Math.PI, { raise: 0.6 });
  k.pd(-W * 0.392, W * 0.2265, L * 0.2, Math.PI / 3, { raise: 0.6 });
  k.spineStripe(top, -L * 0.285, -L * 0.2, W * 0.3);
  for (const sx of [-1, 1]) k.catwalk(sx * W * 0.3, top, L * 0.0, L * 0.2, { side: sx });
  k.dockingPort(-W * 0.24, -top, L * 0.16, '-y');
  k.livery(L * 0.08, L * 0.05, (zc, t) => k.box('paint', W * 0.5, 0.012 * k.k, t, 0, top + 0.006 * k.k, zc, { bevel: 0.3, seg: 1 }));
  k.greebles('-y', -top, [-W * 0.34, -W * 0.12], [-L * 0.3, -L * 0.1], 6, W * 0.03, W * 0.06);
  k.greebles('-y', -top, [W * 0.12, W * 0.34], [-L * 0.3, -L * 0.27], 3, W * 0.03, W * 0.06);
  k.runningLights(W * 0.535, W * 0.1, L * 0.2);
  k.markings2(W * 0.52, W * 0.11, -L * 0.02, W * 0.07);
  k.rcsStation(L * 0.24, sw / 2 - cs / 2, sh / 2 - cs / 2, k.rcsS, { diag: true });
  k.formationLamp(W * 0.5, W * 0.1, L * 0.24);
  k.formationLamp(-W * 0.5, W * 0.1, L * 0.24);
  const rad = k.radiatorSize(4, { maxSpan: W * 0.4, maxLen: L * 0.2 });
  const rz = -L * 0.36 + rad.len / 2 + L * 0.01;
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) k.radiator(rad.span, rad.len, sx * W * 0.52, sy * W * 0.1, rz, sx > 0 ? -Math.PI / 2 : Math.PI / 2);
  }
  k.drive = { shape: 'box', w: W * 0.92, h: W * 0.46 };
  k.reactorPos.set(0, 0, -L * 0.28);
}

/**
 * Dreadnought: Donnager-class quad-lobe fortress on a drive skirt, the
 * spinal coiler on its axis, out through a stepped citadel bow. The siege
 * variant carries the siege coiler instead.
 */
function hullDreadnought(k, opts = {}) {
  const L = k.L, W = k.W;
  k.hasSpinal = true;   // weapon_0 is the spinal (or siege) coiler
  const winS = k.winS;
  // One armoured hull, not four boxes on a drum: a cruciform core - dorsal
  // spine, keel and two flank strakes - runs the length of the citadel
  // and carries the PD galleries; the four sponsons sit in its quadrants
  // as shoulder pods. Fore, the arms slope down onto the bow citadel; aft,
  // onto the drive skirt. The keel runs on under the bow as a ram.
  k.drum('hull', W * 0.3, L * 0.78, -L * 0.03);
  for (const a of [0, Math.PI / 2, Math.PI, -Math.PI / 2]) {
    const P = k.xf(0, 0, 0, 0, 0, a);
    k.graphite(() => k.section('hull', W * 0.44, W * 0.36, L * 0.56, 0, W * 0.36, -L * 0.08, { ct: W * 0.07, cb: 0, parent: P }));
    k.taper('hull', W * 0.44, W * 0.36, W * 0.36, W * 0.14, L * 0.055, 0, W * 0.36, L * 0.2,
      { c0: W * 0.07, cb0: 0, c1: W * 0.04, cb1: 0, dy: -W * 0.11, parent: P });
    k.taper('hull', W * 0.44, W * 0.36, W * 0.34, W * 0.2, L * 0.05, 0, W * 0.36, -L * 0.36,
      { c0: W * 0.07, cb0: 0, c1: W * 0.05, cb1: 0, dy: W * 0.02, dir: -1, parent: P });
    // frame collars across the arm (the hull's ring frames)
    for (const fz of [-L * 0.24, L * 0.06]) {
      k.section('trim', W * 0.455, W * 0.375, L * 0.014, 0, W * 0.36, fz, { ct: W * 0.073, cb: 0, parent: P });
    }
  }
  // Keel ram under the bow citadel
  k.taper('hull', W * 0.18, W * 0.3, W * 0.165, W * 0.16, L * 0.23, 0, -W * 0.4, L * 0.2,
    { c0: 0, cb0: W * 0.05, c1: 0, cb1: W * 0.04, dy: W * 0.07 });
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      const px = sx * W * 0.36, py = sy * W * 0.36;
      k.section('hull', W * 0.32, W * 0.32, L * 0.52, px, py, -L * 0.08);
      k.section('trim', W * 0.34, W * 0.34, L * 0.03, px, py, -L * 0.2, { ct: W * 0.068 });
      k.section('trim', W * 0.34, W * 0.34, L * 0.03, px, py, L * 0.05, { ct: W * 0.068 });
      k.armorBelt(W * 0.19, W * 0.1, L * 0.3, px, py + sy * W * 0.16, -L * 0.04, { face: sy > 0 ? '+y' : '-y' });
      k.pipe('barrel', W * 0.02, L * 0.4, px + sx * W * 0.17, py, -L * 0.1, { clamps: 4 });
      // Sponson decks on the outboard faces: many small windows, the
      // dreadnought's scale read
      for (const z of [L * 0.12, L * 0.0, -L * 0.13, -L * 0.27]) {
        for (let j = 0; j < 4; j++) {
          const yy = py - sy * W * 0.081 + j * sy * W * 0.054;
          for (const dz of [-1, 1]) k._window(winS * 0.35, winS * 1.4, winS, px + sx * W * 0.161, yy, z + dz * winS * 2.2);
        }
      }
      // sponson noses faired down onto the citadel shoulder
      k.taper('hull', W * 0.32, W * 0.32, W * 0.24, W * 0.24, L * 0.05, px, py, L * 0.18, { c1: W * 0.06 });
    }
  }
  // Bow: the citadel steps in once, then one long glacis to the gun's
  // collar (shoulders kept shallow on the citadel: the ventral heavy battery
  // and both bow RCS stations stand on its faces)
  const cb5 = W * 0.075, cb6 = W * 0.02, bow = opts.siege ? 0.52 : 0.46;
  k.section('hull', W * 0.5, W * 0.5, L * 0.1, 0, 0, L * 0.39, { ct: cb5 });
  k.section('hull', W * 0.64, W * 0.64, L * 0.14, 0, 0, L * 0.3, { ct: cb6 });
  k.livery(L * 0.235, L * 0.04, (zc, t) => k.section('paint', W * 0.66, W * 0.66, t, 0, 0, zc, { ct: cb6 * 1.03 }));
  k.opsBand(W * 0.5, W * 0.5, L * 0.43, W * 0.012, cb5);
  k.deckBand(W * 0.5, W * 0.5, L * 0.405, { c: cb5 });
  k.deckBand(W * 0.64, W * 0.64, L * 0.33, { c: cb6 });
  k.wedgeBow({ z0: L * 0.44, len: L * 0.13, w: W * 0.5, h: W * 0.5, c: cb5, tw: bow, th: bow });
  k.greebles('+y', W * 0.32, [-W * 0.26, -W * 0.1], [L * 0.27, L * 0.36], 3, W * 0.03, W * 0.05);
  if (!opts.siege) {
    // Spinal coiler on the axis, out through the glacis (SPINAL_MUZZLE dreadnought: 0.74 L)
    k.bowGun(L * 0.57, L * 0.74, W * 0.09, W * 0.5 * bow);
  }
  // Sensor farms along the keel line instead of towers
  for (const [tz, sz] of [[L * 0.12, 0.6], [-L * 0.3, 0.5]]) {
    k.sensorCluster(sz * k.k, 0, W * 0.54, tz);
  }
  k.mast(k.mastH * 1.4, W * 0.1, W * 0.54, -L * 0.26, 0);
  for (const sx of [-1, 1]) {
    k.dockingPort(sx * W * 0.54, 0, L * 0.12, sx > 0 ? '+x' : '-x');
    k.dockingPort(sx * W * 0.54, 0, -L * 0.29, sx > 0 ? '+x' : '-x');
    k.catwalk(sx * W * 0.185, W * 0.54, L * 0.02, L * 0.19, { side: sx });
    k.catwalk(sx * W * 0.185, W * 0.54, -L * 0.34, -L * 0.215, { side: sx });
  }
  // Batteries where fleet_ships mounts them: weapon_1 heavy dorsal fwd,
  // weapon_2 heavy ventral fwd (off the keel ram), weapon_3 heavy
  // port, weapon_4 heavy starboard, weapon_5 heavy mid dorsal, weapon_6
  // (standard) mid ventral
  k.turret('heavy', 0, W * 0.32, L * 0.3);
  k.turret('heavy', W * 0.2, -W * 0.32, L * 0.3, Math.PI);
  k.turret('heavy', W * 0.52, W * 0.36, L * 0.1, -Math.PI / 2);
  k.turret('heavy', -W * 0.52, W * 0.36, L * 0.1, Math.PI / 2);
  // PD galleries bridge the valleys between the armoured sponsons.
  for (const a of [0, Math.PI / 2, Math.PI, -Math.PI / 2]) {
    k.box('hull', W * 0.4, W * 0.12, L * 0.2, 0, W * 0.54, -L * 0.1,
      { bevel: 0.25, parent: k.xf(0, 0, 0, 0, 0, a) });
  }
  k.turret('heavy', 0, W * 0.6, -L * 0.04);
  k.turret('coilgun', 0, -W * 0.6, -L * 0.04, Math.PI);
  // PD: dorsal aft pd_0, ventral aft pd_1, port pd_2, starboard pd_3
  // four shoulder mounts in an X: the dorsal pair aft, the ventral pair
  // forward; two turrets bear on almost every direction, nose and stern
  // included (pd_0 dorsal-port, pd_1 ventral-starboard, pd_2 ventral-port,
  // pd_3 dorsal-starboard)
  k.pd(W * 0.4957, W * 0.4957, -L * 0.2, -Math.PI / 4, { raise: 0.6 });
  k.pd(-W * 0.488, -W * 0.488, L * 0.16, Math.PI * 0.75, { raise: 0.6 });
  k.pd(W * 0.488, -W * 0.488, L * 0.16, -Math.PI * 0.75, { raise: 0.6 });
  k.pd(-W * 0.4957, W * 0.4957, -L * 0.2, Math.PI / 4, { raise: 0.6 });
  k.livery(-L * 0.1, L * 0.05, (zc, t) => {
    for (const a of [Math.PI / 2, -Math.PI / 2]) k.box('paint', W * 0.41, W * 0.125, t, 0, W * 0.54, zc, { bevel: 0.25, parent: k.xf(0, 0, 0, 0, 0, a) });
  });
  k.greebles('-y', -W * 0.54, [-W * 0.1, W * 0.1], [-L * 0.34, -L * 0.23], 4, W * 0.03, W * 0.05);
  k.runningLights(W * 0.505, W * 0.36, L * 0.2);
  k.markings2(W * 0.52, W * 0.43, -L * 0.1, W * 0.06);
  k.rcsStation(L * 0.27, W * 0.32 - cb6 / 2, W * 0.32 - cb6 / 2, k.rcsS, { diag: true });
  k.rcsStation(L * 0.38, W * 0.25 - cb5 / 2, W * 0.25 - cb5 / 2, k.rcsS, { diag: true });
  for (const sx of [-1, 1]) for (const sy of [-1, 1]) k.formationLamp(sx * W * 0.36, sy * W * 0.36, L * 0.2335);
  if (opts.siege) {
    // Siege coiler: one long barrel on the axis through the glacis
    // (SPINAL_MUZZLE dreadnought_siege: 0.8 L)
    k.bowGun(L * 0.57, L * 0.8, W * 0.1, W * 0.5 * bow);
    // fire-control mast stands on the bow citadel (top at 0.32 W)
    k.mast(k.mastH * 1.6, W * 0.14, W * 0.32, L * 0.3, -0.3);
  }
  // Radiators on the outboard corners of the aft sponsons, deployed on
  // the diagonals where no sponson shadows them
  const rad = k.radiatorSize(4, { maxSpan: W * 0.35, maxLen: L * 0.16 });
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      const a = Math.atan2(-sx, sy);   // local +Y -> (sx, sy) diagonal
      // (on the sponson's outboard shoulder)
      k.radiator(rad.span, rad.len, sx * W * 0.488, sy * W * 0.488, -L * 0.33 + rad.len / 2 + L * 0.005, a);
    }
  }
  // Faired sponson tails in livery: the flagship's colours from the chase
  // camera, and four armoured pods instead of four brick ends
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      k.taper('paint', W * 0.32, W * 0.32, W * 0.19, W * 0.19, L * 0.05, sx * W * 0.36, sy * W * 0.36, -L * 0.34, { dir: -1 });
    }
  }
  k.drive = { shape: 'drum', r: W * 0.5 };
  k.reactorPos.set(0, 0, -L * 0.3);
}

const BUILDERS = {
  corvette: hullCorvette,
  frigate: hullFrigate,
  destroyer: hullDestroyer,
  cruiser: hullCruiser,
  cruiser_torpedo: hullTorpedoCruiser,
  battlecruiser: hullBattlecruiser,
  battleship: hullBattleship,
  dreadnought: hullDreadnought,
  dreadnought_siege: (k) => hullDreadnought(k, { siege: true })
};

/** Hull classes the kit knows (others fall back to the destroyer). */
export const HULL_CLASSES = Object.keys(BUILDERS);

/**
 * Lay out a class hull into a kit (parts, rigs, lamps, magazine...) without
 * building meshes - no materials or canvas needed, so tests run headless.
 */
export function assembleHull(shipType, size, engineConfig, seed, faction = 'alpha', { detail = 2 } = {}) {
  const kit = new HullKit(size, seed);
  kit.detail = detail;
  kit.fine = detail > 0;
  kit.fineKit = new HullKit(size, seed);
  kit.fineKit.soot = false;
  kit.shipType = shipType;
  kit.faction = faction;
  (BUILDERS[shipType] || hullDestroyer)(kit);
  kit.driveSection(engineConfig);
  dressHull(kit);
  return kit;
}

/**
 * Build a hull into `group`. Returns the kit (for the drive section and
 * anything the caller wants to attach).
 */
export function buildHull(shipType, group, size, mats, engineConfig, seed) {
  const kit = assembleHull(shipType, size, engineConfig, seed, mats?.faction || 'alpha', { detail: _hullDetail });
  kit.build(group, mats);
  return kit;
}

// ---------------------------------------------------------------------------
// Debris chunks: split the hull back into pieces along part boundaries
// ---------------------------------------------------------------------------

/**
 * @param {THREE.Group} shipGroup   built hull (userData.parts)
 * @param {number} chunkCount       target number of large chunks
 * @returns {Array<{mesh, center}>} chunk meshes in ship-local coordinates;
 *   each mesh's origin is at its own centroid so it tumbles naturally
 */
export function buildDebrisChunks(shipGroup, chunkCount, rnd = Math.random) {
  const parts = shipGroup.userData.parts || [];
  const mats = shipGroup.userData.materials;
  if (!parts.length) return [];
  const L = shipGroup.userData.size?.length || 1;
  const W = shipGroup.userData.size?.width || 0.25;

  // Bin along Z, then split fat bins laterally
  const sorted = parts.slice().sort((a, b) => a.center.z - b.center.z);
  const bins = [];
  const perBin = Math.max(1, Math.ceil(sorted.length / chunkCount));
  for (let i = 0; i < sorted.length; i += perBin) bins.push(sorted.slice(i, i + perBin));
  const clusters = [];
  for (const bin of bins) {
    if (bin.length > 6) {
      const left = bin.filter(p => p.center.x < -W * 0.12);
      const right = bin.filter(p => p.center.x > W * 0.12);
      const mid = bin.filter(p => Math.abs(p.center.x) <= W * 0.12);
      for (const c of [left, right, mid]) if (c.length) clusters.push(c);
    } else {
      clusters.push(bin);
    }
  }

  const chunks = [];
  for (const cluster of clusters) {
    const centroid = new THREE.Vector3();
    for (const p of cluster) centroid.add(p.center);
    centroid.divideScalar(cluster.length);
    // Drop a random third of small parts - the hull is blown apart, not
    // disassembled; missing pieces read as vaporised
    const keep = cluster.filter(p => cluster.length < 3 || rnd() > 0.3);
    if (!keep.length) continue;
    // Merge per material first, then merge the per-material pieces with
    // groups so the chunk is one mesh with one material per plating type
    const byMat = new Map();
    for (const p of keep) {
      const g = p.geom.clone();
      g.translate(-centroid.x, -centroid.y, -centroid.z);
      if (p.spinal) {
        // the fixed gun is coloured for its own darker material (Coilgun.js)
        const c = g.attributes.color;
        for (let i = 0; i < c.array.length; i++) c.array[i] *= GUNMETAL;
      }
      if (!byMat.has(p.mat)) byMat.set(p.mat, []);
      byMat.get(p.mat).push(g);
    }
    const geoms = [];
    const materials = [];
    for (const [k, gs] of byMat) {
      const g = BufferGeometryUtils.mergeGeometries(gs, false);
      if (!g) continue;
      geoms.push(g);
      const m = mats[k].clone();
      m.transparent = true;
      m.emissive = new THREE.Color(0xff7a30);
      m.emissiveIntensity = 0;
      if (m.emissiveMap) m.emissiveMap = null;
      materials.push(m);
    }
    const merged = geoms.length ? BufferGeometryUtils.mergeGeometries(geoms, true) : null;
    if (!merged) continue;
    const mesh = new THREE.Mesh(merged, materials);
    chunks.push({ mesh, center: centroid, size: Math.cbrt(keep.length) * L * 0.04 });
  }
  return chunks;
}

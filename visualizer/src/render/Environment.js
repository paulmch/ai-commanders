import * as THREE from 'three';
import {
  GLSL_NOISE, makeStarCatalogue, getGasGiantTexture, makeRingTexture, makeNoiseVolumeTexture, makeNoiseAtlasTexture
} from './SkyTextures.js';
import { getGraphicsSettings } from './Quality.js';
import { DustMotes } from './DustMotes.js';
import { shadowBasis, fitSunShadow, chooseShadowFocus, quantiseShadowRadius } from './sunShadow.js';

/**
 * Space environment:
 *  - Milky Way, dust lanes and emission nebulae,
 *    rendered ONCE by a heavy procedural shader into a cube map (the old
 *    per-pixel skydome cost ~120 ms/frame in SwiftShader; the baked cube is
 *    a single lookup),
 *  - a black-body-coloured HDR star catalogue with diffraction spikes on
 *    the brightest stars,
 *  - the sun: limb-darkened disc + corona billboard on the key light's
 *    direction (lens flare / god rays live in PostFX, fed via
 *    scene.userData.sun),
 *  - a ringed gas giant with ring shadows and a scattering limb, placed to
 *    frame the tactical fleet view without sitting behind the battle,
 *  - lights: sun key, planet-shine, cool hemisphere, camera-relative rim,
 *  - a PMREM environment from the same sky (boosted, with a cool fill
 *    lobe opposite the sun) so the metallic hulls reflect something,
 *  - near-field dust motes (high quality) that streak with camera motion.
 *
 * Everything far is re-centred on the camera every frame: no parallax at
 * any zoom. Distances are km (scene units).
 */

const LOG_DEPTH_V = /* glsl */`
  #include <common>
  #include <logdepthbuf_pars_vertex>
`;
const LOG_DEPTH_V_MAIN = /* glsl */`
  #include <logdepthbuf_vertex>
`;
const LOG_DEPTH_F = /* glsl */`
  #include <logdepthbuf_pars_fragment>
`;
const LOG_DEPTH_F_MAIN = /* glsl */`
  #include <logdepthbuf_fragment>
`;

// CameraController.focusFleet looks along -(0, 0.6, 1): the backdrop is
// composed around that view.
const FLEET_FWD = new THREE.Vector3(0, -0.6, -1).normalize();

/** World direction that appears at (ndcX, ndcY) in the default fleet view. */
export function fleetViewDir(ndcX, ndcY, fov = 55, aspect = 16 / 9) {
  const right = new THREE.Vector3().crossVectors(FLEET_FWD, new THREE.Vector3(0, 1, 0)).normalize();
  const up = new THREE.Vector3().crossVectors(right, FLEET_FWD).normalize();
  const tv = Math.tan(THREE.MathUtils.degToRad(fov) / 2);
  return FLEET_FWD.clone()
    .addScaledVector(right, ndcX * tv * aspect)
    .addScaledVector(up, ndcY * tv)
    .normalize();
}

const SUN_DIST = 240000;
const SUN_ANGULAR_RADIUS = 0.0085;          // rad (~0.5 deg; dramatic, not huge)
const PLANET_DIST = 90000;
const PLANET_ANGULAR_RADIUS = 0.086;        // rad (~5 deg; the rings span ~22 deg, a portrait frame 27)
const PLANET_LIGHT_RADIUS = 0.053;          // its share of the light probe, tuned with ENV_BOUNCE
const STAR_MAX = 18000;
// Key light. With the shadow map the key:fill ratio carries the form: a hard
// sun ~4x the combined fill (hemisphere + rim + planet-shine + IBL).
export const SUN_INTENSITY = 4.4;
// Image-based fill baked into the PMREM environment (never drawn on the
// visible sky). With ambient occlusion carrying the small-scale structure,
// the shadow side can take real fill without going flat: a cool lobe
// opposite the sun, the gas giant's warm bounce from where the planet
// actually is, and a low floor so no face is ever pure black.
export const ENV_FILL = [0.24, 0.36, 0.62];
export const ENV_BOUNCE = [0.58, 0.38, 0.22];
export const ENV_AMBIENT = [0.038, 0.05, 0.08];

export class Environment {
  constructor(scene, renderer) {
    this.scene = scene;
    this.renderer = renderer;
    this.gfx = getGraphicsSettings(renderer);
    this.sunDir = new THREE.Vector3(0.62, 0.42, 0.28).normalize();
    this.sunColor = new THREE.Color(1.0, 0.93, 0.82);
    this.time = 0;
    this.fillScale = 1;   // look-dev knob: scales the IBL fill terms (rebuild with _buildEnvMap)

    // Galactic frame: band tilted ~16 deg off the fleet-view centre so the
    // Milky Way crosses the frame diagonally instead of sitting behind the
    // battle; the bulge lies ~40 deg along the band from there.
    const bandN = new THREE.Vector3(0.35, 0.82, -0.45).normalize().addScaledVector(FLEET_FWD, 0.33).normalize();
    const inPlane = FLEET_FWD.clone().addScaledVector(bandN, -FLEET_FWD.dot(bandN)).normalize();
    const e = new THREE.Vector3().crossVectors(bandN, inPlane);
    this.galN = bandN;
    this.galC = inPlane.clone().multiplyScalar(Math.cos(0.7)).addScaledVector(e, Math.sin(0.7)).normalize();
    this.nebulaDir = fleetViewDir(0.40, -0.6);
    this.nebulaDirB = fleetViewDir(0.1, 0.92);
    // A fixed point on the sky. Compose the rings inside the portrait
    // fleet frame, clear of the central relay and the flight paths.
    this.planetDir = fleetViewDir(0.135, 0.765);
    this.planetRadius = PLANET_DIST * Math.sin(PLANET_ANGULAR_RADIUS);

    this.group = new THREE.Group();
    this.group.name = 'environment';
    scene.add(this.group);

    this._buildLights();
    this._bakeSky(this.gfx.preset.skySize);
    this._buildSkyMesh();
    this._buildStars();
    this._buildSun();
    this._buildPlanet();
    this._buildEnvMap();
    this.dust = new DustMotes(this.group);
    this.dust.setEnabled(this.gfx.preset.dust);

    // PostFX reads this for the lens flare / god rays
    scene.userData.sun = { dir: this.sunDir, angularRadius: SUN_ANGULAR_RADIUS, color: this.sunColor };

    this._offGfx = this.gfx.onChange(() => this.applyQuality());
    this.gfx.installControls();
  }

  /** Release the baked sky, env map and every backdrop mesh (reload). */
  dispose() {
    this._offGfx?.();
    this.scene.remove(this.group);
    delete this.scene.userData.sun;
    this.releaseTargets();
    disposeTree(this.group);
  }

  releaseTargets() {
    if (this.scene.environment === this.envRT?.texture) this.scene.environment = null;
    this.sunLight.dispose();   // the shadow map render target
    this.sunLight.shadow.map = null;
    this.skyRT?.dispose();
    this.envRT?.dispose();
    this.noiseVol?.dispose();
  }

  applyQuality() {
    const p = this.gfx.preset;
    if (p.skySize !== this.skySize) {
      this._bakeSky(p.skySize);
      this.skyMesh.material.uniforms.uSky.value = this.skyRT.texture;
    }
    this.fitStarField();
    this.dust.setEnabled(p.dust);
    this._setupShadow();
  }

  // Three re-uploads ordinary textures after context restoration. The
  // procedural sky and the filtered light probe only existed on the GPU.
  restore() {
    this._bakeSky(this.gfx.preset.skySize);
    this.skyMesh.material.uniforms.uSky.value = this.skyRT.texture;
    this._buildEnvMap();
    this.sunLight.shadow.needsUpdate = true;
  }

  // -------------------------------------------------------------------------
  _buildLights() {
    // Sun: hard white key. Space has no atmosphere - shadows are black and
    // the only fill is starlight, planet-shine and the ship's own glow.
    this.sunLight = new THREE.DirectionalLight(0xfff1dc, SUN_INTENSITY);
    this.sunLight.position.copy(this.sunDir).multiplyScalar(100000);
    this.group.add(this.sunLight);
    this.group.add(this.sunLight.target);
    this._setupShadow();

    // Planet-shine: warm bounce from the gas giant's lit face
    this.planetLight = new THREE.DirectionalLight(0xe6a877, 0.65);
    this.planetLight.position.copy(this.planetDir).multiplyScalar(100000);
    this.group.add(this.planetLight);

    // Faint cool ambient so unlit faces aren't pure black on screen
    this.ambient = new THREE.HemisphereLight(0x536e95, 0x221a1e, 0.37);
    this.group.add(this.ambient);

    // Rim: a cool light from beyond the subject, re-aimed every frame so
    // silhouettes separate from black space from any camera angle
    // (0.85: the image-based fill now carries the shadow side; a hard
    // grazing kicker over-read the plating normal map as a brick sheen)
    this.rimLight = new THREE.DirectionalLight(0x8fb2ff, 0.85);
    this.group.add(this.rimLight);
    this.group.add(this.rimLight.target);
  }

  // -------------------------------------------------------------------------
  // Sun shadow map (high tier): the box is refit to the camera focus every
  // frame (render/sunShadow.js). three renders BACK faces into the map for
  // the closed, front-sided hull parts: lit faces are never in the map, so
  // there is no acne to bias away and no peter-panning at contacts.
  _shadowSize() {
    const p = this.gfx.preset;
    if (!p.shadows) return 0;
    const cap = this.renderer.capabilities?.maxTextureSize || 2048;
    return Math.min(this.gfx.software ? Math.min(p.shadowMapSize, 2048) : p.shadowMapSize, cap);
  }

  _setupShadow() {
    const size = this._shadowSize();
    const light = this.sunLight;
    const sh = light.shadow;
    if (size && sh.mapSize.x !== size) {
      sh.mapSize.set(size, size);
      sh.map?.dispose();
      sh.map = null;
    }
    light.castShadow = size > 0;
    this._shBasis = shadowBasis(this.sunDir);
  }

  _fitShadow(camera, focus, viewDist, subjects, subjectCount) {
    const light = this.sunLight;
    if (!light.castShadow || !focus) return;
    const sh = light.shadow;
    camera.updateMatrixWorld();
    // scene km per kit unit of the scale mode (SceneManager sets it)
    const unit = this.scaleUnit || 1;
    const R = quantiseShadowRadius(
      chooseShadowFocus(camera, focus, viewDist, subjects || _noSubjects, subjectCount || 0, _shCenter, unit), unit);
    const fit = fitSunShadow(_shCenter, this._shBasis, R, sh.mapSize.x, light.target.position, light.position, unit);
    const cam = sh.camera;
    if (cam.right !== R || cam.far !== fit.far || cam.near !== fit.near) {
      cam.left = -R; cam.right = R; cam.top = R; cam.bottom = -R;
      cam.near = fit.near; cam.far = fit.far;
      cam.updateProjectionMatrix();
    }
    sh.normalBias = fit.normalBias;
    sh.bias = fit.bias;
  }

  // -------------------------------------------------------------------------
  /** Render the procedural sky into a cube map (one-off; ~1 s on CPU GL). */
  _bakeSky(size) {
    const old = this.skyRT;
    this.noiseVol ??= this.renderer.capabilities.isWebGL2 ? makeNoiseVolumeTexture() : makeNoiseAtlasTexture();
    const rt = new THREE.WebGLCubeRenderTarget(size, {
      type: THREE.UnsignedByteType,
      generateMipmaps: true,
      minFilter: THREE.LinearMipmapLinearFilter,
      magFilter: THREE.LinearFilter
    });
    const mat = new THREE.ShaderMaterial({
      uniforms: {
        uGalN: { value: this.galN },
        uGalC: { value: this.galC },
        uNebA: { value: this.nebulaDir },
        uNebB: { value: this.nebulaDirB },
        uNoiseVol: { value: this.noiseVol }
      },
      vertexShader: /* glsl */`
        varying vec3 vDir;
        ${LOG_DEPTH_V}
        void main() {
          vDir = position;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
          ${LOG_DEPTH_V_MAIN}
        }`,
      fragmentShader: /* glsl */`
        uniform vec3 uGalN;
        uniform vec3 uGalC;
        uniform vec3 uNebA;
        uniform vec3 uNebB;
        varying vec3 vDir;
        ${LOG_DEPTH_F}
        ${GLSL_NOISE}

        void main() {
          ${LOG_DEPTH_F_MAIN}
          vec3 d = normalize(vDir);
          vec3 N = uGalN, C = uGalC, E = cross(N, C);

          // Domain warp gives the clouds a filamentary, sheared structure
          vec3 w = nz4(d * 2.1 + 1.7).xyz;
          vec3 dw = normalize(d + w * 0.084 + nz4(d * 6.4 + w * 0.5).yzx * 0.018);
          float lat = asin(clamp(dot(dw, N), -1.0, 1.0));
          float lon = atan(dot(d, E), dot(d, C));

          // --- Milky Way ---------------------------------------------------
          float bulge = exp(-lon * lon / (2.0 * 0.5 * 0.5));
          float thick = 0.068 + 0.115 * bulge;
          float disk = exp(-lat * lat / (2.0 * thick * thick));
          float along = 0.22 + 0.78 * exp(-lon * lon / (2.0 * 1.3 * 1.3));
          float core = exp(-(lat * lat * 2.6 + lon * lon) / (2.0 * 0.16 * 0.16));
          float clouds = fbm(dw * 3.5, 6);
          float fine = fbm(dw * 14.0 + 5.0, 4);
          float micro = fbm(dw * 28.0 + 13.0, 3);
          float grain = (0.58 + 0.58 * fine) * (0.78 + 0.44 * micro);
          float light = disk * along * (0.2 + 1.45 * pow(clouds, 2.4)) * grain + core * 0.95 * (0.62 + 0.7 * fine);

          // Dust lanes: crisp multi-scale ridged filaments hugging the mid-plane
          // (Great Rift + fine dark absorption tendrils that hold detail close up)
          float laneBand = exp(-lat * lat / (2.0 * pow(thick * 0.5, 2.0)));
          float riftMain = smoothstep(0.4, 0.78, ridged(dw * 4.2 + 2.0, 6));
          float riftFine = smoothstep(0.46, 0.84, ridged(dw * 11.5 + 14.3, 5));
          float lanes = max(riftMain, riftFine * 0.82) * laneBand;
          float patches = smoothstep(0.54, 0.78, fbm(dw * 7.5 + 9.0, 5)) * (0.7 + 0.5 * riftFine) * exp(-lat * lat / (2.0 * thick * thick));
          float absorb = clamp(max(lanes, patches * 0.88), 0.0, 0.96);

          vec3 mwCol = mix(vec3(0.32, 0.68, 1.0), vec3(1.0, 0.72, 0.48), clamp(bulge * 0.75 + core, 0.0, 1.0));
          mwCol = mix(mwCol, vec3(1.0, 0.56, 0.42), 0.55 * bulge * (1.0 - core));   // rose shoulder round the gold heart
          vec3 mw = mwCol * light / (1.0 + 0.55 * light) * (1.0 - absorb);          // a ship must still read in front of it
          mw *= mix(vec3(1.0), vec3(1.0, 0.76, 0.54), clamp(absorb * 0.92, 0.0, 1.0));

          // HII regions (magenta-rose knots) and sapphire reflection wisps along the band
          float hii = smoothstep(0.66, 0.88, fbm(d * 8.5 + 21.0, 5)) * (0.6 + 0.6 * micro) * disk * along * (1.0 - absorb * 0.65);
          float refl = smoothstep(0.6, 0.85, fbm(dw * 5.8 + 31.0, 4)) * disk * (1.0 - absorb);
          vec3 emis = vec3(1.0, 0.22, 0.36) * hii * 1.5 + vec3(0.28, 0.54, 1.0) * refl * 0.6;

          // --- Off-band nebula complex: teal/magenta, with dark globules --
          float fa = max(0.0, dot(d, uNebA));
          float neb = pow(fa, 7.0);
          float shape = fbm(dw * 4.4 + 40.0, 6);
          float mask = neb * smoothstep(0.4, 0.82, shape);
          vec3 nebCol = mix(vec3(0.08, 0.58, 0.76), vec3(0.58, 0.20, 0.48),
                            smoothstep(0.42, 0.72, fbm(d * 3.0 + 55.0, 4)));
          vec3 nebula = nebCol * mask * 1.65;
          nebula *= 1.0 - 0.88 * smoothstep(0.6, 0.84, ridged(d * 9.0 + 60.0, 4)) * smoothstep(0.1, 0.5, neb);
          // a faint wide glow so the complex does not end in a hard cut
          nebula += nebCol * pow(fa, 4.0) * 0.055 * shape;

          // --- Second complex: a blue reflection nebula with a warm, dusty
          // heart, on the planet's side of the sky (depth behind close-ups)
          float fb = max(0.0, dot(d, uNebB));
          float shapeB = fbm(dw * 3.2 + 83.0, 6);
          float maskB = pow(fb, 5.0) * smoothstep(0.36, 0.8, shapeB);
          vec3 nebB = mix(vec3(0.20, 0.42, 1.0), vec3(1.0, 0.48, 0.24), pow(fb, 26.0) * shapeB * 1.6);
          nebula += nebB * maskB * 1.3 * (1.0 - 0.72 * smoothstep(0.54, 0.8, ridged(d * 6.5 + 17.0, 4)));

          // --- Galactic cirrus: faint all-sky wisps, so no part of the sky
          // is a featureless void
          float ci = fbm(dw * 2.5 + 70.0, 5);
          vec3 cirrus = mix(vec3(0.18, 0.28, 0.55), vec3(0.48, 0.30, 0.22), smoothstep(0.35, 0.7, shape))
                      * pow(ci, 3.0) * (0.32 + 0.68 * disk);

          // Backlit cavity walls. A stretched noise field gives each
          // cloud a luminous lip followed by a much darker dust front.
          // All scales are angular, baked once, continuous across cube faces.
          vec3 flow = dw + (nz4(dw * 3.6 + 12.5).yzx - 0.5) * 0.10;
          float wall = fbm(flow * vec3(3.0, 7.5, 5.2) + 32.6, 6);
          float detail = ridged(flow * 17.0, 4);
          float folds = wall + 0.065 * (detail - 0.5);
          float lip = exp(-24.0 * abs(folds - 0.565)) * smoothstep(0.2, 0.82, detail);
          float cavity = 0.30 + 0.70 * smoothstep(0.42, 0.58, folds);
          float gas = maskB + 0.85 * mask + 0.5 * disk * along;
          vec3 ion = mix(vec3(0.11, 0.57, 0.89), vec3(1.0, 0.48, 0.26),
                         smoothstep(0.4, 0.72, shapeB + bulge * 0.22));
          vec3 col = vec3(0.0016, 0.0030, 0.0065)
                   + mw * 0.21 + emis * 0.13 + nebula * cavity * 0.115 + cirrus * 0.10
                   + ion * (gas + 0.08) * (1.0 - absorb) * lip * 0.108;
          // gamma-2 encoding: 8-bit cube without banding in the blacks
          gl_FragColor = vec4(sqrt(max(col, vec3(0.0))), 1.0);
        }`,
      side: THREE.BackSide,
      depthTest: false,
      depthWrite: false
    });
    const bakeScene = new THREE.Scene();
    const box = new THREE.Mesh(new THREE.BoxGeometry(10, 10, 10), mat);
    bakeScene.add(box);
    const cam = new THREE.CubeCamera(0.5, 50, rt);
    cam.update(this.renderer, bakeScene);
    box.geometry.dispose();
    mat.dispose();
    this.skyRT = rt;
    this.skySize = size;
    old?.dispose();
  }

  _skyMaterial(intensity) {
    return new THREE.ShaderMaterial({
      uniforms: {
        uSky: { value: this.skyRT.texture },
        uIntensity: { value: intensity },
        uFillDir: { value: this.sunDir.clone().negate().add(new THREE.Vector3(0, -0.25, 0)).normalize() },
        uFill: { value: new THREE.Color(0, 0, 0) },
        uBounceDir: { value: this.planetDir },
        uBounce: { value: new THREE.Color(0, 0, 0) },
        uAmbient: { value: new THREE.Color(0, 0, 0) }
      },
      vertexShader: /* glsl */`
        varying vec3 vDir;
        ${LOG_DEPTH_V}
        void main() {
          vDir = position;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
          ${LOG_DEPTH_V_MAIN}
        }`,
      fragmentShader: /* glsl */`
        uniform samplerCube uSky;
        uniform float uIntensity;
        uniform vec3 uFillDir;
        uniform vec3 uFill;
        uniform vec3 uBounceDir;
        uniform vec3 uBounce;
        uniform vec3 uAmbient;
        varying vec3 vDir;
        ${LOG_DEPTH_F}
        void main() {
          ${LOG_DEPTH_F_MAIN}
          vec3 d = normalize(vDir);
          vec3 c = textureCube(uSky, d).rgb;
          c = c * c * uIntensity;
          // IBL-only fill terms (all zero on the visible sky): a cool lobe
          // opposite the sun, the planet's warm bounce, a floor of starlight
          c += uFill * max(0.0, dot(d, uFillDir));
          float pb = max(0.0, dot(d, uBounceDir));
          c += uBounce * pb * pb + uAmbient;
          gl_FragColor = vec4(c, 1.0);
        }`,
      side: THREE.BackSide,
      depthWrite: false,
      depthTest: false
    });
  }

  _buildSkyMesh() {
    this.skyMesh = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), this._skyMaterial(1.0));
    this.skyMesh.scale.setScalar(300000);
    this.skyMesh.renderOrder = -100;
    this.skyMesh.frustumCulled = false;
    this.group.add(this.skyMesh);
    this.skydome = this.skyMesh; // old name
  }

  // -------------------------------------------------------------------------
  _buildStars() {
    const cat = makeStarCatalogue(STAR_MAX, { seed: 2024, bandNormal: this.galN.toArray(), bandCentre: this.galC.toArray() });
    const R = 260000;
    const pos = new Float32Array(STAR_MAX * 3);
    for (let i = 0; i < STAR_MAX * 3; i++) pos[i] = cat.dir[i] * R;
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geom.setAttribute('aColor', new THREE.BufferAttribute(cat.color, 3));
    geom.setAttribute('aSize', new THREE.BufferAttribute(cat.size, 1));
    geom.setAttribute('aSpike', new THREE.BufferAttribute(cat.spike, 1));
    const mat = new THREE.ShaderMaterial({
      uniforms: { uPixelRatio: { value: 1 }, uDefocus: { value: 0 } },
      vertexShader: /* glsl */`
        attribute vec3 aColor;
        attribute float aSize;
        attribute float aSpike;
        uniform float uPixelRatio;
        uniform float uDefocus;
        varying vec3 vColor;
        varying float vSpike;
        varying float vPx;
        ${LOG_DEPTH_V}
        void main() {
          // A shallow focus in the burn close-up keeps background stars
          // from reading as bright pinholes in the transparent exhaust.
          float blur = 1.0 + 0.7*uDefocus;
          vColor = aColor * mix(1.0, 0.36, uDefocus) / (blur*blur);
          vSpike = aSpike;
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          gl_Position = projectionMatrix * mv;
          float s = aSize * (1.0 + 3.5 * aSpike);
          gl_PointSize = s * uPixelRatio * blur;
          vPx = 0.5 * s;                  // unblurred radius in CSS px
          ${LOG_DEPTH_V_MAIN}
        }`,
      fragmentShader: /* glsl */`
        varying vec3 vColor;
        varying float vSpike;
        varying float vPx;
        ${LOG_DEPTH_F}
        void main() {
          ${LOG_DEPTH_F_MAIN}
          vec2 p = gl_PointCoord * 2.0 - 1.0;
          float r = length(p);
          float rp = r * vPx;                         // distance in CSS px
          // Screen-space point spread. Even the faint stars are drawn
          // here, so upscaling the sky texture can't turn them into blobs.
          float a = exp(-2.2 * rp * rp) + 0.023 * exp(-rp / 1.6);
          if (vSpike > 0.0) {
            vec2 q = abs(p) * vPx;
            float len = vPx * 0.3;
            float sx = exp(-q.y * q.y / 0.3) * exp(-q.x / len);
            float sy = exp(-q.x * q.x / 0.3) * exp(-q.y / len);
            a += (sx + sy) * 0.3 * vSpike;
          }
          a *= 1.0 - smoothstep(0.85, 1.0, r);
          gl_FragColor = vec4(vColor * a, 1.0);
        }`,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending
    });
    this.stars = new THREE.Points(geom, mat);
    this.fitStarField();
    this.stars.renderOrder = -99;
    this.stars.frustumCulled = false;
    this.group.add(this.stars);
  }

  // The field of view stays constant when a drawer shrinks the battle.
  // Thin the catalogue by screen area in these short views. It's sorted
  // by brightness so landmark stars stay in place as the panel opens.
  fitStarField() {
    const ratio = this.renderer.getPixelRatio();
    const height = this.renderer.domElement.height / ratio;
    const scale = THREE.MathUtils.clamp(height / 410, 0.3, 1);
    const count = Math.min(this.gfx.preset.starCount, STAR_MAX);
    this.stars.geometry.setDrawRange(0, Math.round(count * scale * scale));
    this.stars.material.uniforms.uPixelRatio.value = ratio * (0.65 + 0.35 * scale);
  }

  // -------------------------------------------------------------------------
  _buildSun() {
    const discR = SUN_DIST * Math.tan(SUN_ANGULAR_RADIUS);
    const QUAD = '16.0'; // quad half-size in disc radii (corona + glare)
    const mat = new THREE.ShaderMaterial({
      uniforms: {
        uSize: { value: discR * 16 },
        uColor: { value: this.sunColor }
      },
      vertexShader: /* glsl */`
        uniform float uSize;
        varying vec2 vP;
        ${LOG_DEPTH_V}
        void main() {
          vP = position.xy;
          vec4 mv = modelViewMatrix * vec4(0.0, 0.0, 0.0, 1.0);
          mv.xy += position.xy * uSize;
          gl_Position = projectionMatrix * mv;
          ${LOG_DEPTH_V_MAIN}
        }`,
      fragmentShader: /* glsl */`
        uniform vec3 uColor;
        varying vec2 vP;
        ${LOG_DEPTH_F}
        void main() {
          ${LOG_DEPTH_F_MAIN}
          float r = length(vP) * ${QUAD};             // in disc radii
          float ang = atan(vP.y, vP.x);
          // limb-darkened photosphere
          float mu = sqrt(max(0.0, 1.0 - r * r));
          float disc = smoothstep(1.02, 0.96, r) * (0.42 + 0.58 * pow(mu, 0.55));
          // corona: soft streamers that thin with radius
          float st = 0.55 + 0.25 * sin(ang * 5.0 + 1.3) + 0.15 * sin(ang * 11.0 + 0.4) + 0.05 * sin(ang * 23.0 + 2.2);
          float rr = max(r - 1.0, 0.0);
          float corona = exp(-rr * 4.2) * (0.45 + 0.55 * st) * 1.8 + exp(-rr * 1.3) * 0.07 * st;
          float glare = exp(-rr * 0.4) * 0.012;
          float fade = 1.0 - smoothstep(0.7, 1.0, r / ${QUAD});
          vec3 col = uColor * disc * 48.0;
          col += vec3(1.0, 0.84, 0.66) * (corona * 2.0 + glare) * smoothstep(0.96, 1.0, r) * fade;
          gl_FragColor = vec4(col, 1.0);
        }`,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false
    });
    this.sun = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), mat);
    this.sun.frustumCulled = false;
    this.sun.renderOrder = -98;
    this.group.add(this.sun);
  }

  // -------------------------------------------------------------------------
  _buildPlanet() {
    const R = this.planetRadius;
    const ringIn = R * 1.32, ringOut = R * 2.25;
    // Ring plane seen ~22 deg open from the battle; poles along its normal
    const toPlanet = this.planetDir;
    const hint = new THREE.Vector3(0.15, 1, 0.1);
    const upPerp = hint.clone().addScaledVector(toPlanet, -hint.dot(toPlanet)).normalize();
    const ringN = upPerp.clone().multiplyScalar(Math.cos(0.38)).addScaledVector(toPlanet, -Math.sin(0.38)).normalize();
    this.ringN = ringN;
    this.planetGroup = new THREE.Group();
    this.planetGroup.name = 'planet';
    this.group.add(this.planetGroup);
    const center = new THREE.Vector3();
    this.planetCenter = center;
    this.ringTex = makeRingTexture();

    const common = () => ({
      uSunDir: { value: this.sunDir },
      uSunColor: { value: this.sunColor },
      uCenter: { value: center },
      uRingN: { value: ringN },
      uRingIn: { value: ringIn },
      uRingOut: { value: ringOut },
      uRingTex: { value: this.ringTex },
      uR: { value: R }
    });
    const worldVert = /* glsl */`
      varying vec3 vNormal;
      varying vec3 vWorld;
      varying vec2 vUv;
      ${LOG_DEPTH_V}
      void main() {
        vUv = uv;
        vNormal = normalize(mat3(modelMatrix) * normal);
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorld = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
        ${LOG_DEPTH_V_MAIN}
      }`;
    const planetMat = new THREE.ShaderMaterial({
      uniforms: {
        ...common(),
        uMap: { value: getGasGiantTexture() },
        uAtmo: { value: new THREE.Color(0.45, 0.62, 1.0) }
      },
      vertexShader: worldVert,
      fragmentShader: /* glsl */`
        uniform sampler2D uMap;
        uniform sampler2D uRingTex;
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        uniform vec3 uCenter;
        uniform vec3 uRingN;
        uniform float uRingIn;
        uniform float uRingOut;
        uniform vec3 uAtmo;
        varying vec3 vNormal;
        varying vec3 vWorld;
        varying vec2 vUv;
        ${LOG_DEPTH_F}
        void main() {
          ${LOG_DEPTH_F_MAIN}
          vec3 n = normalize(vNormal);
          vec3 v = normalize(cameraPosition - vWorld);
          // Flow detail: three scales of zonal shear curl the belts into crisp
          // jet-stream eddies, festoons and turbulent cloud tops
          vec2 q1 = vec2(vUv.x * 5.0 + 0.13, abs(fract(vUv.y * 2.0 + 0.2) * 2.0 - 1.0));
          vec2 q2 = vec2(vUv.x * 13.0 + 0.57, abs(fract(vUv.y * 5.5 + 0.4) * 2.0 - 1.0));
          vec2 q3 = vec2(vUv.x * 27.0 + 0.31, abs(fract(vUv.y * 11.0 + 0.7) * 2.0 - 1.0));
          vec3 w1 = texture2D(uMap, q1).rgb;
          vec3 w2 = texture2D(uMap, q2).rgb;
          vec3 w3 = texture2D(uMap, q3).rgb;
          float lum1 = dot(w1, vec3(0.5, 0.4, 0.1)), lum2 = dot(w2, vec3(0.5, 0.4, 0.1)), lum3 = dot(w3, vec3(0.5, 0.4, 0.1));
          vec2 uv = vUv + vec2((lum1 - 0.4) * 0.018 + (lum3 - 0.45) * 0.004,
                               (w1.r - w1.b - 0.12) * 0.032 + (lum2 - 0.4) * 0.012);
          vec3 albedo = texture2D(uMap, uv).rgb;
          albedo *= 0.76 + 0.46 * lum2 + 0.14 * lum3;
          // deeper, richer zonal belts with warm-cool cloud stratification
          float al = dot(albedo, vec3(0.3, 0.5, 0.2));
          albedo = max(mix(vec3(al), albedo, 1.42), 0.0) * mix(0.75, 1.15, smoothstep(0.18, 0.62, al));
          float ndl = dot(n, uSunDir);
          float mu = max(dot(n, v), 0.0);
          // Thick atmosphere: Minnaert-like limb darkening + warm amber sunset terminator
          float lit = pow(max(ndl, 0.0), 0.88) * (0.34 + 0.66 * pow(mu, 0.55));
          float term = smoothstep(-0.08, 0.22, ndl);
          vec3 tint = mix(vec3(1.0, 0.44, 0.22), vec3(1.0), smoothstep(-0.02, 0.36, ndl));
          // Ring shadow: where the ray toward the sun crosses the ring plane
          vec3 rel = vWorld - uCenter;
          float denom = dot(uSunDir, uRingN);
          float shadow = 1.0;
          if (abs(denom) > 1e-4) {
            float t = -dot(rel, uRingN) / denom;
            if (t > 0.0) {
              float u = (length(rel + uSunDir * t) - uRingIn) / (uRingOut - uRingIn);
              if (u > 0.0 && u < 1.0) shadow = 1.0 - 0.92 * texture2D(uRingTex, vec2(u, 0.5)).a;
            }
          }
          vec3 col = albedo * uSunColor * lit * term * tint * shadow * 0.82;
          // Night side: faint ring-shine + deep cosmic starlight
          float shine = pow(max(1.0 - abs(dot(n, uRingN)), 0.0), 3.0);
          col += (vec3(0.12, 0.28, 0.56) + albedo * (0.32 + shine)) * 0.013;
          // Atmospheric Rayleigh + sunset Mie veil: electric azure along the sunlit
          // limb and a warm golden-amber scattering band hugging the twilight arc
          float rimF = pow(max(1.0 - mu, 0.0), 2.8);   // mu can round past 1
          float twilight = smoothstep(-0.22, 0.14, ndl) * (1.0 - smoothstep(0.08, 0.44, ndl));
          vec3 limbCol = mix(vec3(1.0, 0.54, 0.24), uAtmo, smoothstep(-0.05, 0.32, ndl));
          col += limbCol * rimF * smoothstep(-0.22, 0.45, ndl) * (0.68 + 0.35 * twilight) * (0.35 + 0.65 * shadow);
          col += uAtmo * pow(max(1.0 - mu, 0.0), 5.5) * smoothstep(-0.4, 0.08, ndl)
               * pow(max(dot(-v, uSunDir), 0.0), 3.0) * 1.9;
          gl_FragColor = vec4(col, 1.0);
        }`
    });
    this.planet = new THREE.Mesh(new THREE.SphereGeometry(R, 128, 64), planetMat);
    // Poles along the ring normal (SphereGeometry poles are +Y)
    this.planet.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), ringN);
    this.planetGroup.add(this.planet);

    // Limb halo: two-layer Rayleigh + Mie exosphere glow just outside the disc
    const haloMat = new THREE.ShaderMaterial({
      uniforms: { ...common(), uAtmo: { value: new THREE.Color(0.42, 0.72, 1.0) } },
      vertexShader: worldVert,
      fragmentShader: /* glsl */`
        uniform vec3 uSunDir;
        uniform vec3 uCenter;
        uniform float uR;
        uniform vec3 uAtmo;
        varying vec3 vWorld;
        ${LOG_DEPTH_F}
        void main() {
          ${LOG_DEPTH_F_MAIN}
          vec3 rd = normalize(vWorld - cameraPosition);
          float tca = dot(uCenter - cameraPosition, rd);
          vec3 closest = cameraPosition + rd * tca;
          float b = length(closest - uCenter) / uR;      // impact parameter
          if (b < 1.0) discard;
          float h = b - 1.0;
          float halo = exp(-h / 0.008) * 1.15 + exp(-h / 0.036) * 0.28;
          float nds = dot(normalize(closest - uCenter), uSunDir);
          float lit = smoothstep(-0.34, 0.42, nds);
          vec3 atmoCol = mix(vec3(1.0, 0.56, 0.26), uAtmo, smoothstep(-0.18, 0.28, nds));
          gl_FragColor = vec4(atmoCol * halo * lit, 1.0);
        }`,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false
    });
    this.planetHalo = new THREE.Mesh(new THREE.SphereGeometry(R * 1.12, 96, 48), haloMat);
    this.planetGroup.add(this.planetHalo);

    // Rings: radial density texture, azimuthal ice shimmer, lit vs backlit face, planet shadow
    const ringGeom = new THREE.RingGeometry(ringIn, ringOut, 256, 1);
    const uv = ringGeom.attributes.uv;
    const p = ringGeom.attributes.position;
    for (let i = 0; i < uv.count; i++) {
      const r = Math.hypot(p.getX(i), p.getY(i));
      uv.setXY(i, (r - ringIn) / (ringOut - ringIn), 0.5);
    }
    const ringMat = new THREE.ShaderMaterial({
      uniforms: common(),
      vertexShader: worldVert,
      fragmentShader: /* glsl */`
        uniform sampler2D uRingTex;
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        uniform vec3 uCenter;
        uniform vec3 uRingN;
        uniform float uR;
        varying vec2 vUv;
        varying vec3 vWorld;
        ${LOG_DEPTH_F}
        void main() {
          ${LOG_DEPTH_F_MAIN}
          vec4 t = texture2D(uRingTex, vUv);
          vec3 rel = vWorld - uCenter;
          float along = dot(rel, uSunDir);
          vec3 perp = rel - uSunDir * along;
          // the planet's shadow across the far arc (crisp soft penumbra)
          float shadow = along < 0.0 ? smoothstep(uR * 0.985, uR * 1.03, length(perp)) : 1.0;
          vec3 rd = normalize(vWorld - cameraPosition);
          float a = t.a;
          float sunSide = sign(dot(uSunDir, uRingN));
          float camSide = sign(dot(cameraPosition - uCenter, uRingN));
          float ndl = abs(dot(uSunDir, uRingN));
          // Subtle azimuthal ice-clump sheen (breaks uniform flat radial arcs)
          vec3 rDir = rel * inversesqrt(max(dot(rel, rel), 1e-12));
          float az = sin(dot(rDir, vec3(29.0, 17.0, 41.0)) + vUv.x * 110.0) * 0.5 + 0.5;
          float ice = 0.92 + 0.16 * az;
          // Lit face: dense bands reflect, thin ones are dim. Unlit face:
          // only light that made it THROUGH shows - dense B ring goes dark,
          // translucent gaps glow warm-ivory.
          float reflectF = (0.32 + 0.72 * a) * (0.42 + 0.58 * ndl) * ice;
          float transF = (4.0 * a * (1.0 - a) * 0.46 + (1.0 - a) * 0.12) * ice;
          float face = sunSide == camSide ? reflectF : transF;
          // forward scattering by fine ring dust when looking up-sun, and an
          // opposition surge with the sun behind the viewer
          float fwd = pow(max(dot(rd, uSunDir), 0.0), 5.0) * (1.0 - a) * 1.45;
          float opp = pow(max(dot(-rd, uSunDir), 0.0), 10.0) * 0.38;
          vec3 col = t.rgb * uSunColor * (0.01 + shadow * (face * (0.9 + opp) + fwd));
          gl_FragColor = vec4(col, a * 0.84);
        }`,
      transparent: true,
      side: THREE.DoubleSide,
      depthWrite: false
    });
    this.rings = new THREE.Mesh(ringGeom, ringMat);
    this.rings.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), ringN);
    this.planetGroup.add(this.rings);

    // Companion icy/rocky moon orbiting just outside the outer ring arc:
    // catches crisp solar crescent + warm ochre planet-shine on its night side
    const moonR = R * 0.105;
    const ringU = new THREE.Vector3().crossVectors(ringN, toPlanet).normalize();
    const ringV = new THREE.Vector3().crossVectors(ringN, ringU).normalize();
    const moonOffset = ringU.clone().multiplyScalar(R * 2.15)
      .addScaledVector(ringV, -R * 1.35)
      .addScaledVector(ringN, R * 0.42);
    const moonMat = new THREE.ShaderMaterial({
      uniforms: {
        uSunDir: { value: this.sunDir },
        uSunColor: { value: this.sunColor },
        uCenter: { value: center }
      },
      vertexShader: worldVert,
      fragmentShader: /* glsl */`
        uniform vec3 uSunDir;
        uniform vec3 uSunColor;
        uniform vec3 uCenter;
        varying vec3 vNormal;
        varying vec3 vWorld;
        varying vec2 vUv;
        ${LOG_DEPTH_F}
        void main() {
          ${LOG_DEPTH_F_MAIN}
          vec3 n = normalize(vNormal);
          vec3 v = normalize(cameraPosition - vWorld);
          // Procedural icy-regolith maria & crater albedo from spherical harmonics
          float m1 = sin(vUv.x * 18.85 + sin(vUv.y * 12.56)) * cos(vUv.y * 15.7 + 0.7);
          float m2 = sin(vUv.x * 43.98 - vUv.y * 28.27) * sin(vUv.y * 37.7 + vUv.x * 12.56);
          float maria = smoothstep(-0.2, 0.55, m1 * 0.65 + m2 * 0.35);
          vec3 albedo = mix(vec3(0.32, 0.33, 0.36), vec3(0.68, 0.66, 0.63), maria);
          float ndl = max(dot(n, uSunDir), 0.0);
          float mu = max(dot(n, v), 0.0);
          // Lommel-Seeliger-like dusty regolith reflectance (brighter near limb)
          float reg = ndl / (ndl + mu * 0.65 + 0.18);
          vec3 toP = uCenter - vWorld;
          vec3 pDir = toP * inversesqrt(max(dot(toP, toP), 1e-12));
          float pBounce = max(dot(n, pDir), 0.0) * 0.09;
          vec3 col = albedo * (uSunColor * reg * 1.15 + vec3(0.95, 0.68, 0.42) * pBounce + vec3(0.008, 0.011, 0.018));
          gl_FragColor = vec4(col, 1.0);
        }`
    });
    this.moon = new THREE.Mesh(new THREE.SphereGeometry(moonR, 36, 24), moonMat);
    this.moon.position.copy(moonOffset);
    this.planetGroup.add(this.moon);
    // These meshes keep their real vertices, so Three can cull each by its
    // own bounds. The rings and moon can still appear beyond the planet.
  }

  // -------------------------------------------------------------------------
  /**
   * PMREM environment from the baked sky (boosted, plus a cool fill lobe
   * opposite the sun), the sun and the planet - gives the metallic hull
   * plating reflections with some colour instead of pure black.
   */
  _buildEnvMap() {
    // Three's PMREMGenerator allocates half-float intermediates. Keep the
    // sky and light the shadow side directly on byte-only framebuffers.
    if (!this.gfx.hdr) {
      this.ambient.intensity = 1.55;
      this.rimLight.intensity = 1.15;
      return;
    }
    const envScene = new THREE.Scene();
    const sky = new THREE.Mesh(new THREE.BoxGeometry(2000, 2000, 2000), this._skyMaterial(2.6));
    const k = this.fillScale;
    sky.material.uniforms.uFill.value.setRGB(...ENV_FILL).multiplyScalar(k);
    sky.material.uniforms.uBounce.value.setRGB(...ENV_BOUNCE).multiplyScalar(k);
    sky.material.uniforms.uAmbient.value.setRGB(...ENV_AMBIENT).multiplyScalar(k);
    envScene.add(sky);
    const sun = new THREE.Mesh(new THREE.SphereGeometry(900 * Math.tan(0.03), 16, 12),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(30, 27, 23) }));
    sun.position.copy(this.sunDir).multiplyScalar(900);
    envScene.add(sun);
    const planet = new THREE.Mesh(new THREE.SphereGeometry(900 * Math.sin(PLANET_LIGHT_RADIUS), 32, 24),
      new THREE.MeshLambertMaterial({ map: getGasGiantTexture() }));
    planet.position.copy(this.planetDir).multiplyScalar(900);
    envScene.add(planet);
    const l = new THREE.DirectionalLight(0xffffff, 2.2);
    l.position.copy(this.sunDir).multiplyScalar(1000);
    envScene.add(l);

    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const rt = pmrem.fromScene(envScene, 0.02, 0.1, 5000);
    this.scene.environment = rt.texture;
    this.envRT?.dispose();
    this.envRT = rt;
    pmrem.dispose();
    sky.geometry.dispose(); sky.material.dispose();
    sun.geometry.dispose(); sun.material.dispose();
    planet.geometry.dispose(); planet.material.dispose();
  }

  // -------------------------------------------------------------------------
  update(camera, delta, focus = null, viewDist = 0, subjects = null, subjectCount = 0) {
    this.time += delta;
    this._fitShadow(camera, focus, viewDist || camera.userData.viewDist || 100, subjects, subjectCount);
    const cp = camera.position;
    // Keep the far backdrop centred on the camera so it never gets parallax
    this.skyMesh.position.copy(cp);
    this.stars.position.copy(cp);
    this.stars.material.uniforms.uDefocus.value = camera.userData.burnFocus || 0;
    this.sun.position.copy(cp).addScaledVector(this.sunDir, SUN_DIST);
    this.planetGroup.position.copy(cp).addScaledVector(this.planetDir, PLANET_DIST);
    this.planetCenter.copy(this.planetGroup.position);

    // Rim / kicker: a cool light from beyond the subject, a little above the
    // view axis and swung toward the side of the frame AWAY from the sun, so
    // the faces the key leaves in shadow get a blue edge-light (warm key,
    // cool kicker) instead of a flat ambient. The swing follows the sun's
    // screen side smoothly, so orbiting through the sun line never pops.
    camera.getWorldDirection(_fwd);
    _up.copy(camera.up).applyQuaternion(camera.quaternion);
    _right.crossVectors(_fwd, _up).normalize();
    const side = THREE.MathUtils.clamp(this.sunDir.dot(_right) * 2.5, -1, 1);
    this.rimLight.position.copy(_fwd).addScaledVector(_up, 0.3).addScaledVector(_right, -0.6 * side)
      .normalize().multiplyScalar(1000);

    this.dust.update(camera, delta);
  }
}

const _fwd = new THREE.Vector3();
const _up = new THREE.Vector3();
const _right = new THREE.Vector3();
const _shCenter = new THREE.Vector3();
const _noSubjects = [];

/**
 * Free the GPU resources of every mesh / points / line under `root`:
 * geometries, materials and their (non render-target) textures. Shared
 * cached textures are safe to dispose; three re-uploads them on next use.
 */
export function disposeTree(root) {
  const seen = new Set();
  const tex = (t) => {
    if (t?.isTexture && !t.isRenderTargetTexture && !seen.has(t)) { seen.add(t); t.dispose(); }
  };
  root.traverse(o => {
    if (o.geometry && !seen.has(o.geometry)) { seen.add(o.geometry); o.geometry.dispose(); }
    if (o.isInstancedMesh) o.dispose();
    for (const m of [].concat(o.material || [])) {
      if (seen.has(m)) continue;
      seen.add(m);
      for (const k in m) tex(m[k]);
      for (const k in m.uniforms || {}) tex(m.uniforms[k]?.value);
      m.dispose();
    }
  });
}

/**
 * Graphics quality: 'low' | 'medium' | 'high', plus a render scale that
 * follows the measured frame rate.
 *
 * Resolution order: `?gfx=low|medium|high` URL parameter, then the choice
 * saved in localStorage by the GFX button / G hotkey, then auto-detection:
 * software rasterisers and mobile devices start on 'low', integrated
 * desktop graphics on 'medium', everything else on 'high'. When even the
 * smallest render scale misses the frame budget, a detected tier goes without
 * its extras for a while (`leanPreset`), and the next battle opens one tier
 * lower if it still does. In the middle of a battle the tier itself steps down
 * (never up) only when the picture crawls: that means compiling other shaders.
 * A tier the viewer picked is never changed.
 *
 * The render modules (Environment, PostFX, DustMotes, the hull materials,
 * the effects) subscribe with onChange() or read `preset` when they build;
 * nothing else in the viewer needs to know the level.
 */
import { FrameGovernor } from './FrameGovernor.js';

export const QUALITY_LEVELS = ['low', 'medium', 'high'];

/**
 * What each tier pays for. The last block is read by the effect modules:
 *   hullDetail   0 plate maps only | 1 + detail layer | 2 + full close-up finish
 *   plumeDetail  0 cheapest plume/jet shading | 1 | 2 full
 *   fireSteps    ray-march steps through a volumetric fireball (0 = impostor)
 *   fxScale      share of the full particle budget
 *   compactHdr   R11F_G11F_B10F colour buffers (half the bandwidth of RGBA16F)
 */
export const QUALITY_PRESETS = {
  low: {
    msaa: 0,             // 4x MSAA on the half-float target is ~650 ms/frame in SwiftShader
    fxaa: true,          // folded into the composite pass, no extra target
    aberration: false,
    godRays: false,
    dust: false,
    skySize: 512,        // baked sky cube face size
    starCount: 9500,     // brightest-first, so low keeps the prominent stars
    bloomMips: 5,
    fleetPixels: 52,     // switch to the merged hull below this screen length
    shadows: false,      // sun shadow map (hull self-shadowing)
    shadowMapSize: 0,
    streak: false,       // anamorphic lens streak off the bloom chain
    ao: false,           // screen-space ambient occlusion
    pixelRatioCap: 1,
    minScale: 0.6,       // smallest share of the starting pixel ratio the governor may use
    hullDetail: 0, plumeDetail: 0, fireSteps: 0, fxScale: 0.5, compactHdr: true
  },
  medium: {
    msaa: 0,
    fxaa: true,
    aberration: false,
    godRays: false,
    dust: true,
    skySize: 1024,
    starCount: 13500,
    bloomMips: 6,
    fleetPixels: 40,
    shadows: true,
    shadowMapSize: 2048,
    streak: true,
    ao: true,
    pixelRatioCap: 1.25,
    minScale: 0.6,
    hullDetail: 1, plumeDetail: 1, fireSteps: 14, fxScale: 0.75, compactHdr: true
  },
  high: {
    msaa: 4,
    fxaa: false,
    aberration: true,
    godRays: true,
    dust: true,
    skySize: 1024,
    starCount: 18000,
    bloomMips: 6,
    fleetPixels: 32,
    shadows: true,
    shadowMapSize: 4096, // halved on software GL (Environment._shadowSize)
    streak: true,
    ao: true,
    pixelRatioCap: 1.5,
    minScale: 0.6,
    hullDetail: 2, plumeDetail: 2, fireSteps: 28, fxScale: 1, compactHdr: false
  }
};

// Keep even a manually requested high tier within a phone's buffer budget.
// In particular, avoid 4x MSAA on an HDR colour + depth target and a 4K
// shadow map. (2K is the least that draws a shadow's edge as a line on a
// real-size hull close up, 1K leaves 15 cm texels; the tier is
// opt-in.) HUD text is native resolution at either setting.
// `pixelRatioCap` is where a phone starts; the governor sharpens the picture
// up to `pixelRatioMax` only while the frame rate holds.
export const MOBILE_PRESETS = {
  low: { ...QUALITY_PRESETS.low, bloomMips: 4, fleetPixels: 64, pixelRatioCap: 1.25, pixelRatioMax: 2 },
  medium: {
    ...QUALITY_PRESETS.medium, shadowMapSize: 1536, skySize: 512, bloomMips: 5, fleetPixels: 52,
    ao: false, pixelRatioMax: 1.75, fireSteps: 10, fxScale: 0.6
  },
  high: {
    ...QUALITY_PRESETS.high, msaa: 0, fxaa: true, shadowMapSize: 2048,
    skySize: 512, starCount: 13500, pixelRatioCap: 1.25, pixelRatioMax: 1.75, bloomMips: 5, fleetPixels: 44,
    hullDetail: 1, plumeDetail: 1, fireSteps: 14, fxScale: 0.75, compactHdr: true
  }
};

/**
 * The same tier without what can go while a battle runs: no material of a ship
 * or an effect gets another shader (the lights still cast shadows, the detail
 * levels stay), only passes and buffers fall away.
 */
export function leanPreset(p) {
  return { ...p, msaa: 0, fxaa: true, aberration: false, godRays: false, streak: false, ao: false,
    shadowMapSize: Math.min(p.shadowMapSize, 2048) };
}

export function isMobileDevice(host = globalThis) {
  const { navigator: nav, screen } = host;
  return !!(nav?.userAgentData?.mobile || host.matchMedia?.('(pointer: coarse)').matches ||
    (nav?.maxTouchPoints > 0 && Math.min(screen?.width, screen?.height) <= 1024));
}

// Half-float sampling alone doesn't guarantee a renderable colour target.
// Several mobile GPUs expose RGBA16F render targets but no RGBA32F support.
export function supportsHDR(renderer) {
  const ext = renderer.extensions;
  if (renderer.capabilities?.isWebGL2 === false &&
      !(ext?.has('OES_texture_half_float') && ext.has('OES_texture_half_float_linear'))) return false;
  return !!(ext?.has?.('EXT_color_buffer_float') || ext?.has?.('EXT_color_buffer_half_float'));
}

const STORAGE_KEY = 'aic.gfxQuality';
// Desktop GPUs that share the CPU's memory and power budget. ANGLE names
// them "Intel(R) UHD Graphics 620", "AMD Radeon(TM) Graphics", ... Arc is a
// discrete card; Apple silicon is left on high (its GPU is far wider).
const INTEGRATED_RE = /intel(?!.*\barc\b)|\b(u?hd|iris)\b.*graphics|radeon(\(tm\))? (vega \d+ )?graphics|adreno|mali|powervr|videocore/i;
const SOFTWARE_RE = /swiftshader|llvmpipe|softpipe|lavapipe|software|basic render|mesa offscreen|gdi generic/i;

export function isValidQuality(q) {
  return QUALITY_LEVELS.includes(q);
}

/** True when the unmasked WebGL renderer string names a CPU rasteriser. */
export function isSoftwareRenderer(rendererName) {
  return SOFTWARE_RE.test(String(rendererName || ''));
}

/** True for a desktop GPU without its own memory (starts on 'medium'). */
export function isIntegratedRenderer(rendererName) {
  return INTEGRATED_RE.test(String(rendererName || ''));
}

/** Pick the level: explicit param > saved choice > auto-detect. */
export function resolveQuality({ param = null, stored = null, rendererName = '', mobile = false } = {}) {
  if (isValidQuality(param)) return param;
  if (isValidQuality(stored)) return stored;
  if (mobile || isSoftwareRenderer(rendererName)) return 'low';
  return isIntegratedRenderer(rendererName) ? 'medium' : 'high';
}

export function nextQuality(level) {
  const i = QUALITY_LEVELS.indexOf(level);
  return QUALITY_LEVELS[(i + 1) % QUALITY_LEVELS.length];
}

/** Unmasked GL renderer name, or '' if the extension is unavailable. */
export function detectRendererName(renderer) {
  try {
    const gl = renderer.getContext();
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    if (ext) return String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) || '');
    return String(gl.getParameter(gl.RENDERER) || '');
  } catch {
    return '';
  }
}

function readStored() {
  try { return globalThis.localStorage?.getItem(STORAGE_KEY) ?? null; } catch { return null; }
}

function writeStored(level) {
  try { globalThis.localStorage?.setItem(STORAGE_KEY, level); } catch { /* private mode */ }
}

function readParam() {
  try {
    const q = new URLSearchParams(globalThis.location?.search || '').get('gfx');
    if (q === 'auto') { globalThis.localStorage?.removeItem(STORAGE_KEY); return null; }
    return q;
  } catch {
    return null;
  }
}

// The page-wide GFX button / G key drive whichever settings installed them last.
let _active = null;
let _keyInstalled = false;
// The tier the last battle of this visit would have needed (GraphicsSettings.dispose).
let _needed = null;

export class GraphicsSettings {
  constructor(renderer) {
    this.renderer = renderer;
    this.rendererName = detectRendererName(renderer);
    this.software = isSoftwareRenderer(this.rendererName);
    this.mobile = isMobileDevice();
    this.hdr = supportsHDR(renderer);
    this.presets = this.mobile ? MOBILE_PRESETS : QUALITY_PRESETS;
    // Depth textures are optional on WebGL 1. A missing attachment makes
    // the whole scene target incomplete. Only AO and sun rays need it.
    if (renderer.capabilities?.isWebGL2 === false && !renderer.extensions.has('WEBGL_depth_texture')) {
      this.presets = { ...this.presets, high: { ...this.presets.high, ao: false, godRays: false } };
    }
    const param = readParam(), stored = readStored();
    this.level = resolveQuality({ param, stored, rendererName: this.rendererName, mobile: this.mobile });
    /** The tier was detected, not picked: the governor may lower it. */
    this.auto = !isValidQuality(param) && !isValidQuality(stored);
    if (this.auto && _needed && QUALITY_LEVELS.indexOf(_needed) < QUALITY_LEVELS.indexOf(this.level)) this.level = _needed;
    this.governor = new FrameGovernor();
    this.leanPresets = Object.fromEntries(QUALITY_LEVELS.map(l => [l, leanPreset(this.presets[l])]));
    this.listeners = new Set();
    this.button = null;
    this._applyPixelRatio();
  }

  get preset() {
    return (this.governor.lean ? this.leanPresets : this.presets)[this.level];
  }

  /** The next cheaper tier, or the same when there is none. */
  get lower() {
    return QUALITY_LEVELS[Math.max(0, QUALITY_LEVELS.indexOf(this.level) - 1)];
  }

  onChange(fn) {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  set(level, { persist = true, auto = false } = {}) {
    if (!isValidQuality(level) || level === this.level) return;
    this.level = level;
    if (!auto) this.auto = false;
    if (persist) writeStored(level);
    this.governor.reset();
    this._applyPixelRatio();
    for (const fn of this.listeners) fn(level, this.preset);
    this._syncButton();
    // SceneManager.onResize resizes the renderer + post chain for the new DPR
    try { globalThis.dispatchEvent?.(new Event('resize')); } catch { /* node */ }
  }

  toggle() {
    this.set(nextQuality(this.level));
  }

  /**
   * One displayed frame, from the main loop: `interval` ms since the last
   * one and the `cpu` ms the page spent on it. Adjusts the render scale
   * when the frame rate calls for it; true when the renderer was resized.
   * Capture runs and software GL never call this, so a frame's pixels
   * stay a function of the battle time there.
   */
  measure(interval, cpu) {
    const p = this.preset;
    const start = Math.min(globalThis.devicePixelRatio || 1, p.pixelRatioCap);
    const max = Math.min(globalThis.devicePixelRatio || 1, p.pixelRatioMax || p.pixelRatioCap);
    const lowerable = this.auto && this.level !== this.lower;
    const verdict = this.governor.frame(interval, cpu, { min: p.minScale, max: Math.max(1, max / start), lean: lowerable });
    if (verdict === 'lean') {
      for (const fn of this.listeners) fn(this.level, this.preset);
      return true;
    }
    if (verdict === 'tier' && lowerable) {
      this.set(this.lower, { persist: false, auto: true });
      return true;
    }
    return verdict === 'scale' && this._applyPixelRatio();
  }

  _applyPixelRatio() {
    const dpr = globalThis.devicePixelRatio || 1;
    const want = Math.min(dpr, this.preset.pixelRatioCap) * this.governor.scale;
    if (Math.abs(this.renderer.getPixelRatio() - want) <= 1e-3) return false;
    this.renderer.setPixelRatio(want);
    return true;
  }

  /**
   * GFX button in the view controls + the G hotkey. Idempotent across
   * reloads: every renderer gets its own GraphicsSettings, but the page
   * keeps ONE button and ONE key handler, which drive the newest settings.
   */
  installControls() {
    if (typeof document === 'undefined') return;
    _active = this;
    let b = document.getElementById('gfxBtn');
    if (!b) {
      const host = document.getElementById('viewControls');
      if (host) {
        b = document.createElement('button');
        b.id = 'gfxBtn';
        b.type = 'button';
        b.addEventListener('click', () => _active?.toggle());
        host.appendChild(b);
      }
    }
    this.button = b || null;
    this._syncButton();
    if (!_keyInstalled) {
      _keyInstalled = true;
      document.addEventListener('keydown', (e) => {
        if (e.code !== 'KeyG' || e.altKey || e.ctrlKey || e.metaKey) return;
        const t = e.target;
        if (t && (['INPUT', 'TEXTAREA', 'SELECT'].includes(t.tagName) || t.isContentEditable)) return;
        _active?.toggle();
      });
    }
  }

  /** Drop subscribers and hand the shared controls back (renderer disposal). */
  dispose() {
    this.listeners.clear();
    _needed = !this.auto ? null : this.governor.lean ? this.lower : this.level;
    if (_active === this) _active = null;
    if (globalThis.__gfx === this) delete globalThis.__gfx;
    this.button = null;
    _settings.delete(this.renderer);
  }

  _syncButton() {
    if (!this.button) return;
    this.button.innerHTML = `GFX ${{ low: 'LOW', medium: 'MED', high: 'HIGH' }[this.level]} <kbd>G</kbd>`;
    this.button.classList.toggle('active', this.level !== 'low');
    this.button.setAttribute('aria-label', `Graphics quality: ${this.level}`);
    this.button.title = `Graphics quality (G)${this.software ? ' - software renderer detected' : ''}`;
  }
}

const _settings = new WeakMap();
/** One GraphicsSettings per renderer, shared by every render module. */
export function getGraphicsSettings(renderer) {
  let s = _settings.get(renderer);
  if (!s) {
    s = new GraphicsSettings(renderer);
    _settings.set(renderer, s);
    if (typeof window !== 'undefined') window.__gfx = s;
  }
  return s;
}

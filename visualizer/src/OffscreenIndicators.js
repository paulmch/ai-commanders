import * as THREE from 'three';
import { setHidden, setStyle } from './hudDom.js';
import { panelBox, viewInsets } from './ViewInsets.js';
import { THREAT_IMMINENT_S, WAVE_DISTANT_S } from './ContactOverlay.js';

/**
 * Edge chevrons for what is outside the view (LV-09): one per fleet with
 * ships off screen ("◀ BETA ×6 · 412 km") and one for the selected ship.
 * Clicking a fleet chevron frames it. Own container; ContactOverlay keeps
 * the on-screen brackets.
 */

/**
 * Where a ray from the view centre towards (x, y) leaves the inset rect.
 * @returns {{x, y, angle}} screen position on the rect edge and the ray angle
 */
export function edgePoint(cx, cy, x, y, rect) {
  let dx = x - cx;
  let dy = y - cy;
  if (Math.abs(dx) < 1e-6 && Math.abs(dy) < 1e-6) dy = 1;
  const tx = dx > 0 ? (rect.right - cx) / dx : dx < 0 ? (rect.left - cx) / dx : Infinity;
  const ty = dy > 0 ? (rect.bottom - cy) / dy : dy < 0 ? (rect.top - cy) / dy : Infinity;
  const t = Math.max(0, Math.min(tx, ty));
  return { x: cx + dx * t, y: cy + dy * t, angle: Math.atan2(dy, dx) };
}

/**
 * Screen projection of a scene point, flipped when behind the camera so the
 * chevron still points the right way round.
 * @returns {{x, y, onScreen}}
 */
export function projectToScreen(point, camera, width, height, rect, scratch = new THREE.Vector3()) {
  const view = scratch.copy(point).applyMatrix4(camera.matrixWorldInverse);
  const behind = view.z > -camera.near;
  // Avoid projecting a point on the camera plane to infinity. Its bearing
  // is still useful for a fast object passing behind the camera.
  if (behind) view.z = -Math.max(camera.near, Math.abs(view.z));
  scratch.applyMatrix4(camera.projectionMatrix);
  const { x, y } = scratch;
  const sx = (x + 1) * width / 2;
  const sy = (1 - y) * height / 2;
  const onScreen = !behind && sx >= rect.left && sx <= rect.right && sy >= rect.top && sy <= rect.bottom;
  if (behind) {
    // Push far out along the flipped direction so it lands on the edge
    return { x: width / 2 + (sx - width / 2) * 1e3, y: height / 2 + (sy - height / 2) * 1e3, onScreen: false };
  }
  return { x: sx, y: sy, onScreen };
}

/**
 * Slide an edge point along its edge until it is clear of the blockers
 * (a chevron under the track HUD reads as part of it).
 */
export function avoidBlockers(edge, blockers, step = 18, tries = 24, bounds = null) {
  const inside = (x, y) => blockers.some(b => x >= b.left && x <= b.right && y >= b.top && y <= b.bottom);
  if (!inside(edge.x, edge.y)) return edge;
  // Along a vertical edge (left/right) move in y, along a horizontal one in x
  const vertical = bounds ? Math.min(Math.abs(edge.x - bounds.left), Math.abs(edge.x - bounds.right)) < 1
    : Math.abs(Math.cos(edge.angle)) > Math.abs(Math.sin(edge.angle));
  for (let i = 1; i <= tries; i++) {
    for (const sign of [-1, 1]) {
      const x = vertical ? edge.x : edge.x + sign * i * step;
      const y = vertical ? edge.y + sign * i * step : edge.y;
      if (bounds && (x < bounds.left - 1 || x > bounds.right + 1 || y < bounds.top - 1 || y > bounds.bottom + 1)) continue;
      if (!inside(x, y)) return { ...edge, x, y };
    }
  }
  // A swipeable row of alerts can span the whole top of a phone.
  // Continue around the nearest corner. If bearings already fill that
  // edge, allow one more button beside them.
  if (bounds && !vertical) {
    const left = edge.x < (bounds.left + bounds.right) / 2;
    const dy = edge.y < (bounds.top + bounds.bottom) / 2 ? step : -step;
    for (const inset of [0, 2 * step]) {
      const x = left ? bounds.left + inset : bounds.right - inset;
      if (x < bounds.left || x > bounds.right) continue;
      for (let i = 0; i <= tries; i++) {
        const y = edge.y + dy * i;
        if (y < bounds.top - 1 || y > bounds.bottom + 1) break;
        if (!inside(x, y)) return { ...edge, x, y };
      }
    }
  }
  return edge;
}

// A close-up can put a breach, muzzle flash or engine plume directly
// behind a phone's edge buttons. Reserve just the two places where the
// projected hull axis meets the edge, including a little beyond each end.
function protectShipEnds(boxes, rect, ship, center, camera, height, scratch) {
  const size = ship.userData.drawn || ship.userData.size;
  if (!size) return;
  const depth = -scratch.copy(ship.position).applyMatrix4(camera.matrixWorldInverse).z;
  const scale = 0.5 * height * camera.projectionMatrix.elements[5] / depth;
  const axis = scratch.set(0, 0, 1).applyQuaternion(ship.quaternion).transformDirection(camera.matrixWorldInverse);
  const span = scale * size.length * Math.hypot(axis.x, axis.y);
  if (span < 90) return;
  const pad = Math.min(64, 20 + 0.75 * size.width * scale);
  for (const sign of [-1, 1]) {
    const { x, y } = edgePoint(center.x, center.y, center.x + sign * axis.x, center.y - sign * axis.y, rect);
    if (Math.hypot(x - center.x, y - center.y) > 0.9 * span + pad) continue;
    boxes.push({ left: x - pad, right: x + pad, top: y - pad, bottom: y + pad });
  }
}

/**
 * Viewport area left for the battle: inside the header and transport bar
 * and clear of the side columns (`insets`, ViewInsets.viewInsets). A ship
 * under the command net or the registry is off screen for the chevrons.
 */
export function insetRectFor(width, height, insets = {}) {
  const rect = { left: 16, top: 96, right: width - 16, bottom: height - 104 };
  if (insets.left > 0) rect.left = Math.max(rect.left, insets.left + 10);
  if (insets.right > 0) rect.right = Math.min(rect.right, width - insets.right - 10);
  return rect;
}

/** Corner and top-centre HUD boxes a chevron slides clear of (avoidBlockers). */
export const BLOCKER_IDS = ['trackHud', 'viewControls', 'directorChip', 'liveHud', 'liveConnection', 'killFeed', 'resultBanner'];

export class OffscreenIndicators {
  constructor({ onFleet, onShip } = {}) {
    this.root = document.createElement('div');
    this.root.id = 'offscreenIndicators';
    (document.getElementById('app') || document.body).appendChild(this.root);
    this.onFleet = onFleet;
    this.onShip = onShip;
    this.enabled = true;
    this.chevrons = new Map();
    this.p = new THREE.Vector3();
    this.scratch = new THREE.Vector3();
  }

  chevron(key, cls) {
    let c = this.chevrons.get(key);
    if (!c) {
      const warning = key === 'inbound';
      const button = document.createElement(warning ? 'span' : 'button');
      button.className = `offscreen-chevron ${cls}`;
      button.innerHTML = '<span class="oc-arrow">▶</span><span class="oc-label"></span>';
      if (!warning) {
        button.type = 'button';
        button.addEventListener('click', () => (key.startsWith('fleet:') ? this.onFleet?.(key.slice(6)) : this.onShip?.(key.slice(5))));
      }
      this.root.appendChild(button);
      c = { button, arrow: button.querySelector('.oc-arrow'), label: button.querySelector('.oc-label'), text: '' };
      this.chevrons.set(key, c);
    }
    return c;
  }

  /** Screen boxes a chevron must not sit under (corner HUD panels). */
  blockers(left, top) {
    const boxes = [];
    for (const id of BLOCKER_IDS) {
      const r = panelBox(document.getElementById(id));
      if (r) boxes.push({ left: r.left - left - 8, top: r.top - top - 8,
        right: r.right - left + 8, bottom: r.bottom - top + 8 });
    }
    return boxes;
  }

  /** Viewport area left for the battle (inside the HUD panels and side columns). */
  insetRect(width, height) {
    return insetRectFor(width, height, viewInsets(document, width));
  }

  /**
   * @param {Object} scene - SceneManager (camera, ships, controls)
   * @param {Object} states - interpolated ship states
   * @param {Object} ships - loader.ships {id: {name, faction}}
   * @param {string|null} selectedId
   */
  update(scene, states, ships, selectedId, inbound = null) {
    setHidden(this.root, !this.enabled);
    if (!this.enabled || !scene?.camera) return;
    const { width, height, left, top } = scene.viewport;
    const camera = scene.camera;
    camera.updateMatrixWorld();
    const rect = top > 0 ? { left: 22, top: 22, right: width - 22, bottom: height - 22 }
      : this.insetRect(width, height);
    const cx = (rect.left + rect.right) / 2, cy = (rect.top + rect.bottom) / 2;
    const target = scene.controls?.target || new THREE.Vector3();
    const groups = { alpha: [], beta: [] };
    let selected = null;
    this._touchBounds = top > 0 ? rect : null;
    this._blockers = this.blockers(left, top);
    for (const [id, state] of Object.entries(states || {})) {
      if (!state || state.destroyed) continue;
      const ship = scene.ships.get(id);
      if (!ship) continue;
      const faction = ships?.[id]?.faction || ship.userData?.faction || id.split('_')[0];
      const proj = projectToScreen(ship.position, camera, width, height, rect, this.scratch);
      if (!proj.onScreen && groups[faction]) groups[faction].push(ship.position);
      if (id === selectedId && !proj.onScreen) selected = { id, pos: ship.position };
      if (id === selectedId && proj.onScreen && this._touchBounds && ship.visible) {
        protectShipEnds(this._blockers, rect, ship, proj, camera, height, this.scratch);
      }
    }
    const seen = new Set();
    // At ship scale the leading round can be hundreds of screens away.
    // Show one bearing for the soonest arrival, only until it enters view.
    if (inbound?.track?.visible && inbound.eta < WAVE_DISTANT_S) {
      const p = projectToScreen(inbound.track.position, camera, width, height, rect, this.scratch);
      if (!p.onScreen) {
        const edge = edgePoint(cx, cy, p.x, p.y, rect);
        const eta = Math.max(0, Math.ceil(inbound.eta)) + 's';
        this.place('inbound', 'inbound', edge, eta, 'Incoming torpedo in ' + eta);
        this.chevrons.get('inbound').button.classList.toggle('imminent', inbound.eta < THREAT_IMMINENT_S);
        seen.add('inbound');
      }
    }
    for (const faction of ['alpha', 'beta']) {
      const off = groups[faction];
      if (!off.length) continue;
      const centroid = this.p.set(0, 0, 0);
      for (const p of off) centroid.add(p);
      centroid.divideScalar(off.length);
      const km = centroid.distanceTo(target);
      const proj = projectToScreen(centroid, camera, width, height, rect, this.scratch);
      const edge = edgePoint(cx, cy, proj.x, proj.y, rect);
      this.place(`fleet:${faction}`, `fleet ${faction}`, edge,
        `${faction.toUpperCase()} ×${off.length} · ${km >= 10 ? Math.round(km) : km.toFixed(1)} km`,
        `${off.length} ${faction} ship${off.length > 1 ? 's' : ''} off screen - click to frame`);
      seen.add(`fleet:${faction}`);
    }
    if (selected) {
      const proj = projectToScreen(selected.pos, camera, width, height, rect, this.scratch);
      const edge = edgePoint(cx, cy, proj.x, proj.y, rect);
      const name = ships?.[selected.id]?.name || selected.id;
      this.place(`ship:${selected.id}`, `ship ${ships?.[selected.id]?.faction || ''}`, edge, name, `${name} is off screen - click to focus`);
      seen.add(`ship:${selected.id}`);
    }
    for (const [key, c] of this.chevrons) setHidden(c.button, !seen.has(key));
  }

  place(key, cls, edge, text, title) {
    edge = avoidBlockers(edge, this._blockers || [], this._touchBounds ? 22 : 18, 24, this._touchBounds);
    if (this._touchBounds || key === 'inbound') {
      this._blockers.push({ left: edge.x - 41, right: edge.x + 41, top: edge.y - 41, bottom: edge.y + 41 });
    }
    const c = this.chevron(key, cls);
    setHidden(c.button, false);
    if (text !== c.text) {
      c.text = text;
      c.label.textContent = text;
      c.button.title = title;
      c.button.setAttribute('aria-label', title);
    }
    // Label sits inward from the arrow so it never runs off screen
    const right = Math.cos(edge.angle) > 0;
    c.button.classList.toggle('flip', right);
    setStyle(c.button, 'transform', `translate(${Math.round(edge.x)}px, ${Math.round(edge.y)}px)`);
    // 0.02 rad is a pixel at the tip of the arrow
    setStyle(c.arrow, 'transform', `rotate(${(Math.round(edge.angle * 50) / 50).toFixed(2)}rad)`);
  }

  clear() {
    this.root.replaceChildren();
    this.chevrons.clear();
  }
}

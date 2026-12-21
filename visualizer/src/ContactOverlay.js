import * as THREE from 'three';
import { setHidden, setStyle, setText } from './hudDom.js';
import { panelBox } from './ViewInsets.js';
import { getShipClassName } from './shipSilhouettes.js';
import { detonationTime, lastHitAt, reactorPulseRate, HIT_FLASH_S } from './DamageTimeline.js';
import { layoutTactical, groupWaves, wavesByTarget, waveLabel, shortName, DEFAULT_LABEL_MODE, normalizeLabelMode } from './TacticalLayout.js';

/** Inbound torpedoes closer than this (s) pulse the bracket red. */
export const THREAT_IMMINENT_S = 10;
/** A wave further out than this (s) is a forecast, drawn quiet. */
export const WAVE_DISTANT_S = 60;

/** Visual weight of a torpedo-wave chip: 'imminent' | 'inbound' | 'distant' | 'blind' (no live seeker). */
export function waveUrgency(wave) {
  if (wave.live === 0) return 'blind';
  return wave.eta < THREAT_IMMINENT_S ? 'imminent' : wave.eta < WAVE_DISTANT_S ? 'inbound' : 'distant';
}

/**
 * Fleet-range threat readout for one ship ('3 TORP · 6s'; '' when nothing
 * is inbound). `threat` is a WeaponTimeline.threatsAt entry: live rounds
 * plus seeker-blinded ones still closing (they can still strike).
 */
export function threatLabel(threat) {
  if (!threat || !(threat.count > 0)) return '';
  const eta = Number.isFinite(threat.eta) ? `${Math.max(0, Math.round(threat.eta))}s` : '--';
  return `${threat.count} TORP · ${eta}`;
}

/** Dying-hulk countdown text, `ttd` seconds to the reactor letting go. */
export function detonationLabel(ttd) {
  return Number.isFinite(ttd) ? `DETONATION ${Math.max(0, Math.ceil(ttd))}s` : 'REACTOR UNSTABLE';
}

/** Bracket flash 0..1 for a hit `age` seconds ago (fades over HIT_FLASH_S). */
export function hitFlash(age) {
  return age >= 0 && age <= HIT_FLASH_S ? (1 - age / HIT_FLASH_S) ** 1.5 : 0;
}

/** HUD panels contact brackets and labels keep clear of (looked up lazily: some mount after the overlay). */
export const CONTACT_PANEL_IDS = ['battleHeader', 'shipRegistry', 'shipTelemetry', 'decisionPanel', 'eventLog', 'liveHud',
  'viewControls', 'playbackControls', 'trackHud', 'commsFeed', 'killFeed', 'resultBanner',   // spectator HUD (pass 4)
  'directorChip', 'liveDeliberation', 'liveConnection'];                                      // live wire (pass 4)

const overlaps = (a, b) => a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;

/** Pick the projected hull, even at close range where there is no label.
 * The body axis avoids raycasting every plate or selecting a plume. */
export function pickShip(scene, x, y, tolerance) {
  const { camera, ships, viewport: { left, top, width, height } } = scene;
  const point = new THREE.Vector3(x - left, y - top, 0);
  const axis = new THREE.Vector3(), a = new THREE.Vector3(), b = new THREE.Vector3();
  const line = new THREE.Line3(a, b), near = new THREE.Vector3();
  const focal = height / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2));
  camera.updateMatrixWorld();
  let best = Infinity, chosen = null;
  for (const [id, ship] of ships) {
    if (!ship.visible || scene.destroyedShips?.has(id)) continue;
    const size = ship.userData.drawn;
    const depth = -near.copy(ship.position).applyMatrix4(camera.matrixWorldInverse).z;
    if (depth <= camera.near) continue;
    axis.set(0, 0, size.length * 0.44).applyQuaternion(ship.quaternion);
    a.copy(ship.position).sub(axis);
    b.copy(ship.position).add(axis);
    for (const p of [a, b]) {
      p.project(camera);
      p.set((p.x + 1) * width / 2, (1 - p.y) * height / 2, 0);
    }
    // When seen end-on the projected axis can be a single point.
    near.copy(a);
    if (line.distanceSq() > 1e-6) line.closestPointToPoint(point, true, near);
    const distance = point.distanceTo(near);
    if (distance < best && distance <= Math.max(tolerance, size.width * focal * 0.55 / depth)) {
      best = distance;
      chosen = id;
    }
  }
  return chosen;
}

const setClass = (el, cls) => { if (el.className !== cls) el.className = cls; };

/** Position a leader line element (TacticalLayout.leaderTo) relative to `ox, oy`. */
function setLeader(el, leader, ox, oy) {
  setHidden(el, !leader);
  if (!leader) return;
  setStyle(el, 'left', `${(leader.x - ox).toFixed(1)}px`);
  setStyle(el, 'top', `${(leader.y - oy).toFixed(1)}px`);
  setStyle(el, 'width', `${leader.len.toFixed(1)}px`);
  setStyle(el, 'transform', `rotate(${leader.angle.toFixed(3)}rad)`);
}

/**
 * The fleet-range contact layer: a bracket on every ship too distant to
 * read by eye, plus chips laid out by TacticalLayout (L cycles the density:
 * auto / minimal / full). In auto a ship carries a compact chip (short
 * name, a hull bar once damaged), crowded ships of one side share a group
 * chip that lists them on hover, and only the selected or dying ship gets
 * the full card; hovering any chip (or its registry row) expands it on top
 * without moving anything else. Torpedo waves get one chip each by the
 * wave's leading round (count, target, time to impact); the target's
 * bracket turns red and pulses inside THREAT_IMMINENT_S. A hit flashes the
 * bracket; a dying hulk counts down to its reactor detonation. The C toggle
 * hides the whole layer and the engagement lines (render/TargetingLines.js).
 */
/**
 * Screen point beside an on-screen ship `t` ({x, y, r}) toward a world
 * point that projects off screen (or behind the camera): the ship's
 * bracket edge plus a margin, kept inside the view.
 */
export function missBeside(world, camera, t, width, height, tmp) {
  tmp.copy(world).project(camera);
  let dx = (tmp.x + 1) * width / 2 - t.x, dy = (1 - tmp.y) * height / 2 - t.y;
  if (tmp.z > 1) { dx = -dx; dy = -dy; }   // behind the lens: the projection is mirrored
  const m = Math.hypot(dx, dy);
  if (!(m > 1e-6)) return null;
  const d = Math.max(14, t.r || 0) + 30;
  return { x: Math.min(width - 8, Math.max(8, t.x + dx / m * d)), y: Math.min(height - 8, Math.max(8, t.y + dy / m * d)) };
}

export class ContactOverlay {
  constructor(container, selectShip, showGroup) {
    this.container = container;
    this.selectShip = selectShip;
    this.showGroup = showGroup;
    this.contacts = new Map();
    this.groupEls = [];
    this.waveEls = [];
    this.missEls = [];
    this.rounds = [];
    this.enabled = true;
    this.mode = DEFAULT_LABEL_MODE;
    this.hoverId = null;
    this.point = new THREE.Vector3();
    this.view = new THREE.Vector3();
    this.axes = new THREE.Matrix3();
    this.miss = new THREE.Vector3();
    this.panels = [];
    this.last = null;   // this frame's layout (harness, tests)
  }

  setMode(mode) { this.mode = normalizeLabelMode(mode); }

  /** Registry row hover: expand that ship's chip as if hovered. */
  setHover(id) {
    if (this.hoverId === id) return;
    this.contacts.get(this.hoverId)?.button.classList.remove('linked');
    this.hoverId = id;
    this.contacts.get(id)?.button.classList.add('linked');
  }

  /** The HUD panel elements (re-resolved until every one has mounted). */
  panelElements() {
    if (this.panels.length < CONTACT_PANEL_IDS.length) {
      this.panels = CONTACT_PANEL_IDS.map(id => document.getElementById(id)).filter(Boolean);
    }
    return this.panels;
  }

  populate(ships) {
    this.container.replaceChildren();
    this.range = document.createElement('span');
    this.range.className = 'range-reference';
    this.range.hidden = true;
    this.container.appendChild(this.range);
    this.contacts.clear();
    this.groupEls = [];
    this.waveEls = [];
    this.missEls = [];
    this.hoverId = null;
    for (const [id, info] of Object.entries(ships)) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = `ship-contact ${info.faction}`;
      button.dataset.shipId = id;
      button.setAttribute('aria-label', `Inspect ${info.name || id}`);
      button.innerHTML = '<span class="contact-bracket"></span><span class="contact-leader"></span><span class="contact-label"><span class="contact-name"></span><span class="contact-detail"></span><span class="contact-health"><i></i></span></span>';
      button.addEventListener('click', () => this.selectShip(id));
      // pointer on the chip: its engagement lines come up too (TargetingLines.focusId)
      button.addEventListener('mouseenter', () => this.setHover(id));
      button.addEventListener('mouseleave', () => { if (this.hoverId === id) this.setHover(null); });
      this.container.appendChild(button);
      this.contacts.set(id, {
        button, info, short: shortName(info.name || id), label: button.querySelector('.contact-label'),
        name: button.querySelector('.contact-name'),
        detail: button.querySelector('.contact-detail'), leader: button.querySelector('.contact-leader'),
        health: button.querySelector('.contact-health i'), bracket: button.querySelector('.contact-bracket'),
        kind: null, nameText: null
      });
    }
  }

  /** Pooled group chip i: lists its ships on hover (click a row to select one). */
  groupEl(i) {
    while (this.groupEls.length <= i) {
      const el = document.createElement('div');
      el.className = 'contact-group';
      el.innerHTML = '<span class="group-frame"></span><span class="group-leader"></span><span class="group-chip"><button type="button" class="group-text"></button><span class="group-list"></span></span>';
      this.container.appendChild(el);
      const rec = { el, frame: el.querySelector('.group-frame'), chip: el.querySelector('.group-chip'), text: el.querySelector('.group-text'),
        list: el.querySelector('.group-list'), leader: el.querySelector('.group-leader'), key: null };
      rec.text.addEventListener('click', () => this.showGroup?.(rec.ids));
      this.groupEls.push(rec);
    }
    return this.groupEls[i];
  }

  /** Pooled torpedo miss marker i (wave-chip style, not clickable). */
  missEl(i) {
    while (this.missEls.length <= i) {
      const el = document.createElement('div');
      el.className = 'wave-contact miss';
      el.innerHTML = '<span class="wave-leader"></span><span class="wave-chip"></span>';
      this.container.appendChild(el);
      this.missEls.push({ el, chip: el.querySelector('.wave-chip'), leader: el.querySelector('.wave-leader') });
    }
    return this.missEls[i];
  }

  /** Pooled torpedo-wave chip i (click: select the target). */
  waveEl(i) {
    while (this.waveEls.length <= i) {
      const el = document.createElement('div');
      el.className = 'wave-contact';
      el.innerHTML = '<span class="wave-leader"></span><button type="button" class="wave-chip"></button>';
      this.container.appendChild(el);
      const rec = { el, chip: el.querySelector('.wave-chip'), leader: el.querySelector('.wave-leader'), target: null };
      rec.chip.addEventListener('click', () => rec.target && this.selectShip(rec.target));
      this.waveEls.push(rec);
    }
    return this.waveEls[i];
  }

  update(scene, states, selectedId) {
    setHidden(this.container, !this.enabled);
    if (scene.weapons?.engagements) scene.weapons.engagements.enabled = this.enabled;
    if (!this.enabled) return;
    const now = scene.currentTime || 0;
    const tl = scene.weapons?.timeline;
    const damage = scene.damageFX?.timeline || null;
    const { width, height, left, top } = scene.viewport;
    const camera = scene.camera;
    camera.updateMatrixWorld();
    const panels = [];
    for (const el of this.panelElements()) {
      const r = panelBox(el);
      if (r) panels.push({ x: r.left - left - 6, y: r.top - top - 6, w: r.width + 12, h: r.height + 12 });
    }
    const tanHalf = Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2);
    const project = (pos) => {
      this.point.copy(pos).project(camera);
      if (Math.abs(this.point.x) > 0.98 || Math.abs(this.point.y) > 0.96 || this.point.z > 1) return null;
      return { x: (this.point.x + 1) * width / 2, y: (1 - this.point.y) * height / 2 };
    };
    const ships = [];
    let subject = null;
    const screen = new Map();
    for (const [id, contact] of this.contacts) {
      const ship = scene.ships.get(id), state = states?.[id];
      if (!ship?.visible || !state || state.destroyed) continue;
      this.view.copy(ship.position).applyMatrix4(camera.matrixWorldInverse);
      const depth = -this.view.z;
      const pixels = (ship.userData.drawn || ship.userData.size).length * height / (2 * depth * tanHalf);
      if (depth <= camera.near) continue;
      const p = project(ship.position);
      if (!p) continue;
      if (pixels > 90) {
        // A close hull has no contact label but still needs to keep the
        // other labels clear, especially when an inbound passes in front.
        if (id === selectedId) {
          const size = ship.userData.drawn || ship.userData.size;
          const axial = this.view.set(0, 0, 0.5 * pixels).applyQuaternion(ship.quaternion)
            .applyMatrix3(this.axes.setFromMatrix4(camera.matrixWorldInverse));
          const padding = 8 + 0.6 * pixels * size.width / size.length;
          const rx = Math.abs(axial.x) + padding, ry = Math.abs(axial.y) + padding;
          subject = { x: p.x - rx, y: p.y - ry, w: rx * 2, h: ry * 2 };
        }
        continue;
      }
      if (panels.some(r => overlaps({ x: p.x - 8, y: p.y - 8, w: 16, h: 16 }, r))) continue;
      const s = { id, faction: contact.info.faction, x: p.x, y: p.y, r: pixels / 2, name: contact.info.name || id,
        short: contact.short, type: contact.info.type, dying: !!state.dying };
      ships.push(s);
      screen.set(id, s);
    }
    for (const [id, contact] of this.contacts) {
      const hidden = !screen.has(id);
      if (contact.button.hidden !== hidden) contact.button.hidden = hidden;
    }

    // Torpedo waves, each anchored at its leading round's drawn position
    // (Projectiles places tr.position this frame, before this overlay runs)
    const waves = [];
    let inbound = null;
    const threatened = new Map();   // target id -> soonest eta
    if (tl?.roundsAt) {
      const rounds = tl.roundsAt(now, this.rounds);
      const byId = new Map(rounds.map(r => [r.id, r]));
      for (const w of wavesByTarget(groupWaves(rounds))) {
        if (states?.[w.target]?.dying) continue;
        threatened.set(w.target, Math.min(threatened.get(w.target) ?? Infinity, w.eta));
        const head = byId.get(w.head)?.track;
        if (w.target === selectedId) inbound = { count: w.count + w.later, eta: w.eta, track: head };
        const t = screen.get(w.target);
        const hp = head?.visible && head.position ? project(head.position) : null;
        const anchor = hp || (t ? { x: t.x, y: t.y } : null);
        if (!anchor || panels.some(r => overlaps({ x: anchor.x - 4, y: anchor.y - 4, w: 8, h: 8 }, r))) continue;
        waves.push({ ...w, x: anchor.x, y: anchor.y, tx: t?.x ?? anchor.x, ty: t?.y ?? anchor.y,
          text: waveLabel(w, this.contacts.get(w.target)?.short || '', width < 680) });
      }
    }

    // Torpedo misses: a short-lived marker at the closest point (WeaponTimeline.missMarksAt)
    const misses = [];
    if (tl?.missMarksAt) {
      for (const m of tl.missMarksAt(now, this.marks || (this.marks = []))) {
        this.miss.set(m.pos[0] * 0.001, m.pos[1] * 0.001, m.pos[2] * 0.001);
        let t = screen.get(m.mark.target);
        if (!t) {
          // (a ship big on screen carries no contact chip: find it directly)
          const ship = scene.ships.get(m.mark.target);
          const sp = ship?.visible ? project(ship.position) : null;
          if (sp) {
            this.view.copy(ship.position).applyMatrix4(camera.matrixWorldInverse);
            const depth = Math.max(-this.view.z, camera.near);
            t = { x: sp.x, y: sp.y, r: (ship.userData.drawn || ship.userData.size).length * height / (4 * depth * tanHalf) };
          }
        }
        let p = project(this.miss);
        // close in on the ship the pass is off screen (a 2 km miss of a 65 m
        // corvette seen from a few hull lengths): the marker sits by the
        // ship, on the side the round went past
        if (!p && t) p = missBeside(this.miss, camera, t, width, height, this.point);
        if (!p || panels.some(r => overlaps({ x: p.x - 4, y: p.y - 4, w: 8, h: 8 }, r))) continue;
        misses.push({ key: m.mark.track.id, x: p.x, y: p.y, tx: t?.x ?? p.x, ty: t?.y ?? p.y, text: m.mark.text, alpha: m.alpha });
      }
    }

    if (subject) panels.push(subject);
    else if (camera.userData.burnFocus > 0.1) {
      const h = Math.min(95, height * 0.28);
      panels.push({ x: width * .12, y: (height - h) / 2, w: width * .76, h });
    }
    const layout = layoutTactical({ view: { width, height, top: 8, bottom: 8 }, panels, ships, waves, misses,
      mode: this.mode, selectedId });
    this.last = layout;

    const ref = scene.tacticalOverlay?.reference;
    if (ref) {
      const x = Math.round(ref.x * width), y = Math.round(ref.y * height);
      const area = { x: x - 42, y: y - 14, w: 84, h: 28 };
      const items = [...layout.ships.values(), ...layout.groups, ...layout.waves, ...layout.misses];
      setHidden(this.range, panels.some(r => overlaps(area, r)) ||
        ships.some(s => overlaps(area, { x: s.x - 12, y: s.y - 12, w: 24, h: 24 })) ||
        items.some(item => !!item.box && overlaps(area, item.box)));
      setText(this.range, ref.km + ' km');
      setStyle(this.range, 'transform', `translate(${x}px, ${y}px) translate(-50%, -50%)`);
    } else if (this.range) setHidden(this.range, true);

    for (const s of ships) {
      const contact = this.contacts.get(s.id);
      const { button, info, label, name, detail, leader, health, bracket } = contact;
      const state = states[s.id];
      const place = layout.ships.get(s.id);
      const x = s.x, y = s.y;
      setStyle(button, 'transform', `translate(${(x - 10).toFixed(1)}px, ${(y - 10).toFixed(1)}px)`);
      button.classList.toggle('grouped', place?.kind === 'group');
      button.classList.toggle('selected', s.id === selectedId);
      button.classList.toggle('dying', !!state.dying);
      const hull = Math.round(THREE.MathUtils.clamp(state.hull ?? 100, 0, 100));
      const sd = damage?.ships.get(s.id);
      let ttd = NaN;
      if (state.dying) {
        const det = detonationTime(sd);
        ttd = det !== null ? det - now : NaN;
        // the bracket pulse quickens with the reactor (DamageTimeline.reactorPulseRate)
        button.style.setProperty('--pulse', `${(0.5 / reactorPulseRate(Number.isFinite(ttd) ? ttd : 30)).toFixed(3)}s`);
      }
      const eta = threatened.get(s.id);
      button.classList.toggle('threatened', eta !== undefined);
      button.classList.toggle('imminent', eta !== undefined && eta < THREAT_IMMINENT_S);
      button.classList.toggle('damaged', hull < 100);
      // A hit flashes the bracket white for HIT_FLASH_S
      const flash = hitFlash(now - lastHitAt(sd, now));
      setStyle(bracket, 'boxShadow', flash > 0 ? `0 0 ${(3 + 9 * flash).toFixed(1)}px rgba(255,244,228,${(0.35 + 0.65 * flash).toFixed(2)})` : '');
      setStyle(bracket, 'borderColor', flash > 0 ? `rgba(255,250,240,${(0.45 + 0.55 * flash).toFixed(2)})` : '');
      const cls = getShipClassName(info.type);
      const title = `${info.name || s.id} · ${cls} · hull ${hull}%`;
      if (button.title !== title) button.title = title;
      setStyle(health, 'width', `${hull}%`);
      const kind = place?.box ? place.kind : 'none';
      if (contact.kind !== kind) {
        contact.kind = kind;
        label.classList.toggle('card', kind === 'card');
        label.classList.toggle('chip', kind === 'chip');
      }
      // a card carries the full name, a chip (and its hover expansion) the short one
      const nameText = kind === 'card' ? (info.name || s.id) : contact.short;
      if (contact.nameText !== nameText) { contact.nameText = nameText; name.textContent = nameText; }
      setText(detail, state.dying ? detonationLabel(ttd) : `${cls} · ${hull}%`);
      setHidden(label, !place?.box);
      if (!place?.box) { setHidden(leader, true); continue; }
      const box = place.box;
      // a chip left of its ship is anchored by its right edge, so the hover
      // expansion grows away from the hull, never across it
      const leftOf = box.x + box.w / 2 < x;
      setStyle(label, 'left', leftOf ? 'auto' : `${(box.x - x + 10).toFixed(1)}px`);
      setStyle(label, 'right', leftOf ? `${(x + 10 - box.x - box.w).toFixed(1)}px` : 'auto');
      setStyle(label, 'top', `${(box.y - y + 10).toFixed(1)}px`);
      setStyle(label, 'width', `${box.w}px`);
      setLeader(leader, place.leader, x - 10, y - 10);
    }

    layout.groups.forEach((g, i) => {
      const rec = this.groupEl(i);
      setHidden(rec.el, !g.box);
      if (!g.box) return;
      setClass(rec.el, `contact-group ${g.faction}${g.ids.includes(this.hoverId) ? ' linked' : ''}`);
      setStyle(rec.frame, 'transform', `translate(${(g.x - g.r).toFixed(1)}px,${(g.y - g.r).toFixed(1)}px)`);
      rec.frame.style.width = rec.frame.style.height = `${(g.r * 2).toFixed(1)}px`;
      const leftOf = g.box.x + g.box.w / 2 < g.x;   // grows away from its ships on hover
      setStyle(rec.chip, 'left', leftOf ? 'auto' : `${g.box.x.toFixed(1)}px`);
      setStyle(rec.chip, 'right', leftOf ? `${(width - g.box.x - g.box.w).toFixed(1)}px` : 'auto');
      setStyle(rec.chip, 'top', `${g.box.y.toFixed(1)}px`);
      setStyle(rec.chip, 'minWidth', `${g.box.w}px`);
      if (rec.text.textContent !== g.text) rec.text.textContent = g.text;
      if (rec.key !== g.key) {
        rec.key = g.key;
        rec.ids = g.ids;
        rec.list.replaceChildren(...g.ids.map(id => {
          const row = document.createElement('button');
          row.type = 'button';
          row.className = 'group-row';
          row.dataset.shipId = id;
          row.innerHTML = '<span class="group-row-name"></span><span class="group-row-hull"><i></i></span>';
          row.querySelector('.group-row-name').textContent = this.contacts.get(id)?.short || id;
          row.addEventListener('click', () => this.selectShip(id));
          return row;
        }));
      }
      for (const row of rec.list.children) {
        const st = states?.[row.dataset.shipId];
        row.classList.toggle('current', row.dataset.shipId === this.hoverId);
        setStyle(row.querySelector('i'), 'width', `${Math.round(THREE.MathUtils.clamp(st?.hull ?? 100, 0, 100))}%`);
      }
      setLeader(rec.leader, g.leader, 0, 0);
    });
    for (let i = layout.groups.length; i < this.groupEls.length; i++) setHidden(this.groupEls[i].el, true);

    layout.waves.forEach((w, i) => {
      const rec = this.waveEl(i);
      setHidden(rec.el, !w.box);
      if (!w.box) return;
      rec.target = w.target;
      setClass(rec.el, `wave-contact ${waveUrgency(w)}`);
      setStyle(rec.chip, 'left', `${w.box.x.toFixed(1)}px`);
      setStyle(rec.chip, 'top', `${w.box.y.toFixed(1)}px`);
      setStyle(rec.chip, 'width', `${w.box.w}px`);
      if (rec.chip.textContent !== w.text) rec.chip.textContent = w.text;
      const later = w.later ? `, ${w.later} more in later waves` : '';
      const title = `${w.count} torpedoes (${w.live} guided) inbound on ${this.contacts.get(w.target)?.info.name || w.target}${later}`;
      if (rec.chip.title !== title) {
        rec.chip.title = title;
        rec.chip.setAttribute('aria-label', title);
      }
      setLeader(rec.leader, w.leader, 0, 0);
    });
    for (let i = layout.waves.length; i < this.waveEls.length; i++) setHidden(this.waveEls[i].el, true);

    layout.misses.forEach((m, i) => {
      const rec = this.missEl(i);
      setHidden(rec.el, !m.box);
      if (!m.box) return;
      setStyle(rec.el, 'opacity', m.alpha.toFixed(3));
      setStyle(rec.chip, 'left', `${m.box.x.toFixed(1)}px`);
      setStyle(rec.chip, 'top', `${m.box.y.toFixed(1)}px`);
      setStyle(rec.chip, 'width', `${m.box.w}px`);
      if (rec.chip.textContent !== m.text) rec.chip.textContent = m.text;
      setLeader(rec.leader, m.leader, 0, 0);
    });
    for (let i = layout.misses.length; i < this.missEls.length; i++) setHidden(this.missEls[i].el, true);
    return inbound;
  }

  clear() {
    this.container.replaceChildren();
    this.contacts.clear();
    this.rounds.length = 0;
    this.hoverId = null;
    this.groupEls = [];
    this.waveEls = [];
    this.missEls = [];
  }
}

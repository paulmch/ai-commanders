import { lastImpactAt } from './DamageTimeline.js';
import { setText } from './hudDom.js';

// Keep the most time-sensitive information in the ship strip. Calculate it
// from the playhead, including when seeking backwards or skipping a hit.
export function shipStatus(state, reactor, hit, threat, time) {
  if (state.destroyed || reactor.destroyed) return { text: 'Destroyed', level: 'lost' };
  if (state.dying || reactor.dying) {
    const tail = Number.isFinite(reactor.ttd) ? ' · ' + Math.ceil(reactor.ttd) + 's' : '';
    return { text: 'Reactor critical' + tail, level: 'critical' };
  }
  if (hit && time >= hit.t && time - hit.t < 3) {
    const where = hit.physHit?.panel || hit.section;
    const result = hit.throughPenetration ? 'Through hit' : hit.penetrated ? 'Breach' : 'Hit';
    return { text: result + (where ? ' · ' + where.replaceAll('_', ' ') : ''), level: 'hit' };
  }
  if (threat?.count > 0) {
    const eta = Number.isFinite(threat.eta) ? ' · ' + Math.ceil(Math.max(0, threat.eta)) + 's' : '';
    return { text: threat.count + ' inbound' + eta, level: threat.eta < 10 ? 'critical' : 'alert' };
  }
  const thrust = Math.round((state.thrust || 0) * 100);
  const drive = thrust ? thrust + '% thrust' : 'Coasting';
  const speed = state.velocity ? ' · ' + (Math.hypot(...state.velocity) / 1000).toFixed(1) + ' km/s' : '';
  return { text: drive + speed, level: 'normal' };
}

// Reuse the desktop panels and playback state. On phones there is room for
// only one drawer, even if a command-net message opens a decision or a ship.
export class MobileReplay {
  constructor(viewer) {
    this.viewer = viewer;
    const $ = id => document.getElementById(id);
    this.app = $('app');
    this.nav = $('mobileNav');
    this.views = $('viewControls');
    this.broadcast = $('liveHud');
    this.liveToggles = this.broadcast.querySelector('.live-toggles');
    $('liveReturn').addEventListener('click', () => viewer.resetAndShowFileSelector());
    this.speed = $('mobileSpeed');
    this.focus = $('shipFocus');
    this.name = $('focusName');
    this.hull = $('focusHull');
    this.meter = this.focus.querySelector('i');
    this.status = $('focusStatus');
    this.threats = new Map();
    $('focusDetails').addEventListener('click', () => this.show('info'));
    this.center = $('focusCenter');
    this.center.addEventListener('click', () => {
      if (this.rewind != null) viewer.hudSeek(this.rewind, viewer.selectedShipId);
      else viewer.trackShip(viewer.selectedShipId);
    });
    $('focusFleet').addEventListener('click', () => viewer.showFleetView());
    this.media = window.matchMedia('(max-width: 900px), (pointer: coarse) and (max-width: 1180px), (pointer: coarse) and (max-height: 540px)');
    this.media.addEventListener('change', () => this.resize());
    this.panel = '';
    this.active = false;

    const speeds = [...document.querySelectorAll('.speed-btn')];
    for (const b of speeds) this.speed.add(new Option(b.textContent, b.dataset.speed));
    this.speed.addEventListener('change', () => {
      speeds.find(b => b.dataset.speed === this.speed.value)?.click();
    });
    $('skipControls').addEventListener('click', e => {
      const dt = Number(e.target.dataset.skip);
      const clock = viewer.timeController;
      if (clock && dt) {
        viewer.setLiveFollow(false);
        clock.seek(clock.currentTime + dt);
      }
    });
    this.nav.addEventListener('click', e => {
      const next = e.target.closest('button')?.dataset.panel;
      if (next) this.show(next === this.panel ? '' : next);
    });
    this.views.addEventListener('click', e => {
      if (!this.active) return;
      const id = e.target.closest('button, #directorChip')?.id;
      if (['relayBadge', 'approachBtn', 'burnBtn', 'fleetViewBtn', 'directorChip', 'hideHud', 'liveFleetsBtn'].includes(id)) {
        this.show('');
      }
    });
    $('hideHud').addEventListener('click', () => viewer.setCleanView(true));
    $('restoreHud').addEventListener('click', () => viewer.setCleanView(false));
  }

  resize() {
    const v = this.viewer;
    this.app.classList.toggle('mobile-live', this.media.matches && !!v.live);
    const active = this.media.matches && v.isInitialized;
    if (active === this.active) return;
    this.active = active;
    this.app.classList.toggle('mobile-replay', active);
    v.registry?.relayout();
    const tracks = document.getElementById('tracksBtn');
    if (active) {
      this.views.append(tracks, v.directorChip.root);
      if (v.live) this.views.prepend(this.liveToggles, v.deliberationCard.root);
      this.speed.value = String(v.timeController.playbackSpeed);
      this.show(v.decisions.open ? 'orders' : '');
    } else {
      this.app.querySelector('.control-group.tracks').append(tracks);
      this.app.append(v.directorChip.root);
      if (this.liveToggles.parentElement === this.views) {
        this.broadcast.append(this.liveToggles);
        this.app.append(v.deliberationCard.root);
      }
      this.panel = '';
      this.threats.clear();
      this.group = null;
      delete this.app.dataset.panel;
      this.focus.hidden = true;
      this.app.classList.remove('has-focus');
      v.resizeBattleView();
    }
  }

  selectionChanged() {
    const v = this.viewer;
    if (!this.active) return;
    this.show(v.decisions.open ? 'orders' : '');
  }

  // A moving cluster has no stable place for a hover menu on a touchscreen.
  // The registry has full names and touch-sized rows, even during playback.
  showGroup(ids) {
    if (!this.active) return;
    this.show('ships');
    const rows = this.viewer.registry.rows;
    this.group = ids.map(id => rows.get(id)?.li).filter(Boolean);
    for (const row of this.group) row.classList.add('in-group');
    this.group[0]?.scrollIntoView({ block: 'start' });
  }

  // The cutaway and fittings panel remain dormant until Details is opened.
  updateFocus(state, time, inbound) {
    if (this.focus.hidden || !state || this.viewer.scene.cleanView) return;
    const v = this.viewer, id = v.selectedShipId;
    const hull = state.destroyed ? 0 : Math.round(Math.max(0, Math.min(100, state.hull ?? 100)));
    if (this.lastHull !== hull) {
      this.lastHull = hull;
      setText(this.hull, hull + '%');
      this.meter.style.transform = 'scaleX(' + hull / 100 + ')';
    }
    // Reuse the contact pass. With contacts off, sample only the index.
    if (!v.contacts.enabled) {
      const tick = Math.floor(time * 10);
      if (tick !== this.threatTick) {
        this.threatTick = tick;
        v.scene.weapons.timeline?.threatsAt(time, this.threats);
      }
      inbound = this.threats.get(id);
    }
    const hit = lastImpactAt(v.scene.damageFX?.timeline?.ships.get(id), time);
    const reactor = v.getShipReactorState(id, time, state);
    const status = shipStatus(state, reactor, hit, inbound, time);
    const rewind = status.level === 'lost' && Number.isFinite(reactor.detTime) ? Math.max(0, reactor.detTime - 5) : null;
    if (rewind !== this.rewind) {
      this.rewind = rewind;
      this.center.classList.toggle('rewind', rewind != null);
      this.center.title = rewind != null ? 'Rewind to five seconds before detonation' : 'Recenter ship and orbit';
      this.center.setAttribute('aria-label', this.center.title);
    }
    setText(this.status, status.text);
    if (this.focus.dataset.level !== status.level) this.focus.dataset.level = status.level;
  }

  // Also reflect actions from keyboard shortcuts, the net's WHY links and
  // each panel's own close button. Avoid recursively opening the same panel.
  changed(panel, open) {
    if (!this.active || (open ? this.panel === panel : this.panel !== panel)) return;
    this.show(open ? panel : '');
  }

  show(panel) {
    if (!this.active) return;
    for (const row of this.group || []) row.classList.remove('in-group');
    this.group = null;
    this.panel = panel;
    if (panel === 'view') this.views.scrollTop = 0;
    this.app.dataset.panel = panel;
    for (const button of this.nav.children) {
      button.setAttribute('aria-expanded', String(button.dataset.panel === panel));
    }
    const { decisions, commsFeed } = this.viewer;
    if (decisions.open !== (panel === 'orders')) decisions.setOpen(panel === 'orders');
    if (commsFeed.open !== (panel === 'net')) commsFeed.setOpen(panel === 'net');
    const id = this.viewer.selectedShipId;
    if (this.focus) {
      this.focus.hidden = !!panel || !id;
      this.app.classList.toggle('has-focus', !this.focus.hidden);
      this.focus.querySelector('button').setAttribute('aria-expanded', String(panel === 'info'));
      if (!this.focus.hidden) {
        const info = this.viewer.loader.ships[id];
        setText(this.name, info?.name || id);
        this.focus.dataset.side = info?.faction || 'alpha';
        this.threatTick = null;
        this.lastHull = null;
        this.updateFocus(this.viewer.currentState?.ships[id], this.viewer.timeController.currentTime);
      }
    }
    this.viewer.resizeBattleView?.();
  }
}

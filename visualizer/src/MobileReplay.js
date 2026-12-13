// Reuse the desktop panels and playback state. On phones there is room for
// only one drawer, even if a command-net message opens a decision or a ship.
export class MobileReplay {
  constructor(viewer) {
    this.viewer = viewer;
    const $ = id => document.getElementById(id);
    this.app = $('app');
    this.nav = $('mobileNav');
    this.views = $('viewControls');
    this.speed = $('mobileSpeed');
    this.media = window.matchMedia('(max-width: 900px), (pointer: coarse) and (max-height: 540px)');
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
      if (clock && dt) clock.seek(clock.currentTime + dt);
    });
    this.nav.addEventListener('click', e => {
      const next = e.target.closest('button')?.dataset.panel;
      if (next) this.show(next === this.panel ? '' : next);
    });
    this.views.addEventListener('click', e => {
      if (!this.active) return;
      const id = e.target.closest('button, #directorChip')?.id;
      if (['relayBadge', 'approachBtn', 'burnBtn', 'fleetViewBtn', 'directorChip', 'hideHud'].includes(id)) {
        this.show('');
      }
    });
    $('hideHud').addEventListener('click', () => viewer.setCleanView(true));
    $('restoreHud').addEventListener('click', () => viewer.setCleanView(false));
    $('canvas').addEventListener('pointerdown', () => {
      if (this.active && this.panel) this.show('');
    });
  }

  resize() {
    const v = this.viewer;
    const active = this.media.matches && !v.live && v.isInitialized;
    if (active === this.active) return;
    this.active = active;
    this.app.classList.toggle('mobile-replay', active);
    const tracks = document.getElementById('tracksBtn');
    if (active) {
      this.views.append(tracks, v.directorChip.root);
      this.speed.value = String(v.timeController.playbackSpeed);
      this.show(v.decisions.open ? 'orders' : '');
    } else {
      this.app.querySelector('.control-group.tracks').append(tracks);
      this.app.append(v.directorChip.root);
      this.panel = '';
      delete this.app.dataset.panel;
    }
  }

  // Also reflect actions from keyboard shortcuts, the net's WHY links and
  // each panel's own close button. Avoid recursively opening the same panel.
  changed(panel, open) {
    if (!this.active || (open ? this.panel === panel : this.panel !== panel)) return;
    this.show(open ? panel : '');
  }

  show(panel) {
    if (!this.active) return;
    this.panel = panel;
    this.app.dataset.panel = panel;
    for (const button of this.nav.children) {
      button.setAttribute('aria-expanded', String(button.dataset.panel === panel));
    }
    const { decisions, commsFeed } = this.viewer;
    if (decisions.open !== (panel === 'orders')) decisions.setOpen(panel === 'orders');
    if (commsFeed.open !== (panel === 'net')) commsFeed.setOpen(panel === 'net');
  }
}

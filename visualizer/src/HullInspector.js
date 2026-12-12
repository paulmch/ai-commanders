/** A paused inspection of the selected ship. Move its actual cutaway into
 * the dialog so the angle, mode and damage stay in sync with telemetry. */
export class HullInspector {
  constructor(app) {
    this.app = app;
    this.view = app.shipCutaway3D;
    const root = this.root = document.getElementById('hullInspector');
    this.plot = document.getElementById('cutawayView');
    this.list = root.querySelector('.hull-list');
    this.previous = root.querySelector('[data-prev]');
    this.next = root.querySelector('[data-next]');
    document.getElementById('inspectHull').onclick = () => this.show();
    root.querySelector('[data-close]').onclick = () => root.close();
    this.previous.onclick = () => this.jump(-1);
    this.next.onclick = () => this.jump(1);
    root.addEventListener('keydown', e => {
      if (e.code === 'ArrowLeft' || e.code === 'ArrowRight') {
        e.preventDefault();
        this.jump(e.code === 'ArrowLeft' ? -1 : 1);
      }
    });
    root.addEventListener('close', () => {
      this.anchor.replaceWith(this.plot);
      this.view.pinnedModule = null;
      this.view.render();
    });
    this.list.onclick = e => {
      const row = e.target.closest('button');
      if (!row) return;
      const name = row.dataset.name;
      if (this.view.mode === 'armor') this.plot.querySelector('[data-mode="internals"]').click();
      this.view.pinnedModule = this.view.pinnedModule === name ? null : name;
      for (const b of this.list.children) b.setAttribute('aria-pressed', b.dataset.name === this.view.pinnedModule);
      this.view.render();
    };
  }

  get open() { return this.root.open; }

  show() {
    if (this.open || !this.app.selectedShipId) return;
    this.app.setLiveFollow(false);
    this.app.timeController.pause();
    this.app.updatePlayPauseButton();
    this.anchor = document.createComment('cutaway');
    this.plot.before(this.anchor);
    this.root.querySelector('.hull-plot').append(this.plot);
    this.root.querySelector('h2').textContent = this.app.elements.shipName.textContent;
    this.lastState = null;
    this.root.showModal();
    this.app.updateArmorDisplay(this.app.selectedShipId, this.app.currentState?.ships?.[this.app.selectedShipId]);
  }

  jump(direction) {
    const t = this.app.timeController.currentTime;
    const hit = direction < 0 ? this.hits.findLast(m => m.t < t - 1e-6) : this.hits.find(m => m.t > t + 1e-6);
    if (hit) this.app.timeController.seek(hit.t);
  }

  refresh(marks = [], time, damage, blown) {
    if (this.lastState === time && this.lastMarks === marks.length && this.lastEvents === this.app.loader.events.length) return;
    this.lastState = time;
    this.lastMarks = marks.length;
    this.lastEvents = this.app.loader.events.length;
    this.hits = marks.filter(m => m.kind === 'slug' || m.kind === 'torpedo');
    this.previous.disabled = !this.hits.some(m => m.t < time - 1e-6);
    this.next.disabled = !this.hits.some(m => m.t > time + 1e-6);
    const m = this.hits.findLast(m => m.t <= time);
    const info = this.root.querySelector('.hull-impact');
    const parts = [`T+${time.toFixed(2)} s`];
    if (m) {
      const spec = m.physHit;
      const simultaneous = this.hits.filter(h => h.t === m.t).length;
      if (simultaneous > 1) parts.push(`${simultaneous} HITS`);
      parts.push(`LAST HIT +${m.t.toFixed(2)} s`, (spec?.panel || spec?.flank || m.section).replaceAll('_', ' ').toUpperCase(),
        m.energy.toFixed(1) + ' GJ', m.throughPenetration ? 'THROUGH' : m.penetrated ? 'BREACH' : 'STOPPED');
      if (Number.isFinite(spec?.dv)) parts.push(`Δv ${spec.dv} m/s`);
      if (Number.isFinite(spec?.spin)) parts.push(`Δω ${spec.spin}°/s`);
    } else parts.push('NO IMPACTS YET');
    info.textContent = parts.join('  ·  ');

    // Keep focus and list scroll stable when stepping through hits.
    const rows = new Map(Array.from(this.list.children, b => [b.dataset.name, b]));
    for (const [name, mod] of Object.entries(damage.modules)) {
      let row = rows.get(name);
      if (!row) {
        row = document.createElement('button');
        row.type = 'button';
        row.dataset.name = name;
        row.setAttribute('aria-pressed', 'false');
        row.append(document.createTextNode(name), document.createElement('span'));
        this.list.append(row);
      }
      rows.delete(name);
      row.className = blown ? 'destroyed' : mod.status;
      row.lastChild.textContent = row.className === 'destroyed' ? 'LOST' : mod.health == null ? 'DMG' : Math.round(mod.health) + '%';
    }
    for (const row of rows.values()) row.remove();
  }
}

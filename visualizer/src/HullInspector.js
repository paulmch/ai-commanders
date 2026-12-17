// The playhead lives in the header. Each footer timestamp belongs to the
// impact itself, so seeking between hits doesn't suggest a new hit.
export function impactReadout(hit, simultaneous = 1) {
  if (!hit) return { title: 'No impacts yet', effects: [] };
  const spec = hit.physHit;
  const zone = (spec?.panel || spec?.flank || hit.section || 'Hull').replaceAll('_', ' ').toUpperCase();
  const result = hit.throughPenetration ? 'Through hit' : hit.penetrated ? 'Breach' : 'Stopped';
  const title = [`T+${Number(hit.t.toFixed(2))}s`];
  if (simultaneous > 1) title.push(`${simultaneous} hits`);
  title.push(zone, result);
  const effects = [];
  if (Number.isFinite(hit.energy)) effects.push(hit.energy.toFixed(1) + ' GJ');
  if (Number.isFinite(spec?.dv)) effects.push(`Δv ${Number(spec.dv.toPrecision(3))} m/s`);
  if (Number.isFinite(spec?.spin)) effects.push(`Δω ${Number(spec.spin.toPrecision(3))}°/s`);
  return { title: title.join(' · '), effects };
}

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
      this.view.pin(null);
    });
    this.view.onPin = name => {
      if (!this.open) return;
      for (const row of this.list.children) {
        const selected = row.dataset.name === name;
        row.setAttribute('aria-pressed', String(selected));
        if (selected) row.scrollIntoView({ block: 'nearest' });
      }
    };
    this.list.onclick = e => {
      const row = e.target.closest('button');
      if (!row) return;
      const name = row.dataset.name;
      if (this.view.mode === 'armor') this.plot.querySelector('[data-mode="internals"]').click();
      this.view.pin(name);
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
    this.list.scrollTop = 0;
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
    this.root.querySelector('.inspection-time').textContent = 'T+' + time.toFixed(2) + 's';
    const readout = impactReadout(m, this.hits.filter(h => h.t === m?.t).length);
    const detail = document.createElement('span');
    for (const effect of readout.effects) {
      const value = document.createElement('b');
      value.textContent = effect;
      detail.append(value);
    }
    info.replaceChildren(readout.title, detail);

    // Show the worst damage first. Preserve the order of compartments
    // with equal health and reuse their rows when stepping through hits.
    const rows = new Map(Array.from(this.list.children, b => [b.dataset.name, b]));
    const entries = Object.entries(damage.modules);
    if (!blown) entries.sort((a, b) => (a[1].health ?? 0) - (b[1].health ?? 0));
    let lost = 0, damaged = 0, index = 0;
    for (const [name, mod] of entries) {
      let row = rows.get(name);
      if (!row) {
        row = document.createElement('button');
        row.type = 'button';
        row.dataset.name = name;
        row.append(document.createTextNode(name), document.createElement('span'));
      }
      const current = this.list.children[index++];
      if (row !== current) this.list.insertBefore(row, current || null);
      rows.delete(name);
      row.setAttribute('aria-pressed', String(name === this.view.pinnedModule));
      row.className = blown ? 'destroyed' : mod.status;
      if (row.className === 'destroyed') lost++;
      else if (row.className === 'damaged') damaged++;
      const hp = row.className === 'destroyed' ? 0 : (mod.health ?? 0);
      row.style.setProperty('--health', Math.max(0, Math.min(100, hp)) + '%');
      row.lastChild.textContent = row.className === 'destroyed' ? 'LOST' : mod.health == null ? 'DMG' : Math.round(mod.health) + '%';
    }
    for (const row of rows.values()) row.remove();
    const counts = [lost && lost + ' lost', damaged && damaged + ' damaged'];
    this.root.querySelector('.compartment-count').textContent = counts.filter(Boolean).join(' · ');
    if (this.view.pinnedModule) this.list.querySelector('[aria-pressed=true]')?.scrollIntoView({ block: 'nearest' });
    else this.list.scrollTop = 0;
  }
}

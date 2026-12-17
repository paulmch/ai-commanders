/**
 * Draft splash (LV-12): the pre-battle draft as a broadcast graphic - both
 * fleets side by side with commander model, pick status and timer, points
 * spent, ship cards, the formation as a small plot, and both admirals'
 * reasoning once the sealed picks are revealed. Fed by the live block's
 * `draft` summary while the draft runs, and by recording.provenance.draft
 * once the battle is set up (the FLEETS chip reopens it from there).
 */
import { shipPortrait, getShipClassName } from './shipSilhouettes.js';
import { formatClock } from './LiveSession.js';

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
}

const SVG_NS = 'http://www.w3.org/2000/svg';
const shortModel = m => (m ? String(m).split('/').pop() : '');

/**
 * Normalise either source into the splash's per-faction shape.
 * @param {Object} entry - live draft entry ({ready, roster, ...}) or a
 *   provenance draft summary ({ships: [{ship_name, ship_type, cost, offset_km}], ...})
 */
export function normaliseDraftEntry(entry, faction, model) {
  if (!entry) return { faction, ready: false, roster: [], model };
  const fromSummary = Array.isArray(entry.ships);
  const roster = fromSummary
    ? entry.ships.map(s => ({ name: s.ship_name, type: s.ship_type, cost: s.cost, offset_km: s.offset_km }))
    : (entry.roster || []);
  return {
    faction,
    ready: fromSummary ? true : !!entry.ready,
    isMcp: !!entry.is_mcp,
    auto: !!(entry.auto || entry.auto_draft),
    model: entry.model || model,
    budget: entry.budget ?? null,
    pointsSpent: entry.points_spent ?? null,
    count: fromSummary ? roster.length : (entry.ships ?? roster.length),
    roster,
    formation: entry.formation_name || '',
    selectionRationale: entry.selection_rationale || null,
    formationRationale: entry.formation_rationale || null,
    elapsed: entry.elapsed_s ?? null,
    readyAfter: entry.ready_after_s ?? null,
  };
}

/** Oblique view of the recorded formation offsets. The vertical stems
 * distinguish ships above and below the same point on the grid. */
export function projectFormation(roster, faction) {
  const sign = faction === 'alpha' ? 1 : -1;
  const raw = roster.map(s => {
    const [x = 0, y = 0, z = 0] = s.offset_km || [];
    const base = 0.26 * x - 0.64 * y;
    return { x: (0.92 * x + 0.38 * y) * sign, base, y: base - 0.74 * z };
  });
  const min = Math.min(0, ...raw.map(p => p.x)), max = Math.max(0, ...raw.map(p => p.x));
  const top = Math.min(0, ...raw.flatMap(p => [p.y, p.base]));
  const bottom = Math.max(0, ...raw.flatMap(p => [p.y, p.base]));
  const k = Math.min(136 / Math.max(40, max - min), 82 / Math.max(40, bottom - top));
  return raw.map(p => ({
    x: k * (p.x - (min + max) / 2),
    y: k * (p.y - (top + bottom) / 2),
    base: k * (p.base - (top + bottom) / 2)
  }));
}

function formationPlot(roster, faction) {
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('viewBox', '-82 -54 164 108');
  svg.setAttribute('class', 'ds-plot');
  svg.setAttribute('aria-hidden', 'true');
  const path = (d, cls) => {
    const p = document.createElementNS(SVG_NS, 'path');
    p.setAttribute('d', d);
    p.setAttribute('class', cls);
    svg.append(p);
    return p;
  };
  let grid = '';
  for (let i = -5; i <= 5; i++) {
    grid += `M-92 ${i * 13 - 20}l184 40M${i * 19 - 38} 58l76 -116`;
  }
  path(grid, 'ds-grid');
  const points = projectFormation(roster, faction);
  for (const p of points) {
    if (p.y === p.base) continue;
    path(`M${p.x} ${p.y}V${p.base}m-3 0h6`, 'ds-stem');
  }
  points.forEach((p, i) => {
    const s = roster[i];
    const dot = path('M7 0L-5 4 -3 0 -5 -4Z', 'ds-dot');
    const size = { corvette: 0.68, frigate: 0.76, destroyer: 0.82, cruiser: 0.92,
      battlecruiser: 1, battleship: 1.1, dreadnought: 1.25 }[String(s.type).split('_')[0]] || 1;
    dot.setAttribute('transform', `translate(${p.x} ${p.y}) scale(${size * (faction === 'alpha' ? 1 : -1)} ${size})`);
    const title = document.createElementNS(SVG_NS, 'title');
    title.textContent = s.name;
    dot.append(title);
  });
  return svg;
}

function shipCard(s) {
  const button = el('button', 'ds-ship');
  button.type = 'button';
  button.title = s.name || getShipClassName(s.type);
  button.setAttribute('aria-pressed', 'false');
  const value = el('span', 'ds-ship-cost', s.cost != null ? String(s.cost) : '');
  if (s.cost != null) value.setAttribute('aria-label', s.cost + ' points');
  button.append(shipPortrait(document, s.type, 'ds-silhouette'), el('span', 'ds-ship-name', s.name || '—'),
    el('span', 'ds-ship-class', getShipClassName(s.type)), value);
  return button;
}

export class DraftSplash {
  constructor({ onDismiss } = {}) {
    this.root = el('div', 'draft-splash');
    this.root.id = 'draftSplash';
    this.root.hidden = true;
    this.root.setAttribute('role', 'dialog');
    this.root.setAttribute('aria-label', 'Fleet draft');
    (document.getElementById('app') || document.body).appendChild(this.root);
    this.onDismiss = onDismiss;
    this.key = '';
    this.mode = null;
  }

  get visible() {
    return !this.root.hidden;
  }

  hide() {
    if (this.mode === 'replay') {
      for (const el of this.root.parentElement.children) el.inert = false;
      this.root.classList.remove('replay');
      this.root.removeAttribute('aria-modal');
    }
    this.root.hidden = true;
    this.root.classList.remove('leaving');
    delete this.root.dataset.side;
    this.key = '';
    this.mode = null;
  }

  /**
   * @param {Object} v
   * @param {'draft'|'starting'|'recap'|'replay'} v.mode - live draft / battle just set up / reopened recap / replay intro
   * @param {Function} [v.onContinue] - plays the recorded approach after the draft
   * @param {string} [v.title] - name of the recorded engagement
   * @param {Object} v.alpha, v.beta - normaliseDraftEntry() output
   * @param {number} [v.elapsed] - draft wall seconds so far
   * @param {Object} [v.pending] - {alpha: ageS, beta: ageS} admiral calls in flight
   */
  show(v) {
    this.root.hidden = false;
    const tick = v.mode === 'draft' ? Math.floor(v.elapsed || 0) : 0;
    const key = JSON.stringify([v.mode, tick, v.alpha, v.beta, v.pending, v.title]);
    if (key === this.key) return;
    this.key = key;
    this.mode = v.mode;
    const budget = v.alpha.budget || v.beta.budget;
    const head = el('div', 'ds-head');
    head.append(el('span', 'ds-kicker', v.mode === 'draft' ? 'FLEET DRAFT' : v.mode === 'starting' ? 'FLEETS COMMITTED' : 'THE FLEETS'),
      el('span', 'ds-budget', `${budget ? `${budget} POINTS · ` : ''}SEALED PICKS`),
      el('span', 'ds-clock', v.mode === 'draft' ? formatClock(v.elapsed) : v.mode === 'starting' ? 'BATTLE STARTING' : v.title || ''));
    const switcher = el('div', 'ds-switcher');
    switcher.setAttribute('role', 'group');
    switcher.setAttribute('aria-label', 'Choose fleet');
    for (const d of [v.alpha, v.beta]) {
      const button = el('button', d.faction);
      button.type = 'button';
      button.append(el('strong', null, d.faction), el('span', null, shortModel(d.model) || 'Commander'));
      button.addEventListener('click', () => this.chooseSide(d.faction));
      switcher.append(button);
    }
    const cols = el('div', 'ds-cols');
    cols.append(this.side(v.alpha, v), el('div', 'ds-vs', 'VS'), this.side(v.beta, v));
    const foot = el('div', 'ds-foot');
    const both = v.alpha.ready && v.beta.ready;
    const replay = v.mode === 'replay';
    foot.append(el('span', null, replay
      ? 'Approach at 30×, then battle in 3D.'
      : both
      ? 'Both fleets committed. Each admiral picked blind; neither has seen the other\'s fleet.'
      : 'Each admiral drafts blind from the same budget. Fleets show as they commit; reasoning when both are in.'));
    if (v.mode !== 'draft') {
      if (replay && v.onSkip) {
        const skip = el('button', 'ds-skip', 'Skip to battle');
        skip.addEventListener('click', () => { this.hide(); v.onSkip(); });
        foot.append(skip);
      }
      const go = el('button', 'ds-dismiss', replay ? 'Watch approach  ▶' : v.mode === 'starting' ? 'WATCH THE BATTLE' : 'CLOSE');
      go.addEventListener('click', () => {
        this.hide();
        if (replay) v.onContinue();
        else this.onDismiss?.();
      });
      foot.append(go);
    }
    this.root.replaceChildren(head, switcher, cols, foot);
    this.chooseSide(this.root.dataset.side || 'alpha');
    if (replay) {
      this.root.classList.add('replay');
      this.root.setAttribute('aria-modal', 'true');
      for (const el of this.root.parentElement.children) el.inert = el !== this.root;
      foot.querySelector('.ds-dismiss').focus({ preventScroll: true });
    }
  }

  chooseSide(faction) {
    this.root.dataset.side = faction;
    for (const button of this.root.querySelectorAll('.ds-switcher button')) {
      button.setAttribute('aria-pressed', String(button.classList.contains(faction)));
    }
  }

  side(d, v) {
    const side = el('section', `ds-side ${d.faction}`);
    const header = el('header');
    header.append(el('span', 'ds-faction', d.faction.toUpperCase()), el('span', 'ds-model', shortModel(d.model) || 'commander'));
    let pill;
    if (d.ready) {
      pill = el('span', 'ds-pill ready', `READY ✓${d.readyAfter != null ? ` ${formatClock(d.readyAfter)}` : ''}${d.auto ? ' · AUTO' : ''}`);
    } else if (d.isMcp) {
      pill = el('span', 'ds-pill mcp', 'MCP PICKING');
    } else {
      const age = v.pending?.[d.faction];
      pill = el('span', 'ds-pill picking', `PICKING ⟳ ${formatClock(age ?? v.elapsed ?? 0)}`);
    }
    header.append(pill);
    side.append(header);

    const points = el('div', 'ds-points');
    const bar = el('div', 'ds-bar');
    const fill = el('i');
    const spent = d.pointsSpent || 0;
    fill.style.width = d.budget ? `${Math.min(100, 100 * spent / d.budget)}%` : '0%';
    bar.append(fill);
    points.append(bar, el('span', null, d.ready || spent ? `${spent}${d.budget ? ` / ${d.budget}` : ''} PTS · ${d.count} HULLS` : 'reviewing the catalog…'));
    side.append(points);

    if (d.roster.length) {
      const formation = el('div', 'ds-formation');
      const plot = formationPlot(d.roster, d.faction);
      const label = el('div', 'ds-formation-label');
      const detail = el('span', 'ds-detail');
      const hint = 'Select a ship to locate it';
      detail.textContent = hint;
      label.append(el('span', 'ds-label', 'Formation'), el('span', 'ds-formation-name', d.formation || '—'), detail);
      formation.append(plot, label);

      const list = el('ul', 'ds-ships');
      const dots = plot.querySelectorAll('.ds-dot');
      const cards = d.roster.map(shipCard);
      let active = -1;
      cards.forEach((card, i) => {
        const item = el('li');
        item.append(card);
        list.append(item);
        card.addEventListener('click', () => {
          active = i === active ? -1 : i;
          cards.forEach((b, j) => {
            b.setAttribute('aria-pressed', String(j === active));
            dots[j].classList.toggle('picked', j === active);
          });
          plot.classList.toggle('locating', active !== -1);
          const pick = d.roster[active];
          detail.textContent = pick?.name || hint;
          if (pick?.offset_km) detail.textContent += '\n' + pick.offset_km.map(Math.round).join(' / ') + ' km';
        });
      });
      side.append(formation, list);
    } else {
      side.append(el('div', 'ds-sealed', d.ready ? 'FLEET SEALED' : 'Awaiting picks'));
    }
    if (d.selectionRationale || d.formationRationale) {
      const why = el('div', 'ds-rationale');
      if (d.selectionRationale) why.append(el('h4', null, 'WHY THESE SHIPS'), el('p', null, d.selectionRationale));
      if (d.formationRationale) why.append(el('h4', null, 'WHY THIS FORMATION'), el('p', null, d.formationRationale));
      side.append(why);
    }
    return side;
  }
}

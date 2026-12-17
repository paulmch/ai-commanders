/** Canvas renderer for the recorded approach. The kilometre projection and
 * the faint route previews stay fixed as time moves in either direction. */
const TAU = Math.PI * 2;
const CYAN = '#55dcff', AMBER = '#ffa461', GOLD = '#ffdb84';
const mono = size => size + 'px "Share Tech Mono", monospace';
const ui = size => '700 ' + size + 'px Rajdhani, sans-serif';
const clamp = (n, min, max) => Math.min(max, Math.max(min, n));

export function approachProjection(bounds, width, height) {
  const { minX, maxX, minY, maxY } = bounds;
  const header = height < 240 ? 36 : 55;
  const footer = height < 210 ? 19 : 34;
  const dx = Math.max(1200, maxX - minX), dy = Math.max(1000, maxY - minY);
  const pad = Math.min(88, width * 0.095);
  const scale = Math.min(Math.max(1, width - 2 * pad) / dx, Math.max(1, height - header - footer - 40) / dy);
  const x = km => width / 2 + (km - (minX + maxX) / 2) * scale;
  const y = km => (height + header - footer) / 2 - (km - (minY + maxY) / 2) * scale;
  return { x, y, scale, header, footer, width, height };
}

function circle(ctx, x, y, r) {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, TAU);
}

function line(ctx, x, y, ex, ey) {
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(ex, ey);
  ctx.stroke();
}

function plate(ctx, x, y, w, h, color) {
  ctx.fillStyle = color;
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(x, y, w, h, 4);
  else ctx.rect(x, y, w, h);
  ctx.fill();
}

function background(ctx, view, model) {
  const { width, height, x, y, scale } = view;
  const gradient = ctx.createRadialGradient(width / 2, height / 2, 0, width / 2, height / 2, Math.max(width, height) * 0.72);
  gradient.addColorStop(0, '#11283b');
  gradient.addColorStop(0.55, '#091827');
  gradient.addColorStop(1, '#040c16');
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, width, height);

  const gridKm = scale * 500 < 27 ? 1000 : 500;
  const step = gridKm * scale;
  // Modulo keeps the work proportional to the viewport even for offsets
  // far from the origin. A tiny hidden plot must never loop at zero step.
  if (step > 2) {
    ctx.beginPath();
    for (let i = x(0) % step; i < width; i += step) {
      ctx.moveTo(i, 0);
      ctx.lineTo(i, height);
    }
    for (let i = y(0) % step; i < height; i += step) {
      ctx.moveTo(0, i);
      ctx.lineTo(width, i);
    }
    ctx.lineWidth = 0.8;
    ctx.strokeStyle = '#65a3da23';
    ctx.stroke();
  }
  ctx.strokeStyle = '#83bade47';
  ctx.setLineDash([5, 6]);
  line(ctx, 0, y(0), width, y(0));
  line(ctx, x(0), 0, x(0), height);
  ctx.setLineDash([]);
  const cx = x(model.objective.positionKm[0]), cy = y(model.objective.positionKm[1]);
  // Fixed distance rings around the initial relay position.
  const stride = Math.max(1, Math.ceil(32 / (scale * 1000))) * 1000 * scale;
  for (let r = stride; r < Math.max(width, height); r += stride) {
    ctx.strokeStyle = '#99ccef26';
    circle(ctx, cx, cy, r);
    ctx.stroke();
    ctx.strokeStyle = '#98cfee50';
    ctx.beginPath();
    for (let i = 0; i < 48; i++) {
      const a = i / 48 * TAU, tick = i % 6 === 0 ? 5 : 2;
      ctx.moveTo(cx + Math.cos(a) * r, cy + Math.sin(a) * r);
      ctx.lineTo(cx + Math.cos(a) * (r + tick), cy + Math.sin(a) * (r + tick));
    }
    ctx.stroke();
  }
  ctx.setLineDash([3, 5]);
  for (const id of model.groupOrder) {
    const track = model.tracks[id];
    ctx.strokeStyle = (track.faction === 'alpha' ? CYAN : AMBER) + '60';
    ctx.beginPath();
    for (const p of track.points) ctx.lineTo(x(p.x), y(p.y));
    ctx.stroke();
  }
  ctx.setLineDash([]);
}

function relay(ctx, view, objective, time, handoffKm) {
  const { x, y, scale } = view;
  const cx = x(objective.positionKm[0] + objective.velocityKps[0] * time);
  const cy = y(objective.positionKm[1] + objective.velocityKps[1] * time);
  const radius = objective.radiusKm * scale;
  const beacon = Math.max(18, radius + 8);
  const halo = ctx.createRadialGradient(cx, cy, 1, cx, cy, 1.8 * beacon);
  halo.addColorStop(0, '#ffce6b55');
  halo.addColorStop(0.7, '#ffb8500f');
  halo.addColorStop(1, '#ffab3c00');
  ctx.fillStyle = halo;
  circle(ctx, cx, cy, beacon * 1.8);
  ctx.fill();
  ctx.setLineDash([2, 5]);
  ctx.strokeStyle = '#a4ddff6e';
  circle(ctx, cx, cy, handoffKm * 0.5 * scale);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.lineWidth = 1.25;
  ctx.strokeStyle = '#ffce6cb0';
  circle(ctx, cx, cy, radius);
  ctx.stroke();
  for (let i = 0; i < 3; i++) {
    const a = time * 0.018 + i * TAU / 3;
    ctx.beginPath();
    ctx.arc(cx, cy, radius + 4, a, a + 0.88);
    ctx.stroke();
  }
  ctx.fillStyle = GOLD;
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(Math.PI / 4);
  ctx.fillRect(-4, -4, 8, 8);
  ctx.fillStyle = '#713814';
  ctx.fillRect(-1.6, -1.6, 3.2, 3.2);
  ctx.restore();
  return { x: cx, y: cy, radius };
}

function trail(ctx, view, track, time, color) {
  const { x, y } = view;
  const points = track.points;
  // Stroke each continuous burn or coast in one path. Restarting a dash
  // per sample made short segments look solid at fleet scale.
  ctx.lineCap = 'round';
  let i = 1;
  while (i < points.length && points[i - 1].t < time) {
    const burning = points[i].burning;
    ctx.beginPath();
    ctx.moveTo(x(points[i - 1].x), y(points[i - 1].y));
    while (i < points.length && points[i].burning === burning && points[i - 1].t < time) {
      const a = points[i - 1], b = points[i++];
      const u = clamp((time - a.t) / Math.max(1e-6, b.t - a.t), 0, 1);
      ctx.lineTo(x(a.x + u * (b.x - a.x)), y(a.y + u * (b.y - a.y)));
    }
    if (burning) {
      ctx.lineWidth = 6;
      ctx.strokeStyle = color + '34';
      ctx.stroke();
    } else ctx.setLineDash([4, 4]);
    ctx.lineWidth = burning ? 2 : 1.4;
    ctx.strokeStyle = color;
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

function marker(ctx, g, view) {
  const { x, y, cur, color } = g;
  const heading = Math.atan2(-(cur.burning ? cur.dirY : cur.vy), cur.burning ? cur.dirX : cur.vx);
  ctx.strokeStyle = color + 'a0';
  ctx.lineWidth = 1;
  line(ctx, x, y, view.x(cur.x + cur.vx * 60), view.y(cur.y + cur.vy * 60));
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(heading);
  if (cur.burning && cur.accelG > 0.01) {
    const len = 17 + Math.min(28, cur.accelG * 14);
    const jet = ctx.createLinearGradient(-5, 0, -len, 0);
    jet.addColorStop(0, '#ffffff');
    jet.addColorStop(0.34, color);
    jet.addColorStop(1, color + '00');
    ctx.fillStyle = jet;
    ctx.beginPath();
    ctx.moveTo(-2, -3);
    ctx.lineTo(-len, -6);
    ctx.lineTo(-len, 6);
    ctx.lineTo(-2, 3);
    ctx.fill();
  }
  ctx.beginPath();
  ctx.moveTo(11, 0);
  ctx.lineTo(-7, 6);
  ctx.lineTo(-4, 0);
  ctx.lineTo(-7, -6);
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.strokeStyle = '#03101c';
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.fill();
  ctx.fillStyle = '#fff';
  ctx.fillRect(-1, -1, 5, 2);
  ctx.restore();
}

/** Use the space above and below each faction's tracks. Labels stay on
 * their own side of centre when the groups meet at the relay. */
export function groupCaption(view, group, textWidth, occupied) {
  const { width, height, header, footer } = view;
  const w = Math.min(textWidth + 18, width / 2 - 12);
  const h = height < 220 ? 17 : 22;
  const sign = group.alpha ? -1 : 1;
  const side = group.above ? -1 : 1;
  const lo = group.alpha ? 7 : width / 2 + 5;
  const hi = group.alpha ? width / 2 - w - 5 : width - w - 7;
  const left = clamp(group.x + sign * (w * 0.33) - w / 2, lo, hi);
  for (const dir of [side, -side]) {
    for (const reach of [0, h + 4, 2 * h + 8]) {
      const gap = Math.min(44, height * 0.09) + reach;
      const top = clamp(group.y + dir * (gap + h / 2) - h / 2, header + 2, height - footer - h - 2);
      if (occupied.some(b => left < b.x + b.w + 2 && left + w + 2 > b.x && top < b.y + b.h + 2 && top + h + 2 > b.y)) continue;
      return { x: left, y: top, w, h };
    }
  }
  return null;
}

function readout(ctx, view, groups, time, duration, turnCount, obj) {
  const { width, height, scale, header, footer } = view;
  const main = sign => (groups.find(g => g.alpha === sign && g.main) || groups.find(g => g.alpha === sign))?.cur;
  const a = main(true), b = main(false);
  let sep, closing;
  if (a && b) {
    const dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
    sep = Math.hypot(dx, dy, dz);
    closing = sep < 1e-4 ? 0 : ((a.vx - b.vx) * dx + (a.vy - b.vy) * dy + (a.vz - b.vz) * dz) / sep;
  }
  const short = header < 46, tiny = width < 360;
  ctx.fillStyle = '#06111eed';
  ctx.fillRect(0, 0, width, header);
  ctx.strokeStyle = '#315166';
  ctx.lineWidth = 1;
  line(ctx, 0, header, width, header);
  ctx.textAlign = 'center';
  const stats = [
    ['TURN ' + (a?.turn ?? b?.turn ?? 1) + ' / ' + turnCount, 'T−' + Math.max(0, Math.round(duration - time)) + 's'],
    ['SEPARATION', sep == null ? '—' : Math.round(sep).toLocaleString() + ' km'],
    ['CLOSING', closing == null ? '—' : closing.toFixed(2) + ' km/s']
  ];
  stats.forEach(([label, value], i) => {
    const cx = (i + 0.5) * width / 3;
    if (i) line(ctx, i * width / 3, 9, i * width / 3, header - 9);
    ctx.font = mono(short ? 10 : 12);
    ctx.fillStyle = '#96b5cb';
    ctx.fillText(label, cx, short ? 13 : 19);
    ctx.font = ui(short || tiny ? 16 : 20);
    ctx.fillStyle = i ? '#edf7ff' : CYAN;
    ctx.fillText(value, cx, header - (short ? 4 : 12));
  });

  // Keep the ruler physically correct on narrow and wide plots.
  const unit = [100, 200, 500, 1000, 2000, 5000].find(km => km * scale > width * 0.1) || 5000;
  const length = unit * scale, right = width - 13, y = height - 8;
  ctx.font = mono(12);
  ctx.fillStyle = '#bbd4e4';
  ctx.strokeStyle = '#94b9d1';
  ctx.lineWidth = 1;
  line(ctx, right - length, y, right, y);
  line(ctx, right - length, y + 1, right - length, y - 5);
  line(ctx, right, y + 1, right, y - 5);
  ctx.textAlign = 'right';
  ctx.fillText(unit.toLocaleString() + ' km', right, y - 6);
  ctx.textAlign = 'left';
  ctx.fillStyle = GOLD;
  const label = obj.name.toUpperCase() + ' · ' + Math.round(obj.radiusKm) + ' km';
  ctx.fillText(label, 12, height - (footer > 22 ? 12 : 7), width * 0.63);
  if (width > 570) {
    ctx.fillStyle = '#acc3d6';
    ctx.textAlign = 'center';
    ctx.fillText('Solid · burn     Dashed · coast', width / 2, height - 12);
  }
}

export class ApproachPlot {
  draw(canvas, { width, height }, model, phase, time, groups) {
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2, Math.sqrt(1400000 / (width * height)));
    const w = Math.round(width * dpr), h = Math.round(height * dpr);
    if (canvas.width !== w || canvas.height !== h || this.model !== model || this.view?.width !== width || this.view?.height !== height) {
      this.view = approachProjection(model.bounds, width, height);
      this.model = model;
      this.base = document.createElement('canvas');
      this.base.width = canvas.width = w;
      this.base.height = canvas.height = h;
      const back = this.base.getContext('2d');
      back.scale(w / width, h / height);
      background(back, this.view, model);
    }
    const view = this.view;
    ctx.drawImage(this.base, 0, 0);
    ctx.save();
    ctx.scale(w / width, h / height);
    ctx.textAlign = 'center';
    const target = relay(ctx, view, model.objective, time, Number(phase.handoff_range_km ?? 550));
    const r = Math.max(12, target.radius);
    const occupied = [{ x: target.x - r, y: target.y - r, w: 2 * r, h: 2 * r }];
    for (const g of groups) {
      g.x = view.x(g.cur.x);
      g.y = view.y(g.cur.y);
      g.color = g.alpha ? CYAN : AMBER;
      occupied.push({ x: g.x - 10, y: g.y - 7, w: 20, h: 14 });
      trail(ctx, view, g.track, time, g.color);
    }
    // Place all names before the lower-priority turn annotations.
    const compact = width < 620;
    for (const g of groups) {
      const peer = groups.find(p => p !== g && p.alpha === g.alpha);
      g.above = peer && Math.abs(peer.y - g.y) > 1 ? g.y < peer.y : g.flank;
      const text = compact ? g.track.label : g.label;
      ctx.font = mono(compact ? 12 : 14);
      const box = groupCaption(view, g, ctx.measureText(text).width, occupied);
      if (!box) continue;
      occupied.push(box);
      const cx = box.x + box.w / 2, cy = box.y + box.h / 2;
      ctx.strokeStyle = g.color + '99';
      ctx.lineWidth = 1;
      line(ctx, g.x, g.y, cx, cy);
      plate(ctx, box.x, box.y, box.w, box.h, '#040d18f2');
      ctx.fillStyle = g.color;
      ctx.fillText(text, cx, cy + 4, box.w - 8);
    }
    // Main and flank can start a turn just a few pixels apart. Preserve
    // their distinct paths, but draw one waypoint for a shared position.
    const waypoints = [];
    for (const g of groups) {
      for (const p of g.turns) {
        const x = view.x(p.x), y = view.y(p.y);
        if (waypoints.some(q => q.color === g.color && q.number === p.number && Math.hypot(x - q.x, y - q.y) < 15)) continue;
        waypoints.push({ x, y, color: g.color, number: p.number });
        ctx.strokeStyle = g.color;
        ctx.fillStyle = '#09111e';
        ctx.lineWidth = 1.4;
        circle(ctx, x, y, 3.2);
        ctx.fill();
        ctx.stroke();
        const ty = (g.above ? [y - 13, y + 17] : [y + 17, y - 13]).find(t =>
          t - 11 > view.header && t + 5 < height - view.footer &&
          !occupied.some(b => x + 10 > b.x && x - 10 < b.x + b.w && t + 5 > b.y && t - 11 < b.y + b.h));
        if (ty == null) continue;
        ctx.font = mono(11);
        ctx.fillStyle = g.color;
        ctx.fillText('T' + p.number, x, ty);
        occupied.push({ x: x - 10, y: ty - 11, w: 20, h: 16 });
      }
    }
    for (const g of groups) marker(ctx, g, view);

    if (time >= model.durationS - 1.5 && phase.handoff_ships) {
      const ships = phase.handoff_ships, [a, b] = phase.triggering_pair || [];
      const pa = ships[a]?.position_km, pb = ships[b]?.position_km;
      if (pa && pb) {
        ctx.strokeStyle = '#ff6a8a';
        ctx.lineWidth = 1.65;
        line(ctx, view.x(pa[0]), view.y(pa[1]), view.x(pb[0]), view.y(pb[1]));
      }
      for (const [id, s] of Object.entries(ships)) {
        const pos = s.position_km;
        if (!Array.isArray(pos)) continue;
        ctx.fillStyle = id.startsWith('alpha') ? '#bdeeff' : '#ffe0ba';
        circle(ctx, view.x(pos[0]), view.y(pos[1]), 2.5);
        ctx.fill();
      }
    }
    readout(ctx, view, groups, time, model.durationS, phase.num_turns || phase.turns?.length || 3, model.objective);
    ctx.restore();
  }
}

// Capture helpers for the README screenshots (docs/images/readme/README.md).
// Passed to scripts/viewer_snapshot.py as --eval "$(cat docs/images/readme/capture-helpers.js) ...call...";
// they only drive the viewer's own API (window.visualizer) - no pixels are edited.

/** Hull lineup: every class, alpha column facing the beta column, biggest hull on top,
 *  flank-on to a long lens. Ships are spawned with the viewer's own createShip/updateShip. */
function readmeLineup({ az = 20, el = 6, gap = 1.2, mid = 4, margin = 1.1, thrust = 0.3, fov = 12 } = {}) {
  const s = window.visualizer.scene, T = s.camera.position.constructor;
  window.visualizer.trackControl?.set('off');
  const CLASSES = ['dreadnought_siege', 'dreadnought', 'battleship', 'battlecruiser', 'cruiser_torpedo',
                   'cruiser', 'destroyer', 'frigate', 'corvette'];
  // local bounds of each hull (y = height, z = length) from its rendered meshes
  const ext = {};
  for (const t of CLASSES) {
    const id = `__lineup_probe_${t}`;
    const g = s.ships.get(id) || s.createShip(id, 'alpha', t);
    s.updateShip(id, { position: [5e6, 0, 0], forward: [0, 0, 1], thrust: 0, hull: 100, radiatorsExtended: false });
    g.updateMatrixWorld(true);
    const inv = g.matrixWorld.clone().invert();
    const mn = [1e9, 1e9, 1e9], mx = [-1e9, -1e9, -1e9];
    g.traverseVisible(o => {
      if (!o.isMesh || !o.geometry) return;
      if (!o.geometry.boundingBox) o.geometry.computeBoundingBox();
      const bb = o.geometry.boundingBox.clone().applyMatrix4(o.matrixWorld).applyMatrix4(inv);
      ['x', 'y', 'z'].forEach((k, i) => { mn[i] = Math.min(mn[i], bb.min[k]); mx[i] = Math.max(mx[i], bb.max[k]); });
    });
    ext[t] = { h: mx[1] - mn[1], ymax: mx[1], zmax: mx[2], L: mx[2] - mn[2] };
  }
  // camera-aligned frame: c toward the camera, r screen right, u screen up
  const a = az * Math.PI / 180, e = el * Math.PI / 180;
  const c = new T(Math.cos(e) * Math.sin(a), Math.sin(e), Math.cos(e) * Math.cos(a)).normalize();
  const r = new T().crossVectors(new T(0, 1, 0), c).normalize();
  const u = new T().crossVectors(c, r).normalize();
  const C = new T(9000, 4000, -6000);                       // far from any battle
  // every mount trained dead ahead ([azimuth, elevation, state] as a trace has it)
  const ahead = Array.from({ length: 16 }, () => [0, 0, 0]), tur = { a: ahead, b: ahead, f: 0 };
  const put = (id, faction, type, x, y, fwd) => {
    const ship = s.ships.get(id) || s.createShip(id, faction, type);
    const p = C.clone().addScaledVector(r, x).addScaledVector(u, y);
    ship.up.copy(u);
    ship.userData.smoothThrust = thrust;
    s.updateShip(id, { position: [p.x * 1000, p.y * 1000, p.z * 1000], forward: [fwd.x, fwd.y, fwd.z],
      thrust, hull: 100, radiatorsExtended: false, tur });
    ship.userData.smoothThrust = thrust;
  };
  const H = CLASSES.reduce((sum, t) => sum + ext[t].h, 0) + gap * (CLASSES.length - 1);
  const W = 2 * Math.max(...CLASSES.map(t => ext[t].L)) + mid;
  let y = H / 2;
  for (const t of CLASSES) {
    const yc = y - ext[t].ymax;
    put(`lineup_alpha_${t}`, 'alpha', t, -mid / 2 - ext[t].zmax, yc, r);            // noses meet in the middle
    put(`lineup_beta_${t}`, 'beta', t, mid / 2 + ext[t].zmax, yc, r.clone().negate());
    y -= ext[t].h + gap;
  }
  const halfV = Math.max(H / 2, W / 2 / s.camera.aspect) * margin;
  s.camera.fov = fov;
  s.camera.updateProjectionMatrix();
  s.camera.position.copy(C.clone().addScaledVector(c, halfV / Math.tan(fov * Math.PI / 360)));
  s.controls.target.copy(C);
  s.controls.update();
  return { W, H };
}

/** Command net: apply a filter, render it now, expand the DEVIATE reports and scroll the
 *  report whose text contains `match` to the top of the list (as a viewer scrolling would). */
function readmeCommsTo(match, faction = 'all', group = 'reports', pad = 26) {
  const v = window.visualizer;
  v.commsFeed.setFilter(faction, group);
  v.commsFeed.update(v.timeController.currentTime);
  const rows = [...document.querySelectorAll('#commsFeed .comms-row.status-deviate')];
  rows.forEach(el => el.classList.add('expanded'));
  const row = rows.find(el => el.textContent.includes(match)) || rows[0];
  if (!row) return 'no DEVIATE rows';
  let box = row.parentElement;
  while (box && !(box.scrollHeight > box.clientHeight + 2 && /(auto|scroll)/.test(getComputedStyle(box).overflowY))) box = box.parentElement;
  if (box) box.scrollTop += row.getBoundingClientRect().top - box.getBoundingClientRect().top - pad;
  return rows.length;
}

/** Decisions panel: scroll the section whose title starts with `title` (e.g. '03') to the top. */
function readmeDecisionTo(title, pad = 6) {
  const body = window.visualizer.decisions.body;
  const h = [...body.querySelectorAll('h3')].find(el => el.textContent.trim().startsWith(title));
  if (h) body.scrollTop += h.getBoundingClientRect().top - body.getBoundingClientRect().top - pad;
  return !!h;
}

/** Camera in a ship's own hull frame, in hull lengths (the framing length of the scale mode:
 *  real metres in auto / true): `back` behind the hull centre (negative = ahead of it), `up`
 *  dorsal, `side` to port; looking at the point `ahead` hull lengths forward of the centre,
 *  raised `lift`. Used for the damage close-ups, where the wound decides the angle. */
function readmeNear(id, back, up, side, ahead = 0, lift = 0) {
  const s = window.visualizer.scene, ship = s.ships.get(id), T = s.camera.position.constructor;
  const L = s.framingLength ? s.framingLength(id) : ship.userData.size.length;
  const f = new T(0, 0, 1).applyQuaternion(ship.quaternion);
  const u = new T(0, 1, 0).applyQuaternion(ship.quaternion);
  const r = new T(1, 0, 0).applyQuaternion(ship.quaternion);
  s.camera.position.copy(ship.position).addScaledVector(f, -back * L).addScaledVector(u, up * L).addScaledVector(r, side * L);
  s.controls.target.copy(ship.position).addScaledVector(f, ahead * L).addScaledVector(u, lift * L);
  s.controls.update();
  return L;
}

/** Into the torn end of a broken hull: section `sec` of the wreck, its aft (`end` 0) or forward (1)
 *  opening, from `dist` hull widths away, `yaw` / `pitch` radians off the line straight into it. */
function readmeWreck(id, sec, end, dist, yaw = 0, pitch = 0) {
  const s = window.visualizer.scene, V = s.camera.position.constructor;
  const wreck = s.destructionEffects.find(e => e.shipId === id), part = wreck?.sections[sec];
  if (!part) return false;
  const skin = part.overlay.material.uniforms;
  const lo = part.cutLo !== undefined ? part.cutLo - part.center.z : skin.uCutLo.value;
  const hi = part.cutHi !== undefined ? part.cutHi - part.center.z : skin.uCutHi.value;
  part.mesh.updateWorldMatrix(true, true);
  const at = new V(), m = part.mesh.matrixWorld;
  const flat = Math.cos(pitch), out = new V(Math.sin(yaw) * flat, Math.sin(pitch), (end ? 1 : -1) * Math.cos(yaw) * flat);
  const W = wreck.shipGroup.userData.size.width;
  out.transformDirection(m);
  s.camera.up.set(0, 1, 0).transformDirection(m);
  for (let n = 0; n < 25; n++) {      // the drawn size depends on the camera distance: settle it
    part.mesh.updateWorldMatrix(true, true);
    at.set(0, 0, end ? hi : lo).applyMatrix4(m);
    s.camera.position.copy(at).addScaledVector(out, dist * W * wreck._k());
    s.controls.target.copy(at);
    s.controls.update();
    s.camera.updateMatrixWorld();
    s.updateScale();
  }
  return true;
}

/** A radiator wing face-on: wing `i`, from `dist` hull widths away on its sunlit side, `yaw` radians
 *  round toward the stern; `out` is the point looked at, in kit units from the wing's root. */
function readmeWing(id, i, dist, yaw = 0, out = 1.3) {
  const s = window.visualizer.scene, V = s.camera.position.constructor, ship = s.ships.get(id);
  const wing = ship.userData.radiators[i];
  ship.updateMatrixWorld(true);
  const m = wing.matrixWorld, at = wing.localToWorld(new V(0, out, 0));
  const face = new V(1, 0, 0).transformDirection(m), aft = new V(0, 0, 1).transformDirection(m);
  const sun = s.scene.userData?.sun?.dir;
  if (sun && face.dot(sun) < 0) face.negate();
  const view = face.multiplyScalar(Math.cos(yaw)).addScaledVector(aft, Math.sin(yaw))
    .addScaledVector(new V(0, 1, 0).transformDirection(m), 0.35).normalize();
  s.camera.position.copy(at).addScaledVector(view, dist * ship.userData.size.width * s.kOf(id));
  s.controls.target.copy(at);
  s.controls.update();
  return true;
}

/** The relay station up close: what a second click on the relay badge shows. */
function readmeRelay() {
  const badge = document.getElementById('relayBadge');
  if (window.readmeRelayDone) return;
  window.readmeRelayDone = true;
  badge.click();
  badge.click();
}

/** Camera beside a torpedo in flight: `off` and `ahead` in torpedo lengths, in the round's own
 *  frame (side, up, along the nose). `k` is the drawn length scale in km the shot is framed for. */
function readmeTorpedo(id, off, ahead = 0, k = 0.0138) {
  const v = window.visualizer, s = v.scene, V = s.camera.position.constructor;
  const p = new V(), a = new V();
  v.cameraController?.setDirector?.(false);
  for (let n = 0; n < 25; n++) {      // the drawn size depends on the camera distance: settle it
    if (!s.weapons.burnPose(id, v.timeController.currentTime, p, a)) return false;
    const x = new V().crossVectors(new V(0, 1, 0), a).normalize(), y = new V().crossVectors(a, x);
    p.addScaledVector(a, ahead * k);
    s.camera.position.copy(p).addScaledVector(x, off[0] * k).addScaledVector(y, off[1] * k)
      .addScaledVector(a, off[2] * k);
    s.controls.target.copy(p);
    s.controls.update();
    s.camera.updateMatrixWorld();
    s.updateScale();
  }
  return true;
}

/** Open the command net (closed by default in a replay). */
function readmeNet() {
  if (!document.body.classList.contains('comms-open')) window.visualizer.toggleComms();
}

/** A ship in front of the ringed planet: `dist` hull lengths away, the planet `right` / `up`
 *  degrees from the frame centre, the ship `side` hull lengths off it. */
function readmePlanet(id, dist, right, up, fov = 24, side = 0) {
  const v = window.visualizer, s = v.scene, V = s.camera.position.constructor, tan = d => Math.tan(d * Math.PI / 180);
  v.cameraController?.setDirector?.(false);
  const planet = Object.values(s).find(o => o?.planetDir).planetDir.clone().normalize();
  const r = new V().crossVectors(planet, new V(0, 1, 0)).normalize(), u = new V().crossVectors(r, planet);
  const view = planet.clone().addScaledVector(r, -tan(right)).addScaledVector(u, -tan(up)).normalize();
  const L = s.framingLength(id);
  s.camera.fov = fov;
  s.camera.updateProjectionMatrix();
  s.controls.target.copy(s.ships.get(id).position).addScaledVector(r, side * L);
  s.camera.position.copy(s.controls.target).addScaledVector(view, -dist * L);
  s.controls.update();
}

/** Hull inspector: the ISO view with one compartment selected. */
function readmeCompartment(name) {
  const cutaway = window.visualizer.shipCutaway3D;
  document.querySelectorAll('button').forEach(b => { if (b.offsetParent && b.textContent.trim() === 'ISO') b.click(); });
  if (cutaway.pinnedModule !== name) document.querySelector(`.hull-list button[data-name="${name}"]`).click();
  return cutaway.pinnedModule;
}

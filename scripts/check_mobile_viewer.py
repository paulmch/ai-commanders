#!/usr/bin/env python3
"""Exercise the built public viewer with real browser touch events and WebGL.

    (cd visualizer && npm run build:pages)
    python scripts/check_mobile_viewer.py [--browser webkit] [--out /tmp/phone]

Uses Playwright like viewer_snapshot.py. Serves dist-pages on loopback or
opens the result of npm run build:offline with --offline. No simulator,
private recordings or device credentials are needed.
"""

import argparse
import re
import threading
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright

from viewer_snapshot import CHROME_ARGS, VIS_DIR


@contextmanager
def archive(offline):
    if offline:
        page = VIS_DIR.parent / "build" / "ai-commanders.html"
        if not page.is_file():
            raise SystemExit("Run npm run build:offline in visualizer first.")
        yield page.as_uri()
        return
    folder = VIS_DIR / "dist-pages"
    if not (folder / "index.html").is_file():
        raise SystemExit("Run npm run build:pages in visualizer first.")

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=folder)) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/"
        finally:
            server.shutdown()
            thread.join()


ARCHIVED = 11   # battles in visualizer/src/ReplayGallery.js

# In the phone layout, the canvas, labels and touch coordinates all use
# the space left after the header, status, controls and open drawer.
CHECK_VIEW = """
id => {
  const v = window.visualizer, s = v.scene, c = s.camera;
  const box = s.canvas.getBoundingClientRect();
  const fail = msg => { throw Error(innerWidth + '×' + innerHeight + ' ' + msg); };
  if (document.body.scrollWidth > innerWidth + 1) fail('page overflow');
  if (Math.abs(box.width / box.height - c.aspect) > 0.001) fail('stale projection');
  if (box.width < 120 || box.height < 90) fail('insufficient viewport');
  for (const selector of ['#battleHeader', '#shipFocus', '#playbackControls', '#shipTelemetry',
                          '#leftSidebar', '#decisionPanel', '#viewControls', '#commsFeed']) {
    const panel = document.querySelector(selector);
    if (!panel.getClientRects().length) continue;
    const rect = panel.getBoundingClientRect();
    if (rect.left < -1 || rect.right > innerWidth + 1) fail('clipped ' + selector);
    if (rect.top < box.bottom - 1 && rect.bottom > box.top + 1 &&
        rect.left < box.right - 1 && rect.right > box.left + 1) fail('canvas covered by ' + selector);
  }
  if (id) {
    if (v.selectedShipId !== id || v.cameraController.mode !== 'orbit') fail('lost selection ' + id);
    const p = s.getShipPosition(id).project(c);
    if (Math.hypot(p.x, p.y) > 0.01 || Math.abs(p.z) > 1) fail('ship out of frame ' + p.toArray());
    if (!v.mobile.panel && document.getElementById('shipFocus').hidden) fail('missing status');
  }
  const gl = s.renderer.getContext();
  if (gl.isContextLost() || gl.getError()) fail('WebGL error');
}
"""


# A normal screenshot combines vapor with a much brighter impact flash.
# Render one continuing wisp on its own, side-on, with a steady supply.
# +Y is the outward direction in the vent shader and in readPixels.
CHECK_VENT_MOTION = """
() => {
  const s = visualizer.scene, r = s.renderer;
  const source = s.damageFX.views.get('beta_5').vents;
  const g = source.geometry.clone();
  const { position, aFlow } = g.attributes;
  // A streak from the middle of the family launches about halfway through
  // the first emission period. Two wisps in five are frost instead: slow
  // grains that only glint (same split as the vertex shader).
  const tag = i => position.getZ(g.index.getX(i));
  const frost = i => (g.attributes.uv.getY(g.index.getX(i)) * 7.31 + tag(i) * 3.7) % 1 > 0.6;
  let start = -1;
  for (let i = 0; i < g.index.count; i += 6) {
    if (tag(i) < 0 || tag(i) >= 1 || frost(i)) continue;
    if (start < 0 || Math.abs(tag(i) - 0.5) < Math.abs(tag(start) - 0.5)) start = i;
  }
  g.setDrawRange(start, 6);
  const wisp = new source.constructor(g, source.material, 1);
  wisp.frustumCulled = false;
  const camera = new s.camera.constructor(9, 0.5, 0.1, 100);
  camera.position.set(0, 0.72, 10);
  const target = new s.postfx.sceneRT.constructor(128, 256);
  const previous = r.getRenderTarget();
  const p = new Uint8Array(128 * 256 * 4);
  function frame(t) {
    aFlow.setXYZW(0, t, 0.75, 0.75, 0.75);
    aFlow.needsUpdate = true;
    r.clear();
    r.render(wisp, camera);
    r.readRenderTargetPixels(target, 0, 0, 128, 256, p);
    let sum = 0, x = 0, y = 0, peak = 0;
    for (let i = 0; i < p.length; i += 4) {
      const light = p[i + 2] - p[2];
      x += light * (i / 4 % 128);
      y += light * Math.floor(i / (128 * 4));
      sum += light;
      peak = Math.max(peak, light);
    }
    if (!sum) throw Error('Missing vent wisp at ' + t);
    return { x: x / sum, y: y / sum, peak };
  }
  try {
    r.setRenderTarget(target);
    const [a, b, c] = [0.39, 0.47, 0.55].map(frame);
    if (!(a.y < b.y && b.y < c.y)) throw Error('Vapor did not travel out');
    if (!(a.peak > b.peak && b.peak > c.peak)) throw Error('Vapor did not thin out');
    if (Math.hypot(a.x + c.x - 2 * b.x, a.y + c.y - 2 * b.y) > 5)
      throw Error('Vapor changed course in flight');
    if (JSON.stringify(frame(0.39)) !== JSON.stringify(a)) throw Error('Vapor changed on rewind');
  } finally {
    r.setRenderTarget(previous);
    target.dispose();
    g.dispose();
    wisp.dispose();
  }
}
"""


def gestures(page):
    """Chromium exposes two-finger gestures via its debugging protocol."""
    session = page.context.new_cdp_session(page)
    box = page.locator("#canvas").bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2

    def send(kind, *points):
        touches = [dict(x=x + dx, y=y + dy, id=i) for i, (dx, dy) in enumerate(points)]
        session.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": touches})

    try:
        ship = page.evaluate("visualizer.selectedShipId")
        read = "visualizer.scene.camera.position.distanceTo(visualizer.scene.controls.target)"
        before = page.evaluate(read)
        send("touchStart", (-65, 0), (65, 0))
        for d in (60, 53, 46):
            send("touchMove", (-d, 0), (d, 0))
        send("touchEnd")
        assert page.evaluate(read) > before * 1.15, "pinch had no effect"
        position = "visualizer.scene.camera.position.toArray()"
        before = page.evaluate(position)
        send("touchStart", (0, 0))
        send("touchMove", (34, 20))
        send("touchMove", (64, 35))
        send("touchEnd")
        assert page.evaluate(position) != before, "drag had no effect"
        assert page.evaluate("visualizer.selectedShipId") == ship
    finally:
        session.detach()


def recover_graphics(page):
    """Simulate a mobile OS reclaiming the GPU while a replay is open."""
    supported = page.evaluate("""() => {
      const v = visualizer, s = v.scene;
      const ext = s.renderer.getContext().getExtension('WEBGL_lose_context');
      if (!ext) return false;
      window.graphicsTest = {ext, sky: s.environment.skyRT.texture.uuid};
      v.timeController.play();
      ext.loseContext();
      return true;
    }""")
    if not supported:
        print("Browser does not expose WEBGL_lose_context, skipping context recovery", flush=True)
        return
    page.locator("#graphicsNotice").wait_for()
    assert page.evaluate("""async () => {
      const v = visualizer, before = v.timeController.currentTime;
      for (let i = 0; i < 8; i++) await new Promise(requestAnimationFrame);
      return v.graphicsLost && before === v.timeController.currentTime;
    }"""), "replay continued while the canvas was blank"
    page.evaluate("""() => {
      visualizer.timeController.pause();
      window.graphicsTest.ext.restoreContext();
    }""")
    page.locator("#graphicsNotice").wait_for(state="hidden")
    assert page.evaluate("""() => {
      const v = visualizer, was = window.graphicsTest.sky;
      delete window.graphicsTest;
      return !v.graphicsLost && v.scene.environment.skyRT.texture.uuid !== was;
    }"""), "sky was not regenerated"
    print("WebGL context recovery passed", flush=True)


def return_to_archive(page, chromium):
    """The previous battle must be collectible before loading another one."""
    if chromium:
        page.evaluate("""() => {
          const v = visualizer, s = v.scene;
          const objects = {scene: s, controls: s.controls, renderer: s.renderer,
                           camera: v.cameraController, loader: v.loader, trace: v.loader.simTrace};
          window.oldBattle = Object.entries(objects).map(([k, o]) => [k, new WeakRef(o)]);
        }""")
    page.locator("#loadNewBtn").tap()
    page.locator("#fileSelector").wait_for()
    assert page.locator("#fileSelector nav a").count() == ARCHIVED
    if chromium:
        session = page.context.new_cdp_session(page)
        try:
            # Give pending animation callbacks a chance to release local variables.
            page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
            session.send("HeapProfiler.collectGarbage")
            retained = page.evaluate("""() => {
              const retained = oldBattle.filter(([, ref]) => ref.deref()).map(([k]) => k);
              delete window.oldBattle;
              return retained;
            }""")
            assert not retained, f"Still retaining the previous battle: {retained}"
        finally:
            session.detach()


def check(page, base, out, chromium):
    page.set_default_timeout(90000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text[:600]) if m.type == "error" else None)

    def draw(n=2):
        frame = page.evaluate("visualizer.scene.frameIndex")
        page.wait_for_function("n => visualizer.scene.frameIndex >= n", arg=frame + n)
        assert not errors, errors

    def tap(selector):
        page.locator(selector).first.tap()
        draw()

    def resize(w, h):
        page.set_viewport_size(dict(width=w, height=h))
        draw()

    def pause(t):
        page.wait_for_function("window.visualizer?.isInitialized && visualizer.animationId")
        page.evaluate("""t => {
          const v = visualizer;
          v.timeController.pause();
          v.updatePlayPauseButton();
          v.timeController.seek(t);
        }""", t)
        draw()

    def shot(name):
        if out:
            page.screenshot(path=out / (name + ".png"), scale="css")

    page.goto(base)
    page.wait_for_function("""() => {
      const images = [...document.querySelectorAll('#fileSelector nav img')];
      return images.length === %d && images.every(img => img.naturalWidth > 0);
    }""" % ARCHIVED)
    assert page.evaluate("!window.visualizer && !document.querySelector('.url-input-group').offsetWidth")
    shot("archive")
    page.locator('a[href*="demo=duel"]').tap()
    pause(35)
    # Phones start on the low tier at 1.25; the frame governor moves the
    # render scale between 0.6 of that and 2 (render/Quality.js).
    gfx = page.evaluate("[__gfx.mobile, __gfx.level, __gfx.renderer.getPixelRatio()]")
    assert gfx[0] and gfx[1] == "low" and 0.74 <= gfx[2] <= 2, gfx
    tap('.ship-contact[data-ship-id="alpha"] .contact-label')
    page.evaluate(CHECK_VIEW, "alpha")
    shot("tracking")

    def tap_hull():
        # Coordinates include the space taken by the header.
        x, y = page.evaluate("""() => {
          const s = visualizer.scene, box = s.canvas.getBoundingClientRect();
          const p = s.getShipPosition('alpha').project(s.camera);
          const x = box.left + (1 + p.x) * box.width / 2;
          const y = box.top + (1 - p.y) * box.height / 2;
          if (document.elementFromPoint(x, y) !== s.canvas) throw Error('hull tap intercepted');
          return [x, y];
        }""")
        page.touchscreen.tap(x, y)
        draw()
        page.evaluate(CHECK_VIEW, "alpha")

    # The hull should be tappable without contact labels, including
    # when free camera leaves the same ship selected but untracked.
    tap("#focusFleet")
    page.evaluate("visualizer.toggleContacts()")
    draw()
    tap_hull()
    tap("#focusDetails")
    tap("#freeBtn")
    assert page.evaluate("visualizer.cameraController.mode === 'free'")
    tap_hull()
    page.evaluate("visualizer.toggleContacts()")
    tap("#playPauseBtn")
    page.wait_for_function("visualizer.timeController.currentTime >= 38")
    tap("#playPauseBtn")
    page.evaluate(CHECK_VIEW, "alpha")
    tap('[data-skip="10"]')
    page.evaluate(CHECK_VIEW, "alpha")
    if chromium:
        gestures(page)
        tap("#focusCenter")
        page.evaluate(CHECK_VIEW, "alpha")
    print("Archive, label and hull taps, and playback passed", flush=True)

    # Sample the first spinal discharge in the duel on both sides of a
    # seek. The barrel should glow even with the phone's bloom pass off.
    fire = page.evaluate("""visualizer.loader.events.find(e =>
        e.event_type === 'shot_fired' && e.ship_id === 'alpha' && e.data.weapon_slot === 'weapon_0'
    ).timestamp""")
    drive = "visualizer.scene.ships.get('alpha').userData.spinalCoils.drive"
    pause(fire - 0.17)
    page.evaluate(CHECK_VIEW, "alpha")
    charging = page.evaluate(f"{drive}.toArray()")
    assert charging[2] > 0 and charging[3] > 0
    assert page.evaluate("""visualizer.scene.ships.get('alpha').userData.gunTurrets.every(
        rig => rig.barrels.every(barrel => barrel.userData.coils.drive.lengthSq() === 0)
    )"""), "An idle turret lit up with the spinal gun"
    shot("charge")
    pause(fire + 0.55)
    assert page.evaluate(f"{drive}.lengthSq()") == 0
    pause(fire - 0.17)
    assert page.evaluate(f"{drive}.toArray()") == charging
    print("Coilgun charge, cooldown and rewind passed", flush=True)

    tap("#focusDetails")
    for w, h in [(320, 568), (568, 320), (844, 390), (430, 932), (1024, 768), (390, 844)]:
        resize(w, h)
        page.evaluate(CHECK_VIEW, "alpha")
    tap("#closeTelemetry")
    for panel in ("orders", "net", "view"):
        tap(f'#mobileNav [data-panel="{panel}"]')
        page.evaluate(CHECK_VIEW, "alpha")
    for mode in ("true", "cinematic", "auto"):
        tap("#scaleBtn")
        assert page.evaluate("visualizer.scene.scaleMode") == mode
        zoom = page.evaluate("""() => {const s = visualizer.scene;
          return s.camera.position.distanceTo(s.controls.target) / s.framingLength('alpha');}""")
        assert 0.7 < zoom < 4, (mode, zoom)
    tap("#gfxBtn")
    assert page.evaluate("__gfx.level === 'medium'")
    tap("#gfxBtn")
    assert page.evaluate("__gfx.level === 'high' && __gfx.renderer.getPixelRatio() <= 1.75")
    page.evaluate(CHECK_VIEW, "alpha")
    tap("#gfxBtn")
    tap("#hideHud")
    assert page.locator("#canvas").bounding_box()["height"] == 844
    tap("#restoreHud")
    page.evaluate(CHECK_VIEW, "alpha")
    if chromium:
        recover_graphics(page)
        draw()
        page.evaluate(CHECK_VIEW, "alpha")
    tap("#focusFleet")
    tap('#mobileNav [data-panel="ships"]')
    tap('#betaShips li')
    page.evaluate(CHECK_VIEW, "beta")
    return_to_archive(page, chromium)
    print("Drawers, rotation, scale, graphics and return to archive passed", flush=True)

    page.goto(base + "?demo=fleet&director=0&ship=alpha_3&t=241")
    pause(241)
    page.evaluate(CHECK_VIEW, "alpha_3")
    pause(250)
    assert page.locator("#focusStatus").text_content() == "Destroyed"
    shot("detonation")
    tap("#focusCenter.rewind")
    assert page.evaluate("visualizer.timeController.currentTime < 244")
    page.evaluate(CHECK_VIEW, "alpha_3")
    assert page.locator("#focusStatus").text_content() != "Destroyed"
    # This recording logs alpha_3's destruction one tick before the first
    # destroyed frame. Both countdowns should follow the visible explosion.
    pause(241)
    page.evaluate(CHECK_VIEW, "alpha_3")

    def reactor_bay():
        return page.evaluate("""() => {
          const v = visualizer.scene.damageFX.views.get('alpha_3');
          const mesh = v.reactorVents, u = v.wear.uniforms;
          if (!mesh?.visible) return null;
          const z = v.group.userData.reactorPos.z;
          if (u.uReactorZ.value !== z) throw Error('heat away from core');
          for (let k = 0; k < mesh.count; k++) {
            const opening = mesh.instanceMatrix.array[16 * k + 14];
            if (Math.abs(opening - z) > u.uReach.value) throw Error('cold port');
          }
          return [u.uHeat.value, u.uReach.value / v.L, mesh.count];
        }""")

    mid = reactor_bay()
    assert mid and 0 < mid[1] < 0.15, mid
    feed = page.locator('#killFeed [data-ship-id="alpha_3"].dying .kill-status')
    assert feed.text_content().endswith("IN 7s")
    assert page.locator("#focusStatus").text_content().endswith("· 7s")
    shot("critical")
    pause(247.5)
    hot = reactor_bay()
    assert hot and all(b > a for a, b in zip(mid, hot)) and hot[1] <= 0.15, (mid, hot)
    assert feed.text_content().endswith("IN 1s")
    assert page.locator("#focusStatus").text_content().endswith("· 1s")
    pause(248.1)
    assert page.locator("#focusStatus").text_content() == "Destroyed"
    assert reactor_bay() is None
    exposure = "visualizer.scene.postfx.compositeMat.uniforms.uReactorFlash.value.z"
    assert page.evaluate(exposure) > 0.7   # 0.1 s in, past the 50 ms peak (reactorFlash)
    shot("ignition")
    pause(249.15)
    assert page.evaluate(exposure) == 0
    assert page.evaluate("""visualizer.scene.blasts.some(b =>
      b.spawnTime === 248 && b.fans?.visible && b.fans.geometry.instanceCount > 0)""")
    shot("ejecta")
    pause(241)
    page.evaluate(CHECK_VIEW, "alpha_3")
    assert reactor_bay() == mid
    pause(220)
    assert reactor_bay() is None
    print("Reactor heat, vent growth, flash, breakup, rewind and countdowns passed", flush=True)

    # The frigate Ward-2 is hit on the bow again and again. The first breach
    # opens the forward hull, a late one only releases what is left behind the seals.
    pause(156.8)
    page.evaluate("visualizer.selectShip('beta_5')")
    draw()

    def bow_flow():
        page.evaluate(CHECK_VIEW, "beta_5")
        return page.evaluate("""() => {
          const v = visualizer.scene.damageFX.views.get('beta_5');
          const mesh = v.vents;
          if (!mesh?.visible) return 0;
          const { aVent, aFlow } = mesh.geometry.attributes;
          for (let i = 0; i < mesh.count; i++) {
            if (aVent.getZ(i) === 0) return aFlow.getY(i);
          }
          return 0;
        }""")

    opening = bow_flow()
    assert opening > 0.25
    page.evaluate(CHECK_VENT_MOTION)
    shot("release")
    pause(158.5)
    assert 0 < bow_flow() < opening * 0.5
    pause(163)
    assert bow_flow() == 0
    pause(199.1)
    assert 0 < bow_flow() < opening * 0.1
    shot("depleted")
    pause(202)
    # On a short screen the stack of three notices would cover the stern.
    # Keep the ship's own alert in view and the other events within a swipe.
    for w, h in [(320, 568), (568, 320)]:
        resize(w, h)
        page.evaluate(CHECK_VIEW, "beta_5")
        assert page.locator("#killFeed").evaluate("""feed => {
          const first = feed.firstElementChild;
          return first.dataset.shipId === 'beta_5' && feed.children.length === 3 &&
            feed.scrollWidth > feed.clientWidth && feed.offsetHeight <= first.offsetHeight &&
            first.getBoundingClientRect().left >= feed.getBoundingClientRect().left - 1;
        }"""), "Damage alerts should share one row with the newest first"
        shot(f"breach-{w}")
    resize(390, 844)
    pause(156.8)
    assert bow_flow() == opening
    pause(160.24)
    page.evaluate(CHECK_VIEW, "beta_5")
    assert page.evaluate("""() => {
      const { rcs, currentTime } = visualizer.scene;
      const jets = rcs.planners.get('beta_5').sampleJets(currentTime);
      return rcs.jets.visible && jets.slice(0, 5).filter(i => i > 0.1).length === 3;
    }"""), "Expected three open valves on Ward-2's first RCS pod"
    shot("rcs")
    return_to_archive(page, chromium)
    print("RCS valves, decompression, isolation and replay scrubbing passed", flush=True)

    page.goto(base + "?demo=burn&director=0&ship=alpha&t=148.35")
    pause(148.35)
    tap("#focusDetails")
    page.locator("#inspectHull").tap()
    assert page.locator(".compartment-count").text_content() == "13 lost · 4 damaged"
    assert page.locator(".hull-list button").first.get_attribute("class") == "destroyed"
    page.locator("#shipCutawayCanvas").tap()
    assert page.evaluate("!!visualizer.shipCutaway3D.pinnedModule")
    damaged = page.locator('.hull-list button[data-name="Forward Hull Section"]')
    if damaged.get_attribute("aria-pressed") == "false":
        damaged.tap()
    assert page.evaluate("visualizer.shipCutaway3D.pinnedModule") == "Forward Hull Section"
    assert page.evaluate("document.querySelector('.hull-impact').offsetHeight <= 45")
    shot("cutaway")
    page.locator('#hullInspector [data-mode="armor"]').tap()
    page.locator('#hullInspector [data-prev]').tap()
    page.wait_for_function("visualizer.hullInspector.lastState < 148.35")
    page.locator('#hullInspector [data-close]').tap()
    draw()
    page.evaluate(CHECK_VIEW, "alpha")
    print("Cutaway picking and impact navigation passed", flush=True)

    page.goto(base + "?demo=opus-sol&sequence=1&director=0")
    page.locator(".ds-switcher .beta").tap()
    page.locator(".ds-side.beta .ds-ship").first.tap()
    assert page.locator(".ds-side.beta .ds-dot.picked").count() == 1
    page.locator(".ds-dismiss").tap()
    page.wait_for_function("visualizer.approachView.open")
    page.evaluate("visualizer.approachView.pause(); visualizer.approachView.seek(350)")
    shot("approach")
    # Select before the first frame of the battle is available.
    page.evaluate("""() => {
      visualizer.approachView.enterBattle();
      visualizer.selectShip('alpha_1');
    }""")
    pause(430)
    page.evaluate(CHECK_VIEW, "alpha_1")
    tap("#focusFleet")
    shot("fleet")
    tap(".group-text")
    assert page.locator("#shipRegistry .in-group").count() > 1
    tap("#shipRegistry .in-group")
    page.evaluate(CHECK_VIEW, page.evaluate("visualizer.selectedShipId"))
    return_to_archive(page, chromium)
    assert not errors, errors
    print("Draft, approach, 14-ship fleet and grouped contacts passed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", choices=("chromium", "webkit"), default="chromium")
    parser.add_argument("--offline", action="store_true", help="Open the single HTML file and block network requests")
    parser.add_argument("--webgl1", action="store_true", help="Test WebGL 1 without HDR or depth textures")
    parser.add_argument("--out", type=Path, help="Optional directory for screenshots")
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
    chromium = args.browser == "chromium"
    with archive(args.offline) as base, sync_playwright() as pw:
        browser = getattr(pw, args.browser).launch(headless=True, args=CHROME_ARGS if chromium else [])
        try:
            page = browser.new_page(viewport=dict(width=390, height=844),
                                    device_scale_factor=3, has_touch=True, is_mobile=True)
            network = []
            if args.offline:
                # WebKit's offline toggle can also block file: navigation.
                def block(route):
                    network.append(route.request.url[:120])
                    route.abort()

                page.route(re.compile(r"^https?://"), block)
                if chromium:
                    page.context.set_offline(True)
            if args.webgl1:
                page.add_init_script("""{
                  const canvas = HTMLCanvasElement.prototype, get = canvas.getContext;
                  canvas.getContext = function(type, ...rest) {
                    if (type === 'webgl2') return null;
                    return get.call(this, type, ...rest);
                  };
                  const gl = WebGLRenderingContext.prototype, extension = gl.getExtension;
                  gl.getExtension = function(name) {
                    if (['EXT_color_buffer_half_float', 'WEBGL_depth_texture',
                         'EXT_color_buffer_float', 'OES_texture_half_float_linear'].includes(name)) return null;
                    return extension.call(this, name);
                  };
                }""")
            check(page, base, args.out, chromium)
            assert not network, f"Unexpected network requests: {network}"
        finally:
            browser.close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Regenerate the viewer's ship atlas and archive stills with Playwright.

Run from the repo root after installing the visualizer packages and Chromium.
Only references the public demo keys in ReplayGallery.js.
"""

import argparse
import base64
from pathlib import Path

from playwright.sync_api import sync_playwright

from viewer_snapshot import CHROME_ARGS, VIS_DIR, start_vite, stop_vite

# Battle seconds, subject, azimuth and elevation (radians), camera distance
# in hull lengths, vertical field of view, and horizontal framing offset.
# A torpedo is seen from its own axes: azimuth from its side toward its nose.
SHOTS = {
    "opus-sol": (613.6, "alpha_1", -0.47, 0.35, 1.81, 30, -0.30),
    "sonnet-qwen": (681, "relay", -0.26, 0.25, 1.26, 36, 0),
    "sonnet-gemini": (428, "beta_2", -0.9, 0.22, 1.3, 40, 0),
    "opus-neon": (392, "beta_2", 0.7, 0.2, 1.25, 40, 0),
    "attack": (91.3, "beta_1", -0.8, 0.2, 1.2, 40, 0),
    "fleet": (146.1, "alpha_3", 0.57, 0.14, 1.05, 40, 0),
    "strike": (120.5, "beta", 0.9, 0.25, 1.1, 40, 0),
    "lasers": (69.6, "torp_alpha_1_0003", 0.5, 0.3, 1.45, 40, 0),
    "duel": (12, "alpha", -0.54, 0.27, 1.28, 40, 0),
    "launch": (33.6, "alpha", 0.64, 0.24, 1.54, 40, 0),
    "burn": (57.28, None, 0, 0, 0, 0, 0),  # use the viewer's burn camera
}

STILL = """
async ([hero, [time, id, az, el, distance, fov, offset]]) => {
  const v = window.visualizer, s = v.scene, c = s.camera;
  v.timeController.pause();
  v.slowFrameOk = s.wallClockFromBattleTime = true;
  v.timeController.seek(time);
  const frames = async () => {
    const n = s.frameIndex;
    while (s.frameIndex < n + 2) await new Promise(requestAnimationFrame);
  };
  await frames();
  if (id?.startsWith('torp_')) {
    const p = s.weapons, track = p.timeline.torpedoes.get(id), at = track.position.clone();
    const nose = at.clone(), up = at.clone().set(0, 1, 0);
    p.timeline.sample(track, p.time, p.probe);
    p.noseAt(track, p.time, p.probe, nose);
    const side = nose.clone().cross(up).normalize();
    up.crossVectors(side, nose);
    c.fov = fov;
    c.near = Math.min(c.near, 0.0002);
    c.updateProjectionMatrix();
    s.controls.minDistance = 0;
    s.controls.target.copy(at);
    c.position.copy(at).add(side.multiplyScalar(Math.cos(az) * Math.cos(el))
      .addScaledVector(nose, Math.sin(az) * Math.cos(el)).addScaledVector(up, Math.sin(el))
      .multiplyScalar(distance * 1.94 * p.torpK(track, p.time, at.clone())));
    s.controls.update();
    await frames();
  } else if (id) {
    const ship = s.ships.get(id);
    const focus = id === 'relay' ? s.relayGroup.position : ship.position;
    const length = ship ? s.framingLength(id) : 1.24;
    const dir = focus.clone().setFromSphericalCoords(1, Math.PI / 2 - el, az);
    const right = focus.clone().set(Math.cos(az), 0, -Math.sin(az));
    c.fov = fov;
    c.updateProjectionMatrix();
    s.controls.target.copy(focus).addScaledVector(right, offset * length);
    c.position.copy(s.controls.target).addScaledVector(dir, distance * length);
    s.controls.update();
    await frames();
  }
  s.postfx.flash = 0;
  s.render();
  const out = document.createElement('canvas'), ctx = out.getContext('2d');
  out.width = hero ? 1800 : 400;
  out.height = Math.round(out.width * s.canvas.height / s.canvas.width);
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(s.canvas, 0, 0, out.width, out.height);
  return out.toDataURL('image/webp', hero ? 0.91 : 0.89);
}
"""


def render(browser, port, only=None):
    base = f"http://127.0.0.1:{port}/"
    pictures = {}
    if not only:
        page = browser.new_page()
        page.goto(base)
        pictures["ships.webp"] = page.evaluate(
            "async () => (await import('/scripts/ship_portraits.mjs')).renderPortraits()")
        page.close()
    for demo, pose in SHOTS.items():
        if only and demo not in only:
            continue
        hero = demo == "opus-sol"
        page = browser.new_page(viewport=dict(width=1800, height=850) if hero else dict(width=880, height=530))
        burn = "&burn=terminal&burnFrame=body" if demo == "burn" else ""
        page.goto(f"{base}?demo={demo}&gfx=high&hud=0&director=0&t={pose[0]}{burn}")
        page.wait_for_function("window.visualizer?.isInitialized && visualizer.animationId", timeout=120000)
        pictures[f"replays/{demo}.webp"] = page.evaluate(STILL, [hero, pose])
        page.close()
        print("Rendered", demo, flush=True)
    return pictures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=VIS_DIR / "assets")
    parser.add_argument("--port", type=int, default=5173)
    parser.add_argument("--only", nargs="+", metavar="DEMO", help="just these archive stills")
    args = parser.parse_args()
    proc = start_vite(args.port)
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=CHROME_ARGS)
            pictures = render(browser, args.port, args.only)
            browser.close()
        # Save only after the last capture so a Vite reload can't interrupt a draw.
        (args.out / "replays").mkdir(parents=True, exist_ok=True)
        for name, uri in pictures.items():
            if not uri.startswith("data:image/webp;base64,"):
                raise RuntimeError(f"No WebP output for {name}")
            (args.out / name).write_bytes(base64.b64decode(uri.split(",")[1]))
    finally:
        if proc:
            stop_vite(proc)


if __name__ == "__main__":
    main()

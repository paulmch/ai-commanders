#!/usr/bin/env python3
"""Re-shoot the README pictures and clips from the 3D replay viewer.

SHOTS and CLIPS below are the only description of the README media: recording,
battle time, camera. Every frame is a plain capture of the running viewer;
nothing is painted in or retouched. Stills are saved as WebP, clips as MP4
(24 fps) and, for the ones embedded in the README, as an animated WebP.

    uv run python scripts/render_readme_media.py --out docs/images/readme
    uv run python scripts/render_readme_media.py --out /tmp/try hero clip-launch

Uses the real GPU (Xvfb, like viewer_snapshot.py --gpu); --software falls back
to SwiftShader, which needs minutes per clip second. Recordings are read from
visualizer/public/recordings/ (docs/images/readme/README.md says where each
one comes from). Give names to render only those.

A camera is a dict: `focus` a ship, then either `off` (camera offset in the
hull's own frame: port, dorsal, bow, in hull lengths) or `az`/`el`/`dist`
(world frame), with `aim` the point looked at, in the hull frame; `level` puts the hull's
dorsal side up in the picture. Or an
explicit `camera`/`target` in km, or `torpedo` with `off`/`ahead` in lengths of
that round (readmeTorpedo in capture-helpers.js). `fov` is the vertical field of view.
"""

import argparse
import math
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from viewer_snapshot import (  # noqa: E402
    ROOT, ViewerSession, page_url_for, port_open, start_vite, stop_vite)

HELPERS = (ROOT / "docs/images/readme/capture-helpers.js").read_text()
CINE = "scale=cinematic"           # every hull about 60 times oversize
FLEET = "showcase_fleet_battle_20261222.json.gz"     # the fleet demo until December 25, with OCS Sovereign
# the bundled demos, read from data/recordings/ (a staged copy can be an outdated one)
DUEL = "?demo=duel"
LAUNCH = "?demo=launch"
BURN = "?demo=burn"
RELAY_QWEN = "sonnet_vs_qwen_relay.json.gz"
RELAY_NEON = "opus_vs_neon_relay.json.gz"
HAIKU = "sonnet55_vs_haiku55_300pt_live.json.gz"
PHONE = dict(hud=True, size=(390, 844), scale=2, gfx="low", mobile=True)
HUD = dict(hud=True, size=(1360, 765), scale=1.5)


def shot(rec, t, cam=None, *, hud=False, query="", js="", size=(1600, 900), scale=1.0,
         clip=None, gfx="high", mobile=False, quality=88):
    return dict(rec=rec, t=t, cam=cam, hud=hud, query=query, js=js, size=size, scale=scale,
                clip=clip, gfx=gfx, mobile=mobile, quality=quality)


def part(rec, t0, t1, cams, *, slow=1.0, query="", js="", ref=None, preroll=3.0):
    """A stretch of battle time. `slow` is film seconds per battle second, or a list of
    (battle time, slow) stops. `cams` is one camera or [(battle time, camera), ...]; the hull
    frame of `off`/`aim` is frozen at battle time `ref`, so a tumbling ship tumbles on screen."""
    return dict(rec=rec, t0=t0, t1=t1, cams=cams if isinstance(cams, list) else [(t0, cams)],
                slow=slow, query=query, js=js, ref=ref, preroll=preroll)


def clip(*parts, size=(1280, 720), loop=0, hud=False, gfx="high", mobile=False, scale=1.0, crf=21):
    """`loop`: width of the animated WebP for the README (0: MP4 only)."""
    return dict(parts=parts, size=size, loop=loop, hud=hud, gfx=gfx, mobile=mobile, scale=scale, crf=crf)


SOVEREIGN = dict(focus="beta_1")
SHOTS = {
    # --- ships
    "hero": shot("p4c_vfix_showcase_s0.json", 96.5, js="readmePlanet('alpha_1', 3.7, 7.5, 5, 24)"),
    "hull-lineup": shot("rcs_showroom.json", 5, query=CINE, js="readmeLineup()"),
    "drives": shot("p4c_vfix_showcase_s0.json", 96.5,
                   dict(focus="alpha_1", off=[-0.75, 0.35, 0.05], aim=[0, 0, -0.6], fov=40)),
    "relay-station": shot("det_orbital_approach.json.gz", 650, js="readmeRelay()"),
    "rcs-jets": shot(FLEET, 88.12, dict(focus="alpha_1", off=[0.95, 0.48, 0.82], fov=29)),
    # --- weapons
    "torpedo-salvo": shot("p4c_vfix_showcase_s7.json", 285.5, dict(
        camera=[18.5, 13.5, 50], target=[1, -0.5, -6]), query=CINE),
    "siege-coiler": shot(RELAY_QWEN, 420.15, js="readmePlanet('beta_1', 3.3, 6.5, 3, 24, -0.12)"),
    "launch-cells": shot(LAUNCH, 30.35, dict(focus="alpha", off=[0.22, 0.3, 0.12], aim=[0.02, 0.22, 0.23], fov=40)),
    "launch-separation": shot(LAUNCH, 33.05, dict(torpedo="torp_alpha_0001", off=[1.7, 0.6, 0.9])),
    "launch-ignition": shot(LAUNCH, 35.12, dict(torpedo="torp_alpha_0001", off=[2.2, 0.8, -1.4], ahead=-0.4)),
    "terminal-burn": shot(BURN, 20.28, query="burn=terminal", size=(1360, 768)),
    # --- damage
    "impact-physics-hull": shot(FLEET, 154, {**SOVEREIGN, "off": [-0.65, 0.18, 0.48], "aim": [0, 0, 0.32], "fov": 24}),
    "damage-hulk": shot(FLEET, 170.2, {**SOVEREIGN, "off": [-1.27, 0.45, -0.66], "aim": [0, 0, -0.045], "fov": 26}),
    "reactor-breach": shot(FLEET, 172.5, {**SOVEREIGN, "dist": 160}),
    "damage-bow": shot(RELAY_NEON, 384, dict(focus="beta_2", off=[0.29, 0.109, 0.254], aim=[0.05, 0, 0.3], level=True)),
    "damage-breach": shot(RELAY_NEON, 384, dict(focus="beta_2", off=[0.105, 0.127, 0.042], aim=[0.05, 0.13, 0.1], level=True)),
    "damage-decks": shot(RELAY_NEON, 412.5, js="readmeWreck('beta_2', 0, 0, 1.4, 0.6, 0.3)"),
    "damage-drive": shot(HAIKU, 405.5, dict(focus="beta_4", off=[0.42, 0.22, -0.6], aim=[0, 0, -0.62], fov=38, level=True)),
    "damage-radiator": shot(DUEL, 164, js="readmeWing('beta', 1, 2.1, 0.55, 0.9)"),
    "damage-cookoff": shot("p5_sonnet55_vs_sonnet5_c.json", 451.9, js="readmeNear('beta_1', -1.1, 0.3, 0.8, 0.2)"),
    "blast-shell": shot("p5_damage_demo.json", 151.82, dict(focus="beta_5", az=30, el=18, dist=5.5), query=CINE),
    "plume-wash": shot("p5_plume_demo.json", 62, js="readmeNear('alpha_1', -1.1, 0.5, 1.5, -14)"),
    # --- the HUD
    "fleet-battle": shot("sonnet5_vs_dsv41flash_150pt_20260926.json", 151, query=CINE, **HUD,
                         js="readmeNet(); window.visualizer.showFleetView(); window.visualizer.trackHud.setLegend(false)"),
    "fittings-hud": shot("p5_damage_demo.json", 181.6, dict(focus="beta_2", az=30, el=18, dist=5),
                         query="ship=beta_2&" + CINE, **HUD),
    "command-net": shot("p4_new_flash_mirror_150pt.json", 216, dict(focus="beta_2", az=165, el=12, dist=2.6),
                        hud=True, query=CINE, size=(1200, 660), scale=2, clip=(392, 117, 800, 450),
                        js="readmeNet(); readmeCommsTo('Lancer-2')"),
    "intent-consequence": shot("intent_qwen_gptoss.json.gz", 184.8, dict(focus="beta_1", az=35, el=18, dist=2),
                               query="ship=alpha_2&decisions=1&decision=e152&t=184.8&" + CINE, **HUD,
                               js="window.visualizer.deselectShip(); readmeDecisionTo('03')"),
    "hull-inspection": shot(BURN, 148.35, query="ship=alpha&t=148.35&inspect=1", **HUD,
                            js="readmeCompartment('Command Bridge')"),
    "orbital-approach-view": shot("opus_vs_sol_relay.json.gz", 0, query="approach=1", **HUD, js="document.activeElement?.blur()"),
    # --- a phone
    "phone-tracking": shot("?demo=fleet", 241.0, query="ship=alpha_3&t=241", **PHONE),
    "phone-detonation": shot("?demo=fleet", 248.4, query="ship=alpha_3&t=241", **PHONE),
    "phone-inspector": shot("?demo=burn", 148.35, query="ship=alpha&t=148.35&inspect=1", **PHONE,
                            js="readmeCompartment('Forward Hull Section')"),
}

# Live mode: the Sonnet 5 vs DeepSeek recording served by scripts/fake_live_server.py
LIVE_REC = "sonnet5_vs_dsv41flash_150pt_20260926.json"
LIVE = ("draft-splash", "live-deliberation")

CLIPS = {
    # the automatic director: a destroyer goes, then the battleship beside it
    "clip-director": clip(part(FLEET, 165.9, 174.6, dict(director=True)), loop=720),
    # OCS Sovereign: the casing heats plate by plate, then the reactor goes at T+171
    "clip-reactor": clip(part(FLEET, 164.5, 176.0, [
        (164.5, {**SOVEREIGN, "off": [-1.2, 0.5, -0.4], "aim": [0, 0, -0.05], "fov": 30}),
        (170.3, {**SOVEREIGN, "off": [-0.95, 0.38, -0.72], "aim": [0, 0, -0.08], "fov": 30}),
        (171.25, {**SOVEREIGN, "off": [-88, 35, -67], "aim": [0, 0, 0], "fov": 38}),
        (176.0, {**SOVEREIGN, "off": [-100, 38, -92], "aim": [0, 0, 0], "fov": 38})],
        slow=[(170.6, 1.0), (170.9, 1.7), (172.2, 1.7), (172.8, 1.0)], ref=170.2), loop=720),
    # spinal coiler, heavy battery, siege coiler
    "clip-guns": clip(
        part(DUEL, 40.35, 41.75, [
            (40.35, dict(focus="alpha", off=[0.45, 0.2, 0.42], aim=[0, 0, 0.52], fov=34)),
            (41.75, dict(focus="alpha", off=[0.75, 0.25, 0.5], aim=[0, 0, 0.57], fov=38))], slow=2.6),
        part(FLEET, 81.4, 82.8, [
            (81.4, dict(focus="beta_1", off=[0.42, 0.34, 0.62], aim=[0, 0.06, 0.2], fov=34)),
            (82.8, dict(focus="beta_1", off=[0.3, 0.45, 0.62], aim=[0, 0.04, 0.22], fov=36))], slow=2.6),
        part(RELAY_QWEN, 419.3, 420.9, [
            (419.3, dict(focus="beta_1", off=[0.6, 0.25, 0.7], aim=[0, 0, 0.42], fov=40)),
            (420.9, dict(focus="beta_1", off=[0.85, 0.35, 0.75], aim=[0, 0, 0.46], fov=40))], slow=2.6), loop=720),
    # the hatch, the push-off, the turn on its own jets, the light-off
    "clip-launch": clip(
        part(LAUNCH, 29.6, 31.4, [
            (29.6, dict(focus="alpha", off=[0.26, 0.3, 0.14], aim=[0.03, 0.2, 0.22], fov=40)),
            (31.4, dict(focus="alpha", off=[0.55, 0.42, 0.3], aim=[0.05, 0.16, 0.2], fov=40))], slow=2.0),
        part(LAUNCH, 31.8, 36.2, [
            (31.8, dict(torpedo="torp_alpha_0001", off=[1.7, 0.6, 0.9], ahead=0.0, fov=38)),
            (34.0, dict(torpedo="torp_alpha_0001", off=[2.0, 0.7, 0.2], ahead=-0.1, fov=38)),
            (34.9, dict(torpedo="torp_alpha_0001", off=[2.2, 0.8, -0.9], ahead=-0.4, fov=38)),
            (36.2, dict(torpedo="torp_alpha_0001", off=[2.9, 1.0, -1.2], ahead=-1.1, fov=46))],
            slow=[(34.8, 1.0), (34.95, 2.2), (35.6, 2.2)]), loop=720),
    # a corvette stops its turn on plasma jets
    "clip-rcs": clip(part(FLEET, 87.0, 90.6, [
        (87.0, dict(focus="alpha_1", off=[1.0, 0.5, 0.8], fov=32)),
        (90.6, dict(focus="alpha_1", off=[0.75, 0.35, 0.95], fov=26))], slow=1.4), loop=720),
    # two torpedoes hit OCS Sovereign and the magazine behind the plate burns
    "clip-strike": clip(part(FLEET, 86.2, 89.4, [
        (86.2, {**SOVEREIGN, "off": [-0.9, 0.35, 1.0], "aim": [0, 0, 0.15], "fov": 40}),
        (89.4, {**SOVEREIGN, "off": [-1.2, 0.5, 0.9], "aim": [0, 0, 0.1], "fov": 40})], slow=2.0), loop=720),
    "clip-phone": clip(part("?demo=fleet", 241.0, 249.0, {}, query="ship=alpha_3&t=241"), **PHONE, crf=23),
}

PLACE = """
(o) => {
  const v = window.visualizer, s = v.scene, V = s.camera.position.constructor;
  if (!o.director) v.cameraController?.setDirector?.(false);
  if (o.fov) { s.camera.fov = o.fov; s.camera.updateProjectionMatrix(); }
  if (o.camera) {
    s.camera.position.set(...o.camera);
    s.controls.target.set(...(o.target || [0, 0, 0]));
  } else if (o.focus) {
    const ship = s.ships.get(o.focus), L = s.framingLength(o.focus);
    let centre = ship.position;
    if (!ship.visible) centre = (s.destructionEffects || []).find(e => e.shipId === o.focus)?.position || centre;
    const q = o.q ? ship.quaternion.clone().set(...o.q) : ship.quaternion;
    if (o.level) s.camera.up.set(0, 1, 0).applyQuaternion(q);
    const aim = new V(...(o.aim || [0, 0, 0])).multiplyScalar(L).applyQuaternion(q).add(centre);
    let off;
    if (o.off) off = new V(...o.off).multiplyScalar(L).applyQuaternion(q);
    else {
      const a = (o.az ?? 35) * Math.PI / 180, e = (o.el ?? 18) * Math.PI / 180;
      off = new V(Math.cos(e) * Math.sin(a), Math.sin(e), Math.cos(e) * Math.cos(a))
        .multiplyScalar(L * (o.dist || 3));
    }
    s.camera.position.copy(aim).add(off);
    s.controls.target.copy(aim);
  } else return;
  s.controls.update();
}
"""
QUATERNION = "id => window.visualizer.scene.ships.get(id).quaternion.toArray()"


def viewer_url(port: int, rec: str, gfx: str, director: bool, query: str) -> str:
    """`rec` is a staged recording, or '?demo=key' for a bundled demo with its gallery title."""
    url = page_url_for(port, rec, gfx, director, query or None)
    return url.replace(f"?recording=/recordings/{rec}", rec) if rec.startswith("?") else url


def open_viewer(pw, url: str, size, scale: float, gpu: bool, mobile: bool) -> ViewerSession:
    phone = dict(is_mobile=True, has_touch=True) if mobile else {}
    ses = ViewerSession(pw, url, *size, scale, 240.0, gpu, **phone)
    # turbulence follows the battle clock, not how long a frame took to draw
    ses.page.evaluate("window.visualizer.scene.wallClockFromBattleTime = true")
    return ses


def save_webp(png: Path, out: Path, quality: int) -> None:
    from PIL import Image
    with Image.open(png) as im:
        im.convert("RGB").save(out, "WEBP", quality=quality, method=6)


def slow_at(slow, t):
    if not isinstance(slow, list):
        return slow
    if t <= slow[0][0]:
        return slow[0][1]
    for (a, x), (b, y) in zip(slow, slow[1:]):
        if t < b:
            return x * (y / x) ** ((t - a) / (b - a))
    return slow[-1][1]


FPS = 24.0


def part_times(p: dict) -> list[float]:
    times, t = [], p["t0"]
    while t < p["t1"] - 1e-9:
        times.append(round(t, 5))
        t += 1 / FPS / slow_at(p["slow"], t)
    return times


def camera_at(cams: list, t: float) -> dict:
    """Eased mix of the two cameras around t; `az` turns, `dist` and `off` lengths scale."""
    if t <= cams[0][0]:
        return cams[0][1]
    for (a, x), (b, y) in zip(cams, cams[1:]):
        if t < b:
            u = (t - a) / (b - a)
            u = u * u * (3 - 2 * u)
            out = dict(x)
            for k, p in x.items():
                q = y.get(k, p)
                if isinstance(p, (int, float)):
                    out[k] = p * (q / p) ** u if k in ("dist", "fov") else p + (q - p) * u
                elif isinstance(p, (list, tuple)):
                    m = [i + (j - i) * u for i, j in zip(p, q)]
                    if k == "off":      # swing round the aim instead of cutting through the hull
                        lp, lq, lm = (math.dist((0, 0, 0), w) for w in (p, q, m))
                        m = [i * lp * (lq / lp) ** u / lm for i in m]
                    out[k] = m
            return out
    return cams[-1][1]


def place(ses: ViewerSession, cam: dict | None, q=None) -> None:
    if not cam:
        return
    if "torpedo" in cam:
        ses.page.evaluate("f => { const c = window.visualizer.scene.camera; c.fov = f; c.updateProjectionMatrix(); }",
                          cam.get("fov", 50))
        ses.page.evaluate(run_js(f"readmeTorpedo('{cam['torpedo']}', {list(cam['off'])}, {cam.get('ahead', 0)})"))
    elif "focus" in cam or "camera" in cam:
        ses.page.evaluate(PLACE, {**cam, "q": q})


def run_js(js: str) -> str:
    return f"(() => {{ {HELPERS}\n; {js}; }})()"


def render_shots(names: list[str], out: Path, tmp: Path, port: int, gpu: bool) -> None:
    from playwright.sync_api import sync_playwright
    s0 = SHOTS[names[0]]
    with sync_playwright() as pw:
        ses = open_viewer(pw, viewer_url(port, s0["rec"], s0["gfx"], False, s0["query"]),
                          s0["size"], s0["scale"], gpu, s0["mobile"])
        try:
            if not s0["hud"]:
                ses.hide_ui()
            for name in names:
                s = SHOTS[name]
                ses.clean_seek(s["t"])
                for _ in range(4):      # load what the view needs, then settle the drawn sizes
                    place(ses, s["cam"])
                    ses.wait_frames(2)
                    if s["js"]:
                        ses.page.evaluate(run_js(s["js"]))
                place(ses, s["cam"])
                ses.wait_frames(3)
                png = tmp / f"{name}.png"
                box = s["clip"] and dict(zip(("x", "y", "width", "height"), s["clip"]))
                ses.page.screenshot(path=str(png), clip=box or None, timeout=180_000)
                save_webp(png, out / f"{name}.webp", s["quality"])
                print(f"{name}.webp  {(out / f'{name}.webp').stat().st_size // 1024} KiB", flush=True)
            ses.print_errors()
        finally:
            ses.close()


def render_live(names: list[str], out: Path, tmp: Path, port: int, gpu: bool) -> None:
    """Both live pictures from one pass of the replayed battle: the draft splash once both fleets
    are committed, then the deliberation card at checkpoint 5."""
    from playwright.sync_api import sync_playwright
    server = subprocess.Popen(
        [sys.executable, str(ROOT / "scripts/fake_live_server.py"),
         str(ROOT / "visualizer/public/recordings" / LIVE_REC), "--port", str(port + 1000),
         "--speed", "12", "--draft-seconds", "10", "--pause-seconds", "7"],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(200):
            if port_open(port + 1000):
                break
            time.sleep(0.1)
        url = (f"http://127.0.0.1:{port}/?live=1&live_base=http://127.0.0.1:{port + 1000}/live"
               f"&gfx=high&decisions=1&director=0&{CINE}")
        with sync_playwright() as pw:
            ses = ViewerSession(pw, url, *HUD["size"], HUD["scale"], 240.0, gpu, wait=False)
            page = ses.page

            def save(name: str) -> None:
                png = tmp / f"{name}.png"
                page.screenshot(path=str(png), timeout=180_000)
                if name in names:
                    save_webp(png, out / f"{name}.webp", 88)
                    print(f"{name}.webp  {(out / f'{name}.webp').stat().st_size // 1024} KiB", flush=True)
            try:
                page.wait_for_function(
                    "window.visualizer?.draftSplash?.visible && visualizer.live?.started", timeout=120_000)
                page.wait_for_timeout(1500)
                save("draft-splash")
                page.evaluate("visualizer.dismissDraftSplash()")
                page.locator("#livePaceBtn").click()      # LIVE EDGE: the card only shows there
                page.wait_for_function(
                    "visualizer.live?.simTimeS >= 150 && !visualizer.deliberationCard.root.hidden", timeout=180_000)
                page.evaluate("visualizer.showFleetView(); visualizer.trackHud.setLegend(false)")
                page.wait_for_timeout(2500)
                save("live-deliberation")
            finally:
                ses.close()
    finally:
        server.terminate()
        server.wait()


def render_part(name: str, c: dict, i: int, p: dict, frames: Path, first: int, port: int, gpu: bool) -> None:
    from playwright.sync_api import sync_playwright
    director = p["cams"][0][1].get("director", False)
    with sync_playwright() as pw:
        ses = open_viewer(pw, viewer_url(port, p["rec"], c["gfx"], director, p["query"]),
                          c["size"], c["scale"], gpu, c["mobile"])
        try:
            if not c["hud"]:
                ses.hide_ui()
            q = None
            if "focus" in p["cams"][0][1]:
                ses.clean_seek(p["t0"] if p["ref"] is None else p["ref"])
                q = ses.page.evaluate(QUATERNION, p["cams"][0][1]["focus"])
            times = part_times(p)
            t = max(0.0, times[0] - p["preroll"])
            ses.clean_seek(t)
            while t < times[0] - 0.25:
                t += 0.25
                ses.seek(t)
            if p["js"]:
                ses.page.evaluate(run_js(p["js"]))
            for k, t in enumerate(times):
                cam = camera_at(p["cams"], t)
                place(ses, cam, q)
                ses.seek(t)
                place(ses, cam, q)
                ses.wait_frames(1)
                ses.page.screenshot(path=str(frames / f"f_{first + k:05d}.png"), timeout=180_000)
            print(f"{name} part {i + 1}: {len(times)} frames", flush=True)
            ses.print_errors()
        finally:
            ses.close()


def encode(name: str, c: dict, frames: Path, out: Path) -> None:
    ffmpeg = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-framerate", "24",
              "-i", str(frames / "f_%05d.png")]
    subprocess.run([*ffmpeg, "-c:v", "libx264", "-preset", "slow", "-crf", str(c["crf"]),
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out / f"{name}.mp4")], check=True)
    made = [f"{name}.mp4"]
    if c["loop"]:
        subprocess.run([*ffmpeg, "-vf", f"fps=12,scale={c['loop']}:-2:flags=lanczos", "-c:v", "libwebp_anim",
                        "-quality", "80", "-compression_level", "6", "-loop", "0", str(out / f"{name}.webp")],
                       check=True)
        made.append(f"{name}.webp")
    print("  ".join(f"{m} {(out / m).stat().st_size // 1024} KiB" for m in made), flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", help="pictures or clips to render (default: all)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--port", type=int, default=5290)
    p.add_argument("--jobs", type=int, default=3, help="browsers at a time")
    p.add_argument("--software", action="store_true", help="SwiftShader instead of the GPU")
    p.add_argument("--list", action="store_true", help="print the names and stop")
    args = p.parse_args()
    if args.list:
        print("\n".join([*SHOTS, *LIVE, *CLIPS]))
        return 0
    names = args.names or [*SHOTS, *LIVE, *CLIPS]
    unknown = [n for n in names if n not in [*SHOTS, *LIVE, *CLIPS]]
    if unknown:
        p.error(f"unknown: {', '.join(unknown)} (see --list)")
    args.out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="readme-media-"))
    # one browser per page set-up; stills of one recording share it
    pages: dict[tuple, list[str]] = {}
    for n in names:
        if n in SHOTS:
            s = SHOTS[n]
            pages.setdefault((s["rec"], s["query"], s["hud"], s["size"], s["scale"], s["gfx"], s["mobile"]),
                             []).append(n)
    vite = start_vite(args.port)
    failed = 0
    try:
        with ThreadPoolExecutor(args.jobs) as pool:
            jobs = [(", ".join(g), pool.submit(render_shots, g, args.out, tmp, args.port, not args.software))
                    for g in pages.values()]
            live = [n for n in names if n in LIVE]
            if live:
                jobs.append((", ".join(live), pool.submit(render_live, live, args.out, tmp, args.port,
                                                          not args.software)))
            clips = []
            for n in names:
                if n not in CLIPS:
                    continue
                c, frames, first, parts = CLIPS[n], tmp / n, 0, []
                frames.mkdir()
                for i, pt in enumerate(c["parts"]):
                    parts.append(pool.submit(render_part, n, c, i, pt, frames, first, args.port, not args.software))
                    first += len(part_times(pt))
                clips.append((n, c, frames, parts))
            for label, job in jobs:
                try:
                    job.result()
                except Exception as e:
                    failed += 1
                    print(f"FAILED {label}: {e}", flush=True)
            for n, c, frames, parts in clips:
                try:
                    for job in parts:
                        job.result()
                    encode(n, c, frames, args.out)
                except Exception as e:
                    failed += 1
                    print(f"FAILED {n}: {e}", flush=True)
    finally:
        if vite:
            stop_vite(vite)
        shutil.rmtree(tmp, ignore_errors=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Headless screenshots of the 3D replay viewer via Playwright.

Starts the Vite dev server in visualizer/ (or reuses one already listening
on the port), loads a recording from visualizer/public/recordings/, seeks
the timeline, frames the camera and writes PNGs. Used to verify rendering
changes without a GPU or a human at the keyboard - WSL2 llvmpipe is slow
but produces the same pixels a real GPU would.

Examples:
    # one frame, camera orbiting alpha_4 two hull-lengths out
    uv run python scripts/viewer_snapshot.py --recording fleet_heur.json \
        --time 140 --focus alpha_4 --dist 2.5 --out /tmp/a4.png

    # a destruction sequence: seek to 142.5, play in real time, grab a
    # frame every 0.8 s for 12 s
    uv run python scripts/viewer_snapshot.py --recording fleet_heur.json \
        --time 142.5 --focus alpha_4 --dist 4 --sequence 12 --every 0.8 \
        --out /tmp/kill_%02d.png

    # explicit camera
    uv run python scripts/viewer_snapshot.py --recording torpedo.json \
        --time 60 --camera -40,25,80 --target 0,0,0 --out /tmp/wide.png

    # the high tier on the real GPU (WSL2: the Windows GPU through Mesa d3d12)
    uv run python scripts/viewer_snapshot.py --recording showcase_fleet_battle.json.gz \
        --time 60 --focus beta_1 --gfx high --gpu --out /tmp/beauty.png

    # a 2x close crop of the HUD (CSS-pixel clip at device scale 2 -> 1600x900),
    # with extra viewer URL parameters
    uv run python scripts/viewer_snapshot.py --recording intent_qwen_gptoss.json.gz \
        --time 184.8 --query "decisions=1&decision=e152" --width 1200 --height 660 \
        --scale 2 --clip 392,117,800,450 --out /tmp/panel.png

Hull scale: the viewer draws hulls at their real size up close (scale=auto,
the default; --query scale=true|cinematic for the other modes, see the
README). --dist counts REAL hull lengths in auto and true, so a close-up is
a few hundred metres from the ship; --camera/--target are km either way.

Without --focus/--camera the shot keeps the viewer's default camera. The
viewer's auto director stays off unless --director is given (its shots are
a function of battle time, so a --director frame is reproducible).

The viewer exposes window.visualizer; camera framing is done with
page.evaluate so hidden ships (destroyed hulks) are framed from their
destruction effect instead.
"""

import argparse
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
VIS_DIR = ROOT / "visualizer"

CHROME_ARGS = [
    # llvmpipe on WSL2: without --ignore-gpu-blocklist THREE fails with
    # "Could not create a WebGL context"
    "--use-gl=angle",
    "--use-angle=swiftshader",
    "--enable-webgl",
    "--ignore-gpu-blocklist",
    "--enable-unsafe-swiftshader",
    "--disable-gpu-sandbox",
]

# A real GPU: headless Chromium always falls back to SwiftShader here, so run
# a normal window on a private virtual display. On WSL2 the Direct3D 12 Mesa
# driver reaches the Windows GPU (10-100x faster frames, high tier usable).
GPU_ARGS = [
    "--use-gl=angle",
    "--use-angle=gl",
    "--ignore-gpu-blocklist",
    "--enable-gpu",
    "--disable-gpu-sandbox",
    "--ozone-platform=x11",
    "--disable-gpu-vsync",
    "--disable-frame-rate-limit",
]


_XVFB_LOCK = threading.Lock()


def start_xvfb() -> tuple[subprocess.Popen, str]:
    """A private X display on a free number.

    (`-displayfd` would pick one, but it insists on the /tmp/.X11-unix
    socket, which WSLg owns; a named display falls back to the abstract one.)
    """
    with _XVFB_LOCK:   # two threads must not settle on the same number
        return _start_xvfb()


def _start_xvfb() -> tuple[subprocess.Popen, str]:
    for number in range(90, 130):
        if Path(f"/tmp/.X{number}-lock").exists():
            continue
        proc = subprocess.Popen(
            ["Xvfb", f":{number}", "-screen", "0", "2560x1600x24", "-nolisten", "tcp"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        path = f"/tmp/.X11-unix/X{number}"
        while proc.poll() is None:
            for address in ("\0" + path, path):
                with socket.socket(socket.AF_UNIX) as s:
                    try:
                        s.connect(address)
                        return proc, f":{number}"
                    except OSError:
                        pass
            time.sleep(0.05)
    raise RuntimeError("Xvfb did not start (install xvfb, or drop --gpu)")


def gpu_env(display: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != "WAYLAND_DISPLAY"}
    env["DISPLAY"] = display
    if Path("/usr/lib/wsl/lib").is_dir():
        env.setdefault("GALLIUM_DRIVER", "d3d12")
        env.setdefault("MESA_LOADER_DRIVER_OVERRIDE", "d3d12")
        env["LD_LIBRARY_PATH"] = "/usr/lib/wsl/lib:" + env.get("LD_LIBRARY_PATH", "")
    return env


FRAME_JS = """
({ focus, dist, az, el, camera, target, director }) => {
  const v = window.visualizer;
  const s = v.scene;
  // --director with no framing given: the auto director keeps the camera
  if (director && !focus && !camera) return null;
  // The harness places the camera itself: keep the auto director out of it
  v.cameraController?.setDirector?.(false);
  const T = s.THREE || null;
  let center = null, L = 8;
  if (focus) {
    const ship = s.ships.get(focus);
    if (ship) {
      // hull length the shot is framed in: the real length in the auto and
      // true scale modes, the kit length in cinematic (static per mode, so
      // --dist does not depend on where the camera was before)
      L = s.framingLength?.(focus) || ship.userData.size?.length || 8;
      center = ship.position.clone();
      if (!ship.visible) {
        const eff = (s.destructionEffects || []).find(e => e.shipId === focus);
        if (eff) center = eff.position.clone();
      }
    }
  }
  const cam = s.camera;
  const ctl = s.controls;
  if (camera) {
    cam.position.set(camera[0], camera[1], camera[2]);
    ctl.target.set(target[0], target[1], target[2]);
  } else if (center) {
    const r = L * dist;
    const azr = az * Math.PI / 180, elr = el * Math.PI / 180;
    cam.position.set(
      center.x + r * Math.cos(elr) * Math.sin(azr),
      center.y + r * Math.sin(elr),
      center.z + r * Math.cos(elr) * Math.cos(azr));
    ctl.target.copy(center);
  }
  ctl.update();
  return center ? [center.x, center.y, center.z, L] : null;
}
"""


def port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def start_vite(port: int) -> subprocess.Popen | None:
    if port_open(port):
        return None
    proc = subprocess.Popen(
        ["npx", "vite", "--port", str(port), "--strictPort", "--host", "127.0.0.1"],
        cwd=VIS_DIR, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        env={**os.environ, "BROWSER": "none"},  # vite.config.js opens a tab for people, not for us
        start_new_session=True,  # own process group: stop npx AND its vite child
    )
    for _ in range(100):
        if port_open(port):
            return proc
        time.sleep(0.1)
    stop_vite(proc)
    raise RuntimeError("vite did not start")


def stop_vite(proc: subprocess.Popen) -> None:
    """Terminate npx and the node/vite child it spawned (killing only npx
    orphaned vite, which kept serving on the port)."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def page_url_for(port: int, recording: str, gfx: str | None = None,
                 director: bool = False, query: str | None = None) -> str:
    """Viewer URL for a recording file name (under public/recordings) or a full URL.
    The auto director is off (?director=0) unless asked for: shots must not
    depend on how far it had eased the camera by the time the page loaded.
    `query` appends extra viewer parameters (e.g. "decisions=1&decision=e152")."""
    url = recording if "://" in recording else f"/recordings/{recording}"
    page_url = f"http://127.0.0.1:{port}/?recording={url}"
    if gfx:
        page_url += f"&gfx={gfx}"
    if not director:
        page_url += "&director=0"
    if query:
        page_url += "&" + query.lstrip("?&")
    return page_url


def parse_vec(s: str | None):
    if not s:
        return None
    return [float(x) for x in s.split(",")]


def parse_clip(s: str | None):
    """'x,y,w,h' in CSS pixels -> Playwright screenshot clip (None = full page)."""
    if not s:
        return None
    x, y, w, h = (float(v) for v in s.split(","))
    if w <= 0 or h <= 0:
        raise ValueError("--clip width and height must be positive")
    return {"x": x, "y": y, "width": w, "height": h}


class ViewerSession:
    """A headless viewer page on a recording, paused and ready to seek.

    Shared by this script and scripts/viewer_clip.py so both drive Chrome
    the same way (flags, load wait, stalled-tab opt-out, paused stepping).
    """

    def __init__(self, pw, page_url: str, width: int, height: int, scale: float = 1.0,
                 init_timeout_s: float = 120.0, gpu: bool = False, wait: bool = True, **context):
        """`context`: more Playwright page options (is_mobile, has_touch, ...). `wait=False`
        returns as soon as the page is open (live mode has no battle to pause yet)."""
        self.xvfb = None
        if gpu:
            self.xvfb, display = start_xvfb()
            try:
                self.browser = pw.chromium.launch(channel="chromium", headless=False,
                                                  args=GPU_ARGS, env=gpu_env(display))
            except Exception:
                self.xvfb.terminate()
                raise
        else:
            self.browser = pw.chromium.launch(headless=True, args=CHROME_ARGS)
        self.page = self.browser.new_page(viewport={"width": width, "height": height},
                                          device_scale_factor=scale, **context)
        self.errors: list[str] = []
        self.page.on("console", lambda m: self.errors.append(m.text)
                     if m.type in ("error", "warning") else None)
        self.page.on("pageerror", lambda e: self.errors.append(str(e)))
        self.page.goto(page_url, wait_until="domcontentloaded")
        if not wait:
            return
        try:
            self.page.wait_for_function("window.visualizer && window.visualizer.isInitialized",
                                        timeout=init_timeout_s * 1000)
        except Exception:
            self.print_errors()   # a page error, or just a loaded machine
            self.close()
            raise
        # Step even a very slow software renderer without idle throttling.
        self.page.evaluate("window.visualizer.slowFrameOk = true")
        self.pause()

    def pause(self) -> None:
        self.page.evaluate("window.visualizer.timeController.pause()")

    def wait_frames(self, n: int, timeout_s: float = 180.0) -> None:
        page = self.page
        start = page.evaluate("window.visualizer.scene.frameIndex")
        t0 = time.time()
        while page.evaluate("window.visualizer.scene.frameIndex") < start + n:
            if time.time() - t0 > timeout_s:
                raise RuntimeError("renderer stalled")
            page.wait_for_timeout(50)

    def hide_ui(self) -> None:
        self.page.add_style_tag(content="#app > *:not(canvas){display:none !important}")
        # Also hide 3D tactical overlays (predicted trajectory lines & targeting/engagement
        # rays) so clean no-HUD captures show pure hulls, plumes, and ordnance.
        self.page.evaluate("""() => {
            const v = window.visualizer;
            v?.setCleanView?.(true);
            v?.trackControl?.set?.('off');
            if (v?.contacts) v.contacts.enabled = false;
            if (v?.scene?.weapons?.engagements) v.scene.weapons.engagements.enabled = false;
        }""")

    def seek(self, t: float) -> None:
        # A camera or replay control can resume playback between calls.
        # Pause and seek together to keep each capture on its requested tick.
        self.page.evaluate(
            "t => { const tc = window.visualizer.timeController; tc.pause(); tc.seek(t); }", t)
        self.wait_frames(1)

    def clean_seek(self, t: float) -> None:
        """Jump a little before the target so the first visible frame has
        interpolated state, then land on it."""
        self.seek(max(0.0, t - 0.05))
        self.seek(t)

    def battle_time(self) -> float:
        return self.page.evaluate("window.visualizer.timeController.currentTime")

    def print_errors(self) -> None:
        if self.errors:
            print("--- console errors/warnings ---")
            for e in self.errors[:20]:
                print(e[:300])

    def close(self) -> None:
        self.browser.close()
        if self.xvfb:
            self.xvfb.terminate()
            self.xvfb.wait()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recording", required=True,
                   help="file name under visualizer/public/recordings/, .json or .json.gz (or a full URL)")
    p.add_argument("--time", type=float, default=0.0, help="seek time in seconds")
    p.add_argument("--focus", help="ship id to frame")
    p.add_argument("--dist", type=float, default=3.0,
                   help="camera distance in hull lengths (the real 65-275 m hull in the default "
                        "scale mode; pass --query scale=cinematic for the old oversize hulls)")
    p.add_argument("--az", type=float, default=35.0, help="camera azimuth deg")
    p.add_argument("--el", type=float, default=18.0, help="camera elevation deg")
    p.add_argument("--camera", help="x,y,z camera position (km) - overrides --focus")
    p.add_argument("--target", default="0,0,0", help="x,y,z look-at (km) with --camera")
    p.add_argument("--follow", action="store_true",
                   help="re-frame the focus ship before every sequence frame")
    p.add_argument("--sequence", type=float, default=0.0,
                   help="play this many seconds of battle time after seeking")
    p.add_argument("--every", type=float, default=1.0, help="seconds between frames")
    p.add_argument("--speed", type=float, default=1.0, help="playback speed for --sequence")
    p.add_argument("--substep", type=float, default=0.5,
                   help="seek granularity (battle s) between sequence frames")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--port", type=int, default=5173)
    p.add_argument("--gfx", choices=["low", "medium", "high", "auto"],
                   help="graphics quality (default: viewer auto-detect; software GL -> low)")
    p.add_argument("--gpu", action="store_true",
                   help="render on the real GPU (a window on a private Xvfb display) instead of "
                        "software GL")
    p.add_argument("--init-timeout", type=float, default=120.0,
                   help="seconds to wait for the viewer to initialise (raise on a loaded "
                        "machine: software GL bakes the sky and compiles shaders at load)")
    p.add_argument("--hide-ui", action="store_true", help="hide the HUD panels")
    p.add_argument("--out", required=True,
                   help="output PNG; use %%02d for --sequence frames")
    p.add_argument("--eval", help="extra JS to run after framing (window.visualizer in scope)")
    p.add_argument("--query", help="extra viewer URL parameters, e.g. 'decisions=1&decision=e152'")
    p.add_argument("--scale", type=float, default=1.0,
                   help="device scale factor: output pixels = CSS size x scale (crisp HUD text)")
    p.add_argument("--clip", help="x,y,w,h region in CSS pixels to keep (default: whole viewport)")
    p.add_argument("--director", action="store_true",
                   help="keep the viewer's auto director flying the camera when no --focus/"
                        "--camera is given (its shot at time t is a function of t)")
    args = p.parse_args()

    clip = parse_clip(args.clip)
    vite = start_vite(args.port)
    page_url = page_url_for(args.port, args.recording, args.gfx, args.director, args.query)

    try:
        with sync_playwright() as pw:
            session = ViewerSession(pw, page_url, args.width, args.height, args.scale,
                                    init_timeout_s=args.init_timeout, gpu=args.gpu)
            page = session.page
            wait_frames = session.wait_frames
            seek = session.seek
            if args.hide_ui:
                session.hide_ui()

            frame_opts = {
                "focus": args.focus, "dist": args.dist, "az": args.az, "el": args.el,
                "camera": parse_vec(args.camera), "target": parse_vec(args.target),
                "director": args.director,
            }

            def shoot(path: str) -> None:
                page.evaluate(FRAME_JS, frame_opts)
                if args.eval:
                    page.evaluate(args.eval)
                wait_frames(2)
                page.evaluate(FRAME_JS, frame_opts)
                wait_frames(2)
                page.screenshot(path=path, timeout=180_000, clip=clip)  # llvmpipe under load
                print("wrote", path)

            session.clean_seek(args.time)

            if args.sequence <= 0:
                shoot(args.out)
            else:
                # Deterministic stepping: stay paused and seek in small
                # sub-steps so event crossings spawn at their true times;
                # effects animate on battle time, not the wall clock.
                page.evaluate(FRAME_JS, frame_opts)
                if args.eval:
                    page.evaluate(args.eval)
                n = int(args.sequence / args.every) + 1
                sub = args.substep
                t = args.time
                for i in range(n):
                    target = args.time + i * args.every
                    while t < target - 1e-6:
                        t = min(target, t + sub)
                        seek(t)
                    if args.follow or i == 0:
                        page.evaluate(FRAME_JS, frame_opts)
                    wait_frames(2)
                    path = args.out % i if "%" in args.out else args.out
                    bt = session.battle_time()
                    page.screenshot(path=path, timeout=180_000, clip=clip)  # llvmpipe under load
                    print(f"wrote {path}  battle t={bt:.1f}")
            session.print_errors()
            session.close()
    finally:
        if vite:
            stop_vite(vite)
    return 0


if __name__ == "__main__":
    sys.exit(main())

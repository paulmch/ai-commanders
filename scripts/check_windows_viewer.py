#!/usr/bin/env python3
"""Does the built viewer open in Chrome on Windows, and without hanging the page?

    (cd visualizer && npm run build:pages)
    python scripts/check_windows_viewer.py [--demo duel --t 164] [--warp]

Chrome and Edge on Windows give every shader to Direct3D's compiler. It writes
out every function call and every loop over an array, so a shader that Linux,
macOS and phones compile in a moment can take it a minute, or fail there only,
and nothing in the Linux test run shows it. Run this after touching a big shader.

Needs Windows Python (standard library only) and Chrome. Started inside WSL it
hands itself over to python.exe. Chrome gets a profile of its own, deleted
afterwards, so the first visit really compiles everything; the second shows what
a returning visitor waits. --warp does without a graphics card (same compiler).
"""

import argparse
import base64
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGES = Path(__file__).resolve().parent.parent / "visualizer" / "dist-pages"
CHROME = [Path(os.environ.get(root, "C:/")) / "Google/Chrome/Application/chrome.exe"
          for root in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")]

# Every gap between two animation frames is time the page did not answer.
PROBE = """(() => { let last = performance.now(); window.__gaps = []; window.__status = new Set();
  const tick = () => { const now = performance.now(); if (now - last > 100) __gaps.push(Math.round(now - last)); last = now;
    const s = document.getElementById('loadingStatus')?.textContent; if (s) __status.add(s); requestAnimationFrame(tick); };
  requestAnimationFrame(tick); })()"""
READY = "!!(window.visualizer?.isInitialized && visualizer.scene?.frameIndex > 5)"


class Page:
    """Just enough of the DevTools protocol over a bare websocket."""

    def __init__(self, address):
        host, path = address[len("ws://"):].split("/", 1)
        name, port = host.split(":")
        self.socket = socket.create_connection((name, int(port)), timeout=180)
        key = base64.b64encode(os.urandom(16)).decode()
        self.socket.sendall((f"GET /{path} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                             f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        reply = b""
        while b"\r\n\r\n" not in reply:
            reply += self.socket.recv(1)
        self.count, self.events = 0, []

    def _read(self, n):
        data = b""
        while len(data) < n:
            chunk = self.socket.recv(n - len(data))
            if not chunk:
                raise EOFError("Chrome closed the connection")
            data += chunk
        return data

    def _message(self):
        text = b""
        while True:
            head = self._read(2)
            size = head[1] & 127
            if size > 125:
                size = struct.unpack(">H" if size == 126 else ">Q", self._read(2 if size == 126 else 8))[0]
            part = self._read(size)
            if head[0] & 15 < 2:
                text += part
                if head[0] & 128:
                    return json.loads(text)

    def call(self, method, **params):
        self.count += 1
        data, mask = json.dumps(dict(id=self.count, method=method, params=params)).encode(), os.urandom(4)
        size = bytes([128 | len(data)]) if len(data) < 126 else bytes([254]) + struct.pack(">H", len(data))
        self.socket.sendall(b"\x81" + size + mask + bytes(c ^ mask[i % 4] for i, c in enumerate(data)))
        while (message := self._message()).get("id") != self.count:
            self.events.append(message)
        return message.get("result", {})

    def js(self, expression):
        return self.call("Runtime.evaluate", expression=expression, returnByValue=True).get("result", {}).get("value")


def visit(page, url, limit):
    """Open the battle; seconds until it runs, and the freezes on the way (ms)."""
    page.socket.settimeout(limit)
    page.call("Page.navigate", url=url)
    start = time.time()
    while time.time() - start < limit:
        if page.js(READY):
            return time.time() - start, page.js("__gaps") or [], page.js("[...__status].slice(-1)[0]")
        time.sleep(0.1)
    return None, page.js("window.__gaps") or [], page.js("document.getElementById('loadingStatus')?.textContent")


def complaints(events):
    for event in events:
        params = event.get("params", {})
        if event.get("method") == "Runtime.exceptionThrown":
            yield params["exceptionDetails"].get("exception", {}).get("description", "exception")
        if event.get("method") == "Runtime.consoleAPICalled" and params["type"] == "error":
            yield " ".join(str(arg.get("value", "")) for arg in params["args"])
        if event.get("method") == "Log.entryAdded" and "GL_INVALID" in params["entry"]["text"]:
            yield params["entry"]["text"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo", default="duel")
    parser.add_argument("--t", type=float, default=164, help="battle time to open at (default: a torn radiator)")
    parser.add_argument("--gfx", default="high")
    parser.add_argument("--warp", action="store_true", help="Direct3D in software")
    parser.add_argument("--max-freeze", type=float, default=4, help="longest the page may stand still, seconds")
    parser.add_argument("--max-load", type=float, default=60, help="longest a first visit may take, seconds")
    args = parser.parse_args()
    if sys.platform != "win32":
        if not shutil.which("python.exe"):
            raise SystemExit("This check needs Windows: Direct3D compiles nothing here.")
        script = subprocess.check_output(["wslpath", "-w", __file__], text=True).strip()
        raise SystemExit(subprocess.call(["python.exe", script, *sys.argv[1:]], cwd="/mnt/c"))
    if not (PAGES / "index.html").is_file():
        raise SystemExit("Run npm run build:pages in visualizer first.")
    chrome = next((path for path in CHROME if path.is_file()), None)
    if not chrome:
        raise SystemExit("Chrome is not installed.")

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(PAGES)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/?demo={args.demo}&director=0&t={args.t:g}&gfx={args.gfx}"
    profile = Path(tempfile.mkdtemp(prefix="aic_viewer_"))
    browser = subprocess.Popen([str(chrome), "--headless=new", "--remote-debugging-port=0", f"--user-data-dir={profile}",
                                "--no-first-run", "--window-size=1600,900", "--mute-audio",
                                f"--use-angle={'d3d11-warp' if args.warp else 'd3d11'}", "about:blank"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    failures, page = [], None
    try:
        port_file = profile / "DevToolsActivePort"
        for _ in range(150):
            if port_file.is_file() and port_file.read_text().strip():
                break
            time.sleep(0.1)
        port = port_file.read_text().split()[0]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/json") as reply:
            page = Page(next(tab for tab in json.load(reply) if tab["type"] == "page")["webSocketDebuggerUrl"])
        for domain in ("Page", "Runtime", "Log"):
            page.call(domain + ".enable")
        page.call("Page.addScriptToEvaluateOnNewDocument", source=PROBE)
        for name in ("first", "second"):
            try:
                took, gaps, status = visit(page, url, args.max_load)
            except TimeoutError:
                failures.append(f"the page hangs: no answer for {args.max_load:g} s on the {name} visit")
                break
            worst = max(gaps, default=0) / 1000
            print(f"{name} visit: {'battle after %.1f s' % took if took else 'NOT RUNNING'}, longest freeze {worst:.1f} s"
                  f" ({(status or '').encode('ascii', 'replace').decode()})", flush=True)
            if took is None:
                failures.append(f"no battle within {args.max_load:g} s")
                break
            if worst > args.max_freeze:
                failures.append(f"the page stood still for {worst:.1f} s")
        else:
            if page.js("visualizer.scene.renderer.getContext().isContextLost()"):
                failures.append("the browser took the 3D context away")
        failures += [text[:400] for text in complaints(page.events)]
        page.socket.settimeout(5)
        page.call("Browser.close")
    except (TimeoutError, EOFError):
        pass   # (a hanging page does not close either: see below)
    finally:
        try:
            browser.wait(5)
        except subprocess.TimeoutExpired:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(browser.pid)], capture_output=True)
        server.shutdown()
        time.sleep(0.5)
        shutil.rmtree(profile, ignore_errors=True)
    for text in failures:
        print("FAILED:", text.encode("ascii", "replace").decode())
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()

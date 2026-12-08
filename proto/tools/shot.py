"""Capture a screenshot of the prototype after the page has really settled.

Chrome's ``--screenshot`` fires right after load, which is too early for the
WebSocket handshake and the ``?auto=`` demo sequence. This drives the page over
the DevTools protocol instead: navigate, wait, then grab the frame.

    python proto/tools/shot.py "http://127.0.0.1:8000/?auto=nihao%21" out.png
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from websockets.sync.client import connect

CHROME = Path(
    os.environ.get(
        "BORCIM_CHROME", r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    )
)


def capture(url: str, out: Path, wait: float = 6.0, width: int = 1600, height: int = 1000) -> None:
    profile = Path(tempfile.mkdtemp(prefix="borcim-shot-"))
    port = 9333
    proc = subprocess.Popen(
        [
            str(CHROME),
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--run-all-compositor-stages-before-draw",
            f"--window-size={width},{height}",
            f"--remote-debugging-port={port}",
            f"--user-data-dir={profile}",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        page = None
        for _ in range(200):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json", timeout=1) as resp:
                    targets = json.load(resp)
                page = next(t for t in targets if t.get("type") == "page")
                break
            except Exception:
                time.sleep(0.1)
        if page is None:
            raise RuntimeError("Chrome DevTools endpoint did not come up")

        with connect(page["webSocketDebuggerUrl"], max_size=64 * 1024 * 1024) as ws:
            seq = 0

            def call(method: str, **params):
                nonlocal seq
                seq += 1
                ws.send(json.dumps({"id": seq, "method": method, "params": params}))
                while True:
                    message = json.loads(ws.recv())
                    if message.get("id") == seq:
                        if "error" in message:
                            raise RuntimeError(message["error"])
                        return message.get("result", {})

            call("Page.enable")
            call("Page.navigate", url=url)
            time.sleep(wait)
            shot = call("Page.captureScreenshot", format="png")
            out.write_bytes(base64.b64decode(shot["data"]))
            print(out)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(profile, ignore_errors=True)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    capture(sys.argv[1], Path(sys.argv[2]))

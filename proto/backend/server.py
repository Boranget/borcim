"""FastAPI server for the bubble-keyboard prototype.

Run from the repository root:

    python proto/backend/server.py
    # http://127.0.0.1:8000

The frontend can either be the built Vite app in ``proto/frontend/dist`` or
the Vite dev server on :5173, which proxies ``/ws`` here.
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

BACKEND = Path(__file__).resolve().parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from engine import InputEngine
from phrases import CompletionStore
from pinyin_model import PinyinLetterModel
from rime_bridge import RimeBridge
from setup_user_proto import setup_user_proto

ROOT = BACKEND.parents[1]
DIST = BACKEND.parent / "frontend" / "dist"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # RIME loads a 40 MB n-gram model, so warm it up before the first client.
    await asyncio.to_thread(helpers)
    yield


app = FastAPI(title="Borcim bubble keyboard", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_bridge: RimeBridge | None = None
_model: PinyinLetterModel | None = None
_store: CompletionStore | None = None
_init_lock = threading.Lock()
METRICS = BACKEND.parent / "metrics.jsonl"


def _log_metric(record: dict) -> None:
    """Append one line per committed word; failures must never break input."""
    try:
        with METRICS.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


def helpers() -> tuple[RimeBridge, PinyinLetterModel, CompletionStore]:
    global _bridge, _model, _store
    with _init_lock:
        if _bridge is None:
            setup_user_proto()
            _bridge = RimeBridge()
        if _model is None:
            _model = PinyinLetterModel.from_dict()
        if _store is None:
            _store = CompletionStore()
    return _bridge, _model, _store


@app.get("/api/health")
def health() -> dict:
    ready = _bridge is not None
    return {
        "ok": True,
        "rime_initialized": ready,
        "has_grammar": (ROOT / "rime" / "data" / "zh-hans-t-essay-bgw-compact.gram").exists(),
        "has_predict": (ROOT / "rime" / "data" / "predict-official.db").exists(),
    }


@app.websocket("/ws")
async def websocket(ws: WebSocket) -> None:
    await ws.accept()
    bridge, model, store = helpers()
    sid = bridge.create_session()
    engine = InputEngine(bridge, sid, model, store=store)

    started = time.perf_counter()
    arrows = 0
    keys = 0
    commits = 0
    completions = 0
    total_arrows = 0
    total_keys = 0
    try:
        await ws.send_json(engine.snapshot())
        while True:
            msg = await ws.receive_json()
            kind = msg.get("type")
            if kind == "key":
                name = str(msg.get("key", ""))
                keys += 1
                total_keys += 1
                if name in {"up", "down", "left", "right"}:
                    arrows += 1
                    total_arrows += 1
                engine.key(name)
            elif kind == "click":
                keys += 1
                total_keys += 1
                engine.click(int(msg.get("cell", -1)))
            else:
                await ws.send_json({"error": f"unknown message: {kind}"})
                continue

            snapshot = engine.snapshot()
            event = snapshot.get("event")
            if event and event.get("kind") in {"commit", "complete"}:
                if event.get("kind") == "complete":
                    completions += 1
                else:
                    commits += 1
                _log_metric(
                    {
                        "ts": round(time.time(), 3),
                        "event": event.get("kind", ""),
                        "text": event.get("text", ""),
                        "arrows": arrows,
                        "keys": keys,
                        "commit": commits,
                        "completion": completions,
                        "total_arrows": total_arrows,
                        "total_keys": total_keys,
                        "elapsed_ms": round((time.perf_counter() - started) * 1000),
                    }
                )
                arrows = 0
                keys = 0
            await ws.send_json(snapshot)
    except WebSocketDisconnect:
        pass
    finally:
        bridge.destroy_session(sid)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    index_html = DIST / "index.html"
    if index_html.exists():
        return index_html.read_text(encoding="utf-8")
    return (
        "<!doctype html><meta charset=utf-8>"
        "<title>Borcim</title>"
        "<body style='font:16px system-ui;padding:2rem;background:#0b0f1a;color:#e8edf7'>"
        "<h1>Borcim bubble keyboard</h1>"
        "<p>Frontend build not found. Run <code>npm install &amp;&amp; npm run build</code> "
        "in <code>proto/frontend</code>, or use the Vite dev server.</p>"
        "</body>"
    )


if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")


if __name__ == "__main__":
    main()

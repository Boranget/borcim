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
import context_model
import llm

ROOT = BACKEND.parents[1]
DIST = BACKEND.parent / "frontend" / "dist"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # RIME loads a 40 MB n-gram model, so warm it up before the first client.
    await asyncio.to_thread(helpers)
    if llm.enabled():
        # Loading the ONNX model takes several seconds; do it beside the input
        # path so the first bubbles are already fast.
        threading.Thread(target=llm.shared_completer().load, daemon=True).start()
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
    context = context_model.shared()
    return {
        "ok": True,
        "rime_initialized": ready,
        "has_grammar": (ROOT / "rime" / "data" / "zh-hans-t-essay-bgw-compact.gram").exists(),
        "has_predict": (ROOT / "rime" / "data" / "predict-official.db").exists(),
        "context_ready": context.ready,
        "context_rows": len(context),
        "llm": "off"
        if not llm.enabled()
        else (
            "error"
            if llm.shared_completer().last_error
            else ("ready" if llm.shared_completer().ready else "loading")
        ),
        "llm_ms": round(llm.shared_completer().last_ms) if llm.enabled() else 0,
    }


@app.websocket("/ws")
async def websocket(ws: WebSocket) -> None:
    await ws.accept()
    bridge, model, store = helpers()
    sid = bridge.create_session()
    engine = InputEngine(bridge, sid, model, store=store)
    loop = asyncio.get_running_loop()
    out: asyncio.Queue[dict] = asyncio.Queue(maxsize=1)

    def push(snapshot: dict) -> None:
        """Latest state wins; never block the input loop on a slow socket."""
        if out.full():
            try:
                out.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            out.put_nowait(snapshot)
        except asyncio.QueueFull:
            pass

    async def pump() -> None:
        while True:
            await ws.send_json(await out.get())

    use_llm = llm.enabled() and ws.query_params.get("llm", "1") not in {
        "0",
        "false",
        "off",
    }
    last_context = ""
    ai: llm.AsyncCompleter | None = None
    if use_llm:

        def on_result(context: str, suggestions: list) -> None:
            def apply() -> None:
                before = engine.committed[: engine.cursor]
                after = engine.committed[engine.cursor :]
                if (
                    before != context
                    or after
                    or engine.preedit
                    or engine.mode != "chinese"
                    or engine.layer != "letters"
                ):
                    return
                engine.set_ai_suggestions(before, after, suggestions)
                push(engine.snapshot())

            loop.call_soon_threadsafe(apply)

        ai = llm.AsyncCompleter(llm.shared_completer(), on_result=on_result)

    def maybe_request() -> None:
        nonlocal last_context
        if ai is None:
            return
        before = engine.committed[: engine.cursor]
        after = engine.committed[engine.cursor :]
        if (
            after
            or engine.preedit
            or engine.mode != "chinese"
            or engine.layer != "letters"
            or len(before.strip()) < 2
        ):
            return
        if before == last_context:
            return
        last_context = before
        ai.request(before)

    started = time.perf_counter()
    arrows = 0
    keys = 0
    commits = 0
    completions = 0
    total_arrows = 0
    total_keys = 0
    pump_task = asyncio.create_task(pump())
    try:
        push(engine.snapshot())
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
                push({"error": f"unknown message: {kind}"})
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
            push(snapshot)
            maybe_request()
    except WebSocketDisconnect:
        pass
    finally:
        pump_task.cancel()
        if ai is not None:
            ai.stop()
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

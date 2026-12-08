"""The HTTP/WebSocket edge of the bubble keyboard.

Run from the repository root:

    python proto/server.py
    # http://127.0.0.1:8000

This file is an adapter, not a second engine.  It translates typed wire
messages into domain commands and puts the resulting projection on the wire.
The frontend may be the built Vite app in ``proto/frontend/dist`` or the Vite
dev server on :5173, which proxies ``/ws`` here.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

PROTO = Path(__file__).resolve().parent
if str(PROTO) not in sys.path:
    sys.path.insert(0, str(PROTO))

from fastapi import FastAPI, WebSocket, WebSocketDisconnect  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import HTMLResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

import adapters.qwen as qwen  # noqa: E402
from adapters.ai import AiSuggestions  # noqa: E402
from app.bootstrap import Services  # noqa: E402
from app.session import Session  # noqa: E402
from app.snapshot import snapshot  # noqa: E402
from core import AiResult, Click, Key, Mode, SetContext  # noqa: E402

ROOT = PROTO.parent
DIST = PROTO / "frontend" / "dist"
METRICS = PROTO / "metrics.jsonl"

services = Services()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # RIME loads a 40 MB n-gram model, so warm it up before the first client.
    await asyncio.to_thread(services.load)
    if qwen.enabled():
        # Loading the ONNX model takes several seconds; do it beside the input
        # path so the first bubbles are already fast.
        import threading

        threading.Thread(target=qwen.shared_completer().load, daemon=True).start()
    yield


app = FastAPI(title="Borcim bubble keyboard", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _log_metric(record: dict) -> None:
    """Append one line per committed word; failures must never break input."""
    try:
        with METRICS.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass


@app.get("/api/health")
def health() -> dict:
    completer = qwen.shared_completer() if qwen.enabled() else None
    return {
        "ok": True,
        **services.health(),
        "llm": "off"
        if completer is None
        else (
            "error"
            if completer.last_error
            else ("ready" if completer.ready else "loading")
        ),
        "llm_ms": round(completer.last_ms) if completer else 0,
    }


def _send(session) -> dict:
    event = session.last_event
    payload = (
        None
        if event is None
        else {"kind": event.kind, "text": event.text}
    )
    return {"type": "state", **snapshot(session, payload)}


@app.websocket("/ws")
async def websocket(ws: WebSocket) -> None:
    await ws.accept()
    session, sid = services.open_session()
    loop = asyncio.get_running_loop()
    out: asyncio.Queue[dict] = asyncio.Queue(maxsize=1)

    def push(message: dict) -> None:
        """Latest state wins; never block the input loop on a slow socket."""
        if out.full():
            try:
                out.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            out.put_nowait(message)
        except asyncio.QueueFull:
            pass

    async def pump() -> None:
        while True:
            await ws.send_json(await out.get())

    use_llm = qwen.enabled() and ws.query_params.get("llm", "1") not in {
        "0",
        "false",
        "off",
    }
    ai: AiSuggestions | None = None
    if use_llm:

        def on_result(token: int, suggestions) -> None:
            def apply() -> None:
                if token != session.ai_token:
                    return
                session.dispatch(AiResult(token, suggestions))
                push(_send(session))

            loop.call_soon_threadsafe(apply)

        ai = AiSuggestions(qwen.shared_completer(), on_result)

    asked: tuple[int, str] | None = None

    def maybe_request() -> None:
        nonlocal asked
        if ai is None:
            return
        buffer = session.state.buffer
        before = buffer.before
        after = buffer.after
        if (
            after
            or session.state.mode is not Mode.CHINESE
            or session.state.layer.value != "letters"
            or session.facts.composition.preedit
            or len(before.strip()) < 2
        ):
            return
        # View-only commands (arrows, expand, full page) keep both the token and
        # the text, so asking again would only re-run the model and push a
        # second, possibly different, answer over an unchanged grid.
        key = (session.ai_token, before)
        if key == asked:
            return
        asked = key
        ai.request(session.ai_token, before)

    started = time.perf_counter()
    arrows = 0
    keys = 0
    commits = 0
    completions = 0
    total_arrows = 0
    total_keys = 0
    pump_task = asyncio.create_task(pump())
    try:
        push(_send(session))
        while True:
            message = await ws.receive_json()
            kind = message.get("type")
            try:
                if kind == "key":
                    name = str(message.get("key", ""))
                    command = Key(name)
                elif kind == "click":
                    command = Click(str(message.get("action", "")))
                elif kind == "text":
                    command = SetContext(
                        str(message.get("text", "")), message.get("cursor")
                    )
                else:
                    push({"type": "error", "message": f"unknown message: {kind}"})
                    continue
            except ValueError as exc:
                push({"type": "error", "message": str(exc)})
                continue

            keys += 1
            total_keys += 1
            if isinstance(command, Key) and command.name in {
                "up",
                "down",
                "left",
                "right",
            }:
                arrows += 1
                total_arrows += 1

            try:
                # Answers are ~milliseconds and only this event loop touches
                # the session; keeping it on the loop also serialises async AI
                # results against user keys.
                session.dispatch(command)
            except ValueError as exc:
                push({"type": "error", "message": str(exc)})
                continue

            event = session.last_event
            if event is not None and event.kind in {"commit", "complete"}:
                if event.kind == "complete":
                    completions += 1
                else:
                    commits += 1
                _log_metric(
                    {
                        "ts": round(time.time(), 3),
                        "event": event.kind,
                        "text": event.text,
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
            push(_send(session))
            maybe_request()
    except WebSocketDisconnect:
        pass
    finally:
        pump_task.cancel()
        if ai is not None:
            ai.stop()
        services.close_session(sid)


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

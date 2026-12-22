"""The WebSocket edge: one typed protocol, bad frames rejected but not fatal."""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

PROTO = Path(__file__).resolve().parents[1]
if str(PROTO) not in sys.path:
    sys.path.insert(0, str(PROTO))
if str(PROTO / "tests") not in sys.path:
    sys.path.insert(0, str(PROTO / "tests"))

from fastapi.testclient import TestClient  # noqa: E402

import server  # noqa: E402
from app.session import ModeServices, Session  # noqa: E402
from core import Mode  # noqa: E402
from fakes import FakeBackend, FakeProvider, FakeScoring  # noqa: E402


class FakeServices:
    """Sessions over the fake backend, so no RIME or model is loaded."""

    def __init__(self) -> None:
        self.sessions: dict[int, Session] = {}
        self._next = 1
        self.closed: list[int] = []

    def load(self) -> None:
        return None

    def open_session(self) -> tuple[Session, int]:
        sid = self._next
        self._next += 1
        session = Session(
            services={
                Mode.CHINESE: ModeServices(
                    backend=FakeBackend(
                        words={"ni": ("你", "尼"), "64": ("你",)},
                        after={"你": ("好", "们")},
                    ),
                    scoring=FakeScoring(),
                    provider=FakeProvider(),
                ),
                Mode.ENGLISH: ModeServices(
                    backend=FakeBackend(words={"hi": ("hi",)}),
                    scoring=FakeScoring(),
                    provider=FakeProvider(),
                ),
            }
        )
        self.sessions[sid] = session
        return session, sid

    def close_session(self, sid: int) -> None:
        self.closed.append(sid)
        self.sessions.pop(sid, None)


class ServerProtocolTest(unittest.TestCase):
    def setUp(self) -> None:
        self.services = FakeServices()
        self.tmp = tempfile.TemporaryDirectory()
        self.metrics = Path(self.tmp.name) / "metrics.jsonl"
        patches = [
            mock.patch.object(server, "services", self.services),
            mock.patch.object(server, "METRICS", self.metrics),
            mock.patch.object(server.qwen, "enabled", return_value=False),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self.tmp.cleanup)

    def connect(self):
        client = TestClient(server.app)
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return client

    def expect_error(self, ws, payload: str | dict) -> None:
        if isinstance(payload, str):
            ws.send_text(payload)
        else:
            ws.send_json(payload)
        message = ws.receive_json()
        self.assertEqual(message["type"], "error")

    def test_bad_frames_are_answered_and_keep_the_session(self) -> None:
        client = self.connect()
        with client.websocket_connect("/ws?llm=0") as ws:
            hello = ws.receive_json()
            self.assertEqual(hello["type"], "state")

            self.expect_error(ws, "{not json")
            self.expect_error(ws, "[]")
            self.expect_error(ws, "null")
            self.expect_error(ws, "42")
            self.expect_error(ws, {"type": "bogus"})
            self.expect_error(ws, {"type": "text", "text": 123})
            self.expect_error(ws, {"type": "text", "text": "abc", "cursor": "1"})
            self.expect_error(ws, {"type": "text", "text": "abc", "cursor": 1.5})
            self.expect_error(ws, {"type": "text", "text": "abc", "cursor": True})
            self.expect_error(ws, {"type": "key", "key": 123})
            self.expect_error(ws, {"type": "key", "key": "bogus"})
            self.expect_error(ws, {"type": "click", "action": ["letter:n"]})
            ws.send_bytes(b"[]")
            self.assertEqual(ws.receive_json()["type"], "error")

            # The same session is still alive and at its original empty text.
            ws.send_json({"type": "click", "action": "letter:n"})
            state = ws.receive_json()
            self.assertEqual(state["type"], "state")
            self.assertEqual(state["preedit"], "n")
            self.assertEqual(state["committed"], "")
        for _ in range(100):
            if self.services.closed:
                break
            time.sleep(0.01)
        self.assertEqual(len(self.services.closed), 1)

    def test_errors_and_state_updates_are_both_delivered(self) -> None:
        client = self.connect()
        with client.websocket_connect("/ws?llm=0") as ws:
            ws.receive_json()
            # A valid click immediately followed by a malformed frame must not
            # let one replace the other in the outbox.
            ws.send_json({"type": "click", "action": "letter:n"})
            ws.send_text("{oops")
            first = ws.receive_json()
            second = ws.receive_json()
            kinds = [first["type"], second["type"]]
            self.assertEqual(sorted(kinds), ["error", "state"])
            state = first if first["type"] == "state" else second
            self.assertEqual(state["preedit"], "n")
            self.assertEqual(state["committed"], "")

    def test_nine_key_physical_digit_keys_and_digit_layer(self) -> None:
        client = self.connect()
        with client.websocket_connect("/ws?llm=0") as ws:
            ws.receive_json()
            # The same digits do nothing on the 26-key letters layer.
            ws.send_json({"type": "key", "key": "6"})
            state = ws.receive_json()
            self.assertEqual(state["type"], "state")
            self.assertEqual(state["preedit"], "")
            self.assertEqual(state["committed"], "")

            ws.send_json({"type": "click", "action": "fn:keypad"})
            state = ws.receive_json()
            self.assertEqual(state["keypad"], "t9")
            cells = {cell["id"]: cell for cell in state["cells"]}
            self.assertEqual(cells["letter:6"]["hint"], "6")
            self.assertEqual(cells["fn:space"]["hint"], "0")
            self.assertEqual(cells["fn:symbols"]["hint"], "1")

            ws.send_json({"type": "key", "key": "6"})
            self.assertEqual(ws.receive_json()["preedit"], "6")
            ws.send_json({"type": "key", "key": "4"})
            self.assertEqual(ws.receive_json()["preedit"], "64")
            ws.send_json({"type": "key", "key": "0"})
            state = ws.receive_json()
            self.assertEqual(state["committed"], "你")
            self.assertEqual(state["preedit"], "")
            ws.send_json({"type": "key", "key": "0"})
            self.assertEqual(ws.receive_json()["committed"], "你 ")

            # Digit keys insert digits directly on the digit layer.
            ws.send_json({"type": "click", "action": "fn:digits"})
            state = ws.receive_json()
            self.assertEqual(state["layer"], "digits")
            ws.send_json({"type": "key", "key": "8"})
            self.assertEqual(ws.receive_json()["committed"], "你 8")
            ws.send_json({"type": "key", "key": "0"})
            self.assertEqual(ws.receive_json()["committed"], "你 80")

    def test_five_key_flow_and_unknown_click(self) -> None:
        client = self.connect()
        with client.websocket_connect("/ws?llm=0") as ws:
            ws.receive_json()
            ws.send_json({"type": "click", "action": "letter:n"})
            self.assertEqual(ws.receive_json()["preedit"], "n")
            ws.send_json({"type": "click", "action": "letter:i"})
            self.assertEqual(ws.receive_json()["preedit"], "ni")
            ws.send_json({"type": "key", "key": "enter"})
            state = ws.receive_json()
            self.assertEqual(state["committed"], "你")
            self.assertEqual(state["event"], {"kind": "commit", "text": "你"})
            self.assertEqual(state["counts"]["predictions"], 2)
            self.assertEqual(
                {
                    c["label"]
                    for c in state["cells"]
                    if c["id"].startswith("assoc:")
                },
                {"好", "们"},
            )

            # Clicking an action that is not on the grid changes nothing.
            ws.send_json({"type": "click", "action": "cand:9"})
            unchanged = ws.receive_json()
            self.assertEqual(unchanged["type"], "state")
            self.assertEqual(unchanged["committed"], "你")

            # Replacing the text keeps the typed cursor bounds.
            ws.send_json({"type": "text", "text": "今天天气", "cursor": 2})
            replaced = ws.receive_json()
            self.assertEqual(replaced["committed"], "今天天气")
            self.assertEqual(replaced["cursor"], 2)

            self.assertTrue(self.metrics.exists())
            lines = self.metrics.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["event"], "commit")


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""The wire shape: typed state, stable cell fields, event payloads."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROTO = Path(__file__).resolve().parents[1]
if str(PROTO) not in sys.path:
    sys.path.insert(0, str(PROTO))
if str(PROTO / "tests") not in sys.path:
    sys.path.insert(0, str(PROTO / "tests"))

from app.session import ModeServices, Session  # noqa: E402
from app.snapshot import snapshot  # noqa: E402
from core import Click, Mode  # noqa: E402
from fakes import FakeBackend, FakeProvider, FakeScoring  # noqa: E402

WORDS = {"ni": ("你", "尼")}


def build() -> Session:
    return Session(
        services={
            Mode.CHINESE: ModeServices(
                backend=FakeBackend(words=WORDS),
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


class SnapshotTest(unittest.TestCase):
    def test_snapshot_has_one_typed_shape(self) -> None:
        session = build()
        data = snapshot(session)
        self.assertEqual(len(data["cells"]), 40)
        self.assertEqual(
            set(data["cells"][0]),
            {"cell", "id", "kind", "label", "weight", "hint", "inert"},
        )
        self.assertEqual(
            set(data["counts"]), {"candidates", "predictions", "completions"}
        )
        self.assertIn(data["mode"], {"chinese", "english"})
        self.assertEqual(data["keypad"], "full")
        self.assertFalse(data["fullpage"])

    def test_counts_follow_the_composition(self) -> None:
        session = build()
        session.dispatch(Click("letter:n"))
        session.dispatch(Click("letter:i"))
        data = snapshot(session)
        self.assertEqual(data["preedit"], "ni")
        self.assertEqual(data["counts"]["candidates"], 2)

    def test_snapshot_carries_the_last_event(self) -> None:
        session = build()
        session.dispatch(Click("letter:n"))
        session.dispatch(Click("letter:i"))
        session.dispatch(Click("cand:0"))
        event = session.last_event
        self.assertIsNotNone(event)
        data = snapshot(session, {"kind": event.kind, "text": event.text})
        self.assertEqual(data["event"], {"kind": "commit", "text": "你"})

    def test_snapshot_reports_the_nine_key_layout(self) -> None:
        session = build()
        session.dispatch(Click("fn:keypad"))
        data = snapshot(session)
        self.assertEqual(data["keypad"], "t9")
        self.assertEqual(data["reveal"], 10)

    def test_snapshot_marks_the_t9_digit_shortcuts(self) -> None:
        session = build()
        before = {cell["id"]: cell for cell in snapshot(session)["cells"]}
        self.assertEqual(before["fn:space"]["hint"], "")
        self.assertEqual(before["fn:symbols"]["hint"], "")

        session.dispatch(Click("fn:keypad"))
        cells = {cell["id"]: cell for cell in snapshot(session)["cells"]}
        self.assertEqual(cells["fn:space"]["hint"], "0")
        self.assertEqual(cells["fn:symbols"]["hint"], "1")
        for digit in "23456789":
            self.assertEqual(cells[f"letter:{digit}"]["hint"], digit)


if __name__ == "__main__":
    unittest.main(verbosity=2)

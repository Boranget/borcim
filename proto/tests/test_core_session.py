"""End-to-end commands over a fake backend: the behavior the rewrite promises."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROTO = Path(__file__).resolve().parents[1]
if str(PROTO) not in sys.path:
    sys.path.insert(0, str(PROTO))
if str(PROTO / "tests") not in sys.path:
    sys.path.insert(0, str(PROTO / "tests"))

from app.session import Session  # noqa: E402
from core import (  # noqa: E402
    AiResult,
    Click,
    Key,
    Suggestion,
    SuggestionSource,
)
from core.actions import ActionKind  # noqa: E402
from core.grid import CELLS  # noqa: E402
from fakes import FakeBackend, FakeProvider, FakeScoring  # noqa: E402

WORDS = {
    "n": ("嗯",),
    "ni": ("你", "尼"),
    "nihao": ("你好",),
}


def build(words=WORDS, after=None, suggestions=()) -> Session:
    return Session(
        backend=FakeBackend(words=words, after=after),
        scoring=FakeScoring(),
        provider=FakeProvider(suggestions),
    )


def tap(session: Session, action_id: str) -> None:
    session.dispatch(Click(action_id))


def type_letters(session: Session, text: str) -> None:
    for ch in text:
        tap(session, f"letter:{ch}")


def labels(session: Session, kind: ActionKind) -> set[str]:
    return {a.label for a in session.projection.cells if a.kind is kind}


class FlowTest(unittest.TestCase):
    def test_type_and_select_a_candidate(self) -> None:
        session = build()
        type_letters(session, "ni")
        self.assertEqual(session.facts.composition.preedit, "ni")
        self.assertEqual(labels(session, ActionKind.CANDIDATE), {"你", "尼"})
        tap(session, "cand:0")
        self.assertEqual(session.text, "你")
        self.assertEqual(session.state.buffer.cursor, 1)

    def test_enter_commits_the_candidate_under_the_focus(self) -> None:
        session = build()
        type_letters(session, "ni")
        focused = session.projection.focused()
        self.assertEqual(focused.kind, ActionKind.CANDIDATE)
        session.dispatch(Key("enter"))
        self.assertEqual(session.text, focused.label)
        self.assertEqual(session.facts.composition.preedit, "")

    def test_hardware_backspace_refreshes_the_bubbles(self) -> None:
        # The old engine left the previous candidate bubbles on screen here.
        session = build()
        type_letters(session, "ni")
        self.assertIn("你", labels(session, ActionKind.CANDIDATE))
        session.dispatch(Key("backspace"))
        self.assertEqual(session.facts.composition.preedit, "n")
        self.assertEqual(labels(session, ActionKind.CANDIDATE), {"嗯"})
        self.assertNotIn("你", labels(session, ActionKind.CANDIDATE))

    def test_layer_switch_commits_the_pre_edit(self) -> None:
        session = build()
        type_letters(session, "ni")
        tap(session, "fn:digits")
        self.assertEqual(session.text, "你")
        self.assertEqual(session.state.layer.value, "digits")
        self.assertFalse(session.facts.composition.candidates)
        self.assertEqual(session.projection.focused().id, "dig:5")

    def test_digits_type_directly(self) -> None:
        session = build()
        type_letters(session, "ni")
        tap(session, "fn:digits")
        tap(session, "dig:5")
        tap(session, "dig:0")
        self.assertEqual(session.text, "你50")

    def test_mode_switch_commits_and_types_english(self) -> None:
        session = build()
        type_letters(session, "ni")
        tap(session, "fn:mode")
        self.assertEqual(session.text, "你")
        self.assertEqual(session.state.mode.value, "english")
        tap(session, "letter:a")
        self.assertEqual(session.text, "你a")
        tap(session, "fn:shift")
        tap(session, "letter:b")
        self.assertEqual(session.text, "你aB")

    def test_english_never_shows_chinese_associations(self) -> None:
        session = build(after={"你": ("我们", "你们")})
        type_letters(session, "ni")
        tap(session, "cand:0")
        session.dispatch(Key("down"))
        self.assertIn("我们", labels(session, ActionKind.ASSOCIATION))
        tap(session, "fn:mode")
        self.assertFalse(labels(session, ActionKind.ASSOCIATION))

    def test_punctuation_commits_before_inserting(self) -> None:
        session = build(suggestions=())
        type_letters(session, "nihao")
        tap(session, "punct:。")
        self.assertEqual(session.text, "你好。")
        self.assertEqual(session.provider.recorded, ["你好"])

    def test_space_commits_the_composition(self) -> None:
        session = build()
        type_letters(session, "ni")
        session.dispatch(Key("space"))
        self.assertEqual(session.text, "你")
        self.assertEqual(session.state.buffer.cursor, 1)

    def test_newline_is_reachable(self) -> None:
        session = build()
        type_letters(session, "ni")
        tap(session, "cand:0")
        tap(session, "fn:enter")
        self.assertTrue(session.text.endswith("\n"))


class ViewTest(unittest.TestCase):
    def test_expand_then_fullpage_then_collapse(self) -> None:
        after = {"你": tuple(f"联想{i}" for i in range(30))}
        session = build(after=after)
        type_letters(session, "ni")
        tap(session, "cand:0")

        self.assertIsNotNone(session.projection.find("fn:expand"))
        tap(session, "fn:expand")
        self.assertEqual(session.state.reveal, 10)
        tap(session, "fn:expand")
        self.assertEqual(session.state.reveal, 16)
        tap(session, "fn:expand")
        self.assertEqual(session.state.reveal, 22)
        self.assertIsNotNone(session.projection.find("fn:fullpage"))

        focus_before = session.state.focus
        tap(session, "fn:fullpage")
        self.assertEqual(session.projection.focus, 0)
        self.assertEqual(session.projection.cells[0].id, "fn:collapse")

        tap(session, "fn:collapse")
        self.assertEqual(session.state.reveal, 4)
        self.assertEqual(session.state.focus, focus_before)

    def test_fullpage_survives_an_empty_page(self) -> None:
        session = build(after={"你": ()})
        type_letters(session, "ni")
        tap(session, "cand:0")
        self.assertIsNone(session.projection.find("fn:fullpage"))


class AsyncTest(unittest.TestCase):
    def test_fresh_ai_result_is_merged(self) -> None:
        session = build()
        item = Suggestion(
            "看电影", "看电影", 1.0, source=SuggestionSource.AI
        )
        token = session.ai_token
        session.dispatch(AiResult(token, (item,)))
        self.assertIsNotNone(session.projection.find("comp:0"))

    def test_stale_ai_result_is_dropped(self) -> None:
        session = build()
        item = Suggestion(
            "看电影", "看电影", 1.0, source=SuggestionSource.AI
        )
        token = session.ai_token
        session.dispatch(Key("down"))
        session.dispatch(AiResult(token, (item,)))
        self.assertIsNone(session.projection.find("comp:0"))


class InvariantTest(unittest.TestCase):
    def assert_grid(self, session: Session) -> None:
        projection = session.projection
        self.assertEqual(len(projection.cells), CELLS)
        self.assertTrue(0 <= projection.focus < CELLS)
        ids = [a.id for a in projection.cells if not a.inert]
        self.assertEqual(len(ids), len(set(ids)))

    def test_grid_invariants_hold_through_a_session(self) -> None:
        session = build(after={"你": tuple(f"联想{i}" for i in range(12))})
        self.assert_grid(session)
        type_letters(session, "ni")
        self.assert_grid(session)
        tap(session, "cand:0")
        self.assert_grid(session)
        tap(session, "fn:expand")
        self.assert_grid(session)
        tap(session, "fn:fullpage")
        self.assert_grid(session)
        tap(session, "fn:page_next")
        self.assert_grid(session)
        tap(session, "fn:collapse")
        self.assert_grid(session)
        tap(session, "fn:digits")
        self.assert_grid(session)
        tap(session, "fn:symbols")
        self.assert_grid(session)

    def test_unknown_click_is_ignored(self) -> None:
        session = build()
        before = session.text
        tap(session, "cand:9")
        self.assertEqual(session.text, before)


if __name__ == "__main__":
    unittest.main(verbosity=2)

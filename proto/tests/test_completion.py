"""Phrase completion and pinned-function behaviour."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from engine import InputEngine  # noqa: E402
from phrases import CompletionStore  # noqa: E402
from pinyin_model import PinyinLetterModel  # noqa: E402
from rime_bridge import RimeBridge  # noqa: E402
from setup_user_proto import setup_user_proto  # noqa: E402


def find(engine: InputEngine, action_id: str) -> int:
    for i, action in enumerate(engine.cells):
        if action.id == action_id:
            return i
    raise AssertionError(f"{action_id} not on grid: {[a.id for a in engine.cells]}")


def tap(engine: InputEngine, action_id: str) -> None:
    engine.click(find(engine, action_id))


class TestCompletionStore(unittest.TestCase):
    def setUp(self) -> None:
        self.store = CompletionStore(history_path=None, load_history=False)

    def test_continues_typed_context(self) -> None:
        suggestions = self.store.suggest("我想看")
        self.assertTrue(suggestions)
        self.assertEqual(suggestions[0].text, "电影")
        self.assertGreater(suggestions[0].p, 0.3)

    def test_empty_box_has_no_guess(self) -> None:
        self.assertEqual(self.store.suggest(""), [])
        self.assertEqual(self.store.suggest("   "), [])

    def test_single_shared_character_is_not_enough(self) -> None:
        # "好" also matches "好的谢谢"; completing that after "你好" is noise.
        texts = {s.text for s in self.store.suggest("好")}
        self.assertNotIn("的谢谢", texts)
        self.assertNotIn("的没问题", texts)

    def test_starters_after_a_sentence(self) -> None:
        texts = {s.text for s in self.store.suggest("你好。")}
        self.assertTrue(texts)
        self.assertTrue(any("我想看" in text for text in texts))

    def test_history_is_learned(self) -> None:
        self.store.record("今天下午去公园散步")
        suggestions = self.store.suggest("今天")
        self.assertEqual(suggestions[0].text, "下午去公园散步")
        self.assertEqual(suggestions[0].source, "历史")


class TestCompletionEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        setup_user_proto()
        cls.model = PinyinLetterModel.from_dict()
        cls.bridge = RimeBridge()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.bridge.finalize()

    def setUp(self) -> None:
        self.sid = self.bridge.create_session()
        self.store = CompletionStore(history_path=None, load_history=False)
        self.engine = InputEngine(self.bridge, self.sid, self.model, store=self.store)

    def tearDown(self) -> None:
        self.bridge.destroy_session(self.sid)

    def test_accept_completion_bubble(self) -> None:
        for ch in "nihao":
            tap(self.engine, f"letter:{ch}")
        self.engine.key("enter")
        self.assertEqual(self.engine.committed, "你好")
        completion = next(a for a in self.engine.cells if a.kind == "completion")
        self.assertIn(completion.label, {"吗", "啊", "了"})
        tap(self.engine, completion.id)
        self.assertEqual(self.engine.committed, "你好" + completion.value)
        self.assertFalse(self.engine.preedit)

    def test_context_survives_a_relayout(self) -> None:
        self.engine.set_context("我想看")
        labels = {a.label for a in self.engine.cells if a.kind == "completion"}
        self.assertIn("电影", labels)

    def test_completions_do_not_remove_letters(self) -> None:
        self.engine.set_context("我想")
        self.assertTrue(any(a.kind == "completion" for a in self.engine.cells))
        letters = {a.id for a in self.engine.cells if a.kind == "letter"}
        self.assertEqual(len(letters), 26)

    def test_ai_suggestions_merge_and_expire(self) -> None:
        from phrases import Suggestion

        self.engine.set_context("我明天下午")
        ai = [
            Suggestion("去公园", "去公园", 0.18, "AI"),
            Suggestion("去电影院", "去电影院", 0.13, "AI"),
        ]
        self.engine.set_ai_suggestions("我明天下午", "", ai)
        labels = {a.label for a in self.engine.cells if a.kind == "completion"}
        self.assertIn("去公园", labels)
        self.assertIn("去电影院", labels)

        # The same suggestions must disappear once the context moves on.
        self.engine.set_context("我明天下午去")
        labels = {a.label for a in self.engine.cells if a.kind == "completion"}
        self.assertNotIn("去公园", labels)

    def test_backspace_stays_focused_for_repeats(self) -> None:
        tap(self.engine, "letter:n")
        tap(self.engine, "letter:i")
        tap(self.engine, "fn:backspace")
        self.assertEqual(self.engine.preedit, "n")
        self.assertEqual(self.engine.cells[self.engine.focus].id, "fn:backspace")
        self.engine.key("enter")
        self.assertEqual(self.engine.preedit, "")

    def test_arrow_leaves_the_pinned_key(self) -> None:
        tap(self.engine, "letter:n")
        tap(self.engine, "letter:i")
        tap(self.engine, "fn:backspace")
        self.assertEqual(self.engine.preedit, "n")
        self.assertEqual(self.engine.cells[self.engine.focus].id, "fn:backspace")
        self.engine.key("left")
        self.assertNotEqual(self.engine.cells[self.engine.focus].id, "fn:backspace")


if __name__ == "__main__":
    unittest.main(verbosity=2)

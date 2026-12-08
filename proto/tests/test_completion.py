"""The phrase library: continuations, starters and user history."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROTO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROTO))

from adapters.phrase_store import CompletionStore  # noqa: E402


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
        suggestions = self.store.suggest("你好。")
        texts = {s.text for s in suggestions}
        self.assertTrue(texts)
        self.assertTrue(any("我想看" in text for text in texts))
        # Nothing was typed yet: a starter must never take Enter.
        self.assertTrue(all(suggestion.starter for suggestion in suggestions))

    def test_history_is_learned(self) -> None:
        self.store.record("今天下午去公园散步")
        suggestions = self.store.suggest("今天")
        self.assertEqual(suggestions[0].text, "下午去公园散步")
        self.assertEqual(suggestions[0].source, "历史")
        self.assertFalse(suggestions[0].starter)


if __name__ == "__main__":
    unittest.main(verbosity=2)

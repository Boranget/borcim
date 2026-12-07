"""Unit tests for the prefix letter model and its stop probability."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from pinyin_model import PinyinLetterModel  # noqa: E402


class TestPinyinModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = PinyinLetterModel.from_dict()

    def test_letter_continuation(self) -> None:
        probs = self.model.next_probs("zhon")
        self.assertGreater(probs["g"], 0.8)
        self.assertEqual(self.model.stop_prob("zhon"), 0.0)

    def test_complete_word_can_end(self) -> None:
        # "zhong hua" is a word: a large part of its mass must be "stop",
        # otherwise the next-letter model promises "n" (zhonghuan) forever.
        self.assertGreater(self.model.stop_prob("zhonghua"), 0.55)
        self.assertGreater(self.model.stop_prob("nihao"), 0.7)

    def test_unknown_prefix_is_neutral(self) -> None:
        self.assertEqual(self.model.stop_prob("qqqq"), 0.0)
        self.assertEqual(len(self.model.next_probs("qqqq")), 26)

    def test_initials_use_the_dominant_reading(self) -> None:
        # luna_pinyin lists rare readings first (我 e 0%, 行 hang 8%), and the
        # model used to keep whichever came first.
        for ch, initial in {"我": "w", "行": "x", "长": "c", "重": "z", "了": "l"}.items():
            with self.subTest(ch=ch):
                self.assertEqual(self.model.initial_of(ch), initial)
        self.assertGreater(self.model.initial_weight["行"], 0.9)

    def test_every_initial_is_represented(self) -> None:
        self.assertTrue(set(self.model.start_probs()) <= set("abcdefghijklmnopqrstuvwxyz"))
        self.assertGreaterEqual(len(self.model.initials), 5000)


if __name__ == "__main__":
    unittest.main()

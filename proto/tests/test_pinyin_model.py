"""Unit tests for the prefix letter model and its stop probability."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROTO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROTO))

from adapters.pinyin_model import PinyinLetterModel  # noqa: E402
from adapters.scoring import PinyinScoring  # noqa: E402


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

    def test_modern_words_teach_next_syllable_initials(self) -> None:
        # ``zhong`` cannot extend into another syllable, so its next letter
        # comes from the next syllable: 中国/中... The old dictionary-only
        # counts missed modern phrases and put g far down the grid.
        self.assertGreater(self.model.next_probs("zhong")["g"], 0.1)

    def test_complete_syllable_keeps_both_continuation_and_next_word(self) -> None:
        # ``zhe`` can become zhen (n) or start 这个/这样/这里 (g/y/l).
        probs = self.model.next_probs("zhe")
        self.assertGreater(probs["n"], 0.3)
        self.assertGreater(probs["g"], 0.02)
        self.assertGreater(self.model.follows["zhe"]["g"], 0)


class TestT9Scoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = PinyinLetterModel.from_dict()
        cls.scoring = PinyinScoring(cls.model, None)  # type: ignore[arg-type]

    def test_decode_consumes_whole_syllables_and_ignores_spaces(self) -> None:
        self.assertEqual(self.scoring._decode_t9("94"), "yi")
        self.assertEqual(self.scoring._decode_t9("9426"), "xian")
        self.assertEqual(self.scoring._decode_t9("4364"), "geng")
        self.assertEqual(
            self.scoring._decode_t9("64426"),
            self.scoring._decode_t9("64 426"),
        )
        self.assertTrue(self.scoring._decode_t9("64426").isalpha())

    def test_digit_preedit_still_yields_all_letter_weights(self) -> None:
        weights = self.scoring.letter_weights(
            preedit="64426", before="", predictions=()
        )
        self.assertEqual(set(weights), set("abcdefghijklmnopqrstuvwxyz"))
        self.assertAlmostEqual(sum(weights.values()), 0.08, places=6)

    def test_digit_preedit_keeps_continuation_mass_while_partial(self) -> None:
        partial = self.scoring.letter_weights(
            preedit="94", before="", predictions=()
        )
        full = self.scoring.letter_weights(
            preedit="64426", before="", predictions=()
        )
        self.assertGreater(sum(partial.values()), sum(full.values()))
        self.assertGreater(max(partial.values()), max(full.values()))


if __name__ == "__main__":
    unittest.main()

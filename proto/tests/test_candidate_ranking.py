"""Candidate ranking prior: common words first, rare variants still present."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROTO = Path(__file__).resolve().parents[1]
if str(PROTO) not in sys.path:
    sys.path.insert(0, str(PROTO))

from adapters.candidate_ranking import (  # noqa: E402
    candidate_score,
    common_chars,
    is_rare_candidate,
    rank_candidates,
)
from core import Candidate  # noqa: E402


class CandidateRankingTest(unittest.TestCase):
    def test_prior_has_common_characters_and_words(self) -> None:
        chars = common_chars()
        self.assertIn("你", chars)
        self.assertIn("好", chars)
        self.assertNotIn("妳", chars)
        self.assertNotIn("伱", chars)
        self.assertGreater(candidate_score("你好"), 0)
        self.assertGreater(candidate_score("你"), 0)

    def test_rare_single_characters_are_demoted_not_dropped(self) -> None:
        raw = tuple(Candidate(text) for text in ("伱", "你", "妳", "拟", "暱", "尼"))
        ranked, order = rank_candidates(raw)
        texts = [candidate.text for candidate in ranked]
        self.assertEqual(texts[0], "你")
        self.assertEqual(set(texts), {c.text for c in raw})
        self.assertEqual(set(texts[1:3]), {"拟", "尼"})
        self.assertEqual(texts[3:], ["伱", "妳", "暱"])
        self.assertTrue(all(is_rare_candidate(t) for t in texts[-3:]))
        self.assertEqual(sorted(order), list(range(len(raw))))
        self.assertEqual(tuple(raw[i] for i in order), ranked)

    def test_common_phrase_beats_oov_compounds_without_mixing_lengths(self) -> None:
        raw = tuple(
            Candidate(text)
            for text in ("妳好", "你敢", "米高", "你好", "你搞", "你", "呢")
        )
        ranked, order = rank_candidates(raw)
        texts = [candidate.text for candidate in ranked]
        self.assertEqual(texts[0], "你好")
        # Complete two-character words stay ahead of single-character fallbacks.
        self.assertEqual(set(texts[4:6]), {"你", "呢"})
        self.assertEqual(texts[-1], "妳好")
        self.assertEqual(tuple(raw[i] for i in order), ranked)

    def test_gb2312_level_two_follows_everyday_characters(self) -> None:
        raw = tuple(Candidate(text) for text in ("伱", "祢", "你", "睨", "拟"))
        ranked, order = rank_candidates(raw)
        self.assertEqual(
            [c.text for c in ranked], ["你", "拟", "祢", "睨", "伱"]
        )
        self.assertEqual(tuple(raw[i] for i in order), ranked)

    def test_single_characters_keep_rime_order_inside_a_band(self) -> None:
        raw = tuple(Candidate(text) for text in ("尼", "你", "拟"))
        ranked, _ = rank_candidates(raw)
        self.assertEqual([c.text for c in ranked], ["尼", "你", "拟"])

    def test_equal_scores_keep_rime_order(self) -> None:
        raw = (Candidate("？"), Candidate("！"), Candidate("。"))
        ranked, _ = rank_candidates(raw)
        self.assertEqual([c.text for c in ranked], ["？", "！", "。"])


if __name__ == "__main__":
    unittest.main()

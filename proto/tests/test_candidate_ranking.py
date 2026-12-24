"""Candidate ranking prior: common words first, rare variants still present."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROTO = Path(__file__).resolve().parents[1]
if str(PROTO) not in sys.path:
    sys.path.insert(0, str(PROTO))

from adapters.candidate_context import CandidateContext  # noqa: E402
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
        ranked_ctx, _ = rank_candidates(
            raw, context=CandidateContext(), before="问"
        )
        self.assertEqual([c.text for c in ranked_ctx], ["？", "！", "。"])

    def test_context_reranks_single_characters_inside_their_band(self) -> None:
        raw = (Candidate("尼"), Candidate("你"), Candidate("拟"))
        model = CandidateContext(
            unigram={"你": 10, "尼": 10, "拟": 10, "问": 10},
            uni={"问": {"你": 100, "尼": 1}},
            uni_total={"问": 101},
        )
        ranked, order = rank_candidates(raw, context=model, before="问")
        texts = [candidate.text for candidate in ranked]
        self.assertEqual(texts[0], "你")
        self.assertEqual(set(texts), {"尼", "你", "拟"})
        self.assertEqual(tuple(raw[i] for i in order), ranked)
        # With no context the RIME order is untouched.
        plain, _ = rank_candidates(raw)
        self.assertEqual([candidate.text for candidate in plain], ["尼", "你", "拟"])

    def test_context_requires_cjk_text_before_the_caret(self) -> None:
        raw = (Candidate("尼"), Candidate("你"), Candidate("拟"))
        model = CandidateContext(
            unigram={"你": 10, "尼": 10, "拟": 10, "问": 10},
            uni={"问": {"你": 100, "尼": 1}},
            uni_total={"问": 101},
        )
        plain, _ = rank_candidates(raw)
        expected = [candidate.text for candidate in plain]
        self.assertEqual(expected, ["尼", "你", "拟"])
        active, _ = rank_candidates(raw, context=model, before="问")
        self.assertEqual([candidate.text for candidate in active], ["你", "拟", "尼"])
        for before in ("", "   ", "。", "请问。", "问！", "问\n"):
            ranked, _ = rank_candidates(raw, context=model, before=before)
            self.assertEqual(
                [candidate.text for candidate in ranked],
                expected,
                f"before={before!r}",
            )

    def test_context_reranks_multi_character_words(self) -> None:
        raw = (Candidate("女孩"), Candidate("你好"))
        model = CandidateContext(
            unigram={"女": 10, "孩": 10, "你": 10, "好": 10, "跟": 10},
            uni={
                "跟": {"你": 100, "女": 1},
                "你": {"好": 100},
                "女": {"孩": 100},
            },
            uni_total={"跟": 101, "你": 100, "女": 100},
        )
        plain, _ = rank_candidates(raw)
        self.assertEqual([candidate.text for candidate in plain], ["女孩", "你好"])
        ranked, order = rank_candidates(raw, context=model, before="跟")
        self.assertEqual([candidate.text for candidate in ranked], ["你好", "女孩"])
        self.assertEqual(tuple(raw[i] for i in order), ranked)

    def test_local_word_transition_reranks_equal_single_char_candidates(self) -> None:
        raw = (Candidate("新"), Candidate("信"))
        model = CandidateContext(
            unigram={"微": 10, "新": 10, "信": 10},
            uni={"微": {"新": 50, "信": 50}},
            uni_total={"微": 100},
            lex={"微": {"信": 5.0}},
        )
        plain, _ = rank_candidates(raw)
        self.assertEqual([c.text for c in plain], ["新", "信"])
        ranked, order = rank_candidates(raw, context=model, before="微")
        self.assertEqual([c.text for c in ranked], ["信", "新"])
        self.assertEqual(tuple(raw[i] for i in order), ranked)
        self.assertEqual(
            [c.text for c in rank_candidates(raw, context=model, before="。")[0]],
            ["新", "信"],
        )

    def test_numeric_prior_reranks_single_char_candidates(self) -> None:
        raw = (Candidate("人"), Candidate("零"), Candidate("〇"), Candidate("月"))
        model = CandidateContext(
            unigram={"二": 10, "百": 10, "人": 10, "零": 10, "〇": 10, "月": 10},
            uni={"二": {"人": 25, "零": 25, "〇": 25, "月": 25}},
            uni_total={"二": 100},
        )
        plain, _ = rank_candidates(raw)
        self.assertEqual(
            [c.text for c in plain], ["人", "零", "〇", "月"]
        )
        ranked, order = rank_candidates(raw, context=model, before="二")
        texts = [c.text for c in ranked]
        self.assertEqual(texts[0], "〇")
        self.assertLess(texts.index("月"), texts.index("人"))
        self.assertEqual(tuple(raw[i] for i in order), ranked)
        after_bai = rank_candidates(raw, context=model, before="百")[0]
        self.assertEqual(after_bai[0].text, "零")

    def test_top_raw_candidates_get_a_small_context_anchor(self) -> None:
        raw = (Candidate("你"), Candidate("我"), Candidate("他"))
        mild = CandidateContext(
            unigram={"问": 10, "你": 10, "我": 10, "他": 10},
            uni={"问": {"你": 300, "我": 300, "他": 400}},
            uni_total={"问": 1000},
        )
        strong = CandidateContext(
            unigram={"问": 10, "你": 10, "我": 10, "他": 10},
            uni={"问": {"你": 50, "我": 50, "他": 900}},
            uni_total={"问": 1000},
        )
        mild_ranked, _ = rank_candidates(raw, context=mild, before="问")
        self.assertEqual([c.text for c in mild_ranked], ["你", "我", "他"])
        strong_ranked, _ = rank_candidates(raw, context=strong, before="问")
        self.assertEqual(strong_ranked[0].text, "他")

    def test_context_never_promotes_a_rare_variant(self) -> None:
        raw = (Candidate("伱"), Candidate("你"))
        model = CandidateContext(
            unigram={"伱": 10, "你": 10, "问": 10},
            uni={"问": {"伱": 1000, "你": 1}},
            uni_total={"问": 1001},
        )
        ranked, order = rank_candidates(raw, context=model, before="问")
        self.assertEqual([candidate.text for candidate in ranked], ["你", "伱"])
        self.assertEqual(tuple(raw[i] for i in order), ranked)


if __name__ == "__main__":
    unittest.main()

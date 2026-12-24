"""Character-context model for candidate reranking (no corpus needed)."""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROTO = Path(__file__).resolve().parents[1]
if str(PROTO) not in sys.path:
    sys.path.insert(0, str(PROTO))

from adapters import candidate_context as module  # noqa: E402
from adapters.candidate_context import (  # noqa: E402
    W_BI,
    W_GLOBAL,
    W_GLOBAL_BACKOFF,
    W_UNI,
    W_UNI_BACKOFF,
    CandidateContext,
    shared,
)


class CandidateContextTest(unittest.TestCase):
    def test_empty_model_is_a_no_op(self) -> None:
        model = CandidateContext()
        self.assertFalse(model.ready)
        self.assertIsNone(model.log_probability("你", "我"))
        self.assertEqual(model.boost("你", "我"), 0.0)

    def test_previous_character_shifts_the_next_character(self) -> None:
        model = CandidateContext(
            unigram={"我": 10, "你": 10, "们": 10, "也": 10, "的": 10},
            uni={
                "我": {"们": 90, "也": 10},
                "你": {"们": 50, "也": 50},
            },
            uni_total={"我": 100, "你": 100},
        )
        after_wo_men = model.log_probability("们", "我")
        after_wo_ye = model.log_probability("也", "我")
        after_ni = model.log_probability("们", "你")
        assert after_wo_men is not None
        assert after_wo_ye is not None
        assert after_ni is not None
        self.assertGreater(after_wo_men, after_wo_ye)
        # Unknown previous character falls back to the global distribution.
        self.assertAlmostEqual(model.log_probability("们", "他") or 0.0, math.log(0.2))
        self.assertGreater(model.boost("们", "我"), model.boost("也", "我"))
        # Context never makes an unseen next character disappear into a crash.
        self.assertEqual(model.log_probability("的", "他") or 0.0, math.log(0.2))
        self.assertEqual(model.log_probability("好", "我"), -math.inf)

    def test_two_character_context_overrides_the_unigram_row(self) -> None:
        model = CandidateContext(
            unigram={"明": 10, "天": 10, "气": 10, "年": 10, "我": 10},
            uni={
                "天": {"气": 90, "年": 10},
                "我": {"要": 100},
                "要": {"明": 100},
            },
            uni_total={"天": 100, "我": 100, "要": 100},
            bi={"明天": {"天": 90, "气": 10}},
            bi_total={"明天": 100},
        )
        pair = model.log_probability("天", "明天")
        single = model.log_probability("气", "明天")
        assert pair is not None
        assert single is not None
        self.assertGreater(pair, single)
        # A sentence boundary throws away the previous characters.
        at_start = model.log_probability("气", "今天。")
        after_qi = model.log_probability("气", "今天")
        assert at_start is not None
        assert after_qi is not None
        self.assertNotEqual(at_start, after_qi)

    def test_start_distribution_is_a_weak_prior_at_sentence_start(self) -> None:
        model = CandidateContext(
            unigram={"你": 10, "我": 10, "他": 10},
            start={"你": 90, "我": 10},
        )
        start_ni = model.log_probability("你", "")
        start_ta = model.log_probability("他", "")
        assert start_ni is not None
        assert start_ta is not None
        self.assertGreater(start_ni, start_ta)
        self.assertGreater(start_ni, model.log_probability("你", "我") or -99)

    def test_sparse_rows_back_off_to_the_global_distribution(self) -> None:
        model = CandidateContext(
            unigram={"我": 10, "你": 10, "们": 10, "他": 10},
            uni={"我": {"们": 60}},
            uni_total={"我": 100},
        )
        attested = model.log_probability("们", "我")
        unseen = model.log_probability("你", "我")
        assert attested is not None
        assert unseen is not None
        global_p = 0.25
        self.assertAlmostEqual(unseen, math.log(global_p))
        self.assertAlmostEqual(
            attested,
            math.log(
                W_UNI_BACKOFF * 0.60 + W_GLOBAL_BACKOFF * global_p
            ),
        )
        # A pruned row gives no evidence about an unseen follower, so its
        # context boost stays neutral instead of punishing it.
        self.assertAlmostEqual(model.boost("你", "我"), 0.0)

    def test_trigram_row_blends_with_global_when_unigram_is_missing(self) -> None:
        model = CandidateContext(
            unigram={"天": 10, "气": 10, "你": 10, "我": 10},
            uni={"天": {"气": 60}},
            uni_total={"天": 100},
            bi={"明天": {"气": 40}},
            bi_total={"明天": 100},
        )
        global_p = 0.25
        after_pair = model.log_probability("气", "明天")
        after_unseen = model.log_probability("你", "明天")
        assert after_pair is not None
        assert after_unseen is not None
        self.assertAlmostEqual(
            after_pair,
            math.log(
                W_BI * 0.40 + W_UNI * 0.60 + W_GLOBAL * global_p
            ),
        )
        self.assertAlmostEqual(after_unseen, math.log(global_p))
        self.assertAlmostEqual(model.boost("你", "明天"), 0.0)

    def test_ideographic_zero_is_cjk_and_scores_after_two(self) -> None:
        self.assertTrue(module.is_cjk("〇"))
        model = CandidateContext(
            unigram={"二": 10, "〇": 10, "零": 10},
            uni={"二": {"〇": 90, "零": 10}},
            uni_total={"二": 100},
        )
        zero = model.log_probability("〇", "二")
        ling = model.log_probability("零", "二")
        assert zero is not None and ling is not None
        self.assertTrue(math.isfinite(zero))
        self.assertGreater(zero, ling)

    def test_local_word_transition_boost_and_round_trip(self) -> None:
        model = CandidateContext(
            unigram={"微": 10, "信": 10},
            uni={"微": {"信": 10}},
            uni_total={"微": 10},
            lex={"微": {"信": 5.0}},
        )
        expected = module.LEX_BONUS + module.LEX_WEIGHT * 5.0
        self.assertAlmostEqual(model.lexical_boost("信", "微"), expected)
        self.assertEqual(model.lexical_boost("信", "请"), 0.0)
        self.assertEqual(model.lexical_boost("信", ""), 0.0)
        self.assertEqual(model.lexical_boost("微信", "微"), 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "context.json.gz"
            model.save(path)
            loaded = CandidateContext.load(path)
            self.assertEqual(loaded.lex, model.lex)

    def test_numeric_prior_prefers_sequences_units_and_zero_form(self) -> None:
        model = CandidateContext(unigram={"二": 10, "百": 10, "十": 10})
        self.assertGreater(model.numeric_boost("〇", "二"), 0.0)
        self.assertGreater(
            model.numeric_boost("〇", "二"), model.numeric_boost("零", "二")
        )
        self.assertGreater(
            model.numeric_boost("零", "百"), model.numeric_boost("〇", "百")
        )
        self.assertGreater(model.numeric_boost("月", "十"), 0.0)
        self.assertGreater(model.numeric_boost("一", "第"), 0.0)
        self.assertEqual(model.numeric_boost("人", "二"), 0.0)
        self.assertEqual(model.numeric_boost("月", "我"), 0.0)
        self.assertEqual(model.numeric_boost("月", ""), 0.0)

    def test_active_context_ignores_empty_punctuation_and_blank_text(self) -> None:
        model = CandidateContext(
            unigram={"问": 10, "你": 10},
            uni={"问": {"你": 10}},
            uni_total={"问": 10},
        )
        self.assertTrue(model.active("问"))
        for before in ("", "   ", "。", "请问。", "问！", "问\n"):
            self.assertFalse(model.active(before), before)

    def test_shared_respects_the_environment_switch(self) -> None:
        previous = module._shared
        module._shared = None
        try:
            with mock.patch.dict(
                os.environ, {"BORCIM_CANDIDATE_CONTEXT": "0"}, clear=False
            ):
                os.environ.pop("BORCIM_CANDIDATE_CONTEXT_MODEL", None)
                self.assertFalse(CandidateContext.shared().ready)

            custom = CandidateContext(
                unigram={"你": 10, "我": 10},
                uni={"我": {"你": 10}},
                uni_total={"我": 10},
            )
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "context.json.gz"
                custom.save(path)
                module._shared = None
                with mock.patch.dict(
                    os.environ,
                    {
                        "BORCIM_CANDIDATE_CONTEXT": "1",
                        "BORCIM_CANDIDATE_CONTEXT_MODEL": str(path),
                    },
                    clear=False,
                ):
                    first = CandidateContext.shared()
                    self.assertTrue(first.ready)
                    self.assertEqual(first.unigram, custom.unigram)
                    self.assertIs(first, CandidateContext.shared())
                    self.assertIs(first, shared())
        finally:
            module._shared = previous

    def test_non_cjk_candidates_are_ignored_by_context(self) -> None:
        model = CandidateContext(unigram={"你": 10}, uni={"我": {"你": 10}}, uni_total={"我": 10})
        self.assertIsNone(model.log_probability("OK", "我"))
        self.assertEqual(model.boost("OK", "我"), 0.0)

    def test_shipped_model_prefers_contextual_followers(self) -> None:
        model = CandidateContext.load()
        if not model.ready:
            self.skipTest("candidate_context.json.gz has not been built")
        self.assertGreater(model.boost("们", "我"), model.boost("也", "我"))
        self.assertGreater(model.boost("们", "我"), 0.0)
        self.assertIn("〇", model.unigram)
        zero = model.log_probability("〇", "二")
        assert zero is not None
        self.assertTrue(math.isfinite(zero))
        self.assertTrue(model.lex)
        self.assertGreater(model.lexical_boost("信", "微"), 0.0)
        self.assertGreater(model.numeric_boost("〇", "二"), 0.0)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for the first-letter context model (no corpus needed)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from context_model import ContextModel, is_cjk  # noqa: E402

BASE = {ch: 1.0 / 26 for ch in "abcdefghijklmnopqrstuvwxyz"}


class TestContextModel(unittest.TestCase):
    def test_empty_model_is_a_no_op(self) -> None:
        model = ContextModel()
        self.assertFalse(model.ready)
        self.assertIsNone(model.distribution("我"))
        self.assertEqual(model.prob("我", "m"), 0.0)

    def test_global_prior_replaces_the_dictionary_prior(self) -> None:
        # 我 (w) dominates real text but sits 17th in the syllable dictionary.
        model = ContextModel(overall={"w": 60, "s": 25, "d": 15})
        distribution = model.distribution("")
        assert distribution is not None
        self.assertAlmostEqual(sum(distribution.values()), 1.0)
        self.assertGreater(distribution["w"], distribution["s"])
        self.assertNotIn("z", distribution)

    def test_context_shifts_the_initial(self) -> None:
        # After 我 the next character is usually 们/明/要, i.e. m or y.
        model = ContextModel(
            overall={"w": 10, "m": 10, "y": 10, "s": 10, "z": 10},
            uni={"我": {"m": 60, "y": 25, "w": 5}},
        )
        out = model.distribution("我")
        assert out is not None
        self.assertAlmostEqual(sum(out.values()), 1.0, places=9)
        self.assertGreater(out["m"], out["y"])
        self.assertGreater(out["y"], out["w"])
        # Smoothing keeps an unseen but globally known initial reachable.
        self.assertGreater(out["s"], 0.0)

    def test_sentence_start_uses_the_opening_distribution(self) -> None:
        model = ContextModel(
            overall={"w": 50, "n": 50},
            start={"n": 80, "w": 20},
            uni={"我": {"m": 100}},
        )
        for before in ("", "你好。", "好的！", "真的？", "你好。 "):
            distribution = model.distribution(before)
            assert distribution is not None, before
            self.assertGreater(distribution["n"], distribution["w"], before)
        # A comma is not a sentence boundary: keep using the context.
        mid = model.distribution("我，")
        assert mid is not None
        self.assertGreater(mid["m"], mid["n"])

    def test_two_char_context_wins_then_backs_off(self) -> None:
        model = ContextModel(
            overall={"q": 10, "x": 10, "w": 10},
            uni={"天": {"q": 100, "x": 90}},
            bi={"明天": {"x": 40, "w": 4}},
        )
        out = model.distribution("明天")
        assert out is not None
        self.assertGreater(out["x"], out["q"])
        # Too few bigram counts: fall back to the unigram row for 天.
        sparse = ContextModel(
            overall={"q": 10, "x": 10, "w": 10},
            uni={"天": {"q": 100, "x": 90}},
            bi={"明天": {"x": 2}},
        )
        out = sparse.distribution("明天")
        assert out is not None
        self.assertGreater(out["q"], out["x"])

    def test_shipped_model_uses_its_bigram_table(self) -> None:
        # The shipped model may still be the unigram-only build; once the
        # bigram corpus lands this guards that the rows are actually reachable.
        model = ContextModel.load()
        if not model.bi:
            self.skipTest("shipped model has no bigram table")
        common = [
            key
            for key, row in model.bi.items()
            if sum(row.values()) >= model.min_count
        ]
        self.assertTrue(common, "bigram table has no row above MIN_CONTEXT_COUNT")
        context = common[0]
        row, count = model._row(context)
        self.assertIs(row, model.bi[context])
        self.assertGreaterEqual(count, model.min_count)

    def test_unknown_context_falls_back_to_the_global_prior(self) -> None:
        model = ContextModel(overall={"m": 70, "d": 30})
        out = model.distribution("完全没有这个词")
        assert out is not None
        self.assertAlmostEqual(out["m"], 0.7)

    def test_non_chinese_context_is_ignored(self) -> None:
        model = ContextModel(uni={"我": {"m": 100}})
        # No corpus-wide prior and no CJK context -> nothing to say.
        self.assertIsNone(model.distribution("hello 123"))
        self.assertEqual(model.prob("hello 123", "m"), 0.0)

    def test_prob(self) -> None:
        model = ContextModel(uni={"我": {"m": 3, "y": 1}}, overall={"m": 1, "y": 1})
        self.assertGreater(model.prob("我", "m"), model.prob("我", "y"))
        self.assertLessEqual(model.prob("我", "m"), 1.0)

    def test_shipped_model_matches_daily_chinese(self) -> None:
        # Guards proto/data/context_model.json.gz: if the corpus or builder
        # changes badly, these chat-sentence expectations break first.
        model = ContextModel.load()
        if not model.ready:
            self.skipTest("context_model.json.gz has not been built")

        start = model.distribution("")
        assert start is not None
        self.assertIn("w", sorted(start, key=start.get, reverse=True)[:3])

        after_wo = model.distribution("我")
        assert after_wo is not None
        self.assertGreater(after_wo["m"], 0.1)

        after_ming = model.distribution("明")
        assert after_ming is not None
        self.assertEqual(max(after_ming, key=after_ming.get), "t")  # 明天

    def test_is_cjk(self) -> None:
        self.assertTrue(is_cjk("我"))
        self.assertTrue(is_cjk("𠀀"))
        self.assertFalse(is_cjk("a"))
        self.assertFalse(is_cjk("，"))
        self.assertFalse(is_cjk("1"))


if __name__ == "__main__":
    unittest.main()

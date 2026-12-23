"""M0 acceptance: drive librime through the ctypes bridge.

Run with:
    python proto/tests/test_rime_bridge.py -v
"""

from __future__ import annotations

import sys
import shutil
import unittest
from pathlib import Path

PROTO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROTO))

from adapters.rime_bridge import RimeBridge  # noqa: E402
from adapters.setup_user_proto import isolated_user_proto  # noqa: E402
from core import default_config  # noqa: E402

FULLPAGE_CANDIDATES = default_config().fullpage_candidates


class TestRimeBridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.user_dir = isolated_user_proto()
        cls.bridge = RimeBridge(
            user_data_dir=cls.user_dir,
            log_dir=cls.user_dir.parent / "logs",
        )
        cls.sid = cls.bridge.create_session()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.bridge.destroy_session(cls.sid)
        cls.bridge.finalize()
        shutil.rmtree(cls.user_dir.parent, ignore_errors=True)

    def setUp(self) -> None:
        self.bridge.clear_composition(self.sid)

    def test_ni_has_candidates(self) -> None:
        self.bridge.type_text(self.sid, "ni")
        ctx = self.bridge.get_context(self.sid)
        self.assertEqual(ctx.preedit, "ni")
        self.assertTrue(ctx.candidates)
        texts = [c.text for c in ctx.candidates]
        self.assertIn("你", texts, f"candidates were: {texts}")

    def test_common_single_char_outranks_rare_cjk(self) -> None:
        """The wrapper table must use the preset vocabulary for single chars.

        Without ``use_preset_vocabulary: true`` every single-character entry
        has weight 0, so RIME orders them by table position and rare CJK
        extension characters can sit above everyday words (for example
        ``qing`` used to put 请 at index 65).
        """
        config = (PROTO / "config" / "luna_pinyin.borcim.dict.yaml").read_text(
            encoding="utf-8"
        )
        self.assertIn("use_preset_vocabulary: true", config.splitlines())
        self.bridge.type_text(self.sid, "qing")
        texts = [
            c.text for c in self.bridge.get_context(self.sid).candidates
        ]
        self.assertIn("请", texts)
        self.assertLess(
            texts.index("请"), 10, f"请 ranked too low for qing: {texts[:15]}"
        )

    def test_page_size_fits_fullpage(self) -> None:
        # A full page of candidates plus 收起 / 下一页 / 上一页 must fit in the
        # 40-cell grid, or paging skips candidates.
        self.bridge.type_text(self.sid, "ni")
        ctx = self.bridge.get_context(self.sid)
        self.assertEqual(ctx.page_size, FULLPAGE_CANDIDATES)
        self.assertGreaterEqual(len(ctx.candidates), 20)

    def test_select_ni(self) -> None:
        self.bridge.type_text(self.sid, "ni")
        ctx = self.bridge.get_context(self.sid)
        texts = [c.text for c in ctx.candidates]
        index = texts.index("你")
        self.assertTrue(self.bridge.select_candidate(self.sid, index))
        self.assertEqual(self.bridge.get_commit(self.sid), "你")

    def test_select_beyond_default_page(self) -> None:
        """A candidate past index 4 proves select is not limited to one small page."""
        self.bridge.type_text(self.sid, "ni")
        ctx = self.bridge.get_context(self.sid)
        self.assertGreater(len(ctx.candidates), 10)
        index = 10
        expected = ctx.candidates[index].text
        self.assertTrue(self.bridge.select_candidate(self.sid, index))
        self.assertEqual(self.bridge.get_commit(self.sid), expected)

    def test_prediction_after_commit(self) -> None:
        self.bridge.type_text(self.sid, "wo")
        ctx = self.bridge.get_context(self.sid)
        texts = [c.text for c in ctx.candidates]
        index = texts.index("我")
        self.assertTrue(self.bridge.select_candidate(self.sid, index))
        self.assertEqual(self.bridge.get_commit(self.sid), "我")

        predicted = [c.text for c in self.bridge.get_context(self.sid).candidates]
        self.assertTrue(predicted, "RIME predict should offer associations after a commit")
        self.assertIn("的", predicted, f"predictions were: {predicted}")

    def test_prediction_continues_after_selecting_one(self) -> None:
        """Selecting an association must produce the next association.

        ``predictor/max_iterations: 1`` used to stop after a single hop.
        """
        self.bridge.type_text(self.sid, "wo")
        ctx = self.bridge.get_context(self.sid)
        texts = [c.text for c in ctx.candidates]
        self.assertTrue(self.bridge.select_candidate(self.sid, texts.index("我")))
        self.assertEqual(self.bridge.get_commit(self.sid), "我")

        predicted = [c.text for c in self.bridge.get_context(self.sid).candidates]
        self.assertIn("的", predicted, f"predictions were: {predicted}")
        self.assertTrue(self.bridge.select_candidate(self.sid, predicted.index("的")))
        self.assertEqual(self.bridge.get_commit(self.sid), "的")

        following = [c.text for c in self.bridge.get_context(self.sid).candidates]
        self.assertTrue(
            following,
            "continuous prediction should offer a word after 我 -> 的",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Integration tests: five-key navigation over the live RIME session."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from engine import InputEngine  # noqa: E402
from engine import FULLPAGE_CANDIDATES  # noqa: E402
from context_model import ContextModel  # noqa: E402
from layout import cell_xy, distance  # noqa: E402
from pinyin_model import PinyinLetterModel  # noqa: E402
from rime_bridge import RimeBridge  # noqa: E402
from setup_user_proto import setup_user_proto  # noqa: E402


def find(engine: InputEngine, action_id: str) -> int:
    for i, action in enumerate(engine.cells):
        if action.id == action_id:
            return i
    raise AssertionError(f"{action_id} not on grid: {[a.id for a in engine.cells]}")


def tap(engine: InputEngine, action_id: str) -> None:
    """Click a bubble by id (mouse path); keeps tests independent of geometry."""
    engine.click(find(engine, action_id))


class TestEngine(unittest.TestCase):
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
        self.engine = InputEngine(self.bridge, self.sid, self.model)

    def tearDown(self) -> None:
        self.bridge.destroy_session(self.sid)

    def test_initial_state(self) -> None:
        snap = self.engine.snapshot()
        self.assertEqual(len(snap["cells"]), 40)
        self.assertEqual(snap["mode"], "chinese")
        self.assertEqual(snap["layer"], "letters")
        self.assertFalse(snap["preedit"])
        focus = snap["focus"]
        self.assertGreaterEqual(focus, 0)
        self.assertLess(focus, 40)

    def test_arrows_stay_inside_grid(self) -> None:
        for direction in ("up", "left", "up", "left", "up", "left", "left"):
            self.engine.key(direction)
        self.assertEqual(cell_xy(self.engine.focus), (0, 0))
        self.engine.key("up")
        self.engine.key("left")
        self.assertEqual(self.engine.focus, 0)

        for direction in ("down", "right", "down", "right", "down", "right", "down", "right"):
            self.engine.key(direction)
        row, col = cell_xy(self.engine.focus)
        self.assertLessEqual(row, 4)
        self.assertLessEqual(col, 7)

    def test_type_pinyin_and_commit_candidate(self) -> None:
        for ch in "nihao":
            tap(self.engine, f"letter:{ch}")
        self.assertTrue(self.engine.preedit)
        self.assertTrue(self.engine.candidates)
        top = self.engine.candidates[0].text
        self.assertEqual(self.engine.cells[self.engine.focus].kind, "candidate")
        self.engine.key("enter")
        self.assertEqual(self.engine.committed, top)
        self.assertFalse(self.engine.preedit)

    def test_context_model_brings_the_next_initial_to_the_ring(self) -> None:
        # After a commit the preedit is empty, so the only context is the text.
        # Without a model the grid falls back to "which letters do Chinese
        # words start with" and m (们/明) can be 17th.
        self.engine.set_context("我")
        plain = self.engine._letter_probs()
        self.engine.context = ContextModel(uni={"我": {"m": 80, "y": 20}})
        boosted = self.engine._letter_probs()
        self.assertGreater(boosted["m"], plain["m"])
        self.engine._reflow()
        self.assertEqual(self.engine.cells[self.engine.focus].id, "letter:m")
        self.assertLessEqual(distance(find(self.engine, "letter:m"), self.engine.focus), 1)

    def test_context_model_does_not_touch_letter_continuations(self) -> None:
        # While composing, only the syllable prefix matters: the context model
        # must not reorder "ni" -> h/a/u.
        tap(self.engine, "letter:n")
        tap(self.engine, "letter:i")
        self.engine.context = ContextModel(uni={"n": {"z": 1000}})
        probs = self.engine._letter_probs()
        self.assertGreater(probs["h"], probs["z"])

    def test_commit_produces_associations(self) -> None:
        tap(self.engine, "letter:n")
        tap(self.engine, "letter:i")
        tap(self.engine, "letter:h")
        tap(self.engine, "letter:a")
        tap(self.engine, "letter:o")
        self.engine.key("enter")
        self.assertTrue(self.engine.committed)
        self.assertTrue(self.engine.predictions, "predict db should offer next words")
        kinds = {a.kind for a in self.engine.cells}
        self.assertIn("association", kinds)

    def test_finished_word_commits_with_one_enter(self) -> None:
        # A complete, segmented word must beat the next-letter model, otherwise
        # Enter types "zhonghuan" instead of committing "中华".
        for word in ("zhonghua", "women", "beijing"):
            with self.subTest(word=word):
                for ch in word:
                    tap(self.engine, f"letter:{ch}")
                self.assertTrue(self.engine.preedit)
                focus = self.engine.cells[self.engine.focus]
                self.assertEqual(focus.kind, "candidate", focus)
                expected = self.engine.candidates[0].text
                self.engine.key("enter")
                self.assertTrue(self.engine.committed.endswith(expected))
                self.assertEqual(self.engine.preedit, "")
                self.engine.key("backspace")

    def test_expansion_steps(self) -> None:
        for ch in "shi":
            tap(self.engine, f"letter:{ch}")
        self.assertGreater(self.engine.candidate_count, 20)
        for expected in (10, 16, 22):
            tap(self.engine, "fn:expand")
            self.assertEqual(self.engine.reveal, expected)
            self.assertIsNotNone(
                next((a for a in self.engine.cells if a.id == "fn:collapse"), None)
            )
        self.assertIsNotNone(
            next((a for a in self.engine.cells if a.id == "fn:fullpage"), None)
        )

    def test_all_letters_visible_with_ring_candidates(self) -> None:
        self.assertEqual(sum(1 for a in self.engine.cells if a.kind == "letter"), 26)
        tap(self.engine, "letter:n")
        letters = {a.id for a in self.engine.cells if a.kind == "letter"}
        self.assertEqual(len(letters), 26)
        self.assertTrue(self.engine.candidates)

    def test_association_expansion(self) -> None:
        for ch in "nihao":
            tap(self.engine, f"letter:{ch}")
        tap(self.engine, "cand:0")
        self.assertGreaterEqual(self.engine.prediction_count, 10)
        self.assertEqual(self.engine.reveal, 4)
        tap(self.engine, "fn:expand")
        self.assertEqual(self.engine.reveal, 10)
        associations = [a for a in self.engine.cells if a.kind == "association"]
        self.assertEqual(len(associations), 10)

    def test_space_newline_and_cancel(self) -> None:
        tap(self.engine, "fn:space")
        self.assertEqual(self.engine.committed, " ")
        tap(self.engine, "fn:enter")
        self.assertTrue(self.engine.committed.endswith(" \n"))
        tap(self.engine, "letter:n")
        self.assertEqual(self.engine.preedit, "n")
        tap(self.engine, "fn:cancel")
        self.assertEqual(self.engine.preedit, "")
        self.assertEqual(self.engine.committed, " \n")

    def test_fullpage_and_collapse(self) -> None:
        for ch in "shi":
            tap(self.engine, f"letter:{ch}")
        for _ in range(3):
            tap(self.engine, "fn:expand")
        tap(self.engine, "fn:fullpage")
        self.assertTrue(self.engine.fullpage)
        self.assertEqual(self.engine.focus, 0)
        # Enter is the way out, not a candidate: browsing a whole page must not
        # trap the user 10 arrows away from 收起.
        self.assertEqual(self.engine.cells[self.engine.focus].id, "fn:collapse")
        self.assertEqual(
            sum(1 for a in self.engine.cells if a.kind == "candidate"),
            FULLPAGE_CANDIDATES,
        )
        tap(self.engine, "fn:collapse")
        self.assertFalse(self.engine.fullpage)
        self.assertTrue(self.engine.preedit)
        self.assertTrue(any(a.kind == "letter" for a in self.engine.cells))

    def test_fullpage_paging_covers_a_whole_rime_page(self) -> None:
        for ch in "yi":
            tap(self.engine, f"letter:{ch}")
        for _ in range(3):
            tap(self.engine, "fn:expand")
        tap(self.engine, "fn:fullpage")

        ctx = self.bridge.get_context(self.engine.sid)
        self.assertFalse(ctx.is_last_page, "yi should have more than one page")
        first = [a.value for a in self.engine.cells if a.kind == "candidate"]
        # The view must show exactly one RIME page; showing fewer is what made
        # 下一页 skip the leftover candidates.
        self.assertEqual(len(first), ctx.page_size)
        self.assertEqual(self.engine.cells[1].id, "fn:page_next")
        self.assertFalse(any(a.id == "fn:page_prev" for a in self.engine.cells))

        tap(self.engine, "fn:page_next")
        second = [a.value for a in self.engine.cells if a.kind == "candidate"]
        self.assertTrue(second)
        self.assertEqual(self.engine.page_no, 1)
        self.assertEqual(self.engine.cells[8].id, "fn:page_prev")

        tap(self.engine, "fn:page_prev")
        back = [a.value for a in self.engine.cells if a.kind == "candidate"]
        self.assertEqual(self.engine.page_no, 0)
        self.assertEqual(back, first)

    def test_layer_switch_and_digit_insert(self) -> None:
        tap(self.engine, "fn:digits")
        self.assertEqual(self.engine.layer, "digits")
        tap(self.engine, "dig:1")
        self.assertEqual(self.engine.committed, "1")
        tap(self.engine, "fn:letters")
        self.assertEqual(self.engine.layer, "letters")

    def test_backspace_is_close_on_number_layers(self) -> None:
        # Symbols keep the soft rule: ⌫ is one arrow from the focus.  The
        # keypad is fixed, and 5's ring is 2/4/6/8, so ⌫ lives just beyond 6.
        for entry, layer, limit in (
            ("fn:digits", "digits", 2),
            ("fn:symbols", "symbols", 1),
        ):
            tap(self.engine, entry)
            self.assertEqual(self.engine.layer, layer)
            # Enter must insert a digit/symbol; ⌫ is only near the focus.
            self.assertNotEqual(self.engine.cells[self.engine.focus].id, "fn:backspace")
            row, col = cell_xy(find(self.engine, "fn:backspace"))
            frow, fcol = cell_xy(self.engine.focus)
            self.assertLessEqual(abs(row - frow) + abs(col - fcol), limit)
            if layer == "digits":
                self.assertEqual((row, col), (1, 1))
            tap(self.engine, "fn:letters")

    def test_english_mode(self) -> None:
        tap(self.engine, "fn:mode")
        self.assertEqual(self.engine.mode, "english")
        tap(self.engine, "letter:h")
        tap(self.engine, "letter:i")
        self.assertEqual(self.engine.committed, "hi")
        tap(self.engine, "fn:shift")
        tap(self.engine, "letter:a")
        self.assertEqual(self.engine.committed, "hiA")

    def test_backspace(self) -> None:
        tap(self.engine, "letter:n")
        self.assertEqual(self.engine.preedit, "n")
        tap(self.engine, "fn:backspace")
        self.assertEqual(self.engine.preedit, "")
        tap(self.engine, "fn:mode")
        tap(self.engine, "letter:a")
        tap(self.engine, "fn:backspace")
        self.assertEqual(self.engine.committed, "")

    def test_number_layer_is_a_fixed_keypad(self) -> None:
        tap(self.engine, "fn:digits")
        self.assertEqual(self.engine.layer, "digits")
        # Enter must start on 5, the centre of the phone pad.
        self.assertEqual(self.engine.focus, 11)
        for ch, cell in (("1", 2), ("2", 3), ("5", 11), ("9", 20), ("0", 27)):
            self.assertEqual(self.engine.cells[cell].id, f"dig:{ch}")
        # The arithmetic block is fixed too, so nothing moves under the thumb.
        for ch, cell in (("+", 5), ("=", 14), (":", 23), ("(", 34)):
            self.assertEqual(self.engine.cells[cell].id, f"dig:{ch}")

        self.engine.key("enter")
        self.assertEqual(self.engine.committed, "5")
        self.engine.key("up")
        self.assertEqual(self.engine.focus, 3)
        self.assertEqual(self.engine.cells[3].id, "dig:2")
        self.engine.key("enter")
        self.assertEqual(self.engine.committed, "52")
        self.assertEqual(self.engine.cells[11].id, "dig:5")

        # Switching back restores the letters; the pad is only a digit layer.
        tap(self.engine, "fn:letters")
        self.assertEqual(self.engine.layer, "letters")
        self.assertIn("letter:a", [a.id for a in self.engine.cells])

    def test_context_boost_prefers_the_expected_initial(self) -> None:
        # 今天 is followed by t-initial words far more often than w-initial
        # ones in this toy corpus; 明 is unknown and keeps its neutral weight.
        self.engine.context = ContextModel(
            uni={"天": {"t": 50, "w": 2}},
            overall={"t": 10, "w": 10},
        )
        self.engine.committed = "今天"
        self.engine.cursor = 2
        boost = self.engine._context_boost(["天气", "我们", "明天"])
        self.assertGreater(boost[0], 1.0)
        self.assertLess(boost[1], 1.0)
        self.assertAlmostEqual(boost[2], 1.0)

    def test_keypad_survives_a_live_composition(self) -> None:
        # Candidates keep flowing while the pad is up; 收起 wants cell (0,2),
        # which 1 owns, so it must stay movable instead of taking the cell.
        tap(self.engine, "letter:n")
        tap(self.engine, "fn:digits")
        self.assertEqual(self.engine.layer, "digits")
        self.assertEqual(self.engine.cells[2].id, "dig:1")
        self.assertEqual(self.engine.focus, 11)
        self.engine.reveal = 10
        self.engine._reflow()
        self.assertIn("fn:collapse", [a.id for a in self.engine.cells])
        self.assertEqual(self.engine.cells[2].id, "dig:1")
        self.assertNotEqual(find(self.engine, "fn:collapse"), 2)
        tap(self.engine, "fn:letters")


if __name__ == "__main__":
    unittest.main(verbosity=2)

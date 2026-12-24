"""The whole input path against real RIME, models and the phrase library.

These are the acceptance tests the old engine carried, rewritten against
``Session``: the same product behaviour, but no layout or engine internals.
"""

from __future__ import annotations

import shutil
import sys
import unittest
from pathlib import Path

PROTO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROTO))

from adapters.candidate_context import CandidateContext  # noqa: E402
from adapters.context_model import ContextModel  # noqa: E402
from adapters.english import EnglishBackend, EnglishLexicon, EnglishScoring  # noqa: E402
from adapters.phrase_store import CompletionStore  # noqa: E402
from adapters.pinyin_model import PinyinLetterModel  # noqa: E402
from adapters.rime import RimeBackend  # noqa: E402
from adapters.rime_bridge import RimeBridge  # noqa: E402
from adapters.scoring import PinyinScoring  # noqa: E402
from adapters.setup_user_proto import isolated_user_proto  # noqa: E402
from adapters.suggestions import NullSuggestions, PhraseSuggestions  # noqa: E402
from app.session import ModeServices, Session  # noqa: E402
from core import Click, Key, Mode, SetContext, default_config  # noqa: E402
from core.actions import ActionKind  # noqa: E402
from core.grid import CELLS, cell_index, distance  # noqa: E402


class RimeSessionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.user_dir = isolated_user_proto()
        cls.model = PinyinLetterModel.from_dict()
        cls.context = ContextModel.load()
        cls.candidate_context = CandidateContext.shared()
        cls.english = EnglishLexicon.from_data()
        cls.bridge = RimeBridge(
            user_data_dir=cls.user_dir,
            log_dir=cls.user_dir.parent / "logs",
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.bridge.finalize()
        shutil.rmtree(cls.user_dir.parent, ignore_errors=True)

    def setUp(self) -> None:
        self.sid = self.bridge.create_session()
        self.store = CompletionStore(history_path=None, load_history=False)
        self.session = Session(
            services={
                Mode.CHINESE: ModeServices(
                    backend=RimeBackend(
                        self.bridge, self.sid, candidate_context=self.candidate_context
                    ),
                    scoring=PinyinScoring(self.model, self.context),
                    provider=PhraseSuggestions(self.store),
                ),
                Mode.ENGLISH: ModeServices(
                    backend=EnglishBackend(self.english),
                    scoring=EnglishScoring(self.english),
                    provider=NullSuggestions(),
                ),
            },
            config=default_config(),
        )

    def tearDown(self) -> None:
        self.bridge.destroy_session(self.sid)

    # -- helpers ------------------------------------------------------
    @property
    def projection(self):
        return self.session.projection

    def find(self, action_id: str) -> int:
        cell = self.projection.find(action_id)
        self.assertIsNotNone(
            cell, f"{action_id} not on grid: {[a.id for a in self.projection.cells]}"
        )
        return cell

    def tap(self, action_id: str) -> None:
        self.session.dispatch(Click(action_id))

    def type(self, text: str) -> None:
        for ch in text:
            self.tap(f"letter:{ch}")

    def type_t9(self, digits: str) -> None:
        for digit in digits:
            self.tap(f"letter:{digit}")

    @property
    def preedit(self) -> str:
        return self.session.facts.composition.preedit

    def kinds(self) -> set[ActionKind]:
        return {action.kind for action in self.projection.cells}

    def labels(self, kind: ActionKind) -> set[str]:
        return {
            action.label for action in self.projection.cells if action.kind is kind
        }

    # -- tests --------------------------------------------------------
    def test_initial_state(self) -> None:
        self.assertEqual(len(self.projection.cells), CELLS)
        self.assertEqual(self.session.state.mode, Mode.CHINESE)
        self.assertFalse(self.preedit)
        self.assertIn(self.projection.focus, range(CELLS))
        self.assertEqual(len(self.labels(ActionKind.KEY)), 26)

    def test_type_pinyin_and_commit_candidate(self) -> None:
        self.type("nihao")
        self.assertTrue(self.preedit)
        focused = self.projection.focused()
        self.assertEqual(focused.kind, ActionKind.CANDIDATE)
        expected = focused.label
        self.session.dispatch(Key("enter"))
        self.assertEqual(self.session.text, expected)
        self.assertFalse(self.preedit)

    def test_commit_produces_associations(self) -> None:
        self.type("nihao")
        self.session.dispatch(Key("enter"))
        self.assertTrue(self.session.text)
        self.assertIn(ActionKind.ASSOCIATION, self.kinds())

    def test_all_letters_visible_while_composing(self) -> None:
        self.type("shi")
        self.assertEqual(len(self.labels(ActionKind.KEY)), 26)
        self.assertTrue(self.labels(ActionKind.CANDIDATE))

    def test_expansion_steps_and_full_page(self) -> None:
        self.type("shi")
        self.assertGreater(len(self.session.facts.composition.candidates), 22)
        for expected in (10, 16, 22):
            self.tap("fn:expand")
            self.assertEqual(self.session.state.reveal, expected)
            self.assertIsNotNone(self.projection.find("fn:collapse"))
        self.assertIsNotNone(self.projection.find("fn:fullpage"))

        self.tap("fn:fullpage")
        self.assertEqual(self.projection.focus, 0)
        self.assertEqual(self.projection.focused().id, "fn:collapse")
        # One RIME page: every leftover cell is a candidate, none is skipped.
        config = default_config()
        self.assertEqual(
            sum(1 for a in self.projection.cells if a.kind is ActionKind.CANDIDATE),
            config.fullpage_candidates,
        )
        self.tap("fn:collapse")
        self.assertTrue(self.preedit)
        self.assertIn(ActionKind.KEY, self.kinds())

    def test_full_page_paging(self) -> None:
        self.type("yi")
        for _ in range(3):
            self.tap("fn:expand")
        self.tap("fn:fullpage")

        context = self.bridge.get_context(self.sid)
        self.assertFalse(context.is_last_page, "yi should have more than one page")
        first = self.labels(ActionKind.CANDIDATE)
        self.assertEqual(self.projection.find("fn:page_next"), 1)
        self.assertIsNone(self.projection.find("fn:page_prev"))

        self.tap("fn:page_next")
        second = self.labels(ActionKind.CANDIDATE)
        self.assertTrue(second)
        self.assertNotEqual(second, first)
        self.assertEqual(self.projection.find("fn:page_prev"), 8)

        self.tap("fn:page_prev")
        self.assertEqual(self.labels(ActionKind.CANDIDATE), first)

    def test_layer_switch_commits_the_preedit(self) -> None:
        self.type("ni")
        self.tap("fn:digits")
        self.assertTrue(self.session.text)
        self.assertFalse(self.preedit)
        self.assertEqual(self.projection.focused().id, "dig:5")

    def test_digit_keypad_is_fixed(self) -> None:
        self.tap("fn:digits")
        self.assertEqual(self.projection.focus, cell_index(1, 3))
        for ch, cell in (("1", 2), ("2", 3), ("5", 11), ("9", 20), ("0", 27)):
            self.assertEqual(self.projection.cells[cell].id, f"dig:{ch}")
        for ch, cell in (("+", 5), ("=", 14), (":", 23), ("(", 34)):
            self.assertEqual(self.projection.cells[cell].id, f"dig:{ch}")

        self.session.dispatch(Key("enter"))
        self.assertEqual(self.session.text, "5")
        self.session.dispatch(Key("up"))
        self.assertEqual(self.projection.focus, 3)
        self.tap("dig:2")
        self.assertEqual(self.session.text, "52")
        self.assertEqual(self.projection.cells[11].id, "dig:5")

        self.tap("fn:letters")
        self.assertIn("letter:a", [a.id for a in self.projection.cells])

    def test_backspace_repeats_while_composing(self) -> None:
        self.type("ni")
        self.tap("fn:backspace")
        self.assertEqual(self.preedit, "n")
        self.assertEqual(self.projection.focused().id, "fn:backspace")
        self.session.dispatch(Key("enter"))
        self.assertFalse(self.preedit)

    def test_arrow_leaves_the_repeat_key(self) -> None:
        self.type("ni")
        self.tap("fn:backspace")
        self.assertEqual(self.projection.focused().id, "fn:backspace")
        self.session.dispatch(Key("left"))
        self.assertNotEqual(self.projection.focused().id, "fn:backspace")

    def test_space_newline_and_cancel(self) -> None:
        self.tap("fn:space")
        self.assertEqual(self.session.text, " ")
        self.tap("fn:enter")
        self.assertTrue(self.session.text.endswith(" \n"))
        self.type("n")
        self.assertEqual(self.preedit, "n")
        self.tap("fn:cancel")
        self.assertEqual(self.preedit, "")
        self.assertEqual(self.session.text, " \n")

    def test_english_mode(self) -> None:
        self.tap("fn:mode")
        self.assertEqual(self.session.state.mode, Mode.ENGLISH)
        self.tap("letter:h")
        self.tap("letter:i")
        self.assertEqual(self.session.text, "")
        self.assertEqual(self.preedit, "hi")
        self.assertIn("hi", self.labels(ActionKind.CANDIDATE))
        self.session.dispatch(Key("enter"))
        self.assertEqual(self.session.text, "hi")
        self.tap("fn:shift")
        self.tap("letter:a")
        self.assertEqual(self.preedit, "A")
        self.session.dispatch(Key("enter"))
        self.assertEqual(self.session.text, "hi A")

    def test_t9_common_phrase_ranks_before_variant_and_oov_compounds(self) -> None:
        self.tap("fn:keypad")
        self.type_t9("64426")
        texts = [c.text for c in self.session.facts.composition.candidates]
        self.assertEqual(texts[0], "你好")
        self.assertGreater(texts.index("妳好"), 9)

    def test_variant_candidates_are_demoted_but_still_reachable(self) -> None:
        self.type("ni")
        texts = [c.text for c in self.session.facts.composition.candidates]
        self.assertEqual(texts[0], "你")
        for variant in ("妳", "暱", "伱"):
            self.assertIn(variant, texts)
            self.assertGreaterEqual(texts.index(variant), 10)
        self.assertGreaterEqual(texts.index("祢"), 10)

        for _ in range(3):
            self.tap("fn:expand")
        self.tap("fn:fullpage")
        target = next(
            action
            for action in self.projection.cells
            if action.kind is ActionKind.CANDIDATE and action.label == "伱"
        )
        self.tap(target.id)
        self.assertEqual(self.session.text, "伱")

    def test_displayed_top_candidate_commits_the_displayed_text(self) -> None:
        self.type("nihao")
        texts = [c.text for c in self.session.facts.composition.candidates]
        self.assertEqual(texts[0], "你好")
        self.assertIn("妳好", texts)
        self.assertGreater(texts.index("妳好"), 0)
        self.session.dispatch(Key("enter"))
        self.assertEqual(self.session.text, "你好")

    def test_space_commits_the_displayed_top_candidate(self) -> None:
        self.tap("fn:keypad")
        self.type_t9("64426")
        texts = [c.text for c in self.session.facts.composition.candidates]
        self.assertEqual(texts[0], "你好")
        self.assertIn("妳好", texts)
        self.session.dispatch(Key("space"))
        self.assertEqual(self.session.text, "你好")

    def test_ranked_selection_on_a_later_page_uses_displayed_candidate(self) -> None:
        self.type("yi")
        for _ in range(3):
            self.tap("fn:expand")
        self.tap("fn:fullpage")
        self.tap("fn:page_next")
        target = next(
            action
            for action in self.projection.cells
            if action.kind is ActionKind.CANDIDATE
        )
        self.tap(target.id)
        self.assertEqual(self.session.text, target.label)

    def test_nine_key_chinese_shares_the_rime_session(self) -> None:
        self.tap("fn:keypad")
        self.assertEqual(self.session.state.keypad.value, "t9")
        labels = self.labels(ActionKind.KEY)
        self.assertEqual(labels, {"abc", "def", "ghi", "jkl", "mno", "pqrs", "tuv", "wxyz"})
        self.type_t9("64426")
        self.assertTrue(self.preedit)
        self.assertIn("你好", self.labels(ActionKind.CANDIDATE))
        self.session.dispatch(Key("enter"))
        self.assertEqual(self.session.text, "你好")
        self.assertIn(ActionKind.ASSOCIATION, self.kinds())

    def test_nine_key_candidate_click_maps_to_display_order_and_keeps_recovery_close(
        self,
    ) -> None:
        self.tap("fn:keypad")
        self.type_t9("64")
        target = self.projection.cells[self.find("cand:1")]
        label = target.label
        self.tap("cand:1")
        self.assertEqual(self.session.text, label)
        projection = self.session.projection
        self.assertNotEqual(projection.focused().id, "fn:backspace")
        self.assertEqual(
            distance(self.find("fn:backspace"), projection.focus), 1
        )

    def test_nine_key_physical_digit_keys_chinese(self) -> None:
        self.tap("fn:keypad")
        for digit in "64426":
            self.session.dispatch(Key(digit))
        self.assertEqual(self.preedit, "64 426")
        self.assertIn("你好", self.labels(ActionKind.CANDIDATE))
        self.session.dispatch(Key("0"))
        self.assertEqual(self.session.text, "你好")
        self.assertEqual(self.preedit, "")
        self.session.dispatch(Key("0"))
        self.assertEqual(self.session.text, "你好 ")
        self.session.dispatch(Key("1"))
        self.assertEqual(self.session.state.layer.value, "symbols")
        self.assertFalse(self.preedit)

    def test_nine_key_physical_digit_keys_english(self) -> None:
        self.tap("fn:keypad")
        self.tap("fn:mode")
        for digit in "9434":
            self.session.dispatch(Key(digit))
        self.assertEqual(self.preedit, "9434")
        self.assertIn("wifi", self.labels(ActionKind.CANDIDATE))
        self.session.dispatch(Key("enter"))
        self.assertEqual(self.session.text, "wifi")
        self.assertIn("settings", self.labels(ActionKind.ASSOCIATION))

    def test_nine_key_typing_resets_and_keeps_digits_out_of_the_text(self) -> None:
        self.tap("fn:keypad")
        self.type_t9("9426")
        self.assertEqual(self.preedit, "9426")
        self.assertIn("小", self.labels(ActionKind.CANDIDATE))
        self.tap("fn:backspace")
        self.assertEqual(self.preedit, "942")
        self.assertEqual(self.session.text, "")
        self.tap("fn:cancel")
        self.assertEqual(self.preedit, "")
        self.assertEqual(self.session.text, "")

    def test_switching_keypad_commits_the_nine_key_preedit(self) -> None:
        self.tap("fn:keypad")
        self.type_t9("64426")
        self.tap("fn:keypad")
        self.assertEqual(self.session.state.keypad.value, "full")
        self.assertEqual(self.session.text, "你好")
        self.assertEqual(self.preedit, "")
        self.assertEqual(len(self.labels(ActionKind.KEY)), 26)

    def test_nine_key_english_with_real_lexicon(self) -> None:
        self.tap("fn:keypad")
        self.tap("fn:mode")
        self.assertEqual(self.session.state.mode, Mode.ENGLISH)
        self.type_t9("9434")
        self.assertEqual(self.preedit, "9434")
        self.assertIn("wifi", self.labels(ActionKind.CANDIDATE))
        self.session.dispatch(Key("enter"))
        self.assertEqual(self.session.text, "wifi")
        self.assertIn("settings", self.labels(ActionKind.ASSOCIATION))

    def test_english_has_no_chinese_associations(self) -> None:
        self.type("nihao")
        self.session.dispatch(Key("enter"))
        self.assertIn(ActionKind.ASSOCIATION, self.kinds())
        self.tap("fn:mode")
        self.assertNotIn(ActionKind.ASSOCIATION, self.kinds())
        self.assertNotIn(ActionKind.COMPLETION, self.kinds())

    def test_completion_bubble_after_a_commit(self) -> None:
        self.type("nihao")
        self.session.dispatch(Key("enter"))
        self.assertEqual(self.session.text, "你好")
        completions = [
            action
            for action in self.projection.cells
            if action.kind is ActionKind.COMPLETION
        ]
        self.assertTrue(completions)
        completion = completions[0]
        self.tap(completion.id)
        self.assertEqual(self.session.text, "你好" + completion.payload.text)

    def test_context_model_prefers_the_expected_initial(self) -> None:
        scoring = self.session.services[Mode.CHINESE].scoring
        before = scoring.letter_weights(
            preedit="", before="我", predictions=()
        )
        scoring.context = ContextModel(uni={"我": {"m": 80, "y": 20}})
        after = scoring.letter_weights(
            preedit="", before="我", predictions=()
        )
        self.assertGreater(after["m"], before["m"])

    def test_candidate_context_reranks_full_and_nine_key_candidates(self) -> None:
        model = CandidateContext(
            unigram={"我": 10, "们": 10, "门": 10, "闷": 10},
            uni={"我": {"门": 1000, "们": 1}},
            uni_total={"我": 1001},
        )
        services = self.session.services
        services[Mode.CHINESE] = ModeServices(
            backend=RimeBackend(
                self.bridge, self.sid, candidate_context=model
            ),
            scoring=services[Mode.CHINESE].scoring,
            provider=services[Mode.CHINESE].provider,
        )
        for keypad, code in (("full", "men"), ("t9", "636")):
            self.session.dispatch(SetContext("我"))
            if keypad == "t9":
                self.tap("fn:keypad")
            self.type(code)
            texts = [c.text for c in self.session.facts.composition.candidates]
            self.assertEqual(texts[0], "门", f"keypad={keypad}")
            self.session.dispatch(Key("enter"))
            self.assertEqual(self.session.text, "我门", f"keypad={keypad}")
            if keypad == "t9":
                self.tap("fn:keypad")

    def test_context_model_does_not_touch_letter_continuations(self) -> None:
        self.type("ni")
        scoring = self.session.services[Mode.CHINESE].scoring
        scoring.context = ContextModel(uni={"n": {"z": 1000}})
        probs = scoring.letter_weights(
            preedit="ni", before="", predictions=()
        )
        self.assertGreater(probs["h"], probs["z"])

    def test_association_expansion(self) -> None:
        self.type("nihao")
        self.tap("cand:0")
        self.assertGreaterEqual(len(self.session.facts.composition.predictions), 10)
        self.tap("fn:expand")
        self.assertEqual(self.session.state.reveal, 10)
        # A phrase completion may duplicate one association label and is shown
        # once; expanding still reveals the rest of the page.
        self.assertGreaterEqual(len(self.labels(ActionKind.ASSOCIATION)), 8)

    def test_deleting_committed_text_withholds_stale_associations(self) -> None:
        self.type("nihao")
        self.session.dispatch(Key("enter"))
        self.assertEqual(self.session.text, "你好")
        self.assertTrue(self.session.facts.composition.predictions)

        self.session.dispatch(Key("backspace"))
        self.assertEqual(self.session.text, "你")
        self.assertEqual(self.session.facts.composition.predictions, ())
        self.assertNotIn(ActionKind.ASSOCIATION, self.kinds())

        # The next commit is a new context; RIME predicts for it again.
        self.type("wo")
        focused = self.projection.focused()
        self.assertEqual(focused.kind, ActionKind.CANDIDATE)
        self.session.dispatch(Key("enter"))
        self.assertEqual(self.session.text, "你" + focused.label)
        self.assertTrue(self.session.facts.composition.predictions)
        self.assertIn(ActionKind.ASSOCIATION, self.kinds())

    def test_backspace_restores_the_previous_words_associations(self) -> None:
        self.type("nihao")
        self.session.dispatch(Key("enter"))
        self.assertEqual(self.session.text, "你好")
        first = self.labels(ActionKind.ASSOCIATION)
        self.assertTrue(first)

        self.type("wo")
        self.tap("fn:expand")
        target = next(
            (
                action.id
                for action in self.projection.cells
                if action.kind is ActionKind.CANDIDATE and action.label == "我"
            ),
            None,
        )
        self.assertIsNotNone(target, "我 should be on the first candidate page")
        focused = self.projection.focused()
        if focused.label == "我":
            target = focused.id
        else:
            self.tap(target)
        self.assertEqual(self.session.text, "你好我")
        second = self.labels(ActionKind.ASSOCIATION)
        self.assertTrue(second)
        self.assertNotEqual(second, first)

        self.session.dispatch(Key("backspace"))
        self.assertEqual(self.session.text, "你好")
        self.assertEqual(self.labels(ActionKind.ASSOCIATION), first)

        self.session.dispatch(Key("backspace"))
        self.assertEqual(self.session.text, "你")
        self.assertNotIn(ActionKind.ASSOCIATION, self.kinds())

    def test_replacing_text_withholds_old_associations(self) -> None:
        self.type("nihao")
        self.session.dispatch(Key("enter"))
        self.assertTrue(self.session.facts.composition.predictions)
        self.session.dispatch(SetContext("今天"))
        self.assertEqual(self.session.text, "今天")
        self.assertEqual(self.session.facts.composition.predictions, ())

    def test_false_start_backspace_restores_associations(self) -> None:
        self.type("nihao")
        self.session.dispatch(Key("enter"))
        expected = self.labels(ActionKind.ASSOCIATION)
        self.assertTrue(expected, "a committed word should offer associations")

        self.type("n")
        self.assertTrue(self.preedit)
        self.tap("fn:backspace")
        self.assertEqual(self.preedit, "")
        self.assertEqual(self.session.text, "你好")
        self.assertEqual(self.labels(ActionKind.ASSOCIATION), expected)

    def test_backspace_close_on_number_layers(self) -> None:
        for entry, layer, limit in (
            ("fn:digits", "digits", 2),
            ("fn:symbols", "symbols", 1),
        ):
            self.tap(entry)
            self.assertEqual(self.session.state.layer.value, layer)
            self.assertNotEqual(self.projection.focused().id, "fn:backspace")
            self.assertLessEqual(
                distance(self.find("fn:backspace"), self.projection.focus), limit
            )
            if layer == "digits":
                self.assertEqual(self.find("fn:backspace"), cell_index(1, 1))
            self.tap("fn:letters")


if __name__ == "__main__":
    unittest.main(verbosity=2)

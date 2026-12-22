"""English input: TV lexicon, spelling correction, predictions and scoring."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROTO = Path(__file__).resolve().parents[1]
if str(PROTO) not in sys.path:
    sys.path.insert(0, str(PROTO))
if str(PROTO / "tests") not in sys.path:
    sys.path.insert(0, str(PROTO / "tests"))

from adapters.english import (  # noqa: E402
    EnglishBackend,
    EnglishLexicon,
    EnglishScoring,
    _one_edit,
)
from adapters.suggestions import NullSuggestions  # noqa: E402
from app.session import ModeServices, Session  # noqa: E402
from core import Candidate, Click, Key, Mode  # noqa: E402
from core.actions import ActionKind  # noqa: E402
from core.state import Keypad  # noqa: E402
from fakes import FakeBackend, FakeProvider, FakeScoring  # noqa: E402


class DictionaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lexicon = EnglishLexicon.from_data()

    def top(self, typed: str) -> str:
        return self.lexicon.candidates(typed)[0][0]

    def test_tv_and_device_words_win_their_prefixes(self) -> None:
        for prefix, expected in (
            ("wi", "wifi"),
            ("hd", "hdmi"),
            ("ap", "app"),
            ("yo", "youtube"),
            ("ip", "iphone"),
            ("nb", "nba"),
            ("tv", "tv"),
        ):
            with self.subTest(prefix=prefix):
                self.assertEqual(self.top(prefix), expected)

    def test_common_exact_word_beats_longer_prefix(self) -> None:
        self.assertEqual(self.top("hi"), "hi")

    def test_common_misspellings_are_corrected(self) -> None:
        for typed, expected in (
            ("recieve", "receive"),
            ("definately", "definitely"),
            ("teh", "the"),
            ("wfi", "wifi"),
        ):
            with self.subTest(typed=typed):
                words = [word for word, _ in self.lexicon.candidates(typed)]
                self.assertEqual(words[0], expected)

    def test_predictions_come_from_the_tv_phrase_corpus(self) -> None:
        self.assertIn("on", self.lexicon.predict("turn"))
        self.assertIn("off", self.lexicon.predict("turn"))
        self.assertIn("settings", self.lexicon.predict("wifi"))
        self.assertIn("there", self.lexicon.predict("hello"))
        self.assertEqual(self.lexicon.predict("zzzz"), [])

    def test_one_edit_includes_transposition(self) -> None:
        self.assertTrue(_one_edit("teh", "the"))
        self.assertTrue(_one_edit("recieve", "receive"))
        self.assertFalse(_one_edit("hello", "world"))


class SmallLexiconTest(unittest.TestCase):
    def setUp(self) -> None:
        self.lexicon = EnglishLexicon(
            {"cat": 5.0, "car": 4.0, "care": 3.0, "dog": 4.0},
            {"cat": [["dog", 2]]},
        )

    def test_next_letters_and_stop_probability(self) -> None:
        probs, stop = self.lexicon.next_letters("ca")
        self.assertEqual(stop, 0.0)
        self.assertGreater(probs[ord("t") - 97], probs[ord("r") - 97])
        probs, stop = self.lexicon.next_letters("cat")
        self.assertEqual(stop, 1.0)
        self.assertAlmostEqual(sum(probs), 1.0, places=6)

    def test_scoring_prefers_continuations_and_prediction_initials(self) -> None:
        scoring = EnglishScoring(self.lexicon)
        idle = scoring.letter_weights(preedit="", before="", predictions=())
        self.assertAlmostEqual(sum(idle.values()), 0.92, places=6)
        boosted = scoring.letter_weights(
            preedit="", before="cat", predictions=(Candidate("Dog"),)
        )
        self.assertGreater(boosted["d"], idle["d"])
        cont = scoring.letter_weights(preedit="ca", before="", predictions=())
        self.assertGreater(cont["t"], cont["r"])
        stopped = scoring.letter_weights(preedit="cat", before="", predictions=())
        self.assertLess(sum(stopped.values()), 0.1)

    def test_source_boosts_are_neutral(self) -> None:
        scoring = EnglishScoring(self.lexicon)
        self.assertEqual(scoring.source_boosts("cat", ("dog", "x")), (1.0, 1.0))


class T9LexiconTest(unittest.TestCase):
    def setUp(self) -> None:
        self.lexicon = EnglishLexicon(
            {"good": 5.0, "home": 4.0, "gone": 3.0, "wifi": 6.0, "hello": 4.0},
            {"went": [["home", 3]], "wifi": [["hello", 2]]},
        )

    def test_digit_codes_match_tv_words_and_resolve_collisions(self) -> None:
        self.assertEqual(
            [w for w, _ in self.lexicon.t9_candidates("4663")][:3],
            ["good", "home", "gone"],
        )
        self.assertEqual(self.lexicon.t9_candidates("9434")[0][0], "wifi")
        self.assertEqual(self.lexicon.t9_candidates("43556")[0][0], "hello")
        self.assertEqual(self.lexicon.t9_candidates("000"), [])

    def test_previous_word_bigram_boosts_its_t9_continuation(self) -> None:
        self.assertEqual(self.lexicon.t9_candidates("4663", "went")[0][0], "home")
        self.assertEqual(self.lexicon.t9_candidates("4663", "other")[0][0], "good")

    def test_t9_next_letter_distribution(self) -> None:
        scoring = EnglishScoring(self.lexicon)
        exact = scoring.letter_weights(preedit="4663", before="", predictions=())
        self.assertAlmostEqual(sum(exact.values()), 0.08, places=6)
        partial = scoring.letter_weights(preedit="466", before="", predictions=())
        self.assertGreater(sum(partial.values()), 0.5)
        self.assertGreater(partial["e"] + partial["i"], 0.0)


class T9BackendTest(unittest.TestCase):
    def setUp(self) -> None:
        self.lexicon = EnglishLexicon(
            {"good": 5.0, "home": 4.0, "gone": 3.0, "wifi": 6.0, "hello": 4.0},
            {"wifi": [["hello", 2]]},
        )
        self.backend = EnglishBackend(self.lexicon)

    def type(self, digits: str, shifted: bool = False) -> None:
        for digit in digits:
            self.backend.press("key", digit, shifted=shifted)

    def test_digit_code_builds_preedit_candidates_and_commit(self) -> None:
        self.backend.composition("")
        self.type("4663")
        comp = self.backend.composition("")
        self.assertEqual(comp.preedit, "4663")
        self.assertEqual([c.text for c in comp.candidates[:3]], ["good", "home", "gone"])
        self.assertEqual(self.backend.select(0), "good")
        self.assertEqual(self.backend.composition("good ").preedit, "")

    def test_backspace_drops_one_digit_and_shift_applies_to_the_word(self) -> None:
        self.type("9434")
        self.backend.press("backspace")
        self.assertEqual(self.backend.composition("").preedit, "943")
        self.backend.cancel()
        self.type("9434", shifted=True)
        self.assertEqual(self.backend.composition("").preedit, "9434")
        self.assertEqual(
            self.backend.composition("").candidates[0].text, "WIFI"
        )
        self.assertEqual(self.backend.commit(), "WIFI")

        other = EnglishBackend(self.lexicon)
        other.press("key", "9", shifted=True)
        for digit in "434":
            other.press("key", digit)
        self.assertEqual(other.composition("").candidates[0].text, "Wifi")
        self.assertEqual(other.commit(), "Wifi")

    def test_unknown_digit_code_never_leaks_digits_into_text(self) -> None:
        self.type("000")
        comp = self.backend.composition("")
        self.assertEqual(comp.candidates, ())
        self.assertIsNone(self.backend.commit())
        self.assertEqual(self.backend.composition("").preedit, "")

    def test_t9_commit_keeps_english_spacing_and_predictions(self) -> None:
        self.backend.composition("hello")
        self.type("9434")
        self.assertEqual(self.backend.press("space"), " wifi ")
        comp = self.backend.composition("hello wifi ")
        self.assertEqual([c.text for c in comp.predictions], ["hello"])


class BackendTest(unittest.TestCase):
    def setUp(self) -> None:
        self.lexicon = EnglishLexicon(
            {"cat": 5.0, "car": 4.0, "cart": 3.0, "dog": 4.0, "hi": 4.0},
            {"cat": [["dog", 2]]},
        )
        self.backend = EnglishBackend(self.lexicon)

    def type(self, text: str) -> None:
        for ch in text:
            self.backend.press("key", ch.lower(), shifted=ch.isupper())

    def test_preedit_candidates_and_correction_fallback(self) -> None:
        self.type("ca")
        comp = self.backend.composition("")
        self.assertEqual(comp.preedit, "ca")
        self.assertEqual([c.text for c in comp.candidates[:2]], ["cat", "car"])
        self.assertIn("ca", [c.text for c in comp.candidates])
        self.type("r")
        self.assertEqual(self.backend.select(0), "car")
        self.assertEqual(self.backend.composition("").preedit, "")

        self.type("ca")
        self.backend.press("backspace")
        self.assertEqual(self.backend.composition("").preedit, "c")
        self.backend.cancel()
        self.assertEqual(self.backend.composition("").preedit, "")

    def test_unknown_word_keeps_typed_fallback(self) -> None:
        self.type("zzz")
        comp = self.backend.composition("")
        self.assertIn("zzz", [c.text for c in comp.candidates])
        self.assertEqual(self.backend.commit(), "zzz")

    def test_space_commits_word_with_trailing_space(self) -> None:
        self.backend.composition("")
        self.type("cat")
        self.assertEqual(self.backend.press("space"), "cat ")
        self.assertEqual(self.backend.composition("cat ").predictions[0].text, "dog")

    def test_auto_spacing_and_case(self) -> None:
        self.backend.composition("hello")
        self.type("cat")
        self.assertEqual(self.backend.select(0), " cat")

        self.backend.composition("打开")
        self.type("cat")
        self.assertEqual(self.backend.select(0), "cat")

        self.backend.composition("hello.")
        self.type("Cat")
        comp = self.backend.composition("hello.")
        self.assertEqual(comp.candidates[0].text, "Cat")
        self.backend.cancel()

        self.backend.composition("")
        self.type("CAT")
        comp = self.backend.composition("")
        self.assertEqual(comp.candidates[0].text, "CAT")
        self.backend.cancel()

        self.backend.composition("cat")
        self.type("hi")
        self.assertEqual(self.backend.commit(), " hi")

    def test_predictions_are_capitalized_after_a_sentence_end(self) -> None:
        comp = self.backend.composition("cat.")
        self.assertEqual(comp.predictions, (Candidate("Dog"),))
        comp = self.backend.composition("cat")
        self.assertEqual(comp.predictions, (Candidate("dog"),))

    def test_prediction_selection_inserts_with_spacing(self) -> None:
        self.backend.composition("cat")
        comp = self.backend.composition("cat")
        self.assertEqual(comp.predictions[0].text, "dog")
        self.assertEqual(self.backend.select(0), " dog")
        self.assertIsNone(self.backend.select(9))


class EnglishSessionTest(unittest.TestCase):
    def build(self) -> Session:
        lexicon = EnglishLexicon(
            {"wifi": 7.0, "hi": 5.0, "settings": 4.0},
            {"wifi": [["settings", 2]]},
        )
        return Session(
            services={
                Mode.CHINESE: ModeServices(
                    backend=FakeBackend(words={"ni": ("你",)}),
                    scoring=FakeScoring(),
                    provider=FakeProvider(),
                ),
                Mode.ENGLISH: ModeServices(
                    backend=EnglishBackend(lexicon),
                    scoring=EnglishScoring(lexicon),
                    provider=NullSuggestions(),
                ),
            }
        )

    def test_type_word_commit_and_accept_next_word(self) -> None:
        session = self.build()
        session.dispatch(Click("fn:mode"))
        self.assertEqual(session.state.mode, Mode.ENGLISH)
        for ch in "wifi":
            session.dispatch(Click(f"letter:{ch}"))
        self.assertEqual(session.facts.composition.preedit, "wifi")
        session.dispatch(Key("enter"))
        self.assertEqual(session.text, "wifi")
        associations = {
            a.label for a in session.projection.cells if a.kind is ActionKind.ASSOCIATION
        }
        self.assertIn("settings", associations)
        index = next(
            i
            for i, c in enumerate(session.facts.composition.source)
            if c.text == "settings"
        )
        session.dispatch(Click(f"assoc:{index}"))
        self.assertEqual(session.text, "wifi settings")

    def test_switching_mode_commits_the_english_preedit_on_its_backend(self) -> None:
        session = self.build()
        session.dispatch(Click("fn:mode"))
        session.dispatch(Click("letter:h"))
        session.dispatch(Click("letter:i"))
        self.assertEqual(session.text, "")
        session.dispatch(Click("fn:mode"))
        self.assertEqual(session.state.mode, Mode.CHINESE)
        self.assertEqual(session.text, "hi")

    def test_nine_key_typing_commit_and_next_word_association(self) -> None:
        session = self.build()
        session.dispatch(Click("fn:mode"))
        session.dispatch(Click("fn:keypad"))
        self.assertEqual(session.state.keypad, Keypad.T9)
        for digit in "9434":
            session.dispatch(Click(f"letter:{digit}"))
        self.assertEqual(session.facts.composition.preedit, "9434")
        self.assertIn("wifi", {
            a.label for a in session.projection.cells if a.kind is ActionKind.CANDIDATE
        })
        session.dispatch(Click("cand:0"))
        self.assertEqual(session.text, "wifi")
        associations = {
            a.label
            for a in session.projection.cells
            if a.kind is ActionKind.ASSOCIATION
        }
        self.assertIn("settings", associations)

    def test_switching_keypad_commits_the_t9_preedit(self) -> None:
        session = self.build()
        session.dispatch(Click("fn:mode"))
        session.dispatch(Click("fn:keypad"))
        for digit in "9434":
            session.dispatch(Click(f"letter:{digit}"))
        session.dispatch(Click("fn:keypad"))
        self.assertEqual(session.state.keypad, Keypad.FULL)
        self.assertEqual(session.text, "wifi")
        self.assertEqual(session.facts.composition.preedit, "")


if __name__ == "__main__":
    unittest.main(verbosity=2)

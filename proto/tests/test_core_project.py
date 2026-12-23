"""Projection: what the 40 cells look like for each layer and mode."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROTO = Path(__file__).resolve().parents[1]
if str(PROTO) not in sys.path:
    sys.path.insert(0, str(PROTO))

from dataclasses import replace

from core.actions import ActionKind  # noqa: E402
from core.config import default_config  # noqa: E402
from core.facts import (  # noqa: E402
    Candidate,
    Composition,
    Facts,
    Suggestion,
    SuggestionSource,
)
from core.grid import CELLS, DIGIT_FOCUS, HOME, distance  # noqa: E402
from core.layers import DIGIT_CELLS, LETTERS, SYMBOLS, T9_GROUPS  # noqa: E402
from core.project import project  # noqa: E402
from core.state import FullPage, Keypad, Layer, Mode, Ring, State  # noqa: E402
from core.text import TextBuffer  # noqa: E402

CONFIG = default_config()
LETTER_WEIGHTS = {ch: 0.92 / 26 for ch in LETTERS}


def make_state(**changes) -> State:
    text = changes.pop("text", "")
    base = State(buffer=TextBuffer.at(text))
    return replace(base, **changes) if changes else base


def of_kind(projection, kind: ActionKind) -> list:
    return [action for action in projection.cells if action.kind is kind]


def predictions(n: int) -> tuple[Candidate, ...]:
    return tuple(Candidate(f"词{i}") for i in range(n))


class LettersTest(unittest.TestCase):
    def test_ring_holds_all_26_letters(self) -> None:
        facts = Facts(letters=LETTER_WEIGHTS)
        projection = project(make_state(), facts, CONFIG)
        letters = of_kind(projection, ActionKind.KEY)
        self.assertEqual({action.payload.code for action in letters}, set(LETTERS))

    def test_ring_keeps_all_letters_even_with_candidates(self) -> None:
        facts = Facts(
            composition=Composition(preedit="shi", candidates=predictions(30)),
            letters={ch: 0.01 for ch in LETTERS},
        )
        projection = project(make_state(), facts, CONFIG)
        self.assertEqual(len(of_kind(projection, ActionKind.KEY)), 26)

    def test_expanded_view_shows_more_candidates(self) -> None:
        facts = Facts(
            composition=Composition(preedit="shi", candidates=predictions(30)),
            letters={ch: 0.01 for ch in LETTERS},
        )
        state = make_state(view=Ring(10, HOME))
        projection = project(state, facts, CONFIG)
        self.assertEqual(len(of_kind(projection, ActionKind.CANDIDATE)), 10)

    def test_english_projects_its_associations(self) -> None:
        facts = Facts(
            composition=Composition(predictions=predictions(4)),
            letters={ch: 0.85 / 26 for ch in LETTERS},
        )
        projection = project(make_state(mode=Mode.ENGLISH), facts, CONFIG)
        self.assertEqual(len(of_kind(projection, ActionKind.ASSOCIATION)), 4)
        self.assertEqual(len(of_kind(projection, ActionKind.KEY)), 26)


class NineKeyTest(unittest.TestCase):
    def test_t9_projects_eight_group_keys_with_summed_member_weights(self) -> None:
        weights = {ch: 0.01 * (i + 1) for i, ch in enumerate(LETTERS)}
        facts = Facts(letters=weights)
        state = make_state(keypad=Keypad.T9, view=Ring(10, HOME))
        projection = project(state, facts, CONFIG)
        keys = of_kind(projection, ActionKind.KEY)
        keys = {a.payload.code: a for a in of_kind(projection, ActionKind.KEY)}
        self.assertEqual(
            {code: (a.label, a.hint) for code, a in keys.items()},
            {digit: (letters, digit) for digit, letters in T9_GROUPS},
        )
        for digit, letters in T9_GROUPS:
            self.assertEqual(
                keys[digit].weight,
                sum(weights[ch] for ch in letters),
                msg=digit,
            )
        self.assertEqual({a.id for a in keys.values()}, {f"letter:{d}" for d, _ in T9_GROUPS})

    def test_t9_keeps_all_group_keys_while_composing(self) -> None:
        facts = Facts(
            composition=Composition(preedit="64426", candidates=predictions(30)),
            letters={ch: 0.01 for ch in LETTERS},
        )
        state = make_state(keypad=Keypad.T9, view=Ring(10, HOME))
        projection = project(state, facts, CONFIG)
        self.assertEqual(len(of_kind(projection, ActionKind.KEY)), 8)
        self.assertEqual(len(of_kind(projection, ActionKind.CANDIDATE)), 10)

    def test_shift_relabels_t9_groups_without_changing_their_code(self) -> None:
        facts = Facts(letters=LETTER_WEIGHTS)
        state = make_state(
            keypad=Keypad.T9, shift=True, mode=Mode.ENGLISH, view=Ring(10, HOME)
        )
        keys = of_kind(project(state, facts, CONFIG), ActionKind.KEY)
        self.assertEqual(
            {a.payload.code: a.label for a in keys},
            {digit: letters.upper() for digit, letters in T9_GROUPS},
        )


class DigitsTest(unittest.TestCase):
    def test_keypad_is_fixed_and_clean(self) -> None:
        state = make_state(layer=Layer.DIGITS, view=Ring(4, DIGIT_FOCUS))
        facts = Facts(composition=Composition(predictions=predictions(5)))
        projection = project(state, facts, CONFIG)

        for ch, (row, col) in DIGIT_CELLS.items():
            cell = projection.find(f"dig:{ch}")
            self.assertIsNotNone(cell, ch)
            self.assertEqual(cell, row * 8 + col)

        self.assertFalse(of_kind(projection, ActionKind.CANDIDATE))
        self.assertFalse(of_kind(projection, ActionKind.ASSOCIATION))
        self.assertFalse(of_kind(projection, ActionKind.COMPLETION))
        self.assertEqual(projection.focus, DIGIT_FOCUS)
        self.assertEqual(projection.focused().id, "dig:5")

    def test_digits_layer_has_no_mode_or_shift_controls(self) -> None:
        state = make_state(layer=Layer.DIGITS, view=Ring(4, DIGIT_FOCUS))
        projection = project(state, Facts(), CONFIG)
        self.assertIsNone(projection.find("fn:mode"))
        self.assertIsNone(projection.find("fn:shift"))
        self.assertIsNotNone(projection.find("fn:letters"))
        self.assertIsNotNone(projection.find("fn:symbols"))


class SymbolsTest(unittest.TestCase):
    def test_every_symbol_is_reachable(self) -> None:
        state = make_state(layer=Layer.SYMBOLS)
        facts = Facts(composition=Composition(predictions=predictions(8)))
        projection = project(state, facts, CONFIG)
        labels = [action.label for action in of_kind(projection, ActionKind.SYMBOL)]
        self.assertEqual(len(labels), len(SYMBOLS))
        self.assertEqual(set(labels), set(SYMBOLS))
        self.assertEqual(len(projection.cells), CELLS)

    def test_symbols_do_not_grow_sources(self) -> None:
        state = make_state(layer=Layer.SYMBOLS)
        facts = Facts(composition=Composition(predictions=predictions(8)))
        projection = project(state, facts, CONFIG)
        self.assertFalse(of_kind(projection, ActionKind.ASSOCIATION))
        self.assertIsNone(projection.find("fn:expand"))

    def test_symbols_layer_has_no_mode_or_shift_controls(self) -> None:
        state = make_state(layer=Layer.SYMBOLS)
        projection = project(state, Facts(), CONFIG)
        self.assertIsNone(projection.find("fn:mode"))
        self.assertIsNone(projection.find("fn:shift"))
        self.assertIsNotNone(projection.find("fn:letters"))
        self.assertIsNotNone(projection.find("fn:digits"))


class SuggestionPlacementTest(unittest.TestCase):
    def test_sentence_starter_does_not_steal_the_focus(self) -> None:
        facts = Facts(
            letters=LETTER_WEIGHTS,
            suggestions=(
                Suggestion("我想看电影", "我想看电影", 0.9, starter=True),
            ),
        )
        projection = project(make_state(), facts, CONFIG)
        self.assertIsNotNone(projection.find("comp:0"))
        self.assertNotEqual(projection.focused().id, "comp:0")

    def test_ai_suggestion_stays_out_of_the_ring(self) -> None:
        suggestion = Suggestion(
            "看电影", "看电影", 1.0, source=SuggestionSource.AI
        )
        facts = Facts(letters=LETTER_WEIGHTS, suggestions=(suggestion,))
        projection = project(make_state(), facts, CONFIG)
        cell = projection.find("comp:0")
        self.assertIsNotNone(cell)
        self.assertGreater(distance(cell, projection.focus), 1)


class FullPageTest(unittest.TestCase):
    def test_full_page_chrome_and_candidates(self) -> None:
        state = make_state(
            view=FullPage(page=2, focus=0, previous=Ring(4, HOME))
        )
        facts = Facts(
            composition=Composition(
                preedit="shi",
                candidates=predictions(60),
                page_no=2,
                last_page=False,
            )
        )
        projection = project(state, facts, CONFIG)
        self.assertEqual(projection.focus, 0)
        self.assertEqual(projection.cells[0].id, "fn:collapse")
        self.assertEqual(projection.cells[1].id, "fn:page_next")
        self.assertEqual(projection.cells[8].id, "fn:page_prev")
        self.assertEqual(len(of_kind(projection, ActionKind.CANDIDATE)), 37)

    def test_last_page_hides_next(self) -> None:
        state = make_state(view=FullPage(page=0, focus=0, previous=Ring(4, HOME)))
        facts = Facts(
            composition=Composition(
                preedit="shi", candidates=predictions(3), last_page=True
            )
        )
        projection = project(state, facts, CONFIG)
        self.assertIsNone(projection.find("fn:page_next"))
        self.assertIsNone(projection.find("fn:page_prev"))


class PurityTest(unittest.TestCase):
    def test_same_inputs_same_grid(self) -> None:
        facts = Facts(
            composition=Composition(preedit="nihao", candidates=predictions(20)),
            letters={ch: 1.0 / 26 for ch in LETTERS},
        )
        state = make_state(view=Ring(10, HOME))
        first = project(state, facts, CONFIG)
        second = project(state, facts, CONFIG)
        self.assertEqual([a.id for a in first.cells], [a.id for a in second.cells])
        self.assertEqual(first, second)

    def test_a_projected_grid_is_its_own_stability_reference(self) -> None:
        # Stability is feedback; the grid that is shown must already be the
        # fixed point, or the next keystroke would move bubbles for no reason.
        facts = Facts(
            composition=Composition(preedit="ni", candidates=predictions(6)),
            letters={ch: (1.0 if ch in "zhangs" else 0.01) for ch in LETTERS},
        )
        cold = project(make_state(), facts, CONFIG).placed
        scrambled = tuple((action, CELLS - 1 - cell) for action, cell in cold)
        once = project(make_state(placed=scrambled), facts, CONFIG)
        twice = project(make_state(placed=once.placed), facts, CONFIG)
        self.assertEqual([a.id for a in once.cells], [a.id for a in twice.cells])


if __name__ == "__main__":
    unittest.main(verbosity=2)

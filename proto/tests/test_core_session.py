"""End-to-end commands over a fake backend: the behavior the rewrite promises."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROTO = Path(__file__).resolve().parents[1]
if str(PROTO) not in sys.path:
    sys.path.insert(0, str(PROTO))
if str(PROTO / "tests") not in sys.path:
    sys.path.insert(0, str(PROTO / "tests"))

from adapters.english import EnglishBackend, EnglishLexicon, EnglishScoring
from adapters.suggestions import NullSuggestions
from app.session import ModeServices, Session  # noqa: E402
from core import (  # noqa: E402
    AiResult,
    Click,
    FullPage,
    Key,
    Mode,
    SetContext,
    Suggestion,
    SuggestionSource,
)
from core.actions import ActionKind  # noqa: E402
from core.grid import CELLS, cell_index, distance, neighbour  # noqa: E402
from core.layers import T9_GROUPS  # noqa: E402
from core.state import Keypad, Layer  # noqa: E402
from fakes import FakeBackend, FakeProvider, FakeScoring  # noqa: E402

WORDS = {
    "n": ("嗯",),
    "ni": ("你", "尼"),
    "nihao": ("你好",),
}
ENGLISH_LEXICON = EnglishLexicon(
    {word: 5.0 for word in ("a", "ab", "are", "b", "hi", "hello", "there", "you")},
    bigrams={"hi": [["there", 1]], "there": [["you", 1]], "you": [["are", 1]]},
)


def english_services() -> ModeServices:
    return ModeServices(
        backend=EnglishBackend(ENGLISH_LEXICON),
        scoring=EnglishScoring(ENGLISH_LEXICON),
        provider=NullSuggestions(),
    )


def build(words=WORDS, after=None, suggestions=()) -> Session:
    return Session(
        services={
            Mode.CHINESE: ModeServices(
                backend=FakeBackend(words=words, after=after),
                scoring=FakeScoring(),
                provider=FakeProvider(suggestions),
            ),
            Mode.ENGLISH: english_services(),
        }
    )


def chinese(session: Session) -> ModeServices:
    return session.services[Mode.CHINESE]


def tap(session: Session, action_id: str) -> None:
    session.dispatch(Click(action_id))


def type_letters(session: Session, text: str) -> None:
    for ch in text:
        tap(session, f"letter:{ch}")


def labels(session: Session, kind: ActionKind) -> set[str]:
    return {a.label for a in session.projection.cells if a.kind is kind}


def route(start: int, target: int) -> list[str]:
    """Shortest sequence of arrow keys from ``start`` to ``target``."""
    from collections import deque

    seen: dict[int, tuple[int, str] | None] = {start: None}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        if cell == target:
            break
        for direction in ("up", "down", "left", "right"):
            nxt = neighbour(cell, direction)
            if nxt not in seen:
                seen[nxt] = (cell, direction)
                queue.append(nxt)
    if target not in seen:
        raise AssertionError(f"no route {start} -> {target}")
    steps: list[str] = []
    node = target
    while seen[node] is not None:
        node, direction = seen[node]  # type: ignore[misc]
        steps.append(direction)
    return list(reversed(steps))


class FlowTest(unittest.TestCase):
    def test_type_and_select_a_candidate(self) -> None:
        session = build()
        type_letters(session, "ni")
        self.assertEqual(session.facts.composition.preedit, "ni")
        self.assertEqual(labels(session, ActionKind.CANDIDATE), {"你", "尼"})
        tap(session, "cand:0")
        self.assertEqual(session.text, "你")
        self.assertEqual(session.state.buffer.cursor, 1)

    def test_enter_commits_the_candidate_under_the_focus(self) -> None:
        session = build()
        type_letters(session, "ni")
        focused = session.projection.focused()
        self.assertEqual(focused.kind, ActionKind.CANDIDATE)
        session.dispatch(Key("enter"))
        self.assertEqual(session.text, focused.label)
        self.assertEqual(session.facts.composition.preedit, "")

    def test_hardware_backspace_refreshes_the_bubbles(self) -> None:
        # The old engine left the previous candidate bubbles on screen here.
        session = build()
        type_letters(session, "ni")
        self.assertIn("你", labels(session, ActionKind.CANDIDATE))
        session.dispatch(Key("backspace"))
        self.assertEqual(session.facts.composition.preedit, "n")
        self.assertEqual(labels(session, ActionKind.CANDIDATE), {"嗯"})
        self.assertNotIn("你", labels(session, ActionKind.CANDIDATE))

    def test_layer_switch_commits_the_pre_edit(self) -> None:
        session = build()
        type_letters(session, "ni")
        tap(session, "fn:digits")
        self.assertEqual(session.text, "你")
        self.assertEqual(session.state.layer.value, "digits")
        self.assertFalse(session.facts.composition.candidates)
        self.assertEqual(session.projection.focused().id, "dig:5")

    def test_digits_type_directly(self) -> None:
        session = build()
        type_letters(session, "ni")
        tap(session, "fn:digits")
        tap(session, "dig:5")
        tap(session, "dig:0")
        self.assertEqual(session.text, "你50")

    def test_non_letter_layers_only_expose_letters_as_the_way_back(self) -> None:
        for entry, layer in (("fn:digits", Layer.DIGITS), ("fn:symbols", Layer.SYMBOLS)):
            with self.subTest(layer=layer.value):
                session = build()
                tap(session, entry)
                self.assertEqual(session.state.layer, layer)
                self.assertIsNone(session.projection.find("fn:mode"))
                self.assertIsNone(session.projection.find("fn:shift"))
                self.assertIsNotNone(session.projection.find("fn:letters"))
                tap(session, "fn:letters")
                self.assertEqual(session.state.layer, Layer.LETTERS)
                self.assertEqual(session.state.mode, Mode.CHINESE)
                self.assertIsNotNone(session.projection.find("fn:mode"))
                self.assertIsNotNone(session.projection.find("fn:shift"))

    def test_mode_switch_commits_and_types_english(self) -> None:
        session = build()
        type_letters(session, "ni")
        tap(session, "fn:mode")
        self.assertEqual(session.text, "你")
        self.assertEqual(session.state.mode.value, "english")
        tap(session, "letter:a")
        self.assertEqual(session.facts.composition.preedit, "a")
        self.assertEqual(session.text, "你")
        session.dispatch(Key("enter"))
        self.assertEqual(session.text, "你a")
        tap(session, "fn:shift")
        tap(session, "letter:b")
        self.assertEqual(session.facts.composition.preedit, "B")
        session.dispatch(Key("enter"))
        self.assertEqual(session.text, "你a B")

    def test_english_never_shows_chinese_associations(self) -> None:
        session = build(after={"你": ("我们", "你们")})
        type_letters(session, "ni")
        tap(session, "cand:0")
        session.dispatch(Key("down"))
        self.assertIn("我们", labels(session, ActionKind.ASSOCIATION))
        tap(session, "fn:mode")
        self.assertFalse(labels(session, ActionKind.ASSOCIATION))
        self.assertFalse(labels(session, ActionKind.COMPLETION))

    def test_english_associations_continue_the_sentence(self) -> None:
        session = build()
        tap(session, "fn:mode")
        type_letters(session, "hi")
        session.dispatch(Key("enter"))
        self.assertEqual(session.text, "hi")
        self.assertIn("there", labels(session, ActionKind.ASSOCIATION))
        tap(session, "assoc:0")
        self.assertEqual(session.text, "hi there")
        self.assertIn("you", labels(session, ActionKind.ASSOCIATION))

    def test_snapshot_includes_the_keypad(self) -> None:
        from app.snapshot import snapshot

        session = build()
        self.assertEqual(snapshot(session)["keypad"], "full")
        tap(session, "fn:keypad")
        self.assertEqual(snapshot(session)["keypad"], "t9")

    def test_punctuation_commits_before_inserting(self) -> None:
        session = build(suggestions=())
        type_letters(session, "nihao")
        tap(session, "punct:。")
        self.assertEqual(session.text, "你好。")
        self.assertEqual(chinese(session).provider.recorded, ["你好"])

    def test_space_commits_the_composition(self) -> None:
        session = build()
        type_letters(session, "ni")
        session.dispatch(Key("space"))
        self.assertEqual(session.text, "你")
        self.assertEqual(session.state.buffer.cursor, 1)

    def test_newline_is_reachable(self) -> None:
        session = build()
        type_letters(session, "ni")
        tap(session, "cand:0")
        tap(session, "fn:enter")
        self.assertTrue(session.text.endswith("\n"))


class KeypadTest(unittest.TestCase):
    def test_keypad_toggle_switches_layout_and_ring_size(self) -> None:
        session = build()
        self.assertEqual(session.state.keypad, Keypad.FULL)
        self.assertEqual(session.state.reveal, 4)
        self.assertIsNotNone(session.projection.find("letter:a"))

        tap(session, "fn:keypad")
        self.assertEqual(session.state.keypad, Keypad.T9)
        self.assertEqual(session.state.reveal, 10)
        self.assertIsNone(session.projection.find("letter:a"))
        for digit, letters in T9_GROUPS:
            cell = session.projection.find(f"letter:{digit}")
            self.assertIsNotNone(cell, digit)
            action = session.projection.cells[cell]
            self.assertEqual((action.label, action.hint), (letters, digit))
        self.assertEqual(session.projection.find("fn:keypad") is not None, True)

        tap(session, "fn:keypad")
        self.assertEqual(session.state.keypad, Keypad.FULL)
        self.assertEqual(session.state.reveal, 4)
        self.assertIsNotNone(session.projection.find("letter:a"))

    def test_keypad_switch_commits_the_preedit_then_changes_layout(self) -> None:
        session = build()
        type_letters(session, "ni")
        self.assertEqual(session.facts.composition.preedit, "ni")
        tap(session, "fn:keypad")
        self.assertEqual(session.text, "你")
        self.assertEqual(session.state.keypad, Keypad.T9)
        self.assertEqual(session.facts.composition.preedit, "")

    def test_t9_group_key_sends_its_digit_code(self) -> None:
        session = build(words={"2": ("啊",)})
        tap(session, "fn:keypad")
        tap(session, "letter:2")
        self.assertEqual(session.facts.composition.preedit, "2")
        self.assertIn("啊", labels(session, ActionKind.CANDIDATE))
        tap(session, "letter:3")
        self.assertEqual(session.facts.composition.preedit, "23")

    def test_keypad_toggle_after_full_page_collapse(self) -> None:
        after = {"你": tuple(f"联想{i}" for i in range(30))}
        session = build(after=after)
        type_letters(session, "ni")
        tap(session, "cand:0")
        for _ in range(3):
            tap(session, "fn:expand")
        tap(session, "fn:fullpage")
        self.assertIsInstance(session.state.view, FullPage)
        self.assertIsNone(session.projection.find("fn:keypad"))
        tap(session, "fn:collapse")
        self.assertNotIsInstance(session.state.view, FullPage)
        tap(session, "fn:keypad")
        self.assertEqual(session.state.keypad, Keypad.T9)
        self.assertEqual(session.state.reveal, 10)
        self.assertNotIsInstance(session.state.view, FullPage)


class DigitShortcutTest(unittest.TestCase):
    def test_t9_digit_keys_compose_and_zero_is_space(self) -> None:
        session = build(words={"64426": ("你好",)})
        tap(session, "fn:keypad")
        for digit in "64426":
            session.dispatch(Key(digit))
        self.assertEqual(session.facts.composition.preedit, "64426")
        self.assertIn("你好", labels(session, ActionKind.CANDIDATE))

        session.dispatch(Key("0"))
        self.assertEqual(session.text, "你好")
        self.assertEqual(session.facts.composition.preedit, "")
        session.dispatch(Key("0"))
        self.assertEqual(session.text, "你好 ")

    def test_t9_digits_match_clicking_the_group(self) -> None:
        first = build(words={"2": ("啊",)})
        second = build(words={"2": ("啊",)})
        for session in (first, second):
            tap(session, "fn:keypad")
        first.dispatch(Key("2"))
        tap(second, "letter:2")
        self.assertEqual(first.text, second.text)
        self.assertEqual(
            first.facts.composition.preedit, second.facts.composition.preedit
        )
        self.assertEqual(first.state.focus, second.state.focus)
        self.assertEqual(
            [action.id for action in first.projection.cells],
            [action.id for action in second.projection.cells],
        )

    def test_one_opens_symbols_and_commits_preedit(self) -> None:
        session = build(words={"6": ("哦",)})
        tap(session, "fn:keypad")
        session.dispatch(Key("6"))
        session.dispatch(Key("1"))
        self.assertEqual(session.state.layer, Layer.SYMBOLS)
        self.assertEqual(session.text, "哦")
        self.assertEqual(session.facts.composition.preedit, "")

    def test_digit_keys_insert_digits_on_digits_layer(self) -> None:
        session = build()
        tap(session, "fn:digits")
        for digit in "5109":
            session.dispatch(Key(digit))
        self.assertEqual(session.text, "5109")

    def test_digit_keys_are_inert_outside_their_layers(self) -> None:
        session = build()
        for key in ("2", "0", "1"):
            session.dispatch(Key(key))
        self.assertEqual(session.text, "")
        self.assertEqual(session.facts.composition.preedit, "")
        tap(session, "fn:symbols")
        session.dispatch(Key("2"))
        self.assertEqual(session.text, "")
        self.assertEqual(session.state.layer, Layer.SYMBOLS)
        # On the nine-key layout the shortcuts still belong to the bubble they
        # name, never to the symbol layer's space/symbols functions.
        tap(session, "fn:keypad")
        session.dispatch(Key("0"))
        session.dispatch(Key("1"))
        session.dispatch(Key("2"))
        self.assertEqual(session.text, "")
        self.assertEqual(session.facts.composition.preedit, "")
        self.assertEqual(session.state.layer, Layer.SYMBOLS)

    def test_t9_digit_keys_are_ignored_on_full_page(self) -> None:
        after = {"哦": tuple(f"联想{i}" for i in range(30))}
        session = build(words={"6": ("哦",)}, after=after)
        tap(session, "fn:keypad")
        session.dispatch(Key("6"))
        tap(session, "cand:0")
        for _ in range(2):
            tap(session, "fn:expand")
        tap(session, "fn:fullpage")
        self.assertIsInstance(session.state.view, FullPage)
        self.assertIsNone(session.projection.find("letter:2"))
        session.dispatch(Key("2"))
        self.assertEqual(session.text, "哦")
        self.assertEqual(session.facts.composition.preedit, "")


class PredictionContextTest(unittest.TestCase):
    """Associations follow the text: a chain continues, edits withdraw them."""

    def test_association_selects_and_continues(self) -> None:
        session = build(
            words={"ni": ("你",)},
            after={"你": ("好",), "好": ("吗",)},
        )
        type_letters(session, "ni")
        tap(session, "cand:0")
        self.assertIn("好", labels(session, ActionKind.ASSOCIATION))
        tap(session, "assoc:0")
        self.assertEqual(session.text, "你好")
        self.assertIn("吗", labels(session, ActionKind.ASSOCIATION))

    def test_deleting_committed_text_drops_stale_associations(self) -> None:
        session = build(words={"nihao": ("你好",)}, after={"你好": ("吗",)})
        type_letters(session, "nihao")
        tap(session, "cand:0")
        self.assertIn("吗", labels(session, ActionKind.ASSOCIATION))
        session.dispatch(Key("backspace"))
        self.assertEqual(session.text, "你")
        self.assertNotIn("吗", labels(session, ActionKind.ASSOCIATION))

    def test_replacing_text_drops_old_associations(self) -> None:
        session = build(words={"ni": ("你",)}, after={"你": ("好",)})
        type_letters(session, "ni")
        tap(session, "cand:0")
        self.assertIn("好", labels(session, ActionKind.ASSOCIATION))
        session.dispatch(SetContext("今天"))
        self.assertNotIn("好", labels(session, ActionKind.ASSOCIATION))

    def test_cancelling_a_false_start_keeps_associations(self) -> None:
        session = build(
            words={"ni": ("你", "尼")},
            after={"你": ("好", "们")},
        )
        type_letters(session, "ni")
        tap(session, "cand:0")
        expected = labels(session, ActionKind.ASSOCIATION)
        self.assertEqual(expected, {"好", "们"})

        type_letters(session, "n")
        self.assertEqual(session.facts.composition.preedit, "n")
        self.assertFalse(labels(session, ActionKind.ASSOCIATION))
        tap(session, "fn:cancel")
        self.assertEqual(session.facts.composition.preedit, "")
        self.assertEqual(session.text, "你")
        self.assertEqual(labels(session, ActionKind.ASSOCIATION), expected)

    def test_backspace_restores_the_previous_words_associations(self) -> None:
        session = build(
            words={"ni": ("你",), "hao": ("好",)},
            after={"你": ("们", "的"), "好": ("吗",)},
        )
        type_letters(session, "ni")
        tap(session, "cand:0")
        type_letters(session, "hao")
        tap(session, "cand:0")
        self.assertEqual(session.text, "你好")
        self.assertEqual(labels(session, ActionKind.ASSOCIATION), {"吗"})

        session.dispatch(Key("backspace"))
        self.assertEqual(session.text, "你")
        self.assertEqual(labels(session, ActionKind.ASSOCIATION), {"们", "的"})

        session.dispatch(Key("backspace"))
        self.assertEqual(session.text, "")
        self.assertFalse(labels(session, ActionKind.ASSOCIATION))


class NavigationTest(unittest.TestCase):
    """Arrows move the cursor; the bubbles stay where they are."""

    def test_arrow_does_not_reflow_the_grid(self) -> None:
        session = build(after={"你": ("我们", "你们")})
        type_letters(session, "ni")
        tap(session, "cand:0")
        before = [(action.id, action.label) for action in session.projection.cells]
        focus = session.state.focus
        session.dispatch(Key("down"))
        after = [(action.id, action.label) for action in session.projection.cells]
        self.assertEqual(before, after)
        moved = neighbour(focus, "down")
        self.assertEqual(session.state.focus, moved)
        self.assertEqual(session.projection.focused().id, before[moved][0])

    def test_arrows_reach_a_low_weight_letter(self) -> None:
        session = build()
        target = session.projection.find("letter:q")
        self.assertIsNotNone(target)
        for direction in route(session.state.focus, target):
            session.dispatch(Key(direction))
        self.assertEqual(session.state.focus, target)
        self.assertEqual(session.projection.focused().id, "letter:q")
        session.dispatch(Key("enter"))
        self.assertEqual(session.facts.composition.preedit, "q")

    def test_full_page_cursor_survives_arrows(self) -> None:
        session = build(after={"你": tuple(f"联想{i}" for i in range(30))})
        type_letters(session, "ni")
        tap(session, "cand:0")
        for _ in range(3):
            tap(session, "fn:expand")
        tap(session, "fn:fullpage")
        self.assertEqual(session.state.focus, 0)
        self.assertEqual(session.projection.focused().id, "fn:collapse")
        second = session.projection.cells[1].id
        session.dispatch(Key("right"))
        self.assertEqual(session.state.focus, 1)
        self.assertEqual(session.projection.focused().id, second)


class ViewTest(unittest.TestCase):
    def test_expand_then_fullpage_then_collapse(self) -> None:
        after = {"你": tuple(f"联想{i}" for i in range(30))}
        session = build(after=after)
        type_letters(session, "ni")
        tap(session, "cand:0")

        self.assertIsNotNone(session.projection.find("fn:expand"))
        tap(session, "fn:expand")
        self.assertEqual(session.state.reveal, 10)
        tap(session, "fn:expand")
        self.assertEqual(session.state.reveal, 16)
        tap(session, "fn:expand")
        self.assertEqual(session.state.reveal, 22)
        self.assertIsNotNone(session.projection.find("fn:fullpage"))

        focus_before = session.state.focus
        tap(session, "fn:fullpage")
        self.assertEqual(session.projection.focus, 0)
        self.assertEqual(session.projection.cells[0].id, "fn:collapse")

        tap(session, "fn:collapse")
        self.assertEqual(session.state.reveal, 4)
        self.assertEqual(session.state.focus, focus_before)

    def test_fullpage_survives_an_empty_page(self) -> None:
        session = build(after={"你": ()})
        type_letters(session, "ni")
        tap(session, "cand:0")
        self.assertIsNone(session.projection.find("fn:fullpage"))


class AsyncTest(unittest.TestCase):
    def test_fresh_ai_result_is_merged(self) -> None:
        session = build()
        item = Suggestion(
            "看电影", "看电影", 1.0, source=SuggestionSource.AI
        )
        token = session.ai_token
        session.dispatch(AiResult(token, (item,)))
        self.assertIsNotNone(session.projection.find("comp:0"))

    def test_stale_ai_result_is_dropped(self) -> None:
        session = build()
        item = Suggestion(
            "看电影", "看电影", 1.0, source=SuggestionSource.AI
        )
        token = session.ai_token
        # Replacing the text is a new context; an answer for the old one must
        # never land over it.
        session.dispatch(SetContext("今天天气"))
        session.dispatch(AiResult(token, (item,)))
        self.assertIsNone(session.projection.find("comp:0"))

    def test_walking_the_grid_keeps_ai_suggestions(self) -> None:
        session = build()
        item = Suggestion(
            "看电影", "看电影", 1.0, source=SuggestionSource.AI
        )
        session.dispatch(SetContext("我想"))
        token = session.ai_token
        session.dispatch(AiResult(token, (item,)))
        self.assertIsNotNone(session.projection.find("comp:0"))

        session.dispatch(Key("right"))
        self.assertEqual(session.ai_token, token)
        self.assertIsNotNone(session.projection.find("comp:0"))

        session.dispatch(Key("down"))
        self.assertEqual(session.ai_token, token)
        self.assertIsNotNone(session.projection.find("comp:0"))

    def test_expanding_the_ring_keeps_ai_suggestions(self) -> None:
        session = build(
            words={"nihao": ("我想",)},
            after={"我想": tuple(f"联想{i}" for i in range(12))},
        )
        type_letters(session, "nihao")
        session.dispatch(Key("enter"))
        token = session.ai_token
        item = Suggestion(
            "看电影", "看电影", 1.0, source=SuggestionSource.AI
        )
        session.dispatch(AiResult(token, (item,)))
        self.assertIsNotNone(session.projection.find("comp:0"))

        tap(session, "fn:expand")
        self.assertEqual(session.ai_token, token)
        self.assertIsNotNone(session.projection.find("comp:0"))


class InvariantTest(unittest.TestCase):
    def assert_grid(self, session: Session) -> None:
        projection = session.projection
        self.assertEqual(len(projection.cells), CELLS)
        self.assertTrue(0 <= projection.focus < CELLS)
        ids = [a.id for a in projection.cells if not a.inert]
        self.assertEqual(len(ids), len(set(ids)))

    def test_grid_invariants_hold_through_a_session(self) -> None:
        session = build(after={"你": tuple(f"联想{i}" for i in range(12))})
        self.assert_grid(session)
        type_letters(session, "ni")
        self.assert_grid(session)
        tap(session, "cand:0")
        self.assert_grid(session)
        tap(session, "fn:expand")
        self.assert_grid(session)
        tap(session, "fn:fullpage")
        self.assert_grid(session)
        tap(session, "fn:page_next")
        self.assert_grid(session)
        tap(session, "fn:collapse")
        self.assert_grid(session)
        tap(session, "fn:digits")
        self.assert_grid(session)
        tap(session, "fn:symbols")
        self.assert_grid(session)

    def test_unknown_click_is_ignored(self) -> None:
        session = build()
        before = session.text
        tap(session, "cand:9")
        self.assertEqual(session.text, before)

    def test_random_command_streams_keep_the_grid_well_formed(self) -> None:
        """A seeded mixing of keys, clicks, edits and late AI answers."""
        import random

        words = {
            "n": ("嗯",),
            "ni": ("你", "尼"),
            "nihao": ("你好",),
            "wo": ("我",),
            "de": ("的",),
            "hao": ("好", "号"),
        }
        after = {
            "你": ("好", "们"),
            "好": ("吗", "的"),
            "我": ("是", "的"),
            "的": ("话",),
            "你好": ("吗",),
        }
        keys = ["up", "down", "left", "right", "enter", "space", "backspace", "escape"]
        texts = ["", "我", "你好", "今天天气", "abc", "我想看电影"]
        suggestion = Suggestion(
            "看电影", "看电影", 0.8, source=SuggestionSource.AI
        )
        for seed in range(8):
            rng = random.Random(seed)
            session = build(words=words, after=after, suggestions=())
            for step in range(120):
                cells = [
                    action
                    for action in session.projection.cells
                    if not action.inert
                ]
                roll = rng.random()
                if roll < 0.45:
                    command = Key(rng.choice(keys))
                elif roll < 0.85:
                    command = Click(rng.choice(cells).id)
                elif roll < 0.93:
                    cursor = None if rng.random() < 0.5 else rng.randrange(0, 6)
                    command = SetContext(rng.choice(texts), cursor)
                else:
                    command = AiResult(session.ai_token, (suggestion,))
                session.dispatch(command)
                self.assert_grid(session)
                self.assertFalse(
                    session.facts.composition.preedit
                    and session.state.layer.value != "letters",
                    f"seed {seed} step {step}: pre-edit leaked into another layer",
                )

    def test_set_context_replaces_text_and_cancels_the_preedit(self) -> None:
        session = build()
        type_letters(session, "ni")
        self.assertEqual(session.facts.composition.preedit, "ni")
        session.dispatch(SetContext("你好世界", 2))
        self.assertEqual(session.text, "你好世界")
        self.assertEqual(session.cursor, 2)
        self.assertEqual(session.facts.composition.preedit, "")
        self.assertEqual(chinese(session).backend.cancels, 1)
        tap(session, "fn:mode")
        type_letters(session, "a")
        self.assertEqual(session.facts.composition.preedit, "a")
        self.assertEqual(session.text, "你好世界")
        session.dispatch(Key("enter"))
        self.assertEqual(session.text, "你好a世界")


class BackspacePlacementTest(unittest.TestCase):
    def _session(self, keypad: Keypad, after=None) -> Session:
        words = {"ni": ("你", "尼")} if keypad is Keypad.FULL else {"64": ("你", "米")}
        session = Session(
            services={
                Mode.CHINESE: ModeServices(
                    backend=FakeBackend(words=words, after=after),
                    scoring=FakeScoring(),
                    provider=FakeProvider(),
                ),
                Mode.ENGLISH: english_services(),
            }
        )
        if keypad is Keypad.T9:
            tap(session, "fn:keypad")
        return session

    def _type(self, session: Session, keypad: Keypad) -> None:
        for ch in ("n", "i") if keypad is Keypad.FULL else ("6", "4"):
            tap(session, f"letter:{ch}")

    def _delete_one_arrow_away(self, session: Session) -> None:
        projection = session.projection
        start = projection.focus
        target = projection.find("fn:backspace")
        self.assertEqual(distance(start, target), 1)
        direction = next(
            d
            for d in ("up", "down", "left", "right")
            if neighbour(start, d) == target
        )
        session.dispatch(Key(direction))
        self.assertEqual(session.projection.focused().id, "fn:backspace")
        session.dispatch(Key("enter"))

    def test_commit_keeps_backspace_one_arrow_away_without_stealing_focus(self) -> None:
        after = {"你": tuple(f"你{i}" for i in range(12))}
        for keypad in (Keypad.FULL, Keypad.T9):
            with self.subTest(keypad=keypad.value):
                session = self._session(keypad, after=after)
                self._type(session, keypad)
                session.dispatch(Key("enter"))
                projection = session.projection
                self.assertEqual(session.text, "你")
                self.assertNotEqual(projection.focused().id, "fn:backspace")
                self.assertEqual(
                    distance(projection.find("fn:backspace"), projection.focus), 1
                )
                self.assertEqual(projection.focused().kind, ActionKind.ASSOCIATION)

    def test_preedit_keeps_backspace_in_the_ring_without_stealing_focus(self) -> None:
        for keypad in (Keypad.FULL, Keypad.T9):
            with self.subTest(keypad=keypad.value):
                session = self._session(keypad)
                self._type(session, keypad)
                projection = session.projection
                self.assertEqual(projection.focused().kind, ActionKind.CANDIDATE)
                self.assertNotEqual(projection.focused().id, "fn:backspace")
                self.assertEqual(
                    distance(projection.find("fn:backspace"), projection.focus), 1
                )

    def test_commit_without_associations_is_one_arrow_and_enter_from_deleting(
        self,
    ) -> None:
        for keypad in (Keypad.FULL, Keypad.T9):
            with self.subTest(keypad=keypad.value):
                session = self._session(keypad)
                self._type(session, keypad)
                session.dispatch(Key("enter"))
                self.assertEqual(session.text, "你")
                projection = session.projection
                self.assertNotEqual(projection.focused().id, "fn:backspace")
                self._delete_one_arrow_away(session)
                self.assertEqual(session.text, "")

    def test_cursor_at_start_does_not_pull_backspace_into_the_ring(self) -> None:
        session = self._session(Keypad.FULL)
        session.dispatch(SetContext("你好", 0))
        projection = session.projection
        cell = projection.find("fn:backspace")
        self.assertEqual(cell, cell_index(0, 7))
        self.assertNotEqual(projection.focused().id, "fn:backspace")
        self.assertLess(projection.cells[cell].weight, 0.1)

    def test_fixed_layers_keep_backspace_at_home_even_with_text(self) -> None:
        session = self._session(Keypad.FULL)
        self._type(session, Keypad.FULL)
        session.dispatch(Key("enter"))
        for entry, home in (
            ("fn:digits", cell_index(1, 1)),
            ("fn:symbols", cell_index(0, 7)),
        ):
            with self.subTest(layer=entry):
                tap(session, entry)
                projection = session.projection
                cell = projection.find("fn:backspace")
                action = projection.cells[cell]
                self.assertEqual(action.placement.home, home)
                self.assertNotEqual(projection.focused().id, "fn:backspace")
                if entry == "fn:digits":
                    self.assertEqual(action.placement.cell, home)
                    self.assertEqual(cell, home)
                else:
                    self.assertIsNone(action.placement.cell)
                    self.assertLessEqual(distance(cell, projection.focus), 1)
                tap(session, "fn:letters")

    def test_placement_is_deterministic_for_the_same_commands(self) -> None:
        snapshots = []
        for _ in range(2):
            session = self._session(Keypad.T9)
            self._type(session, Keypad.T9)
            session.dispatch(Key("enter"))
            projection = session.projection
            snapshots.append(
                (
                    projection.focus,
                    projection.find("fn:backspace"),
                    tuple(action.id for action in projection.cells),
                )
            )
        self.assertEqual(snapshots[0], snapshots[1])

    def test_empty_buffer_leaves_backspace_at_home(self) -> None:
        for keypad in (Keypad.FULL, Keypad.T9):
            with self.subTest(keypad=keypad.value):
                session = self._session(keypad)
                projection = session.projection
                self.assertEqual(
                    projection.find("fn:backspace"), cell_index(0, 7)
                )
                self.assertNotEqual(projection.focused().id, "fn:backspace")
                self.assertLess(
                    projection.cells[projection.find("fn:backspace")].weight, 0.1
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)

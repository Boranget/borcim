"""Pure layout: placement rules and the four-phase assignment."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROTO = Path(__file__).resolve().parents[1]
if str(PROTO) not in sys.path:
    sys.path.insert(0, str(PROTO))

from core.actions import Action, ActionKind, Placement, Rule  # noqa: E402
from core.config import default_config  # noqa: E402
from core.grid import CELLS, HOME, distance, ring  # noqa: E402
from core.layout import layout  # noqa: E402

CONFIG = default_config()


def make(
    name: str,
    weight: float,
    *,
    focus: Rule = Rule.ALLOW,
    ring_rule: Rule = Rule.ALLOW,
    cell: int | None = None,
    home: int | None = None,
    keep: float = 1.0,
) -> Action:
    return Action(
        id=name,
        kind=ActionKind.FUNCTION,
        label=name,
        weight=weight,
        placement=Placement(cell=cell, focus=focus, ring=ring_rule, home=home, keep=keep),
    )


def ids(projection) -> list[str]:
    return [action.id for action in projection.cells]


class FocusTest(unittest.TestCase):
    def test_highest_weight_takes_the_focus(self) -> None:
        actions = [make("a", 0.1), make("b", 0.9), make("c", 0.2)]
        projection = layout(actions, HOME, {}, CONFIG)
        self.assertEqual(projection.focused().id, "b")
        self.assertEqual(projection.focus, HOME)

    def test_forbidden_action_never_takes_the_focus(self) -> None:
        actions = [make("a", 0.9, focus=Rule.FORBID), make("b", 0.1)]
        projection = layout(actions, HOME, {}, CONFIG)
        self.assertEqual(projection.focused().id, "b")

    def test_require_beats_weight(self) -> None:
        actions = [make("a", 0.9), make("b", 0.1, focus=Rule.REQUIRE)]
        projection = layout(actions, HOME, {}, CONFIG)
        self.assertEqual(projection.focused().id, "b")

    def test_fixed_key_at_the_focus_keeps_it(self) -> None:
        actions = [make("keypad", 0.01, cell=HOME), make("best", 0.99)]
        projection = layout(actions, HOME, {}, CONFIG)
        self.assertEqual(projection.focused().id, "keypad")


class RingTest(unittest.TestCase):
    def test_ring_holds_the_four_heaviest(self) -> None:
        actions = [make("f", 0.0)] + [
            make(f"a{i}", 1.0 - i / 10) for i in range(6)
        ]
        projection = layout(actions, HOME, {}, CONFIG)
        ring_ids = {projection.cells[cell].id for cell in ring(HOME)}
        self.assertEqual(ring_ids, {"a1", "a2", "a3", "a4"})

    def test_require_ring_gets_a_slot_even_when_light(self) -> None:
        actions = [make("f", 0.0), make("keep", 0.001, ring_rule=Rule.REQUIRE)] + [
            make(f"a{i}", 1.0 - i / 10) for i in range(5)
        ]
        projection = layout(actions, HOME, {}, CONFIG)
        cells = {projection.cells[cell].id: cell for cell in ring(HOME)}
        self.assertIn("keep", cells)

    def test_forbidden_ring_stays_out(self) -> None:
        actions = [
            make("f", 0.0),
            make("guess", 1.0, focus=Rule.FORBID, ring_rule=Rule.FORBID),
        ] + [make(f"a{i}", 0.5 - i / 100) for i in range(6)]
        projection = layout(actions, HOME, {}, CONFIG)
        self.assertGreater(distance(projection.find("guess"), HOME), 1)


class AssignmentTest(unittest.TestCase):
    def test_fixed_cells_are_honoured(self) -> None:
        actions = [make("a", 0.1, cell=0), make("b", 0.2, cell=CELLS - 1), make("c", 0.9)]
        projection = layout(actions, HOME, {}, CONFIG)
        self.assertEqual(projection.cells[0].id, "a")
        self.assertEqual(projection.cells[CELLS - 1].id, "b")

    def test_cells_are_filled_with_inert_bubbles(self) -> None:
        projection = layout([make("a", 0.1)], HOME, {}, CONFIG)
        self.assertEqual(len(projection.cells), CELLS)
        self.assertEqual(sum(1 for a in projection.cells if not a.inert), 1)

    def test_layout_is_deterministic(self) -> None:
        actions = [make(f"a{i}", (i * 7 % 11) / 11) for i in range(20)]
        first = layout(actions, HOME, {}, CONFIG)
        second = layout(actions, HOME, {}, CONFIG)
        self.assertEqual(ids(first), ids(second))

    def test_too_many_actions_raise(self) -> None:
        actions = [make(f"a{i}", 0.1) for i in range(CELLS + 1)]
        with self.assertRaises(ValueError):
            layout(actions, HOME, {}, CONFIG)

    def test_duplicate_fixed_cells_raise(self) -> None:
        actions = [make("a", 0.1, cell=3), make("b", 0.1, cell=3)]
        with self.assertRaises(ValueError):
            layout(actions, HOME, {}, CONFIG)

    def test_stability_keeps_a_function_near_its_cell(self) -> None:
        actions = [make(f"a{i}", 0.5) for i in range(10)]
        first = layout(actions, HOME, {}, CONFIG)
        placed = dict(first.placed)
        second = layout(actions, HOME, placed, CONFIG)
        for action_id, cell in placed.items():
            self.assertEqual(second.find(action_id), cell)


if __name__ == "__main__":
    unittest.main(verbosity=2)

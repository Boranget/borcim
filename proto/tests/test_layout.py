"""Unit tests for the probability-driven grid assignment (no RIME needed)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from layout import CELLS, Action, cell_xy, distance, fill_grid, neighbour  # noqa: E402


class TestLayout(unittest.TestCase):
    def setUp(self) -> None:
        self.focus = 20
        self.actions = [
            Action(id=f"letter:{ch}", kind="letter", label=ch, p=p)
            for ch, p in zip("abcdefghijklmnopqrstuvwxyz", [i / 100 for i in range(26, 0, -1)])
        ]

    def test_grid_is_full_and_unique(self) -> None:
        cells = fill_grid(self.actions, self.focus)
        self.assertEqual(len(cells), CELLS)
        ids = [a.id for a in cells if not a.inert]
        self.assertEqual(len(ids), len(set(ids)))

    def test_best_action_is_on_focus(self) -> None:
        actions = self.actions[:12]
        cells = fill_grid(actions, self.focus)
        best = max(actions, key=lambda a: a.p)
        self.assertEqual(cells[self.focus].id, best.id)

    def test_likely_actions_are_close(self) -> None:
        cells = fill_grid(self.actions, self.focus)
        positions = {a.id: i for i, a in enumerate(cells)}
        ranked = sorted(self.actions, key=lambda a: a.p, reverse=True)
        self.assertLessEqual(distance(positions[ranked[0].id], self.focus), 0)
        self.assertLessEqual(distance(positions[ranked[1].id], self.focus), 2)

    def test_top_four_actions_are_in_the_ring(self) -> None:
        # The four cells around the focus are the only one-arrow choices.
        # They must belong to the four most likely actions, not to a stable
        # function key with a strong positional prior.
        cells = fill_grid(self.actions, self.focus)
        positions = {a.id: i for i, a in enumerate(cells)}
        ranked = sorted(self.actions, key=lambda a: a.p, reverse=True)
        for action in ranked[:4]:
            self.assertLessEqual(distance(positions[action.id], self.focus), 1)

    def test_near_action_keeps_a_ring_cell(self) -> None:
        # While composing, candidates have much larger p than the next letter;
        # the letter marked ``near`` must still stay one arrow away.
        actions = [
            Action(id="cand:0", kind="candidate", label="米", p=0.9),
            Action(id="cand:1", kind="candidate", label="密", p=0.8),
            Action(id="cand:2", kind="candidate", label="迷", p=0.7),
            Action(id="cand:3", kind="candidate", label="谜", p=0.6),
            Action(id="letter:n", kind="letter", label="n", p=0.1, near=True),
        ]
        cells = fill_grid(actions, self.focus)
        position = next(i for i, a in enumerate(cells) if a.id == "letter:n")
        self.assertEqual(distance(position, self.focus), 1)

    def test_ai_suggestion_does_not_steal_the_ring(self) -> None:
        actions = [
            Action(id="ai:0", kind="completion", label="去公园", p=0.9, ring_ok=False),
            Action(id="letter:a", kind="letter", label="a", p=0.2),
            Action(id="letter:b", kind="letter", label="b", p=0.2),
            Action(id="letter:c", kind="letter", label="c", p=0.2),
            Action(id="letter:d", kind="letter", label="d", p=0.2),
        ]
        cells = fill_grid(actions, self.focus)
        position = next(i for i, a in enumerate(cells) if a.id == "ai:0")
        self.assertGreater(distance(position, self.focus), 1)

    def test_low_probability_action_is_stable(self) -> None:
        fn = Action(id="fn:mode", kind="function", label="中", p=0.01, prior=(0, 0))
        actions = self.actions + [fn]
        first = fill_grid(actions, self.focus)
        old = next(i for i, a in enumerate(first) if a.id == fn.id)
        previous = {a.id: i for i, a in enumerate(first) if not a.inert}

        # Move the focus far away. Mode has a prior and very low p, so it should
        # not be dragged around by proximity.
        second = fill_grid(actions, 4, previous)
        new = next(i for i, a in enumerate(second) if a.id == fn.id)
        self.assertLessEqual(distance(old, new), 1)

    def test_neighbour_clamps(self) -> None:
        self.assertEqual(neighbour(0, "up"), 0)
        self.assertEqual(neighbour(0, "left"), 0)
        self.assertEqual(neighbour(CELLS - 1, "down"), CELLS - 1)
        self.assertEqual(neighbour(CELLS - 1, "right"), CELLS - 1)
        self.assertEqual(neighbour(20, "up"), 12)
        self.assertEqual(cell_xy(20), (2, 4))

    def test_fixed_actions_keep_their_cells(self) -> None:
        # A phone keypad: the digits must not drift with the focus.
        pad = [
            Action(id=f"dig:{ch}", kind="digit", label=ch, p=0.55, fixed=cell)
            for ch, cell in (("1", 2), ("2", 3), ("5", 11), ("0", 27))
        ]
        for focus in (0, 11, 20, 39):
            cells = fill_grid(pad + self.actions[:6], focus)
            for action in pad:
                self.assertIs(cells[action.fixed], action, (focus, action.id))

    def test_fixed_cell_at_focus_is_the_enter_action(self) -> None:
        pad = [
            Action(id="dig:5", kind="digit", label="5", p=0.55, fixed=11),
            Action(id="letter:a", kind="letter", label="a", p=0.9),
        ]
        cells = fill_grid(pad, 11)
        self.assertEqual(cells[11].id, "dig:5")
        # The high-probability letter still gets the next best cell, not the
        # keypad cell that already has an owner.
        self.assertNotEqual(cells.index(pad[1]), 11)

    def test_duplicate_fixed_cells_raise(self) -> None:
        actions = [
            Action(id="a", kind="digit", label="1", fixed=3),
            Action(id="b", kind="digit", label="2", fixed=3),
        ]
        with self.assertRaises(ValueError):
            fill_grid(actions, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

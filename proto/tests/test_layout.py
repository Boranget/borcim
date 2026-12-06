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


if __name__ == "__main__":
    unittest.main(verbosity=2)

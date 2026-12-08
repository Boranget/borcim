"""Grid geometry: one coordinate system for layout, input and the wire."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROTO = Path(__file__).resolve().parents[1]
if str(PROTO) not in sys.path:
    sys.path.insert(0, str(PROTO))

from core.grid import (  # noqa: E402
    CELLS,
    COLS,
    HOME,
    ROWS,
    cell_index,
    cell_xy,
    distance,
    in_grid,
    neighbour,
    ring,
)


class GridTest(unittest.TestCase):
    def test_row_major_indexing(self) -> None:
        self.assertEqual(CELLS, ROWS * COLS)
        self.assertEqual(cell_index(1, 3), 11)
        self.assertEqual(cell_xy(11), (1, 3))
        self.assertEqual(cell_xy(cell_index(4, 7)), (4, 7))

    def test_arrows_move_in_the_expected_direction(self) -> None:
        self.assertEqual(neighbour(11, "up"), cell_index(0, 3))
        self.assertEqual(neighbour(11, "down"), cell_index(2, 3))
        self.assertEqual(neighbour(11, "left"), cell_index(1, 2))
        self.assertEqual(neighbour(11, "right"), cell_index(1, 4))

    def test_edges_clamp(self) -> None:
        self.assertEqual(neighbour(0, "up"), 0)
        self.assertEqual(neighbour(0, "left"), 0)
        self.assertEqual(neighbour(CELLS - 1, "down"), CELLS - 1)
        self.assertEqual(neighbour(CELLS - 1, "right"), CELLS - 1)

    def test_ring_is_the_four_orthogonal_neighbours(self) -> None:
        self.assertEqual(ring(11), (3, 19, 10, 12))
        self.assertEqual(ring(0), (8, 1))

    def test_distance_is_manhattan(self) -> None:
        self.assertEqual(distance(11, 11), 0)
        self.assertEqual(distance(11, 3), 1)
        self.assertEqual(distance(0, CELLS - 1), ROWS - 1 + COLS - 1)

    def test_home_and_bounds(self) -> None:
        self.assertTrue(in_grid(HOME))
        self.assertFalse(in_grid(CELLS))
        self.assertFalse(in_grid(-1))


if __name__ == "__main__":
    unittest.main(verbosity=2)

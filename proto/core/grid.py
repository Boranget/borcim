"""The 8x5 bubble grid geometry.

One grid, one coordinate system.  Everything else (layout, projection, the
snapshot) indexes cells with the helpers below, so no module re-derives row and
column arithmetic on its own.
"""

from __future__ import annotations

ROWS = 5
COLS = 8
CELLS = ROWS * COLS

DIRECTIONS = ("up", "down", "left", "right")
DELTA = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}


def cell_xy(index: int) -> tuple[int, int]:
    return divmod(index, COLS)


def cell_index(row: int, col: int) -> int:
    return row * COLS + col


def in_grid(index: int) -> bool:
    return 0 <= index < CELLS


def distance(a: int, b: int) -> int:
    ar, ac = cell_xy(a)
    br, bc = cell_xy(b)
    return abs(ar - br) + abs(ac - bc)


def neighbour(focus: int, direction: str) -> int:
    row, col = cell_xy(focus)
    if direction not in DELTA:
        raise ValueError(f"unknown direction: {direction}")
    dr, dc = DELTA[direction]
    row = max(0, min(ROWS - 1, row + dr))
    col = max(0, min(COLS - 1, col + dc))
    return cell_index(row, col)


def ring(focus: int) -> tuple[int, ...]:
    """The orthogonal neighbours of ``focus``, in up/down/left/right order."""
    out: list[int] = []
    for direction in DIRECTIONS:
        cell = neighbour(focus, direction)
        if cell != focus and cell not in out:
            out.append(cell)
    return tuple(out)


# Where the cursor rests when nothing else suggests a cell: middle of the grid.
HOME = cell_index(2, 4)

# The digit layer opens with the 5 key under the cursor.
DIGIT_FOCUS = cell_index(1, 3)
